// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Rust host-side code emitter for the ROCm/HIP backend.
//
// This is structurally a close relative of `cuda::host` — the Boring-AST-to-
// Rust statement/expression codegen (`emit_fn`/`emit_stmt`/`expr`/pattern
// matching/dict handling/GPU-residency tracking) is entirely target-agnostic
// and carried over verbatim. What's different is the GPU API surface itself:
// there is no mature safe Rust crate for ROCm/HIP analogous to `cudarc`, so
// `ROCM_HOST_PRELUDE` below hand-rolls a small `extern "C"` FFI layer (linking
// `libamdhip64`, ROCm's stable documented C API) plus a safe wrapper
// (`HipContext`/`HipStream`/`HipModule`/`DeviceBuffer<T>`/`LaunchBuilder`)
// deliberately shaped like cudarc's own API (same method names: `alloc_zeros`,
// `clone_htod`, `clone_dtoh`, `load_function`, `launch_builder`/`.arg`/
// `.launch`, `new_stream_with_priority`, ...) — see `rocm::mod`'s doc comment
// for the full rationale. That's what keeps the rest of this file's diff
// against `cuda::host` down to mechanical type-name substitutions
// (`CudaContext`→`HipContext`, `CudaSlice<T>`→`DeviceBuffer<T>`, etc.) instead
// of re-deriving the whole AST→Rust pipeline from scratch.

use crate::transpiler::host_types::actor_elem_coll;
use crate::ast::*;
use crate::transpiler::helpers::{
    shadow_grid_axes,
    labeled_array_grid_dim_expr, desugared_labeled_array_shadow_fields,
    labeled_array_total_size_expr,
};
use crate::transpiler::gpu_common::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_host_rs(
    program: &Program,
    kernel_names: &[String],
    kernel_touching: &std::collections::HashSet<String>,
    struct_methods: &std::collections::HashMap<String, std::collections::HashSet<String>>,
    general_code: &str,
    has_boring_main: bool,
    boring_main_throws: bool,
    top_level_kernel_touching: bool,
    rocblas: bool,
    setup_fields: &[(String, String)],
    needs_async_runtime: bool,
    threading: crate::transpiler::ThreadingMode,
) -> String {
    let mut e = HostEmitter::new(kernel_names);
    e.setup_fields = setup_fields.to_vec();
    e.rocblas = rocblas;
    e.emit_program(program, kernel_names, kernel_touching, struct_methods, general_code, has_boring_main, boring_main_throws, top_level_kernel_touching, needs_async_runtime, threading);
    e.out
}

// ─── Hand-rolled HIP FFI + safe wrapper, emitted verbatim into every generated
// ─── project (see this module's doc comment).

/// rocBLAS SGEMM bindings (opt-in). rocBLAS is a plain C library, so the same hand-rolled
/// FFI approach as the HIP runtime applies. A single handle is created lazily and
/// guarded by a mutex because rocBLAS handles are not safe for concurrent use.
const ROCBLAS_PRELUDE: &str = r#"
#[allow(non_camel_case_types)]
mod __boring_rocblas_ffi {
    use std::os::raw::{c_int, c_void};
    pub type rocblas_handle = *mut c_void;
    pub type rocblas_status = c_int;
    pub const ROCBLAS_OP_NONE: c_int = 111;
    pub const ROCBLAS_OP_TRANSPOSE: c_int = 112;
    unsafe extern "C" {
        pub fn rocblas_create_handle(handle: *mut rocblas_handle) -> rocblas_status;
        pub fn rocblas_set_stream(handle: rocblas_handle, stream: *mut c_void) -> rocblas_status;
        pub fn rocblas_sgemm(
            handle: rocblas_handle, trans_a: c_int, trans_b: c_int, m: c_int, n: c_int, k: c_int,
            alpha: *const f32, a: *const f32, lda: c_int, b: *const f32, ldb: c_int,
            beta: *const f32, c: *mut f32, ldc: c_int,
        ) -> rocblas_status;
    }
}

static BORING_ROCBLAS: std::sync::Mutex<usize> = std::sync::Mutex::new(0);

/// Row-major `C[rows, cols] = A * B` expressed as the column-major `C^T = B^T * A^T`
/// (the same operand swap as the CUDA path). Returns `false` when rocBLAS reports a
/// failure, so the caller can fall back to the portable kernel.
fn boring_rocblas_sgemm(
    stream: &HipStream, transpose_weight: bool, m: i32, n: i32, k: i32,
    a: *const c_void, b: *const c_void, c: *mut c_void, accumulate: bool,
) -> bool {
    use __boring_rocblas_ffi::*;
    let mut guard = match BORING_ROCBLAS.lock() { Ok(guard) => guard, Err(_) => return false };
    unsafe {
        if *guard == 0 {
            let mut handle: rocblas_handle = std::ptr::null_mut();
            if rocblas_create_handle(&mut handle) != 0 { return false; }
            *guard = handle as usize;
        }
        let handle = *guard as rocblas_handle;
        if rocblas_set_stream(handle, stream.raw as *mut c_void) != 0 { return false; }
        let alpha = 1.0f32;
        let beta = if accumulate { 1.0f32 } else { 0.0f32 };
        let (op, lda) = if transpose_weight { (ROCBLAS_OP_TRANSPOSE, k) } else { (ROCBLAS_OP_NONE, n) };
        rocblas_sgemm(
            handle, op, ROCBLAS_OP_NONE, n, m, k,
            &alpha, b as *const f32, lda, a as *const f32, k, &beta, c as *mut f32, n,
        ) == 0
    }
}

// ── Pre-flight architecture check (opt-in rocBLAS path only) ───────────────
//
// rocBLAS needs a Tensile GEMM kernel library matching the GPU's exact
// architecture string (e.g. "gfx1030") and calls C's `abort()` from inside
// `rocblas_create_handle` when one is missing (confirmed on a real gfx1032 /
// RX 6600 card) -- a hard process abort, not a catchable Rust panic or
// `Result`. `hipDeviceComputeCapability` can't be used to tell these apart: it
// collapses every RDNA2 SKU to the same (10, 3) pair. This reads the real
// `gcnArchName` string from `hipGetDeviceProperties` instead. `hipDeviceProp_t`'s
// exact byte layout has changed across ROCm releases (that's why nothing else
// in this file binds it field-by-field), so this writes into a buffer far
// larger than any real version of the struct and scans the raw bytes for a
// NUL-terminated `"gfx..."` token rather than trusting a hardcoded field
// offset -- safe regardless of which ROCm version actually wrote it, as long
// as the real struct never exceeds the oversized buffer (it does not; real
// `hipDeviceProp_t` is on the order of 1-2 KB).
#[repr(C, align(8))]
struct __BoringHipDevicePropBuf([u8; 8192]);

unsafe extern "C" {
    fn hipGetDeviceProperties(prop: *mut __BoringHipDevicePropBuf, device_id: c_int) -> c_int;
}

fn __boring_hip_gcn_arch_name(ordinal: i32) -> Option<String> {
    let mut buf = __BoringHipDevicePropBuf([0u8; 8192]);
    unsafe {
        if hipGetDeviceProperties(&mut buf, ordinal) != 0 {
            return None;
        }
    }
    let bytes = &buf.0;
    let mut i = 0;
    while i + 3 <= bytes.len() {
        if &bytes[i..i + 3] == b"gfx" {
            let end = bytes[i..].iter().position(|&b| b == 0).map(|p| i + p).unwrap_or(bytes.len());
            if end > i + 3 && end - i <= 32 {
                if let Ok(s) = std::str::from_utf8(&bytes[i..end]) {
                    if s[3..].chars().all(|c| c.is_ascii_alphanumeric() || c == ':' || c == '-' || c == '+') {
                        return Some(s.to_string());
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// Bare numeric architecture token ("gfx1030" out of "gfx1030:sramecc+:xnack-"
/// or "gfx906-xnack-" -- Tensile library file names use the dash spelling).
fn __boring_hip_arch_base(name: &str) -> &str {
    let end = name[3..].find(|c: char| !c.is_ascii_digit()).map(|p| 3 + p).unwrap_or(name.len());
    &name[..end]
}

/// Whether the local ROCm install actually ships a Tensile/rocBLAS kernel
/// library for this exact architecture -- the real condition
/// `rocblas_create_handle` needs to succeed, checked directly against this
/// machine's own install instead of guessing from a hardcoded supported-GPU
/// list that would inevitably drift out of date across ROCm releases.
fn __boring_rocblas_tensile_available(arch_base: &str) -> bool {
    let root = std::env::var("ROCM_PATH")
        .or_else(|_| std::env::var("HIP_PATH"))
        .unwrap_or_else(|_| if cfg!(windows) { String::new() } else { "/opt/rocm".to_string() });
    if root.is_empty() {
        return true; // can't locate the install -- don't block a setup we can't verify
    }
    let root = root.trim_end_matches(['/', '\\']);
    let bin_or_lib = if cfg!(windows) { "bin" } else { "lib" };
    let lib_dir = format!("{root}/{bin_or_lib}/rocblas/library");
    let Ok(entries) = std::fs::read_dir(&lib_dir) else { return true }; // can't verify -- don't block a working setup
    if !entries.flatten().any(|e| e.file_name().to_string_lossy().contains(arch_base)) {
        return false;
    }
    // Newer rocBLAS builds (5.x+, confirmed on version 5.6.0) route float GEMM
    // through hipBLASLt, a separate library with its own per-architecture
    // kernel set -- confirmed on a real gfx1032/RX 6600 card: the classic
    // Tensile check above passed (a matching gfx1032 library genuinely exists
    // and loads), but rocblas_sgemm still failed every time with
    // rocblas_status_internal_error, because the actual GEMM call is routed to
    // hipBLASLt instead, whose own "library" directory ships RDNA3/CDNA
    // architectures only (gfx11xx, gfx908, gfx90a) -- no RDNA2 (gfx10xx) at
    // all. Without this second check, the guard above reported "available",
    // `rocblas_create_handle` succeeded, and every single `rocblas_sgemm` call
    // afterwards silently failed and fell back to the scalar kernel -- with no
    // diagnostic ever surfaced, unlike the clean, actionable error this
    // function exists to give instead. Only present at all when a rocBLAS
    // build actually depends on hipBLASLt; an install that doesn't ship it
    // (e.g. the official ROCm 6.4 Windows installer) skips this check
    // entirely, same permissive default as everything else here.
    let hipblaslt_dir = format!("{root}/{bin_or_lib}/hipblaslt/library");
    let Ok(hipblaslt_entries) = std::fs::read_dir(&hipblaslt_dir) else { return true };
    hipblaslt_entries.flatten().any(|e| e.file_name().to_string_lossy().contains(arch_base))
}
"#;

const ROCM_HOST_PRELUDE: &str = r#"
use std::sync::{Arc, OnceLock};
use std::os::raw::{c_void, c_char, c_int, c_uint};
use std::ffi::{CStr, CString};
use std::marker::PhantomData;

static BORING_HIP_CO: &[u8] = include_bytes!(env!("BORING_HIP_CO_PATH"));

// Generated by build.rs's `probe_hip_device_attributes` -- the real,
// locally-correct `hipDeviceAttribute_t` values for this machine's installed
// ROCm headers (or -1 sentinels if the probe couldn't run). See rocm::mod's
// doc comment for why these can't be hardcoded in boring itself.
include!(concat!(env!("OUT_DIR"), "/boring_hip_attrs.rs"));

// Raw HIP runtime API bindings. Every signature here is a long-stable,
// documented entry point of ROCm's HIP runtime API (hip_runtime_api.h) --
// deliberately restricted to the subset needed to load a precompiled code
// object and drive buffers/streams/kernel launches, mirroring the CUDA
// driver-API surface `cudarc` itself wraps.
#[allow(non_camel_case_types, dead_code)]
mod __boring_hip_ffi {
    use super::*;

    pub type hipError_t = c_int;
    pub type hipStream_t = *mut c_void;
    pub type hipModule_t = *mut c_void;
    pub type hipFunction_t = *mut c_void;
    pub type hipEvent_t = *mut c_void;
    pub type hipDeviceptr_t = *mut c_void;

    #[link(name = "amdhip64")]
    unsafe extern "C" {
        pub fn hipGetDeviceCount(count: *mut c_int) -> hipError_t;
        pub fn hipSetDevice(device_id: c_int) -> hipError_t;
        pub fn hipDeviceGetName(name: *mut c_char, len: c_int, device: c_int) -> hipError_t;
        pub fn hipDeviceTotalMem(bytes: *mut usize, device: c_int) -> hipError_t;
        pub fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> hipError_t;
        pub fn hipDeviceComputeCapability(major: *mut c_int, minor: *mut c_int, device: c_int) -> hipError_t;
        pub fn hipDeviceGetAttribute(pi: *mut c_int, attr: c_int, device: c_int) -> hipError_t;

        pub fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> hipError_t;
        pub fn hipFree(ptr: *mut c_void) -> hipError_t;
        pub fn hipMemsetD8Async(dest: hipDeviceptr_t, value: u8, size_bytes: usize, stream: hipStream_t) -> hipError_t;

        pub fn hipMemcpyHtoDAsync(dst: hipDeviceptr_t, src: *const c_void, size_bytes: usize, stream: hipStream_t) -> hipError_t;
        pub fn hipMemcpyDtoHAsync(dst: *mut c_void, src: hipDeviceptr_t, size_bytes: usize, stream: hipStream_t) -> hipError_t;
        pub fn hipMemcpyDtoDAsync(dst: hipDeviceptr_t, src: hipDeviceptr_t, size_bytes: usize, stream: hipStream_t) -> hipError_t;

        pub fn hipStreamCreateWithPriority(stream: *mut hipStream_t, flags: c_uint, priority: c_int) -> hipError_t;
        pub fn hipStreamSynchronize(stream: hipStream_t) -> hipError_t;
        pub fn hipStreamWaitEvent(stream: hipStream_t, event: hipEvent_t, flags: c_uint) -> hipError_t;

        pub fn hipEventCreate(event: *mut hipEvent_t) -> hipError_t;
        pub fn hipEventRecord(event: hipEvent_t, stream: hipStream_t) -> hipError_t;
        pub fn hipEventDestroy(event: hipEvent_t) -> hipError_t;

        pub fn hipModuleLoadData(module: *mut hipModule_t, image: *const c_void) -> hipError_t;
        pub fn hipModuleGetFunction(function: *mut hipFunction_t, module: hipModule_t, name: *const c_char) -> hipError_t;
        pub fn hipModuleGetGlobal(dptr: *mut hipDeviceptr_t, bytes: *mut usize, hmod: hipModule_t, name: *const c_char) -> hipError_t;
        pub fn hipModuleLaunchKernel(
            f: hipFunction_t,
            grid_dim_x: c_uint, grid_dim_y: c_uint, grid_dim_z: c_uint,
            block_dim_x: c_uint, block_dim_y: c_uint, block_dim_z: c_uint,
            shared_mem_bytes: c_uint,
            stream: hipStream_t,
            kernel_params: *mut *mut c_void,
            extra: *mut *mut c_void,
        ) -> hipError_t;

        pub fn hipGetErrorString(error: hipError_t) -> *const c_char;
    }
}

#[derive(Debug)]
struct HipError { code: i32, message: String }

impl HipError {
    fn from_code(code: __boring_hip_ffi::hipError_t) -> Self {
        let message = unsafe {
            let ptr = __boring_hip_ffi::hipGetErrorString(code);
            if ptr.is_null() { "unknown HIP error".to_string() }
            else { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
        };
        HipError { code: code as i32, message }
    }
}
impl HipError {
    // Short category prefix classified from the raw HIP error code, on top
    // of `hipGetErrorString`'s own message (already fetched into `message`
    // above) -- for the handful of failure classes a caller most often cares
    // about at a glance (out of memory, illegal access, timeout, ...).
    // These numeric codes mirror CUDA's `CUresult` values (HIP is designed
    // as a near-1:1 source-level match for the CUDA driver API -- see
    // `rocm-backend.md`'s own rationale for the rest of this backend), but
    // that mirroring is NOT independently verified against a real ROCm
    // install here (none available in this project's dev environment) --
    // same caveat this backend's docs already carry elsewhere.
    fn category(&self) -> &'static str {
        match self.code {
            // Mirrors CUDA's CUDA_ERROR_INVALID_VALUE (see the identical
            // constant in cuda::host) -- the real rejection an oversized
            // `block =` hits at `hipModuleLaunchKernel`. Boring deliberately
            // does not duplicate this check at compile time or in the
            // interpreter; it defers entirely to this real runtime rejection.
            1   => "GPU launch configuration invalid (e.g. block size exceeds device limits)",
            2   => "GPU out of memory",
            700 => "GPU illegal memory access",
            701 => "GPU launch out of resources",
            702 => "GPU operation timed out",
            714 => "GPU stack overflow",
            214 | 709 => "GPU device lost",
            _ => "GPU kernel launch failed",
        }
    }
}
impl std::fmt::Display for HipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: HIP error {}: {}", self.category(), self.code, self.message)
    }
}
impl std::error::Error for HipError {}

fn __boring_hip_check(code: __boring_hip_ffi::hipError_t) -> Result<(), HipError> {
    if code == 0 { Ok(()) } else { Err(HipError::from_code(code)) }
}

// ── HipContext -- one GPU device. HIP's runtime API has no explicit context
// ── object the way the CUDA driver API does; `hipSetDevice` before every
// ── operation models the same "which device is this for" semantics explicitly
// ── instead of relying on a thread-implicit current device.
struct HipContext { ordinal: i32 }
unsafe impl Send for HipContext {}
unsafe impl Sync for HipContext {}

impl HipContext {
    fn new(ordinal: usize) -> Result<Arc<HipContext>, HipError> {
        unsafe { __boring_hip_check(__boring_hip_ffi::hipSetDevice(ordinal as c_int))?; }
        Ok(Arc::new(HipContext { ordinal: ordinal as i32 }))
    }

    fn device_count() -> Result<i32, HipError> {
        let mut n: c_int = 0;
        unsafe { __boring_hip_check(__boring_hip_ffi::hipGetDeviceCount(&mut n))?; }
        Ok(n)
    }

    fn make_current(&self) -> Result<(), HipError> {
        unsafe { __boring_hip_check(__boring_hip_ffi::hipSetDevice(self.ordinal)) }
    }

    fn default_stream(self: &Arc<Self>) -> Arc<HipStream> {
        self.new_stream().expect("hip: failed to create default stream")
    }

    fn new_stream(self: &Arc<Self>) -> Result<Arc<HipStream>, HipError> {
        self.new_stream_with_priority(0)
    }

    fn new_stream_with_priority(self: &Arc<Self>, priority: i32) -> Result<Arc<HipStream>, HipError> {
        self.make_current()?;
        let mut raw: __boring_hip_ffi::hipStream_t = std::ptr::null_mut();
        unsafe {
            __boring_hip_check(__boring_hip_ffi::hipStreamCreateWithPriority(&mut raw, 0, priority))?;
        }
        Ok(Arc::new(HipStream {
            raw,
            _ctx: Arc::clone(self),
            pool: std::sync::Mutex::new(HipStreamPool {
                buckets: std::collections::HashMap::new(),
                total_bytes: 0,
            }),
        }))
    }

    fn load_module(self: &Arc<Self>, image: &[u8]) -> Result<Arc<HipModule>, HipError> {
        self.make_current()?;
        let mut raw: __boring_hip_ffi::hipModule_t = std::ptr::null_mut();
        unsafe {
            __boring_hip_check(__boring_hip_ffi::hipModuleLoadData(&mut raw, image.as_ptr() as *const c_void))?;
        }
        Ok(Arc::new(HipModule { raw, _ctx: Arc::clone(self) }))
    }

    fn ordinal(&self) -> usize { self.ordinal as usize }

    fn name(&self) -> Result<String, HipError> {
        self.make_current()?;
        let mut buf = [0u8; 256];
        unsafe {
            __boring_hip_check(__boring_hip_ffi::hipDeviceGetName(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, self.ordinal))?;
            Ok(CStr::from_ptr(buf.as_ptr() as *const c_char).to_string_lossy().into_owned())
        }
    }

    fn total_mem(&self) -> Result<usize, HipError> {
        self.make_current()?;
        let mut bytes: usize = 0;
        unsafe { __boring_hip_check(__boring_hip_ffi::hipDeviceTotalMem(&mut bytes, self.ordinal))?; }
        Ok(bytes)
    }

    fn mem_get_info(&self) -> Result<(usize, usize), HipError> {
        self.make_current()?;
        let (mut free, mut total) = (0usize, 0usize);
        unsafe { __boring_hip_check(__boring_hip_ffi::hipMemGetInfo(&mut free, &mut total))?; }
        Ok((free, total))
    }

    fn compute_capability(&self) -> Result<(i32, i32), HipError> {
        self.make_current()?;
        let (mut major, mut minor): (c_int, c_int) = (0, 0);
        unsafe { __boring_hip_check(__boring_hip_ffi::hipDeviceComputeCapability(&mut major, &mut minor, self.ordinal))?; }
        Ok((major as i32, minor as i32))
    }

    // `hipDeviceAttribute_t`'s numeric values are NOT guaranteed ABI-stable
    // across ROCm releases (unlike the dedicated queries above, which are
    // real, stable HIP API entry points on their own) -- rather than hardcode
    // an attribute ID that could silently mean something else on a different
    // ROCm version, the three IDs below are read at *build time* from
    // whatever ROCm headers are actually installed on this machine (see
    // build.rs's `probe_hip_device_attributes`, generating
    // `OUT_DIR/boring_hip_attrs.rs`). If that probe couldn't run, the
    // constants fall back to -1 and `get_attribute` reports a clear error
    // instead of querying with a nonsense attribute ID.
    fn warp_size(&self) -> Result<i32, HipError> {
        self.get_attribute(BORING_HIP_ATTR_WARP_SIZE, "warp_size")
    }
    fn max_threads(&self) -> Result<i32, HipError> {
        self.get_attribute(BORING_HIP_ATTR_MAX_THREADS_PER_BLOCK, "max_threads")
    }
    fn max_shared_mem(&self) -> Result<i32, HipError> {
        self.get_attribute(BORING_HIP_ATTR_SHARED_MEM_PER_BLOCK, "max_shared_mem")
    }
    fn multiprocessor_count(&self) -> Result<i32, HipError> {
        self.get_attribute(BORING_HIP_ATTR_MULTIPROCESSOR_COUNT, "multiprocessor_count")
    }

    fn get_attribute(&self, attr: i32, name: &str) -> Result<i32, HipError> {
        if attr < 0 {
            return Err(HipError { code: -1, message: format!(
                "{name}() is not supported: this project was built without a usable ROCm/HIP \
                 toolchain header (hip/hip_runtime_api.h) to probe -- rebuild with a valid ROCm \
                 install, or query via rocminfo"
            ) });
        }
        self.make_current()?;
        let mut val: c_int = 0;
        unsafe { __boring_hip_check(__boring_hip_ffi::hipDeviceGetAttribute(&mut val, attr, self.ordinal))?; }
        Ok(val as i32)
    }
}

struct HipStreamPool {
    buckets: std::collections::HashMap<usize, Vec<*mut c_void>>,
    total_bytes: usize,
}
// Raw HIP device pointers in the pool are thread-safe to transfer/free across threads.
unsafe impl Send for HipStreamPool {}

struct HipStream {
    raw: __boring_hip_ffi::hipStream_t,
    _ctx: Arc<HipContext>,
    pool: std::sync::Mutex<HipStreamPool>,
}
unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl Drop for HipStream {
    fn drop(&mut self) {
        if let Ok(mut pool) = self.pool.lock() {
            for (_, ptrs) in pool.buckets.drain() {
                for ptr in ptrs {
                    unsafe { let _ = __boring_hip_ffi::hipFree(ptr); }
                }
            }
            pool.total_bytes = 0;
        }
    }
}

impl HipStream {
    fn pool_bucket_bytes(byte_len: usize) -> usize {
        let n = byte_len.max(256);
        if n <= 65536 {
            n.next_power_of_two()
        } else {
            (n + 4095) & !4095
        }
    }

    fn alloc_raw(&self, byte_len: usize) -> Result<(*mut c_void, usize), HipError> {
        let bucket = Self::pool_bucket_bytes(byte_len);
        if let Ok(mut pool) = self.pool.lock() {
            if let Some(vec) = pool.buckets.get_mut(&bucket) {
                if let Some(ptr) = vec.pop() {
                    pool.total_bytes = pool.total_bytes.saturating_sub(bucket);
                    return Ok((ptr, bucket));
                }
            }
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let code = unsafe { __boring_hip_ffi::hipMalloc(&mut ptr, bucket) };
        if code != 0 {
            // Reclaim all cached buffers and retry once before failing with OOM.
            if let Ok(mut pool) = self.pool.lock() {
                for (_, ptrs) in pool.buckets.drain() {
                    for cached in ptrs {
                        unsafe { let _ = __boring_hip_ffi::hipFree(cached); }
                    }
                }
                pool.total_bytes = 0;
            }
            unsafe { __boring_hip_check(__boring_hip_ffi::hipMalloc(&mut ptr, bucket))?; }
        }
        Ok((ptr, bucket))
    }

    fn recycle_raw(&self, ptr: *mut c_void, bucket: usize) {
        const MAX_POOL_BYTES: usize = 512 * 1024 * 1024;
        const MAX_BUCKET_LEN: usize = 64;
        if let Ok(mut pool) = self.pool.lock() {
            if pool.total_bytes + bucket <= MAX_POOL_BYTES {
                let vec = pool.buckets.entry(bucket).or_default();
                if vec.len() < MAX_BUCKET_LEN {
                    vec.push(ptr);
                    pool.total_bytes += bucket;
                    return;
                }
            }
        }
        unsafe { let _ = __boring_hip_ffi::hipFree(ptr); }
    }

    fn synchronize(&self) -> Result<(), HipError> {
        unsafe { __boring_hip_check(__boring_hip_ffi::hipStreamSynchronize(self.raw)) }
    }

    /// GPU-side ordering: makes every future op on `self` wait for everything
    /// already enqueued on `other`, without a CPU-blocking sync.
    fn join(&self, other: &Arc<HipStream>) -> Result<(), HipError> {
        unsafe {
            let mut event: __boring_hip_ffi::hipEvent_t = std::ptr::null_mut();
            __boring_hip_check(__boring_hip_ffi::hipEventCreate(&mut event))?;
            __boring_hip_check(__boring_hip_ffi::hipEventRecord(event, other.raw))?;
            __boring_hip_check(__boring_hip_ffi::hipStreamWaitEvent(self.raw, event, 0))?;
            __boring_hip_check(__boring_hip_ffi::hipEventDestroy(event))?;
        }
        Ok(())
    }

    fn alloc_zeros<T>(self: &Arc<Self>, len: usize) -> Result<DeviceBuffer<T>, HipError> {
        let byte_len = len * std::mem::size_of::<T>();
        let (ptr, alloc_bytes) = self.alloc_raw(byte_len)?;
        if byte_len > 0 {
            unsafe {
                __boring_hip_check(__boring_hip_ffi::hipMemsetD8Async(ptr, 0, byte_len, self.raw))?;
            }
        }
        Ok(DeviceBuffer { ptr, len, alloc_bytes, stream: Arc::clone(self), _marker: PhantomData })
    }

    fn clone_htod<T: Copy>(self: &Arc<Self>, src: &[T]) -> Result<DeviceBuffer<T>, HipError> {
        let byte_len = src.len() * std::mem::size_of::<T>();
        let (ptr, alloc_bytes) = self.alloc_raw(byte_len)?;
        if byte_len > 0 {
            unsafe {
                __boring_hip_check(__boring_hip_ffi::hipMemcpyHtoDAsync(ptr, src.as_ptr() as *const c_void, byte_len, self.raw))?;
            }
        }
        Ok(DeviceBuffer { ptr, len: src.len(), alloc_bytes, stream: Arc::clone(self), _marker: PhantomData })
    }

    fn clone_dtoh<T: Copy + Default>(&self, buf: &DeviceBuffer<T>) -> Result<Vec<T>, HipError> {
        let mut out = vec![T::default(); buf.len];
        let byte_len = buf.len * std::mem::size_of::<T>();
        unsafe {
            __boring_hip_check(__boring_hip_ffi::hipMemcpyDtoHAsync(out.as_mut_ptr() as *mut c_void, buf.ptr, byte_len, self.raw))?;
        }
        Ok(out)
    }

    /// Elements `begin..end` of `buf` (clamped to its length), copied to the CPU.
    fn clone_dtoh_range<T: Copy + Default>(&self, buf: &DeviceBuffer<T>, begin: usize, end: usize) -> Result<Vec<T>, HipError> {
        let end = end.min(buf.len);
        let begin = begin.min(end);
        let mut out = vec![T::default(); end - begin];
        let byte_len = (end - begin) * std::mem::size_of::<T>();
        if byte_len > 0 {
            unsafe {
                let source = (buf.ptr as *mut u8).add(begin * std::mem::size_of::<T>()) as *mut c_void;
                __boring_hip_check(__boring_hip_ffi::hipMemcpyDtoHAsync(out.as_mut_ptr() as *mut c_void, source, byte_len, self.raw))?;
            }
        }
        Ok(out)
    }

    fn launch_builder<'a>(&'a self, func: &'a HipFunction) -> LaunchBuilder<'a> {
        LaunchBuilder { func, stream: self, ptrs: Vec::new() }
    }
}

struct HipModule { raw: __boring_hip_ffi::hipModule_t, _ctx: Arc<HipContext> }
unsafe impl Send for HipModule {}
unsafe impl Sync for HipModule {}

impl HipModule {
    fn load_function(&self, name: &str) -> Result<HipFunction, HipError> {
        let cname = CString::new(name).expect("kernel name contains a NUL byte");
        let mut raw: __boring_hip_ffi::hipFunction_t = std::ptr::null_mut();
        unsafe {
            __boring_hip_check(__boring_hip_ffi::hipModuleGetFunction(&mut raw, self.raw, cname.as_ptr()))?;
        }
        Ok(HipFunction { raw })
    }

    /// Upload `data` to a `__constant__`-declared global symbol named `name` in
    /// this module -- one call replacing cudarc's get_global/transmute_mut/
    /// memcpy_htod dance, since this backend controls both sides of the FFI.
    fn upload_constant<T: Copy>(&self, stream: &Arc<HipStream>, name: &str, data: &[T]) -> Result<(), HipError> {
        let cname = CString::new(name).expect("global symbol name contains a NUL byte");
        let mut dptr: __boring_hip_ffi::hipDeviceptr_t = std::ptr::null_mut();
        let mut size: usize = 0;
        unsafe {
            __boring_hip_check(__boring_hip_ffi::hipModuleGetGlobal(&mut dptr, &mut size, self.raw, cname.as_ptr()))?;
            let byte_len = data.len() * std::mem::size_of::<T>();
            __boring_hip_check(__boring_hip_ffi::hipMemcpyHtoDAsync(dptr, data.as_ptr() as *const c_void, byte_len, stream.raw))?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct HipFunction { raw: __boring_hip_ffi::hipFunction_t }
unsafe impl Send for HipFunction {}
unsafe impl Sync for HipFunction {}

pub struct DeviceBuffer<T> {
    ptr: *mut c_void,
    len: usize,
    alloc_bytes: usize,
    stream: Arc<HipStream>,
    _marker: PhantomData<T>,
}
unsafe impl<T> Send for DeviceBuffer<T> {}
unsafe impl<T> Sync for DeviceBuffer<T> {}

impl<T> DeviceBuffer<T> {
    #[allow(dead_code)]
    fn len(&self) -> usize { self.len }

    /// A device-to-device copy that reports a failure instead of panicking (`Clone` asserts).
    /// Waits for the copy, so the new buffer is complete whichever stream uses it next.
    #[allow(dead_code)]
    fn try_clone(&self) -> Result<DeviceBuffer<T>, HipError> {
        let byte_len = self.len * std::mem::size_of::<T>();
        let (ptr, alloc_bytes) = self.stream.alloc_raw(byte_len)?;
        let copied = DeviceBuffer { ptr, len: self.len, alloc_bytes, stream: Arc::clone(&self.stream), _marker: PhantomData };
        if byte_len > 0 {
            unsafe {
                __boring_hip_check(__boring_hip_ffi::hipMemcpyDtoDAsync(copied.ptr, self.ptr, byte_len, self.stream.raw))?;
            }
        }
        self.stream.synchronize()?;
        Ok(copied)
    }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            self.stream.recycle_raw(self.ptr, self.alloc_bytes);
        }
    }
}

// Device-to-device copy -- a correctness-preserving fallback for the rare case
// something needs the same resident value twice, not the common path (every
// real call site here moves a DeviceBuffer instead of cloning it).
impl<T> Clone for DeviceBuffer<T> {
    fn clone(&self) -> Self {
        let byte_len = self.len * std::mem::size_of::<T>();
        let (ptr, alloc_bytes) = self.stream.alloc_raw(byte_len).expect("hip: device buffer clone (alloc) failed");
        if byte_len > 0 {
            unsafe {
                let code = __boring_hip_ffi::hipMemcpyDtoDAsync(ptr, self.ptr, byte_len, self.stream.raw);
                assert_eq!(code, 0, "hip: device buffer clone (hipMemcpyDtoD) failed: {}", HipError::from_code(code));
            }
        }
        DeviceBuffer { ptr, len: self.len, alloc_bytes, stream: Arc::clone(&self.stream), _marker: PhantomData }
    }
}

/// Per-kernel-parameter value that can be pushed onto a `LaunchBuilder` --
/// implemented for `&mut DeviceBuffer<T>` (pushes a pointer to the device
/// pointer itself, matching what a `T*` kernel parameter expects) and for
/// `&scalar` (pushes a pointer to the scalar's own storage). Both are valid
/// only for the duration of the enclosing `hipModuleLaunchKernel` call, which
/// happens synchronously inside `LaunchBuilder::launch` while the borrows are
/// still alive -- see that method's safety doc.
trait BoringLaunchArg { fn boring_kernel_ptr(self) -> *mut c_void; }

impl<'a, T> BoringLaunchArg for &'a DeviceBuffer<T> {
    fn boring_kernel_ptr(self) -> *mut c_void {
        &self.ptr as *const *mut c_void as *mut c_void
    }
}

impl<'a, T> BoringLaunchArg for &'a mut DeviceBuffer<T> {
    fn boring_kernel_ptr(self) -> *mut c_void {
        &mut self.ptr as *mut *mut c_void as *mut c_void
    }
}

macro_rules! boring_impl_scalar_kernel_arg {
    ($($t:ty),*) => { $(
        impl<'a> BoringLaunchArg for &'a $t {
            fn boring_kernel_ptr(self) -> *mut c_void { self as *const $t as *mut c_void }
        }
    )* };
}
boring_impl_scalar_kernel_arg!(i8, u8, i16, u16, i32, u32, i64, u64, isize, usize, f32, f64, bool);

// `Dimension` (boring's built-in 2-D kernel-size type, see `DIMENSION_STRUCT_RUST`
// below) is a `#[repr(C)] Copy` struct passed by value as a kernel parameter --
// same by-address treatment as the scalar impls above.
impl<'a> BoringLaunchArg for &'a Dimension {
    fn boring_kernel_ptr(self) -> *mut c_void { self as *const Dimension as *mut c_void }
}

struct LaunchConfig { block_dim: (u32, u32, u32), grid_dim: (u32, u32, u32), shared_mem_bytes: u32 }

struct LaunchBuilder<'a> { func: &'a HipFunction, stream: &'a HipStream, ptrs: Vec<*mut c_void> }

impl<'a> LaunchBuilder<'a> {
    fn arg<A: BoringLaunchArg>(&mut self, a: A) -> &mut Self {
        self.ptrs.push(a.boring_kernel_ptr());
        self
    }

    /// # Safety
    /// Every pointer pushed via `.arg(...)` must stay valid (the borrowed
    /// field it points into must not move/drop) until this call returns --
    /// true for every call site this backend generates, since the launcher is
    /// built and consumed within the same `__boring_launch` call, borrowing
    /// `self`'s own fields directly.
    unsafe fn launch(&mut self, cfg: LaunchConfig) -> Result<(), HipError> {
        unsafe {
            __boring_hip_check(__boring_hip_ffi::hipModuleLaunchKernel(
                self.func.raw,
                cfg.grid_dim.0, cfg.grid_dim.1, cfg.grid_dim.2,
                cfg.block_dim.0, cfg.block_dim.1, cfg.block_dim.2,
                cfg.shared_mem_bytes,
                self.stream.raw,
                self.ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            ))
        }
    }
}

// Each handle owns the HIP stream its kernel was launched on, so `.wait`
// synchronizes only that stream (not the whole device). `after = [..]`
// dependencies are wired GPU-side via stream ordering (`HipStream::join`), no
// CPU sync.
#[must_use = "a KernelHandle must be waited on (.wait/.inner) or the launch may not be synchronized"]
struct KernelHandle<T> { inner: T, stream: Arc<HipStream> }
impl<T> KernelHandle<T> {
    fn wait(self) -> Result<T, Box<dyn std::error::Error + Send + Sync>> {
        self.stream.synchronize()?;
        Ok(self.inner)
    }
    fn done(&self) -> bool { true }
}
"#;

impl HostEmitter {
    /// Everything below `ROCM_HOST_PRELUDE`'s hand-rolled FFI/wrapper layer:
    /// `BoringKernelArg`, the GPU-context statics, `boring_gpu_init`/`_ctx`/`_ctx_n`,
    /// the shared-stream cache, and boring's built-in `Dimension` type. Split
    /// out of the constant above only because `Dimension`'s definition is
    /// shared verbatim with `cuda`/`metal` via `helpers::DIMENSION_STRUCT_RUST`.
    fn emit_prelude(&mut self, kernel_names: &[String]) {
        self.line("fn set_gpu_batch_limit(_limit: isize) {}");
        self.blank();
        self.line(ROCM_HOST_PRELUDE);
        self.blank();
        if self.rocblas {
            self.line(ROCBLAS_PRELUDE);
            self.blank();
        }
        self.line(crate::transpiler::helpers::DIMENSION_STRUCT_RUST);
        self.blank();

        self.line("static BORING_CTX: OnceLock<Arc<HipContext>> = OnceLock::new();");
        self.line("static BORING_MODULE: OnceLock<Arc<HipModule>> = OnceLock::new();");
        self.blank();
        self.line("fn boring_gpu_ctx() -> Arc<HipContext> {");
        self.indent += 1;
        self.line("Arc::clone(BORING_CTX.get().expect(\"boring_gpu_init() not called\"))");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("fn boring_gpu_init() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {");
        self.indent += 1;
        self.line("let ctx = HipContext::new(0)?;");
        if self.rocblas {
            self.line("if let Some(arch) = __boring_hip_gcn_arch_name(0) {");
            self.indent += 1;
            self.line("let base = __boring_hip_arch_base(&arch);");
            self.line("if !__boring_rocblas_tensile_available(base) {");
            self.indent += 1;
            self.line("return Err(format!(\"[tensor.matmul] algorithm = \\\"rocblas\\\" is set, but no matching rocBLAS/hipBLASLt kernel library was found for this GPU's architecture ({arch}); rocBLAS aborts the whole process (not a catchable error) on an unmatched architecture, and silently falls back to the scalar kernel on every call when hipBLASLt is the mismatch instead, so this is checked upfront either way. Remove that option from boring.toml to use the portable kernels instead, which run on every architecture.\").into());");
            self.indent -= 1;
            self.line("}");
            self.indent -= 1;
            self.line("}");
        }
        self.line("let module = ctx.load_module(BORING_HIP_CO)?;");
        self.line("let _ = BORING_CTX.set(ctx);");
        self.line("let _ = BORING_MODULE.set(module);");
        self.line("Ok(())");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // See `cuda::host`'s identical `BoringKernelArg` contract. Returned kernel
        // buffers remain resident across functions; read-only consumers retain
        // the Arc while mutable consumers receive independent storage.
        self.line("#[allow(dead_code)]");
        self.line("pub enum BoringKernelArg<T> {");
        self.indent += 1;
        self.line("Resident(Arc<DeviceBuffer<T>>, usize),");
        self.line("Host(Vec<T>),");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("impl<T: std::fmt::Debug> std::fmt::Debug for BoringKernelArg<T> { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { match self { BoringKernelArg::Resident(_, n) => f.debug_tuple(\"Resident\").field(n).finish(), BoringKernelArg::Host(v) => f.debug_tuple(\"Host\").field(v).finish() } } }");
        self.line("impl<T: PartialEq> PartialEq for BoringKernelArg<T> { fn eq(&self, other: &Self) -> bool { match (self, other) { (BoringKernelArg::Resident(a, an), BoringKernelArg::Resident(b, bn)) => Arc::ptr_eq(a, b) && an == bn, (BoringKernelArg::Host(a), BoringKernelArg::Host(b)) => a == b, _ => false } } }");
        self.blank();
        self.line("#[allow(dead_code)]");
        self.line("impl<T: Clone> Clone for BoringKernelArg<T> {");
        self.indent += 1;
        self.line("fn clone(&self) -> Self {");
        self.indent += 1;
        self.line("match self {");
        self.indent += 1;
        self.line("BoringKernelArg::Resident(b, n) => BoringKernelArg::Resident(b.clone(), *n),");
        self.line("BoringKernelArg::Host(v) => BoringKernelArg::Host(v.clone()),");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("#[allow(dead_code)]");
        self.line("impl<T> BoringKernelArg<T> {");
        self.indent += 1;
        self.line("fn len(&self) -> usize {");
        self.indent += 1;
        self.line("match self { BoringKernelArg::Resident(_, len) => *len, BoringKernelArg::Host(v) => v.len() }");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Element access for a local that stays in the `Host` variant for its whole
        // lifetime in host code (e.g. element-by-element initialisation of a `'kernel'unified`
        // local before its first kernel dispatch) — a plain `a[i]`/`a[i] = v` on the variable
        // itself, not through a `with` block. A `Resident` buffer has no host-side slice to
        // borrow from, so indexing it directly panics -- `with` is the only sanctioned way to
        // read/write a buffer that may already be GPU-resident.
        self.line("#[allow(dead_code)]");
        self.line("impl<T> std::ops::Index<usize> for BoringKernelArg<T> {");
        self.indent += 1;
        self.line("type Output = T;");
        self.line("fn index(&self, i: usize) -> &T {");
        self.indent += 1;
        self.line("match self { BoringKernelArg::Resident(..) => panic!(\"BoringKernelArg: cannot index a GPU-resident buffer directly; use `with` instead\"), BoringKernelArg::Host(v) => &v[i] }");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("#[allow(dead_code)]");
        self.line("impl<T> std::ops::IndexMut<usize> for BoringKernelArg<T> {");
        self.indent += 1;
        self.line("fn index_mut(&mut self, i: usize) -> &mut T {");
        self.indent += 1;
        self.line("match self { BoringKernelArg::Resident(..) => panic!(\"BoringKernelArg: cannot index a GPU-resident buffer directly; use `with` instead\"), BoringKernelArg::Host(v) => &mut v[i] }");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("#[allow(dead_code)] fn __boring_gpu_device() -> Arc<HipContext> { boring_gpu_ctx() }");
        self.line("#[allow(dead_code)] fn __boring_gpu_queue() -> Arc<HipContext> { boring_gpu_ctx() }");
        self.line("#[allow(dead_code)] fn __boring_last_choice(_kernel: &str) -> std::sync::Arc<str> { \"rocm\".into() }");
        self.out.push_str(&crate::transpiler::unified::single_backends_fn_with(
            "rocm", "gpu", "\"discrete\"",
            "let __ctx = boring_gpu_ctx(); let __dev = __ctx.name().unwrap_or_else(|_| \"rocm\".into()); let __warp = __ctx.warp_size().unwrap_or(64) as isize; let __max_t = __ctx.max_threads().unwrap_or(1024) as isize; let __max_s = __ctx.max_shared_mem().unwrap_or(0) as isize; let __cu = __ctx.multiprocessor_count().unwrap_or(0) as isize; ",
            crate::transpiler::unified::SingleBackendCaps {
                device: "__dev",
                vendor: "\"amd\"",
                total_mem: "0",
                warp_size: "__warp",
                simd_lanes: "0",
                simd_isa: "\"\"",
                cpu_threads: "0",
                max_threads: "__max_t",
                max_shared_mem: "__max_s",
                compute_units: "__cu",
                compute_capability_major: "0",
                compute_capability_minor: "0",
                has_f16: "true",
                has_f64: "true",
                has_i64: "true",
                has_subgroups: "true",
                has_unified_memory: "false",
            },
        ));
        self.line("#[allow(dead_code)]");
        self.line("fn __boring_gpu_copy_d2h<T: Copy + Default>(device: &Arc<HipContext>, _queue: &Arc<HipContext>, buf: &DeviceBuffer<T>) -> Vec<T> {");
        self.indent += 1;
        self.line("let stream = boring_new_stream_with_priority(device, 0).expect(\"hip: failed to get shared stream for D2H copy\");");
        self.line("let v = stream.clone_dtoh(buf).expect(\"hip: D2H copy failed\");");
        self.line("stream.synchronize().expect(\"hip: stream sync failed after D2H copy\");");
        self.line("v");
        self.indent -= 1;
        self.line("}");
        self.line("#[allow(dead_code)]");
        self.line("fn __boring_gpu_copy_h2d<T>(_device: &Arc<HipContext>, _queue: &Arc<HipContext>, _src: &[u8], _dst: &DeviceBuffer<T>) {");
        self.indent += 1;
        self.line("unreachable!(\"rocm backend never constructs a host-to-device upload through this path -- kernel-constructor call sites upload directly\")");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Stream priority helper -- see `cuda::host`'s identical
        // `boring_new_stream_with_priority` doc for why one persistent,
        // FIFO-ordered stream per priority is cached instead of forking a
        // fresh one on every dispatch.
        self.line("thread_local! {");
        self.indent += 1;
        self.line("static __BORING_HIP_STREAMS: std::cell::RefCell<std::collections::HashMap<i32, Arc<HipStream>>> = std::cell::RefCell::new(std::collections::HashMap::new());");
        self.indent -= 1;
        self.line("}");
        self.line("fn boring_new_stream_with_priority(ctx: &Arc<HipContext>, priority: i32) -> Result<Arc<HipStream>, Box<dyn std::error::Error + Send + Sync>> {");
        self.indent += 1;
        self.line("if let Some(s) = __BORING_HIP_STREAMS.with(|c| c.borrow().get(&priority).cloned()) {");
        self.indent += 1;
        self.line("return Ok(s);");
        self.indent -= 1;
        self.line("}");
        self.line("let s = ctx.new_stream_with_priority(priority)?;");
        self.line("__BORING_HIP_STREAMS.with(|c| c.borrow_mut().insert(priority, Arc::clone(&s)));");
        self.line("Ok(s)");
        self.indent -= 1;
        self.line("}");
        let _ = kernel_names; // used by caller for code-object loading

        if self.screen_var.is_some() {
            self.emit_screen_prelude();
        }
    }
}

struct HostEmitter {
    out: String,
    indent: usize,
    /// Opt-in `[tensor.matmul] algorithm = "rocblas"`: native tensor kernels try rocBLAS SGEMM first.
    rocblas: bool,
    /// Names of all `kernel` structs — used to translate `Scale(args)` → `Scale::new(...)`.
    kernel_names: std::collections::HashSet<String>,
    /// Kernel struct declarations indexed by name — for field type lookup at readback sites.
    kernel_decls: std::collections::HashMap<String, KernelDecl>,
    /// Tracks which local variables hold a kernel struct instance and which type.
    /// Used to emit `k.read_buf()?` instead of `k.buf` for device-side fields.
    var_kernel_type: std::collections::HashMap<String, String>,
    /// Local variables (by name, unscoped) whose declared type or initializer is a
    /// `{K=V}` dict literal/type — used so `d[key]`/`d[key] = v` emit `HashMap`
    /// `.get(&key).cloned()`/`.insert(key, v)` instead of Vec-style `[key as usize]`
    /// indexing (see `is_dict_obj`).
    dict_vars: std::collections::HashSet<String>,
    /// `'actor` collections / handles (`track_actor_var`).
    actor_coll_vars: std::collections::HashSet<String>,
    actor_vars: std::collections::HashSet<String>,
    /// Struct field names (flat, not namespaced by struct — this emitter has no
    /// per-struct-type field resolution) declared with a `{K=V}` dict type, so
    /// `self.field[key]`/`self.field[key] = v` get the same HashMap treatment as
    /// `dict_vars`. Populated once from every `Item::Struct` in the program.
    dict_fields: std::collections::HashSet<String>,
    /// Local variable names (by name, unscoped) whose declared type or initializer
    /// marks them as `string` -- used so `s[i]`/`s[a..<b]` emit char-safe
    /// `.chars().nth(...)`/`.chars().skip().take().collect::<String>()` access
    /// instead of Vec-style `s[i as usize]`/`s[a..b].to_vec()` indexing, which
    /// doesn't compile at all against Rust's `str`/`String` (no `Index<usize>`,
    /// no `.to_vec()`). Same scope limitation as `dict_vars` (Stmt::Let only, no
    /// function-parameter tracking) -- see `track_string_var`/`is_str_obj`.
    string_vars: std::collections::HashSet<String>,
    /// Struct field names (flat, not namespaced by struct) declared with a
    /// `string` type, so `self.field[i]`/`obj.field[i]` get the same char-safe
    /// treatment as `string_vars`. Populated once from every `Item::Struct`,
    /// mirrors `dict_fields`.
    string_fields: std::collections::HashSet<String>,
    /// Names of every free (non-method) `throws` function — used so a call to one
    /// of them, from inside another `throws` function, gets `?` appended (see
    /// `in_throws`). Does NOT cover `throws` struct methods (`self.foo()` chains) —
    /// resolving a method call's receiver type well enough to know whether it
    /// throws is not implemented here; see `cuda::host`'s identical doc comment.
    fn_throws: std::collections::HashSet<String>,
    /// True while emitting the body of a `throws` function — gates both `return
    /// Err(...)` for `Stmt::Throw`/`Stmt::Guard` and `?`-suffixing calls to other
    /// `fn_throws` functions.
    in_throws: bool,
    /// Variant name → owning enum type name (e.g. `"Tiny" -> "ModelSize"`), for
    /// rendering a bare `Pattern::Variant` match pattern as Rust's required
    /// path-qualified `EnumName::Variant` — flat/unscoped like `dict_fields`.
    /// Populated once from every `Item::Enum`.
    variant_to_enum: std::collections::HashMap<String, String>,
    /// Free function name → per-parameter "does this position need `&`?" flags,
    /// per boring's by-ref contract (`CLAUDE.md`: "Structs, enums, arrays, dicts,
    /// sets — always passed by reference"). Populated once from every `Item::Fn`
    /// in the whole (unfiltered) program — this backend only emits BODIES for
    /// kernel-touching functions now (see `rocm::transpile_rocm`'s doc comment),
    /// but every call site, in either emitter, must agree on every function's
    /// signature for cross-calls between the two to type-check.
    fn_ref_params: std::collections::HashMap<String, Vec<bool>>,
    /// Free function name → per-parameter "does this ref need `&mut` rather than plain
    /// `&`?" flags (`Type::grants_mut`, e.g. `mut [uint8]`/`File& mut`) — only meaningful
    /// where the matching `fn_ref_params` flag is also true. Same whole-program population
    /// and cross-emitter-agreement rationale as `fn_ref_params` above.
    fn_mut_params: std::collections::HashMap<String, Vec<bool>>,
    /// The general pass's own code (signatures of the ordinary functions a loop body may call).
    general_code_text: String,
    /// The general pipeline's own Rust type for a Boring `string` (`"std::rc::Rc<str>"`
    /// single-threaded, `"std::sync::Arc<str>"` multi — detected from `general_code`,
    /// see `emit_program`'s doc). Used for a `string`-typed PARAMETER specifically
    /// (`emit_fn`), so a call between this emitter and the general-pipeline splice
    /// agrees on the type either way (`rust_type(Type::Str)` stays plain `String` for
    /// every other use -- locals, fields, a `File.create`/`File.open` argument, etc.,
    /// where an owned, directly-`AsRef<Path>`-capable string is simpler). Ported from
    /// `metal::host`'s identical field/doc comment.
    string_rust_type: String,
    /// Loop variables of `for k in screen.key_events:` in scope (they are `String`s here).
    event_vars: Vec<String>,
    /// Declared struct AND enum names (both, despite the field name) — a
    /// `Type::Named(n)` parameter is by-ref-worthy when `n` names either.
    struct_names: std::collections::HashSet<String>,
    /// Struct name → declared field names. Used to guard the `.length`/`.count`
    /// array-length shortcut (below, in `expr`'s `Field` case) from shadowing a
    /// real user-declared field of the same name on `self` — mirrors the fix
    /// already applied to the general/std transpiler (`emit_expr.rs`'s
    /// `emit_expr_field` / `emit_top.rs`'s `emit_expr_owned`, both of which give
    /// a real declared field priority over this builtin).
    struct_field_names: std::collections::HashMap<String, std::collections::HashSet<String>>,
    /// Struct name → declared method names. Same rationale as
    /// `struct_field_names`, but for the `.length()`/`.count()` method-call
    /// form (below, in `expr`'s `MethodCall` case).
    struct_method_names: std::collections::HashMap<String, std::collections::HashSet<String>>,
    /// The struct type of `self` while emitting the body of one of its
    /// methods (`None` at top level or inside a free function). Used with
    /// `struct_field_names`/`struct_method_names` to resolve `self.count` /
    /// `self.count()` against a real declared member before falling back to
    /// the `.len() as isize` builtin.
    self_type: Option<String>,
    /// Receiver-type resolution for the `.count`/`.length` guard (see `host_types`).
    tenv: crate::transpiler::host_types::HostTypeEnv,
    /// The CURRENTLY-being-emitted function's own by-ref-typed parameter names
    /// (reset per `emit_fn` call). A bare read of one of these (`Stmt::For`'s
    /// iterable, `ExprKind::Index`, or forwarding it as an argument to something
    /// that expects an OWNED value, e.g. a kernel constructor) needs an explicit
    /// `.clone()`/`.iter().cloned()` — indexing or iterating a `&Vec<T>` yields
    /// `&T`, not `T`.
    ref_params: std::collections::HashSet<String>,
    /// True while emitting the body of a GPU-resident-returning function (see
    /// `emit_fn`'s `resident_elem`) — gates wrapping `Stmt::Return`'s value in
    /// `BoringKernelArg::Host(...)` to match the declared `BoringKernelArg<T>` return
    /// type every general-spliced caller unconditionally expects.
    in_resident_return: bool,
    /// Per-position residency flags while emitting a function whose return type is
    /// a `Tuple` with at least one GPU-resident element (e.g. `split_qkv_gpu`'s
    /// `([float32]'kernel'unified, ..., ...)`) — the tuple analogue of
    /// `in_resident_return`/`resident_elem`, ported from `metal::host`'s identical
    /// `in_resident_tuple_return`/`try_resident_tuple_expr`.
    in_resident_tuple_return: Option<Vec<bool>>,
    /// Free function name → its `Type` when GPU-resident-returning (see
    /// `emit_fn`'s `resident_elem`). A call from one kernel-touching function
    /// to another that returns `BoringKernelArg<T>` must materialize the result —
    /// this emitter has no cross-function residency-preservation optimization
    /// of its own, unlike the general pipeline's `resident_call_vars`.
    fn_returns_resident: std::collections::HashMap<String, Type>,
    /// Tuple analogue of `fn_returns_resident` — per-position residency flags for a
    /// function whose return type is a `Tuple` with at least one resident element.
    fn_returns_resident_tuple: std::collections::HashMap<String, Vec<bool>>,
    fn_gpu_array_params: std::collections::HashMap<String, Vec<bool>>,
    /// Local variable names (current function only, reset per `emit_fn` call)
    /// bound to a call into a `fn_returns_resident` function WHOSE OWN `let`
    /// type is itself `'kernel'unified` (`s.ty.gpu_resident_qual().is_some()`) --
    /// these stay `BoringKernelArg<f64>`-typed (never unwrapped to a plain
    /// `Vec`), so a later kernel-constructor call passing one of these as an
    /// argument can share the underlying `DeviceBuffer` through an `Arc`
    /// instead of reading it back to host and re-uploading. See `Stmt::Let`'s own
    /// handling for where this is populated, and the kernel-constructor
    /// branch of `expr()`'s `Call` case for where it's consumed.
    resident_locals: std::collections::HashSet<String>,
    /// Free function name -> `&BoringKernelArg<T>` parameter flags (`transpiler::compute_gpu_borrow_params`).
    fn_gpu_borrow_params: std::collections::HashMap<String, Vec<bool>>,
    /// The function being emitted's own borrowed GPU array parameters (already references).
    borrowed_gpu_params: std::collections::HashSet<String>,
    /// One-shot flag: `Stmt::Let` sets this to `true` immediately before
    /// calling `self.expr(val)` for a call it has determined should stay
    /// `BoringKernelArg`-typed (see `resident_locals`'s doc). The `Call` arm of
    /// `expr()` takes (consumes) this flag for ITS OWN top-level call only,
    /// before recursing into argument sub-expressions, so a resident-
    /// preserving call passed as an argument to this outer call isn't
    /// incorrectly also suppressed.
    suppress_resident_materialize: bool,
    /// Top-level scalar `let`s (boring name -> rendered Rust expression),
    /// collected up front so they can be inlined wherever they're referenced
    /// inside a kernel struct's `new()`/`init()` codegen (`emit_kernel_new`/
    /// `emit_init_stmt`) -- those bodies are emitted into their own `impl`
    /// block, textually and scope-wise separate from `fn main()`, which is
    /// the only place a bare top-level `let n = ...` actually becomes a Rust
    /// local (see this backend's own `top_level_kernel_touching` handling in
    /// `emit_program`, and the general (std/wgpu-shared) pipeline's `let`-to-
    /// local folding for the non-kernel-touching-top-level case) -- so a
    /// kernel `init` referencing it (`result = [0 for ..<n]`) previously
    /// emitted a bare `n` identifier with nothing in scope to resolve it, a
    /// real E0425. Mirrors `metal::host`'s (and `cuda::host`'s, after the
    /// same fix) identical `top_level_scalars` field/fix.
    top_level_scalars: std::collections::HashMap<String, String>,
    // Top-level non-scalar bindings hoisted to module-scope statics by the general pass
    // (true = `mut` global behind a `Mutex`, false = immutable `LazyLock<Vec<T>>`);
    // see `metal::host`'s identical field.
    global_statics: std::collections::HashMap<String, bool>,
    fn_locals: std::collections::HashSet<String>,
    /// Name of the `let screen = Screen(...)` top-level binding, if any — see
    /// `detect_screen`. `None` means this is an ordinary compute-only program.
    screen_var: Option<String>,
    /// Rust expressions (already rendered, e.g. `"800"` or a top-level scalar
    /// var name) for `Screen(Dimension(w, h), ...)`'s width/height.
    screen_width_expr: String,
    screen_height_expr: String,
    /// Window title from `Screen(.., title = "...")`, defaults to `"Boring"`.
    screen_title: String,
    screen_on_demand: bool,
    /// `(name, type)` of the values `__boring_screen_setup` returns (locals of `main`).
    setup_fields: Vec<(String, String)>,
    /// True while emitting statements inside a `kernel: loop:` body that is
    /// ALSO a `Screen` render loop (see `emit_render_loop`). The winit
    /// `run_return` closure driving that loop returns `()`, not
    /// `Result<(), _>` like the rest of `fn main()` -- so a kernel dispatch
    /// (normally desugared with a trailing `?`, see
    /// `try_emit_kernel_launch_call`) must use `.expect(...)` instead while
    /// this flag is set.
    in_render_loop: bool,
}

impl HostEmitter {
    fn new(kernel_names: &[String]) -> Self {
        Self {
            out: String::new(),
            indent: 0,
            rocblas: false,
            kernel_names: kernel_names.iter().cloned().collect(),
            kernel_decls: std::collections::HashMap::new(),
            var_kernel_type: std::collections::HashMap::new(),
            dict_vars: std::collections::HashSet::new(),
            actor_coll_vars: std::collections::HashSet::new(),
            actor_vars: std::collections::HashSet::new(),
            dict_fields: std::collections::HashSet::new(),
            string_vars: std::collections::HashSet::new(),
            string_fields: std::collections::HashSet::new(),
            fn_throws: std::collections::HashSet::new(),
            in_throws: false,
            variant_to_enum: std::collections::HashMap::new(),
            fn_ref_params: std::collections::HashMap::new(),
            fn_mut_params: std::collections::HashMap::new(),
            general_code_text: String::new(),
            string_rust_type: "std::sync::Arc<str>".into(),
            event_vars: Vec::new(),
            struct_names: std::collections::HashSet::new(),
            struct_field_names: std::collections::HashMap::new(),
            struct_method_names: std::collections::HashMap::new(),
            self_type: None,
            tenv: Default::default(),
            ref_params: std::collections::HashSet::new(),
            in_resident_return: false,
            in_resident_tuple_return: None,
            fn_returns_resident: std::collections::HashMap::new(),
            fn_returns_resident_tuple: std::collections::HashMap::new(),
            fn_gpu_array_params: std::collections::HashMap::new(),
            resident_locals: std::collections::HashSet::new(),
            fn_gpu_borrow_params: std::collections::HashMap::new(),
            borrowed_gpu_params: std::collections::HashSet::new(),
            suppress_resident_materialize: false,
            top_level_scalars: std::collections::HashMap::new(),
            global_statics: std::collections::HashMap::new(),
            fn_locals: std::collections::HashSet::new(),
            screen_var: None,
            screen_width_expr: "800".into(),
            screen_height_expr: "600".into(),
            screen_title: "Boring".into(),
            screen_on_demand: false,
            setup_fields: Vec::new(),
            in_render_loop: false,
        }
    }

    // ── Screen / display support ────────────────────────────────────────────────
    //
    // ROCm/HIP has no native presentation API (no `Surface`/`MTKView`
    // equivalent), so a `Screen` program reads the `'surface` pixel buffer
    // back to the host every frame (`read_<field>()`, a D2H copy already
    // proven elsewhere in this file) and blits it into a window via
    // `softbuffer` -- pure-CPU presentation, no GPU-graphics interop. This is
    // a mechanical mirror of `cuda::host`'s identical Screen support (see its
    // own doc comment for the full rationale) — same event-loop shape (winit
    // 0.28 `run_return`), same mechanical type substitutions the rest of this
    // file already uses (`HipContext`→`CudaContext`, `DeviceBuffer<T>`→
    // `CudaSlice<T>`, etc.).
    //
    // Verified against real ROCm hardware — see `docs/rocm-backend.md`'s
    // Screen section for the machine/GPU and what was found.

    fn detect_screen(&mut self, program: &Program) {
        for item in &program.items {
            if let Item::Let(s) = item {
                if let Some(val) = &s.value {
                    if let ExprKind::Call(callee, args) = &val.kind {
                        if let ExprKind::Var(name) = &callee.kind {
                            if name == "Screen" {
                                let (w, h) = args.first()
                                    .map(|a| {
                                        if let ExprKind::Call(c2, a2) = &a.value.kind {
                                            if let ExprKind::Var(n) = &c2.kind {
                                                if n == "Dimension" {
                                                    let w = a2.first().map(|x| self.expr(&x.value)).unwrap_or_else(|| "800".into());
                                                    let h = a2.get(1).map(|x| self.expr(&x.value)).unwrap_or_else(|| "600".into());
                                                    return (w, h);
                                                }
                                            }
                                        }
                                        ("800".into(), "600".into())
                                    })
                                    .unwrap_or_else(|| ("800".into(), "600".into()));
                                let title_expr = args.iter()
                                    .find(|a| a.label.as_deref() == Some("title"))
                                    .or_else(|| args.get(1))
                                    .map(|a| self.expr(&a.value))
                                    .unwrap_or_else(|| "\"Boring\"".into());
                                let title_str = if title_expr.starts_with('"') && title_expr.ends_with('"') {
                                    title_expr[1..title_expr.len()-1].to_string()
                                } else {
                                    "Boring".to_string()
                                };
                                self.screen_var = Some(s.name.clone());
                                self.screen_width_expr = w;
                                self.screen_height_expr = h;
                                self.screen_title = title_str;
                                self.screen_on_demand = args.iter().any(|a| a.label.as_deref() == Some("redraw")
                                    && matches!(&a.value.kind, ExprKind::Str(v) if v == "demand"));
                                return;
                            }
                        }
                    }
                }
            }
        }
    }

    fn emit_screen_prelude(&mut self) {
        self.blank();
        // Blit the host-side pixel readback into the window's softbuffer
        // surface. softbuffer's pixel format (`0RGB`, top byte ignored) is
        // bit-compatible with Boring's documented `0xAARRGGBB` packing (see
        // `docs/gpu-display.md`) -- the alpha byte is simply ignored, so no
        // per-pixel conversion is needed here.
        self.line("fn boring_screen_present(");
        self.indent += 1;
        // softbuffer 0.3's `Surface` is NOT generic over the window/display
        // handle type (unlike softbuffer 0.4, used by the wgpu backend) --
        // confirmed against the real crate via a real ROCm hardware build
        // (see `docs/rocm-backend.md`'s Screen section).
        self.line("surface: &mut softbuffer::Surface,");
        self.line("pixels: &[u32],");
        self.line("width: u32,");
        self.line("height: u32,");
        self.indent -= 1;
        self.line(") {");
        self.indent += 1;
        // The surface follows the presented buffer (it changes when the program reallocates its
        // kernel after a window resize).
        self.line("if let (Some(w), Some(h)) = (std::num::NonZeroU32::new(width), std::num::NonZeroU32::new(height)) { let _ = surface.resize(w, h); }");
        self.line("let mut buf = match surface.buffer_mut() { Ok(b) => b, Err(_) => return };");
        self.line("let n = ((width as usize) * (height as usize)).min(pixels.len()).min(buf.len());");
        self.line("buf[..n].copy_from_slice(&pixels[..n]);");
        self.line("let _ = buf.present();");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Same key table as the Metal/CUDA backends' identical helper --
        // keeps `screen.key(...)` string literals meaning the same thing
        // across every backend.
        for chunk in [crate::transpiler::screen_input::INPUT_RUNTIME, crate::transpiler::screen_input::KEY_NAMES_WINIT_028] {
            for l in chunk.lines() { self.line(l); }
        }
        self.line("fn boring_key_str(key: winit::event::VirtualKeyCode) -> String { __boring_vk_name(key) }");
    }

    fn emit_screen_setup(&mut self) {
        let w = self.screen_width_expr.clone();
        let h = self.screen_height_expr.clone();
        let title = self.screen_title.clone();
        self.line("use winit::platform::run_return::EventLoopExtRunReturn;");
        self.line("let mut boring_event_loop = winit::event_loop::EventLoop::new();");
        self.line("let boring_window = winit::window::WindowBuilder::new()");
        self.indent += 1;
        self.line(&format!(".with_title(\"{}\")", title));
        // `PhysicalSize`, not `LogicalSize` -- see `cuda::host`'s identical
        // comment (found via real ROCm hardware testing on a >100%-scaled
        // display: `LogicalSize` gets DPI-scaled into a different physical
        // window/surface size than softbuffer's buffer, which must match the
        // real surface's physical pixel dimensions exactly -- only the top
        // strip of the window painted, the rest black. `PhysicalSize` is
        // exactly `width x height` regardless of DPI.
        self.line(&format!(".with_inner_size(winit::dpi::PhysicalSize::new({w} as u32, {h} as u32))"));
        self.line(".build(&boring_event_loop)?;");
        self.indent -= 1;
        // softbuffer 0.3's `Context::new`/`Surface::new` are `unsafe fn` (the
        // window must outlive the surface -- true here, `boring_window` lives
        // for the rest of `fn main()`).
        self.line("let boring_sb_context = unsafe { softbuffer::Context::new(&boring_window) }");
        self.indent += 1;
        self.line(".map_err(|e| format!(\"softbuffer context: {}\", e))?;");
        self.indent -= 1;
        self.line("let mut boring_sb_surface = unsafe { softbuffer::Surface::new(&boring_sb_context, &boring_window) }");
        self.indent += 1;
        self.line(".map_err(|e| format!(\"softbuffer surface: {}\", e))?;");
        self.indent -= 1;
        self.line("boring_sb_surface.resize(");
        self.indent += 1;
        self.line(&format!("std::num::NonZeroU32::new({w} as u32).ok_or(\"screen width must be nonzero\")?,"));
        self.line(&format!("std::num::NonZeroU32::new({h} as u32).ok_or(\"screen height must be nonzero\")?,"));
        self.indent -= 1;
        self.line(").map_err(|e| format!(\"softbuffer resize: {}\", e))?;");
        self.line("let mut boring_frame: isize = 0;");
        // On-demand redraw (`Screen(..., redraw = \"demand\")`): the loop body runs only while
        // this is set -- initially, on input/resize events, and after `screen.requestRedraw()`.
        self.line("let mut boring_dirty = true;");
        self.line("let boring_start = std::time::Instant::now();");
        self.line("let mut boring_keys: std::collections::HashSet<String> = Default::default();");
        self.line(&format!("let mut boring_screen_width: isize = {w};"));
        self.line(&format!("let mut boring_screen_height: isize = {h};"));
        self.line("let mut boring_screen_resized = false;");
        self.line("let mut boring_screen_closed = false;");
        // Edge-triggered `screen.key_pressed()` set (cleared after each frame body) and
        // `screen.mouse` state, in pixel-buffer coordinates.
        self.line("let mut boring_keys_pressed: std::collections::HashSet<String> = Default::default();");
        self.line("let mut boring_mouse_x: isize = 0;");
        self.line("let mut boring_mouse_y: isize = 0;");
        self.line("let mut boring_mouse_left = false;");
        self.line("let mut boring_mouse_right = false;");
        self.line("let mut boring_mouse_middle = false;");
        self.line(&format!("let mut boring_buf_w: f64 = {w} as f64;"));
        self.line(&format!("let mut boring_buf_h: f64 = {h} as f64;"));
        // Shared input state (typed text, IME, modifiers, wheel, focus, key/button edges).
        self.line("let mut boring_input = __BoringInput::new();");
        self.line("boring_window.set_ime_allowed(true);");
    }

    fn emit_render_loop(&mut self, loop_body: &[Stmt]) {
        self.line("boring_event_loop.run_return(|__boring_event, _, __boring_cf| {");
        self.indent += 1;
        let on_demand = self.screen_on_demand;
        self.line(if on_demand {
            "*__boring_cf = winit::event_loop::ControlFlow::Wait;"
        } else {
            "*__boring_cf = winit::event_loop::ControlFlow::Poll;"
        });
        self.line("boring_screen_resized = false;");
        if on_demand {
            self.line(&format!("if matches!(__boring_event, winit::event::Event::WindowEvent {{ event: winit::event::WindowEvent::KeyboardInput {{ .. }} | winit::event::WindowEvent::CursorMoved {{ .. }} | winit::event::WindowEvent::MouseInput {{ .. }} | winit::event::WindowEvent::Resized(_) | {}, .. }}) {{ boring_dirty = true; }}", crate::transpiler::screen_input::WINIT028_INVALIDATING));
        }
        self.line("match __boring_event {");
        self.indent += 1;
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::CloseRequested, .. } => {");
        self.indent += 1;
        self.line("boring_screen_closed = true;");
        self.line("*__boring_cf = winit::event_loop::ControlFlow::Exit;");
        self.indent -= 1;
        self.line("}");
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::Resized(__boring_size), .. } => {");
        self.indent += 1;
        self.line("boring_screen_width = __boring_size.width as isize;");
        self.line("boring_screen_height = __boring_size.height as isize;");
        self.line("boring_screen_resized = true;");
        self.indent -= 1;
        self.line("}");
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::KeyboardInput { input: __boring_ki, .. }, .. } => {");
        self.indent += 1;
        self.line("if let Some(__boring_key) = __boring_ki.virtual_keycode {");
        self.indent += 1;
        self.line("let __boring_ks = boring_key_str(__boring_key);");
        self.line("match __boring_ki.state {");
        self.indent += 1;
        self.line("winit::event::ElementState::Pressed  => { boring_input.key_down(&__boring_ks); if boring_keys.insert(__boring_ks.clone()) { boring_keys_pressed.insert(__boring_ks); } }");
        self.line("winit::event::ElementState::Released => { boring_input.key_up(&__boring_ks); boring_keys.remove(&__boring_ks); }");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::CursorMoved { position: __boring_pos, .. }, .. } => {");
        self.indent += 1;
        // Physical window pixels -> pixel-buffer coordinates (the window may be HiDPI-scaled or resized).
        self.line("let __boring_ws = boring_window.inner_size();");
        self.line("boring_mouse_x = (__boring_pos.x * boring_buf_w / (__boring_ws.width.max(1) as f64)).floor() as isize;");
        self.line("boring_mouse_y = (__boring_pos.y * boring_buf_h / (__boring_ws.height.max(1) as f64)).floor() as isize;");
        self.indent -= 1;
        self.line("}");
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::MouseInput { state: __boring_ms, button: __boring_mb, .. }, .. } => {");
        self.indent += 1;
        self.line("let __boring_down = __boring_ms == winit::event::ElementState::Pressed;");
        self.line(&crate::transpiler::screen_input::mouse_button_feed("boring_input", "__boring_mb", "__boring_down"));
        self.line("match __boring_mb {");
        self.indent += 1;
        self.line("winit::event::MouseButton::Left => boring_mouse_left = __boring_down,");
        self.line("winit::event::MouseButton::Right => boring_mouse_right = __boring_down,");
        self.line("winit::event::MouseButton::Middle => boring_mouse_middle = __boring_down,");
        self.line("_ => {}");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        // Touch: window pixels -> pixel-buffer coordinates, same scaling as the cursor.
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::Touch(__boring_t), .. } => {");
        self.indent += 1;
        self.line("let __boring_ws = boring_window.inner_size();");
        for l in crate::transpiler::screen_input::touch_arm_body("boring_input",
            "__boring_t.location.x * boring_buf_w / (__boring_ws.width.max(1) as f64)",
            "__boring_t.location.y * boring_buf_h / (__boring_ws.height.max(1) as f64)") { self.line(&l); }
        self.indent -= 1;
        self.line("}");
        for (__pat, __body) in crate::transpiler::screen_input::winit028_arms("boring_input") {
            self.line(&format!("winit::event::Event::WindowEvent {{ event: {__pat}, .. }} => {{"));
            self.indent += 1;
            for l in &__body { self.line(l); }
            self.indent -= 1;
            self.line("}");
        }
        self.line("winit::event::Event::MainEventsCleared => {");
        self.indent += 1;
        if on_demand {
            self.line("if !boring_dirty { return; }");
            self.line("boring_dirty = false;");
        }
        self.in_render_loop = true;
        let stmts: Vec<Stmt> = loop_body.to_vec();
        for stmt in &stmts {
            self.emit_render_loop_stmt(stmt);
        }
        self.in_render_loop = false;
        self.line("boring_keys_pressed.clear();");
        self.line("boring_input.end_frame();");
        self.line("boring_frame += 1;");
        if on_demand {
            // `screen.requestRedraw()` in the body: spin one more iteration without an event.
            self.line("if boring_dirty { *__boring_cf = winit::event_loop::ControlFlow::Poll; }");
        }
        self.indent -= 1;
        self.line("}");
        self.line("_ => {}");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("});");
    }

    fn emit_render_loop_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Break(_, _) => {
                self.line("*__boring_cf = winit::event_loop::ControlFlow::Exit;");
                self.line("return;");
            }
            Stmt::Expr(e) => {
                // screen.present(k.field) — read the surface field back to
                // the host (D2H, via the `read_<field>()` accessor -- see
                // this file's widened `matches!` in the kernel-struct
                // accessor loop) and blit it into the window.
                if let ExprKind::MethodCall(obj, method, args) = &e.kind {
                    let screen_var = self.screen_var.clone();
                    if let ExprKind::Var(v) = &obj.kind {
                        if Some(v.as_str()) == screen_var.as_deref() && method == "present" {
                            if let Some(pixels_arg) = args.first() {
                                if let ExprKind::Field(kobj, kfield) = &pixels_arg.value.kind {
                                    if let ExprKind::Var(kvar) = &kobj.kind {
                                        let (w_expr, h_expr) = self.screen_dim_exprs_for(kvar, kfield);
                                        let kref = self.screen_kvar_ref(kvar, false);
                                        // `read_<field>()` returns `Vec<{elem_rust_type}>` --
                                        // whatever the field's declared Boring element type
                                        // maps to on the host side (`uint` -> `usize`, same as
                                        // every other 'unified/'global field). softbuffer needs
                                        // exactly `&[u32]` (BGRA8Unorm packing), so narrow here,
                                        // at the presentation boundary, rather than in the
                                        // widely-shared type-mapping helpers -- see `cuda::host`'s
                                        // identical comment.
                                        self.line(&format!(
                                            "let __boring_px: Vec<u32> = {kref}.read_{kfield}().expect(\"rocm: surface readback failed\").iter().map(|&__p| __p as u32).collect();"
                                        ));
                                        self.line(&format!(
                                            "boring_screen_present(&mut boring_sb_surface, &__boring_px, {w_expr}, {h_expr});"
                                        ));
                                        // Mouse coordinates are pixel-buffer coordinates: follow a reallocated buffer.
                                        self.line(&format!("boring_buf_w = ({w_expr}) as f64;"));
                                        self.line(&format!("boring_buf_h = ({h_expr}) as f64;"));
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
                // A cross-kernel buffer handoff/ping-pong swap (`render.cells
                // = step.cells_in`, `step.cells_in, step.cells_out =
                // step.cells_out, step.cells_in` — both from
                // examples/game_of_life.br) needs its OWN assignment codegen —
                // see `emit_assign_target`'s doc comment (mirrors
                // `cuda::host`'s identical fix for the same two statements).
                if let ExprKind::MethodCall(obj, method, margs) = &e.kind {
                    // `screen.setImeArea(x, y, w, h)`: where the input method may put its candidate
                    // window (buffer coordinates, scaled like the mouse; winit 0.28 only takes a point: just below the area).
                    if method == "setImeArea" && margs.len() == 4
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        let x = self.expr(&margs[0].value);
                        let y = format!("({}) + ({})", self.expr(&margs[1].value), self.expr(&margs[3].value));
                        self.line("let __boring_ws = boring_window.inner_size();");
                        self.line(&format!("boring_window.set_ime_position(winit::dpi::PhysicalPosition::new(({x}) as f64 * (__boring_ws.width.max(1) as f64) / boring_buf_w, ({y}) as f64 * (__boring_ws.height.max(1) as f64) / boring_buf_h));"));
                        return;
                    }
                    if method == "setClipboard"
                        && margs.len() == 1
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        let s = self.expr(&margs[0].value);
                        self.line(&crate::transpiler::screen_input::set_clipboard_stmt(&s));
                        return;
                    }
                    // `screen.setImeAllowed(on)`: whether the window takes input-method events. This host's window is a desktop one whose
                    // input method is always on (the soft keyboard of a phone belongs to the wgpu host), so the call is accepted and ignored.
                    if method == "setImeAllowed"
                        && margs.len() == 1
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        let on = self.expr(&margs[0].value);
                        self.line(&format!("let _ = {on};"));
                        return;
                    }
                    // `screen.requestRedrawAfter(ms)`: this host spins one frame per iteration while dirty, so a delayed
                    // redraw is simply "redraw soon" (earlier than asked is allowed, never later). `screen.wake()` (another thread
                    // waking the loop) is accepted and ignored: this loop never sleeps.
                    if method == "requestRedrawAfter"
                        && margs.len() == 1
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        let ms = self.expr(&margs[0].value);
                        self.line(&format!("let _ = {ms};"));
                        self.line("boring_dirty = true;");
                        return;
                    }
                    if method == "wake"
                        && margs.is_empty()
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        return;
                    }
                    if method == "requestRedraw"
                        && margs.is_empty()
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        self.line("boring_dirty = true;");
                        return;
                    }
                }
                if let ExprKind::Assign(lhs, rhs) = &e.kind {
                    if let Some(upload) = self.try_emit_array_field_upload(lhs, rhs) {
                        self.line(&upload);
                        return;
                    }
                    // `k = K(...)`: reallocate a kernel (render-loop kernel vars are `Option`-wrapped).
                    if let ExprKind::Var(kvar) = &lhs.kind {
                        if self.var_kernel_type.contains_key(kvar.as_str()) {
                            let r = self.expr(rhs);
                            self.line(&format!("{kvar} = Some({r});"));
                            return;
                        }
                    }
                    let l = self.emit_assign_target(lhs);
                    let r = self.emit_assign_rhs(lhs, rhs);
                    self.line(&format!("{l} = {r};"));
                    return;
                }
                // `k(block = ...)` kernel dispatch — same desugar as the
                // non-Screen `kernel:` block case (`emit_kernel_block`), just
                // with `.expect(...)` instead of `?` (see `in_render_loop`'s
                // doc).
                if let Some(launch) = self.try_emit_kernel_launch_call(e) {
                    self.line(&format!("{launch};"));
                } else {
                    self.emit_stmt(stmt);
                }
            }
            // Recurse via `emit_render_loop_stmt` (not `emit_stmt`) so a
            // `break`/kernel-field assignment/dispatch NESTED inside an `if`
            // still gets this render loop's own translation — see
            // `cuda::host`'s identical arm for the full rationale.
            // `for k in screen.key_events:` / `key_up_events`: the frame's key events in order.
            Stmt::For(fs) if fs.vars.len() == 1 && matches!(&fs.iterable.kind, ExprKind::Field(o, m)
                if matches!(&o.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    && crate::transpiler::screen_input::event_list_field(m).is_some()) =>
            {
                let ExprKind::Field(_, m) = &fs.iterable.kind else { unreachable!() };
                let field = crate::transpiler::screen_input::event_list_field(m).unwrap();
                self.line(&format!("for {} in boring_input.{field}.clone() {{", fs.vars[0]));
                self.indent += 1;
                self.event_vars.push(fs.vars[0].clone());
                let body_clone: Vec<Stmt> = fs.body.to_vec();
                for s in &body_clone { self.emit_render_loop_stmt(s); }
                self.event_vars.pop();
                self.indent -= 1;
                self.line("}");
            }
            Stmt::If(i) => {
                for (idx, (cond, body)) in i.branches.iter().enumerate() {
                    let c = self.expr(cond);
                    if idx == 0 { self.line(&format!("if {c} {{")); }
                    else { self.line(&format!("}} else if {c} {{")); }
                    self.indent += 1;
                    let body_clone: Vec<Stmt> = body.to_vec();
                    for s in &body_clone { self.emit_render_loop_stmt(s); }
                    self.indent -= 1;
                }
                if let Some(else_body) = &i.else_body {
                    self.line("} else {");
                    self.indent += 1;
                    let else_clone: Vec<Stmt> = else_body.to_vec();
                    for s in &else_clone { self.emit_render_loop_stmt(s); }
                    self.indent -= 1;
                }
                self.line("}");
            }
            other => self.emit_stmt(other),
        }
    }

    /// A tracked kernel var's reference inside a Screen render loop. Kernel
    /// vars there are `Option<T>`-wrapped (see the top-level `Item::Let`
    /// loop's doc comment) so `__boring_launch`'s `mut self` (a full move)
    /// can be taken out and put back across repeated `FnMut` closure calls —
    /// every other access reads/writes through `.as_ref()`/`.as_mut().unwrap()`.
    /// A no-op (bare name) outside the render loop or for a non-kernel var.
    fn screen_kvar_ref(&self, kvar: &str, mutable: bool) -> String {
        let in_kernel_vars = self.in_render_loop && self.var_kernel_type.contains_key(kvar);
        let kvar = &crate::transpiler::helpers::escape_rust_keyword(kvar);
        if in_kernel_vars {
            if mutable { format!("{kvar}.as_mut().unwrap()") } else { format!("{kvar}.as_ref().unwrap()") }
        } else {
            kvar.to_string()
        }
    }

    /// `k.colors = <host array>` inside the render loop: upload the whole array into a
    /// fresh device buffer of exactly its length and swap it in (the launch binds buffers
    /// by field, so a different length needs no further bookkeeping). A `let` field is
    /// stored `Arc`-wrapped. A kernel field on the right (`a.x = b.y`) is a buffer
    /// handoff, not an upload.
    fn try_emit_array_field_upload(&mut self, lhs: &Expr, rhs: &Expr) -> Option<String> {
        let ExprKind::Field(obj, field) = &lhs.kind else { return None };
        let ExprKind::Var(var) = &obj.kind else { return None };
        if self.is_kernel_field_ref(rhs) { return None; }
        let kernel_type = self.var_kernel_type.get(var.as_str())?;
        let decl = self.kernel_decls.get(kernel_type)?;
        let kf = decl.fields.iter().find(|f| f.name == *field)?;
        if !matches!(kf.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified) {
            return None;
        }
        if !matches!(&kf.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) {
            return None;
        }
        let elem = elem_rust_type(&kf.ty);
        let wrap = kf.binding == FieldBinding::Let;
        let kref = self.screen_kvar_ref(var, true);
        let kref_ro = self.screen_kvar_ref(var, false);
        let value = self.expr(rhs);
        let htod = format!("clone_htod::<{t}>", t = elem);
        let upload = format!(
            "boring_new_stream_with_priority(&{kref_ro}.__ctx, 0).expect(\"rocm: stream creation failed\").{htod}(&__v.iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>()).expect(\"rocm: array upload failed\")"
        );
        let upload = if wrap { format!("Arc::new({upload})") } else { upload };
        Some(format!("{{ let __v = &({value}); {kref}.{field} = {upload}; }}"))
    }

    /// Renders an assignment *target* (LHS) as a plain Rust place expression —
    /// mirrors `cuda::host`'s identical helper (see its doc comment).
    fn emit_assign_target(&mut self, target: &Expr) -> String {
        match &target.kind {
            ExprKind::Var(name) if self.global_statics.get(name) == Some(&true) && !self.fn_locals.contains(name) =>
                format!("*{}.lock().unwrap_or_else(|e| e.into_inner())", name.to_uppercase()),
            ExprKind::Var(name) => self.screen_kvar_ref(name, true),
            ExprKind::Field(obj, field) if self.actor_place(obj).is_some() => {
                format!("{}.lock().unwrap().{}", self.actor_place(obj).unwrap(), field)
            }
            ExprKind::Field(obj, field) => format!("{}.{}", self.emit_assign_target(obj), field),
            // `arr[i].x = v` writes the element in place: the read form's `.clone()` would
            // assign to a temporary.
            ExprKind::Index(arr, idx) if !matches!(idx.kind, ExprKind::SliceRange { .. })
                && !self.is_dict_obj(arr) && !self.is_str_obj(arr) =>
            {
                let base = self.emit_assign_target(arr);
                let base = if base.starts_with('*') { format!("({base})") } else { base };
                format!("{}[({}) as usize]", base, self.expr(idx))
            }
            ExprKind::Tuple(elems) => {
                let parts: Vec<String> = elems.iter().map(|e| self.emit_assign_target(e)).collect();
                format!("({})", parts.join(", "))
            }
            _ => self.expr(target),
        }
    }

    /// Mirrors `cuda::host`'s identical helper.
    fn is_kernel_field_ref(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Field(obj, _) => matches!(&obj.kind, ExprKind::Var(v) if self.var_kernel_type.contains_key(v.as_str())),
            ExprKind::Tuple(elems) => !elems.is_empty() && elems.iter().all(|el| self.is_kernel_field_ref(el)),
            _ => false,
        }
    }

    /// `DeviceBuffer<T>::clone()` is a real device-to-device `hipMemcpyDtoD`
    /// (see this file's own doc comment / `docs/rocm-backend.md`'s
    /// implementation notes) — mirrors `cuda::host`'s identical helper.
    fn emit_kernel_field_value(&mut self, e: &Expr) -> String {
        match &e.kind {
            ExprKind::Field(obj, field) => {
                if let ExprKind::Var(name) = &obj.kind {
                    format!("{}.{}.clone()", self.screen_kvar_ref(name, false), field)
                } else {
                    format!("{}.clone()", self.expr(e))
                }
            }
            ExprKind::Tuple(elems) => {
                let parts: Vec<String> = elems.iter().map(|el| self.emit_kernel_field_value(el)).collect();
                format!("({})", parts.join(", "))
            }
            _ => self.expr(e),
        }
    }

    /// Whether kernel-field reference `e` (`obj.field`) is a `let` field, stored
    /// `Arc`-wrapped (see `host_field_type`) rather than as a bare buffer.
    fn kernel_field_is_let(&self, e: &Expr) -> bool {
        let ExprKind::Field(obj, field) = &e.kind else { return false };
        let ExprKind::Var(v) = &obj.kind else { return false };
        self.var_kernel_type.get(v.as_str())
            .and_then(|k| self.kernel_decls.get(k))
            .and_then(|d| d.fields.iter().find(|f| f.name == *field))
            .is_some_and(|f| f.binding == FieldBinding::Let)
    }

    /// `a.x = b.y` (or the tuple form): a buffer handoff that converts between
    /// the bare (`mut`/`var`) and `Arc`-wrapped (`let`) field representations.
    fn emit_kernel_field_copy(&mut self, lhs: &Expr, rhs: &Expr) -> String {
        match (&lhs.kind, &rhs.kind) {
            (ExprKind::Tuple(ls), ExprKind::Tuple(rs)) if ls.len() == rs.len() => {
                let parts: Vec<String> = ls.iter().zip(rs).map(|(l, r)| self.emit_kernel_field_copy(l, r)).collect();
                format!("({})", parts.join(", "))
            }
            (ExprKind::Field(..), ExprKind::Field(_, _)) => {
                let (lhs_let, rhs_let) = (self.kernel_field_is_let(lhs), self.kernel_field_is_let(rhs));
                let value = self.emit_kernel_field_value(rhs);
                match (lhs_let, rhs_let) {
                    (true, true) => value.strip_suffix(".clone()").map_or(value.clone(), |v| format!("Arc::clone(&{v})")),
                    (true, false) => format!("Arc::new({value})"),
                    (false, true) => value.strip_suffix(".clone()").map_or(value.clone(), |v| format!("(*{v}).clone()")),
                    (false, false) => value,
                }
            }
            _ => self.emit_kernel_field_value(rhs),
        }
    }

    /// Mirrors `cuda::host`'s identical helper.
    fn emit_assign_rhs(&mut self, lhs: &Expr, rhs: &Expr) -> String {
        let lhs_is_float16 = match &lhs.kind {
            ExprKind::Field(obj, field) => match &obj.kind {
                ExprKind::Var(obj_name) => self.var_kernel_type.get(obj_name.as_str())
                    .and_then(|kernel| self.kernel_decls.get(kernel))
                    .and_then(|decl| decl.fields.iter().find(|f| f.name == *field))
                    .is_some_and(|f| matches!(f.ty.without_mut(), Type::Float16)
                        || matches!(f.ty.without_mut(), Type::Named(name) if matches!(name.as_str(), "float16" | "f16"))),
                _ => false,
            },
            _ => false,
        };
        if lhs_is_float16 {
            let value = self.expr(rhs);
            return if crate::transpiler::host_types::gpu_host_expr_is_float16(rhs) {
                value
            } else {
                format!("half::f16::from_f32(({value}) as f32)")
            };
        }
        if matches!(&lhs.kind, ExprKind::Var(name) if self.resident_locals.contains(name.as_str())) {
            if let Some(value) = self.try_resident_field_expr(rhs) { return value; }
            if let ExprKind::Field(obj, field) = &rhs.kind {
                if let ExprKind::Var(obj) = &obj.kind {
                    return format!("{{ let __n = {obj}.{field}.len(); BoringKernelArg::Resident(Arc::new({obj}.{field}), __n) }}");
                }
            }
        }
        if self.is_kernel_field_ref(lhs) && self.is_kernel_field_ref(rhs) {
            self.emit_kernel_field_copy(lhs, rhs)
        } else {
            self.expr(rhs)
        }
    }

    /// Width/height (as `u32`-typed Rust expressions) to pass to
    /// `boring_screen_present` for `screen.present(<kvar>.<kfield>)` — mirrors
    /// `cuda::host`'s identical lookup.
    fn screen_dim_exprs_for(&self, kvar: &str, kfield: &str) -> (String, String) {
        let dim_field = self.var_kernel_type.get(kvar)
            .and_then(|kt| self.kernel_decls.get(kt))
            .filter(|kd| kd.fields.iter().any(|f| f.name == kfield && matches!(f.qual, GpuQual::Surface)))
            .and_then(|kd| kd.fields.iter().find(|f| matches!(&f.ty, Type::Named(n) if n == "Dimension")))
            .map(|f| f.name.clone());
        let kref = self.screen_kvar_ref(kvar, false);
        match dim_field {
            Some(df) => (format!("{kref}.{df}.width as u32"), format!("{kref}.{df}.height as u32")),
            None => ("boring_screen_width as u32".into(), "boring_screen_height as u32".into()),
        }
    }

    /// See `is_ref_worthy_type` (module-level free fn) — bound method form for
    /// call sites already holding `&self`.
    fn coerce_call_arg(&mut self, arg: &Expr, callee_expects_ref: bool) -> String {
        self.coerce_call_arg_mut(arg, callee_expects_ref, false)
    }

    /// Like `coerce_call_arg`, but `wants_mut` (from `fn_mut_params`) picks `&mut`
    /// over plain `&` when the callee's parameter is content-mutable (`mut [T]`,
    /// `T& mut`) -- otherwise identical, including the `(true, false)` case.
    fn coerce_call_arg_mut(&mut self, arg: &Expr, callee_expects_ref: bool, wants_mut: bool) -> String {
        let is_ref_var = matches!(&arg.kind, ExprKind::Var(v) if self.ref_params.contains(v.as_str()));
        let s = self.expr(arg);
        crate::transpiler::gpu_common::coerce_call_arg(s, is_ref_var, callee_expects_ref, wants_mut)
    }

    /// True when `obj` (an `Index`/`Assign` target's receiver) is known to be a
    /// dict — either a tracked local var (`dict_vars`) or a struct field declared
    /// with a dict type (`dict_fields`, e.g. `self.vocab`). See those fields' docs.
    fn is_dict_obj(&self, obj: &Expr) -> bool {
        match &obj.kind {
            ExprKind::Var(v) => self.dict_vars.contains(v.as_str()),
            ExprKind::Field(_, f) => self.dict_fields.contains(f.as_str()),
            _ => false,
        }
    }

    /// Record `name` in `dict_vars` when its declared type or initializer marks it
    /// as a dict — called from every `let`/`var` binding site (top-level, ordinary
    /// statements, and kernel `init` bodies).
    fn track_dict_var(&mut self, name: &str, ty: Option<&Type>, val: Option<&Expr>) {
        fn ty_is_dict(ty: &Type) -> bool {
            match ty {
                Type::Dict(..) => true,
                Type::Qualified(inner, _) => ty_is_dict(inner),
                _ => false,
            }
        }
        let is_dict = ty.is_some_and(ty_is_dict)
            || matches!(val.map(|v| &v.kind), Some(ExprKind::Dict(_)));
        if is_dict {
            self.dict_vars.insert(name.to_string());
        }
    }

    /// True when `obj` (an `Index` expression's receiver) is known to be a
    /// `string` -- a literal, a tracked `string_vars` local, or a
    /// `string_fields` struct field. See `is_dict_obj`'s identical shape.
    fn is_str_obj(&self, obj: &Expr) -> bool {
        match &obj.kind {
            ExprKind::Str(_) => true,
            ExprKind::Var(v) => self.string_vars.contains(v.as_str()),
            ExprKind::Field(_, f) => self.string_fields.contains(f.as_str()),
            _ => false,
        }
    }

    /// Record `name` in `string_vars` when its declared type or initializer
    /// marks it as a `string`. See `track_dict_var`'s identical shape.
    fn track_string_var(&mut self, name: &str, ty: Option<&Type>, val: Option<&Expr>) {
        fn ty_is_str(ty: &Type) -> bool {
            match ty {
                Type::Str => true,
                Type::Named(n) => n == "string" || n == "str",
                Type::Qualified(inner, _) => ty_is_str(inner),
                _ => false,
            }
        }
        let is_str = ty.is_some_and(ty_is_str)
            || matches!(val.map(|v| &v.kind), Some(ExprKind::Str(_)));
        if is_str {
            self.string_vars.insert(name.to_string());
        }
    }

    /// Record `name` as an `'actor` collection (`[mut T'actor]` / `{K = mut V'actor}`) or an
    /// `'actor` handle (a declared `T'actor`, or `let q = coll[i]` over such a collection).
    fn track_actor_var(&mut self, name: &str, ty: Option<&Type>, val: Option<&Expr>) {
        fn is_actor(t: &Type) -> bool { matches!(t.without_mut(), Type::Qualified(_, OwnerQual::Actor)) }
        // A rebinding of the same name (another function's local) starts from scratch.
        self.actor_coll_vars.remove(name);
        self.actor_vars.remove(name);
        if let Some(ty) = ty {
            if actor_elem_coll(ty) {
                self.actor_coll_vars.insert(name.to_string());
            } else if is_actor(ty) {
                self.actor_vars.insert(name.to_string());
            }
        }
        if let Some(ExprKind::Index(c, _)) = val.map(|v| &v.kind) {
            if self.is_actor_coll(c) { self.actor_vars.insert(name.to_string()); }
        }
    }

    /// `c` names an `'actor` collection: a tracked local, or a struct field declared as one.
    fn is_actor_coll(&self, c: &Expr) -> bool {
        match &c.kind {
            ExprKind::Var(v) => self.actor_coll_vars.contains(v.as_str()),
            ExprKind::Field(o, f) => self.tenv.field_is_actor_coll(o, f, self.self_type.as_deref()),
            _ => false,
        }
    }

    /// The `Arc<Mutex<T>>` handle `e` names: an `'actor` local, or an element of an `'actor`
    /// collection (`arr[i]`, `d[k]`), emitted without the `.clone()` a plain index read adds.
    fn actor_place(&mut self, e: &Expr) -> Option<String> {
        match &e.kind {
            ExprKind::Var(v) if self.actor_vars.contains(v.as_str()) => Some(crate::transpiler::helpers::escape_rust_keyword(v)),
            ExprKind::Index(c, idx) => {
                if !self.is_actor_coll(c) || matches!(idx.kind, ExprKind::SliceRange { .. }) { return None; }
                let cs = match &c.kind {
                    ExprKind::Var(cv) => crate::transpiler::helpers::escape_rust_keyword(cv),
                    ExprKind::Field(o, f) if matches!(&o.kind, ExprKind::Var(_)) => format!("{}.{}", self.expr(o), f),
                    _ => return None,
                };
                let i = self.expr(idx);
                Some(if self.is_dict_obj(c) {
                    if matches!(idx.kind, ExprKind::Str(_)) { format!("{cs}[{i}]") } else { format!("{cs}[&({i})]") }
                } else { format!("{cs}[({i}) as usize]") })
            }
            _ => None,
        }
    }

    /// `T(..)` of a program struct: a fresh value that still needs its actor wrapper.
    fn is_fresh_struct_ctor(&self, e: &Expr) -> bool {
        matches!(&e.kind, ExprKind::Call(c, _) if matches!(&c.kind, ExprKind::Var(n) if self.struct_names.contains(n.as_str())))
    }

    /// `let [mut T'actor] a = [T(..)]` / `{K = mut V'actor}`: wraps each fresh constructor element.
    fn actor_literal(&mut self, ty: Option<&Type>, val: &Expr) -> Option<String> {
        // `let q = coll[i]` over an `'actor` collection: a clone of the element's handle.
        if matches!(val.kind, ExprKind::Index(..)) {
            if let Some(p) = self.actor_place(val) { return Some(format!("{p}.clone()")); }
        }
        let mut t = ty?.without_mut();
        while let Type::Qualified(inner, _) = t { t = inner.without_mut(); }
        let elem = match (t, &val.kind) {
            (Type::Array(e), ExprKind::Array(_)) | (Type::Dict(_, e), ExprKind::Dict(_)) => e,
            _ => return None,
        };
        if !matches!(elem.without_mut(), Type::Qualified(_, OwnerQual::Actor)) { return None; }
        let wrap = |s: &mut Self, e: &Expr| {
            let v = s.expr(e);
            if s.is_fresh_struct_ctor(e) { format!("std::sync::Arc::new(std::sync::Mutex::new({v}))") } else { v }
        };
        match &val.kind {
            ExprKind::Array(es) if !es.is_empty() => {
                let parts: Vec<String> = es.iter().map(|e| wrap(self, e)).collect();
                Some(format!("vec![{}]", parts.join(", ")))
            }
            ExprKind::Dict(ps) if !ps.is_empty() => {
                let parts: Vec<String> = ps.iter().map(|(k, e)| { let ks = self.expr(k); let ks = if matches!(k.kind, ExprKind::Str(_)) { format!("{ks}.to_string()") } else { ks }; format!("({ks}, {})", wrap(self, e)) }).collect();
                Some(format!("std::collections::HashMap::from([{}])", parts.join(", ")))
            }
            _ => None,
        }
    }

    /// RHS of `coll[i] = v` / `coll[k] = v`: a fresh struct value stored into an `'actor`
    /// collection gets its actor wrapper.
    fn actor_store_rhs(&mut self, obj: &Expr, rhs: &Expr) -> String {
        let v = self.expr(rhs);
        let into_actor = self.is_actor_coll(obj);
        if into_actor && self.is_fresh_struct_ctor(rhs) { format!("std::sync::Arc::new(std::sync::Mutex::new({v}))") } else { v }
    }

    fn line(&mut self, s: &str) {
        let ind = "    ".repeat(self.indent);
        self.out.push_str(&ind);
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn blank(&mut self) { self.out.push('\n'); }

    #[allow(clippy::too_many_arguments)]
    fn emit_program(
        &mut self,
        program: &Program,
        kernel_names: &[String],
        kernel_touching: &std::collections::HashSet<String>,
        struct_methods: &std::collections::HashMap<String, std::collections::HashSet<String>>,
        general_code: &str,
        has_boring_main: bool,
        boring_main_throws: bool,
        top_level_kernel_touching: bool,
        needs_async_runtime: bool,
        threading: crate::transpiler::ThreadingMode,
    ) {
        // Detected before any `emit_fn` call below (`general_code` is only spliced
        // into `self.out` later, well after kernel-touching functions are emitted —
        // see `self.general_code_text`'s own doc) so a `string`-typed parameter on a
        // kernel-touching function matches the general pipeline's own convention for
        // the SAME Boring `string` type. Ported from `metal::host`'s identical
        // `string_rust_type` detection/doc comment.
        self.string_rust_type = if general_code.contains("Rc<str>") {
            "std::rc::Rc<str>".into()
        } else {
            "std::sync::Arc<str>".into()
        };
        // The general pass's signatures, read back by the call emission below
        // (`general_plain_params`, `general_struct_method_call`): needed before any
        // kernel-touching function body is emitted, not just when the code is spliced.
        self.general_code_text = general_code.to_string();
        self.tenv = crate::transpiler::host_types::HostTypeEnv::from_program(program);
        {
            let mut fn_used: Vec<String> = Vec::new();
            for item in &program.items {
                if let Item::Fn(f) = item {
                    for stmt in &f.body { crate::transpiler::helpers::collect_vars_in_stmt(stmt, &mut fn_used); }
                }
            }
            // When the host emitter owns the top level, the general pass emits no module
            // statics (top-level lets stay `main` locals), so nothing is rewritten.
            for item in program.items.iter().filter(|_| !top_level_kernel_touching) {
                if let Item::Let(l) = item {
                    if crate::transpiler::helpers::top_level_typed_array_let(l) {
                        self.global_statics.insert(l.name.clone(), false);
                    } else if l.binding.is_mutable() && fn_used.contains(&l.name)
                        && matches!(l.ty.as_ref().map(|t| t.without_mut()), Some(Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) | Type::LabeledArray(_, _) | Type::Qualified(_, _)))
                    {
                        self.global_statics.insert(l.name.clone(), true);
                    }
                }
            }
        }
        // Pass 1: struct/enum names, needed below (before pass 2) to resolve
        // whether a `Type::Named(n)` function parameter is by-ref-worthy.
        for item in &program.items {
            match item {
                Item::Struct(s) => { self.struct_names.insert(s.name.clone()); }
                Item::Enum(e) => { self.struct_names.insert(e.name.clone()); }
                _ => {}
            }
        }
        // Pass 2: everything else.
        for item in &program.items {
            if let Item::Kernel(decl) = item {
                self.kernel_decls.insert(decl.name.clone(), decl.clone());
            }
            if let Item::Struct(s) = item {
                for f in &s.fields {
                    if matches!(f.ty, Type::Dict(..)) {
                        self.dict_fields.insert(f.name.clone());
                    }
                    if matches!(f.ty, Type::Str) || matches!(&f.ty, Type::Named(n) if n == "string" || n == "str") {
                        self.string_fields.insert(f.name.clone());
                    }
                }
                self.struct_field_names.insert(
                    s.name.clone(),
                    s.fields.iter().map(|f| f.name.clone()).collect(),
                );
                self.struct_method_names.insert(
                    s.name.clone(),
                    s.methods.iter().map(|m| m.name.clone()).collect(),
                );
            }
            if let Item::Fn(f) = item {
                if f.throws {
                    self.fn_throws.insert(f.name.clone());
                }
                let conv = crate::transpiler::gpu_common::scan_fn_call_convention(f, &self.struct_names);
                self.fn_ref_params.insert(f.name.clone(), conv.ref_flags);
                self.fn_mut_params.insert(f.name.clone(), conv.mut_flags);
                if let Some(rt) = conv.resident { self.fn_returns_resident.insert(f.name.clone(), rt); }
                if let Some(flags) = conv.resident_tuple { self.fn_returns_resident_tuple.insert(f.name.clone(), flags); }
                self.fn_gpu_array_params.insert(
                    f.name.clone(),
                    f.params.iter().map(|p| p.ty.as_ref().is_some_and(is_gpu_array_param)).collect(),
                );
            }
            if let Item::Enum(e) = item {
                for v in &e.variants {
                    self.variant_to_enum.insert(v.name.clone(), e.name.clone());
                }
            }
        }
        self.fn_gpu_borrow_params = crate::transpiler::compute_gpu_borrow_params(program, &self.kernel_decls);

        // Pre-pass: collect top-level scalar lets so they can be inlined inside
        // kernel new() functions (emitted before main(), where these vars live).
        // See `top_level_scalars`'s doc.
        for item in &program.items {
            if let Item::Let(s) = item {
                if let Some(val) = &s.value {
                    let is_scalar = crate::transpiler::helpers::is_scalar_let_value(val, s.ty.as_ref());
                    if is_scalar && !self.setup_fields.iter().any(|(n, _)| n == &s.name) {
                        let rhs = self.expr(val);
                        self.top_level_scalars.insert(s.name.clone(), rhs);
                    }
                }
            }
        }

        // Pre-pass: detect Screen before the prelude so it can add the
        // screen-present/key helpers (see `emit_screen_prelude`).
        self.detect_screen(program);

        self.line("// Generated by boring build --target rocm.");
        self.line(crate::transpiler::helpers::GENERATED_HOST_LINT_ALLOW);
        self.blank();
        self.emit_prelude(kernel_names);

        // Kernel structs (unchanged, own emission) + kernel-touching function
        // bodies (this backend's own real HIP API -- fallible construction,
        // `__boring_launch`, etc. -- see `rocm::mod`'s doc comment for why the
        // general pipeline can't render these). Every OTHER item (plain
        // fn/struct/enum, top-level stmt/let folded into `boring_main`) is
        // already rendered correctly in `general_code`, spliced in below.
        for item in &program.items {
            match item {
                Item::Kernel(decl) => {
                    self.blank();
                    self.emit_kernel_struct(decl);
                }
                Item::Fn(f) if kernel_touching.contains(&f.name) => {
                    self.blank();
                    if f.name == "main" {
                        // The user's own kernel-touching `main` is emitted as
                        // `boring_main` instead, so this backend's own real
                        // `fn main()` (below) stays the sole Rust entry point.
                        let mut renamed = f.clone();
                        renamed.name = "boring_main".to_string();
                        self.emit_fn(&renamed, None);
                    } else {
                        self.emit_fn(f, None);
                    }
                }
                Item::Struct(s) => {
                    if let Some(methods) = struct_methods.get(&s.name) {
                        self.blank();
                        self.line(&format!("impl {} {{", s.name));
                        self.indent += 1;
                        for m in &s.methods {
                            if methods.contains(&m.name) {
                                self.emit_fn(m, Some(&s.name));
                            }
                        }
                        self.indent -= 1;
                        self.line("}");
                    }
                }
                _ => {}
            }
        }

        self.blank();
        self.general_code_text = general_code.to_string();
        self.out.push_str(general_code);
        self.blank();

        // `boring_main`/one of its callees uses `task:`/a channel (see
        // `TranspileOutput::needs_async_runtime`'s doc) -- this backend's host-side kernel
        // dispatch is plain blocking FFI (no `pollster`/async device setup to conflict with,
        // unlike wgpu), so wrapping the whole entry point in a tokio runtime is safe, exactly
        // like the `std` target's own `fn main()` (see `emit_top.rs`'s `emit_fn`).
        if needs_async_runtime {
            match threading {
                crate::transpiler::ThreadingMode::Single => self.line("#[tokio::main(flavor = \"current_thread\")]"),
                crate::transpiler::ThreadingMode::Multi => self.line("#[tokio::main]"),
            }
            self.line("async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {");
        } else {
            self.line("fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {");
        }
        self.fn_locals.clear();
        self.indent += 1;
        if !kernel_names.is_empty() {
            self.line("boring_gpu_init()?;");
        }
        if top_level_kernel_touching {
            // Bare top-level kernel construction/dispatch — see `rocm::mod`'s
            // doc comment and `top_level_touches_kernel`'s doc for why this
            // can't go through the general-pipeline splice.
            let mut screen_setup_emitted = false;
            let mut setup_bound = false;
            for item in &program.items {
                match item {
                    Item::Let(s) => {
                        if self.screen_var.as_deref() == Some(s.name.as_str()) {
                            // There is no Rust `Screen` type to bind -- this
                            // `let` instead triggers the one-time window/
                            // softbuffer setup (see `emit_screen_setup`).
                            if !screen_setup_emitted {
                                self.emit_screen_setup();
                                screen_setup_emitted = true;
                            }
                            continue;
                        }
                        // Built by the general pass's `__boring_screen_setup`, bound once, in order.
                        if self.setup_fields.iter().any(|(n, _)| n == &s.name) {
                            if !setup_bound {
                                setup_bound = true;
                                let pats: Vec<String> = self.setup_fields.iter().map(|(n, _)| {
                                    let m = program.items.iter().any(|i| matches!(i, Item::Let(l) if &l.name == n && l.binding.is_mutable()));
                                    format!("{}{n}", if m { "mut " } else { "" })
                                }).collect();
                                let comma = if pats.len() == 1 { "," } else { "" };
                                self.line(&format!("let ({}{comma}) = __boring_screen_setup()?;", pats.join(", ")));
                            }
                            continue;
                        }
                        let binding = if s.binding.is_mutable() { "let mut" } else { "let" };
                        let ty_ann = s.ty.as_ref().map(|t| format!(": {}", rust_type(t))).unwrap_or_default();
                        if let Some(val) = &s.value {
                            self.track_kernel_var(&s.name, val);
                            self.track_dict_var(&s.name, s.ty.as_ref(), Some(val));
                    self.track_actor_var(&s.name, s.ty.as_ref(), Some(val));
                            self.track_string_var(&s.name, s.ty.as_ref(), Some(val));
                            let rhs = self.expr(val);
                            let is_scalar = crate::transpiler::helpers::is_scalar_let_value(val, s.ty.as_ref());
                            // A mutable scalar a helper function also reads is a module `static` emitted by the
                            // general pass: `main` must go through it too, not shadow it with a local.
                            let shares_static = is_scalar && s.binding.is_mutable()
                                && self.general_code_text.contains(&format!("static {}: std::sync::LazyLock<std::sync::Mutex<", s.name.to_uppercase()));
                            if shares_static {
                                self.global_statics.insert(s.name.clone(), true);
                                self.top_level_scalars.remove(&s.name);
                                continue;
                            }
                            if is_scalar && s.binding.is_mutable() {
                                // A rebindable scalar is a real local of `main` from here on: inlining its
                                // initial value would hide every later write.
                                self.top_level_scalars.remove(&s.name);
                            } else if is_scalar {
                                self.top_level_scalars.insert(s.name.clone(), rhs.clone());
                            }
                            // A Screen program's kernel vars are wrapped in
                            // `Option<T>` -- see `screen_kvar_ref`'s doc
                            // comment for why: `__boring_launch` takes `mut
                            // self` (moves the whole kernel struct out), and
                            // every dispatch inside the render loop happens
                            // in a winit `run_return` closure that must stay
                            // `FnMut` (called once per event) -- a plain
                            // owned local can't be moved-from across
                            // repeated closure calls, only an `Option`'s
                            // `.take()` can.
                            if self.screen_var.is_some() && self.var_kernel_type.contains_key(s.name.as_str()) {
                                self.line(&format!("{} {}{} = Some({});", binding, crate::transpiler::helpers::escape_rust_keyword(&s.name), ty_ann, rhs));
                            } else {
                                if !(is_scalar && crate::transpiler::helpers::is_scalar_let_value(val, None) && s.name == s.name.to_uppercase()) { self.line(&format!("{} {}{} = {};", binding, crate::transpiler::helpers::escape_rust_keyword(&s.name), ty_ann, rhs)); }
                            }
                        }
                    }
                    Item::Stmt(stmt) => self.emit_stmt(stmt),
                    _ => {}
                }
            }
        } else if has_boring_main {
            let await_suffix = if needs_async_runtime { ".await" } else { "" };
            if boring_main_throws {
                self.line(&format!("boring_main(){}?;", await_suffix));
            } else {
                self.line(&format!("boring_main(){};", await_suffix));
            }
        }
        self.line("Ok(())");
        self.indent -= 1;
        self.line("}");
    }

    // ── Kernel struct → Rust host wrapper ─────────────────────────────────────

    fn emit_kernel_struct(&mut self, decl: &KernelDecl) {
        let name = &decl.name;

        // Struct fields.
        self.line(&format!("struct {} {{", name));
        self.indent += 1;
        self.line("__ctx: Arc<HipContext>,");
        self.line("__stream: Arc<HipStream>,");
        for field in &decl.fields {
            match field.qual {
                GpuQual::Actor | GpuQual::Local => {
                    // Block SRAM / registers — no host-side storage.
                }
                GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Const | GpuQual::Surface => {
                    let ty = self.host_field_type(field);
                    self.line(&format!("{}: {},", field.name, ty));
                }
            }
        }
        // Scalar non-GPU fields (Local without array, Const scalars).
        for field in &decl.fields {
            if matches!(field.qual, GpuQual::Local) {
                match &field.ty {
                    Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => {}
                    _ => {
                        let ty = rust_type(&field.ty);
                        self.line(&format!("{}: {},", field.name, ty));
                    }
                }
            }
        }
        self.indent -= 1;
        self.line("}");
        self.blank();

        // impl block.
        self.line(&format!("impl {} {{", name));
        self.indent += 1;

        // Constructor(s).
        for init in &decl.inits {
            self.emit_kernel_new(name, &decl.fields, init);
            self.blank();
        }
        if decl.inits.is_empty() {
            self.emit_kernel_new_default(name, &decl.fields);
            self.blank();
        }

        // Accessors for 'unified/'actor'unified fields (D2H) — both are host-visible.
        // 'surface is included too: it has no host-context counterpart, but a
        // Screen program's `screen.present(k.pixels)` needs the exact same
        // D2H readback every frame (see `host`'s Screen-support doc comment).
        for field in &decl.fields {
            if matches!(field.qual, GpuQual::Unified | GpuQual::ActorUnified | GpuQual::Surface) {
                let elem = elem_rust_type(&field.ty);
                self.line(&format!(
                    "fn read_{}(&self) -> Result<Vec<{}>, Box<dyn std::error::Error + Send + Sync>> {{",
                    field.name, elem
                ));
                self.indent += 1;
                // `clone_dtoh` issues an async D2H copy on `self.__stream`;
                // `self.__stream.synchronize()` afterward makes sure the
                // returned `Vec` is actually populated before this returns.
                self.line(&format!("let v = self.__stream.clone_dtoh(&self.{})?;", field.name));
                self.line("self.__stream.synchronize()?;");
                self.line("Ok(v)");
                self.indent -= 1;
                self.line("}");
                self.blank();
            }
        }

        // __boring_launch.
        self.emit_boring_launch(name, &decl.fields);

        self.indent -= 1;
        self.line("}");
    }

    /// An `init` parameter shadows a same-named top-level scalar (`init(..., int width)` next to
    /// `let width = 8`): the constructor must read its argument, not the inlined constant.
    fn emit_kernel_new(&mut self, name: &str, fields: &[KernelFieldDecl], init: &InitDecl) {
        let shadowed: Vec<(String, String)> = init.params.iter()
            .filter_map(|p| self.top_level_scalars.remove(&p.name).map(|v| (p.name.clone(), v)))
            .collect();
        self.emit_kernel_new_inner(name, fields, init);
        self.top_level_scalars.extend(shadowed);
    }

    fn emit_kernel_new_inner(&mut self, name: &str, fields: &[KernelFieldDecl], init: &InitDecl) {
        let buffer_flags = self.kernel_ctor_buffer_flags(name).unwrap_or_default();
        let params: Vec<String> = init.params.iter().enumerate().map(|(i, p)| {
            // A buffer-passthrough param (see `kernel_ctor_buffer_flags`) takes
            // an already-built `DeviceBuffer` directly -- the call site is
            // responsible for either MOVING a resident one through or
            // uploading a fresh one from host data via `clone_htod`, instead
            // of this constructor doing the upload itself (see
            // `emit_init_stmt`'s matching change).
            let ty = if let Some(Some((elem, read_only))) = buffer_flags.get(i) {
                if *read_only { format!("Arc<DeviceBuffer<{}>>", elem) } else { format!("DeviceBuffer<{}>", elem) }
            } else {
                p.ty.as_ref().map(|t| host_param_type(t, fields)).unwrap_or_else(|| "()".into())
            };
            format!("{}: {}", p.name, ty)
        }).collect();
        let all_params = if params.is_empty() {
            "__ctx: Arc<HipContext>".into()
        } else {
            format!("__ctx: Arc<HipContext>, {}", params.join(", "))
        };

        self.line(&format!(
            "fn new({}) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {{",
            all_params
        ));
        self.indent += 1;

        // Emit init body statements, translating field assignments into device allocations.
        for stmt in &init.body {
            self.emit_init_stmt(stmt, fields);
        }

        // Fall back: fields not set in the body get defaults.
        // We track which fields were assigned in the init body (simple heuristic: name match).
        let assigned: std::collections::HashSet<String> = init.body.iter()
            .filter_map(|s| match s {
                Stmt::Expr(e) => {
                    if let ExprKind::Assign(lhs, _) = &e.kind {
                        if let ExprKind::Var(name) = &lhs.kind { Some(name.clone()) }
                        else { None }
                    } else { None }
                }
                _ => None,
            }).collect();

        for field in fields {
            if !assigned.contains(&field.name) {
                match field.qual {
                    GpuQual::Const if matches!(field.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) => {
                        let elem = elem_rust_type(&field.ty);
                        self.line(&format!("let {}: Vec<{}> = Vec::new();", field.name, elem));
                    }
                    GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Const | GpuQual::Surface => {
                        let elem = elem_rust_type(&field.ty);
                        // Was hardcoded to `1` regardless of the field's actual
                        // shape — correct only for a genuine bare scalar-shaped
                        // buffer. A fixed-shape `LabeledArray` field left
                        // unassigned in `init()` (e.g. matrix_mul_gpu.br's `c`:
                        // "zero-initialized automatically — no assignment
                        // needed") got allocated with room for exactly one
                        // element instead of `width * height`, so the later
                        // kernel write (and any host readback) ran off the end
                        // of a 1-element buffer — confirmed on real gfx1032
                        // hardware: `index out of bounds: the len is 1 but the
                        // index is 1`. A genuinely dynamic-shape field (size
                        // resolved from a runtime `Dimension` param, not a
                        // compile-time axis) has no width/height available in
                        // this unassigned-field context either, so it keeps the
                        // previous (still wrong, but no worse) `1` fallback —
                        // see `labeled_array_total_size_expr`'s doc.
                        let count = field.ty.as_labeled_array()
                            .and_then(|(_, axes)| labeled_array_total_size_expr(axes))
                            .unwrap_or_else(|| "1".to_string());
                        let value = format!("boring_new_stream_with_priority(&__ctx, 0)?.alloc_zeros::<{}>(({}) as usize)?", elem, count);
                        if field.binding == FieldBinding::Let {
                            self.line(&format!("let {} = Arc::new({});", field.name, value));
                        } else {
                            self.line(&format!("let {} = {};", field.name, value));
                        }
                    }
                    GpuQual::Actor | GpuQual::Local => {
                        match &field.ty {
                            Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => {}
                            _ => {
                                let ty = rust_type(&field.ty);
                                let val = field.default.as_ref()
                                    .map(emit_scalar_default)
                                    .unwrap_or_else(|| "Default::default()".into());
                                self.line(&format!("let {}: {} = {};", field.name, ty, val));
                            }
                        }
                    }
                }
            }
        }

        self.line(&format!("Ok({} {{", name));
        self.indent += 1;
        // `self.__stream` used to be its own independent stream (via
        // `__ctx.default_stream()`, which always creates a brand-new HIP
        // stream — see `HipContext::new_stream`) instead of the SAME cached
        // per-priority stream every other kernel-instance operation (buffer
        // uploads in `emit_init_stmt`, and `__boring_launch`'s own dispatch)
        // uses. Two independent HIP streams have no ordering relationship to
        // each other, so `read_{field}()`'s D2H copy — issued on
        // `self.__stream` — could run before the kernel (dispatched on the
        // *other* stream) had actually written its output: a silent data
        // race, not a compile error. Confirmed on real gfx1032 hardware via
        // `examples/vector_add_gpu.br`: compiles clean, exits 0, prints all
        // 1000 lines — every one reading back `0` instead of `a[i]+b[i]`. A
        // from-scratch, boring-independent HIP program (same GPU, same
        // driver) computes the correct values, ruling out the environment —
        // see docs/rocm-backend.md's "Known limitations" entry on this fix.
        // Using the same cached stream everywhere (as this file's own
        // "Streams" doc comment already describes as the intended design)
        // makes every op on one kernel instance FIFO-ordered for free, no
        // explicit CPU-blocking sync needed between them. `.borrows `&Arc<
        // HipContext>` -- must still come BEFORE the `__ctx,` shorthand
        // below, which MOVES `__ctx` into the struct literal; Rust evaluates
        // struct-literal field initializers in the order written.
        self.line("__stream: boring_new_stream_with_priority(&__ctx, 0)?,");
        self.line("__ctx,");
        for field in fields {
            match field.qual {
                GpuQual::Actor => {} // no host field
                GpuQual::Local => {
                    match &field.ty {
                        Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => {}
                        _ => self.line(&format!("{},", field.name)),
                    }
                }
                _ => self.line(&format!("{},", field.name)),
            }
        }
        self.indent -= 1;
        self.line("})");
        self.indent -= 1;
        self.line("}");
    }

    fn emit_kernel_new_default(&mut self, name: &str, fields: &[KernelFieldDecl]) {
        self.line("fn new(__ctx: Arc<HipContext>) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {");
        self.indent += 1;
        for field in fields {
            match field.qual {
                GpuQual::Const if matches!(field.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) => {
                    let elem = elem_rust_type(&field.ty);
                    self.line(&format!("let {}: Vec<{}> = Vec::new();", field.name, elem));
                }
                GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Const | GpuQual::Surface => {
                    let elem = elem_rust_type(&field.ty);
                    // Same fixed-shape sizing fix as `emit_kernel_new`'s
                    // identical arm — see its doc comment.
                    let count = field.ty.as_labeled_array()
                        .and_then(|(_, axes)| labeled_array_total_size_expr(axes))
                        .unwrap_or_else(|| "1".to_string());
                    self.line(&format!(
                        "let {} = boring_new_stream_with_priority(&__ctx, 0)?.alloc_zeros::<{}>(({}) as usize)?;",
                        field.name, elem, count
                    ));
                }
                GpuQual::Actor => {}
                GpuQual::Local => {
                    match &field.ty {
                        Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => {}
                        _ => {
                            let ty = rust_type(&field.ty);
                            let val = field.default.as_ref()
                                .map(emit_scalar_default)
                                .unwrap_or_else(|| "Default::default()".into());
                            self.line(&format!("let {}: {} = {};", field.name, ty, val));
                        }
                    }
                }
            }
        }
        self.line(&format!("Ok({} {{", name));
        self.indent += 1;
        self.line("__stream: boring_new_stream_with_priority(&__ctx, 0)?,");
        self.line("__ctx,");
        for field in fields {
            match field.qual {
                GpuQual::Actor => {}
                GpuQual::Local => match &field.ty {
                    Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => {}
                    _ => self.line(&format!("{},", field.name)),
                },
                _ => self.line(&format!("{},", field.name)),
            }
        }
        self.indent -= 1;
        self.line("})");
        self.indent -= 1;
        self.line("}");
    }

    fn emit_init_stmt(&mut self, stmt: &Stmt, fields: &[KernelFieldDecl]) {
        match stmt {
            Stmt::Expr(e) => {
                if let ExprKind::Assign(lhs, rhs) = &e.kind {
                    if let ExprKind::Var(fname) = &lhs.kind {
                        // Is this a GPU-memory field?
                        if let Some(field) = fields.iter().find(|f| &f.name == fname) {
                            match field.qual {
                                GpuQual::Const if matches!(field.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) => {
                                    // 'const array field: store as Vec<T> on host.
                                    // The data is uploaded to __constant__ memory in __boring_launch.
                                    let elem = elem_rust_type(&field.ty);
                                    match &rhs.kind {
                                        ExprKind::Array(elems) => {
                                            let lit: Vec<String> = elems.iter().map(|e| self.expr(e)).collect();
                                            self.line(&format!(
                                                "let {}: Vec<{}> = vec![{}];",
                                                fname, elem, lit.join(", ")
                                            ));
                                        }
                                        _ => {
                                            let rhs_s = self.expr(rhs);
                                            self.line(&format!(
                                                "let {}: Vec<{}> = {}.to_vec();",
                                                fname, elem, rhs_s
                                            ));
                                        }
                                    }
                                    return;
                                }
                                // Scalar `'const`/`'local` field — a plain kernel-launch
                                // parameter, no device upload at all.
                                GpuQual::Const | GpuQual::Local
                                    if !matches!(field.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) =>
                                {
                                    let ty = rust_type(&field.ty);
                                    let rhs_s = self.expr(rhs);
                                    self.line(&format!("let {}: {} = {};", fname, ty, rhs_s));
                                    return;
                                }
                                GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface => {
                                    // Check if RHS is an `ArrayFill` / `[..n]` pattern.
                                    match &rhs.kind {
                                        ExprKind::ArrayFill { value: _, count } | ExprKind::ArrayAlloc { count } => {
                                            let n = self.expr(count);
                                            let elem = elem_rust_type(&field.ty);
                                            // A Screen program's 'surface buffer starts
                                            // randomized, not zeroed -- same fixed-seed
                                            // xorshift formula as `cuda::host`'s identical
                                            // fix (see its doc comment), uploaded via
                                            // `clone_htod` instead of `alloc_zeros`.
                                            if matches!(field.qual, GpuQual::Surface) && self.screen_var.is_some() {
                                                self.line(&format!("let {fname} = {{"));
                                                self.indent += 1;
                                                self.line("let mut __rng: u64 = 0x12345678ABCDEF01u64;");
                                                self.line(&format!("let __n = ({n}) as usize;"));
                                                self.line(&format!("let __seed: Vec<{elem}> = (0..__n).map(|_| {{ __rng ^= __rng << 13; __rng ^= __rng >> 7; __rng ^= __rng << 17; if __rng % 10 < 3 {{ 1 }} else {{ 0 }} }}).collect();"));
                                                let __up = format!("boring_new_stream_with_priority(&__ctx, 0)?.clone_htod::<{elem}>(&__seed)?");
                                                self.line(&if field.binding == FieldBinding::Let { format!("Arc::new({__up})") } else { __up });
                                                self.indent -= 1;
                                                self.line("};");
                                                return;
                                            }
                                            let value = format!("boring_new_stream_with_priority(&__ctx, 0)?.alloc_zeros::<{}>({} as usize)?", elem, n);
                                            let value = if field.binding == FieldBinding::Let { format!("Arc::new({value})") } else { value };
                                            self.line(&format!("let {} = {};", fname, value));
                                            return;
                                        }
                                        ExprKind::Array(elems) => {
                                            let elem = elem_rust_type(&field.ty);
                                            let lit: Vec<String> = elems.iter().map(|e| self.expr(e)).collect();
                                            let value = format!("boring_new_stream_with_priority(&__ctx, 0)?.clone_htod::<{}>(&vec![{}])?", elem, lit.join(", "));
                                            let value = if field.binding == FieldBinding::Let { format!("Arc::new({value})") } else { value };
                                            self.line(&format!("let {} = {};", fname, value));
                                            return;
                                        }
                                        _ => {
                                            // A bare `field = param` assignment (this codebase's
                                            // only real pattern here) means the constructor's
                                            // OWN param type is already `DeviceBuffer<T>` -- see
                                            // `kernel_ctor_buffer_flags`, which the call site
                                            // consults to decide the SAME thing when building
                                            // the argument. Anything else (a computed
                                            // expression) falls back to the old upload-from-
                                            // Vec behavior.
                                            if matches!(&rhs.kind, ExprKind::Var(_)) {
                                                let rhs_s = self.expr(rhs);
                                                self.line(&format!("let {} = {};", fname, rhs_s));
                                            } else {
                                                let rhs_s = self.expr(rhs);
                                                let elem = elem_rust_type(&field.ty);
                                                let value = format!("boring_new_stream_with_priority(&__ctx, 0)?.clone_htod::<{}>(&{})?", elem, rhs_s);
                                                let value = if field.binding == FieldBinding::Let { format!("Arc::new({value})") } else { value };
                                                self.line(&format!("let {} = {};", fname, value));
                                            }
                                            return;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                // Generic stmt.
                let s = self.expr(e);
                self.line(&format!("{};", s));
            }
            Stmt::Let(s) => {
                self.tenv.track_local(&s.name, s.ty.as_ref(), s.value.as_ref(), self.self_type.as_deref());
                let binding = if s.binding.is_mutable() { "let mut" } else { "let" };
                if let Some(val) = &s.value {
                    let rhs = self.expr(val);
                    self.line(&format!("{} {} = {};", binding, crate::transpiler::helpers::escape_rust_keyword(&s.name), rhs));
                }
            }
            _ => self.emit_stmt(stmt),
        }
    }

    /// Opt-in rocBLAS path for the native tensor kernels (`algorithm = "rocblas"`). The
    /// scalar kernel the dispatch would launch anyway stays as the fallback when rocBLAS
    /// reports an error; it is emitted right after this block by `emit_boring_launch`.
    fn emit_rocblas_attempt(&mut self, name: &str, fields: &[KernelFieldDecl]) {
        let ptr = |field: &str| format!("self.{field}.ptr");
        if name.starts_with("BoringTensorHostNative") {
            let Some(decl) = self.kernel_decls.get(name).cloned() else { return };
            let Some(entry) = decl.methods.iter().find(|method| method.name.is_empty()) else { return };
            let Some(call) = entry.body.iter().find_map(|stmt| match stmt {
                Stmt::Expr(expr) if crate::checker::tensor::is_tensor_call(expr) => Some(expr),
                _ => None,
            }) else { return };
            let Ok(op) = crate::checker::tensor::resolve(call, &decl) else { return };
            self.line(&format!(
                "if boring_rocblas_sgemm(&stream, {}, {}i32, {}i32, {}i32, {}, {}, {}, {}) {{",
                op.transpose_b, op.m, op.n, op.k, ptr("a"), ptr("b"), ptr("c"), op.accumulate,
            ));
            self.indent += 1;
            self.line("return Ok(KernelHandle { inner: self, stream });");
            self.indent -= 1;
            self.line("}");
            return;
        }
        // Dynamic float linear: C[m,n] = A[m,k] * W[n,k]^T, then the row-broadcast bias.
        self.line(&format!(
            "if boring_rocblas_sgemm(&stream, true, self.m as i32, self.n as i32, self.k as i32, {}, {}, {}, false) {{",
            ptr("a"), ptr("b"), ptr("c"),
        ));
        self.indent += 1;
        if fields.iter().any(|field| field.name == "bias") {
            self.line(&format!("let func = BORING_MODULE.get().unwrap().load_function(\"{name}_bias_kernel\")?;"));
            self.line("let total = (self.m as i64) * (self.n as i64);");
            self.line("let cfg = LaunchConfig { block_dim: (256, 1, 1), grid_dim: (((total + 255) / 256) as u32, 1, 1), shared_mem_bytes: 0 };");
            self.line("let mut launcher = stream.launch_builder(&func);");
            for f in fields {
                match f.qual {
                    GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface => {
                        if f.binding == FieldBinding::Let {
                            self.line(&format!("launcher.arg(&*self.{});", f.name));
                        } else {
                            self.line(&format!("launcher.arg(&mut self.{});", f.name));
                        }
                    }
                    GpuQual::Local | GpuQual::Const => self.line(&format!("launcher.arg(&self.{});", f.name)),
                    GpuQual::Actor => {}
                }
            }
            self.line("unsafe { launcher.launch(cfg) }?;");
        }
        self.line("return Ok(KernelHandle { inner: self, stream });");
        self.indent -= 1;
        self.line("}");
    }

    fn emit_boring_launch(&mut self, name: &str, fields: &[KernelFieldDecl]) {
        // Auto grid sizing: when the first field is a device array ('unified/'global/
        // 'actor'global), `grid_dim` becomes optional and is derived from its length
        // (1D) or, for a fixed-shape LabeledArray field, from its axis sizes (2D/3D).
        let auto_grid_field: Option<&KernelFieldDecl> = fields.iter().find(|f| {
            matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface)
                && (matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || f.ty.as_labeled_array().is_some())
        });

        if let Some(field) = auto_grid_field {
            self.line(
                "fn __boring_launch(mut self, block_dim: (u32,u32,u32), grid_dim: Option<(u32,u32,u32)>, after: &[&Arc<HipStream>], priority: i32) \
                 -> Result<KernelHandle<Self>, Box<dyn std::error::Error + Send + Sync>> {"
            );
            self.indent += 1;
            // A `'surface` field paired with a sibling `Dimension` field
            // needs a genuinely 2D grid — the naive 1D length-based
            // fallback below launches only `block_dim.1` rows total
            // (grid_dim.y stays 1), computing just the top strip of the
            // image. Found on real ROCm hardware (RX 6600, see
            // docs/rocm-backend.md's Screen section) — mirrors Metal's
            // identical, already-working `dim_field` branch.
            let dim_field = if matches!(field.qual, GpuQual::Surface) {
                fields.iter().find(|f| matches!(&f.ty, Type::Named(n) if n == "Dimension")).map(|f| f.name.clone())
            } else {
                None
            };
            self.line("let grid_dim = grid_dim.unwrap_or_else(|| {");
            self.indent += 1;
            if let Some((_, axes)) = field.ty.as_labeled_array() {
                self.line(&labeled_array_grid_dim_expr(axes));
            } else if let Some(shadows) = desugared_labeled_array_shadow_fields(&field.name, fields) {
                let (gx, gy, gz) = shadow_grid_axes("self", &shadows, ["block_dim.0", "block_dim.1", "block_dim.2"]);
                self.line(&format!("({gx}, {gy}, {gz})"));
            } else if let Some(df) = dim_field {
                self.line(&format!("let __w = self.{}.width; let __h = self.{}.height;", df, df));
                self.line("((__w + block_dim.0 - 1) / block_dim.0, (__h + block_dim.1 - 1) / block_dim.1, 1)");
            } else {
                self.line(&format!("let n = self.{}.len() as u32;", field.name));
                self.line("((n + block_dim.0 - 1) / block_dim.0, 1, 1)");
            }
            self.indent -= 1;
            self.line("});");
        } else {
            self.line(
                "fn __boring_launch(mut self, block_dim: (u32,u32,u32), grid_dim: (u32,u32,u32), after: &[&Arc<HipStream>], priority: i32) \
                 -> Result<KernelHandle<Self>, Box<dyn std::error::Error + Send + Sync>> {"
            );
            self.indent += 1;
        }
        // Compute smem_bytes from dynamic 'shared fields (extern __shared__ T arr[]).
        // Statically-sized 'shared ArrayN fields embed their size in the kernel declaration
        // and do not contribute to smem_bytes.
        let dyn_shared_terms: Vec<String> = fields.iter()
            .filter(|f| matches!(f.qual, GpuQual::Actor))
            .filter_map(|f| {
                if let Type::Array(inner) = &f.ty {
                    let sz = elem_size_bytes(inner);
                    Some(format!("block_dim.0 as usize * {}", sz))
                } else {
                    None
                }
            })
            .collect();
        let smem_expr = if dyn_shared_terms.is_empty() {
            "0u32".into()
        } else {
            format!("({}) as u32", dyn_shared_terms.join(" + "))
        };
        self.line(&format!("let smem_bytes: u32 = {};", smem_expr));
        self.line("let cfg = LaunchConfig {");
        self.indent += 1;
        self.line("block_dim,");
        self.line("grid_dim,");
        self.line("shared_mem_bytes: smem_bytes,");
        self.indent -= 1;
        self.line("};");
        // Get function from the global module, fork a fresh stream, order it
        // after dependency streams GPU-side, then launch.
        self.line(&format!(
            "let func = BORING_MODULE.get().unwrap().load_function(\"{}_kernel\")?;",
            name
        ));
        self.line("let stream = boring_new_stream_with_priority(&self.__ctx, priority)?;");
        // GPU-side stream ordering (`hipStreamWaitEvent`, non-blocking on the
        // CPU) instead of a CPU-blocking `dep.synchronize()?`.
        self.line("for dep in after { stream.join(dep)?; }");

        if self.rocblas && (name.starts_with("BoringTensorHostNative") || name.starts_with("BoringTensorDynamicFloatNative")) {
            self.emit_rocblas_attempt(name, fields);
        }

        // Upload 'const fixed-size arrays (and fixed-shape Image/Volume) to
        // __constant__ memory before launch.
        for f in fields {
            if matches!(f.qual, GpuQual::Const) && (matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || f.ty.as_labeled_array().is_some()) {
                self.line(&format!(
                    "if !self.{name}.is_empty() {{",
                    name = f.name
                ));
                self.indent += 1;
                self.line(&format!(
                    "BORING_MODULE.get().unwrap().upload_constant(&stream, \"{name}\", &self.{name})?;",
                    name = f.name
                ));
                self.indent -= 1;
                self.line("}");
            }
        }

        // Build the launcher — one .arg() call per kernel parameter.
        self.line("let mut launcher = stream.launch_builder(&func);");
        for f in fields {
            match f.qual {
                GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface => {
                    if f.binding == FieldBinding::Let {
                        self.line(&format!("launcher.arg(&*self.{});", f.name));
                    } else {
                        self.line(&format!("launcher.arg(&mut self.{});", f.name));
                    }
                }
                GpuQual::Const => {
                    if !matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) && f.ty.as_labeled_array().is_none() {
                        // Scalar 'const: passed as a kernel parameter.
                        self.line(&format!("launcher.arg(&self.{});", f.name));
                    }
                    // Array/LabeledArray 'const: uploaded to __constant__ memory above, not a parameter.
                }
                GpuQual::Local => {
                    if !matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) && f.ty.as_labeled_array().is_none() {
                        self.line(&format!("launcher.arg(&self.{});", f.name));
                    }
                }
                GpuQual::Actor => {}
            }
        }
        self.line("unsafe { launcher.launch(cfg) }?;");

        self.line("Ok(KernelHandle { inner: self, stream })");
        self.indent -= 1;
        self.line("}");
    }

    // ── Regular items ──────────────────────────────────────────────────────────

    fn emit_fn(&mut self, f: &FnDecl, self_ty: Option<&str>) {
        if f.is_native { return; }
        self.fn_locals = f.params.iter().map(|p| p.name.clone()).collect();
        crate::transpiler::helpers::collect_local_decl_names(&f.body, &mut self.fn_locals);
        let vis = if f.is_pub { "pub " } else { "" };
        let borrow_flags = if self_ty.is_none() { self.fn_gpu_borrow_params.get(&f.name).cloned().unwrap_or_default() } else { Vec::new() };
        let params: Vec<String> = f.params.iter().enumerate().map(|(pi, p)| {
            let name = if p.mutable { format!("mut {}", crate::transpiler::helpers::escape_rust_keyword(&p.name)) } else { crate::transpiler::helpers::escape_rust_keyword(&p.name) };
            match &p.ty {
                Some(ty) => {
                    let base = if is_gpu_array_param(ty) {
                        format!("{}BoringKernelArg<{}>", if borrow_flags.get(pi).copied().unwrap_or(false) { "&" } else { "" }, elem_rust_type(ty))
                    } else if is_string_type(ty) {
                        self.string_rust_type.clone()
                    } else { rust_type(ty) };
                    let rendered = if is_ref_worthy_type(ty, &self.struct_names) {
                        format!("&{}{}", if p.grants_content_mut() { "mut " } else { "" }, base)
                    } else {
                        base
                    };
                    format!("{}: {}", name, rendered)
                }
                None => name,
            }
        }).collect();
        let all_params = match self_ty {
            Some(_) => {
                let s = if f.mutating { "&mut self" } else { "&self" };
                if params.is_empty() { s.to_string() } else { format!("{}, {}", s, params.join(", ")) }
            }
            None => params.join(", "),
        };
        let resident_elem = f.return_ty.as_ref().and_then(|t| t.gpu_resident_qual().map(|_| elem_rust_type(t)));
        let resident_tuple = self.fn_returns_resident_tuple.get(&f.name).cloned();
        let plain_ret = crate::transpiler::gpu_common::resident_return_type(
            f.return_ty.as_ref(), resident_elem.as_deref(), resident_tuple.as_ref(),
            elem_rust_type, rust_type,
        );
        let ret_is_unit = plain_ret == "()";
        let ret = if f.throws {
            format!("Result<{}, Box<dyn std::error::Error + Send + Sync>>", plain_ret)
        } else {
            plain_ret
        };
        let sig = format!("{}fn {}({}) -> {}", vis, crate::transpiler::helpers::escape_rust_keyword(&f.name), all_params, ret);
        if f.body.is_empty() {
            self.line(&format!("{} {{}}", sig));
            return;
        }
        self.line(&format!("{} {{", sig));
        self.indent += 1;
        let outer_self_type = self.self_type.take();
        self.self_type = self_ty.map(|s| s.to_string());
        let outer_tenv_locals = self.tenv.take_locals();
        for p in &f.params { self.tenv.track_param(p); }
        let outer_in_throws = self.in_throws;
        self.in_throws = f.throws;
        let outer_in_resident_return = self.in_resident_return;
        self.in_resident_return = resident_elem.is_some();
        let outer_in_resident_tuple_return = self.in_resident_tuple_return.take();
        self.in_resident_tuple_return = resident_tuple;
        let outer_ref_params = std::mem::take(&mut self.ref_params);
        let outer_resident_locals = std::mem::take(&mut self.resident_locals);
        let outer_borrowed_gpu_params = std::mem::take(&mut self.borrowed_gpu_params);
        for (pi, p) in f.params.iter().enumerate() {
            if let Some(ty) = &p.ty {
                if is_gpu_array_param(ty) {
                    self.resident_locals.insert(p.name.clone());
                    if borrow_flags.get(pi).copied().unwrap_or(false) { self.borrowed_gpu_params.insert(p.name.clone()); }
                } else if is_ref_worthy_type(ty, &self.struct_names) {
                    self.ref_params.insert(p.name.clone());
                }
            }
        }
        self.emit_fn_tail_block(&f.body, ret_is_unit);
        self.self_type = outer_self_type;
        self.tenv.restore_locals(outer_tenv_locals);
        self.in_throws = outer_in_throws;
        self.in_resident_return = outer_in_resident_return;
        self.in_resident_tuple_return = outer_in_resident_tuple_return;
        self.ref_params = outer_ref_params;
        self.resident_locals = outer_resident_locals;
        self.borrowed_gpu_params = outer_borrowed_gpu_params;
        self.indent -= 1;
        self.line("}");
    }

    // ── Statements ─────────────────────────────────────────────────────────────

    fn emit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(s) => {
                self.tenv.track_local(&s.name, s.ty.as_ref(), s.value.as_ref(), self.self_type.as_deref());
                let binding = if s.binding.is_mutable() { "let mut" } else { "let" };
                let explicit_resident = s.ty.as_ref().is_some_and(|t| t.without_mut().gpu_resident_qual().is_some());
                let resident_call = matches!(&s.value.as_ref().map(|v| &v.kind), Some(ExprKind::Call(callee, _))
                    if matches!(&callee.kind, ExprKind::Var(n) if self.fn_returns_resident.contains_key(n.as_str())));
                let is_resident_preserving = explicit_resident && (resident_call || self.in_resident_return);
                let ty_ann = if is_resident_preserving {
                    self.resident_locals.insert(s.name.clone());
                    s.ty.as_ref().map(|t| format!(": BoringKernelArg<{}>", elem_rust_type(t.without_mut()))).unwrap_or_default()
                } else {
                    s.ty.as_ref().map(|t| format!(": {}", rust_type(t))).unwrap_or_default()
                };
                if let Some(val) = &s.value {
                    self.track_kernel_var(&s.name, val);
                    self.track_dict_var(&s.name, s.ty.as_ref(), Some(val));
                    self.track_actor_var(&s.name, s.ty.as_ref(), Some(val));
                    self.track_string_var(&s.name, s.ty.as_ref(), Some(val));
                    if is_resident_preserving { self.suppress_resident_materialize = true; }
                    let actor_rhs = self.actor_literal(s.ty.as_ref(), val);
                    let rhs = if let Some(r) = actor_rhs { r } else if is_resident_preserving && !resident_call { format!("BoringKernelArg::Host({})", self.expr(val)) } else { self.expr(val) };
                    self.line(&format!("{} {}{} = {};", binding, crate::transpiler::helpers::escape_rust_keyword(&s.name), ty_ann, rhs));
                } else {
                    self.track_dict_var(&s.name, s.ty.as_ref(), None);
                    self.track_actor_var(&s.name, s.ty.as_ref(), None);
                    self.track_string_var(&s.name, s.ty.as_ref(), None);
                    self.line(&format!("{} {}{};", binding, crate::transpiler::helpers::escape_rust_keyword(&s.name), ty_ann));
                }
            }
            Stmt::LetDestructure(s) => {
                let binding = if s.binding.is_mutable() { "let mut" } else { "let" };
                let names: Vec<String> = s.bindings.iter().map(|b| crate::transpiler::helpers::escape_rust_keyword(&b.name)).collect();
                let rhs = self.expr(&s.value);
                self.line(&format!("{} ({}) = {};", binding, names.join(", "), rhs));
            }
            Stmt::Match(m) => {
                let s = self.emit_match_expr(m);
                self.line(&format!("{};", s));
            }
            Stmt::Expr(e) => {
                match &e.kind {
                    ExprKind::Assign(lhs, rhs) => {
                        if let ExprKind::Index(obj, idx) = &lhs.kind {
                            if self.is_dict_obj(obj) {
                                let obj_s = self.expr(obj);
                                let idx_s = self.expr(idx);
                                let idx_s = if matches!(idx.kind, ExprKind::Str(_)) && self.is_actor_coll(obj) { if matches!(obj.kind, ExprKind::Field(..)) { format!("std::sync::Arc::<str>::from({idx_s})") } else { format!("{idx_s}.to_string()") } } else { idx_s };
                                let rhs_s = self.actor_store_rhs(obj, rhs);
                                self.line(&format!("{}.insert(({}).clone(), ({}).clone());", obj_s, idx_s, rhs_s));
                                return;
                            }
                            let obj_s = self.expr(obj);
                            let idx_s = self.expr(idx);
                            let rhs_s = self.actor_store_rhs(obj, rhs);
                            self.line(&format!("{}[({}) as usize] = {};", obj_s, idx_s, rhs_s));
                            return;
                        }
                        let l = self.emit_assign_target(lhs);
                        let r = self.emit_assign_rhs(lhs, rhs);
                        self.line(&format!("{} = {};", l, r));
                    }
                    _ => {
                        let s = self.expr(e);
                        self.line(&format!("{};", s));
                    }
                }
            }
            Stmt::Return(r) => {
                if let Some(val) = &r.value {
                    let s = if self.in_resident_return {
                        self.try_resident_field_expr(val).unwrap_or_else(|| {
                            let s = self.expr(val);
                            format!("BoringKernelArg::Host({})", s)
                        })
                    } else {
                        self.expr(val)
                    };
                    if self.in_throws { self.line(&format!("return Ok({});", s)); }
                    else { self.line(&format!("return {};", s)); }
                } else if self.in_throws {
                    self.line("return Ok(());");
                } else {
                    self.line("return;");
                }
            }
            Stmt::Guard(g) => {
                match &g.cond {
                    GuardCond::Expr(cond) => {
                        let c = self.expr(cond);
                        self.line(&format!("if !({}) {{", c));
                        self.indent += 1;
                        for s in &g.else_body { self.emit_stmt(s); }
                        self.indent -= 1;
                        self.line("}");
                    }
                    // `guard let x = expr else: body` / the `guard let x else: body`
                    // shorthand (parser desugars it to `CondClause::Let(x, Var(x))`,
                    // rebinding an already-`Option`-typed `x` to its unwrapped form —
                    // see `parse_guard_stmt`). Only a single `let` clause is needed by
                    // this codebase's own kernel-touching functions (no comma-chained
                    // `guard let a = .., let b = ..`); that combination still falls to
                    // the diagnostic below rather than being silently mishandled.
                    GuardCond::Clauses(clauses) if clauses.len() == 1 && matches!(&clauses[0], CondClause::Let(..)) => {
                        let CondClause::Let(name, value) = &clauses[0] else { unreachable!() };
                        let val = self.expr(value);
                        let name_esc = crate::transpiler::helpers::escape_rust_keyword(name);
                        self.line(&format!("let Some({name_esc}) = ({val}) else {{"));
                        self.indent += 1;
                        for s in &g.else_body { self.emit_stmt(s); }
                        self.indent -= 1;
                        self.line("};");
                    }
                    _ => {
                        let (line, col) = stmt.line_col();
                        crate::transpiler::helpers::report_unsupported(line, col,
                            "this statement is not supported in ROCm host code — use `let`/assignment/`if`/`for`/`while`/`return`/`throw`, \
                             and `guard <cond> else:` (not `guard let`)");
                    }
                }
            }
            Stmt::Throw(t) => {
                if self.in_throws {
                    let msg = t.value.as_ref().map(|v| self.expr(v)).unwrap_or_else(|| "\"error\"".into());
                    self.line(&format!("return Err(({}).into());", msg));
                } else {
                    let msg = t.value.as_ref().map(|v| self.expr(v)).unwrap_or_else(|| "\"error\"".into());
                    self.line(&format!("panic!(\"{{}}\", {});", msg));
                }
            }
            Stmt::If(i) => {
                for (idx, (cond, body)) in i.branches.iter().enumerate() {
                    let c = self.expr(cond);
                    if idx == 0 { self.line(&format!("if {} {{", c)); }
                    else        { self.line(&format!("}} else if {} {{", c)); }
                    self.indent += 1;
                    for s in body { self.emit_stmt(s); }
                    self.indent -= 1;
                }
                if let Some(else_body) = &i.else_body {
                    self.line("} else {");
                    self.indent += 1;
                    for s in else_body { self.emit_stmt(s); }
                    self.indent -= 1;
                }
                self.line("}");
            }
            Stmt::While(w) => {
                let c = self.expr(&w.condition);
                self.line(&format!("while {} {{", c));
                self.indent += 1;
                for s in &w.body { self.emit_stmt(s); }
                self.indent -= 1;
                self.line("}");
            }
            Stmt::For(f) => {
                let is_enumerate = f.vars.len() >= 2;
                let var = if is_enumerate {
                    format!("({}, {})", crate::transpiler::helpers::escape_rust_keyword(&f.vars[0]), crate::transpiler::helpers::escape_rust_keyword(&f.vars[1]))
                } else {
                    f.vars.first().map(|v| crate::transpiler::helpers::escape_rust_keyword(v)).unwrap_or_else(|| "_i".into())
                };
                match &f.iterable.kind {
                    ExprKind::Range { start, end, inclusive } => {
                        let lo = self.expr(start);
                        let hi = self.expr(end);
                        let range = if *inclusive { format!("{}..={}", lo, hi) }
                                    else          { format!("{}..{}", lo, hi) };
                        self.line(&format!("for {} in {} {{", var, range));
                    }
                    _ => {
                        let iter = self.expr(&f.iterable);
                        if is_enumerate {
                            self.line(&format!("for {} in {}.iter().cloned().enumerate() {{", var, iter));
                        } else {
                            self.line(&format!("for {} in {}.iter().cloned() {{", var, iter));
                        }
                    }
                }
                self.indent += 1;
                for s in &f.body { self.emit_stmt(s); }
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Break(_label, _val) => self.line("break;"),
            Stmt::Continue(_label)    => self.line("continue;"),
            Stmt::Comment(_)          => {}
            Stmt::KernelBlock(kb) => self.emit_kernel_block(&kb.body),
            // `with buf: body` — was falling through to the `_` catch-all below,
            // silently dropping the entire body (confirmed on real gfx1032
            // hardware: `examples/vector_add_gpu.br` compiled and ran clean —
            // kernel launch, readback, exit 0 — but printed nothing, because its
            // whole result-printing loop lives inside a `with result:` block).
            // The generic (non-GPU) `emit_with` acquires/writes-back GPU-resident
            // vars around the body for targets that track residency (see its own
            // doc comment); this backend has no such residency model — a `with`
            // name here is always an already fully host-materialized local (e.g.
            // `let result = k.result` already did the full `clone_dtoh` before
            // this statement runs). So the correct behavior is exactly the
            // generic emitter's own documented "no-op degradation" for
            // unqualified names: just emit the body in its own scope, with no
            // acquire/write-back codegen — see docs/scoped-access-blocks.md,
            // "Cross-target behavior".
            Stmt::With(w) => {
                self.line("{");
                self.indent += 1;
                for s in &w.body { self.emit_stmt(s); }
                self.indent -= 1;
                self.line("}");
            }
            _ => { {
                    let (line, col) = stmt.line_col();
                    crate::transpiler::helpers::report_unsupported(line, col,
                        "this statement is not supported in ROCm host code — use `let`/assignment/`if`/`for`/`while`/`return`/`throw`, \
                         and `guard <cond> else:` (not `guard let`)");
                } }
        }
    }

    fn emit_kernel_block(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            match stmt {
                Stmt::Expr(e) => {
                    // `k(block = N)` inside kernel: — desugar to k.__boring_launch(...)
                    if let Some(launch) = self.try_emit_kernel_launch_call(e) {
                        self.line(&format!("{launch};"));
                    } else {
                        let s = self.expr(e);
                        self.line(&format!("{s};"));
                    }
                }
                Stmt::Loop(l) => {
                    if self.screen_var.is_some() {
                        // A `Screen` program's `kernel: loop:` drives the
                        // window's event loop instead of a bare Rust `loop`.
                        self.emit_render_loop(&l.body);
                    } else {
                        self.line("loop {");
                        self.indent += 1;
                        for s in &l.body { self.emit_stmt(s); }
                        self.indent -= 1;
                        self.line("}");
                    }
                }
                other => self.emit_stmt(other),
            }
        }
    }

    /// If `expr` is `k(block = N[, after = [...]])` where `k` is a tracked kernel
    /// variable, return the `__boring_launch(...)` call string. Otherwise `None`.
    fn try_emit_kernel_launch_call(&mut self, expr: &Expr) -> Option<String> {
        let ExprKind::Call(callee, args) = &expr.kind else { return None; };
        let ExprKind::Var(var_name) = &callee.kind else { return None; };
        let has_block = args.iter().any(|a| a.label.as_deref() == Some("block"));
        if !has_block { return None; }
        let is_kernel = self.var_kernel_type.contains_key(var_name.as_str())
            || self.kernel_names.contains(var_name.as_str());
        if !is_kernel { return None; }
        let kernel_type = self.var_kernel_type.get(var_name.as_str()).cloned()
            .or_else(|| Some(var_name.clone()));
        // Same `auto_grid_field` check as `emit_boring_launch`/`ExprKind::KernelLaunch`
        // above — must include `.as_labeled_array()` too, see that arm's doc comment.
        let auto_grid = kernel_type
            .as_ref()
            .and_then(|t| self.kernel_decls.get(t))
            .map(|decl| decl.fields.iter().any(|f|
                matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface)
                && (matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || f.ty.as_labeled_array().is_some())))
            .unwrap_or(false);
        let block = args.iter().find(|a| a.label.as_deref() == Some("block"))
            .map(|a| self.dim3_expr(&a.value))
            .unwrap_or_else(|| "(1, 1, 1)".into());
        let after_arg = match args.iter().find(|a| a.label.as_deref() == Some("after")) {
            None => "&[]".into(),
            Some(a) => match &a.value.kind {
                ExprKind::Array(elems) => {
                    let refs: Vec<String> = elems.iter()
                        .map(|e| format!("&{}.__stream", self.expr(e)))
                        .collect();
                    format!("&[{}]", refs.join(", "))
                }
                _ => { let s = self.expr(&a.value); format!("&[&{s}.__stream]") }
            },
        };
        let grid: String = if let Some(g) = args.iter().find(|a| a.label.as_deref() == Some("grid")) {
            if auto_grid { format!("Some({})", self.dim3_expr(&g.value)) }
            else { self.dim3_expr(&g.value) }
        } else if auto_grid { "None".into() } else { "(1, 1, 1)".into() };
        let priority_arg: String = match args.iter().find(|a| a.label.as_deref() == Some("priority")) {
            None => "0i32".into(),
            Some(a) => match &a.value.kind {
                ExprKind::Str(s) => match s.as_str() {
                    "high"   => "-1i32".into(),
                    "low"    =>  "1i32".into(),
                    _        =>  "0i32".into(),
                },
                _ => "0i32".into(),
            },
        };
        // Every dispatch shares one persistent, FIFO-ordered stream per
        // priority (see `boring_new_stream_with_priority`'s doc), so a later
        // dispatch on the same stream is already correctly ordered after this
        // one -- this just unwraps the `KernelHandle` via `.inner` directly.
        // Inside a `Screen` render loop, this statement runs inside a winit
        // `run_return` closure returning `()`, not `Result<(), _>` like the
        // rest of `fn main()` -- a bare `?` won't compile there (see
        // `in_render_loop`'s doc comment), so fall back to `.expect(...)`.
        // The kernel var is also `Option<T>`-wrapped there (see the top-level
        // `Item::Let` loop's doc comment) -- `__boring_launch` takes `mut
        // self` (a full move), which an `FnMut` closure can only do via
        // `.take()`+put-back, not a bare reassignment of an owned local.
        if self.in_render_loop {
            Some(format!(
                "{var_name} = Some({var_name}.take().unwrap().__boring_launch({block}, {grid}, {after_arg}, {priority_arg}).expect(\"rocm: kernel dispatch failed\").inner)"
            ))
        } else {
            Some(format!("{var_name} = {var_name}.__boring_launch({block}, {grid}, {after_arg}, {priority_arg})?.inner"))
        }
    }

    fn emit_fn_tail_block(&mut self, stmts: &[Stmt], ret_is_unit: bool) {
        let len = stmts.iter().rposition(|s| !matches!(s, Stmt::Comment(_))).map_or(0, |i| i + 1);
        if len == 0 {
            if self.in_throws && ret_is_unit {
                self.line("Ok(())");
            }
            return;
        }
        for (idx, s) in stmts.iter().enumerate().take(len) {
            if idx + 1 == len {
                self.emit_fn_tail_stmt(s, ret_is_unit);
            } else {
                self.emit_stmt(s);
            }
        }
    }

    fn emit_fn_tail_stmt(&mut self, stmt: &Stmt, ret_is_unit: bool) {
        if self.in_throws {
            if let Stmt::Expr(e) = stmt {
                let wrapped = if let Some(tuple) = self.try_resident_tuple_expr(e) {
                    tuple
                } else if self.in_resident_return {
                    match &e.kind { ExprKind::Var(name) if self.resident_locals.contains(name.as_str()) => Some(format!("{}.clone()", name)), _ => None }
                        .or_else(|| self.try_resident_field_expr(e)).unwrap_or_else(|| {
                        let s = self.expr(e);
                        format!("BoringKernelArg::Host({})", s)
                    })
                } else {
                    self.expr(e)
                };
                self.line(&format!("Ok({})", wrapped));
                return;
            }
        } else if self.in_resident_return {
            if let Stmt::Expr(e) = stmt {
                let wrapped = match &e.kind { ExprKind::Var(name) if self.resident_locals.contains(name.as_str()) => Some(format!("{}.clone()", name)), _ => None }
                    .or_else(|| self.try_resident_field_expr(e)).unwrap_or_else(|| {
                    let s = self.expr(e);
                    format!("BoringKernelArg::Host({})", s)
                });
                self.line(&wrapped);
                return;
            }
        }
        if let Stmt::If(i) = stmt {
            if let Some(else_body) = &i.else_body {
                for (idx, (cond, body)) in i.branches.iter().enumerate() {
                    let c = self.expr(cond);
                    if idx == 0 { self.line(&format!("if {} {{", c)); }
                    else        { self.line(&format!("}} else if {} {{", c)); }
                    self.indent += 1;
                    self.emit_fn_tail_block(body, ret_is_unit);
                    self.indent -= 1;
                }
                self.line("} else {");
                self.indent += 1;
                self.emit_fn_tail_block(else_body, ret_is_unit);
                self.indent -= 1;
                self.line("}");
                return;
            }
        }
        self.emit_stmt_last(stmt);
        if self.in_throws && ret_is_unit
            && !matches!(stmt, Stmt::Expr(_) | Stmt::Return(_) | Stmt::Throw(_) | Stmt::Match(_))
        {
            self.line("Ok(())");
        }
    }

    fn emit_stmt_last(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Expr(e) => { let s = self.expr(e); self.line(&s); }
            Stmt::Match(m) => { let s = self.emit_match_expr(m); self.line(&s); }
            _ => self.emit_stmt(stmt),
        }
    }

    /// `match <subject>: <arm> ...` — see `cuda::host`'s identical doc comment
    /// for the exact (deliberately narrow) shape this covers.
    fn emit_match_expr(&mut self, m: &MatchStmt) -> String {
        let needs_as_str = m.arms.iter().any(|a| a.patterns.iter().any(|p| matches!(p, Pattern::Lit(LitPattern::Str(_)))));
        let subj = self.expr(&m.subject);
        let subj = if needs_as_str { format!("{}.as_str()", subj) } else { subj };
        let mut out = format!("match {} {{\n", subj);
        for arm in &m.arms {
            let pats: Vec<String> = arm.patterns.iter().map(|p| self.emit_pattern(p)).collect();
            let guard_s = arm.guard.as_ref().map(|g| format!(" if {}", self.expr(g))).unwrap_or_default();
            let body_s = match &arm.body {
                MatchBody::Expr(e) => self.expr(e),
                MatchBody::Block(stmts) => self.emit_sub_block(stmts),
            };
            out.push_str(&format!("    {}{} => {{ {} }}\n", pats.join(" | "), guard_s, body_s));
        }
        out.push('}');
        out
    }

    fn emit_pattern(&mut self, p: &Pattern) -> String {
        match p {
            Pattern::Wildcard => "_".into(),
            Pattern::Bind(name) => crate::transpiler::helpers::escape_rust_keyword(name),
            Pattern::Lit(lit) => match lit {
                LitPattern::Int(n) => n.to_string(),
                LitPattern::Float(f) => format!("{}", f),
                LitPattern::Str(s) => format!("\"{}\"", s),
                LitPattern::Bool(b) => b.to_string(),
                LitPattern::Nil => "None".into(),
            },
            Pattern::None => "None".into(),
            Pattern::Some(inner) => format!("Some({})", self.emit_pattern(inner)),
            Pattern::Tuple(elems) => {
                let s: Vec<String> = elems.iter().map(|e| self.emit_pattern(e)).collect();
                format!("({})", s.join(", "))
            }
            Pattern::Variant(name, subs) => {
                let qualified = self.variant_to_enum.get(name.as_str())
                    .map(|e| format!("{}::{}", e, name))
                    .unwrap_or_else(|| name.clone());
                if subs.is_empty() {
                    qualified
                } else {
                    let s: Vec<String> = subs.iter().map(|sp| self.emit_pattern(sp)).collect();
                    format!("{}({})", qualified, s.join(", "))
                }
            }
        }
    }

    /// The declared Rust parameter types of the general pass's `fn name(...)`; empty when unknown.
    fn general_fn_param_types(&self, name: &str) -> Vec<String> {
        general_fn_param_types(&self.general_code_text, name)
    }

    /// The parameter modes of method `method` of the struct value `recv` (a setup value of a
    /// struct type), read back from the generated `impl`; `None` when it is not such a call.
    fn setup_method_modes(&self, recv: &Expr, method: &str) -> Option<Vec<&'static str>> {
        let ExprKind::Var(n) = &recv.kind else { return None };
        let (_, ty) = self.setup_fields.iter().find(|(f, _)| f == n)?;
        general_impl_method_sig(&self.general_code_text, ty.trim_start_matches('&'), method).map(|(modes, _)| modes)
    }

    /// A method call on a value of a user struct whose `impl` the general pass emitted
    /// (`m.step(x)`, `m` a `Model` local): each argument passed the way the generated
    /// signature takes it, and a `throws` method `?`-propagated from a `throws` caller.
    /// `None` when the receiver's struct or the method isn't known.
    fn general_struct_method_call(&mut self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let ty = self.tenv.expr_struct_name(obj, self.self_type.as_deref())?;
        let (modes, returns_result) = general_impl_method_sig(&self.general_code_text, &ty, method)?;
        if modes.len() != args.len() { return None; }
        let args_s: Vec<String> = args.iter().zip(&modes).map(|(a, mode)| {
            let v = self.expr(&a.value);
            match *mode {
                "&mut" => format!("&mut {v}"),
                "&" => format!("&{v}"),
                "box" => format!("Box::new({v})"),
                "f64" => format!("(({v}) as f64)"),
                "f32" => format!("(({v}) as f32)"),
                _ if matches!(&a.value.kind, ExprKind::Var(_)) => format!("{v}.clone()"),
                _ => v,
            }
        }).collect();
        let call = format!("{}.{method}({})", self.expr(obj), args_s.join(", "));
        Some(if returns_result && self.in_throws { format!("{call}?") } else { call })
    }

    fn emit_sub_block(&mut self, stmts: &[Stmt]) -> String {
        let mut sub = HostEmitter {
            rocblas: self.rocblas,
            out: String::new(),
            indent: 0,
            kernel_names: self.kernel_names.clone(),
            kernel_decls: self.kernel_decls.clone(),
            var_kernel_type: self.var_kernel_type.clone(),
            dict_vars: self.dict_vars.clone(),
            actor_coll_vars: self.actor_coll_vars.clone(),
            actor_vars: self.actor_vars.clone(),
            dict_fields: self.dict_fields.clone(),
            string_vars: self.string_vars.clone(),
            string_fields: self.string_fields.clone(),
            fn_throws: self.fn_throws.clone(),
            in_throws: self.in_throws,
            variant_to_enum: self.variant_to_enum.clone(),
            fn_ref_params: self.fn_ref_params.clone(),
            fn_mut_params: self.fn_mut_params.clone(),
            string_rust_type: self.string_rust_type.clone(),
            general_code_text: self.general_code_text.clone(),
            event_vars: self.event_vars.clone(),
            struct_names: self.struct_names.clone(),
            struct_field_names: self.struct_field_names.clone(),
            struct_method_names: self.struct_method_names.clone(),
            self_type: self.self_type.clone(),
            tenv: self.tenv.clone(),
            ref_params: self.ref_params.clone(),
            in_resident_return: self.in_resident_return,
            in_resident_tuple_return: self.in_resident_tuple_return.clone(),
            fn_returns_resident: self.fn_returns_resident.clone(),
            fn_returns_resident_tuple: self.fn_returns_resident_tuple.clone(),
            fn_gpu_array_params: self.fn_gpu_array_params.clone(),
            resident_locals: self.resident_locals.clone(),
            fn_gpu_borrow_params: self.fn_gpu_borrow_params.clone(),
            borrowed_gpu_params: self.borrowed_gpu_params.clone(),
            suppress_resident_materialize: self.suppress_resident_materialize,
            top_level_scalars: self.top_level_scalars.clone(),
            global_statics: self.global_statics.clone(),
            fn_locals: self.fn_locals.clone(),
            screen_var: self.screen_var.clone(),
            screen_width_expr: self.screen_width_expr.clone(),
            screen_height_expr: self.screen_height_expr.clone(),
            screen_title: self.screen_title.clone(),
            screen_on_demand: self.screen_on_demand,
            setup_fields: self.setup_fields.clone(),
            in_render_loop: self.in_render_loop,
        };
        let last = stmts.len().saturating_sub(1);
        for (i, st) in stmts.iter().enumerate() {
            if i == last { sub.emit_stmt_last(st); } else { sub.emit_stmt(st); }
        }
        format!("{{ {} }}", sub.out.trim())
    }

    /// True when `obj.member` (`obj` being `self`) resolves to a real declared
    /// field or method of `self`'s own struct type — see `metal::host`'s
    /// identical function for the full rationale.
    fn is_real_self_member(&self, obj: &Expr, member: &str) -> bool {
        (matches!(&obj.kind, ExprKind::Var(v) if v == "self")
            && self.self_type.as_deref().is_some_and(|t| {
                self.struct_field_names.get(t).is_some_and(|f| f.contains(member))
                    || self.struct_method_names.get(t).is_some_and(|m| m.contains(member))
            }))
            || self.tenv.is_real_member(obj, member, self.self_type.as_deref())
    }

    // ── Expressions ────────────────────────────────────────────────────────────

    fn dim3_expr(&mut self, e: &Expr) -> String {
        if let ExprKind::Tuple(elems) = &e.kind {
            let x = elems.first().map(|e| format!("{} as u32", self.expr(e))).unwrap_or_else(|| "1".into());
            let y = elems.get(1).map(|e| format!("{} as u32", self.expr(e))).unwrap_or_else(|| "1".into());
            let z = elems.get(2).map(|e| format!("{} as u32", self.expr(e))).unwrap_or_else(|| "1".into());
            format!("({x}, {y}, {z})")
        } else {
            let v = self.expr(e);
            format!("({v} as u32, 1, 1)")
        }
    }

    fn expr(&mut self, e: &Expr) -> String {
        match &e.kind {
            ExprKind::Int(n)    => n.to_string(),
            ExprKind::Float(f)  => {
                let s = format!("{}", f);
                if s.contains('.') || s.contains('e') { s } else { format!("{}.0", s) }
            }
            ExprKind::Bool(b)   => if *b { "true".into() } else { "false".into() },
            // A bare CR is not allowed inside a Rust string literal (`"\r"` arrives decoded).
            ExprKind::Str(s)    => format!("\"{}\"", s.replace('\r', "\\r")),
            ExprKind::Nil       => "None".into(),
            ExprKind::Void      => "()".into(),

            ExprKind::Var(name) => {
                // Inline top-level scalars when referenced inside kernel new()
                // where they are not in scope as Rust local variables (see
                // `top_level_scalars`'s doc).
                if let (Some(is_mut), false) = (self.global_statics.get(name), self.fn_locals.contains(name)) {
                    let st = name.to_uppercase();
                    return if *is_mut {
                        format!("{{ let __a = {st}.lock().unwrap_or_else(|e| e.into_inner()).clone(); __a }}")
                    } else {
                        // Deref the `LazyLock` so host-copy APIs (`clone_htod(&A)`) see a `Vec`.
                        format!("(*{st})")
                    };
                }
                self.top_level_scalars.get(name).cloned().unwrap_or_else(|| crate::transpiler::helpers::escape_rust_keyword(name))
            }

            ExprKind::BinOp(op, lhs, rhs) => {
                let mut l = self.expr(lhs);
                let mut r = self.expr(rhs);
                if let Some((left, right)) = crate::transpiler::host_types::gpu_host_float16_binop_operands(lhs, l.clone(), rhs, r.clone()) {
                    l = left;
                    r = right;
                }
                {
                    if matches!(op, BinOp::Is | BinOp::IsNot) {
                        crate::transpiler::helpers::report_unsupported(e.line, e.col,
                            "`is` / `is not` is not supported in ROCm host code — compare with `==` / `!=`");
                    }
                    format!("({} {} {})", l, binop_rust(op), r)
                }
            }
            ExprKind::UnaryOp(op, operand) => {
                let v = self.expr(operand);
                format!("({}{})", unaryop_rust(op), v)
            }
            ExprKind::Assign(lhs, rhs) => {
                format!("({} = {})", self.emit_assign_target(lhs), self.emit_assign_rhs(lhs, rhs))
            }
            ExprKind::Index(arr, idx) => {
                // `k.buf[i]` where buf is a GPU array field → `k.read_buf()?[i as usize]`
                if let ExprKind::Field(obj, field) = &arr.kind {
                    if let ExprKind::Var(obj_name) = &obj.kind {
                        if let Some(read_call) = self.try_gpu_field_read(obj_name, field) {
                            let i = self.expr(idx);
                            return format!("{}[{} as usize]", read_call, i);
                        }
                    }
                }
                if self.is_dict_obj(arr) {
                    let obj_s = self.expr(arr);
                    let key_s = self.expr(idx);
                    return format!("{}.get(&({})).cloned()", obj_s, key_s);
                }
                // String-typed receiver (`s[i]`, `s[a..<b]`) -- Rust's `str`/`String`
                // has no `Index<usize>` (UTF-8 isn't O(1) per-byte) and no `.to_vec()`,
                // so the generic Vec-style codegen below doesn't compile at all against
                // it (`the type str cannot be indexed by usize`) -- char-safe access via
                // `.chars()` instead. See `emit_expr.rs`'s `emit_expr_index` for the
                // general/std backend's version of this (which this backend's own
                // custom emitter, used for kernel-touching functions only, doesn't
                // share code with).
                if self.is_str_obj(arr) {
                    let obj_s = self.expr(arr);
                    if let ExprKind::SliceRange { start, end, inclusive } = &idx.kind {
                        let lo_s = start.as_deref().map(|e| format!("({}) as usize", self.expr(e)));
                        let hi_s = end.as_deref().map(|e| format!("({}) as usize", self.expr(e)));
                        return match (lo_s, hi_s) {
                            (Some(lo), Some(hi)) if *inclusive =>
                                format!("{obj_s}.chars().skip({lo}).take({hi}+1-{lo}).collect::<String>()"),
                            (Some(lo), Some(hi)) =>
                                format!("{obj_s}.chars().skip({lo}).take({hi}-{lo}).collect::<String>()"),
                            (Some(lo), None) => format!("{obj_s}.chars().skip({lo}).collect::<String>()"),
                            (None, Some(hi)) if *inclusive =>
                                format!("{obj_s}.chars().take({hi}+1).collect::<String>()"),
                            (None, Some(hi)) => format!("{obj_s}.chars().take({hi}).collect::<String>()"),
                            (None, None) => format!("{obj_s}.chars().collect::<String>()"),
                        };
                    }
                    let idx_s = format!("({}) as usize", self.expr(idx));
                    return format!(
                        "{obj_s}.chars().nth({idx_s}).expect(\"string index out of bounds\").to_string()"
                    );
                }
                if let ExprKind::SliceRange { start, end, inclusive } = &idx.kind {
                    let obj_s = self.expr(arr);
                    let start_s = start.as_deref().map(|e| format!("({}) as usize", self.expr(e)));
                    let end_s   = end.as_deref().map(|e| format!("({}) as usize", self.expr(e)));
                    let dots = if *inclusive { "..=" } else { ".." };
                    let range_s = match (start_s, end_s) {
                        (Some(s), Some(e)) => format!("{s}{dots}{e}"),
                        (Some(s), None)    => format!("{s}.."),
                        (None, Some(e))    => format!("{dots}{e}"),
                        (None, None)       => "..".to_string(),
                    };
                    return format!("{}[{}].to_vec()", obj_s, range_s);
                }
                format!("{}[{} as usize].clone()", self.expr(arr), self.expr(idx))
            }
            ExprKind::Field(obj, field) if self.actor_place(obj).is_some() => {
                let p = self.actor_place(obj).unwrap();
                format!("{{ let __a = {}.lock().unwrap().{}.clone(); __a }}", p, field)
            }
            ExprKind::Field(obj, field) => {
                // `screen.<field>` (Screen program only) → the matching local
                // state var from `emit_screen_setup`/`emit_render_loop`.
                // Mirrors `cuda::host`'s identical Field-case mapping.
                // Input members of the shared runtime (`screen.text`, `.shift`, `.focused`, `screen.mouse.scroll_y`, ...).
                // `screen.touch.x` / `.y` and `screen.touchAt(i).x` / `.y`.
                match &obj.kind {
                    ExprKind::Field(inner, t) if t == "touch"
                        && matches!(&inner.kind, ExprKind::Var(sv) if self.screen_var.as_deref() == Some(sv.as_str())) =>
                    {
                        if let Some(e) = crate::transpiler::screen_input::touch_property(field, "boring_input") { return e; }
                    }
                    ExprKind::MethodCall(inner, m, margs) if m == "touchAt" && margs.len() == 1
                        && matches!(&inner.kind, ExprKind::Var(sv) if self.screen_var.as_deref() == Some(sv.as_str())) =>
                    {
                        let i = self.expr(&margs[0].value);
                        if let Some(e) = crate::transpiler::screen_input::touch_at_property(field, &i, "boring_input") { return e; }
                    }
                    _ => {}
                }
                if let ExprKind::Field(inner, mouse) = &obj.kind {
                    if let ExprKind::Var(sv) = &inner.kind {
                        if self.screen_var.as_deref() == Some(sv.as_str()) && mouse == "mouse" {
                            if let Some((e, _)) = crate::transpiler::screen_input::mouse_property(field, "boring_input") { return e; }
                        }
                    }
                }
                if let ExprKind::Var(sv) = &obj.kind {
                    if self.screen_var.as_deref() == Some(sv.as_str()) {
                        // String-valued members are plain `String`s here: this host's own string
                        // literals are `&str`, so `screen.text == "x"` compares like for like.
                        if let Some((e, _)) = crate::transpiler::screen_input::property(field, "boring_input") {
                            return e;
                        }
                        // `screen.key_events` as a value (`.length`, ...): this frame's key names.
                        if let Some(list) = crate::transpiler::screen_input::event_list_field(field) {
                            return format!("boring_input.{list}.clone()");
                        }
                    }
                }
                // `screen.mouse.x` / `.y` / `.left` / `.right` / `.middle` (Screen program only).
                if let ExprKind::Field(inner, mouse) = &obj.kind {
                    if let ExprKind::Var(sv) = &inner.kind {
                        if self.screen_var.as_deref() == Some(sv.as_str())
                            && mouse == "mouse"
                            && matches!(field.as_str(), "x" | "y" | "left" | "right" | "middle")
                        {
                            return format!("boring_mouse_{}", field);
                        }
                    }
                }
                if let ExprKind::Var(obj_name) = &obj.kind {
                    if self.screen_var.as_deref() == Some(obj_name.as_str()) {
                        match field.as_str() {
                            "frame"    => return "(boring_frame as isize)".into(),
                            "time"     => return "boring_start.elapsed().as_secs_f64()".into(),
                            "width"    => return "boring_screen_width".into(),
                            "height"   => return "boring_screen_height".into(),
                            "resized"  => return "boring_screen_resized".into(),
                            "scale"    => return "1.0f32".into(),
                            // no safe area on a desktop window (the wgpu host reads it on iOS)
                            "safeTop" | "safeLeft" | "safeBottom" | "safeRight" => return "0isize".into(),
                            "closed"   => return "boring_screen_closed".into(),
                            _ => {}
                        }
                    }
                }
                if let ExprKind::Var(obj_name) = &obj.kind {
                    if let Some(read_call) = self.try_gpu_field_read(obj_name, field) {
                        return read_call;
                    }
                    if self.variant_to_enum.get(field.as_str()) == Some(obj_name) {
                        return format!("{}::{}", obj_name, field);
                    }
                }
                let o = self.expr(obj);
                // `.length` as a field (Boring style) → Rust `.len() as isize`,
                // unless `self` declares a real field by that name (see
                // `struct_field_names`'s doc — mirrors the general/std
                // transpiler's identical guard).
                if (field == "length" || field == "count") && !self.is_real_self_member(obj, field) {
                    return format!("{}.len() as isize", o);
                }
                format!("{}.{}", o, field)
            }
            ExprKind::Call(callee, args) => {
                let __suppress_materialize = std::mem::take(&mut self.suppress_resident_materialize);
                // `ord(c)` — char → isize (Boring built-in)
                if let ExprKind::Var(name) = &callee.kind {
                    if name == "ord" {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            return format!("({} as isize)", inner);
                        }
                    }
                }
                // `Scale(data)` → `Scale::new(boring_gpu_ctx(), data)?`.
                // `Dimension(screen.width, screen.height)` in the render loop: host ints are `isize`.
                if self.in_render_loop {
                    if let ExprKind::Var(name) = &callee.kind {
                        if name == "Dimension" && args.len() == 2 {
                            return format!("Dimension(({}) as u32, ({}) as u32)", self.expr(&args[0].value), self.expr(&args[1].value));
                        }
                    }
                }
                if let ExprKind::Var(name) = &callee.kind {
                    if self.kernel_names.contains(name.as_str()) {
                        let args_s = self.emit_kernel_ctor_args(name, args);
                        let all = std::iter::once("boring_gpu_ctx()".to_string())
                            .chain(args_s)
                            .collect::<Vec<_>>();
                        return if self.in_render_loop {
                            format!("{}::new({}).expect(\"kernel construction failed\")", name, all.join(", "))
                        } else {
                            format!("{}::new({})?", name, all.join(", "))
                        };
                    }
                }
                // `print(expr)` → `println!(...)`, `warn(expr)` (and the other log levels) → `eprintln!("[WARN] ...")`
                if let ExprKind::Var(name) = &callee.kind {
                    if matches!(name.as_str(), "print" | "error" | "warn" | "info" | "debug" | "trace") {
                        let inner = args.first().map(|arg| self.expr(&arg.value));
                        if let Some(call) = host_display_builtin(name, inner) {
                            return call;
                        }
                    }
                }
                // `abs(x)`/`sqrt(x)`/… → `(x).abs()`/`(x).sqrt()`/…
                if let ExprKind::Var(name) = &callee.kind {
                    if let Some(arg) = args.first() {
                        let inner = self.expr(&arg.value);
                        if let Some(call) = crate::transpiler::host_types::gpu_host_math_builtin(name, &arg.value, &inner) {
                            return call;
                        }
                    }
                }
                // `float(expr)`/`float64(expr)` → `expr as f64`; `float32(expr)` → `expr as f32`
                if let ExprKind::Var(name) = &callee.kind {
                    if name == "float16" || name == "f16" {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            return if crate::transpiler::host_types::gpu_host_expr_is_float16(&arg.value) {
                                inner
                            } else {
                                format!("half::f16::from_f32(({}) as f32)", inner)
                            };
                        }
                    }
                    if name == "float" || name == "float64" {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            return if crate::transpiler::host_types::gpu_host_expr_is_float16(&arg.value) {
                                format!("(f32::from({inner}) as f64)")
                            } else {
                                format!("({inner} as f64)")
                            };
                        }
                    }
                    if name == "float32" {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            return if crate::transpiler::host_types::gpu_host_expr_is_float16(&arg.value) {
                                format!("f32::from({inner})")
                            } else {
                                format!("({inner} as f32)")
                            };
                        }
                    }
                    // `int(expr)`/`uint8(expr)`/... → `expr as isize`/`expr as u8`/...
                    // Was missing entirely here (unlike the shared/generic
                    // transpiler's `emit_builtin_call`, which this GPU-aware host
                    // emitter is a separate codegen path from and doesn't
                    // delegate to) — fell through to a plain call, emitting an
                    // invalid `uint8(b)`/etc. call to a nonexistent Rust function
                    // (confirmed on real gfx1032 hardware via
                    // `examples/mandelbrot_gpu.br`'s `ppm_data.map((b):
                    // uint8(b))`: `error[E0425]: cannot find function \"uint8\"`).
                    // No string-source special case needed here (unlike
                    // `emit_builtin_call`'s int/uint arms) — GPU host buffers are
                    // always numeric, never string-sourced.
                    if matches!(name.as_str(),
                        "int" | "uint" | "uint8" | "int8" | "int16" | "int32" | "int64" | "int128"
                        | "uint16" | "uint32" | "uint64" | "uint128")
                    {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            let rust_ty = rust_type(&Type::Named(name.clone()));
                            return if crate::transpiler::host_types::gpu_host_expr_is_float16(&arg.value) {
                                format!("(f32::from({inner}) as {rust_ty})")
                            } else {
                                format!("({inner} as {rust_ty})")
                            };
                        }
                    }
                }
                // `Layer(w, out)` -- a user struct: a literal, never a call of the struct name
                // (E0423). A resident-array field (`'kernel'global`/`'kernel'unified`) holds a
                // `BoringKernelArg`, so a host array wraps in `Host(..)`.
                if let ExprKind::Var(name) = &callee.kind {
                    if !self.kernel_names.contains(name.as_str()) {
                        let tenv = self.tenv.clone();
                        let mut render = |fty: &Type, v: &Expr| -> String {
                            if is_gpu_array_param(fty) {
                                if let ExprKind::Var(n) = &v.kind {
                                    if self.resident_locals.contains(n.as_str()) {
                                        return format!("{}.clone()", n);
                                    }
                                }
                                format!("BoringKernelArg::Host(({}).clone())", self.expr(v))
                            } else {
                                self.coerce_call_arg(v, false)
                            }
                        };
                        if let Some(lit) = tenv.struct_ctor_call(name, args, &mut render) {
                            return lit;
                        }
                    }
                }
                // Ordinary function call -- coerce each argument to match the
                // callee's own by-ref/owned parameter convention (`fn_ref_params`,
                // populated from every `Item::Fn` in the program, whichever
                // emitter -- this one or the spliced general pipeline -- ends up
                // rendering that callee's body). Boring's own by-ref contract
                // (array/dict/set/struct/enum params always by reference) is
                // enforced by BOTH emitters identically, so a call from a
                // kernel-touching function (this emitter) to a plain function
                // (the general-pipeline splice) or vice versa always lines up.
                let callee_name = if let ExprKind::Var(name) = &callee.kind { Some(name.as_str()) } else { None };
                let ref_flags = callee_name.and_then(|n| self.fn_ref_params.get(n)).cloned();
                let mut_ref_flags = callee_name.and_then(|n| self.fn_mut_params.get(n)).cloned();
                let gpu_flags = callee_name.and_then(|n| self.fn_gpu_array_params.get(n)).cloned();
                let borrow_flags = callee_name.and_then(|n| self.fn_gpu_borrow_params.get(n)).cloned();
                let plain_params = callee_name.map(|n| general_plain_params(&self.general_code_text, n)).unwrap_or_default();
                let args_s: Vec<String> = args.iter().enumerate().map(|(i, a)| {
                    // A parameter the general pass emitted as plain host data (see `general_plain_params`).
                    if gpu_flags.as_ref().and_then(|f| f.get(i).copied()).unwrap_or(false) {
                        if let Some(takes_ref) = plain_params.get(i).copied().flatten() {
                            return self.coerce_call_arg(&a.value, takes_ref);
                        }
                    }
                    if gpu_flags.as_ref().and_then(|f| f.get(i).copied()).unwrap_or(false) {
                        let lend = borrow_flags.as_ref().and_then(|f| f.get(i).copied()).unwrap_or(false);
                        if let ExprKind::Var(name) = &a.value.kind {
                            if self.resident_locals.contains(name.as_str()) {
                                if lend { return if self.borrowed_gpu_params.contains(name.as_str()) { name.clone() } else { format!("&{}", name) }; }
                                return format!("{}.clone()", name);
                            }
                        }
                        if lend { return format!("&BoringKernelArg::Host(({}).clone())", self.expr(&a.value)); }
                        return format!("BoringKernelArg::Host(({}).clone())", self.expr(&a.value));
                    }
                    let expects_ref = ref_flags.as_ref().and_then(|f| f.get(i).copied()).unwrap_or(false);
                    let wants_mut_ref = mut_ref_flags.as_ref().and_then(|f| f.get(i).copied()).unwrap_or(false);
                    // `screen.key_events` / `key_up_events` (`Vec<String>` here) to a `[string]` parameter,
                    // and a float host value (`screen.time`, an `f64`) to a `float32` one.
                    if let Some(n) = callee_name {
                        let pty = self.general_fn_param_types(n).get(i).cloned().unwrap_or_default();
                        if let ExprKind::Field(o, m) = &a.value.kind {
                            if matches!(&o.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref()) {
                                if let Some(list) = crate::transpiler::screen_input::event_list_field(m) {
                                    let st = if pty.contains("Rc<str>") { "std::rc::Rc" } else { "std::sync::Arc" };
                                    let v = format!("boring_input.{list}.iter().map(|__k| {st}::<str>::from(__k.as_str())).collect::<Vec<_>>()");
                                    return if expects_ref { format!("&({v})") } else { v };
                                }
                                if m == "time" && pty.trim_start_matches('&') == "f32" {
                                    return format!("(({}) as f32)", self.expr(&a.value));
                                }
                            }
                        }
                    }
                    // A `string` parameter takes the generated crate's own string type; this host's
                    // literals and `screen.text` are `&str`/`String`.
                    let str_ty = callee_name
                        .and_then(|n| crate::transpiler::screen_input::string_params(&self.general_code_text, n).get(i).copied().flatten());
                    if let Some(ty) = str_ty {
                        if crate::transpiler::screen_input::is_host_str(&a.value, self.screen_var.as_deref(), &self.event_vars) {
                            let v = self.expr(&a.value);
                            let v = if matches!(&a.value.kind, ExprKind::Str(_)) { v } else { format!("{v}.as_str()") };
                            return crate::transpiler::screen_input::to_string_type(ty, &v);
                        }
                    }
                    self.coerce_call_arg_mut(&a.value, expects_ref, wants_mut_ref)
                }).collect();
                let fn_s = self.expr(callee);
                let call = format!("{}({})", fn_s, args_s.join(", "));
                let call = if self.in_throws && callee_name.is_some_and(|n| self.fn_throws.contains(n)) {
                    format!("{}?", call)
                } else {
                    call
                };
                if __suppress_materialize {
                    return call;
                }
                if let Some(ret_ty) = callee_name.and_then(|n| self.fn_returns_resident.get(n)).cloned() {
                    let elem = elem_rust_type(&ret_ty);
                    return format!(
                        "match {call} {{ BoringKernelArg::Resident(buf, _) => __boring_gpu_copy_d2h::<{elem}>(&__boring_gpu_device(), &__boring_gpu_queue(), &buf).iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>(), BoringKernelArg::Host(v) => v }}"
                    );
                }
                call
            }
            ExprKind::GenericCall(callee, _type_args, args) => {
                // Turbofish type args are erased for this backend's host codegen,
                // same philosophy as the interpreter and `metal::host`'s identical
                // case: a kernel struct's Rust field types don't depend on the
                // concrete const-generic values here (buffers are runtime-sized —
                // see `rust_type`'s `Type::ArrayNExpr` arm below), so
                // `Blur<3, 1>(w, pixels, result)` should emit identically to a
                // plain `Blur(w, pixels, result)` call. Reuse the `Call` arm's
                // full logic (kernel-constructor detection, builtins, ordinary
                // calls) by re-dispatching as one, instead of duplicating it —
                // this case used to fall through to this function's `/* expr */`
                // catch-all default, a guaranteed syntax error (confirmed via
                // `linguist/samples/gpu.br`'s `Blur<3, 1>(...)` construction).
                self.expr(&Expr {
                    kind: ExprKind::Call(callee.clone(), args.clone()),
                    line: e.line, col: e.col, len: e.len,
                })
            }
            ExprKind::MethodCall(obj, method, args) if self.is_actor_coll(obj)
                && matches!(method.as_str(), "push" | "insert" | "append") && args.iter().any(|a| self.is_fresh_struct_ctor(&a.value)) =>
            {
                let recv = self.expr(obj);
                let args_s: Vec<String> = args.iter().map(|a| {
                    let v = self.expr(&a.value);
                    if self.is_fresh_struct_ctor(&a.value) { format!("std::sync::Arc::new(std::sync::Mutex::new({v}))") } else { v }
                }).collect();
                format!("{}.{}({})", recv, method, args_s.join(", "))
            }
            ExprKind::MethodCall(obj, method, args) if self.actor_place(obj).is_some() && !matches!(method.as_str(), "clone" | "lock") => {
                let p = self.actor_place(obj).unwrap();
                let args_s: Vec<String> = args.iter().map(|a| self.expr(&a.value)).collect();
                format!("{{ let __a = {}.lock().unwrap().{}({}); __a }}", p, method, args_s.join(", "))
            }
            ExprKind::MethodCall(obj, method, args) => {
                // A method of a struct value the setup code built (`pace.frame(rt, host, ..)`): each
                // argument is passed the way the method's generated signature takes it.
                if let Some(modes) = self.setup_method_modes(obj, method).filter(|m| m.len() == args.len()) {
                    let args_s: Vec<String> = args.iter().zip(&modes).map(|(a, mode)| {
                        let v = self.expr(&a.value);
                        match *mode {
                            "&mut" => format!("&mut {v}"),
                            "&" => format!("&{v}"),
                            "box" => format!("Box::new({v})"),
                            "f64" => format!("(({v}) as f64)"),
                            "f32" => format!("(({v}) as f32)"),
                            _ if matches!(&a.value.kind, ExprKind::Var(n) if self.setup_fields.iter().any(|(f, _)| f == n)) => format!("{v}.clone()"),
                            _ => v,
                        }
                    }).collect();
                    return format!("{}.{method}({})", self.expr(obj), args_s.join(", "));
                }
                if let Some(call) = self.general_struct_method_call(obj, method, args) {
                    return call;
                }
                // `Type.method(...)` (an external static/associated call — `File.create`,
                // `File.open`, ...) → `Type::method(...)`, mirroring the general
                // pipeline's identical uppercase-receiver heuristic
                // (`emit_methods.rs`'s `is_path_receiver`): a bare `Var` receiver whose
                // first letter is uppercase is a type/module path, not an instance,
                // unless it's actually a tracked kernel variable (kernel struct
                // instances are also capitalized by convention).
                if let ExprKind::Var(name) = &obj.kind {
                    if name.chars().next().is_some_and(|c| c.is_uppercase())
                        && !self.var_kernel_type.contains_key(name.as_str())
                    {
                        // `File::create`/`File::open` take `impl AsRef<Path>`. `&str`
                        // implements it directly but `Arc<str>`/`Rc<str>`/`String` (this
                        // emitter's own `string` conventions -- see `string_rust_type`)
                        // do not, so deref through to `str` rather than just borrowing
                        // the owned value outright (`&*expr`, not `&expr`) -- works for
                        // any of the three uniformly, and also avoids moving a local
                        // (e.g. `path`) that a later `guard`/`throw` error message in
                        // the same function body still needs to read (a real E0382
                        // confirmed via `save_snapshot_file`'s `try? File.create(path)`
                        // then `throw "... {path}"`).
                        let borrow = name == "File";
                        let args_s: Vec<String> = args.iter().map(|a| {
                            let s = self.expr(&a.value);
                            if borrow { format!("&*({s})") } else { s }
                        }).collect();
                        return format!("{}::{}({})", name, method, args_s.join(", "));
                    }
                }
                if let ExprKind::Var(name) = &obj.kind {
                    if self.screen_var.as_deref() == Some(name.as_str()) && args.len() == 1 {
                        if let Some(q) = crate::transpiler::screen_input::method(method, &self.expr(&args[0].value), "boring_input") { return q; }
                    }
                }
                // `screen.key(k)` / `screen.key_pressed(k)` (Screen program
                // only) → is `k` currently held down. Mirrors `cuda::host`'s
                // identical mapping.
                if let ExprKind::Var(name) = &obj.kind {
                    if self.screen_var.as_deref() == Some(name.as_str())
                        && (method == "key" || method == "key_pressed")
                    {
                        if let Some(arg) = args.first() {
                            let k = self.expr(&arg.value);
                            let set = if method == "key_pressed" { "boring_keys_pressed" } else { "boring_keys" };
                            return format!("{}.contains(&__boring_key_name(&*({})))", set, k);
                        }
                    }
                }
                if let ExprKind::Var(name) = &obj.kind {
                    // `kernel.lastChoice(k)`: the backend `k`'s most recent launch ran on.
                    if name == "kernel" && method == "backends" {
                        return "__boring_backends()".to_string();
                    }
                    if name == "kernel" && method == "lastChoice" {
                        let kernel = args.first().and_then(|a| match &a.value.kind {
                            ExprKind::Var(v) => self.var_kernel_type.get(v.as_str()),
                            _ => None,
                        });
                        return match kernel {
                            Some(kernel) => format!("__boring_last_choice(\"{kernel}\")"),
                            None => "compile_error!(\"kernel.lastChoice takes a kernel variable\")".to_string(),
                        };
                    }
                    if name == "fs" && method == "writeBytes" {
                        let path  = args.first().map(|a| self.expr(&a.value)).unwrap_or_default();
                        let bytes = args.get(1).map(|a| self.expr(&a.value)).unwrap_or_default();
                        return format!("std::fs::write({}, {}.iter().map(|&b| b as u8).collect::<Vec<u8>>())?", path, bytes);
                    }
                    if name == "fs" && (method == "write" || method == "writeText") {
                        let path = args.first().map(|a| self.expr(&a.value)).unwrap_or_default();
                        let text = args.get(1).map(|a| self.expr(&a.value)).unwrap_or_default();
                        return format!("std::fs::write({}, {}.as_bytes())?", path, text);
                    }
                }
                let o = self.expr(obj);
                let args_s: Vec<String> = args.iter().map(|a| self.expr(&a.value)).collect();
                if let Some(call) = crate::transpiler::host_types::gpu_host_float16_math_method(method, obj, &o, args, &args_s) {
                    return call;
                }
                match method.as_str() {
                    "wait" => format!("{}.wait()?", o),
                    "done" => format!("{}.done()", o),
                    "chars" if args.is_empty() => format!("{}.chars().collect::<Vec<char>>()", o),
                    // `.length()` / `.count()` — map to .len() as isize, unless `self`
                    // declares a real method (or field) by that name (see
                    // `struct_field_names`'s doc — mirrors the `Field` case above).
                    "length" | "count" if args.is_empty() && !self.is_real_self_member(obj, method) =>
                        format!("{}.len() as isize", o),
                    "add" | "insert" if args.len() == 1 => format!("{}.push({})", o, args_s[0]),
                    "map" if args_s.len() == 1 && matches!(&args[0].value.kind, ExprKind::Closure(..)) =>
                        format!("{}.iter().cloned().map({}).collect::<Vec<_>>()", o, args_s[0]),
                    // `.reduce(seed, closure)` / `.fold(seed, closure)` — see
                    // `metal::host`'s/`cuda::host`'s identical case.
                    "reduce" | "fold" if args_s.len() == 2 && matches!(&args[1].value.kind, ExprKind::Closure(..)) =>
                        format!("{}.iter().cloned().fold({}, {})", o, args_s[0], args_s[1]),
                    "sum" if args.is_empty() => {
                        let sum_ty = if literal_array_uses_float16(obj) {
                            "half::f16"
                        } else {
                            "f64"
                        };
                        format!("{}.iter().cloned().sum::<{sum_ty}>()", o)
                    },
                    _ => format!("{}.{}({})", o, method, args_s.join(", ")),
                }
            }
            ExprKind::Pipe(lhs, method, args) => {
                let l = self.expr(lhs);
                let args_s: Vec<String> = args.iter().map(|a| self.expr(&a.value)).collect();
                match method.as_str() {
                    "wait" => format!("{}.wait()?", l),
                    "done" => format!("{}.done()", l),
                    "map" if args_s.len() == 1 && matches!(&args[0].value.kind, ExprKind::Closure(..)) =>
                        format!("{}.iter().cloned().map({}).collect::<Vec<_>>()", l, args_s[0]),
                    "sum" if args.is_empty() => {
                        let sum_ty = if literal_array_uses_float16(lhs) {
                            "half::f16"
                        } else {
                            "f64"
                        };
                        format!("{}.iter().cloned().sum::<{sum_ty}>()", l)
                    },
                    _ => format!("{}.{}({})", l, method, args_s.join(", ")),
                }
            }
            ExprKind::KernelLaunch { config, kernel } => {
                // Must match `emit_boring_launch`'s own `auto_grid_field` check
                // exactly (including the `.as_labeled_array()` fixed-shape
                // case) — that function decides `__boring_launch`'s generated
                // signature (`grid_dim: Option<(u32,u32,u32)>` vs. a bare
                // `(u32,u32,u32)>`), and this call site decides whether to wrap
                // the grid-dim argument in `Some(..)` to match it. Was missing
                // the `.as_labeled_array()` half — every fixed-shape 2D/3D
                // kernel (e.g. `[float32, width=32, height=32]`) got a bare
                // tuple call against an `Option<...>`-typed parameter here
                // (confirmed on real gfx1032 hardware via
                // `examples/matrix_mul_gpu.br`: `error[E0308]: mismatched
                // types ... expected Option<(u32, u32, u32)>, found (u32, u32,
                // {integer})`).
                let auto_grid = self.resolve_kernel_type(kernel)
                    .and_then(|t| self.kernel_decls.get(&t))
                    .map(|decl| decl.fields.iter().any(|f|
                        matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface)
                        && (matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || f.ty.as_labeled_array().is_some())))
                    .unwrap_or(false);
                let k = self.expr(kernel);
                let block = config.block.as_ref()
                    .map(|e| self.dim3_expr(e))
                    .unwrap_or_else(|| "(1, 1, 1)".into());
                let grid = if auto_grid {
                    match &config.grid {
                        None => "None".into(),
                        Some(e) => format!("Some({})", self.dim3_expr(e)),
                    }
                } else {
                    config.grid.as_ref()
                        .map(|e| self.dim3_expr(e))
                        .unwrap_or_else(|| "(1, 1, 1)".into())
                };
                let after_arg = match &config.after {
                    None => "&[]".into(),
                    Some(after_expr) => {
                        match &after_expr.kind {
                            ExprKind::Array(elems) => {
                                let refs: Vec<String> = elems.iter()
                                    .map(|e| format!("&{}.__stream", self.expr(e)))
                                    .collect();
                                format!("&[{}]", refs.join(", "))
                            }
                            _ => {
                                let s = self.expr(after_expr);
                                format!("&[&{}.__stream]", s)
                            }
                        }
                    }
                };
                format!("{k}.__boring_launch({block}, {grid}, {after_arg})?")
            }
            ExprKind::Array(elems) => {
                let has_half = elems.iter().any(crate::transpiler::host_types::gpu_host_expr_is_float16);
                let s: Vec<String> = elems.iter().map(|e| {
                    let value = self.expr(e);
                    if has_half && matches!(e.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_)) {
                        format!("half::f16::from_f32(({value}) as f32)")
                    } else {
                        value
                    }
                }).collect();
                format!("vec![{}]", s.join(", "))
            }
            ExprKind::ArrayFill { value, count } => {
                let v = self.expr(value);
                let n = self.expr(count);
                format!("vec![{}; {} as usize]", v, n)
            }
            ExprKind::ArrayAlloc { count } => {
                let n = self.expr(count);
                format!("vec![Default::default(); {} as usize]", n)
            }
            ExprKind::ArrayComp { expr, var, count } => {
                let n = self.expr(count);
                let body = self.expr(expr);
                format!(
                    "(0..({} as usize)).map(|__boring_i| {{ let {} = __boring_i as isize; {} }}).collect::<Vec<_>>()",
                    n, var, body
                )
            }
            ExprKind::ArrayCompIter { expr, var, iter } => {
                let it = self.expr(iter);
                let body = self.expr(expr);
                format!("{}.iter().map(|{}| {{ {} }}).collect::<Vec<_>>()", it, var, body)
            }
            ExprKind::Tuple(elems) => {
                let s: Vec<String> = elems.iter().map(|e| self.expr(e)).collect();
                format!("({})", s.join(", "))
            }
            ExprKind::Closure(params, _ret_ty, body, _throws, _task) => {
                let ps: Vec<String> = params.iter().map(|p| crate::transpiler::helpers::escape_rust_keyword(&p.name)).collect();
                let body_s = match body {
                    ClosureBody::Expr(be) => self.expr(be),
                    ClosureBody::Block(stmts) => self.emit_sub_block(stmts),
                };
                format!("|{}| {}", ps.join(", "), body_s)
            }
            ExprKind::Dict(pairs) => {
                let s: Vec<String> = pairs.iter().map(|(k, v)| {
                    format!("({}, {})", self.expr(k), self.expr(v))
                }).collect();
                format!("[{}].into_iter().collect::<std::collections::HashMap<_,_>>()", s.join(", "))
            }
            ExprKind::Range { start, end, inclusive } => {
                let lo = self.expr(start);
                let hi = self.expr(end);
                if *inclusive { format!("({}..={})", lo, hi) } else { format!("({}..{})", lo, hi) }
            }
            ExprKind::Cast(inner, ty) => {
                format!("({} as {})", self.expr(inner), rust_type(ty))
            }
            ExprKind::Else(val, default) => {
                format!("{}.unwrap_or({})", self.expr(val), self.expr(default))
            }
            // `try? expr` (parsed as `TryElse(expr, Nil)`) / `try expr else default` —
            // call a throws/Result-returning expression and convert to `Option`/fall
            // back to a default, mirroring the general pipeline's `emit_expr.rs`
            // handling (simplified: no builtin-specific `fs.*`/`fromJson` short
            // circuits, not needed by this codebase's kernel-touching functions).
            // The inner expression must not get `?`-propagation — evaluate it with
            // `in_throws` cleared so a throws Boring function call emits its plain
            // `Result`-returning form instead of `expr?`.
            ExprKind::TryElse(inner, default) => {
                let outer_in_throws = self.in_throws;
                self.in_throws = false;
                let inner_s = self.expr(inner);
                self.in_throws = outer_in_throws;
                if matches!(default.kind, ExprKind::Nil) {
                    format!("{}.ok()", inner_s)
                } else {
                    let default_s = self.expr(default);
                    format!("{}.unwrap_or_else(|_| {})", inner_s, default_s)
                }
            }
            ExprKind::If(i) => {
                let mut out = String::new();
                for (idx, (cond, body)) in i.branches.iter().enumerate() {
                    let c = self.expr(cond);
                    let t = body.last().and_then(|s| {
                        if let Stmt::Expr(e) = s { Some(self.expr(e)) } else { None }
                    }).unwrap_or_else(|| "()".into());
                    if idx == 0 { out.push_str(&format!("if {} {{ {} }}", c, t)); }
                    else        { out.push_str(&format!(" else if {} {{ {} }}", c, t)); }
                }
                if let Some(else_body) = &i.else_body {
                    let e = else_body.last().and_then(|s| {
                        if let Stmt::Expr(e) = s { Some(self.expr(e)) } else { None }
                    }).unwrap_or_else(|| "()".into());
                    out.push_str(&format!(" else {{ {} }}", e));
                }
                out
            }
            ExprKind::StringInterp(segs) => {
                let mut parts = Vec::new();
                let mut fmt_str = String::from("\"");
                let mut args = Vec::new();
                for seg in segs {
                    match seg {
                        StringSegment::Lit(s) => fmt_str.push_str(s),
                        StringSegment::Expr(e) => {
                            fmt_str.push_str("{}");
                            args.push(self.expr(e));
                        }
                        StringSegment::FormattedExpr(e, fmt) => {
                            let rust_fmt = fmt.trim_end_matches(['f', 'd', 's', 'g', 'G']);
                            fmt_str.push_str(&format!("{{:{}}}", rust_fmt));
                            args.push(self.expr(e));
                        }
                    }
                }
                fmt_str.push('"');
                parts.push(fmt_str);
                parts.extend(args);
                format!("format!({})", parts.join(", "))
            }
            _ => {
                crate::transpiler::helpers::report_unsupported(e.line, e.col,
                    "this expression is not supported in ROCm host code — bind sub-expressions to `let` bindings or simplify it");
                "()".into()
            }
        }
    }

    /// Record that variable `name` holds a kernel struct instance.
    fn track_kernel_var(&mut self, name: &str, val: &Expr) {
        let ty = self.resolve_kernel_type(val);
        if let Some(t) = ty {
            self.var_kernel_type.insert(name.to_string(), t);
        }
    }



    fn resolve_kernel_type(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Call(callee, _) => {
                if let ExprKind::Var(n) = &callee.kind {
                    if self.kernel_names.contains(n.as_str()) { return Some(n.clone()); }
                }
                None
            }
            // `mut blur = Blur<3, 1>(...)` — a turbofish kernel construction. Same
            // detection as the plain `Call` case above (type args are erased for
            // this backend's host codegen); without this arm, `blur` never gets
            // registered in `var_kernel_type`, so a later `blur(block = 256)`
            // dispatch wasn't recognized as a kernel launch.
            ExprKind::GenericCall(callee, _, _) => {
                if let ExprKind::Var(n) = &callee.kind {
                    if self.kernel_names.contains(n.as_str()) { return Some(n.clone()); }
                }
                None
            }
            ExprKind::KernelLaunch { kernel, .. } => self.resolve_kernel_type(kernel),
            ExprKind::Pipe(lhs, method, _) if method == "wait" => self.resolve_kernel_type(lhs),
            ExprKind::Var(n) => self.var_kernel_type.get(n.as_str()).cloned(),
            _ => None,
        }
    }

    /// See `cuda::host`'s identical doc comment for the exact contract:
    /// for `kernel_name`'s `init(...)` parameter list (in order), whether each
    /// positional param is a bare passthrough for an array-typed
    /// `'unified`/`'global`/`'actor'global`/`'surface` field -- these params
    /// render as `DeviceBuffer<T>` (see `emit_kernel_new`) instead of a host
    /// `Vec`, and the kernel-constructor call site must produce a
    /// `DeviceBuffer` for that argument position instead of a `Vec`.
    fn kernel_ctor_buffer_flags(&self, kernel_name: &str) -> Option<Vec<Option<(String, bool)>>> {
        let decl = self.kernel_decls.get(kernel_name)?;
        let init = decl.inits.first()?;
        Some(init.params.iter().map(|p| {
            init.body.iter().find_map(|stmt| {
                let Stmt::Expr(e) = stmt else { return None; };
                let ExprKind::Assign(lhs, rhs) = &e.kind else { return None; };
                let ExprKind::Var(fname) = &lhs.kind else { return None; };
                let ExprKind::Var(pname) = &rhs.kind else { return None; };
                if pname != &p.name { return None; }
                decl.fields.iter().find(|f| &f.name == fname)
            }).filter(|f| {
                // Missing `.as_labeled_array()` meant a fixed-shape 2D/3D
                // `'global`/`'unified` ctor param (e.g. matrix_mul_gpu.br's `a`/
                // `b`) was never recognized as a buffer-passthrough arg, so its
                // host `Vec<T>` never got the `clone_htod` upload this flag
                // triggers — confirmed on real gfx1032 hardware via
                // `examples/matrix_mul_gpu.br`: `error[E0308]: expected struct
                // DeviceBuffer<f32>, found struct Vec<f32>`.
                matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface)
                    && (matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || f.ty.as_labeled_array().is_some())
            }).map(|f| (elem_rust_type(&f.ty), f.binding == FieldBinding::Let))
        }).collect())
    }

    /// Renders `args` for a call to kernel `name`'s constructor, uploading
    /// each buffer-passthrough argument (see `kernel_ctor_buffer_flags`) via
    /// `clone_htod` -- or sharing it when a read-only argument is already resident --
    /// exactly the way a plain `Scale(data)` constructor call has always
    /// worked. `Scale::new` expects already-uploaded `DeviceBuffer`s.
    fn emit_kernel_ctor_args(&mut self, name: &str, args: &[Arg]) -> Vec<String> {
        let buffer_flags = self.kernel_ctor_buffer_flags(name);
        args.iter().enumerate().map(|(i, a)| {
            let buffer = buffer_flags.as_ref().and_then(|f| f.get(i).cloned()).flatten();
            if let Some((elem, read_only)) = buffer {
                if let ExprKind::Field(obj, field) = &a.value.kind {
                    if let ExprKind::Var(obj_name) = &obj.kind {
                        if self.var_kernel_type.contains_key(obj_name.as_str()) {
                            // `.clone()` -- a real device-to-device copy
                            // (`DeviceBuffer::clone()`'s own `hipMemcpyDtoDAsync`,
                            // see its doc comment), NOT a host round-trip. A bare
                            // move here used to be the "dtod inference"
                            // optimization, but it applied unconditionally
                            // whether or not `obj_name` (e.g. `k1` in
                            // `Scale(k1.buf)`) is used again later -- mirrors the
                            // identical E0382 ("use of partially moved value")
                            // fixed in cuda::host, confirmed the same way there.
                            let source_read_only = self.var_kernel_type.get(obj_name.as_str())
                                .and_then(|ty| self.kernel_decls.get(ty))
                                .and_then(|decl| decl.fields.iter().find(|f| f.name == *field))
                                .is_some_and(|f| f.binding == FieldBinding::Let);
                            return match (read_only, source_read_only) {
                                (true, true) => format!("Arc::clone(&{}.{})", obj_name, field),
                                (true, false) => format!("Arc::new({}.{}.clone())", obj_name, field),
                                (false, true) => format!("(*{}.{}).clone()", obj_name, field),
                                (false, false) => format!("{}.{}.clone()", obj_name, field),
                            };
                        }
                    }
                }
                if let ExprKind::Var(vname) = &a.value.kind {
                    if self.resident_locals.contains(vname.as_str()) {
                        // Same reasoning as the `k_prev.field` case above.
                        return if read_only {
                            format!("(match &{v} {{ BoringKernelArg::Resident(buf, _) => Arc::clone(buf), BoringKernelArg::Host(v) => Arc::new(boring_new_stream_with_priority(&boring_gpu_ctx(), 0)?.clone_htod::<{elem}>(v)?) }})", v = vname, elem = elem)
                        } else {
                            format!("(match &{v} {{ BoringKernelArg::Resident(buf, _) => (**buf).clone(), BoringKernelArg::Host(v) => boring_new_stream_with_priority(&boring_gpu_ctx(), 0)?.clone_htod::<{elem}>(v)? }})", v = vname, elem = elem)
                        };
                    }
                }
                let s = self.coerce_call_arg(&a.value, false);
                let upload = format!("boring_new_stream_with_priority(&boring_gpu_ctx(), 0)?.clone_htod::<{elem}>(&{s})?", elem = elem, s = s);
                return if read_only { format!("Arc::new({upload})") } else { upload };
            }
            self.coerce_call_arg(&a.value, false)
        }).collect()
    }

    /// Returns `Some("obj.read_field()?")` when `obj` is a tracked kernel
    /// variable and `field` is a `'unified` or `'global` array field.
    fn try_gpu_field_read(&self, obj: &str, field: &str) -> Option<String> {
        let kernel_type = self.var_kernel_type.get(obj)?;
        let decl = self.kernel_decls.get(kernel_type)?;
        let kf = decl.fields.iter().find(|f| f.name == field)?;
        match kf.qual {
            GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface => {
                match &kf.ty {
                    // `Type::LabeledArray` (a fixed-shape multi-dim field, e.g.
                    // `[float32, width=32, height=32]`) was missing here — its
                    // `read_{field}()` accessor is generated unconditionally by
                    // `emit_kernel`'s "Accessors for 'unified/'actor'unified
                    // fields" loop (no `Type::Array`/`ArrayN` restriction there),
                    // but this match never recognized the type to actually call
                    // it, so `k.c` (with `c` such a field) stayed a raw
                    // `DeviceBuffer<T>` field access. Confirmed on real gfx1032
                    // hardware via `examples/matrix_mul_gpu.br`'s `let c =
                    // k.c.flatten()` (`.flatten()` is a correct, unrelated
                    // identity no-op on labeled arrays — see
                    // `desugar_labeled_array.rs` — so `k.c` reached here
                    // unwrapped): `error[E0608]: cannot index into a value of
                    // type DeviceBuffer<f32>` once the `with c:` fix above
                    // stopped silently dropping the body that indexes it.
                    Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) | Type::LabeledArray(_, _) => {
                        Some(format!("{}.read_{}()?", obj, field))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// See `cuda::host`'s identical doc comment for the exact shape this
    /// recognizes (a bare `k.field` tail expression) and why it moves the
    /// kernel's own output `DeviceBuffer` out instead of reading it back.
    fn try_resident_field_expr(&self, e: &Expr) -> Option<String> {
        let ExprKind::Field(obj, field) = &e.kind else { return None; };
        let ExprKind::Var(obj_name) = &obj.kind else { return None; };
        let kernel_type = self.var_kernel_type.get(obj_name)?;
        let decl = self.kernel_decls.get(kernel_type)?;
        let kf = decl.fields.iter().find(|f| &f.name == field)?;
        match kf.qual {
            GpuQual::Unified => match &kf.ty {
                Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) | Type::LabeledArray(_, _) => Some(format!(
                    "{{ let __n = {obj}.{field}.len(); BoringKernelArg::Resident(Arc::new({obj}.{field}), __n) }}",
                    obj = obj_name, field = field
                )),
                _ => None,
            },
            _ => None,
        }
    }

    /// Render a tuple tail according to the declared per-position residency
    /// (`in_resident_tuple_return`). Ported from `metal::host`'s identical helper —
    /// see its doc comment and `fn_returns_resident_tuple`'s own doc for the full
    /// rationale (a function whose return type is a `Tuple` with at least one
    /// `'kernel'unified`/`'kernel'global`-qualified element, e.g. `split_qkv_gpu`).
    fn try_resident_tuple_expr(&mut self, e: &Expr) -> Option<String> {
        let flags = self.in_resident_tuple_return.clone()?;
        let ExprKind::Tuple(elems) = &e.kind else { return None; };
        if elems.len() != flags.len() { return None; }
        let parts = elems.iter().enumerate().map(|(i, elem)| {
            if !flags[i] {
                return self.expr(elem);
            }
            if let ExprKind::Var(name) = &elem.kind {
                if self.resident_locals.contains(name.as_str()) {
                    return format!("{}.clone()", name);
                }
            }
            self.try_resident_field_expr(elem).unwrap_or_else(|| {
                let value = self.expr(elem);
                format!("BoringKernelArg::Host({value})")
            })
        }).collect::<Vec<_>>();
        Some(format!("({})", parts.join(", ")))
    }

    fn host_field_type(&self, field: &KernelFieldDecl) -> String {
        let elem = elem_rust_type(&field.ty);
        // 'const fixed-size arrays (and fixed-shape Image/Volume) are stored as
        // Vec<T> on the host — they are uploaded to __constant__ memory via
        // upload_constant, not as DeviceBuffer args.
        let is_fixed_shape = matches!(field.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || field.ty.as_labeled_array().is_some();
        if matches!(field.qual, GpuQual::Const) && is_fixed_shape {
            return format!("Vec<{}>", elem);
        }
        // A scalar `'const` field is a plain kernel-launch parameter, not a device buffer.
        if matches!(field.qual, GpuQual::Const) && !is_fixed_shape {
            return elem;
        }
        if field.binding == FieldBinding::Let {
            format!("Arc<DeviceBuffer<{}>>", elem)
        } else {
            format!("DeviceBuffer<{}>", elem)
        }
    }
}

// ── Free helpers ──────────────────────────────────────────────────────────────

fn host_param_type(ty: &Type, _fields: &[KernelFieldDecl]) -> String {
    match ty {
        Type::Qualified(inner, OwnerQual::GpuUnified)
        | Type::Qualified(inner, OwnerQual::GpuGlobal) => {
            format!("Vec<{}>", elem_rust_type(inner))
        }
        Type::Array(inner) => format!("Vec<{}>", rust_type(inner)),
        _ => rust_type(ty),
    }
}

pub(super) fn elem_rust_type(ty: &Type) -> String {
    match ty {
        Type::Array(inner)     => rust_type(inner),
        Type::ArrayN(inner, _) => rust_type(inner),
        // A fixed-size array whose length is a const-generic expression
        // (`[float, W * H]'const`) rather than a literal (`Type::ArrayN`) — same
        // element type either way, just unwrap to `inner` like `ArrayN` above.
        Type::ArrayNExpr(inner, _) => rust_type(inner),
        Type::Qualified(inner, _) => elem_rust_type(inner),
        Type::LabeledArray(inner, _) => rust_type(inner),
        _                      => rust_type(ty),
    }
}

pub(super) fn rust_type(ty: &Type) -> String {
    match ty {
        Type::Int            => "isize".into(),
        Type::Uint           => "usize".into(),
        Type::Uint8          => "u8".into(),
        Type::Int8            => "i8".into(),
        Type::Int16           => "i16".into(),
        Type::Int32           => "i32".into(),
        Type::Int64           => "i64".into(),
        Type::Int128          => "i128".into(),
        Type::Uint16          => "u16".into(),
        Type::Uint32          => "u32".into(),
        Type::Uint64          => "u64".into(),
        Type::Uint128         => "u128".into(),
        // Fixed-point buffers cross the host/device boundary as their raw integers.
        Type::Fixed(f)         => f.rust_int(),
        Type::Float16          => "half::f16".into(),
        Type::Float32          => "f32".into(),
        Type::Float64          => "f64".into(),
        Type::Bool           => "bool".into(),
        Type::Str            => "String".into(),
        Type::Nil            => "()".into(),
        Type::Void           => "()".into(),
        Type::Never          => "!".into(),
        Type::Array(inner)   => format!("Vec<{}>", rust_type(inner)),
        Type::ArrayN(inner, n) => format!("[{}; {}]", rust_type(inner), n),
        // Const-generic-sized fixed array (`[float, W * H]'const`) — no literal
        // length available here (see `cuda::host`'s identical arm), so this
        // can't produce a literal-length `[T; N]` the way `ArrayN` above does.
        // Every real 'const array field takes `host_field_type`'s `Vec<T>` path
        // instead of this fallback (see that function's `is_fixed_shape` check).
        Type::ArrayNExpr(inner, _) => format!("Vec<{}>", rust_type(inner)),
        Type::LabeledArray(inner, _) => format!("Vec<{}>", rust_type(inner)),
        Type::Tuple(ts) => {
            let s: Vec<String> = ts.iter().map(rust_type).collect();
            format!("({})", s.join(", "))
        }
        Type::Dict(k, v) => format!(
            "std::collections::HashMap<{}, {}>", rust_type(k), rust_type(v)
        ),
        Type::Optional(inner)  => format!("Option<{}>", rust_type(inner)),
        Type::Named(n) => match n.as_str() {
            "float" | "float64" | "f64" => "f64",
            "float16" | "f16"           => "half::f16",
            "float32" | "f32"           => "f32",
            "int"           => "isize",
            "uint"          => "usize",
            "i64"           => "i64",
            "u64"           => "u64",
            "uint8"         => "u8",
            "int8"          => "i8",
            "int16"         => "i16",
            "int32"         => "i32",
            "int64"         => "i64",
            "int128"        => "i128",
            "uint16"        => "u16",
            "uint32"        => "u32",
            "uint64"        => "u64",
            "uint128"       => "u128",
            "bool"          => "bool",
            "string"        => "String",
            other           => return crate::fixed::FixedFmt::from_name(other)
                .map(|f| f.rust_int()).unwrap_or_else(|| other.to_string()),
        }.into(),
        Type::TypeParam(p)     => p.clone(),
        Type::Mut(inner)       => rust_type(inner),
        Type::Qualified(inner, OwnerQual::Actor) => format!("std::sync::Arc<std::sync::Mutex<{}>>", rust_type(inner)),
        Type::Qualified(inner, _) => rust_type(inner),
        Type::Generic(n, args) => {
            let s: Vec<String> = args.iter().map(rust_type).collect();
            format!("{}<{}>", n, s.join(", "))
        }
        _ => "()".into(),
    }
}

/// Emit a simple scalar expression as a Rust literal for use as a kernel field default.
fn emit_scalar_default(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Int(n)   => n.to_string(),
        ExprKind::Float(f) => {
            let s = format!("{}", f);
            if s.contains('.') { s } else { format!("{}.0", s) }
        }
        ExprKind::Bool(b)  => b.to_string(),
        ExprKind::UnaryOp(crate::ast::UnaryOp::Neg, inner) => match &inner.kind {
            ExprKind::Int(n)   => format!("-{}", n),
            ExprKind::Float(f) => format!("-{}", f),
            _ => "Default::default()".into(),
        },
        _ => "Default::default()".into(),
    }
}

fn elem_size_bytes(ty: &Type) -> usize {
    match ty {
        Type::Float16                          => 2,
        Type::Float32                          => 4, // f32
        Type::Float64                          => 8, // f64 / double
        Type::Int | Type::Uint               => 8, // i64 / u64
        Type::Uint8 | Type::Int8              => 1,
        Type::Int16 | Type::Uint16            => 2,
        Type::Int32 | Type::Uint32            => 4,
        Type::Int64 | Type::Uint64            => 8,
        Type::Int128 | Type::Uint128          => 16,
        Type::Bool                           => 1,
        Type::Named(n) => match n.as_str() {
            "float" | "float64" | "f64"         => 8,
            "float16" | "f16"                   => 2,
            "float32" | "f32"                   => 4,
            "int"   | "i64"         => 8,
            "uint"  | "u64"         => 8,
            "uint8" | "int8"        => 1,
            "int16" | "uint16"      => 2,
            "int32" | "uint32"      => 4,
            "int64" | "uint64"      => 8,
            "int128" | "uint128"    => 16,
            "i32"                   => 4,
            "u32"                   => 4,
            other                   => crate::fixed::FixedFmt::from_name(other).map_or(8, |f| (f.width() / 8) as usize),
        },
        Type::Fixed(f)                       => (f.width() / 8) as usize,
        Type::Qualified(inner, _)            => elem_size_bytes(inner),
        Type::Array(inner) | Type::ArrayN(inner, _) | Type::ArrayNExpr(inner, _) => elem_size_bytes(inner),
        _                                    => 8,
    }
}
