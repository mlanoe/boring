// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// CUDA codegen snapshot tests.
//
// These tests verify the text emitted by `boring build --target cuda` without
// requiring nvcc or a real GPU.  Each test:
//   1. Writes a Boring source snippet to a temp file.
//   2. Invokes `boring build --target cuda <file>`.
//   3. Reads the generated kernels/main.cu and src/main.rs.
//   4. Asserts that the generated text contains the expected patterns.
//
// Run with:
//   cargo test --test cuda_codegen

use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[test]
fn init_parameter_used_only_in_host_expressions_is_preserved() {
    let (_, rs) = cuda_codegen("init_expression_only_param", r#"
kernel SizedOut:
    let [float32]'global a
    mut [float32]'unified out
    let int total
    init([float32]'global ai, int nn, int extra):
        a = ai
        total = nn + extra
        out = [0.0 for ..<(nn + extra)]
    def ():
        out[.thread.x] = a[.thread.x]
pub req [float32]'kernel'unified build([float32]'global x, int n) throws:
    mut k = SizedOut(x, n, 2)
    k.out
"#);
    assert!(rs.contains("alloc_zeros::<f32>((nn + extra) as usize)"), "{rs}");
    assert!(rs.contains("let total: isize = (nn + extra);"), "{rs}");
}

#[test]
fn fixed_array_local_is_declared_and_initialized_in_kernel_body() {
    let (cu, _) = cuda_codegen("fixed_array_local", r#"
kernel LocalArr:
    mut [float32]'unified out
    init():
        out = [0.0 for ..<1]
    def ():
        var [float32, 8] acc = [0.0 for ..<8]
        acc[3] = 2.0
        out[0] = acc[3]
"#);
    assert!(cu.contains("float acc[8];"), "{cu}");
    assert!(cu.contains("acc[bp_array_i] = 0"), "{cu}");
    assert!(!cu.contains("/* expr */"), "{cu}");
}

#[test]
fn thread_private_fixed_array_kernel_field_is_declared_in_entry_point() {
    let (cu, _) = cuda_codegen("local_fixed_array_field", r#"
kernel LocalField:
    mut [float32]'unified out
    mut [float32, 8] acc
    init():
        out = [0.0 for ..<1]
    def ():
        acc[0] = 1.0
        out[0] = acc[0]
"#);
    assert!(cu.contains("float acc[8];"),
        "expected inferred 'local field declaration in entry point;\ngot:\n{cu}");
}

/// Invoke `boring build --target cuda <file>` and return the generated
/// (kernels/main.cu, src/main.rs) text pair.
///
/// boring names the output directory `<stem>_cuda` next to the source file,
/// so we place the source in a dedicated temp dir and read from there.
fn cuda_codegen(test_name: &str, src: &str) -> (String, String) {
    let (cu, rs, _, _) = run_cuda(test_name, src);
    (cu, rs)
}

fn build_rs_and_toml(test_name: &str, src: &str) -> (String, String) {
    let (_, _, build, toml) = run_cuda(test_name, src);
    (build, toml)
}

fn run_cuda(test_name: &str, src: &str) -> (String, String, String, String) {
    run_cuda_with_config(test_name, src, None)
}

fn run_cuda_with_config(test_name: &str, src: &str, config: Option<&str>) -> (String, String, String, String) {
    let bin = env!("CARGO_BIN_EXE_boring");
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("cuda_codegen").join(test_name);
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Source file named "test.br" → boring creates "test_cuda/" next to it.
    let br_file  = tmp.join("test.br");
    let cuda_dir = tmp.join("test_cuda");
    fs::write(&br_file, src).unwrap();
    if let Some(config) = config { fs::write(tmp.join("boring.toml"), config).unwrap(); }

    let result = Command::new(bin)
        .args(["build", "--target", "cuda"])
        .arg(&br_file)
        .output()
        .unwrap_or_else(|e| panic!("[{test_name}] failed to invoke boring: {e}"));

    assert!(
        result.status.success(),
        "[{test_name}] boring build --target cuda failed:\n{}",
        String::from_utf8_lossy(&result.stderr)
    );

    let read = |rel: &str| fs::read_to_string(cuda_dir.join(rel)).unwrap_or_default();
    (
        read("kernels/main.cu"),
        read("src/main.rs"),
        read("build.rs"),
        read("Cargo.toml"),
    )
}

#[test]
fn fixed_float32_matmul_uses_native_cublas_sgemm() {
    let (cu, host) = cuda_codegen("native_tensor_matmul", r#"
let [float32, k = 64, m = 64]'kernel'global a = [1.0 as float32 for ..<4096]
let [float32, n = 64, k = 64]'kernel'global b = [1.0 as float32 for ..<4096]
mut [float32, n = 64, m = 64]'kernel'unified c = [0.0 as float32 for ..<4096]
kernel.tensors.matmul(a, b, c)
"#);
    assert!(cu.contains("BoringTensorHostNative0_kernel"), "{cu}");
    assert!(host.contains("CudaBlas::new"), "{host}");
    assert!(host.contains("CUBLAS_PEDANTIC_MATH"), "{host}");
    assert!(host.contains("blas.gemm(config, &*self.b, &*self.a, &mut self.c)"), "{host}");
    assert!(host.contains("m: 64i32, n: 64i32, k: 64i32"), "{host}");
    assert!(!host.contains("load_function(\"BoringTensorHostNative0_kernel\")"), "{host}");
}

#[test]
fn mutable_static_used_by_host_function_is_emitted_once() {
    let (_, host) = cuda_codegen("mutable_static_once", GPU_STATIC_VAR_REPRO);
    assert_eq!(host.matches("static FLAG:").count(), 1, "{host}");
    assert!(!host.contains("const FLAG:"), "{host}");
}

const GPU_STATIC_VAR_REPRO: &str = r#"
kernel Touch:
    mut [float32]'unified out
    let int n
    init(int nn):
        n = nn
        out = [0.0 for ..<nn]
    def ():
        out[.thread.x] = 1.0

static var bool flag = false
def set_flag(bool v):
    flag = v

pub req [float32]'kernel'unified run(int n) throws:
    mut k = Touch(n)
    kernel:
        k(block = 1, grid = n)
    k.out
"#;

#[test]
fn native_cublas_preserves_linear_transpose_and_mma_accumulation() {
    let (_, linear) = cuda_codegen("native_tensor_linear", r#"
let [float32, k = 16, m = 8]'kernel'global x = [1.0 as float32 for ..<128]
let [float32, k = 16, n = 24]'kernel'global w = [1.0 as float32 for ..<384]
mut [float32, n = 24, m = 8]'kernel'unified y = [0.0 as float32 for ..<192]
kernel.tensors.linear(x, w, y)
"#);
    assert!(linear.contains("transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T"), "{linear}");
    assert!(linear.contains("alpha: 1.0f32, lda: 16i32, ldb: 16i32, beta: 0.0f32, ldc: 24i32"), "{linear}");

    let (_, mma) = cuda_codegen("native_tensor_mma", r#"
let [float32, k = 16, m = 8]'kernel'global a = [1.0 as float32 for ..<128]
let [float32, n = 24, k = 16]'kernel'global b = [1.0 as float32 for ..<384]
mut [float32, n = 24, m = 8]'kernel'unified c = [1.0 as float32 for ..<192]
kernel.tensors.mma(a, b, c)
"#);
    assert!(mma.contains("transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N"), "{mma}");
    assert!(mma.contains("beta: 1.0f32"), "{mma}");
}

#[test]
fn dynamic_float_linear_uses_cublas_for_any_shape_with_fused_bias() {
    let (cu, host) = cuda_codegen("dynamic_native_tensor_linear", r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [float32]'kernel'global weights, [float32]'kernel'global bias, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, bias, y, m = m, n = n, k = k)
    y
"#);
    assert!(cu.contains("BoringTensorDynamicFloatNative0_kernel"), "{cu}");
    assert!(cu.contains("c[bp_cell] += bias[bp_cell % n]"), "{cu}");
    assert!(host.contains("CUBLAS_PEDANTIC_MATH"), "{host}");
    assert!(host.contains("transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T"), "{host}");
    assert!(host.contains("m: self.n as i32, n: self.m as i32, k: self.k as i32"), "{host}");
    assert!(host.contains("blas.gemm(config, &*self.b, &*self.a, &mut self.c)"), "{host}");
}

#[test]
fn unaligned_float32_matmul_keeps_scalar_cuda_kernel() {
    let (cu, host) = cuda_codegen("scalar_tensor_matmul", r#"
let [float32, k = 5, m = 3]'kernel'global a = [1.0 as float32 for ..<15]
let [float32, n = 7, k = 5]'kernel'global b = [1.0 as float32 for ..<35]
mut [float32, n = 7, m = 3]'kernel'unified c = [0.0 as float32 for ..<21]
kernel.tensors.matmul(a, b, c)
"#);
    assert!(cu.contains("BoringTensorHost0_kernel"), "{cu}");
    assert!(host.contains("load_function(\"BoringTensorHost0_kernel\")"), "{host}");
    assert!(!host.contains("CudaBlas::new(stream.clone())"), "{host}");
}

// ─── device — kernel signature ───────────────────────────────────────────────

#[test]
fn device_unified_field_becomes_pointer_param() {
    let (cu, _) = cuda_codegen("unified_ptr", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(cu.contains("__global__ void Scale_kernel(double* buf)"),
        "expected pointer param for 'unified;\ngot:\n{cu}");
}

#[test]
fn device_global_field_becomes_pointer_param() {
    let (cu, _) = cuda_codegen("global_ptr", r#"
kernel G:
    mut [float]'global buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] + 1.0
"#);
    assert!(cu.contains("__global__ void G_kernel(double* buf)"),
        "expected pointer param for 'global;\ngot:\n{cu}");
}

#[test]
fn device_const_scalar_becomes_value_param() {
    let (cu, _) = cuda_codegen("const_scalar", r#"
kernel C:
    mut [float]'unified buf
    let float'const     factor
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * factor
"#);
    assert!(cu.contains("const double factor"),
        "expected const scalar param;\ngot:\n{cu}");
}

#[test]
fn device_shared_static_becomes_shared_decl_not_param() {
    // 'actor with a fixed-size literal init — device emitter declares __shared__
    // inside the kernel body rather than as a pointer parameter.
    let (cu, _) = cuda_codegen("shared_static", r#"
kernel S:
    mut [float]'unified out
    let [float]'actor scratch
    def ():
        let tid = .thread.x
        out[tid] = scratch[tid]
"#);
    assert!(cu.contains("__shared__") || cu.contains("extern __shared__"),
        "expected __shared__ declaration;\ngot:\n{cu}");
    assert!(!cu.contains("scratch* scratch"),
        "__shared__ field must not appear as a kernel parameter;\ngot:\n{cu}");
}

#[test]
fn device_shared_dynamic_becomes_extern_shared() {
    let (cu, _) = cuda_codegen("shared_dynamic", r#"
kernel D:
    mut [float]'unified out
    let [float]'actor  scratch
    def ():
        let tid = .thread.x
        out[tid] = scratch[0]
"#);
    assert!(cu.contains("extern __shared__"),
        "expected extern __shared__ for dynamic 'actor Array;\ngot:\n{cu}");
    assert!(!cu.contains("scratch* scratch"),
        "dynamic 'actor must not appear as a kernel parameter;\ngot:\n{cu}");
}

#[test]
fn device_gpu_builtins_map_correctly() {
    let (cu, _) = cuda_codegen("gpu_builtins", r#"
kernel B:
    mut [float]'unified buf
    def ():
        let i = .thread.x + .block.x * .block_dim.x
        buf[i] = buf[i] * 2.0
"#);
    assert!(cu.contains("threadIdx.x"), "expected threadIdx.x;\ngot:\n{cu}");
    assert!(cu.contains("blockIdx.x"),  "expected blockIdx.x;\ngot:\n{cu}");
    assert!(cu.contains("blockDim.x"),  "expected blockDim.x;\ngot:\n{cu}");
}

#[test]
fn device_gpu_warp_builtins_map_correctly() {
    let (cu, _) = cuda_codegen("gpu_warp_builtins", r#"
kernel W:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        let lane = .warp.lane
        let size = .warp.size
        .warp.sync()
        let a = .warp.shuffle_down(buf[tid], 1)
        let b = .warp.shuffle_up(buf[tid], 1)
        let c = .warp.shuffle_xor(buf[tid], 1)
        let d = .warp.shuffle(buf[tid], 0)
        buf[tid] = a + b + c + d + lane + size
"#);
    assert!(cu.contains("warpSize"), "expected warpSize;\ngot:\n{cu}");
    assert!(cu.contains("% warpSize"), "expected lane linearization mod warpSize;\ngot:\n{cu}");
    assert!(cu.contains("__syncwarp(0xffffffff)"), "expected __syncwarp;\ngot:\n{cu}");
    assert!(cu.contains("__shfl_down_sync(0xffffffff,"), "expected __shfl_down_sync;\ngot:\n{cu}");
    assert!(cu.contains("__shfl_up_sync(0xffffffff,"), "expected __shfl_up_sync;\ngot:\n{cu}");
    assert!(cu.contains("__shfl_xor_sync(0xffffffff,"), "expected __shfl_xor_sync;\ngot:\n{cu}");
    assert!(cu.contains("__shfl_sync(0xffffffff,"), "expected __shfl_sync;\ngot:\n{cu}");
}

// ─── host — struct and constructor ───────────────────────────────────────────

#[test]
fn host_unified_field_becomes_cuda_slice() {
    let (_, rs) = cuda_codegen("host_cuda_slice", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("buf: CudaSlice<f64>"),
        "expected CudaSlice field;\ngot:\n{rs}");
}

#[test]
fn host_init_uploads_unified_via_htod() {
    // The htod upload doesn't happen inside `Scale::new` itself anymore --
    // `Scale::new`'s `data` param is already a `CudaSlice<f64>` (see
    // `host_unified_field_becomes_cuda_slice`); the upload happens at the
    // CONSTRUCTOR CALL SITE instead (`emit_kernel_ctor_args`), converting the
    // host `Vec` argument before it reaches `Scale::new`. A source snippet
    // with no such call site (as this test previously had) can never emit
    // `clone_htod` anywhere, regardless of whether the codegen is correct --
    // this was a stale test from before that refactor; a real call site is
    // needed to exercise the assertion at all.
    let (_, rs) = cuda_codegen("host_htod", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k = Scale(data)
"#);
    assert!(rs.contains("clone_htod"),
        "expected clone_htod at the Scale(data) constructor call site;\ngot:\n{rs}");
}

#[test]
fn host_array_fill_becomes_alloc_zeros() {
    let (_, rs) = cuda_codegen("host_alloc_zeros", r#"
kernel Z:
    mut [float]'unified buf
    init(int n):
        buf = [0.0, 0.0, 0.0, 0.0]
    def ():
        let tid = .thread.x
        buf[tid] = 0.0
"#);
    assert!(rs.contains("clone_htod"),
        "expected literal array upload;\ngot:\n{rs}");
}

#[test]
fn host_kernel_new_inlines_top_level_scalar() {
    // A top-level scalar `let` referenced inside a kernel's `init(...)` body
    // (here via `[0 for ..<n]`) used to emit a bare `n` identifier in the
    // generated `impl VectorAdd { fn new(...) }` -- that constructor is its
    // own Rust fn/impl block, textually and scope-wise separate from
    // `fn main()`, which is the only place `n` actually becomes a Rust local
    // (see `top_level_scalars`'s doc in `cuda::host`). A real E0425
    // ("cannot find value `n` in this scope"), confirmed via `cargo check`.
    let (_, rs) = cuda_codegen("host_kernel_new_scalar", r#"
let n = 1000

kernel VectorAdd:
    let [int]'global  a
    mut [int]'unified result

    init([int]'global input_a):
        a = input_a
        result = [0 for ..<n]

    def ():
        let i = .thread.x
        result[i] = a[i]

var host_a = [i for i in 0..<n]
var k = VectorAdd(host_a)
kernel:
    k(block = 256)
"#);
    assert!(rs.contains("alloc_zeros::<isize>(1000 as usize)"),
        "expected the top-level scalar `n` inlined as its literal value inside `VectorAdd::new`;\ngot:\n{rs}");
    let new_fn = rs.split("fn new(").nth(1).unwrap_or("");
    assert!(!new_fn.contains("(n as usize)"),
        "`VectorAdd::new` must not reference bare `n` -- it isn't in scope there;\ngot:\n{rs}");
}

#[test]
fn host_shared_field_absent_from_rust_struct() {
    let (_, rs) = cuda_codegen("host_shared_absent", r#"
kernel S:
    mut [float]'unified out
    let [float]'actor  scratch
    def ():
        let tid = .thread.x
        out[tid] = scratch[0]
"#);
    assert!(!rs.contains("scratch: CudaSlice"),
        "'actor field must not appear as CudaSlice in Rust struct;\ngot:\n{rs}");
}

// ─── host — __boring_launch ───────────────────────────────────────────────────

#[test]
fn host_boring_launch_has_no_smem_param() {
    let (_, rs) = cuda_codegen("launch_no_smem_param", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    // grid_dim is Option here because Scale's first field is a 'unified array (auto grid sizing).
    assert!(rs.contains("fn __boring_launch(mut self, block_dim: (u32,u32,u32), grid_dim: Option<(u32,u32,u32)>, after: &[&Arc<CudaStream>], priority: i32)"),
        "expected __boring_launch signature with after and priority params;\ngot:\n{rs}");
}

#[test]
fn host_no_dynamic_shared_smem_is_zero() {
    let (_, rs) = cuda_codegen("smem_zero", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("let smem_bytes: u32 = 0u32"),
        "expected smem_bytes = 0 for no dynamic shared field;\ngot:\n{rs}");
}

#[test]
fn host_dynamic_shared_smem_uses_block_x_times_elem_size() {
    let (_, rs) = cuda_codegen("smem_dynamic", r#"
kernel D:
    mut [float]'unified out
    let [float]'actor  scratch
    def ():
        let tid = .thread.x
        out[tid] = scratch[0]
"#);
    assert!(rs.contains("block_dim.0 as usize * 8"),
        "expected block_dim.0 * sizeof(f64)=8 for dynamic 'actor;\ngot:\n{rs}");
}

#[test]
fn host_unified_arg_passed_as_mut_ref_in_launch() {
    let (_, rs) = cuda_codegen("launch_mut_ref", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("(&mut self.buf)"),
        "expected &mut self.buf for 'unified launch arg;\ngot:\n{rs}");
}

#[test]
fn host_const_arg_passed_as_immutable_ref_in_launch() {
    let (_, rs) = cuda_codegen("launch_const_ref", r#"
kernel C:
    mut [float]'unified buf
    let float'const     factor
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * factor
"#);
    assert!(rs.contains("(&self.factor)"),
        "expected &self.factor for 'const launch arg;\ngot:\n{rs}");
}

// ─── host — kernel call site ─────────────────────────────────────────────────
// TODO: these tests use kernel: block syntax; the CUDA transpiler needs to handle
// Stmt::KernelBlock before they can pass (transpiler currently emits nothing for it).

#[test]
fn host_kernel_launch_calls_boring_launch_without_smem() {
    let (_, rs) = cuda_codegen("call_site", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k = Scale(data)
kernel:
    k(block = 2)
"#);
    // Auto grid sizing: Scale's first field is a 'unified array, so grid is None when omitted.
    assert!(rs.contains("__boring_launch((2 as u32, 1, 1), None, &[], 0i32)?"),
        "expected __boring_launch((block_dim), None, &[], 0i32) with auto grid;\ngot:\n{rs}");
}

// ─── infrastructure ───────────────────────────────────────────────────────────

#[test]
fn build_rs_invokes_nvcc_and_sets_ptx_path() {
    let (build, _) = build_rs_and_toml("infra_build_rs", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(build.contains("nvcc"), "build.rs must invoke nvcc;\ngot:\n{build}");
    assert!(build.contains("BORING_PTX_PATH"),
        "build.rs must set BORING_PTX_PATH;\ngot:\n{build}");
}

#[test]
fn cargo_toml_depends_on_cudarc() {
    let (_, toml) = build_rs_and_toml("infra_cargo_toml", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(toml.contains("cudarc"),
        "Cargo.toml must depend on cudarc;\ngot:\n{toml}");
    assert!(toml.contains("\"cublas\""),
        "Cargo.toml must enable cudarc's cuBLAS support;\ngot:\n{toml}");
    // Regression guard for the Screen/display feature (see
    // `screen_present_and_key` below): a compute-only program must stay free
    // of the windowing/present dependencies it needs.
    assert!(!toml.contains("winit"), "winit should not be present for compute-only;\ngot:\n{toml}");
    assert!(!toml.contains("softbuffer"), "softbuffer should not be present for compute-only;\ngot:\n{toml}");
}

// ─── 2D block / grid launch ───────────────────────────────────────────────────

#[test]
fn host_2d_block_tuple_becomes_dim3() {
    let (_, rs) = cuda_codegen("launch_2d_block", r#"
kernel Grid2D:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k = Grid2D(data)
kernel:
    k(block = (16, 16))
"#);
    assert!(rs.contains("(16 as u32, 16 as u32, 1)"),
        "expected (16, 16, 1) dim3 for 2D block tuple;\ngot:\n{rs}");
}

#[test]
fn host_3d_block_tuple_becomes_dim3() {
    let (_, rs) = cuda_codegen("launch_3d_block", r#"
kernel Grid3D:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k = Grid3D(data)
kernel:
    k(block = (8, 8, 4))
"#);
    assert!(rs.contains("(8 as u32, 8 as u32, 4 as u32)"),
        "expected (8, 8, 4) dim3 for 3D block tuple;\ngot:\n{rs}");
}

// ─── Item 1 — automatic grid sizing ───────────────────────────────────────────

#[test]
fn host_auto_grid_sizing_computed_from_first_array_len() {
    let (_, rs) = cuda_codegen("auto_grid", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k = Scale(data)
kernel:
    k(block = 2)
"#);
    assert!(rs.contains("((n + block_dim.0 - 1) / block_dim.0, 1, 1)"),
        "expected auto grid calculation;\ngot:\n{rs}");
    assert!(rs.contains("grid_dim: Option<(u32,u32,u32)>"),
        "expected optional grid_dim param;\ngot:\n{rs}");
    // Without `grid =`, the call site passes None.
    assert!(rs.contains("__boring_launch((2 as u32, 1, 1), None, &[], 0i32)"),
        "expected None grid arg at call site;\ngot:\n{rs}");
}

// ─── Item 2 — [T, N]'local fixed-size local arrays ─────────────────────────────

#[test]
fn device_local_array_declared_in_body() {
    let (cu, _) = cuda_codegen("local_array", r#"
kernel L:
    mut [float]'unified out
    let [float, 8]'local tmp
    def ():
        let tid = .thread.x
        out[tid] = tmp[0]
"#);
    assert!(cu.contains("double tmp[8];"),
        "expected fixed-size local array declaration;\ngot:\n{cu}");
}

// ─── Item 3 — atomics via 'actor'global ────────────────────────────────────────

#[test]
fn device_actor_global_uses_atomic_add() {
    let (cu, _) = cuda_codegen("atomic_add", r#"
kernel A:
    mut [int]'actor'global counts
    def ():
        let tid = .thread.x
        counts[0] += tid
"#);
    assert!(cu.contains("atomicAdd(&counts[0]"),
        "expected atomicAdd for 'actor'global compound assign;\ngot:\n{cu}");
    assert!(cu.contains("int64_t* counts"),
        "expected 'actor'global field as pointer param;\ngot:\n{cu}");
}

// ─── 'actor'unified — atomics on host+device DRAM ──────────────────────────────

#[test]
fn device_actor_unified_uses_atomic_add() {
    let (cu, rs) = cuda_codegen("actor_unified_add", r#"
kernel A:
    mut [int]'actor'unified counts
    def ():
        let tid = .thread.x
        counts[0] += tid
"#);
    assert!(cu.contains("atomicAdd(&counts[0]"),
        "expected atomicAdd for 'actor'unified compound assign;\ngot:\n{cu}");
    assert!(cu.contains("int64_t* counts"),
        "expected 'actor'unified field as pointer param;\ngot:\n{cu}");
    // Unlike 'actor'global, 'actor'unified is host-visible — it must get the same
    // D2H read accessor 'unified fields get.
    assert!(rs.contains("fn read_counts(&self)"),
        "expected a host-side read_counts() accessor for 'actor'unified;\ngot:\n{rs}");
}

// ─── Item 9 — print in kernel → printf ─────────────────────────────────────────

#[test]
fn device_print_emits_printf() {
    let (cu, _) = cuda_codegen("device_printf", r#"
kernel P:
    mut [int]'unified buf
    def ():
        let int x = 5
        print "val = {x}"
"#);
    assert!(cu.contains("printf(\"val = %lld\\n\", x);"),
        "expected printf with %lld for int;\ngot:\n{cu}");
}

// ─── Item 4 — sequential kernel launches in kernel: block ───────────────────

#[test]
fn item4_sequential_launches_in_kernel_block() {
    let (_, rs) = cuda_codegen("sequential_launches", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k1 = Scale(data)
mut k2 = Scale(data)
kernel:
    k1(block = 2)
    k2(block = 2)
"#);
    // Both launches should appear; sequential ordering is guaranteed by the block.
    assert!(rs.contains("k1.__boring_launch("),
        "expected k1.__boring_launch in kernel: block;\ngot:\n{rs}");
    assert!(rs.contains("k2.__boring_launch("),
        "expected k2.__boring_launch in kernel: block;\ngot:\n{rs}");
    let pos_k1 = rs.find("k1.__boring_launch(").unwrap();
    let pos_k2 = rs.find("k2.__boring_launch(").unwrap();
    assert!(pos_k1 < pos_k2, "k1 launch should appear before k2 launch;\ngot:\n{rs}");
}

#[test]
fn item4_no_after_passes_empty_slice() {
    let (_, rs) = cuda_codegen("no_after_dep", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k = Scale(data)
kernel:
    k(block = 2)
"#);
    // Without `after =`, the call site passes &[] and priority defaults to 0.
    assert!(rs.contains("__boring_launch((2 as u32, 1, 1), None, &[], 0i32)"),
        "expected &[] as after arg and 0i32 priority when not specified;\ngot:\n{rs}");
}

#[test]
fn after_dependency_references_the_real_stream_field_name() {
    // `after = ka` used to generate `&ka.stream` -- the kernel struct's real
    // field is `__stream` (double-underscore; `KernelHandle<T>`'s OWN field
    // really is named `stream`, a different type entirely, which is presumably
    // how this went unnoticed). A real E0609 ("no field `stream` on type
    // `Scale`, did you mean `__stream`"), confirmed via `cargo check` against
    // real cudarc 0.19.8 -- this exact combination (an `after =` dependency on
    // another kernel struct variable) had no prior test coverage at all.
    let (_, rs) = cuda_codegen("after_dep_stream_field", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut ka = Scale(data)
mut kb = Scale(data)
kernel:
    ka(block = 2)
    kb(block = 2, after = ka)
"#);
    assert!(rs.contains("&[&ka.__stream]"),
        "expected the after = dependency to reference ka.__stream, not ka.stream;\ngot:\n{rs}");
    assert!(!rs.contains("&ka.stream]"),
        "must not reference the nonexistent ka.stream field;\ngot:\n{rs}");
}

// ─── Item 5 — dtod inference (analysis comment) ──────────────────────────────

#[test]
fn item5_dtod_candidate_produces_comment_or_direct_pass() {
    // When one kernel's output buffer is fed directly into another kernel
    // as input, the transpiler passes the buffer via `.clone()` -- a real
    // device-to-device copy (`CudaSlice::clone()`'s own `clone_dtod`,
    // confirmed against real cudarc 0.19.8 source), NOT a host round-trip
    // and NOT a bare move. A bare move used to be this optimization's actual
    // behavior, but it applied unconditionally regardless of whether the
    // source kernel variable (`k1`) is used again afterward -- a real E0382
    // ("use of partially moved value") confirmed via `cargo check` the
    // moment `k1` is read or dispatched again later. `.clone()` is correct
    // in every case and still far cheaper than a full D2H+H2D round trip.
    let (_, rs) = cuda_codegen("dtod_candidate", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k1 = Scale(data)
kernel:
    k1(block = 2)
mut k2 = Scale(k1.buf)
kernel:
    k1(block = 2)
    k2(block = 2)
print "{k1.buf[0]}"
"#);
    assert!(rs.contains("Scale::new(boring_gpu_ctx(), k1.buf.clone())"),
        "expected a real device-to-device .clone(), not a bare move, so k1 stays usable afterward, and not a D2H+H2D round trip;\ngot:\n{rs}");
}

// ─── GPU device properties ────────────────────────────────────────────────────

// ─── saxpy example ────────────────────────────────────────────────────────────

#[test]
fn example_saxpy() {
    let src = std::fs::read_to_string("examples/saxpy.br").expect("examples/saxpy.br not found");
    let (cu, rs) = cuda_codegen("saxpy_example", &src);

    // Device kernel — the example uses float32 throughout (not the bare
    // `float`/`float64` alias), since MSL (--target metal, this same source's
    // other advertised target) has no native `double`.
    assert!(cu.contains("__global__ void Saxpy_kernel("), "missing Saxpy_kernel;\ngot:\n{cu}");
    assert!(cu.contains("const float alpha"),            "missing const scalar alpha;\ngot:\n{cu}");
    assert!(cu.contains("const float* x"),              "missing x param;\ngot:\n{cu}");
    assert!(cu.contains("float* y"),                    "missing y param;\ngot:\n{cu}");
    assert!(cu.contains("y[i] = ((alpha * x[i]) + y[i])"), "missing saxpy body;\ngot:\n{cu}");

    // Host struct
    assert!(rs.contains("struct Saxpy"),          "missing struct Saxpy;\ngot:\n{rs}");
    // A scalar `'const` field (`alpha` has no array type) is a plain kernel-launch
    // parameter, not a device buffer -- `CudaSlice<f64>` here was a real E0308,
    // confirmed via a `cargo check` against real cudarc 0.19.8 (the constructor
    // assigns it a bare `f64`, not a `CudaSlice`). See `host_field_type`'s fix.
    assert!(rs.contains("alpha: f32"),           "missing alpha field;\ngot:\n{rs}");
    assert!(rs.contains("x: Arc<CudaSlice<f32>>"), "missing shared read-only x field;\ngot:\n{rs}");
    assert!(rs.contains("y: CudaSlice<f32>"),    "missing y field;\ngot:\n{rs}");

    // Host main: print, float cast, enumerate loop
    assert!(rs.contains("println!("),                      "print not translated to println!;\ngot:\n{rs}");
    assert!(rs.contains("as f32)"),                        "float32() cast not translated;\ngot:\n{rs}");
    assert!(rs.contains(".iter().enumerate()"),            "for i,v not translated to enumerate;\ngot:\n{rs}");
}

// ─── KernelHandle must_use ─────────────────────────────────────────────────────

#[test]
fn kernel_handle_is_must_use() {
    // Dropping a `KernelHandle<T>` without `.wait`/`.inner` used to compile
    // silently -- `#[must_use]` turns that into a compiler warning instead.
    let (_, rs) = cuda_codegen("kernel_handle_must_use", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(
        rs.contains("#[must_use = \"a KernelHandle must be waited on (.wait/.inner) or the launch may not be synchronized\"]\nstruct KernelHandle<T>"),
        "expected #[must_use] directly above struct KernelHandle<T>;\ngot:\n{rs}"
    );
}

// ─── explicit `grid =` override ────────────────────────────────────────────────

#[test]
fn explicit_grid_arg_is_not_silently_dropped() {
    // A kernel with a 1D auto-grid-capable field (`buf`) makes `grid_dim` an
    // `Option<(u32,u32,u32)>` parameter -- but `k(block=.., grid=..)` used to
    // ignore any explicit `grid` label entirely and always pass `None`,
    // silently overriding the caller's 2D/3D grid with 1D-length inference
    // (or `(1,1,1)` when the kernel has no auto-grid field at all). Confirmed
    // via a real generated project: the emitted call dropped `grid = (4, 4, 1)`
    // and passed `None` instead. `grid` must now be threaded through as
    // `Some((gx, gy, gz))`, matching the Metal backend's identical handling.
    let (_, rs) = cuda_codegen("explicit_grid", r#"
kernel Scale2D:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0, 3.0, 4.0]
mut k = Scale2D(data)
kernel:
    k(block = (16, 16, 1), grid = (4, 4, 1))
"#);
    assert!(
        rs.contains("k.__boring_launch((16 as u32, 16 as u32, 1 as u32), Some((4 as u32, 4 as u32, 1 as u32)), &[], 0i32)"),
        "explicit grid=(4,4,1) must reach __boring_launch as Some((4,4,1)), not None;\ngot:\n{rs}"
    );
}

// ─── GPU error classification ─────────────────────────────────────────────────

#[test]
fn kernel_launch_and_sync_errors_are_classified_by_curesult() {
    // cudarc's own `DriverError` Display already calls
    // `cuGetErrorName`/`cuGetErrorString` (real message present already),
    // but gave no way to tell failure classes apart at a glance. A real
    // `catch`-by-variant isn't reachable here -- confirmed cuda::host has no
    // `Stmt::Try` handling at all (unlike the general/wgpu-shared pipeline),
    // the same prerequisite gap already blocking `with` there
    // (scoped-access-blocks.md) -- so this only classifies the message via
    // `__boring_cuda_classify_error`, applied at kernel launch and both
    // stream-sync points. Verified to compile clean via a real `cargo check`
    // against real cudarc 0.19.8 (with the `cuda-12080` feature, no real
    // CUDA toolkit needed for type-checking).
    let (_, rs) = cuda_codegen("gpu_error_classify", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("fn __boring_cuda_classify_error(e: cudarc::driver::DriverError)"),
        "expected the __boring_cuda_classify_error helper;\ngot:\n{rs}");
    assert!(rs.contains("CUresult::CUDA_ERROR_OUT_OF_MEMORY => \"GPU out of memory\""),
        "expected CUDA_ERROR_OUT_OF_MEMORY classified as GPU out of memory;\ngot:\n{rs}");
    assert!(rs.contains("unsafe { launcher.launch(cfg) }.map_err(__boring_cuda_classify_error)?;"),
        "expected the kernel launch call to classify its error;\ngot:\n{rs}");
    assert!(rs.contains("self.stream.synchronize().map_err(__boring_cuda_classify_error)?;"),
        "expected KernelHandle::wait's sync call to classify its error;\ngot:\n{rs}");
    // An oversized `block =` is the real, common case CUDA_ERROR_INVALID_VALUE
    // covers -- `cuLaunchKernel` rejects it at the driver level. Boring
    // deliberately does not duplicate this check in the validator or
    // interpreter; it defers entirely to this real runtime classification.
    assert!(rs.contains("CUresult::CUDA_ERROR_INVALID_VALUE => \"GPU launch configuration invalid (e.g. block size exceeds device limits)\""),
        "expected CUDA_ERROR_INVALID_VALUE classified as an invalid launch config, covering an oversized block size;\ngot:\n{rs}");
}

// ─── atomic min/max/swap/cas ───────────────────────────────────────────────────

#[test]
fn device_atomic_method_calls_map_to_cuda_intrinsics() {
    // `arr[i].min/max/swap/cas(...)` on an `'actor'global` field -- unlike
    // `+= -= &= |= ^=` (a statement-only compound-assign desugar via
    // try_atomic_assign), these are handled in expression position since
    // atomicMin/Max/Exch/CAS all return the previous value in real CUDA C.
    let (cu, _) = cuda_codegen("atomic_methods", r#"
kernel Histogram:
    mut [int]'actor'global counts
    init([int]'actor'global data):
        counts = data
    def ():
        let bucket = .thread.x
        counts[bucket].min(5)
        counts[bucket].max(5)
        let old_swap = counts[bucket].swap(0)
        let old_cas = counts[bucket].cas(0, 1)
"#);
    assert!(cu.contains("atomicMin(&counts[bucket], 5);"), "expected atomicMin;\ngot:\n{cu}");
    assert!(cu.contains("atomicMax(&counts[bucket], 5);"), "expected atomicMax;\ngot:\n{cu}");
    assert!(cu.contains("atomicExch(&counts[bucket], 0)"), "expected atomicExch;\ngot:\n{cu}");
    assert!(cu.contains("atomicCAS(&counts[bucket], 0, 1)"), "expected atomicCAS;\ngot:\n{cu}");
}

// ─── Labeled multi-dimensional arrays (docs/array-multidim-types.md) ───────

#[test]
fn device_labeled_index_lowers_to_row_major_index() {
    let (cu, _) = cuda_codegen("labeled_at", r#"
kernel Img:
    mut [float, width = 4, height = 4]'unified img
    init([float, width = 4, height = 4]'unified data):
        img = data
    def ():
        let c = .thread.x
        let r = .thread.y
        img[width = c, height = r] = img[width = c, height = r] * 2.0
"#);
    assert!(cu.contains("img[c + r * 4]"),
        "expected [width=c,height=r] to lower to row-major c + r*width;\ngot:\n{cu}");
}

#[test]
fn device_labeled_axis_property_lowers_to_literals() {
    let (cu, _) = cuda_codegen("labeled_width_height", r#"
kernel Img:
    mut [float, width = 4, height = 8]'unified img
    init([float, width = 4, height = 8]'unified data):
        img = data
    def ():
        let c = .thread.x
        let r = .thread.y
        if c < img.width and r < img.height:
            img[width = c, height = r] = 0.0
"#);
    assert!(cu.contains("c < 4"), "expected img.width to lower to the literal 4;\ngot:\n{cu}");
    assert!(cu.contains("r < 8"), "expected img.height to lower to the literal 8;\ngot:\n{cu}");
}

#[test]
fn device_labeled_array_field_becomes_pointer_param() {
    let (cu, _) = cuda_codegen("labeled_ptr_param", r#"
kernel Img:
    mut [float, width = 4, height = 4]'unified img
    init([float, width = 4, height = 4]'unified data):
        img = data
    def ():
        let c = .thread.x
        let r = .thread.y
        img[width = c, height = r] = 0.0
"#);
    assert!(cu.contains("__global__ void Img_kernel(double* img)"),
        "expected a LabeledArray field to become a flat pointer param, same as [T]'unified;\ngot:\n{cu}");
}

#[test]
fn device_labeled_array_3_axis_lowers_to_row_major_index() {
    let (cu, _) = cuda_codegen("labeled_3_axis", r#"
kernel Vol:
    mut [float, x = 4, y = 4, z = 4]'unified vol
    init([float, x = 4, y = 4, z = 4]'unified data):
        vol = data
    def ():
        let tx = .thread.x
        let ty = .thread.y
        let tz = .thread.z
        vol[x = tx, y = ty, z = tz] = vol[x = tx, y = ty, z = tz] * 2.0
"#);
    assert!(cu.contains("vol[tx + ty * 4 + tz * 16]"),
        "expected [x,y,z] to lower to row-major x + y*4 + z*(4*4);\ngot:\n{cu}");
}

#[test]
fn device_shared_labeled_array_becomes_fixed_shared_decl() {
    let (cu, _) = cuda_codegen("shared_labeled", r#"
kernel Tile:
    mut [float]'unified out
    let [float, width = 4, height = 4]'actor tile
    def ():
        let c = .thread.x
        let r = .thread.y
        out[0] = tile[width = c, height = r]
"#);
    assert!(cu.contains("__shared__ double tile[16];"),
        "expected fixed __shared__ decl sized width*height, not extern __shared__;\ngot:\n{cu}");
}

#[test]
fn kernel_field_labeled_array_actor_global_is_valid() {
    let (cu, _) = cuda_codegen("labeled_actor_global", r#"
kernel Hist:
    mut [int, width = 4, height = 4]'actor'global hist
    init([int, width = 4, height = 4]'actor'global data):
        hist = data
    def ():
        let c = .thread.x
        let r = .thread.y
        hist[width = c, height = r] = hist[width = c, height = r] + 1
"#);
    assert!(cu.contains("hist"), "expected a LabeledArray'actor'global field to compile through codegen;\ngot:\n{cu}");
}

#[test]
fn kernel_field_labeled_array_bare_unified_is_valid() {
    let (cu, rs) = cuda_codegen("labeled_bare_unified", r#"
kernel Img:
    mut [float, width = 4, height = 4]'unified img
    init([float, width = 4, height = 4]'unified data):
        img = data
    def ():
        let c = .thread.x
        let r = .thread.y
        img[width = c, height = r] = img[width = c, height = r] * 2.0
"#);
    assert!(cu.contains("__global__ void Img_kernel(double* img)"),
        "expected bare 'unified LabeledArray field to compile to a pointer param;\ngot:\n{cu}");
    assert!(rs.contains("img: CudaSlice<f64>"),
        "expected bare 'unified LabeledArray field to become a CudaSlice host field, same as [T]'unified;\ngot:\n{rs}");
}

#[test]
fn host_labeled_array_field_infers_2d_grid() {
    let (_, rs) = cuda_codegen("labeled_2d_grid", r#"
kernel Img:
    mut [float, width = 16, height = 32]'unified img
    init([float, width = 16, height = 32]'unified data):
        img = data
    def ():
        let c = .thread.x
        let r = .thread.y
        img[width = c, height = r] = img[width = c, height = r] * 2.0
"#);
    assert!(rs.contains("((16 + block_dim.0 - 1) / block_dim.0)"),
        "expected grid.x inferred from width=16;\ngot:\n{rs}");
    assert!(rs.contains("((32 + block_dim.1 - 1) / block_dim.1)"),
        "expected grid.y inferred from height=32;\ngot:\n{rs}");
}

#[test]
fn host_labeled_array_3_axis_infers_3d_grid() {
    let (_, rs) = cuda_codegen("labeled_3d_grid", r#"
kernel Vol:
    mut [float, x = 8, y = 16, z = 32]'unified vol
    init([float, x = 8, y = 16, z = 32]'unified data):
        vol = data
    def ():
        let tx = .thread.x
        let ty = .thread.y
        let tz = .thread.z
        vol[x = tx, y = ty, z = tz] = vol[x = tx, y = ty, z = tz] * 2.0
"#);
    assert!(rs.contains("((8 + block_dim.0 - 1) / block_dim.0)"), "expected grid.x from x=8;\ngot:\n{rs}");
    assert!(rs.contains("((16 + block_dim.1 - 1) / block_dim.1)"), "expected grid.y from y=16;\ngot:\n{rs}");
    assert!(rs.contains("((32 + block_dim.2 - 1) / block_dim.2)"), "expected grid.z from z=32;\ngot:\n{rs}");
}

// ─── Dynamic-shape LabeledArray: grid inference from shadow fields ─────────

#[test]
fn host_dynamic_labeled_array_field_infers_2d_grid_from_shadow_fields() {
    let (_, rs) = cuda_codegen("dynamic_labeled_2d_grid", r#"
kernel Img:
    mut [float, width, height]'unified img
    init([float]'unified data, uint w, uint h):
        img = data.reshape(width = w, height = h)
    def ():
        let c = .thread.x
        let r = .thread.y
        img[width = c, height = r] = img[width = c, height = r] * 2.0
"#);
    assert!(rs.contains("self.__img_axis0"), "expected grid.x inferred from the __img_axis0 shadow field;\ngot:\n{rs}");
    assert!(rs.contains("self.__img_axis1"), "expected grid.y inferred from the __img_axis1 shadow field;\ngot:\n{rs}");
    assert!(!rs.contains("self.img.len()"), "should not fall back to 1D length-based grid inference;\ngot:\n{rs}");
}

#[test]
fn host_dynamic_labeled_array_3_axis_infers_3d_grid_from_shadow_fields() {
    let (_, rs) = cuda_codegen("dynamic_labeled_3d_grid", r#"
kernel Vol:
    mut [float, x, y, z]'unified vol
    init([float]'unified data, uint xn, uint yn, uint zn):
        vol = data.reshape(x = xn, y = yn, z = zn)
    def ():
        let tx = .thread.x
        let ty = .thread.y
        let tz = .thread.z
        vol[x = tx, y = ty, z = tz] = vol[x = tx, y = ty, z = tz] * 2.0
"#);
    assert!(rs.contains("self.__vol_axis0"), "expected grid.x from the __vol_axis0 shadow field;\ngot:\n{rs}");
    assert!(rs.contains("self.__vol_axis1"), "expected grid.y from the __vol_axis1 shadow field;\ngot:\n{rs}");
    assert!(rs.contains("self.__vol_axis2"), "expected grid.z from the __vol_axis2 shadow field;\ngot:\n{rs}");
    assert!(!rs.contains("self.vol.len()"), "should not fall back to 1D length-based grid inference;\ngot:\n{rs}");
}

// ─── .min/.max/.swap/.cas without 'actor — plain, non-atomic fallback ─────────

#[test]
fn atomic_method_calls_degrade_to_plain_read_modify_write_without_actor() {
    // `.min/.max/.swap/.cas` work on *any* indexed element, not just an
    // `'actor'global`/`'actor'unified` one -- matching `+=`/`-=`/etc.'s
    // existing degrade-to-plain-arithmetic behavior off a non-actor field,
    // rather than erroring or (worse) silently doing nothing. Bridged via a
    // GNU statement-expression (`({ ... })`) since there's no atomic
    // intrinsic to lean on for the "return the previous value" contract.
    let (cu, _) = cuda_codegen("plain_atomic_methods", r#"
kernel Scale:
    mut [int]'unified buf
    init([int]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        let m = buf[tid].min(5)
        let x = buf[tid].max(5)
        let s = buf[tid].swap(0)
        let c = buf[tid].cas(0, 1)
"#);
    assert!(cu.contains("({ auto __old = buf[tid]; buf[tid] = min(buf[tid], (5)); __old; })"),
        "expected plain min via a GNU statement-expression;\ngot:\n{cu}");
    assert!(cu.contains("({ auto __old = buf[tid]; buf[tid] = max(buf[tid], (5)); __old; })"),
        "expected plain max via a GNU statement-expression;\ngot:\n{cu}");
    assert!(cu.contains("({ auto __old = buf[tid]; buf[tid] = (0); __old; })"),
        "expected plain swap via a GNU statement-expression;\ngot:\n{cu}");
    assert!(cu.contains("({ auto __old = buf[tid]; if (__old == (0)) buf[tid] = (1); __old; })"),
        "expected plain cas via a GNU statement-expression;\ngot:\n{cu}");
}

// ─── Screen / display (docs/gpu-display.md) ───────────────────────────────────
//
// CUDA has no native presentation API, so a `Screen` program blits the
// `'surface` buffer to a window via `softbuffer` after a per-frame D2H
// readback — see `cuda::host`'s Screen-support doc comment. These are
// codegen-shape snapshot tests (no real GPU/window involved); real-hardware
// validation for this feature was performed on the ROCm backend instead (see
// `docs/rocm-backend.md`'s Screen section) — CUDA has no NVIDIA GPU available
// in this project's dev environment (see `docs/cuda-module.md`).

#[test]
fn screen_present_and_key() {
    let src = r#"
let width  = 64
let height = 48
let screen = Screen(Dimension(width, height), title = "Test")

kernel Plasma:
    mut [uint]'surface pixels
    let Dimension dim
    var float t

    init(Dimension d):
        pixels = [0 for ..<d.width * d.height]
        dim    = d
        t      = 0.0

    def ():
        pixels[0] = 0xFF000000

var mut k = Plasma(Dimension(width, height))

kernel:
    loop:
        k.t = float(screen.time)
        k(block = (16, 16))
        screen.present(k.pixels)
        if screen.key("\x1B"):
            break
"#;
    let (_cu, rs) = cuda_codegen("screen_present", src);

    // Window/event-loop plumbing (winit 0.28's `run_return` API).
    assert!(rs.contains("winit::platform::run_return::EventLoopExtRunReturn"), "missing run_return import;\ngot:\n{rs}");
    assert!(rs.contains("winit::event_loop::EventLoop::new()"), "missing EventLoop::new();\ngot:\n{rs}");
    assert!(rs.contains(".run_return(|__boring_event, _, __boring_cf|"), "missing run_return call;\ngot:\n{rs}");
    assert!(rs.contains("winit::event_loop::ControlFlow::Exit"), "missing ControlFlow::Exit;\ngot:\n{rs}");

    // softbuffer present path.
    assert!(rs.contains("fn boring_screen_present("), "missing present helper;\ngot:\n{rs}");
    assert!(rs.contains("softbuffer::Surface"), "missing softbuffer::Surface;\ngot:\n{rs}");
    assert!(rs.contains("fn read_pixels(&self)"), "missing read_pixels D2H accessor;\ngot:\n{rs}");
    assert!(rs.contains("k.as_ref().unwrap().read_pixels()"), "present call should read back via the Option-wrapped kernel var;\ngot:\n{rs}");
    assert!(rs.contains("boring_screen_present(&mut boring_sb_surface, &__boring_px,"), "missing present call;\ngot:\n{rs}");

    // screen.key(...) + break.
    let escape_check = "boring_keys.contains(&__boring_key_name(&*(\"\\x1B\")))";
    assert!(rs.contains(escape_check), "missing Escape key check;\ngot:\n{rs}");

    // Kernel var is Option<T>-wrapped (see `screen_kvar_ref`'s doc) so
    // `__boring_launch`'s `mut self` can be taken/put-back across the FnMut
    // closure's repeated calls.
    assert!(rs.contains("let mut k = Some(Plasma::new("), "kernel var must be Option-wrapped;\ngot:\n{rs}");
    assert!(rs.contains("k = Some(k.take().unwrap().__boring_launch("), "dispatch must use take()/Some(..) inside the render loop;\ngot:\n{rs}");
    assert!(rs.contains(".expect(\"cuda: kernel dispatch failed\")"), "render-loop dispatch must use .expect(...), not `?` (closure returns `()`);\ngot:\n{rs}");

    // 'surface + Dimension field pair must drive a genuinely 2D grid, not the
    // naive 1D length-based fallback (see `emit_boring_launch`'s dim_field fix
    // — confirmed on real ROCm hardware to matter: the 1D fallback only
    // computed the image's first `block_dim.1` rows).
    assert!(rs.contains("let __w = self.dim.width; let __h = self.dim.height;"), "missing 2D dim-aware grid sizing;\ngot:\n{rs}");
    assert!(rs.contains("(__h + block_dim.1 - 1) / block_dim.1"), "grid_dim.y must be derived from the Dimension field's height;\ngot:\n{rs}");

    // `Dimension` needs cudarc's `DeviceRepr` marker to be passed as a launch arg.
    assert!(rs.contains("unsafe impl cudarc::driver::DeviceRepr for Dimension {}"), "missing DeviceRepr impl for Dimension;\ngot:\n{rs}");
}

#[test]
fn screen_cargo_toml_deps() {
    let src = r#"
let screen = Screen(Dimension(64, 48), title = "Test")

kernel Plasma:
    mut [uint]'surface pixels
    let Dimension dim
    init(Dimension d):
        pixels = [0 for ..<d.width * d.height]
        dim    = d
    def ():
        pixels[0] = 0xFF000000

var mut k = Plasma(Dimension(64, 48))

kernel:
    loop:
        k(block = (16, 16))
        screen.present(k.pixels)
        if screen.key("\x1B"):
            break
"#;
    let (_, toml) = build_rs_and_toml("screen_cargo_toml", src);
    assert!(toml.contains("winit = \"0.28\""), "missing winit dep for a Screen program;\ngot:\n{toml}");
    assert!(toml.contains("softbuffer = \"0.3\""), "missing softbuffer dep for a Screen program;\ngot:\n{toml}");
    assert!(toml.contains("cudarc"), "must still depend on cudarc;\ngot:\n{toml}");
}

// ─── device — auto-sync barrier recurses into top-level `if` ──────────────────

#[test]
fn device_auto_sync_barrier_found_when_loop_nested_inside_top_level_if() {
    // No explicit `sync` here — relies on the auto-inserted write-phase barrier
    // (`first_loop_index` in transpiler/helpers.rs). The accumulation loop that reads
    // `shared` cross-thread is nested inside a top-level `if`, not a bare top-level
    // `for`/`while` sibling — `first_loop_index` used to only match a bare top-level
    // loop statement directly, so this shape was invisible to it and no barrier at
    // all was emitted before the loop, a real cross-thread race on shared memory.
    let (cu, _) = cuda_codegen("auto_sync_nested_if", r#"
kernel Reduce:
    let [int, 4]'actor shared

    def ():
        let tid = .thread.x
        if tid == 0:
            shared[0] = 0
        if true:
            for i in 0..<4:
                shared[i] = shared[i] + 1
"#);
    assert!(cu.contains("__syncthreads();"),
        "expected an auto-inserted __syncthreads() before the loop nested inside \
         the top-level `if`, even with no explicit `sync`;\ngot:\n{cu}");
}

// ─── kernel-touching struct method — hard error, not a silent eprintln! ────────

#[test]
fn kernel_touching_struct_method_is_a_hard_build_error() {
    // A struct method that touches a kernel (constructs one / dispatches one) isn't
    // supported by the general-pipeline splice (see this module's doc comment and
    // `kernel_touching_struct_names`) -- this used to just `eprintln!` a warning and
    // fall through to codegen that's documented as the historical cause of real
    // `E0382`/`E0308` build failures in the *generated* Rust. `boring build` itself
    // must now fail with a clear diagnostic instead of silently writing out a
    // project doomed to fail downstream in `cargo build`.
    let bin = env!("CARGO_BIN_EXE_boring");
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("cuda_codegen").join("kernel_touching_struct_method");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let br_file = tmp.join("test.br");
    fs::write(&br_file, r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

struct Runner:
    def run():
        let data = [1.0, 2.0]
        mut k = Scale(data)
"#).unwrap();

    let result = Command::new(bin)
        .args(["build", "--target", "cuda"])
        .arg(&br_file)
        .output()
        .unwrap();

    assert!(
        !result.status.success(),
        "boring build must fail (exit non-zero) for a kernel-touching struct method \
         instead of silently succeeding with a stderr-only warning"
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("Runner"),
        "error output should name the offending struct `Runner`;\ngot:\n{stderr}"
    );
    // Must not have written out the (necessarily broken) generated project.
    assert!(
        !tmp.join("test_cuda").join("src").join("main.rs").exists(),
        "boring build should not write out a generated project when it reports \
         this as a hard error"
    );
}

// ─── const-generic kernel field (`kernel Foo<int W, int H>:`) — regression ──
//
// See `metal_codegen.rs`'s identical test for the full root-cause writeup
// (found while verifying `linguist/samples/gpu.br` for the 0.9.7 release).
// This backend's 'const fixed-size array fields are stored as `Vec<T>` (not
// `Buffer`, unlike Metal — see `host_field_type`'s doc), but the same
// `Type::ArrayNExpr` (const-generic array size) fell through the same kind of
// "is this an array field" checks, producing `weights: ()` here too.

#[test]
fn const_generic_array_field_becomes_vec_not_unit() {
    let (_cu, rs) = cuda_codegen("const_generic_field", r#"
kernel Blur<int W, int H>:
    let [float, W * H]'const weights
    let [float]'global        input
    mut [float]'global        output

    init([float] w, [float] inp, [float] out):
        weights = w
        input   = inp
        output  = out

    def ():
        let i = .thread.x
        output[i] = weights[0] * input[i]

let w = [0.5]
let pixels = [1.0, 2.0]
mut result = [0.0, 0.0]
mut blur = Blur<1, 1>(w, pixels, result)
kernel:
    blur(block = 2)
"#);
    assert!(
        rs.contains("weights: Vec<f64>,"),
        "expected the const-generic-sized 'const array field to become \
         Vec<f64> (matching plain `[T, N]'const`), not `()`;\ngot:\n{rs}"
    );
    assert!(
        !rs.contains("weights: (),") && !rs.contains("let weights: () = "),
        "the field/init-assignment must not fall back to the unit type;\ngot:\n{rs}"
    );
    assert!(
        rs.contains("let mut blur = Blur_1_1::new("),
        "expected the turbofish construction `Blur<1, 1>(...)` to emit a plain \
         `Blur_1_1::new(...)` call (monomorphised by `kernel_generic`, same as a \
         non-generic kernel), not this file's `/* expr */` catch-all;\ngot:\n{rs}"
    );
    assert!(
        rs.contains("blur.__boring_launch("),
        "expected `blur(block = 2)` to be recognized as a kernel launch \
         (`blur.__boring_launch(...)`), not a bogus ordinary function call;\ngot:\n{rs}"
    );
}

// ─── kernel/free-function tail expression → explicit `return` ────────────────
//
// Regression tests for a silent-correctness bug: a device function/method's
// implicit tail expression (the last statement, with no explicit `return`)
// used to be emitted as a bare, discarded statement instead of `return <expr>;`
// — compiles cleanly, runs, and produces silently wrong results (the caller
// always got the pre-call value back). CUDA C requires an explicit `return`
// for a non-void function, unlike Rust's own implicit-tail-return convention.

#[test]
fn device_kernel_helper_method_tail_expression_emits_return() {
    let (cu, _) = cuda_codegen("kernel_helper_tail_return", r#"
kernel AddOneF32:
    mut [float32]'unified data

    def float32 helper(float32 x):
        x + 1.0

    def ():
        let i = .thread.x
        data[i] = self.helper(data[i])
"#);
    assert!(
        cu.contains("return (x + 1.0);") || cu.contains("return x + 1.0;"),
        "expected the kernel helper method's tail expression to be emitted as \
         an explicit `return ...;`, not a discarded bare statement;\ngot:\n{cu}"
    );
    // A trimmed-line-equality check (not a plain substring check) — the bad
    // bare form `(x + 1.0);` is itself a substring of the good `return (x +
    // 1.0);` line, so a naive `!cu.contains(...)` would always incorrectly
    // pass once the fix's own `return ` prefix is present.
    let has_bad_bare_stmt = cu.lines().any(|l| {
        let t = l.trim();
        t == "(x + 1.0);" || t == "x + 1.0;"
    });
    assert!(
        !has_bad_bare_stmt,
        "the old discarded bare-statement form must not still be present \
         alongside the `return` (that would mean the tail statement was \
         duplicated, not fixed);\ngot:\n{cu}"
    );
}

#[test]
fn device_free_function_tail_expression_emits_return() {
    let (cu, _) = cuda_codegen("free_fn_tail_return", r#"
def float32 addOne(float32 x):
    x + 1.0

kernel AddOneF32:
    mut [float32]'unified data

    def ():
        let i = .thread.x
        data[i] = addOne(data[i])
"#);
    assert!(
        cu.contains("return (x + 1.0);") || cu.contains("return x + 1.0;"),
        "expected the free function's tail expression to be emitted as an \
         explicit `return ...;`, not a discarded bare statement;\ngot:\n{cu}"
    );
    let has_bad_bare_stmt = cu.lines().any(|l| {
        let t = l.trim();
        t == "(x + 1.0);" || t == "x + 1.0;"
    });
    assert!(
        !has_bad_bare_stmt,
        "the old discarded bare-statement form must not still be present \
         alongside the `return`;\ngot:\n{cu}"
    );
}

// ─── Reserved-word-safe identifiers — `half` colliding with CUDA C's own ─────
// builtin `half` type (`<cuda_fp16.h>`), mirroring `metal_codegen.rs`'s
// identical three tests for `msl_safe_ident` (see `c_gpu_safe_ident` in
// `src/transpiler/helpers.rs`, shared with `rocm::device`).

#[test]
fn device_field_named_half_is_mangled_not_left_colliding_with_cuda_builtin_type() {
    let (cu, _) = cuda_codegen("field_named_half", r#"
kernel HalfKernel:
    mut [float]'unified out
    let int'const       half

    def ():
        let cell = .thread.x
        if cell < half:
            out[cell] = 1.0
"#);
    // Declaration and every use must agree on the same mangled name — a bare,
    // unmangled `half` declaration is exactly the collision this test guards
    // against (CUDA C parses it as its own builtin `half` type, not a variable).
    assert!(cu.contains("const int64_t half_"),
        "expected the 'const scalar field to be declared as `half_`, not a bare \
         `half` colliding with CUDA C's own <cuda_fp16.h> `half` type;\ngot:\n{cu}");
    assert!(cu.contains("cell < half_"),
        "expected the read of the field inside the kernel body to use the \
         same mangled name `half_` as its declaration;\ngot:\n{cu}");
}

#[test]
fn device_local_let_named_half_is_mangled() {
    let (cu, _) = cuda_codegen("local_let_named_half", r#"
kernel LocalHalf:
    mut [float]'unified out

    def ():
        let half = 4
        let tid = .thread.x
        if tid < half:
            out[tid] = 1.0
"#);
    assert!(!cu.contains("int64_t half ="),
        "a local `let half = ...` must not be emitted as a bare `half` \
         identifier (collides with CUDA C's builtin `half` type);\ngot:\n{cu}");
    assert!(cu.contains("half_ ="),
        "expected the local to be mangled to `half_`;\ngot:\n{cu}");
    assert!(cu.contains("tid < half_"),
        "expected the later read of the local to use the same mangled name \
         as its declaration;\ngot:\n{cu}");
}

#[test]
fn device_for_loop_var_named_half_is_mangled() {
    let (cu, _) = cuda_codegen("for_loop_var_named_half", r#"
kernel LoopHalf:
    mut [float]'unified out

    def ():
        for half in 0..<4:
            out[half] = 1.0
"#);
    assert!(!cu.contains("int64_t half ="),
        "a for-loop variable named `half` must not be emitted verbatim \
         (collides with CUDA C's builtin `half` type);\ngot:\n{cu}");
    assert!(cu.contains("int64_t half_ ="),
        "expected the loop variable to be mangled to `half_`;\ngot:\n{cu}");
    assert!(cu.contains("out[half_]"),
        "expected the loop body's reference to the loop variable to use the \
         same mangled name as its declaration;\ngot:\n{cu}");
}

// ─── host — string indexing/slicing in a kernel-touching function ─────────────

// `s[i]` (single-char index) and `s[a..<b]` (range slice) on a `string` local
// previously compiled correctly under a plain (non-GPU) `boring build`, but
// would fail `cargo build` under `--target cuda` (`E0277: the type str
// cannot be indexed by usize` / a `.to_vec()` call on `str`, which doesn't
// exist) as soon as the ENCLOSING function is "kernel-touching" -- see
// `cuda::host.rs`'s own custom `expr()`/`ExprKind::Index` case, which (unlike
// `emit_expr.rs`'s `emit_expr_index`, used by the general-pipeline splice for
// every OTHER function) had no string-vs-array distinction at all and always
// emitted Vec-style `[i as usize]`/`[range].to_vec()`. No real CUDA toolchain
// available in this test environment (unlike `metal_codegen.rs`'s identical
// real-build regression test for this same bug), so this asserts on the
// generated Rust directly instead of compiling it.
#[test]
fn host_string_indexing_and_slicing_in_kernel_touching_fn_is_char_safe() {
    let (_cu, rs) = cuda_codegen("string_indexing_kernel_touching_fn", r#"
kernel NoopKernel:
    mut [float]'unified out
    init():
        out = [0.0]
    def ():
        out[0] = 1.0

def main() throws:
    let s = "hello world"
    let c = s[1]
    let sub = s[0..<5]
    print "{c}"
    print "{sub}"
    mut k = NoopKernel()
    kernel:
        k(block = 1)
    print "{k.out[0]}"
"#);
    assert!(
        rs.contains(".chars().nth(") && rs.contains(".expect(\"string index out of bounds\")"),
        "expected `s[1]` to emit char-safe `.chars().nth(...)` access, not \
         Vec-style `[i as usize]` indexing (which doesn't compile against a \
         Rust `str`/`String`);\ngot:\n{rs}"
    );
    assert!(
        rs.contains(".chars().skip(") && rs.contains(".collect::<String>()"),
        "expected `s[0..<5]` to emit a char-safe `.chars().skip(...).take(...)\
         .collect::<String>()` slice, not a Vec-style `[range].to_vec()` \
         (which doesn't exist on `str`);\ngot:\n{rs}"
    );
    assert!(
        !rs.contains("s[(1) as usize]") && !rs.contains(".to_vec()"),
        "found leftover Vec-style string indexing/slicing that doesn't \
         compile against `str`/`String`;\ngot:\n{rs}"
    );
}

#[test]
fn device_gpu_warp_builtins_map_correctly_camel_case() {
    let (cu, _) = cuda_codegen("gpu_warp_builtins_camel_case", r#"
kernel W:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        let lane = .warp.lane
        let size = .warp.size
        .warp.sync()
        let a = .warp.shuffleDown(buf[tid], 1)
        let b = .warp.shuffleUp(buf[tid], 1)
        let c = .warp.shuffleXor(buf[tid], 1)
        let d = .warp.shuffle(buf[tid], 0)
        buf[tid] = a + b + c + d + lane + size
"#);
    assert!(cu.contains("warpSize"), "expected warpSize;\ngot:\n{cu}");
    assert!(cu.contains("% warpSize"), "expected lane linearization mod warpSize;\ngot:\n{cu}");
    assert!(cu.contains("__syncwarp(0xffffffff)"), "expected __syncwarp;\ngot:\n{cu}");
    assert!(cu.contains("__shfl_down_sync(0xffffffff,"), "expected __shfl_down_sync;\ngot:\n{cu}");
    assert!(cu.contains("__shfl_up_sync(0xffffffff,"), "expected __shfl_up_sync;\ngot:\n{cu}");
    assert!(cu.contains("__shfl_xor_sync(0xffffffff,"), "expected __shfl_xor_sync;\ngot:\n{cu}");
    assert!(cu.contains("__shfl_sync(0xffffffff,"), "expected __shfl_sync;\ngot:\n{cu}");
}

// ─── host — struct and constructor ───────────────────────────────────────────

#[test]
fn screen_key_pressed_is_edge_triggered_and_mouse_is_exposed() {
    let src = r#"
let width  = 64
let height = 48
let screen = Screen(Dimension(width, height), title = "Test")

kernel Fill:
    mut [uint]'surface pixels
    let Dimension dim
    var float32 mx
    var uint mode

    init(Dimension d):
        pixels = [0 for ..<d.width * d.height]
        dim    = d
        mx     = 0.0
        mode   = 0

    def ():
        pixels[0] = 0xFF000000 | mode

var mut k = Fill(Dimension(width, height))

kernel:
    loop:
        k.mx = float32(screen.mouse.x)
        if screen.key_pressed("c") or screen.mouse.left:
            k.mode = 1
        if screen.key("a") and screen.mouse.right and screen.mouse.middle and screen.mouse.y > 3:
            k.mode = 2
        k(block = (16, 16))
        screen.present(k.pixels)
        if screen.key("\x1B"):
            break
"#;
    let (_, rs) = cuda_codegen("screen_input", src);
    // Edge-triggered: only a released -> pressed transition feeds the set, cleared after each frame body.
    assert!(rs.contains("if boring_keys.insert(__boring_ks.clone()) { boring_keys_pressed.insert(__boring_ks); }"), "{rs}");
    assert!(rs.contains("boring_keys_pressed.contains(&__boring_key_name(&*(\"c\")))"), "{rs}");
    assert!(rs.contains("boring_keys.contains(&__boring_key_name(&*(\"a\")))"), "{rs}");
    assert!(rs.contains("boring_keys_pressed.clear();"), "{rs}");
    // Mouse: CursorMoved (scaled to buffer pixels) + MouseInput buttons.
    assert!(rs.contains("WindowEvent::CursorMoved"), "{rs}");
    assert!(rs.contains("boring_buf_w"), "{rs}");
    assert!(rs.contains("winit::event::MouseButton::Middle => boring_mouse_middle = __boring_down"), "{rs}");
    assert!(rs.contains("boring_mouse_x as f32"), "{rs}");
    assert!(rs.contains("boring_mouse_left") && rs.contains("boring_mouse_right"), "{rs}");
    assert!(rs.contains("boring_mouse_y > 3"), "{rs}");
}

const TILE_KERNEL: &str = r#"
kernel Tile:
    let [float32, k = 32, m = 32]'global a
    let [float32, n = 32, k = 32]'global b
    mut [float32, n = 32, m = 32]'unified c
    init([float32]'global ai, [float32]'global bi):
        a = ai
        b = bi
        c = [0.0 as float32 for ..<1024]
    def ():
        .tensors.matmulTile(a, b, c, row = .block.y * 16, col = .block.x * 16, rows = 16, cols = 16)
"#;

#[test]
fn device_tensor_tiles_stay_exact_fp32_without_tf32_opt_in() {
    let (cu, _, build, _) = run_cuda_with_config("tile_default", TILE_KERNEL, None);
    assert!(!cu.contains("nvcuda::wmma"), "{cu}");
    assert!(!cu.contains("mma.h"), "{cu}");
    assert!(!build.contains("sm_80"), "{build}");
}

#[test]
fn tf32_opt_in_emits_wmma_tiles_with_exact_scalar_fallback() {
    let config = "[tensor.matmul]\nalgorithm = \"tf32\"\n";
    let (cu, host, build, _) = run_cuda_with_config("tile_tf32", TILE_KERNEL, Some(config));
    assert!(cu.contains("#include <mma.h>"), "{cu}");
    assert!(cu.contains("precision::tf32"), "{cu}");
    assert!(cu.contains("nvcuda::wmma::mma_sync"), "{cu}");
    assert!(cu.contains("__float_to_tf32"), "{cu}");
    assert!(cu.contains("} else {"), "runtime fallback to the fp32 scalar tile expected:\n{cu}");
    assert!(cu.contains("bp_tensor_sum"), "{cu}");
    assert!(build.contains("-arch=sm_80"), "{build}");
    let _ = host;
}

#[test]
fn tf32_opt_in_switches_cublas_to_tf32_math_and_scalar_keeps_fp32() {
    let src = r#"
let [float32, k = 64, m = 64]'kernel'global a = [1.0 as float32 for ..<4096]
let [float32, n = 64, k = 64]'kernel'global b = [1.0 as float32 for ..<4096]
mut [float32, n = 64, m = 64]'kernel'unified c = [0.0 as float32 for ..<4096]
kernel.tensors.matmul(a, b, c)
"#;
    let (_, tf32, _, _) = run_cuda_with_config("cublas_tf32", src, Some("[tensor.matmul]\nalgorithm = \"tf32\"\n"));
    assert!(tf32.contains("CUBLAS_TF32_TENSOR_OP_MATH"), "{tf32}");
    let (_, exact, _, _) = run_cuda_with_config("cublas_exact", src, None);
    assert!(exact.contains("CUBLAS_PEDANTIC_MATH"), "{exact}");
}

const QUANT_LINEAR: &str = r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, [float32]'kernel'global bias, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, bias, y, m = m, n = n, k = k, format = "q8_0")
    y
"#;

#[test]
fn quantized_prefill_stays_scalar_tiled_without_half_opt_in() {
    let (cu, host, build, _) = run_cuda_with_config("quant_default", QUANT_LINEAR, None);
    assert!(!cu.contains("nvcuda::wmma"), "{cu}");
    // `cuda_fp16.h` is unconditional now (ordinary generated kernels -- KV-cache
    // quantization, etc. -- use `__half` regardless of the opt-in WMMA path; a
    // real `nvcc` build hit "identifier \"__half\" is undefined" without it).
    // Only `mma.h`, which is meaningful solely for WMMA, stays opt-in.
    assert!(cu.contains("#include <cuda_fp16.h>"), "{cu}");
    assert!(!cu.contains("#include <mma.h>"), "{cu}");
    assert!(!build.contains("-arch="), "{build}");
    assert!(host.contains("(((n + 15) / 16"), "{host}");
}

#[test]
fn half_prefill_opt_in_uses_wmma_64x64_tiles_with_generic_dequant() {
    let config = "[tensor.linear.prefill]\nprecision = \"half\"\n";
    let (cu, host, build, _) = run_cuda_with_config("quant_half", QUANT_LINEAR, Some(config));
    assert!(cu.contains("#include <cuda_fp16.h>") && cu.contains("#include <mma.h>"), "{cu}");
    assert!(cu.contains("wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half"), "{cu}");
    assert!(cu.contains("nvcuda::wmma::mma_sync(bp_wmma_acc[bp_wmma_j]"), "{cu}");
    assert!(cu.contains("__align__(32) __half bp_wmma_ha"), "{cu}");
    // The weight tile still comes from the shared Q8_0 dequantizer.
    assert!(cu.contains("bTile[bc + bk * 64] = "), "{cu}");
    assert!(cu.contains("+ bias[bp_wmma_col]"), "{cu}");
    assert!(build.contains("\"-arch=sm_70\", \"-arch=sm_75\""), "{build}");
    assert!(host.contains("(((n + 63) / 64"), "{host}");
    // Decode (m == 1) keeps the exact fp32 warp kernel.
    assert!(cu.contains("__shfl_xor_sync"), "{cu}");
}

#[test]
fn half_prefill_respects_scalar_prefill_override() {
    let config = "[tensor.linear.prefill]\nprecision = \"half\"\nalgorithm = \"scalar\"\n";
    let (cu, _, _, _) = run_cuda_with_config("quant_half_scalar", QUANT_LINEAR, Some(config));
    assert!(!cu.contains("nvcuda::wmma"), "{cu}");
}

#[test]
fn math_builtin_in_gpu_host_fn_emits_method_call() {
    let (_, rs) = cuda_codegen("host_math_builtin", r#"
kernel Dbl:
    let [float32]'global a
    mut [float32]'unified out
    init([float32]'global ai, int n):
        a = ai
        out = [0.0 for ..<n]
    def ():
        out[.thread.x] = a[.thread.x] * 2.0

def main() throws:
    let [float32]'global x = [1.0, -2.0, 3.0]
    mut t = Dbl(x, 3)
    kernel:
        t(block = 3, grid = 1)
    let y = t.out
    with y, x:
        for r in 0..<3:
            let err = abs(y[r] - x[r])
            print "{err} {sqrt(err)} {floor(2.5)}"
"#);
    assert!(rs.contains(".abs()"), "{rs}");
    assert!(rs.contains(".sqrt()"), "{rs}");
    assert!(rs.contains("(2.5 as f64).floor()"), "{rs}");
    for bare in ["abs(", "sqrt(", "floor("] {
        assert!(!rs.contains(&format!(" {bare}")) && !rs.contains(&format!("({bare}")), "bare {bare} call in:\n{rs}");
    }
}

#[test]
fn half_prefill_covers_k_quant_formats_too() {
    let src = r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, y, m = m, n = n, k = k, format = "q4_k")
    y
"#;
    let config = "[tensor.linear.prefill]\nprecision = \"half\"\n";
    let (cu, _, _, _) = run_cuda_with_config("quant_half_q4k", src, Some(config));
    assert!(cu.contains("nvcuda::wmma::mma_sync"), "{cu}");
    assert!(cu.contains("bTile[bc + bk * 64] = "), "{cu}");
}

#[test]
fn default_tiled_prefill_covers_k_quant_formats() {
    for format in ["q4_k", "q6_k"] {
        let src = format!(r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, y, m = m, n = n, k = k, format = "{format}")
    y
"#);
        let (cu, host, _, _) = run_cuda_with_config(&format!("quant_tiled_{format}"), &src, None);
        assert!(!cu.contains("nvcuda::wmma"), "{format}: {cu}");
        // Both shared tiles are written and read in the prefill branch.
        assert!(cu.contains("aTile[tx + ty * 16] = "), "{format}: {cu}");
        assert!(cu.contains("bTile[tx + ty * 16] = "), "{format}: {cu}");
        assert!(cu.contains("aTile[inner + ty * 16]") && cu.contains("bTile[tx + inner * 16]"), "{format}: {cu}");
        assert!(host.contains("(((n + 15) / 16"), "{format}: {host}");
        // Decode (m == 1) keeps the fp32 warp kernel.
        assert!(cu.contains("__shfl_xor_sync"), "{format}: {cu}");
    }
}

#[test]
fn generated_host_silences_lints_that_are_noise_for_machine_written_code() {
    let (_, host) = cuda_codegen("lint_allow", TILE_KERNEL);
    let allow = host.lines().find(|line| line.starts_with("#![allow(")).expect("crate-level allow");
    for lint in ["dead_code", "unused_variables", "unused_mut", "non_snake_case"] {
        assert!(allow.contains(lint), "{allow}");
    }
    assert!(host.lines().take(3).any(|line| line.starts_with("#![allow(")), "inner attribute must precede all items:\n{}", &host[..200.min(host.len())]);
}

#[test]
fn opt_in_tensor_cores_check_the_gpu_architecture_at_startup() {
    let (_, tf32_host, _, _) = run_cuda_with_config("arch_check_tf32", TILE_KERNEL, Some("[tensor.matmul]\nalgorithm = \"tf32\"\n"));
    assert!(tf32_host.contains("fn __boring_check_arch"), "{tf32_host}");
    assert!(tf32_host.contains("if sm < 80 {"), "{tf32_host}");
    assert!(tf32_host.contains("algorithm = \\\"tf32\\\""), "{tf32_host}");
    assert_eq!(tf32_host.matches("__boring_check_arch(&ctx)?;").count(), 1, "{tf32_host}");

    let config = "[tensor.linear.prefill]\nprecision = \"half\"\n";
    let (_, half_host, _, _) = run_cuda_with_config("arch_check_half", QUANT_LINEAR, Some(config));
    assert!(half_host.contains("if sm < 70 {"), "{half_host}");
    assert!(half_host.contains("precision = \\\"half\\\""), "{half_host}");

    // Nothing is added to default builds.
    let (_, default_host, _, _) = run_cuda_with_config("arch_check_default", QUANT_LINEAR, None);
    assert!(!default_host.contains("__boring_check_arch"), "{default_host}");
}

#[test]
fn top_level_tensor_arrays_resolve_as_statics_inside_function() {
    let (_dev, host) = cuda_codegen("toplevel_tensor_in_fn", r#"
let [float32, k = 8, m = 8]'kernel'global a = [1.0 as float32 for ..<64]
let [float32, n = 8, k = 8]'kernel'global b = [1.0 as float32 for ..<64]
mut [float32, n = 8, m = 8]'kernel'unified c = [0.0 as float32 for ..<64]

def run() throws:
    kernel.tensors.matmul(a, b, c)

run()
with c:
    print "{c[0]}"
"#);
    assert!(host.contains("static A: std::sync::LazyLock<Vec<f32>>"), "{host}");
    assert!(host.contains("clone_htod::<f32, _>(&(*A))"), "{host}");
    assert!(host.contains("C.lock()"), "{host}");
}

// ─── Rust keywords used as Boring identifiers ───

const KEYWORD_IDENTS: &str = r#"
kernel Bump:
    mut [float32]'unified buf
    init([float32]'unified data):
        buf = data
    def ():
        buf[.thread.x] = buf[.thread.x] + 1.0

int twice(int ref, int final):
    ref * final

mut k = Bump([1.0 as float32, 2.0, 3.0, 4.0])
kernel:
    k(block = 4, grid = 1)
let where = kernel.lastChoice(k)
let gen = twice(3, 7)
for dyn in [1, 2]:
    print "dyn {dyn}"
var virtual = 3
virtual = virtual + 1
let f = (int box): box + 1
print "{where} {gen} {f(1)} {k.buf[3]}"
"#;

fn assert_keyword_idents_escaped(rs: &str) {
    for needle in [
        "let r#where = ", "let r#gen = ", "r#where, r#gen, f(1)", "fn twice(r#ref: isize, r#final: isize)",
        "r#ref.wrapping_mul(r#final)", "for r#dyn in ", "|r#box| ",
    ] {
        assert!(rs.contains(needle), "missing `{needle}` in generated host code:\n{rs}");
    }
    for bad in ["let where ", "let gen ", "for dyn in ", "|box|", "let mut virtual "] {
        assert!(!rs.contains(bad), "unescaped `{bad}` in generated host code:\n{rs}");
    }
}

#[test]
fn rust_keyword_identifiers_are_escaped_in_cuda_host_code() {
    let (_dev, rs) = cuda_codegen("keyword_idents", KEYWORD_IDENTS);
    assert_keyword_idents_escaped(&rs);
}

const TOP_LEVEL_VAR_SHARED_WITH_FN: &str = r#"
kernel Bump:
    mut [float32]'unified buf
    init([float32]'unified data):
        buf = data
    def ():
        buf[.thread.x] = buf[.thread.x] + 1.0

var counter = 3

int readCounter():
    counter

mut k = Bump([1.0 as float32, 2.0, 3.0, 4.0])
kernel:
    k(block = 4, grid = 1)
counter = counter + 1
print "main {counter} helper {readCounter()}"
"#;

/// `main` and a helper function must share one `static`, not `main` a local copy.
#[test]
fn top_level_var_read_by_function_goes_through_the_static_in_cuda_main() {
    let (_dev, rs) = cuda_codegen("toplevel_var_shared", TOP_LEVEL_VAR_SHARED_WITH_FN);
    assert!(rs.contains("static COUNTER: std::sync::LazyLock"), "missing static:\n{rs}");
    assert!(!rs.contains("let mut counter"), "main shadows the static with a local:\n{rs}");
    assert!(rs.contains("*COUNTER.lock()"), "main does not write through the static:\n{rs}");
}

const KEYWORD_FIELDS: &str = r#"
kernel Bump:
    mut [float32]'unified buf
    init([float32]'unified data):
        buf = data
    def ():
        buf[.thread.x] = buf[.thread.x] + 1.0

struct Box2:
    var int final = 1
    var int move = 2

    def bump():
        final += 1
        move = move + final

    req int total():
        final + move

struct Wrap:
    var Box2 inner = Box2()
    var int priv = 0

mut k = Bump([1.0 as float32, 2.0, 3.0, 4.0])
kernel:
    k(block = 4, grid = 1)
mut b = Box2()
b.final = 5
b.final += 1
b.bump()
print "b {b.final} {b.move} {b.total()}"
mut w = Wrap()
w.inner.final = 9
w.priv = w.inner.final + 1
print "w {w.inner.final} {w.priv}"
let c = Box2(final = 7, move = 8)
print "c {c.final} {c.move}"
"#;

fn assert_keyword_fields_escaped(rs: &str) {
    for needle in ["r#final: ", "r#move: ", "self.r#final", "b.r#final = ", "w.inner.r#final = ", "Box2 { r#final: 7, r#move: 8 }", "w.r#priv = "] {
        assert!(rs.contains(needle), "missing `{needle}` in generated host code:\n{rs}");
    }
}

#[test]
fn rust_keyword_struct_fields_are_escaped_in_cuda_host_code() {
    let (_dev, rs) = cuda_codegen("keyword_fields", KEYWORD_FIELDS);
    assert_keyword_fields_escaped(&rs);
}

// ── binary fixed-point types in kernels (docs/fixed-point-types.md, GPU backends) ──

fn cuda_codegen_err(test_name: &str, src: &str) -> String {
    let bin = env!("CARGO_BIN_EXE_boring");
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cuda_codegen").join(test_name);
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let br_file = tmp.join("test.br");
    fs::write(&br_file, src).unwrap();
    let result = Command::new(bin).args(["build", "--target", "cuda"]).arg(&br_file).output().unwrap();
    assert!(!result.status.success(), "[{test_name}] build must fail");
    String::from_utf8_lossy(&result.stderr).into_owned()
}

#[test]
fn fixed16_16_kernel_lowers_to_raw_int32_arithmetic() {
    let (dev, rs) = cuda_codegen("fixed_16_16", r#"
kernel Fx:
    let [fixed16_16]'global a
    let [fixed16_16]'global b
    mut [fixed16_16]'unified out
    init([fixed16_16]'global ai, [fixed16_16]'global bi):
        a = ai
        b = bi
        out = [0.0 as fixed16_16 for ..<4]
    def ():
        let i = .thread.x
        let x = a[i] * b[i]
        let y = x / b[i] + 0.25
        var fixed16_16 acc = 1.5
        acc = acc - a[i]
        acc += 2
        out[i] = -(y + acc) % 3
pub req [fixed16_16]'kernel'unified build([fixed16_16]'global x, [fixed16_16]'global y) throws:
    mut k = Fx(x, y)
    k.out
"#);
    // fields lower to the raw integer; buffers use the raw type on the host too
    assert!(dev.contains("const int32_t* a, const int32_t* b, int32_t* out"), "{dev}");
    assert!(rs.contains("CudaSlice<i32>"), "{rs}");
    assert!(!rs.contains("fixed16_16"), "{rs}");
    // `*` widens to long long and divides (truncation toward zero), never `>>`
    assert!(dev.contains("((int32_t)((long long)a[i] * (long long)b[i] / (1LL << 16)))"), "{dev}");
    // `/` shifts the dividend first; the untyped literal folds to raw 0.25 * 65536
    assert!(dev.contains("(((long long)x << 16) / (long long)b[i])"), "{dev}");
    assert!(dev.contains("((int32_t)16384)"), "{dev}");
    // typed `var` with a literal initializer, `-=`-style assign, compound `+= 2` -> raw 2.0
    assert!(dev.contains("int32_t acc = ((int32_t)98304);"), "{dev}");
    assert!(dev.contains("acc = ((int32_t)(acc - a[i]));"), "{dev}");
    assert!(dev.contains("((int32_t)(acc + ((int32_t)131072)))"), "{dev}");
    // `%` and negation are plain integer ops, `3` folds to raw 3.0
    assert!(dev.contains("% ((int32_t)196608)"), "{dev}");
    assert!(dev.contains("(-((int32_t)(y + acc)))"), "{dev}");
    assert!(!dev.contains(">> 16"), "{dev}");
}

#[test]
fn fixed8_8_and_unsigned_formats_use_matching_raw_types() {
    let (dev, _) = cuda_codegen("fixed_8_8", r#"
kernel Fx:
    let [fixed8_8]'global a
    let [ufixed8_24]'global u
    mut [fixed8_8]'unified out
    init([fixed8_8]'global ai, [ufixed8_24]'global ui):
        a = ai
        u = ui
        out = [0.0 as fixed8_8 for ..<2]
    def ():
        let i = .thread.x
        let big = a[i] * a[i] > 1.5
        out[i] = a[i] / 2
        let t = u[i] * u[i]
"#);
    assert!(dev.contains("const int16_t* a, const uint32_t* u, int16_t* out"), "{dev}");
    assert!(dev.contains("((int16_t)((long long)a[i] * (long long)a[i] / (1LL << 8)))"), "{dev}");
    assert!(dev.contains("> ((int16_t)384)"), "{dev}");
    assert!(dev.contains("(((long long)a[i] << 8) / (long long)((int16_t)512))"), "{dev}");
    // unsigned: unsigned wide intermediate
    assert!(dev.contains("((uint32_t)((unsigned long long)u[i] * (unsigned long long)u[i] / (1ULL << 24)))"), "{dev}");
}

#[test]
fn fixed32_32_uses_128_bit_intermediate() {
    let (dev, _) = cuda_codegen("fixed_32_32", r#"
kernel Fx:
    let [fixed32_32]'global a
    mut [fixed32_32]'unified out
    init([fixed32_32]'global ai):
        a = ai
        out = [0.0 as fixed32_32 for ..<2]
    def ():
        let i = .thread.x
        out[i] = a[i] * a[i] + a[i] / 3
"#);
    assert!(dev.contains("const int64_t* a, int64_t* out"), "{dev}");
    assert!(dev.contains("((int64_t)((__int128)a[i] * (__int128)a[i] / ((__int128)1 << 32)))"), "{dev}");
    assert!(dev.contains("(((__int128)a[i] << 32) / (__int128)((int64_t)12884901888LL))"), "{dev}");
}

#[test]
fn fixed_point_casts_members_and_raw() {
    let (dev, _) = cuda_codegen("fixed_casts", r#"
kernel Fx:
    let [fixed16_16]'global a
    mut [fixed16_16]'unified out
    mut [int32]'unified ints
    init([fixed16_16]'global ai):
        a = ai
        out = [0.0 as fixed16_16 for ..<2]
        ints = [0 for ..<2]
    def ():
        let i = .thread.x
        let n = a[i] as int32
        let f = a[i] as float32
        let back = n as fixed16_16
        let wide = a[i] as fixed8_24
        out[i] = a[i].abs().max(back).floor()
        ints[i] = a[i].raw + fixed16_16.fromRaw(5).raw
"#);
    assert!(dev.contains("((int32_t)((long long)a[i] / (1LL << 16)))"), "{dev}");
    assert!(dev.contains("((float)((double)a[i] / 65536.0))"), "{dev}");
    assert!(dev.contains("((int32_t)((long long)n << 16))"), "{dev}");
    // fixed16_16 -> fixed8_24 shifts the fraction by 8 bits
    assert!(dev.contains("((int32_t)((long long)a[i] << 8))"), "{dev}");
    assert!(dev.contains(">> 16) << 16"), "{dev}");
    assert!(dev.contains("(a[i] + ((int32_t)(5)))"), "{dev}");
}

#[test]
fn fixed_128_bit_format_is_a_compile_error_on_gpu() {
    let err = cuda_codegen_err("fixed_128", r#"
kernel Fx:
    mut [fixed64_64]'unified out
    init():
        out = [0.0 as fixed64_64 for ..<2]
    def ():
        out[.thread.x] = out[.thread.x]
"#);
    assert!(err.contains("fixed64_64") && err.contains("not supported"), "{err}");
}

#[test]
fn fixed_math_member_is_a_compile_error_on_gpu() {
    let err = cuda_codegen_err("fixed_sqrt", r#"
kernel Fx:
    let [fixed16_16]'global a
    mut [fixed16_16]'unified out
    init([fixed16_16]'global ai):
        a = ai
        out = [0.0 as fixed16_16 for ..<2]
    def ():
        out[.thread.x] = a[.thread.x].sqrt()
"#);
    assert!(err.contains("sqrt") && err.contains("not supported"), "{err}");
}

#[test]
fn fixed_point_value_prints_as_decimal_in_kernel() {
    let (dev, _) = cuda_codegen("fixed_print", r#"
kernel Fx:
    let [fixed16_16]'global a
    mut [fixed16_16]'unified out
    init([fixed16_16]'global ai):
        a = ai
        out = [0.0 as fixed16_16 for ..<2]
    def ():
        let i = .thread.x
        print "v = {a[i] * a[i]}"
"#);
    assert!(dev.contains("printf(\"v = %f\\n\", ((double)((int32_t)((long long)a[i] * (long long)a[i] / (1LL << 16))) / 65536.0));"), "{dev}");
}

// ─── Generic kernel monomorphisation ─────────────────────────────────────────

const GENERIC_KERNEL_SRC: &str = r#"
float32 pick(int fmt, float32 v):
    if fmt == 0:
        v * 2.0
    else:
        v + 100.0

kernel Scale<int FMT, int N>:
    let [float32]'global x
    mut [float32]'unified y
    let int n
    mut [float32, N]'actor tile
    init([float32]'global xi, int nn):
        x = xi
        n = nn
        y = [0.0 as float32 for ..<nn]
    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            tile[.thread.x] = x[i]
            if FMT == 0:
                y[i] = pick(FMT, tile[.thread.x])
            else:
                y[i] = pick(FMT, tile[.thread.x])

kernel Unused<int Q>:
    mut [float32]'unified y
    init(int nn):
        y = [0.0 as float32 for ..<nn]
    def ():
        y[.thread.x] = Q as float32

pub req [float32] run_e0([float32]'global x, int n) throws:
    mut k = Scale<0, 64>(x, n)
    kernel:
        k(block = 64, grid = (n + 63) / 64)
    k.y

pub req [float32] run_e1([float32]'global x, int n) throws:
    mut k = Scale<1, 64>(x, n)
    kernel:
        k(block = 64, grid = (n + 63) / 64)
    k.y

def main() throws:
    let n = 4
    let x = [1.0 as float32, 2.0, 3.0, 4.0]
    let a = run_e0(x, n)
    let b = run_e1(x, n)
    print "{a[0]} {a[3]} {b[0]} {b[3]}"
"#;

#[test]
fn generic_kernel_emits_one_specialisation_per_argument_list() {
    let (cu, rs) = cuda_codegen("generic_kernel_codegen", GENERIC_KERNEL_SRC);
    assert!(cu.contains("Scale_0_64") && cu.contains("Scale_1_64"), "{cu}");
    assert!(rs.contains("Scale_0_64") && rs.contains("Scale_1_64"), "{rs}");
    assert!(!cu.contains("FMT") && !rs.contains("FMT"), "const parameter must be substituted:\n{cu}");
    assert!(!cu.contains("Unused") && !rs.contains("Unused"), "an uninstantiated generic emits nothing");
}

// `warn "..."` (and the other log levels) inside a GPU host function: `eprintln!("[WARN] ...")`,
// not a bare `warn(...)` call (E0423) — found by whisper-boring's `audio_gpu.br` on Metal.
#[test]
fn warn_in_gpu_host_fn_prints_on_stderr() {
    let (_, rs) = cuda_codegen("warn_in_gpu_host_fn", r#"
kernel Doubler:
    let [float32]'global src
    mut [float32]'unified dst
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        dst = [0.0 for ..<nn]
    def ():
        let i = .thread.x
        if i < n:
            dst[i] = src[i] * 2.0

kernel Summer:
    let [float32]'global src
    mut [float32]'unified out
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        out = [0.0 for ..<1]
    def ():
        if .thread.x == 0:
            var float32 acc = 0.0
            for j in 0..<n:
                acc += src[j]
            out[0] = acc

pub req [float32]'kernel'unified double_gpu([float32]'kernel'global x, int n) throws:
    mut k = Doubler(x, n)
    kernel:
        k(block = 64, grid = 1)
    k.dst

pub req float32 sum_gpu([float32]'kernel'global x, int n) throws:
    mut k = Summer(x, n)
    kernel:
        k(block = 1, grid = 1)
    let [float32] o = k.out
    o[0]

def float32 warned([float32] x, int n) throws:
    if n > 2:
        let float32 secs = 1.5
        warn "audio is {secs:.1f}s, truncating"
    let [float32]'kernel'unified d = double_gpu(x, n)
    sum_gpu(d, n)

def main() throws:
    let [float32] x = [1.0, 2.0, 3.0, 4.0]
    let float32 a = warned(x, 4)
    print a
"#);
    assert!(rs.contains(r#"eprintln!("[WARN] audio is {:.1}s, truncating", secs);"#), "{rs}");
    assert!(!rs.contains("warn(format!"), "{rs}");
}

// A kernel-touching `main` calling into code the general pass emitted: a `throws` struct method
// is `?`-propagated, a method's borrowed array argument is lent, and a free-function parameter
// the general pass emitted as plain `&Vec<f32>` is not wrapped in `BoringKernelArg::Host(..)`
// (see `metal_codegen`'s `host_calls_into_general_pass_*`).
#[test]
fn host_calls_into_general_pass_methods_and_plain_params() {
    let (_, rs) = cuda_codegen("host_calls_into_general_pass", r#"
kernel Doubler:
    let [float32]'global src
    mut [float32]'unified dst
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        dst = [0.0 for ..<nn]
    def ():
        let i = .thread.x
        if i < n:
            dst[i] = src[i] * 2.0

kernel Summer:
    let [float32]'global src
    mut [float32]'unified out
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        out = [0.0 for ..<1]
    def ():
        if .thread.x == 0:
            var float32 acc = 0.0
            for j in 0..<n:
                acc += src[j]
            out[0] = acc

pub req [float32]'kernel'unified double_gpu([float32]'kernel'global x, int n) throws:
    mut k = Doubler(x, n)
    kernel:
        k(block = 64, grid = 1)
    k.dst

pub req float32 sum_gpu([float32]'kernel'global x, int n) throws:
    mut k = Summer(x, n)
    kernel:
        k(block = 1, grid = 1)
    let [float32] o = k.out
    o[0]

struct Model:
    let int n = 4
    def float32 step() throws:
        let [float32] x = [1.0 for ..<self.n]
        let [float32]'kernel'unified d = double_gpu(x, self.n)
        sum_gpu(d, self.n)

    def float32 step_on([float32] x) throws:
        let [float32]'kernel'unified d = double_gpu(x, self.n)
        sum_gpu(d, self.n)

def float32 run_model([float32] x) throws:
    mut m = Model()
    m.step_on(x)

def main() throws:
    let [float32] x = [1.0, 2.0, 3.0, 4.0]
    let [float32]'kernel'unified d = double_gpu(x, 4)
    print sum_gpu(d, 4)
    mut m = Model()
    let float32 b = m.step()
    print b
    print m.step()
    print run_model(x)
    print m.step_on(x)
"#);
    assert!(rs.contains("let b: f32 = m.step()?;"), "{rs}");
    assert!(rs.contains("m.step_on(&x)?"), "{rs}");
    assert!(rs.contains("run_model(&(x))?"), "{rs}");
    assert!(!rs.contains("run_model(BoringKernelArg::Host("), "{rs}");
}

#[test]
fn struct_with_kernel_touching_method_compiles() {
    let (_, rs) = cuda_codegen("struct_kernel_method", r#"
kernel Bump:
    mut [float32]'unified buf
    init([float32]'unified data):
        buf = data
    def ():
        buf[.thread.x] = buf[.thread.x] + 1.0

struct Runner:
    float32 scale
    req run([float32]'kernel'unified data):
        mut k = Bump(data)
        kernel:
            k(block = 2, grid = 1)
"#);
    assert!(rs.contains("impl Runner {") && rs.contains("fn run("), "expected impl Runner with run method;\ngot:\n{rs}");
}
