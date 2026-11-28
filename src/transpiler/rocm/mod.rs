// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Boring → ROCm/HIP transpiler.
//
// Entry point: `transpile_rocm(program)` returns a `RocmOutput` containing:
//   - `host_rs`   — Rust source for the host binary (hand-rolled HIP FFI, see `host.rs`)
//   - `device_hip` — HIP C++ source for the device kernels
//   - `kernel_names` — list of kernel struct names (used to populate the Cargo project)
//
// Usage:
//   boring build --target rocm main.br
//   → creates main_rocm/
//         src/main.rs          (host_rs)
//         kernels/main.hip     (device_hip)
//         build.rs
//         Cargo.toml
//
// ── Architecture: general-pipeline splice + kernel-touching carve-out ─────────
//
// Mirrors `cuda::mod`'s identical architecture exactly — see that module's doc
// comment for the full rationale (kernel-touching functions/top-level code stay
// on this backend's own custom emitter, since the general pipeline's kernel-aware
// codegen is wgpu-shaped; everything else is transpiled by the general pipeline
// for full language-feature correctness).
//
// ── Why not just reuse cuda's host.rs verbatim? ────────────────────────────────
//
// HIP's device-side C++ (kernel qualifiers, `threadIdx`/`blockIdx`, atomics,
// `__shared__`, `printf`) is source-compatible with CUDA C by design (that's
// HIP's whole purpose), so `device.rs` really is close to a straight clone of
// `cuda::device` — see that module's doc comment.
//
// The HOST side is a different story: there is no mature, widely-used safe
// Rust crate for ROCm/HIP analogous to `cudarc` (the crate `cuda::host` is
// built on). Rather than depend on an unverified/unmaintained third-party
// binding, this backend hand-rolls a small `extern "C"` FFI layer directly in
// the generated `host_rs` (linking `libamdhip64`, ROCm's stable, documented C
// API — `hipModuleLoadData`/`hipModuleLaunchKernel`/`hipMemcpy*`/etc., all
// long-stable HIP runtime entry points) plus a safe wrapper around it
// (`HipContext`/`HipStream`/`HipModule`/`DeviceBuffer<T>`/`LaunchBuilder`) that
// deliberately mirrors cudarc's own method names/shapes (`alloc_zeros`,
// `clone_htod`, `clone_dtoh`, `load_function`, `launch_builder`/`.arg`/
// `.launch`, `new_stream_with_priority`, ...). That's what makes it possible to
// carry over `cuda::host`'s ~1300 lines of Boring-AST→Rust statement/expression
// codegen (`emit_fn`/`emit_stmt`/`expr`/pattern-matching/dict handling/GPU-
// residency tracking — all entirely target-agnostic logic) with only
// mechanical type-name substitutions (`CudaContext`→`HipContext`,
// `CudaSlice<T>`→`DeviceBuffer<T>`, etc.), instead of re-deriving that whole
// pipeline from scratch for a fourth GPU target.
//
// `hipDeviceAttribute_t`'s numeric enum values are NOT guaranteed ABI-stable
// across ROCm releases (unlike CUDA's driver enum, which cudarc depends on
// directly), so `warpSize()`/`maxThreads()`/`maxSharedMem()` can't safely
// hardcode an attribute ID the way `name()`/`totalMem()`/`computeCapability()`
// use dedicated stable API calls (`hipDeviceGetName`/`hipDeviceTotalMem`/
// `hipMemGetInfo`/`hipDeviceComputeCapability`). Instead, `emit_build_rs`
// below compiles and runs a tiny C probe against whatever ROCm headers are
// actually installed on the build machine, and bakes the *real* enum values
// it reads back into a generated `OUT_DIR/boring_hip_attrs.rs` -- see that
// function's doc comment. This sidesteps the ABI question entirely instead of
// guessing a value from a specific ROCm version's header.
//
// Known gap (shared with `cuda`/`metal`): a kernel-touching STRUCT METHOD (as
// opposed to a free function) isn't supported by the general-pipeline splice —
// see `cuda::mod`'s identical doc note.
//
// Not independently verified against a real ROCm toolchain/AMD GPU (none
// available in this dev environment) — mirrors the same caveat `metal::mod`
// documents for lacking a macOS toolchain.

use crate::ast::{Program, Item, ExprKind};

mod device;
mod host;

// ─── Public output type ───────────────────────────────────────────────────────

pub struct RocmOutput {
    /// Rust host source (src/main.rs).
    pub host_rs: String,
    /// HIP C++ device source (kernels/main.hip).
    pub device_hip: String,
    /// Names of all `kernel` struct declarations found in the program.
    pub kernel_names: Vec<String>,
    /// Generated build.rs content.
    pub build_rs: String,
    /// Generated Cargo.toml content.
    pub cargo_toml: String,
    /// Errors accumulated while transpiling non-kernel-touching code through
    /// the general pass — see `cuda::CudaOutput::errors`'s identical field.
    /// Multi-target host only: the kernels `__boring_unified_<name>` adapters were emitted for,
    /// with their argument lists (see `transpiler::unified`). Empty otherwise.
    pub routes: Vec<(String, Vec<crate::transpiler::unified::RouteField>)>,
    pub errors: Vec<crate::transpiler::TranspileError>,
    /// Non-fatal diagnostics from the general pass (e.g. an assignment that forces a GPU readback).
    pub warnings: Vec<crate::transpiler::TranspileError>,
}

// ─── Public entry point ───────────────────────────────────────────────────────

pub fn transpile_rocm(program: &Program, stem: &str, version: &str) -> RocmOutput {
    transpile_rocm_with_tensor_config(program, stem, version, &crate::transpiler::tensor_host::TensorLinearConfig::default())
}

pub(crate) fn transpile_rocm_with_tensor_config(program: &Program, stem: &str, version: &str, tensor_config: &crate::transpiler::tensor_host::TensorLinearConfig) -> RocmOutput {
    transpile_rocm_impl(program, stem, version, tensor_config, false)
}

/// The ROCM part of a multi-target crate: the usual host plus one adapter per routable kernel
/// (see `src/multi_unified.rs`). The program itself runs on the CPU host there.
pub(crate) fn transpile_rocm_unified(program: &Program, stem: &str, version: &str, tensor_config: &crate::transpiler::tensor_host::TensorLinearConfig) -> RocmOutput {
    transpile_rocm_impl(program, stem, version, tensor_config, true)
}

fn transpile_rocm_impl(program: &Program, stem: &str, version: &str, tensor_config: &crate::transpiler::tensor_host::TensorLinearConfig, unified: bool) -> RocmOutput {
    let mut tensor_config = tensor_config.clone();
    tensor_config.target_warp_width = 64;
    tensor_config.portable_tiled_dynamic_quantized_linear = true;
    tensor_config.portable_tiled_dynamic_float_linear = true;
    // Opt-in only (`[tensor.matmul] algorithm = "rocblas"`): rocBLAS needs a Tensile
    // library for the GPU architecture and aborts the process when it is missing
    // (e.g. gfx1032 without HSA_OVERRIDE_GFX_VERSION), which cannot be caught.
    let rocblas = tensor_config.matrix_algorithm.as_deref() == Some("rocblas");
    if rocblas {
        tensor_config.native_fixed_matrices = true;
        tensor_config.native_dynamic_float_linear = true;
        tensor_config.single_launch_float_linear = true;
    }
    let tensor_host = crate::transpiler::tensor_host::lower_with_config(program, &tensor_config);
    // Type-generic structs / helper functions used in device code become concrete copies first.
    let (device_generic, device_generic_errors) = crate::transpiler::device_generic::monomorphise_device_generics(&tensor_host.program);
    let optional_lowered = crate::desugar_gpu_optional::desugar(&crate::desugar_gpu_struct::desugar(&device_generic));
    let program = &optional_lowered;
    let (generic_lowered, generic_errors) = crate::transpiler::kernel_generic::monomorphise_generic_kernels(program);
    let program = &generic_lowered;
    // `screen.setAccessibility` / `screen.accessibilityRequests` are wgpu-only: a no-op here.
    let accessibility_stripped = crate::transpiler::screen_input::strip_accessibility(program);
    let program = &accessibility_stripped;
    // Collect all kernel names.
    let kernel_names: Vec<String> = program.items.iter().filter_map(|item| {
        if let Item::Kernel(decl) = item { Some(decl.name.clone()) } else { None }
    }).collect();
    let kernel_names_set: std::collections::HashSet<String> = kernel_names.iter().cloned().collect();

    // See metal::mod's identical `has_screen` pre-pass -- a top-level
    // `let screen = Screen(...)` marks this as a display program, which
    // gets the same top-level-handled-by-host treatment as bare top-level
    // kernel dispatch (see `top_level_kernel_touching` below).
    let has_screen = program.items.iter().any(|item| {
        if let Item::Let(s) = item {
            if let Some(val) = &s.value {
                if let ExprKind::Call(callee, _) = &val.kind {
                    if let ExprKind::Var(name) = &callee.kind {
                        return name == "Screen";
                    }
                }
            }
        }
        false
    });

    let (device_hip, device_errors) = device::emit_device_hip_with_errors(program);

    // See this module's doc comment for the full splice architecture.
    let kernel_touching = crate::transpiler::kernel_touching_fn_names(program, &kernel_names_set);
    let struct_methods = crate::transpiler::kernel_touching_struct_methods(program, &kernel_names_set);

    // Bare top-level kernel construction/dispatch — see `cuda::mod`'s identical
    // doc comment for why this can't go through the general-pipeline splice.
    // A `Screen` program gets the same treatment (mirrors metal/wgpu's own
    // `has_screen` carve-out) -- it keeps its ENTIRE top-level on this
    // backend's own existing driver too.
    let top_level_kernel_touching = has_screen || crate::transpiler::top_level_touches_kernel(program, &kernel_names_set, &kernel_touching);

    // A `Screen` program's struct values / `var` scalars the render loop reads (`let Root host =
    // Root(5)`, `mut Pace pace = Pace()`, `var dirty = false`) are built by the general pass in
    // `__boring_screen_setup` (like wgpu); the host binds them as locals before the window opens.
    // Everything else at the top level (kernels, arrays, statements) stays with the host driver,
    // so the general pass only sees the lets it must build.
    let setup_names: Vec<String> = if has_screen {
        crate::transpiler::helpers::screen_setup_returns(program, &kernel_names_set).into_iter().filter(|n| {
            program.items.iter().any(|i| matches!(i, Item::Let(s) if &s.name == n && match s.value.as_ref().map(|v| &v.kind) {
                Some(ExprKind::Call(c, _)) => matches!(&c.kind, ExprKind::Var(f) if f != "Screen" && !kernel_names_set.contains(f)
                    && program.items.iter().any(|i| matches!(i, Item::Struct(st) if &st.name == f))),
                Some(ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_)) => s.binding.is_mutable(),
                _ => false,
            }))
        }).collect()
    } else { Vec::new() };
    let renamed_program = crate::transpiler::rename_top_level_main(program, "boring_main");
    let mut general_program = renamed_program.clone();
    if !setup_names.is_empty() {
        general_program.items.retain(|i| match i {
            Item::Let(s) => setup_names.contains(&s.name) || crate::transpiler::helpers::classify_screen_let(s, &kernel_names_set) == crate::transpiler::helpers::ScreenLet::Scalar,
            Item::Stmt(_) => false,
            _ => true,
        });
    }
    let general_config = crate::transpiler::TranspileConfig {
        gpu_kernels: Vec::new(),
        is_gpu_target: true,
        gpu_top_level_handled_by_host: top_level_kernel_touching,
        screen_setup: if setup_names.is_empty() { None } else { Some(setup_names.clone()) },
        ..crate::transpiler::kernel_target_base_config()
    };
    let threading = general_config.threading;
    let general_out = crate::transpiler::transpile_with_config(&general_program, general_config);
    let (has_boring_main, boring_main_throws) = crate::transpiler::detect_boring_main(&renamed_program, &general_out);

    let strip_names: std::collections::HashSet<String> = kernel_touching.iter().map(|n| {
        if n == "main" { "boring_main".to_string() } else { n.clone() }
    }).collect();
    let general_code = crate::transpiler::strip_top_level_fns(&general_out.code, &strip_names);
    let general_code = crate::transpiler::strip_struct_methods(&general_code, &struct_methods);
    // This backend's own prelude (`host::emit_prelude`) needs `Arc` for
    // `Arc<HipContext>`/`Arc<HipStream>` -- same duplicate-import fix as
    // `cuda::mod` (see its identical comment); the general pass's own
    // `use std::sync::Arc;` would otherwise collide (E0252).
    let general_code = general_code.replace("use std::sync::Arc;\n", "");

    crate::transpiler::helpers::clear_reported_errors();
    let host_rs = host::emit_host_rs(
        program, &kernel_names, &kernel_touching, &struct_methods, &general_code,
        has_boring_main, boring_main_throws, top_level_kernel_touching, rocblas, &general_out.screen_setup_fields,
        general_out.needs_async_runtime, threading,
    );
    let build_rs = emit_build_rs(rocblas);
    let mut cargo_toml = emit_cargo_toml(stem, version, has_screen, general_out.needs_async_runtime);
    let mut host_rs = host_rs;
    let mut routes = Vec::new();
    if unified {
        let kernels: Vec<crate::ast::KernelDecl> = program.items.iter().filter_map(|item| if let Item::Kernel(k) = item { Some(k.clone()) } else { None }).collect();
        let (adapters, covered) = crate::transpiler::unified::stream_adapters(
            crate::transpiler::unified::StreamFlavor::Rocm, &kernels, &kernel_names, host::elem_rust_type, host::rust_type,
        );
        host_rs.push_str(&adapters);
        routes = covered;
    }
    crate::transpiler::screen_input::add_clipboard(&mut host_rs, &mut cargo_toml);

    let warnings = general_out.warnings;
    let mut errors = general_out.errors;
    errors.extend(device_errors);
    errors.extend(device_generic_errors);
    errors.extend(generic_errors);
    errors.extend(tensor_host.errors);
    errors.extend(crate::transpiler::helpers::take_reported_errors());
    // Backstop against silently dropped code (see `helpers::PLACEHOLDER_MARKERS`).
    let failed = !errors.is_empty();
    errors.extend(crate::transpiler::helpers::placeholder_errors(&host_rs, "ROCm host", failed));
    let failed = !errors.is_empty();
    errors.extend(crate::transpiler::helpers::placeholder_errors(&device_hip, "ROCm device", failed));
    RocmOutput { host_rs, device_hip, kernel_names, build_rs, cargo_toml, routes, errors, warnings }
}

// ─── build.rs generation ─────────────────────────────────────────────────────

// In addition to compiling kernels/main.hip, the generated build.rs compiles
// and runs a tiny C probe (`__boring_hip_attr_probe.c`) against whatever
// ROCm headers are installed on THIS build machine, and prints the real,
// locally-correct numeric values of the three `hipDeviceAttribute_t` members
// backing `Device().warpSize()`/`.maxThreads()`/`.maxSharedMem()`. Those values
// get written to `OUT_DIR/boring_hip_attrs.rs`, which `host.rs`'s prelude
// `include!()`s -- see rocm::mod's doc comment for why this, rather than a
// hardcoded constant, is the only safe way to resolve those three properties
// without depending on a specific ROCm version's enum layout. If the probe
// can't be compiled/run (e.g. a `hip/hip_runtime_api.h` too old or missing),
// the build does not fail: the three constants fall back to a `-1` sentinel,
// and the corresponding `HipContext` methods report a clean runtime error
// instead (same fallback as before this probe existed).
fn emit_build_rs(rocblas: bool) -> String {
    let template = r#"// Generated by boring build --target rocm.
//
// Compiles kernels/main.hip to a loadable HIP code object via hipcc --genco,
// makes the path available to main.rs through the BORING_HIP_CO_PATH env var,
// wires up linking against libamdhip64 (ROCm's HIP runtime shared lib), and
// probes the local ROCm install's hip_runtime_api.h for the real
// hipDeviceAttribute_t values behind Device().warpSize()/.maxThreads()/
// .maxSharedMem() (see rocm::mod's doc comment for why).

use std::process::Command;
use std::path::PathBuf;

// Through HIP SDK 6.2, the ROCm Windows installer shipped `hipcc` only as
// `hipcc.bat` (a thin wrapper that shells out to the bundled `hipcc` Perl
// script) -- there was no plain `hipcc.exe`. `Command::new("hipcc")` resolves
// directly through `CreateProcessW`, which (unlike a real shell) does not know
// how to launch a `.bat` file on its own, so on Windows it silently falls
// through PATH to whatever OTHER program happens to be named `hipcc`
// (confirmed on a real machine: a Python-installed package's unrelated
// `hipcc.exe` shadowed the real ROCm one further down PATH, so this build
// script quietly compiled nothing with the real HIP compiler and nothing ever
// errored until linking failed for a missing `amdhip64.lib`). Routing through
// `cmd /C hipcc` gets past that, but `hipcc.bat` itself just shells out to a
// bundled `hipcc` Perl script, which resolves its own directory with
// `File::Basename::dirname` -- confirmed on a real machine that this returns
// "." (not the real directory) under a Windows-targeted but MSYS/Cygwin-
// flavored Perl (e.g. Git for Windows' bundled perl.exe, since its
// File::Basename doesn't treat `\` as a separator), which then can't find
// `hipcc.bin.exe` next to itself and aborts with "hipcc.bin not present". The
// HIP SDK's own Perl script, stripped of its path-finding, just execs
// `<its own dir>/hipcc.bin.exe` with the same arguments -- so going straight
// to that real compiler binary (found below, from `rocm_path`) sidesteps
// `hipcc.bat`, cmd.exe, and any Perl interpreter entirely.
//
// Starting with HIP SDK 6.4, AMD's Windows installer ships a real, standalone
// `hipcc.exe` instead (confirmed on a real machine: calling it directly, with
// no wrapper at all, compiles cleanly -- the Perl/`.bat`/`.bin.exe` chain above
// is gone). Since `hipcc.bin.exe` no longer exists in that layout, prefer
// `hipcc.exe` when present and only fall back to the old `hipcc.bin.exe` path
// for an older SDK install that still needs the workaround above.
fn hipcc_command(rocm_path: &str) -> Command {
    if cfg!(windows) {
        if rocm_path.is_empty() {
            // Neither ROCM_PATH nor HIP_PATH is set -- no known install root to
            // anchor a direct path against, so fall back to a PATH lookup (same
            // as the non-Windows branch below). This reopens the hipcc.bat/
            // shadowing pitfalls the direct-path approach exists to avoid, but
            // only when we have no install root to use instead.
            return Command::new("hipcc");
        }
        let direct = format!("{rocm_path}/bin/hipcc.exe");
        if std::path::Path::new(&direct).is_file() {
            Command::new(direct)
        } else {
            Command::new(format!("{rocm_path}/bin/hipcc.bin.exe"))
        }
    } else {
        Command::new("hipcc")
    }
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/main.hip");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIP_PATH");

    // The ROCm Windows installer sets HIP_PATH, not ROCM_PATH (ROCM_PATH is
    // the Linux installer's convention) -- fall back to it before falling
    // back further to a bare default, mirroring host.rs's identical
    // ROCM_PATH/HIP_PATH/default chain for __boring_rocblas_tensile_available.
    let rocm_path = std::env::var("ROCM_PATH")
        .or_else(|_| std::env::var("HIP_PATH"))
        .unwrap_or_else(|_| if cfg!(windows) { String::new() } else { "/opt/rocm".to_string() });
    let rocm_path = rocm_path.trim_end_matches(['/', '\\']).to_string();
    if !rocm_path.is_empty() {
        println!("cargo:rustc-link-search=native={}/lib", rocm_path);
    }
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    // BORING_LINK_ROCBLAS

    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set");
    let co_path = PathBuf::from(&out_dir).join("main.hipfb");

    // `--genco` ("generate code object") produces a loadable fat-binary code
    // object, the HIP analogue of `nvcc --ptx` -- loaded at runtime via
    // `hipModuleLoadData` (see host.rs's `boring_gpu_init`). Set
    // BORING_ROCM_ARCH (e.g. "gfx1100") to target a specific GPU architecture;
    // left unset, this build probes the local GPU's own gcnArchName (below)
    // rather than trusting hipcc's own default detection -- confirmed on a
    // real machine (AMD Radeon RX 6600 / gfx1032, HIP SDK 7.x) that an
    // unqualified `--genco` with no `--offload-arch` silently produces a code
    // object hipcc itself accepts but that does not match the local device:
    // the build succeeds, but every kernel launch then fails at runtime with
    // "HIP error 209: no kernel image is available for execution on the
    // device" -- a `boring_gpu_init()` failure the multi-target dispatcher
    // (by design) treats as "this backend can't take this kernel" and quietly
    // falls back to another backend/the CPU, so this never surfaced as a
    // build error, only as ROCm never actually running anything.
    let mut cmd = hipcc_command(&rocm_path);
    cmd.args(["--genco", "-O2", "-o", co_path.to_str().unwrap(), "kernels/main.hip"]);
    if let Ok(arch) = std::env::var("BORING_ROCM_ARCH") {
        cmd.arg(format!("--offload-arch={}", arch));
    } else if let Some(arch) = probe_hip_arch(&out_dir, &rocm_path) {
        cmd.arg(format!("--offload-arch={}", arch));
    }

    let status = cmd.status()
        .expect("hipcc not found — install the ROCm toolkit (https://rocm.docs.amd.com)");

    if !status.success() {
        panic!("hipcc failed to compile kernels/main.hip");
    }

    println!("cargo:rustc-env=BORING_HIP_CO_PATH={}", co_path.display());

    probe_hip_device_attributes(&out_dir, &rocm_path);
}

// Compiles and runs a tiny program that calls `hipGetDeviceProperties` on
// device 0 and prints its `gcnArchName` (e.g. "gfx1032") -- the architecture
// the local GPU actually reports at runtime. Used as the default
// `--offload-arch` for the `--genco` compile right above when the user
// hasn't set BORING_ROCM_ARCH, because trusting hipcc's own default
// detection was confirmed wrong on a real machine (see the comment at this
// function's call site). Unlike `probe_hip_device_attributes` below (which
// only reads compile-time header constants), this one calls an actual HIP
// runtime entry point and so needs a real device and a linked runtime --
// `None` on any failure (no device, can't compile/link/run), in which case
// the caller leaves `--offload-arch` unset, exactly like before this probe
// existed.
fn probe_hip_arch(out_dir: &str, rocm_path: &str) -> Option<String> {
    let probe_c = PathBuf::from(out_dir).join("__boring_hip_arch_probe.c");
    let probe_bin = PathBuf::from(out_dir).join("__boring_hip_arch_probe");

    std::fs::write(&probe_c, "\
#include <hip/hip_runtime.h>\n\
#include <stdio.h>\n\
int main(void) {\n\
    hipDeviceProp_t prop;\n\
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess) return 1;\n\
    printf(\"%s\\n\", prop.gcnArchName);\n\
    return 0;\n\
}\n\
").ok()?;

    // Same direct-path rationale as `probe_hip_device_attributes` below (and
    // the real-machine-confirmed `hipcc_command` doc comment above it).
    let compiled = hipcc_command(rocm_path)
        .args([
            "-D__HIP_PLATFORM_AMD__",
            "-I", &format!("{rocm_path}/include"),
            "-o", probe_bin.to_str().unwrap(),
            probe_c.to_str().unwrap(),
        ])
        .status();
    if !matches!(compiled, Ok(s) if s.success()) {
        return None;
    }

    let output = Command::new(&probe_bin).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let arch = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if arch.is_empty() { None } else { Some(arch) }
}

// Compiles and runs a tiny host-only C program against this machine's own
// `hip/hip_runtime_api.h` to read the *actual* installed values of
// `hipDeviceAttributeWarpSize`/`hipDeviceAttributeMaxThreadsPerBlock`/
// `hipDeviceAttributeMaxSharedMemoryPerBlock` -- these are NOT hardcoded
// anywhere in boring itself, because the numeric values of
// `hipDeviceAttribute_t` are not guaranteed stable across ROCm releases.
// Reading them from this build's own header is the only way to get a value
// guaranteed to match what the locally installed `libamdhip64` actually
// expects.
fn probe_hip_device_attributes(out_dir: &str, rocm_path: &str) {
    let probe_c = PathBuf::from(out_dir).join("__boring_hip_attr_probe.c");
    let probe_bin = PathBuf::from(out_dir).join("__boring_hip_attr_probe");
    let attrs_rs = PathBuf::from(out_dir).join("boring_hip_attrs.rs");

    let fallback = || {
        std::fs::write(&attrs_rs, "\
pub(crate) const BORING_HIP_ATTR_WARP_SIZE: i32 = -1;\n\
pub(crate) const BORING_HIP_ATTR_MAX_THREADS_PER_BLOCK: i32 = -1;\n\
pub(crate) const BORING_HIP_ATTR_SHARED_MEM_PER_BLOCK: i32 = -1;\n\
pub(crate) const BORING_HIP_ATTR_MULTIPROCESSOR_COUNT: i32 = -1;\n\
").expect("failed to write boring_hip_attrs.rs fallback");
    };

    if std::fs::write(&probe_c, "\
#include <hip/hip_runtime_api.h>\n\
#include <stdio.h>\n\
int main(void) {\n\
    printf(\"%d %d %d %d\\n\",\n\
           (int)hipDeviceAttributeWarpSize,\n\
           (int)hipDeviceAttributeMaxThreadsPerBlock,\n\
           (int)hipDeviceAttributeMaxSharedMemoryPerBlock,\n\
           (int)hipDeviceAttributeMultiprocessorCount);\n\
    return 0;\n\
}\n\
").is_err() {
        fallback();
        return;
    }

    // On Windows this goes straight to `hipcc.bin.exe` (see `hipcc_command`),
    // bypassing the `hipcc` wrapper script that normally injects the platform
    // define and the SDK's own include path -- without them the probe can't
    // find `hip/hip_runtime_api.h` at all, then (once it can) fails to build
    // with "Must define exactly one of __HIP_PLATFORM_AMD__ or
    // __HIP_PLATFORM_NVIDIA__", both confirmed on a real ROCm 6.2 install.
    // Redundant (but harmless) on the real `hipcc` wrapper, which already
    // sets both itself.
    let compiled = hipcc_command(rocm_path)
        .args([
            "-D__HIP_PLATFORM_AMD__",
            "-I", &format!("{rocm_path}/include"),
            "-o", probe_bin.to_str().unwrap(),
            probe_c.to_str().unwrap(),
        ])
        .status();
    if !matches!(compiled, Ok(s) if s.success()) {
        eprintln!("cargo:warning=boring: could not compile the hipDeviceAttribute_t probe -- \
                    Device().warpSize()/.maxThreads()/.maxSharedMem() will report a runtime error");
        fallback();
        return;
    }

    let output = Command::new(&probe_bin).output();
    let parsed = output.ok().and_then(|o| {
        if !o.status.success() { return None; }
        let text = String::from_utf8_lossy(&o.stdout);
        let mut nums = text.split_whitespace().filter_map(|s| s.parse::<i32>().ok());
        Some((nums.next()?, nums.next()?, nums.next()?, nums.next()?))
    });

    match parsed {
        Some((warp, max_threads, shared_mem, cu)) => {
            std::fs::write(&attrs_rs, format!("\
pub(crate) const BORING_HIP_ATTR_WARP_SIZE: i32 = {warp};\n\
pub(crate) const BORING_HIP_ATTR_MAX_THREADS_PER_BLOCK: i32 = {max_threads};\n\
pub(crate) const BORING_HIP_ATTR_SHARED_MEM_PER_BLOCK: i32 = {shared_mem};\n\
pub(crate) const BORING_HIP_ATTR_MULTIPROCESSOR_COUNT: i32 = {cu};\n\
")).expect("failed to write boring_hip_attrs.rs");
        }
        None => {
            eprintln!("cargo:warning=boring: could not run the hipDeviceAttribute_t probe -- \
                        Device().warpSize()/.maxThreads()/.maxSharedMem() will report a runtime error");
            fallback();
        }
    }
}
"#;
    let link = if rocblas { "println!(\"cargo:rustc-link-lib=dylib=rocblas\");" } else { "" };
    template.replace("// BORING_LINK_ROCBLAS", link)
}

// ─── Cargo.toml generation ────────────────────────────────────────────────────

fn emit_cargo_toml(stem: &str, version: &str, has_screen: bool, needs_async_runtime: bool) -> String {
    // `winit`/`softbuffer` are only needed for a `Screen` (display) program --
    // see `host::emit_screen_setup`'s doc comment for why this specific pair
    // (winit 0.28's `run_return` API + the matching raw-window-handle 0.5
    // softbuffer release) was chosen. A compute-only program stays free of
    // any graphics-crate dependency, same as today.
    let extra_deps = if has_screen { "winit = \"0.28\"\nsoftbuffer = \"0.3\"\n" } else { "" };
    // `needs_async_runtime` (see `TranspileOutput`'s doc) -- a host-side function uses
    // `task:`/a channel (the general pass already emitted it `async fn` and the real `fn
    // main()` above now `.await`s it), so this generated crate needs the same `tokio`
    // dependency the `std` target's own Cargo.toml template (`main.rs`) always adds --
    // mirrored here since every GPU backend generates its own separate manifest.
    let tokio_dep = if needs_async_runtime { "tokio = { version = \"1\", features = [\"full\"] }\n" } else { "" };
    format!(
        r#"[package]
name = "{stem}"
version = "{version}"
edition = "2024"

[[bin]]
name = "{stem}"
path = "src/main.rs"

# No external GPU crate dependency -- see this module's doc comment for why:
# host.rs hand-rolls the HIP FFI/safe-wrapper layer directly, linked against
# libamdhip64 via build.rs. `winit`/`softbuffer` below are the sole exception,
# added only for a `Screen` (display) program -- they're a CPU-side windowing/
# present layer, not a GPU compute crate.
[dependencies]
half = {{ version = "2", features = ["bytemuck", "serde"] }}
{tokio_dep}{extra_deps}"#,
        stem = stem,
        version = version,
        tokio_dep = tokio_dep,
        extra_deps = extra_deps,
    )
}
