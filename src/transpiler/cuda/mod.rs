// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Boring → CUDA transpiler.
//
// Entry point: `transpile_cuda(program)` returns a `CudaOutput` containing:
//   - `host_rs`   — Rust source for the host binary (uses `cudarc` crate)
//   - `device_cu` — CUDA C source for the device kernels
//   - `kernel_names` — list of kernel struct names (used to populate the Cargo project)
//
// Usage:
//   boring build --target cuda main.br
//   → creates main_cuda/
//         src/main.rs         (host_rs)
//         kernels/main.cu     (device_cu)
//         build.rs
//         Cargo.toml
//
// ── Architecture: general-pipeline splice + kernel-touching carve-out ─────────
//
// `host::emit_host_rs`'s own hand-rolled `expr()`/`emit_stmt()`/`emit_fn()` used
// to re-implement Rust codegen for the ENTIRE program from scratch, independent
// of the general (std/wgpu-shared) transpiler pipeline in `transpiler::mod.rs`.
// That duplication was the root cause of a long tail of bugs found in this
// backend (closures/`.map()`, slice-range indexing, dict get/insert, `guard`/
// `throw`, tuple-destructure, `match`, enum-variant dot access, and, most
// systemically, ignoring boring's own by-ref parameter-passing contract —
// `CLAUDE.md`: "Structs, enums, arrays, dicts, sets — always passed by
// reference" — emitting every array/struct param BY VALUE instead, a real
// `E0382`/`E0308` the moment such a value is used twice or passed to a callee
// that (correctly) expects a reference).
//
// `wgpu::transpile_wgpu` avoids all of this by never re-implementing general
// Rust codegen at all: it runs the SAME general pipeline
// (`transpiler::transpile_with_config`) the plain `boring build` (std/tokio)
// target uses, with `TranspileConfig::is_gpu_target` set so that pipeline's
// OWN kernel-aware codegen (`transpiler::emit_kernel.rs`) special-cases kernel
// construction/`kernel:` dispatch/`'unified` field reads wherever they appear,
// even inside ordinary function bodies. That kernel-aware codegen is written
// entirely in terms of wgpu's own simple, INFALLIBLE kernel API (`Kernel::new
// (device, queue)`, `.dispatch(gx,gy,gz)`, `.copy_x_to_device/to_host()`) —
// which is what makes reusing it safe for wgpu, but UNSAFE to reuse verbatim
// for cuda/metal, whose real kernel dispatch is FALLIBLE and richer (cudarc's
// `Kernel::new(ctx, ...) -> Result<Self, _>`, `__boring_launch(block, grid,
// after, priority) -> Result<KernelHandle<Self>, _>` with real CUDA-stream
// dependency ordering — a feature with no wgpu equivalent at all). Passing
// `gpu_kernels` (populated) to the general pipeline for THIS backend would
// silently emit wgpu-shaped construction/dispatch calls that don't exist on
// this backend's own kernel structs.
//
// The fix implemented here: split the program into two disjoint categories.
//   - "Kernel-touching" functions (`transpiler::kernel_touching_fn_names` —
//     directly construct a `kernel` instance or contain a `kernel: ...` block;
//     e.g. math_gpu.br's `transpose_gpu`/`linear_gpu`) keep using THIS
//     backend's own custom emitter (`host::emit_fn` etc.), which knows the
//     real cudarc API. This is a small, fixed set (kernel authors' own
//     wrapper functions) — not, e.g., every function that merely CALLS one.
//   - Every other item (the overwhelming majority of any real program — plain
//     math/string/collection logic, struct methods, top-level statements) is
//     transpiled by the general pipeline, run on the WHOLE (unfiltered)
//     program so every function's signature/`throws`-ness is known for
//     correct by-ref/`?`-propagation call-site codegen — then
//     `transpiler::strip_top_level_fns` discards just the (necessarily wrong,
//     wgpu-shaped) rendered BODY text for each kernel-touching function name,
//     leaving every call site TO it (now correctly by-ref-coerced) intact.
//     This backend's own custom emitter supplies the real replacement body,
//     itself using a matching by-ref signature (`host::is_ref_worthy_type`) so
//     cross-calls in either direction type-check.
//
// Known gap: a kernel-touching STRUCT METHOD (as opposed to a free function)
// isn't supported by this split — see `kernel_touching_struct_names`'s doc.
// Not exercised by this codebase's own `.br` corpus (every kernel-touching
// construct there is a free function); detected and reported via `eprintln!`
// rather than silently mishandled if it ever occurs.

use crate::ast::{Program, Item, ExprKind};

mod device;
mod host;

// ─── Public output type ───────────────────────────────────────────────────────

pub struct CudaOutput {
    /// Rust host source (src/main.rs).
    pub host_rs: String,
    /// CUDA C device source (kernels/main.cu).
    pub device_cu: String,
    /// Names of all `kernel` struct declarations found in the program.
    pub kernel_names: Vec<String>,
    /// Generated build.rs content.
    pub build_rs: String,
    /// Generated Cargo.toml content.
    pub cargo_toml: String,
    /// Errors accumulated while transpiling non-kernel-touching code through
    /// the general pass (see `transpile_cuda`'s `general_out`) -- callers must
    /// check this and report instead of writing out `host_rs`/`device_cu`,
    /// exactly like the wgpu target's own `WgpuOutput::errors`.
    /// Multi-target host only: the kernels `__boring_unified_<name>` adapters were emitted for,
    /// with their argument lists (see `transpiler::unified`). Empty otherwise.
    pub routes: Vec<(String, Vec<crate::transpiler::unified::RouteField>)>,
    pub errors: Vec<crate::transpiler::TranspileError>,
    /// Non-fatal diagnostics from the general pass (e.g. an assignment that forces a GPU readback).
    pub warnings: Vec<crate::transpiler::TranspileError>,
}

// ─── Public entry point ───────────────────────────────────────────────────────

pub fn transpile_cuda(program: &Program, stem: &str, version: &str) -> CudaOutput {
    transpile_cuda_with_tensor_config(program, stem, version, &crate::transpiler::tensor_host::TensorLinearConfig::default())
}

pub(crate) fn transpile_cuda_with_tensor_config(program: &Program, stem: &str, version: &str, tensor_config: &crate::transpiler::tensor_host::TensorLinearConfig) -> CudaOutput {
    transpile_cuda_impl(program, stem, version, tensor_config, false)
}

/// The CUDA part of a multi-target crate: the usual host plus one adapter per routable kernel
/// (see `src/multi_unified.rs`). The program itself runs on the CPU host there.
pub(crate) fn transpile_cuda_unified(program: &Program, stem: &str, version: &str, tensor_config: &crate::transpiler::tensor_host::TensorLinearConfig) -> CudaOutput {
    transpile_cuda_impl(program, stem, version, tensor_config, true)
}

fn transpile_cuda_impl(program: &Program, stem: &str, version: &str, tensor_config: &crate::transpiler::tensor_host::TensorLinearConfig, unified: bool) -> CudaOutput {
    let mut tensor_config = tensor_config.clone();
    tensor_config.target_warp_width = 32;
    tensor_config.native_fixed_matrices = !matches!(tensor_config.matrix_algorithm.as_deref(), Some("scalar"));
    tensor_config.native_dynamic_float_linear = tensor_config.native_fixed_matrices;
    tensor_config.single_launch_float_linear = true;
    tensor_config.portable_tiled_dynamic_quantized_linear = true;
    tensor_config.portable_tiled_dynamic_float_linear = true;
    // Opt-in only: half rounds activations and dequantized weights.
    tensor_config.cuda_half_wmma_prefill = tensor_config.prefill_precision.as_deref() == Some("half")
        && !matches!(tensor_config.prefill_algorithm.as_deref(), Some("scalar"));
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

    // Opt-in only: TF32 tensor cores round fp32 inputs, so they never apply by default.
    let tf32 = tensor_config.matrix_algorithm.as_deref() == Some("tf32");
    let half_wmma = tensor_config.cuda_half_wmma_prefill;
    // The strictest opt-in in use decides the minimum architecture checked at start-up.
    let min_arch = if tf32 {
        Some((80, "[tensor.matmul] algorithm = \"tf32\""))
    } else if half_wmma {
        Some((70, "[tensor.linear.prefill] precision = \"half\""))
    } else {
        None
    };
    let (device_cu, device_errors) = device::emit_device_cu_with_errors(program, tf32, half_wmma);

    // See this module's doc comment for the full splice architecture.
    let kernel_touching = crate::transpiler::kernel_touching_fn_names(program, &kernel_names_set);
    let struct_methods = crate::transpiler::kernel_touching_struct_methods(program, &kernel_names_set);

    // Bare top-level kernel construction/dispatch (no enclosing `def main():` —
    // e.g. `examples/vector_add_gpu.br`'s `mut k = VectorAdd(...); kernel:
    // k(block=256)`, both top-level statements) can't be folded into a
    // general-pipeline-synthesized `boring_main` either, for the same reason a
    // kernel-touching FUNCTION can't be general-spliced (see this module's doc
    // comment) — so when it's present, top-level statement/let handling stays
    // entirely on this backend's own custom emitter (its pre-splice behavior,
    // which already worked for this case), and `gpu_top_level_handled_by_host`
    // tells the general pass to leave top-level alone rather than trying to
    // fold it into `boring_main` itself.
    // A `Screen` program keeps its ENTIRE top-level on this backend's own
    // existing driver (mirrors metal/wgpu's own `has_screen` carve-out) --
    // treated the same way as bare top-level kernel dispatch for the general
    // pass's `gpu_top_level_handled_by_host` flag.
    let top_level_kernel_touching = has_screen || crate::transpiler::top_level_touches_kernel(program, &kernel_names_set, &kernel_touching);

    let renamed_program = crate::transpiler::rename_top_level_main(program, "boring_main");
    let general_config = crate::transpiler::TranspileConfig {
        gpu_kernels: Vec::new(),
        is_gpu_target: true,
        gpu_top_level_handled_by_host: top_level_kernel_touching,
        ..crate::transpiler::kernel_target_base_config()
    };
    let threading = general_config.threading;
    let general_out = crate::transpiler::transpile_with_config(&renamed_program, general_config);
    let (has_boring_main, boring_main_throws) = crate::transpiler::detect_boring_main(&renamed_program, &general_out);

    // A kernel-touching function keeps its original name in `general_out.code`
    // UNLESS it's the user's own `main`, which `rename_top_level_main` above
    // already renamed to `boring_main` for the general pass's benefit -- strip
    // that name instead so `host::emit_program`'s matching rename lines up.
    let strip_names: std::collections::HashSet<String> = kernel_touching.iter().map(|n| {
        if n == "main" { "boring_main".to_string() } else { n.clone() }
    }).collect();
    let general_code = crate::transpiler::strip_top_level_fns(&general_out.code, &strip_names);
    let general_code = crate::transpiler::strip_struct_methods(&general_code, &struct_methods);
    // The general pipeline unconditionally emits its own `use std::sync::Arc;`
    // whenever the "plain" code needs it (e.g. `Arc<str>` strings) -- this
    // backend's own prelude (`host::emit_prelude`) ALSO imports `Arc` (needed
    // for `Arc<CudaContext>` etc. in the kernel-struct code that comes before
    // the splice), so both together are a duplicate-import E0252, confirmed via
    // a real `cargo check`. Drop the general pass's copy; the prelude's covers
    // the whole file regardless of where either `use` line physically sits.
    let general_code = general_code.replace("use std::sync::Arc;\n", "");

    crate::transpiler::helpers::clear_reported_errors();
    let host_rs = host::emit_host_rs(
        program, &kernel_names, &kernel_touching, &struct_methods, &general_code,
        has_boring_main, boring_main_throws, top_level_kernel_touching, min_arch,
        general_out.needs_async_runtime, threading,
    );
    let host_rs = if tf32 {
        host_rs.replace("CUBLAS_PEDANTIC_MATH", "CUBLAS_TF32_TENSOR_OP_MATH")
    } else {
        host_rs
    };
    let build_rs = emit_build_rs(tf32, half_wmma);
    let mut cargo_toml = emit_cargo_toml(stem, version, has_screen, general_out.needs_async_runtime);
    let mut host_rs = host_rs;
    let mut routes = Vec::new();
    if unified {
        let kernels: Vec<crate::ast::KernelDecl> = program.items.iter().filter_map(|item| if let Item::Kernel(k) = item { Some(k.clone()) } else { None }).collect();
        let (adapters, covered) = crate::transpiler::unified::stream_adapters(
            crate::transpiler::unified::StreamFlavor::Cuda, &kernels, &kernel_names, host::elem_rust_type, host::rust_type,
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
    errors.extend(crate::transpiler::helpers::placeholder_errors(&host_rs, "CUDA host", failed));
    let failed = !errors.is_empty();
    errors.extend(crate::transpiler::helpers::placeholder_errors(&device_cu, "CUDA device", failed));
    CudaOutput { host_rs, device_cu, kernel_names, build_rs, cargo_toml, routes, errors, warnings }
}

// ─── build.rs generation ─────────────────────────────────────────────────────

fn emit_build_rs(tf32: bool, half_wmma: bool) -> String {
    let template = r#"// Generated by boring build --target cuda.
// Compiles kernels/main.cu to PTX via nvcc, then makes the path available
// to main.rs through the BORING_PTX_PATH env var at compile time.

use std::process::Command;
use std::path::PathBuf;

// On Windows, nvcc shells out to `cl.exe` as its host compiler via a bare PATH
// lookup -- unlike the ROCm backend's `hipcc`, it has no install-root fallback
// of its own, so it fails with "Cannot find compiler 'cl.exe' in PATH" on any
// machine where Visual Studio's Build Tools are installed but PATH was never
// set up for them (confirmed on a real machine: VS 2022 Build Tools present,
// `cl.exe` reachable and working once its directory is added, but absent from
// PATH by default -- vcvarsall.bat/the Developer Command Prompt is the normal
// way to get it there, and nothing requires a user to have run either before
// `cargo build`). `vswhere.exe` (installed by every VS 2017+ installer at this
// fixed path) finds the latest VS install with the C++ build tools component;
// from there the newest `VC/Tools/MSVC/<version>/bin/Hostx64/x64` holds
// `cl.exe`. Appended (not prepended) to nvcc's own PATH so an already-correct
// environment (e.g. a real Developer Command Prompt, or a different `cl.exe`
// the user put first on purpose) is never overridden by this fallback.
fn windows_msvc_bin_dir() -> Option<PathBuf> {
    if !cfg!(windows) {
        return None;
    }
    let vswhere = PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if !vswhere.is_file() {
        return None;
    }
    let output = Command::new(vswhere)
        .args([
            "-latest", "-products", "*",
            "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property", "installationPath",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let install_path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if install_path.is_empty() {
        return None;
    }
    let msvc_root = PathBuf::from(install_path).join("VC").join("Tools").join("MSVC");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&msvc_root).ok()?.flatten().map(|e| e.path()).collect();
    versions.sort();
    let bin = versions.pop()?.join("bin").join("Hostx64").join("x64");
    bin.join("cl.exe").is_file().then_some(bin)
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/main.cu");

    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set");
    let ptx_path = PathBuf::from(&out_dir).join("main.ptx");

    let nvcc_path = match windows_msvc_bin_dir() {
        Some(msvc_bin) => {
            let mut paths: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
            paths.push(msvc_bin);
            std::env::join_paths(paths).ok()
        }
        None => None,
    };

    // Architectures to try in order; "" means nvcc's default. Newer toolkits
    // drop old targets (CUDA 13 rejects sm_70), so a later candidate is a fallback.
    let candidates: &[&str] = &[BORING_NVCC_ARCH_CANDIDATES];
    let mut compiled = false;
    for arch in candidates {
        let mut command = Command::new("nvcc");
        if let Some(path) = &nvcc_path {
            command.env("PATH", path);
        }
        command.args(["--ptx", "-O2"]);
        if !arch.is_empty() {
            command.arg(arch);
        }
        let status = command
            .args(["--output-file", ptx_path.to_str().unwrap(), "kernels/main.cu"])
            .status()
            .expect("nvcc not found — install the CUDA toolkit (https://developer.nvidia.com/cuda-downloads)");
        if status.success() {
            compiled = true;
            break;
        }
    }

    if !compiled {
        panic!("nvcc failed to compile kernels/main.cu");
    }

    println!("cargo:rustc-env=BORING_PTX_PATH={}", ptx_path.display());
}
"#;
    // TF32 needs sm_80; half WMMA needs sm_70 (sm_75 when the toolkit dropped Volta).
    let arch = if tf32 {
        "\"-arch=sm_80\""
    } else if half_wmma {
        "\"-arch=sm_70\", \"-arch=sm_75\""
    } else {
        "\"\""
    };
    template.replace("BORING_NVCC_ARCH_CANDIDATES", arch)
}

// ─── Cargo.toml generation ────────────────────────────────────────────────────

fn emit_cargo_toml(stem: &str, version: &str, has_screen: bool, needs_async_runtime: bool) -> String {
    // `winit`/`softbuffer` are only needed for a `Screen` (display) program --
    // see `host::emit_screen_setup`'s doc comment for why this specific pair
    // (winit 0.28's `run_return` API + the matching raw-window-handle 0.5
    // softbuffer release) was chosen. A compute-only program stays free of
    // any graphics-crate dependency, same as today.
    let extra_deps = if has_screen { "winit = \"0.28\"\nsoftbuffer = \"0.3\"\n" } else { "" };
    // See `rocm::mod`'s identical `tokio_dep` for why: `needs_async_runtime` (set by the
    // general pass, see `TranspileOutput`'s doc) means a host-side function uses
    // `task:`/a channel, so this generated crate needs `tokio` too.
    let tokio_dep = if needs_async_runtime { "tokio = { version = \"1\", features = [\"full\"] }\n" } else { "" };
    format!(
        r#"[package]
name = "{stem}"
version = "{version}"
edition = "2024"

[[bin]]
name = "{stem}"
path = "src/main.rs"

[dependencies]
cudarc = {{ version = "0.19", features = ["driver", "nvrtc", "cublas", "f16", "cuda-version-from-build-system"] }}
half = {{ version = "2", features = ["bytemuck", "serde"] }}
{tokio_dep}{extra_deps}"#,
        stem = stem,
        version = version,
        tokio_dep = tokio_dep,
        extra_deps = extra_deps,
    )
}
