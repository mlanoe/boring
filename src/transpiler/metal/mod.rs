// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Boring → Metal transpiler.
//
// Entry point: `transpile_metal(program)` returns a `MetalOutput` containing:
//   - `host_rs`    — Rust source for the host binary (uses `metal` crate)
//   - `device_msl` — MSL source for the device kernels (kernels/main.metal)
//   - `cargo_toml` — Generated Cargo.toml (no build.rs needed — runtime MSL compilation)
//
// Usage:
//   boring build --target metal main.br
//   → creates main_metal/
//         src/main.rs          (host_rs)
//         kernels/main.metal   (device_msl)
//         Cargo.toml
//
// ── Architecture: general-pipeline splice + kernel-touching carve-out ─────────
//
// Mirrors `cuda::mod`'s identical architecture exactly — see that module's doc
// comment for the full rationale (kernel-touching functions/top-level code stay
// on this backend's own custom emitter, since the general pipeline's kernel-aware
// codegen is wgpu-shaped; everything else is transpiled by the general pipeline
// for full language-feature correctness). A `Screen`-using program keeps its
// entire top-level/main-building on this backend's own existing Screen-aware
// driver (mirrors wgpu's own `has_screen` carve-out) rather than attempting the
// splice for it.
//
// Known gap: this backend's own kernel-launch/struct emission (`host.rs`'s
// `emit_kernel_new`/`emit_boring_launch`/etc, kept unchanged per the same "don't
// touch what works" rule as CUDA) was NOT independently verified against the
// real `metal` crate's actual API the way CUDA's was against real cudarc 0.19.8
// (no macOS toolchain available here) — see the caller's validation report for
// exactly what check was performed instead.

use crate::ast::{Program, Item, ExprKind};

mod device;
mod host;
mod unified;
use unified::adapters as unified_adapters;

// ─── Public output type ───────────────────────────────────────────────────────

pub struct MetalOutput {
    /// Rust host source (src/main.rs).
    pub host_rs: String,
    /// MSL device source (kernels/main.metal).
    pub device_msl: String,
    /// Names of all `kernel` struct declarations found in the program.
    pub kernel_names: Vec<String>,
    /// Generated Cargo.toml content (no build.rs — Metal compiler is built into macOS).
    pub cargo_toml: String,
    /// Errors accumulated while transpiling non-kernel-touching code through the
    /// general pass. See `cuda::CudaOutput::errors`'s identical field.
    /// Multi-target host only: the kernels `__boring_unified_<name>` adapters were emitted for,
    /// with their argument lists (see `transpiler::unified`). Empty otherwise.
    pub routes: Vec<(String, Vec<crate::transpiler::unified::RouteField>)>,
    pub errors: Vec<crate::transpiler::TranspileError>,
    /// Non-fatal diagnostics from the general pass (e.g. an assignment that forces a GPU readback).
    pub warnings: Vec<crate::transpiler::TranspileError>,
}

// ─── Public entry point ───────────────────────────────────────────────────────

pub fn transpile_metal(program: &Program, stem: &str, version: &str) -> MetalOutput {
    transpile_metal_with_tensor_config(program, stem, version, &crate::transpiler::tensor_host::TensorLinearConfig::default())
}

pub(crate) fn transpile_metal_with_tensor_config(program: &Program, stem: &str, version: &str, tensor_config: &crate::transpiler::tensor_host::TensorLinearConfig) -> MetalOutput {
    transpile_metal_impl(program, stem, version, tensor_config, false)
}

/// The Metal part of a multi-target crate: the usual host plus one adapter per routable kernel
/// (see `src/multi_unified.rs`). The program itself runs on the CPU host there.
pub(crate) fn transpile_metal_unified(program: &Program, stem: &str, version: &str, tensor_config: &crate::transpiler::tensor_host::TensorLinearConfig) -> MetalOutput {
    transpile_metal_impl(program, stem, version, tensor_config, true)
}

fn transpile_metal_impl(program: &Program, stem: &str, version: &str, tensor_config: &crate::transpiler::tensor_host::TensorLinearConfig, unified: bool) -> MetalOutput {
    let mut tensor_config = tensor_config.clone();
    tensor_config.target_warp_width = 32;
    tensor_config.native_fixed_matrices = !matches!(tensor_config.matrix_algorithm.as_deref(), Some("scalar"));
    tensor_config.native_dynamic_float_linear = !matches!(tensor_config.matrix_algorithm.as_deref(), Some("scalar"));
    tensor_config.native_dynamic_q8_linear = true;
    // Formats without a native Metal kernel (Q5_0, Q4_0, IQ4_NL, Q3_K, Q2_K) get the shared-memory
    // tiled prefill instead of the per-element scalar loop (60-90x slower on an M-series GPU).
    tensor_config.portable_tiled_dynamic_quantized_linear = true;
    tensor_config.portable_tiled_dynamic_float_linear = true;
    tensor_config.metal_blocked_prefill = true;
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
    let kernel_names: Vec<String> = program.items.iter().filter_map(|item| {
        if let Item::Kernel(decl) = item { Some(decl.name.clone()) } else { None }
    }).collect();
    let kernel_names_set: std::collections::HashSet<String> = kernel_names.iter().cloned().collect();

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

    let skipped_kernels: std::collections::HashSet<String> = if unified {
        program.items.iter().filter_map(|item| match item {
            Item::Kernel(k) if crate::transpiler::gpu_common::kernel_uses_f64_or_cpu_only(k) => Some(k.name.clone()),
            _ => None,
        }).collect()
    } else {
        std::collections::HashSet::new()
    };
    let device_program_owned: Option<Program> = if skipped_kernels.is_empty() {
        None
    } else {
        let mut dp = program.clone();
        dp.items.retain(|i| !matches!(i, Item::Kernel(k) if skipped_kernels.contains(&k.name)));
        Some(dp)
    };
    let (device_msl, device_errors) = device::emit_device_msl_with_errors(device_program_owned.as_ref().unwrap_or(program));

    // See this module's doc comment for the full splice architecture.
    let kernel_touching = crate::transpiler::kernel_touching_fn_names(program, &kernel_names_set);
    let kernel_touching_structs = crate::transpiler::kernel_touching_struct_names(program, &kernel_names_set);
    // Previously just an `eprintln!` warning, then silent fall-through to the old
    // by-value parameter behavior -- exactly the pattern documented (this module's
    // doc comment, and `kernel_touching_struct_names`'s own doc) as the historical
    // cause of `E0382`/`E0308` build failures in the *generated* Rust (structs/enums
    // that need to move by reference instead get passed by value). A build that is
    // going to fail should fail here, in `boring build`, with a clear reason -- not
    // downstream in `cargo build` on code the user never wrote. Promoted to a hard
    // error, accumulated into the same `errors` this backend already surfaces
    // instead of writing out `host_rs`/`device_msl` (see `MetalOutput::errors`'s doc).
    let struct_errors: Vec<crate::transpiler::TranspileError> = program.items.iter()
        .filter_map(|item| match item {
            Item::Struct(s) if kernel_touching_structs.contains(&s.name) => {
                Some(crate::transpiler::TranspileError::at_line(
                    format!(
                        "struct `{}` has a kernel-touching method -- the Metal backend's \
                         general-pipeline splice doesn't support this combination (see \
                         metal::mod's doc comment and `kernel_touching_struct_names`); \
                         rewrite the kernel-touching logic as a free function instead of \
                         a struct method",
                        s.name
                    ),
                    s.line,
                ))
            }
            _ => None,
        })
        .collect();

    // A `Screen` program keeps its ENTIRE top-level on this backend's own
    // existing driver (mirrors wgpu's own `has_screen` carve-out) -- treated
    // the same way as `top_level_kernel_touching` for the general pass's
    // `gpu_top_level_handled_by_host` flag.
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
    // Unlike `cuda::mod` (whose own prelude also imports `Arc`, causing a
    // duplicate with the general-spliced `use std::sync::Arc;`), this backend's
    // own prelude uses only fully-qualified `std::sync::Arc<...>` paths (no bare
    // `use`), so the general pass's own import doesn't need stripping here.
    let general_code = crate::transpiler::strip_top_level_fns(&general_out.code, &strip_names);

    crate::transpiler::helpers::clear_reported_errors();
    let host_rs = host::emit_host_rs(
        program, &kernel_names, &kernel_touching, &general_code,
        has_boring_main, boring_main_throws, top_level_kernel_touching, &general_out.screen_setup_fields,
        general_out.needs_async_runtime, threading,
    );
    let mut cargo_toml = emit_cargo_toml(stem, version, has_screen, general_out.needs_async_runtime);
    let mut host_rs = host_rs;
    let mut routes = Vec::new();
    if unified {
        let kernels: Vec<crate::ast::KernelDecl> = program.items.iter().filter_map(|item| match item {
            Item::Kernel(k) if !skipped_kernels.contains(&k.name) => Some(k.clone()),
            _ => None,
        }).collect();
        let device_names: Vec<String> = kernels.iter().map(|k| k.name.clone()).collect();
        let (adapters, covered) = unified_adapters(&kernels, &device_names);
        host_rs.push_str(&adapters);
        routes = covered;
    }
    crate::transpiler::screen_input::add_clipboard(&mut host_rs, &mut cargo_toml);
    // Fixed-point newtypes the host code uses (docs/fixed-point-types.md). The general pass's
    // spliced code carries its own prelude when it uses any format: only add what is missing.
    let (fixed_prelude, fixed_errors) =
        crate::transpiler::fixed_emit::fixed_point_prelude_ext(&host_rs, host_rs.contains("mod __fxm {"));
    if let Some(prelude) = fixed_prelude { host_rs.push_str(&prelude); }

    let warnings = general_out.warnings;
    let mut errors = general_out.errors;
    errors.extend(fixed_errors.into_iter().map(|m| crate::transpiler::TranspileError::at(m, 0, 0)));
    errors.extend(device_errors);
    errors.extend(device_generic_errors);
    errors.extend(generic_errors);
    errors.extend(struct_errors);
    errors.extend(tensor_host.errors);
    errors.extend(crate::transpiler::helpers::take_reported_errors());
    // Backstop against silently dropped code (see `helpers::PLACEHOLDER_MARKERS`).
    let failed = !errors.is_empty();
    errors.extend(crate::transpiler::helpers::placeholder_errors(&host_rs, "Metal host", failed));
    let failed = !errors.is_empty();
    errors.extend(crate::transpiler::helpers::placeholder_errors(&device_msl, "Metal device", failed));
    MetalOutput { host_rs, device_msl, kernel_names, cargo_toml, routes, errors, warnings }
}

// ─── Cargo.toml generation ────────────────────────────────────────────────────

fn emit_cargo_toml(stem: &str, version: &str, has_screen: bool, needs_async_runtime: bool) -> String {
    // No build.rs needed: MSL is compiled at runtime via newLibraryWithSource.
    // The Metal compiler is built into macOS — no external toolchain required.
    // `objc` is unconditional (not just when `Screen` is present): every
    // program's `__boring_metal_flush` reads the real `NSError` off a failed
    // command buffer via `objc::msg_send!` to classify the failure, not just
    // the display path.
    let extra_deps = if has_screen {
        "winit = \"0.28\"\nobjc = \"0.2\"\ncore-graphics = \"0.23\"\n"
    } else {
        "objc = \"0.2\"\n"
    };
    // See `rocm::mod`'s identical `tokio_dep` for why.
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
metal = "0.29"
half = {{ version = "2", features = ["bytemuck", "serde"] }}
{tokio_dep}{extra_deps}"#,
        stem = stem,
        version = version,
        tokio_dep = tokio_dep,
        extra_deps = extra_deps,
    )
}
