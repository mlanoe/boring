// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Boring → Vulkan transpiler (GLSL compute -> SPIR-V + `ash` runtime).

use std::collections::HashMap;
use crate::ast::{Program, Item, KernelDecl, KernelFieldDecl, Type, Expr, ExprKind, BinOp, UnaryOp, ConstExpr, LabeledAxis, GpuQual};

mod device;
mod host;

pub(crate) fn uses_packed_buffer_elements(ty: &Type) -> bool {
    device::packed_byte_kind_of_ty(ty).is_some()
}

pub struct VulkanOutput {
    pub host_rs: String,
    pub device_glsl: String,
    pub build_rs: String,
    pub kernel_names: Vec<String>,
    pub cargo_toml: String,
    pub uses_unicode: bool,
    pub routes: Vec<(String, Vec<crate::transpiler::unified::RouteField>)>,
    pub errors: Vec<crate::transpiler::TranspileError>,
    pub warnings: Vec<crate::transpiler::TranspileError>,
}

pub fn transpile_vulkan(program: &Program, stem: &str, version: &str) -> VulkanOutput {
    transpile_vulkan_with_tensor_config(
        program,
        stem,
        version,
        &crate::transpiler::tensor_host::TensorLinearConfig::default(),
    )
}

pub(crate) fn transpile_vulkan_with_tensor_config(
    program: &Program,
    stem: &str,
    version: &str,
    tensor_config: &crate::transpiler::tensor_host::TensorLinearConfig,
) -> VulkanOutput {
    let mut tensor_config = tensor_config.clone();
    tensor_config.target_warp_width = 32;
    tensor_config.portable_tiled_dynamic_quantized_linear = true;
    tensor_config.portable_tiled_dynamic_float_linear = true;
    let tensor_host = crate::transpiler::tensor_host::lower_with_config(program, &tensor_config);

    let (device_generic, device_generic_errors) =
        crate::transpiler::device_generic::monomorphise_device_generics(&tensor_host.program);
    let optional_lowered =
        crate::desugar_gpu_optional::desugar(&crate::desugar_gpu_struct::desugar(&device_generic));
    let program = &optional_lowered;
    let (generic_lowered, generic_errors) =
        crate::transpiler::kernel_generic::monomorphise_generic_kernels(program);
    let program = &generic_lowered;

    let kernel_names: Vec<String> = program
        .items
        .iter()
        .filter_map(|item| {
            if let Item::Kernel(decl) = item {
                Some(decl.name.clone())
            } else {
                None
            }
        })
        .collect();

    let (effective_kernels, gpu_kernel_generic_names, kernel_consts) =
        resolve_effective_kernels(program);

    let use_override = device::has_dynamic_block_sizes(program);
    let block_sizes = device::collect_block_sizes(program);
    let (device_glsl, device_errors) =
        device::emit_device_glsl(program, &effective_kernels, &kernel_consts, use_override);

    let renamed_program = crate::transpiler::rename_top_level_main(program, "boring_main");
    let general_config = crate::transpiler::TranspileConfig {
        gpu_kernels: effective_kernels.clone(),
        gpu_kernel_generic_names: gpu_kernel_generic_names.clone(),
        is_gpu_target: true,
        wgpu_dynamic_block: use_override,
        gpu_top_level_handled_by_host: false,
        screen_setup: None,
        ..crate::transpiler::kernel_target_base_config()
    };
    let threading = general_config.threading;
    let general_out = crate::transpiler::transpile_with_config(&renamed_program, general_config);
    let uses_unicode = general_out.uses_unicode;
    let (has_boring_main, boring_main_throws) =
        crate::transpiler::detect_boring_main(&renamed_program, &general_out);
    let needs_async_runtime = general_out.needs_async_runtime;

    let requires_f16 = device_glsl.contains("GL_EXT_shader_explicit_arithmetic_types_float16");
    let (host_rs, host_errors) = host::emit_host_rs(
        program,
        &kernel_names,
        &effective_kernels,
        &general_out.code,
        has_boring_main,
        boring_main_throws,
        requires_f16,
        needs_async_runtime,
        threading,
        use_override,
        &block_sizes,
    );
    let mut host_rs = crate::transpiler::emit_kernel::strip_fixed_casts(&host_rs);
    let (fixed_prelude, fixed_errors) =
        crate::transpiler::fixed_emit::fixed_point_prelude_ext(&host_rs, host_rs.contains("mod __fxm {"));
    if let Some(prelude) = fixed_prelude {
        host_rs.push_str(&prelude);
    }
    host_rs.push_str(&fixed_pod_impls(&host_rs));

    let effective_names: Vec<String> = effective_kernels.iter().map(|k| k.name.clone()).collect();
    let build_rs = emit_build_rs(&effective_names);
    let cargo_toml = emit_cargo_toml(stem, version, needs_async_runtime);

    let warnings = general_out.warnings;
    let mut errors = general_out.errors;
    errors.extend(
        fixed_errors
            .into_iter()
            .map(|m| crate::transpiler::TranspileError::at(m, 0, 0)),
    );
    errors.extend(device_errors);
    errors.extend(device_generic_errors);
    errors.extend(generic_errors);
    errors.extend(host_errors);
    errors.extend(tensor_host.errors);
    let failed = !errors.is_empty();
    errors.extend(crate::transpiler::helpers::placeholder_errors(
        &host_rs,
        "vulkan host",
        failed,
    ));
    let failed = !errors.is_empty();
    errors.extend(crate::transpiler::helpers::placeholder_errors(
        &device_glsl,
        "vulkan device",
        failed,
    ));

    VulkanOutput {
        host_rs,
        device_glsl,
        build_rs,
        kernel_names,
        cargo_toml,
        uses_unicode,
        routes: Vec::new(),
        errors,
        warnings,
    }
}

fn fixed_pod_impls(code: &str) -> String {
    let mut names: Vec<String> = Vec::new();
    for line in code.lines() {
        if let Some(rest) = line.strip_prefix("pub struct ") {
            if let Some(name) = rest.split('(').next() {
                let lower = if let Some(w) = name.strip_prefix("UFixed") {
                    format!("ufixed{w}")
                } else if let Some(w) = name.strip_prefix("Fixed") {
                    format!("fixed{w}")
                } else {
                    continue;
                };
                if crate::fixed::FixedFmt::from_name(&lower).is_some_and(|f| f.rust_name() == name)
                    && !names.iter().any(|n| n == name)
                {
                    names.push(name.to_string());
                }
            }
        }
    }
    names
        .iter()
        .map(|n| {
            format!(
                "unsafe impl bytemuck::Zeroable for {n} {{}}\nunsafe impl bytemuck::Pod for {n} {{}}\n"
            )
        })
        .collect()
}

pub(super) fn kernel_uses_gpu_warp(decl: &KernelDecl) -> bool {
    decl.methods
        .iter()
        .any(|m| crate::interpreter::eval_gpu::stmts_use_gpu_warp(&m.body))
}

pub(super) fn kernel_params_use_storage(decl: &KernelDecl) -> bool {
    let mut bytes = 0usize;
    for f in &decl.fields {
        let is_params = match f.qual {
            GpuQual::Const => true,
            GpuQual::Local => {
                !matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _))
                    && f.ty.as_labeled_array().is_none()
            }
            _ => false,
        };
        if !is_params {
            continue;
        }
        match &f.ty {
            Type::ArrayN(_, _) => return true,
            ty if ty.as_labeled_array().is_some() && ty.labeled_array_len().is_some() => {
                return true;
            }
            Type::Named(n) if n == "Dimension" => bytes += 8,
            _ => bytes += 8,
        }
    }
    bytes > 128
}

pub(super) type KernelConstsMap = HashMap<String, HashMap<String, i64>>;
pub(super) type GenericKernelNamesMap = HashMap<String, Vec<(Vec<i64>, String)>>;

pub(super) fn resolve_effective_kernels(
    program: &Program,
) -> (Vec<KernelDecl>, GenericKernelNamesMap, KernelConstsMap) {
    let mut result = Vec::new();
    let mut generic_names: GenericKernelNamesMap = HashMap::new();
    let mut kernel_consts: KernelConstsMap = HashMap::new();
    for item in &program.items {
        if let Item::Kernel(decl) = item {
            if decl.type_params.is_empty() {
                result.push(decl.clone());
            } else {
                let mut seen: Vec<Vec<i64>> = Vec::new();
                let mut names = Vec::new();
                for inst in collect_instantiations(program, &decl.name) {
                    if !seen.contains(&inst) {
                        seen.push(inst.clone());
                        let subst = build_subst(decl, &inst);
                        let monomorphised = monomorphise(decl, &inst, &subst);
                        names.push((inst, monomorphised.name.clone()));
                        kernel_consts.insert(monomorphised.name.clone(), subst);
                        result.push(monomorphised);
                    }
                }
                generic_names.insert(decl.name.clone(), names);
            }
        }
    }
    (result, generic_names, kernel_consts)
}

fn collect_instantiations(program: &Program, kernel_name: &str) -> Vec<Vec<i64>> {
    let mut found = Vec::new();
    for item in &program.items {
        let val_expr = match item {
            Item::Let(s) => s.value.as_ref(),
            Item::Stmt(crate::ast::Stmt::Let(s)) => s.value.as_ref(),
            _ => None,
        };
        if let Some(expr) = val_expr {
            if let ExprKind::GenericCall(callee, type_args, _) = &expr.kind {
                if let ExprKind::Var(name) = &callee.kind {
                    if name == kernel_name {
                        let args: Vec<i64> = type_args
                            .iter()
                            .map(|t| match t {
                                Type::ConstInt(n) => *n,
                                _ => 0,
                            })
                            .collect();
                        found.push(args);
                    }
                }
            }
        }
    }
    found
}

fn build_subst(decl: &KernelDecl, args: &[i64]) -> HashMap<String, i64> {
    decl.type_params
        .iter()
        .enumerate()
        .filter_map(|(i, param)| {
            if let Some(rest) = param.strip_prefix('$') {
                if let Some((name, _ty)) = rest.split_once(':') {
                    let val = args.get(i).copied().unwrap_or(0);
                    return Some((name.to_string(), val));
                }
            }
            None
        })
        .collect()
}

pub(super) fn monomorphised_name(decl: &KernelDecl, args: &[i64]) -> String {
    if decl.type_params.is_empty() || args.is_empty() {
        return decl.name.clone();
    }
    let suffix: Vec<String> = args.iter().map(|n| n.to_string()).collect();
    format!("{}_{}", decl.name, suffix.join("_"))
}

fn monomorphise(decl: &KernelDecl, args: &[i64], subst: &HashMap<String, i64>) -> KernelDecl {
    let fields = decl
        .fields
        .iter()
        .map(|f| KernelFieldDecl {
            ty: monomorphise_type(&f.ty, subst),
            ..f.clone()
        })
        .collect();
    KernelDecl {
        name: monomorphised_name(decl, args),
        fields,
        type_params: vec![],
        where_clause: vec![],
        ..decl.clone()
    }
}

pub(crate) fn monomorphise_type(ty: &Type, subst: &HashMap<String, i64>) -> Type {
    match ty {
        Type::ArrayNExpr(inner, ce) => {
            let n = eval_const_expr(&ce.0, subst).unwrap_or(0) as usize;
            Type::ArrayN(Box::new(monomorphise_type(inner, subst)), n)
        }
        Type::Array(inner) => Type::Array(Box::new(monomorphise_type(inner, subst))),
        Type::ArrayN(inner, n) => Type::ArrayN(Box::new(monomorphise_type(inner, subst)), *n),
        Type::LabeledArray(inner, axes) => {
            let new_axes = axes
                .iter()
                .map(|a| {
                    let new_size = a.size.as_ref().map(|ConstExpr(boxed)| {
                        let n = eval_const_expr(boxed, subst).unwrap_or(0);
                        ConstExpr(Box::new(Expr {
                            kind: ExprKind::Int(n),
                            line: 0,
                            col: 0,
                            len: 0,
                        }))
                    });
                    LabeledAxis {
                        label: a.label.clone(),
                        size: new_size,
                    }
                })
                .collect();
            Type::LabeledArray(Box::new(monomorphise_type(inner, subst)), new_axes)
        }
        other => other.clone(),
    }
}

pub(super) fn eval_const_expr(expr: &Expr, subst: &HashMap<String, i64>) -> Option<i64> {
    match &expr.kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Var(name) => subst.get(name).copied(),
        ExprKind::BinOp(op, l, r) => {
            let lv = eval_const_expr(l, subst)?;
            let rv = eval_const_expr(r, subst)?;
            match op {
                BinOp::Add => Some(lv + rv),
                BinOp::Sub => Some(lv - rv),
                BinOp::Mul => Some(lv * rv),
                BinOp::Div if rv != 0 => Some(lv / rv),
                BinOp::Rem if rv != 0 => Some(lv % rv),
                _ => None,
            }
        }
        ExprKind::UnaryOp(UnaryOp::Neg, inner) => eval_const_expr(inner, subst).map(|v| -v),
        _ => None,
    }
}

fn emit_build_rs(kernel_names: &[String]) -> String {
    let names_list: Vec<String> = kernel_names.iter().map(|n| format!("\"{n}\"")).collect();
    format!(
        r#"fn main() {{
    println!("cargo:rerun-if-changed=shaders/main.comp");
    let kernels: &[&str] = &[{names}];
    if kernels.is_empty() {{
        return;
    }}
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR");
    let src = std::fs::read_to_string("shaders/main.comp").expect("read shaders/main.comp");
    std::thread::scope(|s| {{
        let chunks = kernels.chunks((kernels.len() + 7) / 8);
        for chunk in chunks {{
            let src_ref = &src;
            let out_ref = &out_dir;
            s.spawn(move || {{
                let compiler = shaderc::Compiler::new().expect("shaderc::Compiler::new");
                for &k in chunk {{
                    let mut opts = shaderc::CompileOptions::new().unwrap();
                    opts.set_target_env(shaderc::TargetEnv::Vulkan, shaderc::EnvVersion::Vulkan1_2 as u32);
                    opts.set_optimization_level(shaderc::OptimizationLevel::Performance);
                    opts.add_macro_definition(&format!("KERNEL_{{k}}"), Some("1"));
                    let art = compiler.compile_into_spirv(
                        src_ref,
                        shaderc::ShaderKind::Compute,
                        "shaders/main.comp",
                        "main",
                        Some(&opts),
                    ).unwrap_or_else(|e| panic!("SPIR-V compile failed for kernel {{k}}: {{e}}"));
                    let out_path = std::path::Path::new(out_ref).join(format!("{{k}}.spv"));
                    std::fs::write(&out_path, art.as_binary_u8()).expect("write .spv");
                }}
            }});
        }}
    }});
}}
"#,
        names = names_list.join(", ")
    )
}

fn emit_cargo_toml(stem: &str, version: &str, needs_async_runtime: bool) -> String {
    let mut extra_deps = String::new();
    if needs_async_runtime {
        extra_deps.push_str("tokio = { version = \"1\", features = [\"full\"] }\n");
    }
    format!(
        r#"[package]
name = "{stem}"
version = "{version}"
edition = "2024"

[[bin]]
name = "{stem}"
path = "src/main.rs"

[dependencies]
ash = "0.38"
bytemuck = {{ version = "1", features = ["derive"] }}
half = {{ version = "2", features = ["bytemuck", "serde"] }}
{extra_deps}
[build-dependencies]
shaderc = "0.10"
"#,
        stem = stem,
        version = version,
        extra_deps = extra_deps,
    )
}
