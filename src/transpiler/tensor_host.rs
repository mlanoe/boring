//! Rewrites top-level whole-matrix tensor calls into ordinary private kernels.
//! This deliberately reuses the existing kernel constructor/dispatch/readback
//! machinery instead of teaching four host emitters another buffer protocol.
use crate::{ast::*, checker::tensor::TensorElement};
use std::collections::{HashMap, HashSet};

/// Output rows one Metal SIMD group computes in the native Q4_K single-token
/// (`m == 1`) schedule. The dispatch grid (`block = 256` = eight SIMD groups)
/// and the shader (`transpiler::metal::device`) both derive from this.
pub(crate) const Q4K_ROWS_PER_SIMDGROUP: usize = 2;

/// Output rows one Metal SIMD group computes in the native Q6_K single-token
/// schedule. Adjacent lanes alternate super-blocks and reuse their activation
/// register tile across both rows.
pub(crate) const Q6K_ROWS_PER_SIMDGROUP: usize = 2;

/// Output rows one Metal SIMD group computes in the native Q8_0 single-token
/// schedule. Four eight-lane partitions walk four packed blocks concurrently;
/// keeping four row accumulators amortizes each activation load across four
/// independent weight rows without excessive register pressure.
pub(crate) const Q8_ROWS_PER_SIMDGROUP: usize = 4;

#[derive(Clone, Debug)]
pub(crate) struct TensorLinearConfig {
    pub matrix_algorithm: Option<String>,
    pub decode_algorithm: Option<String>,
    pub prefill_algorithm: Option<String>,
    pub prefill_precision: Option<String>,
    pub decode_formats: HashMap<String, String>,
    pub prefill_formats: HashMap<String, String>,
    pub target_warp_width: usize,
    pub native_fixed_matrices: bool,
    pub native_dynamic_float_linear: bool,
    /// The native float kernel handles every shape in one launch (cuBLAS),
    /// so the dispatch needs no aligned-vs-scalar geometry split.
    pub single_launch_float_linear: bool,
    /// Opt-in (`prefill.precision = "half"` on CUDA): the tiled quantized prefill
    /// multiplies 64x64 output tiles with half-precision WMMA instead of scalar FMAs.
    pub cuda_half_wmma_prefill: bool,
    /// Metal: Q4_0/Q5_0/IQ4_NL prefill uses the backend's SIMD-group blocked kernel (a
    /// `__boring_metal_blocked_prefill_<format>()` marker the Metal device emitter expands).
    pub metal_blocked_prefill: bool,
    pub native_dynamic_q8_linear: bool,
    pub portable_tiled_dynamic_quantized_linear: bool,
    pub portable_tiled_dynamic_float_linear: bool,
    pub skip_fixed_host_calls: bool,
}

impl Default for TensorLinearConfig {
    fn default() -> Self {
        Self {
            matrix_algorithm: None,
            decode_algorithm: None,
            prefill_algorithm: None,
            prefill_precision: None,
            decode_formats: HashMap::new(),
            prefill_formats: HashMap::new(),
            target_warp_width: 32,
            native_fixed_matrices: false,
            native_dynamic_float_linear: false,
            single_launch_float_linear: false,
            cuda_half_wmma_prefill: false,
            metal_blocked_prefill: false,
            native_dynamic_q8_linear: false,
            portable_tiled_dynamic_quantized_linear: false,
            portable_tiled_dynamic_float_linear: false,
            skip_fixed_host_calls: false,
        }
    }
}

/// Formats the Metal blocked SIMD-group prefill supports (32-element blocks, or 256-element
/// K-quant superblocks walked one 32-wide K step at a time).
fn metal_blocked_format(config: &TensorLinearConfig, format: Option<&str>) -> bool {
    config.metal_blocked_prefill && !config.wants_portable(format)
        && matches!(format, Some("q4_0" | "q5_0" | "q4_1" | "q5_1" | "iq4_nl" | "q3_k" | "q2_k" | "f16" | "bf16"))
}

/// Blocked formats whose decode (`m == 1`) also has a Metal SIMD-group kernel: four output rows
/// per SIMD group with vector loads (32-element blocks: four lanes per block; Q3_K/Q2_K: eight
/// lanes per 256-element superblock).
fn metal_rows_decode_format(config: &TensorLinearConfig, format: Option<&str>) -> bool {
    metal_blocked_format(config, format)
}

fn fixed_geometry(spec: &Spec, config: &TensorLinearConfig) -> (usize, usize, usize) {
    if config.native_fixed_matrices
        && spec.element == TensorElement::Float32
        && spec.m.is_multiple_of(8)
        && spec.n.is_multiple_of(8)
        && spec.k.is_multiple_of(8)
    {
        (8, 8, 32)
    } else {
        (spec.m.clamp(1, 16), spec.n.clamp(1, 16), 256)
    }
}

fn fixed_kernel_prefix(spec: &Spec, config: &TensorLinearConfig) -> &'static str {
    if config.native_fixed_matrices
        && spec.element == TensorElement::Float32
        && spec.m.is_multiple_of(8)
        && spec.n.is_multiple_of(8)
        && spec.k.is_multiple_of(8)
    {
        "BoringTensorHostNative"
    } else {
        "BoringTensorHost"
    }
}

impl TensorLinearConfig {
    fn raw_algorithm(&self, format: Option<&str>, decode: bool) -> &str {
        let formats = if decode { &self.decode_formats } else { &self.prefill_formats };
        let fallback = if decode { &self.decode_algorithm } else { &self.prefill_algorithm };
        format.and_then(|name| formats.get(name)).or(fallback.as_ref()).map_or("auto", String::as_str)
    }

    /// `portable` only steers backend-specific kernels (see `wants_portable`); every generic
    /// schedule choice treats it as `auto`.
    fn algorithm(&self, format: Option<&str>, decode: bool) -> &str {
        match self.raw_algorithm(format, decode) {
            "portable" => "auto",
            other => other,
        }
    }

    /// `algorithm = "portable"` (either direction), or an explicit `warp`/`warp-broadcast` decode, keeps the generic Boring-synthesized kernels
    /// (shared-memory tiled prefill, warp decode) instead of a backend's hand-written SIMD-group
    /// kernels, so the older schedules stay selectable for comparison and regression checks.
    fn wants_portable(&self, format: Option<&str>) -> bool {
        // An explicit `warp` / `warp-broadcast` decode asks for that generic schedule by name.
        self.raw_algorithm(format, false) == "portable"
            || matches!(self.raw_algorithm(format, true), "portable" | "warp" | "warp-broadcast")
    }
}

pub(crate) struct Lowered {
    pub program: Program,
    pub errors: Vec<super::TranspileError>,
}

#[allow(dead_code)]
pub(crate) fn lower(program: &Program) -> Lowered {
    lower_with_config(program, &TensorLinearConfig::default())
}

pub(crate) fn lower_with_config(program: &Program, tensor_config: &TensorLinearConfig) -> Lowered {
    let mut types: HashMap<String, Type> = HashMap::new();
    let mut items = Vec::new();
    let mut kernels = Vec::new();
    let mut errors = Vec::new();
    let mut ordinal = 0usize;
    let mut used_kernel_names: HashSet<String> = program.items.iter().filter_map(|item| match item {
        Item::Kernel(kernel) => Some(kernel.name.clone()),
        _ => None,
    }).collect();
    let mut used_binding_names: HashSet<String> = program.items.iter().filter_map(|item| match item {
        Item::Let(binding) => Some(binding.name.clone()),
        _ => None,
    }).collect();

    for item in &program.items {
        if let Item::Let(binding) = item {
            if let Some(ty) = &binding.ty {
                types.insert(binding.name.clone(), ty.clone());
            }
            items.push(item.clone());
            continue;
        }
        if let Item::Fn(function) = item {
            let mut function = function.clone();
            if !function.throws && function.body.iter().any(stmt_uses_host_tensor) {
                errors.push(super::TranspileError::at_line(
                    "functions containing kernel.tensors host dispatch must declare throws",
                    function.line,
                ));
                items.push(Item::Fn(function));
                continue;
            }
            // Top-level typed bindings are visible inside the function (the transpiler
            // hoists them to module-scope statics); parameters shadow them.
            let mut function_types: HashMap<String, Type> = program.items.iter()
                .filter_map(|it| match it {
                    Item::Let(b) => b.ty.as_ref().map(|ty| (b.name.clone(), ty.clone())),
                    _ => None,
                })
                .collect();
            for param in &function.params {
                match &param.ty {
                    Some(ty) => { function_types.insert(param.name.clone(), ty.clone()); }
                    None => { function_types.remove(&param.name); }
                }
            }
            for stmt in &function.body {
                if let Stmt::Let(binding) = stmt {
                    used_binding_names.insert(binding.name.clone());
                }
            }
            function.body = lower_function_body(
                &function.body,
                &mut function_types,
                &mut kernels,
                &mut errors,
                &mut ordinal,
                &mut used_kernel_names,
                &mut used_binding_names,
                tensor_config,
            );
            items.push(Item::Fn(function));
            continue;
        }
        if let Item::Stmt(stmt) = item {
            if !matches!(stmt, Stmt::Expr(_)) {
                // Function bodies already lower a `for`/`if`/`while`/... wrapping a
                // host tensor call via this exact helper (see `lower_function_body`
                // above) -- top-level control flow around the same call used to hit
                // the generic "only as top-level statements" error below instead,
                // forcing any repeated/conditional dispatch (e.g. a benchmark loop)
                // to be wrapped in a throwaway function just to get the looping this
                // already supports one scope down. Trying the same lowering here
                // first closes that gap; `lower_control_flow_stmt` still returns
                // `None` (falling through to the error) for any statement kind it
                // doesn't specifically handle.
                if let Some(lowered) = lower_control_flow_stmt(
                    stmt, &types, &mut kernels, &mut errors, &mut ordinal,
                    &mut used_kernel_names, &mut used_binding_names, tensor_config,
                ) {
                    items.push(Item::Stmt(lowered));
                    continue;
                }
            }
        }
        let Item::Stmt(Stmt::Expr(call)) = item else {
            if !tensor_config.skip_fixed_host_calls && item_uses_host_tensor(item) {
                errors.push(super::TranspileError::at_line(
                    "kernel.tensors host calls in GPU builds are currently supported only as top-level statements",
                    item_line(item),
                ));
            }
            items.push(item.clone());
            continue;
        };
        let Some((method, names)) = (!tensor_config.skip_fixed_host_calls).then(|| host_call(call)).flatten() else {
            items.push(item.clone());
            continue;
        };
        let Some(spec) = resolve_spec(method, names, &types) else {
            errors.push(super::TranspileError::at_line(
                "unable to synthesize kernel.tensors host dispatch from the declared operand types",
                call.line,
            ));
            items.push(item.clone());
            continue;
        };
        let prefix = fixed_kernel_prefix(&spec, tensor_config);
        let (kernel_name, instance) = loop {
            let kernel_name = format!("{prefix}{ordinal}");
            let instance = format!("__boring_tensor_host_{ordinal}");
            ordinal += 1;
            if !used_kernel_names.contains(&kernel_name) && !used_binding_names.contains(&instance) {
                used_kernel_names.insert(kernel_name.clone());
                used_binding_names.insert(instance.clone());
                break (kernel_name, instance);
            }
        };
        match parse_kernel(&kernel_name, &spec, method, tensor_config) {
            Ok(kernel) => kernels.push(Item::Kernel(kernel)),
            Err(message) => {
                errors.push(super::TranspileError::at_line(message, call.line));
                items.push(item.clone());
                continue;
            }
        }
        match parse_replacement(&kernel_name, &instance, names, &spec, tensor_config) {
            Ok(replacement) => items.extend(replacement),
            Err(message) => {
                errors.push(super::TranspileError::at_line(message, call.line));
                items.push(item.clone());
            }
        }
    }
    kernels.extend(items);
    Lowered { program: Program { items: kernels }, errors }
}

#[allow(clippy::too_many_arguments)]
fn lower_function_body(
    body: &[Stmt],
    types: &mut HashMap<String, Type>,
    kernels: &mut Vec<Item>,
    errors: &mut Vec<super::TranspileError>,
    ordinal: &mut usize,
    used_kernel_names: &mut HashSet<String>,
    used_binding_names: &mut HashSet<String>,
    tensor_config: &TensorLinearConfig,
) -> Vec<Stmt> {
    let mut out = Vec::new();
    let mut index = 0usize;
    while index < body.len() {
        let stmt = &body[index];
        if let Stmt::Let(binding) = stmt {
            if let Some(ty) = &binding.ty {
                types.insert(binding.name.clone(), ty.clone());
            }
            out.push(stmt.clone());
            index += 1;
            continue;
        }
        if let Some(lowered) = lower_control_flow_stmt(
            stmt, types, kernels, errors, ordinal, used_kernel_names, used_binding_names, tensor_config,
        ) {
            out.push(lowered);
            index += 1;
            continue;
        }
        let Stmt::Expr(call) = stmt else {
            if stmt_uses_host_tensor(stmt) {
                errors.push(super::TranspileError::at_line(
                    "kernel.tensors host calls in GPU builds must be direct function-body statements, outside control flow",
                    stmt_line(stmt),
                ));
            }
            out.push(stmt.clone());
            index += 1;
            continue;
        };
        if let Some(dynamic) = dynamic_linear_call(call) {
            let Some(quals) = resolve_dynamic_quals(dynamic.operands, types) else {
                errors.push(super::TranspileError::at_line(
                    "unable to synthesize dynamic kernel.tensors.linear from the declared operand types",
                    call.line,
                ));
                out.push(stmt.clone());
                index += 1;
                continue;
            };
            let Some(element) = dynamic_element_type(&dynamic, types) else {
                errors.push(super::TranspileError::at_line(
                    "unable to resolve dynamic kernel.tensors.linear element type",
                    call.line,
                ));
                out.push(stmt.clone());
                index += 1;
                continue;
            };
            let weight_is_f16 = dynamic_weight_is_f16(dynamic.operands[1], dynamic.format, types);
            let has_byte_offset = dynamic.byte_offset.is_some();
            let native_packed = tensor_config.native_dynamic_q8_linear
                && element == TensorElement::Float32
                && matches!(dynamic.format, Some("q8_0" | "q4_k" | "q5_k" | "q6_k"))
                && matches!(tensor_config.algorithm(dynamic.format, false), "auto" | "native")
                && !(dynamic.format == Some("q8_0") && tensor_config.algorithm(dynamic.format, true) == "scalar")
                && !(dynamic.format == Some("q5_k") && tensor_config.algorithm(dynamic.format, true) == "scalar");
            let prefix = if tensor_config.native_dynamic_float_linear && dynamic.format.is_none()
                && element == TensorElement::Float32 {
                "BoringTensorDynamicFloatNative".to_string()
            } else if native_packed {
                let mixed_prefill = tensor_config.prefill_precision.as_deref() == Some("mixed");
                let half_prefill = mixed_prefill || tensor_config.prefill_precision.as_deref() == Some("half");
                let prefix = match dynamic.format {
                    Some("q4_k") if tensor_config.algorithm(dynamic.format, true) == "scalar" && half_prefill => "BoringTensorDynamicQ4KNativeScalarDecodeHalfPrefill",
                    Some("q6_k") if tensor_config.algorithm(dynamic.format, true) == "scalar" && half_prefill => "BoringTensorDynamicQ6KNativeScalarDecodeHalfPrefill",
                    Some("q4_k") if tensor_config.algorithm(dynamic.format, true) == "scalar" => "BoringTensorDynamicQ4KNativeScalarDecode",
                    Some("q6_k") if tensor_config.algorithm(dynamic.format, true) == "scalar" => "BoringTensorDynamicQ6KNativeScalarDecode",
                    Some("q5_k") if half_prefill => "BoringTensorDynamicQ5KNativeHalfPrefill",
                    Some("q5_k") => "BoringTensorDynamicQ5KNative",
                    Some("q4_k") if half_prefill => "BoringTensorDynamicQ4KNativeHalfPrefill",
                    Some("q6_k") if half_prefill => "BoringTensorDynamicQ6KNativeHalfPrefill",
                    Some("q4_k") => "BoringTensorDynamicQ4KNative",
                    Some("q6_k") => "BoringTensorDynamicQ6KNative",
                    Some("q8_0") if tensor_config.algorithm(dynamic.format, true) == "split-k" && half_prefill => "BoringTensorDynamicQ8NativeSplitKHalfPrefill",
                    Some("q8_0") if tensor_config.algorithm(dynamic.format, true) == "split-k" => "BoringTensorDynamicQ8NativeSplitK",
                    Some("q8_0") if tensor_config.algorithm(dynamic.format, true) == "rows" && half_prefill => "BoringTensorDynamicQ8NativeRowsHalfPrefill",
                    Some("q8_0") if tensor_config.algorithm(dynamic.format, true) == "rows" => "BoringTensorDynamicQ8NativeRows",
                    _ if half_prefill => "BoringTensorDynamicQ8NativeHalfPrefill",
                    _ => "BoringTensorDynamicQ8Native",
                };
                if mixed_prefill { prefix.replace("HalfPrefill", "MixedPrefill") } else { prefix.to_string() }
            } else {
                "BoringTensorHost".to_string()
            };
            let (kernel_name, instance) = allocate_names(ordinal, used_kernel_names, used_binding_names, &prefix);
            let split_native_q8 = native_packed && dynamic.format == Some("q8_0");
            let q8_entrypoints = if split_native_q8 {
                let decode_name = format!("{kernel_name}Decode");
                let prefill_name = format!("{kernel_name}Prefill");
                let decode_instance = format!("{instance}_decode");
                let prefill_instance = format!("{instance}_prefill");
                let mut failed = false;
                let mut parsed_kernels = Vec::new();
                for name in [&decode_name, &prefill_name] {
                    match parse_dynamic_linear_kernel_ext(name, quals.clone(), dynamic.bias.is_some(), dynamic.format, element, tensor_config, weight_is_f16, has_byte_offset) {
                        Ok(kernel) => parsed_kernels.push(Item::Kernel(kernel)),
                        Err(message) => {
                            errors.push(super::TranspileError::at_line(message, call.line));
                            failed = true;
                            break;
                        }
                    }
                }
                if failed {
                    out.push(stmt.clone());
                    index += 1;
                    continue;
                }
                kernels.extend(parsed_kernels);
                Some((decode_name, decode_instance, prefill_name, prefill_instance))
            } else {
                match parse_dynamic_linear_kernel_ext(&kernel_name, quals, dynamic.bias.is_some(), dynamic.format, element, tensor_config, weight_is_f16, has_byte_offset) {
                    Ok(kernel) => kernels.push(Item::Kernel(kernel)),
                    Err(message) => {
                        errors.push(super::TranspileError::at_line(message, call.line));
                        out.push(stmt.clone());
                        index += 1;
                        continue;
                    }
                }
                None
            };
            let q8_entrypoint_refs = q8_entrypoints.as_ref().map(|(dn, di, pn, pi)| {
                (dn.as_str(), di.as_str(), pn.as_str(), pi.as_str())
            });
            match parse_dynamic_replacement_stmts(&kernel_name, &instance, &dynamic, element, tensor_config, q8_entrypoint_refs, weight_is_f16) {
                Ok(mut replacement) => {
                    let returns_destination = body.get(index + 1).is_some_and(|next| {
                        matches!(next, Stmt::Expr(expr) if matches!(&expr.kind, ExprKind::Var(name) if name == dynamic.operands[2]))
                    });
                    if returns_destination && !split_native_q8 {
                        replacement.pop();
                        out.extend(replacement);
                        let next = match &body[index + 1] { Stmt::Expr(expr) => expr, _ => unreachable!() };
                        out.push(Stmt::Expr(Expr {
                            kind: ExprKind::Field(Box::new(Expr {
                                kind: ExprKind::Var(instance), line: next.line, col: next.col, len: next.len,
                            }), "c".into()),
                            line: next.line, col: next.col, len: next.len,
                        }));
                        index += 2;
                        continue;
                    }
                    out.extend(replacement);
                }
                Err(message) => {
                    errors.push(super::TranspileError::at_line(message, call.line));
                    out.push(stmt.clone());
                }
            }
            index += 1;
            continue;
        }
        if let Some(moe) = dynamic_moe_linear_call(call) {
            let Some(quals) = resolve_quals([moe.x, moe.w, moe.ids, moe.y], types) else {
                errors.push(super::TranspileError::at_line(
                    "unable to synthesize dynamic kernel.tensors.moe_linear from the declared operand types",
                    call.line,
                ));
                out.push(stmt.clone());
                index += 1;
                continue;
            };
            let Some(element) = element_type_of_name(moe.x, types) else {
                errors.push(super::TranspileError::at_line(
                    "unable to resolve dynamic kernel.tensors.moe_linear element type",
                    call.line,
                ));
                out.push(stmt.clone());
                index += 1;
                continue;
            };
            let Some(ids_type) = moe_ids_type_source(moe.ids, types) else {
                errors.push(super::TranspileError::at_line(
                    "moe_linear expert ids require an int or int32 array",
                    call.line,
                ));
                out.push(stmt.clone());
                index += 1;
                continue;
            };
            let weight_is_f16 = dynamic_weight_is_f16(moe.w, moe.format, types);
            let native_metal_moe = (tensor_config.native_dynamic_q8_linear || tensor_config.metal_blocked_prefill)
                && element == TensorElement::Float32
                && !tensor_config.wants_portable(moe.format)
                && (moe.format.is_some() || tensor_config.native_dynamic_float_linear);
            let prefix = if native_metal_moe { "BoringTensorMoeNative" } else { "BoringTensorMoeHost" };
            let (kernel_name, instance) = allocate_names(ordinal, used_kernel_names, used_binding_names, prefix);
            match parse_dynamic_moe_kernel(&kernel_name, quals, ids_type, moe.format, element, tensor_config, weight_is_f16, native_metal_moe) {
                Ok(kernel) => kernels.push(Item::Kernel(kernel)),
                Err(message) => {
                    errors.push(super::TranspileError::at_line(message, call.line));
                    out.push(stmt.clone());
                    index += 1;
                    continue;
                }
            }
            match parse_moe_replacement_stmts(&kernel_name, &instance, &moe, element, tensor_config, weight_is_f16, native_metal_moe) {
                Ok(mut replacement) => {
                    let returns_destination = body.get(index + 1).is_some_and(|next| {
                        matches!(next, Stmt::Expr(expr) if matches!(&expr.kind, ExprKind::Var(name) if name == moe.y))
                    });
                    if returns_destination {
                        replacement.pop();
                        out.extend(replacement);
                        let next = match &body[index + 1] { Stmt::Expr(expr) => expr, _ => unreachable!() };
                        out.push(Stmt::Expr(Expr {
                            kind: ExprKind::Field(Box::new(Expr {
                                kind: ExprKind::Var(instance), line: next.line, col: next.col, len: next.len,
                            }), "c".into()),
                            line: next.line, col: next.col, len: next.len,
                        }));
                        index += 2;
                        continue;
                    }
                    out.extend(replacement);
                }
                Err(message) => {
                    errors.push(super::TranspileError::at_line(message, call.line));
                    out.push(stmt.clone());
                }
            }
            index += 1;
            continue;
        }
        let Some((method, names)) = (!tensor_config.skip_fixed_host_calls).then(|| host_call(call)).flatten() else {
            out.push(stmt.clone());
            index += 1;
            continue;
        };
        let Some(spec) = resolve_spec(method, names, types) else {
            errors.push(super::TranspileError::at_line(
                "unable to synthesize kernel.tensors host dispatch from the declared operand types \
                 (inside a function, operands must be parameters, locals, or top-level typed array \
                 bindings declared with an explicit type)",
                call.line,
            ));
            out.push(stmt.clone());
            index += 1;
            continue;
        };
        let (kernel_name, instance) = allocate_names(
            ordinal, used_kernel_names, used_binding_names, fixed_kernel_prefix(&spec, tensor_config),
        );
        match parse_kernel(&kernel_name, &spec, method, tensor_config) {
            Ok(kernel) => kernels.push(Item::Kernel(kernel)),
            Err(message) => {
                errors.push(super::TranspileError::at_line(message, call.line));
                out.push(stmt.clone());
                index += 1;
                continue;
            }
        }
        match parse_replacement_stmts(&kernel_name, &instance, names, &spec, tensor_config) {
            Ok(mut replacement) => {
                let returns_destination = body.get(index + 1).is_some_and(|next| {
                    matches!(next, Stmt::Expr(expr) if matches!(&expr.kind, ExprKind::Var(name) if name == names[2]))
                });
                if returns_destination {
                    replacement.pop(); // Keep the kernel field resident until the function return.
                    out.extend(replacement);
                    let next = match &body[index + 1] { Stmt::Expr(expr) => expr, _ => unreachable!() };
                    out.push(Stmt::Expr(Expr {
                        kind: ExprKind::Field(Box::new(Expr {
                            kind: ExprKind::Var(instance.clone()),
                            line: next.line, col: next.col, len: next.len,
                        }), "c".into()),
                        line: next.line, col: next.col, len: next.len,
                    }));
                    index += 2;
                    continue;
                }
                out.extend(replacement);
            }
            Err(message) => {
                errors.push(super::TranspileError::at_line(message, call.line));
                out.push(stmt.clone());
            }
        }
        index += 1;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn lower_nested_body(
    body: &[Stmt],
    outer_types: &HashMap<String, Type>,
    kernels: &mut Vec<Item>,
    errors: &mut Vec<super::TranspileError>,
    ordinal: &mut usize,
    used_kernel_names: &mut HashSet<String>,
    used_binding_names: &mut HashSet<String>,
    tensor_config: &TensorLinearConfig,
) -> Vec<Stmt> {
    let mut nested_types = outer_types.clone();
    lower_function_body(
        body,
        &mut nested_types,
        kernels,
        errors,
        ordinal,
        used_kernel_names,
        used_binding_names,
        tensor_config,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_control_flow_stmt(
    stmt: &Stmt,
    types: &HashMap<String, Type>,
    kernels: &mut Vec<Item>,
    errors: &mut Vec<super::TranspileError>,
    ordinal: &mut usize,
    used_kernel_names: &mut HashSet<String>,
    used_binding_names: &mut HashSet<String>,
    tensor_config: &TensorLinearConfig,
) -> Option<Stmt> {
    let mut lower_body = |body: &[Stmt]| {
        lower_nested_body(body, types, kernels, errors, ordinal, used_kernel_names, used_binding_names, tensor_config)
    };
    Some(match stmt {
        Stmt::If(value) => {
            let mut value = value.clone();
            value.branches = value.branches.into_iter()
                .map(|(condition, body)| (condition, lower_body(&body)))
                .collect();
            value.else_body = value.else_body.map(|body| lower_body(&body));
            Stmt::If(value)
        }
        Stmt::While(value) => {
            let mut value = value.clone();
            value.body = lower_body(&value.body);
            Stmt::While(value)
        }
        Stmt::For(value) => {
            let mut value = value.clone();
            value.body = lower_body(&value.body);
            Stmt::For(value)
        }
        Stmt::Loop(value) => {
            let mut value = value.clone();
            value.body = lower_body(&value.body);
            Stmt::Loop(value)
        }
        Stmt::DoWhile(value) => {
            let mut value = value.clone();
            value.body = lower_body(&value.body);
            Stmt::DoWhile(value)
        }
        Stmt::IfLet(value) => {
            let mut value = value.clone();
            value.then_body = lower_body(&value.then_body);
            value.elif_branches = value.elif_branches.into_iter().map(|mut branch| {
                branch.body = lower_body(&branch.body);
                branch
            }).collect();
            value.else_body = value.else_body.map(|body| lower_body(&body));
            Stmt::IfLet(value)
        }
        Stmt::WhileLet(value) => {
            let mut value = value.clone();
            value.body = lower_body(&value.body);
            Stmt::WhileLet(value)
        }
        Stmt::Match(value) => {
            let mut value = value.clone();
            value.arms = value.arms.into_iter().map(|mut arm| {
                if let MatchBody::Block(body) = arm.body {
                    arm.body = MatchBody::Block(lower_body(&body));
                }
                arm
            }).collect();
            Stmt::Match(value)
        }
        Stmt::Try(value) => {
            let mut value = value.clone();
            value.body = lower_body(&value.body);
            value.catch_clauses = value.catch_clauses.into_iter().map(|mut clause| {
                clause.body = lower_body(&clause.body);
                clause
            }).collect();
            Stmt::Try(value)
        }
        _ => return None,
    })
}

struct DynamicLinearCall<'a> {
    operands: [&'a str; 3],
    bias: Option<&'a str>,
    m: String,
    n: String,
    k: String,
    format: Option<&'a str>,
    byte_offset: Option<Expr>,
}

struct DynamicMoeLinearCall<'a> {
    x: &'a str,
    w: &'a str,
    ids: &'a str,
    y: &'a str,
    m: String,
    n: String,
    k: String,
    count: String,
    format: Option<&'a str>,
    byte_offset: Option<Expr>,
}

fn dimension_source(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Var(name) => Some(name.clone()),
        ExprKind::Int(value) if *value > 0 => Some(value.to_string()),
        _ => None,
    }
}

fn dynamic_linear_call(expr: &Expr) -> Option<DynamicLinearCall<'_>> {
    let ExprKind::MethodCall(receiver, method, args) = &expr.kind else { return None };
    if method != "linear" { return None; }
    if !matches!(&receiver.kind, ExprKind::Field(gpu, ns)
        if ns == "tensor" && matches!(&gpu.kind, ExprKind::Var(name) if name == "gpu")) { return None; }
    let operand_count = args.iter().position(|arg| arg.label.is_some())?;
    if !matches!(operand_count, 3 | 4) { return None; }
    let raw: Vec<&str> = args[..operand_count].iter().map(|arg| match &arg.value.kind {
        ExprKind::Var(name) if arg.label.is_none() => Some(name.as_str()),
        _ => None,
    }).collect::<Option<_>>()?;
    let dim = |label: &str| args[operand_count..].iter().find(|arg| arg.label.as_deref() == Some(label))
        .and_then(|arg| dimension_source(&arg.value));
    let format = match args[operand_count..].iter().find(|arg| arg.label.as_deref() == Some("format")) {
        None => None,
        Some(arg) => match &arg.value.kind {
            ExprKind::Str(value) if crate::tensor_formats::quantized_linear_geometry(value).is_some() => Some(value.as_str()),
            _ => return None,
        },
    };
    let byte_offset = args[operand_count..].iter()
        .find(|arg| arg.label.as_deref() == Some("byte_offset"))
        .map(|arg| arg.value.clone());
    let (operands, bias) = if operand_count == 4 { ([raw[0], raw[1], raw[3]], Some(raw[2])) } else { ([raw[0], raw[1], raw[2]], None) };
    Some(DynamicLinearCall { operands, bias, m: dim("m")?, n: dim("n")?, k: dim("k")?, format, byte_offset })
}

fn dynamic_moe_linear_call(expr: &Expr) -> Option<DynamicMoeLinearCall<'_>> {
    let ExprKind::MethodCall(receiver, method, args) = &expr.kind else { return None };
    if method != "moe_linear" { return None; }
    if !matches!(&receiver.kind, ExprKind::Field(gpu, ns)
        if ns == "tensor" && matches!(&gpu.kind, ExprKind::Var(name) if name == "gpu")) { return None; }
    let operand_count = args.iter().position(|arg| arg.label.is_some())?;
    if operand_count != 4 { return None; }
    let raw: Vec<&str> = args[..operand_count].iter().map(|arg| match &arg.value.kind {
        ExprKind::Var(name) if arg.label.is_none() => Some(name.as_str()),
        _ => None,
    }).collect::<Option<_>>()?;
    let dim = |label: &str| args[operand_count..].iter().find(|arg| arg.label.as_deref() == Some(label))
        .and_then(|arg| dimension_source(&arg.value));
    let format = match args[operand_count..].iter().find(|arg| arg.label.as_deref() == Some("format")) {
        None => None,
        Some(arg) => match &arg.value.kind {
            ExprKind::Str(value) if crate::tensor_formats::quantized_linear_geometry(value).is_some() => Some(value.as_str()),
            _ => return None,
        },
    };
    let byte_offset = args[operand_count..].iter()
        .find(|arg| arg.label.as_deref() == Some("byte_offset"))
        .map(|arg| arg.value.clone());
    Some(DynamicMoeLinearCall {
        x: raw[0], w: raw[1], ids: raw[2], y: raw[3],
        m: dim("m")?, n: dim("n")?, k: dim("k")?, count: dim("count")?,
        format, byte_offset,
    })
}

fn resolve_quals<const N: usize>(names: [&str; N], types: &HashMap<String, Type>) -> Option<[GpuQual; N]> {
    names.map(|name| {
        let mut ty = types.get(name)?;
        while let Type::Mut(inner) = ty { ty = inner; }
        let Type::Qualified(_, owner) = ty else { return None };
        match owner {
            OwnerQual::GpuGlobal => Some(GpuQual::Global),
            OwnerQual::GpuUnified => Some(GpuQual::Unified),
            _ => None,
        }
    }).into_iter().collect::<Option<Vec<_>>>()?.try_into().ok()
}

fn resolve_dynamic_quals(names: [&str; 3], types: &HashMap<String, Type>) -> Option<[GpuQual; 3]> {
    resolve_quals(names, types)
}

fn element_type_of_name(name: &str, types: &HashMap<String, Type>) -> Option<TensorElement> {
    let mut ty = types.get(name)?;
    while let Type::Mut(inner) | Type::Qualified(inner, _) = ty { ty = inner; }
    match ty {
        Type::Array(element) | Type::LabeledArray(element, _) => TensorElement::from_type(element),
        _ => None,
    }
}

fn dynamic_element_type(call: &DynamicLinearCall<'_>, types: &HashMap<String, Type>) -> Option<TensorElement> {
    element_type_of_name(call.operands[0], types)
}

fn dynamic_weight_is_f16(weight_name: &str, format: Option<&str>, types: &HashMap<String, Type>) -> bool {
    format == Some("f16") && element_type_of_name(weight_name, types) == Some(TensorElement::Float16)
}

fn moe_ids_type_source(ids_name: &str, types: &HashMap<String, Type>) -> Option<&'static str> {
    let mut ty = types.get(ids_name)?;
    while let Type::Mut(inner) | Type::Qualified(inner, _) = ty { ty = inner; }
    let elem = match ty {
        Type::Array(element) | Type::LabeledArray(element, _) => element.without_mut(),
        _ => return None,
    };
    match elem {
        Type::Int32 => Some("int32"),
        Type::Int64 => Some("int64"),
        Type::Int => Some("int"),
        Type::Named(n) => match n.as_str() {
            "int32" | "i32" => Some("int32"),
            "int64" | "i64" => Some("int64"),
            "int" | "isize" => Some("int"),
            _ => None,
        },
        _ => None,
    }
}

fn allocate_names(
    ordinal: &mut usize,
    used_kernel_names: &mut HashSet<String>,
    used_binding_names: &mut HashSet<String>,
    kernel_prefix: &str,
) -> (String, String) {
    loop {
        let kernel_name = format!("{}{}", kernel_prefix, *ordinal);
        let instance = format!("__boring_tensor_host_{}", *ordinal);
        *ordinal += 1;
        if !used_kernel_names.contains(&kernel_name) && !used_binding_names.contains(&instance) {
            used_kernel_names.insert(kernel_name.clone());
            used_binding_names.insert(instance.clone());
            return (kernel_name, instance);
        }
    }
}

#[derive(Clone)]
struct Spec {
    m: usize,
    n: usize,
    k: usize,
    quals: [GpuQual; 3],
    transpose_b: bool,
    element: TensorElement,
}

fn resolve_spec(method: &str, names: [&str; 3], types: &HashMap<String, Type>) -> Option<Spec> {
    if !matches!(method, "matmul" | "mma" | "linear") { return None; }
    let mut shapes = Vec::new();
    let mut quals = Vec::new();
    let mut element = None;
    for name in names {
        let mut ty = types.get(name)?;
        while let Type::Mut(inner) = ty { ty = inner; }
        let Type::Qualified(inner, owner) = ty else { return None };
        quals.push(match owner {
            OwnerQual::GpuGlobal => GpuQual::Global,
            OwnerQual::GpuUnified => GpuQual::Unified,
            _ => return None,
        });
        let Type::LabeledArray(operand_element, axes) = inner.without_mut() else { return None };
        let operand_element = TensorElement::from_type(operand_element)?;
        if element.is_some() && element != Some(operand_element) { return None; }
        element = Some(operand_element);
        if axes.len() != 2 { return None; }
        let extent = |i: usize| match &axes[i].size.as_ref()?.0.kind {
            ExprKind::Int(value) => usize::try_from(*value).ok(),
            _ => None,
        };
        shapes.push([extent(0)?, extent(1)?]);
    }
    let (k, m) = (shapes[0][0], shapes[0][1]);
    let transpose_b = method == "linear";
    let n = if transpose_b { shapes[1][1] } else { shapes[1][0] };
    let right_k = if transpose_b { shapes[1][0] } else { shapes[1][1] };
    if right_k != k || shapes[2] != [n, m] { return None; }
    Some(Spec { m, n, k, quals: quals.try_into().ok()?, transpose_b, element: element? })
}

fn qual_source(qual: &GpuQual) -> &'static str {
    match qual {
        GpuQual::Global => "global",
        GpuQual::Unified => "unified",
        _ => unreachable!(),
    }
}

fn parse_kernel(name: &str, spec: &Spec, method: &str, config: &TensorLinearConfig) -> Result<KernelDecl, String> {
    let (tile_rows, tile_cols, _) = fixed_geometry(spec, config);
    let tile_method = match method {
        "mma" => "mmaTile",
        "linear" => "linearTile",
        _ => "matmulTile",
    };
    let b_axes = if spec.transpose_b {
        format!("k = {}, n = {}", spec.k, spec.n)
    } else {
        format!("n = {}, k = {}", spec.n, spec.k)
    };
    let scalar_type = match spec.element {
        TensorElement::Float16 => "float16",
        TensorElement::Float32 => "float32",
    };
    let source = format!(
        "kernel {name}:\n    let [{scalar_type}, k = {k}, m = {m}]'{qa} a\n    let [{scalar_type}, {b_axes}]'{qb} b\n    mut [{scalar_type}, n = {n}, m = {m}]'{qc} c\n    init([{scalar_type}, k = {k}, m = {m}]'{qa} input_a, [{scalar_type}, {b_axes}]'{qb} input_b, [{scalar_type}, n = {n}, m = {m}]'{qc} input_c):\n        a = input_a\n        b = input_b\n        c = input_c\n    def ():\n        let row = .block.y * {tile_rows}\n        let col = .block.x * {tile_cols}\n        kernel.tensors.{tile_method}(a, b, c, row = row, col = col, rows = {tile_rows}, cols = {tile_cols})\n",
        k = spec.k, m = spec.m, n = spec.n,
        qa = qual_source(&spec.quals[0]), qb = qual_source(&spec.quals[1]), qc = qual_source(&spec.quals[2]),
    );
    let parsed = crate::parser::parse(crate::lexer::lex(&source).map_err(|e| format!("tensor kernel lex error: {e:?}"))?)
        .map_err(|e| format!("tensor kernel parse error: {}", e.msg()))?;
    match parsed.items.into_iter().next() {
        Some(Item::Kernel(kernel)) => Ok(kernel),
        _ => Err("tensor kernel synthesis produced no kernel".into()),
    }
}

/// Boring source decoding the f16 at byte `blockByte + 2` into `dMin` (Q4_1/Q5_1's `m`).
const F16_MIN_DECODE: &str = "                let minBits = int(b[blockByte + 2]) | (int(b[blockByte + 3]) << 8)\n                let minSign = (minBits >> 15) & 1\n                let minExponent = (minBits >> 10) & 0x1F\n                let minFraction = minBits & 0x3FF\n                var float32 dMin = 0.0\n                if minExponent == 0:\n                    dMin = (minFraction as float32) / 16777216.0\n                else:\n                    dMin = (1.0 + (minFraction as float32) / 1024.0) * (((minExponent - 15) as float32).exp2())\n                if minSign == 1:\n                    dMin = 0.0 - dMin\n";

fn build_quantized_product(
    quantized_format: Option<&str>,
    weight_is_f16: bool,
    element: TensorElement,
    block_byte_prefix: &str,
    elem_offset_prefix: &str,
    flat_row_expr: &str,
    act_row_expr: &str,
) -> String {
    let geometry = quantized_format.and_then(crate::tensor_formats::quantized_linear_geometry);
    let block_bytes = geometry.map_or(0, |geometry| geometry.block_bytes);
    let block_elements = geometry.map_or(32, |geometry| geometry.block_elements);
    let scale_offset = geometry.map_or(0, |geometry| geometry.scale_offset);
    if weight_is_f16 {
        return format!(
            "                sum += {act_row_expr} * (b[{elem_offset_prefix}{flat_row_expr} + inner] as float32)\n"
        );
    }
    let Some(fmt) = quantized_format else {
        if element == TensorElement::Float16 {
            return format!(
                "                sum += ({act_row_expr} as float32) * (b[{elem_offset_prefix}{flat_row_expr} + inner] as float32)\n"
            );
        }
        return format!(
            "                sum += {act_row_expr} * b[{elem_offset_prefix}{flat_row_expr} + inner]\n"
        );
    };
    let quantized_value_base: &str = match fmt {
        "q8_0" => "                let raw = int(b[blockByte + 2 + flat % 32])\n                let quantized = if raw > 127: raw - 256 else: raw\n",
        "q5_0" => "                let position = flat % 32\n                let qh = int(b[blockByte + 2]) | (int(b[blockByte + 3]) << 8) | (int(b[blockByte + 4]) << 16) | (int(b[blockByte + 5]) << 24)\n                let packed = int(b[blockByte + 6 + position % 16])\n                let nibble = if position < 16: packed & 0xF else: (packed >> 4) & 0xF\n                let high = (qh >> (position as uint32)) & 1\n                let quantized = (nibble | (high << 4)) - 16\n",
        "q4_0" => "                let position = flat % 32\n                let packed = int(b[blockByte + 2 + position % 16])\n                let nibble = if position < 16: packed & 0xF else: (packed >> 4) & 0xF\n                let quantized = nibble - 8\n",
        "iq4_nl" => "                let position = flat % 32\n                let packed = int(b[blockByte + 2 + position % 16])\n                let nibble = if position < 16: packed & 0xF else: (packed >> 4) & 0xF\n                let quantized = if nibble == 0: -127 elif nibble == 1: -104 elif nibble == 2: -83 elif nibble == 3: -65 elif nibble == 4: -49 elif nibble == 5: -35 elif nibble == 6: -22 elif nibble == 7: -10 elif nibble == 8: 1 elif nibble == 9: 13 elif nibble == 10: 25 elif nibble == 11: 38 elif nibble == 12: 53 elif nibble == 13: 69 elif nibble == 14: 89 else: 113\n",
        "q6_k" => "                let position = flat % 256\n                let iteration = position / 128\n                let within = position % 128\n                let group = within / 32\n                let lane = within % 32\n                let half = lane / 16\n                let qlBase = blockByte + iteration * 64\n                let qhBase = blockByte + 128 + iteration * 32\n                let scaleBase = blockByte + 192 + iteration * 8\n                let low0 = int(b[qlBase + lane])\n                let low32 = int(b[qlBase + lane + 32])\n                let nibble = if group == 0: low0 & 0xF elif group == 1: low32 & 0xF elif group == 2: (low0 >> 4) & 0xF else: (low32 >> 4) & 0xF\n                let highByte = int(b[qhBase + lane])\n                let high = (highByte >> ((group * 2) as uint32)) & 3\n                let scaleRaw = int(b[scaleBase + half + group * 2])\n                let subScale = if scaleRaw > 127: scaleRaw - 256 else: scaleRaw\n                let quantized = subScale * ((nibble | (high << 4)) - 32)\n",
        "q3_k" => "                let position = flat % 256\n                let outer = position / 128\n                let remainder = position % 128\n                let group = remainder / 32\n                let within32 = remainder % 32\n                let sub = within32 / 16\n                let lane = within32 % 16\n                let scaleIndex = outer * 8 + group * 2 + sub\n                let scaleWord = scaleIndex / 4\n                let scaleLane = scaleIndex % 4\n                let scaleByte = int(b[blockByte + 96 + (scaleWord % 2) * 4 + scaleLane])\n                let scaleLow = if scaleWord < 2: scaleByte & 0xF else: (scaleByte >> 4) & 0xF\n                let scaleHigh = (int(b[blockByte + 104 + scaleLane]) >> ((scaleWord * 2) as uint32)) & 3\n                let subScale = (scaleLow | (scaleHigh << 4)) - 32\n                let packed = int(b[blockByte + 32 + outer * 32 + sub * 16 + lane])\n                let q = (packed >> ((group * 2) as uint32)) & 3\n                let highMask = int(b[blockByte + sub * 16 + lane]) & ((1 as int) << ((outer * 4 + group) as uint32))\n                let highOffset = if highMask == 0: 4 else: 0\n                let quantized = subScale * (q - highOffset)\n",
        "q2_k" => "                let position = flat % 256\n                let outer = position / 128\n                let remainder = position % 128\n                let group = remainder / 32\n                let within32 = remainder % 32\n                let sub = within32 / 16\n                let lane = within32 % 16\n                let scaleByte = int(b[blockByte + outer * 8 + group * 2 + sub])\n                let packed = int(b[blockByte + 16 + outer * 32 + sub * 16 + lane])\n                let q = (packed >> ((group * 2) as uint32)) & 3\n                let minBits = int(b[blockByte + 82]) | (int(b[blockByte + 83]) << 8)\n                let minSign = (minBits >> 15) & 1\n                let minExponent = (minBits >> 10) & 0x1F\n                let minFraction = minBits & 0x3FF\n                var float32 dMin = 0.0\n                if minExponent == 0:\n                    dMin = (minFraction as float32) / 16777216.0\n                else:\n                    dMin = (1.0 + (minFraction as float32) / 1024.0) * (((minExponent - 15) as float32).exp2())\n                if minSign == 1:\n                    dMin = 0.0 - dMin\n                minimum = dMin * ((scaleByte >> 4) as float32)\n                let quantized = (scaleByte & 0xF) * q\n",
        "f16" => "                let quantized = 1\n",
        "bf16" => "                let bits = int(b[blockByte]) | (int(b[blockByte + 1]) << 8)\n                let bfExponent = (bits >> 7) & 0xFF\n                let bfFraction = bits & 0x7F\n                if bfExponent == 0:\n                    scale = (bfFraction as float32) / 128.0 * 1.17549435e-38\n                elif bfExponent == 0xFF:\n                    scale = if bfFraction == 0: (1.0 as float32) / ((bfExponent - 255) as float32) else: (0.0 as float32) / ((bfExponent - 255) as float32)\n                else:\n                    scale = (1.0 + (bfFraction as float32) / 128.0) * (((bfExponent - 127) as float32).exp2())\n                if (bits >> 15) == 1:\n                    scale = 0.0 - scale\n                let quantized = 1\n",
        "q4_1" => "                let position = flat % 32\n                let packed = int(b[blockByte + 4 + position % 16])\n                let nibble = if position < 16: packed & 0xF else: (packed >> 4) & 0xF\n__F16_MIN__                minimum = 0.0 - dMin\n                let quantized = nibble\n",
        "q5_1" => "                let position = flat % 32\n                let qh = int(b[blockByte + 4]) | (int(b[blockByte + 5]) << 8) | (int(b[blockByte + 6]) << 16) | (int(b[blockByte + 7]) << 24)\n                let packed = int(b[blockByte + 8 + position % 16])\n                let nibble = if position < 16: packed & 0xF else: (packed >> 4) & 0xF\n                let high = (qh >> (position as uint32)) & 1\n__F16_MIN__                minimum = 0.0 - dMin\n                let quantized = nibble | (high << 4)\n",
        _ => "                let position = flat % 256\n                let chunk = position / 64\n                let within = position % 64\n                let half = within / 32\n                let lane = within % 32\n                let subblock = chunk * 2 + half\n                let scalesBase = blockByte + 4\n                let subScale = if subblock < 4: int(b[scalesBase + subblock]) & 63 else: (int(b[scalesBase + subblock + 4]) & 0xF) | ((int(b[scalesBase + subblock - 4]) >> 6) << 4)\n                let subMin = if subblock < 4: int(b[scalesBase + subblock + 4]) & 63 else: (int(b[scalesBase + subblock + 4]) >> 4) | ((int(b[scalesBase + subblock]) >> 6) << 4)\n                let packed = int(b[blockByte + 16 + chunk * 32 + lane])\n                let nibble = if half == 0: packed & 0xF else: (packed >> 4) & 0xF\n                let minBits = int(b[blockByte + 2]) | (int(b[blockByte + 3]) << 8)\n                let minSign = (minBits >> 15) & 1\n                let minExponent = (minBits >> 10) & 0x1F\n                let minFraction = minBits & 0x3FF\n                var float32 dMin = 0.0\n                if minExponent == 0:\n                    dMin = (minFraction as float32) / 16777216.0\n                else:\n                    dMin = (1.0 + (minFraction as float32) / 1024.0) * (((minExponent - 15) as float32).exp2())\n                if minSign == 1:\n                    dMin = 0.0 - dMin\n                minimum = dMin * (subMin as float32)\n                let quantized = subScale * nibble\n",
    };
    let quantized_value = if fmt == "q5_k" {
        // Q5_K = Q4_K's scale/min packing plus a 32-byte high-bit plane (offset 16); the
        // 4-bit quants move from offset 16 to 48. Bit `2*chunk + half` of `qh[lane]` is bit 4.
        quantized_value_base.replace(
            "                let packed = int(b[blockByte + 16 + chunk * 32 + lane])\n                let nibble = if half == 0: packed & 0xF else: (packed >> 4) & 0xF\n",
            "                let packedLow = int(b[blockByte + 48 + chunk * 32 + lane])\n                let lowNibble = if half == 0: packedLow & 0xF else: (packedLow >> 4) & 0xF\n                let highBit = (int(b[blockByte + 16 + lane]) >> ((chunk * 2 + half) as uint32)) & 1\n                let nibble = lowNibble | (highBit << 4)\n",
        )
    } else {
        quantized_value_base.to_string()
    }.replace("__F16_MIN__", F16_MIN_DECODE);
    let raw_block_byte_expr = if matches!(fmt, "f16" | "bf16") { "flat * 2".to_string() } else { format!("(flat / {block_elements}) * {block_bytes}") };
    format!("                let flat = {flat_row_expr} + inner\n                let blockByte = {block_byte_prefix}{raw_block_byte_expr}\n                let scaleOffset = blockByte + {scale_offset}\n                let scaleBits = int(b[scaleOffset]) | (int(b[scaleOffset + 1]) << 8)\n                let sign = (scaleBits >> 15) & 1\n                let exponent = (scaleBits >> 10) & 0x1F\n                let fraction = scaleBits & 0x3FF\n                var float32 scale = 0.0\n                if exponent == 0:\n                    scale = (fraction as float32) / 16777216.0\n                elif exponent == 0x1F:\n                    scale = if fraction == 0: (1.0 as float32) / ((exponent - 31) as float32) else: (0.0 as float32) / ((exponent - 31) as float32)\n                else:\n                    scale = (1.0 + (fraction as float32) / 1024.0) * (((exponent - 15) as float32).exp2())\n                if sign == 1:\n                    scale = 0.0 - scale\n                var float32 minimum = 0.0\n{quantized_value}                sum += {act_row_expr} * ((quantized as float32) * scale - minimum)\n")
}

#[cfg(test)]
fn parse_dynamic_linear_kernel(name: &str, quals: [GpuQual; 3], has_bias: bool, quantized_format: Option<&str>, element: TensorElement, tensor_config: &TensorLinearConfig) -> Result<KernelDecl, String> {
    parse_dynamic_linear_kernel_ext(name, quals, has_bias, quantized_format, element, tensor_config, false, false)
}

#[allow(clippy::too_many_arguments)]
fn parse_dynamic_linear_kernel_ext(
    name: &str,
    quals: [GpuQual; 3],
    has_bias: bool,
    quantized_format: Option<&str>,
    element: TensorElement,
    tensor_config: &TensorLinearConfig,
    weight_is_f16: bool,
    has_byte_offset: bool,
) -> Result<KernelDecl, String> {
    let scalar_type = if element == TensorElement::Float16 { "float16" } else { "float32" };
    let bias_field = if has_bias { format!("    let [{scalar_type}]'global bias\n") } else { String::new() };
    let bias_param = if has_bias { format!(", [{scalar_type}]'global input_bias") } else { String::new() };
    let bias_assign = if has_bias { "        bias = input_bias\n" } else { "" };
    let initial = if has_bias && element == TensorElement::Float16 { "bias[col] as float32" } else if has_bias { "bias[col]" } else { "0.0" };
    let weight_type = if weight_is_f16 { "float16" } else if quantized_format.is_some() { "uint8" } else { scalar_type };
    let offset_field = if has_byte_offset { "    let int byte_offset\n" } else { "" };
    let offset_param = if has_byte_offset { ", int input_byte_offset" } else { "" };
    let offset_assign = if has_byte_offset { "        byte_offset = input_byte_offset\n" } else { "" };
    let elem_bytes = if weight_is_f16 || element == TensorElement::Float16 { 2 } else { 4 };
    let block_byte_prefix = if has_byte_offset { "byte_offset + " } else { "" };
    let elem_offset_prefix = if has_byte_offset { format!("byte_offset / {elem_bytes} + ") } else { String::new() };
    let product = build_quantized_product(
        quantized_format, weight_is_f16, element,
        block_byte_prefix, &elem_offset_prefix, "col * k", "a[row * k + inner]",
    );
    let warp_product = format!("        {}", product.replace("\n                ", "\n                        "));
    let nested_scalar_product = format!("    {}", product.replace("\n                ", "\n                    "));
    let q8_decode_algorithm = tensor_config.algorithm(Some("q8_0"), true);
    let q5_decode_algorithm = tensor_config.algorithm(Some("q5_0"), true);
    let q4_decode_algorithm = tensor_config.algorithm(Some("q4_0"), true);
    let iq4_decode_algorithm = tensor_config.algorithm(Some("iq4_nl"), true);
    let decode_algorithm = tensor_config.algorithm(quantized_format, true);
    // A native packed kernel (Metal Q8_0/Q4_K/Q6_K) gets its body from the backend, so it
    // must not also declare the portable shared tiles.
    let native_packed_kernel = tensor_config.native_dynamic_q8_linear
        && matches!(quantized_format, Some("q8_0" | "q4_k" | "q5_k" | "q6_k"))
        && matches!(tensor_config.algorithm(quantized_format, false), "auto" | "native")
        && !(quantized_format == Some("q8_0") && decode_algorithm == "scalar")
        && !(quantized_format == Some("q5_k") && decode_algorithm == "scalar");
    let portable_tiled_enabled = if quantized_format.is_some() {
        tensor_config.portable_tiled_dynamic_quantized_linear
    } else {
        tensor_config.portable_tiled_dynamic_float_linear || tensor_config.portable_tiled_dynamic_quantized_linear
    };
    let portable_tiled = portable_tiled_enabled
        && !native_packed_kernel
        && matches!(tensor_config.algorithm(quantized_format, false), "auto" | "native")
        && matches!(decode_algorithm, "auto" | "warp" | "warp-broadcast");
    let warp_decode = match quantized_format {
        Some("q8_0" | "q6_k" | "q5_k" | "q4_k" | "q3_k" | "q2_k" | "q5_1" | "q4_1" | "f16" | "bf16") | None => {
            matches!(decode_algorithm, "auto" | "warp" | "warp-broadcast")
        }
        _ => false,
    };
    let _ = (q4_decode_algorithm, iq4_decode_algorithm);
    let q8_scale_lane = if tensor_config.target_warp_width == 32 {
        "0"
    } else {
        "(lane >> 5) << 5"
    };
    let q8_scale_inner_guard = if tensor_config.target_warp_width == 32 {
        ""
    } else {
        " and inner < k"
    };
    let mut body = if quantized_format == Some("q8_0") && matches!(q8_decode_algorithm, "auto" | "warp-broadcast") {
        let bias0 = if has_bias { "bias[col0]" } else { "(0.0 as float32)" };
        let bias1 = if has_bias { "bias[col1]" } else { "(0.0 as float32)" };
        let lds_load = "";
        let lds_barrier_end = "";
        let act_expr = "let a0 = a[inner]\n                        let a1 = a[inner + 1]\n                        let a2 = a[inner + 2]\n                        let a3 = a[inner + 3]";
        format!(
            "        if m == 1 and .warp.size == 32:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let col0 = (blockIndex * warpsPerBlock + warpInBlock) * 2\n            let col1 = col0 + 1\n            var float32 sum0 = 0.0\n            var float32 sum1 = 0.0\n            let grp = lane >> 3\n            let sub = lane & 7\n            let scaleLane = grp << 3\n            var int base = 0\n            while base < k:\n{lds_load}                if col0 < n:\n                    let inner = base + (grp << 5) + (sub << 2)\n                    if inner < k:\n                        {act_expr}\n                        let blockByte0 = {block_byte_prefix}((col0 * k + inner) >> 5) * 34\n                        var float32 scale0 = 0.0\n                        if sub == 0:\n                            let scaleBits = int32(b[blockByte0]) | (int32(b[blockByte0 + 1]) << 8)\n                            let sign = (scaleBits >> 15) & 1\n                            let exponent = (scaleBits >> 10) & 0x1F\n                            let fraction = scaleBits & 0x3FF\n                            if exponent == 0:\n                                scale0 = (fraction as float32) / (16777216.0 as float32)\n                            elif exponent == 0x1F:\n                                scale0 = if fraction == 0: (1.0 as float32) / ((exponent - 31) as float32) else: (0.0 as float32) / ((exponent - 31) as float32)\n                            else:\n                                scale0 = ((1.0 as float32) + (fraction as float32) / (1024.0 as float32)) * (((exponent - 15) as float32).exp2())\n                            if sign == 1:\n                                scale0 = (0.0 as float32) - scale0\n                        scale0 = .warp.shuffle(scale0, scaleLane)\n                        let qb0 = blockByte0 + 2 + (sub << 2)\n                        let qw0 = int32(b[qb0]) | (int32(b[qb0 + 1]) << 8) | (int32(b[qb0 + 2]) << 16) | (int32(b[qb0 + 3]) << 24)\n                        let q00 = (qw0 << 24) >> 24\n                        let q01 = (qw0 << 16) >> 24\n                        let q02 = (qw0 << 8) >> 24\n                        let q03 = qw0 >> 24\n                        sum0 += (a0 * (q00 as float32) + a1 * (q01 as float32) + a2 * (q02 as float32) + a3 * (q03 as float32)) * scale0\n                        if col1 < n:\n                            let blockByte1 = {block_byte_prefix}((col1 * k + inner) >> 5) * 34\n                            var float32 scale1 = 0.0\n                            if sub == 0:\n                                let scaleBits = int32(b[blockByte1]) | (int32(b[blockByte1 + 1]) << 8)\n                                let sign = (scaleBits >> 15) & 1\n                                let exponent = (scaleBits >> 10) & 0x1F\n                                let fraction = scaleBits & 0x3FF\n                                if exponent == 0:\n                                    scale1 = (fraction as float32) / (16777216.0 as float32)\n                                elif exponent == 0x1F:\n                                    scale1 = if fraction == 0: (1.0 as float32) / ((exponent - 31) as float32) else: (0.0 as float32) / ((exponent - 31) as float32)\n                                else:\n                                    scale1 = ((1.0 as float32) + (fraction as float32) / (1024.0 as float32)) * (((exponent - 15) as float32).exp2())\n                                if sign == 1:\n                                    scale1 = (0.0 as float32) - scale1\n                            scale1 = .warp.shuffle(scale1, scaleLane)\n                            let qb1 = blockByte1 + 2 + (sub << 2)\n                            let qw1 = int32(b[qb1]) | (int32(b[qb1 + 1]) << 8) | (int32(b[qb1 + 2]) << 16) | (int32(b[qb1 + 3]) << 24)\n                            let q10 = (qw1 << 24) >> 24\n                            let q11 = (qw1 << 16) >> 24\n                            let q12 = (qw1 << 8) >> 24\n                            let q13 = qw1 >> 24\n                            sum1 += (a0 * (q10 as float32) + a1 * (q11 as float32) + a2 * (q12 as float32) + a3 * (q13 as float32)) * scale1\n{lds_barrier_end}                base += 128\n            if col0 < n:\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum0 += .warp.shuffleXor(sum0, offset)\n                    sum1 += .warp.shuffleXor(sum1, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col0] = sum0 + {bias0}\n                    if col1 < n:\n                        c[col1] = sum1 + {bias1}\n        elif m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let baseCol = (blockIndex * warpsPerBlock + warpInBlock) * 4\n            for r in 0..<4:\n                let col = baseCol + r\n                if col < n:\n                    var float32 sum = 0.0\n                    var int base = 0\n                    while base < k:\n                        let inner = base + lane\n                        let scaleLane = (lane >> 5) << 5\n                        let flat = col * k + inner\n                        let blockByte = {block_byte_prefix}(flat >> 5) * 34\n                        var float32 scale = 0.0\n                        if lane == scaleLane and inner < k:\n                            let scaleBits = int(b[blockByte]) | (int(b[blockByte + 1]) << 8)\n                            let sign = (scaleBits >> 15) & 1\n                            let exponent = (scaleBits >> 10) & 0x1F\n                            let fraction = scaleBits & 0x3FF\n                            if exponent == 0:\n                                scale = (fraction as float32) / 16777216.0\n                            elif exponent == 0x1F:\n                                scale = if fraction == 0: (1.0 as float32) / ((exponent - 31) as float32) else: (0.0 as float32) / ((exponent - 31) as float32)\n                            else:\n                                scale = (1.0 + (fraction as float32) / 1024.0) * (((exponent - 15) as float32).exp2())\n                            if sign == 1:\n                                scale = 0.0 - scale\n                        scale = .warp.shuffle(scale, scaleLane)\n                        if inner < k:\n                            let raw = int(b[blockByte + 2 + (flat & 31)])\n                            let quantized = if raw > 127: raw - 256 else: raw\n                            sum += a[inner] * ((quantized as float32) * scale)\n                        base += warpLen\n                    var int offset = warpLen / 2\n                    while offset > 0:\n                        sum += .warp.shuffleXor(sum, offset)\n                        offset /= 2\n                    if lane == 0:\n                        c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
        )
    } else if matches!(quantized_format, Some("q4_0" | "iq4_nl")) && matches!(decode_algorithm, "auto" | "warp" | "warp-broadcast") {
        let is_iq4 = quantized_format == Some("iq4_nl");
        let decode_nib = |nib: &str, out: &str| -> String {
            if is_iq4 {
                format!("let {out} = if {nib} == 0: -127 elif {nib} == 1: -104 elif {nib} == 2: -83 elif {nib} == 3: -65 elif {nib} == 4: -49 elif {nib} == 5: -35 elif {nib} == 6: -22 elif {nib} == 7: -10 elif {nib} == 8: 1 elif {nib} == 9: 13 elif {nib} == 10: 25 elif {nib} == 11: 38 elif {nib} == 12: 53 elif {nib} == 13: 69 elif {nib} == 14: 89 else: 113")
            } else {
                format!("let {out} = {nib} - 8")
            }
        };
        let d0 = decode_nib("lo_nib", "q0");
        let d1 = decode_nib("hi_nib", "q1");
        let df = decode_nib("nibble", "quantized");
        format!(
            "        if m == 1 and .warp.size == 32:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let col = cell\n                var float32 sum = 0.0\n                let grp = lane >> 4\n                let pos16 = lane & 15\n                let scaleLane = grp << 4\n                var int base = 0\n                while base < k:\n                    let inner0 = base + (grp << 5) + pos16\n                    let blockByte = {block_byte_prefix}((col * k + inner0) >> 5) * 18\n                    var float32 scale = 0.0\n                    if pos16 == 0 and inner0 < k:\n                        let scaleBits = int(b[blockByte]) | (int(b[blockByte + 1]) << 8)\n                        let sign = (scaleBits >> 15) & 1\n                        let exponent = (scaleBits >> 10) & 0x1F\n                        let fraction = scaleBits & 0x3FF\n                        if exponent == 0:\n                            scale = (fraction as float32) / 16777216.0\n                        elif exponent == 0x1F:\n                            scale = if fraction == 0: (1.0 as float32) / ((exponent - 31) as float32) else: (0.0 as float32) / ((exponent - 31) as float32)\n                        else:\n                            scale = (1.0 + (fraction as float32) / 1024.0) * (((exponent - 15) as float32).exp2())\n                        if sign == 1:\n                            scale = 0.0 - scale\n                    scale = .warp.shuffle(scale, scaleLane)\n                    if inner0 < k:\n                        let packed = int(b[blockByte + 2 + pos16])\n                        let lo_nib = packed & 0xF\n                        let hi_nib = (packed >> 4) & 0xF\n                        {d0}\n                        {d1}\n                        sum += (a[inner0] * (q0 as float32) + a[inner0 + 16] * (q1 as float32)) * scale\n                    base += 64\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        elif m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let col = cell\n                var float32 sum = 0.0\n                var int base = 0\n                while base < k:\n                    let inner = base + lane\n                    let scaleLane = (lane >> 5) << 5\n                    let flat = col * k + inner\n                    let blockByte = {block_byte_prefix}(flat >> 5) * 18\n                    var float32 scale = 0.0\n                    if lane == scaleLane and inner < k:\n                        let scaleBits = int(b[blockByte]) | (int(b[blockByte + 1]) << 8)\n                        let sign = (scaleBits >> 15) & 1\n                        let exponent = (scaleBits >> 10) & 0x1F\n                        let fraction = scaleBits & 0x3FF\n                        if exponent == 0:\n                            scale = (fraction as float32) / 16777216.0\n                        elif exponent == 0x1F:\n                            scale = if fraction == 0: (1.0 as float32) / ((exponent - 31) as float32) else: (0.0 as float32) / ((exponent - 31) as float32)\n                        else:\n                            scale = (1.0 + (fraction as float32) / 1024.0) * (((exponent - 15) as float32).exp2())\n                        if sign == 1:\n                            scale = 0.0 - scale\n                    scale = .warp.shuffle(scale, scaleLane)\n                    if inner < k:\n                        let position = lane & 31\n                        let packed = int(b[blockByte + 2 + (position & 15)])\n                        let nibble = if position < 16: packed & 0xF else: (packed >> 4) & 0xF\n                        {df}\n                        sum += a[inner] * ((quantized as float32) * scale)\n                    base += warpLen\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
        )
    } else if matches!(quantized_format, Some("q4_1" | "q5_1")) && matches!(decode_algorithm, "auto" | "warp" | "warp-broadcast") {
        let is_q5 = quantized_format == Some("q5_1");
        let block_bytes = if is_q5 { 24 } else { 20 };
        let packed_off = if is_q5 { 8 } else { 4 };
        let qh_decl = if is_q5 { "                    var int qh = 0\n" } else { "" };
        let qh_load = if is_q5 { "                        qh = int(b[blockByte + 4]) | (int(b[blockByte + 5]) << 8) | (int(b[blockByte + 6]) << 16) | (int(b[blockByte + 7]) << 24)\n" } else { "" };
        let qh_shuf = if is_q5 { "                    qh = .warp.shuffle(qh, scaleLane)\n" } else { "" };
        let q_pair = if is_q5 {
            "                        let q0 = lo_nib | (((qh >> (pos16 as uint32)) & 1) << 4)\n                        let q1 = hi_nib | (((qh >> ((pos16 + 16) as uint32)) & 1) << 4)"
        } else {
            "                        let q0 = lo_nib\n                        let q1 = hi_nib"
        };
        let q_single = if is_q5 {
            "                        let q = nibble | (((qh >> (position as uint32)) & 1) << 4)"
        } else {
            "                        let q = nibble"
        };
        format!(
            "        if m == 1 and .warp.size == 32:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let col = cell\n                var float32 sum = 0.0\n                let grp = lane >> 4\n                let pos16 = lane & 15\n                let scaleLane = grp << 4\n                var int base = 0\n                while base < k:\n                    let inner0 = base + (grp << 5) + pos16\n                    let blockByte = {block_byte_prefix}((col * k + inner0) >> 5) * {block_bytes}\n                    var float32 scale = 0.0\n                    var float32 dMin = 0.0\n{qh_decl}                    if pos16 == 0 and inner0 < k:\n                        let scaleBits = int(b[blockByte]) | (int(b[blockByte + 1]) << 8)\n                        let sign = (scaleBits >> 15) & 1\n                        let exponent = (scaleBits >> 10) & 0x1F\n                        let fraction = scaleBits & 0x3FF\n                        if exponent == 0:\n                            scale = (fraction as float32) / 16777216.0\n                        elif exponent == 0x1F:\n                            scale = if fraction == 0: (1.0 as float32) / ((exponent - 31) as float32) else: (0.0 as float32) / ((exponent - 31) as float32)\n                        else:\n                            scale = (1.0 + (fraction as float32) / 1024.0) * (((exponent - 15) as float32).exp2())\n                        if sign == 1:\n                            scale = 0.0 - scale\n                        let minBits = int(b[blockByte + 2]) | (int(b[blockByte + 3]) << 8)\n                        let mSign = (minBits >> 15) & 1\n                        let mExponent = (minBits >> 10) & 0x1F\n                        let mFraction = minBits & 0x3FF\n                        if mExponent == 0:\n                            dMin = (mFraction as float32) / 16777216.0\n                        elif mExponent == 0x1F:\n                            dMin = if mFraction == 0: (1.0 as float32) / ((mExponent - 31) as float32) else: (0.0 as float32) / ((mExponent - 31) as float32)\n                        else:\n                            dMin = (1.0 + (mFraction as float32) / 1024.0) * (((mExponent - 15) as float32).exp2())\n                        if mSign == 1:\n                            dMin = 0.0 - dMin\n{qh_load}                    scale = .warp.shuffle(scale, scaleLane)\n                    dMin = .warp.shuffle(dMin, scaleLane)\n{qh_shuf}                    if inner0 < k:\n                        let packed = int(b[blockByte + {packed_off} + pos16])\n                        let lo_nib = packed & 0xF\n                        let hi_nib = (packed >> 4) & 0xF\n{q_pair}\n                        let a0 = a[inner0]\n                        let a1 = a[inner0 + 16]\n                        sum += (a0 * (q0 as float32) + a1 * (q1 as float32)) * scale + (a0 + a1) * dMin\n                    base += 64\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        elif m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let col = cell\n                var float32 sum = 0.0\n                var int base = 0\n                while base < k:\n                    let inner = base + lane\n                    let scaleLane = (lane >> 5) << 5\n                    let flat = col * k + inner\n                    let blockByte = {block_byte_prefix}(flat >> 5) * {block_bytes}\n                    var float32 scale = 0.0\n                    var float32 dMin = 0.0\n{qh_decl}                    if lane == scaleLane and inner < k:\n                        let scaleBits = int(b[blockByte]) | (int(b[blockByte + 1]) << 8)\n                        let sign = (scaleBits >> 15) & 1\n                        let exponent = (scaleBits >> 10) & 0x1F\n                        let fraction = scaleBits & 0x3FF\n                        if exponent == 0:\n                            scale = (fraction as float32) / 16777216.0\n                        elif exponent == 0x1F:\n                            scale = if fraction == 0: (1.0 as float32) / ((exponent - 31) as float32) else: (0.0 as float32) / ((exponent - 31) as float32)\n                        else:\n                            scale = (1.0 + (fraction as float32) / 1024.0) * (((exponent - 15) as float32).exp2())\n                        if sign == 1:\n                            scale = 0.0 - scale\n                        let minBits = int(b[blockByte + 2]) | (int(b[blockByte + 3]) << 8)\n                        let mSign = (minBits >> 15) & 1\n                        let mExponent = (minBits >> 10) & 0x1F\n                        let mFraction = minBits & 0x3FF\n                        if mExponent == 0:\n                            dMin = (mFraction as float32) / 16777216.0\n                        elif mExponent == 0x1F:\n                            dMin = if mFraction == 0: (1.0 as float32) / ((mExponent - 31) as float32) else: (0.0 as float32) / ((mExponent - 31) as float32)\n                        else:\n                            dMin = (1.0 + (mFraction as float32) / 1024.0) * (((mExponent - 15) as float32).exp2())\n                        if mSign == 1:\n                            dMin = 0.0 - dMin\n{qh_load}                    scale = .warp.shuffle(scale, scaleLane)\n                    dMin = .warp.shuffle(dMin, scaleLane)\n{qh_shuf}                    if inner < k:\n                        let position = lane & 31\n                        let packed = int(b[blockByte + {packed_off} + (position & 15)])\n                        let nibble = if position < 16: packed & 0xF else: (packed >> 4) & 0xF\n{q_single}\n                        sum += a[inner] * ((q as float32) * scale + dMin)\n                    base += warpLen\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
        )
    } else if quantized_format == Some("q5_0") && matches!(q5_decode_algorithm, "auto" | "warp" | "warp-broadcast") {
        let bias0 = if has_bias { "bias[col0]" } else { "(0.0 as float32)" };
        let bias1 = if has_bias { "bias[col1]" } else { "(0.0 as float32)" };
        format!(
            "        if m == 1 and .warp.size == 32:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let col0 = (blockIndex * warpsPerBlock + warpInBlock) * 2\n            let col1 = col0 + 1\n            var float32 sum0 = 0.0\n            var float32 sum1 = 0.0\n            let grp = lane >> 2\n            let sub = lane & 3\n            let scaleLane = grp << 2\n            var int base = 0\n            while base < k:\n                if col0 < n:\n                    let grpBase = base + (grp << 5)\n                    let inner0 = grpBase + (sub << 2)\n                    var float32 scale0 = 0.0\n                    var int32 qh0 = 0 as int32\n                    var float32 scale1 = 0.0\n                    var int32 qh1 = 0 as int32\n                    let blockByte0 = {block_byte_prefix}((col0 * k + inner0) >> 5) * 22\n                    let blockByte1 = if col1 < n: {block_byte_prefix}((col1 * k + inner0) >> 5) * 22 else: blockByte0\n                    if sub == 0 and grpBase < k:\n                        let scaleBits0 = int32(b[blockByte0]) | (int32(b[blockByte0 + 1]) << 8)\n                        let sign0 = (scaleBits0 >> 15) & 1\n                        let exponent0 = (scaleBits0 >> 10) & 0x1F\n                        let fraction0 = scaleBits0 & 0x3FF\n                        if exponent0 == 0:\n                            scale0 = (fraction0 as float32) / (16777216.0 as float32)\n                        elif exponent0 == 0x1F:\n                            scale0 = if fraction0 == 0: (1.0 as float32) / ((exponent0 - 31) as float32) else: (0.0 as float32) / ((exponent0 - 31) as float32)\n                        else:\n                            scale0 = ((1.0 as float32) + (fraction0 as float32) / (1024.0 as float32)) * (((exponent0 - 15) as float32).exp2())\n                        if sign0 == 1:\n                            scale0 = (0.0 as float32) - scale0\n                        qh0 = int32(b[blockByte0 + 2]) | (int32(b[blockByte0 + 3]) << 8) | (int32(b[blockByte0 + 4]) << 16) | (int32(b[blockByte0 + 5]) << 24)\n                        if col1 < n:\n                            let scaleBits1 = int32(b[blockByte1]) | (int32(b[blockByte1 + 1]) << 8)\n                            let sign1 = (scaleBits1 >> 15) & 1\n                            let exponent1 = (scaleBits1 >> 10) & 0x1F\n                            let fraction1 = scaleBits1 & 0x3FF\n                            if exponent1 == 0:\n                                scale1 = (fraction1 as float32) / (16777216.0 as float32)\n                            elif exponent1 == 0x1F:\n                                scale1 = if fraction1 == 0: (1.0 as float32) / ((exponent1 - 31) as float32) else: (0.0 as float32) / ((exponent1 - 31) as float32)\n                            else:\n                                scale1 = ((1.0 as float32) + (fraction1 as float32) / (1024.0 as float32)) * (((exponent1 - 15) as float32).exp2())\n                            if sign1 == 1:\n                                scale1 = (0.0 as float32) - scale1\n                            qh1 = int32(b[blockByte1 + 2]) | (int32(b[blockByte1 + 3]) << 8) | (int32(b[blockByte1 + 4]) << 16) | (int32(b[blockByte1 + 5]) << 24)\n                    scale0 = .warp.shuffle(scale0, scaleLane)\n                    qh0 = .warp.shuffle(qh0, scaleLane)\n                    scale1 = .warp.shuffle(scale1, scaleLane)\n                    qh1 = .warp.shuffle(qh1, scaleLane)\n                    if grpBase < k:\n                        let a0 = a[inner0]\n                        let a1 = a[inner0 + 1]\n                        let a2 = a[inner0 + 2]\n                        let a3 = a[inner0 + 3]\n                        let a4 = a[inner0 + 16]\n                        let a5 = a[inner0 + 17]\n                        let a6 = a[inner0 + 18]\n                        let a7 = a[inner0 + 19]\n                        let qs0 = int32(b[blockByte0 + 6 + (sub << 2)]) | (int32(b[blockByte0 + 6 + (sub << 2) + 1]) << 8) | (int32(b[blockByte0 + 6 + (sub << 2) + 2]) << 16) | (int32(b[blockByte0 + 6 + (sub << 2) + 3]) << 24)\n                        let qhLo0 = qh0 >> ((sub << 2) as uint32)\n                        let qhHi0 = qh0 >> (((sub << 2) + 16) as uint32)\n                        let q00 = ((qs0 & 0xF) | ((qhLo0 & 1) << 4)) - 16\n                        let q01 = (((qs0 >> 8) & 0xF) | (((qhLo0 >> 1) & 1) << 4)) - 16\n                        let q02 = (((qs0 >> 16) & 0xF) | (((qhLo0 >> 2) & 1) << 4)) - 16\n                        let q03 = (((qs0 >> 24) & 0xF) | (((qhLo0 >> 3) & 1) << 4)) - 16\n                        let q04 = (((qs0 >> 4) & 0xF) | ((qhHi0 & 1) << 4)) - 16\n                        let q05 = (((qs0 >> 12) & 0xF) | (((qhHi0 >> 1) & 1) << 4)) - 16\n                        let q06 = (((qs0 >> 20) & 0xF) | (((qhHi0 >> 2) & 1) << 4)) - 16\n                        let q07 = (((qs0 >> 28) & 0xF) | (((qhHi0 >> 3) & 1) << 4)) - 16\n                        sum0 += (a0 * (q00 as float32) + a1 * (q01 as float32) + a2 * (q02 as float32) + a3 * (q03 as float32) + a4 * (q04 as float32) + a5 * (q05 as float32) + a6 * (q06 as float32) + a7 * (q07 as float32)) * scale0\n                        if col1 < n:\n                            let qs1 = int32(b[blockByte1 + 6 + (sub << 2)]) | (int32(b[blockByte1 + 6 + (sub << 2) + 1]) << 8) | (int32(b[blockByte1 + 6 + (sub << 2) + 2]) << 16) | (int32(b[blockByte1 + 6 + (sub << 2) + 3]) << 24)\n                            let qhLo1 = qh1 >> ((sub << 2) as uint32)\n                            let qhHi1 = qh1 >> (((sub << 2) + 16) as uint32)\n                            let q10 = ((qs1 & 0xF) | ((qhLo1 & 1) << 4)) - 16\n                            let q11 = (((qs1 >> 8) & 0xF) | (((qhLo1 >> 1) & 1) << 4)) - 16\n                            let q12 = (((qs1 >> 16) & 0xF) | (((qhLo1 >> 2) & 1) << 4)) - 16\n                            let q13 = (((qs1 >> 24) & 0xF) | (((qhLo1 >> 3) & 1) << 4)) - 16\n                            let q14 = (((qs1 >> 4) & 0xF) | ((qhHi1 & 1) << 4)) - 16\n                            let q15 = (((qs1 >> 12) & 0xF) | (((qhHi1 >> 1) & 1) << 4)) - 16\n                            let q16 = (((qs1 >> 20) & 0xF) | (((qhHi1 >> 2) & 1) << 4)) - 16\n                            let q17 = (((qs1 >> 28) & 0xF) | (((qhHi1 >> 3) & 1) << 4)) - 16\n                            sum1 += (a0 * (q10 as float32) + a1 * (q11 as float32) + a2 * (q12 as float32) + a3 * (q13 as float32) + a4 * (q14 as float32) + a5 * (q15 as float32) + a6 * (q16 as float32) + a7 * (q17 as float32)) * scale1\n                base += 256\n            if col0 < n:\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum0 += .warp.shuffleXor(sum0, offset)\n                    sum1 += .warp.shuffleXor(sum1, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col0] = sum0 + {bias0}\n                    if col1 < n:\n                        c[col1] = sum1 + {bias1}\n        elif m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let col = cell\n                var float32 sum = 0.0\n                var int base = 0\n                while base < k:\n                    let inner = base + lane\n                    let scaleLane = (lane >> 5) << 5\n                    let flat = col * k + inner\n                    let blockByte = {block_byte_prefix}(flat >> 5) * 22\n                    var float32 scale = 0.0\n                    var int qh = 0\n                    if lane == scaleLane and inner < k:\n                        let scaleBits = int(b[blockByte]) | (int(b[blockByte + 1]) << 8)\n                        let sign = (scaleBits >> 15) & 1\n                        let exponent = (scaleBits >> 10) & 0x1F\n                        let fraction = scaleBits & 0x3FF\n                        if exponent == 0:\n                            scale = (fraction as float32) / 16777216.0\n                        elif exponent == 0x1F:\n                            scale = if fraction == 0: (1.0 as float32) / ((exponent - 31) as float32) else: (0.0 as float32) / ((exponent - 31) as float32)\n                        else:\n                            scale = (1.0 + (fraction as float32) / 1024.0) * (((exponent - 15) as float32).exp2())\n                        if sign == 1:\n                            scale = 0.0 - scale\n                        qh = int(b[blockByte + 2]) | (int(b[blockByte + 3]) << 8) | (int(b[blockByte + 4]) << 16) | (int(b[blockByte + 5]) << 24)\n                    scale = .warp.shuffle(scale, scaleLane)\n                    qh = .warp.shuffle(qh, scaleLane)\n                    if inner < k:\n                        let position = lane & 31\n                        let packed = int(b[blockByte + 6 + (position & 15)])\n                        let nibble = if position < 16: packed & 0xF else: (packed >> 4) & 0xF\n                        let high = (qh >> (position as uint32)) & 1\n                        let quantized = (nibble | (high << 4)) - 16\n                        sum += a[inner] * ((quantized as float32) * scale)\n                    base += warpLen\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
        )
    } else if quantized_format == Some("q4_k") && decode_algorithm == "warp-broadcast" {
        let bias0 = if has_bias { "bias[col0]" } else { "(0.0 as float32)" };
        let bias1 = if has_bias { "bias[col1]" } else { "(0.0 as float32)" };
        let lds_load = if portable_tiled {
            "                if base + .thread.x < k:\n                    aTile[width = .thread.x & 15, height = .thread.x >> 4] = a[base + .thread.x]\n                sync\n"
        } else {
            ""
        };
        let lds_barrier_end = if portable_tiled { "                sync\n" } else { "" };
        let act_expr = if portable_tiled {
            "let tileRow = (chunk << 2) + (sub >> 2)\n                        let tileCol = (sub & 3) << 2\n                        let a0 = aTile[width = tileCol, height = tileRow]\n                        let a1 = aTile[width = tileCol + 1, height = tileRow]\n                        let a2 = aTile[width = tileCol + 2, height = tileRow]\n                        let a3 = aTile[width = tileCol + 3, height = tileRow]\n                        let a4 = aTile[width = tileCol, height = tileRow + 2]\n                        let a5 = aTile[width = tileCol + 1, height = tileRow + 2]\n                        let a6 = aTile[width = tileCol + 2, height = tileRow + 2]\n                        let a7 = aTile[width = tileCol + 3, height = tileRow + 2]"
        } else {
            "let a0 = a[pos0]\n                        let a1 = a[pos0 + 1]\n                        let a2 = a[pos0 + 2]\n                        let a3 = a[pos0 + 3]\n                        let a4 = a[pos0 + 32]\n                        let a5 = a[pos0 + 33]\n                        let a6 = a[pos0 + 34]\n                        let a7 = a[pos0 + 35]"
        };
        format!(
            "        if m == 1 and .warp.size == 32:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let col0 = (blockIndex * warpsPerBlock + warpInBlock) * 2\n            let col1 = col0 + 1\n            var float32 sum0 = 0.0\n            var float32 sum1 = 0.0\n            var int base = 0\n            while base < k:\n{lds_load}                if col0 < n:\n                    let sb0 = {block_byte_prefix}((col0 * k + base) >> 8) * 144\n                    let sb1 = if col1 < n: {block_byte_prefix}((col1 * k + base) >> 8) * 144 else: sb0\n                    var float32 dScale = 0.0\n                    var float32 dMin = 0.0\n                    if lane < 2:\n                        let sb = if lane == 0: sb0 else: sb1\n                        let dBits = int32(b[sb]) | (int32(b[sb + 1]) << 8)\n                        let dSign = (dBits >> 15) & 1\n                        let dExponent = (dBits >> 10) & 0x1F\n                        let dFraction = dBits & 0x3FF\n                        if dExponent == 0:\n                            dScale = (dFraction as float32) / (16777216.0 as float32)\n                        elif dExponent == 0x1F:\n                            dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                        else:\n                            dScale = ((1.0 as float32) + (dFraction as float32) / (1024.0 as float32)) * (((dExponent - 15) as float32).exp2())\n                        if dSign == 1:\n                            dScale = (0.0 as float32) - dScale\n                        let dMinBits = int32(b[sb + 2]) | (int32(b[sb + 3]) << 8)\n                        let dmSign = (dMinBits >> 15) & 1\n                        let dmExponent = (dMinBits >> 10) & 0x1F\n                        let dmFraction = dMinBits & 0x3FF\n                        if dmExponent == 0:\n                            dMin = (dmFraction as float32) / (16777216.0 as float32)\n                        elif dmExponent == 0x1F:\n                            dMin = if dmFraction == 0: (1.0 as float32) / ((dmExponent - 31) as float32) else: (0.0 as float32) / ((dmExponent - 31) as float32)\n                        else:\n                            dMin = ((1.0 as float32) + (dmFraction as float32) / (1024.0 as float32)) * (((dmExponent - 15) as float32).exp2())\n                        if dmSign == 1:\n                            dMin = (0.0 as float32) - dMin\n                    let dScale0 = .warp.shuffle(dScale, 0)\n                    let dMin0 = .warp.shuffle(dMin, 0)\n                    let dScale1 = .warp.shuffle(dScale, 1)\n                    let dMin1 = .warp.shuffle(dMin, 1)\n                    var int32 scmn = 0 as int32\n                    if lane < 16:\n                        let scBase = (if lane < 8: sb0 else: sb1) + 4\n                        let jj = lane & 7\n                        let sc = if jj < 4: int32(b[scBase + jj]) & 63 else: (int32(b[scBase + jj + 4]) & 0xF) | ((int32(b[scBase + jj - 4]) >> 6) << 4)\n                        let mn = if jj < 4: int32(b[scBase + jj + 4]) & 63 else: (int32(b[scBase + jj + 4]) >> 4) | ((int32(b[scBase + jj]) >> 6) << 4)\n                        scmn = sc | (mn << 8)\n                    let chunk = lane >> 3\n                    let sub = lane & 7\n                    let sm00 = .warp.shuffle(scmn, chunk << 1)\n                    let sm01 = .warp.shuffle(scmn, (chunk << 1) + 1)\n                    let sm10 = .warp.shuffle(scmn, 8 + (chunk << 1))\n                    let sm11 = .warp.shuffle(scmn, 9 + (chunk << 1))\n                    let pos0 = base + (chunk << 6) + (sub << 2)\n                    if pos0 < k:\n                        {act_expr}\n                        let aLoSum0 = a0 + a1 + a2 + a3\n                        let aHiSum0 = a4 + a5 + a6 + a7\n                        let qs0 = int32(b[sb0 + 16 + (lane << 2)]) | (int32(b[sb0 + 16 + (lane << 2) + 1]) << 8) | (int32(b[sb0 + 16 + (lane << 2) + 2]) << 16) | (int32(b[sb0 + 16 + (lane << 2) + 3]) << 24)\n                        let sc00 = (sm00 & 63) as float32\n                        let mn00 = (sm00 >> 8) as float32\n                        let sc01 = (sm01 & 63) as float32\n                        let mn01 = (sm01 >> 8) as float32\n                        let dotLo0 = a0 * ((qs0 & 0xF) as float32) + a1 * (((qs0 >> 8) & 0xF) as float32) + a2 * (((qs0 >> 16) & 0xF) as float32) + a3 * (((qs0 >> 24) & 0xF) as float32)\n                        let dotHi0 = a4 * (((qs0 >> 4) & 0xF) as float32) + a5 * (((qs0 >> 12) & 0xF) as float32) + a6 * (((qs0 >> 20) & 0xF) as float32) + a7 * (((qs0 >> 28) & 0xF) as float32)\n                        sum0 += dScale0 * (sc00 * dotLo0 + sc01 * dotHi0) - dMin0 * (mn00 * aLoSum0 + mn01 * aHiSum0)\n                        if col1 < n:\n                            let qs1 = int32(b[sb1 + 16 + (lane << 2)]) | (int32(b[sb1 + 16 + (lane << 2) + 1]) << 8) | (int32(b[sb1 + 16 + (lane << 2) + 2]) << 16) | (int32(b[sb1 + 16 + (lane << 2) + 3]) << 24)\n                            let sc10 = (sm10 & 63) as float32\n                            let mn10 = (sm10 >> 8) as float32\n                            let sc11 = (sm11 & 63) as float32\n                            let mn11 = (sm11 >> 8) as float32\n                            let dotLo1 = a0 * ((qs1 & 0xF) as float32) + a1 * (((qs1 >> 8) & 0xF) as float32) + a2 * (((qs1 >> 16) & 0xF) as float32) + a3 * (((qs1 >> 24) & 0xF) as float32)\n                            let dotHi1 = a4 * (((qs1 >> 4) & 0xF) as float32) + a5 * (((qs1 >> 12) & 0xF) as float32) + a6 * (((qs1 >> 20) & 0xF) as float32) + a7 * (((qs1 >> 28) & 0xF) as float32)\n                            sum1 += dScale1 * (sc10 * dotLo1 + sc11 * dotHi1) - dMin1 * (mn10 * aLoSum0 + mn11 * aHiSum0)\n{lds_barrier_end}                base += 256\n            if col0 < n:\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum0 += .warp.shuffleXor(sum0, offset)\n                    sum1 += .warp.shuffleXor(sum1, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col0] = sum0 + {bias0}\n                    if col1 < n:\n                        c[col1] = sum1 + {bias1}\n        elif m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let baseCol = (blockIndex * warpsPerBlock + warpInBlock) * 4\n            for r in 0..<4:\n                let col = baseCol + r\n                if col < n:\n                    var float32 sum = 0.0\n                    var int base = 0\n                    while base < k:\n                        let inner = base + lane\n                        let scaleLane = {scale_lane}\n                        let flat = col * k + inner\n                        let sbStart = {block_byte_prefix}(flat >> 8) * 144\n                        let pos = flat & 255\n                        let chunk = pos >> 6\n                        let half = (pos & 63) >> 5\n                        let j = chunk * 2 + half\n                        var float32 dScale = 0.0\n                        var float32 dMin = 0.0\n                        if lane == 0:\n                            let dBits = int(b[sbStart]) | (int(b[sbStart + 1]) << 8)\n                            let dSign = (dBits >> 15) & 1\n                            let dExponent = (dBits >> 10) & 0x1F\n                            let dFraction = dBits & 0x3FF\n                            if dExponent == 0:\n                                dScale = (dFraction as float32) / 16777216.0\n                            elif dExponent == 0x1F:\n                                dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                            else:\n                                dScale = (1.0 + (dFraction as float32) / 1024.0) * (((dExponent - 15) as float32).exp2())\n                            if dSign == 1:\n                                dScale = 0.0 - dScale\n                            let dMinBits = int(b[sbStart + 2]) | (int(b[sbStart + 3]) << 8)\n                            let dmSign = (dMinBits >> 15) & 1\n                            let dmExponent = (dMinBits >> 10) & 0x1F\n                            let dmFraction = dMinBits & 0x3FF\n                            if dmExponent == 0:\n                                dMin = (dmFraction as float32) / 16777216.0\n                            elif dmExponent == 0x1F:\n                                dMin = if dmFraction == 0: (1.0 as float32) / ((dmExponent - 31) as float32) else: (0.0 as float32) / ((dmExponent - 31) as float32)\n                            else:\n                                dMin = (1.0 + (dmFraction as float32) / 1024.0) * (((dmExponent - 15) as float32).exp2())\n                            if dmSign == 1:\n                                dMin = 0.0 - dMin\n                        dScale = .warp.shuffle(dScale, 0)\n                        dMin = .warp.shuffle(dMin, 0)\n                        var int sc = 0\n                        var int mn = 0\n                        if lane == scaleLane{scale_inner_guard}:\n                            let scBase = sbStart + 4\n                            sc = if j < 4: int(b[scBase + j]) & 63 else: (int(b[scBase + j + 4]) & 0xF) | ((int(b[scBase + j - 4]) >> 6) << 4)\n                            mn = if j < 4: int(b[scBase + j + 4]) & 63 else: (int(b[scBase + j + 4]) >> 4) | ((int(b[scBase + j]) >> 6) << 4)\n                        sc = .warp.shuffle(sc, scaleLane)\n                        mn = .warp.shuffle(mn, scaleLane)\n                        let qByte = sbStart + 16 + (chunk << 5) + (inner & 31)\n                        let packed = int(b[qByte])\n                        let nibble = if half == 0: packed & 0xF else: (packed >> 4) & 0xF\n                        sum += a[inner] * (dScale * (sc as float32) * (nibble as float32) - dMin * (mn as float32))\n                        base += warpLen\n                    var int offset = warpLen / 2\n                    while offset > 0:\n                        sum += .warp.shuffleXor(sum, offset)\n                        offset /= 2\n                    if lane == 0:\n                        c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
            scale_lane = q8_scale_lane,
            scale_inner_guard = q8_scale_inner_guard,
        )
    } else if quantized_format == Some("q4_k") && decode_algorithm == "warp-broadcast" {
        // Q4_K's 256-element super-block (GGML's QK_K) splits into 8 32-element
        // sub-blocks, each with its own 6-bit scale/min (`sc`/`mn`), under one shared
        // f16 `dScale`/`dMin` pair per super-block. The generic `warp_decode` branch
        // below (still used for `auto`/`warp`, and for every OTHER K-quant format) re-derives all four of
        // these from scratch, independently, in every one of the `k`-wide loop's
        // `warpLen` lanes per iteration -- almost entirely redundant, since a whole
        // `warpLen`-wide iteration only ever touches 1 super-block (`dScale`/`dMin`,
        // whole-warp-shared) split across at most 2 sub-blocks (`sc`/`mn`, shared by
        // the same 32-lane half `{scale_lane}` already groups other formats'
        // single-scale broadcast by). Ported from `q8_0`/`q4_0`'s identical
        // decode-once-then-`.warp.shuffle`-broadcast idea above, extended to this
        // format's two cached values instead of one.
        //
        // Deliberately NOT folded into `auto` (unlike `q8_0`/`q4_0`'s own broadcast,
        // which `auto` already always prefers): measured correct and no worse on one
        // real gfx1032/RDNA2 card, but with no cross-vendor/cross-architecture
        // measurement backing it yet, changing `auto`'s behavior project-wide on that
        // basis alone would be guessing on every other GPU's behalf. `[tensor.linear]`/
        // `[tensor.linear.prefill] algorithm = "warp-broadcast"` (per format, see
        // docs/tensor-operations.md) opts a build into it explicitly; plain `auto`
        // keeps using the always-available, longer-proven `warp_decode` path below.
        format!(
            "        if m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let row = 0\n                let col = cell\n                var float32 sum = 0.0\n                var int base = 0\n                while base < k:\n                    let inner = base + lane\n                    let scaleLane = {scale_lane}\n                    let flat = col * k + inner\n                    let sbStart = {block_byte_prefix}(flat >> 8) * 144\n                    let pos = flat & 255\n                    let chunk = pos >> 6\n                    let half = (pos & 63) >> 5\n                    let j = chunk * 2 + half\n                    var float32 dScale = 0.0\n                    var float32 dMin = 0.0\n                    if lane == 0:\n                        let dBits = int(b[sbStart]) | (int(b[sbStart + 1]) << 8)\n                        let dSign = (dBits >> 15) & 1\n                        let dExponent = (dBits >> 10) & 0x1F\n                        let dFraction = dBits & 0x3FF\n                        if dExponent == 0:\n                            dScale = (dFraction as float32) / 16777216.0\n                        elif dExponent == 0x1F:\n                            dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                        else:\n                            dScale = (1.0 + (dFraction as float32) / 1024.0) * (((dExponent - 15) as float32).exp2())\n                        if dSign == 1:\n                            dScale = 0.0 - dScale\n                        let dMinBits = int(b[sbStart + 2]) | (int(b[sbStart + 3]) << 8)\n                        let dmSign = (dMinBits >> 15) & 1\n                        let dmExponent = (dMinBits >> 10) & 0x1F\n                        let dmFraction = dMinBits & 0x3FF\n                        if dmExponent == 0:\n                            dMin = (dmFraction as float32) / 16777216.0\n                        elif dmExponent == 0x1F:\n                            dMin = if dmFraction == 0: (1.0 as float32) / ((dmExponent - 31) as float32) else: (0.0 as float32) / ((dmExponent - 31) as float32)\n                        else:\n                            dMin = (1.0 + (dmFraction as float32) / 1024.0) * (((dmExponent - 15) as float32).exp2())\n                        if dmSign == 1:\n                            dMin = 0.0 - dMin\n                    dScale = .warp.shuffle(dScale, 0)\n                    dMin = .warp.shuffle(dMin, 0)\n                    var int sc = 0\n                    var int mn = 0\n                    if lane == scaleLane{scale_inner_guard}:\n                        let scBase = sbStart + 4\n                        sc = if j < 4: int(b[scBase + j]) & 63 else: (int(b[scBase + j + 4]) & 0xF) | ((int(b[scBase + j - 4]) >> 6) << 4)\n                        mn = if j < 4: int(b[scBase + j + 4]) & 63 else: (int(b[scBase + j + 4]) >> 4) | ((int(b[scBase + j]) >> 6) << 4)\n                    sc = .warp.shuffle(sc, scaleLane)\n                    mn = .warp.shuffle(mn, scaleLane)\n                    let qByte = sbStart + 16 + chunk * 32 + (inner % 32)\n                    let packed = int(b[qByte])\n                    let nibble = if half == 0: packed & 0xF else: (packed >> 4) & 0xF\n                    sum += a[row * k + inner] * (dScale * (sc as float32) * (nibble as float32) - dMin * (mn as float32))\n                    base += warpLen\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
            scale_lane = q8_scale_lane,
            scale_inner_guard = q8_scale_inner_guard,
        )
    } else if quantized_format == Some("q5_k") && decode_algorithm == "warp-broadcast" {
        format!(
            "        if m == 1 and .warp.size == 32:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let col = cell\n                var float32 sum = 0.0\n                var int base = 0\n                while base < k:\n                    let sbStart = {block_byte_prefix}((col * k + base) >> 8) * 176\n                    var float32 dScale = 0.0\n                    var float32 dMin = 0.0\n                    if lane == 0:\n                        let dBits = int(b[sbStart]) | (int(b[sbStart + 1]) << 8)\n                        let dSign = (dBits >> 15) & 1\n                        let dExponent = (dBits >> 10) & 0x1F\n                        let dFraction = dBits & 0x3FF\n                        if dExponent == 0:\n                            dScale = (dFraction as float32) / 16777216.0\n                        elif dExponent == 0x1F:\n                            dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                        else:\n                            dScale = (1.0 + (dFraction as float32) / 1024.0) * (((dExponent - 15) as float32).exp2())\n                        if dSign == 1:\n                            dScale = 0.0 - dScale\n                        let dMinBits = int(b[sbStart + 2]) | (int(b[sbStart + 3]) << 8)\n                        let dmSign = (dMinBits >> 15) & 1\n                        let dmExponent = (dMinBits >> 10) & 0x1F\n                        let dmFraction = dMinBits & 0x3FF\n                        if dmExponent == 0:\n                            dMin = (dmFraction as float32) / 16777216.0\n                        elif dmExponent == 0x1F:\n                            dMin = if dmFraction == 0: (1.0 as float32) / ((dmExponent - 31) as float32) else: (0.0 as float32) / ((dmExponent - 31) as float32)\n                        else:\n                            dMin = (1.0 + (dmFraction as float32) / 1024.0) * (((dmExponent - 15) as float32).exp2())\n                        if dmSign == 1:\n                            dMin = 0.0 - dMin\n                    dScale = .warp.shuffle(dScale, 0)\n                    dMin = .warp.shuffle(dMin, 0)\n                    var int scj = 0\n                    var int mnj = 0\n                    if lane < 8:\n                        let scBase = sbStart + 4\n                        scj = if lane < 4: int(b[scBase + lane]) & 63 else: (int(b[scBase + lane + 4]) & 0xF) | ((int(b[scBase + lane - 4]) >> 6) << 4)\n                        mnj = if lane < 4: int(b[scBase + lane + 4]) & 63 else: (int(b[scBase + lane + 4]) >> 4) | ((int(b[scBase + lane]) >> 6) << 4)\n                    let qh = int(b[sbStart + 16 + lane])\n                    var float32 accScale = 0.0\n                    var float32 accMin = 0.0\n                    for chunk in 0..<4:\n                        let sc0 = .warp.shuffle(scj, chunk * 2)\n                        let mn0 = .warp.shuffle(mnj, chunk * 2)\n                        let sc1 = .warp.shuffle(scj, chunk * 2 + 1)\n                        let mn1 = .warp.shuffle(mnj, chunk * 2 + 1)\n                        let pos0 = base + (chunk << 6) + lane\n                        if pos0 < k:\n                            let packed = int(b[sbStart + 48 + (chunk << 5) + lane])\n                            let nib0 = (packed & 0xF) | (((qh >> ((chunk * 2) as uint32)) & 1) << 4)\n                            let nib1 = ((packed >> 4) & 0xF) | (((qh >> ((chunk * 2 + 1) as uint32)) & 1) << 4)\n                            let a0 = a[pos0]\n                            let a1 = a[pos0 + 32]\n                            accScale += a0 * ((sc0 * nib0) as float32) + a1 * ((sc1 * nib1) as float32)\n                            accMin += a0 * (mn0 as float32) + a1 * (mn1 as float32)\n                    sum += dScale * accScale - dMin * accMin\n                    base += 256\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        elif m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let row = 0\n                let col = cell\n                var float32 sum = 0.0\n                var int base = 0\n                while base < k:\n                    let inner = base + lane\n                    let scaleLane = {scale_lane}\n                    let flat = col * k + inner\n                    let sbStart = {block_byte_prefix}(flat >> 8) * 176\n                    let pos = flat & 255\n                    let chunk = pos >> 6\n                    let half = (pos & 63) >> 5\n                    let posInGroup = pos & 31\n                    let j = chunk * 2 + half\n                    var float32 dScale = 0.0\n                    var float32 dMin = 0.0\n                    if lane == 0:\n                        let dBits = int(b[sbStart]) | (int(b[sbStart + 1]) << 8)\n                        let dSign = (dBits >> 15) & 1\n                        let dExponent = (dBits >> 10) & 0x1F\n                        let dFraction = dBits & 0x3FF\n                        if dExponent == 0:\n                            dScale = (dFraction as float32) / 16777216.0\n                        elif dExponent == 0x1F:\n                            dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                        else:\n                            dScale = (1.0 + (dFraction as float32) / 1024.0) * (((dExponent - 15) as float32).exp2())\n                        if dSign == 1:\n                            dScale = 0.0 - dScale\n                        let dMinBits = int(b[sbStart + 2]) | (int(b[sbStart + 3]) << 8)\n                        let dmSign = (dMinBits >> 15) & 1\n                        let dmExponent = (dMinBits >> 10) & 0x1F\n                        let dmFraction = dMinBits & 0x3FF\n                        if dmExponent == 0:\n                            dMin = (dmFraction as float32) / 16777216.0\n                        elif dmExponent == 0x1F:\n                            dMin = if dmFraction == 0: (1.0 as float32) / ((dmExponent - 31) as float32) else: (0.0 as float32) / ((dmExponent - 31) as float32)\n                        else:\n                            dMin = (1.0 + (dmFraction as float32) / 1024.0) * (((dmExponent - 15) as float32).exp2())\n                        if dmSign == 1:\n                            dMin = 0.0 - dMin\n                    dScale = .warp.shuffle(dScale, 0)\n                    dMin = .warp.shuffle(dMin, 0)\n                    var int sc = 0\n                    var int mn = 0\n                    if lane == scaleLane{scale_inner_guard}:\n                        let scBase = sbStart + 4\n                        sc = if j < 4: int(b[scBase + j]) & 63 else: (int(b[scBase + j + 4]) & 0xF) | ((int(b[scBase + j - 4]) >> 6) << 4)\n                        mn = if j < 4: int(b[scBase + j + 4]) & 63 else: (int(b[scBase + j + 4]) >> 4) | ((int(b[scBase + j]) >> 6) << 4)\n                    sc = .warp.shuffle(sc, scaleLane)\n                    mn = .warp.shuffle(mn, scaleLane)\n                    let packedLow = int(b[sbStart + 48 + (chunk << 5) + posInGroup])\n                    let lowNibble = if half == 0: packedLow & 0xF else: (packedLow >> 4) & 0xF\n                    let highBit = (int(b[sbStart + 16 + posInGroup]) >> ((chunk * 2 + half) as uint32)) & 1\n                    let nibble = lowNibble | (highBit << 4)\n                    sum += a[row * k + inner] * (dScale * (sc as float32) * (nibble as float32) - dMin * (mn as float32))\n                    base += warpLen\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
            scale_lane = q8_scale_lane,
            scale_inner_guard = q8_scale_inner_guard,
        )
    } else if quantized_format == Some("q6_k") && decode_algorithm == "warp-broadcast" {
        let bias0 = if has_bias { "bias[col0]" } else { "(0.0 as float32)" };
        let bias1 = if has_bias { "bias[col1]" } else { "(0.0 as float32)" };
        let lds_load = if portable_tiled {
            "                if base + .thread.x < k:\n                    aTile[width = .thread.x & 15, height = .thread.x >> 4] = a[base + .thread.x]\n                sync\n"
        } else {
            ""
        };
        let lds_barrier_end = if portable_tiled { "                sync\n" } else { "" };
        let act_expr = if portable_tiled {
            "let a0 = aTile[width = lane & 15, height = (it << 3) + (lane >> 4)]\n                            let a1 = aTile[width = lane & 15, height = (it << 3) + (lane >> 4) + 2]\n                            let a2 = aTile[width = lane & 15, height = (it << 3) + (lane >> 4) + 4]\n                            let a3 = aTile[width = lane & 15, height = (it << 3) + (lane >> 4) + 6]"
        } else {
            "let a0 = a[innerBase + lane]\n                            let a1 = a[innerBase + 32 + lane]\n                            let a2 = a[innerBase + 64 + lane]\n                            let a3 = a[innerBase + 96 + lane]"
        };
        format!(
            "        if m == 1 and .warp.size == 32:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let col0 = (blockIndex * warpsPerBlock + warpInBlock) * 2\n            let col1 = col0 + 1\n            var float32 sum0 = 0.0\n            var float32 sum1 = 0.0\n            let half = lane >> 4\n            var int base = 0\n            while base < k:\n{lds_load}                if col0 < n:\n                    let sb0 = {block_byte_prefix}((col0 * k + base) >> 8) * 210\n                    let sb1 = if col1 < n: {block_byte_prefix}((col1 * k + base) >> 8) * 210 else: sb0\n                    var float32 dScale = 0.0\n                    if lane < 2:\n                        let sb = if lane == 0: sb0 else: sb1\n                        let dBits = int32(b[sb + 208]) | (int32(b[sb + 209]) << 8)\n                        let dSign = (dBits >> 15) & 1\n                        let dExponent = (dBits >> 10) & 0x1F\n                        let dFraction = dBits & 0x3FF\n                        if dExponent == 0:\n                            dScale = (dFraction as float32) / (16777216.0 as float32)\n                        elif dExponent == 0x1F:\n                            dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                        else:\n                            dScale = ((1.0 as float32) + (dFraction as float32) / (1024.0 as float32)) * (((dExponent - 15) as float32).exp2())\n                        if dSign == 1:\n                            dScale = (0.0 as float32) - dScale\n                    let dScale0 = .warp.shuffle(dScale, 0)\n                    let dScale1 = .warp.shuffle(dScale, 1)\n                    var float32 sbAcc0 = 0.0\n                    var float32 sbAcc1 = 0.0\n                    for it in 0..<2:\n                        let innerBase = base + (it << 7)\n                        if innerBase + lane < k:\n                            {act_expr}\n                            let qlBase0 = sb0 + (it << 6)\n                            let qhBase0 = sb0 + 128 + (it << 5)\n                            let scBase0 = sb0 + 192 + (it << 3) + half\n                            let low00 = int32(b[qlBase0 + lane])\n                            let low320 = int32(b[qlBase0 + lane + 32])\n                            let highByte0 = int32(b[qhBase0 + lane])\n                            let sr00 = int32(b[scBase0])\n                            let sr01 = int32(b[scBase0 + 2])\n                            let sr02 = int32(b[scBase0 + 4])\n                            let sr03 = int32(b[scBase0 + 6])\n                            let s00 = if sr00 > 127: sr00 - 256 else: sr00\n                            let s01 = if sr01 > 127: sr01 - 256 else: sr01\n                            let s02 = if sr02 > 127: sr02 - 256 else: sr02\n                            let s03 = if sr03 > 127: sr03 - 256 else: sr03\n                            let q00 = s00 * (((low00 & 0xF) | ((highByte0 & 3) << 4)) - 32)\n                            let q01 = s01 * (((low320 & 0xF) | (((highByte0 >> 2) & 3) << 4)) - 32)\n                            let q02 = s02 * ((((low00 >> 4) & 0xF) | (((highByte0 >> 4) & 3) << 4)) - 32)\n                            let q03 = s03 * ((((low320 >> 4) & 0xF) | (((highByte0 >> 6) & 3) << 4)) - 32)\n                            sbAcc0 += a0 * (q00 as float32) + a1 * (q01 as float32) + a2 * (q02 as float32) + a3 * (q03 as float32)\n                            if col1 < n:\n                                let qlBase1 = sb1 + (it << 6)\n                                let qhBase1 = sb1 + 128 + (it << 5)\n                                let scBase1 = sb1 + 192 + (it << 3) + half\n                                let low01 = int32(b[qlBase1 + lane])\n                                let low321 = int32(b[qlBase1 + lane + 32])\n                                let highByte1 = int32(b[qhBase1 + lane])\n                                let sr10 = int32(b[scBase1])\n                                let sr11 = int32(b[scBase1 + 2])\n                                let sr12 = int32(b[scBase1 + 4])\n                                let sr13 = int32(b[scBase1 + 6])\n                                let s10 = if sr10 > 127: sr10 - 256 else: sr10\n                                let s11 = if sr11 > 127: sr11 - 256 else: sr11\n                                let s12 = if sr12 > 127: sr12 - 256 else: sr12\n                                let s13 = if sr13 > 127: sr13 - 256 else: sr13\n                                let q10 = s10 * (((low01 & 0xF) | ((highByte1 & 3) << 4)) - 32)\n                                let q11 = s11 * (((low321 & 0xF) | (((highByte1 >> 2) & 3) << 4)) - 32)\n                                let q12 = s12 * ((((low01 >> 4) & 0xF) | (((highByte1 >> 4) & 3) << 4)) - 32)\n                                let q13 = s13 * ((((low321 >> 4) & 0xF) | (((highByte1 >> 6) & 3) << 4)) - 32)\n                                sbAcc1 += a0 * (q10 as float32) + a1 * (q11 as float32) + a2 * (q12 as float32) + a3 * (q13 as float32)\n                    sum0 += sbAcc0 * dScale0\n                    sum1 += sbAcc1 * dScale1\n{lds_barrier_end}                base += 256\n            if col0 < n:\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum0 += .warp.shuffleXor(sum0, offset)\n                    sum1 += .warp.shuffleXor(sum1, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col0] = sum0 + {bias0}\n                    if col1 < n:\n                        c[col1] = sum1 + {bias1}\n        elif m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let baseCol = (blockIndex * warpsPerBlock + warpInBlock) * 4\n            for r in 0..<4:\n                let col = baseCol + r\n                if col < n:\n                    var float32 sum = 0.0\n                    var int base = 0\n                    while base < k:\n                        let inner = base + lane\n                        let scaleLane16 = (lane >> 4) << 4\n                        let flat = col * k + inner\n                        let sbStart = {block_byte_prefix}(flat >> 8) * 210\n                        let position = flat & 255\n                        let iteration = position >> 7\n                        let within = position & 127\n                        let group = within >> 5\n                        let posInGroup = within & 31\n                        let half = posInGroup >> 4\n                        var float32 dScale = 0.0\n                        if lane == 0:\n                            let dBits = int(b[sbStart + 208]) | (int(b[sbStart + 209]) << 8)\n                            let dSign = (dBits >> 15) & 1\n                            let dExponent = (dBits >> 10) & 0x1F\n                            let dFraction = dBits & 0x3FF\n                            if dExponent == 0:\n                                dScale = (dFraction as float32) / 16777216.0\n                            elif dExponent == 0x1F:\n                                dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                            else:\n                                dScale = (1.0 + (dFraction as float32) / 1024.0) * (((dExponent - 15) as float32).exp2())\n                            if dSign == 1:\n                                dScale = 0.0 - dScale\n                        dScale = .warp.shuffle(dScale, 0)\n                        var int subScale = 0\n                        if lane == scaleLane16{scale_inner_guard}:\n                            let scaleBase = sbStart + 192 + (iteration << 3)\n                            let scaleRaw = int(b[scaleBase + half + (group << 1)])\n                            subScale = if scaleRaw > 127: scaleRaw - 256 else: scaleRaw\n                        subScale = .warp.shuffle(subScale, scaleLane16)\n                        let qlBase = sbStart + (iteration << 6)\n                        let qhBase = sbStart + 128 + (iteration << 5)\n                        let low0 = int(b[qlBase + posInGroup])\n                        let low32 = int(b[qlBase + posInGroup + 32])\n                        let nibble = if group == 0: low0 & 0xF elif group == 1: low32 & 0xF elif group == 2: (low0 >> 4) & 0xF else: (low32 >> 4) & 0xF\n                        let highByte = int(b[qhBase + posInGroup])\n                        let high = (highByte >> ((group * 2) as uint32)) & 3\n                        let quantized = subScale * ((nibble | (high << 4)) - 32)\n                        sum += a[inner] * ((quantized as float32) * dScale)\n                        base += warpLen\n                    var int offset = warpLen / 2\n                    while offset > 0:\n                        sum += .warp.shuffleXor(sum, offset)\n                        offset /= 2\n                    if lane == 0:\n                        c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
            scale_inner_guard = q8_scale_inner_guard,
        )
    } else if quantized_format == Some("q6_k") && decode_algorithm == "warp-broadcast" {
        // Q6_K's 256-element super-block (210 bytes) has ONE f16 `dScale` (offset 208)
        // shared by the whole super-block, and a 6-bit signed `subScale` per
        // 16-element sub-group (4 of them per 64-wide span, hence the dedicated
        // 16-wide `scaleLane16` broadcast bucket below -- coarser than this would
        // read the wrong sub-group's scale). No "minimum" term (unlike Q4_K/Q5_K):
        // a pure `quantized * dScale` product. Same decode-once-then-broadcast
        // idea as the `q4_k` branch above, ported to this format's own layout
        // (`quantized_value_base`'s "q6_k" arm is the single-source-of-truth
        // per-element reference this mirrors) -- see that branch's doc comment for
        // why this is opt-in (`algorithm = "warp-broadcast"`), not folded into `auto`.
        format!(
            "        if m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let row = 0\n                let col = cell\n                var float32 sum = 0.0\n                var int base = 0\n                while base < k:\n                    let inner = base + lane\n                    let scaleLane16 = (lane >> 4) << 4\n                    let flat = col * k + inner\n                    let sbStart = {block_byte_prefix}(flat >> 8) * 210\n                    let position = flat & 255\n                    let iteration = position >> 7\n                    let within = position & 127\n                    let group = within >> 5\n                    let posInGroup = within & 31\n                    let half = posInGroup >> 4\n                    var float32 dScale = 0.0\n                    if lane == 0:\n                        let dBits = int(b[sbStart + 208]) | (int(b[sbStart + 209]) << 8)\n                        let dSign = (dBits >> 15) & 1\n                        let dExponent = (dBits >> 10) & 0x1F\n                        let dFraction = dBits & 0x3FF\n                        if dExponent == 0:\n                            dScale = (dFraction as float32) / 16777216.0\n                        elif dExponent == 0x1F:\n                            dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                        else:\n                            dScale = (1.0 + (dFraction as float32) / 1024.0) * (((dExponent - 15) as float32).exp2())\n                        if dSign == 1:\n                            dScale = 0.0 - dScale\n                    dScale = .warp.shuffle(dScale, 0)\n                    var int subScale = 0\n                    if lane == scaleLane16{scale_inner_guard}:\n                        let scaleBase = sbStart + 192 + iteration * 8\n                        let scaleRaw = int(b[scaleBase + half + group * 2])\n                        subScale = if scaleRaw > 127: scaleRaw - 256 else: scaleRaw\n                    subScale = .warp.shuffle(subScale, scaleLane16)\n                    let qlBase = sbStart + iteration * 64\n                    let qhBase = sbStart + 128 + iteration * 32\n                    let low0 = int(b[qlBase + posInGroup])\n                    let low32 = int(b[qlBase + posInGroup + 32])\n                    let nibble = if group == 0: low0 & 0xF elif group == 1: low32 & 0xF elif group == 2: (low0 >> 4) & 0xF else: (low32 >> 4) & 0xF\n                    let highByte = int(b[qhBase + posInGroup])\n                    let high = (highByte >> ((group * 2) as uint32)) & 3\n                    let quantized = subScale * ((nibble | (high << 4)) - 32)\n                    sum += a[row * k + inner] * ((quantized as float32) * dScale)\n                    base += warpLen\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
            scale_inner_guard = q8_scale_inner_guard,
        )
    } else if quantized_format == Some("q3_k") && decode_algorithm == "warp-broadcast" {
        format!(
            "        if m == 1 and .warp.size == 32:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let col = cell\n                var float32 sum = 0.0\n                let sub = lane >> 4\n                var int base = 0\n                while base < k:\n                    let sbStart = {block_byte_prefix}((col * k + base) >> 8) * 110\n                    var float32 dScale = 0.0\n                    if lane == 0:\n                        let dBits = int(b[sbStart + 108]) | (int(b[sbStart + 109]) << 8)\n                        let dSign = (dBits >> 15) & 1\n                        let dExponent = (dBits >> 10) & 0x1F\n                        let dFraction = dBits & 0x3FF\n                        if dExponent == 0:\n                            dScale = (dFraction as float32) / 16777216.0\n                        elif dExponent == 0x1F:\n                            dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                        else:\n                            dScale = (1.0 + (dFraction as float32) / 1024.0) * (((dExponent - 15) as float32).exp2())\n                        if dSign == 1:\n                            dScale = 0.0 - dScale\n                    dScale = .warp.shuffle(dScale, 0)\n                    var int subScaleAll = 0\n                    if lane < 16:\n                        let scaleWord = lane >> 2\n                        let scaleWordLane = lane & 3\n                        let scaleByte = int(b[sbStart + 96 + ((scaleWord & 1) << 2) + scaleWordLane])\n                        let scaleLow = if scaleWord < 2: scaleByte & 0xF else: (scaleByte >> 4) & 0xF\n                        let scaleHigh = (int(b[sbStart + 104 + scaleWordLane]) >> ((scaleWord << 1) as uint32)) & 3\n                        subScaleAll = (scaleLow | (scaleHigh << 4)) - 32\n                    let hm = int(b[sbStart + lane])\n                    var float32 sbAcc = 0.0\n                    for outer in 0..<2:\n                        let packed = int(b[sbStart + 32 + (outer << 5) + lane])\n                        for group in 0..<4:\n                            let elem = base + (outer << 7) + (group << 5) + lane\n                            let ss = .warp.shuffle(subScaleAll, (outer << 3) + (group << 1) + sub)\n                            if elem < k:\n                                let q = (packed >> ((group << 1) as uint32)) & 3\n                                let highMask = hm & ((1 as int) << ((outer * 4 + group) as uint32))\n                                let highOffset = if highMask == 0: 4 else: 0\n                                sbAcc += a[elem] * ((ss * (q - highOffset)) as float32)\n                    sum += sbAcc * dScale\n                    base += 256\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        elif m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let row = 0\n                let col = cell\n                var float32 sum = 0.0\n                var int base = 0\n                while base < k:\n                    let inner = base + lane\n                    let scaleLane16 = (lane >> 4) << 4\n                    let flat = col * k + inner\n                    let sbStart = {block_byte_prefix}(flat >> 8) * 110\n                    let position = flat & 255\n                    let outer = position >> 7\n                    let remainder = position & 127\n                    let group = remainder >> 5\n                    let within32 = remainder & 31\n                    let sub = within32 >> 4\n                    let posInGroup16 = within32 & 15\n                    var float32 dScale = 0.0\n                    if lane == 0:\n                        let dBits = int(b[sbStart + 108]) | (int(b[sbStart + 109]) << 8)\n                        let dSign = (dBits >> 15) & 1\n                        let dExponent = (dBits >> 10) & 0x1F\n                        let dFraction = dBits & 0x3FF\n                        if dExponent == 0:\n                            dScale = (dFraction as float32) / 16777216.0\n                        elif dExponent == 0x1F:\n                            dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                        else:\n                            dScale = (1.0 + (dFraction as float32) / 1024.0) * (((dExponent - 15) as float32).exp2())\n                        if dSign == 1:\n                            dScale = 0.0 - dScale\n                    dScale = .warp.shuffle(dScale, 0)\n                    var int subScale = 0\n                    if lane == scaleLane16{scale_inner_guard}:\n                        let scaleIndex = outer * 8 + group * 2 + sub\n                        let scaleWord = scaleIndex >> 2\n                        let scaleWordLane = scaleIndex & 3\n                        let scaleByte = int(b[sbStart + 96 + ((scaleWord & 1) << 2) + scaleWordLane])\n                        let scaleLow = if scaleWord < 2: scaleByte & 0xF else: (scaleByte >> 4) & 0xF\n                        let scaleHigh = (int(b[sbStart + 104 + scaleWordLane]) >> ((scaleWord << 1) as uint32)) & 3\n                        subScale = (scaleLow | (scaleHigh << 4)) - 32\n                    subScale = .warp.shuffle(subScale, scaleLane16)\n                    let packed = int(b[sbStart + 32 + (outer << 5) + (sub << 4) + posInGroup16])\n                    let q = (packed >> ((group << 1) as uint32)) & 3\n                    let highMask = int(b[sbStart + (sub << 4) + posInGroup16]) & ((1 as int) << ((outer * 4 + group) as uint32))\n                    let highOffset = if highMask == 0: 4 else: 0\n                    let quantized = subScale * (q - highOffset)\n                    sum += a[row * k + inner] * ((quantized as float32) * dScale)\n                    base += warpLen\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
            scale_inner_guard = q8_scale_inner_guard,
        )
    } else if quantized_format == Some("q2_k") && decode_algorithm == "warp-broadcast" {
        format!(
            "        if m == 1 and .warp.size == 32:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let col = cell\n                var float32 sum = 0.0\n                let sub = lane >> 4\n                var int base = 0\n                while base < k:\n                    let sbStart = {block_byte_prefix}((col * k + base) >> 8) * 84\n                    var float32 dScale = 0.0\n                    var float32 dMin = 0.0\n                    if lane == 0:\n                        let dBits = int(b[sbStart + 80]) | (int(b[sbStart + 81]) << 8)\n                        let dSign = (dBits >> 15) & 1\n                        let dExponent = (dBits >> 10) & 0x1F\n                        let dFraction = dBits & 0x3FF\n                        if dExponent == 0:\n                            dScale = (dFraction as float32) / 16777216.0\n                        elif dExponent == 0x1F:\n                            dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                        else:\n                            dScale = (1.0 + (dFraction as float32) / 1024.0) * (((dExponent - 15) as float32).exp2())\n                        if dSign == 1:\n                            dScale = 0.0 - dScale\n                        let dMinBits = int(b[sbStart + 82]) | (int(b[sbStart + 83]) << 8)\n                        let dmSign = (dMinBits >> 15) & 1\n                        let dmExponent = (dMinBits >> 10) & 0x1F\n                        let dmFraction = dMinBits & 0x3FF\n                        if dmExponent == 0:\n                            dMin = (dmFraction as float32) / 16777216.0\n                        elif dmExponent == 0x1F:\n                            dMin = if dmFraction == 0: (1.0 as float32) / ((dmExponent - 31) as float32) else: (0.0 as float32) / ((dmExponent - 31) as float32)\n                        else:\n                            dMin = (1.0 + (dmFraction as float32) / 1024.0) * (((dmExponent - 15) as float32).exp2())\n                        if dmSign == 1:\n                            dMin = 0.0 - dMin\n                    dScale = .warp.shuffle(dScale, 0)\n                    dMin = .warp.shuffle(dMin, 0)\n                    var int scByte = 0\n                    if lane < 16:\n                        scByte = int(b[sbStart + lane])\n                    var float32 accScale = 0.0\n                    var float32 accMin = 0.0\n                    for outer in 0..<2:\n                        let packed = int(b[sbStart + 16 + (outer << 5) + lane])\n                        for group in 0..<4:\n                            let elem = base + (outer << 7) + (group << 5) + lane\n                            let sb = .warp.shuffle(scByte, (outer << 3) + (group << 1) + sub)\n                            if elem < k:\n                                let q = (packed >> ((group << 1) as uint32)) & 3\n                                let av = a[elem]\n                                accScale += av * (((sb & 0xF) * q) as float32)\n                                accMin += av * ((sb >> 4) as float32)\n                    sum += dScale * accScale - dMin * accMin\n                    base += 256\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        elif m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            if cell < n:\n                let row = 0\n                let col = cell\n                var float32 sum = 0.0\n                var int base = 0\n                while base < k:\n                    let inner = base + lane\n                    let scaleLane16 = (lane >> 4) << 4\n                    let flat = col * k + inner\n                    let sbStart = {block_byte_prefix}(flat >> 8) * 84\n                    let position = flat & 255\n                    let outer = position >> 7\n                    let remainder = position & 127\n                    let group = remainder >> 5\n                    let within32 = remainder & 31\n                    let sub = within32 >> 4\n                    let posInGroup16 = within32 & 15\n                    var float32 dScale = 0.0\n                    var float32 dMin = 0.0\n                    if lane == 0:\n                        let dBits = int(b[sbStart + 80]) | (int(b[sbStart + 81]) << 8)\n                        let dSign = (dBits >> 15) & 1\n                        let dExponent = (dBits >> 10) & 0x1F\n                        let dFraction = dBits & 0x3FF\n                        if dExponent == 0:\n                            dScale = (dFraction as float32) / 16777216.0\n                        elif dExponent == 0x1F:\n                            dScale = if dFraction == 0: (1.0 as float32) / ((dExponent - 31) as float32) else: (0.0 as float32) / ((dExponent - 31) as float32)\n                        else:\n                            dScale = (1.0 + (dFraction as float32) / 1024.0) * (((dExponent - 15) as float32).exp2())\n                        if dSign == 1:\n                            dScale = 0.0 - dScale\n                        let dMinBits = int(b[sbStart + 82]) | (int(b[sbStart + 83]) << 8)\n                        let dmSign = (dMinBits >> 15) & 1\n                        let dmExponent = (dMinBits >> 10) & 0x1F\n                        let dmFraction = dMinBits & 0x3FF\n                        if dmExponent == 0:\n                            dMin = (dmFraction as float32) / 16777216.0\n                        elif dmExponent == 0x1F:\n                            dMin = if dmFraction == 0: (1.0 as float32) / ((dmExponent - 31) as float32) else: (0.0 as float32) / ((dmExponent - 31) as float32)\n                        else:\n                            dMin = (1.0 + (dmFraction as float32) / 1024.0) * (((dmExponent - 15) as float32).exp2())\n                        if dmSign == 1:\n                            dMin = 0.0 - dMin\n                    dScale = .warp.shuffle(dScale, 0)\n                    dMin = .warp.shuffle(dMin, 0)\n                    var int scaleByte = 0\n                    if lane == scaleLane16{scale_inner_guard}:\n                        scaleByte = int(b[sbStart + (outer << 3) + (group << 1) + sub])\n                    scaleByte = .warp.shuffle(scaleByte, scaleLane16)\n                    let packed = int(b[sbStart + 16 + (outer << 5) + (sub << 4) + posInGroup16])\n                    let q = (packed >> ((group << 1) as uint32)) & 3\n                    let minimum = dMin * ((scaleByte >> 4) as float32)\n                    let quantized = (scaleByte & 0xF) * q\n                    sum += a[row * k + inner] * ((quantized as float32) * dScale - minimum)\n                    base += warpLen\n                var int offset = warpLen / 2\n                while offset > 0:\n                    sum += .warp.shuffleXor(sum, offset)\n                    offset /= 2\n                if lane == 0:\n                    c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
            product = nested_scalar_product,
            scale_inner_guard = q8_scale_inner_guard,
        )
    } else if warp_decode {
        format!(
            "        if m == 1:\n            let lane = .warp.lane\n            let warpLen = .warp.size\n            let warpInBlock = .thread.x / warpLen\n            let warpsPerBlock = .blockDim.x / warpLen\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = blockIndex * warpsPerBlock + warpInBlock\n            let row = 0\n            let col = cell\n            var float32 sum = 0.0\n            var int inner = lane\n            while inner < k:\n                if cell < n:\n{product}                inner += warpLen\n            var int offset = warpLen / 2\n            while offset > 0:\n                sum += .warp.shuffleXor(sum, offset)\n                offset /= 2\n            if cell < n:\n                if lane == 0:\n                    c[col] = sum + {bias}\n        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            product = warp_product,
            bias = if has_bias { "bias[col]" } else { "0.0" },
            initial = initial,
        )
    } else {
        format!(
            "        let blockIndex = .block.x + .block.y * .gridDim.x\n        let cell = .thread.x + blockIndex * .blockDim.x\n        if cell < m * n:\n            let row = cell / n\n            let col = cell % n\n            var float32 sum = {initial}\n            for inner in 0..<k:\n{product}            c[row * n + col] = sum\n",
            initial = initial,
            product = product,
        )
    };
    if portable_tiled {
        let scalar_prefill = format!(
            "        else:\n            let blockIndex = .block.x + .block.y * .gridDim.x\n            let cell = .thread.x + blockIndex * .blockDim.x\n            if cell < m * n:\n                let row = cell / n\n                let col = cell % n\n                var float32 sum = {initial}\n                for inner in 0..<k:\n{product}                c[row * n + col] = sum\n",
            initial = initial,
            product = nested_scalar_product,
        );
        // Stage exactly one dequantized weight per thread. The expression is
        // derived from the scalar decoder so all packed layouts keep one source
        // of truth and accumulation order remains inner-K order.
        let tiled_dequant = product
            .lines()
            .map(|line| format!("    {line}\n"))
            .collect::<String>()
            .replace(
                "                    sum += a[row * k + inner] * ",
                "                    bTile[width = tx, height = ty] = ",
            );
        let tiled_prefill = format!(
            "        else:\n            let tx = .thread.x % 16\n            let ty = .thread.x / 16\n            let row = .block.y * 16 + ty\n            let col = .block.x * 16 + tx\n            var float32 sum = 0.0\n            let tileCount = (k + 15) / 16\n            for tile in 0..<tileCount:\n                let aCol = tile * 16 + tx\n                let bRow = tile * 16 + ty\n                if row < m and aCol < k:\n                    aTile[width = tx, height = ty] = a[row * k + aCol]\n                else:\n                    aTile[width = tx, height = ty] = 0.0\n                if col < n and bRow < k:\n                    let inner = bRow\n{tiled_dequant}                else:\n                    bTile[width = tx, height = ty] = 0.0\n                sync\n                for inner in 0..<16:\n                    sum += aTile[width = inner, height = ty] * bTile[width = tx, height = inner]\n                sync\n            if row < m and col < n:\n                c[row * n + col] = sum + {bias}\n",
            bias = if has_bias { "bias[col]" } else { "0.0" },
        );
        let wmma_prefill = if tensor_config.cuda_half_wmma_prefill {
            // Same generic dequantizer as the portable tile, retargeted at 64x64 output
            // tiles: each thread stages four activations and four dequantized weights per
            // 16-deep K stage; the multiply itself is the `__boring_wmma_*` intrinsics,
            // expanded to half WMMA by the CUDA device emitter.
            let dequant = {
                // Preserve relative indentation of the decoder (it is nested Python-style).
                let base = product.lines().filter(|l| !l.trim().is_empty()).map(|l| l.len() - l.trim_start_matches(' ').len()).min().unwrap_or(0);
                product.lines().map(|line| {
                    let extra = line.len() - line.trim_start_matches(' ').len() - base;
                    format!("{}{}\n", " ".repeat(24 + extra), line.trim_start_matches(' '))
                }).collect::<String>()
            }.replace(
                "sum += a[row * k + inner] * ",
                "bTile[width = bc, height = bk] = ",
            ).replace(
                "bTile[width = tx, height = ty] = ",
                "bTile[width = bc, height = bk] = ",
            );
            Some(format!(
                "        else:\n            __boring_wmma_init()\n            let tileCount = (k + 15) / 16\n            for tile in 0..<tileCount:\n                for part in 0..<4:\n                    let aIndex = .thread.x + part * 256\n                    let ar = aIndex / 16\n                    let ak = aIndex % 16\n                    let aRow = .block.y * 64 + ar\n                    let aCol = tile * 16 + ak\n                    if aRow < m and aCol < k:\n                        aTile[width = ak, height = ar] = a[aRow * k + aCol]\n                    else:\n                        aTile[width = ak, height = ar] = 0.0\n                    let bIndex = .thread.x + part * 256\n                    let bk = bIndex / 64\n                    let bc = bIndex % 64\n                    let col = .block.x * 64 + bc\n                    let inner = tile * 16 + bk\n                    if col < n and inner < k:\n{dequant}                    else:\n                        bTile[width = bc, height = bk] = 0.0\n                sync\n                __boring_wmma_step(aTile, bTile)\n                sync\n            __boring_wmma_store(c, m, n)\n"
            ))
        } else { None };
        // K-quant (warp-decode) bodies reuse `warp_product` in their prefill loop, so the
        // nested-product spelling above does not match them; try that one too.
        let warp_scalar_prefill = scalar_prefill.replace(&nested_scalar_product, &warp_product);
        let matched_prefill = if body.contains(&scalar_prefill) { &scalar_prefill } else { &warp_scalar_prefill };
        let blocked_prefill = if metal_blocked_format(tensor_config, quantized_format) {
            Some(format!("        else:\n            __boring_metal_blocked_prefill_{}()\n", quantized_format.unwrap()))
        } else { None };
        body = body.replacen(matched_prefill, wmma_prefill.as_deref().or(blocked_prefill.as_deref()).unwrap_or(&tiled_prefill), 1);
        if metal_rows_decode_format(tensor_config, quantized_format) {
            let format = quantized_format.unwrap();
            body = format!("        if m == 1:\n            __boring_metal_rows_decode_{format}()\n        else:\n            __boring_metal_blocked_prefill_{format}()\n");
        }
    }
    let tile_fields = if portable_tiled && metal_blocked_format(tensor_config, quantized_format) {
        "" // the blocked kernel declares its own threadgroup scratch
    } else if portable_tiled && tensor_config.cuda_half_wmma_prefill {
        "    mut [float32, width = 16, height = 64]'actor aTile\n    mut [float32, width = 64, height = 16]'actor bTile\n"
    } else if portable_tiled {
        "    mut [float32, width = 16, height = 16]'actor aTile\n    mut [float32, width = 16, height = 16]'actor bTile\n"
    } else { "" };
    if element == TensorElement::Float16 {
        body = body
            .replace("a[row * k + inner] *", "(a[row * k + inner] as float32) *")
            .replace("bias[col]", "(bias[col] as float32)")
            .replace("c[col] = sum + (bias[col] as float32)", "c[col] = float16(sum + (bias[col] as float32))")
            .replace("c[col] = sum + 0.0", "c[col] = float16(sum)")
            .replace("c[row * n + col] = sum + (bias[col] as float32)", "c[row * n + col] = float16(sum + (bias[col] as float32))")
            .replace("c[row * n + col] = sum + 0.0", "c[row * n + col] = float16(sum)")
            .replace("c[row * n + col] = sum\n", "c[row * n + col] = float16(sum)\n");
    }
    let source = format!(
        "kernel {name}:\n    let [{scalar_type}]'{qa} a\n    let [{weight_type}]'{qb} b\n{bias_field}    mut [{scalar_type}]'{qc} c\n    let int m\n    let int n\n    let int k\n{offset_field}{tile_fields}    init([{scalar_type}]'{qa} input_a, [{weight_type}]'{qb} input_b{bias_param}, int input_m, int input_n, int input_k{offset_param}):\n        a = input_a\n        b = input_b\n{bias_assign}        c = [..<input_m * input_n]\n        m = input_m\n        n = input_n\n        k = input_k\n{offset_assign}    def ():\n{body}",
        qa = qual_source(&quals[0]), qb = qual_source(&quals[1]), qc = qual_source(&quals[2]),
    );
    let parsed = crate::parser::parse(
        crate::lexer::lex(&source).map_err(|e| format!("dynamic tensor kernel lex error: {e:?}"))?
    ).map_err(|e| format!("dynamic tensor kernel parse error: {}", e.msg()))?;
    match parsed.items.into_iter().next() {
        Some(Item::Kernel(kernel)) => Ok(kernel),
        _ => Err("dynamic tensor kernel synthesis produced no kernel".into()),
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_dynamic_moe_kernel(
    name: &str,
    quals: [GpuQual; 4],
    ids_type: &str,
    quantized_format: Option<&str>,
    element: TensorElement,
    tensor_config: &TensorLinearConfig,
    weight_is_f16: bool,
    native_metal_moe: bool,
) -> Result<KernelDecl, String> {
    let scalar_type = if element == TensorElement::Float16 { "float16" } else { "float32" };
    let weight_type = if weight_is_f16 { "float16" } else if quantized_format.is_some() { "uint8" } else { scalar_type };
    let body = if native_metal_moe {
        let suffix = match quantized_format {
            Some("q8_0") => match tensor_config.algorithm(Some("q8_0"), true) {
                "rows" => "q8_0_rows",
                "split-k" => "q8_0_splitk",
                _ => "q8_0_splitk",
            },
            Some(fmt) => fmt,
            None => "f32",
        };
        format!("        __boring_metal_moe_linear_{suffix}()\n")
    } else {
        let elem_bytes = if weight_is_f16 || element == TensorElement::Float16 { 2 } else { 4 };
        let geometry = quantized_format.and_then(crate::tensor_formats::quantized_linear_geometry);
        let expert_offset_setup = if quantized_format.is_some() && !weight_is_f16 {
            let block_bytes = geometry.map_or(0, |g| g.block_bytes);
            let block_elements = geometry.map_or(32, |g| g.block_elements);
            let expert_bytes = if matches!(quantized_format, Some("f16" | "bf16")) {
                "n * k * 2".to_string()
            } else {
                format!("(n * k / {block_elements}) * {block_bytes}")
            };
            format!("                let expertBase = byte_offset + expert * ({expert_bytes})\n")
        } else {
            format!("                let expertBase = byte_offset / {elem_bytes} + expert * n * k\n")
        };
        let product = format!(
            "    {}",
            build_quantized_product(
                quantized_format, weight_is_f16, element,
                "expertBase + ", "expertBase + ", "col * k", "a[row * k + inner]",
            ).replace("\n                ", "\n                    ")
        );
        format!(
            "        let blockIndex = .block.x + .block.y * .gridDim.x\n        let cell = .thread.x + blockIndex * .blockDim.x\n        if cell < count * n:\n            let slot = cell / n\n            let col = cell % n\n            let row = slot / (count / m)\n            let expert = int(ids[slot])\n            if expert < 0:\n                c[slot * n + col] = 0.0\n            else:\n{expert_offset_setup}                var float32 sum = 0.0\n                for inner in 0..<k:\n{product}                c[slot * n + col] = sum\n"
        )
    };
    let source = format!(
        "kernel {name}:\n    let [{scalar_type}]'{qa} a\n    let [{weight_type}]'{qb} b\n    let [{ids_type}]'{qc} ids\n    mut [{scalar_type}]'{qd} c\n    let int m\n    let int n\n    let int k\n    let int count\n    let int byte_offset\n    init([{scalar_type}]'{qa} input_a, [{weight_type}]'{qb} input_b, [{ids_type}]'{qc} input_ids, int input_m, int input_n, int input_k, int input_count, int input_byte_offset):\n        a = input_a\n        b = input_b\n        ids = input_ids\n        c = [..<input_count * input_n]\n        m = input_m\n        n = input_n\n        k = input_k\n        count = input_count\n        byte_offset = input_byte_offset\n    def ():\n{body}",
        qa = qual_source(&quals[0]), qb = qual_source(&quals[1]), qc = qual_source(&quals[2]), qd = qual_source(&quals[3]),
    );
    let parsed = crate::parser::parse(
        crate::lexer::lex(&source).map_err(|e| format!("dynamic moe tensor kernel lex error: {e:?}"))?
    ).map_err(|e| format!("dynamic moe tensor kernel parse error: {}", e.msg()))?;
    match parsed.items.into_iter().next() {
        Some(Item::Kernel(kernel)) => Ok(kernel),
        _ => Err("dynamic moe tensor kernel synthesis produced no kernel".into()),
    }
}

fn parse_replacement(name: &str, instance: &str, operands: [&str; 3], spec: &Spec, config: &TensorLinearConfig) -> Result<Vec<Item>, String> {
    let (tile_rows, tile_cols, block) = fixed_geometry(spec, config);
    let gx = spec.n.div_ceil(tile_cols);
    let gy = spec.m.div_ceil(tile_rows);
    let source = format!(
        "mut {instance} = {name}({a}, {b}, {c})\nkernel:\n    {instance}(block = {block}, grid = ({gx}, {gy}))\n{c} = {instance}.c\n",
        a = operands[0], b = operands[1], c = operands[2],
    );
    crate::parser::parse(crate::lexer::lex(&source).map_err(|e| format!("tensor dispatch lex error: {e:?}"))?)
        .map(|program| program.items)
        .map_err(|e| format!("tensor dispatch parse error: {}", e.msg()))
}

fn parse_replacement_stmts(name: &str, instance: &str, operands: [&str; 3], spec: &Spec, config: &TensorLinearConfig) -> Result<Vec<Stmt>, String> {
    let (tile_rows, tile_cols, block) = fixed_geometry(spec, config);
    let gx = spec.n.div_ceil(tile_cols);
    let gy = spec.m.div_ceil(tile_rows);
    let source = format!(
        "def __tensor_wrapper():\n    mut {instance} = {name}({a}, {b}, {c})\n    kernel:\n        {instance}(block = {block}, grid = ({gx}, {gy}))\n    {c} = {instance}.c\n",
        a = operands[0], b = operands[1], c = operands[2],
    );
    let parsed = crate::parser::parse(
        crate::lexer::lex(&source).map_err(|e| format!("tensor dispatch lex error: {e:?}"))?
    ).map_err(|e| format!("tensor dispatch parse error: {}", e.msg()))?;
    match parsed.items.into_iter().next() {
        Some(Item::Fn(function)) => Ok(function.body),
        _ => Err("tensor dispatch synthesis produced no function body".into()),
    }
}

fn build_weight_and_offset_guard(
    weight: &str,
    n: &str,
    k: &str,
    format: Option<&str>,
    weight_is_f16: bool,
    element: TensorElement,
    offset_var: Option<&str>,
) -> String {
    let elem_bytes = if weight_is_f16 || element == TensorElement::Float16 { 2 } else { 4 };
    let mut guards = String::new();
    if let Some(ov) = offset_var {
        guards.push_str(&format!("    guard {ov} >= 0 else throw \"tensor byte_offset must be non-negative\"\n"));
        if (format.is_none() || weight_is_f16) && elem_bytes > 1 {
            guards.push_str(&format!("    guard {ov} % {elem_bytes} == 0 else throw \"tensor byte_offset must be a multiple of {elem_bytes}\"\n"));
        }
    }
    if let Some(fmt) = format {
        if !weight_is_f16 {
            let geometry = crate::tensor_formats::quantized_linear_geometry(fmt).unwrap();
            let block_bytes = geometry.block_bytes;
            let block_elements = geometry.block_elements;
            guards.push_str(&format!(
                "    guard {k} % {block_elements} == 0 else throw \"quantized tensor dimension k must be a multiple of {block_elements}\"\n"
            ));
            if let Some(ov) = offset_var {
                guards.push_str(&format!(
                    "    guard {ov} + ({n} * {k} / {block_elements}) * {block_bytes} <= {weight}.length else throw \"quantized tensor weight length mismatch\"\n"
                ));
            } else {
                guards.push_str(&format!(
                    "    guard {weight}.length == ({n} * {k} / {block_elements}) * {block_bytes} else throw \"quantized tensor weight length mismatch\"\n"
                ));
            }
        } else if let Some(ov) = offset_var {
            guards.push_str(&format!(
                "    guard {ov} / {elem_bytes} + {n} * {k} <= {weight}.length else throw \"tensor weight length mismatch\"\n"
            ));
        } else {
            guards.push_str(&format!(
                "    guard {weight}.length == {n} * {k} else throw \"tensor weight length mismatch\"\n"
            ));
        }
    } else if let Some(ov) = offset_var {
        guards.push_str(&format!(
            "    guard {ov} / {elem_bytes} + {n} * {k} <= {weight}.length else throw \"tensor weight length mismatch\"\n"
        ));
    } else {
        guards.push_str(&format!(
            "    guard {weight}.length == {n} * {k} else throw \"tensor weight length mismatch\"\n"
        ));
    }
    guards
}

fn parse_dynamic_wrapper_body(source: &str, byte_offset: Option<(&str, &Expr)>) -> Result<Vec<Stmt>, String> {
    let parsed = crate::parser::parse(
        crate::lexer::lex(source).map_err(|e| format!("dynamic tensor dispatch lex error: {e:?}"))?
    ).map_err(|e| format!("dynamic tensor dispatch parse error: {}", e.msg()))?;
    let mut body = match parsed.items.into_iter().next() {
        Some(Item::Fn(function)) => function.body,
        _ => return Err("dynamic tensor dispatch synthesis produced no function body".into()),
    };
    if let Some((var_name, expr)) = byte_offset {
        for stmt in &mut body {
            if let Stmt::Let(binding) = stmt {
                if binding.name == var_name {
                    binding.value = Some(expr.clone());
                    break;
                }
            }
        }
    }
    Ok(body)
}

#[allow(clippy::too_many_arguments)]
fn parse_dynamic_replacement_stmts(
    name: &str,
    instance: &str,
    call: &DynamicLinearCall<'_>,
    element: TensorElement,
    tensor_config: &TensorLinearConfig,
    q8_entrypoints: Option<(&str, &str, &str, &str)>,
    weight_is_f16: bool,
) -> Result<Vec<Stmt>, String> {
    let offset_var = call.byte_offset.as_ref().map(|_| format!("{instance}_byte_offset"));
    let offset_decl = offset_var.as_ref().map(|ov| format!("    let int {ov} = 0\n")).unwrap_or_default();
    let offset_arg = offset_var.as_ref().map(|ov| format!(", {ov}")).unwrap_or_default();
    let bias_guard = call.bias.map(|bias| format!("    guard {bias}.length == {{n}} else throw \"tensor bias length mismatch\"\n")).unwrap_or_default().replace("{n}", &call.n);
    let bias_arg = call.bias.map(|bias| format!("{bias}, ")).unwrap_or_default();
    let weight_guard = build_weight_and_offset_guard(
        call.operands[1], &call.n, &call.k, call.format, weight_is_f16, element, offset_var.as_deref(),
    );
    let decode_algorithm = tensor_config.algorithm(call.format, true);
    let warp_decode = match call.format {
        Some("q8_0" | "q5_0" | "q4_0" | "iq4_nl" | "q6_k" | "q4_k" | "q3_k" | "q2_k" | "q5_k" | "q5_1" | "q4_1" | "f16" | "bf16") | None => matches!(decode_algorithm, "auto" | "warp" | "warp-broadcast"),
        _ => false,
    };
    let warps_per_block = 256 / tensor_config.target_warp_width.max(1);
    let multi_row_16 = (call.format == Some("q8_0") && matches!(decode_algorithm, "auto" | "warp-broadcast"))
        || (matches!(call.format, Some("q4_k" | "q6_k")) && decode_algorithm == "warp-broadcast");
    let rows_per_block = if multi_row_16 { 16 } else { warps_per_block };
    let dispatch = if warp_decode {
        format!("    let {instance}_blocks = if {m} == 1: ({n} + {tail}) / {rows_per_block} else: ({m} * {n} + 255) / 256\n", instance = instance, m = call.m, n = call.n, tail = rows_per_block - 1)
    } else {
        String::new()
    };
    let grid = if warp_decode {
        format!("{instance}_blocks")
    } else {
        format!("({m} * {n} + 255) / 256", m = call.m, n = call.n)
    };
    let native_float = tensor_config.native_dynamic_float_linear
        && call.format.is_none()
        && element == TensorElement::Float32;
    let native_packed = tensor_config.native_dynamic_q8_linear
        && element == TensorElement::Float32
        && matches!(call.format, Some("q8_0" | "q4_k" | "q5_k" | "q6_k"))
        && matches!(tensor_config.algorithm(call.format, false), "auto" | "native")
        && !(call.format == Some("q8_0") && decode_algorithm == "scalar")
        && !(call.format == Some("q5_k") && decode_algorithm == "scalar");
    let native_scalar_decode = native_packed && decode_algorithm == "scalar";
    let native_prefill_rows = if matches!(tensor_config.prefill_precision.as_deref(), Some("half" | "mixed")) { 128 } else { 64 };
    let native_prefill_columns = 64;
    let portable_tiled_enabled = if call.format.is_some() {
        tensor_config.portable_tiled_dynamic_quantized_linear
    } else {
        tensor_config.portable_tiled_dynamic_float_linear || tensor_config.portable_tiled_dynamic_quantized_linear
    };
    let portable_tiled = portable_tiled_enabled
        && !native_packed
        && matches!(tensor_config.algorithm(call.format, false), "auto" | "native")
        && matches!(decode_algorithm, "auto" | "warp" | "warp-broadcast");
    let launch = if native_float && tensor_config.single_launch_float_linear {
        format!("    kernel:\n        {instance}(block = 256, grid = {grid})\n")
    } else if native_float {
        format!("    if {m} == 1:\n        kernel:\n            {instance}(block = 256, grid = ({n} + 31) / 32)\n    elif {k} % 8 == 0:\n        kernel:\n            {instance}(block = 32, grid = (({n} + 7) / 8, ({m} + 7) / 8))\n    else:\n        kernel:\n            {instance}(block = 256, grid = {grid})\n", m = call.m, n = call.n, k = call.k)
    } else if native_scalar_decode {
        format!("    if {m} == 1:\n        kernel:\n            {instance}(block = 256, grid = ({n} + 255) / 256)\n    else:\n        kernel:\n            {instance}(block = 256, grid = (({n} + {col_tail}) / {native_prefill_columns}, ({m} + {row_tail}) / {native_prefill_rows}))\n", m = call.m, n = call.n, col_tail = native_prefill_columns - 1, row_tail = native_prefill_rows - 1)
    } else if native_packed && matches!(call.format, Some("q4_k" | "q5_k")) {
        let rows_per_block = 8 * Q4K_ROWS_PER_SIMDGROUP;
        format!("    if {m} == 1:\n        kernel:\n            {instance}(block = 256, grid = ({n} + {tail}) / {rows_per_block})\n    else:\n        kernel:\n            {instance}(block = 256, grid = (({n} + {col_tail}) / {native_prefill_columns}, ({m} + {row_tail}) / {native_prefill_rows}))\n", m = call.m, n = call.n, tail = rows_per_block - 1, col_tail = native_prefill_columns - 1, row_tail = native_prefill_rows - 1)
    } else if native_packed && call.format == Some("q6_k") {
        let rows_per_block = 8 * Q6K_ROWS_PER_SIMDGROUP;
        format!("    if {m} == 1:\n        kernel:\n            {instance}(block = 256, grid = ({n} + {tail}) / {rows_per_block})\n    else:\n        kernel:\n            {instance}(block = 256, grid = (({n} + {col_tail}) / {native_prefill_columns}, ({m} + {row_tail}) / {native_prefill_rows}))\n", m = call.m, n = call.n, tail = rows_per_block - 1, col_tail = native_prefill_columns - 1, row_tail = native_prefill_rows - 1)
    } else if native_packed {
        let rows_per_block = 8 * Q8_ROWS_PER_SIMDGROUP;
        if call.format == Some("q8_0") && !matches!(tensor_config.prefill_precision.as_deref(), Some("half" | "mixed")) {
            format!("    if {m} == 1:\n        if {n} <= 256 and {k} <= 2048:\n            kernel:\n                {instance}(block = 128, grid = ({n} + 1) / 2)\n        else:\n            kernel:\n                {instance}(block = 256, grid = ({n} + {tail}) / {rows_per_block})\n    else:\n        kernel:\n            {instance}(block = 256, grid = (({n} + {col_tail}) / {native_prefill_columns}, ({m} + {row_tail}) / {native_prefill_rows}))\n", m = call.m, n = call.n, k = call.k, tail = rows_per_block - 1, col_tail = native_prefill_columns - 1, row_tail = native_prefill_rows - 1)
        } else {
            format!("    if {m} == 1:\n        kernel:\n            {instance}(block = 256, grid = ({n} + {tail}) / {rows_per_block})\n    else:\n        kernel:\n            {instance}(block = 256, grid = (({n} + {col_tail}) / {native_prefill_columns}, ({m} + {row_tail}) / {native_prefill_rows}))\n", m = call.m, n = call.n, tail = rows_per_block - 1, col_tail = native_prefill_columns - 1, row_tail = native_prefill_rows - 1)
        }
    } else if portable_tiled && metal_blocked_format(tensor_config, call.format) {
        let decode_grid = if metal_rows_decode_format(tensor_config, call.format) {
            format!("({} + 31) / 32", call.n)
        } else {
            format!("({} + {}) / {warps_per_block}", call.n, warps_per_block - 1)
        };
        format!("    if {m} == 1:\n        kernel:\n            {instance}(block = 256, grid = {decode_grid})\n    else:\n        kernel:\n            {instance}(block = 256, grid = (({n} + 63) / 64, ({m} + 63) / 64))\n", m = call.m, n = call.n)
    } else if portable_tiled && tensor_config.cuda_half_wmma_prefill {
        format!("    if {m} == 1:\n        kernel:\n            {instance}(block = 256, grid = ({n} + {tail}) / {warps_per_block})\n    else:\n        kernel:\n            {instance}(block = 256, grid = (({n} + 63) / 64, ({m} + 63) / 64))\n", m = call.m, n = call.n, tail = warps_per_block - 1)
    } else if portable_tiled {
        format!("    if {m} == 1:\n        kernel:\n            {instance}(block = 256, grid = ({n} + {tail}) / {warps_per_block})\n    else:\n        kernel:\n            {instance}(block = 256, grid = (({n} + 15) / 16, ({m} + 15) / 16))\n", m = call.m, n = call.n, tail = warps_per_block - 1)
    } else {
        format!("    kernel:\n        {instance}(block = 256, grid = {grid})\n")
    };
    let common = format!(
        "def __tensor_wrapper() throws:\n{offset_decl}    guard {m} > 0 else throw \"tensor dimension m must be positive\"\n    guard {n} > 0 else throw \"tensor dimension n must be positive\"\n    guard {k} > 0 else throw \"tensor dimension k must be positive\"\n    guard {a}.length == {m} * {k} else throw \"tensor left operand length mismatch\"\n{weight_guard}{bias_guard}    guard {c}.length == {m} * {n} else throw \"tensor destination length mismatch\"\n",
        a = call.operands[0], c = call.operands[2], m = call.m, n = call.n, k = call.k,
    );
    let source = if let Some((decode_name, decode_instance, prefill_name, prefill_instance)) = q8_entrypoints {
        let prefill_rows = native_prefill_rows;
        let decode_launch = match decode_algorithm {
            "split-k" => format!("        kernel:\n            {decode_instance}(block = 128, grid = ({{n}} + 1) / 2)\n"),
            "rows" => format!("        kernel:\n            {decode_instance}(block = 256, grid = ({{n}} + 31) / 32)\n"),
            _ => format!("        kernel:\n            {decode_instance}(block = 128, grid = ({{n}} + 1) / 2)\n"),
        }.replace("{n}", &call.n).replace("{k}", &call.k);
        format!(
            "{common}    if {m} == 1:\n        mut {decode_instance} = {decode_name}({a}, {b}, {bias_arg}{m}, {n}, {k}{offset_arg})\n{decode_launch}        {c} = {decode_instance}.c\n    else:\n        mut {prefill_instance} = {prefill_name}({a}, {b}, {bias_arg}{m}, {n}, {k}{offset_arg})\n        kernel:\n            {prefill_instance}(block = 256, grid = (({n} + 63) / 64, ({m} + {prefill_tail}) / {prefill_rows}))\n        {c} = {prefill_instance}.c\n",
            a = call.operands[0], b = call.operands[1], c = call.operands[2], m = call.m, n = call.n, k = call.k,
            prefill_tail = prefill_rows - 1,
        )
    } else {
        format!(
            "{common}    mut {instance} = {name}({a}, {b}, {bias_arg}{m}, {n}, {k}{offset_arg})\n{dispatch}{launch}    {c} = {instance}.c\n",
            a = call.operands[0], b = call.operands[1], c = call.operands[2], m = call.m, n = call.n, k = call.k,
        )
    };
    parse_dynamic_wrapper_body(&source, offset_var.as_deref().zip(call.byte_offset.as_ref()))
}

#[allow(clippy::too_many_arguments)]
fn parse_moe_replacement_stmts(
    name: &str,
    instance: &str,
    call: &DynamicMoeLinearCall<'_>,
    element: TensorElement,
    tensor_config: &TensorLinearConfig,
    weight_is_f16: bool,
    native_metal_moe: bool,
) -> Result<Vec<Stmt>, String> {
    let offset_var = format!("{instance}_byte_offset");
    let offset_decl = format!("    let int {offset_var} = 0\n");
    let weight_guard = build_weight_and_offset_guard(
        call.w, &call.n, &call.k, call.format, weight_is_f16, element, Some(&offset_var),
    );
    let launch = if native_metal_moe {
        let decode_algorithm = tensor_config.algorithm(call.format, true);
        let (block, grid_x) = match call.format {
            Some("q4_k" | "q5_k") => {
                let rows = 8 * Q4K_ROWS_PER_SIMDGROUP;
                (256, format!("({n} + {tail}) / {rows}", n = call.n, tail = rows - 1))
            }
            Some("q6_k") => {
                let rows = 8 * Q6K_ROWS_PER_SIMDGROUP;
                (256, format!("({n} + {tail}) / {rows}", n = call.n, tail = rows - 1))
            }
            Some("q8_0") if decode_algorithm != "rows" => {
                (128, format!("({n} + 1) / 2", n = call.n))
            }
            _ => (256, format!("({n} + 31) / 32", n = call.n)),
        };
        format!("    kernel:\n        {instance}(block = {block}, grid = ({grid_x}, {count}))\n", count = call.count)
    } else {
        format!("    kernel:\n        {instance}(block = 256, grid = ({count} * {n} + 255) / 256)\n", count = call.count, n = call.n)
    };
    let source = format!(
        "def __tensor_wrapper() throws:\n{offset_decl}    guard {m} > 0 else throw \"tensor dimension m must be positive\"\n    guard {n} > 0 else throw \"tensor dimension n must be positive\"\n    guard {k} > 0 else throw \"tensor dimension k must be positive\"\n    guard {count} > 0 else throw \"moe_linear count must be positive\"\n    guard {count} % {m} == 0 else throw \"moe_linear count must be a multiple of m\"\n    guard {x}.length == {m} * {k} else throw \"tensor left operand length mismatch\"\n    guard {ids}.length == {count} else throw \"moe_linear expert ids length mismatch\"\n{weight_guard}    guard {y}.length == {count} * {n} else throw \"tensor destination length mismatch\"\n    mut {instance} = {name}({x}, {w}, {ids}, {m}, {n}, {k}, {count}, {offset_var})\n{launch}    {y} = {instance}.c\n",
        x = call.x, w = call.w, ids = call.ids, y = call.y, m = call.m, n = call.n, k = call.k, count = call.count,
    );
    parse_dynamic_wrapper_body(&source, call.byte_offset.as_ref().map(|expr| (offset_var.as_str(), expr)))
}

fn host_call(expr: &Expr) -> Option<(&str, [&str; 3])> {
    let ExprKind::MethodCall(receiver, method, args) = &expr.kind else { return None };
    if !matches!(method.as_str(), "matmul" | "mma" | "linear") || args.len() != 3 { return None; }
    if !matches!(&receiver.kind, ExprKind::Field(gpu, ns)
        if ns == "tensor" && matches!(&gpu.kind, ExprKind::Var(name) if name == "gpu")) { return None; }
    let names: Option<Vec<&str>> = args.iter().map(|arg| match &arg.value.kind {
        ExprKind::Var(name) => Some(name.as_str()),
        _ => None,
    }).collect();
    names?.try_into().ok().map(|names| (method.as_str(), names))
}

fn item_uses_host_tensor(item: &Item) -> bool {
    match item {
        Item::Fn(function) => function.body.iter().any(stmt_uses_host_tensor),
        Item::Stmt(stmt) => stmt_uses_host_tensor(stmt),
        _ => false,
    }
}

fn stmt_uses_host_tensor(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Expr(expr) => host_call(expr).is_some() || dynamic_linear_call(expr).is_some() || dynamic_moe_linear_call(expr).is_some(),
        Stmt::If(value) => value.branches.iter().any(|(_, body)| body.iter().any(stmt_uses_host_tensor))
            || value.else_body.as_ref().is_some_and(|body| body.iter().any(stmt_uses_host_tensor)),
        Stmt::While(value) => value.body.iter().any(stmt_uses_host_tensor),
        Stmt::For(value) => value.body.iter().any(stmt_uses_host_tensor),
        Stmt::Loop(value) => value.body.iter().any(stmt_uses_host_tensor),
        Stmt::DoWhile(value) => value.body.iter().any(stmt_uses_host_tensor),
        Stmt::IfLet(value) => value.then_body.iter().any(stmt_uses_host_tensor)
            || value.elif_branches.iter().any(|branch| branch.body.iter().any(stmt_uses_host_tensor))
            || value.else_body.as_ref().is_some_and(|body| body.iter().any(stmt_uses_host_tensor)),
        Stmt::WhileLet(value) => value.body.iter().any(stmt_uses_host_tensor),
        Stmt::Match(value) => value.arms.iter().any(|arm| matches!(&arm.body, MatchBody::Block(body) if body.iter().any(stmt_uses_host_tensor))),
        Stmt::Try(value) => value.body.iter().any(stmt_uses_host_tensor)
            || value.catch_clauses.iter().any(|clause| clause.body.iter().any(stmt_uses_host_tensor)),
        Stmt::KernelBlock(value) => value.body.iter().any(stmt_uses_host_tensor),
        _ => false,
    }
}

fn item_line(item: &Item) -> usize {
    match item {
        Item::Fn(value) => value.line,
        Item::Stmt(Stmt::Expr(value)) => value.line,
        _ => 0,
    }
}

fn stmt_line(stmt: &Stmt) -> usize {
    match stmt {
        Stmt::Expr(value) => value.line,
        Stmt::Let(value) => value.line,
        Stmt::If(value) => value.line,
        Stmt::While(value) => value.line,
        Stmt::For(value) => value.line,
        Stmt::Loop(value) => value.line,
        Stmt::DoWhile(value) => value.line,
        Stmt::KernelBlock(value) => value.line,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(source: &str) -> Program {
        crate::parser::parse(crate::lexer::lex(source).unwrap()).unwrap()
    }

    #[test]
    fn top_level_typed_operands_resolve_inside_function() {
        let program = parse(r#"
let [float32, k = 8, m = 8]'kernel'global a = [1.0 as float32 for ..<64]
let [float32, n = 8, k = 8]'kernel'global b = [1.0 as float32 for ..<64]
mut [float32, n = 8, m = 8]'kernel'unified c = [0.0 as float32 for ..<64]

def run() throws:
    kernel.tensors.matmul(a, b, c)

run()
"#);
        let lowered = lower(&program);
        assert!(lowered.errors.is_empty(), "{:?}", lowered.errors.iter().map(|e| e.to_string()).collect::<Vec<_>>());
    }

    #[test]
    fn lowers_top_level_calls_to_private_kernels_and_dispatches() {
        let program = parse("let [float32, k = 17, m = 33]'kernel'global a = [0.0 for ..<561]\nlet [float32, n = 35, k = 17]'kernel'unified b = [0.0 for ..<595]\nmut [float32, n = 35, m = 33]'kernel'unified c = [0.0 for ..<1155]\nkernel.tensors.matmul(a, b, c)\nkernel.tensors.mma(a, b, c)\n");
        let lowered = lower(&program);
        assert!(lowered.errors.is_empty(), "{:?}", lowered.errors);
        let kernels: Vec<_> = lowered.program.items.iter().filter_map(|item| match item {
            Item::Kernel(kernel) => Some(kernel.name.as_str()),
            _ => None,
        }).collect();
        assert_eq!(kernels, ["BoringTensorHost0", "BoringTensorHost1"]);
        assert_eq!(lowered.program.items.iter().filter(|item| matches!(item, Item::Stmt(Stmt::KernelBlock(_)))).count(), 2);
    }

    #[test]
    fn lowers_linear_with_native_row_major_weights() {
        let program = parse("let [float32, k = 5, m = 3]'kernel'global x = [0.0 for ..<15]\nlet [float32, k = 5, n = 7]'kernel'global w = [0.0 for ..<35]\nmut [float32, n = 7, m = 3]'kernel'unified y = [0.0 for ..<21]\nkernel.tensors.linear(x, w, y)\n");
        let lowered = lower(&program);
        assert!(lowered.errors.is_empty(), "{:?}", lowered.errors);
        let kernel = lowered.program.items.iter().find_map(|item| match item {
            Item::Kernel(kernel) if kernel.name == "BoringTensorHost0" => Some(kernel),
            _ => None,
        }).unwrap();
        let Stmt::Expr(call) = &kernel.methods[0].body[2] else { panic!("tensor call") };
        let operation = crate::checker::tensor::resolve(call, kernel).unwrap();
        assert!(operation.transpose_b);
    }

    #[test]
    fn lowers_host_scheduling_inside_control_flow() {
        let lowered = lower(&parse("def work() throws:\n    let [float32, k = 2, m = 2]'kernel'global a = [0.0 for ..<4]\n    let [float32, n = 2, k = 2]'kernel'global b = [0.0 for ..<4]\n    mut [float32, n = 2, m = 2]'kernel'unified c = [0.0 for ..<4]\n    if true:\n        kernel.tensors.matmul(a, b, c)\n"));
        assert!(lowered.errors.is_empty(), "{:?}", lowered.errors);
        let function = lowered.program.items.iter().find_map(|item| match item {
            Item::Fn(function) if function.name == "work" => Some(function),
            _ => None,
        }).unwrap();
        let Stmt::If(branch) = &function.body[3] else { panic!("expected if") };
        assert!(branch.branches[0].1.iter().any(|stmt| matches!(stmt, Stmt::KernelBlock(_))));
    }

    #[test]
    fn lowers_direct_calls_inside_req_functions() {
        let lowered = lower(&parse("req [float32]'kernel'unified compute([float32, k = 3, m = 2]'kernel'global x, [float32, k = 3, n = 2]'kernel'global w) throws:\n    mut [float32, n = 2, m = 2]'kernel'unified y = [0.0 for ..<4]\n    kernel.tensors.linear(x, w, y)\n    y\n"));
        assert!(lowered.errors.is_empty(), "{:?}", lowered.errors);
        assert!(lowered.program.items.iter().any(|item| matches!(item, Item::Kernel(kernel) if kernel.name == "BoringTensorHost0")));
        let function = lowered.program.items.iter().find_map(|item| match item {
            Item::Fn(function) if function.name == "compute" => Some(function),
            _ => None,
        }).unwrap();
        assert!(function.body.iter().any(|stmt| matches!(stmt, Stmt::KernelBlock(_))));
    }

    #[test]
    fn lowers_dynamic_linear_inside_req_and_returns_resident_field() {
        let source = "req [float32]'kernel'unified compute([float32]'kernel'global x, [float32]'kernel'global w, int m, int n, int k) throws:\n    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]\n    kernel.tensors.linear(x, w, y, m = m, n = n, k = k)\n    y\n";
        let lowered = lower(&parse(source));
        assert!(lowered.errors.is_empty(), "{:?}", lowered.errors);
        let kernel = lowered.program.items.iter().find_map(|item| match item {
            Item::Kernel(kernel) if kernel.name == "BoringTensorHost0" => Some(kernel),
            _ => None,
        }).expect("dynamic kernel");
        assert_eq!(kernel.fields.len(), 6);
        let function = lowered.program.items.iter().find_map(|item| match item {
            Item::Fn(function) if function.name == "compute" => Some(function),
            _ => None,
        }).unwrap();
        assert!(function.body.iter().any(|stmt| matches!(stmt, Stmt::KernelBlock(_))));
        assert!(matches!(function.body.last(), Some(Stmt::Expr(Expr { kind: ExprKind::Field(_, field), .. })) if field == "c"));
    }

    #[test]
    fn synthesized_names_do_not_collide_with_user_names() {
        let program = parse("kernel BoringTensorHost0:\n    def ():\n        let x = 0\nlet __boring_tensor_host_1 = 0\nlet [float32, k = 2, m = 2]'kernel'global a = [0.0 for ..<4]\nlet [float32, n = 2, k = 2]'kernel'global b = [0.0 for ..<4]\nmut [float32, n = 2, m = 2]'kernel'unified c = [0.0 for ..<4]\nkernel.tensors.matmul(a, b, c)\n");
        let lowered = lower(&program);
        assert!(lowered.errors.is_empty(), "{:?}", lowered.errors);
        assert!(lowered.program.items.iter().any(|item| matches!(item, Item::Kernel(kernel) if kernel.name == "BoringTensorHost2")));
    }

    #[test]
    fn native_fixed_geometry_requires_aligned_dimensions() {
        let mut config = TensorLinearConfig { native_fixed_matrices: true, ..Default::default() };
        let spec = Spec {
            m: 64,
            n: 32,
            k: 16,
            quals: [GpuQual::Global, GpuQual::Global, GpuQual::Unified],
            transpose_b: false,
            element: TensorElement::Float32,
        };
        assert_eq!(fixed_geometry(&spec, &config), (8, 8, 32));
        let unaligned = Spec { k: 15, ..spec.clone() };
        assert_eq!(fixed_geometry(&unaligned, &config), (16, 16, 256));
        config.native_fixed_matrices = false;
        assert_eq!(fixed_geometry(&spec, &config), (16, 16, 256));
    }

    #[test]
    fn portable_quantized_prefill_adds_shared_tiles_while_scalar_stays_reference() {
        let quals = [GpuQual::Global, GpuQual::Global, GpuQual::Unified];
        let tiled_config = TensorLinearConfig { portable_tiled_dynamic_quantized_linear: true, ..Default::default() };
        for format in ["q8_0", "q5_0", "q4_0", "iq4_nl", "q6_k", "q4_k", "q3_k", "q2_k", "q5_1", "q4_1", "q5_k", "f16", "bf16"] {
            let tiled = parse_dynamic_linear_kernel(
                &format!("Tiled{format}"), quals.clone(), true, Some(format), TensorElement::Float32, &tiled_config,
            ).unwrap();
            assert!(tiled.fields.iter().any(|field| field.name == "aTile"), "{format}");
            assert!(tiled.fields.iter().any(|field| field.name == "bTile"), "{format}");
            // The prefill branch must actually use the tiles (K-quant bodies spell their
            // scalar prefill with a different indentation and used to be left untouched).
            let body = format!("{:?}", tiled.methods);
            assert!(body.contains("aTile") && body.contains("bTile"), "{format}: tiles declared but unused");
        }

        let mut scalar_config = tiled_config;
        scalar_config.prefill_algorithm = Some("scalar".into());
        let scalar = parse_dynamic_linear_kernel(
            "ScalarQ8", quals, true, Some("q8_0"), TensorElement::Float32, &scalar_config,
        ).unwrap();
        assert!(!scalar.fields.iter().any(|field| field.name == "aTile" || field.name == "bTile"));
    }

    #[test]
    fn portable_float_linear_adds_shared_tiles_for_prefill_and_warp_decode_for_m1() {
        let quals = [GpuQual::Global, GpuQual::Global, GpuQual::Unified];
        let tiled_config = TensorLinearConfig { portable_tiled_dynamic_float_linear: true, ..Default::default() };
        let tiled = parse_dynamic_linear_kernel(
            "TiledFloat32", quals.clone(), true, None, TensorElement::Float32, &tiled_config,
        ).unwrap();
        assert!(tiled.fields.iter().any(|field| field.name == "aTile"));
        assert!(tiled.fields.iter().any(|field| field.name == "bTile"));
        let body = format!("{:?}", tiled.methods);
        assert!(body.contains("aTile") && body.contains("bTile"));
        assert!(body.contains("shuffleXor"));

        // Scalar fallback when requested
        let mut scalar_config = tiled_config;
        scalar_config.decode_algorithm = Some("scalar".into());
        scalar_config.prefill_algorithm = Some("scalar".into());
        let scalar = parse_dynamic_linear_kernel(
            "ScalarFloat32", quals, true, None, TensorElement::Float32, &scalar_config,
        ).unwrap();
        assert!(!scalar.fields.iter().any(|field| field.name == "aTile" || field.name == "bTile"));
        let scalar_body = format!("{:?}", scalar.methods);
        assert!(!scalar_body.contains("shuffleXor"));
    }

    #[test]
    fn quantized_float16_kernel_uses_float32_accumulation() {
        let kernel = parse_dynamic_linear_kernel(
            "HalfQ8",
            [GpuQual::Global, GpuQual::Global, GpuQual::Unified],
            true,
            Some("q8_0"),
            TensorElement::Float16,
            &TensorLinearConfig::default(),
        ).unwrap();
        assert!(matches!(kernel.fields[0].ty.without_mut(), Type::Array(element)
            if TensorElement::from_type(element) == Some(TensorElement::Float16)));
        assert!(matches!(kernel.fields[2].ty.without_mut(), Type::Array(element)
            if TensorElement::from_type(element) == Some(TensorElement::Float16)));
        let body = format!("{:?}", kernel.methods);
        assert!(body.contains("float32"), "{body}");
        assert!(body.contains("float16"), "{body}");
    }
}
