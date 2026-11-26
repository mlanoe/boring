// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Kernel-aware codegen for GPU targets (wgpu/cuda/metal).
//
// The general transpiler treats `Item::Kernel` as a no-op — kernel struct
// definitions and dispatch scaffolding are generated separately by each GPU
// backend (`transpiler::wgpu::host`, etc.). But boring source can construct a
// kernel instance, launch it, and read back its results from *inside an
// ordinary function body* (see whisper-boring's `log_mel_spectrogram_gpu` for
// a real example) — code that also uses regular boring control flow, string
// interpolation, other function calls, and so on.
//
// Rather than write a second, separate mini-transpiler for those functions,
// this module adds three small, narrowly-gated special cases to the *same*
// statement/expression emitters everything else goes through, so a
// kernel-touching function gets full boring-language support "for free":
//   - a `let`/`mut`/`var` whose initializer is `KernelName(args...)` constructs
//     the GPU wrapper struct (`emit_stmt::emit_let` calls `try_emit_kernel_let`)
//   - a `kernel: k(block=.., grid=..)` block dispatches it
//     (`emit_stmt::emit_stmt` calls `try_emit_kernel_dispatch`)
//   - reading a `'unified` field on a tracked kernel variable reads back the
//     GPU buffer (`emit_expr`'s `Field` case calls `try_emit_kernel_field_read`)
//
// All three are gated on `self.kernel_decls` being non-empty, which only a
// GPU target's `TranspileConfig::gpu_kernels` populates — every other target
// (including `boring build` with no target, and `boring run`) is completely
// unaffected.
//
// Scope: this handles the straight-line pattern used by every kernel in
// practice — construct, dispatch, read back — appearing directly in a
// function's own statement list. It does not attempt to handle kernel
// construction/dispatch nested inside loops or conditionals, or an `init`
// body that does anything more than plain `field = param` assignments (the
// convention every kernel in this codebase follows). Those richer cases fall
// through to the general emitter and would need to be extended here if a
// future kernel needs them.

use super::*;
use super::Transpiler;
use crate::ast::{Arg, GpuQual, InitDecl, KernelBlockStmt, KernelDecl, KernelFieldDecl, Stmt, Type};

/// True for a boring array type usable as a `'unified`/`'global`/`'actor*` GPU
/// buffer field: a plain `[T]`/`[T; N]`, or a fixed- or dynamic-shape labeled
/// multi-dimensional array (`Type::LabeledArray`). The multi-dim-array feature
/// added `LabeledArray` alongside `Array`/`ArrayN` but several of this file's
/// "is this field a GPU buffer" checks were never updated to recognize it —
/// a `[T, width = .., height = ..]'global` field silently fell through every
/// one of them as if it weren't a buffer field at all (matrix_mul_gpu.br's
/// wgpu regression: the field vanished from the generated host struct, and
/// its constructor argument got cast straight to `i64` instead of uploaded).
fn is_gpu_buffer_ty(ty: &Type) -> bool {
    matches!(ty, Type::Array(_) | Type::ArrayN(_, _)) || ty.as_labeled_array().is_some()
}

/// How a `'unified`/`'global` output field's initial device buffer contents are
/// derived from its `init()`-body assignment — see `Transpiler::kernel_output_fill_map`.
enum KernelOutputInit {
    /// `field = [..<count]` — allocate storage without initializing/uploading it.
    Alloc(Box<Expr>),
    /// `field = [value for ..<count]` — uniform fill.
    Fill(Expr, Box<Expr>),
    /// `field = [e0, e1, ...]` — literal elements, uploaded as-is.
    Literal(Vec<Expr>),
    /// `field = [value for i in ..<count]` / `[value for i in 0..<count]` — bound
    /// comprehension form (`ExprKind::ArrayComp`). Unlike `Fill`, `value` may
    /// reference the loop variable (a genuinely per-index expression, e.g. `[i * 2
    /// for i in ..<n]`), so this can't reuse `Fill`'s single-value `vec![v; n]`
    /// codegen — it needs an actual indexed loop.
    Comp(String, Expr, Box<Expr>),
}

impl Transpiler {
    /// If `s` declares a name initialized directly from a bare kernel-field read
    /// (`let py'kernel'unified = k.y`, or, with the qualifier inferred, plain
    /// `let py = k.y`), registers it as a resident alias (`gpu_resident_vars`) and
    /// emits nothing at all — no Rust binding exists for `py`; its only legal use is
    /// as the subject of a `with` block (`emit_stmt::emit_with` resolves it back to
    /// `k.copy_y_to_host`/`copy_y_to_device`), which is also all the checker allows
    /// (`Binding::resident_from_field`, `Checker::infer_gpu_resident` — same
    /// inference, mirrored here). Returns `true` when handled so the caller skips
    /// ordinary `let` codegen.
    ///
    /// Otherwise returns `false` — this also covers a `'kernel'unified`/`'kernel'global`
    /// array *literal* (`examples/saxpy.br`'s `var mut [float]'kernel'unified x = [0.0 for
    /// ..<N]`), which is just a plain host array today (freely indexed/assigned, no
    /// `with` required) and falls through to ordinary `let` codegen unchanged.
    pub(crate) fn try_emit_gpu_resident_let(&mut self, s: &LetStmt) -> bool {
        if self.kernel_decls.is_empty() {
            return false;
        }
        // An explicit annotation of anything OTHER than 'kernel'unified/'kernel'global
        // means this isn't our concern (e.g. `let [float] n = k.alpha`, reading a
        // kernel field into a differently-qualified/plain binding on purpose).
        let has_explicit_qual = match &s.ty {
            Some(ty) => ty.without_mut().gpu_resident_qual().is_some(),
            None => false,
        };
        if s.ty.is_some() && !has_explicit_qual {
            return false;
        }
        let Some(val) = &s.value else { return false };
        let ExprKind::Field(obj, field) = &val.kind else { return false };
        let ExprKind::Var(kvar) = &obj.kind else { return false };
        let Some(kname) = self.kernel_vars.get(kvar.as_str()) else { return false };
        if !has_explicit_qual {
            // No annotation at all — only infer residency when the kernel's own
            // field declaration actually says `'unified`/`'global` on an array (the
            // same gate `try_emit_kernel_field_read` uses below); an untyped read of
            // a scalar or other-qualified field is just an ordinary field access.
            let is_gpu_array_field = self.kernel_decls.get(kname)
                .and_then(|decl| decl.fields.iter().find(|f| &f.name == field))
                .map(|f| matches!(f.qual, GpuQual::Unified | GpuQual::Global) && is_gpu_buffer_ty(&f.ty))
                .unwrap_or(false);
            if !is_gpu_array_field { return false; }
        }
        self.gpu_resident_vars.insert(s.name.clone(), (kvar.clone(), field.clone()));
        true
    }

    /// If `s` declares a name initialized directly from a call to a function whose
    /// own declared return type is GPU-resident (`self.fn_returns_resident`) — `let
    /// fc = linear_gpu(...)`, explicit `'kernel'unified`/`'kernel'global` annotation or
    /// inferred — this is the *interprocedural* counterpart to
    /// `try_emit_gpu_resident_let` above. Unlike that same-scope alias (no Rust
    /// binding at all, since the data is just a re-readable kernel field), this call
    /// already executed with real side effects, so `fc` needs a genuine `let`
    /// binding — just typed `BoringKernelArg<T>` (via the callee's own return-type
    /// codegen, see `emit_top.rs`) instead of a plain host array. Registers `fc` in
    /// `resident_call_vars` so `with fc:` (see `emit_stmt::emit_with`) and further
    /// chained calls (see `emit_call`) know to treat it residently. Returns `true`
    /// when handled.
    ///
    /// A caller that does *not* opt in — an explicit, ordinary (non-resident) type
    /// annotation, e.g. `let [float] fc = linear_gpu(...)`, exactly how every call
    /// site written before `linear_gpu` grew a resident return type still reads —
    /// is intercepted here too, not left to fall through: the callee's Rust
    /// signature returns `BoringKernelArg<T>` unconditionally now, regardless of what
    /// this particular call site wants, so falling through to ordinary `let`
    /// codegen would bind that enum to a `Vec<T>`-declared binding, a hard type
    /// mismatch (confirmed against a real `cargo check` — this is not
    /// hypothetical). Opting a function's return type into residency must stay
    /// purely additive for every existing, unannotated caller: it materializes,
    /// once, right here — exactly the eager download this call site already paid
    /// before the function had a resident return type at all, just now expressed
    /// as a match instead of a plain field read.
    pub(crate) fn try_emit_gpu_resident_call_let(&mut self, s: &LetStmt) -> bool {
        if self.fn_returns_resident.is_empty() {
            return false;
        }
        let Some(val) = &s.value else { return false };
        let ExprKind::Call(callee, _) = &val.kind else { return false };
        let ExprKind::Var(fn_name) = &callee.kind else { return false };
        let Some(ret_ty) = self.fn_returns_resident.get(fn_name.as_str()).cloned() else { return false };

        let has_explicit_qual = match &s.ty {
            Some(ty) => ty.without_mut().gpu_resident_qual().is_some(),
            None => false,
        };
        if s.ty.is_some() && !has_explicit_qual {
            let materialized = self.materialize_resident_call(val, &ret_ty);
            let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
            self.line(&format!("{kw} {name} = {materialized};", kw = kw, name = s.name));
            self.var_types.insert(s.name.clone(), s.ty.clone().expect("checked by the outer `if`"));
            self.known_local_vars.insert(s.name.clone());
            return true;
        }

        let call_rust = self.emit_expr(val);
        let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
        self.line(&format!("{} {} = {};", kw, s.name, call_rust));
        self.resident_call_vars.insert(s.name.clone(), ret_ty);
        self.known_local_vars.insert(s.name.clone());
        true
    }

    /// `let y = if c: f_gpu(..) else: g_gpu(..)` where every branch ends in a call to a
    /// resident-returning function (or a resident local) keeps `y` a `BoringKernelArg<T>`.
    /// Typed as an ordinary value the if-expression materialised each branch into a host
    /// `Vec<T>` (a blocking device-to-host readback, then a re-upload when `y` is passed on).
    /// Needs an `else`, and the tails must agree on the host element type; otherwise `None`
    /// and the ordinary path (with its readback) applies.
    pub(crate) fn try_emit_gpu_resident_if_expr(
        &self,
        if_stmt: &IfStmt,
        expected_ty: Option<&Type>,
    ) -> Option<(String, Type)> {
        if !self.is_gpu_target {
            return None;
        }
        let else_body = if_stmt.else_body.as_ref()?;
        let mut bodies: Vec<&Vec<Stmt>> = if_stmt.branches.iter().map(|(_, b)| b).collect();
        bodies.push(else_body);
        let mut elem_ty: Option<Type> = None;
        let elem_of = |ty: &Type| -> &'static str {
            let unq = match ty.without_mut() {
                Type::Qualified(inner, _) => inner.without_mut(),
                other => other,
            };
            kernel_host_element_type(&array_inner_type(unq))
        };
        for body in &bodies {
            let Some(Stmt::Expr(tail)) = body.last() else { return None };
            let ty = match &tail.kind {
                ExprKind::Call(callee, _) => match &callee.kind {
                    ExprKind::Var(f) => self.fn_returns_resident.get(f.as_str()).cloned(),
                    _ => None,
                },
                ExprKind::Var(v) => self.resident_call_vars.get(v.as_str()).cloned()
                    .or_else(|| {
                        if self.gpu_resident_vars.contains_key(v.as_str())
                            || self.current_fn_gpu_arg_param_names.contains(v.as_str())
                        {
                            self.var_types.get(v.as_str()).cloned()
                        } else {
                            None
                        }
                    }),
                ExprKind::Field(..) if self.expr_is_gpu_resident_field(tail) => self.struct_field_type_from_expr(tail).cloned(),
                _ => None,
            };
            let ty = ty?;
            let host = elem_of(&ty);
            match &elem_ty {
                None => elem_ty = Some(ty),
                Some(first) => {
                    let first_host = elem_of(first);
                    if first_host != host { return None; }
                }
            }
        }
        let elem_ty = elem_ty?;
        if let Some(target_ty) = expected_ty {
            if elem_of(target_ty) != elem_of(&elem_ty) {
                return None;
            }
        }
        let mut sub = self.make_sub();
        sub.fn_returns_void = false;
        sub.suppress_ok_wrap = true;
        sub.fn_return_ty = None;
        sub.current_fn_returns_resident = None;
        sub.current_fn_returns_resident_tuple = None;
        let emit_branch = |sub: &mut Self, body: &[Stmt]| {
            let (tail, prefix) = body.split_last().expect("checked non-empty");
            for st in prefix { sub.emit_stmt(st, false); }
            let Stmt::Expr(tail) = tail else { unreachable!() };
            let tail_s = match &tail.kind {
                ExprKind::Var(v) => format!("{}.clone()", escape_rust_keyword(v)),
                ExprKind::Field(..) if sub.expr_is_gpu_resident_field(tail) => {
                    format!("({}).clone()", sub.emit_expr(tail))
                }
                _ => sub.emit_expr_owned(tail),
            };
            sub.line(&tail_s);
        };
        for (i, (cond, body)) in if_stmt.branches.iter().enumerate() {
            let kw = if i == 0 { "if" } else { "} else if" };
            let cond_s = sub.emit_expr(cond);
            sub.line(&format!("{kw} {cond_s} {{"));
            sub.indent += 1;
            emit_branch(&mut sub, body);
            sub.indent -= 1;
        }
        sub.line("} else {");
        sub.indent += 1;
        emit_branch(&mut sub, else_body);
        sub.indent -= 1;
        sub.line("}");
        Some((format!("{{\n{}}}", sub.out), elem_ty))
    }

    pub(crate) fn try_emit_gpu_resident_if_let(&mut self, s: &LetStmt) -> bool {
        let Some(val) = &s.value else { return false };
        let ExprKind::If(if_stmt) = &val.kind else { return false };
        if s.ty.as_ref().is_some_and(|ty| ty.without_mut().gpu_resident_qual().is_none()) {
            return false;
        }
        let Some((code, elem_ty)) = self.try_emit_gpu_resident_if_expr(if_stmt, s.ty.as_ref()) else {
            return false;
        };
        let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
        let name = escape_rust_keyword(&s.name);
        self.line(&format!("{kw} {name} = {code};"));
        self.resident_call_vars.insert(s.name.clone(), elem_ty);
        self.known_local_vars.insert(s.name.clone());
        true
    }

    /// If `s` is a plain alias of an already-resident local (`let z = y` / `var z = y`
    /// where `y` is in `resident_call_vars`), `z` is the very same `BoringKernelArg<T>`
    /// Rust value, so it must stay resident: emit `let z = y.clone();` (an `Arc::clone`
    /// inside, no data copy, and `y` stays usable — boring has no moves) and register
    /// `z` in `resident_call_vars` with `y`'s type so later call arguments, `with z:`,
    /// kernel-constructor arguments and further aliases all treat it residently.
    /// Without this the alias fell through to the host-array `let` path, and every
    /// later use wrapped it in `BoringKernelArg::Host(z.clone())` — a hard E0308 (and
    /// `let z = y;` also moved `y` out from under its own later uses).
    ///
    /// An explicit non-resident annotation (`let [float32] z = y`) materializes once,
    /// by reference, mirroring `try_emit_gpu_resident_call_let`'s opt-out path.
    /// Returns `true` when handled.
    pub(crate) fn try_emit_gpu_resident_alias_let(&mut self, s: &LetStmt) -> bool {
        // A resident struct field read into a `__tf_` alias (`desugar_tensor_fields`): the host
        // tensor call in a method works on plain host vectors, so the alias downloads the field
        // by reference (a `Host` field is just cloned); the write-back re-wraps it as `Host`.
        if let Some(val) = &s.value {
            if s.name.starts_with(crate::desugar_tensor_fields::ALIAS_PREFIX) && self.expr_is_gpu_resident_field(val) {
                if let Some(ty) = &s.ty {
                    let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
                    let name = escape_rust_keyword(&s.name);
                    let src = self.emit_expr(val);
                    let materialized = self.materialize_resident_var(&src, ty.without_mut());
                    self.line(&format!("{kw} {name} = {materialized};"));
                    self.var_types.insert(s.name.clone(), ty.clone());
                    self.known_local_vars.insert(s.name.clone());
                    return true;
                }
            }
        }
        if self.resident_call_vars.is_empty() {
            return false;
        }
        let Some(val) = &s.value else { return false };
        let ExprKind::Var(src) = &val.kind else { return false };
        let Some(src_ty) = self.resident_call_vars.get(src.as_str()).cloned() else { return false };
        let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
        let name = escape_rust_keyword(&s.name);
        if s.ty.as_ref().is_some_and(|ty| ty.without_mut().gpu_resident_qual().is_none()) {
            let materialized = self.materialize_resident_var(src, &src_ty);
            self.line(&format!("{kw} {name} = {materialized};"));
            self.var_types.insert(s.name.clone(), s.ty.clone().expect("checked by the outer `if`"));
            self.known_local_vars.insert(s.name.clone());
            return true;
        }
        self.line(&format!("{kw} {name} = {src}.clone();"));
        self.resident_call_vars.insert(s.name.clone(), src_ty);
        self.known_local_vars.insert(s.name.clone());
        true
    }

    /// Downloads a `resident_call_vars` local (a `BoringKernelArg<T>`) to a plain host
    /// `Vec<T>` *by reference*, leaving the variable usable afterward — the by-ref
    /// counterpart to `materialize_resident_call`, same match the call-argument
    /// materialization in `emit_methods.rs` builds.
    pub(crate) fn materialize_resident_var(&self, var_name: &str, ret_ty: &Type) -> String {
        let scrutinee = if self.current_fn_gpu_borrow_param_names.contains(var_name) {
            var_name.to_string()
        } else {
            format!("&{var_name}")
        };
        if self.config.is_simd_target {
            return format!(
                "match {scrutinee} {{ BoringKernelArg::Host(v) => v.clone() }}"
            );
        }
        let inner_ty = match ret_ty {
            Type::Qualified(inner, _) => array_inner_type(inner),
            other => array_inner_type(other),
        };
        let host_ty = kernel_host_element_type(&inner_ty);
        let device_ty = kernel_host_scalar_type(&inner_ty);
        format!(
            "match {scrutinee} {{ BoringKernelArg::Resident(buf, _) => __boring_gpu_copy_d2h::<{device_ty}>(&__boring_gpu_device(), &__boring_gpu_queue(), buf).iter().map(|&x| x as {host_ty}).collect::<Vec<{host_ty}>>(), BoringKernelArg::Host(v) => v.clone() }}"
        )
    }

    /// Materializes a resident local, resident parameter, or resident-returning call
    /// expression back to a plain host `Vec<T>`, or returns `None` if `expr` is not resident.
    pub(crate) fn try_materialize_resident_expr(&self, expr: &Expr) -> Option<String> {
        if let ExprKind::Var(vname) = &expr.kind {
            if self.with_open_names.contains(vname.as_str()) {
                return None;
            }
            let ret_ty = self.resident_call_vars.get(vname.as_str()).cloned().or_else(|| {
                (self.current_fn_gpu_arg_param_names.contains(vname.as_str())
                    || self.current_fn_gpu_borrow_param_names.contains(vname.as_str()))
                .then(|| self.fn_current_params.get(vname.as_str()).cloned())
                .flatten()
            })?;
            return Some(self.materialize_resident_var(vname, &ret_ty));
        }
        self.try_materialize_resident_call(expr)
    }

    /// If `expr` is a call to a `fn_returns_resident` function, returns its Rust expression
    /// ready for a `BoringKernelArg<T>` parameter of declared type `param_ty` (passing through
    /// unchanged when element types match, or materializing + re-wrapping otherwise).
    pub(crate) fn try_emit_resident_call_as_kernel_arg(&self, expr: &Expr, param_ty: Option<&Type>) -> Option<String> {
        let materialized = self.try_materialize_resident_call(expr)?;
        let ExprKind::Call(callee, _) = &expr.kind else { return None };
        let ExprKind::Var(cn) = &callee.kind else { return None };
        let ret_ty = self.fn_returns_resident.get(cn.as_str())?;
        let elem_of = |ty: &Type| -> &'static str {
            let unq = match ty.without_mut() {
                Type::Qualified(inner, _) => inner.without_mut(),
                other => other,
            };
            kernel_host_element_type(&array_inner_type(unq))
        };
        if param_ty.is_some_and(|pt| elem_of(pt) == elem_of(ret_ty)) {
            Some(self.emit_expr(expr))
        } else {
            Some(format!("BoringKernelArg::Host({})", materialized))
        }
    }

    /// Emits a materializing match over `call_expr` (a call to a function whose
    /// return type is `ret_ty`, itself GPU-resident) that downloads a `Resident`
    /// buffer or passes a `Host` vec straight through — the shared shape behind
    /// every "caller doesn't opt in" fallback (`try_emit_gpu_resident_call_let`
    /// above, and the tail-expression/plain-assignment call sites in
    /// `emit_stmt.rs`/`emit_expr.rs`). Same pattern `emit_with`'s
    /// `resident_call_vars` branch already uses to unwrap a `BoringKernelArg<T>` back
    /// to a plain host `Vec<T>`, just built from a fresh call instead of a
    /// pre-bound variable — no `.clone()` needed on the `Host` arm since we own
    /// the enum value outright here.
    pub(crate) fn materialize_resident_call(&self, call_expr: &Expr, ret_ty: &Type) -> String {
        let call_rust = self.emit_expr(call_expr);
        if self.config.is_simd_target {
            return format!("match {call_rust} {{ BoringKernelArg::Host(v) => v }}");
        }
        let inner_ty = match ret_ty {
            Type::Qualified(inner, _) => array_inner_type(inner),
            other => array_inner_type(other),
        };
        let host_ty = kernel_host_element_type(&inner_ty);
        let device_ty = kernel_host_scalar_type(&inner_ty);
        format!(
            "match {call_rust} {{ \
             BoringKernelArg::Resident(buf, _) => __boring_gpu_copy_d2h::<{device_ty}>(&__boring_gpu_device(), &__boring_gpu_queue(), &buf).iter().map(|&x| x as {host_ty}).collect::<Vec<{host_ty}>>(), \
             BoringKernelArg::Host(v) => v \
             }}"
        )
    }

    /// If `expr` is a bare call to a `fn_returns_resident` function, emits the
    /// same materializing match `materialize_resident_call` does and returns
    /// `Some`. For any consumption context that doesn't opt into keeping the
    /// value resident — a tail expression of a function whose own return type
    /// isn't itself resident, or a plain (re-)assignment — the callee's Rust
    /// signature returns `BoringKernelArg<T>` unconditionally now, so skipping this
    /// check is a real type mismatch, not just a missed optimization (confirmed
    /// against real `cargo check` failures on whisper-boring's own call sites:
    /// `Ok(linear_gpu(normed, ...))` as a plain-`[float]`-returning function's
    /// tail, and `self.cache_ca_k = linear_gpu(...)` as a struct-field
    /// assignment, both broke this way before this check existed).
    pub(crate) fn try_materialize_resident_call(&self, expr: &Expr) -> Option<String> {
        let ExprKind::Call(callee, _) = &expr.kind else { return None };
        let ExprKind::Var(fn_name) = &callee.kind else { return None };
        let ret_ty = self.fn_returns_resident.get(fn_name.as_str()).cloned()?;
        Some(self.materialize_resident_call(expr, &ret_ty))
    }

    /// Counterpart to `try_materialize_resident_call` for the opposite
    /// situation: the function currently being emitted is ITSELF
    /// `fn_returns_resident` (`current_fn_returns_resident`), and its tail
    /// expression is a bare call to another `fn_returns_resident` function
    /// (e.g. `outer_gpu(...)` whose whole body is `inner_gpu(...)`). The
    /// callee's Rust return is already `Result<BoringKernelArg<T>, _>` /
    /// `BoringKernelArg<T>` — exactly the type this tail position needs — so
    /// blindly wrapping it a second time in `BoringKernelArg::Host(...)` (which
    /// expects a `Vec<T>` payload) is a real E0308, confirmed via a real
    /// `cargo build` on the Metal backend. When both functions' resident
    /// element types match, pass the call straight through unwrapped (keeps
    /// the value resident on the GPU, no round trip). When they differ,
    /// download through `materialize_resident_call` and re-wrap with a cast
    /// to the caller's own element type so the result still type-checks.
    pub(crate) fn try_passthrough_resident_call(&self, expr: &Expr) -> Option<String> {
        let caller_ty = self.current_fn_returns_resident.clone()?;
        let ExprKind::Call(callee, _) = &expr.kind else { return None };
        let ExprKind::Var(fn_name) = &callee.kind else { return None };
        let callee_ty = self.fn_returns_resident.get(fn_name.as_str()).cloned()?;
        let caller_inner = match &caller_ty {
            Type::Qualified(inner, _) => array_inner_type(inner),
            other => array_inner_type(other),
        };
        let callee_inner = match &callee_ty {
            Type::Qualified(inner, _) => array_inner_type(inner),
            other => array_inner_type(other),
        };
        let caller_host_ty = kernel_host_element_type(&caller_inner);
        if caller_host_ty == kernel_host_element_type(&callee_inner) {
            return Some(self.emit_expr_owned(expr));
        }
        let materialized = self.materialize_resident_call(expr, &callee_ty);
        Some(format!(
            "BoringKernelArg::Host(({materialized}).iter().map(|&x| x as {caller_host_ty}).collect::<Vec<{caller_host_ty}>>())"
        ))
    }


    /// If `s`'s initializer is a call to a known kernel type, emit the GPU
    /// construction code (device/queue-backed wrapper + host->device buffer
    /// copies / scalar field sets) and return `true`. Otherwise, does nothing
    /// and returns `false` so the caller falls through to the normal `let`
    /// handling.
    pub(crate) fn try_emit_kernel_let(&mut self, s: &LetStmt) -> bool {
        if self.kernel_decls.is_empty() {
            return false;
        }
        let Some(val) = &s.value else { return false };
        // Two call shapes construct a kernel: a plain `KernelName(args...)` (`ExprKind::
        // Call`), or a const-generic kernel's turbofish instantiation `KernelName<W, H>
        // (args...)` (`ExprKind::GenericCall`) -- the latter still spells the *original*
        // declared name (e.g. `"Blur"`), which doesn't appear as-is in `kernel_decls`:
        // `TranspileConfig::gpu_kernels` only ever carries the *monomorphised* decls
        // (`"Blur_3_1"`, see `wgpu::monomorphise`), so it must be resolved through
        // `gpu_kernel_generic_names` first. See that field's doc comment for why the
        // mapping can't be reconstructed from `kernel_decls` alone.
        let (kname, args): (String, &[Arg]) = match &val.kind {
            ExprKind::Call(callee, args) => {
                let ExprKind::Var(name) = &callee.kind else { return false };
                (name.clone(), args.as_slice())
            }
            ExprKind::GenericCall(callee, type_args, args) => {
                let ExprKind::Var(base_name) = &callee.kind else { return false };
                let Some(mangled) = self.resolve_generic_kernel_name(base_name, type_args) else { return false };
                (mangled, args.as_slice())
            }
            _ => return false,
        };
        let Some(decl) = self.kernel_decls.get(&kname).cloned() else { return false };

        self.emit_kernel_construction(&s.name, &decl, args, s.line, s.col);
        self.kernel_vars.insert(s.name.clone(), kname);
        true
    }

    /// Resolves a const-generic kernel turbofish call's original name + concrete type
    /// arguments (e.g. `"Blur"` + `[ConstInt(3), ConstInt(1)]`) to the matching
    /// monomorphised `kernel_decls` key (`"Blur_3_1"`), via `TranspileConfig::
    /// gpu_kernel_generic_names`. See that field's doc comment for why the mapping
    /// can't be reconstructed from `kernel_decls` alone.
    fn resolve_generic_kernel_name(&self, base_name: &str, type_args: &[Type]) -> Option<String> {
        let insts = self.config.gpu_kernel_generic_names.get(base_name)?;
        let args: Vec<i64> = type_args.iter().map(|t| match t {
            Type::ConstInt(n) => *n,
            _ => 0,
        }).collect();
        insts.iter().find(|(inst_args, _)| *inst_args == args).map(|(_, name)| name.clone())
    }

    /// Resolves `expr` to a `(source kernel var, source field)` pair when it names a
    /// resident `'unified`/`'global` kernel buffer that can be handed to another
    /// kernel constructor directly (`Arc::clone`), bypassing any host round-trip.
    /// Two shapes recognized, both needing the exact same qualifying check:
    ///   - `ExprKind::Var(name)` — a same-scope alias registered in
    ///     `gpu_resident_vars` (`let fc = k1.y`, no Rust binding of its own).
    ///   - `ExprKind::Field(Var(kvar), field)` — a bare kernel-field read used
    ///     directly as the argument, with no `let` alias at all
    ///     (`Kernel2(k1.y, ...)`) — the shape `attention_heads_gpu` uses internally
    ///     to chain its three kernel stages (`SoftmaxRowsKernel(k_scores.c, ...)`,
    ///     `MatMulHeadsKernel(k_soft.probs, ...)`): the alias case above only ever
    ///     fires when boring source happens to bind the field read to a name first,
    ///     which nothing forces a kernel-internal chain to do.
    ///
    ///     Either way `kvar` must be a tracked kernel instance and `field` must be
    ///     declared `'unified`/`'global` on an array on that kernel — otherwise this is
    ///     just an ordinary value (or a scalar/differently-qualified field) that the
    ///     normal argument-emission path should keep handling as before.
    fn resident_field_alias(&self, expr: &Expr) -> Option<(String, String)> {
        match &expr.kind {
            ExprKind::Var(name) => self.gpu_resident_vars.get(name.as_str()).cloned(),
            ExprKind::Field(obj, field) => {
                let ExprKind::Var(kvar) = &obj.kind else { return None };
                let kname = self.kernel_vars.get(kvar.as_str())?;
                let decl = self.kernel_decls.get(kname)?;
                let field_decl = decl.fields.iter().find(|f| &f.name == field)?;
                let is_gpu_array_field = matches!(field_decl.qual, GpuQual::Unified | GpuQual::Global)
                    && is_gpu_buffer_ty(&field_decl.ty);
                is_gpu_array_field.then(|| (kvar.clone(), field.clone()))
            }
            _ => None,
        }
    }

    fn emit_kernel_construction(&mut self, var_name: &str, decl: &KernelDecl, args: &[Arg], line: usize, col: usize) {
        // Dimension-sized kernels (a `Dimension`-typed 'const field -- e.g. `let Dimension
        // dim`, set via `init(Dimension d): ... dim = d`, see examples/game_of_life.br)
        // are constructed as `Kernel(Dimension(w, h))`. Their real `Kernel::new(...)` (see
        // wgpu::host::emit_kernel_new/has_dim_field) takes flat `width: i32, height: i32`
        // positional args instead of the field-by-field mapping below -- it already
        // zero-allocates every array field to `width * height` elements internally and
        // stores the dimension itself, none of which the generic `field = param` scan
        // below (`kernel_param_to_field_map`) can express. Handle it separately and
        // return before reaching that scan.
        if Self::kernel_has_dim_field(decl) {
            self.emit_dim_kernel_construction(var_name, decl, args, line, col);
            return;
        }

        self.line(&format!(
            "let mut {var_name} = {}::new(__boring_gpu_device(), __boring_gpu_queue());",
            decl.name
        ));

        let param_to_field = Self::kernel_param_to_field_map(decl);
        // Parameters used only by host-side init expressions are just as real as
        // parameters forwarded directly to a field.  Collect those references up
        // front so the argument-validation loop below does not reject them before
        // `substitute_and_emit` gets a chance to translate them.  Keep this scoped
        // to the two init-expression forms this emitter actually implements:
        // derived scalar assignments and output array allocation/fill expressions.
        let mut host_expr_params = Vec::new();
        for expr in Self::kernel_derived_scalar_field_map(decl).into_values() {
            crate::transpiler::helpers::collect_vars_in(&expr, &mut host_expr_params);
        }
        for init in Self::kernel_output_fill_map(decl).into_values() {
            match init {
                KernelOutputInit::Alloc(count) => {
                    crate::transpiler::helpers::collect_vars_in(&count, &mut host_expr_params);
                }
                KernelOutputInit::Fill(value, count) => {
                    crate::transpiler::helpers::collect_vars_in(&value, &mut host_expr_params);
                    crate::transpiler::helpers::collect_vars_in(&count, &mut host_expr_params);
                }
                KernelOutputInit::Literal(elems) => {
                    for elem in elems {
                        crate::transpiler::helpers::collect_vars_in(&elem, &mut host_expr_params);
                    }
                }
                KernelOutputInit::Comp(_, value, count) => {
                    crate::transpiler::helpers::collect_vars_in(&value, &mut host_expr_params);
                    crate::transpiler::helpers::collect_vars_in(&count, &mut host_expr_params);
                }
            }
        }
        let init_param_names: Vec<&str> = decl.inits.first()
            .map(|i: &InitDecl| i.params.iter().map(|p| p.name.as_str()).collect())
            .unwrap_or_default();
        // param name -> the Rust expression this constructor call passed for it, so a
        // sibling `'unified` output field's size expression (below) can be translated
        // into the same caller-visible values instead of the init param names, which
        // don't exist as Rust bindings at this call site.
        let mut param_to_arg: std::collections::HashMap<&str, String> = std::collections::HashMap::new();
        // param name -> a ready-made `.length`/`.count` expression (already a full
        // `usize` count, not a value `.len()` can be appended to) for a param consumed
        // via the resident-alias fast path below, which has no Rust array/Vec value at
        // all to call `.len()` on -- only a raw `Arc<wgpu::Buffer>` reachable through
        // the *source* kernel var. Checked by `substitute_and_emit` before it falls
        // back to appending `.len()` to whatever `param_to_arg` has for the same name.
        let mut param_to_len: std::collections::HashMap<&str, String> = std::collections::HashMap::new();

        for (i, arg) in args.iter().enumerate() {
            // Each of these lookups failing means this constructor argument would
            // otherwise be silently dropped -- the field it should have initialized keeps
            // its zero-initialized default with no error or warning at all. Fail loudly
            // instead: the kernel's `init` needs to follow the plain `field = param`
            // convention this scan understands (see `kernel_param_to_field_map`'s doc).
            let Some(param_name) = init_param_names.get(i).copied() else {
                self.push_error(arg.value.line, arg.value.col, format!(
                    "kernel '{}': constructor call passes {} argument(s), but its `init` only declares {} parameter(s) -- argument #{} would be silently dropped",
                    decl.name, args.len(), init_param_names.len(), i + 1
                ));
                continue;
            };
            let Some(field_names) = param_to_field.get(param_name) else {
                if host_expr_params.iter().any(|name| name == param_name) {
                    // This parameter has no direct field destination, but a later
                    // derived-field/output initializer needs its caller-side value.
                    // Record it exactly like a scalar passthrough parameter; the
                    // expression emitters below substitute this value for the init
                    // parameter name.
                    param_to_arg.insert(param_name, self.emit_expr(&arg.value));
                    continue;
                }
                self.push_error(arg.value.line, arg.value.col, format!(
                    "kernel '{}': `init` parameter '{}' is never assigned to a field via a plain `field = {}` statement -- only that pattern is supported for kernel constructor codegen, so this argument would be silently dropped",
                    decl.name, param_name, param_name
                ));
                continue;
            };
            let mut fields: Vec<&KernelFieldDecl> = Vec::with_capacity(field_names.len());
            let mut any_missing = false;
            for field_name in field_names {
                match decl.fields.iter().find(|f| &f.name == field_name) {
                    Some(f) => fields.push(f),
                    None => {
                        self.push_error(arg.value.line, arg.value.col, format!(
                            "kernel '{}': `init` assigns parameter '{}' to '{}', which is not a declared field of this kernel",
                            decl.name, param_name, field_name
                        ));
                        any_missing = true;
                    }
                }
            }
            if any_missing || fields.is_empty() { continue; }

            let is_buffer_field = |f: &KernelFieldDecl| {
                matches!(
                    f.qual,
                    GpuQual::Unified
                        | GpuQual::Global
                        | GpuQual::ActorGlobal
                        | GpuQual::ActorUnified
                )
                    && is_gpu_buffer_ty(&f.ty)
            };
            // At most one field a single param feeds is ever a real GPU buffer (the
            // `field = param` match that's this field's own `.reshape()`/plain-assign
            // source) -- every other match sharing the same param name is a scalar
            // shadow-axis field (`__field_axisN = param`), never a buffer itself. See
            // `kernel_param_to_field_map`'s doc for why one param can feed more than
            // one field at all.
            let buffer_field = fields.iter().find(|f| is_buffer_field(f)).copied();
            let scalar_fields: Vec<&KernelFieldDecl> = fields.iter().copied().filter(|f| !is_buffer_field(f)).collect();

            let mut arg_rust: Option<String> = None;

            if let Some(field) = buffer_field {
                let field_name = &field.name;
                // A resident source for this argument — either a same-scope alias
                // (`let fc = k1.y` — `gpu_resident_vars`, no Rust binding of its own) or a
                // bare kernel-field read used *inline*, with no `let` at all
                // (`Kernel2(k1.y, ...)`, e.g. `attention_heads_gpu`'s
                // `SoftmaxRowsKernel(k_scores.c, ...)`) — see `resident_field_alias`'s doc
                // for why both need the same check. Either way the source kernel's buffer
                // is cloned straight across, no upload, no `with` required
                // (docs/scoped-access-blocks.md's "no new syntax at all" rule). Must be
                // checked before `self.emit_expr(&arg.value)` below — an alias has no Rust
                // identifier to emit at all, and an inline field read would otherwise go
                // through `try_emit_kernel_field_read`'s unconditional download.
                let resident_alias = self.resident_field_alias(&arg.value);
                if let (true, Some((src_kvar, src_field))) = (self.config.is_simd_target, resident_alias.as_ref()) {
                    // CPU buffers are ordinary vectors: an alias is a plain copy (through the
                    // residency hooks when a backend may hold the newest data).
                    if self.routed_array_field_of(src_kvar, src_field).is_some() && self.routed_array_field_of(var_name, field_name).is_some() {
                        let inner = kernel_host_scalar_type(&array_inner_type(&field.ty));
                        self.line(&format!("{var_name}.copy_{field_name}_to_device(&{src_kvar}.copy_{src_field}_to_host().iter().map(|&x| x as {inner}).collect::<Vec<{inner}>>());"));
                    } else {
                        self.line(&format!("{var_name}.{field_name} = {src_kvar}.{src_field}.clone();"));
                    }
                    param_to_len.insert(param_name, format!("({src_kvar}.{src_field}.len())"));
                } else if let Some((src_kvar, src_field)) = resident_alias {
                    // `__boring_gpu_copy_d2d`, NOT `Arc::clone` -- see that helper's
                    // doc for why a bare `Arc::clone` here used to silently alias
                    // the same `wgpu::Buffer` between both kernel structs instead
                    // of copying it (a real device-to-device GPU copy).
                    self.line(&format!("{var_name}.{field_name}_buf = __boring_gpu_copy_d2d(&__boring_gpu_device(), &__boring_gpu_queue(), &{src_kvar}.{src_field}_buf);"));
                    self.line(&format!("{var_name}.rebuild_bind_group();"));
                    // No Rust value exists for `param_name` to record in `param_to_arg` --
                    // record only the one thing a sibling output field's fill expression
                    // might still need from it (its element count), computed straight from
                    // the buffer's byte size divided by this field's own device element
                    // width (the aliased buffer is reused as-is, so the width matches).
                    let inner = kernel_host_scalar_type(&array_inner_type(&field.ty));
                    param_to_len.insert(param_name, format!(
                        "({src_kvar}.{src_field}_buf.size() as usize / std::mem::size_of::<{inner}>())"
                    ));
                } else {
                    let a = self.emit_expr(&arg.value);
                    param_to_arg.insert(param_name, a.clone());
                    let inner = kernel_host_scalar_type(&array_inner_type(&field.ty));
                    let convert = if inner == "half::f16" { "x".to_string() } else { format!("x as {inner}") };
                    // If this constructor argument is literally one of the *current*
                    // function's own parameters, and that parameter is typed
                    // `BoringKernelArg<T>` (`current_fn_gpu_arg_param_names` —
                    // `Checker::scan_fn_gpu_arg_params`/its transpiler-side mirror found it
                    // used *only* this way), or a same-function local bound directly to a
                    // `fn_returns_resident` call (`resident_call_vars` —
                    // `try_emit_gpu_resident_call_let`, also a genuine `BoringKernelArg<T>`-typed
                    // Rust binding), branch on the enum instead of always uploading: a
                    // resident argument hands its buffer over directly (an `Arc::clone`, no
                    // data copy), a host argument uploads exactly as before. See
                    // docs/scoped-access-blocks.md's "Kernel Constructor Interaction".
                    let is_gpu_arg_param = matches!(&arg.value.kind, ExprKind::Var(pname)
                        if self.current_fn_gpu_arg_param_names.contains(pname.as_str())
                            || self.resident_call_vars.contains_key(pname.as_str()));
                    if is_gpu_arg_param && self.config.is_simd_target {
                        self.line(&format!("match &{a} {{"));
                        self.line("    BoringKernelArg::Host(v) => {");
                        self.line(&format!(
                            "        {var_name}.copy_{field_name}_to_device(&v.iter().map(|&x| {convert}).collect::<Vec<{inner}>>());"
                        ));
                        self.line("    }");
                        self.line("}");
                    } else if is_gpu_arg_param {
                        self.line(&format!("match &{a} {{"));
                        self.line("    BoringKernelArg::Resident(buf, _len) => {");
                        if field.binding == FieldBinding::Let {
                            // Read-only kernel inputs can share the exact resident
                            // allocation. Arc cloning only retains the handle; it does
                            // not submit a device-to-device copy.
                            self.line(&format!("        {var_name}.{field_name}_buf = std::sync::Arc::clone(buf);"));
                        } else {
                            // Mutable destinations retain value semantics: a second
                            // kernel gets independent storage unless the source language
                            // eventually grows an explicit in-place/borrow contract.
                            self.line(&format!("        {var_name}.{field_name}_buf = __boring_gpu_copy_d2d(&__boring_gpu_device(), &__boring_gpu_queue(), buf);"));
                        }
                        self.line(&format!("        {var_name}.rebuild_bind_group();"));
                        self.line("    }");
                        self.line("    BoringKernelArg::Host(v) => {");
                        self.line(&format!(
                            "        {var_name}.copy_{field_name}_to_device(&v.iter().map(|&x| {convert}).collect::<Vec<{inner}>>());"
                        ));
                        self.line("    }");
                        self.line("}");
                    } else {
                        self.line(&format!(
                            "{var_name}.copy_{field_name}_to_device(&{a}.iter().map(|&x| {convert}).collect::<Vec<{inner}>>());"
                        ));
                    }
                    arg_rust = Some(a);
                }
            }

            if scalar_fields.is_empty() { continue; }

            // Every field left is a scalar shadow-axis field (see `is_buffer_field`
            // above) -- always needs the argument's own Rust value, computed once
            // and shared across every such field fed by this same param.
            let a = match arg_rust {
                Some(a) => a,
                None => {
                    let a = self.emit_expr(&arg.value);
                    param_to_arg.insert(param_name, a.clone());
                    a
                }
            };
            for field in scalar_fields {
                let field_name = &field.name;
                if let Type::ArrayN(inner, _) = &field.ty {
                    // A `'const`-qualified fixed-size array field (`[float, W*H]'const
                    // weights`) isn't a device buffer at all -- wgpu packs it straight into
                    // the kernel's `#[repr(C)] Params` struct as `[T; N]` (see wgpu::host's
                    // own `GpuQual::Const` struct-field arm), using the same narrowed width
                    // as an actual device buffer (`wgpu::host::host_scalar_type`, e.g. `float`/
                    // `float64` -> `f32` -- WGSL has no 64-bit float, see that function's own
                    // doc) -- so `kernel_host_scalar_type` (this file's mirror of that same
                    // mapping) is the right width here too, not `kernel_host_element_type`
                    // (host-native width, used for a value already round-tripped off a GPU
                    // buffer -- wrong type here, `weights` never leaves the Params struct).
                    // The blanket `_ => "i64"` fallback `kernel_host_scalar_type` used to hit
                    // for any type it didn't otherwise recognize (including this one)
                    // previously emitted a nonsensical whole-array-to-scalar cast
                    // (`blur.weights = (w) as i64;`) instead of the needed per-element cast +
                    // `Vec<T>` -> `[T; N]` conversion. The target array's length is inferred
                    // from the field's own declared `[T; N]` type at the assignment site, no
                    // need to spell `N` again.
                    let elem = kernel_host_scalar_type(inner);
                    self.line(&format!(
                        "{var_name}.{field_name} = {a}.iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>().try_into().unwrap();"
                    ));
                } else if let (true, Type::Named(struct_name)) = (self.config.is_simd_target, simd_struct_base(&field.ty)) {
                    if self.struct_fields.contains_key(struct_name.as_str()) {
                        self.line(&format!("{var_name}.{field_name} = __device_{struct_name}_from(&({a}));"));
                    } else {
                        let cast = kernel_host_scalar_type(&field.ty);
                        self.line(&format!("{var_name}.{field_name} = ({a}) as {cast};"));
                    }
                } else {
                    let cast = kernel_host_scalar_type(&field.ty);
                    if cast == "half::f16" {
                        let value = if self.infer_float_width(&arg.value) == Some("f16") {
                            a.clone()
                        } else {
                            format!("half::f16::from_f32(({a}) as f32)")
                        };
                        self.line(&format!("{var_name}.{field_name} = {value};"));
                    } else {
                        self.line(&format!("{var_name}.{field_name} = ({a}) as {cast};"));
                    }
                }
            }
        }

        // Scalar fields the loop above never touched because their `init()`-body
        // assignment is a *computed* expression over other init params, not a
        // bare `field = param` passthrough (`kernel_param_to_field_map` only
        // recognizes that exact shape) — e.g. `half_dim = dh / 2`. `Kernel::new()`
        // (see wgpu::host::emit_kernel_new) leaves any such field at its Rust
        // default (0/0.0) forever, silently, with no error anywhere: the field is
        // declared and used correctly inside the kernel body, so nothing else
        // catches the gap. Translate the init-body expression into Rust here,
        // substituting each init param for the Rust expression the constructor
        // call actually passed (`param_to_arg`, already populated by the loop
        // above), the same way `kernel_output_fill_map`'s array-fill expressions
        // are substituted below.
        for (field_name, expr) in Self::kernel_derived_scalar_field_map(decl) {
            let Some(field) = decl.fields.iter().find(|f| f.name == field_name) else { continue };
            if is_gpu_buffer_ty(&field.ty) { continue; }
            let cast = kernel_host_scalar_type(&field.ty);
            let rust_expr = self.substitute_and_emit(&expr, &param_to_arg, &param_to_len);
            if cast == "half::f16" {
                let value = if self.infer_float_width(&expr) == Some("f16") {
                    rust_expr
                } else {
                    format!("half::f16::from_f32(({rust_expr}) as f32)")
                };
                self.line(&format!("{var_name}.{field_name} = {value};"));
            } else {
                self.line(&format!("{var_name}.{field_name} = ({rust_expr}) as {cast};"));
            }
        }

        // `'unified`/`'global` array fields the loop above never touched are outputs
        // allocated in `init()` via `field = [value for ..<count]` (e.g. `mel = [0.0 for
        // ..<n_mels * n_frames]`) or a plain bracketed literal (e.g. `out = [0.0, 0.0,
        // 0.0]`), not fed by a constructor argument. `Kernel::new()` creates every
        // buffer at size 0 (see wgpu::host::emit_kernel_new) because it has no
        // host-side notion of this init expression — without this, the buffer stays 0
        // bytes forever and the bind group (fixed at construction) permanently
        // references a too-small buffer, failing GPU validation (or, for the literal
        // case, silently truncating readback since the buffer landed at the wgpu
        // backend's own placeholder size instead) the first time the kernel actually
        // runs. Fill it here, through the same copy_{field}_to_device the loop above
        // already uses for inputs, which resizes the buffer to match and rebuilds the
        // bind group (see wgpu::host).
        for (field_name, init) in Self::kernel_output_fill_map(decl) {
            if param_to_field.values().any(|fields| fields.contains(&field_name)) { continue; }
            let Some(field) = decl.fields.iter().find(|f| f.name == field_name) else { continue };
            let inner = kernel_host_scalar_type(&array_inner_type(&field.ty));
            // A bare numeric literal element of a fixed-point array is built as the newtype
            // (`as` cannot convert to it, and the later `strip_fixed_casts` would leave a float).
            let elem_fmt = fixed_kernel_fmt(&array_inner_type(&field.ty));
            match init {
                KernelOutputInit::Alloc(count) => {
                    let count_rust = self.substitute_and_emit(&count, &param_to_arg, &param_to_len);
                    self.line(&format!(
                        "{var_name}.resize_{field_name}(({count_rust}) as usize);"
                    ));
                }
                KernelOutputInit::Fill(value, count) => {
                    let value_rust = match elem_fmt.and_then(|f| self.emit_fixed_literal(&value, &f)) {
                        Some(lit) => lit,
                        None => format!("({}) as {inner}", self.substitute_and_emit(&value, &param_to_arg, &param_to_len)),
                    };
                    let count_rust = self.substitute_and_emit(&count, &param_to_arg, &param_to_len);
                    self.line(&format!(
                        "{var_name}.copy_{field_name}_to_device(&vec![{value_rust}; ({count_rust}) as usize]);"
                    ));
                }
                KernelOutputInit::Literal(elems) => {
                    let elems_rust: Vec<String> = elems.iter()
                        .map(|e| match elem_fmt.and_then(|f| self.emit_fixed_literal(e, &f)) {
                            Some(lit) => lit,
                            None => format!("({}) as {inner}", self.substitute_and_emit(e, &param_to_arg, &param_to_len)),
                        })
                        .collect();
                    self.line(&format!(
                        "{var_name}.copy_{field_name}_to_device(&vec![{}]);",
                        elems_rust.join(", ")
                    ));
                }
                KernelOutputInit::Comp(var, value, count) => {
                    // `var` is a genuine loop variable, not an init parameter — it's
                    // deliberately absent from `param_to_arg`/`param_to_len`, so
                    // `substitute_and_emit`'s `Var` branch falls through to
                    // `map_builtin_var`, which returns an unrecognized lowercase name
                    // verbatim (`escape_rust_keyword`) — exactly the closure parameter
                    // name used below, so `value`'s translation lines up whether or
                    // not it actually references `var`.
                    let value_rust = self.substitute_and_emit(&value, &param_to_arg, &param_to_len);
                    let count_rust = self.substitute_and_emit(&count, &param_to_arg, &param_to_len);
                    self.line(&format!(
                        "{var_name}.copy_{field_name}_to_device(&(0..({count_rust}) as usize).map(|{var}| ({value_rust}) as {inner}).collect::<Vec<{inner}>>());"
                    ));
                }
            }
        }
    }

    /// Scan a kernel's (first) `init` body for `field = [value for ..<count]`
    /// (`ExprKind::ArrayFill`), `field = [..<count]` (`ExprKind::ArrayAlloc`),
    /// `field = [value for i in ..<count]` (`ExprKind::
    /// ArrayComp`), or plain `field = [e0, e1, ...]` (`ExprKind::Array`) assignments
    /// — the conventions this codebase's kernels use to size a `'unified` output
    /// buffer to its runtime size. Returns `field name -> KernelOutputInit`.
    fn kernel_output_fill_map(decl: &KernelDecl) -> std::collections::HashMap<String, KernelOutputInit> {
        let mut map = std::collections::HashMap::new();
        if let Some(init) = decl.inits.first() {
            for stmt in &init.body {
                if let Stmt::Expr(e) = stmt {
                    if let ExprKind::Assign(lhs, rhs) = &e.kind {
                        if let ExprKind::Var(field) = &lhs.kind {
                            match &rhs.kind {
                                ExprKind::ArrayAlloc { count } => {
                                    map.insert(field.clone(), KernelOutputInit::Alloc(count.clone()));
                                }
                                ExprKind::ArrayFill { value, count } => {
                                    map.insert(field.clone(), KernelOutputInit::Fill((**value).clone(), count.clone()));
                                }
                                ExprKind::Array(elems) => {
                                    map.insert(field.clone(), KernelOutputInit::Literal(elems.clone()));
                                }
                                ExprKind::ArrayComp { expr, var, count } => {
                                    map.insert(field.clone(), KernelOutputInit::Comp(var.clone(), (**expr).clone(), count.clone()));
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        map
    }

    /// Translate a boring `Expr` (an init-body fill/count expression, referencing only
    /// `init()`'s own parameter names) into a Rust expression string, substituting each
    /// parameter name for the Rust expression the constructor call actually passed for
    /// it (`subst`). Handles the small arithmetic subset these expressions use in
    /// practice (bare param references, integer/float literals, `+ - * /`); anything
    /// richer falls back to the general emitter (which won't have the substitution
    /// applied, but is a safe default since these expressions are deliberately simple by
    /// convention — see `kernel_output_fill_map`'s doc).
    fn substitute_and_emit(
        &self,
        expr: &Expr,
        subst: &std::collections::HashMap<&str, String>,
        len_subst: &std::collections::HashMap<&str, String>,
    ) -> String {
        match &expr.kind {
            // An init()-param reference substitutes to the constructor call's own
            // arg expression; anything else (e.g. this kernel's `n` in `result =
            // [0 for ..<n]`, referring to a top-level `let n = 1000` rather than an
            // init param) must still go through `map_builtin_var` — a bare
            // `name.clone()` fallback used to reproduce the boring-source name
            // verbatim even when that top-level `let` was promoted to an
            // uppercased Rust `const` (`gpu_top_level_const_names`), leaving a
            // stale lowercase reference the const's own uppercased declaration
            // doesn't satisfy (vector_add_gpu.br's wgpu regression: "cannot find
            // value `n`").
            ExprKind::Var(name) => subst.get(name.as_str()).cloned().unwrap_or_else(|| self.map_builtin_var(name)),
            ExprKind::Int(n) => n.to_string(),
            ExprKind::Float(f) => f.to_string(),
            ExprKind::BinOp(op, l, r) => {
                let l_s = self.substitute_and_emit(l, subst, len_subst);
                let r_s = self.substitute_and_emit(r, subst, len_subst);
                format!("({} {} {})", l_s, crate::transpiler::helpers::binop_str(op), r_s)
            }
            // `init_param.length`/`.count` (e.g. `y = [0.0 for ..<xs.length]`) — substitute
            // the object first, then `.len()`, same as the general `map_field` convention.
            // Falling through to `self.emit_expr(expr)` for this shape (the old
            // behavior) is wrong two ways over: it never applies the substitution (the
            // init param name isn't a real Rust binding at this call site), and
            // `emit_expr` itself treats an unknown lowercase name as a module path,
            // producing `xs::length` — not merely unsubstituted but not even valid
            // field-access syntax. `len_subst` takes priority when present: a param
            // consumed via the resident-alias fast path (see
            // `emit_kernel_construction`) has no Rust value to append `.len()` to at
            // all, only a pre-computed count expression.
            ExprKind::Field(obj, field) if field == "length" || field == "count" => {
                if let ExprKind::Var(name) = &obj.kind {
                    if let Some(ready) = len_subst.get(name.as_str()) {
                        return ready.clone();
                    }
                }
                format!("{}.len()", self.substitute_and_emit(obj, subst, len_subst))
            }
            _ => self.emit_expr(expr),
        }
    }

    /// True when `decl` declares a `Dimension`-typed `'const` field (inferred for a
    /// bare `let Dimension name`, per the parser's binding-based qualifier rule) --
    /// matches `wgpu::host`'s own `has_dim_field` check, which this must stay
    /// consistent with since it's replicating that function's constructor signature.
    fn kernel_has_dim_field(decl: &KernelDecl) -> bool {
        decl.fields.iter().any(|f| {
            matches!(&f.ty, Type::Named(n) if n == "Dimension") && matches!(f.qual, GpuQual::Const)
        })
    }

    /// Construct a Dimension-sized kernel: `Kernel(Dimension(w, h))` → `Kernel::new((w)
    /// as i32, (h) as i32, device, queue)`, matching the flat `width, height` params
    /// `wgpu::host::emit_kernel_new` generates for a kernel with a Dimension field.
    fn emit_dim_kernel_construction(&mut self, var_name: &str, decl: &KernelDecl, args: &[Arg], line: usize, col: usize) {
        let Some(dim_arg) = args.first() else {
            self.push_error(line, col, format!(
                "kernel '{}' has a Dimension field but its constructor call passes no arguments -- expected `{}(Dimension(w, h))`",
                decl.name, decl.name
            ));
            return;
        };
        let ExprKind::Call(dim_callee, dim_args) = &dim_arg.value.kind else {
            self.push_error(dim_arg.value.line, dim_arg.value.col, format!(
                "kernel '{}': expected a `Dimension(w, h)` constructor argument (this kernel has a Dimension field), got a different expression",
                decl.name
            ));
            return;
        };
        if !matches!(&dim_callee.kind, ExprKind::Var(n) if n == "Dimension") {
            self.push_error(dim_arg.value.line, dim_arg.value.col, format!(
                "kernel '{}': expected a `Dimension(w, h)` constructor argument (this kernel has a Dimension field), got a different call",
                decl.name
            ));
            return;
        }
        if args.len() > 1 {
            self.push_error(line, col, format!(
                "kernel '{}': constructor call passes {} argument(s), but only the leading `Dimension(w, h)` is supported for a kernel with a Dimension field -- the rest would be silently dropped",
                decl.name, args.len()
            ));
            return;
        }
        let w = dim_args.first().map(|a| self.emit_expr(&a.value)).unwrap_or_else(|| "0".into());
        let h = dim_args.get(1).map(|a| self.emit_expr(&a.value)).unwrap_or_else(|| "0".into());
        self.line(&format!(
            "let mut {var_name} = {}::new(({w}) as i32, ({h}) as i32, __boring_gpu_device(), __boring_gpu_queue());",
            decl.name
        ));
    }

    /// Scan a kernel's (first) `init` body for `field = param` assignments,
    /// returning a `param name -> field names` map — a single init param can
    /// legitimately feed more than one field's assignment, so every match is
    /// kept, not just the last one seen. This happens whenever a dynamic-shape
    /// field's shadow-axis assignment (`__field_axisN = param`, synthesized by
    /// `desugar_labeled_array` from either this field's own `.reshape(...)` or
    /// another field's dynamic-shape comprehension fill) reuses a dimension
    /// parameter that some other field's own `.reshape(...)` already used for
    /// one of *its* axes — e.g. a transpose kernel's `dst = [.. for col = rows,
    /// row = cols]` reusing the exact same `rows`/`cols` params that `src`'s
    /// own `src = s.reshape(col = cols, row = rows)` already mapped to
    /// `src`'s shadow-axis fields. A plain `param name -> field name` map (the
    /// previous shape here) would let the second match silently overwrite the
    /// first, permanently losing the earlier field's assignment — every kernel
    /// in this codebase's convention assigns each init param straight to a
    /// field (with any remaining fields, e.g. `'unified` outputs, zero-
    /// initialized separately) — richer init bodies aren't recognized here.
    fn kernel_param_to_field_map(decl: &KernelDecl) -> std::collections::HashMap<String, Vec<String>> {
        let mut map: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();
        if let Some(init) = decl.inits.first() {
            for stmt in &init.body {
                if let Stmt::Expr(e) = stmt {
                    if let ExprKind::Assign(lhs, rhs) = &e.kind {
                        if let ExprKind::Var(field) = &lhs.kind {
                            // A bare `field = param`, or `field = param as
                            // int` — desugar_labeled_array wraps a dynamic-
                            // shape LabeledArray field's shadow-axis
                            // assignment in an explicit `as int` cast (the
                            // source init param's own type isn't
                            // guaranteed), so the forwarded parameter is
                            // the Cast's inner Var, not the (nonexistent)
                            // bare one.
                            let param = match &rhs.kind {
                                ExprKind::Var(p) => Some(p),
                                ExprKind::Cast(inner, _) => match &inner.kind {
                                    ExprKind::Var(p) => Some(p),
                                    _ => None,
                                },
                                _ => None,
                            };
                            if let Some(param) = param {
                                let fields = map.entry(param.clone()).or_default();
                                if !fields.contains(field) {
                                    fields.push(field.clone());
                                }
                            }
                        }
                    }
                }
            }
        }
        map
    }

    /// Scan a kernel's (first) `init` body for `field = expr` assignments where
    /// `expr` is a *computed* expression over other init params, rather than a
    /// bare passthrough (`kernel_param_to_field_map` already handles `field =
    /// param` / `field = param as T`) or one of the array-output shapes
    /// `kernel_output_fill_map` already handles (`field = [value for ..<count]`,
    /// a comprehension, or a bracketed literal). Example: `half_dim = dh / 2`.
    /// Returns `field name -> that init-body RHS expression`, for
    /// `emit_kernel_construction` to translate with `substitute_and_emit` the
    /// same way an array-fill expression already is.
    fn kernel_derived_scalar_field_map(decl: &KernelDecl) -> std::collections::HashMap<String, Expr> {
        let mut map = std::collections::HashMap::new();
        if let Some(init) = decl.inits.first() {
            // A bare `field = name` is only a constructor-argument passthrough when
            // `name` is an init parameter; copying another *field* (an inline
            // kernel's captured `rows` feeding its `__dst_axis0` shadow) is a
            // derived value the host must assign itself.
            let is_init_param = |e: &Expr| matches!(&e.kind, ExprKind::Var(name)
                if init.params.iter().any(|param| &param.name == name));
            for stmt in &init.body {
                if let Stmt::Expr(e) = stmt {
                    if let ExprKind::Assign(lhs, rhs) = &e.kind {
                        if let ExprKind::Var(field) = &lhs.kind {
                            let is_passthrough = is_init_param(rhs)
                                || matches!(&rhs.kind, ExprKind::Cast(inner, _) if is_init_param(inner));
                            let is_array_init = matches!(&rhs.kind,
                                ExprKind::ArrayFill { .. } | ExprKind::ArrayAlloc { .. }
                                    | ExprKind::Array(_) | ExprKind::ArrayComp { .. });
                            if !is_passthrough && !is_array_init {
                                map.insert(field.clone(), (**rhs).clone());
                            }
                        }
                    }
                }
            }
        }
        map
    }

    /// CPU/SIMD `kernel: loop:` render loops: rewrites every bare `k(block = ..)`
    /// statement (at any depth inside `loop`/`if`/`while`/`for` bodies) of a tracked
    /// kernel variable into its own single-statement `kernel:` block so the ordinary
    /// dispatch lowering (`try_emit_kernel_dispatch`) applies to it.
    pub(crate) fn wrap_simd_kernel_dispatches(&self, stmts: &mut [Stmt]) {
        for stmt in stmts.iter_mut() {
            match stmt {
                Stmt::Expr(e) => {
                    let ExprKind::Call(callee, args) = &e.kind else { continue };
                    let ExprKind::Var(name) = &callee.kind else { continue };
                    if self.kernel_vars.contains_key(name.as_str())
                        && args.iter().any(|a| a.label.as_deref() == Some("block"))
                    {
                        let (line, col) = (e.line, e.col);
                        *stmt = Stmt::KernelBlock(KernelBlockStmt { body: vec![Stmt::Expr(e.clone())], line, col });
                    }
                }
                Stmt::Loop(l) => self.wrap_simd_kernel_dispatches(&mut l.body),
                Stmt::While(w) => self.wrap_simd_kernel_dispatches(&mut w.body),
                Stmt::For(f) => self.wrap_simd_kernel_dispatches(&mut f.body),
                Stmt::If(i) => {
                    for (_, body) in i.branches.iter_mut() {
                        self.wrap_simd_kernel_dispatches(body);
                    }
                    if let Some(body) = i.else_body.as_mut() {
                        self.wrap_simd_kernel_dispatches(body);
                    }
                }
                _ => {}
            }
        }
    }

    /// See the `Dimension` grid branch in `try_emit_kernel_dispatch`.
    fn simd_dimension_grid(&self, var_name: &str, args: &[Arg]) -> Option<(String, String, String)> {
        if !self.config.is_simd_target {
            return None;
        }
        let kname = self.kernel_vars.get(var_name)?;
        let decl = self.kernel_decls.get(kname)?;
        let dim = decl.fields.iter().find(|f| {
            matches!(&f.ty, Type::Named(n) if n == "Dimension") && matches!(f.qual, GpuQual::Const)
        })?;
        let block = args.iter().find(|a| a.label.as_deref() == Some("block"));
        let (bx, by) = match block.map(|b| &b.value.kind) {
            Some(ExprKind::Tuple(elems)) => {
                let get = |i: usize| elems.get(i).map(|e| self.emit_expr(e)).unwrap_or_else(|| "1".into());
                (get(0), get(1))
            }
            Some(_) => (self.emit_expr(&block?.value), "1".to_string()),
            None => ("1".to_string(), "1".to_string()),
        };
        let d = &dim.name;
        Some((
            format!("((({var_name}.{d}.width as u32) + ({bx}) as u32 - 1) / (({bx}) as u32))"),
            format!("((({var_name}.{d}.height as u32) + ({by}) as u32 - 1) / (({by}) as u32))"),
            "1".to_string(),
        ))
    }

    /// If `block` is a single `k(block=.., grid=..)` dispatch call on a
    /// tracked kernel variable, emit `k.dispatch(gx, gy, gz);` and return it.
    /// Otherwise returns `None` (caller falls through to naive passthrough).
    pub(crate) fn try_emit_kernel_dispatch(&mut self, block: &KernelBlockStmt) -> Option<String> {
        if self.kernel_decls.is_empty() {
            return None;
        }
        let [Stmt::Expr(e)] = block.body.as_slice() else { return None };
        let ExprKind::Call(callee, args) = &e.kind else { return None };
        let ExprKind::Var(var_name) = &callee.kind else { return None };
        if !self.kernel_vars.contains_key(var_name.as_str()) {
            return None;
        }

        let (gx, gy, gz) = if let Some(g) = args.iter().find(|a| a.label.as_deref() == Some("grid")) {
            match &g.value.kind {
                ExprKind::Tuple(elems) => {
                    let get = |i: usize| elems.get(i).map(|e| self.emit_expr(e)).unwrap_or_else(|| "1".into());
                    (get(0), get(1), get(2))
                }
                _ => (self.emit_expr(&g.value), "1".to_string(), "1".to_string()),
            }
        } else if let Some(axes) = self.labeled_array_dispatch_field_dims(var_name) {
            // No explicit `grid=`: default from the kernel's fixed-shape
            // LabeledArray field's compile-time axis sizes and the `block=`
            // workgroup size (also a dispatch-site arg here, unlike
            // CUDA/ROCm/Metal's runtime block_dim param) — see
            // docs/array-multidim-types.md. Missing axes default to 1, same
            // as the explicit-`grid=`-tuple case above. Generalized to N axes
            // and to an arbitrary const-generic axis-size expression (not
            // just a literal `ConstInt`).
            let (bx, by, bz) = if let Some(b) = args.iter().find(|a| a.label.as_deref() == Some("block")) {
                match &b.value.kind {
                    ExprKind::Tuple(elems) => {
                        let get = |i: usize| elems.get(i).map(|e| self.emit_expr(e)).unwrap_or_else(|| "1".into());
                        (get(0), get(1), get(2))
                    }
                    _ => (self.emit_expr(&b.value), "1".to_string(), "1".to_string()),
                }
            } else {
                ("1".to_string(), "1".to_string(), "1".to_string())
            };
            let axis = |i: usize, block_expr: &str| -> String {
                match axes.get(i).and_then(|a| a.size.as_ref()) {
                    Some(crate::ast::ConstExpr(boxed)) => {
                        let n = crate::transpiler::helpers::const_expr_to_c_like(boxed);
                        format!("(({} + ({}) - 1) / ({}))", n, block_expr, block_expr)
                    }
                    None => "1".to_string(),
                }
            };
            (axis(0, &bx), axis(1, &by), axis(2, &bz))
        } else if let Some(shadows) = self.labeled_array_dispatch_field_shadows(var_name) {
            // Desugared dynamic-shape LabeledArray: shadow fields carry each
            // axis's size at runtime — see docs/array-multidim-types.md.
            // Same `block=` extraction as the fixed-shape branch above (wgpu
            // computes the grid at this
            // dispatch call site, not inside a method on the kernel type, so
            // there's no `self.field` context to read the shadow through —
            // `shadow_grid_axes` reads it via the kernel variable instead).
            let (bx, by, bz) = if let Some(b) = args.iter().find(|a| a.label.as_deref() == Some("block")) {
                match &b.value.kind {
                    ExprKind::Tuple(elems) => {
                        let get = |i: usize| elems.get(i).map(|e| self.emit_expr(e)).unwrap_or_else(|| "1".into());
                        (get(0), get(1), get(2))
                    }
                    _ => (self.emit_expr(&b.value), "1".to_string(), "1".to_string()),
                }
            } else {
                ("1".to_string(), "1".to_string(), "1".to_string())
            };
            shadow_grid_axes(var_name, &shadows, [bx.as_str(), by.as_str(), bz.as_str()])
        } else if let Some(dim_grid) = self.simd_dimension_grid(var_name, args) {
            // CPU/SIMD: a kernel with a `Dimension` field infers a 2D grid from it
            // (`ceil(dim.width / block_x), ceil(dim.height / block_y)`), same rule as
            // the wgpu/Metal Screen hosts (docs/gpu-display.md, "Dispatch grid").
            dim_grid
        } else {
            // No explicit `grid=`, and no LabeledArray field (fixed- or
            // dynamic-shape) to auto-infer one from at transpile time — a
            // plain `[T]'unified`/`'global` field's *length* isn't known
            // here (its Rust representation varies by backend — e.g. a
            // read-only field becomes a bare GPU buffer handle with no
            // element count on wgpu — so there's no single safe way to read
            // it back at this shared, backend-agnostic call site). Silently
            // dispatching one `block=`-sized workgroup regardless of the
            // real element count is a real, confirmed footgun (found via
            // this cycle's examples-verification pass: `examples/saxpy.br`
            // and `examples/vector_add_gpu.br` both cross-checked wrong
            // against `boring run`'s own interpreter simulation before both
            // were fixed to pass `grid=` explicitly) — flagged with a
            // build-time warning rather than silence, but intentionally
            // left non-fatal: turning it into a hard error would also
            // reject every existing test/example kernel dispatch that
            // relies on this same default deliberately (a single-workgroup
            // dispatch where `block=` already covers every element).
            self.push_warning(block.line, block.col, format!(
                "kernel `{var_name}` dispatch has no `grid=` and no LabeledArray field to auto-infer \
                 one from — defaulting to a single `block=`-sized workgroup; if the field holds more \
                 elements than that, pass `grid=` explicitly (e.g. `{var_name}(block = ..., grid = ...)`)"
            ));
            ("1".to_string(), "1".to_string(), "1".to_string())
        };
        if self.config.is_simd_target || self.config.wgpu_dynamic_block {
            let (bx, by, bz) = if let Some(b) = args.iter().find(|a| a.label.as_deref() == Some("block")) {
                match &b.value.kind {
                    ExprKind::Tuple(es) => {
                        let get = |i: usize, this: &Self| es.get(i).map(|e| this.emit_expr(e)).unwrap_or_else(|| "1".into());
                        (get(0,self), get(1,self), get(2,self))
                    }
                    _ => (self.emit_expr(&b.value), "1".into(), "1".into()),
                }
            } else { ("1".into(), "1".into(), "1".into()) };
            // `prefer = .cpu|.gpu` on a launch of a multi-target build: a placement hint for
            // this launch, handed to the kernel for the `dispatch` that follows.
            let hint = if self.config.unified_routing {
                args.iter()
                    .find(|a| a.label.as_deref() == Some("prefer"))
                    .and_then(|a| match &a.value.kind {
                        ExprKind::DotIdent(class) => crate::ast::DeviceClass::from_name(class),
                        _ => None,
                    })
                    .map(|class| format!("{var_name}.__prefer = Some(crate::unified::Class::{}); ", class.runtime_variant()))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let method = if self.config.is_simd_target { "dispatch" } else { "dispatch_block" };
            Some(format!("{hint}{var_name}.{method}(({gx}) as u32, ({gy}) as u32, ({gz}) as u32, ({bx}) as u32, ({by}) as u32, ({bz}) as u32)?;"))
        } else {
            Some(format!("{var_name}.dispatch(({gx}) as u32, ({gy}) as u32, ({gz}) as u32)?;"))
        }
    }

    /// If `var_name` is a tracked kernel variable whose type has a
    /// device-resident fixed-shape LabeledArray field (`'unified`/`'global`/
    /// `'actor'global`/`'actor'unified`), return its axis list for
    /// grid-default purposes.
    fn labeled_array_dispatch_field_dims(&self, var_name: &str) -> Option<Vec<crate::ast::LabeledAxis>> {
        let kname = self.kernel_vars.get(var_name)?;
        let decl = self.kernel_decls.get(kname)?;
        decl.fields.iter()
            .find(|f| matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified)
                && f.ty.as_labeled_array().is_some())
            .and_then(|f| f.ty.as_labeled_array().map(|(_, axes)| axes.to_vec()))
    }

    /// Sibling of `labeled_array_dispatch_field_dims` for the *desugared*
    /// dynamic-shape case — see
    /// `transpiler::helpers::desugared_labeled_array_shadow_fields`'s doc.
    fn labeled_array_dispatch_field_shadows(&self, var_name: &str) -> Option<Vec<String>> {
        let kname = self.kernel_vars.get(var_name)?;
        let decl = self.kernel_decls.get(kname)?;
        decl.fields.iter()
            .filter(|f| matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified)
                && matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _)))
            .find_map(|f| crate::transpiler::helpers::desugared_labeled_array_shadow_fields(&f.name, &decl.fields))
    }


    /// The declaration of `field` on the kernel behind `obj`, when `obj` is a tracked kernel variable.
    pub(crate) fn kernel_field_decl(&self, obj: &Expr, field: &str) -> Option<&KernelFieldDecl> {
        let ExprKind::Var(var_name) = &obj.kind else { return None };
        let kname = self.kernel_vars.get(var_name.as_str())?;
        self.kernel_decls.get(kname)?.fields.iter().find(|f| f.name == field)
    }

    /// Is `obj.field` a buffer the multi-target CPU host routes to backends? Its reads and
    /// writes then go through the residency hooks (`copy_<field>_to_host`/`_to_device`).
    pub(crate) fn routed_array_field(&self, obj: &Expr, field: &str) -> Option<&KernelFieldDecl> {
        let ExprKind::Var(var_name) = &obj.kind else { return None };
        self.routed_array_field_of(var_name, field)
    }

    /// The position of `field` among the routed arguments of the kernel behind `var_name` (the
    /// index the router knows the buffer by), when it is a routed buffer.
    pub(crate) fn routed_field_index(&self, var_name: &str, field: &str) -> Option<usize> {
        self.routed_array_field_of(var_name, field)?;
        let decl = self.kernel_decls.get(self.kernel_vars.get(var_name)?)?;
        crate::transpiler::unified::route_fields(decl)?.iter().position(|f| f.name == field)
    }

    /// [`Self::routed_array_field`] for a kernel variable named `var_name`.
    pub(crate) fn routed_array_field_of(&self, var_name: &str, field: &str) -> Option<&KernelFieldDecl> {
        if !self.config.unified_routing {
            return None;
        }
        let kname = self.kernel_vars.get(var_name)?;
        let decl = self.kernel_decls.get(kname)?;
        let f = decl.fields.iter().find(|f| f.name == field)?;
        (matches!(f.ty, Type::Array(_)) && crate::transpiler::unified::route_fields(decl).is_some()).then_some(f)
    }

    /// If `obj.field` reads a `'unified`/`'global` array field on a tracked
    /// kernel variable, emit the GPU read-back call (converted back to the
    /// host's f64/i64 element type) instead of a plain field access.
    pub(crate) fn try_emit_kernel_field_read(&self, obj: &Expr, field: &str) -> Option<String> {
        if self.kernel_decls.is_empty() {
            return None;
        }
        // `copy_{field}_to_host()` returns an owned Vec -- an rvalue, not an lvalue.
        // Assigning through it (`k.output[i] = v`, `k.output[i] /= x`) would emit Rust
        // that tries to mutate a temporary. Fall through to the plain field access
        // instead, matching the analogous guard for array-index assignment above.
        let ExprKind::Var(var_name) = &obj.kind else {
            return None;
        };
        let kname = self.kernel_vars.get(var_name.as_str())?;
        let decl = self.kernel_decls.get(kname)?;
        let field_decl: &KernelFieldDecl = decl.fields.iter().find(|f| f.name == field)?;
        if self.in_lhs_assign.get() {
            // A host write into a routable kernel's buffer (`k.buf[i] = v`) edits the CPU copy
            // in place: the multi-target CPU host first brings the newest data back from the
            // backend that holds it (see `__cpu_<field>` in `simd.rs`).
            let routable = self.config.unified_routing
                && matches!(field_decl.ty, Type::Array(_))
                && crate::transpiler::unified::route_fields(decl).is_some();
            return routable.then(|| format!("{var_name}.__cpu_{field}()"));
        }
        // A routed screen surface: the CPU host presents its own `Vec`, brought up to date from
        // the backend that holds the newest pixels.
        if matches!(field_decl.qual, GpuQual::Surface) {
            return self.routed_array_field(obj, field).map(|_| format!("{var_name}.copy_{field}_to_host()"));
        }
        if !matches!(
            field_decl.qual,
            GpuQual::Unified
                | GpuQual::Global
                | GpuQual::ActorGlobal
                | GpuQual::ActorUnified
        )
            || !is_gpu_buffer_ty(&field_decl.ty)
        {
            return None;
        }
        let host_ty = kernel_host_element_type(&array_inner_type(&field_decl.ty));
        Some(format!(
            "{var_name}.copy_{field}_to_host().iter().map(|&x| x as {host_ty}).collect::<Vec<{host_ty}>>()"
        ))
    }

    /// If the function currently being emitted has a GPU-resident return type
    /// (`current_fn_returns_resident`, set in `emit_top.rs::emit_fn`) and `expr` is a
    /// bare `k.field` read on a tracked kernel instance whose field is
    /// `'unified`/`'global`, emits `BoringKernelArg::Resident(Arc::clone(&k.field_buf),
    /// len)` instead of the unconditional `copy_field_to_host()` download
    /// `try_emit_kernel_field_read` would otherwise produce. The buffer survives the
    /// kernel instance's own drop at function exit because the field is already
    /// `Arc<wgpu::Buffer>` (`wgpu::host::emit_kernel_struct`) — cloning the `Arc` out
    /// is all this needs; no `Rc<RefCell<_>>`/`Arc<Mutex<_>>` wrapping of the whole
    /// kernel instance is required (see docs/scoped-access-blocks.md's
    /// "Implementation Notes" for why that was originally thought necessary).
    /// Called from `emit_stmt.rs`'s tail-expression handling, in place of the normal
    /// expression emitter, when this returns `Some`.
    pub(crate) fn try_emit_gpu_resident_return(&self, expr: &Expr) -> Option<String> {
        self.current_fn_returns_resident.as_ref()?;
        if let ExprKind::Var(name) = &expr.kind {
            if self.gpu_resident_vars.contains_key(name.as_str())
                || self.resident_call_vars.contains_key(name.as_str())
                || self.current_fn_gpu_arg_param_names.contains(name.as_str())
            {
                return Some(format!("{name}.clone()"));
            }
        }
        if self.expr_is_gpu_resident_field(expr) {
            return Some(super::emit_let::clone_of_place(&self.emit_expr(expr)));
        }
        let ExprKind::Field(obj, field) = &expr.kind else { return None };
        let ExprKind::Var(var_name) = &obj.kind else { return None };
        let kname = self.kernel_vars.get(var_name.as_str())?;
        let decl = self.kernel_decls.get(kname)?;
        let field_decl: &KernelFieldDecl = decl.fields.iter().find(|f| &f.name == field)?;
        if !matches!(field_decl.qual, GpuQual::Unified | GpuQual::Global)
            || !is_gpu_buffer_ty(&field_decl.ty)
        {
            return None;
        }
        if self.config.is_simd_target {
            return Some(format!(
                "BoringKernelArg::Host({var_name}.copy_{field}_to_host())"
            ));
        }
        let inner_ty = array_inner_type(&field_decl.ty);
        let len_expr = if crate::transpiler::wgpu::uses_packed_buffer_elements(&inner_ty) {
            format!("{var_name}.{field}_len")
        } else {
            // Non-packed buffers have no padding, so their byte size divided by the
            // actual device element width is their exact logical element count.
            let device_ty = kernel_host_scalar_type(&inner_ty);
            format!("({var_name}.{field}_buf.size() as usize) / std::mem::size_of::<{device_ty}>()")
        };
        Some(format!(
            "BoringKernelArg::Resident(std::sync::Arc::clone(&{var_name}.{field}_buf), {len_expr})"
        ))
    }

    /// One element of a resident-tuple return's tail tuple-literal (see
    /// `try_emit_gpu_resident_tuple_return`): is `expr` itself already resident —
    /// either a bare `k.field` read (same construction `try_emit_gpu_resident_return`
    /// builds for the single-value case), or a bare `Var` already bound to a
    /// `BoringKernelArg<T>` Rust value (a same-scope `'kernel'unified` alias
    /// (`gpu_resident_vars`), a local bound to a `fn_returns_resident` call
    /// (`resident_call_vars`), or the *enclosing* function's own
    /// transitively-qualifying parameter (`current_fn_gpu_arg_param_names`) forwarded
    /// straight through)? `None` means "not detectably resident" — the caller falls
    /// back to wrapping it in `BoringKernelArg::Host(...)`, since the Rust return type at
    /// this tuple position is `BoringKernelArg<T>` regardless of what this particular
    /// tail expression happens to produce.
    fn try_resident_tuple_element(&self, expr: &Expr) -> Option<String> {
        if let ExprKind::Field(obj, field) = &expr.kind {
            let ExprKind::Var(var_name) = &obj.kind else { return None };
            let kname = self.kernel_vars.get(var_name.as_str())?;
            let decl = self.kernel_decls.get(kname)?;
            let field_decl: &KernelFieldDecl = decl.fields.iter().find(|f| &f.name == field)?;
            if !matches!(field_decl.qual, GpuQual::Unified | GpuQual::Global)
                || !is_gpu_buffer_ty(&field_decl.ty)
            {
                return None;
            }
            if self.config.is_simd_target {
                return Some(format!(
                    "BoringKernelArg::Host({var_name}.copy_{field}_to_host())"
                ));
            }
            let inner_ty = array_inner_type(&field_decl.ty);
            let len_expr = if crate::transpiler::wgpu::uses_packed_buffer_elements(&inner_ty) {
                format!("{var_name}.{field}_len")
            } else {
                let device_ty = kernel_host_scalar_type(&inner_ty);
                format!("({var_name}.{field}_buf.size() as usize) / std::mem::size_of::<{device_ty}>()")
            };
            return Some(format!(
                "BoringKernelArg::Resident(std::sync::Arc::clone(&{var_name}.{field}_buf), {len_expr})"
            ));
        }
        if let ExprKind::Var(name) = &expr.kind {
            if self.gpu_resident_vars.contains_key(name.as_str())
                || self.resident_call_vars.contains_key(name.as_str())
                || self.current_fn_gpu_arg_param_names.contains(name.as_str())
            {
                return Some(format!("{name}.clone()"));
            }
        }
        if self.expr_is_gpu_resident_field(expr) {
            return Some(super::emit_let::clone_of_place(&self.emit_expr(expr)));
        }
        None
    }

    /// Tuple counterpart of `try_emit_gpu_resident_return`: if the function currently
    /// being emitted has a resident-tuple return type (`current_fn_returns_resident_tuple`,
    /// set in `emit_top.rs::emit_fn`) and `expr` is a tuple literal matching that
    /// arity, emits each element according to its own position's residency —
    /// `try_resident_tuple_element` (chained, no download) when recognized,
    /// `BoringKernelArg::Host((expr).clone())` otherwise (a plain host value surfacing at
    /// a position whose Rust type is `BoringKernelArg<T>` regardless), and the ordinary
    /// expression emitter for a non-resident position. Called from `emit_stmt.rs`'s
    /// tail-expression handling, same convention as `try_emit_gpu_resident_return`.
    pub(crate) fn try_emit_gpu_resident_tuple_return(&self, expr: &Expr) -> Option<String> {
        let flags = self.current_fn_returns_resident_tuple.as_ref()?;
        let ExprKind::Tuple(elems) = &expr.kind else { return None };
        if elems.len() != flags.len() { return None; }
        let parts: Vec<String> = elems.iter().enumerate().map(|(i, el)| {
            if flags.get(i).copied().unwrap_or(false) {
                self.try_resident_tuple_element(el)
                    .unwrap_or_else(|| format!("BoringKernelArg::Host(({}).clone())", self.emit_expr(el)))
            } else {
                self.emit_expr_owned(el)
            }
        }).collect();
        Some(format!("({})", parts.join(", ")))
    }
}

pub(crate) fn array_inner_type(ty: &Type) -> Type {
    match ty {
        Type::Array(inner) | Type::ArrayN(inner, _) => (**inner).clone(),
        ty if ty.as_labeled_array().is_some() => ty.as_labeled_array().unwrap().0.clone(),
        other => other.clone(),
    }
}

/// GPU-buffer element type for a boring scalar type (matches
/// `wgpu::host::host_scalar_type` — GPU buffers always use 32-bit elements).
pub(crate) fn kernel_host_scalar_type(ty: &Type) -> &'static str {
    if let Some(device) = crate::transpiler::simd::simd_scalar_ty(ty) {
        return device;
    }
    if let Some(f) = fixed_kernel_fmt(ty) {
        return interned_fixed_name(&f);
    }
    match ty {
        Type::Int   => "i32",
        Type::Uint  => "u32",
        Type::Uint8 => "u8",
        Type::Int8   => "i8",
        Type::Int16  => "i16",
        Type::Int32  => "i32",
        Type::Int64  => "i64",
        Type::Int128 => "i128",
        Type::Uint16 => "u16",
        Type::Uint32 => "u32",
        Type::Uint64 => "u64",
        Type::Uint128 => "u128",
        // `float32` is already 32-bit, no narrowing needed. `float64` keeps this
        // function's own pre-existing narrowing to f32 -- this function models
        // the generic/portable `'kernel'unified` residency path (its own doc line
        // above: "GPU buffers always use 32-bit elements", matching wgpu, the
        // backend this path is primarily written for), which has no per-backend
        // knowledge to do otherwise. An earlier revision of this document/comment
        // claimed the `kernel_host_scalar_type` (f32) vs `kernel_host_element_type`
        // (f64) split for `float64` was a bug to remove — reverted: this path's
        // device-side representation is subject to a wgpu-shaped real hardware
        // constraint independent of what CUDA/ROCm/Metal support for an actual
        // `kernel struct` field (see those backends' own `Type::Float64` mappings,
        // which correctly do NOT narrow). The remaining gap — this generic path
        // silently narrowing `float64` instead of erroring the way a `kernel`
        // struct field now does via `wgsl_unsupported_f64`/`msl_unsupported_f64` —
        // is real but pre-existing (identical to `float`'s behavior before this
        // feature), not introduced by float32/float64, and is left as-is.
        Type::Float16 => "half::f16",
        Type::Float32 => "f32",
        Type::Float64 => "f32",
        Type::Bool  => "bool",
        Type::Named(n) => match n.as_str() {
            "int"                    => "i32",
            "uint"                   => "u32",
            "uint8"                  => "u8",
            "int8"                   => "i8",
            "int16"                  => "i16",
            "int32"                  => "i32",
            "int64"                  => "i64",
            "int128"                 => "i128",
            "uint16"                 => "u16",
            "uint32"                 => "u32",
            "uint64"                 => "u64",
            "uint128"                => "u128",
            "float16" | "f16" => "half::f16",
            "float32" | "float" | "float64" => "f32",
            "bool"                   => "bool",
            _                        => "i64",
        },
        Type::Qualified(inner, _) => kernel_host_scalar_type(inner),
        _ => "i64",
    }
}

/// Host-side (non-GPU) element type a value read back from a GPU buffer
/// should be converted to — boring `int`/`uint`/`float` are `isize`/`usize`/`f64`
/// everywhere outside a kernel buffer. Explicit fixed-width types keep their own exact
/// width (there's no "narrow for GPU-buffer efficiency" concept once the
/// width is already explicit).
pub(crate) fn kernel_host_element_type(ty: &Type) -> &'static str {
    if let Some(f) = fixed_kernel_fmt(ty) {
        return interned_fixed_name(&f);
    }
    match ty {
        Type::Int => "isize",
        Type::Uint => "usize",
        Type::Uint8 => "u8",
        Type::Int8   => "i8",
        Type::Int16  => "i16",
        Type::Int32  => "i32",
        Type::Int64  => "i64",
        Type::Int128 => "i128",
        Type::Uint16 => "u16",
        Type::Uint32 => "u32",
        Type::Uint64 => "u64",
        Type::Uint128 => "u128",
        Type::Float16 => "half::f16",
        Type::Float32 => "f32",
        Type::Float64 => "f64",
        Type::Bool => "bool",
        Type::Named(n) => match n.as_str() {
            "int"          => "isize",
            "uint"         => "usize",
            "uint8"        => "u8",
            "int8"         => "i8",
            "int16"        => "i16",
            "int32"        => "i32",
            "int64"        => "i64",
            "int128"       => "i128",
            "uint16"       => "u16",
            "uint32"       => "u32",
            "uint64"       => "u64",
            "uint128"      => "u128",
            "float16" | "f16" => "half::f16",
            "float32"      => "f32",
            "float" | "float64" => "f64",
            "bool"         => "bool",
            _              => "i64",
        },
        Type::Qualified(inner, _) => kernel_host_element_type(inner),
        _ => "i64",
    }
}

/// The fixed-point format of a kernel field's (element) type, looking through `mut` and
/// qualifiers. A fixed-point buffer crosses the host/device boundary as the generated
/// `repr(transparent)` newtype (`Fixed16_16`), so it needs no `as` conversion: the
/// `x as Fixed16_16` the shared emitters write is turned into `x` by [`strip_fixed_casts`].
pub(crate) fn fixed_kernel_fmt(ty: &Type) -> Option<crate::fixed::FixedFmt> {
    match ty {
        Type::Fixed(f) => Some(*f),
        Type::Named(n) => crate::fixed::FixedFmt::from_name(n),
        Type::Mut(t) | Type::Qualified(t, _) => fixed_kernel_fmt(t),
        _ => None,
    }
}

/// `&'static str` for a format's newtype name (the host-type helpers return `&'static str`;
/// the set of formats a program uses is tiny, so interning by leaking is bounded).
pub(crate) fn interned_fixed_name(f: &crate::fixed::FixedFmt) -> &'static str {
    use std::sync::{Mutex, OnceLock};
    static NAMES: OnceLock<Mutex<std::collections::HashMap<String, &'static str>>> = OnceLock::new();
    let mut names = NAMES.get_or_init(Default::default).lock().unwrap();
    let key = f.rust_name();
    names.entry(key.clone()).or_insert_with(|| Box::leak(key.into_boxed_str()))
}

/// Removes the numeric `as` conversions the shared kernel-host emitters wrap around a
/// fixed-point element: `x as Fixed16_16` -> `x`, `(v) as Fixed16_16;` -> `(v);`.
/// (Rust cannot `as`-cast a newtype; host and device element types are the same newtype.)
pub(crate) fn strip_fixed_casts(code: &str) -> String {
    let is_ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(code.len());
    let mut rest = code;
    while let Some(at) = rest.find(" as ") {
        let after = &rest[at + 4..];
        let end = after.find(|c: char| !is_ident(c)).unwrap_or(after.len());
        let word = &after[..end];
        let lower = if let Some(w) = word.strip_prefix("UFixed") { Some(format!("ufixed{w}")) }
            else { word.strip_prefix("Fixed").map(|w| format!("fixed{w}")) };
        let is_fixed = lower.and_then(|n| crate::fixed::FixedFmt::from_name(&n))
            .is_some_and(|f| f.rust_name() == word);
        if is_fixed {
            out.push_str(&rest[..at]);
            rest = &after[end..];
        } else {
            out.push_str(&rest[..at + 4]);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// The user-struct name behind a kernel field type (`mut`/qualifier wrappers stripped).
fn simd_struct_base(ty: &Type) -> &Type {
    match ty {
        Type::Mut(inner) | Type::Qualified(inner, _) => simd_struct_base(inner),
        other => other,
    }
}
