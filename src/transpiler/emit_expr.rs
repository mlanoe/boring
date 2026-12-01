use super::*;
use super::Transpiler;
use super::helpers::*;

/// Is `ty` one of Boring's known numeric scalar types (bare `int`/`uint`, every
/// fixed-width int alias, and both float widths) — by `Type` variant or by its
/// `Type::Named` string alias? Shared by `emit_expr_cast`'s numeric-source
/// checks: a bare numeric variable (`n as uint32`) and a numeric-element
/// array/dict index expression (`bytes[16] as uint32`, see
/// `src_is_numeric_index`) both need the exact same "is this already a number"
/// test so an `as` cast on either emits a plain `as T` widen, not the
/// string-parsing codegen (`.trim().parse::<T>()`) meant for `string` sources.
pub(crate) fn is_known_numeric_scalar_type(ty: &Type) -> bool {
    matches!(ty, Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64
        | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
        | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128)
    || matches!(ty, Type::Named(n) if matches!(n.as_str(),
        "int" | "uint" | "uint8" | "float" | "float16" | "float32" | "float64"
        | "int8" | "int16" | "int32" | "int64" | "int128"
        | "uint16" | "uint32" | "uint64" | "uint128"
        | "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
        | "u8" | "u16" | "u32" | "u64" | "u128" | "usize"
        | "f16" | "f32" | "f64"))
}

/// Minimum argument count `emit_builtin_call` needs before it's safe to index
/// into `args` for a given builtin name — most of its match arms (and some of
/// their guards, which run before the arm's own body) unconditionally read
/// `args[0]`/`args[1]`/`args[2]` with no arity check of their own, and neither
/// the parser nor the checker validates builtin call arity. Returns `None` for
/// any builtin (or non-builtin name) that never indexes unconditionally —
/// no check needed, falls through to the generic call path unchanged.
fn builtin_min_arity(name: &str) -> Option<usize> {
    Some(match name {
        "len" | "sum" | "drop" | "json" | "ord" | "chr" | "exit"
        | "assert" | "min" | "max"
        | "int" | "uint" | "uint8"
        | "int8" | "int16" | "int32" | "int64" | "int128"
        | "uint16" | "uint32" | "uint64" | "uint128"
        | "float" | "float64" | "float16" | "float32"
        | "sqrt" | "abs" | "floor" | "ceil" | "round"
        | "sin" | "cos" | "tan" | "asin" | "acos" | "atan"
        | "exp" | "tanh" | "log" | "log2" | "log10"
        | "bitsToFloat" | "floatToBits" | "sign" | "isNaN" | "isInfinite" => 1,
        "assert_eq" | "assert_neq" | "atan2" | "pow" => 2,
        "clamp" => 3,
        _ => return None,
    })
}

impl Transpiler {
    pub(crate) fn emit_expr(&self, expr: &Expr) -> String {
        // The furthest position entered in this body (a node the transpiler made up, at (1, 1), never moves it back).
        if (expr.line, expr.col) > self.cur_pos.get() { self.cur_pos.set((expr.line, expr.col)); }
        match &expr.kind {
            ExprKind::Int(n)   => n.to_string(),
            // Oversized decimal literal (overflows `i64`, fits `u64`). Must
            // carry an explicit `u64` suffix: an unsuffixed Rust integer
            // literal this large would default-infer as `i32` and fail to
            // compile.
            ExprKind::UInt64(n) => format!("{}u64", n),
            ExprKind::Float(f) => {
                let s = format!("{}", f);
                if s.contains('.') || s.contains('e') || s.contains('E') { s }
                else { format!("{}.0", s) }
            }
            ExprKind::Str(s) => format!("\"{}\"", escape_str(s)),
            ExprKind::StringInterp(segs) => self.emit_interp(segs),
            ExprKind::Bool(b)  => b.to_string(),
            ExprKind::Nil      => "None".into(),
            ExprKind::Void     => "()".into(),
            ExprKind::EcsFetch(f) => {
                if self.config.ecs_backend == EcsBackend::Boring {
                    return self.emit_boring_ecs_fetch(f);
                }
                let param_name = self.ecs_fetch_params.borrow().get(&(expr.line, expr.col)).cloned().unwrap_or_else(|| "query".to_string());
                match f.kind {
                    EcsFetchKind::Single => {
                        if f.is_optional {
                            format!("{}.iter().next()", param_name)
                        } else if self.ecs_query_throws {
                            format!("{}.get_single().map_err(|e| Box::<dyn std::error::Error + Send + Sync>::from(format!(\"{{:?}}\", e)))?", param_name)
                        } else {
                            format!("{}.into_inner()", param_name)
                        }
                    }
                    EcsFetchKind::First => {
                        if f.is_optional {
                            format!("{}.iter().next()", param_name)
                        } else if self.ecs_query_throws {
                            format!("{}.iter().next().ok_or_else(|| Box::<dyn std::error::Error + Send + Sync>::from(\"no matching entity found\"))?", param_name)
                        } else {
                            format!("{}.iter().next().expect(\"no matching entity found\")", param_name)
                        }
                    }
                    EcsFetchKind::All => {
                        let any_mut = f.components.iter().any(|c| c.is_mut);
                        if any_mut {
                            format!("(&mut {})", param_name)
                        } else {
                            format!("(&{})", param_name)
                        }
                    }
                    EcsFetchKind::Any => {
                        if f.components.is_empty() {
                            format!("!{}.is_empty()", param_name)
                        } else if f.is_optional {
                            format!("{}.iter().next()", param_name)
                        } else if self.ecs_query_throws {
                            format!("{}.iter().next().ok_or_else(|| Box::<dyn std::error::Error + Send + Sync>::from(\"no matching entity found\"))?", param_name)
                        } else {
                            format!("{}.iter().next().expect(\"no matching entity found\")", param_name)
                        }
                    }
                }
            }
            ExprKind::Query(q) => self.emit_collection_query(q),
            ExprKind::Var(n)   => {
                if self.in_ecs_query && n == "entity" && !self.known_local_vars.contains(n.as_str()) {
                    return "__entity".to_string();
                }
                if self.in_ecs_query && self.ecs_resource_vars.contains(n) && !self.known_local_vars.contains(n.as_str()) {
                    let is_type = self.ecs_resource_info.get(n).map(|i| i.is_type).unwrap_or_else(|| self.struct_fields.contains_key(n));
                    let param_name = self.ecs_resource_info.get(n).map(|i| i.param_name.clone()).unwrap_or_else(|| format!("res_{}", camel_to_snake(n)));
                    return if is_type {
                        param_name
                    } else if self.ecs_asset_handle_vars.contains(n.as_str()) {
                        format!("{}.0.clone()", param_name)
                    } else {
                        format!("{}.0", param_name)
                    };
                }
                // In init body, `self` is the local `__self` variable.
                if self.in_init_body && n == "self" {
                    return "__self".to_string();
                }
                // Implicit self: inside a struct method, a bare field name maps to `self.field`
                // only when it is NOT already declared as a local variable.
                if let Some(struct_name) = &self.self_type {
                    if !self.known_local_vars.contains(n.as_str()) {
                        if let Some(fields) = self.struct_fields.get(struct_name.as_str()) {
                            if let Some((_, fty)) = fields.iter().find(|(f, _)| f == n) {
                                let self_ref = if self.in_init_body { "__self" } else { "self" };
                                let field_s = escape_rust_keyword(n);
                                // Auto-clone non-Copy fields to avoid moving out of &self/&mut self.
                                // Only in read (RHS) context — not when the field is being assigned to.
                                // Do NOT clone collections (dict/array/set/vec) — they are mutated
                                // in-place via method calls on self; cloning would make mutations no-ops.
                                let is_primitive = matches!(fty, Type::Int | Type::Uint | Type::Float16 | Type::Float32 | Type::Float64 | Type::Bool)
                                    || matches!(fty, Type::Named(s) if matches!(s.as_str(), "int" | "uint" | "float" | "float16" | "float32" | "float64" | "f16" | "bool" | "usize" | "isize"));
                                // `.without_mut()` — a `var mut {K=V} field` / `mut [T] field`
                                // struct field declaration wraps its type in `Type::Mut(..)`
                                // (see `wrap_type_mut` in src/parser/mod.rs), so a direct
                                // `matches!(fty, Type::Dict(..) | ...)` would miss any
                                // mut/var-mut collection field and wrongly `.clone()` it here.
                                let is_collection = matches!(fty.without_mut(), Type::Dict(..) | Type::Array(_) | Type::Set(_));
                                let needs_clone = !is_primitive && !is_collection && !self.in_lhs_assign.get();
                                // A collection behind an `'actor` field: read it through the lock.
                                if !self.in_lhs_assign.get() {
                                    if let Some((r, _)) = self.actor_collection_field(expr) {
                                        return format!("{}.clone()", self.lock_field_read(&r));
                                    }
                                }
                                return if needs_clone {
                                    format!("{}.{}.clone()", self_ref, field_s)
                                } else {
                                    format!("{}.{}", self_ref, field_s)
                                };
                            }
                        }
                    }
                }
                // `'atomic` bindings: a bare read is a load — `.load(Ordering::SeqCst)`
                // (multi) / `.get()` (single). See `emit_top.rs`'s `atomic_load`.
                if self.var_atomic_types.contains(n.as_str()) {
                    return self.atomic_load(n);
                }
                // Scalar `'actor`/`'guard` bindings (`var_lock_scalar` — see its doc
                // comment on the `Transpiler` struct): a struct-typed actor/guard
                // binding correctly stays a bare handle here (the field-write/method-call
                // paths already route mutation through the lock — see
                // `emit_expr_assign`'s `Field`-target branches), but a *scalar* binding
                // has no fields, so this bare read IS the only access point and must
                // go through the lock itself.
                if self.var_lock_scalar.contains(n.as_str()) {
                    // Inside an open `with` block, `n` is already shadowed to the
                    // acquired guard itself (`emit_stmt.rs`'s `emit_with` removes it
                    // from `var_mutex_types`/`var_rwlock_types` for the block's
                    // duration) — just deref the guard, don't re-lock.
                    if self.with_open_names.contains(n.as_str()) {
                        return format!("(*{})", n);
                    }
                    if self.is_mutex_local(n.as_str()) || self.var_mutex_task_types.contains(n.as_str()) {
                        return format!("*{}", self.mutex_var_read(n, n));
                    }
                    if self.is_rwlock_local(n.as_str()) || self.var_rwlock_task_types.contains(n.as_str()) {
                        let access = if self.var_rwlock_task_types.contains(n.as_str()) {
                            self.guard_task_read_access(n)
                        } else {
                            self.guard_read_access(n)
                        };
                        return format!("*{}", access);
                    }
                }
                // `var` primitive params are `&mut T` — auto-deref on use.
                if self.var_primitive_params.contains(n.as_str()) {
                    return format!("(*{})", n);
                }
                // `lazy` vars hold a `OnceCell<T>` — reads unwrap via `.get().expect(…)`.
                // For Copy types (int, float, bool) use `.copied()` to avoid a ref.
                if self.lazy_vars.contains(n.as_str()) {
                    let is_copy = self.lazy_var_types.get(n.as_str())
                        .map(|t| t.is_copy())
                        .unwrap_or(false);
                    return if is_copy {
                        format!("{}.get().copied().expect(\"{} used before lazy init\")", n, n)
                    } else {
                        format!("{}.get().expect(\"{} used before lazy init\")", n, n)
                    };
                }
                self.map_builtin_var(n)
            }

            ExprKind::BinOp(op, l, r) => self.emit_expr_binop(expr, op, l, r),
            ExprKind::UnaryOp(op, e) => {
                let s = self.emit_expr(e);
                // Struct unary neg dispatch: `-a` → `a.clone().neg()`
                if matches!(op, UnaryOp::Neg) {
                    if let ExprKind::Var(vname) = &e.kind {
                        if let Some(sty) = self.local_struct(vname) {
                            let key = format!("{}::neg", sty);
                            if self.struct_operator_methods.contains(&key) {
                                return format!("{}.clone().neg()", s);
                            }
                        }
                    }
                }
                match op {
                    UnaryOp::Neg    => format!("(-{})", s),
                    UnaryOp::Not    => format!("(!{})", s),
                    UnaryOp::BitNot => format!("(!{})", s),
                }
            }
            ExprKind::Assign(target, value) => self.emit_expr_assign(target, value),
            ExprKind::QuestionAssign(target, rhs) => {
                // `w ?= expr`
                // For lazy vars: emit `w.get_or_init(|| expr)`
                // For optional vars: emit a nil-coalescing assignment block
                if let ExprKind::Var(var_name) = &target.kind {
                    if self.lazy_vars.contains(var_name.as_str()) {
                        let rhs_s = self.emit_expr_owned(rhs);
                        return format!("{}.get_or_init(|| {})", var_name, rhs_s);
                    }
                    // Non-lazy: nil-coalescing assignment `lhs = lhs else rhs`
                    let else_rhs = self.emit_expr_owned(rhs);
                    let lhs_s = self.emit_expr(target);
                    return format!("{{ if {lhs_s}.is_none() {{ {lhs_s} = Some({else_rhs}); }} }}",
                        lhs_s = lhs_s, else_rhs = else_rhs);
                }
                // Fallback: desugar as nil-coalescing
                let lhs_s = self.emit_expr(target);
                let rhs_s = self.emit_expr_owned(rhs);
                format!("{{ if {lhs_s}.is_none() {{ {lhs_s} = Some({rhs_s}); }} }}", lhs_s = lhs_s, rhs_s = rhs_s)
            }
            ExprKind::Field(obj, field) => self.emit_expr_field(obj, field),
            ExprKind::Index(obj, idx) => self.emit_expr_index(obj, idx),
            ExprKind::Call(callee, args) => {
                if self.in_ecs_query && self.config.ecs_backend == EcsBackend::Boring {
                    if let ExprKind::Var(n) = &callee.kind {
                        if n == "despawn" && args.is_empty() {
                            return "__commands.despawn(&__entity)".to_string();
                        }
                    }
                }
                self.emit_call(callee, args)
            }
            ExprKind::MethodCall(obj, method, args) => {
                if self.in_ecs_query && matches!(&obj.kind, ExprKind::Var(n) if n == "Asset") && method == "add" && args.len() == 1 {
                    let asset_ty = self.resolve_asset_add_type(&args[0].value);
                    let param_name = format!("res_assets_{}", camel_to_snake(&asset_ty));
                    let arg_s = self.emit_expr(&args[0].value);
                    return format!("{}.add({})", param_name, arg_s);
                }
                if self.in_ecs_query && self.config.ecs_backend == EcsBackend::Boring {
                    if let Some(code) = self.try_emit_boring_ecs_method(obj, method, args) {
                        return code;
                    }
                }
                self.emit_method_call(obj, method, args)
            }
            ExprKind::Pipe(lhs, name, args) => self.emit_pipe(lhs, name, args),
            ExprKind::GenericCall(callee, type_args, args) => self.emit_generic_call(callee, type_args, args),


            ExprKind::KernelLaunch { .. } => {
                // A GPU kernel launch only lowers on the GPU targets (`--target cuda|rocm|metal|wgpu`),
                // where the backend rewrites it before this emitter sees it.
                self.push_error(expr.line, expr.col,
                    "an inline GPU kernel launch cannot be transpiled for this target — build with \
                     `--target cuda|rocm|metal|wgpu`, or move the launch into a `kernel` struct's \
                     method and call that");
                "unreachable!(\"unsupported kernel launch\")".to_string()
            }

            ExprKind::TryElse(e, default) => {
                // `try expr else default` — calls a throws/Result function and returns the Ok
                // value or the default on error.

                // `try? expr` desugars to TryElse(expr, Nil). Some builtins (`fromJson<T>(s)`,
                // `fs.read(path)`, …) already do their own Result→Option/panic handling in a
                // plain (non-throws) context — book.md documents `try? fromJson<T>(s)` as
                // exactly equivalent to the plain form. Letting the generic path below run
                // (emit the inner expr plain, then append another `.ok()`) double-handles
                // them: `.ok()` on an already-`Option` (fromJson) doesn't compile, and
                // `fs.read`'s plain form panics via `.unwrap()` instead of yielding `None`,
                // defeating the whole point of `try?`. See docs/try-wrap-double-handling-bug.md.
                // Recognize these up front and emit their dedicated `try?`-aware form directly,
                // instead of falling into the generic "emit plain, append .ok()" path.
                if matches!(default.kind, ExprKind::Nil) {
                    if let Some(code) = self.emit_try_optional_self_handling_builtin(e) {
                        return code;
                    }
                }

                // The inner expression must NOT get `?` propagation — TryElse handles the error
                // locally. Use a sub-transpiler with throws flags cleared.
                let mut sub = self.make_sub();
                sub.in_throws = false;
                sub.in_try_body = false;
                let mut inner = sub.emit_expr(e);
                // `try k.value else d` / `try? k.value` on a `throws` JoinHandle: the plain
                // (non-throws) `.value` form panics via `.expect("unhandled task error")` —
                // strip it so the handle's inner `Result` reaches the `.ok()` /
                // `.unwrap_or_else` below, which is the whole point of the `try`.
                if matches!(&e.kind, ExprKind::Field(_, f) if f == "value") {
                    if let Some(stripped) = inner.strip_suffix(".expect(\"unhandled task error\")") {
                        inner = stripped.to_string();
                    }
                }
                // The sub-transpiler's diagnostics (e.g. an argument-mutability error inside
                // `try? sock.read(buf)`) belong to this compilation — don't drop them.
                self.errors.borrow_mut().extend(sub.errors.take());
                self.warnings.borrow_mut().extend(sub.warnings.take());
                // `try? expr` desugars to TryElse(expr, Nil) — emit the idiomatic `.ok()`
                // (Result<T,E> → Option<T>) rather than .unwrap_or_else(|_| None).
                if matches!(default.kind, ExprKind::Nil) {
                    return format!("{}.ok()", inner);
                }
                let default_s = self.emit_expr_owned(default);
                format!("{}.unwrap_or_else(|_| {})", inner, default_s)
            }

            ExprKind::TryElseBlock(try_stmts, else_stmts) => {
                // `try … else …` — try/else expression in all four body combinations.
                //
                // Sync context (not inside an async fn):
                //   { match (|| -> Result<_, Box<dyn Error + Send + Sync>> { … })() {
                //       Ok(__boring_v)  => __boring_v,
                //       Err(__boring_e) => { let error = …; <else body> } } }
                //
                // Async context (inside a task/async fn):
                //   { let __boring_r: Result<_, Box<dyn Error + Send + Sync>> =
                //       async { … }.await;
                //     match __boring_r {
                //       Ok(__boring_v)  => __boring_v,
                //       Err(__boring_e) => { let error = …; <else body> } } }
                //
                // The async form avoids the E0728 "await inside non-async closure" error
                // that arises when the try body contains task function calls (.await).
                let mut try_sub = self.make_sub();
                try_sub.in_throws = true;
                try_sub.fn_returns_void = false;
                // `fn_declared_void` also needs clearing here, not just `fn_returns_void`:
                // `make_sub` inherits it from the *enclosing* function, and when that
                // function happens to be void (e.g. `def run():`), `emit_stmt`'s
                // `is_last && in_throws && fn_declared_void` branch fires — treating the
                // try body's tail expression as a side-effect statement (semicolon-terminated,
                // then an unconditional `Ok(())` appended) instead of the value this
                // try/else expression actually produces. The try body is its own
                // Result-producing scope regardless of what the outer function returns.
                try_sub.fn_declared_void = false;
                try_sub.emit_body(try_stmts);

                let mut else_sub = self.make_sub();
                else_sub.in_throws = false;
                else_sub.fn_returns_void = false;
                else_sub.known_local_vars.insert("error".to_string());
                else_sub.emit_body(else_stmts);

                // `error` is bound as the original `Box<dyn Error>`, not as a string.
                // • `{error}` in string interpolation works — Box<dyn Error> implements Display.
                // • `match error:` with string patterns works (compare via Display string).
                // • For typed enum dispatch use `try … catch MyEnum:` which emits the
                //   appropriate downcast_ref automatically.
                if self.in_async {
                    format!(
                        "{{\nlet __boring_r: Result<_, Box<dyn std::error::Error + Send + Sync>> = async {{\n{}}}.await;\nmatch __boring_r {{\nOk(__boring_v) => __boring_v,\nErr(__boring_e) => {{\nlet error = __boring_e;\n{}}},\n}}\n}}",
                        try_sub.out,
                        else_sub.out,
                    )
                } else {
                    format!(
                        "{{\nmatch (|| -> Result<_, Box<dyn std::error::Error + Send + Sync>> {{\n{}}})() {{\nOk(__boring_v) => __boring_v,\nErr(__boring_e) => {{\nlet error = __boring_e;\n{}}},\n}}\n}}",
                        try_sub.out,
                        else_sub.out,
                    )
                }
            }

            ExprKind::Else(e, default) => {
                // `a.checkedMul(b) else -1.0`: the literal default takes the fixed-point format.
                if let Some(code) = self.try_emit_fixed_else(e, default) {
                    return code;
                }
                // `x as T else default` — cast with fallback: always use unwrap_or (never ?)
                if let ExprKind::Cast(inner, ty) = &e.kind {
                    // A numeric (or numeric-optional) source is converted, not parsed:
                    // `d.get(k) as float64 else 0.0` → `.map(|v| v as f64).unwrap_or(0.0)`.
                    if is_known_numeric_scalar_type(ty.without_mut()) {
                        match self.resolve_expr_type(inner).as_ref().map(Type::without_mut) {
                            Some(Type::Optional(t)) if is_known_numeric_scalar_type(t.without_mut()) =>
                                return format!("{}.unwrap_or({})", self.emit_expr(e), self.emit_expr_owned(default)),
                            _ => {}
                        }
                    }
                    let src = self.emit_expr(inner);
                    let dv = self.emit_expr_owned(default);
                    let dst_ty = self.emit_type(ty);
                    return match ty {
                        Type::Float64 => format!("{}.trim().parse::<f64>().unwrap_or({})", src, dv),
                        Type::Float32 => format!("{}.trim().parse::<f32>().unwrap_or({})", src, dv),
                        Type::Float16 => format!("{}.trim().parse::<f32>().map(half::f16::from_f32).unwrap_or({})", src, dv),
                        // Deref before comparing: `Arc<str>`/`Rc<str>` (boring `string`) has no
                        // `PartialEq<&str>` impl, only `PartialEq<Self>` — `&*(src) == "true"`
                        // derefs to a real `&str` first, which does compare against a `&'static
                        // str` literal directly (E0308 otherwise: "expected Arc<str>, found &str").
                        Type::Bool => format!("(&*({}) == \"true\")", src),
                        Type::Named(n) if n == "float" || n == "float64" || n == "f64" =>
                            format!("{}.trim().parse::<f64>().unwrap_or({})", src, dv),
                        Type::Named(n) if n == "float32" || n == "f32" =>
                            format!("{}.trim().parse::<f32>().unwrap_or({})", src, dv),
                        Type::Named(n) if n == "float16" || n == "f16" =>
                            format!("{}.trim().parse::<f32>().map(half::f16::from_f32).unwrap_or({})", src, dv),
                        Type::Named(n) if n == "bool" => format!("(&*({}) == \"true\")", src),
                        // `f32`/`f64` used to be excluded here (routed to the generic
                        // `.unwrap_or()` fallback below, with no real parse-and-validate
                        // behavior at all) — now real types with their own arms above,
                        // so this guard is dead for them and only applies to genuinely
                        // "not a specific numeric type" targets.
                        _ if crate::transpiler::helpers::is_specific_numeric_type(&dst_ty) =>
                            format!("{}.trim().parse::<{}>().unwrap_or({})", src, dst_ty, dv),
                        _ => format!("{}.unwrap_or({})", self.emit_expr(e), dv),
                    };
                }
                // `throws_call() else default` — the call yields a `Result`, so the default
                // applies on `Err` (same codegen as `try throws_call() else default`): the
                // closure takes the error, and builtins (`fs.readBytes`) are emitted bare
                // (no plain-context `.unwrap()`).
                let is_fs_fallible = matches!(&e.kind, ExprKind::MethodCall(obj, m, _)
                    if matches!(&obj.kind, ExprKind::Var(v) if v == "fs")
                        && !matches!(m.as_str(), "exists" | "isDir" | "isFile"));
                if self.spawned_expr_throws(e) || is_fs_fallible {
                    let inner = if let (true, ExprKind::MethodCall(_, m, args)) = (is_fs_fallible, &e.kind) {
                        self.emit_fs_call_bare(m, args)
                    } else {
                        let mut sub = self.make_sub();
                        sub.in_throws = false;
                        sub.in_try_body = false;
                        let inner = sub.emit_expr(e);
                        self.errors.borrow_mut().extend(sub.errors.take());
                        self.warnings.borrow_mut().extend(sub.warnings.take());
                        inner
                    };
                    let default_s = self.emit_expr_owned(default);
                    // `throws` fn returning `T?`: the default covers both the error and a
                    // nil result (as in the interpreter), so the value is a plain `T`.
                    if !is_fs_fallible
                        && !matches!(default.kind, ExprKind::Nil)
                        && matches!(self.resolve_expr_type(e), Some(Type::Optional(_)))
                    {
                        return format!("{}.ok().flatten().unwrap_or_else(|| {})", inner, default_s);
                    }
                    return format!("{}.unwrap_or_else(|_| {})", inner, default_s);
                }
                // `dict[key] else default` — rebuild .get() directly to avoid double-unwrap
                // (ExprKind::Index for dict vars emits .unwrap() for bare access).
                // Uses expr_is_dict (not a plain-Var-only check) so `self.field[key] else d`
                // is recognized too, not just a bare dict variable.
                if let ExprKind::Index(coll_obj, key) = &e.kind {
                    if !matches!(key.kind, ExprKind::SliceRange { .. }) {
                        if let Some((r, coll_ty)) = self.actor_collection_field(coll_obj) {
                            // Behind an `'actor` field: key/default are evaluated around the guard.
                            let is_dict = matches!(coll_ty, Type::Dict(..));
                            let flat = if matches!(self.resolve_expr_type(e), Some(Type::Optional(_))) { ".flatten()" } else { "" };
                            let dv = self.emit_else_default(e, default);
                            let guard = self.lock_field_read(&r);
                            return if is_dict {
                                let key_ref = self.emit_dict_key_borrow(key);
                                format!("{{ let __k = {}; let __r = {{ let __g = {}; __g.get(__k).cloned() }}; __r{}.unwrap_or_else(|| {}) }}", key_ref, guard, flat, dv)
                            } else {
                                let idx_s = self.emit_expr(key);
                                format!("{{ let __i = ({}) as usize; let __r = {{ let __g = {}; __g.get(__i).cloned() }}; __r{}.unwrap_or_else(|| {}) }}", idx_s, guard, flat, dv)
                            };
                        }
                    }
                }
                if let ExprKind::Index(dict_obj, key) = &e.kind {
                    if self.expr_is_dict(dict_obj) {
                        let dict_s = self.emit_expr(dict_obj);
                        let key_ref = self.emit_dict_key_borrow(key);
                        let dv = self.emit_else_default(e, default);
                        // `{K: V?}`: a stored `nil` coalesces to the default too (as in the interpreter).
                        let flat = if matches!(self.resolve_expr_type(e), Some(Type::Optional(_))) { ".flatten()" } else { "" };
                        return format!("{}.get({}).cloned(){}.unwrap_or_else(|| {})",
                            dict_s, key_ref, flat, dv);
                    }
                }
                // `vec[i] else default` — Vec::get returns Option<&T>, use .cloned().unwrap_or_else.
                // Direct indexing would yield T (not Option<T>), so .unwrap_or_else would fail.
                if let ExprKind::Index(arr_obj, idx_expr) = &e.kind {
                    if !self.expr_is_dict(arr_obj) {
                        let arr_s = self.emit_expr(arr_obj);
                        let idx_s = self.emit_expr(idx_expr);
                        let dv = self.emit_else_default(e, default);
                        // `[T?]`: an element that is `nil` coalesces to the default too.
                        let flat = if matches!(self.resolve_expr_type(e), Some(Type::Optional(_))) { ".flatten()" } else { "" };
                        return format!("{}.get(({}) as usize).cloned(){}.unwrap_or_else(|| {})",
                            arr_s, idx_s, flat, dv);
                    }
                }
                // `expr else default` — nil coalescing / Option unwrap
                let e_s = self.emit_expr(e);
                let dv = self.emit_else_default(e, default);
                // When a numeric optional (Option<i64/f64>) is coalesced with a string default,
                // unwrap_or_else won't compile — use map_or_else to convert the value to string.
                let is_numeric_opt_var = matches!(&e.kind, ExprKind::Var(v)
                    if self.optional_numeric_vars.contains(v.as_str()));
                // When an always-None optional is coalesced with a string default, emit default directly.
                let is_always_none = matches!(&e.kind, ExprKind::Var(v)
                    if self.always_none_vars.contains(v.as_str()));
                let rc_ty = if self.use_rc_str() { "Rc" } else { "Arc" };
                let dv_is_str = dv.starts_with("Arc::new(") || dv.starts_with("Arc::<str>::from(")
                    || dv.starts_with("Rc::new(") || dv.starts_with("Rc::<str>::from(");
                if is_always_none && dv_is_str {
                    // This optional is always None — the result is always the default value.
                    dv
                } else if is_numeric_opt_var && dv_is_str {
                    format!("{}.as_ref().map_or_else(|| {}, |v| {rc_ty}::<str>::from(format!(\"{{}}\", v)))", e_s, dv)
                } else if matches!(&e.kind, ExprKind::Field(..)) && !e_s.ends_with(".clone()") && !e_s.starts_with('{')
                    // A field holding a `Box<dyn Trait>` is not `Clone`: it is read in place.
                    && !self.resolve_expr_type(e).is_some_and(|t| self.type_holds_dyn(&t, false, &mut vec![]))
                {
                    // `obj.field else d` reads the field by value (value semantics): `unwrap_or_else`
                    // would move the `Option` out of `obj`, leaving it unusable afterwards.
                    format!("{}.clone().unwrap_or_else(|| {})", e_s, dv)
                } else {
                    format!("{}.unwrap_or_else(|| {})", e_s, dv)
                }
            }

            ExprKind::Array(_) if self.hoisted_ext_arrays.borrow().contains_key(&(expr.line, expr.col)) => {
                self.hoisted_ext_arrays.borrow()[&(expr.line, expr.col)].clone()
            }
            ExprKind::Array(elems) if self.actor_elem_lits.borrow().contains(&(expr.line, expr.col)) => {
                let es: Vec<String> = elems.iter().map(|e| {
                    if let Some(h) = self.lock_handle_clone_any(e) { return h; }
                    let v = self.emit_expr_owned(e);
                    if self.is_fresh_struct_ctor(e) { self.emit_actor_new(&v) } else { v }
                }).collect();
                format!("vec![{}]", es.join(", "))
            }
            ExprKind::Dict(pairs) if !pairs.is_empty() && self.actor_elem_lits.borrow().contains(&(expr.line, expr.col)) => {
                let ps: Vec<String> = pairs.iter().map(|(k, e)| {
                    if let Some(h) = self.lock_handle_clone_any(e) { return format!("({}, {})", self.emit_expr_owned(k), h); }
                    let v = self.emit_expr_owned(e);
                    let v = if self.is_fresh_struct_ctor(e) { self.emit_actor_new(&v) } else { v };
                    format!("({}, {})", self.emit_expr_owned(k), v)
                }).collect();
                format!("HashMap::from([{}])", ps.join(", "))
            }
            ExprKind::Array(elems) => {
                // [TypeName] where TypeName is a known struct/enum → typed empty Vec::<T>::new()
                // This handles Boring's `[T]{}` typed-empty-array idiom (parser splits it into
                // `[T]` + `{}`, and the `{}` becomes a harmless HashSet::new() statement).
                if elems.len() == 1 {
                    if let ExprKind::Var(name) = &elems[0].kind {
                        if self.struct_fields.contains_key(name.as_str())
                            || self.enum_variant_fields.keys().any(|k| {
                                k.starts_with(name.as_str()) && k[name.len()..].starts_with("::")
                            })
                        {
                            return format!("Vec::<{}>::new()", name);
                        }
                    }
                }
                // If any element is a string literal, use emit_expr_owned for all
                // so the vec is typed Vec<Rc<str>> consistently.
                let has_str_lit = elems.iter().any(|e| matches!(&e.kind, ExprKind::Str(_) | ExprKind::StringInterp(_)));
                // An untyped numeric literal in an inferred float16 array must be
                // materialized as `half::f16`; Rust literals cannot infer a crate type.
                let has_f16 = elems.iter().any(|e| self.infer_float_width(e) == Some("f16"));
                let es: Vec<String> = elems.iter().map(|e| {
                    if has_f16 && matches!(&e.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_)) {
                        return format!("half::f16::from_f32(({}) as f32)", self.emit_expr(e));
                    }
                    // A field read (`[self.font]`) is by value: moving a non-Copy field (an
                    // array, dict, struct...) out of `&self` is E0507, so it takes the same
                    // clone `emit_expr_owned` gives every other by-value field read.
                    if let Some(v) = self.declared_elem_value(expr, e) { return v; }
                    if let Some(h) = self.lock_handle_clone_any(e) {
                        self.reject_lock_handle_copy(e, "an array literal", "`[Counter'actor] xs = [...]`");
                        return h;
                    }
                    let owned_field = matches!(&e.kind, ExprKind::Field(..))
                        && !matches!(self.resolve_expr_type(e), Some(t) if param_ty_is_copy_scalar(&t));
                    if has_str_lit || owned_field { self.emit_expr_owned(e) } else { self.emit_expr(e) }
                }).collect();
                format!("vec![{}]", es.join(", "))
            }
            ExprKind::ArrayFill { value, count } => {
                let v = self.emit_expr_owned(value);
                let n = self.emit_expr(count);
                format!("vec![{}; {} as usize]", v, n)
            }
            ExprKind::ArrayAlloc { count } => {
                let n = self.emit_expr(count);
                format!("vec![Default::default(); {} as usize]", n)
            }
            ExprKind::ArrayComp { expr, var, count } => {
                let n = self.emit_expr(count);
                let body = self.emit_expr(expr);
                // The comprehension's implicit loop var is a bare `int`, which
                // transpiles to `isize` (not `i64`) since this release — a stale
                // `as i64` here left it the one place that never followed, producing
                // a `Vec<isize>` (as declared on the `let`) vs `Vec<i64>` (as
                // collected here) mismatch anywhere the comprehension result binds
                // to an explicitly `int`-typed variable (vector_add_gpu.br's wgpu
                // regression).
                format!("(0..({} as usize)).map(|__boring_i| {{ let {} = __boring_i as isize; {} }}).collect::<Vec<_>>()", n, var, body)
            }
            ExprKind::ArrayCompIter { expr, var, iter } => {
                let it = self.emit_expr(iter);
                let body = self.emit_expr(expr);
                format!("{}.iter().map(|{}| {{ {} }}).collect::<Vec<_>>()", it, var, body)
            }
            ExprKind::Tuple(elems) => {
                // Use emit_expr_owned so string literals become Rc/Arc<str> in tuple slots.
                // Auto-clone non-Copy vars/fields so they remain usable after the tuple is built.
                let es: Vec<String> = elems.iter().map(|e| {
                    self.reject_lock_handle_copy(e, "a tuple literal", "`(Counter'actor, int) t = (...)`");
                    let s = self.emit_expr_owned(e);
                    if s.ends_with(".clone()") || s.starts_with('&') || s.starts_with("Arc::") || s.starts_with("Rc::") {
                        return s;
                    }
                    let needs_clone = match &e.kind {
                        ExprKind::Field(..) => true,
                        ExprKind::Var(vname) =>
                            self.is_struct_local(vname)
                            || self.collection_vars.contains(vname.as_str())
                            || self.vec_vars.contains(vname.as_str())
                            || self.string_arc_vars.contains(vname.as_str())
                            || matches!(
                                self.fn_current_params.get(vname.as_str()).or_else(|| self.local_type(vname.as_str())),
                                Some(Type::Named(_) | Type::Array(_) | Type::Dict(..) | Type::Set(_))
                            ),
                        _ => false,
                    };
                    if needs_clone { format!("{}.clone()", s) } else { s }
                }).collect();
                format!("({})", es.join(", "))
            }
            ExprKind::Dict(pairs) => {
                if pairs.is_empty() {
                    "HashMap::new()".into()
                } else {
                    // Use emit_expr_owned for both keys and values so string literals
                    // become Arc<str> (string dicts are HashMap<Arc<str>, Arc<str>>).
                    // Untyped numeric literal values in a dict with a float16 value must be
                    // materialized as `half::f16` (Rust literals can't infer a crate type).
                    let has_f16 = pairs.iter().any(|(_, v)| self.infer_float_width(v) == Some("f16"));
                    let ps: Vec<String> = pairs.iter()
                        .map(|(k, v)| {
                            if let Some(h) = self.declared_elem_value(expr, v) { return format!("({}, {})", self.emit_expr_owned(k), h); }
                            self.reject_lock_handle_copy(v, "a dict literal", "`{string=Counter'actor} d = {...}`");
                            let vs = if has_f16 && matches!(&v.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_)) {
                                format!("half::f16::from_f32(({}) as f32)", self.emit_expr(v))
                            } else { self.emit_expr_owned(v) };
                            format!("({}, {})", self.emit_expr_owned(k), vs)
                        })
                        .collect();
                    format!("HashMap::from([{}])", ps.join(", "))
                }
            }
            ExprKind::Set(elems) => {
                if elems.is_empty() {
                    // Provide a default element type so Rust can infer the HashSet type.
                    "HashSet::<isize>::new()".into()
                } else {
                    for e in elems.iter().filter(|e| self.lock_handle_clone_any(e).is_some()) {
                        self.push_error(e.line, e.col, format!(
                            "`{}` is a shared lock handle ('actor/'guard) and cannot be a set element: a lock is \
                             not Hash/Eq. Use an array (`[Counter'actor]`) or key a dict by an id instead",
                            Self::expr_path_text(e)
                        ));
                    }
                    // String literals become Rc/Arc<str> (a string set is HashSet<Arc<str>>), as in
                    // array and dict literals.
                    let has_str_lit = elems.iter().any(|e| matches!(&e.kind, ExprKind::Str(_) | ExprKind::StringInterp(_)));
                    let es: Vec<String> = elems.iter().map(|e| self.declared_elem_value(expr, e).unwrap_or_else(|| {
                        if has_str_lit { self.emit_expr_owned(e) } else { self.emit_expr(e) }
                    })).collect();
                    format!("HashSet::from([{}])", es.join(", "))
                }
            }

            ExprKind::DotIdent(name) => {
                if name == "resource" && !self.in_ecs_query {
                    self.push_error(
                        expr.line,
                        expr.col,
                        "`.resource` is only allowed inside ECS systems; use `ecs.resource` in regular functions".to_string(),
                    );
                    return "/* invalid .resource outside ECS system */".to_string();
                }
                if self.in_ecs_query {
                    if name == "entity" {
                        return "__entity".to_string();
                    }
                    if name == "commands" {
                        return "commands".to_string();
                    }
                    if self.ecs_resource_vars.contains(name) {
                        let is_type = self.ecs_resource_info.get(name).map(|i| i.is_type).unwrap_or_else(|| self.struct_fields.contains_key(name));
                        let param_name = self.ecs_resource_info.get(name).map(|i| i.param_name.clone()).unwrap_or_else(|| format!("res_{}", camel_to_snake(name)));
                        return if is_type {
                            param_name
                        } else {
                            format!("{}.0", param_name)
                        };
                    }
                }
                // Enum variant shorthand: `.North` → `Direction::North`
                if let Some(enum_name) = self.enum_variants.get(name) {
                    format!("{}::{}", enum_name, name)
                } else {
                    name.clone() // unknown variant — emit bare name, will be caught by rustc
                }
            }
            ExprKind::Range { start, end, inclusive } => {
                let s = self.emit_expr(start);
                let e = self.emit_expr(end);
                if *inclusive { format!("({}..={})", s, e) } else { format!("({}..{})", s, e) }
            }
            ExprKind::Cast(e, ty) => self.emit_expr_cast(e, ty),

            ExprKind::OptionalField(obj, field) => {
                if let Some(code) = self.try_emit_chained_dict_read(expr) {
                    return code;
                }
                // Use .clone() so the result is Option<T> (owned), not Option<&T>.
                // This makes nil-coalescing (`?.field else default`) work with matching types.
                let obj_s = self.emit_expr(obj);
                let shadow_name = if let ExprKind::Var(v) = &obj.kind {
                    self.managed_param_shadows.get(v.as_str()).cloned()
                } else { None };
                let is_managed_mutex = shadow_name.is_none() && if let ExprKind::Var(v) = &obj.kind {
                    self.managed_mutex_vars.contains(v.as_str())
                } else { false };
                let is_managed_refcell = if let ExprKind::Var(v) = &obj.kind {
                    self.managed_refcell_vars.contains(v.as_str())
                } else { false };
                if let Some(shadow) = shadow_name {
                    format!("{}.as_ref().map(|__v| __v.{}.clone())", shadow, field)
                } else if is_managed_mutex {
                    // Arc<std::sync::Mutex<T>> — use .lock().unwrap()
                    format!("{}.as_ref().map(|__v| __v.lock().unwrap().{}.clone())", obj_s, field)
                } else if is_managed_refcell {
                    // RefCell<T> — use .borrow()
                    format!("{}.as_ref().map(|__v| __v.borrow().{}.clone())", obj_s, field)
                } else {
                    format!("{}.as_ref().map(|__v| __v.{}.clone())", obj_s, field)
                }
            }
            ExprKind::OptionalMethodCall(obj, method, args) => {
                if let Some(code) = self.try_emit_chained_dict_read(expr) {
                    return code;
                }
                self.emit_optional_method_call(obj, method, args, "")
            }

            ExprKind::Closure(params, _ret_ty, body, throws, task) =>
                self.emit_expr_closure(params, body, *throws, *task),

            ExprKind::If(s) => {
                // When the if-expression is used in an Optional context (expected_optional = true),
                // OR when the if-expression itself has a nil or optional branch (making it implicitly Optional),
                // non-optional branches must be wrapped in Some(...) and nil branches emit None.
                fn branch_has_nil(body: &[crate::ast::Stmt]) -> bool {
                    matches!(body.last(), Some(crate::ast::Stmt::Expr(e)) if matches!(&e.kind, ExprKind::Nil))
                }
                let has_nil_branch = s.branches.iter().any(|(_, b)| branch_has_nil(b))
                    || s.else_body.as_ref().map(|b| branch_has_nil(b)).unwrap_or(false);
                let has_opt_branch = s.branches.iter().any(|(_, b)| self.body_produces_optional(b))
                    || s.else_body.as_ref().map(|b| self.body_produces_optional(b)).unwrap_or(false);
                let is_optional = self.expected_optional || has_nil_branch || has_opt_branch;
                let optional_inner = if is_optional {
                    Some(crate::ast::Type::Named("_".to_string()))
                } else {
                    None
                };
                let mut sub = self.make_sub();
                sub.fn_returns_void = false;
                sub.suppress_ok_wrap = true;
                sub.fn_return_ty = None; // prevent spurious Some() wrapping in branch bodies
                sub.expected_optional = false;
                // This if-expression is being emitted as an ordinary value (a let
                // initializer, a nested sub-expression, ...), not the enclosing
                // function's own tail position — reset GPU-residency tail-wrapping
                // state so branch tails aren't wrongly treated as the function's
                // `'kernel'unified`/`'kernel'global` return (see wgpu-host-residency-let-bug).
                sub.current_fn_returns_resident = None;
                sub.current_fn_returns_resident_tuple = None;
                let emit_branch = |sub: &mut Self, body: &[crate::ast::Stmt]| {
                    if optional_inner.is_some() {
                        sub.emit_body_optional_last(body);
                    } else {
                        sub.emit_body(body);
                    }
                };
                for (i, (cond, body)) in s.branches.iter().enumerate() {
                    let kw = if i == 0 { "if" } else { "} else if" };
                    let cond_s = sub.emit_expr(cond);
                    sub.line(&format!("{} {} {{", kw, cond_s));
                    sub.indent += 1;
                    emit_branch(&mut sub, body);
                    sub.indent -= 1;
                }
                if let Some(else_body) = &s.else_body {
                    sub.line("} else {");
                    sub.indent += 1;
                    emit_branch(&mut sub, else_body);
                    sub.indent -= 1;
                }
                sub.line("}");
                format!("{{\n{}}}", sub.out)
            }
            ExprKind::Match(s) => {
                let mut sub = self.make_sub();
                // Match used as an expression — arms must return values, never add `;`.
                sub.fn_returns_void = false;
                sub.suppress_ok_wrap = true; // prevent Ok() wrapping; keep ?-propagation
                sub.fn_return_ty = None; // prevent spurious Some() wrapping in arm bodies
                sub.expected_optional = self.expected_optional;
                // Same reasoning as the `If` arm above: this match is an ordinary
                // value, not the enclosing function's tail position.
                sub.current_fn_returns_resident = None;
                sub.current_fn_returns_resident_tuple = None;
                sub.emit_match(s, true);
                sub.out.trim_end().to_string()
            }
            ExprKind::Block(stmts) => {
                // A block that declares a deferred-init local (`var tmp` with no value, as
                // `desugar_labeled_comp` emits) needs a real sub-emitter: the inline path
                // can't register the binding in `known_local_vars` nor render the
                // loops that follow it.
                if stmts.iter().any(|s| matches!(s, Stmt::Let(l) if l.value.is_none())) {
                    let mut sub = self.make_sub();
                    sub.fn_returns_void = false;
                    sub.suppress_ok_wrap = true;
                    sub.in_throws = false;
                    sub.current_fn_returns_resident = None;
                    sub.current_fn_returns_resident_tuple = None;
                    sub.emit_body(stmts);
                    return format!("{{\n{}}}", sub.out);
                }
                let inner: Vec<String> = stmts.iter().map(|s| self.emit_stmt_inline(s)).collect();
                format!("{{ {} }}", inner.join(" "))
            }
            ExprKind::Do(stmts) => {
                // `do:` block — emit as a proper block using a sub-emitter so that
                // complex statements (for loops, if, etc.) are rendered correctly.
                // Do not inherit `in_throws` from the parent: the block's last expression
                // is not a Result — it's the block's value, not a function return.
                //
                // `fn_returns_void`/`suppress_ok_wrap` must also NOT be inherited —
                // `emit_body`'s tail-statement handling (`emit_stmt(stmt, is_last)`)
                // consults `fn_returns_void` to decide whether the last plain-expression
                // statement keeps its value (no trailing `;`) or is treated as a void
                // side effect (semicolon added, block evaluates to `()`). `Do` documents
                // itself as "last expression is the value" exactly like `Match`/`If` used
                // as expressions, which already reset these two flags on their own
                // sub-emitter for the same reason (see the `ExprKind::Match` arm above) —
                // without this, `let x = do: ...complex stmt...; tail_expr` silently
                // evaluated to `()` instead of `tail_expr` whenever the *enclosing*
                // function happened to be void (e.g. `fn main()`), since the sub-emitter
                // otherwise inherited that void-ness from `self.make_sub()`.
                let mut sub = self.make_sub();
                sub.fn_returns_void = false;
                sub.suppress_ok_wrap = true;
                sub.in_throws = false;
                // Same reasoning as the `If`/`Match` arms above: this `do:` block is
                // an ordinary value, not the enclosing function's tail position.
                sub.current_fn_returns_resident = None;
                sub.current_fn_returns_resident_tuple = None;
                sub.emit_body(stmts);
                format!("{{\n{}}}", sub.out)
            }
            ExprKind::Loop(s) => {
                // Use a sub-emitter so each statement in the body gets proper semicolons/formatting.
                let mut sub = self.make_sub();
                sub.emit_loop(s);
                sub.out.trim_end().to_string()
            }
            ExprKind::TaskWithTimeout(dur_expr, body_expr) => self.emit_expr_task_with_timeout(dur_expr, body_expr),

            ExprKind::Task(e) => self.emit_expr_task(expr, e),
            ExprKind::JoinAll(handles) => {
                // Standalone `join [f1, f2]` — emit tokio::join! directly
                let exprs: Vec<String> = handles.iter().map(|e| self.emit_expr(e)).collect();
                format!("tokio::join!({})", exprs.join(", "))
            }
            ExprKind::MacroCall { name, args } => self.emit_macro(name, args),
            ExprKind::SliceRange { .. } => {
                panic!("SliceRange cannot appear outside an index expression")
            }
            // Lowered away by the labeled-array desugar pass before codegen ever runs
            // (see docs/array-multidim-proposal.md) — reaching one here means that
            // pass was skipped, an internal compiler bug.
            ExprKind::LabeledIndex(obj, args) => {
                if let Some(sn) = self.resolve_expr_struct_type(obj) {
                    if self.struct_method_names.get(&sn).is_some_and(|ms| ms.contains("get")) {
                        return self.emit_method_call(obj, "get", args);
                    }
                }
                panic!("labeled multi-dim array expression reached codegen without being desugared first")
            }
            ExprKind::LabeledArrayComp { .. } | ExprKind::RelabelCast(..) => {
                panic!("labeled multi-dim array expression reached codegen without being desugared first")
            }
            // Lowered away by `desugar_array_block` before codegen ever runs (see
            // docs/book.md, "Trailing array-block sugar", and
            // `ExprKind::TrailingArrayBlock`'s own doc comment) — reaching one here
            // means that pass was skipped, an internal compiler bug.
            ExprKind::TrailingArrayBlock { .. } => {
                panic!("trailing array-block sugar reached codegen without being desugared first")
            }
        }
    }

    /// `task(duration): body` — `tokio::time::timeout(dur, async move { body })`, spawned
    /// if inside an async context or emitted inline otherwise. The `Elapsed` error propagates
    /// via `?`, catchable by `try task(dur): body else: …` or a bare `catch:`.
    fn emit_expr_task_with_timeout(&self, dur_expr: &Expr, body_expr: &Expr) -> String {
        // Resolve leading-dot: `.fromSecs(5)` → `Duration::from_secs(5)`.
        let is_instant_dur = expr_is_instant(dur_expr, &self.instant_vars);
        let dur_type_prefix = if is_instant_dur { "Instant" } else { "Duration" };
        let dur_s = self.resolve_dot_with_type(dur_expr, dur_type_prefix)
            .unwrap_or_else(|| self.emit_expr(dur_expr));
        let captured = collect_var_names(body_expr);
        let arc_captures: Vec<&str> = captured.iter()
            .filter(|v| self.arc_vars.contains(*v))
            .map(String::as_str)
            .collect();

        let inner_s = if let ExprKind::Block(stmts) = &body_expr.kind {
            let mut sub = self.make_sub();
            sub.in_async = true;
            sub.in_throws = false;
            // This inner block is the future's own tail value (what `timeout(...)`/`.value`
            // ultimately resolves to), not a void function body — it must NOT inherit the
            // *outer* function's void-ness (e.g. `def run():`), or the last statement gets
            // a spurious `;` and the block infers as `()` instead of the tail expression's
            // real type. Same fix as the `if`/`match`-as-expression and closure-block cases
            // above/below.
            sub.fn_returns_void = false;
            sub.emit_body(stmts);
            format!("{{\n{}}}", sub.out)
        } else {
            let mut sub = self.make_sub();
            sub.in_async = true;
            sub.in_throws = false;
            format!("{{ {} }}", sub.emit_expr(body_expr))
        };

        let clone_prefix = if arc_captures.is_empty() {
            String::new()
        } else {
            arc_captures.iter()
                .map(|v| {
                    if self.rc_vars.contains(*v) {
                        format!("let {} = Rc::clone(&{});", v, v)
                    } else {
                        format!("let {} = Arc::clone(&{});", v, v)
                    }
                })
                .collect::<Vec<_>>()
                .join(" ") + " "
        };

        // tokio::time::timeout(dur, fut) IS a `Future<Output = Result<T, Elapsed>>`
        // already — `.await` on it directly yields `Result<T, Elapsed>`, which is
        // exactly the shape `emit_task_await`'s "throws JoinHandle" path expects to
        // find inside the `JoinHandle` (double-unwrapped there: `.expect("task
        // panicked")` for the outer `JoinError`, then either `?` or `.expect(...)`
        // for the inner `Elapsed`). No `?` belongs on this `.await`: using it here
        // would need this block's own tail to itself be a `Result` for the `?` to
        // propagate into (a bare `expr?` tail infers the block's success type as
        // the *unwrapped* value, not `Result<_, _>` — ordinary Rust: `fn f() ->
        // Result<T, E> { g()? }` doesn't compile unless wrapped `Ok(g()?)`), and
        // Ok-wrapping it would leave the error type ambiguous (nothing here
        // constrains it to `Elapsed` — E0282/E0283) for no benefit, since the
        // unwrapped `Result<T, Elapsed>` is already exactly what's wanted.
        let timeout_fn = if expr_is_instant(dur_expr, &self.instant_vars) {
            "timeout_at"
        } else {
            "timeout"
        };
        let timeout_future = format!(
            "{}async move {{ tokio::time::{}({}, async move {}).await }}",
            clone_prefix, timeout_fn, dur_s, inner_s
        );

        // Spawn if inside an async context (produces a JoinHandle),
        // otherwise emit as an inline future expression.
        if self.in_async {
            // Mark the spawn as a throws JoinHandle so .value uses the ? unwrap
            let spawn_fn = match self.config.threading {
                crate::transpiler::ThreadingMode::Single => "tokio::task::spawn_local",
                crate::transpiler::ThreadingMode::Multi  => "tokio::spawn",
            };
            format!("{}({})", spawn_fn, timeout_future)
        } else {
            timeout_future
        }
    }

    /// The fields of the current struct that a task body reaches as `self.field` and whose
    /// type is a shared handle (`Arc`/`Rc` around a lock, or `'shared`), sorted.
    fn task_captured_handle_fields(&self, body: &Expr) -> Vec<String> {
        let Some(owner) = self.self_type.as_deref() else { return Vec::new() };
        let (mut fields, _) = super::infer_qualifiers::self_fields_and_receivers(body);
        // A bare field name is `self.field` too (implicit self), unless a local shadows it.
        {
            let bound = super::infer_field_scan::bound_names(&[], &[Stmt::Expr(body.clone())]);
            let mut root = body.clone();
            let mut on_stmt = |_: &mut Stmt| {};
            let mut on_expr = |x: &mut Expr| {
                if let ExprKind::Var(n) = &x.kind {
                    let is_field = self.struct_fields.get(owner)
                        .is_some_and(|fs| fs.iter().any(|(f, _)| f == n));
                    if is_field && !bound.contains(n.as_str()) && !self.known_local_vars.contains(n.as_str()) {
                        fields.insert(n.clone());
                    }
                }
            };
            crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt }.expr(&mut root);
        }
        let mut out: Vec<String> = fields.into_iter().filter(|f| {
            let key = format!("{owner}::{f}");
            self.struct_mutex_fields.contains(&key)
                || self.struct_mutex_task_fields.contains(&key)
                || self.struct_rwlock_fields.contains(&key)
                || self.struct_rwlock_task_fields.contains(&key)
                || self.struct_fields.get(owner).and_then(|fs| fs.iter().find(|(n, _)| n == f))
                    .is_some_and(|(_, t)| matches!(t.without_mut(), Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::Guard)))
        }).collect();
        out.sort();
        out
    }

    /// `task expr` — auto-detects `tokio::spawn` (async body) vs. `tokio::task::spawn_blocking`
    /// (sync/CPU-bound body), cloning any captured `Arc<T>` vars into the spawned closure so the
    /// outer bindings remain valid. `expr` (the whole node) is only used for warning line/col.
    fn emit_expr_task(&self, expr: &Expr, e: &Expr) -> String {
        // Auto-detect whether to use tokio::spawn (async) or
        // tokio::task::spawn_blocking (sync/CPU-bound):
        //   task asyncFn(args)  — asyncFn ∈ task_fns  → tokio::spawn
        //   task syncFn(args)   — syncFn ∉ task_fns   → spawn_blocking
        //   task: { async body }                       → tokio::spawn
        //   task: { sync body }  (no await/task)       → spawn_blocking
        let blocking = is_blocking_spawn(e, &self.task_fns);

        // Arc<T> variables captured by the task body must be cloned so the outer
        // binding remains valid after the spawn (tokio::spawn moves its captures).
        let captured = collect_var_names(e);
        let arc_captures: Vec<&str> = captured.iter()
            .filter(|v| self.arc_vars.contains(*v))
            .map(String::as_str)
            .collect();

        // Build the inner body string.
        // For blocking tasks: no `async`, no `.await` on calls (in_async = false).
        // For async tasks:    standard async sub-emitter (in_async = true).
        let inner_s = if let ExprKind::Block(stmts) = &e.kind {
            let mut sub = self.make_sub();
            sub.in_async = !blocking;
            sub.in_throws = false;
            sub.in_try_body = false;
            sub.emit_body(stmts);
            format!("{{\n{}}}", sub.out)
        } else {
            let mut sub = self.make_sub();
            sub.in_async = !blocking;
            sub.in_throws = false;
            sub.in_try_body = false;
            format!("{{ {} }}", sub.emit_expr(e))
        };

        let mut clones: String = arc_captures.iter()
            .map(|v| {
                if self.rc_vars.contains(*v) {
                    format!("let {} = Rc::clone(&{});", v, v)
                } else {
                    format!("let {} = Arc::clone(&{});", v, v)
                }
            })
            .collect::<Vec<_>>()
            .join(" ");

        // `self.field` captured by the task where the field is a shared handle (a lock
        // field, or `'shared`): the spawned future must be `'static`, so it cannot borrow
        // `self` (E0521). Clone the handle before the spawn and let the body use the clone.
        let mut inner_s = inner_s;
        for field in self.task_captured_handle_fields(e) {
            let local = format!("__self_{field}");
            if !clones.is_empty() { clones.push(' '); }
            clones.push_str(&format!("let {local} = self.{field}.clone();"));
            inner_s = replace_self_field(&inner_s, &field, &local);
        }

        // !Send warning: spawn_local captures Rc vars in single-thread mode.
        if !blocking && matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
            for v in &arc_captures {
                if self.rc_vars.contains(*v) {
                    self.push_warning(expr.line, expr.col, format!("`spawn_local` captures `{}` which is Rc<T> (a !Send type); Rc values cannot be sent across task boundaries", v));
                }
            }
        }

        if blocking {
            // Synchronous closure — tokio::task::spawn_blocking(move || { body })
            let closure = if clones.is_empty() {
                format!("move || {}", inner_s)
            } else {
                format!("{{ {} move || {} }}", clones, inner_s)
            };
            format!("tokio::task::spawn_blocking({})", closure)
        } else {
            // Asynchronous closure — spawn_local (single) or tokio::spawn (multi)
            let spawn_fn = match self.config.threading {
                crate::transpiler::ThreadingMode::Single => "tokio::task::spawn_local",
                crate::transpiler::ThreadingMode::Multi  => "tokio::spawn",
            };
            if clones.is_empty() {
                if self.in_async {
                    format!("{}(async move {})", spawn_fn, inner_s)
                } else {
                    format!("async move {}", inner_s)
                }
            } else if self.in_async {
                format!("{}({{ {} async move {} }})", spawn_fn, clones, inner_s)
            } else {
                format!("{{ {} async move {} }}", clones, inner_s)
            }
        }
    }

    /// `(params): body` — plain closures and `task` closures (wrapped in `async move`,
    /// with Arc captures pre-cloned so an `FnMut` closure can be invoked more than once).
    // `pub(crate)` (not private) so `emit_methods::try_emit_observed_subscribe` can
    // reuse the exact same closure-body emission and then wrap it in `move` + explicit
    // Arc/Rc clones — `subscribe()` needs a `'static` closure (unlike the ordinary
    // borrow-capturing closures this produces for `forEach`/`map`/etc.), the same
    // 'static requirement `emit_task`'s spawn-closure handling already solves the same
    // way just above this function.
    pub(crate) fn emit_expr_closure(&self, params: &[Param], body: &ClosureBody, throws: bool, task: bool) -> String {
        self.emit_expr_closure_inner(params, body, throws, task, None)
    }

    /// Same as `emit_expr_closure`, plus registers `observed_param` (the callback
    /// parameter name paired with the `(struct_name, base)` entry
    /// `try_emit_observed_subscribe` already looked up for the observed receiver
    /// itself) into the sub-transpiler's `observed_locals` before emitting the body —
    /// this is what lets `subscribe()`'s callback body read `<param>.value...` (and
    /// dispatch `.value`-free method calls transparently, same as any other
    /// `'observed` local) even though the parameter is a fresh name never itself bound
    /// by a `let`/`mut`/`var`. Only `try_emit_observed_subscribe` needs this; every
    /// other caller of `emit_expr_closure` goes through the plain wrapper above with
    /// `None`.
    pub(crate) fn emit_expr_closure_with_observed(
        &self, params: &[Param], body: &ClosureBody, throws: bool, task: bool,
        observed_param: Option<(&str, (String, OwnerQual))>,
    ) -> String {
        self.emit_expr_closure_inner(params, body, throws, task, observed_param)
    }

    /// A closure's result value: a bare string literal / interpolated string is a Boring
    /// `string` (`Arc<str>`/`Rc<str>`), not a Rust `&str`/`String`, so it goes through
    /// `emit_expr_owned` — same conversion function bodies and typed lets already get.
    fn emit_closure_result(sub: &Self, e: &Expr) -> String {
        match &e.kind {
            ExprKind::Str(_) | ExprKind::StringInterp(_) => sub.emit_expr_owned(e),
            _ => sub.emit_expr(e),
        }
    }

    fn emit_expr_closure_inner(
        &self, params: &[Param], body: &ClosureBody, throws: bool, task: bool,
        observed_param: Option<(&str, (String, OwnerQual))>,
    ) -> String {
        // The observed-param's own Rust type (`&BoringObserved<V>`, `V` being exactly
        // what `emit_type` renders for `struct_name'base` — same recursion
        // `emit_top.rs`'s `OwnerQual::Observed` arm and `emit_let.rs`'s
        // `emit_observed_let` already use) is computed and spelled out explicitly on
        // this closure's parameter — never left to Rust's own inference. Confirmed
        // necessary via a real `cargo build` E0282 ("type annotations needed"): body
        // usage alone (`obj.value...`) doesn't pin `obj`'s type for THIS closure,
        // since `try_emit_observed_subscribe`'s outer wrapper only calls it (as
        // `__boring_cb(obj)`) after this closure's own type is already fixed — unlike
        // the outer closure passed straight to `subscribe()`, whose param type Rust
        // infers fine from that call's `impl FnMut(&BoringObserved<V>)` bound alone.
        let observed_ty = observed_param.as_ref().map(|(_, (struct_name, base))| {
            self.emit_type(&Type::Qualified(
                Box::new(Type::Named(struct_name.clone())),
                base.clone(),
            ))
        });
        let ps: Vec<String> = params.iter().map(|p| {
            let name = if p.mutable { format!("mut {}", escape_rust_keyword(&p.name)) } else { escape_rust_keyword(&p.name) };
            let is_observed_param = observed_param
                .as_ref()
                .is_some_and(|(obs_name, _)| p.name == *obs_name);
            if is_observed_param {
                format!("{}: &BoringObserved<{}>", name, observed_ty.as_ref().unwrap())
            } else if let Some(ty) = &p.ty {
                format!("{}: {}", name, self.emit_type(ty))
            } else {
                name
            }
        }).collect();
        // Emit the closure body with params registered as known locals so that
        // `param.method()` doesn't get misread as a module path `param::method()`.
        let mut sub = self.make_sub();
        self.bind_closure_params(&mut sub, params);
        if let Some((name, entry)) = observed_param {
            sub.observed_locals.insert(name.to_string(), entry);
        }
        // `task` closures: wrap body in `async move { ... }` so they return a Future.
        // `throws` closures: wrap return value in Ok(...).
        if task {
            // When the body is a bare `task: ...` expression whose body references Arc
            // variables from the outer scope, those Arcs would be moved by `async move`.
            // This is fine for a FnOnce closure but breaks FnMut (e.g. `.map(|x| ...)`)
            // because the same Arc can't be moved on every call.
            //
            // Fix: detect Arc captures in the task body and pre-clone them at the start
            // of the sync closure body so each invocation creates fresh owned clones
            // before the `async move` takes them.
            let param_names: std::collections::HashSet<&str> =
                params.iter().map(|p| p.name.as_str()).collect();
            // Collect Arc captures from the task body — works for both:
            //   ClosureBody::Expr(ExprKind::Task(inner))       — single-line `(x): task: expr`
            //   ClosureBody::Block([Stmt::Expr(ExprKind::Task(inner)), ...])  — multiline
            let task_inner_expr: Option<&Expr> = match body {
                ClosureBody::Expr(e) => {
                    if let ExprKind::Task(inner) = &e.kind { Some(inner.as_ref()) } else { None }
                }
                ClosureBody::Block(stmts) => {
                    // Last statement may be the task expression.
                    stmts.last().and_then(|s| match s {
                        Stmt::Expr(e) | Stmt::Return(ReturnStmt { value: Some(e), .. }) => {
                            if let ExprKind::Task(inner) = &e.kind { Some(inner.as_ref()) } else { None }
                        }
                        _ => None,
                    })
                }
            };
            let pre_clones: String = if let Some(inner) = task_inner_expr {
                let captured = collect_var_names(inner);
                let arc_caps: Vec<String> = captured.iter()
                    .filter(|v| {
                        (sub.arc_vars.contains(*v) || sub.string_arc_vars.contains(*v))
                            && !param_names.contains(v.as_str())
                    })
                    .map(|v| {
                        if sub.rc_vars.contains(v.as_str()) {
                            format!("let {} = Rc::clone(&{});", v, v)
                        } else {
                            format!("let {} = Arc::clone(&{});", v, v)
                        }
                    })
                    .collect();
                arc_caps.join(" ")
            } else {
                String::new()
            };

            let body_s = match body {
                ClosureBody::Expr(e) => {
                    let val = Self::emit_closure_result(&sub, e);
                    if throws { format!("Ok({})", val) } else { val }
                }
                ClosureBody::Block(stmts) => {
                    sub.fn_returns_void = false;
                    sub.in_throws = throws;
                    let n = stmts.len();
                    let inner: Vec<String> = stmts.iter().enumerate().map(|(i, s)| {
                        if i + 1 == n {
                            sub.emit_stmt_inline(s)
                        } else {
                            format!("{};", sub.emit_stmt_inline(s))
                        }
                    }).collect();
                    inner.join(" ")
                }
            };
            // The body's diagnostics belong to this compilation — don't drop them with `sub`.
            self.errors.borrow_mut().extend(sub.errors.take());
            self.warnings.borrow_mut().extend(sub.warnings.take());
            return if pre_clones.is_empty() {
                format!("|{}| async move {{ {} }}", ps.join(", "), body_s)
            } else {
                // Pre-clone Arcs in a sync wrapper block, then return the async future.
                format!("|{}| {{ {} async move {{ {} }} }}", ps.join(", "), pre_clones, body_s)
            };
        }
        // A non-task `throws` block closure is emitted like a `throws` function body (so `throw`,
        // `return` and `?`-propagating calls all work) with an explicit `Result` return type -- Rust
        // can't infer the error type of a closure that only ever does `return Err(..)`.
        if throws {
            if let ClosureBody::Block(stmts) = body {
                sub.in_throws = true;
                sub.fn_returns_void = false;
                sub.fn_declared_void = !matches!(stmts.last(), Some(Stmt::Expr(_) | Stmt::Return(_)));
                sub.fn_return_ty = None;
                sub.indent = 0;
                sub.out.clear();
                let n = stmts.len();
                for (i, s) in stmts.iter().enumerate() {
                    sub.emit_stmt(s, i + 1 == n);
                }
                let last_ends = match stmts.last() {
                    Some(Stmt::Expr(_) | Stmt::Return(_) | Stmt::Throw(_) | Stmt::Match(_)) => true,
                    Some(Stmt::If(i)) => i.else_body.is_some(),
                    _ => false,
                };
                if !last_ends {
                    sub.line("Ok(())");
                }
                let body_s = sub.out.trim().to_string();
                // `_` lets Rust infer the success type from a value `return`/tail; with none, it is `()`.
                let valued_return = body_s.matches("return Ok(").count() > body_s.matches("return Ok(());").count();
                let ok_ty = if valued_return || matches!(stmts.last(), Some(Stmt::Expr(_))) { "_" } else { "()" };
                self.errors.borrow_mut().extend(sub.errors.take());
                self.warnings.borrow_mut().extend(sub.warnings.take());
                return format!(
                    "|{}| -> Result<{}, Box<dyn std::error::Error + Send + Sync>> {{ {} }}",
                    ps.join(", "), ok_ty, body_s
                );
            }
        }
        let closure_s = match body {
            ClosureBody::Expr(e) => {
                let val = Self::emit_closure_result(&sub, e);
                if throws {
                    format!("|{}| Ok({})", ps.join(", "), val)
                } else {
                    format!("|{}| {}", ps.join(", "), val)
                }
            }
            ClosureBody::Block(stmts) => {
                // Closure blocks: the last statement should be a value expression.
                // Clear in_throws and fn_returns_void so if/match branches emit
                // values without Ok()-wrapping or trailing semicolons.
                sub.fn_returns_void = false;
                sub.in_throws = false;
                let n = stmts.len();
                let inner: Vec<String> = stmts.iter().enumerate().map(|(i, s)| {
                    if i + 1 == n {
                        // Last stmt: emit as value (if/match need is_last=true).
                        match s {
                            Stmt::If(if_s) => {
                                let prev_out = std::mem::take(&mut sub.out);
                                sub.emit_if(if_s, true);
                                let result = std::mem::replace(&mut sub.out, prev_out);
                                result.trim_end_matches('\n').to_string()
                            }
                            Stmt::Match(m_s) => {
                                let prev_out = std::mem::take(&mut sub.out);
                                sub.emit_match(m_s, true);
                                let result = std::mem::replace(&mut sub.out, prev_out);
                                result.trim_end_matches('\n').to_string()
                            }
                            Stmt::Expr(e) if matches!(&e.kind, ExprKind::Str(_) | ExprKind::StringInterp(_)) => sub.emit_expr_owned(e),
                            _ => sub.emit_stmt_inline(s),
                        }
                    } else {
                        let v = sub.emit_stmt_inline(s);
                        format!("{};", v)
                    }
                }).collect();
                format!("|{}| {{ {} }}", ps.join(", "), inner.join(" "))
            }
        };
        self.errors.borrow_mut().extend(sub.errors.take());
        self.warnings.borrow_mut().extend(sub.warnings.take());
        closure_s
    }

    /// Best-effort, purely syntactic check that `expr` is definitely numeric
    /// (int or float) — used by `emit_expr_cast`'s `src_is_numeric_else` check
    /// to tell whether the default of an `expr else default` combo being cast
    /// (`(expr else default) as T`) is itself numeric, since the Else's own
    /// underlying Option type isn't otherwise tracked at this call site.
    /// Not a full type-inference pass — just the same "shape of the operand"
    /// heuristic every other branch in `emit_expr_cast` already relies on.
    fn is_definitely_numeric_expr(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_) => true,
            ExprKind::UnaryOp(_, inner) => self.is_definitely_numeric_expr(inner),
            // An arithmetic/bitwise op between two definitely-numeric operands is
            // itself definitely numeric (e.g. `raw - 256` inside an if/else branch
            // below) — needed for `if_stmt_is_definitely_numeric` to recognize the
            // common "arithmetic on a numeric param" shape as a branch tail, not
            // just a bare literal or variable. Deliberately excludes comparison
            // (`Eq`/`Lt`/...) and logical (`And`/`Or`) ops, which produce `bool`,
            // not a number.
            ExprKind::BinOp(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem
                | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr, l, r) =>
                self.is_definitely_numeric_expr(l) && self.is_definitely_numeric_expr(r),
            ExprKind::Var(v) => self.local_type(v.as_str())
                .or_else(|| self.fn_current_params.get(v.as_str()))
                .map(|t| is_known_numeric_scalar_type(t.without_mut())).unwrap_or(false),
            ExprKind::Call(..) | ExprKind::MethodCall(..) | ExprKind::Field(..)
                | ExprKind::Index(..) | ExprKind::LabeledIndex(..) => {
                self.resolve_field_or_index_type(expr)
                    .or_else(|| self.resolve_expr_type(expr))
                    .map(|t| is_known_numeric_scalar_type(t.without_mut()))
                    .unwrap_or(false)
            }
            ExprKind::Else(_, default) => self.is_definitely_numeric_expr(default),
            ExprKind::If(if_stmt) => self.if_stmt_is_definitely_numeric(if_stmt),
            // A cast to a numeric scalar of a non-string/bool source is itself numeric
            // (`(t as int) as float`).
            ExprKind::Cast(inner, ty) => self.cast_is_definitely_numeric(inner, ty),
            _ => false,
        }
    }

    /// `inner as ty` is a plain numeric value (not an `Option` from a string parse)
    /// when `ty` is a numeric scalar and the operand is neither stringy nor bool.
    fn cast_is_definitely_numeric(&self, inner: &Expr, ty: &Type) -> bool {
        is_known_numeric_scalar_type(ty.without_mut())
            && !self.cast_source_is_stringy_or_bool(inner)
            && (self.is_definitely_numeric_expr(inner)
                || matches!(self.resolve_expr_type(inner).as_ref().map(Type::without_mut),
                    Some(t) if is_known_numeric_scalar_type(t))
                || matches!(&inner.kind, ExprKind::Cast(..))
                // Same bare-variable heuristic as `src_is_numeric_var` (a top-level
                // `let t = 2.75` isn't tracked in `var_types`): a non-string var is numeric.
                || matches!(&inner.kind, ExprKind::Var(v) if !self.string_vars.contains(v.as_str())))
    }

    /// Is every branch of `if_stmt` (used as an expression) definitely numeric —
    /// i.e. does each branch's (and the mandatory `else`'s) tail statement end in
    /// a numeric expression per `is_definitely_numeric_expr`? Used by
    /// `emit_expr_cast` to route `(if cond: a else: b) as T` through the plain
    /// `as T` numeric-cast path instead of falling through to the string-parsing
    /// `.trim().parse::<T>()` fallback meant for `string` sources — the if/else's
    /// own codegen already produces a correct numeric Rust expression, so casting
    /// it as a string never made sense. A missing `else_body` (only valid for a
    /// statement-position `if`, never an expression) is treated as non-numeric.
    fn if_stmt_is_definitely_numeric(&self, if_stmt: &IfStmt) -> bool {
        let tail_is_numeric = |body: &[Stmt]| -> bool {
            matches!(body.last(), Some(Stmt::Expr(tail)) if self.is_definitely_numeric_expr(tail))
        };
        if_stmt.branches.iter().all(|(_, body)| tail_is_numeric(body))
            && if_stmt.else_body.as_deref().map(tail_is_numeric).unwrap_or(false)
    }

    /// Resolves the Boring type of `e` when it is a bare variable (including an
    /// implicit `self.field` reference to a field not shadowed by a local), a
    /// field access, or an index access — the forms a cast operand can take that
    /// aren't already covered by `var_types`/literal/expression checks below.
    /// Returns `None` when the type can't be determined statically.
    fn resolve_field_or_index_type(&self, e: &Expr) -> Option<Type> {
        match &e.kind {
            ExprKind::Var(v) => {
                if !self.known_local_vars.contains(v.as_str()) {
                    if let Some(struct_name) = &self.self_type {
                        if let Some(fields) = self.struct_fields.get(struct_name.as_str()) {
                            if let Some((_, fty)) = fields.iter().find(|(f, _)| f == v) {
                                return Some(fty.clone());
                            }
                        }
                    }
                }
                self.local_type(v.as_str()).cloned()
            }
            ExprKind::Field(..) | ExprKind::Index(..) | ExprKind::LabeledIndex(..)
                | ExprKind::Call(..) | ExprKind::MethodCall(..) => self.resolve_expr_type(e),
            _ => None,
        }
    }

    /// `e as ty` — user-defined `into_type()` conversions, newtype wrap/unwrap,
    /// Optional-type parse, numeric/bool/string coercions, and the `'actor` wrap.
    fn emit_expr_cast(&self, e: &Expr, ty: &Type) -> String {
        if let Some(code) = self.try_emit_fixed_cast(e, ty) {
            return code;
        }
        // `{} as {T}` (emitted by view-state lowering): a typed empty set.
        if let (ExprKind::Set(elems), Type::Set(elem)) = (&e.kind, ty.without_mut()) {
            if elems.is_empty() {
                return format!("HashSet::<{}>::new()", self.emit_type(elem));
            }
        }
        if let (ExprKind::Set(elems), Type::Dict(..)) = (&e.kind, ty.without_mut()) {
            if elems.is_empty() { return "HashMap::new()".into(); }
        }
        let src = self.emit_expr(e);
        if let Some(code) = self.emit_trait_downcast(e, &src, ty) {
            return code;
        }
        let dst = self.emit_type(ty);
        // A numeric `T?` source (`dict.get(k)`, `arr.first`) cast to a numeric type maps
        // over the optional, giving a numeric `U?` — never a string parse.
        if let Some(Type::Optional(inner)) = self.resolve_expr_type(e).as_ref().map(Type::without_mut).cloned() {
            let dst_numeric = is_known_numeric_scalar_type(ty.without_mut());
            if dst_numeric && is_known_numeric_scalar_type(inner.without_mut()) {
                let is_f16 = |t: &Type| matches!(t.without_mut(), Type::Float16)
                    || matches!(t.without_mut(), Type::Named(n) if matches!(n.as_str(), "float16" | "f16"));
                let conv = match (is_f16(&inner), is_f16(ty)) {
                    (true, true) => "v".to_string(),
                    (true, false) => format!("f32::from(v) as {}", dst),
                    (false, true) => "half::f16::from_f32(v as f32)".to_string(),
                    (false, false) => format!("v as {}", dst),
                };
                return format!("{}.map(|v| {})", src, conv);
            }
        }
        let dst_is_f16 = matches!(ty.without_mut(), Type::Float16)
            || matches!(ty.without_mut(), Type::Named(n) if matches!(n.as_str(), "float16" | "f16"));
        let resolved_is_f16 = |expr: &Expr| self.resolve_expr_type(expr).is_some_and(|t|
            matches!(t.without_mut(), Type::Float16)
                || matches!(t.without_mut(), Type::Named(n) if matches!(n.as_str(), "float16" | "f16")))
            || self.infer_float_width(expr) == Some("f16");
        let src_is_f16 = resolved_is_f16(e)
            || matches!(&e.kind, ExprKind::BinOp(_, left, right) if resolved_is_f16(left) && resolved_is_f16(right));
        if dst_is_f16 {
            return if src_is_f16 {
                src
            } else {
                format!("half::f16::from_f32(({}) as f32)", src)
            };
        }
        if src_is_f16 {
            return format!("(f32::from({}) as {})", src, dst);
        }
        // User-defined `as Type:` conversion → call the generated `into_type()` method.
        // Use the lowercased emitted type name for primitive types (float → f64, etc.)
        // as well as named types. Only apply if the source is a struct/enum variable —
        // do not transform string/numeric literal casts.
        let src_is_struct_or_enum = match &e.kind {
            ExprKind::Var(v) =>
                self.is_struct_local(v)
                || self.var_struct_type.contains_key(v.as_str())
                || matches!(self.local_type(v.as_str()),
                    Some(Type::Named(n)) if self.struct_fields.contains_key(n.as_str())),
            ExprKind::Field(_, _) => true, // field access on struct
            _ => false,
        };
        let key = match ty {
            Type::Named(n) => Some(n.to_lowercase()),
            _ if src_is_struct_or_enum => Some(dst.to_lowercase()),
            _ => None,
        };
        // Never route `as string` through user_conv_targets — the Display impl's
        // Arc::<str>::from(x.to_string()) path handles it correctly without generating
        // a method name like `into_arc<string>` which is invalid Rust.
        let is_string_cast = matches!(ty, Type::Str)
            || matches!(ty, Type::Named(n) if n == "string" || n == "str");
        if !is_string_cast {
            if let Some(k) = key {
                // Try both the boring type name (e.g. "float") and the Rust type name (e.g. "f64").
                // user_conv_targets stores the lowercased Rust emit form, but the key from
                // Type::Named("float") is "float". Try the boring name first, then the emitted form.
                // Only apply user conversions when the source is a struct/enum instance —
                // don't call into_f64() on numeric expressions, only on struct variables/fields.
                if self.user_conv_targets.contains(k.as_str()) {
                    let method = format!("into_{}", k);
                    return format!("{}.{}()", src, method);
                } else if src_is_struct_or_enum {
                    let rust_key = dst.to_lowercase();
                    if k != rust_key && self.user_conv_targets.contains(rust_key.as_str()) {
                        let method = format!("into_{}", rust_key);
                        return format!("{}.{}()", src, method);
                    }
                }
            }
        }
        // Newtype unwrap: `id as uint` where `id` is a known newtype variable → `id.0`.
        // Works for let bindings and function parameters tracked in var_newtype_type.
        if let ExprKind::Var(v) = &e.kind {
            if let Some(nt_name) = self.var_newtype_type.get(v.as_str()) {
                if let Some(inner_rust) = self.newtype_inner.get(nt_name.as_str()) {
                    if *inner_rust == dst {
                        return format!("{}.0", src);
                    }
                }
            }
        }
        // Newtype construction: `42 as UserId` → `UserId(42)`.
        if let Type::Named(n) = ty {
            if self.newtype_types.contains(n.as_str()) {
                return format!("{}({})", n, src);
            }
        }
        // Cast to Optional type: `s as int?` → parse().ok(), not unwrap_or.
        if let Type::Optional(inner) = ty {
            let inner_dst = self.emit_type(inner);
            let parse_ty = if matches!(inner.as_ref(), Type::Float64) || matches!(inner.as_ref(), Type::Named(n) if n == "float" || n == "float64" || n == "f64") {
                Some("f64".to_string())
            } else if matches!(inner.as_ref(), Type::Float32) || matches!(inner.as_ref(), Type::Named(n) if n == "float32" || n == "f32") {
                Some("f32".to_string())
            } else if matches!(inner.as_ref(), Type::Float16) || matches!(inner.as_ref(), Type::Named(n) if n == "float16" || n == "f16") {
                return format!("{}.trim().parse::<f32>().ok().map(half::f16::from_f32)", src);
            } else if crate::transpiler::helpers::is_specific_numeric_type(&inner_dst) {
                Some(inner_dst)
            } else {
                None
            };
            return if let Some(pt) = parse_ty {
                format!("{}.trim().parse::<{}>().ok()", src, pt)
            } else {
                format!("{}.try_into().ok()", src)
            };
        }
        let src_is_numeric_lit = matches!(&e.kind, ExprKind::Int(_) | ExprKind::Float(_));
        // A decimal literal that overflows `i64` but fits `u64` (see
        // ExprKind::UInt64). `emit_expr` already suffixes it as
        // `NNNNu64`, so — unlike the `ExprKind::Int` literal branch below — it must NOT
        // get an additional `i64` suffix tacked on here.
        let src_is_big_uint_lit = matches!(&e.kind, ExprKind::UInt64(_));
        let _src_is_bool = matches!(&e.kind, ExprKind::Bool(_))
            || matches!(&e.kind, ExprKind::Var(v) if {
                // bool variable (rough heuristic: not in known numeric vars)
                let _ = v; false
            });
        let src_is_bool_lit = matches!(&e.kind, ExprKind::Bool(_));
        let src_is_numeric_var = matches!(&e.kind, ExprKind::Var(v)
            if !self.string_vars.contains(v.as_str()));
        // Covers both float32 and float64 — the emitted cast always uses `dst`
        // (`self.emit_type(ty)`, "f32" or "f64" as appropriate), never a hardcoded
        // "f64", so this one flag serves both widths correctly.
        let is_float_ty = matches!(ty, Type::Float16 | Type::Float64 | Type::Float32)
            || matches!(ty, Type::Named(n) if matches!(n.as_str(), "float" | "float64" | "float16" | "float32" | "f16" | "f32" | "f64"));
        // Every fixed-width/pointer-width integer target (isize/usize/u8/i8/../u128/i128)
        // resolves through `dst` (== self.emit_type(ty)), which already normalizes both
        // the dedicated Type variants and the lowercase `Type::Named` aliases — so this
        // check covers all 12 numeric kinds without hand-listing each one. Kept separate
        // from is_float_ty: floats are handled by the flag above instead, since two
        // distinct widths ("f32" vs "f64") both need to flow through unchanged as `dst`.
        let is_fixed_int_ty = crate::transpiler::helpers::is_specific_numeric_type(&dst)
            && dst != "f32" && dst != "f64";
        let is_bool_ty = matches!(ty, Type::Bool)
            || matches!(ty, Type::Named(n) if n == "bool");

        // Numeric computation (BinOp/Call/UnaryOp) → numeric cast: use `as T`, not .parse()
        // A `MethodCall` is only a numeric computation when the method itself doesn't
        // return a string — `id_input.trim() as uint` must still fall through to the
        // string→int `.trim().parse::<T>()` path further below (`STRING_RETURNING_METHODS`
        // below never exist on a numeric receiver, so excluding them here is unambiguous;
        // an actually-numeric method call like `arr.len() as uint` is unaffected).
        const STRING_RETURNING_METHODS: &[&str] = &[
            "trim", "trimStart", "trimEnd",
            "upper", "toUpper", "toUpperCase", "uppercased",
            "lower", "toLower", "toLowerCase", "lowercased",
            "replace",
        ];
        // A call (user function or method) whose resolved static type is `string` is a
        // string-parse source too, not a numeric computation.
        let is_string_returning_method_call = matches!(&e.kind,
            ExprKind::MethodCall(_, m, _) if STRING_RETURNING_METHODS.contains(&m.as_str()))
            || (matches!(&e.kind, ExprKind::Call(..) | ExprKind::MethodCall(..))
                && self.resolve_expr_type(e).is_some_and(|t| matches!(t.without_mut(), Type::Str)
                    || matches!(t.without_mut(), Type::Named(n) if n == "string" || n == "str")));
        let src_is_expr = !is_string_returning_method_call && matches!(&e.kind,
            ExprKind::BinOp(_, _, _) | ExprKind::Call(_, _) | ExprKind::UnaryOp(_, _)
            | ExprKind::MethodCall(_, _, _));
        if src_is_expr && is_float_ty {
            return format!("({} as {})", src, dst);
        }
        if src_is_expr && is_fixed_int_ty {
            return format!("({} as {})", src, dst);
        }
        // Known-numeric variable (tracked in var_types as Int/Float/Uint/...) → cast with `as T`
        let src_var_is_numeric = matches!(&e.kind, ExprKind::Var(v) if {
            self.local_type(v.as_str()).map(is_known_numeric_scalar_type).unwrap_or(false)
        });
        if src_var_is_numeric && is_float_ty {
            return format!("({} as {})", src, dst);
        }
        if src_var_is_numeric && is_fixed_int_ty {
            return format!("({} as {})", src, dst);
        }
        // Known-numeric bare field/index access (`struct.field as T`, `bytes[16] as uint32`,
        // `scores[k] as uint32`) → same numeric path as the bare-variable case above.
        // Neither `ExprKind::Field` nor `ExprKind::Index` is a Var/BinOp/Call/UnaryOp/
        // MethodCall, so without this check they fall through every branch above and
        // every branch below all the way to the string-parsing fallback near the bottom
        // of this function, which wrongly emits `.trim().parse::<T>()` on an
        // already-numeric field/element — that fails to compile with `no method named
        // 'trim' found for type 'u8'` (or whatever the field/element type is) since
        // `.trim()` only exists on strings. `resolve_field_or_index_type` covers plain
        // local variables, struct/self fields (including the implicit `self.field`
        // form), and index bases reached through either of those (`self.bytes[i]`,
        // `holder.bytes[i]`) — a superset of a bare `ExprKind::Index(Var, _)` base.
        let src_is_known_numeric_access = matches!(&e.kind, ExprKind::Field(_, _) | ExprKind::Index(_, _) | ExprKind::LabeledIndex(_, _))
            && self.resolve_field_or_index_type(e)
                .map(|t| is_known_numeric_scalar_type(t.without_mut()))
                .unwrap_or(false);
        // `s.length` / `s.graphemeCount` / `s.displayWidth` / `arr.count` — builtin integer-valued pseudo-fields (emitted as
        // `.len() as isize`) are numeric even when the receiver's own type is a string.
        // Skipped when a declared struct field of that name resolves to a string.
        let src_is_builtin_len_field = matches!(&e.kind, ExprKind::Field(_, f) if matches!(f.as_str(), "length" | "count" | "graphemeCount" | "displayWidth"))
            && !matches!(self.resolve_field_or_index_type(e).as_ref().map(Type::without_mut), Some(Type::Str));
        // A field whose type can't be resolved at all (e.g. `g.id` where `g` iterates
        // an external crate's struct, like swash's `Glyph { id: u16 }`) is unknown, not
        // string: a numeric target gets a plain `as` cast, never `.trim().parse()`
        // (which fails with "no method named `trim` found for type `u16`").
        let src_is_unresolved_field = matches!(&e.kind, ExprKind::Field(_, _))
            && self.resolve_field_or_index_type(e).is_none();
        let src_is_known_numeric_access = src_is_known_numeric_access
            || src_is_builtin_len_field
            || src_is_unresolved_field;
        if src_is_known_numeric_access && is_float_ty {
            return format!("({} as {})", src, dst);
        }
        if src_is_known_numeric_access && is_fixed_int_ty {
            return format!("({} as {})", src, dst);
        }
        // `(expr else default) as T` — e.g. `(t.value else 1.0) as float32` where
        // `t.value` is `float?`. `src` above already went through the ordinary
        // `ExprKind::Else` codegen and is a correct, already-numeric Rust
        // expression (`t.value.unwrap_or_else(|| 1.0)`). But `ExprKind::Else`
        // isn't a Var/BinOp/Call/UnaryOp/MethodCall/Index/literal, so without
        // this check it falls through every branch above *and* every branch
        // below all the way to the string-parsing fallback near the bottom of
        // this function, which wrongly appends `.trim().parse::<f64>()` after
        // an already-numeric value — that doesn't compile (`no method named
        // 'trim' found for type 'f64'`). The Else's own `default` operand is
        // used to decide numeric-ness (a numeric literal/known-numeric-var
        // default only type-checks in Rust against a numeric Option in the
        // first place), the same shape-based heuristic every other branch
        // here already uses for its own source expression.
        let src_is_numeric_else = matches!(&e.kind,
            ExprKind::Else(_, default) if self.is_definitely_numeric_expr(default));
        if src_is_numeric_else && (is_float_ty || is_fixed_int_ty) {
            return format!("({} as {})", src, dst);
        }

        // `(if cond: a else: b) as T` where every branch is definitely numeric —
        // e.g. `(if raw > 127: raw - 256 else: raw) as float32`. `ExprKind::If`
        // isn't a Var/BinOp/Call/UnaryOp/MethodCall/Index/literal/Else, so without
        // this check it falls through every branch above *and* below all the way
        // to the string-parsing fallback near the bottom of this function, which
        // wrongly appends `.trim().parse::<f64>()` after an already-numeric
        // if/else block — that doesn't compile (`no method named 'trim' found for
        // type 'isize'`), since the if/else's own codegen already produces a
        // correct numeric Rust expression.
        let src_is_numeric_if = matches!(&e.kind,
            ExprKind::If(if_stmt) if self.if_stmt_is_definitely_numeric(if_stmt));
        if src_is_numeric_if && (is_float_ty || is_fixed_int_ty) {
            return format!("({} as {})", src, dst);
        }

        // `(t as int) as float` — operand is itself a numeric cast (already emitted as
        // a plain numeric Rust expression), never a string to parse.
        let src_is_numeric_cast = matches!(&e.kind,
            ExprKind::Cast(inner, ity) if self.cast_is_definitely_numeric(inner, ity));
        if src_is_numeric_cast && (is_float_ty || is_fixed_int_ty) {
            return format!("({} as {})", src, dst);
        }

        // Oversized-decimal literal (already suffixed `u64` by emit_expr) → numeric target:
        // plain `as` cast, no extra literal suffix (it already carries one).
        if src_is_big_uint_lit && (is_float_ty || is_fixed_int_ty) {
            return format!("({} as {})", src, dst);
        }
        if src_is_big_uint_lit && is_bool_ty {
            return "None".into();
        }
        // bool → int: direct cast (true=1, false=0), always succeeds
        if src_is_bool_lit && is_fixed_int_ty {
            return format!("({} as {})", src, dst);
        }
        // int/float literal → float: use `as f64`, not .parse()
        if src_is_numeric_lit && is_float_ty {
            return format!("({} as {})", src, dst);
        }
        if src_is_numeric_lit && is_fixed_int_ty {
            // Suffix the literal (`300i64`, not bare `300`) before the `as` cast.
            // A *bare* integer literal cast directly to a narrower type (`300 as u8`)
            // trips rustc's `overflowing_literals` lint (deny-by-default) whenever the
            // literal provably doesn't fit — even though Boring's own cast semantics
            // want a normal truncating/wrapping runtime cast here, same as it would be
            // for any other numeric source. The explicit suffix makes the literal's own
            // type `i64` (every `ExprKind::Int` literal fits by construction —
            // anything bigger lexes as `ExprKind::UInt64` instead, handled by the
            // `src_is_big_uint_lit` branch above), so the subsequent `as` is an
            // ordinary (non-literal) cast.
            // A *float* literal source must get an `f64` suffix instead — `3.9i64` is
            // rejected by rustc (`invalid suffix i64 for float literal`); `3.9f64 as isize`
            // truncates toward zero, matching the interpreter.
            if matches!(&e.kind, ExprKind::Float(_)) {
                return format!("({}f64 as {})", src, dst);
            }
            return format!("({}i64 as {})", src, dst);
        }
        // numeric literal → bool: always nil (int-to-bool not meaningful in Boring)
        if src_is_numeric_lit && is_bool_ty {
            return "None".into();
        }
        // Non-string (numeric var) → float/int: use `as T` cast, not .parse()
        if src_is_numeric_var && is_float_ty {
            return format!("({} as {})", src, dst);
        }
        if src_is_numeric_var && is_fixed_int_ty {
            return format!("({} as {})", src, dst);
        }
        // Non-string (numeric var) → bool: None (invalid cast)
        if src_is_numeric_var && is_bool_ty {
            return "None".into();
        }

        // T as T'actor → Rc::new(RefCell::new(src)) in single-thread mode,
        // Arc::new(Mutex::new(src)) or Arc::new(tokio::sync::Mutex::new(src)) in multi-thread mode.
        if matches!(ty, crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Actor)) {
            return self.emit_actor_new(&src);
        }

        // string → int/uint/float: use `?` only inside an explicit `try:` body,
        // never just because the enclosing function returns Result.
        // This keeps `"42" as int` producing Option<isize> in normal code.
        if is_fixed_int_ty || is_float_ty {
            // `dst` (== self.emit_type(ty)) already resolves to "f32" or "f64" as
            // appropriate for float types (see the is_float_ty comment above) — it must
            // NOT be hardcoded to "f64" here, or `(s as float32)` silently parses as an
            // f64 and then relies on an implicit narrowing that Rust's `.parse::<T>()`
            // does not perform, producing a value of the wrong width.
            let parse_ty = dst.as_str();
            return if self.in_try_body {
                format!("{}.trim().parse::<{}>()?", src, parse_ty)
            } else {
                format!("{}.trim().parse::<{}>().ok()", src, parse_ty)
            };
        }
        match ty {
            // string → bool: equality check. Deref first — see the identical `as bool
            // else default` branch above (`ExprKind::Else` arm) for why: `Arc<str>`/
            // `Rc<str>` has no `PartialEq<&str>` impl, only `PartialEq<Self>`.
            Type::Bool => format!("(&*({}) == \"true\")", src),
            Type::Named(n) if n == "bool" => format!("(&*({}) == \"true\")", src),
            // numeric/value → string
            Type::Str => self.str_from_expr(&format!("{}.to_string()", src)),
            Type::Named(n) if n == "string" => self.str_from_expr(&format!("{}.to_string()", src)),
            // everything else: primitive Rust cast
            _ => format!("({} as {})", src, dst),
        }
    }

    /// Is `expr` a source expression that already has its own correct
    /// Option-producing cast codegen in `emit_expr_cast` (string → `.parse().ok()`,
    /// bool → `None`) — i.e. NOT the plain-numeric case that `emit_expr_cast`
    /// emits as an unconditional infallible `(src as dst)` and that
    /// `try_emit_checked_int_cast_as_option` (below) needs to intercept instead.
    fn cast_source_is_stringy_or_bool(&self, inner: &Expr) -> bool {
        match &inner.kind {
            ExprKind::Str(_) | ExprKind::StringInterp(_) | ExprKind::Bool(_) => true,
            ExprKind::Var(v) => {
                self.string_vars.contains(v.as_str())
                    || matches!(self.local_type(v.as_str()), Some(Type::Str))
                    || matches!(self.local_type(v.as_str()), Some(Type::Named(n)) if n == "string" || n == "str")
            }
            // A struct field / array / dict element access whose declared type is
            // `string` (e.g. the `t.text` in `guard let n = (t.text as int) else ...`)
            // — same string-ness check as the `Var` arm above, just resolved through
            // `resolve_field_or_index_type` instead of `var_types` since a bare
            // `ExprKind::Field`/`Index`/`LabeledIndex` was previously falling through
            // to `_ => false` here and getting wrongly routed through the numeric
            // `TryFrom` path below instead of the correct `.parse().ok()` codegen.
            ExprKind::Field(_, _) | ExprKind::Index(_, _) | ExprKind::LabeledIndex(_, _) => {
                match self.resolve_field_or_index_type(inner).as_ref().map(Type::without_mut) {
                    Some(Type::Str) => true,
                    Some(Type::Named(n)) => n == "string" || n == "str",
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Checked-narrowing-cast-as-`Option` codegen for the scrutinee of an
    /// `if let`/`guard let` binding clause (see `emit_cond_clauses` and
    /// `emit_guard`'s `CondClause::Let` arms, the only two call sites).
    ///
    /// A two-branch `if let`/`guard let` clause always emits its pattern as
    /// `Some(name)` (both call sites hard-code that), which structurally
    /// requires the scrutinee to actually be an `Option<T>` at the Rust level.
    /// For most expression shapes that's already true (dict lookups, `T?`-
    /// returning calls, etc.) — but a numeric `as` cast used as a bare
    /// (non-`if let`) expression is deliberately emitted as an unconditional,
    /// infallible `(src as dst)` by `emit_expr_cast` (that infallible emission
    /// for a plain numeric-to-integer cast is pre-existing/unchanged
    /// behavior, not itself being "fixed" here), which doesn't type-check against the
    /// `Some(...)` pattern. This intercepts exactly that one shape — a numeric
    /// source cast to a fixed-width/pointer-width integer target — and emits
    /// Rust's standard `TryFrom` conversion instead, which is implemented for
    /// every pair of the twelve integer types (narrowing, widening, or
    /// same-width), so it isn't limited to the `int128 -> int64` pair the bug
    /// was originally found with.
    ///
    /// Returns `None` for every other shape (string/bool source, non-integer
    /// target, or not a cast at all) so the caller falls back to the ordinary
    /// `emit_expr`, which already produces correct `Option`-typed codegen for
    /// those (`.parse().ok()`, literal `None`, or whatever the non-cast
    /// expression's own codegen already does).
    pub(crate) fn try_emit_checked_int_cast_as_option(&self, expr: &Expr) -> Option<String> {
        let ExprKind::Cast(inner, ty) = &expr.kind else { return None };
        let dst = self.emit_type(ty);
        let is_integer_target = crate::transpiler::helpers::is_specific_numeric_type(&dst)
            && dst != "f32" && dst != "f64";
        if !is_integer_target || self.cast_source_is_stringy_or_bool(inner) {
            return None;
        }
        let src = self.emit_expr(inner);
        Some(format!("{}::try_from({}).ok()", dst, src))
    }

    /// True when `obj` (the receiver of an `Index` expr, e.g. the `s` in `s[i]`)
    /// is statically known to be a `string` — a local var/param (by declared type
    /// or the `string_vars` tracking set) or a struct field reached through
    /// `expr.field[...]`. Shared by `emit_expr_index`'s own single-index/slice-
    /// range string cases (each a separate inline check on the `Var` shape only)
    /// and `emit_expr_assign`'s string-index-assignment diagnostic (which also
    /// needs the `Field` shape — `self.field[i] = ...` — that neither of
    /// `emit_expr_index`'s copies handle, since a read never needed it: reading
    /// `self.field[i]` for a string field already falls through to the correct
    /// char-safe emission via a recursive `emit_expr(obj)` call rather than
    /// needing its own is-string test).
    fn index_receiver_is_string(&self, obj: &Expr) -> bool {
        match &obj.kind {
            ExprKind::Str(_) => true,
            ExprKind::Var(v) => {
                self.string_vars.contains(v.as_str())
                    || matches!(self.local_type(v.as_str()), Some(Type::Str))
                    || matches!(self.local_type(v.as_str()), Some(Type::Named(n)) if n == "string" || n == "str")
            }
            ExprKind::Field(inner_obj, field_name) => self
                .resolve_struct_name(inner_obj)
                .and_then(|t| {
                    self.struct_fields.get(t.as_str()).and_then(|fields| {
                        fields.iter().find(|(n, _)| n == field_name).map(|(_, ty)| {
                            matches!(ty.without_mut(), Type::Str)
                                || matches!(ty.without_mut(), Type::Named(n) if n == "string" || n == "str")
                        })
                    })
                })
                .unwrap_or(false),
            _ => false,
        }
    }

    /// `obj[idx]` — slice ranges, char-safe string indexing, opaque collection-index
    /// vars (`get_at`), dict/HashMap access (including `self.field[key]`), and plain
    /// array indexing (with `.clone()` unless this is itself an assignment target).
    fn emit_expr_index(&self, obj: &Expr, idx: &Expr) -> String {
        self.emit_expr_index_inner(obj, idx, None)
    }

    fn emit_expr_index_inner(
        &self,
        obj: &Expr,
        idx: &Expr,
        project_field: Option<(&str, bool)>,
    ) -> String {
        let apply_owned_field = |base: String| -> String {
            if let Some((mapped, _)) = project_field {
                let expr = format!("{}.{}", base, mapped);
                if mapped.contains(" as ") { format!("({})", expr) } else { expr }
            } else {
                base
            }
        };
        if let ExprKind::Var(name) = &obj.kind {
            if self.is_gpu_target
                && !self.config.is_simd_target
                && !self.with_open_names.contains(name.as_str())
                && (self.current_fn_gpu_arg_param_names.contains(name.as_str())
                    || self.current_fn_gpu_borrow_param_names.contains(name.as_str())
                    || self.resident_call_vars.contains_key(name.as_str()))
            {
                self.push_error(
                    obj.line,
                    obj.col,
                    format!("`{name}` is GPU-resident and cannot be indexed directly outside a `with {name}:` block"),
                );
            }
        }
        // Custom struct subscript getter via conventional `get` method
        if !matches!(idx.kind, ExprKind::SliceRange { .. }) {
            if let Some(sn) = self.resolve_expr_struct_type(obj) {
                if self.struct_method_names.get(&sn).is_some_and(|ms| ms.contains("get")) {
                    let arg = Arg { label: None, value: idx.clone(), spread: false, default_rest: false };
                    return apply_owned_field(self.emit_method_call(obj, "get", &[arg]));
                }
            }
        }
        // Slice: a[M..<N], a[..<N], a[M..], a[..]  →  obj[M..N].to_vec()
        if let ExprKind::SliceRange { start, end, inclusive } = &idx.kind {
            // Detect whether the receiver is a string to emit a char-safe slice.
            let is_str = match &obj.kind {
                ExprKind::Str(_) => true,
                ExprKind::Var(v) =>
                    self.string_vars.contains(v.as_str())
                    || matches!(self.local_type(v.as_str()), Some(crate::ast::Type::Str))
                    || matches!(self.local_type(v.as_str()), Some(crate::ast::Type::Named(n)) if n == "string" || n == "str"),
                _ => false,
            };
            let obj_s = self.emit_expr(obj);
            // Cast an index expression to `usize` where needed.
            let cast_idx = |raw: String, e: &crate::ast::Expr| -> String {
                match &e.kind {
                    ExprKind::Int(_) | ExprKind::Var(_) | ExprKind::BinOp(..) | ExprKind::Field(..)
                | ExprKind::Call(..) | ExprKind::MethodCall(..) | ExprKind::GenericCall(..)
                | ExprKind::Cast(..) | ExprKind::UnaryOp(..) | ExprKind::Else(..) | ExprKind::If(..) | ExprKind::Match(..) =>
                        format!("({}) as usize", raw),
                    _ => raw,
                }
            };
            if is_str {
                // String slice via char indices → collect back to Arc<str>.
                // s[lo..hi]  →  Arc::from(&s.chars().skip(lo).take(hi-lo).collect::<String>())
                // s[lo..]    →  Arc::from(&s.chars().skip(lo).collect::<String>())
                let lo_s = start.as_deref().map(|e| cast_idx(self.emit_expr(e), e));
                let hi_s = end.as_deref().map(|e| cast_idx(self.emit_expr(e), e));
                let str_ptr = self.str_ptr();
                let collected = match (lo_s, hi_s) {
                    (Some(lo), Some(hi)) => {
                        if *inclusive {
                            format!("{obj_s}.chars().skip({lo}).take({hi}+1-{lo}).collect::<String>()")
                        } else {
                            format!("{obj_s}.chars().skip({lo}).take({hi}-{lo}).collect::<String>()")
                        }
                    }
                    (Some(lo), None)    => format!("{obj_s}.chars().skip({lo}).collect::<String>()"),
                    (None, Some(hi))    => {
                        if *inclusive {
                            format!("{obj_s}.chars().take({hi}+1).collect::<String>()")
                        } else {
                            format!("{obj_s}.chars().take({hi}).collect::<String>()")
                        }
                    }
                    (None, None)        => format!("{obj_s}.chars().collect::<String>()"),
                };
                return apply_owned_field(format!("{str_ptr}::<str>::from({collected}.as_str())"));
            }
            let start_s = start.as_deref().map(|e| cast_idx(self.emit_expr(e), e));
            let end_s   = end.as_deref().map(|e| cast_idx(self.emit_expr(e), e));
            let dots = if *inclusive { "..=" } else { ".." };
            let range_s = match (start_s, end_s) {
                (Some(s), Some(e)) => format!("{s}{dots}{e}"),
                (Some(s), None)    => format!("{s}.."),
                (None,    Some(e)) => format!("{dots}{e}"),
                (None,    None)    => "..".to_string(),
            };
            return apply_owned_field(format!("{}[{}].to_vec()", obj_s, range_s));
        }
        // `k.buf[i]` on a buffer the multi-target CPU host routes: one element, read from the
        // backend when it holds the newer data, instead of the whole buffer.
        if !self.in_lhs_assign.get() {
            if let ExprKind::Field(kobj, kfield) = &obj.kind {
                if let ExprKind::Var(kvar) = &kobj.kind {
                    if let Some(decl) = self.routed_array_field_of(kvar, kfield) {
                        let idx_s = self.emit_expr(idx);
                        let at = format!("{kvar}.__at_{kfield}(({idx_s}) as usize)");
                        let res = if matches!(decl.qual, GpuQual::Surface) {
                            at
                        } else {
                            let host_ty = super::emit_kernel::kernel_host_element_type(&super::emit_kernel::array_inner_type(&decl.ty));
                            format!("({at} as {host_ty})")
                        };
                        return apply_owned_field(res);
                    }
                }
            }
        }
        // `memo.memory.placed[k]`: dict held by the struct behind an `'actor` field.
        if !self.in_lhs_assign.get() {
            if let Some((r, sub, Type::Dict(..))) = self.actor_subfield_collection(obj) {
                let guard = self.lock_field_read(&r);
                let key_ref = self.emit_dict_key_borrow(idx);
                let tail = if self.want_raw_dict_get.get() {
                    format!("__g.{}.get(__k).cloned()", sub)
                } else if let Some((mapped, needs_clone)) = project_field {
                    let clone_sfx = if needs_clone { ".clone()" } else { "" };
                    format!("__g.{}.get(__k).expect(\"dict key not found\").{}{}", sub, mapped, clone_sfx)
                } else {
                    format!("__g.{}.get(__k).cloned().expect(\"dict key not found\")", sub)
                };
                return format!("{{ let __k = {}; let __g = {}; {} }}", key_ref, guard, tail);
            }
        }
        // `field[k]` / `field[i]` on a collection behind an `'actor` field: index through the lock
        // (a place — `d[k].method()` / `d[k] += v` — is handled by the assignment/place paths).
        if !self.in_lhs_assign.get() {
            if let Some((r, coll_ty)) = self.actor_collection_field(obj) {
                let guard = self.lock_field_read(&r);
                if matches!(coll_ty, Type::Dict(..)) {
                    let key_ref = self.emit_dict_key_borrow(idx);
                    let tail = if self.want_raw_dict_get.get() {
                        "__g.get(__k).cloned()".to_string()
                    } else if let Some((mapped, needs_clone)) = project_field {
                        let clone_sfx = if needs_clone { ".clone()" } else { "" };
                        format!("__g.get(__k).expect(\"dict key not found\").{}{}", mapped, clone_sfx)
                    } else {
                        "__g.get(__k).cloned().expect(\"dict key not found\")".to_string()
                    };
                    return format!("{{ let __k = {}; let __g = {}; {} }}", key_ref, guard, tail);
                }
                let idx_s = self.emit_expr(idx);
                if let Some((mapped, needs_clone)) = project_field {
                    let clone_sfx = if needs_clone { ".clone()" } else { "" };
                    return format!("{{ let __i = ({}) as usize; let __g = {}; __g[__i].{}{} }}", idx_s, guard, mapped, clone_sfx);
                }
                return format!("{{ let __i = ({}) as usize; let __g = {}; __g[__i].clone() }}", idx_s, guard);
            }
        }
        // Single-index string access: s[i] → the i-th character, as a one-char
        // string (boring has no separate `char` type -- comparisons like
        // `s[i] == "x"` and `s[i] != Q` expect a string back). Rust can't index
        // `str`/`Arc<str>` by usize at all (UTF-8 isn't O(1) per-byte), so this
        // goes through `.chars().nth(i)` instead.
        let is_str = match &obj.kind {
            ExprKind::Str(_) => true,
            ExprKind::Var(v) =>
                self.string_vars.contains(v.as_str())
                || matches!(self.local_type(v.as_str()), Some(crate::ast::Type::Str))
                || matches!(self.local_type(v.as_str()), Some(crate::ast::Type::Named(n)) if n == "string" || n == "str"),
            _ => false,
        };
        if is_str {
            let raw = self.emit_expr(idx);
            let idx_s = match &idx.kind {
                ExprKind::Int(_) | ExprKind::Var(_) | ExprKind::BinOp(..) | ExprKind::Field(..)
                | ExprKind::Call(..) | ExprKind::MethodCall(..) | ExprKind::GenericCall(..)
                | ExprKind::Cast(..) | ExprKind::UnaryOp(..) | ExprKind::Else(..) | ExprKind::If(..) | ExprKind::Match(..) =>
                    format!("({}) as usize", raw),
                _ => raw,
            };
            let str_ptr = self.str_ptr();
            // A plain immutable binding that's indexed elsewhere in the function too
            // has a `__strchars_<name>: Vec<char>` shadow (see `maybe_emit_str_index_cache`
            // / the param-prologue in `emit_fn`) -- O(1) lookup instead of `.chars().nth(idx)`,
            // which is O(idx) and turns a sequential scan into O(n^2).
            if let ExprKind::Var(v) = &obj.kind {
                if self.str_index_cache_vars.contains(v.as_str()) && self.immutable_local_vars.contains(v.as_str()) {
                    return apply_owned_field(format!(
                        "{str_ptr}::<str>::from(__strchars_{v}[{idx_s}].to_string().as_str())"
                    ));
                }
            }
            let obj_s = self.emit_expr(obj);
            return apply_owned_field(format!(
                "{str_ptr}::<str>::from({obj_s}.chars().nth({idx_s}).expect(\"string index out of bounds\").to_string().as_str())"
            ));
        }
        // When the index is an opaque collection index var (Option<usize> from
        // firstIndex/nextIndex), use the get_at(Option<usize>) trait method.
        if let ExprKind::Var(v) = &idx.kind {
            if self.index_vars.contains(v.as_str()) {
                return apply_owned_field(format!("{}.get_at({})", self.emit_expr(obj), v));
            }
        }
        // Dict vars (HashMap): use .get().cloned().unwrap() for bare access.
        // When wrapped in `else` (ExprKind::Else), that handler rebuilds the get
        // directly as .unwrap_or_else() to avoid a double-unwrap.
        //
        // `expr_is_dict` (not a plain `dict_vars`-only check) so an implicit
        // self-field bare identifier (`table[key]` inside a method body, with
        // no `self.` prefix) is recognized too, not just a tracked local dict
        // var — `self.emit_expr(obj)` resolves that case to `self.table` on its
        // own. Before this used `dict_vars.contains(obj_var)` alone, a bare
        // struct-field dict access fell through to the generic numeric-index
        // codegen below (an `as usize` cast + raw `[]` indexing), which doesn't
        // type-check against a `HashMap` key at all — see
        // docs/dict-index-optional-return-bug.md.
        //
        // When this index expression is itself a place expression (`in_lhs_assign`
        // — set by `emit_method_call_fallback` for `d[k].method()`, and by the
        // compound-assign codegen for `d[k] += ...`), `.get(k).cloned()` must NOT
        // be used: it hands back a throwaway clone, so a `def` (mutating) method
        // called on it silently mutates the clone and never touches the actual
        // map entry (the map read afterwards still shows the old value, even
        // though `boring run` and `cargo build` both succeed with no error).
        // `.get_mut(k)` yields the real place instead; the leading `*` turns the
        // `&mut V` into an lvalue so both `(*d.get_mut(k)...).method()` and
        // `(*d.get_mut(k)...) += rhs` compile.
        if (matches!(&obj.kind, ExprKind::Var(_))
            || matches!(&obj.kind, ExprKind::Field(_, f) if f == "value"))
            && self.expr_is_dict(obj)
        {
            let obj_s = self.emit_expr(obj);
            let key_ref = self.emit_dict_key_borrow(idx);
            if self.in_lhs_assign.get() {
                return format!("(*{}.get_mut({}).expect(\"dict key not found\"))", obj_s, key_ref);
            }
            // A bare dict-index tail flowing directly into an Optional-typed
            // return/let (`want_raw_dict_get`, set by emit_stmt.rs/emit_let.rs):
            // pass `.get(...).cloned()`'s own `Option<V>` through raw instead of
            // `.expect(...)`-panicking on a missing key and having the caller
            // wrap it in a redundant `Some(...)`.
            if self.want_raw_dict_get.get() {
                return format!("{}.get({}).cloned()", obj_s, key_ref);
            }
            if let Some((mapped, needs_clone)) = project_field {
                let clone_sfx = if needs_clone { ".clone()" } else { "" };
                let expr = format!("{}.get({}).expect(\"dict key not found\").{}{}", obj_s, key_ref, mapped, clone_sfx);
                return if mapped.contains(" as ") { format!("({})", expr) } else { expr };
            }
            return format!("{}.get({}).cloned().expect(\"dict key not found\")", obj_s, key_ref);
        }
        // obj.field[key] where field is a dict-type struct field (HashMap): use dict-style access.
        // `obj` here can be `self` (inside a method) OR any other local struct-typed
        // var (e.g. a loop-bound value like `for hat in hats: ... hat.field[key]`)
        // — `expr_is_dict`'s own `Field(obj, field_name)` arm already resolves the
        // struct type generically via `var_struct_types`/`var_struct_type` for a
        // non-self var, the same way `self_type`+`struct_fields` resolves it for
        // self, so delegate to it instead of duplicating a self-only lookup here.
        // Before this used a `v == "self"` gate, `local_var.dict_field[key]` fell
        // through to the generic numeric-index codegen below (an `as usize` cast +
        // raw `[]` indexing), which doesn't type-check against a `HashMap` key at
        // all — see docs/dict-index-optional-return-bug.md.
        if let ExprKind::Field(inner_obj, _field_name) = &obj.kind {
            if matches!(&inner_obj.kind, ExprKind::Var(_)) {
                let is_dict_field = self.expr_is_dict(obj);
                // Fallback for when the struct type couldn't be resolved: a
                // string-shaped index key only ever makes sense against a dict
                // (arrays require an integer index), so treat it as one too.
                let idx_is_string = match &idx.kind {
                    ExprKind::Var(v) => {
                        let vt = self.local_type(v.as_str());
                        matches!(vt, Some(crate::ast::Type::Str))
                        || matches!(vt, Some(crate::ast::Type::Named(n)) if n == "string" || n == "str")
                        || self.string_vars.contains(v.as_str())
                    }
                    ExprKind::Str(_) => true,
                    _ => false,
                };
                if is_dict_field || idx_is_string {
                    let obj_s2 = self.emit_expr(obj);
                    let key_ref = self.emit_dict_key_borrow(idx);
                    // Same throwaway-clone hazard as the plain dict-var case above.
                    if self.in_lhs_assign.get() {
                        return format!("(*{}.get_mut({}).expect(\"dict key not found\"))", obj_s2, key_ref);
                    }
                    // See the `want_raw_dict_get` branch above (plain dict-var case).
                    if self.want_raw_dict_get.get() {
                        return format!("{}.get({}).cloned()", obj_s2, key_ref);
                    }
                    if let Some((mapped, needs_clone)) = project_field {
                        let clone_sfx = if needs_clone { ".clone()" } else { "" };
                        let expr = format!("{}.get({}).expect(\"dict key not found\").{}{}", obj_s2, key_ref, mapped, clone_sfx);
                        return if mapped.contains(" as ") { format!("({})", expr) } else { expr };
                    }
                    return format!("{}.get({}).cloned().expect(\"dict key not found\")", obj_s2, key_ref);
                }
            }
        }
        // For string literal keys (HashMap), use the string key directly (Arc<str>: Deref<Target=str>)
        let idx_s = if matches!(&idx.kind, ExprKind::Str(_)) {
            format!("&{}", self.emit_expr_owned(idx))
        } else {
            // Rust requires usize for slice indexing; cast integer expressions.
            let raw = self.emit_expr(idx);
            match &idx.kind {
                ExprKind::Int(_) | ExprKind::Var(_) | ExprKind::BinOp(..) | ExprKind::Field(..)
                | ExprKind::Call(..) | ExprKind::MethodCall(..) | ExprKind::GenericCall(..)
                | ExprKind::Cast(..) | ExprKind::UnaryOp(..) | ExprKind::Else(..) | ExprKind::If(..) | ExprKind::Match(..)
                // Nested index read (`a[b[i]]`), also as the target of `a[b[i]] += v`.
                | ExprKind::Index(..) => format!("({}) as usize", raw),
                _ => raw,
            }
        };
        // Add .clone() so generic T values can be moved out of collections --
        // except when this index expression is itself an assignment target
        // (e.g. `mel[i] /= 4.0`, `arr[i] = v`): `.clone()` produces a temporary,
        // not an lvalue, so `arr[i].clone() /= 4.0` fails to compile (E0067).
        if self.in_lhs_assign.get() {
            format!("{}[{}]", self.emit_expr(obj), idx_s)
        } else if let Some((mapped, needs_clone)) = project_field {
            let clone_sfx = if needs_clone { ".clone()" } else { "" };
            let expr = format!("{}[{}].{}{}", self.emit_expr(obj), idx_s, mapped, clone_sfx);
            if mapped.contains(" as ") { format!("({})", expr) } else { expr }
        } else {
            format!("{}[{}].clone()", self.emit_expr(obj), idx_s)
        }
    }

    /// `l op r` — reference/identity equality (`===`, `is`/`is not`), string
    /// concatenation, numeric-width coercion, struct operator-method dispatch, and
    /// `Arc<str>` string-comparison wrapping, before falling back to a plain Rust
    /// binary expression. `expr` (the whole `BinOp` node, not just its parts) is
    /// needed by the string-concatenation case, which walks the full `+` chain.
    fn emit_expr_binop(&self, expr: &Expr, op: &BinOp, l: &Expr, r: &Expr) -> String {
        if let Some(code) = self.try_emit_fixed_binop(op, l, r) {
            return code;
        }
        // Reference equality ===
        if matches!(op, BinOp::RefEq) {
            let ls = self.emit_expr(l);
            let rs = self.emit_expr(r);
            let ptr_eq_fn = match self.config.threading {
                crate::transpiler::ThreadingMode::Multi  => "Arc::ptr_eq",
                crate::transpiler::ThreadingMode::Single => "Rc::ptr_eq",
            };
            return format!("{}(&{}, &{})", ptr_eq_fn, ls, rs);
        }
        // `Option<T> == nil` must not use `PartialEq` on `T`: Rust's
        // `Option<T> == None` still requires `T: PartialEq`.
        if matches!(op, BinOp::Eq | BinOp::NotEq) {
            let value = if matches!(r.kind, ExprKind::Nil) {
                Some(l)
            } else if matches!(l.kind, ExprKind::Nil) {
                Some(r)
            } else {
                None
            };
            if let Some(value) = value {
                // A dictionary subscript is an optional lookup when it is tested
                // against `nil`.  Keep ordinary `d[k]` reads on the deliberately
                // panicking path, but do not emit that read here: besides panicking
                // for the very case being tested, it produces `V == None` in Rust.
                // Using `HashMap::get` directly also avoids imposing Clone or
                // PartialEq on V (important for user struct/enum values).
                if let ExprKind::Index(dict, key) = &value.kind {
                    if self.expr_is_dict(dict) {
                        let dict_s = self.emit_expr(dict);
                        let key_ref = self.emit_dict_key_borrow(key);
                        let method = if matches!(op, BinOp::NotEq) { "is_some" } else { "is_none" };
                        return format!("{}.get({}).{}()", dict_s, key_ref, method);
                    }
                }
                let is_optional = matches!(&value.kind, ExprKind::Var(v)
                    if self.optional_vars.contains(v.as_str()))
                    || self.resolve_expr_type(value)
                        .is_some_and(|ty| matches!(ty.without_mut(), Type::Optional(_)));
                if is_optional {
                    let method = if matches!(op, BinOp::NotEq) { "is_some" } else { "is_none" };
                    return format!("{}.{}()", self.emit_expr(value), method);
                }
                if matches!(value.kind, ExprKind::Nil) {
                    return matches!(op, BinOp::Eq).to_string();
                }
            }
        }
        // `x is SomeType` / `x is not SomeType` — type/nil check
        if matches!(op, BinOp::Is | BinOp::IsNot) {
            let is_not = matches!(op, BinOp::IsNot);
            // `x is nil` / `x is not nil` — right side is Nil
            if matches!(r.kind, ExprKind::Nil) {
                // Check if left side is an optional variable
                // `.is_none()`/`.is_some()` (not `== None`) so payloads without
                // `PartialEq` — closure handles, `dyn` trait objects — work too.
                // A non-Var operand (`s.field is nil`) is classified by its resolved type.
                let is_optional = matches!(&l.kind, ExprKind::Var(v) if
                    self.optional_vars.contains(v.as_str()))
                    || (!matches!(l.kind, ExprKind::Nil)
                        && self.resolve_expr_type(l)
                            .is_some_and(|ty| matches!(ty.without_mut(), Type::Optional(_))));
                if is_optional {
                    let ls = self.emit_expr(l);
                    return if is_not {
                        format!("{}.is_some()", ls)
                    } else {
                        format!("{}.is_none()", ls)
                    };
                }
                // Left side is `None` literal — comparing nil to nil
                if matches!(l.kind, ExprKind::Nil) {
                    return if is_not { "false".to_string() } else { "true".to_string() };
                }
                // Non-optional value: `x is nil` is always false, `x is not nil` always true
                return if is_not { "true".to_string() } else { "false".to_string() };
            }
            // `x is y` — reference identity between Rc-wrapped struct variables
            if let (ExprKind::Var(lv), ExprKind::Var(rv)) = (&l.kind, &r.kind) {
                if self.rc_identity_vars.contains(lv.as_str())
                    && self.rc_identity_vars.contains(rv.as_str())
                {
                    return if is_not {
                        format!("(!Rc::ptr_eq(&{}, &{}))", lv, rv)
                    } else {
                        format!("(Rc::ptr_eq(&{}, &{}))", lv, rv)
                    };
                }
            }
            // `x is TypeName` — struct type check
            if let ExprKind::Var(type_name) = &r.kind {
                if self.struct_fields.contains_key(type_name.as_str()) {
                    let ls = self.emit_expr(l);
                    return if is_not {
                        format!("!matches!({}, {} {{ .. }})", ls, type_name)
                    } else {
                        format!("matches!({}, {} {{ .. }})", ls, type_name)
                    };
                }
                // Enum variant check — `x is EnumVariant` (unit variant)
                if let Some(enum_name) = self.enum_variants.get(type_name.as_str()) {
                    let ls = self.emit_expr(l);
                    let qualified = format!("{}::{}", enum_name, type_name);
                    return if is_not {
                        format!("!matches!({}, {})", ls, qualified)
                    } else {
                        format!("matches!({}, {})", ls, qualified)
                    };
                }
            }
        }
        // String concatenation: if either side is a string expression, emit as Arc::<str>::from(format!(...))
        // This handles: string literal, string interp, known string vars, and nested string +.
        if matches!(op, BinOp::Add) && (self.is_string_expr(l) || self.is_string_expr(r)) {
            // Flatten the whole chain into a single format! call.
            let mut parts: Vec<String> = Vec::new();
            self.collect_string_parts(expr, &mut parts);
            let fmt = parts.iter().map(|_| "{}").collect::<Vec<_>>().join("");
            return format!("{}::<str>::from(format!(\"{}\", {}))", self.str_ptr(), fmt, parts.join(", "));
        }
        // Array concatenation `a + b`: Rust's `Vec` has no `Add`, and a `[T]` parameter is a
        // `&Vec<T>`. Build a fresh Vec from both slices (works for owned and borrowed operands).
        if matches!(op, BinOp::Add) {
            let is_arr = |e: &Expr| matches!(&e.kind, ExprKind::Array(_))
                || matches!(self.resolve_expr_type(e), Some(Type::Array(_)));
            let lit = |e: &Expr| matches!(&e.kind, ExprKind::Array(_));
            if (is_arr(l) && is_arr(r)) || lit(l) || lit(r) {
                return format!("[({}).as_slice(), ({}).as_slice()].concat()", self.emit_expr(l), self.emit_expr(r));
            }
        }
        // Integer overflow: `boring run`'s interpreter wraps on `+`/`*` overflow
        // (two's-complement wraparound, via explicit `wrapping_add`/`wrapping_mul`
        // per integer type — see eval_expr.rs), and on `-` too but ONLY for signed
        // types (unsigned Sub deliberately raises a catchable underflow error
        // instead — see `is_signed_integer_rust_type`'s doc comment). Plain Rust
        // `+`/`-`/`*` is *checked* arithmetic in a debug build (panics on overflow
        // instead of wrapping), so emitting the infix operator here would diverge
        // from the interpreter outside release builds. Intercept before the
        // width-coercion and catch-all paths below emit a plain operator for this
        // case. `Div`/`Rem` are deliberately excluded — both backends already panic
        // identically on division by zero, so there's no divergence to fix there.
        if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul) {
            let wrap_on_sub_ok = |ty: &str| !matches!(op, BinOp::Sub) || is_signed_integer_rust_type(ty);
            if let Some(int_ty) = self.integer_binop_type(l, r).filter(|t| wrap_on_sub_ok(t)) {
                let wrap_method = match op {
                    BinOp::Add => "wrapping_add",
                    BinOp::Sub => "wrapping_sub",
                    BinOp::Mul => "wrapping_mul",
                    _ => unreachable!(),
                };
                // Cast to `int_ty` on any side whose type isn't *confirmed* to
                // already be exactly `int_ty` — not just the "known but
                // different width" case. Method-call syntax (`recv.wrapping_add`)
                // can't lean on Rust's usual literal/inference-driven defaulting
                // the way an infix `+` can: a receiver that's a bare untyped
                // int literal (`0.wrapping_sub(n)`) or an unannotated local
                // (`let mut sum = 0; sum = sum.wrapping_add(n)`) is otherwise
                // "ambiguous numeric type" (E0689) — rustc needs a method's
                // receiver type pinned down before it can even look the method
                // up, unlike operator-trait resolution. An explicit `as int_ty`
                // is always valid here (the checker already guarantees both
                // operands are compatible numeric types by the time we emit
                // this), and a same-type cast is a harmless no-op.
                let l_ty = self.get_expr_rust_type(l);
                let r_ty = self.get_expr_rust_type(r);
                let ls_raw = self.emit_expr(l);
                let rs_raw = self.emit_expr(r);
                let ls = if l_ty.as_deref() == Some(int_ty.as_str()) { ls_raw } else { format!("({} as {})", ls_raw, int_ty) };
                let rs = if r_ty.as_deref() == Some(int_ty.as_str()) { rs_raw } else { format!("({} as {})", rs_raw, int_ty) };
                return format!("{}.{}({})", ls, wrap_method, rs);
            }
        }
        // Numeric type coercion: when adding/subtracting/multiplying/comparing typed
        // numeric vars of different widths (i8 + i16, uint == int, etc.), cast both
        // to the wider type — Rust's `==`/`<`/etc. require identical operand types.
        // Also handle mixed float-literal/int-literal arithmetic: `7.5 % 2` → `7.5_f64 % 2_f64`.
        if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem
            | BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq) {
            let is_untyped_numeric_literal = |e: &Expr| match &e.kind {
                ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_) => true,
                ExprKind::UnaryOp(UnaryOp::Neg, inner) => matches!(inner.kind,
                    ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_)),
                _ => false,
            };
            let l_is_f16 = self.infer_float_width(l) == Some("f16");
            let r_is_f16 = self.infer_float_width(r) == Some("f16");
            if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem)
                && l_is_f16 != r_is_f16
                && is_untyped_numeric_literal(if l_is_f16 { r } else { l })
            {
                let half = |e: &Expr| format!("half::f16::from_f32(({}) as f32)", self.emit_expr(e));
                let ls = if l_is_f16 { self.emit_expr(l) } else { half(l) };
                let rs = if r_is_f16 { self.emit_expr(r) } else { half(r) };
                return fmt_binop(ls, op, rs);
            }
            // `half::f16` only implements comparisons against itself in Rust,
            // while Boring numeric comparisons allow the same mixed-width forms
            // as float32/float64. Compare through f64 when exactly one side is
            // half precision; arithmetic remains strict and width-preserving.
            let is_comparison = matches!(op,
                BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq);
            if is_comparison && l_is_f16 != r_is_f16 {
                let is_numeric = |e: &Expr| {
                    matches!(e.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_))
                        || self.resolve_expr_type(e).as_ref()
                            .and_then(Self::numeric_scalar_is_float).is_some()
                        || self.get_expr_rust_type(e).is_some()
                };
                if is_numeric(l) && is_numeric(r) {
                    let ls = self.emit_math_operand(l, "f64");
                    let rs = self.emit_math_operand(r, "f64");
                    return fmt_binop(ls, op, rs);
                }
            }
            let l_is_float_lit = matches!(l.kind, ExprKind::Float(_));
            let r_is_float_lit = matches!(r.kind, ExprKind::Float(_));
            let l_is_int_lit   = matches!(l.kind, ExprKind::Int(_));
            let r_is_int_lit   = matches!(r.kind, ExprKind::Int(_));
            if (l_is_float_lit && r_is_int_lit) || (l_is_int_lit && r_is_float_lit) {
                let ls_raw = self.emit_expr(l);
                let rs_raw = self.emit_expr(r);
                let ls = if l_is_int_lit { format!("{}_f64", ls_raw) } else { ls_raw };
                let rs = if r_is_int_lit { format!("{}_f64", rs_raw) } else { rs_raw };
                return fmt_binop(ls, op, rs);
            }
            // Bare int literal against a float-*typed* (non-literal) operand, e.g.
            // `1 < b` / `1 + b` where `b: float`. Rust's numeric-literal inference
            // unifies an untyped int literal with another integer type or with an
            // untyped float literal, but never across the int/float kind boundary —
            // so without this, `1 < b` emits as `(1 < b)` and rustc rejects it
            // ("can't compare {integer} with f64" / "cannot add f64 to {integer}").
            // Suffix the literal with the other side's concrete float type instead.
            if l_is_int_lit != r_is_int_lit {
                let other = if l_is_int_lit { r } else { l };
                if let Some(other_ty) = self.get_expr_rust_type(other) {
                    if other_ty == "f32" || other_ty == "f64" {
                        let ls_raw = self.emit_expr(l);
                        let rs_raw = self.emit_expr(r);
                        let ls = if l_is_int_lit { format!("{}_{}", ls_raw, other_ty) } else { ls_raw };
                        let rs = if r_is_int_lit { format!("{}_{}", rs_raw, other_ty) } else { rs_raw };
                        return fmt_binop(ls, op, rs);
                    }
                }
            }
            if let Some((l_ty, r_ty)) = self.get_numeric_types(l, r) {
                if l_ty != r_ty {
                    let wider = wider_numeric_type(&l_ty, &r_ty);
                    let ls_raw = self.emit_expr(l);
                    let rs_raw = self.emit_expr(r);
                    let ls = if l_ty != wider { format!("({} as {})", ls_raw, wider) } else { ls_raw };
                    let rs = if r_ty != wider { format!("({} as {})", rs_raw, wider) } else { rs_raw };
                    return fmt_binop(ls, op, rs);
                }
            }
        }
        // Struct operator method dispatch: `a + b` → `a.clone().add(b.clone())`
        // when the left operand's struct type has an operator method registered.
        let method_name = match op {
            BinOp::Add   => Some("add"),
            BinOp::Sub   => Some("sub"),
            BinOp::Mul   => Some("mul"),
            BinOp::Div   => Some("div"),
            BinOp::Rem   => Some("rem"),
            BinOp::Eq    => Some("eq"),
            BinOp::NotEq => Some("ne"),
            BinOp::Lt    => Some("lt"),
            BinOp::LtEq  => Some("le"),
            BinOp::Gt    => Some("gt"),
            BinOp::GtEq  => Some("ge"),
            _ => None,
        };
        if let Some(mname) = method_name {
            // Determine struct type from left operand.
            let struct_ty = if let ExprKind::Var(vname) = &l.kind {
                self.operand_struct_type(vname)
            } else {
                None
            };
            if let Some(sty) = struct_ty {
                let key = format!("{}::{}", sty, mname);
                if self.struct_operator_methods.contains(&key) {
                    // Managed `'owned` operands are lock cells: the receiver is a copy of the held
                    // value (never the shared handle, and read through the held guard so the
                    // method re-locking its rhs can't deadlock), the rhs an independent wrapper.
                    let ls = match &l.kind {
                        ExprKind::Var(v) if self.managed_owned_var_src(v).is_some() => {
                            return {
                                let recv = format!("{}.clone()", self.managed_owned_var_src(v).unwrap());
                                let rs = self.managed_owned_var_copy(r)
                                    .unwrap_or_else(|| self.emit_expr(r));
                                format!("{}.{}({})", recv, mname, rs)
                            };
                        }
                        _ => self.emit_expr(l),
                    };
                    // Look up param types to decide if rhs needs Box::new() wrapping.
                    let param_types = self.struct_operator_param_types.get(&key).cloned();
                    let rs_raw = self.emit_expr(r);
                    let rs = if let Some(ptypes) = param_types {
                        if let Some(pty) = ptypes.first() {
                            if matches!(pty, Type::Qualified(_, q) if q.is_owned_or_new()) {
                                // Need to clone before boxing to avoid moving `rs_raw`
                                // when it's used multiple times (e.g. e3 == e3).
                                let clone_expr = if rs_raw.ends_with(".clone()") {
                                    rs_raw.clone()
                                } else {
                                    format!("{}.clone()", rs_raw)
                                };
                                // `r` may itself already be `'owned`/`'new` (e.g. `e3 == e3`
                                // where `e3: Expr'owned`) — same double-`Box::new(...)` bug
                                // as `emit_let_value`'s owned/new arm (see
                                // `expr_already_owned_repr`'s doc): don't wrap an already-
                                // boxed operand a second time, the cloned box is enough.
                                if self.expr_already_owned_repr(r) {
                                    clone_expr
                                } else if self.is_managed_owned_user(pty) {
                                    // In managed mode: wrap in Arc<Mutex<T>> or RefCell<T>.
                                    match self.config.threading {
                                        crate::transpiler::ThreadingMode::Multi =>
                                            format!("Arc::new(std::sync::Mutex::new({}))", clone_expr),
                                        crate::transpiler::ThreadingMode::Single =>
                                            format!("RefCell::new({})", clone_expr),
                                    }
                                } else {
                                    format!("Box::new({})", clone_expr)
                                }
                            } else {
                                rs_raw
                            }
                        } else {
                            rs_raw
                        }
                    } else {
                        rs_raw
                    };
                    return format!("{}.clone().{}({})", ls, mname, rs);
                }
            }
        }
        // Arc<str> equality: wrap any string literal in Arc::<str>::from(...) when
        // compared with a non-literal expression (which may be Arc<str>).
        // This ensures type compatibility without needing full type inference.
        if matches!(op, BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq) {
            let l_is_raw_lit = matches!(&l.kind, ExprKind::Str(_));
            let r_is_raw_lit = matches!(&r.kind, ExprKind::Str(_));
            // is_arc_str: non-literal side is known Arc<str>; literals alone don't count.
            let l_is_arc_str = !l_is_raw_lit && self.is_string_expr(l);
            let r_is_arc_str = !r_is_raw_lit && self.is_string_expr(r);
            // Check if either side is a &str (str-ref) typed variable — skip wrapping.
            let l_is_str_ref = matches!(&l.kind, ExprKind::Var(v)
                if self.local_type(v.as_str()).map(Self::is_str_ref_type).unwrap_or(false));
            let r_is_str_ref = matches!(&r.kind, ExprKind::Var(v)
                if self.local_type(v.as_str()).map(Self::is_str_ref_type).unwrap_or(false));
            // Wrap into Arc<str> when any side is a string literal or known Arc<str>,
            // unless a side is a &str variable (which rejects Arc<str> comparisons).
            let should_wrap = !l_is_str_ref && !r_is_str_ref
                && (l_is_raw_lit || r_is_raw_lit || l_is_arc_str || r_is_arc_str);
            if should_wrap {
                let ls_expr = self.emit_expr(l);
                let rs_expr = self.emit_expr(r);
                // For ordering ops: use &str deref so PartialOrd<str> kicks in.
                let ord_op = match op {
                    BinOp::Lt    => Some("< std::cmp::Ordering::Equal"),
                    BinOp::LtEq  => Some("!= std::cmp::Ordering::Greater"),
                    BinOp::Gt    => Some("> std::cmp::Ordering::Equal"),
                    BinOp::GtEq  => Some("!= std::cmp::Ordering::Less"),
                    _ => None,
                };
                if let Some(ord) = ord_op {
                    let l_deref = if l_is_raw_lit {
                        if let ExprKind::Str(s) = &l.kind { format!("\"{}\"", escape_str(s)) }
                        else { ls_expr.clone() }
                    } else { format!("(&*{})", ls_expr) };
                    let r_deref = if r_is_raw_lit {
                        if let ExprKind::Str(s) = &r.kind { format!("\"{}\"", escape_str(s)) }
                        else { rs_expr.clone() }
                    } else { format!("(&*{})", rs_expr) };
                    return format!("({}.cmp({}) {})", l_deref, r_deref, ord);
                }
                // For Eq/NotEq: wrap literals in Rc/Arc::<str>::from(...) for type compat.
                let ls = if l_is_raw_lit {
                    if let ExprKind::Str(s) = &l.kind {
                        self.str_from(&escape_str(s))
                    } else { ls_expr.clone() }
                } else { ls_expr };
                let rs = if r_is_raw_lit {
                    if let ExprKind::Str(s) = &r.kind {
                        self.str_from(&escape_str(s))
                    } else { rs_expr.clone() }
                } else { rs_expr };
                // A ref-bound pattern variable (`&Arc<str>`) against an owned string: compare
                // through the reference.
                let ref_bound_bare = |e: &Expr, s: &str| matches!(&e.kind, ExprKind::Var(v)
                    if self.ref_bound_vars.contains(v.as_str()) && s == v.as_str()
                        && self.var_types.get(v.as_str()).is_some_and(|t| !Self::is_copy_type(t)));
                let (lb, rb) = (ref_bound_bare(l, &ls), ref_bound_bare(r, &rs));
                let ls = if lb && !rb && !self.is_borrowed_param_expr(r) { format!("(*{})", ls) } else { ls };
                let rs = if rb && !lb && !self.is_borrowed_param_expr(l) { format!("(*{})", rs) } else { rs };
                return fmt_binop(ls, op, rs);
            }
        }
        let ls = self.emit_expr(l);
        let rs = self.emit_expr(r);
        // A parameter passed as `&T` (inferred auto-borrow, or a written `T&`) compared with a
        // value: `&T == T` has no `PartialEq` impl, so compare through the reference. Both sides
        // references (`a == b`) compare as is.
        if matches!(op, BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq) {
            // A pattern variable bound by reference (`ref_bound_vars`) is a `&T` as well.
            let ref_bound = |e: &Expr| matches!(&e.kind, ExprKind::Var(v) if self.ref_bound_vars.contains(v.as_str()));
            let (l_ref, r_ref) = (self.is_borrowed_param_expr(l), self.is_borrowed_param_expr(r));
            // A ref-bound pattern variable compared with a plain value (`s == "big"` where `s`
            // is `&Arc<str>`): compare through the reference as well.
            // Only for a binding of known non-`Copy` type: a `Copy` payload matched out of a
            // dereferenced place (`match *rc`) is ref-registered but bound by value.
            let ref_non_copy = |e: &Expr| ref_bound(e) && matches!(&e.kind, ExprKind::Var(v)
                if self.var_types.get(v.as_str()).is_some_and(|t| !Self::is_copy_type(t)));
            let (l_ref, r_ref) = if !l_ref && !r_ref && ref_non_copy(l) != ref_non_copy(r) {
                (ref_non_copy(l), ref_non_copy(r))
            } else {
                (l_ref, r_ref)
            };
            if l_ref != r_ref && !(l_ref && ref_bound(r)) && !(r_ref && ref_bound(l)) {
                let ls = if l_ref { format!("(*{})", ls) } else { ls };
                let rs = if r_ref { format!("(*{})", rs) } else { rs };
                return fmt_binop(ls, op, rs);
            }
        }
        fmt_binop(ls, op, rs)
    }

    /// The Rust integer type of `e` when statically known: a typed local or field (explicit
    /// `self.f` or bare), an explicit cast, or a collection `len()` (`usize` — `emitted` is the
    /// expression's own text, used to tell it from a string `len()`, which is `isize`).
    pub(crate) fn compound_int_rust_type(&self, e: &Expr, emitted: Option<&str>) -> Option<String> {
        if let ExprKind::MethodCall(_, m, a) = &e.kind {
            if m == "len" && a.is_empty() && emitted.is_some_and(|t| t.ends_with(".len() as usize")) {
                return Some("usize".to_string());
            }
        }
        let ty = self.resolve_expr_type(e).or_else(|| self.resolve_self_field_type(e))?;
        let rust = match ty.without_mut() {
            Type::Named(n) => normalize_type_name(n, self.use_rc_str()),
            other => self.emit_type(other),
        };
        if is_integer_rust_type(&rust) { Some(rust) } else { None }
    }

    /// `v`, a parameter of the current function emitted as a plain Rust reference (`&T` /
    /// `&mut T`): a written `T&`/`mut T&`, or a bare struct/enum/collection parameter the
    /// qualifier inference borrowed.
    fn is_borrowed_param_expr(&self, e: &Expr) -> bool {
        let ExprKind::Var(v) = &e.kind else { return false };
        let Some(ty) = self.fn_current_params.get(v.as_str()) else { return false };
        if matches!(ty.without_mut(), Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut)) {
            return true;
        }
        !matches!(ty.without_mut(), Type::Qualified(..) | Type::Optional(_))
            && matches!(self.decided_qual(v), Some(OwnerQual::Borrow | OwnerQual::BorrowMut))
    }

    /// Emit `.value`/`.wait` on a JoinHandle whose inner Result (if any) needs its
    /// own error-propagation dance in a `throws` context — the throws-JoinHandle
    /// (`task ... throws`) and timeout-JoinHandle (`task_with_timeout`) cases.
    /// Both share the exact same three of four branches; they differ only in how
    /// a throws-context `wait` propagates the *inner* error once the outer
    /// JoinError itself is unwrapped:
    ///   - `use_error_mapping: true` (throws-JoinHandle): the inner error is a
    ///     `BoringError`, unrelated to the surrounding throws context's own error
    ///     type, so it needs an explicit `map_err` into a boxed error before a
    ///     double `?` can propagate both errors.
    ///   - `use_error_mapping: false` (timeout-JoinHandle): the inner error is
    ///     `Elapsed`, which already converts into the throws context's error type
    ///     (`Error.Expired`), so a single `?` on the inner Result is enough.
    ///
    /// `is_join_handle` only affects the `.value` case when neither of the above
    /// applies: `true` for a plain spawned `JoinHandle<T>` (always `.expect(...)`,
    /// no inner Result to propagate); `false` for an async-fn-param
    /// `impl Future<Output = T>` (no JoinError either, so a throws-context read
    /// can use a bare `?` directly).
    ///
    /// Centralizes dispatch that used to be re-implemented at each call site —
    /// a documented source of past regressions (double-wrap, optional dict-index).
    fn emit_task_await(&self, obj_s: &str, field: &str, is_throws_handle: bool, is_join_handle: bool, use_error_mapping: bool) -> String {
        let in_throws_ctx = self.in_throws || self.in_try_body;
        if field == "wait" {
            if is_throws_handle && in_throws_ctx {
                if use_error_mapping {
                    let p = self.str_ptr();
                    format!("{{ let _ = {obj_s}.await.map_err(|__e| Box::new(BoringError::String({p}::from(__e.to_string()))) as Box<dyn std::error::Error + Send + Sync>)??; }}")
                } else {
                    format!("{{ let _ = {obj_s}.await.expect(\"task panicked\")?; }}")
                }
            } else if is_throws_handle {
                format!("{{ let _ = {obj_s}.await.expect(\"task panicked\").expect(\"unhandled task error\"); }}")
            } else if in_throws_ctx {
                let p = self.str_ptr();
                format!("{{ {obj_s}.await.map_err(|__e| Box::new(BoringError::String({p}::from(__e.to_string()))) as Box<dyn std::error::Error + Send + Sync>)?; }}")
            } else {
                format!("{{ let _ = {obj_s}.await; }}")
            }
        } else {
            // .value
            if is_throws_handle {
                if in_throws_ctx {
                    format!("{obj_s}.await.expect(\"task panicked\")?")
                } else {
                    format!("{obj_s}.await.expect(\"task panicked\").expect(\"unhandled task error\")")
                }
            } else if is_join_handle {
                format!("{obj_s}.await.expect(\"task panicked\")")
            } else if in_throws_ctx {
                format!("{obj_s}.await?")
            } else {
                format!("{obj_s}.await.expect(\"task panicked\")")
            }
        }
    }

    /// Whether a spawned `task: expr` body is a call to a `throws` fn/method, i.e. the
    /// resulting JoinHandle wraps `Result<T, BoringError>`. Shared by the `let k = task: f()`
    /// tracking (`throws_join_handle_vars`) and the inline `(task: f()).value`/`.wait` path.
    pub(crate) fn spawned_expr_throws(&self, inner: &Expr) -> bool {
        match &inner.kind {
            ExprKind::Call(callee, _) => match &callee.kind {
                ExprKind::Var(fn_name) => self.fn_throws.contains(fn_name.as_str()),
                _ => false,
            },
            ExprKind::MethodCall(obj, method, _) => {
                // Same resolution as a plain method call: the receiver struct's own
                // method decides; a top-level `throws` fn only counts when the receiver
                // struct has no method of that name.
                let receiver_struct = self.resolve_expr_struct_type(obj)
                    .or_else(|| match &obj.kind {
                        ExprKind::Var(v) => self.var_struct_type.get(v.as_str()).cloned(),
                        _ => None,
                    });
                match &receiver_struct {
                    Some(sn) => {
                        let has_method = self.struct_method_names.get(sn)
                            .is_some_and(|ms| ms.contains(method.as_str()));
                        if has_method {
                            self.struct_method_throws.contains(&format!("{}::{}", sn, method))
                        } else {
                            self.fn_throws.contains(method.as_str())
                        }
                    }
                    None => self.fn_throws.contains(method.as_str()),
                }
            }
            _ => false,
        }
    }

    /// Emit `.value`/`.wait` on a bare future/JoinHandle reached only through a
    /// structural heuristic (an inline `(task ...).value`, or a loop variable never
    /// tracked in `task_vars`) rather than a known handle kind — always `.expect`s
    /// on `.value` and discards on `.wait`, regardless of `throws` context (there is
    /// no tracked inner-Result shape to propagate here). Shared by both heuristic
    /// call sites in `emit_expr_field`, which used to duplicate this verbatim.
    fn emit_plain_task_await(&self, obj_s: &str, field: &str) -> String {
        if field == "wait" {
            format!("{{ let _ = {obj_s}.await; }}")
        } else {
            format!("{obj_s}.await.expect(\"task panicked\")")
        }
    }

    /// `obj.field` — by far the largest single case in `emit_expr`: task/JoinHandle
    /// `.value`/`.wait`/`.done`, type-level access (`Counter.MAX`), getter/enum-getter
    /// dispatch, mutex/rwlock/managed-mode field reads, transient fields, module-path
    /// vs. instance-field disambiguation, and the general mapped-field fallback.
    fn emit_expr_field(&self, obj: &Expr, field: &String) -> String {
        if !self.in_ecs_query && is_ecs_resource_obj(obj) {
            let snake = camel_to_snake(field);
            let is_type = self.ecs_resource_info.get(field).map(|i| i.is_type).unwrap_or(true);
            return if is_type {
                format!("ecs.{}", snake)
            } else {
                format!("ecs.{}.0", snake)
            };
        }
        if let ExprKind::DotIdent(d) = &obj.kind {
            if d == "resource" && !self.in_ecs_query {
                self.push_error(
                    obj.line,
                    obj.col,
                    "`.resource` is only allowed inside ECS systems; use `ecs.resource` in regular functions".to_string(),
                );
                return "/* invalid .resource outside ECS system */".to_string();
            }
        }
        if self.in_ecs_query && matches!(&obj.kind, ExprKind::Var(v) if v == "ecs") {
            match field.as_str() {
                "commands" => return "commands".to_string(),
                "input" => return "input".to_string(),
                "time" => return "time".to_string(),
                "entity" => return "__entity".to_string(),
                _ => {}
            }
        }
        if self.in_ecs_query {
            if is_time_qualifier_obj(obj) {
                let snake = camel_to_snake(field);
                if matches!(snake.as_str(), "delta" | "delta_secs") {
                    return "(time.delta_secs() as f64)".to_string();
                } else if matches!(snake.as_str(), "elapsed" | "elapsed_secs" | "elapsed_secs_f64") {
                    return "(time.elapsed_secs_f64())".to_string();
                }
            }
            if is_resource_qualifier_obj(obj) {
                let snake = camel_to_snake(field);
                let camel = snake_to_camel(&snake);
                let param_name = if self.known_local_vars.contains(field.as_str()) {
                    field.clone()
                } else if self.known_local_vars.contains(&snake) {
                    snake.clone()
                } else if self.known_local_vars.contains(&camel) {
                    camel.clone()
                } else if let Some(info) = self.ecs_resource_info.get(field) {
                    info.param_name.clone()
                } else {
                    format!("res_{}", snake)
                };

                let is_type = self.ecs_resource_info.get(field).map(|i| i.is_type).unwrap_or(true);
                return if is_type {
                    param_name
                } else {
                    format!("{}.0", param_name)
                };
            }
            if matches!(field.as_str(), "x" | "y" | "z") {
                let is_transform = self.resolve_struct_name(obj)
                    .map(|sn| sn == "Transform")
                    .unwrap_or(false)
                    || matches!(&obj.kind, ExprKind::Var(v) if v == "transform" || v.ends_with("_transform"));
                if is_transform {
                    let base = self.emit_expr(obj);
                    return format!("{}.translation.{}", base, field);
                }
            }
        }
        if let Some(code) = self.try_emit_fixed_field(obj, field) {
            return code;
        }
        // `screen.clipboard` (simd): read lazily through `Screen::clipboard()`, not a per-frame field.
        if self.config.is_simd_target
            && field == "clipboard"
            && matches!(&obj.kind, ExprKind::Var(v) if v == "screen")
        {
            return "screen.clipboard()".to_string();
        }
        if let Some(code) = self.try_emit_string_prop(obj, field) {
            return code;
        }
        // `field.length` on a collection behind an `'actor` field, and the whole-field read itself.
        if !self.in_lhs_assign.get() {
            if matches!(field.as_str(), "length" | "count") {
                if let Some((r, _)) = self.actor_collection_field(obj) {
                    return format!("({}.len() as isize)", self.lock_field_read(&r));
                }
            }
            let whole = Expr { kind: ExprKind::Field(Box::new(obj.clone()), field.clone()), ..obj.clone() };
            if let Some((r, _)) = self.actor_collection_field(&whole) {
                return format!("{}.clone()", self.lock_field_read(&r));
            }
        }
        if let Some(value_access) = self.state_slot_value_expr(obj, field) {
            return self.emit_expr(&value_access);
        }
        // `st.cell.member` (`st.log.length`): resolve `member` against the cell's content.
        // `st.cell.value` is the explicit spelling of the `Slot`'s own field: leave it.
        if field != "value" {
            if let Some(value_receiver) = self.state_slot_receiver_value(obj) {
                return self.emit_expr_field(&value_receiver, field);
            }
        }
        // `.pointee` — explicit dereference for opaque/external Rust values (e.g.
        // Bevy's `Single<T>`, `Mut<T>`) that implement `Deref`/`DerefMut` but are
        // not structs Boring itself manages. Pure syntactic pass-through:
        // `expr.pointee` emits Rust's `*expr` verbatim, in both read position
        // (`let x = expr.pointee`) and assignment-target position
        // (`expr.pointee = value`, handled by emit_expr_assign's fallback, which
        // calls back into emit_expr → here) — no interaction with Boring's own
        // ownership/mut-type-modifier system. A real struct field literally named
        // `pointee` still takes priority, so this only fires when the receiver's
        // type is unknown to Boring's checker (i.e. an opaque external type).
        if field == "pointee" {
            let has_real_field = self.resolve_expr_struct_type(obj)
                .map(|ty| self.struct_fields.get(ty.as_str())
                    .map(|fields| fields.iter().any(|(fname, _)| fname == "pointee"))
                    .unwrap_or(false))
                .unwrap_or(false);
            // Under `--ecs boring`, a component/resource system parameter (or `self`) is
            // ALWAYS bound to a plain owned local (`emit_boring_ecs_fn` fetches it from the
            // World by value — never a real Rust reference, unlike Bevy's `Query<&mut T>` /
            // `Mut<T>`/`Single<T>` guards, which really do need `.pointee`'s `*expr` to
            // reassign). Source written against the Bevy shape (e.g. `mut Text2d text2d`
            // reassigned wholesale as `text2d.pointee = Text2d.new(...)`, the same `.pointee`
            // convention `TextRef` above exists for) hits a real E0614 "cannot be
            // dereferenced" under the Boring backend without this — found via
            // scratch-boring's own port. `TextRef.pointee` itself is unaffected (it's a
            // real field, `has_real_field` is already true for it, this check is never
            // reached).
            let is_boring_ecs_owned_local = self.in_ecs_query
                && self.config.ecs_backend == EcsBackend::Boring
                && matches!(&obj.kind, ExprKind::Var(v) if v == "self_" || v == "self"
                    || (self.known_local_vars.contains(v.as_str()) && self.var_struct_types.contains_key(v.as_str())));
            if !has_real_field && !is_boring_ecs_owned_local {
                let obj_s = self.emit_expr(obj);
                return format!("*{}", obj_s);
            }
            if !has_real_field && is_boring_ecs_owned_local {
                return self.emit_expr(obj);
            }
        }
        // GPU targets only (see emit_kernel.rs): reading a `'unified`/`'global`
        // array field on a tracked kernel variable reads back the GPU buffer
        // instead of a plain (host-uninitialized) field access.
        if let Some(code) = self.try_emit_kernel_field_read(obj, field) {
            return code;
        }
        // `c.value.field` / `self.field.value.field2` — `'observed`'s `.value` escape
        // hatch, field-read position. See `try_emit_observed_value_field_read`'s doc
        // (emit_methods.rs) for why this can't just fall through to the plain field
        // emission below for an `'actor'observed`/`'guard'observed` base.
        if let Some(code) = self.try_emit_observed_value_field_read(obj, field) {
            return code;
        }
        // Special case: `(task expr).value` / `(task expr).wait` where the task body
        // captures non-Arc local variables.  We cannot safely `tokio::spawn(async move {})`
        // because that would move the variable — leaving the outer scope without it.
        // Solution: inline the async call instead of spawning.
        if field == "value" || field == "wait" {
            if let ExprKind::Task(inner_e) = &obj.kind {
                let captured = collect_var_names(inner_e);
                let has_non_arc_captures = captured.iter().any(|v| {
                    self.known_local_vars.contains(v.as_str())
                        && !self.arc_vars.contains(v.as_str())
                        && !self.string_arc_vars.contains(v.as_str())
                        && !self.weak_vars.contains(v.as_str())
                });
                if has_non_arc_captures {
                    // Inline: emit the inner expression (method call already gets .await
                    // appended by emit_expr for async methods).
                    let inner_s = self.emit_expr(inner_e);
                    return if field == "wait" {
                        format!("{{ let _ = {}; }}", inner_s)
                    } else {
                        inner_s
                    };
                }
            }
        }
        // Type-level access: `Counter.MAX` → `Counter::MAX`, `Counter.count` → `Counter::count()`
        if let ExprKind::Var(type_name) = &obj.kind {
            // A top-level `let` constant (`PADDLE_SIZE`, `WALL_COLOR`) is a VALUE, never a
            // type -- even though Boring constants conventionally use UPPER_SNAKE_CASE and
            // would otherwise trip the uppercase-heuristic branch below. `.field` on one of
            // these (`PADDLE_SIZE.x`) is a genuine instance field access, not a type-level
            // path lookup: it must fall through to the plain `obj.field` emission further
            // down, not return `PADDLE_SIZE::x` (invalid Rust -- there is no such associated
            // item). See `top_level_let_external_call`'s doc for the promotion this pairs
            // with -- a `let` promoted that way is exactly the shape that needs this.
            let is_top_level_let_value = self.user_top_level_names.contains(type_name.as_str());
            if !is_top_level_let_value && type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                let key = format!("{}::{}", type_name, field);
                if self.struct_type_var_names.contains(&key) {
                    // type let (scalar) → associated const (UPPER_CASE in Rust)
                    return format!("{}::{}", type_name, field.to_uppercase());
                }
                if self.struct_type_static_var_names.contains(&key) {
                    // type let (non-scalar) → implicitly 'static — module-level
                    // LazyLock static, mangled `{STRUCT}_{FIELD}` (see emit_struct.rs's
                    // "Module-level statics" loop); read as a bare reference, no lock.
                    return format!("&{}_{}", type_name.to_uppercase(), field.to_uppercase());
                }
                if self.struct_type_mut_var_names.contains(&key) {
                    // type var → module-level static Mutex: read via lock(), recover from
                    // poisoning. Mangled `{STRUCT}_{FIELD}`, same reasoning as above.
                    return format!("*{}_{}.lock().unwrap_or_else(|e| e.into_inner())", type_name.to_uppercase(), field.to_uppercase());
                }
                // Fieldless enum variant (no args): CalcError.DivByZero → CalcError::DivByZero
                if self.enum_variant_fields.contains_key(&key) {
                    return format!("{}::{}", type_name, field);
                }
                // Fallback for external PascalCase types (Ordering, Duration, etc.):
                // `Ordering.SeqCst` → `Ordering::SeqCst`
                if !self.known_local_vars.contains(type_name.as_str()) {
                    return format!("{}::{}", type_name, field);
                }
            }
            // oneshot rx.value → rx.await.unwrap() (receive the single value)
            if field == "value" && self.oneshot_receivers.contains(type_name.as_str()) {
                return if self.in_throws || self.in_try_body {
                    format!("{}.await?", type_name)
                } else {
                    format!("{}.await.unwrap()", type_name)
                };
            }
            // watch rx.value → current value without waiting
            if field == "value" && self.watch_receivers.contains(type_name.as_str()) {
                return format!("{}.borrow().clone()", type_name);
            }
            // future.value / future.wait on a spawned JoinHandle or async param.
            //
            // Three cases:
            //  (a) throws JoinHandle  — JoinHandle<Result<T,BoringError>>
            //      throws ctx : f.await.unwrap()?      — unwrap JoinError, propagate inner
            //      plain ctx  : f.await.unwrap().unwrap()  — panic on inner error
            //  (b) plain JoinHandle   — JoinHandle<T>
            //      always     : f.await.unwrap()       — just unwrap JoinError
            //  (c) async fn param     — impl Future<Output=T> (or Result<T,_>)
            //      throws ctx + value : f.await?
            //      otherwise          : f.await.unwrap()
            if field == "done" && self.task_vars.contains(type_name.as_str()) {
                return format!(
                    "tokio::time::timeout(std::time::Duration::ZERO, {}).await.is_ok()",
                    type_name
                );
            }
            if (field == "value" || field == "wait") && self.task_vars.contains(type_name.as_str()) {
                let is_throws_handle = self.throws_join_handle_vars.contains(type_name.as_str());
                let is_join_handle   = self.join_handle_vars.contains(type_name.as_str());
                return self.emit_task_await(type_name, field, is_throws_handle, is_join_handle, true);
            }
        }
        // Fuse `arr[idx].field` (and `dict[key].field`) reads so we project `.field`
        // directly out of the indexed place and clone only the field, rather than
        // cloning the entire element struct first (`arr[idx].clone().field`).
        // Not when the element is itself a lock handle (`'actor`/`'guard`, or a managed-mode
        // `'owned` user type): `resolve_lock_field_ref` below must take the lock on the indexed
        // place first — projecting `.field` straight out of `Arc<Mutex<T>>` does not compile.
        if !self.in_lhs_assign.get() && !self.index_elem_is_lock_handle(obj) {
            if let ExprKind::Index(arr, idx) = &obj.kind {
                let struct_fields_opt = self.resolve_expr_struct_type(obj)
                    .and_then(|sn| self.struct_fields.get(sn.as_str()));
                let is_user_field = struct_fields_opt
                    .map(|fields| fields.iter().any(|(fname, _)| fname == field))
                    .unwrap_or(false);
                if field != "done" || is_user_field {
                    let field_decl = struct_fields_opt
                        .and_then(|fields| fields.iter().find(|(name, _)| name == field));
                    let is_resident = field_decl
                        .is_some_and(|(_, ty)| ty.without_mut().gpu_resident_qual().is_some());
                    let is_copy = field_decl
                        .is_some_and(|(_, ty)| Self::is_copy_type(ty.without_mut()));
                    let mapped = if is_user_field { field.as_str() } else { map_field(field) };
                    let is_builtin_prop = mapped != field.as_str();
                    let needs_clone = !is_resident && !is_builtin_prop && !is_copy;
                    let saved_raw = self.want_raw_dict_get.replace(false);
                    let res = self.emit_expr_index_inner(arr, idx, Some((mapped, needs_clone)));
                    self.want_raw_dict_get.set(saved_raw);
                    return res;
                }
            }
        }
        // Project a resident field directly out of an indexed element instead of first
        // cloning the complete struct (`arr[i].clone().field`).  The resident-field
        // consumer clones the `BoringKernelArg` handle itself, so cloning unrelated host
        // fields in the element is both unnecessary and potentially very expensive.
        let obj_s = if matches!(&obj.kind, ExprKind::Index(..) | ExprKind::LabeledIndex(..))
            && self.resolve_expr_struct_type(obj)
                .and_then(|sn| self.struct_fields.get(sn.as_str()))
                .and_then(|fields| fields.iter().find(|(name, _)| name == field))
                .is_some_and(|(_, ty)| ty.without_mut().gpu_resident_qual().is_some())
        {
            let old = self.in_lhs_assign.replace(true);
            let rendered = self.emit_expr(obj);
            self.in_lhs_assign.set(old);
            rendered
        } else {
            self.emit_expr(obj)
        };
        // `.value` / `.wait` on a JoinHandle → `.await.unwrap()`.
        // Covers inline task expressions `(task ...).value` and loop vars `future.wait`
        // that aren't tracked in task_vars.
        // Future.done() — non-blocking poll: true if the JoinHandle is finished.
        if field == "done" {
            // Use try_join with zero timeout as a non-blocking poll.
            return format!(
                "tokio::time::timeout(std::time::Duration::ZERO, {}).await.is_ok()",
                obj_s
            );
        }
        if field == "value" || field == "wait" {
            // TaskWithTimeout: always a throws JoinHandle (wraps Result<T, Elapsed>).
            // Needs .await.unwrap()? in throws context to propagate Error.Expired,
            // or .await.unwrap().unwrap() otherwise (panics on Elapsed).
            if matches!(&obj.kind, ExprKind::TaskWithTimeout(..)) {
                return self.emit_task_await(&obj_s, field, true, false, false);
            }

            let is_future = matches!(&obj.kind, ExprKind::Task(_))
                || obj_s.contains("tokio::spawn")
                || obj_s.contains("async move");
            if is_future {
                // Inline `(task: f()).value`/`.wait` on a `throws` body: same handling as a
                // named throws handle (propagate under `throws`/`try`, else `.expect`).
                if let ExprKind::Task(inner) = &obj.kind {
                    if self.spawned_expr_throws(inner) {
                        return self.emit_task_await(&obj_s, field, true, true, true);
                    }
                }
                return self.emit_plain_task_await(&obj_s, field);
            }
            // Loop variable holding a JoinHandle: only treat as future if the var is
            // explicitly in task_vars (declared with a task expression).
            // Using var_struct_types, var_types, or struct_fields to distinguish
            // struct field access from JoinHandle avoids false positives on plain
            // structs with a "value" field (e.g. LetStmt, ReturnStmt, pair tuples).
            if let ExprKind::Var(v) = &obj.kind {
                let is_known_struct = self.is_struct_local(v)
                    || self.struct_fields.contains_key(v.as_str())
                    || self.local_type(v.as_str()).map(|t| {
                        if let Type::Named(tn) = t { self.struct_fields.contains_key(tn.as_str()) } else { false }
                    }).unwrap_or(false);
                let is_task = self.task_vars.contains(v.as_str());
                if is_task
                    && v != "self"
                    && !self.is_mutex_local(v.as_str())
                    && !is_known_struct
                {
                    return self.emit_plain_task_await(&obj_s, field);
                }
            }
        }
        // Check if this field access is a getter property (req method with no params).
        // (a) `self.field` where `self` is the current struct instance and `field` is a getter.
        // (b) `var.field` where `var` is any variable, and `field` is registered as a getter
        //     in any struct — cross-struct fallback for `let t = Temperature(); t.fahrenheit`.
        // Both guards require obj to be a plain Var (not a chained field access like `self.text`)
        // to avoid incorrectly treating built-in properties (`.length` on strings/arrays).
        let is_getter = if let ExprKind::Var(v) = &obj.kind {
            if v == "self" {
                self.self_type.as_deref()
                    .map(|t| self.struct_getters.contains(&format!("{}::{}", t, field)))
                    .unwrap_or(false)
            } else {
                let from_struct = self.local_struct(v).as_ref()
                    .map(|type_name| self.struct_getters.contains(&format!("{}::{}", type_name, field)))
                    .unwrap_or(false);
                let from_enum = if !from_struct {
                    if let Some(Type::Named(type_name)) = self.local_type(v.as_str()) {
                        self.struct_getters.contains(&format!("{}::{}", type_name, field))
                    } else { false }
                } else { false };
                from_struct || from_enum
            }
        } else {
            false
        };
        // Enum field accessors return Option<T> — unwrap at callsite with a clear message.
        let is_enum_field_getter = if let ExprKind::Var(v) = &obj.kind {
            let type_name = if v == "self" {
                self.self_type.clone()
            } else {
                self.local_type(v.as_str()).and_then(|t| {
                    if let Type::Named(n) = t { Some(n.clone()) } else { None }
                })
            };
            type_name.map(|t| self.enum_field_getters.contains(&format!("{}::{}", t, field)))
                .unwrap_or(false)
        } else {
            false
        };
        if is_enum_field_getter {
            return format!("{}.{}().expect(\"field '{}' not available in this variant\")", obj_s, field, field);
        }
        if is_getter {
            return format!("{}.{}()", obj_s, field);
        }
        // Mutex var access: w.field → w.lock().await.field (multi) or w.borrow().field (single)
        if let ExprKind::Var(v) = &obj.kind {
            if self.is_mutex_local(v.as_str()) || self.var_mutex_task_types.contains(v.as_str()) {
                let access = self.mutex_var_read(v, v);
                // If the field is itself an Rc/Arc<RefCell/Mutex<T>> (actor/guard),
                // we must clone it to avoid moving out of the borrow/lock guard.
                let tracked_struct = self.local_struct(v);
                let field_is_shared = self.local_type(v.as_str())
                        .and_then(|t| match t { Type::Named(n) => Some(n.as_str()), Type::Qualified(inner, _) => if let Type::Named(n) = inner.as_ref() { Some(n.as_str()) } else { None }, _ => None })
                        .or(tracked_struct.as_deref())
                        .and_then(|tname| self.struct_fields.get(tname))
                        .and_then(|fields| fields.iter().find(|(fname, _)| fname == field))
                        .map(|(_, fty)| Self::is_arc_qualified(fty) || Self::is_rc_qualified(fty))
                        .unwrap_or(false);
                if field_is_shared {
                    return match self.config.threading {
                        crate::transpiler::ThreadingMode::Single =>
                            format!("Rc::clone(&{}.{})", access, field),
                        crate::transpiler::ThreadingMode::Multi =>
                            format!("Arc::clone(&{}.{})", access, field),
                    };
                }
                // Builtin pseudo-fields (`.length`/`.count`/`.isEmpty`) need the same
                // `map_field` remap the non-mutex path applies further down (`arr.length`
                // → `arr.len() as isize`) — this branch used to emit the Boring field
                // name verbatim, so `mutex_var.length` produced invalid Rust
                // (`MutexGuard<Vec<T>>` has no `length` field; confirmed via
                // examples/tokio.br's `all_users.length` on an `'actor'task` array).
                let mapped = map_field(field);
                let result = format!("{}.{}", access, mapped);
                // A by-value scalar/string read is scoped so its guard is gone before the rest of
                // the expression runs (`t.a + t.b` would otherwise hold two guards of one Mutex).
                if mapped == field && !self.in_lhs_assign.get() {
                    if let Some(fty) = self.var_mutex_field_type(v, field) {
                        if let Some(scoped) = Self::scoped_guard_read(&result, &fty) { return scoped; }
                    }
                }
                return if mapped.contains(" as ") { format!("({})", result) } else { result };
            }
            // RwLock var access: w.field → w.read().unwrap().field (multi) or w.borrow().field (single)
            if self.is_rwlock_local(v.as_str()) || self.var_rwlock_task_types.contains(v.as_str()) {
                let access = if self.var_rwlock_task_types.contains(v.as_str()) {
                    self.guard_task_read_access(v)
                } else {
                    self.guard_read_access(v)
                };
                return format!("{}.{}", access, field);
            }
            // Managed-mode mutex var (std::sync::Mutex, synchronous):
            // w.field → w.lock().unwrap().field
            // If the param has a shadow guard, use it directly (no re-locking).
            if let Some(shadow) = self.managed_param_shadows.get(v.as_str()) {
                return format!("{}.{}", shadow, field);
            }
            if self.managed_mutex_vars.contains(v.as_str()) {
                return format!("{}.lock().unwrap().{}", v, field);
            }
            // Managed-mode RefCell var (single-thread):
            // w.field → w.borrow().field
            if self.managed_refcell_vars.contains(v.as_str()) {
                return format!("{}.borrow().{}", v, field);
            }
        }
        // Field read *through* an `'actor`/`'guard` struct field (`bn.value`, `st.name.value`):
        // lock the handle, then project. A non-`Copy` result is cloned out of the guard unless the
        // read is itself a place (assignment target / method receiver).
        if let Some(r) = self.resolve_lock_field_ref(obj) {
            // A place (assignment target) needs the write guard (`borrow_mut` in single-thread).
            let access = if self.in_lhs_assign.get() { self.lock_field_write(&r) } else { self.lock_field_read(&r) };
            let sub_ty = self.lock_subfield_type(&r, field);
            let proj = format!("{}.{}", access, field);
            let needs_clone = !self.in_lhs_assign.get()
                && sub_ty.as_ref().is_some_and(|t| !t.is_copy());
            // Scope the read: the guard is dropped at the inner `;`, so an expression that reads
            // the same slot twice (`"{item.id}:{item.title}"`, `s.a + s.b`) never holds two guards
            // of one non-reentrant Mutex (hang) / a `borrow()` over a `borrow_mut()` (panic).
            if !self.in_lhs_assign.get() {
                if needs_clone && !sub_ty.as_ref().is_some_and(|t| matches!(t.without_mut(), Type::Str)) {
                    return format!("({{ let __a = {}.clone(); __a }})", proj);
                }
                if let Some(scoped) = sub_ty.as_ref().and_then(|t| Self::scoped_guard_read(&proj, t)) {
                    return scoped;
                }
            }
            return proj;
        }
        // Mutex struct field: self.worker.field → self.worker.lock().await.field (multi) / self.worker.borrow().field (single)
        if let ExprKind::Field(inner_obj, mutex_field) = &obj.kind {
            if let ExprKind::Var(v) = &inner_obj.kind {
                if v == "self" {
                    let key = self.self_type.as_deref()
                        .map(|t| format!("{}::{}", t, mutex_field));
                    if let Some(k) = key {
                        if self.struct_mutex_fields.contains(&k) || self.struct_mutex_task_fields.contains(&k) {
                            return format!("{}.{}", self.mutex_field_read(&k, &format!("self.{}", mutex_field)), field);
                        }
                    }
                }
            }
        }
        // Transient field read: self.field → self.field.get() (Cell) or self.field.borrow().clone() (RefCell)
        if obj_s == "self" {
            let key = self.self_type.as_deref()
                .map(|t| format!("{}::{}", t, field));
            if let Some(k) = key {
                if let Some((is_copy, _, _)) = self.transient_fields.get(&k) {
                    return if *is_copy {
                        format!("self.{}.get()", field)
                    } else {
                        format!("self.{}.borrow().clone()", field)
                    };
                }
            }
        }
        // Determine if the receiver is a module/type path (use `::`) or instance (use `.`).
        // A receiver is a path when:
        //   (a) it is an uppercase Var (type name like `Ordering`, `Duration`, `File`)
        //   (b) it is a lowercase Var NOT in known_local_vars and NOT `self`
        //       (e.g. `mpsc`, `tokio` — module names imported but not declared as locals)
        //   (c) the emitted receiver already contains `::` (cascaded path: `tokio::time`)
        // A top-level `let` constant is never a path receiver regardless of case (see the
        // matching guard in the "Type-level access" block above, near the top of this
        // function, for why `PADDLE_SIZE.x` must stay `.x`).
        let is_path_receiver = match &obj.kind {
            ExprKind::Var(v) => {
                // Implicit-self field: a bare identifier that resolves to the current
                // struct's own field (not a real local var) is an *instance* receiver,
                // never a module/type path — even though it's absent from
                // known_local_vars (this
                // used to fall into the `else` arm below and get treated as an
                // imported-module-style path receiver, mis-emitting `self.limbs.length`
                // as `self.limbs::length`). Mirrors the implicit-self resolution at the
                // top of `emit_expr`'s own `ExprKind::Var` arm.
                let is_implicit_self_field = !self.known_local_vars.contains(v.as_str())
                    && self.self_type.as_deref()
                        .and_then(|t| self.struct_fields.get(t))
                        .map(|fields| fields.iter().any(|(fname, _)| fname == v))
                        .unwrap_or(false);
                if v == "self" || self.user_top_level_names.contains(v.as_str()) || is_implicit_self_field { false }
                else if v.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) { true }
                else { !self.known_local_vars.contains(v.as_str()) }
            }
            // A field access on another field/call is a path only if the receiver is also
            // a plain path (contains `::` but is NOT a call result ending with `)`)
            // Only a `::` at bracket depth 0 counts: one nested inside a call's argument list
            // (`f(Arc::<str>::from(..)).field`) says nothing about the receiver being a path.
            _ => Self::has_top_level_path_sep(&obj_s) && !obj_s.ends_with(')'),
        };
        if is_path_receiver {
            return format!("{}::{}", obj_s, field);
        }
        // Don't apply map_field to user-defined struct fields (e.g. a field named
        // `count` should not be remapped to `len()` on a user struct). This used to
        // only resolve the receiver's struct type for the literal `self` receiver
        // (`(v == "self").then_some(...)` short-circuited to `None`/`false` for
        // every other variable), so a plain parameter or local of struct type
        // (`t.count` where `t: Thing`) fell straight through to the builtin
        // `.len()` remap below. `resolve_expr_struct_type` resolves the receiver's
        // struct type uniformly -- `self`, any other `Var`, AND a field-of-field
        // chain (`self.item.count`) -- so this now covers every receiver shape,
        // not just `self`.
        let is_user_field = self.resolve_expr_struct_type(obj)
            .and_then(|t| self.struct_fields.get(t.as_str()))
            .map(|fields| fields.iter().any(|(fname, _)| fname == field))
            .unwrap_or(false);
        let mapped = if is_user_field { field.as_str() } else { map_field(field) };
        // If the accessed field is Arc-qualified (actor/guard/shared), add .clone()
        // so the value is not moved out of the struct — Arc::clone is cheap.
        let field_is_arc = if let ExprKind::Var(v) = &obj.kind {
            let struct_name = self.local_struct(v).as_ref()
                .cloned()
                .or_else(|| self.local_type(v.as_str()).and_then(|t| match t {
                    Type::Named(n) => Some(n.clone()),
                    Type::Qualified(inner, _) => if let Type::Named(n) = inner.as_ref() { Some(n.clone()) } else { None },
                    _ => None,
                }));
            struct_name
                .and_then(|sn| self.struct_fields.get(sn.as_str()))
                .and_then(|fields| fields.iter().find(|(fname, _)| fname == field))
                .map(|(_, fty)| Self::is_arc_qualified(fty) || Self::is_rc_qualified(fty) || Self::is_string_type(fty))
                .unwrap_or(false)
        } else {
            false
        };
        let result = if field_is_arc && !self.in_lhs_assign.get() {
            format!("{}.{}.clone()", obj_s, mapped)
        } else {
            format!("{}.{}", obj_s, mapped)
        };
        // Wrap `x.len() as i64` etc. in parens to avoid Rust parsing `i64 <` as generic args.
        if mapped.contains(" as ") { format!("({})", result) } else { result }
    }

    /// Diagnostic: assigning to a non-reassignable (`let`/`mut`, not `var`/`var mut`)
    /// struct field from outside the struct's own methods — `obj` is the receiver
    /// (`w` in `w.field = ...`), `field` is the field name. A field can be legally
    /// *reachable* through a `mut`/`var mut`/actor/guard-qualified owner and still not
    /// be reassignable, if the field's own declaration is `let`/`mut` rather than
    /// `var` — `boring run`'s interpreter already rejects this
    /// (`methods.rs::assign`'s "cannot assign to immutable field" check); this mirrors
    /// it here so `boring build` doesn't silently transpile an illegal reassignment
    /// through a `let`/`mut` field with no diagnostic at all. `self.field = v` is
    /// exempted (mirrors `methods.rs::assign`'s own `binding_name != "self"`
    /// exemption) — every self-write path elsewhere already handles it or falls
    /// through unchecked, matching today's behavior for in-method writes.
    ///
    /// Called both from the ordinary fallback path (`obj` a plain struct-typed
    /// var/param) AND from the mutex/rwlock "whole outer var `w` is itself
    /// actor/guard-qualified" fast paths (`w.field = v` where `w`'s own Rust type is
    /// `Arc<Mutex<Struct>>`/`Arc<RwLock<Struct>>`) — those `return` a fast-path string
    /// before ever reaching the ordinary fallback, which used to mean a `let`/bare
    /// field reassigned through such a `w` compiled with no diagnostic at all (found
    /// via `boring/interpreter/stdlib.br`'s `current_env` field, which was missing
    /// `var` for a reassignment pattern used throughout `exec.br`/`eval.br`).
    fn check_field_reassignable_via_var(&self, obj: &Expr, field: &str) {
        // Unwraps a bare `Named` struct type OR an actor/guard-`Qualified` one down to
        // its inner struct name — the mutex/rwlock fast-path call sites (see doc above)
        // only ever run for a `Qualified(_, Actor|ActorTask|Guard|GuardTask)`-typed `v`,
        // which the ordinary (non-fast-path) callers below never needed to unwrap.
        let named = |t: &crate::ast::Type| -> Option<String> {
            match t.without_mut() {
                crate::ast::Type::Named(n) => Some(n.clone()),
                crate::ast::Type::Qualified(inner, _) => match inner.as_ref() {
                    crate::ast::Type::Named(n) => Some(n.clone()),
                    _ => None,
                },
                _ => None,
            }
        };
        if let ExprKind::Var(v) = &obj.kind {
            if v == "self" { return; }
            let owner_struct = self.local_struct(v)
                .or_else(|| self.local_type(v.as_str()).and_then(&named))
                .or_else(|| self.fn_current_params.get(v.as_str()).and_then(&named));
            if let Some(sn) = owner_struct {
                let key = format!("{}::{}", sn, field);
                if self.struct_field_reassignable.get(&key) == Some(&false) {
                    self.push_error(obj.line, obj.col, format!(
                        "cannot assign to field `.{}` on `{}` — declared `let`/`mut` (not reassignable); use `var`/`var mut` on the field's own declaration to allow `.{} = ...`",
                        field, sn, field
                    ));
                }
            }
        }
    }

    /// `target = value` — setter/property dispatch (instance/type setters, transient
    /// fields, mutex/rwlock field writes), the immutable-param diagnostic, compound-
    /// assignment desugaring (`x += y`), dict/array-index writes, and the general
    /// fallback (GPU-resident materialization, actor auto-clone, Optional auto-wrap).
    fn emit_expr_assign(&self, target: &Expr, value: &Expr) -> String {
        if let Some(code) = self.emit_assign_hoisting_self_reading_indices(target, value) {
            return code;
        }
        // `m = xs.len()` / `m = some_uint` on an `int` target: no implicit integer conversion in
        // Rust. Assign a cast of the value instead (a typed `let` does the same through
        // `coerce_int_value`), only for a plain variable/field target and a plain integer
        // variable/field/`len()` value.
        if matches!(target.kind, ExprKind::Var(_) | ExprKind::Field(..))
            && (matches!(value.kind, ExprKind::Var(_) | ExprKind::Field(..))
                || matches!(&value.kind, ExprKind::MethodCall(_, m, a) if m == "len" && a.is_empty()))
        {
            if let (Some(lt), Some(ty)) = (
                self.compound_int_rust_type(target, None),
                self.resolve_expr_type(target).or_else(|| self.resolve_self_field_type(target)),
            ) {
                let rhs = self.emit_expr_owned(value);
                if self.compound_int_rust_type(value, Some(&rhs)).is_some_and(|rt| rt != lt) {
                    let cast = Expr { kind: ExprKind::Cast(Box::new(value.clone()), ty.without_mut().clone()), ..value.clone() };
                    return self.emit_expr_assign_inner(target, &cast);
                }
            }
        }
        self.emit_expr_assign_inner(target, value)
    }

    /// `f[f.length - 1] = v` on a `&mut Vec` parameter: Rust takes the `IndexMut` borrow before
    /// evaluating the index (no two-phase borrow through a `&mut` reference), so an index that
    /// reads the indexed array fails the borrow checker (E0502). Evaluate such indices into
    /// temporaries first: `{ let __bidx0 = (<idx>) as usize; f[__bidx0] = v }`. The temporary
    /// replaces the index expression in the target and in the value (a compound `x[i] += y` is
    /// desugared to `x[i] = x[i] + y`, with a structurally identical copy of the target).
    fn emit_assign_hoisting_self_reading_indices(&self, target: &Expr, value: &Expr) -> Option<String> {
        // Root variable of the index chain and every non-range index along it.
        let mut idxs: Vec<(&Expr, &Expr)> = Vec::new(); // (receiver, index)
        let mut cur = target;
        while let ExprKind::Index(recv, idx) = &cur.kind {
            if matches!(idx.kind, ExprKind::SliceRange { .. }) { return None; }
            idxs.push((recv, idx));
            cur = recv;
        }
        if idxs.is_empty() { return None; }
        let mut root = cur;
        while let ExprKind::Field(o, _) = &root.kind { root = o; }
        let root_name = match &root.kind { ExprKind::Var(n) => n.clone(), _ => return None };
        let mentions = |e: &Expr| {
            let mut found = false;
            let mut c = e.clone();
            let mut f = |x: &mut Expr| { if matches!(&x.kind, ExprKind::Var(n) if *n == root_name) { found = true; } };
            let mut g = |_: &mut Stmt| {};
            crate::ast_walk::Walker { expr: &mut f, stmt: &mut g }.expr(&mut c);
            found
        };
        let mut hoist: Vec<(String, &Expr)> = Vec::new();
        for (recv, idx) in &idxs {
            if matches!(idx.kind, ExprKind::Int(_) | ExprKind::Var(_)) { continue; }
            if self.expr_is_dict(recv) || self.index_receiver_is_string(recv) || self.resolve_expr_struct_type(recv).is_some() { continue; }
            if mentions(idx) { hoist.push((format!("{:?}", idx), idx)); }
        }
        if hoist.is_empty() { return None; }
        let mut new_target = target.clone();
        let mut new_value = value.clone();
        let mut pre = String::new();
        for (i, (dbg, idx)) in hoist.iter().enumerate() {
            let tmp = format!("__bidx{i}");
            pre.push_str(&format!("let {tmp} = ({}) as usize; ", self.emit_expr(idx)));
            let mut sub = |x: &mut Expr| {
                if matches!(x.kind, ExprKind::Index(..) | ExprKind::Var(_)) { return; }
                if format!("{:?}", x) == *dbg {
                    *x = Expr { kind: ExprKind::Var(tmp.clone()), line: x.line, col: x.col, len: x.len };
                }
            };
            let mut g = |_: &mut Stmt| {};
            crate::ast_walk::Walker { expr: &mut sub, stmt: &mut g }.expr(&mut new_target);
            crate::ast_walk::Walker { expr: &mut sub, stmt: &mut g }.expr(&mut new_value);
        }
        if format!("{:?}", new_target) == format!("{:?}", target) { return None; }
        let inner = self.emit_expr_assign_inner(&new_target, &new_value);
        Some(format!("{{ {pre}{inner}; }}"))
    }

    fn emit_expr_assign_inner(&self, target: &Expr, value: &Expr) -> String {
        if self.config.ecs_backend == EcsBackend::Boring && self.in_ecs_query {
            if let ExprKind::Field(inner, field) = &target.kind {
                if field == "pointee" {
                    if let ExprKind::MethodCall(writer_obj, method_name, args) = &inner.kind {
                        if method_name == "text" && args.len() == 2 {
                            let w_s = self.emit_expr(writer_obj);
                            let e_s = self.emit_expr(&args[0].value);
                            let i_s = self.emit_expr(&args[1].value);
                            let v_s = self.emit_expr(value);
                            return format!("{w_s}.setText(&{e_s}, {i_s}, Arc::<str>::from({v_s}))");
                        }
                    }
                }
            }
        }
        // `x = 1.5` on a fixed-point target: the literal takes the target's format.
        if let Some(fmt) = self.fixed_fmt_of_expr(target) {
            if let Some(lit) = self.emit_fixed_literal(value, &fmt) {
                // Lock-backed global: same write path as other scalar globals.
                if let ExprKind::Var(n) = &target.kind {
                    if self.global_vars_used_in_fns.contains(n.as_str()) {
                        return format!("{{ let __gv = {}; *{}.lock().unwrap_or_else(|e| e.into_inner()) = __gv; }}", lit, n.to_uppercase());
                    }
                }
                self.in_lhs_assign.set(true);
                let target_s = self.emit_expr(target);
                self.in_lhs_assign.set(false);
                return format!("{} = {}", target_s, lit);
            }
        }
        // Custom struct subscript setter via conventional `set` method
        if let ExprKind::Index(arr_obj, idx_expr) = &target.kind {
            if !matches!(idx_expr.kind, ExprKind::SliceRange { .. }) {
                if let Some(sn) = self.resolve_expr_struct_type(arr_obj) {
                    if self.struct_method_names.get(&sn).is_some_and(|ms| ms.contains("set")) {
                        let args = vec![
                            Arg { label: None, value: *idx_expr.clone(), spread: false, default_rest: false },
                            Arg { label: None, value: value.clone(), spread: false, default_rest: false },
                        ];
                        return self.emit_method_call(arr_obj, "set", &args);
                    }
                }
            }
        }
        if let ExprKind::LabeledIndex(obj, args) = &target.kind {
            if let Some(sn) = self.resolve_expr_struct_type(obj) {
                if self.struct_method_names.get(&sn).is_some_and(|ms| ms.contains("set")) {
                    let mut set_args = args.clone();
                    set_args.push(Arg {
                        label: None,
                        value: value.clone(),
                        spread: false,
                        default_rest: false,
                    });
                    return self.emit_method_call(obj, "set", &set_args);
                }
            }
        }
        // `xs[i] = v` into a `[Trait'shared]` / `[Trait'owned]` slot: wrap a concrete value (or
        // alias an existing shared pointer) exactly as `push` does.
        if let ExprKind::Index(recv, idx) = &target.kind {
            if !matches!(idx.kind, ExprKind::SliceRange { .. }) {
                let elem = self.resolve_expr_type(recv).and_then(|t| match t.without_mut() {
                    Type::Array(inner) => Some(inner.without_mut().clone()),
                    _ => None,
                }).filter(|e| match e {
                    Type::Qualified(i, OwnerQual::Shared | OwnerQual::Owned) =>
                        matches!(i.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())),
                    _ => false,
                });
                if let Some(elem) = elem {
                    let rhs = self.emit_let_value(Some(&elem), value);
                    self.in_lhs_assign.set(true);
                    let target_s = self.emit_expr(target);
                    self.in_lhs_assign.set(false);
                    return format!("{target_s} = {rhs}");
                }
            }
        }
        // `_ = arr.pop()` discards the result: emit the raw `Option<T>` so `T`
        // needs no `Default` (map_method's default `.unwrap_or_default()` would).
        if matches!(&target.kind, ExprKind::Var(n) if n == "_") && is_bare_pop_call(value) {
            self.want_raw_option_pop.set(true);
            let raw = self.emit_expr_owned(value);
            self.want_raw_option_pop.set(false);
            return format!("let _ = {raw}");
        }
        // Write-back of a host tensor destination field (`desugar_tensor_fields`): the alias is a
        // plain host vector, the resident field stores it back as its `Host` variant.
        if let (ExprKind::Field(..), ExprKind::Var(alias)) = (&target.kind, &value.kind) {
            if alias.starts_with(crate::desugar_tensor_fields::ALIAS_PREFIX) && self.expr_is_gpu_resident_field(target) {
                return format!("{} = BoringKernelArg::Host({alias})", self.emit_expr(target));
            }
        }
        // `x = v` for a name that was never declared: a bare assignment only reassigns
        // (`let`/`var`/`mut` introduce bindings). Without this, rustc fails with E0425.
        if let ExprKind::Var(n) = &target.kind {
            let is_implicit_self_field = self.self_type.as_deref()
                .and_then(|t| self.struct_fields.get(t))
                .is_some_and(|fields| fields.iter().any(|(fname, _)| fname == n));
            if n != "_" && n != "self"
                && !self.known_local_vars.contains(n.as_str())
                && !self.fn_current_params.contains_key(n.as_str())
                && !self.user_top_level_names.contains(n.as_str())
                && !is_implicit_self_field
                && !(self.in_ecs_query && self.ecs_resource_vars.contains(n.as_str()))
            {
                self.push_error(target.line, target.col, format!(
                    "cannot assign to undeclared variable `{}`; fix: declare it with `var {} = ...`", n, n));
            }
        }
        // CPU/SIMD: `k = K(Dimension(w, h))` reallocates a Dimension-sized kernel (a render loop
        // does it when the window was resized), constructed exactly like the top-level `let`.
        if self.config.is_simd_target {
            if let (ExprKind::Var(kvar), ExprKind::Call(callee, cargs)) = (&target.kind, &value.kind) {
                if let (Some(kname), ExprKind::Var(cname)) = (self.kernel_vars.get(kvar.as_str()), &callee.kind) {
                    let decl = self.kernel_decls.get(cname.as_str());
                    let has_dim = decl.is_some_and(|d| d.fields.iter().any(|f|
                        matches!(&f.ty, Type::Named(n) if n == "Dimension") && matches!(f.qual, GpuQual::Const)));
                    if kname == cname && has_dim {
                        if let Some(ExprKind::Call(dc, dargs)) = cargs.first().map(|a| &a.value.kind) {
                            if matches!(&dc.kind, ExprKind::Var(n) if n == "Dimension") && dargs.len() == 2 && cargs.len() == 1 {
                                return format!("{kvar} = {cname}::new(({}) as i32, ({}) as i32, __boring_gpu_device(), __boring_gpu_queue())",
                                    self.emit_expr(&dargs[0].value), self.emit_expr(&dargs[1].value));
                            }
                        }
                    }
                }
            }
        }
        // CPU/SIMD: `render.cells = step.cells_in` copies one kernel buffer into another.
        if self.config.is_simd_target {
            if let (ExprKind::Field(to, to_field), ExprKind::Field(from, from_field)) = (&target.kind, &value.kind) {
                if let (ExprKind::Var(a), ExprKind::Var(b)) = (&to.kind, &from.kind) {
                    if self.kernel_vars.contains_key(a.as_str()) && self.kernel_vars.contains_key(b.as_str()) {
                        if let (Some(dest), Some(_)) = (self.routed_array_field_of(a, to_field), self.routed_array_field_of(b, from_field)) {
                            let inner = super::emit_kernel::kernel_host_scalar_type(&super::emit_kernel::array_inner_type(&dest.ty));
                            let through_cpu = format!("{a}.copy_{to_field}_to_device(&{b}.copy_{from_field}_to_host().iter().map(|&x| x as {inner}).collect::<Vec<{inner}>>())");
                            // Both buffers on one backend: the copy is made there.
                            if let (Some(to_index), Some(from_index)) = (self.routed_field_index(a, to_field), self.routed_field_index(b, from_field)) {
                                return format!("if !crate::unified::copy({b}.__id, {from_index}, {a}.__id, {to_index}) {{ {through_cpu}; }}");
                            }
                            return through_cpu;
                        }
                        return format!("{a}.{to_field} = {b}.{from_field}.clone()");
                    }
                }
            }
        }
        // GPU host mirrors store float16 fields as `half::f16`; an untyped float RHS
        // therefore needs the same explicit narrowing used by kernel constructors.
        if let ExprKind::Field(obj, field) = &target.kind {
            if let ExprKind::Var(kvar) = &obj.kind {
                let field_decl = self.kernel_vars.get(kvar.as_str())
                    .and_then(|kname| self.kernel_decls.get(kname))
                    .and_then(|decl| decl.fields.iter().find(|f| f.name == *field));
                if let Some(f) = field_decl {
                    let fty = f.ty.without_mut();
                    if (matches!(fty, Type::Float16)
                        || matches!(fty, Type::Named(n) if n == "float16" || n == "f16"))
                        && !crate::transpiler::host_types::gpu_host_expr_is_float16(value)
                    {
                        return format!(
                            "{kvar}.{field} = half::f16::from_f32(({}) as f32)",
                            self.emit_expr(value)
                        );
                    }
                }
            }
        }
        // wgpu host: the ping-pong swap `k.a, k.b = k.b, k.a` of two buffer fields exchanges the
        // device buffers (the generic tuple assignment would assign to read-back rvalues).
        if self.config.is_gpu_target && !self.config.is_simd_target && !self.kernel_decls.is_empty() {
            if let (ExprKind::Tuple(lhs), ExprKind::Tuple(rhs)) = (&target.kind, &value.kind) {
                if let ([l0, l1], [r0, r1]) = (lhs.as_slice(), rhs.as_slice()) {
                    if let (ExprKind::Field(lo0, lf0), ExprKind::Field(lo1, lf1), ExprKind::Field(ro0, rf0), ExprKind::Field(ro1, rf1)) = (&l0.kind, &l1.kind, &r0.kind, &r1.kind) {
                        if let (ExprKind::Var(v0), ExprKind::Var(v1), ExprKind::Var(w0), ExprKind::Var(w1)) = (&lo0.kind, &lo1.kind, &ro0.kind, &ro1.kind) {
                            if v0 == v1 && v0 == w0 && v0 == w1 && lf0 == rf1 && lf1 == rf0 && lf0 != lf1 {
                                if let Some(decl) = self.kernel_vars.get(v0.as_str()).and_then(|k| self.kernel_decls.get(k)) {
                                    if let Some(code) = crate::transpiler::wgpu::kernel_field_swap(decl, v0, lf0, lf1) {
                                        return code;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // CPU/SIMD: `k.colors = <host array>` re-uploads the whole array through the
        // kernel's own `copy_<field>_to_device` (element-converted to the field's width),
        // so a render loop can replace an array of any length between frames.
        if self.config.is_simd_target {
            if let ExprKind::Field(obj, field) = &target.kind {
                if let ExprKind::Var(kvar) = &obj.kind {
                    let field_decl = self.kernel_vars.get(kvar.as_str())
                        .and_then(|kname| self.kernel_decls.get(kname))
                        .and_then(|decl| decl.fields.iter().find(|f| f.name == *field));
                    // `k.n = enc.n`: an `int`/`uint` host value (`isize`/`usize`) narrows to the
                    // kernel field's 32-bit mirror, as `k.t = float(..)` already does for floats.
                    if let Some(f) = field_decl {
                        let fty = f.ty.without_mut();
                        if (matches!(fty, Type::Int | Type::Uint)
                            || matches!(&f.ty, Type::Named(n) if n == "int" || n == "uint"))
                            && !matches!(&value.kind, ExprKind::Int(_))
                        {
                            let t = super::emit_kernel::kernel_host_scalar_type(&f.ty);
                            return format!("{kvar}.{field} = (({}) as {t})", self.emit_expr(value));
                        }
                    }
                    let routed_surface = matches!(field_decl.map(|f| &f.qual), Some(GpuQual::Surface))
                        && self.routed_array_field(obj, field).is_some();
                    let field_ty = field_decl
                        .filter(|f| matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified) || routed_surface)
                        .map(|f| f.ty.clone());
                    if let Some(fty) = field_ty {
                        if matches!(&fty, Type::Array(_) | Type::ArrayN(_, _)) || fty.as_labeled_array().is_some() {
                            let inner = super::emit_kernel::kernel_host_scalar_type(&super::emit_kernel::array_inner_type(&fty));
                            let v = self.emit_expr(value);
                            return format!(
                                "{{ let __v = &({v}); {kvar}.copy_{field}_to_device(&__v.iter().map(|&x| x as {inner}).collect::<Vec<{inner}>>()); }}"
                            );
                        }
                    }
                }
            }
        }
        // CPU/SIMD kernel buffers are plain `Vec` fields: `a.x, a.y = a.y, a.x`
        // (the render-loop ping-pong) must assign to the places, not to clones.
        if self.config.is_simd_target {
            if let (ExprKind::Tuple(lhs), ExprKind::Tuple(rhs)) = (&target.kind, &value.kind) {
                let place = |e: &Expr| match &e.kind {
                    ExprKind::Field(obj, field) => match &obj.kind {
                        ExprKind::Var(o) => Some(format!("{o}.{field}")),
                        _ => None,
                    },
                    _ => None,
                };
                // Routed buffers: assign through the residency hooks, not to the `Vec` fields
                // (a backend may hold the newest data, and keeps a copy of the old one).
                let routed: Vec<Option<(String, String, &'static str)>> = lhs.iter().map(|e| match &e.kind {
                    ExprKind::Field(obj, field) => match (&obj.kind, self.routed_array_field(obj, field)) {
                        (ExprKind::Var(o), Some(decl)) => Some((o.clone(), field.clone(), super::emit_kernel::kernel_host_scalar_type(&super::emit_kernel::array_inner_type(&decl.ty)))),
                        _ => None,
                    },
                    _ => None,
                }).collect();
                if !routed.is_empty() && lhs.len() == rhs.len() && routed.iter().all(|r| r.is_some()) {
                    // `a.x, a.y = a.y, a.x` of two buffers of one element type: exchanged on the
                    // backend when both live there (the `Vec`s are exchanged on the CPU too).
                    if let (2, Some(Some(r0)), Some(Some(r1))) = (lhs.len(), routed.first(), routed.get(1)) {
                        let reversed = match (&rhs[0].kind, &rhs[1].kind, &lhs[0].kind, &lhs[1].kind) {
                            (ExprKind::Field(o0, f0), ExprKind::Field(o1, f1), ExprKind::Field(p0, g0), ExprKind::Field(p1, g1)) => {
                                match (&o0.kind, &o1.kind, &p0.kind, &p1.kind) {
                                    (ExprKind::Var(a0), ExprKind::Var(a1), ExprKind::Var(b0), ExprKind::Var(b1)) => a0 == b1 && f0 == g1 && a1 == b0 && f1 == g0,
                                    _ => false,
                                }
                            }
                            _ => false,
                        };
                        let (i0, i1) = (self.routed_field_index(&r0.0, &r0.1), self.routed_field_index(&r1.0, &r1.1));
                        if let (true, Some(i0), Some(i1)) = (reversed && r0.2 == r1.2, i0, i1) {
                            let (a, fa, b, fb) = (&r0.0, &r0.1, &r1.0, &r1.1);
                            let (t0, t1) = (format!("{a}.copy_{fa}_to_host()"), format!("{b}.copy_{fb}_to_host()"));
                            let inner = r0.2;
                            let through_cpu = format!(
                                "{{ let (__t0, __t1) = ({t1}, {t0},); {a}.copy_{fa}_to_device(&__t0.iter().map(|&x| x as {inner}).collect::<Vec<{inner}>>()); {b}.copy_{fb}_to_device(&__t1.iter().map(|&x| x as {inner}).collect::<Vec<{inner}>>()); }}"
                            );
                            return format!(
                                "if crate::unified::swap({a}.__id, {i0}, {b}.__id, {i1}) {{ std::mem::swap(&mut {a}.{fa}, &mut {b}.{fb}); }} else {through_cpu}"
                            );
                        }
                    }
                    let temps: Vec<String> = (0..routed.len()).map(|i| format!("__t{i}")).collect();
                    let values: Vec<String> = rhs.iter().map(|e| self.emit_expr_owned(e)).collect();
                    let assigns: Vec<String> = routed.iter().flatten().zip(&temps).map(|((o, f, inner), t)| {
                        format!("{o}.copy_{f}_to_device(&{t}.iter().map(|&x| x as {inner}).collect::<Vec<{inner}>>());")
                    }).collect();
                    return format!("{{ let ({}) = ({},); {} }}", temps.join(", "), values.join(", "), assigns.join(" "));
                }
                let places: Vec<Option<String>> = lhs.iter().map(place).collect();
                if lhs.len() == rhs.len() && places.iter().all(|p| p.is_some()) {
                    let places: Vec<String> = places.into_iter().flatten().collect();
                    if places.len() == 2 {
                        if let (Some(r0), Some(r1)) = (place(&rhs[0]), place(&rhs[1])) {
                            if r0 == places[1] && r1 == places[0] {
                                return format!("std::mem::swap(&mut {}, &mut {})", places[0], places[1]);
                            }
                        }
                    }
                    let temps: Vec<String> = (0..places.len()).map(|i| format!("__t{i}")).collect();
                    let values: Vec<String> = rhs.iter().map(|e| self.emit_expr_owned(e)).collect();
                    let assigns: Vec<String> = places.iter().zip(&temps).map(|(p, t)| format!("{p} = {t};")).collect();
                    return format!("{{ let ({}) = ({},); {} }}", temps.join(", "), values.join(", "), assigns.join(" "));
                }
            }
        }
        if let ExprKind::Field(obj, field) = &target.kind {
            if let Some(value_access) = self.state_slot_value_expr(obj, field) {
                return self.emit_expr_assign(&value_access, value);
            }
        }
        // Global mutable var assignment: `logX = val` → `*LOGX.lock().unwrap() = val`.
        if let ExprKind::Var(var_name) = &target.kind {
            // Inside a self-referencing `while let v:` loop body (see
            // `emit_loop.rs`'s `emit_while_let`), a plain reassignment of the
            // loop-bound name is the documented way to advance to the next
            // value — route it to the outer binding's mangled Rust identifier
            // instead of the loop-pattern's own (shadowed) unwrapped binding.
            if let Some(outer) = self.while_let_redirect.get(var_name.as_str()) {
                let val_s = self.emit_expr_owned(value);
                return format!("{} = {}", outer, val_s);
            }
            if self.global_vars_used_in_fns.contains(var_name.as_str()) {
                let static_name = var_name.to_uppercase();
                let val_s = self.emit_expr_owned(value);
                let global_is_f16 = self.global_var_types.get(var_name.as_str())
                    .and_then(Option::as_ref).is_some_and(|ty| {
                    matches!(ty.without_mut(), Type::Float16)
                        || matches!(ty.without_mut(), Type::Named(name)
                            if name == "float16" || name == "f16")
                });
                let val_s = if global_is_f16 && self.infer_float_width(value) != Some("f16") {
                    format!("half::f16::from_f32(({val_s}) as f32)")
                } else {
                    val_s
                };
                // Evaluate the RHS before taking the write lock: the RHS may read
                // (lock) the same non-reentrant Mutex, which would deadlock.
                return format!("{{ let __gv = {}; *{}.lock().unwrap_or_else(|e| e.into_inner()) = __gv; }}", val_s, static_name);
            }
            // `var` primitive param: `n = val` → `*n = val`.
            if self.var_primitive_params.contains(var_name.as_str()) {
                // Bare-trait (or `Trait'owned`) `var` param is `&mut Box<dyn Trait>`:
                // box a fresh value / move an already-boxed one.
                let trait_name = self.fn_current_params.get(var_name.as_str())
                    .filter(|t| self.is_boxed_trait_type(t))
                    .and_then(|t| match t.without_mut() {
                        crate::ast::Type::Named(n) => Some(n.clone()),
                        crate::ast::Type::Qualified(inner, _) => match inner.as_ref() {
                            crate::ast::Type::Named(n) => Some(n.clone()),
                            _ => None,
                        },
                        _ => None,
                    });
                if let Some(tn) = trait_name {
                    let val_s = self.box_if_trait_typed(value, tn.as_str());
                    return format!("*{} = {}", var_name, val_s);
                }
                let param_is_f16 = self.fn_current_params.get(var_name.as_str()).is_some_and(|ty| {
                    matches!(ty.without_mut(), Type::Float16)
                        || matches!(ty.without_mut(), Type::Named(name)
                            if name == "float16" || name == "f16")
                });
                let val_s = self.emit_expr(value);
                let val_s = if param_is_f16 && self.infer_float_width(value) != Some("f16") {
                    format!("half::f16::from_f32(({val_s}) as f32)")
                } else {
                    val_s
                };
                return format!("*{} = {}", var_name, val_s);
            }
            // `'atomic` bindings — operation mapping (Part 1, point 6):
            //   x += n / x -= n  → fetch_add / fetch_sub (`+=`/`-=` desugar to
            //                       `x = x + n` / `x = x - n` at parse time, see
            //                       parse_expr.rs's compound-assignment desugar —
            //                       recognized here as `Assign(Var(x), BinOp(Add|Sub, Var(x), rhs))`)
            //   x = n            → store (anything else on the RHS)
            // `x.swap(n)` is handled in `emit_method_call` (receiver-is-atomic-var case);
            // a recognizable compare-and-swap pattern (`if x == a: x = b`) is deliberately
            // NOT pattern-matched here — see docs/qualifiers.md's `'atomic` section,
            // "Deferred: compare-and-swap detection".
            if self.var_atomic_types.contains(var_name.as_str()) {
                if let ExprKind::BinOp(op, l, r) = &value.kind {
                    if matches!(op, BinOp::Add | BinOp::Sub) {
                        if let ExprKind::Var(lv) = &l.kind {
                            if lv == var_name {
                                let op_name = if matches!(op, BinOp::Add) { "fetch_add" } else { "fetch_sub" };
                                let rhs_s = self.emit_expr_owned(r);
                                return self.atomic_fetch_op(var_name, op_name, &rhs_s);
                            }
                        }
                    }
                }
                let val_s = self.emit_expr_owned(value);
                return self.atomic_store(var_name, &val_s);
            }
            // Scalar `'actor`/`'guard` bindings (`var_lock_scalar` — see its doc
            // comment on the `Transpiler` struct): same "no fields to route the
            // mutation through" story as the bare-`Var` read above — this
            // assignment IS the mutation point, so it must acquire the lock
            // itself rather than falling through to a plain Rust assignment on
            // the `Arc<Mutex<T>>`/`Arc<RwLock<T>>` handle (doesn't compile: no
            // `AddAssign`/plain-assign target on the handle type itself).
            if self.var_lock_scalar.contains(var_name.as_str()) {
                let lock_is_f16 = self.local_type(var_name.as_str()).is_some_and(|ty| {
                    let inner = match ty.without_mut() {
                        Type::Qualified(inner, _) => inner.without_mut(),
                        ty => ty,
                    };
                    matches!(inner, Type::Float16)
                        || matches!(inner, Type::Named(name)
                            if name == "float16" || name == "f16")
                });
                let coerce_value = |rendered: String| {
                    if lock_is_f16 && self.infer_float_width(value) != Some("f16") {
                        format!("half::f16::from_f32(({rendered}) as f32)")
                    } else {
                        rendered
                    }
                };
                // Inside an open `with` block the guard is already held for the
                // block's duration (`emit_stmt.rs`'s `emit_with` shadows
                // `var_name` to it) — just assign through the deref, no new lock.
                if self.with_open_names.contains(var_name.as_str()) {
                    let val_s = coerce_value(self.emit_expr_owned(value));
                    return format!("*{} = {}", var_name, val_s);
                }
                if self.is_mutex_local(var_name.as_str()) || self.var_mutex_task_types.contains(var_name.as_str()) {
                    // Evaluate the RHS into a temp *before* taking the write guard: it
                    // may itself read through the same lock (e.g. `x = x * 2`), and a
                    // non-reentrant Mutex self-deadlocks if that read tries to lock
                    // while the write guard above it is still held in the same
                    // statement (same reasoning as the `Field`-target branches below).
                    let val_s = coerce_value(self.emit_expr_owned(value));
                    let guard = self.mutex_var_write(var_name, var_name);
                    return format!("{{ let __v = {}; let mut __g = {}; *__g = __v; }}", val_s, guard);
                }
                if self.is_rwlock_local(var_name.as_str()) || self.var_rwlock_task_types.contains(var_name.as_str()) {
                    let val_s = coerce_value(self.emit_expr_owned(value));
                    let guard = if self.var_rwlock_task_types.contains(var_name.as_str()) {
                        self.guard_task_write_guard(var_name)
                    } else {
                        self.guard_write_guard(var_name)
                    };
                    return format!("{{ let __v = {}; let mut __wg = {}; *__wg = __v; }}", val_s, guard);
                }
            }
        }
        if let ExprKind::Field(obj, field) = &target.kind {
            // Instance setter property: `t.prop = v` → `t.set_prop(v)`.
            // Check if `field` is registered as a setter for any struct.
            // Unless we're already inside that exact setter's own body (see
            // `in_instance_setter`'s doc comment) — its own `self.field = ...`
            // must be a plain field write, not infinite recursion into itself.
            let is_instance_setter = self.in_instance_setter.as_deref() != Some(field.as_str())
                && self.struct_setters.iter().any(|k| k.ends_with(&format!("::{}", field)));
            if is_instance_setter {
                let obj_s = self.emit_expr(obj);
                let val_s = self.emit_expr_owned(value);
                return format!("{}.set_{}({})", obj_s, field, val_s);
            }
            // If assigning to a type var that has a type setter, call the setter function.
            if let ExprKind::Var(type_name) = &obj.kind {
                if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                    let key = format!("{}::{}", type_name, field);
                    if self.struct_type_mut_var_names.contains(&key) {
                        // Invoke the type setter if one exists, unless already inside it
                        let has_setter = !self.in_type_setter
                            && self.struct_type_method_sigs.get(type_name.as_str())
                                .and_then(|m| m.get(field.as_str()))
                                .map(|k| matches!(k, TypeMethodKind::Set))
                                .unwrap_or(false);
                        if has_setter {
                            let val_s = self.emit_expr_owned(value);
                            return format!("{}::set_{}({})", type_name, field, val_s);
                        }
                    }
                }
            }
        }
        // Transient field write: self.field = v → self.field.set(v) (Cell) or *self.field.borrow_mut() = v (RefCell)
        // When the field type is Optional, the assigned value is coerced to Some(v).
        if let ExprKind::Field(obj, field) = &target.kind {
            if let ExprKind::Var(v) = &obj.kind {
                if v == "self" {
                    let key = self.self_type.as_deref()
                        .map(|t| format!("{}::{}", t, field));
                    if let Some(k) = key {
                        if let Some((is_copy, field_ty, _)) = self.transient_fields.get(&k) {
                            let is_copy = *is_copy;
                            // Wrap in Some() if field is Optional and value is not nil
                            let raw_val = self.emit_expr_owned(value);
                            let is_nil = matches!(value.kind, ExprKind::Nil);
                            let val_s = if !is_nil && matches!(field_ty, Type::Optional(_)) {
                                if raw_val.starts_with("Some(") || raw_val == "None" {
                                    raw_val
                                } else {
                                    format!("Some({})", raw_val)
                                }
                            } else {
                                raw_val
                            };
                            return if is_copy {
                                format!("self.{}.set({})", field, val_s)
                            } else {
                                format!("*self.{}.borrow_mut() = {}", field, val_s)
                            };
                        }
                    }
                }
            }
        }
        // `'actor`/`'guard` get no exception from the mut rule (CLAUDE.md): a field write through
        // a non-`mut` lock-backed binding is rejected like any other type. The lock branches below
        // `return` early, so the check lives here rather than in the generic diagnostic further down.
        if let ExprKind::Field(obj, field) = &target.kind {
            if let ExprKind::Var(v) = &obj.kind {
                let is_lock = self.is_mutex_local(v.as_str())
                    || self.var_mutex_task_types.contains(v.as_str())
                    || self.is_rwlock_local(v.as_str())
                    || self.var_rwlock_task_types.contains(v.as_str());
                if is_lock && v != "self" {
                    let sn = self.resolve_receiver_type_name(v.as_str());
                    if self.struct_fields.contains_key(sn.as_str()) {
                        if self.fn_current_params.contains_key(v.as_str()) {
                            if !self.fn_current_params_mut.contains(v.as_str()) || self.fn_current_params_rebind_only.contains(v.as_str()) {
                                let line = self.fn_current_param_lines.get(v.as_str()).copied().unwrap_or(0);
                                let col = self.fn_current_param_cols.get(v.as_str()).copied().unwrap_or(0);
                                self.push_error(line, col, format!("`{}` is not declared `mut` — cannot assign to field `.{}` on an immutable binding; fix: declare the parameter as `mut {} {}` or `var mut {} {}`", v, field, sn, v, sn, v));
                            }
                        } else if self.known_local_vars.contains(v.as_str())
                            && !self.content_mutable_local_vars.contains(v.as_str())
                            && self.mut_checked_local_vars.contains(v.as_str())
                        {
                            self.push_error(obj.line, obj.col, format!("`{}` is not declared `mut` — cannot assign to field `.{}` on a non-mut binding; fix: declare it `mut {} {}` or `var mut {} {}`", v, field, sn, v, sn, v));
                        }
                    }
                }
            }
        }
        // Mutex field write: w.field = v
        if let ExprKind::Field(obj, field) = &target.kind {
            if let ExprKind::Var(v) = &obj.kind {
                if self.is_mutex_local(v.as_str()) || self.var_mutex_task_types.contains(v.as_str()) {
                    // Non-reassignable (`let`/`mut`, no `var`) field diagnostic — this branch
                    // `return`s below, so without this check it would otherwise silently skip
                    // past the "Diagnostic: assigning to a non-reassignable struct field" check
                    // further down (a real gap: found via `boring/interpreter/stdlib.br`'s
                    // `current_env` field, which was missing `var` and had its illegal-looking
                    // reassignment silently transpiled with no diagnostic at all).
                    self.check_field_reassignable_via_var(obj, field);
                    // Evaluate the RHS into a temp *before* taking the write guard: the RHS
                    // may itself read through the same mutex (e.g. `p.depth = p.depth + 1`),
                    // and a non-reentrant Mutex/RwLock self-deadlocks if that read tries to
                    // lock while the write guard above it is still held in the same statement.
                    let raw_val = self.emit_expr_owned(value);
                    let fty = self.resolve_struct_name(obj)
                        .and_then(|sn| self.struct_fields.get(sn.as_str()))
                        .and_then(|fs| fs.iter().find(|(f, _)| f == field))
                        .map(|(_, t)| t.without_mut().clone());
                    let val_s = if !matches!(value.kind, ExprKind::Nil)
                        && matches!(fty, Some(Type::Optional(_)))
                        && !self.expr_is_declared_optional(value)
                        && !raw_val.starts_with("Some(")
                        && raw_val != "None"
                    {
                        format!("Some({})", raw_val)
                    } else {
                        raw_val
                    };
                    let guard = self.mutex_var_write(v, v);
                    return format!("{{ let __v = {}; let mut __g = {}; __g.{} = __v; }}", val_s, guard, field);
                }
            }
            // self.worker.field = v
            if let ExprKind::Field(inner_obj, mutex_field) = &obj.kind {
                if let ExprKind::Var(v) = &inner_obj.kind {
                    if v == "self" {
                        let key = self.self_type.as_deref()
                            .map(|t| format!("{}::{}", t, mutex_field));
                        if let Some(k) = key {
                            if self.struct_mutex_fields.contains(&k) || self.struct_mutex_task_fields.contains(&k) {
                                // See note above: evaluate RHS before taking the write guard.
                                let val_s = self.emit_expr_owned(value);
                                let guard = self.mutex_field_write(&k, &format!("self.{}", mutex_field));
                                return format!("{{ let __v = {}; let mut __g = {}; __g.{} = __v; }}", val_s, guard, field);
                            }
                        }
                    }
                }
            }
        }
        // RwLock field write: c.field = v
        if let ExprKind::Field(obj, field) = &target.kind {
            if let ExprKind::Var(v) = &obj.kind {
                if self.is_rwlock_local(v.as_str()) || self.var_rwlock_task_types.contains(v.as_str()) {
                    // See the matching comment on the mutex branch above — same gap, same fix.
                    self.check_field_reassignable_via_var(obj, field);
                    // See note above: evaluate RHS before taking the write guard.
                    let val_s = self.emit_expr_owned(value);
                    let guard = if self.var_rwlock_task_types.contains(v.as_str()) {
                        self.guard_task_write_guard(v)
                    } else {
                        self.guard_write_guard(v)
                    };
                    return format!("{{ let __v = {}; let mut __wg = {}; __wg.{} = __v; }}", val_s, guard, field);
                }
            }
            // self.data.field = v
            if let ExprKind::Field(inner_obj, rwlock_field) = &obj.kind {
                if let ExprKind::Var(v) = &inner_obj.kind {
                    if v == "self" {
                        let key = self.self_type.as_deref()
                            .map(|t| format!("{}::{}", t, rwlock_field));
                        if let Some(k) = key {
                            if self.struct_rwlock_fields.contains(&k) || self.struct_rwlock_task_fields.contains(&k) {
                                // See note above: evaluate RHS before taking the write guard.
                                let val_s = self.emit_expr_owned(value);
                                let guard = self.rwlock_field_write(&k, &format!("self.{}", rwlock_field));
                                return format!("{{ let __v = {}; let mut __wg = {}; __wg.{} = __v; }}", val_s, guard, field);
                            }
                        }
                    }
                }
            }
        }
        // Field write *through* an `'actor`/`'guard` struct field: `bn.value = v`, `st.name.value = v`.
        if let ExprKind::Field(obj, field) = &target.kind {
            if let Some(r) = self.resolve_lock_field_ref(obj) {
                // Evaluate the RHS before taking the write guard (see the mutex branch above).
                let val_s = self.emit_expr_owned(value);
                let guard = self.lock_field_write(&r);
                return format!("{{ let __v = {}; let mut __g = {}; __g.{} = __v; }}", val_s, guard, field);
            }
        }
        // Implicit-self whole-field reassignment (`kept = p` inside a method): same as
        // `self.kept = p`, so the actor/guard/observed wrapping below applies too.
        if let ExprKind::Var(n) = &target.kind {
            if n != "self" && !self.known_local_vars.contains(n.as_str())
                && !self.fn_current_params.contains_key(n.as_str())
            {
                if let Some(st) = self.self_type.as_deref() {
                    let key = format!("{}::{}", st, n);
                    if self.struct_mutex_fields.contains(&key)
                        || self.struct_mutex_task_fields.contains(&key)
                        || self.struct_rwlock_fields.contains(&key)
                        || self.struct_rwlock_task_fields.contains(&key)
                        || self.observed_fields.contains_key(&key)
                        || self.struct_fields.get(st).and_then(|fs| fs.iter().find(|(f, _)| f == n))
                            .is_some_and(|(_, t)| matches!(t.without_mut(), Type::Qualified(i, OwnerQual::Shared | OwnerQual::Owned)
                                if matches!(i.as_ref(), Type::Named(sn) if self.struct_fields.contains_key(sn.as_str()))))
                    {
                        let self_target = Expr {
                            kind: ExprKind::Field(
                                Box::new(Expr { kind: ExprKind::Var("self".into()), line: target.line, col: target.col, len: 0 }),
                                n.clone()),
                            line: target.line, col: target.col, len: target.len,
                        };
                        return self.emit_expr_assign(&self_target, value);
                    }
                }
            }
        }
        // Whole-field reassignment of an 'actor/'guard(/'observed)-qualified field:
        // `self.field = expr` (or `outer_var.field = expr` for a mut/var mut struct
        // param/local) — `field` itself IS the wrapped value being replaced, unlike
        // the "self.worker.field = v" / "self.data.field = v" branches above (which
        // write into a field *reached through* an already-locked mutex/rwlock field)
        // or the `.value`-escape-hatch branch below (which writes into an 'observed
        // field's *inner* field). Without this, the RHS falls through to a plain,
        // unwrapped assignment that doesn't type-check against the field's real
        // `Arc<Mutex<T>>`/`Arc<RwLock<T>>`/`BoringObserved<V>` Rust type — confirmed
        // via a real `cargo build` E0308 (`self.model = FormModel::new();` against a
        // field whose Rust type is `Arc<Mutex<FormModel>>`). Wrap the RHS the same way
        // construction already does (`emit_actor_new`/`emit_guard_new`/
        // `wrap_observed_base` — see emit_struct.rs's per-field-default init).
        //
        // Guarded against double-wrapping the one case that already worked before
        // this fix: assigning an existing actor/guard/observed-typed *variable*
        // straight into the field (`self.model = otherActorVar`) — that RHS is
        // already the wrapped handle, not a raw base value, and the generic fallback
        // further below already special-cases it (auto-`.clone()` for the mutex-var
        // case; observed-local reassignment isn't otherwise supported yet either way).
        if let ExprKind::Field(obj, field) = &target.kind {
            if let Some(sn) = self.resolve_struct_name(obj) {
                let key = format!("{}::{}", sn, field);
                let rhs_already_wrapped = matches!(&value.kind, ExprKind::Var(vn)
                    if self.is_mutex_local(vn.as_str())
                        || self.var_mutex_task_types.contains(vn.as_str())
                        || self.is_rwlock_local(vn.as_str())
                        || self.var_rwlock_task_types.contains(vn.as_str())
                        || self.observed_locals.contains_key(vn.as_str()));
                // RHS is itself an actor/guard/observed-qualified *field*
                // (`memo.memory = rt.layoutMemory`): already the wrapped handle, so
                // alias it (the fallback `.clone()` bumps the refcount) instead of
                // wrapping it a second time.
                let rhs_is_wrapped_field = matches!(&value.kind, ExprKind::Field(vobj, vfield)
                    if self.resolve_struct_name(vobj).is_some_and(|vsn| {
                        let vk = format!("{}::{}", vsn, vfield);
                        self.struct_mutex_fields.contains(&vk)
                            || self.struct_mutex_task_fields.contains(&vk)
                            || self.struct_rwlock_fields.contains(&vk)
                            || self.struct_rwlock_task_fields.contains(&vk)
                            || self.observed_fields.contains_key(&vk)
                    }));
                if rhs_is_wrapped_field {
                    let obj_s = self.emit_expr(obj);
                    let rhs = self.emit_expr(value);
                    return format!("{}.{} = {}", obj_s, field, rhs);
                }
                // `'shared`/`'owned` struct-typed field (`Arc<T>`/`Box<T>`): wrap the RHS the way
                // `let T'shared x = v` does (an already-qualified value is aliased, not re-wrapped).
                if !rhs_already_wrapped && !rhs_is_wrapped_field {
                    let fty = self.struct_fields.get(sn.as_str())
                        .and_then(|fs| fs.iter().find(|(f, _)| f == field))
                        .map(|(_, t)| t.clone());
                    if let Some(rhs) = fty.as_ref().and_then(|t| self.emit_qualified_struct_store(t, value)) {
                        if !matches!(fty.as_ref().map(|t| t.without_mut()), Some(Type::Qualified(_, OwnerQual::Actor))) {
                            let obj_s = self.emit_expr(obj);
                            return format!("{}.{} = {}", obj_s, field, rhs);
                        }
                    }
                }
                if !rhs_already_wrapped {
                    if let Some((inner_struct_name, base)) = self.observed_fields.get(&key).cloned() {
                        let obj_s = self.emit_expr(obj);
                        let raw = self.emit_expr_owned(value);
                        let wrapped = self.wrap_observed_base(&inner_struct_name, &base, &raw);
                        return format!("{}.{} = BoringObserved::new({})", obj_s, field, wrapped);
                    }
                    let is_actor = self.struct_mutex_fields.contains(&key);
                    let is_actor_task = self.struct_mutex_task_fields.contains(&key);
                    let is_guard = self.struct_rwlock_fields.contains(&key);
                    let is_guard_task = self.struct_rwlock_task_fields.contains(&key);
                    if is_actor || is_actor_task || is_guard || is_guard_task {
                        let obj_s = self.emit_expr(obj);
                        let raw = self.emit_expr_owned(value);
                        let wrapped = if is_actor_task {
                            self.emit_actor_task_new(&raw)
                        } else if is_actor {
                            self.emit_actor_new(&raw)
                        } else if is_guard_task {
                            self.emit_guard_task_new(&raw)
                        } else {
                            self.emit_guard_new(&raw)
                        };
                        return format!("{}.{} = {}", obj_s, field, wrapped);
                    }
                }
            }
        }
        // Observed field write via the `.value` escape hatch: `c.value.field = v` /
        // `self.field.value.field2 = v` — the write-position counterpart of
        // `try_emit_observed_value_field_read` (emit_methods.rs); see its doc for why
        // this needs its own dispatch rather than falling through to a plain
        // `obj.value.field = v` emission for an `'actor'observed`/`'guard'observed`
        // base. Evaluate the RHS into a temp *before* taking the lock/borrow guard,
        // same reasoning as the Mutex/RwLock field-write branches above (a self-read
        // through the same lock in the RHS would otherwise deadlock).
        if let ExprKind::Field(obj, field) = &target.kind {
            if let Some((receiver, struct_name, base)) = self.resolve_observed_value_base(obj) {
                if let Some(locked) = self.observed_locked_base(&receiver, &struct_name, &base) {
                    let val_s = self.emit_expr_owned(value);
                    return format!("{{ let __v = {}; let mut __g = {}; __g.{} = __v; }}", val_s, locked, field);
                }
            }
        }
        // Diagnostic: assigning to a field of a non-`mut` struct parameter.
        if let ExprKind::Field(obj, field) = &target.kind {
            if let ExprKind::Var(v) = &obj.kind {
                if v != "self"
                    && self.fn_current_params.contains_key(v.as_str())
                    && (!self.fn_current_params_mut.contains(v.as_str()) || self.fn_current_params_rebind_only.contains(v.as_str()))
                    && !self.is_mutex_local(v.as_str())
                    && !self.var_mutex_task_types.contains(v.as_str())
                    && !self.is_rwlock_local(v.as_str())
                    && !self.var_rwlock_task_types.contains(v.as_str())
                {
                    let struct_name = self.param_direct_struct_name(v.as_str());
                    if let Some(sn) = struct_name {
                        if self.struct_fields.contains_key(sn.as_str()) {
                            let line = self.fn_current_param_lines.get(v.as_str()).copied().unwrap_or(0);
                            let col = self.fn_current_param_cols.get(v.as_str()).copied().unwrap_or(0);
                            self.push_error(line, col, format!("`{}` is not declared `mut` — cannot assign to field `.{}` on an immutable binding; fix: declare the parameter as `mut {} {}` or `var mut {} {}`", v, field, sn, v, sn, v));
                        }
                    }
                } else if v != "self"
                    && !self.fn_current_params.contains_key(v.as_str())
                    && self.known_local_vars.contains(v.as_str())
                    && !self.content_mutable_local_vars.contains(v.as_str())
                    && self.mut_checked_local_vars.contains(v.as_str())
                    && !self.is_mutex_local(v.as_str())
                    && !self.var_mutex_task_types.contains(v.as_str())
                    && !self.is_rwlock_local(v.as_str())
                    && !self.var_rwlock_task_types.contains(v.as_str())
                {
                    // Same diagnostic as above, for a plain local binding rather
                    // than a parameter — see the matching comment in
                    // `emit_methods.rs`'s `emit_method_call_fallback`.
                    let struct_name = self.local_struct(v)
                        .or_else(|| self.local_type(v.as_str()).and_then(|t| {
                            if let crate::ast::Type::Named(n) = t.without_mut() { Some(n.clone()) } else { None }
                        }));
                    if let Some(sn) = struct_name {
                        if self.struct_fields.contains_key(sn.as_str()) {
                            self.push_error(obj.line, obj.col, format!("`{}` is not declared `mut` — cannot assign to field `.{}` on a non-mut binding; fix: declare it `mut {} {}` or `var mut {} {}`", v, field, sn, v, sn, v));
                        }
                    }
                }
            } else if let ExprKind::Index(inner_obj, _idx) = &obj.kind {
                // `arr[i].field = v` — same permission as `arr[i].method()`
                // (see the matching check in `emit_methods.rs`'s
                // `emit_method_call_fallback`): the collection's own declared
                // element type must grant `mut`.
                if let ExprKind::Var(coll_name) = &inner_obj.kind {
                    if let Some(coll_ty) = self.local_type(coll_name.as_str()) {
                        if let Some(elem_ty) = coll_ty.index_element_type() {
                            if !elem_ty.grants_mut() {
                                self.push_error(obj.line, obj.col, format!(
                                    "cannot assign to field `.{}` on an element of `{}` — its declared element type doesn't grant content mutation; declare it `[mut T]`/`{{K = mut V}}`",
                                    field, coll_name
                                ));
                            }
                        }
                    }
                }
            }
        }
        // Diagnostic: assigning to a non-reassignable (`let`/`mut`, not
        // `var`/`var mut`) struct field from outside the struct's own
        // methods. Independent of the owner-mut checks just above (a field
        // can be legally *reachable* through a `mut`/`var mut` owner and
        // still not be reassignable, if the field's own declaration is
        // `let`/`mut` rather than `var`) — `boring run`'s interpreter
        // already rejects this (`methods.rs::assign`'s "cannot assign to
        // immutable field" check); this mirrors it here so `boring build`
        // doesn't silently transpile an illegal reassignment through a
        // `let`/`mut` field with no diagnostic at all (a real gap found
        // while finalizing docs/book.md). `self.field = v` is
        // untouched — every self-write path above already handles it
        // (transient/mutex/rwlock fields) or falls through unchecked,
        // matching today's behavior for in-method writes (mirrors
        // `methods.rs::assign`'s own `binding_name != "self"` exemption).
        // Shared with the mutex/rwlock "whole outer var is itself actor/guard
        // qualified" fast paths above (`check_field_reassignable_via_var`) — those
        // `return` before ever reaching here, so they call the same check directly.
        if let ExprKind::Field(obj, field) = &target.kind {
            self.check_field_reassignable_via_var(obj, field);
        }
        // Compound assignment: `x = x op rhs` → `x op= rhs` (idiomatic Rust).
        // Detected by matching BinOp(op, lhs_copy, rhs) where lhs_copy emits the same
        // string as target — safe because the parser already desugared `x op= rhs`.
        // Exception: string addition (`Arc<str>` does not implement `AddAssign`).
        if let ExprKind::BinOp(op, lhs_copy, rhs) = &value.kind {
            let is_string_add = matches!(op, BinOp::Add)
                && (self.is_string_expr(lhs_copy)
                    || self.is_string_expr(rhs)
                    || self.is_string_expr(target)
                    || matches!(&target.kind, ExprKind::Var(v)
                        if self.local_type(v.as_str())
                            .map(|t| matches!(t, Type::Named(n) if n == "string"))
                            .unwrap_or(false)));
            if !is_string_add {
                // Integer overflow (same rationale as emit_expr_binop's wrapping
                // branch): `x += y`/`-=`/`*=` must wrap on overflow like the
                // interpreter, but Rust has no `wrapping_add_assign` — desugar to a
                // full reassignment `x = x.wrapping_add(y)` instead of `x += y`.
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul) {
                    let wrap_on_sub_ok = |ty: &str| !matches!(op, BinOp::Sub) || is_signed_integer_rust_type(ty);
                    if let Some(int_ty) = self.integer_binop_type(lhs_copy, rhs).filter(|t| wrap_on_sub_ok(t)) {
                        let wrap_method = match op {
                            BinOp::Add => "wrapping_add",
                            BinOp::Sub => "wrapping_sub",
                            BinOp::Mul => "wrapping_mul",
                            _ => unreachable!(),
                        };
                        self.in_lhs_assign.set(true);
                        let target_s = self.emit_expr(target);
                        let lhs_s    = self.emit_expr(lhs_copy);
                        self.in_lhs_assign.set(false);
                        if target_s == lhs_s {
                            // Same "cast unless confirmed already `int_ty`" rule as
                            // emit_expr_binop's wrapping branch (see its comment) —
                            // needed for the receiver too, e.g. an unannotated
                            // `let mut sum = 0` local reassigned as `sum += n`
                            // would otherwise leave `sum.wrapping_add(...)`
                            // ambiguous (E0689). The plain `target_s` (uncast)
                            // still has to be used as the assignment's own lvalue.
                            let lhs_ty = self.get_expr_rust_type(lhs_copy);
                            let recv_s = if lhs_ty.as_deref() == Some(int_ty.as_str()) { target_s.clone() } else { format!("({} as {})", target_s, int_ty) };
                            let rhs_ty  = self.get_expr_rust_type(rhs);
                            let rhs_raw = self.emit_expr_owned(rhs);
                            let rhs_s = if rhs_ty.as_deref() == Some(int_ty.as_str()) { rhs_raw } else { format!("({} as {})", rhs_raw, int_ty) };
                            return format!("{} = {}.{}({})", target_s, recv_s, wrap_method, rhs_s);
                        }
                    }
                }
                // `xs = xs + [y]` / `xs += [y]` on an array: `Vec` has no `AddAssign`.
                if matches!(op, BinOp::Add)
                    && (matches!(&rhs.kind, ExprKind::Array(_))
                        || matches!(self.resolve_expr_type(lhs_copy), Some(Type::Array(_))))
                    && matches!(self.resolve_expr_type(lhs_copy), Some(Type::Array(_)))
                {
                    self.in_lhs_assign.set(true);
                    let target_s = self.emit_expr(target);
                    let lhs_s    = self.emit_expr(lhs_copy);
                    self.in_lhs_assign.set(false);
                    if target_s == lhs_s {
                        let rhs_s = self.emit_expr(rhs);
                        return format!("{} = [{}.as_slice(), ({}).as_slice()].concat()", target_s, target_s, rhs_s);
                    }
                }
                let compound_op = match op {
                    BinOp::Add => Some("+="),
                    BinOp::Sub => Some("-="),
                    BinOp::Mul => Some("*="),
                    BinOp::Div => Some("/="),
                    BinOp::Rem => Some("%="),
                    _ => None,
                };
                if let Some(op_str) = compound_op {
                    // Emit both sides in lhs-assign mode: `target` because it's the
                    // actual compound-assign target (e.g. `mel[i] /= 4.0` must not
                    // become `mel[i].clone() /= 4.0` -- clone() isn't an lvalue), and
                    // `lhs_copy` (the parser's desugared duplicate of the same target)
                    // to match, so the equality check below still lines up.
                    self.in_lhs_assign.set(true);
                    let target_s = self.emit_expr(target);
                    let lhs_s    = self.emit_expr(lhs_copy);
                    self.in_lhs_assign.set(false);
                    if target_s == lhs_s {
                        let mut rhs_s = self.emit_expr_owned(rhs);
                        // `half::f16` has no `+= {float}`: an untyped numeric literal on the
                        // right of a float16 compound assignment must be materialized as f16.
                        if self.infer_float_width(lhs_copy) == Some("f16")
                            && (matches!(&rhs.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_))
                                || matches!(&rhs.kind, ExprKind::UnaryOp(UnaryOp::Neg, inner)
                                    if matches!(inner.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_))))
                        {
                            rhs_s = format!("half::f16::from_f32(({}) as f32)", rhs_s);
                        }
                        // `acc += 0.1` on a fixed-point target: the literal takes its format.
                        if let Some(fmt) = self.fixed_fmt_of_expr(lhs_copy) {
                            if let Some(lit) = self.emit_fixed_literal(rhs, &fmt) {
                                rhs_s = lit;
                            }
                        }
                        // `count += xs.len()` on an `int` field: `len()` is a `uint` (`usize`) and Rust has
                        // no `isize += usize`. (A local target already goes through the wrapping
                        // branch above, which casts.) Cast the right side to the target's integer
                        // type when both sides are integers of different types.
                        if let (Some(lt), Some(rt)) = (self.compound_int_rust_type(lhs_copy, None), self.compound_int_rust_type(rhs, Some(&rhs_s))) {
                            if lt != rt {
                                rhs_s = format!("(({}) as {})", rhs_s, lt);
                            }
                        }
                        return format!("{} {} {}", target_s, op_str, rhs_s);
                    }
                }
            }
        }
        // Diagnostic: index-assignment into a `string` receiver (`s[i] = "x"`,
        // `s[a..<b] = "..."`). docs/book.md says plainly "strings are immutable;
        // every method returns a new value" -- Rust's own string types (`Arc<str>`/
        // `Rc<str>`/`str`/`String`) back that up structurally: none of them
        // implement `IndexMut`, so there is no in-place single-character (or
        // range) mutation to lower this to. Before this check, `emit_expr_index`'s
        // sibling logic just below (the array-index LHS case) had no
        // string-vs-array distinction and silently emitted `Vec`-style
        // `s[i as usize] = ...` codegen -- `boring build` reported success while
        // the generated `cargo build` failed on `str`/`Arc<str>` not implementing
        // `Index<usize>` (`SliceIndex<str>` is not implemented for `usize`), the
        // same "confusing downstream rustc error" pattern this project has fixed
        // repeatedly for other gaps. Rejecting it here instead gives a clear,
        // boring-level compile error that halts `boring build` before cargo ever
        // runs (see `main.rs`'s `!out.errors.is_empty()` checks) and points at the
        // real fix: rebuild the string via slicing/concatenation.
        if let ExprKind::Index(recv, idx) = &target.kind {
            if self.index_receiver_is_string(recv) {
                let is_range = matches!(&idx.kind, ExprKind::SliceRange { .. });
                self.push_error(target.line, target.col, format!(
                    "cannot assign into a `string` via index{} -- strings are immutable in \
                     boring (every string method returns a new value, see docs/book.md); \
                     fix: build a new string instead (e.g. slice out the parts you want to \
                     keep and concatenate them with the replacement) and reassign it, rather \
                     than mutating in place",
                    if is_range { " range" } else { "" },
                ));
                // Return immediately rather than falling through to the generic
                // index-assignment codegen below: for the range case (`idx` is a
                // bare `SliceRange`), that codegen calls `self.emit_expr(idx)` on
                // it directly -- valid only *inside* `emit_expr_index`'s own
                // dedicated handling, which unwraps `SliceRange` itself rather
                // than recursing into `emit_expr` for it (see its doc comment) --
                // and `emit_expr`'s top-level dispatch has no arm for a bare
                // `SliceRange`, so it hits an internal panic ("SliceRange cannot
                // appear outside an index expression"). That panic is a
                // pre-existing, string-independent gap (confirmed: it fires for
                // `arr[a..<b] = [...]`  on a plain array too, not just strings) --
                // out of scope here, but this `return` keeps this diagnostic from
                // reaching it now that a string receiver takes this path too. The
                // value returned is never used: `self.errors` is now non-empty, so
                // `main.rs` reports the error and exits before this string sees a
                // Rust compiler.
                return String::new();
            }
        }
        // Range-index assignment into a non-string collection: `arr[a..<b] = [...]`.
        // No existing documented semantics for this (new design surface — see
        // CHANGELOG.md) -- chosen to mirror Python's `list[a:b] = [...]`, i.e. the
        // replacement need not be the same length as the range (grows/shrinks the
        // array). Rust's own `IndexMut`-based range assignment (`v[a..b] = *rhs`)
        // requires the replacement to be an unsized slice of the *exact* same
        // length (panics otherwise) -- `Vec::splice(range, replacement)` is the
        // general lowering Rust actually offers for a Python-style resize.
        // `idx_expr.kind` reaches here as a bare `ExprKind::SliceRange`, which
        // `self.emit_expr` has no dispatch arm for (see its panic arm, "SliceRange
        // cannot appear outside an index expression") -- this must build the range
        // string itself, the same way `emit_expr_index`'s own dedicated
        // `SliceRange` branch does, rather than recursing into `emit_expr`.
        if let ExprKind::Index(arr_obj, idx_expr) = &target.kind {
            if let ExprKind::SliceRange { start, end, inclusive } = &idx_expr.kind {
                let cast_idx = |raw: String, e: &Expr| -> String {
                    match &e.kind {
                        ExprKind::Int(_) | ExprKind::Var(_) | ExprKind::BinOp(..) | ExprKind::Field(..)
                | ExprKind::Call(..) | ExprKind::MethodCall(..) | ExprKind::GenericCall(..)
                | ExprKind::Cast(..) | ExprKind::UnaryOp(..) | ExprKind::Else(..) | ExprKind::If(..) | ExprKind::Match(..) =>
                            format!("({}) as usize", raw),
                        _ => raw,
                    }
                };
                let start_s = start.as_deref().map(|e| cast_idx(self.emit_expr(e), e));
                let end_s   = end.as_deref().map(|e| cast_idx(self.emit_expr(e), e));
                let dots = if *inclusive { "..=" } else { ".." };
                let range_s = match (start_s, end_s) {
                    (Some(s), Some(e)) => format!("{s}{dots}{e}"),
                    (Some(s), None)    => format!("{s}.."),
                    (None,    Some(e)) => format!("{dots}{e}"),
                    (None,    None)    => "..".to_string(),
                };
                let obj_s = self.emit_expr(arr_obj);
                let val_s = self.emit_expr_owned(value);
                return format!("{}.splice({}, {})", obj_s, range_s, val_s);
            }
        }
        // Subscript write on a top-level mutable `var` global: `G[i] = v` / `G[k] = v`. Index, key
        // and value are all evaluated before the write lock is taken (they may read the same
        // non-reentrant Mutex), then the write goes through the guard.
        if let ExprKind::Index(g_obj, idx) = &target.kind {
            if let ExprKind::Var(g) = &g_obj.kind {
                if self.global_vars_used_in_fns.contains(g.as_str())
                    && !matches!(idx.kind, ExprKind::SliceRange { .. })
                {
                    let lock = format!("{}.lock().unwrap_or_else(|e| e.into_inner())", g.to_uppercase());
                    let val_s = self.emit_expr_owned(value);
                    if self.dict_vars.contains(g.as_str()) {
                        let key_owned = self.emit_dict_key_owned(idx);
                        return format!("{{ let __k = {key_owned}; let __v = {val_s}; {lock}.insert(__k, __v); }}");
                    }
                    let raw_idx = self.emit_expr(idx);
                    return format!("{{ let __i = ({raw_idx}) as usize; let __v = {val_s}; {lock}[__i] = __v; }}");
                }
            }
        }
        // `t.named[k] = closure` / `t.many[i] = closure` on a `{K=Seed}` / `[Seed]` field: the
        // closure is stored behind the field's handle.
        if let ExprKind::Index(coll, idx) = &target.kind {
            if !matches!(idx.kind, ExprKind::SliceRange { .. }) {
                if let (Some((is_dict, _)), Some(fnty)) = (self.fn_coll_expr(coll), self.fn_coll_elem_type(coll)) {
                    let val_s = self.emit_fn_field_value(&fnty, value);
                    let coll_s = self.emit_expr(coll);
                    if is_dict {
                        return format!("{}.insert({}, {})", coll_s, self.emit_dict_key_owned(idx), val_s);
                    }
                    return format!("{}[({}) as usize] = {}", coll_s, self.emit_expr(idx), val_s);
                }
            }
        }
        // `memo.memory.placed[k] = v`: dict held by the struct behind an `'actor` field.
        if let ExprKind::Index(coll_obj, key) = &target.kind {
            if !matches!(key.kind, ExprKind::SliceRange { .. }) {
                if let Some((r, sub, Type::Dict(..))) = self.actor_subfield_collection(coll_obj) {
                    let val_s = self.emit_expr_owned(value);
                    let guard = self.lock_field_write(&r);
                    let key_owned = self.emit_dict_key_owned(key);
                    return format!("{{ let __k = {}; let __v = {}; {}.{}.insert(__k, __v); }}", key_owned, val_s, guard, sub);
                }
            }
        }
        // `field[k] = v` / `field[i] = v` on a collection behind an `'actor` field: key and
        // value are evaluated before the write guard is taken (they may read the same field).
        if let ExprKind::Index(coll_obj, key) = &target.kind {
            if !matches!(key.kind, ExprKind::SliceRange { .. }) {
                if let Some((r, coll_ty)) = self.actor_collection_field(coll_obj) {
                    let val_s = self.emit_expr_owned(value);
                    let guard = self.lock_field_write(&r);
                    return if matches!(coll_ty, Type::Dict(..)) {
                        let key_owned = self.emit_dict_key_owned(key);
                        format!("{{ let __k = {}; let __v = {}; {}.insert(__k, __v); }}", key_owned, val_s, guard)
                    } else {
                        let idx_s = self.emit_expr(key);
                        format!("{{ let __i = ({}) as usize; let __v = {}; {}[__i] = __v; }}", idx_s, val_s, guard)
                    };
                }
            }
        }
        // Dict subscript assignment: dict[key] = val → dict.insert(key_owned, val)
        if let ExprKind::Index(dict_obj, key) = &target.kind {
            if let ExprKind::Var(dict_name) = &dict_obj.kind {
                if self.dict_vars.contains(dict_name.as_str()) {
                    let key_owned = self.emit_dict_key_owned(key);
                    let val_s = self.emit_dict_value_store(dict_obj, value);
                    return format!("{}.insert({}, {})", dict_name, key_owned, val_s);
                }
            }
            // obj.field[key] = val → obj.field.insert(key_owned, val)
            // `obj` may be `self` or any other struct-typed var/param reached from
            // outside the struct's own methods -- e.g. a `var Registry registry`
            // parameter on a free function assigning into `registry.table[key]`.
            // `resolve_struct_name` already special-cases `self` (matching the old
            // self-only check below) and resolves any other `Var`/`Field` chain via
            // `var_struct_types`/`var_types`, so one branch now covers both instead
            // of silently falling through to the generic read-expression path (which
            // used to emit an invalid `.clone()`-as-assignment-target for the
            // non-self case).
            if let ExprKind::Field(inner_obj, field_name) = &dict_obj.kind {
                // Falls back to `resolve_expr_struct_type`, which also sees through Bevy's
                // deref-transparent wrappers (`ResMut<Cache> cache` -> `Cache`) that
                // `resolve_struct_name` can't resolve; without it the assignment fell
                // through to the update-existing-key (`get_mut().expect`) codegen.
                let is_dict_field = self.resolve_struct_name(inner_obj)
                    .or_else(|| self.resolve_expr_struct_type(inner_obj))
                    .and_then(|t| self.struct_fields.get(t.as_str())
                        .and_then(|fields| fields.iter().find(|(n, _)| n == field_name))
                        .map(|(_, ty)| matches!(ty.without_mut(), Type::Dict(..))))
                    .unwrap_or(false);
                if is_dict_field {
                    let key_owned = self.emit_dict_key_owned(key);
                    let val_s = self.emit_dict_value_store(dict_obj, value);
                    // `d[k].field[k2] = v`: the element is a place (`get_mut`), not a clone.
                    let in_place = matches!(&inner_obj.kind, ExprKind::Index(..));
                    let old = self.in_lhs_assign.replace(in_place || self.in_lhs_assign.get());
                    let obj_s = self.emit_expr(inner_obj);
                    self.in_lhs_assign.set(old);
                    return format!("{}.{}.insert({}, {})", obj_s, field_name, key_owned, val_s);
                }
            }
            // `slot.value[key] = v` on a lowered view's `Slot<{K=V}>` state cell: `insert` through
            // the cell's lock. Key and value are evaluated first, so a value that reads the same
            // cell (`counts[k] = counts.length`) doesn't re-lock it while the write guard is held.
            if matches!(&dict_obj.kind, ExprKind::Field(_, f) if f == "value") && self.expr_is_dict(dict_obj) {
                let key_owned = self.emit_dict_key_owned(key);
                let val_s = self.emit_dict_value_store(dict_obj, value);
                let old = self.in_lhs_assign.replace(true);
                let place_s = self.emit_expr(dict_obj);
                self.in_lhs_assign.set(old);
                return format!("{{ let __k = {key_owned}; let __v = {val_s}; {place_s}.insert(__k, __v); }}");
            }
            // Implicit self: `table[key] = v` inside a struct method where `table` is
            // itself a dict-typed struct field (no explicit `self.` prefix) — same
            // implicit-self resolution the read path already does in the `ExprKind::Var`
            // arm of `emit_expr` above, which this assignment-target path never checked.
            if let ExprKind::Var(field_name) = &dict_obj.kind {
                if !self.known_local_vars.contains(field_name.as_str()) {
                    let is_dict_field = self.self_type.as_ref()
                        .and_then(|t| self.struct_fields.get(t))
                        .and_then(|fields| fields.iter().find(|(n, _)| n == field_name))
                        .map(|(_, ty)| matches!(ty.without_mut(), Type::Dict(..)))
                        .unwrap_or(false);
                    if is_dict_field {
                        let key_owned = self.emit_dict_key_owned(key);
                        let val_s = self.emit_dict_value_store(dict_obj, value);
                        return format!("self.{}.insert({}, {})", field_name, key_owned, val_s);
                    }
                }
            }
            // Chained double-index assignment on a dict-of-dicts, with no
            // intermediate local: `local_table[k1][k2] = v`. Here `dict_obj`
            // (`local_table[k1]`) is itself an `Index` expr, not `Var`/`Field`,
            // so none of the branches above match and this used to fall through
            // to the generic array-index LHS codegen further down — `(k2) as usize`
            // array indexing, which doesn't type-check against a real `HashMap`
            // value. `expr_is_dict(dict_obj)` (now `Index`-aware, see its own doc
            // comment) recognizes `local_table[k1]` as dict-shaped via
            // `local_table`'s declared `{K1={K2=V}}` type; emitting `dict_obj`
            // itself under `in_lhs_assign` reuses `emit_expr_index`'s existing
            // `.get_mut(..).expect("dict key not found")` place-expression path
            // (the same one already used for `d[k].method()`/`d[k] += rhs`) to
            // get a mutable handle on the inner dict, then `.insert()`s into it.
            // Mirrors the interpreter's `assign`'s recursive `ExprKind::Index`
            // semantics: panics if the outer key is absent rather than silently
            // auto-vivifying an empty inner dict.
            // `d[k].field[k2] = v` (a dict-typed field of a dict element) is the same place
            // expression one level deeper: `.get_mut(k)` the element, not a throwaway clone.
            let nested_field_of_index = matches!(&dict_obj.kind, ExprKind::Field(inner, _)
                if matches!(&inner.kind, ExprKind::Index(..)));
            if (matches!(&dict_obj.kind, ExprKind::Index(..)) || nested_field_of_index) && self.expr_is_dict(dict_obj) {
                self.in_lhs_assign.set(true);
                let place_s = self.emit_expr(dict_obj);
                self.in_lhs_assign.set(false);
                let key_owned = self.emit_dict_key_owned(key);
                let val_s = self.emit_dict_value_store(dict_obj, value);
                return format!("{}.insert({}, {})", place_s, key_owned, val_s);
            }
        }
        // emit_expr_owned wraps string literals in Arc::from; falls through for other types
        // For index LHS (arr[i] = v), emit without .clone() since we're writing not reading.
        let target_s = if let ExprKind::Index(arr_obj, idx_expr) = &target.kind {
            let raw_idx = self.emit_expr(idx_expr);
            let idx_s = match &idx_expr.kind {
                ExprKind::Int(_) | ExprKind::Var(_) | ExprKind::BinOp(..) | ExprKind::Field(..)
                | ExprKind::Call(..) | ExprKind::MethodCall(..) | ExprKind::GenericCall(..)
                | ExprKind::Cast(..) | ExprKind::UnaryOp(..) | ExprKind::Else(..) | ExprKind::If(..) | ExprKind::Match(..)
                // Nested index read (`list[cursor[c]] = v`): the element is an `int` (`isize`).
                | ExprKind::Index(..) => format!("({}) as usize", raw_idx),
                _ => raw_idx,
            };
            match &arr_obj.kind {
                // Implicit self: `items[i] = v` inside a struct method where `items` is
                // itself an array-typed (or any non-dict) struct field — mirrors the
                // dict implicit-self branch above; without this, the field name is
                // emitted bare (`items[i] = v`), which is not a local and doesn't
                // compile ("cannot find value `items`").
                ExprKind::Var(arr_name)
                    if !self.dict_vars.contains(arr_name.as_str())
                        && !self.known_local_vars.contains(arr_name.as_str())
                        && self.self_type.as_ref()
                            .and_then(|t| self.struct_fields.get(t))
                            .map(|fields| fields.iter().any(|(n, _)| n == arr_name))
                            .unwrap_or(false) =>
                {
                    format!("self.{}[{}]", arr_name, idx_s)
                }
                ExprKind::Var(arr_name) if !self.dict_vars.contains(arr_name.as_str()) => {
                    format!("{}[{}]", arr_name, idx_s)
                }
                // self.field[i] = v — struct field array element assignment
                ExprKind::Field(inner_obj, field_name)
                    if matches!(&inner_obj.kind, ExprKind::Var(v) if v == "self") =>
                {
                    format!("self.{}[{}]", field_name, idx_s)
                }
                // `other.field[i] = v` (a `mut` param / local binding owning the
                // field): a place expression, so no read-side `.clone()`.
                _ => {
                    let old = self.in_lhs_assign.replace(true);
                    let s = self.emit_expr(target);
                    self.in_lhs_assign.set(old);
                    s
                }
            }
        } else {
            self.in_lhs_assign.set(true);
            let s = self.emit_expr(target);
            self.in_lhs_assign.set(false);
            s
        };
        // Interprocedural GPU residency: a plain (re-)assignment target (a
        // struct field like `self.cache_ca_k`, or an ordinary already-declared
        // local) has no way to opt into staying resident the way a fresh
        // `let` binding does — so a bare call to a `fn_returns_resident`
        // function on the RHS must always materialize here, unless the target
        // is itself a tracked resident local being reassigned (rare, but a
        // real "opt-in stays resident" case: don't force-materialize into it).
        let target_is_resident = matches!(&target.kind, ExprKind::Var(name)
            if self.resident_call_vars.contains_key(name.as_str()))
            || self.expr_is_gpu_resident_field(target);
        // A bare resident local on the RHS (`z = y`) is itself a `BoringKernelArg<T>`:
        // alias it (cheap `Arc::clone`) into a resident target, materialize it by
        // reference into any other target.
        let rhs_resident_var = match &value.kind {
            ExprKind::Var(v) => self.resident_call_vars.get(v.as_str()).map(|ty| (v.clone(), ty.clone())),
            _ => None,
        };
        // A `'kernel'unified`/`'kernel'global` local that stayed a host `Vec<T>` (non-empty
        // literal initialiser) turns this assignment into a blocking device-to-host readback.
        if let ExprKind::Var(name) = &target.kind {
            if !target_is_resident
                && self.is_gpu_target
                && !self.config.is_simd_target
                && self.local_type(name.as_str()).is_some_and(|ty| ty.without_mut().gpu_resident_qual().is_some())
                && (rhs_resident_var.is_some() || self.try_materialize_resident_call(value).is_some())
            {
                self.push_warning(target.line, target.col, format!(
                    "assigning a GPU-resident value to `{name}` forces a device-to-host readback \
                     (a blocking GPU sync): `{name}` is a host array because its initialiser is a literal; \
                     declare it with an empty `[]` initialiser (or initialise it from a resident value) to keep it resident"
                ));
            }
        }
        let rhs_s = if target_is_resident {
            let target_ty = match &target.kind {
                ExprKind::Var(name) => self.resident_call_vars.get(name.as_str()),
                ExprKind::Field(..) => self.struct_field_type_from_expr(target),
                _ => None,
            };
            self.try_emit_gpu_resident_return(value)
                .or_else(|| rhs_resident_var.as_ref().map(|(v, _)| format!("{v}.clone()")))
                .or_else(|| self.try_emit_resident_call_as_kernel_arg(value, target_ty))
                .or_else(|| {
                    if let ExprKind::If(if_stmt) = &value.kind {
                        self.try_emit_gpu_resident_if_expr(if_stmt, target_ty).map(|(code, _)| code)
                    } else {
                        None
                    }
                })
                .or_else(|| self.expr_is_gpu_resident_field(value).then(|| self.emit_expr_owned(value)))
                .or_else(|| match &value.kind {
                    ExprKind::Var(v) if self.gpu_resident_vars.contains_key(v.as_str())
                        || self.current_fn_gpu_arg_param_names.contains(v.as_str()) => Some(format!("{v}.clone()")),
                    _ => None,
                })
                .or_else(|| Some(format!("BoringKernelArg::Host({})", self.emit_expr_owned(value))))
        } else {
            self.try_materialize_resident_call(value)
                .or_else(|| rhs_resident_var.as_ref().map(|(v, ty)| self.materialize_resident_var(v, ty)))
        }.unwrap_or_else(|| {
            // Reassigning a local declared with an ownership-qualified / bare-trait type
            // (`Box`, `Arc`, `Arc<Mutex>`, `Box<dyn Trait>`): coerce the value the same way
            // the declaring `let` did, so `c = Counter(5)` wraps and `c = other` clones/moves.
            if let ExprKind::Var(name) = &target.kind {
                // Whole-binding rebind of a non-scalar `'actor`/`'guard` local
                // (`c = Counter(5)` / `c = other_actor`): replace the handle, not the contents.
                if !self.with_open_names.contains(name.as_str()) {
                    for (guard, is_task, set) in [
                        (false, false, &self.var_mutex_types), (false, true, &self.var_mutex_task_types),
                        (true, false, &self.var_rwlock_types), (true, true, &self.var_rwlock_task_types),
                    ] {
                        if set.contains(name.as_str()) {
                            if let Some(h) = self.existing_lock_handle(value, is_task, guard) {
                                return h;
                            }
                            let raw = self.emit_expr_owned(value);
                            return match (guard, is_task) {
                                (false, false) => self.emit_actor_new(&raw),
                                (false, true) => self.emit_actor_task_new(&raw),
                                (true, false) => self.emit_guard_new(&raw),
                                (true, true) => self.emit_guard_task_new(&raw),
                            };
                        }
                    }
                }
                if self.known_local_vars.contains(name.as_str()) {
                    if let Some(ty) = self.local_type(name.as_str()) {
                        if matches!(ty.without_mut(), Type::Qualified(..)) || self.is_boxed_trait_type(ty) {
                            return self.emit_let_value(Some(ty), value);
                        }
                    }
                }
            }
            let owned = self.emit_expr_owned(value);
            // Strings are immutable shared values: `a = b` must not move `b` (it may be read again).
            if matches!(&value.kind, ExprKind::Var(v) if self.string_vars.contains(v.as_str()) || self.string_arc_vars.contains(v.as_str()))
                && !owned.ends_with(".clone()")
            {
                return format!("{owned}.clone()");
            }
            owned
        });
        // Array-element assignment has no Rust target annotation to coerce an untyped
        // numeric literal for us. Preserve a `[float16]` element's width explicitly,
        // just as a typed `let float16` binding does.
        let rhs_s = if let ExprKind::Index(array, _) = &target.kind {
            let elem_is_f16 = self.resolve_expr_type(array).is_some_and(|ty| {
                matches!(ty.without_mut(), Type::Array(elem)
                    if matches!(elem.without_mut(), Type::Float16)
                        || matches!(elem.without_mut(), Type::Named(name) if name == "float16" || name == "f16"))
            });
            let value_is_f16 = self.infer_float_width(value) == Some("f16");
            if elem_is_f16 && !value_is_f16 {
                format!("half::f16::from_f32(({}) as f32)", rhs_s)
            } else {
                rhs_s
            }
        } else {
            rhs_s
        };
        // When assigning an actor (Arc<Mutex<T>>) variable into a struct field, auto-clone
        // so the original binding remains usable after the assignment. Arc::clone is cheap.
        let rhs_s = if matches!(&target.kind, ExprKind::Field(..))
            && matches!(&value.kind, ExprKind::Var(vn)
                if (self.is_mutex_local(vn.as_str())
                    || self.var_mutex_task_types.contains(vn.as_str()))
                    && !rhs_s.ends_with(".clone()"))
        {
            format!("{}.clone()", rhs_s)
        } else {
            rhs_s
        };
        if let ExprKind::Field(obj, f) = &target.kind {
            if matches!(f.as_str(), "translation" | "scale")
                && (self.resolve_struct_name(obj).map(|sn| sn == "Transform").unwrap_or(false)
                    || (self.in_ecs_query && matches!(&obj.kind, ExprKind::Var(v) if v == "transform" || v.ends_with("_transform"))))
                && matches!(&value.kind, ExprKind::Array(elems) if elems.len() == 3)
            {
                if let ExprKind::Array(elems) = &value.kind {
                    let e0 = self.emit_expr(&elems[0]);
                    let e1 = self.emit_expr(&elems[1]);
                    let e2 = self.emit_expr(&elems[2]);
                    return format!("{} = Vec3::new(({}) as f32, ({}) as f32, ({}) as f32)", self.emit_expr(target), e0, e1, e2);
                }
            }
            if f.as_str() == "custom_size"
                && (self.resolve_struct_name(obj).map(|sn| sn == "Sprite").unwrap_or(false)
                    || (self.in_ecs_query && matches!(&obj.kind, ExprKind::Var(v) if v == "sprite" || v.ends_with("_sprite"))))
                && matches!(&value.kind, ExprKind::Array(elems) if elems.len() == 2)
            {
                if let ExprKind::Array(elems) = &value.kind {
                    let e0 = self.emit_expr(&elems[0]);
                    let e1 = self.emit_expr(&elems[1]);
                    return format!("{} = Some(Vec2::new(({}) as f32, ({}) as f32))", self.emit_expr(target), e0, e1);
                }
            }
        }
        let is_transform_coord = matches!(&target.kind, ExprKind::Field(obj, f)
            if matches!(f.as_str(), "x" | "y" | "z") && (
                self.resolve_struct_name(obj).map(|sn| sn == "Transform").unwrap_or(false)
                || (self.in_ecs_query && matches!(&obj.kind, ExprKind::Var(v) if v == "transform" || v.ends_with("_transform")))
            ));
        let rhs_s = if is_transform_coord {
            format!("({}) as f32", rhs_s)
        } else {
            rhs_s
        };
        // When assigning to an optional-typed target, wrap non-optional RHS in Some().
        // Covers three target shapes:
        //  - a local `var T? x` variable: `x = throws_call()?` → `x = Some(throws_call()?)`.
        //  - an explicit struct field write `obj.field = v` where `field` is declared
        //    `T?` on `obj`'s struct type (any owner: `self`, a `var`/`mut` param, a
        //    local binding — not just `self`).
        //  - the same field write via implicit self (`field = v` inside one of the
        //    struct's own methods, with no explicit `self.` prefix).
        // Without this, a plain-value assignment to a `T?` field transpiled to a bare
        // `obj.field = v;` / `self.field = v;`, which fails to type-check against the
        // field's real `Option<T>` Rust type — the same auto-wrap a `T?`-returning
        // function's own tail expression already gets, just missing here. See
        // docs/optional-field-assign-no-some-wrap-bug.md.
        let target_field_ty: Option<Type> = match &target.kind {
            ExprKind::Field(obj, field) => self.resolve_struct_name(obj)
                .and_then(|sn| self.struct_fields.get(sn.as_str()).cloned())
                .and_then(|fields| fields.into_iter().find(|(n, _)| n == field).map(|(_, ty)| ty)),
            ExprKind::Var(name) if name != "self" && !self.known_local_vars.contains(name.as_str()) => {
                self.self_type.as_ref()
                    .and_then(|sn| self.struct_fields.get(sn.as_str()).cloned())
                    .and_then(|fields| fields.into_iter().find(|(n, _)| n == name).map(|(_, ty)| ty))
            }
            _ => None,
        };
        // Reassignments do not carry a Rust type annotation, so an untyped float
        // literal cannot implicitly narrow to `half::f16`. Apply the destination
        // type just as `emit_let_value` does for a typed declaration. This covers
        // both local variables and explicit/implicit user-struct fields.
        let target_scalar_ty = match &target.kind {
            ExprKind::Var(name) if self.known_local_vars.contains(name.as_str()) => {
                self.local_type(name.as_str())
            }
            _ => target_field_ty.as_ref(),
        };
        let target_is_f16 = target_scalar_ty.is_some_and(|ty| {
            matches!(ty.without_mut(), Type::Float16)
                || matches!(ty.without_mut(), Type::Named(name)
                    if name == "float16" || name == "f16")
        });
        let rhs_s = if target_is_f16 && self.infer_float_width(value) != Some("f16") {
            format!("half::f16::from_f32(({}) as f32)", rhs_s)
        } else {
            rhs_s
        };
        // External types (a real Rust struct Boring never parsed a `struct` declaration for,
        // e.g. Bevy's `Sprite`) never get an entry in `struct_fields` above, so
        // `target_field_ty` is always `None` for one of their fields even when the real field
        // type is `Option<T>` — there's no `Type` to recover since Boring never saw a
        // declaration to record one from. `is_known_external_optional_field` tracks such
        // fields by name only (a hand-verified whitelist, same shape as
        // `is_known_external_tuple_struct`), so fold that in separately alongside the
        // Boring-struct-field `Type::Optional` check below. See
        // docs/optional-field-assign-no-some-wrap-bug.md.
        let target_is_external_optional_field = match &target.kind {
            ExprKind::Field(obj, field) => self.resolve_struct_name(obj)
                .map(|sn| self.is_known_external_optional_field(sn.as_str(), field.as_str()))
                .unwrap_or(false),
            _ => false,
        };
        let target_is_optional_field = target_is_external_optional_field
            || matches!(target_field_ty.as_ref().map(Type::without_mut), Some(Type::Optional(_)));
        let target_is_optional_var = matches!(&target.kind, ExprKind::Var(v)
            if self.optional_vars.contains(v.as_str())
                || self.local_type(v.as_str()).map(|t| matches!(t.without_mut(), Type::Optional(_))).unwrap_or(false));
        let rhs_s = if target_is_optional_var || target_is_optional_field {
            let rhs_already_opt = rhs_s.starts_with("Some(")
                || rhs_s == "None"
                || is_try_optional(value)
                || matches!(&value.kind, ExprKind::Nil)
                || matches!(&value.kind, ExprKind::Var(vn)
                    if self.optional_vars.contains(vn.as_str())
                    || self.local_type(vn.as_str())
                        .map(|t| matches!(t, Type::Optional(_))).unwrap_or(false))
                // RHS is a call to a function that returns Optional — no extra Some() needed.
                || matches!(&value.kind, ExprKind::Call(callee, _)
                    if matches!(&callee.kind, ExprKind::Var(fn_name)
                        if self.fn_return_types.get(fn_name.as_str())
                            .map(|t| matches!(t, Type::Optional(_))).unwrap_or(false)))
                // RHS is a field read of a `T?`-declared field, or a method call whose own
                // declared return type is `T?` (any receiver shape) — e.g.
                // `id = items[1].as_str()` where `as_str()` already returns `string?`.
                // See docs/option-return-double-some-wrap-bug.md.
                || self.expr_is_declared_optional(value)
                || (!is_bare_pop_call(value) && self.is_option_expr(value));
            // `Trait'shared?` field: alias an existing shared pointer rather than moving it out
            // of the local it came from, wrap a concrete implementor.
            let shared_trait_inner = match target_field_ty.as_ref().map(Type::without_mut) {
                Some(Type::Optional(i)) if matches!(i.without_mut(), Type::Qualified(q, OwnerQual::Shared)
                    if matches!(q.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str()))) => Some(i.without_mut().clone()),
                _ => None,
            };
            if rhs_already_opt {
                rhs_s
            } else if let Some(i) = shared_trait_inner {
                format!("Some({})", self.emit_let_value(Some(&i), value))
            } else {
                format!("Some({})", rhs_s)
            }
        } else {
            rhs_s
        };
        format!("{} = {}", target_s, rhs_s)
    }

    /// `try? EXPR` — recognizes builtins that already do their own Result→Option/panic
    /// handling in a plain (non-throws) context (`fromJson<T>(s)`, `fs.read(path)`, and the
    /// other `fs.*` operations — see book.md's own tables), and emits their dedicated
    /// `try?`-aware form directly instead of letting `ExprKind::TryElse`'s generic path
    /// (emit plain, append another `.ok()`) double-handle them. Returns `None` for anything
    /// else, so the caller falls back to the generic handling. See
    /// docs/try-wrap-double-handling-bug.md for the bug this fixes.
    fn emit_try_optional_self_handling_builtin(&self, e: &Expr) -> Option<String> {
        match &e.kind {
            // `try? fromJson<T>(s)` — book.md documents this as identical to the plain
            // form (`serde_json::from_str::<T>(&s).ok()`). Force that plain emission via a
            // sub-transpiler with throws flags cleared, regardless of the ambient context
            // (`try?` may itself appear inside a `throws` function, where the ambient
            // `in_throws` would otherwise route `fromJson` to its `?`-suffixed form instead).
            ExprKind::GenericCall(callee, type_args, args) => {
                if let ExprKind::Var(name) = &callee.kind {
                    if name == "fromJson" {
                        let mut sub = self.make_sub();
                        sub.in_throws = false;
                        sub.in_try_body = false;
                        return Some(sub.emit_generic_call(callee, type_args, args));
                    }
                }
                None
            }
            // `try? fs.read(path)` / `try? fs.write(...)` / etc. — route through the
            // dedicated `.ok()`-suffixed bare-Result form (see emit_methods.rs's
            // `emit_fs_call_try_optional`), which gracefully yields `None` on a real
            // failure instead of `fs.read`'s plain-context `.unwrap()` panicking.
            ExprKind::MethodCall(obj, method, args) => {
                if let ExprKind::Var(v) = &obj.kind {
                    if v == "fs" {
                        return Some(self.emit_fs_call_try_optional(method, args));
                    }
                }
                None
            }
            _ => None,
        }
    }

    pub(crate) fn emit_call(&self, callee: &Expr, args: &[Arg]) -> String {
        if self.in_ecs_query {
            let is_despawn = match &callee.kind {
                ExprKind::DotIdent(d) => d == "despawn",
                ExprKind::Var(v) if !self.known_local_vars.contains(v.as_str()) => v == "despawn",
                ExprKind::Field(base, field) => field == "despawn" && is_ecs_qualifier_obj(base),
                _ => false,
            };
            if is_despawn {
                return "commands.entity(__entity).despawn()".to_string();
            }

            let is_spawn = match &callee.kind {
                ExprKind::DotIdent(d) => d == "spawn",
                ExprKind::Var(v) if !self.known_local_vars.contains(v.as_str()) => v == "spawn",
                ExprKind::Field(base, field) => field == "spawn" && is_ecs_qualifier_obj(base),
                _ => false,
            };
            if is_spawn {
                let args_s = args.iter().map(|a| self.emit_expr(&a.value)).collect::<Vec<_>>().join(", ");
                return if args.len() == 1 {
                    format!("commands.spawn(({},))", args_s)
                } else {
                    format!("commands.spawn(({}))", args_s)
                };
            }

            if let ExprKind::DotIdent(d) = &callee.kind {
                match d.as_str() {
                    "resource" => {
                        if !self.in_ecs_query {
                            self.push_error(
                                callee.line,
                                callee.col,
                                "`.resource` is only allowed inside ECS systems; use `ecs.resource` in regular functions".to_string(),
                            );
                            return "/* invalid .resource outside ECS system */".to_string();
                        }
                        if let Some(arg) = args.first() {
                            let name = self.emit_expr(&arg.value);
                            return format!("res_{}.clone()", name.to_lowercase());
                        }
                    }
                    "mut_resource" => {
                        if !self.in_ecs_query {
                            self.push_error(
                                callee.line,
                                callee.col,
                                "`.mut_resource` is only allowed inside ECS systems; use `ecs.resource` in regular functions".to_string(),
                            );
                            return "/* invalid .mut_resource outside ECS system */".to_string();
                        }
                        if let Some(arg) = args.first() {
                            let name = self.emit_expr(&arg.value);
                            return format!("res_{}", name.to_lowercase());
                        }
                    }
                    _ => {}
                }
            }
        }
        // `t.many[i](x)` on a `[Seed]` field: lock/borrow the element handle, then call.
        if let ExprKind::Index(coll, _) = &callee.kind {
            if let Some((_, req)) = self.fn_coll_expr(coll) {
                let h = self.emit_expr(callee);
                let args_s = self.emit_args(args);
                let multi = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi);
                return match (req, multi) {
                    (true, _) => format!("({})({})", h, args_s),
                    (false, false) => format!("({}.borrow_mut())({})", h, args_s),
                    (false, true) => format!("({}.lock().unwrap())({})", h, args_s),
                };
            }
        }
        if let ExprKind::Var(name) = &callee.kind {
            // Type constructors (PascalCase) — emit as struct literal or ::new()
            let is_type = name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
            if is_type {
                return self.emit_constructor(name, args);
            }
            // Call of an optional fn parameter (`h?.()` after its nil check): through the
            // unwrapped handle.
            if let Some(Type::Fn(_, _, _, false, req)) = self.fn_current_params.get(name.as_str())
                .and_then(|t| self.resolve_opt_fn_field_type(t))
            {
                return self.emit_fn_handle_call(&format!("{}.as_ref().unwrap()", escape_rust_keyword(name)), req, args);
            }
            if self.known_local_vars.contains(name.as_str()) {
                if let Some(req) = self.fn_handle_vars.get(name.as_str()).copied() {
                    return self.emit_fn_handle_call(name, req, args);
                }
            }
            // A bare call of a function-typed field of the enclosing struct (`onCommand(x)`
            // inside a method) is implicit-self field access followed by a call: emit it
            // exactly like `self.onCommand(x)`. A local/param of the same name wins.
            if let Some(sn) = self.self_type.as_ref() {
                if !self.known_local_vars.contains(name.as_str()) {
                    let is_fn_field = self.struct_fields.get(sn.as_str()).is_some_and(|fields| {
                        fields.iter().any(|(f, fty)| f == name && match fty.without_mut() {
                            Type::Fn(..) => true,
                            Type::Named(n) => self.fn_type_aliases.contains_key(n.as_str()),
                            Type::Optional(_) => self.resolve_opt_fn_field_type(fty).is_some(),
                            _ => false,
                        })
                    });
                    if is_fn_field {
                        let self_var = Expr { kind: ExprKind::Var("self".into()), line: callee.line, col: callee.col, len: 0 };
                        let call = Expr {
                            kind: ExprKind::MethodCall(Box::new(self_var), name.clone(), args.to_vec()),
                            line: callee.line, col: callee.col, len: 0,
                        };
                        return self.emit_expr(&call);
                    }
                }
            }
            // A bare call to a sibling method of the enclosing struct (`one(n)` inside
            // `def two`) -- implicit `self` only covers fields (docs/book.md, "Implicit
            // `self`"), so this would be emitted as a free-function call that doesn't exist
            // (rustc E0425). A top-level function or a local/param of the same name wins, so
            // only report when nothing else could be the callee.
            if let Some(sn) = self.self_type.as_ref() {
                if self.struct_method_names.get(sn.as_str()).is_some_and(|ms| ms.contains(name.as_str()))
                    && !self.fn_sigs.contains_key(name.as_str())
                    && !self.known_local_vars.contains(name.as_str())
                {
                    self.push_error(callee.line, callee.col, format!(
                        "cannot call method '{0}' without a receiver inside struct '{1}' — \
                         implicit `self` only applies to fields; write `self.{0}(...)`",
                        name, sn));
                }
            }
            // Built-in async primitives take priority over fn_sigs dispatch.
            // `wait` / `sleep` — emit as tokio::time::sleep (or sleep_until for Instant).
            // Must come before fn_sigs check because wait/timeout are now in fn_sigs
            // (so that DotIdent hints work), but they need to emit tokio:: paths, not
            // a plain `wait(...)` call.
            if (name == "sleep" || name == "wait") && args.len() == 1 && self.in_async {
                let is_instant = expr_is_instant(&args[0].value, &self.instant_vars);
                let type_prefix = if is_instant { "Instant" } else { "Duration" };
                // Resolve leading-dot static call: `.fromSecs(n)` → `Duration::from_secs(n)`
                let arg = self.resolve_dot_with_type(&args[0].value, type_prefix)
                    .unwrap_or_else(|| self.emit_expr(&args[0].value));
                return if is_instant {
                    format!("tokio::time::sleep_until({}).await", arg)
                } else {
                    format!("tokio::time::sleep({}).await", arg)
                };
            }
            // Overloaded function call — select the right mangled name based on arg types.
            if self.overloaded_fn_names.contains(name.as_str()) {
                let overloads = self.fn_overload_decls.get(name.as_str())
                    .cloned()
                    .unwrap_or_default();
                // Try to find a matching overload by type inference.
                let chosen = overloads.iter().find(|decl| {
                    if decl.params.len() != args.len() { return false; }
                    decl.params.iter().zip(args.iter()).all(|(param, arg)| {
                        match &param.ty {
                            None => true,
                            Some(expected_ty) => {
                                // `infer_overload_expr_type` has no case for `.Variant` —
                                // check it against this candidate's actual enum directly
                                // instead of falling into the optimistic-match default,
                                // which used to accept `.Variant` against every candidate.
                                if let ExprKind::DotIdent(variant) = &arg.value.kind {
                                    self.dotident_matches_enum_type(variant, expected_ty)
                                } else {
                                    let inferred = infer_overload_expr_type(
                                        &arg.value,
                                        &self.var_types,
                                        &self.fn_return_types,
                                        &self.struct_fields,
                                    );
                                    let inferred = inferred.or_else(|| self.overload_local_or_method_type(&arg.value));
                                    // A loop variable / call result the quick inference can't type: the
                                    // declared-type walk (or the struct a local is known to hold) can.
                                    let inferred = inferred
                                        .or_else(|| self.resolve_expr_type(&arg.value))
                                        .or_else(|| match &arg.value.kind {
                                            ExprKind::Var(v) => self.local_struct(v).as_ref()
                                                .map(|n| Type::Named(n.clone())),
                                            _ => None,
                                        });
                                    match inferred {
                                        Some(inferred_ty) => types_compatible(expected_ty, &inferred_ty)
                                            || self.struct_implements_param_trait(expected_ty, &inferred_ty),
                                        None => true, // can't determine — optimistically match
                                    }
                                }
                            }
                        }
                    })
                }).or_else(|| overloads.first());

                if let Some(decl) = chosen {
                    let mangled = mangle_overload_name(name, &decl.params);
                    let mut args_s = self.emit_args_coerced_vec(&mangled, args);
                    if self.fns_needing_ecs_context.contains(name.as_str()) {
                        if let Some(arg) = self.emit_ecs_context_arg() {
                            args_s.push(arg);
                        }
                    }
                    let hoisted = Self::hoist_lent_conflicts(&mut args_s);
                    let base = Self::with_hoisted_args(&hoisted, format!("{}({})", mangled, args_s.join(", ")));
                    let is_task = self.in_async && self.task_fns.contains(name.as_str());
                    let propagates = (self.in_try_body || self.in_throws) && self.fn_throws.contains(name.as_str());
                    return match (is_task, propagates) {
                        (true,  true)  => format!("{}.await?", base),
                        (true,  false) => format!("{}.await",  base),
                        (false, true)  => format!("{}?",       base),
                        (false, false) => base,
                    };
                }
            }
            // User-defined functions (and stdlib functions registered in fn_sigs).
            if self.fn_sigs.contains_key(name.as_str()) {
                let mut args_s = self.emit_args_coerced_vec(name, args);
                if self.fns_needing_ecs_context.contains(name.as_str()) {
                    if let Some(arg) = self.emit_ecs_context_arg() {
                        args_s.push(arg);
                    }
                }
                let hoisted = Self::hoist_lent_conflicts(&mut args_s);
                let base = Self::with_hoisted_args(&hoisted, format!("{}({})", escape_rust_keyword(name), args_s.join(", ")));
                let is_task = self.in_async
                    && self.task_fns.contains(name.as_str())
                    && !self.stream_fns.contains(name.as_str());
                let propagates = (self.in_try_body || self.in_throws) && self.fn_throws.contains(name.as_str());
                // Correct ordering: async task calls must be `.await` then `?` (not `?` then `.await`).
                return match (is_task, propagates) {
                    (true,  true)  => format!("{}.await?", base),
                    (true,  false) => format!("{}.await",  base),
                    (false, true)  => format!("{}?",       base),
                    (false, false) => base,
                };
            }
            // Callable struct: `obj(args)` where `obj` is a struct instance with `def ()` / `req ()`.
            // Emit `obj.__call__(args)` — the anonymous method is named `__call__` in Rust.
            if let Some(struct_name) = self.local_struct(name) {
                if self.callable_structs.contains(&struct_name) {
                    let args_s = args.iter().map(|a| self.emit_expr(&a.value)).collect::<Vec<_>>().join(", ");
                    return format!("{}.__call__({})", name, args_s);
                }
            }

            // Special case: `timeout(dur, future_expr)` — the second arg must be a future.
            // `tokio::time::timeout` takes `F: Future`, so the second arg should be the future
            // expression directly (e.g. `tokio::time::sleep(dur)` or a closure async block).
            // When the second arg is a `task expr` (Task node), emit the inner expression
            // directly as a future rather than spawning. This avoids the JoinHandle type mismatch.
            if name == "timeout" && args.len() == 2 && self.in_async {
                // Resolve leading-dot syntax for the duration/deadline argument:
                //   timeout(.fromSecs(5), …)  →  timeout(Duration::from_secs(5), …)
                let is_instant = expr_is_instant(&args[0].value, &self.instant_vars);
                let type_prefix = if is_instant { "Instant" } else { "Duration" };
                let dur = self.resolve_dot_with_type(&args[0].value, type_prefix)
                    .unwrap_or_else(|| self.emit_expr(&args[0].value));
                // For `task inner` args: emit the inner expression directly (already a Future).
                // For async method calls that end with `.await`, wrap in `async move { }` so
                // timeout receives a `Future<Output=T>` rather than the already-awaited value.
                // For plain futures (e.g. tokio::time::sleep): pass through as-is.
                let future_expr = {
                    // `timeout` needs a Future<Output=T>, not an already-awaited value.
                    // Three forms for the second argument:
                    //   task f(args)       — TaskExpr: emit inner expression directly as future
                    //   f                  — Callable<T> (task fn ref): call it as f() to get future
                    //   <already a future> — strip any trailing .await added by the expression emitter
                    let raw = match &args[1].value.kind {
                        ExprKind::Task(inner_e) => self.emit_expr(inner_e),
                        // Bare variable: check if it's a task function — call it to get the future
                        ExprKind::Var(fn_name)
                            if self.task_fns.contains(fn_name.as_str())
                               || self.fn_sigs.contains_key(fn_name.as_str()) =>
                        {
                            // If it's a known task_fn with no args: call it to produce the future
                            if self.task_fns.contains(fn_name.as_str()) {
                                format!("{}()", fn_name)
                            } else {
                                self.emit_expr(&args[1].value)
                            }
                        }
                        // Zero-arg trailing closure `(): body` or `(): fetch()` —
                        // unwrap the body and emit it directly as the future expression.
                        // This handles `timeout(dur): fetch()` → future is `fetch()`, not `|| fetch()`.
                        ExprKind::Closure(params, _, body, _, _) if params.is_empty() => {
                            match body {
                                ClosureBody::Expr(e) => self.emit_expr(e),
                                ClosureBody::Block(stmts) => {
                                    let mut sub = self.make_sub();
                                    sub.in_async = true;
                                    sub.in_throws = false;
                                    sub.emit_body(stmts);
                                    format!("async move {{{}}}", sub.out)
                                }
                            }
                        }
                        _ => self.emit_expr(&args[1].value),
                    };
                    if let Some(stripped) = raw.strip_suffix(".await") {
                        stripped.to_string()
                    } else if let Some(stripped) = raw.strip_suffix(".await?") {
                        stripped.to_string()
                    } else {
                        raw
                    }
                };
                // In a cancellable function: use select! to race future vs timer vs cancel.
                if self.in_cancellable_fn {
                    let timer_fn = if expr_is_instant(&args[0].value, &self.instant_vars) {
                        format!("tokio::time::sleep_until({})", dur)
                    } else {
                        format!("tokio::time::sleep({})", dur)
                    };
                    return if self.in_throws || self.in_try_body {
                        format!(
                            "{{ tokio::select! {{ __boring_r = ({}) => Ok(__boring_r), _ = {} => Err(Box::new(BoringError::Other(std::any::TypeId::of::<Error>(), Box::new(Error::Expired) as Box<dyn BoringVal + Send + Sync>))), _ = __task_cancel.cancelled() => Err(Box::new(BoringError::Other(std::any::TypeId::of::<Error>(), Box::new(Error::Cancelled) as Box<dyn BoringVal + Send + Sync>))), }} }}?",
                            future_expr, timer_fn
                        )
                    } else {
                        format!(
                            "{{ tokio::select! {{ __boring_r = ({}) => Some(__boring_r), _ = {} => None, _ = __task_cancel.cancelled() => None, }} }}",
                            future_expr, timer_fn
                        )
                    };
                }
                // Always add .await — TryElse clears in_throws/in_try_body to avoid adding `?`.
                let base = if expr_is_instant(&args[0].value, &self.instant_vars) {
                    format!("tokio::time::timeout_at({}, {}).await", dur, future_expr)
                } else {
                    format!("tokio::time::timeout({}, {}).await", dur, future_expr)
                };
                // In throws/try context, propagate Elapsed errors with `?`.
                return if self.in_throws || self.in_try_body {
                    format!("{}?", base)
                } else {
                    base
                };
            }
            // Task fn params: calling them produces a future that needs .await.
            // When the param type is also `throws` (returns Future<Output=Result<T,_>>),
            // add `?` in a throws / try context so errors propagate correctly.
            if self.in_async && self.task_vars.contains(name.as_str()) {
                let args_s = self.emit_fn_local_args(name, args);
                let call_s = format!("{}({})", escape_rust_keyword(name), args_s);
                return if self.in_throws || self.in_try_body {
                    format!("{}.await?", call_s)
                } else {
                    format!("{}.await", call_s)
                };
            }
            // Non-task fn params declared as `throws` return Result — add `?` in throws context.
            if (self.in_throws || self.in_try_body) && self.throws_fn_params.contains(name.as_str()) {
                let args_s = self.emit_fn_local_args(name, args);
                let call_s = format!("{}({})", escape_rust_keyword(name), args_s);
                return format!("{}?", call_s);
            }
            if let Some(min) = builtin_min_arity(name) {
                if args.len() < min {
                    self.push_error(callee.line, callee.col, format!(
                        "`{}` expects at least {} argument{}, got {}",
                        name, min, if min == 1 { "" } else { "s" }, args.len(),
                    ));
                    return "todo!(\"invalid argument count\")".to_string();
                }
            }
            return self.emit_builtin_call(name, args);
        }
        // Enum variant constructor: Value.NativeFn(name, val) → Value::NativeFn(name, Box::new(val))
        // for recursive fields. Check if callee is Field(Var(EnumType), VariantName).
        if let ExprKind::Field(obj_expr, variant_name) = &callee.kind {
            if let ExprKind::Var(enum_type) = &obj_expr.kind {
                let key = format!("{}::{}", enum_type, variant_name);
                if self.enum_variant_field_types.contains_key(&key) {
                    return self.emit_enum_variant_ctor(enum_type, variant_name, args);
                }
            }
        }
        let callee_s = self.emit_expr(callee);
        let args_s = match &callee.kind {
            ExprKind::Var(n) => self.emit_fn_local_args(n, args),
            _ => self.emit_args(args),
        };
        format!("{}({})", callee_s, args_s)
    }

    /// `Enum::Variant(args)` for a variant with positional payload fields: each argument is
    /// coerced against its declared field type (`T?` payload wraps a non-nil value in
    /// `Some(...)`, strings are owned, a recursive field is boxed). Shared by the qualified
    /// (`Enum.Variant(x)`) and bare (`Variant(x)`) construction forms — the bare form used to
    /// skip this and passed `7` straight to an `Option<isize>` field (E0308).
    pub(crate) fn emit_enum_variant_ctor(&self, enum_type: &str, variant_name: &str, args: &[Arg]) -> String {
        let key = format!("{}::{}", enum_type, variant_name);
        let field_types = self.enum_variant_field_types.get(&key).cloned().unwrap_or_default();
        let callee_s = key.clone();
        let args_s: Vec<String> = args.iter().enumerate().map(|(i, a)| {
            let raw = self.emit_let_value(field_types.get(i), &a.value);
            // enum variant fields are owned — strip the leading `&` that
            // emit_let_value adds for actor-typed function params.
            let raw = if matches!(field_types.get(i),
                Some(Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask))
            ) {
                raw.strip_prefix('&').unwrap_or(&raw).to_string()
            } else {
                raw
            };
            let rec_key = format!("{}::{}::{}", enum_type, variant_name, i);
            if self.recursive_fields.contains(&rec_key) {
                if matches!(field_types.get(i), Some(Type::Optional(_))) {
                    format!("{}.map(Box::new)", raw)
                } else {
                    format!("Box::new({})", raw)
                }
            } else {
                raw
            }
        }).collect();
        format!("{}({})", callee_s, args_s.join(", "))
    }

    /// The function type of a param/local `name` declared with one (inline or via a `use` alias).
    pub(crate) fn local_fn_type(&self, name: &str) -> Option<Type> {
        self.fn_current_params.get(name).or_else(|| self.local_type(name))
            .and_then(|t| self.resolve_fn_field_type(t))
    }

    /// Arguments of a call of a function-typed param/local (`c("q")`): a string literal is
    /// promoted to the owned string type the fn type's parameter declares (`Arc<str>`/`Rc<str>`),
    /// which the raw `&'static str` would not satisfy. Other arguments are emitted as usual.
    pub(crate) fn emit_fn_local_args(&self, name: &str, args: &[Arg]) -> String {
        let Some(Type::Fn(_, ptys, ..)) = self.local_fn_type(name) else { return self.emit_args(args) };
        args.iter().enumerate().map(|(i, a)| match (&a.value.kind, ptys.get(i)) {
            (ExprKind::Str(_), Some(pty)) if Self::is_string_type(pty) =>
                self.emit_let_value(Some(pty), &a.value),
            _ => self.emit_expr_owned(&a.value),
        }).collect::<Vec<_>>().join(", ")
    }

    /// Emits chained reads on nested maps/dictionaries (`map.get(k1)?.get(k2)`)
    /// without intermediate map cloning (PROP-01).
    pub(crate) fn try_emit_chained_dict_read(&self, expr: &Expr) -> Option<String> {
        enum Step<'a> {
            Get(&'a Expr),
            Field(&'a str),
            Method(&'a str, &'a [Arg]),
        }
        let mut steps = Vec::new();
        let mut curr = expr;
        loop {
            match &curr.kind {
                ExprKind::OptionalMethodCall(inner, method, args) => {
                    if method == "get" && args.len() == 1 {
                        steps.push(Step::Get(&args[0].value));
                    } else {
                        steps.push(Step::Method(method.as_str(), args.as_slice()));
                    }
                    curr = inner;
                }
                ExprKind::OptionalField(inner, field) => {
                    steps.push(Step::Field(field.as_str()));
                    curr = inner;
                }
                _ => break,
            }
        }
        if steps.is_empty() {
            return None;
        }

        let is_root_dict = |e: &Expr| -> bool {
            self.expr_is_dict(e)
                || matches!(
                    self.resolve_expr_type(e).as_ref().map(Type::without_mut),
                    Some(Type::Dict(..))
                )
        };

        let is_opt_dict = |e: &Expr| -> bool {
            matches!(
                self.resolve_expr_type(e).as_ref().map(Type::without_mut),
                Some(Type::Optional(inner)) if matches!(inner.without_mut(), Type::Dict(..))
            )
        };

        let (root_expr, is_dict_lookup) = match &curr.kind {
            ExprKind::MethodCall(dict_expr, method, args)
                if method == "get" && args.len() == 1 && is_root_dict(dict_expr) =>
            {
                steps.push(Step::Get(&args[0].value));
                (dict_expr.as_ref(), true)
            }
            ExprKind::Index(dict_expr, key) if is_root_dict(dict_expr) => {
                steps.push(Step::Get(key.as_ref()));
                (dict_expr.as_ref(), true)
            }
            _ => {
                if is_opt_dict(curr) {
                    (curr, false)
                } else {
                    return None;
                }
            }
        };

        steps.reverse();

        let root_s = self.emit_expr(root_expr);
        let mut code = if is_dict_lookup {
            let Step::Get(k0) = steps[0] else { return None; };
            let k0_s = self.emit_dict_key_borrow(k0);
            format!("{}.get({})", root_s, k0_s)
        } else {
            format!("{}.as_ref()", root_s)
        };

        let remaining = if is_dict_lookup { &steps[1..] } else { &steps[..] };
        if remaining.is_empty() {
            return None;
        }

        for (i, step) in remaining.iter().enumerate() {
            let is_last = i == remaining.len() - 1;
            match step {
                Step::Get(k) => {
                    let k_s = self.emit_dict_key_borrow(k);
                    if is_last {
                        code = format!("{}.and_then(|__v| __v.get({})).cloned()", code, k_s);
                    } else {
                        code = format!("{}.and_then(|__v| __v.get({}))", code, k_s);
                    }
                }
                Step::Field(f) => {
                    if is_last {
                        code = format!("{}.map(|__v| __v.{}.clone())", code, f);
                    } else {
                        code = format!("{}.map(|__v| &__v.{})", code, f);
                    }
                }
                Step::Method(m, args) => {
                    let args_s: Vec<String> = args.iter().map(|a| self.emit_expr_owned(&a.value)).collect();
                    let args_str = args_s.join(", ");
                    if is_last {
                        code = format!("{}.map(|__v| __v.{}({}).clone())", code, m, args_str);
                    } else {
                        code = format!("{}.map(|__v| __v.{}({}))", code, m, args_str);
                    }
                }
            }
        }
        Some(code)
    }

    /// Emits `obj?.method(args)` (turbofish == "") or `obj?.method<T>(args)`
    /// (turbofish == "::<T>") — same 4 branches (shadow-param / managed-mutex /
    /// managed-refcell / plain) as the original inlined `OptionalMethodCall` arm,
    /// just with `turbofish` spliced between `method` and the arg list.
    pub(crate) fn emit_optional_method_call(&self, obj: &Expr, method: &str, args: &[Arg], turbofish: &str) -> String {
        // Use emit_expr_owned so string literals are coerced to Arc<str> (not &str).
        // Without this, opt?.push("hello") would pass &str where Arc<str> is expected.
        let args_s: Vec<String> = args.iter().map(|a| self.emit_expr_owned(&a.value)).collect();
        let obj_s = self.emit_expr(obj);
        let shadow_name_mc = if let ExprKind::Var(v) = &obj.kind {
            self.managed_param_shadows.get(v.as_str()).cloned()
        } else { None };
        let is_managed_mutex = shadow_name_mc.is_none() && if let ExprKind::Var(v) = &obj.kind {
            self.managed_mutex_vars.contains(v.as_str())
        } else { false };
        let is_managed_refcell = if let ExprKind::Var(v) = &obj.kind {
            self.managed_refcell_vars.contains(v.as_str())
        } else { false };
        if let Some(shadow) = shadow_name_mc {
            format!("{}.clone().map(|mut __v| __v.{}{}({}))", shadow, method, turbofish, args_s.join(", "))
        } else if is_managed_mutex {
            // Arc<std::sync::Mutex<T>> — use .lock().unwrap()
            format!("{}.clone().map(|__v| __v.lock().unwrap().{}{}({}))", obj_s, method, turbofish, args_s.join(", "))
        } else if is_managed_refcell {
            // RefCell<T> — use .borrow_mut() for method calls
            format!("{}.clone().map(|__v| __v.borrow_mut().{}{}({}))", obj_s, method, turbofish, args_s.join(", "))
        } else {
            // Use .clone().map(|mut __v| ...) so that &mut self methods can be called.
            // Cloning Option<Box<T>> gives an owned value, and `mut __v` allows &mut deref.
            format!("{}.clone().map(|mut __v| __v.{}{}({}))", obj_s, method, turbofish, args_s.join(", "))
        }
    }

    pub(crate) fn emit_generic_call(&self, callee: &Expr, type_args: &[Type], args: &[Arg]) -> String {
        if let ExprKind::Var(name) = &callee.kind {
            match name.as_str() {
                "channel" => {
                    let ty = type_args.first()
                        .map(|t| self.emit_type(t))
                        .unwrap_or_else(|| "_".to_string());
                    // Capacity: second type arg (channel<T, 32>) or first call arg (channel<T>(cap)).
                    let cap = if type_args.len() >= 2 {
                        match &type_args[1] {
                            crate::ast::Type::Named(n) => n.clone(),
                            other => self.emit_type(other),
                        }
                    } else {
                        args.first()
                            .map(|a| self.emit_expr(&a.value))
                            .unwrap_or_else(|| "0".to_string())
                    };
                    let channel_mod = match self.config.threading {
                        crate::transpiler::ThreadingMode::Single => {
                            self.uses_local_channel.set(true);
                            "local_channel::mpsc"
                        }
                        crate::transpiler::ThreadingMode::Multi  => "tokio::sync::mpsc",
                    };
                    // local_channel::mpsc::channel() is unbounded — no capacity argument.
                    if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                        return format!("{}::channel::<{}>()", channel_mod, ty);
                    }
                    return format!("{}::channel::<{}>({})", channel_mod, ty, cap);
                }
                "oneshot" => {
                    let ty = type_args.first()
                        .map(|t| self.emit_type(t))
                        .unwrap_or_else(|| "_".to_string());
                    return format!("tokio::sync::oneshot::channel::<{}>()", ty);
                }
                "broadcast" => {
                    let ty = type_args.first()
                        .map(|t| self.emit_type(t))
                        .unwrap_or_else(|| "_".to_string());
                    if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                        self.uses_local_broadcast.set(true);
                        return format!("local_broadcast::<{}>()", ty);
                    }
                    let cap = if type_args.len() >= 2 {
                        match &type_args[1] {
                            crate::ast::Type::Named(n) => n.clone(),
                            other => self.emit_type(other),
                        }
                    } else {
                        args.first()
                            .map(|a| self.emit_expr(&a.value))
                            .unwrap_or_else(|| "16".to_string())
                    };
                    return format!("tokio::sync::broadcast::channel::<{}>({})", ty, cap);
                }
                "watch" => {
                    let ty = type_args.first()
                        .map(|t| self.emit_type(t))
                        .unwrap_or_else(|| "_".to_string());
                    let init = args.first()
                        .map(|a| self.emit_expr(&a.value))
                        .unwrap_or_else(|| "Default::default()".to_string());
                    return format!("tokio::sync::watch::channel::<{}>({})", ty, init);
                }
                "timeout" => {
                    // timeout(dur, fut) — contextual:
                    //   cancellable fn  → select! racing future / sleep / cancel token
                    //   throws context  → .await?     (Elapsed propagated as error)
                    //   otherwise       → .await.ok() (returns T?)
                    let dur = args.first()
                        .map(|a| self.emit_expr(&a.value))
                        .unwrap_or_else(|| "Duration::from_secs(0)".to_string());
                    let raw_fut = args.get(1)
                        .map(|a| self.emit_expr(&a.value))
                        .unwrap_or_else(|| "async {}".to_string());
                    // Strip trailing .await so we pass a Future, not its value.
                    let fut = raw_fut.strip_suffix(".await")
                        .or_else(|| raw_fut.strip_suffix(".await?"))
                        .unwrap_or(&raw_fut)
                        .to_string();
                    if self.in_cancellable_fn {
                        return if self.in_throws || self.in_try_body {
                            format!(
                                "{{ tokio::select! {{ __boring_r = ({}) => Ok(__boring_r), _ = tokio::time::sleep({}) => Err(Box::new(BoringError::Other(std::any::TypeId::of::<Error>(), Box::new(Error::Expired) as Box<dyn BoringVal + Send + Sync>))), _ = __task_cancel.cancelled() => Err(Box::new(BoringError::Other(std::any::TypeId::of::<Error>(), Box::new(Error::Cancelled) as Box<dyn BoringVal + Send + Sync>))), }} }}?",
                                fut, dur
                            )
                        } else {
                            format!(
                                "{{ tokio::select! {{ __boring_r = ({}) => Some(__boring_r), _ = tokio::time::sleep({}) => None, _ = __task_cancel.cancelled() => None, }} }}",
                                fut, dur
                            )
                        };
                    }
                    let base = format!("tokio::time::timeout({}, {}).await", dur, fut);
                    return if self.in_throws || self.in_try_body {
                        format!("{}?", base)
                    } else {
                        format!("{}.ok()", base)
                    };
                }
                // from_json<T>(s) → serde_json::from_str::<T>(&s)
                // In a throws/try context propagates the error; otherwise wraps in .ok().
                "fromJson" => {
                    self.uses_serde.set(true);
                    let ty = type_args.first()
                        .map(|t| self.emit_type(t))
                        .unwrap_or_else(|| "_".to_string());
                    let s = args.first()
                        .map(|a| self.emit_expr(&a.value))
                        .unwrap_or_else(|| "\"\"".to_string());
                    let base = format!("serde_json::from_str::<{}>(&{})", ty, s);
                    return if self.in_throws || self.in_try_body {
                        format!("{}?", base)
                    } else {
                        format!("{}.ok()", base)
                    };
                }
                _ => {}
            }
            // A known user struct constructed with an explicit type argument, e.g.
            // `Stack<int>([])` — found wiring `boring.collections`'s `Stack<T>`/`Queue<T>`
            // (docs/cross-project-code-sharing-gap.md's stdlib work): without this check,
            // execution fell straight to the "regular call" fallback below, which ignores
            // struct-ness entirely and emits `Stack::<isize>(vec![])` — invalid Rust for a
            // named-field struct (E0423: "use struct literal syntax instead of calling").
            // `emit_constructor`/`emit_constructor_inner` already build the correct
            // `Name { field: value, ... }` / `Name::new(...)` form for a bare `Stack([])`
            // (no type args) — reuse that and just splice the turbofish onto its head.
            if self.struct_fields.contains_key(name.as_str()) {
                return self.emit_constructor_with_turbofish(name, type_args, args);
            }
            // Fallback: emit as a regular call, ignore type args
            let ty_args_s: Vec<String> = type_args.iter().map(|t| self.emit_type(t)).collect();
            let args_s: Vec<String> = args.iter().map(|a| self.emit_expr(&a.value)).collect();
            format!("{}::<{}>({})", name, ty_args_s.join(", "), args_s.join(", "))
        } else if let ExprKind::OptionalField(obj, method) = &callee.kind {
            // `obj?.method<T>(args)` — the plain-`Field` fallback below (whole-string
            // append of `::<T>(args)`) would be WRONG here: OptionalMethodCall emits a
            // `.clone().map(|mut __v| __v.method(args))` closure shape, so the turbofish
            // must be spliced onto the inner method call, not appended after the chain.
            let ty_args_s: Vec<String> = type_args.iter().map(|t| self.emit_type(t)).collect();
            let turbofish = format!("::<{}>", ty_args_s.join(", "));
            self.emit_optional_method_call(obj, method, args, &turbofish)
        } else {
            // `Type<T>.method(args)` / `Type.method<T>(args)` on a type-level (`type def`/
            // `type req`) method or an enum variant constructor: a `type def` has no type
            // parameters of its own, so the arguments always belong to the TYPE — the
            // turbofish goes on the type segment (`Box::<isize>::of(3)`), not the method.
            if let ExprKind::Field(obj, method) = &callee.kind {
                if let ExprKind::Var(type_name) = &obj.kind {
                    let key = format!("{}::{}", type_name, method);
                    let is_type_level = self.struct_type_method_params.contains_key(&key)
                        || self.enum_variant_fields.contains_key(&key);
                    if is_type_level {
                        if let Some(call) = self.try_emit_type_method_call(obj, method, args) {
                            if let Some(rest) = call.strip_prefix(&format!("{}::", type_name)) {
                                let ty_args_s: Vec<String> = type_args.iter().map(|t| self.emit_type(t)).collect();
                                return format!("{}::<{}>::{}", type_name, ty_args_s.join(", "), rest);
                            }
                        }
                    }
                }
            }
            let callee_s = self.emit_expr(callee);
            let ty_args_s: Vec<String> = type_args.iter().map(|t| self.emit_type(t)).collect();
            let args_s: Vec<String> = args.iter().map(|a| self.emit_expr(&a.value)).collect();
            format!("{}::<{}>({})", callee_s, ty_args_s.join(", "), args_s.join(", "))
        }
    }

    pub(crate) fn emit_ecs_context_arg(&self) -> Option<String> {
        if self.in_ecs_query {
            // Under Bevy, `param_name` is itself a `Res<T>`/`ResMut<T>` system parameter —
            // `&*`/`&mut *` derefs through the wrapper to reach the `&T`/`&mut T` EcsContext
            // wants. Under the Boring backend (`emit_boring_ecs_fn`), the same `param_name`
            // is already a plain owned `T` local (no wrapper to deref), so the extra `*`
            // there is a real E0614 "cannot be dereferenced" compile error — a plain
            // `&`/`&mut` is both correct and sufficient.
            let deref = if self.config.ecs_backend == crate::transpiler::EcsBackend::Boring { "" } else { "*" };
            let mut fields = Vec::new();
            for res_type in &self.ecs_context_resource_types {
                let snake = camel_to_snake(res_type);
                let param_name = match self.ecs_resource_info.get(res_type) {
                    Some(info) => info.param_name.clone(),
                    None => format!("res_{}", snake),
                };
                if self.ecs_context_mut_resource_types.contains(res_type) {
                    fields.push(format!("{}: &mut {}{}", snake, deref, param_name));
                } else {
                    fields.push(format!("{}: &{}{}", snake, deref, param_name));
                }
            }
            Some(format!("&mut EcsContext {{ {} }}", fields.join(", ")))
        } else if self.current_fn_name.as_deref().is_some_and(|n| self.fns_needing_ecs_context.contains(n)) {
            Some("&mut *ecs".to_string())
        } else if self.known_local_vars.contains("ecs") {
            Some("&mut ecs".to_string())
        } else {
            None
        }
    }

    pub(crate) fn emit_pipe(&self, lhs: &Expr, name: &str, args: &[Arg]) -> String {
        // If the name is a known standalone function, insert lhs as first argument.
        // Otherwise treat it as a method call on lhs.
        if self.fn_sigs.contains_key(name) {
            // Route through the same per-parameter coercion as a normal call so lhs
            // (which may be an auto-ref'd array/dict/set/struct param) gets the
            // correct `&`/`&mut`/`.clone()` treatment instead of being emitted raw.
            let mut all_args: Vec<Arg> = Vec::with_capacity(args.len() + 1);
            all_args.push(Arg { label: None, value: lhs.clone(), spread: false, default_rest: false });
            all_args.extend_from_slice(args);
            let mut all_args = self.emit_args_coerced_vec(name, &all_args);
            if self.fns_needing_ecs_context.contains(name) {
                if let Some(arg) = self.emit_ecs_context_arg() {
                    all_args.push(arg);
                }
            }
            let hoisted = Self::hoist_lent_conflicts(&mut all_args);
            let base = Self::with_hoisted_args(&hoisted, format!("{}({})", escape_rust_keyword(name), all_args.join(", ")));
            let is_task = self.in_async && self.task_fns.contains(name);
            let propagates = (self.in_try_body || self.in_throws) && self.fn_throws.contains(name);
            match (is_task, propagates) {
                (true,  true)  => format!("{}.await?", base),
                (true,  false) => format!("{}.await",  base),
                (false, true)  => format!("{}?",       base),
                (false, false) => base,
            }
        } else {
            // Method call: delegate directly to emit_method_call with the real lhs expr.
            self.emit_method_call(lhs, name, args)
        }
    }

    /// The fallback of `e else default`, boxed when the unwrapped value is a bare trait
    /// (`Box<dyn Trait>`): the fallback is typically a concrete implementor.
    fn emit_else_default(&self, e: &Expr, default: &Expr) -> String {
        let inner = match self.resolve_expr_type(e) {
            Some(Type::Optional(t)) => Some(*t),
            // `xs[i] else d` / `dict[k] else d`: the element itself is what is unwrapped.
            Some(t) if matches!(&e.kind, ExprKind::Index(..)) => Some(t),
            _ => None,
        };
        if let Some(t) = inner {
            let is_shared_trait = matches!(t.without_mut(), Type::Qualified(i, OwnerQual::Shared)
                if matches!(i.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())));
            if is_shared_trait {
                // `Trait'shared` slot (`Arc<dyn Trait>`): coerce the fallback the way a `let` would.
                return self.emit_let_value(Some(&t), default);
            }
            if self.is_boxed_trait_type(&t) {
                let tn = match t.without_mut() {
                    Type::Named(n) => Some(n.clone()),
                    Type::Qualified(i, _) => match i.as_ref() { Type::Named(n) => Some(n.clone()), _ => None },
                    _ => None,
                };
                if let Some(tn) = tn { return self.box_if_trait_typed(default, &tn); }
            }
        }
        self.emit_expr_owned(default)
    }

    pub(crate) fn emit_constructor(&self, name: &str, args: &[Arg]) -> String {
        let result = self.emit_constructor_inner(name, args);
        // Check if the current function returns T'owned/T'new in managed mode → wrap in managed actor.
        if let Some(ret_ty @ Type::Qualified(inner, q)) = &self.fn_return_ty {
            if q.is_owned_or_new() && matches!(inner.as_ref(), Type::Named(n) if n == name) {
                if self.is_managed_owned_user(ret_ty) {
                    return match self.config.threading {
                        crate::transpiler::ThreadingMode::Multi =>
                            format!("Arc::new(std::sync::Mutex::new({}))", result),
                        crate::transpiler::ThreadingMode::Single =>
                            format!("RefCell::new({})", result),
                    };
                }
                // Strict mode: wrap in Box<T>
                return format!("Box::new({})", result);
            }
        }
        // A function/method whose declared return type is `'observed` (docs/book.md's
        // "'observed" section, return-type support) and whose tail/return expression is
        // a DIRECT constructor call for that exact struct (`FormModel()`, matching
        // exactly the same shape the `is_owned_or_new()` branch above already handles
        // for `'owned`/`'new`) gets wrapped here too — `self.fn_return_ty` is already
        // fully resolved by this point (`promote_bare_return_ty` calls
        // `Transpiler::resolve_bare_observed`, defaulting a bare `'observed` return to
        // `'actor'observed` — see that function's doc), so no bare-form handling is
        // needed here. Scope note: a tail expression that isn't itself a direct
        // constructor call (e.g. `return m` for a plain already-built local `m`) is NOT
        // covered — see this session's report.
        if let Some(Type::Qualified(base_qualified, OwnerQual::Observed)) = &self.fn_return_ty {
            if let Type::Qualified(inner, base) = base_qualified.as_ref() {
                if matches!(inner.as_ref(), Type::Named(n) if n == name) {
                    let wrapped = self.wrap_observed_base(name, base, &result);
                    return format!("BoringObserved::new({})", wrapped);
                }
            }
        }
        result
    }

    /// `emit_constructor` variant for a struct constructed with explicit generic type
    /// arguments (`Stack<int>([])`, as opposed to inferred `Stack([])`). Delegates to the
    /// normal constructor logic for the actual `Name { field: value }` / `Name::new(...)`
    /// shape, then splices `::<T1, T2>` onto the type name — Rust accepts a turbofish on a
    /// struct-literal path (`Foo::<i32> { x: 0 }`) the same as on a call. This is also
    /// needed (not just stylistic) when a field's initial value is itself ambiguous without
    /// it, e.g. `Stack<int>([])` — `vec![]` alone can't tell Rust what `T` is.
    pub(crate) fn emit_constructor_with_turbofish(&self, name: &str, type_args: &[Type], args: &[Arg]) -> String {
        let result = self.emit_constructor_inner(name, args);
        if let Some(rest) = result.strip_prefix(name) {
            let ty_args_s: Vec<String> = type_args.iter().map(|t| self.emit_type(t)).collect();
            return format!("{}::<{}>{}", name, ty_args_s.join(", "), rest);
        }
        result
    }

    /// For a labeled-argument constructor call (`Name(label = value, ...)`) on a struct
    /// whose init() has a body (`self.struct_has_init_body.contains(name)`), reorders the
    /// labeled args into the init's declared parameter order and emits `Name::new(...)` —
    /// same shape as the positional-arg branch of `emit_constructor_inner` below, which
    /// already handles this correctly. A plain struct literal (`Name { label: value, ... }`)
    /// is wrong here: it assumes each label already *is* the real field name — true only
    /// when there's no custom init(), or the label happens to coincide with the field name
    /// — and it skips the init() body's actual logic entirely (e.g. `init(a): arr = a`,
    /// where the param is named `a` but the field is `arr`).
    ///
    /// Returns `None` (the caller falls back to its own struct-literal emission — today's
    /// pre-existing, broken-for-this-case behavior) when reordering can't be done safely:
    /// a label that doesn't match any init parameter name, a duplicate label, or a missing
    /// required arg with no init-param default. Each of those pushes a transpile error via
    /// `push_error` first, so the user gets a clear diagnostic rather than a silent bad
    /// struct literal that merely fails to compile downstream.
    fn try_emit_labeled_init_call(&self, name: &str, args: &[Arg]) -> Option<String> {
        let param_names = self.struct_init_param_names.get(name)?;
        let param_types = self.struct_init_param_types.get(name);
        let defaults = self.struct_init_defaults.get(name);

        // Map each provided label to its effective value expr, unwrapping the `|field| expr`
        // closure-style labeled-arg form the same way the struct-literal path above does.
        // A bare `_` (default_rest) carries no label of its own and is skipped — any param
        // it was meant to cover is picked up via `defaults` below, same as everywhere else
        // `struct_init_defaults` is consulted.
        let mut by_label: std::collections::HashMap<&str, &Expr> = std::collections::HashMap::new();
        for a in args {
            if a.default_rest {
                continue;
            }
            let label: &str = if let Some(l) = &a.label {
                l.as_str()
            } else if let ExprKind::Closure(params, _, _, _, _) = &a.value.kind {
                if params.len() == 1 { params[0].name.as_str() } else { continue }
            } else {
                continue;
            };
            // Only the label-less shorthand wraps its value; `label = (s): body` is a real closure.
            let eff_value: &Expr = if let (None, ExprKind::Closure(_, _, ClosureBody::Expr(e), _, _)) = (&a.label, &a.value.kind) {
                e.as_ref()
            } else {
                &a.value
            };
            if !param_names.iter().any(|p| p == label) {
                self.push_error(a.value.line, a.value.col, format!(
                    "`{}(...)`: `{}` is not a parameter of {}'s init() — cannot construct via labeled argument",
                    name, label, name));
                return None;
            }
            if by_label.insert(label, eff_value).is_some() {
                self.push_error(a.value.line, a.value.col, format!(
                    "`{}(...)`: labeled argument `{}` given more than once", name, label));
                return None;
            }
        }

        let mut reordered: Vec<String> = Vec::with_capacity(param_names.len());
        for (i, pname) in param_names.iter().enumerate() {
            if let Some(val_expr) = by_label.get(pname.as_str()) {
                let s = match param_types.and_then(|t| t.get(i)) {
                    Some(ty) if Self::is_arc_qualified(ty) => self.emit_let_value_arc_qualified(ty, val_expr),
                    Some(ty) => self.emit_let_value(Some(ty), val_expr),
                    None => self.emit_expr(val_expr),
                };
                reordered.push(s);
            } else if let Some(Some(def)) = defaults.and_then(|d| d.get(i)) {
                reordered.push(def.clone());
            } else {
                let (line, col) = args.first().map(|a| (a.value.line, a.value.col)).unwrap_or((0, 0));
                self.push_error(line, col, format!(
                    "`{}(...)`: missing required labeled argument `{}` (no default value declared on {}'s init())",
                    name, pname, name));
                return None;
            }
        }
        Some(format!("{}::new({})", name, reordered.join(", ")))
    }

    /// Emits one constructor-argument value for field `label` of struct `name`, applying the
    /// field's qualifier wrapping (`'actor`/`'guard`/`'task`/`'observed`/recursive `Box`).
    /// Shared by the labeled and positional struct-literal paths so they cannot diverge.
    pub(crate) fn emit_ctor_field_value(&self, name: &str, label: &str, field_ty: Option<&Type>, eff_value: &Expr) -> String {
        let mutex_key = format!("{}::{}", name, label);
                    if let Some((inner_struct_name, base)) = self.observed_fields.get(&mutex_key).cloned() {
                        // `'observed`-qualified field, constructed via a labeled-arg struct
                        // literal call (`Container(model = ...)`, docs/book.md's
                        // "'observed" section, "Construction"). Two shapes:
                        //  - the value is ALREADY an `'observed` local/param of the exact
                        //    same (struct, base) — the `@ObservedObject`-shaped case,
                        //    `docs/design-notes/boring-ui-draft.md` — passed in from
                        //    outside rather than constructed here: `.clone()` the whole
                        //    `BoringObserved<V>` wrapper (cheap identity-sharing clone for
                        //    `'actor'observed`/`'guard'observed`'s Arc-based `value` AND
                        //    subscriber list; a real, independent deep clone for
                        //    `'inline'observed`/`'owned'observed`, matching Boring's normal
                        //    by-value struct-field semantics elsewhere in this same
                        //    function — the caller's own binding is untouched either way,
                        //    consistent with "the caller keeps ownership" for every other
                        //    struct-shaped argument).
                        //  - otherwise a fresh base-typed constructor expression
                        //    (`Container(model = FormModel())`) — wrap it from scratch,
                        //    initializing both `value` and an empty subscriber list.
                        let already_observed = matches!(&eff_value.kind, ExprKind::Var(v)
                            if self.observed_locals.get(v.as_str()) == Some(&(inner_struct_name.clone(), base.clone())));
                        if already_observed {
                            format!("{}.clone()", self.emit_expr(eff_value))
                        } else {
                            let raw = self.emit_let_value(Some(&Type::Named(inner_struct_name.clone())), eff_value);
                            let wrapped = self.wrap_observed_base(&inner_struct_name, &base, &raw);
                            format!("BoringObserved::new({})", wrapped)
                        }
                    } else if self.struct_mutex_fields.contains(&mutex_key) {
                        // If the value is already an actor/rc variable, just clone the Rc pointer.
                        let already_rc = matches!(&eff_value.kind, ExprKind::Var(v)
                            if self.is_mutex_local(v.as_str()) || self.rc_vars.contains(v.as_str())
                                || self.fn_current_params.get(v.as_str()).is_some_and(|t| matches!(t.without_mut(), Type::Qualified(_, OwnerQual::Actor))))
                            || self.expr_reads_qualified_field(eff_value, &self.struct_mutex_fields);
                        if already_rc {
                            // A view state's own cell (`NameEditor(name = st.name)`) is passed as the cell.
                            let raw = match self.mark_state_cell(eff_value) {
                                Some(cell) => self.emit_expr(&cell),
                                None => self.emit_expr(eff_value),
                            };
                            match self.config.threading {
                                crate::transpiler::ThreadingMode::Multi => format!("Arc::clone(&{})", raw),
                                crate::transpiler::ThreadingMode::Single => format!("Rc::clone(&{})", raw),
                            }
                        } else if self.call_returns_qualified(eff_value, crate::ast::OwnerQual::Actor) {
                            // A call whose declared return type is already this field's
                            // qualified type yields a fresh owned handle — pass it through
                            // as-is rather than wrapping it a second time.
                            self.emit_expr(eff_value)
                        } else {
                        let inner_ty = field_ty.and_then(Self::mutex_inner);
                        let raw = self.emit_let_value(inner_ty, eff_value);
                        match self.config.threading {
                            crate::transpiler::ThreadingMode::Multi =>
                                self.emit_actor_new(&raw),
                            crate::transpiler::ThreadingMode::Single =>
                                format!("Rc::new(RefCell::new({}))", raw),
                        }
                        }
                    } else if self.struct_mutex_task_fields.contains(&mutex_key) {
                        let already_rc = matches!(&eff_value.kind, ExprKind::Var(v)
                            if self.var_mutex_task_types.contains(v.as_str()) || self.rc_vars.contains(v.as_str())
                                || self.fn_current_params.get(v.as_str()).is_some_and(|t| matches!(t.without_mut(), Type::Qualified(_, OwnerQual::ActorTask))))
                            || self.expr_reads_qualified_field(eff_value, &self.struct_mutex_task_fields);
                        if already_rc {
                            let raw = self.emit_expr(eff_value);
                            match self.config.threading {
                                crate::transpiler::ThreadingMode::Multi => format!("Arc::clone(&{})", raw),
                                crate::transpiler::ThreadingMode::Single => format!("Rc::clone(&{})", raw),
                            }
                        } else if self.call_returns_qualified(eff_value, crate::ast::OwnerQual::ActorTask) {
                            // A call whose declared return type is already this field's
                            // qualified type yields a fresh owned handle — pass it through
                            // as-is rather than wrapping it a second time.
                            self.emit_expr(eff_value)
                        } else {
                            let inner_ty = field_ty.and_then(Self::mutex_inner);
                            let raw = self.emit_let_value(inner_ty, eff_value);
                            self.emit_actor_task_new(&raw)
                        }
                    } else if self.struct_rwlock_fields.contains(&mutex_key) {
                        let already_rc = matches!(&eff_value.kind, ExprKind::Var(v)
                            if self.is_rwlock_local(v.as_str()) || self.rc_vars.contains(v.as_str())
                                || self.fn_current_params.get(v.as_str()).is_some_and(|t| matches!(t.without_mut(), Type::Qualified(_, OwnerQual::Guard))))
                            || self.expr_reads_qualified_field(eff_value, &self.struct_rwlock_fields);
                        if already_rc {
                            let raw = self.emit_expr(eff_value);
                            match self.config.threading {
                                crate::transpiler::ThreadingMode::Multi => format!("Arc::clone(&{})", raw),
                                crate::transpiler::ThreadingMode::Single => format!("Rc::clone(&{})", raw),
                            }
                        } else if self.call_returns_qualified(eff_value, crate::ast::OwnerQual::Guard) {
                            // A call whose declared return type is already this field's
                            // qualified type yields a fresh owned handle — pass it through
                            // as-is rather than wrapping it a second time.
                            self.emit_expr(eff_value)
                        } else {
                            let inner_ty = field_ty.and_then(Self::rwlock_inner);
                            let raw = self.emit_let_value(inner_ty, eff_value);
                            self.emit_guard_new(&raw)
                        }
                    } else if self.struct_rwlock_task_fields.contains(&mutex_key) {
                        let already_rc = matches!(&eff_value.kind, ExprKind::Var(v)
                            if self.var_rwlock_task_types.contains(v.as_str()) || self.rc_vars.contains(v.as_str())
                                || self.fn_current_params.get(v.as_str()).is_some_and(|t| matches!(t.without_mut(), Type::Qualified(_, OwnerQual::GuardTask))))
                            || self.expr_reads_qualified_field(eff_value, &self.struct_rwlock_task_fields);
                        if already_rc {
                            let raw = self.emit_expr(eff_value);
                            match self.config.threading {
                                crate::transpiler::ThreadingMode::Multi => format!("Arc::clone(&{})", raw),
                                crate::transpiler::ThreadingMode::Single => format!("Rc::clone(&{})", raw),
                            }
                        } else if self.call_returns_qualified(eff_value, crate::ast::OwnerQual::GuardTask) {
                            // A call whose declared return type is already this field's
                            // qualified type yields a fresh owned handle — pass it through
                            // as-is rather than wrapping it a second time.
                            self.emit_expr(eff_value)
                        } else {
                            let inner_ty = field_ty.and_then(Self::rwlock_inner);
                            let raw = self.emit_let_value(inner_ty, eff_value);
                            self.emit_guard_task_new(&raw)
                        }
                    } else if self.recursive_fields.contains(&mutex_key) {
                        // Recursive struct field — wrap in Box::new() at construction site.
                        let raw = self.emit_let_value(field_ty, eff_value);
                        if matches!(field_ty, Some(Type::Optional(_))) {
                            format!("{}.map(Box::new)", raw)
                        } else {
                            format!("Box::new({})", raw)
                        }
                    } else if matches!(&eff_value.kind, ExprKind::Str(_))
                        && field_ty.and_then(|t| if let Type::Named(n) | Type::TypeParam(n) = t.without_mut() { Some(n) } else { None })
                            .is_some_and(|n| self.struct_type_param_names.get(name).is_some_and(|ps| ps.contains(n)))
                    {
                        // A string literal for a generic `T` field (`Slot(value = "a")`) is a
                        // `string` — owned `Rc<str>`/`Arc<str>`, never a `&'static str`.
                        self.emit_let_value(Some(&Type::Str), eff_value)
                    } else if (name == "Transform" || name.ends_with("::Transform"))
                        && matches!(label, "translation" | "scale")
                        && matches!(&eff_value.kind, ExprKind::Array(elems) if elems.len() == 3)
                    {
                        if let ExprKind::Array(elems) = &eff_value.kind {
                            let e0 = self.emit_expr(&elems[0]);
                            let e1 = self.emit_expr(&elems[1]);
                            let e2 = self.emit_expr(&elems[2]);
                            format!("Vec3::new(({}) as f32, ({}) as f32, ({}) as f32)", e0, e1, e2)
                        } else {
                            self.emit_struct_field_value(field_ty, eff_value)
                        }
                    } else if (name == "Sprite" || name.ends_with("::Sprite"))
                        && label == "custom_size"
                        && matches!(&eff_value.kind, ExprKind::Array(elems) if elems.len() == 2)
                    {
                        if let ExprKind::Array(elems) = &eff_value.kind {
                            let e0 = self.emit_expr(&elems[0]);
                            let e1 = self.emit_expr(&elems[1]);
                            format!("Some(Vec2::new(({}) as f32, ({}) as f32))", e0, e1)
                        } else {
                            self.emit_struct_field_value(field_ty, eff_value)
                        }
                    } else {
                        self.emit_struct_field_value(field_ty, eff_value)
                    }
    }

    pub(crate) fn emit_constructor_inner(&self, name: &str, args: &[Arg]) -> String {
        // Result constructors: `Ok(v)` / `Err(e)` are Rust built-ins, not struct types.
        if name == "Ok" || name == "Err" {
            let args_s = self.emit_args(args);
            return format!("{}({})", name, args_s);
        }
        if (name == "Vec2" || name.ends_with("::Vec2")) && args.len() == 1 && matches!(&args[0].value.kind, ExprKind::Array(elems) if elems.len() == 2) {
            if let ExprKind::Array(elems) = &args[0].value.kind {
                let e0 = self.emit_expr(&elems[0]);
                let e1 = self.emit_expr(&elems[1]);
                return format!("Vec2::new(({}) as f32, ({}) as f32)", e0, e1);
            }
        }
        if (name == "Vec3" || name.ends_with("::Vec3")) && args.len() == 1 && matches!(&args[0].value.kind, ExprKind::Array(elems) if elems.len() == 3) {
            if let ExprKind::Array(elems) = &args[0].value.kind {
                let e0 = self.emit_expr(&elems[0]);
                let e1 = self.emit_expr(&elems[1]);
                let e2 = self.emit_expr(&elems[2]);
                return format!("Vec3::new(({}) as f32, ({}) as f32, ({}) as f32)", e0, e1, e2);
            }
        }
        if name == "EcsContext" {
            let mut fields = Vec::new();
            for arg in args {
                let label = match &arg.label {
                    Some(l) => l.clone(),
                    None => {
                        if let ExprKind::Closure(params, _, _, _, _) = &arg.value.kind {
                            params[0].name.clone()
                        } else {
                            continue;
                        }
                    }
                };
                let val_expr = if let (None, ExprKind::Closure(params, _, body, _, _)) = (&arg.label, &arg.value.kind) {
                    if params.len() == 1 {
                        if let ClosureBody::Expr(e) = body { e.as_ref() } else { &arg.value }
                    } else { &arg.value }
                } else { &arg.value };

                let val_s = self.emit_expr(val_expr);
                let snake = camel_to_snake(&label);
                let is_mut = self.ecs_context_mut_resource_types.iter()
                    .any(|t| camel_to_snake(t) == snake);
                if is_mut {
                    fields.push(format!("{}: &mut {}", snake, val_s));
                } else {
                    fields.push(format!("{}: &{}", snake, val_s));
                }
            }
            return format!("EcsContext {{ {} }}", fields.join(", "));
        }
        // Non-fn type alias resolving to a qualified type: construct via the alias.
        // e.g. `AP(3, 4)` where `AP = APoint'owned` (Box<APoint>) → `Box::new(APoint::new(3, 4))`.
        // e.g. `ANode(99)` where `ANode = ATree'auto` (Rc<ATree>) → `Rc::new(ATree::new(99))`.
        if let Some(resolved) = self.non_fn_type_aliases.get(name) {
            let resolved = resolved.clone();
            match &resolved {
                Type::Qualified(inner, q) if q.is_owned_or_new() => {
                    if let Type::Named(inner_name) = inner.as_ref() {
                        let inner_s = self.emit_constructor_inner(inner_name, args);
                        // Managed mode: wrap in Arc<std::sync::Mutex<T>> or RefCell<T>
                        if self.is_managed_owned_user(&resolved) {
                            return match self.config.threading {
                                crate::transpiler::ThreadingMode::Multi =>
                                    format!("Arc::new(std::sync::Mutex::new({}))", inner_s),
                                crate::transpiler::ThreadingMode::Single =>
                                    format!("RefCell::new({})", inner_s),
                            };
                        }
                        return format!("Box::new({})", inner_s);
                    }
                }
                Type::Qualified(inner, OwnerQual::Shared) => {
                    if let Type::Named(inner_name) = inner.as_ref() {
                        let inner_s = self.emit_constructor_inner(inner_name, args);
                        return match self.config.threading {
                            crate::transpiler::ThreadingMode::Single => format!("Rc::new({})", inner_s),
                            crate::transpiler::ThreadingMode::Multi  => format!("Arc::new({})", inner_s),
                        };
                    }
                }
                Type::Qualified(inner, OwnerQual::Inline) => {
                    if let Type::Named(inner_name) = inner.as_ref() {
                        return self.emit_constructor_inner(inner_name, args);
                    }
                }
                Type::Named(inner_name) => {
                    // Simple named alias (e.g. `ADog2 = ADog`) → emit inner constructor.
                    let inner_name = inner_name.clone();
                    return self.emit_constructor_inner(&inner_name, args);
                }
                _ => {}
            }
        }
        // Newtype wrapper: `UserId(42)` → `UserId(42)` (tuple struct constructor).
        if self.newtype_types.contains(name) {
            let arg_s = if let Some(a) = args.first() {
                // String newtypes have inner type `String`; emit_expr_owned converts
                // string literals from `&str` → `"...".to_string()`.
                let inner = self.newtype_inner.get(name).cloned().unwrap_or_default();
                if inner == "String" {
                    // Newtype inner is String (owned); convert literals directly without Arc.
                    match &a.value.kind {
                        ExprKind::Str(s) => format!("\"{}\".to_string()", escape_str(s)),
                        ExprKind::StringInterp(_) => self.emit_expr(&a.value),
                        _ => {
                            // Variable or expression: may be Arc<str> — unwrap to String.
                            let raw = self.emit_expr(&a.value);
                            format!("(*{}).clone()", raw)
                        }
                    }
                } else {
                    self.emit_expr(&a.value)
                }
            } else {
                "Default::default()".to_string()
            };
            return format!("{}({})", name, arg_s);
        }
        if args.is_empty() {
            // Stdlib collection constructors need turbofish to avoid "type annotations needed".
            match name {
                "HashSet" => return "HashSet::<isize>::new()".into(),
                "HashMap" => return "HashMap::<Arc<str>, isize>::new()".into(),
                _ => {}
            }
            // No-field struct: emit `Struct {}` instead of `Struct::new()`.
            if self.struct_fields.get(name).map(|f| f.is_empty()).unwrap_or(false) {
                return format!("{} {{}}", name);
            }
            // If the struct has an init body, call ::new() — filling in defaults if available.
            if self.struct_has_init_body.contains(name) {
                if let Some(defaults) = self.struct_init_defaults.get(name).cloned() {
                    let def_args: Vec<String> = defaults.iter().filter_map(|d| d.clone()).collect();
                    return format!("{}::new({})", name, def_args.join(", "));
                }
                return format!("{}::new()", name);
            }
            // Struct has fields but no init body — use struct literal with defaults.
            if let Some(fields) = self.struct_fields.get(name).cloned() {
                if !fields.is_empty() {
                    let init_defaults = self.struct_init_defaults.get(name).cloned().unwrap_or_default();
                    let lit_fields: Vec<String> = fields.iter().enumerate()
                        .filter_map(|(i, (fname, fty))| {
                            let key = format!("{}::{}", name, fname);
                            if let Some((is_copy, _, default_val)) = self.transient_fields.get(&key) {
                                let init = if *is_copy {
                                    format!("std::cell::Cell::new({})", default_val)
                                } else {
                                    format!("std::cell::RefCell::new({})", default_val)
                                };
                                Some(format!("{}: {}", escape_rust_keyword(fname), init))
                            } else if let Some(Some(def)) = init_defaults.get(i) {
                                Some(format!("{}: {}", escape_rust_keyword(fname), def))
                            } else if let Some(def) = self.struct_field_defaults.get(&key).cloned() {
                                Some(format!("{}: {}", escape_rust_keyword(fname), self.emit_field_default_value(name, fname, fty, &def)))
                            } else if matches!(fty, Type::Optional(_)) {
                                Some(format!("{}: None", fname))
                            } else {
                                None
                            }
                        })
                        .collect();
                    // Only a complete literal is valid (a partial one is rustc E0063);
                    // otherwise fall through to `Name::new()`.
                    if lit_fields.len() == fields.len() {
                        return format!("{} {{ {} }}", name, lit_fields.join(", "));
                    }
                }
            }
            // Enum variant with no fields (unit variant).
            if let Some(enum_name) = self.enum_variants.get(name) {
                return format!("{}::{}", enum_name, name);
            }
            return format!("{}::new()", name);
        }
        // Struct spread: `Name(..base, field = override, ...)` → `Name { field: override, ..base }`
        // Rust struct update syntax requires the `..base` to be last.
        let has_spread = args.iter().any(|a| a.spread);
        if has_spread {
            let spread_exprs: Vec<String> = args.iter()
                .filter(|a| a.spread)
                .map(|a| self.emit_expr(&a.value))
                .collect();
            let labeled_fields: Vec<String> = args.iter()
                .filter_map(|a| {
                    let label = a.label.as_ref()?;
                    let field_ty = self.struct_fields.get(name)
                        .and_then(|fs| fs.iter().find(|(n, _)| n == label))
                        .map(|(_, ty)| ty);
                    let val = self.emit_struct_field_value(field_ty, &a.value);
                    Some(format!("{}: {}", escape_rust_keyword(label), val))
                })
                .collect();
            // Combine: explicit fields first, then spread bases.
            // Use `.clone()` so that spreading the same base twice doesn't
            // move it on the first use and leave it inaccessible on the second.
            let mut parts = labeled_fields;
            parts.extend(spread_exprs.iter().map(|e| format!("..{}.clone()", e)));
            return format!("{} {{ {} }}", name, parts.join(", "));
        }

        // If all args are labeled (explicit label or closure-style `|field| expr`) → struct literal.
        // In Boring, `Struct(field: expr)` is parsed as a single-param closure |field| expr.
        // A bare `_` fill-rest marker is also allowed here — it carries no label/value
        // of its own and is filtered out below; it only flags `has_default_rest`.
        let has_default_rest = args.iter().any(|a| a.default_rest);
        let all_labeled = args.iter().all(|a| {
            a.default_rest || a.label.is_some() || matches!(&a.value.kind, ExprKind::Closure(params, _, _, _, _) if params.len() == 1)
        });
        if all_labeled {
            // Struct with a custom init() body: route labeled args through ::new(...) in
            // the init's own parameter order, instead of building a struct literal keyed by
            // label (which is only correct when there's no custom init(), or a label happens
            // to already match the real field name — see `try_emit_labeled_init_call`'s doc).
            if self.struct_has_init_body.contains(name) {
                if let Some(call) = self.try_emit_labeled_init_call(name, args) {
                    return call;
                }
                // Reordering failed (diagnostic already pushed) — fall through to the
                // pre-existing struct-literal emission below as a best-effort fallback.
            }
            let mut fields: Vec<String> = args.iter()
                .filter(|a| !a.default_rest)
                .map(|a| {
                    // Determine the field label: explicit label or closure-style param name.
                    let label: String = if let Some(l) = &a.label {
                        l.clone()
                    } else if let ExprKind::Closure(params, _, _, _, _) = &a.value.kind {
                        params[0].name.clone()
                    } else { unreachable!() };
                    let label = &label;
                    // When arg is a closure-style labeled arg `|field| expr`, unwrap to get the value.
                    let eff_value: &Expr = if let (None, ExprKind::Closure(params, _, body, _, _)) = (&a.label, &a.value.kind) {
                        if params.len() == 1 {
                            if let ClosureBody::Expr(e) = body { e.as_ref() } else { &a.value }
                        } else { &a.value }
                    } else { &a.value };
                    // Look up declared field type for proper Optional/string coercion
                    let field_ty = self.struct_fields.get(name)
                        .and_then(|fs| fs.iter().find(|(n, _)| n == label))
                        .map(|(_, ty)| ty);
                    let val = self.emit_ctor_field_value(name, label, field_ty, eff_value);
                    format!("{}: {}", escape_rust_keyword(label), val)
                })
                .collect();
            // Append transient fields that weren't provided by the user.
            let provided: std::collections::HashSet<String> = args.iter()
                .filter_map(|a| {
                    a.label.clone().or_else(|| {
                        if let ExprKind::Closure(params, _, _, _, _) = &a.value.kind {
                            if params.len() == 1 { Some(params[0].name.clone()) } else { None }
                        } else { None }
                    })
                })
                .collect();
            for (key, (is_copy, _, default_val)) in &self.transient_fields {
                if let Some(field_name) = key.strip_prefix(&format!("{}::", name)) {
                    if !provided.contains(field_name) {
                        let init = if *is_copy {
                            format!("std::cell::Cell::new({})", default_val)
                        } else {
                            format!("std::cell::RefCell::new({})", default_val)
                        };
                        fields.push(format!("{}: {}", escape_rust_keyword(field_name), init));
                    }
                }
            }
            // Append lock-qualified fields missing from the call: the field's own declared
            // `= expr` initializer when it has one, `Default::default()` only otherwise.
            let missing_lock_init = |key: &str, inner: fn(&Type) -> Option<&Type>| -> String {
                match self.struct_field_defaults.get(key) {
                    Some(def) => {
                        let fty = self.struct_fields.get(name)
                            .and_then(|fs| fs.iter().find(|(n, _)| key.ends_with(&format!("::{}", n))).map(|(_, t)| t.clone()));
                        let inner_ty = fty.as_ref().and_then(|t| inner(t));
                        self.emit_let_value(inner_ty, def)
                    }
                    None => "Default::default()".to_string(),
                }
            };
            for key in &self.struct_mutex_fields.clone() {
                if let Some(field_name) = key.strip_prefix(&format!("{}::", name)) {
                    if !provided.contains(field_name) {
                        let raw = missing_lock_init(key, Self::mutex_inner);
                        let init = match self.config.threading {
                            crate::transpiler::ThreadingMode::Multi => self.emit_actor_new(&raw),
                            crate::transpiler::ThreadingMode::Single => format!("Rc::new(RefCell::new({}))", raw),
                        };
                        fields.push(format!("{}: {}", escape_rust_keyword(field_name), init));
                    }
                }
            }
            // Same, for the 'actor'task / 'guard / 'guard'task variants.
            for key in &self.struct_mutex_task_fields.clone() {
                if let Some(field_name) = key.strip_prefix(&format!("{}::", name)) {
                    if !provided.contains(field_name) {
                        let raw = missing_lock_init(key, Self::mutex_inner);
                        fields.push(format!("{}: {}", escape_rust_keyword(field_name), self.emit_actor_task_new(&raw)));
                    }
                }
            }
            for key in &self.struct_rwlock_fields.clone() {
                if let Some(field_name) = key.strip_prefix(&format!("{}::", name)) {
                    if !provided.contains(field_name) {
                        let raw = missing_lock_init(key, Self::rwlock_inner);
                        fields.push(format!("{}: {}", escape_rust_keyword(field_name), self.emit_guard_new(&raw)));
                    }
                }
            }
            for key in &self.struct_rwlock_task_fields.clone() {
                if let Some(field_name) = key.strip_prefix(&format!("{}::", name)) {
                    if !provided.contains(field_name) {
                        let raw = missing_lock_init(key, Self::rwlock_inner);
                        fields.push(format!("{}: {}", escape_rust_keyword(field_name), self.emit_guard_task_new(&raw)));
                    }
                }
            }
            // Append `'observed`-qualified fields missing from the call — the field's own
            // declared default (`self.struct_field_defaults`) if it has one, otherwise a
            // `Default::default()`-based base value, either way wrapped exactly like a
            // local `'observed` `let` would (see the matching branch above for a value
            // that *is* provided).
            for (key, (inner_struct_name, base)) in &self.observed_fields.clone() {
                if let Some(field_name) = key.strip_prefix(&format!("{}::", name)) {
                    if !provided.contains(field_name) {
                        let raw = match self.struct_field_defaults.get(key) {
                            Some(def) => self.emit_let_value(Some(&Type::Named(inner_struct_name.clone())), def),
                            None => "Default::default()".to_string(),
                        };
                        let wrapped = self.wrap_observed_base(inner_struct_name, base, &raw);
                        fields.push(format!("{}: BoringObserved::new({})", field_name, wrapped));
                    }
                }
            }
            // Append regular optional/T'auto/T'weak fields not provided — default to None.
            if let Some(known_fields) = self.struct_fields.get(name).cloned() {
                for (fname, fty) in &known_fields {
                    if !provided.contains(fname.as_str()) {
                        // Skip transient and mutex/rwlock fields already handled above.
                        let tkey = format!("{}::{}", name, fname);
                        if self.transient_fields.contains_key(&tkey)
                            || self.struct_mutex_fields.contains(&tkey)
                            || self.struct_mutex_task_fields.contains(&tkey)
                            || self.struct_rwlock_fields.contains(&tkey)
                            || self.struct_rwlock_task_fields.contains(&tkey)
                            || self.observed_fields.contains_key(&tkey)
                        {
                            continue;
                        }
                        // Optional fields (including Optional<Qualified<...>>) default to None.
                        if matches!(fty, Type::Optional(_)) {
                            fields.push(format!("{}: None", fname));
                        } else if let Some(def) = self.struct_field_defaults.get(&tkey).cloned() {
                            // Omitted field with a declared `= expr` default: always take it
                            // (not only under `_`) — otherwise rustc fails with E0063.
                            let val = self.emit_struct_field_value(Some(fty), &def);
                            fields.push(format!("{}: {}", escape_rust_keyword(fname), val));
                        } else if has_default_rest {
                            // `_` present: prefer the field's own declared `= expr` default
                            // (e.g. `float scale = 1.0`) over the blanket `Default::default()`
                            // tail below, which would silently reset it to the type's zero
                            // value instead. Only plain fields reach here — transient/mutex/
                            // rwlock fields were already filled (with their own defaults) above.
                            if let Some(def) = self.struct_field_defaults.get(&tkey).cloned() {
                                let val = self.emit_struct_field_value(Some(fty), &def);
                                fields.push(format!("{}: {}", escape_rust_keyword(fname), val));
                            }
                        }
                    }
                }
            }
            // `_` fill-rest marker: any field not already emitted above (including
            // plain fields with no declared default, and fields of a type Boring
            // doesn't own at all, e.g. an external Bevy struct) is picked up from
            // `Default::default()`.
            if has_default_rest {
                fields.push("..Default::default()".to_string());
            } else if self.config.ecs_backend == EcsBackend::Boring
                && name.contains('<')
                && matches!(name.split('<').next().unwrap_or(name), "Handle" | "Assets" | "ButtonInput" | "MessageReader")
            {
                fields.push("_phantom: std::marker::PhantomData".to_string());
            }
            if self.config.ecs_backend == EcsBackend::Boring && name == "TextRef" {
                return "TextRef::new()".to_string();
            }
            format!("{} {{ {} }}", name, fields.join(", "))
        } else {
            // Positional args: if struct fields are known and no explicit new() exists
            // (e.g. generic structs), emit a struct literal using fields in declaration order.
            // Otherwise fall back to ::new(args).

            // If the struct has an init with a body, route to ::new(args) — the body may
            // set computed fields (e.g. `self.area = 3.14 * r * r`) that can't be in a literal.
            if self.struct_has_init_body.contains(name) {
                // Fill in default args for any omitted trailing params.
                // Use the init's declared param types (when known and matching in count)
                // so a 'shared/'actor/'guard-qualified arg emits an implicit-alias clone
                // (Arc::clone/Rc::clone) instead of a bare move — matching the plain `let`
                // assignment case. Fall back to the plain, type-unaware emit_expr when
                // there's no entry or the arity doesn't line up, rather than risk a wrong
                // pairing.
                //
                // 'actor/'guard params get special handling: `emit_init` (emit_struct.rs)
                // emits a body-init's ::new() signature via plain `emit_type`, which — unlike
                // `emit_param`'s regular-function convention — does NOT borrow (`&Arc<Mutex<T>>`)
                // 'actor/'guard params; it takes them by value (`Arc<Mutex<T>>`), same as
                // 'shared. So the general `emit_let_value` dispatcher (which assumes the
                // by-reference function-parameter convention for these two qualifiers) would
                // emit a bare `&x` here — a type mismatch against the by-value signature.
                // Route through `emit_let_value_arc_qualified` instead, which produces the
                // owned `Arc::clone`/`Rc::clone` alias matching what's actually emitted.
                let param_types = self.struct_init_param_types.get(name);
                let mut all_args: Vec<String> = args.iter()
                    .enumerate()
                    .map(|(i, a)| {
                        match param_types {
                            // `args` may be shorter than the full param list (trailing
                            // params filled from defaults below) but never longer.
                            Some(tys) if tys.len() >= args.len() => {
                                let ty = &tys[i];
                                if Self::is_arc_qualified(ty) {
                                    self.emit_let_value_arc_qualified(ty, &a.value)
                                } else if let Type::Qualified(base_q, OwnerQual::Observed) = Self::resolve_bare_observed(ty) {
                                    // `'observed` init param, positional call (the
                                    // `@ObservedObject`-shaped case, e.g. `View(m)` calling
                                    // `init(FormModel'actor'observed model): self.model = model`)
                                    // — same "already observed → clone the whole wrapper;
                                    // otherwise wrap a fresh constructor expression" logic as
                                    // the labeled-arg struct-literal path above, needed for the
                                    // identical reason: `emit_init`'s own by-value ::new()
                                    // signature (unlike `emit_param`'s by-reference convention
                                    // for an ordinary function parameter) means a caller passing
                                    // an already-`&`-borrowed observed var/param straight through
                                    // needs a `.clone()` to produce the owned value the
                                    // constructor expects — Rust's own method-call autoderef
                                    // makes `m.clone()` work whether `m` is itself a reference or
                                    // an owned value, so one shape covers both.
                                    let (struct_name, base) = match *base_q {
                                        Type::Qualified(inner, base) => (
                                            match *inner { Type::Named(n) => Some(n), _ => None },
                                            base,
                                        ),
                                        _ => (None, OwnerQual::Inline),
                                    };
                                    let already_observed = struct_name.as_ref().is_some_and(|sn| {
                                        matches!(&a.value.kind, ExprKind::Var(v)
                                            if self.observed_locals.get(v.as_str()) == Some(&(sn.clone(), base.clone())))
                                    });
                                    if already_observed {
                                        format!("{}.clone()", self.emit_expr(&a.value))
                                    } else if let Some(struct_name) = struct_name {
                                        let raw = self.emit_let_value(Some(&Type::Named(struct_name.clone())), &a.value);
                                        let wrapped = self.wrap_observed_base(&struct_name, &base, &raw);
                                        format!("BoringObserved::new({})", wrapped)
                                    } else {
                                        self.emit_let_value(Some(ty), &a.value)
                                    }
                                } else {
                                    self.emit_let_value(Some(ty), &a.value)
                                }
                            }
                            _ => self.emit_expr(&a.value),
                        }
                    })
                    .collect();
                if let Some(defaults) = self.struct_init_defaults.get(name).cloned() {
                    for def in defaults.iter().skip(all_args.len()).flatten() {
                        all_args.push(def.clone());
                    }
                }
                let args_s = all_args.join(", ");
                return format!("{}::new({})", name, args_s);
            }

            if let Some(fields) = self.struct_fields.get(name) {
                if !fields.is_empty() && args.len() <= fields.len() {
                    // Check if the struct has an init (new() function); if so, use ::new().
                    // Heuristic: if all args are positional and fields are known, use struct literal.
                    let lit_fields: Vec<String> = args.iter().enumerate()
                        .map(|(i, a)| {
                            let (fname, fty) = &fields[i];
                            // `name: expr` in Boring struct call is parsed as a single-param
                            // closure `|name| expr` when `:` is used. If the closure param
                            // matches the field name, unwrap and treat as a labeled value.
                            let effective_value = if let ExprKind::Closure(params, _, body, _, _) = &a.value.kind {
                                if params.len() == 1 && params[0].name == *fname {
                                    match body {
                                        ClosureBody::Expr(e) => e.as_ref(),
                                        _ => &a.value,
                                    }
                                } else { &a.value }
                            } else { &a.value };
                            // 'actor/'guard fields: `emit_let_value`'s dispatch for these two
                            // qualifiers assumes the by-reference function-parameter calling
                            // convention (`&Arc<Mutex<T>>`, matching `emit_param`) — appropriate
                            // for a call argument, but wrong here: a struct literal field needs
                            // an owned `Arc<Mutex<T>>`/`Arc<RwLock<T>>` value, not a borrow.
                            // Route through `emit_let_value_arc_qualified` instead, same fix as
                            // the `struct_has_init_body` ::new(args) branch above.
                            let val = self.emit_ctor_field_value(name, fname, Some(fty), effective_value);
                            format!("{}: {}", escape_rust_keyword(fname), val)
                        })
                        .collect();
                    // Fill missing fields with defaults if any.
                    // Priority: init param defaults > transient Cell defaults > Optional → None.
                    let init_defaults = self.struct_init_defaults.get(name).cloned().unwrap_or_default();
                    let extra_fields: Vec<String> = fields.iter().skip(args.len()).enumerate()
                        .filter_map(|(offset_i, (fname, fty))| {
                            let param_idx = args.len() + offset_i;
                            let key = format!("{}::{}", name, fname);
                            if let Some((is_copy, _, default_val)) = self.transient_fields.get(&key) {
                                let init = if *is_copy {
                                    format!("std::cell::Cell::new({})", default_val)
                                } else {
                                    format!("std::cell::RefCell::new({})", default_val)
                                };
                                Some(format!("{}: {}", escape_rust_keyword(fname), init))
                            } else if let Some(Some(def)) = init_defaults.get(param_idx) {
                                // Init param had an explicit default value.
                                Some(format!("{}: {}", escape_rust_keyword(fname), def))
                            } else if let Some(def) = self.struct_field_defaults.get(&key).cloned() {
                                Some(format!("{}: {}", escape_rust_keyword(fname), self.emit_struct_field_value(Some(fty), &def)))
                            } else if matches!(fty, Type::Optional(_)) {
                                Some(format!("{}: None", fname))
                            } else {
                                None
                            }
                        })
                        .collect();
                    let mut all_fields = lit_fields;
                    all_fields.extend(extra_fields);
                    return format!("{} {{ {} }}", name, all_fields.join(", "));
                }
            }
            // Enum variant with positional args.
            if let Some(enum_name) = self.enum_variants.get(name) {
                if self.enum_variant_field_types.contains_key(&format!("{}::{}", enum_name, name)) {
                    return self.emit_enum_variant_ctor(enum_name, name, args);
                }
                let args_s = self.emit_args(args);
                return format!("{}::{}({})", enum_name, name, args_s);
            }
            // Fallback: literal tuple-struct call for hand-verified external types (see
            // `Transpiler::KNOWN_EXTERNAL_TUPLE_STRUCTS`'s doc in src/transpiler/mod.rs),
            // else ::new(args) (requires a new() function to exist).
            let args_s = if name == "Anchor" && args.len() == 1 && matches!(&args[0].value.kind, ExprKind::Array(elems) if elems.len() == 2) {
                if let ExprKind::Array(elems) = &args[0].value.kind {
                    let e0 = self.emit_expr(&elems[0]);
                    let e1 = self.emit_expr(&elems[1]);
                    format!("Vec2::new(({}) as f32, ({}) as f32)", e0, e1)
                } else {
                    self.emit_args(args)
                }
            } else {
                self.emit_args(args)
            };
            if self.is_known_external_tuple_struct(name) {
                return format!("{}({})", name, args_s);
            }
            // Semaphore::new and similar tokio primitives expect usize, but Boring's
            // `uint` maps to u64. Cast the first argument to usize automatically.
            if matches!(name, "Semaphore" | "RwLock") {
                return format!("{}::new({} as usize)", name, args_s);
            }
            format!("{}::new({})", name, args_s)
        }
    }

    /// Resolves the struct type name of an expression that denotes a struct-typed
    /// value (a plain var, `self`, or a chain of field accesses) — used by
    /// `infer_float_width` to look field types up in `struct_fields`. Mirrors the
    /// `var_struct_types` / `var_types` fallback already used by field-access
    /// emission elsewhere in this file (e.g. `field_is_arc` above).
    pub(crate) fn resolve_struct_name(&self, e: &Expr) -> Option<String> {
        let named = |t: &Type| -> Option<String> {
            match t.without_mut() {
                Type::Named(n) => Some(n.clone()),
                Type::Qualified(inner, _) => match inner.without_mut() {
                    Type::Named(n) => Some(n.clone()),
                    _ => None,
                },
                _ => None,
            }
        };
        match &e.kind {
            ExprKind::Var(v) if v == "self" => self.self_type.clone(),
            ExprKind::Var(v) => self.local_struct(v)
                .or_else(|| self.local_type(v.as_str()).and_then(&named)),
            ExprKind::Field(base, field) => {
                if is_resource_qualifier_obj(base) {
                    if let Some(info) = self.ecs_resource_info.get(field) {
                        return Some(info.rust_type.clone());
                    }
                    return Some(snake_to_pascal(&camel_to_snake(field)));
                }
                let struct_name = self.resolve_struct_name(base)?;
                self.struct_fields.get(struct_name.as_str())?
                    .iter().find(|(fname, _)| fname == field)
                    .and_then(|(_, fty)| named(fty))
            }
            // Unlike the historical resolver above, follow an indexed collection's
            // declared element/value type. This is the missing `m.layers[i] -> Layer`
            // edge needed by resident-field lookup, while retaining the permissive
            // external-type behavior of the Var/Field cases.
            ExprKind::Index(..) | ExprKind::LabeledIndex(..) =>
                self.resolve_expr_type(e).as_ref().and_then(named),
            _ => None,
        }
    }

    /// `Some("f32")`/`Some("f64")` when the expression's float width can be
    /// determined statically, `None` when it's ambiguous (e.g. an untyped literal)
    /// — used by `math_builtin_float_ty` below.
    pub(crate) fn infer_float_width(&self, e: &Expr) -> Option<&'static str> {
        let mut visiting = std::collections::HashSet::new();
        self.infer_float_width_inner(e, &mut visiting)
    }

    /// `visiting` guards the `var_init_exprs` fallback below against infinite recursion on
    /// self-referential shadowing (`let x = 1.0` then `let x = x * 2.0` — the second
    /// initializer's `Var("x")` refers to the *previous* binding, but `var_init_exprs` is a
    /// flat name→expr map that only remembers the latest one, so without a guard resolving
    /// it would recurse into itself forever instead of just giving up with `None`).
    fn infer_float_width_inner(&self, e: &Expr, visiting: &mut std::collections::HashSet<String>) -> Option<&'static str> {
        let width_of = |t: &Type| -> Option<&'static str> {
            match t {
                Type::Float16 => Some("f16"),
                Type::Named(n) if n == "float16" || n == "f16" => Some("f16"),
                Type::Float32 => Some("f32"),
                // Lowercase source spelling (`let float32 a = ...`) parses as
                // `Type::Named` — the transpiler has no separate alias-resolution
                // pass, so this is stored as-is (same reason other var_types
                // lookups throughout this file match both forms).
                Type::Named(n) if n == "float32" || n == "f32" => Some("f32"),
                Type::Float64 => Some("f64"),
                Type::Named(n) if n == "float64" || n == "float" || n == "f64" => Some("f64"),
                _ => None,
            }
        };
        match &e.kind {
            ExprKind::Cast(_, ty) => width_of(ty),
            ExprKind::Var(v) => {
                if let Some(w) = self.local_type(v.as_str()).and_then(width_of) {
                    return Some(w);
                }
                // Implicit self field access inside a struct method — a bare `x` inside
                // `req`/`def` on a struct with a `float32 x` field lowers to `self.x`
                // (see the `ExprKind::Var` case in `emit_expr` above), so its width must
                // be looked up the same way `emit_expr` resolves it, or a method body like
                // `sqrt(x * x + y * y)` falls through to the f64 default below even though
                // `x`/`y` are float32 fields.
                if !self.known_local_vars.contains(v.as_str()) {
                    if let Some(struct_name) = &self.self_type {
                        if let Some(fields) = self.struct_fields.get(struct_name.as_str()) {
                            if let Some((_, fty)) = fields.iter().find(|(fname, _)| fname == v) {
                                return width_of(fty);
                            }
                        }
                    }
                }
                // A `let`-bound local whose type wasn't recorded in `var_types` (e.g. an
                // unannotated `let rad = direction * 0.017453292` — arithmetic/unary-op
                // initializers aren't tracked into `var_types` at all, see emit_let.rs) —
                // fall back to the initializer expression's own inferred width, if we
                // still have it on hand.
                if !visiting.insert(v.clone()) {
                    return None;
                }
                let result = self.local_init_expr(v.as_str()).and_then(|init| self.infer_float_width_inner(init, visiting));
                visiting.remove(v.as_str());
                result
            }
            // Struct field access — e.g. `v.x` where `Velocity.x` is declared `float32`.
            ExprKind::Field(base, field) => {
                let struct_name = self.resolve_struct_name(base)?;
                let fields = self.struct_fields.get(struct_name.as_str())?;
                let (_, fty) = fields.iter().find(|(fname, _)| fname == field)?;
                width_of(fty)
            }
            // Arithmetic/unary propagate the width of whichever operand has a
            // known one (Boring requires matching widths to mix float32/float64
            // in arithmetic — docs/float-width-types.md §3 — so if one side is
            // known the other, if also known, necessarily agrees).
            ExprKind::BinOp(_, l, r) => self.infer_float_width_inner(l, visiting).or_else(|| self.infer_float_width_inner(r, visiting)),
            ExprKind::UnaryOp(_, inner) => self.infer_float_width_inner(inner, visiting),
            // `<T? expr> else default` yields the unwrapped `T`: use the default's width,
            // or the optional's own resolved element type.
            ExprKind::Else(_, default) => self.infer_float_width_inner(default, visiting)
                .or_else(|| self.resolve_expr_type(e).as_ref().and_then(width_of)),
            ExprKind::Array(elems) => elems.iter()
                .find_map(|elem| self.infer_float_width_inner(elem, visiting)),
            ExprKind::Index(base, _) => match &base.kind {
                ExprKind::Var(v) => match self.local_type(v.as_str()).map(Type::without_mut) {
                    Some(Type::Array(elem)) => width_of(elem),
                    _ => None,
                },
                _ => None,
            },
            ExprKind::MethodCall(recv, method, _) => {
                if matches!(method.as_str(),
                    "sqrt" | "cbrt" | "abs" | "floor" | "ceil" | "round"
                    | "exp" | "exp2" | "ln" | "log" | "log2" | "log10"
                    | "sin" | "cos" | "tan" | "asin" | "acos" | "atan"
                    | "atan2" | "sinh" | "cosh" | "tanh" | "sign" | "signum"
                    | "recip" | "toRadians" | "toDegrees" | "pow" | "powf" | "clamp")
                {
                    if let Some(width) = self.infer_float_width_inner(recv, visiting) {
                        return Some(width);
                    }
                }
                let struct_name = self.resolve_struct_name(recv)?;
                let key = format!("{}::{}", struct_name, method);
                self.struct_method_return_types.get(&key).and_then(width_of)
            }
            ExprKind::Call(callee, args) => {
                if let ExprKind::Var(fname) = &callee.kind {
                    match fname.as_str() {
                        "float16" => return Some("f16"),
                        "float32" => return Some("f32"),
                        "float" | "float64" => return Some("f64"),
                        // Nested builtin math call: `sqrt(sqrt(x))` etc. lowers to
                        // `(<arg> as ty).sqrt()`, so its own result width is exactly
                        // its argument's inferred width.
                        "sqrt" | "abs" | "floor" | "ceil" | "round" | "sin" | "cos" | "tan"
                            | "asin" | "acos" | "atan" | "atan2" | "exp" | "tanh"
                            | "log" | "log2" | "log10" | "sign"
                            if !args.is_empty() => return self.infer_float_width_inner(&args[0].value, visiting),
                        // Two-operand math: either side may be an untyped literal, so
                        // take the first operand with a known width.
                        "pow" | "atan2" => return args.iter()
                            .find_map(|arg| self.infer_float_width_inner(&arg.value, visiting)),
                        "min" | "max" | "clamp" => return args.iter()
                            .find_map(|arg| self.infer_float_width_inner(&arg.value, visiting)),
                        "sum" if !args.is_empty() =>
                            return self.infer_float_width_inner(&args[0].value, visiting),
                        _ => {}
                    }
                    self.fn_return_types.get(fname.as_str()).and_then(width_of)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// "f32" when `e` is known to be `float32`-typed, else the default "f64" —
    /// used by the free-function math builtins below (`sqrt(x)`, `abs(x)`, …) so
    /// a `float32` argument (including one buried in a struct field or an
    /// arithmetic expression over one, not just a bare variable) doesn't get
    /// silently widened to `f64` and back (docs/float-width-types.md —
    /// float32/float64 are distinct runtime types with the same method surface,
    /// so the cast target just needs to match the argument's own width instead of
    /// always assuming 64-bit).
    pub(crate) fn math_builtin_float_ty(&self, e: &Expr) -> &'static str {
        match self.infer_float_width(e) {
            // Compute half-precision transcendental operations in f32, then
            // explicitly round their result back to f16 at the call boundary.
            Some("f16") => "f32",
            Some(width) => width,
            None => "f64",
        }
    }

    /// Like `math_builtin_float_ty` for two-operand builtins (`pow`, `atan2`):
    /// the first operand with a known width wins, so `pow(2.0, x_f32)` stays f32.
    pub(crate) fn math_builtin_pair_float_ty(&self, args: &[Arg]) -> &'static str {
        let known = args.iter().take(2).find(|a| self.infer_float_width(&a.value).is_some());
        self.math_builtin_float_ty(&known.unwrap_or(&args[0]).value)
    }

    pub(crate) fn wrap_math_result(&self, source: &Expr, result: String) -> String {
        if self.infer_float_width(source) == Some("f16") {
            format!("half::f16::from_f32({result})")
        } else {
            result
        }
    }

    pub(crate) fn emit_math_operand(&self, e: &Expr, ty: &str) -> String {
        let value = self.emit_expr(e);
        // Compound expressions often have no direct `resolve_expr_type` entry, but
        // `infer_float_width` deliberately propagates their operand width. Using the
        // latter keeps `(a_f16 + b_f16)` on the same conversion path as a bare f16.
        let is_f16 = self.infer_float_width(e) == Some("f16");
        if is_f16 {
            format!("{ty}::from({value})")
        } else {
            format!("({value} as {ty})")
        }
    }

    /// `min(1.5, x)`/`max(1.5, 2.5)`: `f64::max` is an inherent method, so a bare float
    /// literal receiver is an ambiguous `{float}` (E0689). Give it the width of the other
    /// operands, `f64` when they are literals too.
    fn pin_float_literal_receiver(&self, args: &[Arg], rendered: String) -> String {
        let literal = match &args[0].value.kind {
            ExprKind::Float(_) => true,
            ExprKind::UnaryOp(UnaryOp::Neg, inner) => matches!(inner.kind, ExprKind::Float(_)),
            _ => false,
        };
        if !literal { return rendered; }
        match args.iter().find_map(|a| self.infer_float_width(&a.value)) {
            Some("f16") => rendered,
            Some("f32") => format!("{} as f32", rendered),
            _ => format!("{} as f64", rendered),
        }
    }

    pub(crate) fn emit_builtin_call(&self, name: &str, args: &[Arg]) -> String {
        // Half math is evaluated through f32 because `half::f16` has no native
        // transcendental methods, but its observable result remains float16.
        // Round at every builtin boundary, matching the interpreter instead of
        // accidentally carrying extra f32/f64 precision through later expressions.
        if let Some(first) = args.first().filter(|a| self.infer_float_width(&a.value) == Some("f16")) {
            let unary = match name {
                "sqrt" | "abs" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan"
                | "exp" | "tanh" | "log2" | "log10" => Some(name),
                "log" => Some("ln"),
                _ => None,
            };
            if let Some(method) = unary {
                let operand = self.emit_math_operand(&first.value, "f32");
                return self.wrap_math_result(&first.value, format!("{operand}.{method}()"));
            }
            if name == "atan2" && args.len() >= 2 {
                let y = self.emit_math_operand(&first.value, "f32");
                let x = self.emit_math_operand(&args[1].value, "f32");
                return self.wrap_math_result(&first.value, format!("{y}.atan2({x})"));
            }
            if name == "pow" && args.len() >= 2 {
                let base = self.emit_math_operand(&first.value, "f32");
                let exp = self.emit_math_operand(&args[1].value, "f32");
                return self.wrap_math_result(&first.value, format!("{base}.powf({exp})"));
            }
        }
        match name {
            // some(x) → Some(x): wrap a value in Option
            "some" if args.len() == 1 => {
                let v = self.emit_expr_owned(&args[0].value);
                format!("Some({})", v)
            }
            "print" | "println" => {
                self.emit_print_call(true, args)
            }
            "write" | "eprint" => {
                self.emit_print_call(false, args)
            }
            "format" => {
                self.emit_print_call_named("format", args)
            }
            // Log-level builtins: `[LEVEL] message` on stderr, matching the interpreter
            // exactly (`call_display_builtin`, methods.rs: `eprintln!("[INFO] {}", ...)`).
            // Previously mapped to `log::info!`/etc., which requires a registered logger
            // backend (`env_logger::init()` or similar) to print anything at all — the
            // `log` crate's macros are a silent no-op facade otherwise. Nothing in a
            // `boring build` full-project output ever registered one (no `env_logger`
            // dependency, no init call in `main()`), so every `info`/`warn`/`debug`/
            // `trace`/`error` call in a compiled binary silently produced zero output
            // (confirmed via examples/tokio.br running clean with no program output at
            // all). Plain `eprintln!` needs no setup and matches `boring run`'s output.
            "error" | "warn" | "info" | "debug" | "trace" => {
                let call = self.emit_print_call_named("eprintln", args);
                let level = name.to_uppercase();
                match call.find('"') {
                    Some(pos) => format!("{}\"[{}] {}", &call[..pos], level, &call[pos + 1..]),
                    // `emit_print_call_named` only omits the quote for a zero-arg call
                    // (`eprintln!()`) — still worth a level marker on its own.
                    None => format!("eprintln!(\"[{}]\")", level),
                }
            }
            "assert" => {
                if args.len() == 1 {
                    format!("assert!({})", self.emit_expr(&args[0].value))
                } else {
                    let cond = self.emit_expr(&args[0].value);
                    let msg = self.emit_expr(&args[1].value);
                    format!("assert!({}, \"{{:?}}\", {})", cond, msg)
                }
            }
            "assert_eq" => {
                let (a, b) = self.emit_assert_cmp_args(&args[0].value, &args[1].value);
                if args.len() > 2 {
                    let msg = self.emit_expr(&args[2].value);
                    format!("assert_eq!({}, {}, \"{{:?}}\", {})", a, b, msg)
                } else {
                    format!("assert_eq!({}, {})", a, b)
                }
            }
            "assert_neq" => {
                let (a, b) = self.emit_assert_cmp_args(&args[0].value, &args[1].value);
                format!("assert_ne!({}, {})", a, b)
            }
            "panic" => {
                if args.is_empty() {
                    "panic!(\"explicit panic\")".into()
                } else {
                    format!("panic!(\"{{:?}}\", {})", self.emit_expr(&args[0].value))
                }
            }
            "dbg" => {
                if args.is_empty() {
                    "dbg!()".into()
                } else if args.len() == 1 {
                    format!("dbg!({})", self.emit_expr(&args[0].value))
                } else {
                    let args_s: Vec<String> = args.iter().map(|a| self.emit_expr(&a.value)).collect();
                    format!("dbg!({})", args_s.join(", "))
                }
            }
            "todo" => {
                if args.is_empty() {
                    "todo!()".into()
                } else {
                    format!("todo!(\"{{:?}}\", {})", self.emit_expr(&args[0].value))
                }
            }
            "unreachable" => {
                if args.is_empty() {
                    "unreachable!()".into()
                } else {
                    format!("unreachable!(\"{{:?}}\", {})", self.emit_expr(&args[0].value))
                }
            }
            "len" => {
                // For actor (Arc<Mutex<T>>) variables, lock first.
                if let Some(first) = args.first() {
                    if let ExprKind::Var(v) = &first.value.kind {
                        if (self.is_mutex_local(v.as_str()) || self.var_mutex_task_types.contains(v.as_str())) && self.in_async {
                            return format!("{}.len()", self.mutex_var_read(v, v));
                        }
                    }
                }
                let a = self.emit_expr(&args[0].value);
                if self.expr_is_string_receiver(&args[0].value) {
                    return Self::str_scalar_len(&a);
                }
                format!("{}.len()", a)
            }
            // `int(x)`/`uint(x)`/`float(x)` on a string arg must parse, not `as`-cast --
            // Arc<str>/&str can't be cast to a numeric type at all in Rust ("non-primitive
            // cast"). Only numeric args (the common case) get the plain `as` cast.
            "int" | "uint" | "uint8"
                | "int8" | "int16" | "int32" | "int64" | "int128"
                | "uint16" | "uint32" | "uint64" | "uint128"
                if self.is_string_expr(&args[0].value) => {
                let rust_ty = normalize_type_name(name, self.use_rc_str());
                format!("{}.trim().parse::<{}>().unwrap_or(0)", self.emit_expr(&args[0].value), rust_ty)
            }
            "float" | "float64" if self.is_string_expr(&args[0].value) =>
                format!("{}.trim().parse::<f64>().unwrap_or(0.0)", self.emit_expr(&args[0].value)),
            "float16" if self.is_string_expr(&args[0].value) =>
                format!("{}.trim().parse::<f32>().map(half::f16::from_f32).unwrap_or(half::f16::ZERO)", self.emit_expr(&args[0].value)),
            "float32" if self.is_string_expr(&args[0].value) =>
                format!("{}.trim().parse::<f32>().unwrap_or(0.0)", self.emit_expr(&args[0].value)),
            "int" | "uint" | "uint8"
                | "int8" | "int16" | "int32" | "int64" | "int128"
                | "uint16" | "uint32" | "uint64" | "uint128"
                if self.infer_float_width(&args[0].value) == Some("f16") => {
                let rust_ty = normalize_type_name(name, self.use_rc_str());
                format!("(f32::from({}) as {})", self.emit_expr(&args[0].value), rust_ty)
            }
            "int" | "uint" | "uint8"
                | "int8" | "int16" | "int32" | "int64" | "int128"
                | "uint16" | "uint32" | "uint64" | "uint128" => {
                let rust_ty = normalize_type_name(name, self.use_rc_str());
                format!("({} as {})", self.emit_expr(&args[0].value), rust_ty)
            }
            "float" | "float64" if self.infer_float_width(&args[0].value) == Some("f16") =>
                format!("(f32::from({}) as f64)", self.emit_expr(&args[0].value)),
            "float" | "float64" => format!("({} as f64)", self.emit_expr(&args[0].value)),
            "float16" if self.infer_float_width(&args[0].value) == Some("f16") =>
                self.emit_expr(&args[0].value),
            "float16" => format!("half::f16::from_f32(({}) as f32)", self.emit_expr(&args[0].value)),
            "float32" if self.infer_float_width(&args[0].value) == Some("f16") =>
                format!("f32::from({})", self.emit_expr(&args[0].value)),
            "float32" => format!("({} as f32)", self.emit_expr(&args[0].value)),
            "str"   => {
                // Single non-string arg → conversion.
                // String first arg (with optional extra args) → format like format().
                if let Some(first) = args.first() {
                    if matches!(&first.value.kind, ExprKind::StringInterp(_)) || args.len() >= 2 {
                        return self.emit_print_call_named("format", args);
                    }
                }
                format!("{}.to_string()", self.emit_expr(&args[0].value))
            }
            // Math functions: boring global → Rust method on f64.
            // Cast argument to f64 to avoid "ambiguous numeric type" errors on literals.
            "sqrt" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.sqrt()", self.emit_math_operand(&args[0].value, ty))
            }
            "abs" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.abs()", self.emit_math_operand(&args[0].value, ty))
            }
            "floor" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.floor()", self.emit_math_operand(&args[0].value, ty))
            }
            "ceil" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.ceil()", self.emit_math_operand(&args[0].value, ty))
            }
            "round" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.round()", self.emit_math_operand(&args[0].value, ty))
            }
            "sin" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.sin()", self.emit_math_operand(&args[0].value, ty))
            }
            "cos" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.cos()", self.emit_math_operand(&args[0].value, ty))
            }
            "tan" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.tan()", self.emit_math_operand(&args[0].value, ty))
            }
            "asin" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.asin()", self.emit_math_operand(&args[0].value, ty))
            }
            "acos" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.acos()", self.emit_math_operand(&args[0].value, ty))
            }
            "atan" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.atan()", self.emit_math_operand(&args[0].value, ty))
            }
            "atan2"      => {
                let ty = self.math_builtin_pair_float_ty(args);
                let y = self.emit_math_operand(&args[0].value, ty);
                let x = self.emit_math_operand(&args[1].value, ty);
                format!("{}.atan2({})", y, x)
            }
            "exp" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.exp()", self.emit_math_operand(&args[0].value, ty))
            }
            "tanh" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.tanh()", self.emit_math_operand(&args[0].value, ty))
            }
            "log"        => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.ln()", self.emit_math_operand(&args[0].value, ty))
            }
            "log2" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.log2()", self.emit_math_operand(&args[0].value, ty))
            }
            "log10" => {
                let ty = self.math_builtin_float_ty(&args[0].value);
                format!("{}.log10()", self.emit_math_operand(&args[0].value, ty))
            }
            "pow"        => {
                let ty = self.math_builtin_pair_float_ty(args);
                let b = self.emit_math_operand(&args[0].value, ty);
                let e = self.emit_math_operand(&args[1].value, ty);
                format!("{}.powf({})", b, e)
            }
            "min"        => {
                if args.len() == 1 {
                    format!("{}.iter().cloned().reduce(f64::min).expect(\"cannot compute min of empty collection\")", self.emit_expr(&args[0].value))
                } else {
                    let half = args.iter().any(|a| self.infer_float_width(&a.value) == Some("f16"));
                    let render = |e: &Expr| {
                        if half && matches!(&e.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_)) {
                            format!("half::f16::from_f32(({}) as f32)", self.emit_expr(e))
                        } else { self.emit_expr(e) }
                    };
                    let a = self.pin_float_literal_receiver(args, render(&args[0].value));
                    let b = render(&args[1].value);
                    format!("({}).min({})", a, b)
                }
            }
            "max"        => {
                if args.len() == 1 {
                    format!("{}.iter().cloned().reduce(f64::max).expect(\"cannot compute max of empty collection\")", self.emit_expr(&args[0].value))
                } else {
                    let half = args.iter().any(|a| self.infer_float_width(&a.value) == Some("f16"));
                    let render = |e: &Expr| {
                        if half && matches!(&e.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_)) {
                            format!("half::f16::from_f32(({}) as f32)", self.emit_expr(e))
                        } else { self.emit_expr(e) }
                    };
                    let a = self.pin_float_literal_receiver(args, render(&args[0].value));
                    let b = render(&args[1].value);
                    format!("({}).max({})", a, b)
                }
            }
            "sum"        => {
                let a = self.emit_expr(&args[0].value);
                format!("{}.iter().copied().reduce(|acc, v| acc + v).unwrap_or_default()", a)
            }
            "clamp"      => {
                let half = args.iter().any(|a| self.infer_float_width(&a.value) == Some("f16"));
                let render = |e: &Expr| {
                    if half && matches!(&e.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_)) {
                        format!("half::f16::from_f32(({}) as f32)", self.emit_expr(e))
                    } else { self.emit_expr(e) }
                };
                let x  = self.pin_float_literal_receiver(args, render(&args[0].value));
                let lo = render(&args[1].value);
                let hi = render(&args[2].value);
                format!("({}).clamp({}, {})", x, lo, hi)
            }
            "bitsToFloat" => format!("(f32::from_bits({} as u32) as f64)", self.emit_expr(&args[0].value)),
            "floatToBits" if self.infer_float_width(&args[0].value) == Some("f16") =>
                format!("(f32::from({}).to_bits() as isize)", self.emit_expr(&args[0].value)),
            "floatToBits" => format!("(({} as f32).to_bits() as isize)", self.emit_expr(&args[0].value)),
            "sign"       => format!("({}).signum()", self.pin_float_literal_receiver(args, self.emit_expr(&args[0].value))),
            "isNaN"      => format!("({}).is_nan()", self.emit_expr(&args[0].value)),
            "isInfinite" => format!("({}).is_infinite()", self.emit_expr(&args[0].value)),
            "readLine"   => {
                // Returns None on EOF, Some(line) otherwise (trim_end strips trailing \n/\r).
                format!("{{ let mut __line = String::new(); let __n = std::io::stdin().read_line(&mut __line).unwrap_or(0); if __n == 0 {{ None }} else {{ Some({}::<str>::from(__line.trim_end_matches('\\n').trim_end_matches('\\r'))) }} }}", self.str_ptr())
            }
            // drop(x) — explicitly releases ownership, maps directly to Rust's drop()
            "drop" => {
                let a = self.emit_expr(&args[0].value);
                format!("drop({})", a)
            }
            // args() — argv-style CLI arguments, C/Python convention: args()[0] is
            // the program name (the binary's own path, exactly as the OS was asked
            // to invoke it — reflects renames/symlinks/aliases), args()[1..] are its
            // real arguments. No `.skip(1)`: unlike `boring run` (interpreter/mod.rs),
            // there is no `boring`-prefix to strip here — `std::env::args()`'s own
            // argv[0] already is this program's name.
            "args" => {
                format!("std::env::args().map(|s| {}::<str>::from(s)).collect::<Vec<_>>()", self.str_ptr())
            }
            // raw_args() — same as args() in compiled binaries (there is no `boring run`
            // prefix to strip, and no implicit `--` filtering either way).
            "raw_args" => {
                format!("std::env::args().map(|s| {}::<str>::from(s)).collect::<Vec<_>>()", self.str_ptr())
            }
            // environment(name) -> string? — absence and non-Unicode values are
            // ordinary None values, so callers can use `else` without an unwrap.
            "environment" => {
                let name = self.emit_expr(&args[0].value);
                format!("std::env::var(&*({})).ok().map({}::<str>::from)", name, self.str_ptr())
            }
            "ord" => {
                let s = self.emit_expr(&args[0].value);
                // Parenthesised: a bare `X as isize` followed by `<` / `<<` parses as generic args.
                format!("(({}).chars().next().expect(\"ord: empty string\") as isize)", s)
            }
            "chr" => {
                let n = self.emit_expr(&args[0].value);
                format!("{}::<str>::from(char::from_u32({} as u32).expect(\"chr: invalid codepoint\").to_string())", self.str_ptr(), n)
            }
            "exit" => {
                let code = self.emit_expr(&args[0].value);
                format!("{{ std::process::exit({} as i32) }}", code)
            }
            // json(v) → serde_json::to_string(&v).unwrap_or_default()
            "json" => {
                self.uses_serde.set(true);
                let a = self.emit_expr(&args[0].value);
                format!("serde_json::to_string(&{}).unwrap_or_default()", a)
            }
            _ => {
                // Look up registered signature for optional-arg coercion
                if !self.fn_sigs.contains_key(name) && self.local_fn_type(name).is_some() {
                    return format!("{}({})", escape_rust_keyword(name), self.emit_fn_local_args(name, args));
                }
                let mut args_s = self.emit_args_coerced_vec(name, args);
                // A free function Boring has no declaration for — one pulled in by
                // `use std.fs.create_dir_all` and the like — has no signature to coerce
                // against, so the generic path above would pass a `string` argument by value
                // (`create_dir_all(Arc::clone(&dir))`, E0277: `Arc<str>: AsRef<Path>`). Give it
                // the same `(&*s)` deref the external instance/static-method fallback applies
                // (`emit_external_fallback_arg`), so the shape of the callee doesn't change how
                // a string argument is lowered.
                if self.is_external_free_fn(name) {
                    for (slot, a) in args_s.iter_mut().zip(args.iter()) {
                        if a.label.is_none() {
                            *slot = self.emit_external_fallback_arg(&a.value);
                        }
                    }
                }
                format!("{}({})", escape_rust_keyword(name), args_s.join(", "))
            }
        }
    }

    /// Is a bare `name(...)` call a free function Boring never saw a declaration for — i.e. an
    /// external Rust function brought in by `use`? Not a Boring `def`, not a local/parameter
    /// (closure or function value), not a callable-struct instance.
    pub(crate) fn is_imported_external_fn(&self, name: &str) -> bool { self.is_external_free_fn(name) }

    fn is_external_free_fn(&self, name: &str) -> bool {
        !self.fn_sigs.contains_key(name)
            && !self.known_local_vars.contains(name)
            && !self.fn_current_params.contains_key(name)
            && !self.is_struct_local(name)
            && !self.task_fns.contains(name)
            && !self.user_top_level_names.contains(name)
    }

    pub(crate) fn emit_print_call(&self, newline: bool, args: &[Arg]) -> String {
        let macro_name = if newline { "println" } else { "print" };
        self.emit_print_call_named(macro_name, args)
    }

    pub(crate) fn emit_print_call_named(&self, macro_name: &str, args: &[Arg]) -> String {
        if args.is_empty() {
            return format!("{}!()", macro_name);
        }
        // Positional substitution: `print "..{}..", expr, expr2`
        // First arg is a string template where `{}` holes bind to extra args in order.
        // Inline `{name}` holes are interleaved naturally (left-to-right).
        if args.len() >= 2 {
            if let ExprKind::StringInterp(segs) = &args[0].value.kind {
                let positional: Vec<String> = args[1..].iter()
                    .map(|a| self.emit_expr(&a.value))
                    .collect();
                let (fmt, combined) = self.build_positional_format(segs, &positional);
                return if combined.is_empty() {
                    format!("{}!(\"{}\")", macro_name, fmt)
                } else {
                    format!("{}!(\"{}\", {})", macro_name, fmt, combined.join(", "))
                };
            }
        }
        // If the single arg is a string interp, unfold it
        if args.len() == 1 {
            if let ExprKind::StringInterp(segs) = &args[0].value.kind {
                let (fmt, extra_args) = self.build_format_string(segs);
                return if extra_args.is_empty() {
                    format!("{}!(\"{}\")", macro_name, fmt)
                } else {
                    format!("{}!(\"{}\", {})", macro_name, fmt, extra_args.join(", "))
                };
            }
            if let ExprKind::Str(s) = &args[0].value.kind {
                // Hole-free literal becomes the format string: re-double literal braces.
                return format!("{}!(\"{}\")", macro_name, escape_str(s).replace('{', "{{").replace('}', "}}"));
            }
        }
        // General case: println!("{}", arg) or println!("{} {}", a, b)
        // Vec collections use BoringFmt(&v) with "{}" so strings show without debug quotes.
        // HashMap/HashSet fall back to "{:?}" since they have no Display impl.
        // Optional values are unwrapped: `bm1` (Option<T>) → `bm1.as_ref().map_or(...)`.
        let args_with_specs: Vec<(String, &str)> = args.iter().map(|a| {
            let is_optional_var = matches!(&a.value.kind,
                ExprKind::Var(n) if self.optional_vars.contains(n.as_str()));
            // Also detect function calls that return Optional types.
            let is_optional_call = !is_optional_var && matches!(&a.value.kind,
                ExprKind::Call(callee, _) | ExprKind::GenericCall(callee, _, _)
                if matches!(&callee.kind, ExprKind::Var(n)
                    if matches!(self.fn_return_types.get(n.as_str()), Some(Type::Optional(_)))));
            // Same, for a *method* call on a known struct-typed variable, e.g. `print
            // s.peek()` where `peek` is declared `req T? peek()` — found wiring
            // `boring.collections`'s `Stack<T>`/`Queue<T>` (docs/cross-project-code-
            // sharing-gap.md's stdlib work): without this, `print s.pop()` compiled to
            // `println!("{}", s.pop())` and failed (`Option<T>` has no `Display` impl),
            // even though the exact same struct_method_return_types lookup already
            // recognizes this shape for `return`/tail-expression Some()-wrapping
            // elsewhere (emit_flow.rs, emit_stmt.rs).
            let is_optional_method_call = !is_optional_var && !is_optional_call
                && matches!(&a.value.kind, ExprKind::MethodCall(recv, method, _)
                    if matches!(&recv.kind, ExprKind::Var(v)
                        if self.local_struct(v).as_ref().map(|sty| {
                            self.struct_method_return_types
                                .get(&format!("{}::{}", sty, method))
                                .map(|t| matches!(t, Type::Optional(_)))
                                .unwrap_or(false)
                        }).unwrap_or(false)));
            let is_optional = is_optional_var || is_optional_call || is_optional_method_call
                // Anything else whose resolved type is `T?` (`let q = try? f(0)`, `int? z`,
                // an optional struct field): printed as `nil` or the value, like the interpreter.
                || self.resolve_expr_type(&a.value)
                    .is_some_and(|ty| matches!(ty.without_mut(), Type::Optional(_)))
                // `print s as int`: a string parse, `nil` when the text is not a number.
                || (matches!(&a.value.kind, ExprKind::Cast(..))
                    && self.cast_is_string_parse(&a.value, &self.emit_expr(&a.value)));
            if is_optional {
                let raw = self.emit_expr(&a.value);
                if let Some(r) = self.typed_collection_fmt(&a.value, &raw) { return r; }
            }
            let expr_s = if is_optional {
                let v = self.emit_expr(&a.value);
                format!("{}.as_ref().map_or_else(|| \"nil\".to_string(), |v| format!(\"{{}}\", v))", v)
            } else {
                self.emit_expr(&a.value)
            };
            if is_optional {
                return (expr_s, "{}");
            }
            let is_global_array = matches!(&a.value.kind, ExprKind::Var(n)
                if self.global_vars_used_in_fns.contains(n.as_str()))
                && matches!(self.resolve_expr_type(&a.value).as_ref().map(|t| t.without_mut()),
                    Some(Type::Array(_)));
            let is_vec_var = matches!(&a.value.kind, ExprKind::Var(n) if self.vec_vars.contains(n.as_str()))
                || self.expr_field_is_array(&a.value)
                || is_global_array;
            let is_col =
                is_global_array || looks_like_collection(&expr_s)
                || matches!(&a.value.kind, ExprKind::Var(n) if self.collection_vars.contains(n.as_str()))
                || matches!(&a.value.kind, ExprKind::Array(_))
                || self.expr_returns_collection(&a.value);
            let (expr_s, spec) = self.typed_collection_fmt(&a.value, &expr_s)
                .unwrap_or_else(|| boring_vec_fmt(expr_s, is_col, is_vec_var));
            (expr_s, spec)
        }).collect();
        let placeholders: String = args_with_specs.iter().map(|(_, s)| *s).collect::<Vec<_>>().join(" ");
        let args_s: Vec<String> = args_with_specs.into_iter().map(|(e, _)| e).collect();
        format!("{}!(\"{}\", {})", macro_name, placeholders, args_s.join(", "))
    }

}

/// A primitive scalar: copied, never moved, so a by-value read of it needs no `.clone()`.
fn param_ty_is_copy_scalar(t: &Type) -> bool {
    matches!(t,
        Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64 | Type::Bool
            | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
            | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128)
}

impl Transpiler {
    pub(crate) fn emit_collection_query(&self, q: &QueryExpr) -> String {
        let iter_expr = self.emit_expr(&q.iterable);
        let vars_pat = if q.vars.len() == 1 {
            escape_rust_keyword(&q.vars[0])
        } else {
            format!("({})", q.vars.iter().map(|v| escape_rust_keyword(v)).collect::<Vec<_>>().join(", "))
        };
        // Build base iterator
        let mut chain = format!("({}).into_iter()", iter_expr);
        if let Some(w) = &q.where_clause {
            let cond = self.emit_expr(w);
            chain = format!("{}.filter(|{}| {})", chain, vars_pat, cond);
        }
        if let Some(p) = &q.projection {
            let proj = self.emit_expr(p);
            chain = format!("{}.map(|{}| {})", chain, vars_pat, proj);
        }
        match q.kind {
            EcsFetchKind::All => chain,
            EcsFetchKind::First | EcsFetchKind::Any => {
                if q.is_optional {
                    format!("{}.next()", chain)
                } else if self.in_throws || self.in_try_body {
                    format!("{}.next().ok_or_else(|| Box::<dyn std::error::Error + Send + Sync>::from(\"query found no matching element\"))?", chain)
                } else {
                    format!("{}.next().expect(\"query found no matching element\")", chain)
                }
            }
            EcsFetchKind::Single => {
                if q.is_optional {
                    format!("{{ let mut __it = {}; match __it.next() {{ None => None, Some(__first) => if __it.next().is_some() {{ panic!(\"query single found multiple matching elements\"); }} else {{ Some(__first) }} }} }}", chain)
                } else if self.in_throws || self.in_try_body {
                    format!("{{ let mut __it = {}; match __it.next() {{ None => return Err(Box::<dyn std::error::Error + Send + Sync>::from(\"query single found no matching element\")), Some(__first) => if __it.next().is_some() {{ return Err(Box::<dyn std::error::Error + Send + Sync>::from(\"query single found multiple matching elements\")); }} else {{ __first }} }} }}", chain)
                } else {
                    format!("{{ let mut __it = {}; match __it.next() {{ None => panic!(\"query single found no matching element\"), Some(__first) => if __it.next().is_some() {{ panic!(\"query single found multiple matching elements\"); }} else {{ __first }} }} }}", chain)
                }
            }
        }
    }

    /// Projection expression reading every one of `f`'s requested components off `entity_var`
    /// (already-resolved entity id, as a Rust expression) — shared by the normal querying path
    /// below (`entity_var` = the `__entity` the query closure just bound) and by a write-back-
    /// needing `let`'s re-emission through `ecs_fetch_entity_override` (`entity_var` = the hidden
    /// `__wbe_<name>` the entity was captured into once, up front — see `emit_ecs_ready_stmts`).
    fn boring_ecs_fetch_proj(&self, f: &EcsFetchExpr, entity_var: &str) -> String {
        let mut proj_parts = Vec::new();
        for c in &f.components {
            let n = c.ty.name().unwrap_or("()");
            if n == "Entity" {
                proj_parts.push(format!("{entity_var}.clone()"));
            } else if c.is_option {
                proj_parts.push(format!(
                    "__world.getComponent(&{entity_var}, Arc::<str>::from(\"{n}\")).and_then(|c| c.boring_as_any().downcast_ref::<{n}>().cloned())"
                ));
            } else {
                proj_parts.push(format!(
                    "__world.getComponent(&{entity_var}, Arc::<str>::from(\"{n}\")).and_then(|c| c.boring_as_any().downcast_ref::<{n}>().cloned()).unwrap()"
                ));
            }
        }
        if proj_parts.len() == 1 {
            proj_parts[0].clone()
        } else {
            format!("({})", proj_parts.join(", "))
        }
    }

    fn emit_boring_ecs_fetch(&self, f: &EcsFetchExpr) -> String {
        if let Some(entity_var) = self.ecs_fetch_entity_override.borrow().clone() {
            // Re-emission (through the ordinary `Stmt::Let` pipeline, for its mut/type handling)
            // of a write-back-needing `let` whose entity `emit_ecs_ready_stmts` already captured —
            // project straight off it, never query again.
            return self.boring_ecs_fetch_proj(f, &entity_var);
        }
        let mut with_names = Vec::new();
        for c in &f.components {
            if !c.is_option {
                if let Some(n) = c.ty.name() {
                    if n != "Entity" {
                        with_names.push(n.to_string());
                    }
                }
            }
        }
        let q_expr = Self::boring_ecs_query_expr(&f.where_clause, &with_names);
        if f.kind == EcsFetchKind::Any && f.components.is_empty() {
            return format!("!{q_expr}.is_empty()");
        }
        let proj = self.boring_ecs_fetch_proj(f, "__entity");
        match f.kind {
            EcsFetchKind::All => {
                format!("{q_expr}.into_iter().map(|__entity| {proj}).collect::<Vec<_>>()")
            }
            EcsFetchKind::First | EcsFetchKind::Any => {
                if f.is_optional {
                    format!("{q_expr}.into_iter().next().map(|__entity| {proj})")
                } else if self.ecs_query_throws {
                    format!("{q_expr}.into_iter().next().map(|__entity| {proj}).ok_or_else(|| Box::<dyn std::error::Error + Send + Sync>::from(\"no matching entity found\"))?")
                } else {
                    format!("{q_expr}.into_iter().next().map(|__entity| {proj}).expect(\"no matching entity found\")")
                }
            }
            EcsFetchKind::Single => {
                if f.is_optional {
                    format!("{q_expr}.into_iter().next().map(|__entity| {proj})")
                } else if self.ecs_query_throws {
                    format!("{{ let __es = {q_expr}; if __es.is_empty() {{ return Err(Box::<dyn std::error::Error + Send + Sync>::from(\"query single: no matching entity found\")); }} if __es.len() > 1 {{ return Err(Box::<dyn std::error::Error + Send + Sync>::from(\"query single: expected at most one matching entity, found multiple\")); }} let __entity = __es.into_iter().next().unwrap(); {proj} }}")
                } else {
                    format!("{{ let __es = {q_expr}; if __es.is_empty() {{ panic!(\"query single: no matching entity found\"); }} if __es.len() > 1 {{ panic!(\"query single: expected at most one matching entity, found multiple\"); }} let __entity = __es.into_iter().next().unwrap(); {proj} }}")
                }
            }
        }
    }

    fn try_emit_boring_ecs_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let is_commands = matches!(&obj.kind, ExprKind::Var(n) if n == "commands")
            || matches!(&obj.kind, ExprKind::Field(inner, f) if matches!(&inner.kind, ExprKind::Var(n) if n == "ecs") && f == "commands");
        if is_commands && method == "trigger" && args.len() == 1 {
            let ev_expr = &args[0].value;
            let ev_name = match &ev_expr.kind {
                ExprKind::Call(c, _) => match &c.kind {
                    ExprKind::Var(n) => Some(n.clone()),
                    _ => None,
                },
                _ => self.resolve_expr_type(ev_expr).and_then(|t| t.name().map(|s| s.to_string())),
            };
            if let Some(ename) = ev_name {
                let emitted = self.emit_expr(ev_expr);
                return Some(format!("__boring_trigger_{ename}(__world, &{emitted})"));
            }
        }
        if method == "clone" && args.is_empty() {
            if let ExprKind::Var(v) = &obj.kind {
                if let Some(st) = self.var_struct_types.get(v) {
                    if let Some(field) = self.ecs_deref_structs.get(st) {
                        return Some(format!("{v}.{field}.clone()"));
                    }
                }
            }
        }
        if is_commands && matches!(method, "insert_resource" | "insertResource") && args.len() == 1 {
            let res_expr = &args[0].value;
            let res_name = match &res_expr.kind {
                ExprKind::Call(c, _) => match &c.kind {
                    ExprKind::Var(n) => Some(n.clone()),
                    _ => None,
                },
                _ => self.resolve_expr_type(res_expr).and_then(|t| t.name().map(|s| s.to_string())),
            };
            if let Some(rname) = res_name {
                let emitted = self.emit_expr(res_expr);
                return Some(format!(
                    "__world.insertResource(Arc::<str>::from(\"{rname}\"), (Arc::new({emitted}) as Arc<dyn Resource>))"
                ));
            }
        }
        let is_child_spawner = matches!(&obj.kind, ExprKind::Var(n) if self.ecs_child_spawner_vars.borrow().iter().any(|v| v == n));
        if matches!(method, "with_children" | "withChildren") && args.len() == 1 {
            if let ExprKind::Closure(params, _, cbody, _, _) = &args[0].value.kind {
                let parent_e = self.emit_expr(obj);
                let pvar = params.first().map(|p| p.name.clone()).unwrap_or_else(|| "parent".to_string());
                self.ecs_child_spawner_vars.borrow_mut().push(pvar);
                let body_code = match cbody {
                    ClosureBody::Expr(e) => format!("{};", self.emit_expr(e)),
                    ClosureBody::Block(stmts) => {
                        let mut sub = self.make_sub();
                        sub.fn_returns_void = true;
                        for st in stmts {
                            sub.emit_stmt(st, false);
                        }
                        sub.out
                    }
                };
                self.ecs_child_spawner_vars.borrow_mut().pop();
                return Some(format!(
                    "{{ let __parent_e = {parent_e}.clone(); let mut __child_list: Vec<Entity> = __world.getComponent(&__parent_e, Arc::<str>::from(\"Children\")).and_then(|c| c.boring_as_any().downcast_ref::<Children>().cloned()).map(|ch| ch.entities).unwrap_or_default(); {body_code} __world.insertComponent(&__parent_e, Arc::<str>::from(\"Children\"), Arc::new(Children {{ entities: __child_list }}) as Arc<dyn Component>); }}"
                ));
            }
            return Some("()".to_string());
        }
        if (is_commands || is_child_spawner) && method == "spawn" {
            return Some(self.emit_boring_spawn_block(args, is_child_spawner));
        }
        if method == "despawn" && args.is_empty() {
            if matches!(&obj.kind, ExprKind::Var(n) if n == "ecs") {
                return Some("__commands.despawn(&__entity)".to_string());
            }
            if let ExprKind::MethodCall(inner_obj, inner_m, inner_args) = &obj.kind {
                if inner_m == "entity" && inner_args.len() == 1 && matches!(&inner_obj.kind, ExprKind::Var(n) if n == "commands") {
                    let e_str = self.emit_expr(&inner_args[0].value);
                    return Some(format!("__commands.despawn(&{e_str})"));
                }
            }
        }
        None
    }

    pub(crate) fn emit_boring_spawn_block(&self, args: &[Arg], is_child_spawner: bool) -> String {
        let mut stmts = Vec::new();
        stmts.push("let __e = __world.spawnEmpty();".to_string());
        let mut comp_exprs: Vec<&Expr> = Vec::new();
        let mut children_items: Option<&Vec<Expr>> = None;
        for a in args {
            if a.label.as_deref() == Some("children") {
                if let ExprKind::Array(items) = &a.value.kind {
                    children_items = Some(items);
                }
                continue;
            }
            if let ExprKind::Tuple(items) = &a.value.kind {
                comp_exprs.extend(items.iter());
            } else {
                comp_exprs.push(&a.value);
            }
        }
        let mut inserted_comps = std::collections::HashSet::new();
        for ce in comp_exprs {
            if let Some(Type::Tuple(elem_tys)) = self.resolve_expr_type(ce) {
                let emitted = self.emit_expr(ce);
                stmts.push(format!("let __bundle = {emitted};"));
                for (idx, elem_ty) in elem_tys.iter().enumerate() {
                    if let Some(cname) = elem_ty.name() {
                        inserted_comps.insert(cname.to_string());
                        stmts.push(format!(
                            "__world.insertComponent(&__e, Arc::<str>::from(\"{cname}\"), (Arc::new(__bundle.{idx}) as Arc<dyn Component>));"
                        ));
                    }
                }
                continue;
            }
            fn root_method_receiver_type(this: &Transpiler, e: &Expr) -> Option<String> {
                match &e.kind {
                    ExprKind::Var(n) if n.chars().next().is_some_and(|c| c.is_uppercase()) => Some(n.clone()),
                    ExprKind::MethodCall(inner, _, _) => root_method_receiver_type(this, inner),
                    ExprKind::Call(c, _) => match &c.kind {
                        ExprKind::Var(n) => Some(n.clone()),
                        _ => None,
                    },
                    _ => this.resolve_expr_struct_type(e)
                        .or_else(|| this.resolve_expr_type(e).and_then(|t| t.name().map(|s| s.to_string()))),
                }
            }
            let comp_name = match &ce.kind {
                ExprKind::Call(c, _) => match &c.kind {
                    ExprKind::Var(n) => Some(n.clone()),
                    ExprKind::Field(inner, _) => match &inner.kind {
                        ExprKind::Var(n) => Some(n.clone()),
                        _ => None,
                    },
                    _ => None,
                },
                ExprKind::MethodCall(obj, m, _) => match &obj.kind {
                    ExprKind::Var(n) if n.chars().next().is_some_and(|c| c.is_uppercase()) => Some(n.clone()),
                    ExprKind::Var(n) if m == "clone" => self.var_struct_types.get(n).cloned()
                        .or_else(|| self.resolve_expr_struct_type(obj))
                        .or_else(|| self.resolve_expr_type(obj).and_then(|t| t.name().map(|s| s.to_string()))),
                    _ if m == "clone" => self.resolve_expr_struct_type(obj)
                        .or_else(|| self.resolve_expr_type(obj).and_then(|t| t.name().map(|s| s.to_string()))),
                    _ => root_method_receiver_type(self, obj)
                        .or_else(|| self.resolve_expr_struct_type(ce))
                        .or_else(|| self.resolve_expr_type(ce).and_then(|t| t.name().map(|s| s.to_string()))),
                },
                ExprKind::Var(n) => self.var_struct_types.get(n).cloned()
                    .or_else(|| self.resolve_expr_struct_type(ce))
                    .or_else(|| self.resolve_expr_type(ce).and_then(|t| t.name().map(|s| s.to_string()))),
                _ => self.resolve_expr_struct_type(ce)
                    .or_else(|| self.resolve_expr_type(ce).and_then(|t| t.name().map(|s| s.to_string()))),
            };
            let emitted = self.emit_expr(ce);
            if let Some(cname) = comp_name {
                inserted_comps.insert(cname.clone());
                stmts.push(format!(
                    "__world.insertComponent(&__e, Arc::<str>::from(\"{cname}\"), (Arc::new({emitted}) as Arc<dyn Component>));"
                ));
            }
        }
        let mut required_queue: Vec<String> = inserted_comps.iter().cloned().collect();
        let mut seen_required = inserted_comps.clone();
        while let Some(cname) = required_queue.pop() {
            let Some(reqs) = self.component_requires.get(&cname).cloned() else { continue };
            for req in reqs {
                if !seen_required.insert(req.clone()) {
                    continue;
                }
                let ctor = if self.enum_decls.contains_key(req.as_str()) {
                    format!("{req}::default()")
                } else if self.struct_fields.get(req.as_str()).is_none_or(|f| f.is_empty()) {
                    format!("{req} {{}}")
                } else {
                    format!("{req}::new()")
                };
                stmts.push(format!(
                    "__world.insertComponent(&__e, Arc::<str>::from(\"{req}\"), (Arc::new({ctor}) as Arc<dyn Component>));"
                ));
                required_queue.push(req);
            }
        }
        if is_child_spawner {
            stmts.push("__world.insertComponent(&__e, Arc::<str>::from(\"ChildOf\"), (Arc::new(ChildOf { parent: __parent_e.clone() }) as Arc<dyn Component>));".to_string());
            stmts.push("__child_list.push(__e.clone());".to_string());
        }
        if let Some(items) = children_items {
            if !items.is_empty() {
                stmts.push("let mut __child_list: Vec<Entity> = Vec::new();".to_string());
                for item in items {
                    if let ExprKind::Call(_, child_args) = &item.kind {
                        let child_block = self.emit_boring_spawn_block(child_args, false);
                        stmts.push(format!("let __child_e = {child_block};"));
                        stmts.push("__world.insertComponent(&__child_e, Arc::<str>::from(\"ChildOf\"), (Arc::new(ChildOf { parent: __e.clone() }) as Arc<dyn Component>));".to_string());
                        stmts.push("__child_list.push(__child_e);".to_string());
                    }
                }
                stmts.push("__world.insertComponent(&__e, Arc::<str>::from(\"Children\"), (Arc::new(Children { entities: __child_list }) as Arc<dyn Component>));".to_string());
            }
        }
        stmts.push("__e".to_string());
        format!("{{ {} }}", stmts.join(" "))
    }
}


/// `code` with every `self.<field>` (as a whole path segment) spelled `local`.
fn replace_self_field(code: &str, field: &str, local: &str) -> String {
    let pat = format!("self.{field}");
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = String::with_capacity(code.len());
    let mut rest = code;
    let mut prev: Option<char> = None;
    while let Some(i) = rest.find(&pat) {
        let before = rest[..i].chars().next_back().or(prev);
        let after = rest[i + pat.len()..].chars().next();
        out.push_str(&rest[..i]);
        if before.is_some_and(|c| is_ident(c) || c == '.') || after.is_some_and(is_ident) {
            out.push_str(&pat);
        } else {
            out.push_str(local);
        }
        prev = pat.chars().next_back();
        rest = &rest[i + pat.len()..];
    }
    out.push_str(rest);
    out
}
