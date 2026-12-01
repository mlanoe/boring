// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of Boring.
// Boring is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// See the LICENSE file at the project root for the full text.

use super::*;
use super::Transpiler;
use super::helpers::*;

/// Extracts the receiver type name from a constructor call value, for either shape:
/// a bare struct constructor `TypeName(args)` (`ExprKind::Call(Var(name), _)`), or an
/// enum variant constructor `TypeName.Variant(args)` — parsed generically as
/// `ExprKind::MethodCall(Var(name), "Variant", args)` by `parse_expr.rs`'s postfix `.`
/// handling, same as any other dotted call; there is no dedicated enum-construction AST
/// node. Used by `try_emit_qualified_let`'s `'actor`/`'guard` branches to populate
/// `var_struct_types` for the non-mut-binding `def`-call diagnostic
/// (`emit_methods.rs`'s `resolve_receiver_type_name`) — struct constructors already got
/// this before enum variant fields could carry `mut` (docs/book.md); the enum
/// shape needs its own case since it's a `MethodCall`, not a `Call`, and so never matched
/// the struct-only pattern this mirrors.
pub(crate) fn constructor_type_name(value: &Expr) -> Option<&str> {
    match &value.kind {
        ExprKind::Call(callee, _) => {
            if let ExprKind::Var(type_name) = &callee.kind { Some(type_name.as_str()) } else { None }
        }
        ExprKind::MethodCall(receiver, _variant, _) => {
            if let ExprKind::Var(type_name) = &receiver.kind { Some(type_name.as_str()) } else { None }
        }
        _ => None,
    }
}

impl Transpiler {
    /// `T'actor` → `Arc<Mutex<T>>`/`Rc<RefCell<T>>`, `T'guard` → `Arc<RwLock<T>>`, and
    /// managed-mode `T'` (`OwnerQual::Owned`) over a user type — locking wrapper bindings
    /// that need their own constructor call and lock-guard shadow, not a plain `let`.
    /// Returns `true` if it fully emitted the binding (caller must return immediately).
    /// Shared emission for a binding that ends up with the `'atomic` representation —
    /// either an explicit `T'atomic` (Part 1) or a promoted `'actor`/`'guard` local
    /// (Part 2, `promote_atomic.rs`). `inner` is the scalar payload type.
    fn emit_atomic_let(&mut self, s: &LetStmt, inner: &Type, s_value: &Expr) {
        let atomic_ty = self.emit_atomic_type(inner);
        let raw_val = self.emit_let_value(Some(inner), s_value);
        let init = self.emit_atomic_new(inner, &raw_val);
        self.var_atomic_types.insert(s.name.clone());
        self.arc_vars.insert(s.name.clone());
        if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
            self.rc_vars.insert(s.name.clone());
        }
        let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
        let name = escape_rust_keyword(&s.name);
        self.line(&format!("{} {}: {} = {};", kw, name, atomic_ty, init));
    }

    /// Shared by every `'observed` construction site (local `let`, struct-field
    /// defaults, labeled-arg struct-literal construction, a fresh-constructed return
    /// value) — wraps an already-emitted raw base-typed expression (`raw_val`, exactly
    /// what `emit_let_value(Some(&Type::Named(struct_name)), ...)` produces) into
    /// whatever `V` the base qualifier alone would already be (`Inline`/`Owned`/
    /// `Actor`(`Task`)/`Guard`(`Task`) — see docs/book.md's "'observed" composition
    /// table). Does NOT wrap in `BoringObserved::new(...)` itself — callers do that
    /// (some need the raw base value for a `.clone()`-of-an-existing-observed-value
    /// shortcut instead, see `emit_constructor_inner`'s labeled-args handling).
    /// `'shared` never reaches here: rejected earlier by the checker
    /// (`check_observed_compatibility`).
    pub(crate) fn wrap_observed_base(&self, struct_name: &str, base: &OwnerQual, raw_val: &str) -> String {
        // Managed mode maps a bare `T'owned` over a user type to `Arc<Mutex<T>>`
        // (multi) / `RefCell<T>` (single) instead of `Box<T>` (see `emit_type`'s own
        // `OwnerQual::Owned` arm, which `BoringObserved<V>`'s `V` already picks up
        // correctly via straight recursion) — the *value* construction here must
        // mirror that same mode-dependent choice, or the annotation and the
        // initializer disagree (confirmed via a real `cargo build` type mismatch:
        // `BoringObserved::new` expecting `Arc<Mutex<Counter>>`, given `Box<Counter>`).
        let named = Type::Named(struct_name.to_string());
        let owned_ty_for_mode_check = Type::Qualified(Box::new(named), OwnerQual::Owned);
        let is_managed_owned = matches!(base, OwnerQual::Owned) && self.is_managed_owned_user(&owned_ty_for_mode_check);
        match base {
            OwnerQual::Inline => raw_val.to_string(),
            OwnerQual::Owned if is_managed_owned => self.wrap_managed(raw_val),
            OwnerQual::Owned => format!("Box::new({})", raw_val),
            OwnerQual::Actor => self.emit_actor_new(raw_val),
            OwnerQual::ActorTask => self.emit_actor_task_new(raw_val),
            OwnerQual::Guard => self.emit_guard_new(raw_val),
            OwnerQual::GuardTask => self.emit_guard_task_new(raw_val),
            // Any other base composed with 'observed (e.g. a scalar 'atomic — not part
            // of the required composition table) falls back to the raw value unwrapped;
            // not a supported combination, but avoids silently discarding the value.
            _ => raw_val.to_string(),
        }
    }

    /// Emits a `'observed`-qualified local — `BoringObserved<V>` (see
    /// `wrap_observed_base`'s doc for what `V` is). `caller` (`emit_let`) has already
    /// recorded `(struct_name, base)` in `self.observed_locals`, which
    /// `emit_methods::try_emit_observed_method_direct` (the primary, transparent
    /// `obs.method(...)` path — locks, calls, unlocks, notifies, mirroring how
    /// `'actor`/`'guard` already dispatch method calls transparently) and
    /// `try_emit_observed_method` (the explicit, silent `.value.method(...)` escape
    /// hatch — same lock/call, never notifies) both consult. This same map also now
    /// covers `'observed`-typed parameters (see `observed_locals`'s doc in `mod.rs`) —
    /// a parameter is just another named binding, so it needs no separate emission
    /// function here at all.
    fn emit_observed_let(&mut self, s: &LetStmt, struct_name: &str, base: &OwnerQual, s_value: &Expr) {
        let named = Type::Named(struct_name.to_string());
        let raw_val = self.emit_let_value(Some(&named), s_value);
        let is_managed_owned = matches!(base, OwnerQual::Owned)
            && self.is_managed_owned_user(&Type::Qualified(Box::new(named.clone()), OwnerQual::Owned));
        let base_wrapped = self.wrap_observed_base(struct_name, base, &raw_val);
        let full_ty = Type::Qualified(
            Box::new(Type::Qualified(Box::new(named), base.clone())),
            OwnerQual::Observed,
        );
        let rust_ty = self.emit_type(&full_ty);
        let init = format!("BoringObserved::new({})", base_wrapped);
        // A `'observed` local's outer Rust binding is `let mut` whenever its `.value`
        // field could ever need a plain, non-lock-mediated field write — `'inline`/
        // strict-mode-`'owned` bases have no lock at all, so replacing `.value`
        // wholesale (`c.value = newVal`) needs the *field holding it* to be `mut` —
        // or the Boring binding itself is `mut`/`var mut` (`Arc<Mutex<T>>`'s own
        // interior mutability doesn't require the field holding the Arc to be `mut`,
        // but a plain `T`/`Box<T>` value replacement does). Matches the same
        // forced-mut reasoning `emit_let`'s `Type::nested_slot_grants_mut` already
        // applies elsewhere. (Whole-`.value`-replacement assignment itself is not
        // implemented in this session's scope — see the report — this only ensures
        // the emitted binding wouldn't block it if it existed.)
        let kw = if s.binding.is_mutable()
            || (matches!(base, OwnerQual::Inline) || (matches!(base, OwnerQual::Owned) && !is_managed_owned))
        {
            "let mut"
        } else {
            "let"
        };
        let name = escape_rust_keyword(&s.name);
        self.line(&format!("{} {}: {} = {};", kw, name, rust_ty, init));
    }

    /// `value` is a bare local already declared with the same lock qualifier
    /// (`'actor`/`'guard`, `task` variant matching): the handle itself is the value, so
    /// share it (`Arc::clone`) instead of wrapping it in a second lock.
    /// The place or value expression of `value` when it is a lock handle of the given flavour
    /// that is not a bare local: a struct field (written or inferred), an element of a
    /// collection of handles, or a call declared to return one. `true` in the second slot when
    /// the expression is a place that must be cloned to be shared (a call already yields an
    /// owned handle).
    pub(crate) fn lock_handle_place(&self, value: &Expr, is_task: bool, guard: bool) -> Option<(String, bool)> {
        match &value.kind {
            ExprKind::Field(..) | ExprKind::Index(..) => {
                let r = self.resolve_lock_field_ref(value)?;
                // A managed-mode `'owned` member is guarded like a lock but is not a shareable handle.
                let registered = self.struct_mutex_fields.contains(&r.key) || self.struct_mutex_task_fields.contains(&r.key)
                    || self.struct_rwlock_fields.contains(&r.key) || self.struct_rwlock_task_fields.contains(&r.key)
                    || matches!(r.field_ty.without_mut(), Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask));
                if !registered { return None; }
                let field_task = self.struct_mutex_task_fields.contains(&r.key) || self.struct_rwlock_task_fields.contains(&r.key)
                    || matches!(r.field_ty.without_mut(), Type::Qualified(_, OwnerQual::ActorTask | OwnerQual::GuardTask));
                (r.rwlock == guard && field_task == is_task).then_some((r.handle, true))
            }
            ExprKind::Call(callee, _) => {
                let ExprKind::Var(f) = &callee.kind else { return None };
                let ok = match self.fn_return_types.get(f.as_str()).map(|t| t.without_mut()) {
                    Some(Type::Qualified(_, OwnerQual::Actor)) => !guard && !is_task,
                    Some(Type::Qualified(_, OwnerQual::ActorTask)) => !guard && is_task,
                    Some(Type::Qualified(_, OwnerQual::Guard)) => guard && !is_task,
                    Some(Type::Qualified(_, OwnerQual::GuardTask)) => guard && is_task,
                    _ => false,
                };
                ok.then(|| (self.emit_expr(value), false))
            }
            _ => None,
        }
    }

    /// `value` as a shared handle (`Arc::clone(&svc.stats)`) when it is a lock-handle field or
    /// element of any flavour: a value position (array/tuple slot) must not move it out.
    pub(crate) fn lock_handle_clone_any(&self, value: &Expr) -> Option<String> {
        if !matches!(&value.kind, ExprKind::Field(..) | ExprKind::Index(..)) { return None; }
        [(false, false), (false, true), (true, false), (true, true)].into_iter()
            .find_map(|(guard, task)| self.existing_lock_handle(value, task, guard))
    }

    pub(crate) fn existing_lock_handle(&self, value: &Expr, is_task: bool, guard: bool) -> Option<String> {
        let clone_fn = if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) { "Rc::clone" } else { "Arc::clone" };
        if let Some((place, needs_clone)) = self.lock_handle_place(value, is_task, guard) {
            return Some(if needs_clone { format!("{}(&{})", clone_fn, place) } else { place });
        }
        let ExprKind::Var(v) = &value.kind else { return None };
        let known = match (guard, is_task) {
            (false, false) => self.is_mutex_local(v.as_str()),
            (false, true) => self.var_mutex_task_types.contains(v.as_str()),
            (true, false) => self.is_rwlock_local(v.as_str()),
            (true, true) => self.var_rwlock_task_types.contains(v.as_str()),
        };
        known.then(|| format!("Arc::clone(&{})", escape_rust_keyword(v)))
    }

    fn try_emit_qualified_let(&mut self, s: &LetStmt, ty: &Type, s_value: &Expr) -> bool {
        // Automatic `'actor`/`'guard` → `'atomic` promotion (Part 2 — see
        // `promote_atomic.rs`): `scan_atomic_promotions` has already proven this exact
        // name safe to promote within this function's local scope, before any of its
        // statements were emitted. Checked first so the mutex/rwlock branches below
        // never see a promoted name.
        if self.promoted_atomic_vars.contains(&s.name) {
            let inner = match ty.without_mut() {
                Type::Qualified(inner, OwnerQual::Actor | OwnerQual::Guard) => Some(inner.as_ref().clone()),
                _ => None,
            };
            if let Some(inner) = inner {
                self.emit_atomic_let(s, &inner, s_value);
                return true;
            }
        }
        // T'actor → Arc<Mutex<T>> (multi) or Rc<RefCell<T>> (single).
        // All field reads/writes and method calls on this variable will go through the lock/borrow.
        // Works with both `let` and `var` — the actor qualifier alone triggers mutex semantics.
        if Self::is_mutex_binding(s.binding.is_mutable(), ty) {
            if let Some(inner) = Self::mutex_inner(ty) {
                let is_task = Self::is_mutex_task_binding(s.binding.is_mutable(), ty);
                let mutex_ty = if is_task { self.emit_actor_task_type(inner) } else { self.emit_actor_type(inner) };
                // `var c2 = c1` where `c1` is itself already this actor: share the handle.
                let init = if let Some(h) = self.existing_lock_handle(s_value, is_task, false) {
                    h
                } else {
                    let raw_val = self.emit_let_value(Some(inner), s_value);
                    if is_task { self.emit_actor_task_new(&raw_val) } else { self.emit_actor_new(&raw_val) }
                };
                if is_task {
                    self.var_mutex_task_types.insert(s.name.clone());
                } else {
                    self.var_mutex_types.insert(s.name.clone());
                }
                self.var_types.entry(s.name.clone()).or_insert_with(|| ty.clone());
                // Scalar `T'actor` (no fields to route a mutation through — see
                // `var_lock_scalar`'s doc comment): mark it so bare reads/writes of
                // the binding itself go through the lock.
                if Self::is_copy_type(inner) {
                    self.var_lock_scalar.insert(s.name.clone());
                    if matches!(inner.without_mut(), Type::Float16)
                        || matches!(inner.without_mut(), Type::Named(name)
                            if name == "float16" || name == "f16")
                    {
                        self.var_types.insert(s.name.clone(), inner.clone());
                    }
                }
                self.arc_vars.insert(s.name.clone());
                if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                    self.rc_vars.insert(s.name.clone());
                }
                if let Some(type_name) = constructor_type_name(s_value) {
                    if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                        && (self.struct_fields.contains_key(type_name)
                            || self.enum_variant_fields.keys().any(|k| k.starts_with(&format!("{}::", type_name))))
                    {
                        self.var_struct_types.insert(s.name.clone(), type_name.to_string());
                    }
                }                // An alias of a lock-handle field/element (`mut m = h.memory`): the held struct type
                // comes from the declared qualified type, so `m.lookUp()` keeps the `def` name.
                if !self.is_struct_local(&s.name) {
                    if let Type::Named(n) = inner.without_mut() {
                        if self.struct_fields.contains_key(n.as_str()) {
                            self.var_struct_types.insert(s.name.clone(), n.clone());
                        }
                    }
                }
                let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
                let name = escape_rust_keyword(&s.name);
                self.line(&format!("{} {}: {} = {};", kw, name, mutex_ty, init));
                return true;
            }
        }
        // T'atomic → Arc<AtomicX> (multi) or Rc<Cell<X>> (single). Scalar-only (the
        // checker's `check_atomic_compatibility` rejects float/struct/enum before this
        // is ever reached) — no lock/guard shadow needed, just a construction call and
        // a name registered in `var_atomic_types` for the load/store/fetch_add op-mapping
        // in `emit_expr.rs`'s bare-`Var` read and `Assign` handling.
        if Self::is_atomic_binding(ty) {
            if let Some(inner) = Self::atomic_inner(ty).cloned() {
                self.emit_atomic_let(s, &inner, s_value);
                return true;
            }
        }
        // T'guard / T'guard'task → Arc<RwLock<T>> (multi) or Rc<RefCell<T>> (single).
        if Self::is_rwlock_binding(s.binding.is_mutable(), ty) {
            if let Some(inner) = Self::rwlock_inner(ty) {
                let is_task = Self::is_rwlock_task_binding(s.binding.is_mutable(), ty);
                let rwlock_ty = if is_task { self.emit_guard_task_type(inner) } else { self.emit_guard_type(inner) };
                let init = if let Some(h) = self.existing_lock_handle(s_value, is_task, true) {
                    h
                } else {
                    let raw_val = self.emit_let_value(Some(inner), s_value);
                    if is_task {
                        self.emit_guard_task_new(&raw_val)
                    } else {
                        self.emit_guard_new(&raw_val)
                    }
                };
                if is_task {
                    self.var_rwlock_task_types.insert(s.name.clone());
                } else {
                    self.var_rwlock_types.insert(s.name.clone());
                }
                self.var_types.entry(s.name.clone()).or_insert_with(|| ty.clone());
                // Scalar `T'guard` — see `var_lock_scalar`'s doc comment.
                if Self::is_copy_type(inner) {
                    self.var_lock_scalar.insert(s.name.clone());
                    if matches!(inner.without_mut(), Type::Float16)
                        || matches!(inner.without_mut(), Type::Named(name)
                            if name == "float16" || name == "f16")
                    {
                        self.var_types.insert(s.name.clone(), inner.clone());
                    }
                }
                self.arc_vars.insert(s.name.clone());
                if let Some(type_name) = constructor_type_name(s_value) {
                    if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                        && (self.struct_fields.contains_key(type_name)
                            || self.enum_variant_fields.keys().any(|k| k.starts_with(&format!("{}::", type_name))))
                    {
                        self.var_struct_types.insert(s.name.clone(), type_name.to_string());
                    }
                }                // An alias of a lock-handle field/element (`mut m = h.memory`): the held struct type
                // comes from the declared qualified type, so `m.lookUp()` keeps the `def` name.
                if !self.is_struct_local(&s.name) {
                    if let Type::Named(n) = inner.without_mut() {
                        if self.struct_fields.contains_key(n.as_str()) {
                            self.var_struct_types.insert(s.name.clone(), n.clone());
                        }
                    }
                }
                let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
                let name = escape_rust_keyword(&s.name);
                self.line(&format!("{} {}: {} = {};", kw, name, rwlock_ty, init));
                return true;
            }
        }
        // Managed mode T' (OwnerQual::Owned) over a user type:
        // multi → Arc<std::sync::Mutex<T>>, single → RefCell<T>.
        // Track the variable so field/method access emits correct locking.
        if self.is_managed_owned_user(ty) {
            if let Type::Qualified(inner, OwnerQual::Owned) = ty.without_mut() {
                let managed_ty = self.emit_managed_actor(inner);
                let raw_val = self.emit_let_value(Some(inner.as_ref()), s_value);
                let init = self.wrap_managed(&raw_val);
                let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
                let name = escape_rust_keyword(&s.name);
                match self.config.threading {
                    crate::transpiler::ThreadingMode::Multi => {
                        self.managed_mutex_vars.insert(s.name.clone());
                        self.arc_vars.insert(s.name.clone());
                    }
                    crate::transpiler::ThreadingMode::Single => {
                        self.managed_refcell_vars.insert(s.name.clone());
                    }
                }
                self.line(&format!("{} {}: {} = {};", kw, name, managed_ty, init));
                // Record the true (qualified) type so a later call site sees an already-wrapped
                // handle (`arg_is_heap_var`/`expr_already_owned_repr`) and doesn't wrap it again.
                self.var_types.entry(s.name.clone()).or_insert_with(|| ty.without_mut().clone());
                // Emit a lock guard so multi-field accesses in a single expression
                // don't deadlock (two separate .lock().unwrap() on the same Mutex).
                // A rebindable (`var`) binding can't hold a live guard across reassignment
                // (E0506); it keeps per-expression `.lock().unwrap()` instead.
                if matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi)
                    && !matches!(s.binding, crate::ast::BindingKind::Var)
                {
                    let shadow = format!("__{}_mg", s.name);
                    self.line(&format!("let mut {} = {}.lock().unwrap();", shadow, name));
                    self.managed_mutex_vars.remove(&s.name);
                    self.managed_param_shadows.insert(s.name.clone(), shadow);
                }
                return true;
            }
        }
        false
    }

    /// Computes the emitted type annotation (e.g. `": Foo"`, possibly empty) and value
    /// expression string for a `let`/`var` binding's RHS, plus whether it's a (mutable or
    /// immutable) `string` binding (literal or `string`-typed) — those need
    /// `Arc<str>`/`Rc<str>`, not `&str`. Read-only: emits nothing, mutates nothing.
    ///
    /// The trailing `Option<Type>` is `Some(qualified_ty)` exactly when a *bare* (no
    /// explicit `s.ty`) local's inferred qualifier (Priority 5 below) required rewriting
    /// both the annotation and the value against a real `Type::Qualified` — the caller
    /// must record this as the binding's true type in `var_types` (it's the actual Rust
    /// representation now, e.g. `Box<Big>`, not the bare `Big` the Boring source wrote),
    /// or later call sites (`arg_is_heap_var`/`expr_already_owned_repr`) still see a bare
    /// `Type::Named` and wrap the already-boxed value a second time (`Box::new(a)` where
    /// `a` is already `Box<Small>`, a real E0308 confirmed via `cargo build`).
    fn compute_let_ty_and_value(&self, s: &LetStmt, s_value: &Expr) -> (String, String, bool, bool, Option<Type>) {
        // A `string`-typed local must always be `Arc<str>`/`Rc<str>` — Boring's one
        // canonical representation for `string`, used everywhere else it appears
        // (function params, struct fields, explicitly-annotated locals). Without this,
        // an untyped `let x = "literal"` let Rust infer `&'static str` from the bare
        // literal (a literal genuinely has `'static` lifetime, so this compiles at the
        // `let` site itself) — the mismatch only surfaces later, at a call site that
        // expects the normal `string` representation (e.g. a `type def`/static-method
        // parameter: `emit_expr_owned`'s `string_vars` arm just does `v.clone()`,
        // assuming — wrongly, for this case — that `v` is already `Arc<str>`/`Rc<str>`).
        // Not gated on `s.binding.is_mutable()`: an immutable `let` needs the same
        // canonical representation, not just a `var`/`mut` that must support reassignment.
        let is_mutable_string_lit = s.ty.is_none()
            && matches!(&s_value.kind, ExprKind::Str(_) | ExprKind::StringInterp(_));
        let is_mutable_string_ty = s.binding.is_mutable()
            && matches!(&s.ty, Some(Type::Named(n)) if n == "string" || n == "str")
            && matches!(&s_value.kind, ExprKind::Str(_) | ExprKind::StringInterp(_));
        if is_mutable_string_lit || is_mutable_string_ty {
            let str_ty_annotation = match self.config.threading {
                crate::transpiler::ThreadingMode::Single => ": Rc<str>",
                crate::transpiler::ThreadingMode::Multi  => ": Arc<str>",
            };
            return (str_ty_annotation.to_string(), self.emit_expr_owned(s_value), is_mutable_string_lit, is_mutable_string_ty, None);
        }
        let val = self.emit_let_value(s.ty.as_ref(), s_value);
        // Auto-clone: field accesses can't be moved out of a struct in Rust.
        // When the RHS of a let is a field access and the type is non-Copy, add .clone()
        // unless emit_let_value already produced a fresh owned value.
        let val = if matches!(&s_value.kind, ExprKind::Field(..))
            && !val.ends_with(".clone()")
            && !val.starts_with('&')
            && !val.starts_with("Arc::")
            && !val.starts_with("Rc::")
            && !val.starts_with("{ let __g")
            // Non-`Clone` std handle (`var TcpStream server = pair.0`): `.clone()` is E0599 on
            // it; the field read is a move, as in hand-written Rust (`EXTERNAL_NON_CLONE_TYPES`). Without a
            // declared type the element type comes from `infer_std_type`'s small std-return table.
            && !self.let_field_read_is_external_non_clone(s.ty.as_ref(), s_value)
            && !matches!(s.ty.as_ref(), Some(Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64 | Type::Bool
                | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128))
        {
            format!("{}.clone()", val)
        } else {
            val
        };
        // Inferred T'weak binding (bare `d'weak`, no compound qualifier): if the value
        // is Arc::downgrade(...), the annotation must be std::sync::Weak (not rc::Weak).
        // Compound forms like `Resource'task'weak` are handled correctly by emit_type.
        // Set below (Priority 5 branch) when a bare local's inferred qualifier requires
        // re-deriving `val` against the resolved qualified type — see that branch's comment.
        let mut val_override: Option<String> = None;
        // Set alongside `val_override`: the resolved `Type::Qualified` the caller must
        // record in `var_types` for this binding — see this function's doc comment.
        let mut resolved_qualified_ty: Option<Type> = None;
        let ty = if let Some(ty) = s.ty.as_ref() {
            let is_bare_weak = matches!(ty,
                Type::Qualified(inner, OwnerQual::Weak)
                if !matches!(inner.as_ref(), Type::Qualified(_, _)));
            if is_bare_weak && val.starts_with("Arc::downgrade(") {
                ": std::sync::Weak<_>".to_string()
            } else if self.resolve_fn_field_type(ty).is_some() {
                // A function-typed local (inline or `use Calc as def int(int)` alias) is a closure:
                // `impl FnMut(..)` is illegal in a `let` annotation (E0562), so leave the type to
                // inference — `emit_let_value` below already typed an untyped closure's parameters.
                String::new()
            } else {
                format!(": {}", self.emit_type(ty))
            }
        } else if matches!(&s_value.kind, ExprKind::Nil) {
            // `let x = nil` — Rust can't infer the type of `None`; add `Option<()>`.
            ": Option<()>".to_string()
        } else if val == "None" {
            // Cast that produces None (e.g. `42 as bool`) — add type annotation.
            ": Option<()>".to_string()
        } else if let Some(inferred_qual) = (!self.rc_identity_vars.contains(&s.name))
            .then(|| self.decided_qual(&s.name))
            .flatten()
        {
            // Priority 5: use-site qualifier inference — apply the inferred qualifier.
            //
            // Skipped entirely for an `rc_identity_vars` binding (used in an `x is y`
            // reference-identity comparison, see the dedicated `rc_identity_vars` branch
            // below): that branch always wraps the initializer in `Rc::new(...)`/`.clone()`
            // regardless of what qualifier this pass infers, so an explicit `: T`
            // annotation computed here (e.g. `: CDog` for a plain `let cda =
            // CDog(name = "Rex")` inferred to the `Stack`/'inline candidate) would fight
            // the `Rc<T>`-shaped value and fail to compile (E0308 "expected `CDog`, found
            // `Rc<CDog>`") — leaving no annotation here lets Rust infer `Rc<CDog>` from
            // the RHS instead, matching what this var actually needs. Only reachable for
            // TOP-LEVEL `let`s in practice: this exact collision surfaced when top-level
            // statements started running through `infer_qualifiers` too (see
            // `Transpiler::emit_program_items`'s own doc comment) — a real function-body
            // rc_identity var was never annotated from this branch either, but for a
            // different reason (its usage signals already resolved to `Shared`/`Actor`
            // there, never landing on `Stack` in the first place).
            // Handles bare T, T', T?, and T'? initialisers.
            // Only a call to a Boring-declared struct (`self.struct_fields` — populated
            // from actual `struct` decls) is a valid target here: `emit_type` on a
            // `Type::Named` for an unregistered *external* Rust type just emits the bare
            // identifier with no generic params, which is wrong for a type like
            // `BufReader<R>` that genuinely needs one (`var reader = BufReader(file)` was
            // emitting the invalid `let mut reader: BufReader = BufReader::new(file);`
            // before this guard — E0107, missing generics — instead of leaving the type
            // to Rust's own inference, which handles it fine with no annotation at all).
            //
            // The same E0107 trap applies to a Boring-declared struct that is itself
            // generic (`struct Container<T>: ...`): `self.struct_fields` knows the field
            // types but not what `T` was instantiated as at this call site, so
            // `crate::ast::Type::Named(type_name)` below would emit a bare `Container`
            // with no `<...>` — missing generics again, just from our own struct instead
            // of an external one. `self.generic_struct_names` (populated from
            // `StructDecl::type_params`) excludes those the same way, falling back to no
            // annotation and letting Rust infer the full `Container<i64>` from the RHS.
            let type_name_opt = match &s_value.kind {
                // some(Counter(0)) — must come before the generic Call arm
                ExprKind::Call(callee, args)
                    if matches!(&callee.kind, ExprKind::Var(n) if n.as_str() == "some") =>
                {
                    if let Some(arg) = args.first() {
                        let ctor_name = if let ExprKind::Call(inner, _) = &arg.value.kind {
                            if let ExprKind::Var(n) = &inner.kind {
                                if n.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                                    && self.struct_fields.contains_key(n.as_str())
                                    && !self.generic_struct_names.contains(n.as_str())
                                {
                                    Some(n.clone())
                                } else { None }
                            } else { None }
                        } else { None };

                        let name = ctor_name.or_else(|| {
                            if !matches!(inferred_qual, OwnerQual::Actor | OwnerQual::Guard | OwnerQual::ActorTask | OwnerQual::GuardTask) {
                                return None;
                            }
                            let is_task = matches!(inferred_qual, OwnerQual::ActorTask | OwnerQual::GuardTask);
                            let is_guard = matches!(inferred_qual, OwnerQual::Guard | OwnerQual::GuardTask);
                            if self.lock_handle_place(&arg.value, is_task, is_guard).is_some() {
                                return None;
                            }
                            let ty = self.resolve_expr_type(&arg.value).or_else(|| {
                                if let ExprKind::Call(c, _) = &arg.value.kind {
                                    if let ExprKind::Var(fname) = &c.kind {
                                        return self.fn_return_types.get(fname.as_str()).cloned();
                                    }
                                }
                                None
                            })?;
                            if matches!(ty.without_mut(), Type::Qualified(..)) {
                                return None;
                            }
                            let mut cur = ty.without_mut();
                            while let Type::Qualified(inner, _) = cur {
                                cur = inner.without_mut();
                            }
                            if let Type::Named(n) = cur {
                                if self.struct_fields.contains_key(n.as_str())
                                    && !self.generic_struct_names.contains(n.as_str())
                                {
                                    return Some(n.clone());
                                }
                            }
                            None
                        });
                        name.map(|n| (n, true))
                    } else { None }
                }
                // Counter(0) or function call returning struct
                ExprKind::Call(callee, _) => {
                    let ctor_name = if let ExprKind::Var(n) = &callee.kind {
                        if n.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                            && self.struct_fields.contains_key(n.as_str())
                            && !self.generic_struct_names.contains(n.as_str())
                        {
                            Some(n.clone())
                        } else { None }
                    } else { None };

                    let name = ctor_name.or_else(|| {
                        if !matches!(inferred_qual, OwnerQual::Actor | OwnerQual::Guard | OwnerQual::ActorTask | OwnerQual::GuardTask) {
                            return None;
                        }
                        let is_task = matches!(inferred_qual, OwnerQual::ActorTask | OwnerQual::GuardTask);
                        let is_guard = matches!(inferred_qual, OwnerQual::Guard | OwnerQual::GuardTask);
                        if self.lock_handle_place(s_value, is_task, is_guard).is_some() {
                            return None;
                        }
                        let ty = self.resolve_expr_type(s_value).or_else(|| {
                            if let ExprKind::Var(fname) = &callee.kind {
                                self.fn_return_types.get(fname.as_str()).cloned()
                            } else { None }
                        })?;
                        if matches!(ty.without_mut(), Type::Qualified(..)) {
                            return None;
                        }
                        let mut cur = ty.without_mut();
                        while let Type::Qualified(inner, _) = cur {
                            cur = inner.without_mut();
                        }
                        if let Type::Named(n) = cur {
                            if self.struct_fields.contains_key(n.as_str())
                                && !self.generic_struct_names.contains(n.as_str())
                            {
                                return Some(n.clone());
                            }
                        }
                        None
                    });
                    name.map(|n| (n, false))
                }
                _ => None,
            };
            if let Some((type_name, is_optional)) = type_name_opt {
                let base_ty = crate::ast::Type::Named(type_name);
                let declared_ty = if is_optional || matches!(&s.ty, Some(crate::ast::Type::Optional(_))) {
                    crate::ast::Type::Optional(Box::new(base_ty))
                } else {
                    base_ty
                };
                let qualified_ty = crate::transpiler::infer_qualifiers::apply_inferred_qual(
                    &declared_ty, inferred_qual,
                );
                let ty_ann = format!(": {}", self.emit_type(&qualified_ty));
                // Re-derive `val` against the just-resolved qualified type instead of
                // keeping the plain, no-type-hint value computed above (`s.ty` is `None`
                // here — this is a bare, unqualified local — so the original
                // `emit_let_value(s.ty.as_ref(), s_value)` call never saw a `Box<T>` (or
                // `Rc<T>`/`Arc<Mutex<T>>`/etc.) target and emitted the raw constructor
                // call unwrapped). Left alone, `ty_ann` here would declare e.g. `Box<Big>`
                // while `val` stayed a bare `Big { ... }` literal — a real, confirmed
                // E0308 (see docs/transpilation-modes.md "Size-based auto-boxing"): this
                // hits for ANY inferred qualifier that needs wrapping, not just size-based
                // `'owned`, since nothing downstream of `s.ty.is_none()` ever revisited
                // `val` against the inference result before this fix. `emit_let_value`
                // already knows how to wrap a constructor call for every qualified shape
                // (Box::new for 'owned/'new, Rc::new/Arc::new for 'shared, the managed-mode
                // Arc<Mutex<_>>/RefCell<_> wrap, etc.) and de-dupes an already-boxed/-wrapped
                // inner value, so re-running it here is safe and cannot double-wrap.
                val_override = Some(self.emit_let_value(Some(&qualified_ty), s_value));
                resolved_qualified_ty = Some(qualified_ty);
                ty_ann
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let val = val_override.unwrap_or(val);
        (ty, val, is_mutable_string_lit, is_mutable_string_ty, resolved_qualified_ty)
    }

    /// Classifies a `let`/`var` binding after its value/type-annotation strings have been
    /// computed: string/collection/tuple/index/task/enum/newtype/Arc/managed-mode tracking
    /// sets that later field access, method dispatch, and cloning decisions all key off of.
    /// Pure bookkeeping — with one exception: a cancellable spawned task fn emits its own
    /// `let` (cancel token + spawn) and returns `true`, telling the caller to return early
    /// instead of falling through to `emit_let`'s normal final-emission code.
    fn track_let_metadata(&mut self, s: &LetStmt, s_value: &Expr, val: &str, is_mutable_string_lit: bool, is_mutable_string_ty: bool) -> bool {
        // Record the raw initializer for every let/var/mut binding, regardless of whether it
        // also gets a `var_types` entry below — an unannotated arithmetic/unary initializer
        // (`let rad = direction * 0.017453292`) never populates `var_types` at all (only the
        // `s.ty.is_some()` and a handful of `s.ty.is_none()` shapes below do), so a later
        // `infer_float_width` lookup on a bare `Var(rad)` would otherwise have nothing to go on
        // and silently default a builtin math call like `sin(rad)` to f64.
        self.var_init_exprs.insert(s.name.clone(), s_value.clone());
        // Inferred std type of an unannotated binding (`let p = try? listener.accept()`), see
        // `infer_std_type`; a declared type is already in `var_types`.
        self.track_std_binding(&s.name, s_value, false);
        // A fresh `let <name> = ...` always starts a brand-new binding — reset any
        // `optional_vars` marking left over from an *unrelated*, identically-named `let`
        // elsewhere in the same top-level fn (optional_vars is a flat per-fn set, not
        // scoped to Rust match-arm/block boundaries like the real variables are). Without
        // this, e.g. one `match` arm's `let result = dict.get(k)` (Option-producing) could
        // leak "result is optional" into a later, unrelated `let result = some_fn(...)`
        // (not Option-producing) in a different arm of the same fn, wrongly Some(...)-wrapping
        // patterns matched against it. The heuristics below re-insert the name if *this*
        // let's own RHS is actually Option-shaped.
        self.optional_vars.remove(s.name.as_str());
        // Same for `string_vars`/`string_arc_vars`: both are flat per-fn, name-keyed sets, so a
        // string `let si = val_to_string(x)` in one branch would otherwise turn a later,
        // unrelated `var si = 1` into a "string" (`si = si + 1` emitted as string concatenation).
        // Every string-shaped initializer below re-inserts the name.
        self.string_vars.remove(s.name.as_str());
        self.string_arc_vars.remove(s.name.as_str());
        // Track mutable Arc<str> vars for read_line / clear() special-casing
        if is_mutable_string_lit || is_mutable_string_ty {
            self.string_arc_vars.insert(s.name.clone());
            self.string_vars.insert(s.name.clone());
            // A redeclaration of a var as string overrides any prior array/collection tracking.
            self.vec_vars.remove(s.name.as_str());
            self.collection_vars.remove(s.name.as_str());
        }
        // Also track immutable string literal vars so string methods (parseInt, indexOf, slice…)
        // can dispatch correctly even without an explicit type annotation. An explicit
        // `as string` cast (e.g. `let msg = "hello" as string`) produces the same Rc<str>/
        // Arc<str> value as a bare literal but wraps it in `ExprKind::Cast`, which the bare
        // `Str`/`StringInterp` match above doesn't see — without this arm the binding is never
        // added to `string_vars`, so a later reuse across 2+ call sites gets no `.clone()`
        // inserted at all (unlike the bare-literal form, which already clones correctly).
        let is_immutable_string_lit = !s.binding.is_mutable() && s.ty.is_none()
            && (matches!(&s_value.kind, ExprKind::Str(_) | ExprKind::StringInterp(_))
                || matches!(&s_value.kind, ExprKind::Cast(_, dst_ty) if Self::is_string_type(dst_ty)));
        if is_immutable_string_lit {
            self.string_vars.insert(s.name.clone());
            self.vec_vars.remove(s.name.as_str());
            self.collection_vars.remove(s.name.as_str());
        }
        // `let path = dir + "/f.tmp"` — an un-annotated binding of a string concatenation is an
        // `Rc<str>`/`Arc<str>` like any other string local (rebindable or not). Left untracked,
        // `File.create(path)` passed it by value (E0277: `Arc<str>: AsRef<Path>`).
        if s.ty.is_none()
            && matches!(&s_value.kind, ExprKind::BinOp(BinOp::Add, ..))
            && self.is_string_expr(s_value)
        {
            self.string_vars.insert(s.name.clone());
            self.vec_vars.remove(s.name.as_str());
            self.collection_vars.remove(s.name.as_str());
        }
        // `let/var x = readLine()` — the builtin returns `Option<Arc<str>>` (or
        // `Option<Rc<str>>` single-threaded), not a bare string, so it must NOT join
        // `string_vars` above: that set drives *unconditional* `.clone()` insertion for
        // a directly-held string, which is wrong for `x` here (it needs unwrapping
        // first — `x.clone()` on an `Option<Rc<str>>` would silently clone the wrong
        // layer wherever a bare-string use site was assumed). Track it as
        // `Optional(string)` in `var_types`/`optional_vars` instead, the same shape a
        // `T?`-returning user function's result gets a few lines below (the
        // `ExprKind::Call` + `fn_return_types` handling) — without this, neither this
        // var itself nor any `if let`/`while let` binding that later unwraps it
        // (`register_optional_binding_type`, emit_match.rs) can resolve its inner
        // type, so a value read out of it never gets `.clone()`-inserted on 2+ reuse
        // (`E0382 use of moved value` at `cargo build`, invisible from the Boring
        // source itself).
        let is_optional_string_builtin = s.ty.is_none()
            && matches!(&s_value.kind, ExprKind::Call(callee, args)
                if matches!(&callee.kind, ExprKind::Var(n)
                    if (n == "readLine" && args.is_empty())
                        || (n == "environment" && args.len() == 1)));
        if is_optional_string_builtin {
            self.var_types.insert(s.name.clone(), Type::Optional(Box::new(Type::Named("string".to_string()))));
            self.optional_vars.insert(s.name.clone());
        }
        // `let x = <optional-expr> else <default>` — e.g. `readLine() else "default"` or
        // `dict[key] else "fallback"`. Unlike the bare `readLine()` case just above, `else`
        // unconditionally unwraps the optional: the whole expression's Rust type is the
        // *default*'s type (Boring requires them to match), never `Option<_>`. When that
        // default is itself string-typed, `x` holds a plain `Rc<str>`/`Arc<str>` — the exact
        // same shape as a bare-literal `let x = "..."` — and must join `string_vars` the same
        // way. Without this, `emit_expr_owned`'s `ExprKind::Var` arm (the thing that actually
        // inserts `.clone()` at every non-last reuse of a `string_vars` member) never fires
        // for it, silently emitting a bare move on the 2nd+ use and producing a
        // use-after-move E0382 that's invisible from the Boring source itself.
        let is_else_default_string = s.ty.is_none()
            && matches!(&s_value.kind, ExprKind::Else(_, default)
                if matches!(&default.kind, ExprKind::Str(_) | ExprKind::StringInterp(_))
                    || matches!(&default.kind, ExprKind::Cast(_, ty) if Self::is_string_type(ty))
                    || self.resolve_expr_declared_type(default).is_some_and(|t| Self::is_string_type(&t)));
        if is_else_default_string {
            self.string_vars.insert(s.name.clone());
            self.vec_vars.remove(s.name.as_str());
            self.collection_vars.remove(s.name.as_str());
        }
        // `var last = lines[i]` / `let t = p.title` — an un-annotated binding of an index or
        // field access whose declared type is `string` is a string local too. Left untracked,
        // string-only builtins on it (`last.graphemeSlice(..)`) fell through to the generic
        // snake_case method emission (`last.grapheme_slice(..)`, E0599 on `Arc<str>`).
        if s.ty.is_none()
            && matches!(&s_value.kind, ExprKind::Index(..) | ExprKind::Field(..))
            && self.resolve_expr_type(s_value).is_some_and(|t| Self::is_string_type(t.without_mut()))
        {
            self.string_vars.insert(s.name.clone());
            self.vec_vars.remove(s.name.as_str());
            self.collection_vars.remove(s.name.as_str());
        }
        // `let g = s.graphemeSlice(..)` / `let t = s.trim()` — a string-returning builtin on a
        // string receiver gives a string local; untracked, `g.displayWidth` fell through to a
        // generic field access (`g.displayWidth.clone()`, E0609 on `Arc<str>`).
        if s.ty.is_none()
            && matches!(&s_value.kind, ExprKind::MethodCall(..))
            && self.expr_is_string_receiver(s_value)
        {
            self.string_vars.insert(s.name.clone());
            self.vec_vars.remove(s.name.as_str());
            self.collection_vars.remove(s.name.as_str());
        }
        // The declared type with a bare-`mut` marker looked through: `mut {K=V} x = other` parses
        // to `Type::Mut(Dict(..))` (`wrap_type_mut`, an owned permission with no Rust type of its
        // own), which none of the `Type::Dict`/`Array`/`Set`/`Tuple` shape checks below would match
        // -- leaving the local out of `dict_vars`/`vec_vars`/`set_vars` and so emitting
        // `x["k"] = v` / `x.add(v)` as array-style code. `var` has no wrapper, hence the divergence.
        let decl_ty: Option<&Type> = s.ty.as_ref().map(Type::without_mut);
        // Track variables that hold collections (for {:?} formatting later)
        // `let q = obj.items` — an unannotated local initialised from an array-typed struct field.
        let from_array_field = s.ty.is_none() && self.expr_field_is_array(s_value);
        if looks_like_collection(val) || is_collection_type(decl_ty) || from_array_field {
            self.collection_vars.insert(s.name.clone());
        }
        // Track variables that unambiguously hold a Vec<T> (not HashMap/HashSet, not scalars from reduce).
        // Only consider expressions that END as a Vec — this excludes reduce/fold chains that
        // contain intermediate .collect::<Vec<_>>() but terminate as a scalar.
        if (expr_ends_as_vec(val) && !looks_like_map_or_set(val))
            || matches!(decl_ty, Some(Type::Array(_)))
            || from_array_field
        {
            self.vec_vars.insert(s.name.clone());
        }
        // Track Vec<Arc<str>> variables: assigned from split/chars or declared as [string].
        let is_str_array_ty = matches!(decl_ty, Some(Type::Array(inner))
            if matches!(inner.as_ref(), Type::Str)
            || matches!(inner.as_ref(), Type::Named(n) if n == "string" || n == "str"));
        let is_split_or_chars = matches!(&s_value.kind,
            ExprKind::MethodCall(_, m, _) if m == "split" || m == "chars" || m == "graphemes");
        // An un-annotated array literal of string literals (`let names = ["x", "y"]`).
        let is_str_literal_array = s.ty.is_none() && matches!(&s_value.kind,
            ExprKind::Array(elems) if matches!(elems.first().map(|e| &e.kind),
                Some(ExprKind::Str(_) | ExprKind::StringInterp(_))));
        if is_str_array_ty || is_split_or_chars || is_str_literal_array {
            self.str_vec_vars.insert(s.name.clone());
        }
        // A bare (un-annotated) `let x = recv.split(...)`/`let x = recv.chars()` needs its
        // `[string]` type recorded in `var_types` too, not just `str_vec_vars`/`vec_vars` —
        // mirrors the identical "Track all Named return types (including enums), plus
        // Array/Dict/Set, in var_types so auto-clone can detect non-Copy variables at call
        // sites" reasoning already applied to `ExprKind::Call`/`MethodCall` returns just
        // above. Without this, `emit_expr_owned`'s `Var` arm (which only consults
        // `var_types`, not `str_vec_vars`) never inserts `.clone()` when such a variable is
        // passed as an argument to a user-struct method call inside a loop — the array
        // param is generated as an owned `Vec<T>` (not a borrow) by `emit_method_call_fallback`,
        // so the second iteration hits `E0382 use of moved value` at `cargo build`, invisible
        // from the Boring source itself.
        if is_split_or_chars && s.ty.is_none() {
            self.var_types.insert(s.name.clone(), Type::Array(Box::new(Type::Named("string".to_string()))));
        }
        // `mut xs = [Decl]{}` (typed-empty idiom, see `emit_expr`'s `ExprKind::Array` arm): the
        // local is a `[Decl]`, so a `for m in xs:` loop variable resolves to `Decl`.
        if s.ty.is_none() {
            if let ExprKind::Array(elems) = &s_value.kind {
                if let [Expr { kind: ExprKind::Var(tn), .. }] = elems.as_slice() {
                    if self.struct_fields.contains_key(tn.as_str()) && !self.has_local_type(&s.name) {
                        self.var_types.insert(s.name.clone(), Type::Array(Box::new(Type::Named(tn.clone()))));
                    }
                }
            }
        }
        // Track HashSet variables for `remove(&v)` and `add`→`insert` dispatch.
        if matches!(decl_ty, Some(Type::Set(_)))
            || val.starts_with("HashSet::")
            || (val.starts_with("HashSet::from(") || val.contains(".collect::<HashSet"))
        {
            self.set_vars.insert(s.name.clone());
        }
        // Track HashMap/dict variables for `.get()`/`.insert()` subscript dispatch.
        // The `ExprKind::Else` arm below covers `let existing = dict[key] else default`
        // with NO explicit type annotation: `emit_expr.rs`'s `Else` handling recognizes
        // this exact shape (via `expr_is_dict`) to emit `.get(..).cloned().unwrap_or_else(..)`,
        // but that generated Rust starts with the dict receiver's own text (e.g. `outer.`),
        // not `HashMap::`/`.collect::<HashMap`, so the string checks above never catch it —
        // leaving `existing` out of `dict_vars` and causing e.g. a later `for k, v in existing:`
        // to wrongly fall back to array-enumerate codegen. Reuse the same AST-shape check
        // `emit_expr.rs` already uses to *emit* the dict-get code, here to also update this
        // bookkeeping, instead of re-deriving dict-ness from the generated Rust string.
        //
        // `self.expr_is_dict(dict_obj)` alone only proves the *container* being indexed
        // (`dict_obj`, e.g. `outer` in `outer[key]`) is a dict — it says nothing about
        // the dict's own VALUE type, which is what `existing`/`dims` actually holds after
        // the index+else. A dict-of-array field (`{string=[T]} table`) is just as
        // `expr_is_dict`-true as a dict-of-dict field, but `table[key] else []` yields a
        // plain `[T]`, not a dict — wrongly adding it to `dict_vars` made every later
        // index into it (`dims[idx]`) emit dict-style `.get(&idx).cloned()...` codegen
        // instead of ordinary Vec/slice indexing, which doesn't even compile (`&idx` is
        // `&isize`, not `usize`). Resolve `dict_obj`'s own declared type and check its
        // *value* type (`index_element_type`) is itself `Dict(..)` — the actual
        // dict-of-dict shape this tracking exists for — before trusting the heuristic.
        // An explicit array/set type annotation on the local always wins regardless: it's
        // unambiguous and must never be second-guessed by this syntactic-shape heuristic.
        let is_dict_index_else = matches!(&s_value.kind, ExprKind::Else(inner, _)
            if matches!(&inner.kind, ExprKind::Index(dict_obj, _)
                if self.expr_is_dict(dict_obj)
                    && self.resolve_expr_declared_type(dict_obj)
                        .and_then(|t| t.without_mut().index_element_type().cloned())
                        .is_some_and(|vt| matches!(vt.without_mut(), Type::Dict(..)))));
        let is_dict_index_else = is_dict_index_else
            && !matches!(decl_ty, Some(Type::Array(_)) | Some(Type::Set(_)));
        // `let x = some_struct.dict_field.clone()` — a plain `.clone()` method call on a
        // dict-typed receiver, with NO explicit type annotation. The string checks above
        // (`HashMap::`/`.collect::<HashMap`) never catch this shape: the emitted Rust for
        // a field-access clone starts with the receiver's own text (e.g.
        // `self.instance_types.clone()`), not one of those literal prefixes. Left
        // untracked, `x` falls out of `dict_vars`, and a later 2-variable-destructuring
        // `for k, v in x:` wrongly takes the array/Vec enumerate codegen path instead of
        // dict iteration — invalid Rust (`.iter().cloned().enumerate()` on a
        // `HashMap` iterator, E0271/E0599). Resolve the *receiver's* (pre-`.clone()`)
        // declared type via `resolve_expr_declared_type` — the same helper the
        // `is_dict_index_else` heuristic above already relies on — rather than
        // re-deriving dict-ness from the generated Rust string.
        let is_clone_of_dict = matches!(&s_value.kind, ExprKind::MethodCall(recv, method, _)
            if method == "clone"
                && self.resolve_expr_declared_type(recv)
                    .is_some_and(|t| matches!(t.without_mut(), Type::Dict(..))));
        if matches!(decl_ty, Some(Type::Dict(..)))
            || val.starts_with("HashMap::")
            || val.contains(".collect::<HashMap")
            || is_dict_index_else
            || is_clone_of_dict
        {
            self.dict_vars.insert(s.name.clone());
        }
        // Managed mode inference: if no explicit type annotation and the expression result
        // is inferred to be a managed-mode wrapped type (Arc<Mutex<T>> or RefCell<T>),
        // track the variable for correct field/method call-site transforms.
        if s.ty.is_none() && self.infers_as_managed(s_value) {
            match self.config.threading {
                crate::transpiler::ThreadingMode::Multi => {
                    self.managed_mutex_vars.insert(s.name.clone());
                    self.arc_vars.insert(s.name.clone());
                }
                crate::transpiler::ThreadingMode::Single => {
                    self.managed_refcell_vars.insert(s.name.clone());
                }
            }
        }
        // Track tuple variables for method dispatch (length, isEmpty, first, last).
        if let ExprKind::Tuple(elems) = &s_value.kind {
            self.tuple_vars.insert(s.name.clone(), elems.len());
        } else if matches!(decl_ty, Some(Type::Tuple(elems)) if !elems.is_empty()) {
            if let Some(Type::Tuple(elems)) = decl_ty {
                self.tuple_vars.insert(s.name.clone(), elems.len());
            }
        }
        // Track variables that hold an opaque collection index (from firstIndex/nextIndex).
        if matches!(&s_value.kind,
            ExprKind::MethodCall(_, m, _) if m == "firstIndex" || m == "nextIndex")
        {
            self.index_vars.insert(s.name.clone());
        }
        // Track variables that hold a std::time::Instant (for sleep_until/timeout_at dispatch).
        if expr_is_instant(s_value, &self.instant_vars.clone()) {
            self.instant_vars.insert(s.name.clone());
        }
        // task(dur): body — always a throws JoinHandle (timeout fires → Elapsed error via ?)
        if let ExprKind::TaskWithTimeout(..) = &s_value.kind {
            self.task_vars.insert(s.name.clone());
            self.join_handle_vars.insert(s.name.clone());
            self.throws_join_handle_vars.insert(s.name.clone());
        }
        // Track variables that hold a spawned future (task expr) — .value → .await.unwrap()
        if let ExprKind::Task(inner) = &s_value.kind {
            self.task_vars.insert(s.name.clone());
            self.join_handle_vars.insert(s.name.clone());
            // If the spawned function is `throws`, the JoinHandle wraps Result<T, BoringError>.
            // Track these separately so `.value` / `.wait` emit the correct double-unwrap.
            let spawned_fn_throws = self.spawned_expr_throws(inner);
            if spawned_fn_throws {
                self.throws_join_handle_vars.insert(s.name.clone());
            }
            // If spawning a cancellable task fn, emit the cancel token before the binding.
            if let ExprKind::Call(callee, call_args) = &inner.kind {
                if let ExprKind::Var(fn_name) = &callee.kind {
                    if self.cancellable_task_fns.contains(fn_name.as_str()) {
                        self.uses_tokio_util.set(true);
                        let cancel_var = format!("__cancel_{}", s.name);
                        self.cancel_token_vars.insert(s.name.clone(), cancel_var.clone());
                        // Emit: let __cancel_NAME = tokio_util::sync::CancellationToken::new();
                        self.line(&format!(
                            "let {} = tokio_util::sync::CancellationToken::new();",
                            cancel_var
                        ));
                        // Emit the Arc captures for any arc vars
                        let captured = collect_var_names(inner);
                        let arc_captures: Vec<String> = captured.iter()
                            .filter(|v| self.arc_vars.contains(*v))
                            .cloned()
                            .collect();
                        // Build call args with cancel token cloned first
                        let args_s: Vec<String> = call_args.iter().map(|a| self.emit_expr(&a.value)).collect();
                        let all_args = if args_s.is_empty() {
                            format!("{}.clone()", cancel_var)
                        } else {
                            format!("{}.clone(), {}", cancel_var, args_s.join(", "))
                        };
                        let call_s = format!("{fn_name}({all_args}).await");
                        let inner_s = format!("{{ {} }}", call_s);
                        let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
                        let spawn_fn = match self.config.threading {
                            crate::transpiler::ThreadingMode::Single => "tokio::task::spawn_local",
                            crate::transpiler::ThreadingMode::Multi  => "tokio::spawn",
                        };
                        let spawn_s = if arc_captures.is_empty() {
                            format!("{}(async move {})", spawn_fn, inner_s)
                        } else {
                            let clones: String = arc_captures.iter()
                                .map(|v| {
                                    let ev = escape_rust_keyword(v);
                                    if self.rc_vars.contains(v.as_str()) {
                                        format!("let {} = Rc::clone(&{});", ev, ev)
                                    } else {
                                        format!("let {} = Arc::clone(&{});", ev, ev)
                                    }
                                })
                                .collect::<Vec<_>>()
                                .join(" ");
                            format!("{}({{ {} async move {} }})", spawn_fn, clones, inner_s)
                        };
                        self.line(&format!("{} {} = {};", kw, escape_rust_keyword(&s.name), spawn_s));
                        return true;
                    }
                }
            }
        }
        // `var_types` is name-keyed and never un-scoped: an `Optional` shape recorded by an
        // earlier same-named un-annotated `let` (`let result = env.get(n)` → `Value?`) must not
        // survive into this fresh binding (`let result = call_method(..)` → `Value`), or
        // `match result:` would be emitted with `Some(..)` arms against a plain value. The
        // `Optional`-return arms below re-record it when this binding really is optional.
        if s.ty.is_none() && matches!(self.local_type(s.name.as_str()), Some(Type::Optional(_))) {
            self.var_types.remove(s.name.as_str());
        }
        // Track variables bound to user struct/enum constructors for getter and method dispatch
        // on non-self receivers. Also handle type method calls: `let c2 = Counter2.zero()` →
        // c2 is Counter2; and enum variant refs: `let ec = EColor.Red` → ec is EColor (parsed
        // identically — a bare unit variant is a zero-arg MethodCall, see `constructor_type_name`'s
        // doc comment above). `is_known_user_type` (not `struct_fields` alone) so an enum-typed
        // var is recognized for method dispatch (`is_user_struct_receiver`) the same as a struct.
        if let ExprKind::MethodCall(callee_obj, _, _) = &s_value.kind {
            if let ExprKind::Var(type_name) = &callee_obj.kind {
                if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                    && self.is_known_user_type(type_name.as_str()) {
                        self.var_struct_types.insert(s.name.clone(), type_name.clone());
                    }
            }
        }
        if let ExprKind::Call(callee, call_args) = &s_value.kind {
            if let ExprKind::Var(type_name) = &callee.kind {
                if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                    if self.is_known_user_type(type_name.as_str()) {
                        self.var_struct_types.insert(s.name.clone(), type_name.clone());
                    }
                    // Track newtype vars: `let id = UserId(42)` → id is a UserId.
                    if self.newtype_types.contains(type_name.as_str()) {
                        self.var_newtype_type.insert(s.name.clone(), type_name.clone());
                    }
                }
                // If the callee is a function with an Optional return type, mark the var as optional.
                if s.ty.is_none() {
                    if let Some(ret_ty) = self.call_return_type(type_name, call_args) {
                        match &ret_ty {
                            Type::Optional(_) => {
                                self.optional_vars.insert(s.name.clone());
                                // Also track the full `Optional(T)` shape in `var_types` (not
                                // just `optional_vars`) so a caller that resolves a variable's
                                // declared type purely from `var_types` — e.g. a `while let
                                // name:` self-referencing shorthand loop unwrapping this same
                                // binding, via `register_optional_binding_type` in
                                // emit_match.rs — can see it too. Previously only
                                // `optional_vars` was set here, so `var x = someOptFn(); while
                                // let x: ...` never propagated `x`'s inner type into the loop
                                // body at all: no `.clone()` was ever inserted for a value
                                // reused there (`E0382` at `cargo build`), even though the
                                // otherwise-identical `readLine()`-sourced shape (a hardcoded
                                // builtin, tracked separately just above in this function)
                                // already worked.
                                self.var_types.insert(s.name.clone(), ret_ty.clone());
                            }
                            // Track function calls returning a named struct/enum type so field
                            // access Optional detection works (prevents double-wrapping in
                            // struct literals) and method dispatch recognizes the enum case too.
                            Type::Named(n) if self.is_known_user_type(n.as_str()) => {
                                self.var_struct_types.insert(s.name.clone(), n.clone());
                            }
                            // A call returning an instance of a generic user struct
                            // (`Response<int, string> make()`): tracked like the plain struct, so
                            // the value reused after being passed by value is auto-cloned.
                            Type::Generic(n, _) if self.is_known_user_type(n.as_str()) => {
                                self.var_struct_types.insert(s.name.clone(), n.clone());
                                self.var_types.insert(s.name.clone(), ret_ty.clone());
                            }
                            // `let path = name_of(1)` where `name_of` returns `string`: the
                            // binding is an `Rc<str>`/`Arc<str>` exactly like a `let string path
                            // = ...` annotation or a string-returning method call (see the
                            // `struct_method_return_types` twin below). Without this it stayed
                            // untracked, so a later `File.create(path)` never got the `&*`
                            // deref `emit_external_fallback_arg` gives every known string
                            // (E0277: `Arc<str>: AsRef<Path>` not satisfied).
                            _ if Self::is_string_type(&ret_ty) => {
                                self.string_vars.insert(s.name.clone());
                                self.var_types.insert(s.name.clone(), ret_ty.clone());
                            }
                            // Track all Named return types (including enums) in var_types so
                            // auto-clone can detect non-Copy variables at call sites.
                            Type::Named(_) | Type::Array(_) | Type::Dict(..) | Type::Set(_) => {
                                self.var_types.insert(s.name.clone(), ret_ty.clone());
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        // Same as the `ExprKind::Call` struct-type tracking just above, for a constructor
        // called with an explicit type argument (`mut q = Queue<string>([])`, parsed as
        // `ExprKind::GenericCall` — see ast/mod.rs's doc on that variant — rather than
        // `ExprKind::Call`). Found wiring `boring.collections`'s `Stack<T>`/`Queue<T>`
        // (docs/cross-project-code-sharing-gap.md's stdlib work): without this, `q`'s
        // struct type never got registered, so a later `q.count()` — despite `Queue`
        // declaring its own `count()` method — fell through to the generic-collection
        // `map_method` heuristic and was rewritten to `q.len()`, which doesn't exist on
        // `Queue<T>` (E0599). Deliberately narrower than the `ExprKind::Call` block above
        // (no newtype/optional-return tracking): those don't apply to a generic-typed-arg
        // constructor call in practice, and this fix is scoped to unblocking method
        // dispatch on an explicitly-instantiated generic struct.
        if let ExprKind::GenericCall(callee, _, _) = &s_value.kind {
            if let ExprKind::Var(type_name) = &callee.kind {
                if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                    && self.is_known_user_type(type_name.as_str()) {
                        self.var_struct_types.insert(s.name.clone(), type_name.clone());
                    }
            }
        }
        // Track the struct/enum type of `let x = recv.method()` when `recv`'s own struct
        // type is known and `method`'s declared return type is itself a known struct/enum
        // (`struct_method_return_types`, keyed "RecvType::method") — mirrors the identical
        // `ExprKind::Call`/`GenericCall` tracking just above (constructor calls), but for an
        // ordinary instance method call. Without this, `let info = p.introspect()` (or any
        // other struct-returning method call) leaves `info` with no inferable type at all,
        // breaking every downstream consumer that needs it: field access (`info.fields`),
        // `for`-loop/array element-type inference over a returned collection field, and
        // `try_emit_introspect_handle_call`'s own receiver-type resolution for
        // `f.get(...)`/`m.request(...)`. Scoped to a bare-`Var` receiver only (the common
        // case, including `p.introspect()`) — a chained/nested receiver isn't resolved here.
        if s.ty.is_none() {
            if let ExprKind::MethodCall(recv, method, _) = &s_value.kind {
                if let Some(recv_ty) = self.resolve_expr_struct_type(recv) {
                    if let Some(ret_ty) = self.struct_method_return_types
                        .get(&format!("{}::{}", recv_ty, method)).cloned()
                    {
                        match &ret_ty {
                            Type::Named(n) if self.is_known_user_type(n.as_str()) => {
                                self.var_struct_types.insert(s.name.clone(), n.clone());
                            }
                            // `string`-returning methods (e.g. `let reply = tok.decode(...)`)
                            // need the same `string_vars` tracking a `let string reply = ...`
                            // annotation or a free-function call's return already gets — without
                            // it, `emit_expr_owned`'s `Var` arm never matches this binding and a
                            // later reuse (`arr.push(reply)` then `print reply`) emits a bare move
                            // with no `.clone()`, moving `reply`'s `Rc<str>`/`Arc<str>` out from
                            // under the later use (E0382 at `cargo build`).
                            _ if Self::is_string_type(&ret_ty) => {
                                self.string_vars.insert(s.name.clone());
                            }
                            // Track all Named return types (including enums), plus Array/Dict/Set,
                            // in var_types so auto-clone can detect non-Copy variables at call
                            // sites — mirrors the identical `ExprKind::Call` (free-function)
                            // fallback just above, which is why a free function's string return
                            // was already clone-safe while a struct method's wasn't.
                            Type::Named(_) | Type::Array(_) | Type::Dict(..) | Type::Set(_) => {
                                self.var_types.insert(s.name.clone(), ret_ty.clone());
                            }
                            // `let opt = recv.find(..)` where `find` returns `T?`: keep the full
                            // `Optional(T)` shape (as the free-function `Call` path above does) so
                            // a later `if let x = opt:` / `guard let` / `while let` can propagate
                            // the unwrapped `T` into `x`'s tracking. Without it `x` was left
                            // untyped, so a by-value read of `x` (`f(x)`) was emitted as a bare
                            // move with no `.clone()` and a later `x.field` failed rustc (E0382).
                            // Deliberately NOT `optional_vars`: it is name-keyed and never
                            // un-scoped, so in a long function a later, differently-typed
                            // `let result = ...` reusing the name would be pattern-matched as an
                            // `Option` (`Some(..)` arms against a plain value, E0308).
                            Type::Optional(_) => {
                                self.var_types.insert(s.name.clone(), ret_ty.clone());
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        // `let x = <T?-returning call>.unwrap_or(d)` (also `unwrap`/`expect`/`unwrap_or_default`):
        // `x` is a plain `T`. Record it so a by-value non-Copy read is cloned at call sites.
        if s.ty.is_none() {
            let unwrapping = match &s_value.kind {
                ExprKind::MethodCall(_, method, _) =>
                    matches!(method.as_str(), "unwrap_or" | "unwrap" | "expect" | "unwrap_or_default"),
                // `let x = opt else (d)` is the same unwrap.
                ExprKind::Else(..) => true,
                _ => false,
            };
            {
                if unwrapping {
                    match self.resolve_expr_type(s_value) {
                        Some(Type::Named(n)) if self.is_known_user_type(n.as_str()) => {
                            self.var_struct_types.insert(s.name.clone(), n.clone());
                            self.var_types.insert(s.name.clone(), Type::Named(n));
                        }
                        Some(t @ (Type::Array(_) | Type::Dict(..) | Type::Set(_))) => {
                            self.var_types.insert(s.name.clone(), t);
                        }
                        // A trait object (`let b = reg.get(0) else (NoBox())`): its static type is
                        // what a later downcast (`b as Counter`) dispatches on.
                        Some(t) if crate::downcast::trait_object_source(
                            &t, &|n| self.trait_method_names.contains_key(n)).is_some() =>
                        {
                            self.var_types.insert(s.name.clone(), t);
                        }
                        _ => {}
                    }
                }
            }
        }
        // Track the collection type for an unannotated expression. Besides
        // constructor arrays, this covers numeric cast literals such as
        // `[1.5 as float32, ...]` and if-expressions selecting between two
        // array-returning calls. Without this, indexing the resulting local
        // loses the element type and a later `xs[i] as float` is mistaken for
        // a string parse by `emit_expr_cast`.
        if s.ty.is_none() {
            if let Some(inferred) = self.resolve_expr_type(s_value) {
                let mut collection_ty = inferred.without_mut();
                while let Type::Qualified(inner, _) = collection_ty {
                    collection_ty = inner.without_mut();
                }
                if matches!(collection_ty, Type::Array(_) | Type::Dict(..) | Type::Set(_))
                    || crate::transpiler::emit_expr::is_known_numeric_scalar_type(inferred.without_mut())
                {
                    self.var_types.insert(s.name.clone(), inferred);
                }
            }
        }
        // Track element type for an un-annotated array-literal `let`, e.g.
        // `let shapes = [Shape.Circle(2.0), Shape.Point]` or `let pts = [Point(1,2)]`,
        // by inspecting the first element's own constructor shape (same
        // `constructor_type_name` used above for `'actor`/`'guard` bindings, covering
        // both a struct call `TypeName(args)` and an enum variant `TypeName.Variant(args)`).
        // With an explicit `[T]` annotation this is handled by the `s.ty` branch below
        // (which always inserts into `var_types`), but a bare `let` never reaches it, so
        // `var_types["shapes"]` stayed empty — `emit_for`'s single-loop-var element-type
        // detection (which reads `var_types` for a `Var` iterable) then couldn't recognize
        // the loop variable as a known user (struct or enum) type, and the loop var's
        // method calls fell through to the generic `map_method` fallback, which
        // `camel_to_snake`s the method name unconditionally — wrongly rewriting a
        // user-defined camelCase method (e.g. `s.describeMe()` → `s.describe_me()`, E0599
        // at cargo build) even though the exact same call through a `let`/param binding of
        // that type was correctly preserved.
        if s.ty.is_none() {
            if let ExprKind::Array(elems) = &s_value.kind {
                if let Some(type_name) = elems.first().and_then(constructor_type_name) {
                    if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                        && self.is_known_user_type(type_name) {
                            self.var_types.insert(s.name.clone(), Type::Array(Box::new(Type::Named(type_name.to_string()))));
                        }
                }
            }
        }
        // Track element type for `let x = collection[i]`. Use the general declared-type
        // walk so this also covers `let layer = m.layers[i]`, nested field chains,
        // qualified arrays and dict values rather than only a bare `arr[i]`.
        if s.ty.is_none()
            && matches!(&s_value.kind, ExprKind::Index(..) | ExprKind::LabeledIndex(..))
        {
            if let Some(elem_ty) = self.resolve_expr_type(s_value) {
                self.var_types.insert(s.name.clone(), elem_ty);
            }
        }
        // When value is nil (None), the var is always optional.
        if matches!(&s_value.kind, ExprKind::Nil) {
            self.optional_vars.insert(s.name.clone());
        }
        // `let q = try? f(x)` (`try e else nil`) is an `Option<T>` too.
        if s.ty.is_none() && matches!(&s_value.kind,
            ExprKind::TryElse(_, d) if matches!(d.kind, ExprKind::Nil))
        {
            self.optional_vars.insert(s.name.clone());
        }
        // Propagate optional through `.clone()` — `let x = opt_var.clone()` keeps x optional.
        if s.ty.is_none() {
            if let ExprKind::MethodCall(recv, method, _) = &s_value.kind {
                if method == "clone" {
                    if let ExprKind::Var(src) = &recv.kind {
                        if self.optional_vars.contains(src.as_str()) {
                            self.optional_vars.insert(s.name.clone());
                        }
                    }
                }
            }
        }
        // `let a = opt` / `var here = inherited` (a plain read of an optional local, param or
        // field) is itself optional: without this a later `a` tail-return was wrapped in `Some`
        // again and an assignment of a plain value to `here` was not wrapped at all.
        if s.ty.is_none() && matches!(&s_value.kind, ExprKind::Var(_) | ExprKind::Field(..)) {
            let src_optional = match &s_value.kind {
                ExprKind::Var(v) => self.optional_vars.contains(v.as_str()),
                _ => false,
            } || matches!(self.resolve_expr_type(s_value).as_ref().map(Type::without_mut), Some(Type::Optional(_)));
            if src_optional {
                self.optional_vars.insert(s.name.clone());
            }
        }
        // Any method-call/pipe RHS that is_option_expr recognizes as Option-shaped
        // (first()/last()/find(), a 1-arg dict get(k), and_then/or_else/flatten/
        // as_ref/as_deref, or a map/filter/cloned/... chain rooted in one of those)
        // marks the var optional too — otherwise a later bare-var tail-return or
        // match on this var gets wrapped in Some(...) a second time (e.g.
        // `let front = items.first()` then returning `front` from a `T?` method).
        // Excludes a bare `pop()` call specifically: is_option_expr's ALWAYS_OPTION
        // list treats `pop` as unconditionally Option-shaped for a different
        // consumer (avoiding a double Some(...) wrap when a `T?`-returning
        // fn/let's tail *is* the bare pop call — see emit_flow.rs/emit_stmt.rs's
        // `is_bare_pop_call` checks and map_method's `want_raw_option` doc), but an
        // untyped `let v = arr.pop()` never actually reaches that raw-passthrough
        // path — map_method's default `.unwrap_or_default()` applies here, so `v`
        // is a bare T, not Option<T>, and must not be marked optional.
        if s.ty.is_none() && matches!(&s_value.kind, ExprKind::MethodCall(..) | ExprKind::Pipe(..))
            && !is_bare_pop_call(s_value)
            && self.is_option_expr(s_value)
        {
            self.optional_vars.insert(s.name.clone());
        }
        // If-expression or match-expression with nil/some branches already produces Option<T>.
        if s.ty.is_none() {
            if let ExprKind::If(if_stmt) = &s_value.kind {
                let is_opt = if_stmt.branches.iter().any(|(_, b)| self.body_produces_optional(b))
                    || if_stmt.else_body.as_ref().map(|b| self.body_produces_optional(b)).unwrap_or(false);
                if is_opt { self.optional_vars.insert(s.name.clone()); }
            }
            // Match-expression with a nil or optional arm also produces Option<T>.
            if let ExprKind::Match(match_stmt) = &s_value.kind {
                let is_opt = match_stmt.arms.iter().any(|arm| {
                    match &arm.body {
                        crate::ast::MatchBody::Block(stmts) => self.body_produces_optional(stmts),
                        crate::ast::MatchBody::Expr(e) => self.expr_produces_optional(e),
                    }
                });
                if is_opt { self.optional_vars.insert(s.name.clone()); }
            }
        }
        // Optional chaining produces Option<T> — mark the variable as optional.
        if s.ty.is_none() && matches!(&s_value.kind,
            ExprKind::OptionalField(..) | ExprKind::OptionalMethodCall(..))
        {
            self.optional_vars.insert(s.name.clone());
        }
        // When value is a string-to-numeric cast (returns Option<T> with .ok()), mark as optional.
        // Also mark int/float-to-bool as optional (always returns None in Boring).
        if s.ty.is_none() {
            if let ExprKind::Cast(src_expr, dst_ty) = &s_value.kind {
                let src_is_str = matches!(&src_expr.kind, ExprKind::Str(_) | ExprKind::StringInterp(_))
                    || matches!(&src_expr.kind, ExprKind::Var(v) if self.string_vars.contains(v.as_str()));
                let dst_is_numeric = matches!(dst_ty, Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64
                        | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                        | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128)
                    || matches!(dst_ty, Type::Named(n) if matches!(n.as_str(),
                        "int" | "uint" | "uint8" | "float" | "float16" | "float32" | "float64"
                        | "int8" | "int16" | "int32" | "int64" | "int128"
                        | "uint16" | "uint32" | "uint64" | "uint128"
                        | "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
                        | "u8" | "u16" | "u32" | "u64" | "u128" | "usize"));
                let src_is_numeric = matches!(&src_expr.kind, ExprKind::Int(_) | ExprKind::Float(_));
                let dst_is_bool = matches!(dst_ty, Type::Bool)
                    || matches!(dst_ty, Type::Named(n) if n == "bool");
                if (src_is_str && dst_is_numeric) || (src_is_numeric && dst_is_bool) {
                    self.optional_vars.insert(s.name.clone());
                }
                // Track as numeric optional so `else "string"` coalescing uses map_or_else.
                // Only for string→numeric casts (which produce Option<i64/f64>), not numeric→bool (None).
                if src_is_str && dst_is_numeric {
                    self.optional_numeric_vars.insert(s.name.clone());
                }
                // numeric→bool casts always produce None — mark for direct-default coalescing.
                if src_is_numeric && dst_is_bool {
                    self.always_none_vars.insert(s.name.clone());
                }
            }
        }
        // Track enum type for variables initialized from enum constructors.
        // `let c = Color.Green` or `let c = Color::Green(...)` → var_types["c"] = Named("Color")
        // This is used for match subject enum inference.
        if s.ty.is_none() {
            let inferred_enum = match &s_value.kind {
                ExprKind::Field(obj, variant) => {
                    if let ExprKind::Var(type_name) = &obj.kind {
                        let key = format!("{}::{}", type_name, variant);
                        if self.enum_variant_fields.contains_key(&key) {
                            Some(type_name.clone())
                        } else { None }
                    } else { None }
                }
                ExprKind::Call(callee, _) => {
                    // `Color.Green(x, y)` → `ExprKind::MethodCall(Color, "Green", [x,y])`
                    // handled separately below
                    if let ExprKind::Field(obj, variant) = &callee.kind {
                        if let ExprKind::Var(type_name) = &obj.kind {
                            let key = format!("{}::{}", type_name, variant);
                            if self.enum_variant_fields.contains_key(&key) {
                                Some(type_name.clone())
                            } else { None }
                        } else { None }
                    } else { None }
                }
                ExprKind::MethodCall(obj, variant, _) => {
                    if let ExprKind::Var(type_name) = &obj.kind {
                        let key = format!("{}::{}", type_name, variant);
                        if self.enum_variant_fields.contains_key(&key) {
                            Some(type_name.clone())
                        } else { None }
                    } else { None }
                }
                _ => None,
            };
            if let Some(enum_name) = inferred_enum {
                // A bare unit variant (`let u = Shape.Unit`, a `Field` node) also records the
                // receiver's struct/enum name, like a payload variant constructor does, so
                // `u.introspect()` and other method dispatch on `u` resolve.
                if matches!(&s_value.kind, ExprKind::Field(..)) && self.is_known_user_type(enum_name.as_str()) {
                    self.var_struct_types.insert(s.name.clone(), enum_name.clone());
                }
                self.var_types.insert(s.name.clone(), Type::Named(enum_name));
            }
        }
        // Track newtype vars from explicit type annotation: `let id: UserId = ...`
        if let Some(Type::Named(ty_name)) = decl_ty {
            if self.newtype_types.contains(ty_name.as_str()) {
                self.var_newtype_type.insert(s.name.clone(), ty_name.clone());
            }
        }
        // Track Arc<T> variables (string, T'shared, T'actor, T'guard) — must be cloned before
        // being moved into an `async move {}` block so the outer binding stays valid.
        if let Some(ty) = &s.ty {
            // Resolve named type aliases (e.g. `use ONode as OTree'shared`) before classifying.
            let resolved_ty: Option<&Type> = if let Type::Named(n) = ty {
                self.non_fn_type_aliases.get(n.as_str()).map(|t| t as &Type)
            } else {
                None
            };
            let effective_ty = resolved_ty.unwrap_or(ty);
            if Self::is_string_type(effective_ty) || Self::is_arc_qualified(effective_ty) || Self::is_rc_qualified(effective_ty) {
                self.arc_vars.insert(s.name.clone());
                // In single-thread mode, T'shared → Rc<T>; mark for Rc::clone (not Arc::clone).
                if Self::is_rc_qualified(effective_ty) && matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                    self.rc_vars.insert(s.name.clone());
                }
            }
            // Track T'weak variables — already Weak<T>, must not be downgraded again.
            if Self::is_weak_qualified(ty) {
                self.weak_vars.insert(s.name.clone());
            }
            // Track Optional-typed variables so they are never double-wrapped in Some().
            if matches!(ty, Type::Optional(_)) {
                self.optional_vars.insert(s.name.clone());
            }
            // Track managed-mode T' (non-optional) variables — field/method access needs locking.
            if self.is_managed_owned_user(ty) {
                match self.config.threading {
                    crate::transpiler::ThreadingMode::Multi  => { self.managed_mutex_vars.insert(s.name.clone()); }
                    crate::transpiler::ThreadingMode::Single => { self.managed_refcell_vars.insert(s.name.clone()); }
                }
            }
            // Track managed-mode T'? (optional) variables — optional-chain access needs locking.
            if let Type::Optional(inner) = ty {
                if self.is_managed_owned_user(inner.as_ref()) {
                    match self.config.threading {
                        crate::transpiler::ThreadingMode::Multi  => { self.managed_mutex_vars.insert(s.name.clone()); }
                        crate::transpiler::ThreadingMode::Single => { self.managed_refcell_vars.insert(s.name.clone()); }
                    }
                }
            }
            // Track var type for match subject enum inference.
            self.var_types.insert(s.name.clone(), ty.clone());
            // Track string vars for string concatenation detection.
            if Self::is_string_type(ty) {
                self.string_vars.insert(s.name.clone());
            }
        }
        // Infer type of unannotated vars from field access on actor variables.
        // e.g. `let env = interp.global_env` where interp: Interpreter'actor and global_env: Env'actor
        // Without this, overload resolution can't distinguish `env_define(env,…)` overloads.
        if s.ty.is_none() {
            // `let sub = make_parser(...)` where make_parser returns Parser'actor — infer actor type.
            if matches!(&s_value.kind, ExprKind::Call(_, _) | ExprKind::MethodCall(_, _, _)) {
                let fn_name = match &s_value.kind {
                    ExprKind::Call(callee, _) => {
                        if let ExprKind::Var(n) = &callee.kind { Some(n.clone()) } else { None }
                    }
                    _ => None,
                };
                if let Some(fname) = fn_name {
                    if let Some(ret_ty) = self.fn_return_types.get(fname.as_str()).cloned() {
                        let is_actor = Self::is_mutex_binding(false, &ret_ty) || Self::is_rwlock_binding(false, &ret_ty);
                        if is_actor {
                            if Self::is_mutex_task_binding(false, &ret_ty) {
                                self.var_mutex_task_types.insert(s.name.clone());
                            } else if Self::is_rwlock_task_binding(false, &ret_ty) {
                                self.var_rwlock_task_types.insert(s.name.clone());
                            } else if Self::is_mutex_binding(false, &ret_ty) {
                                self.var_mutex_types.insert(s.name.clone());
                            } else {
                                self.var_rwlock_types.insert(s.name.clone());
                            }
                            self.arc_vars.insert(s.name.clone());
                            // Record the inferred qualified type so the `def`-call mut gate
                            // (`try_emit_mutex_method`/`try_emit_rwlock_method`) can resolve
                            // the receiver's struct — same rule as an explicit `let T'actor x`.
                            self.var_types.entry(s.name.clone()).or_insert_with(|| ret_ty.clone());
                            if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                                self.rc_vars.insert(s.name.clone());
                            }
                            // See `var_lock_scalar`'s doc comment.
                            let inner = Self::mutex_inner(&ret_ty).or_else(|| Self::rwlock_inner(&ret_ty));
                            if inner.map(Self::is_copy_type).unwrap_or(false) {
                                self.var_lock_scalar.insert(s.name.clone());
                            }
                        }
                    }
                }
            }
            // `var f = Foo(...) as Foo'actor` — register f as actor/rc var (no explicit ty annotation).
            if let ExprKind::Cast(_, dst_ty) = &s_value.kind {
                let is_actor = Self::is_mutex_binding(false, dst_ty) || Self::is_rwlock_binding(false, dst_ty);
                let is_rc_like = Self::is_rc_qualified(dst_ty);
                if is_actor {
                    if Self::is_mutex_task_binding(false, dst_ty) {
                        self.var_mutex_task_types.insert(s.name.clone());
                    } else if Self::is_rwlock_task_binding(false, dst_ty) {
                        self.var_rwlock_task_types.insert(s.name.clone());
                    } else if Self::is_mutex_binding(false, dst_ty) {
                        self.var_mutex_types.insert(s.name.clone());
                    } else {
                        self.var_rwlock_types.insert(s.name.clone());
                    }
                    self.arc_vars.insert(s.name.clone());
                    if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                        self.rc_vars.insert(s.name.clone());
                    }
                    // See `var_lock_scalar`'s doc comment.
                    let inner = Self::mutex_inner(dst_ty).or_else(|| Self::rwlock_inner(dst_ty));
                    if inner.map(Self::is_copy_type).unwrap_or(false) {
                        self.var_lock_scalar.insert(s.name.clone());
                    }
                } else if is_rc_like {
                    self.arc_vars.insert(s.name.clone());
                    if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                        self.rc_vars.insert(s.name.clone());
                    }
                }
            }
            // Propagate string_vars when `let x = str_var.trim()` / similar string methods.
            if let ExprKind::MethodCall(recv_expr, method_name, _) = &s_value.kind {
                // String-only methods: always return a string regardless of receiver tracking.
                const STRING_ONLY_METHODS: &[&str] = &[
                    "trim", "trimStart", "trimEnd",
                    "upper", "toUpper", "toUpperCase", "uppercased", "to_upper",
                    "lower", "toLower", "toLowerCase", "lowercased", "to_lower",
                    "replace", "replaceAll",
                ];
                // Mixed methods: only return string when receiver is tracked as string.
                const STRING_CONDITIONAL_METHODS: &[&str] = &["slice"];
                let recv_is_str = match &recv_expr.kind {
                    ExprKind::Var(v) => self.string_vars.contains(v.as_str()) || self.string_arc_vars.contains(v.as_str()),
                    ExprKind::Str(_) | ExprKind::StringInterp(_) => true,
                    _ => false,
                };
                if STRING_ONLY_METHODS.contains(&method_name.as_str()) || (STRING_CONDITIONAL_METHODS.contains(&method_name.as_str()) && recv_is_str) {
                    self.string_vars.insert(s.name.clone());
                } else if method_name == "clone" {
                    // clone() on a string var or a string field access → result is also a string
                    let is_str_field = if let ExprKind::Field(obj, field_name) = &recv_expr.kind {
                        if let ExprKind::Var(v) = &obj.kind {
                            let tracked_struct = self.local_struct(v);
                            let struct_name = self.local_type(v.as_str())
                                .and_then(|t| match t {
                                    Type::Named(n) => Some(n.as_str()),
                                    Type::Qualified(inner, _) => if let Type::Named(n) = inner.as_ref() { Some(n.as_str()) } else { None },
                                    _ => None,
                                })
                                .or(tracked_struct.as_deref());
                            struct_name.and_then(|sn| self.struct_fields.get(sn))
                                .and_then(|fields| fields.iter().find(|(fname, _)| fname == field_name))
                                .map(|(_, fty)| Self::is_string_type(fty))
                                .unwrap_or(false)
                        } else { false }
                    } else { false };
                    if recv_is_str || is_str_field {
                        self.string_vars.insert(s.name.clone());
                    }
                }
            }
            // Propagate actor/rc type when `let g = f` where f is already an actor var.
            if let ExprKind::Var(src) = &s_value.kind {
                if self.is_mutex_local(src.as_str()) {
                    self.var_mutex_types.insert(s.name.clone());
                    self.arc_vars.insert(s.name.clone());
                    if self.rc_vars.contains(src.as_str()) {
                        self.rc_vars.insert(s.name.clone());
                    }
                } else if self.var_mutex_task_types.contains(src.as_str()) {
                    self.var_mutex_task_types.insert(s.name.clone());
                    self.arc_vars.insert(s.name.clone());
                    if self.rc_vars.contains(src.as_str()) {
                        self.rc_vars.insert(s.name.clone());
                    }
                } else if self.is_rwlock_local(src.as_str()) {
                    self.var_rwlock_types.insert(s.name.clone());
                    self.arc_vars.insert(s.name.clone());
                    if self.rc_vars.contains(src.as_str()) {
                        self.rc_vars.insert(s.name.clone());
                    }
                } else if self.var_rwlock_task_types.contains(src.as_str()) {
                    self.var_rwlock_task_types.insert(s.name.clone());
                    self.arc_vars.insert(s.name.clone());
                    if self.rc_vars.contains(src.as_str()) {
                        self.rc_vars.insert(s.name.clone());
                    }
                } else if self.rc_vars.contains(src.as_str()) {
                    self.rc_vars.insert(s.name.clone());
                    self.arc_vars.insert(s.name.clone());
                }
                // Propagate the scalar marker alongside the lock-kind sets above —
                // see `var_lock_scalar`'s doc comment.
                if self.var_lock_scalar.contains(src.as_str()) {
                    self.var_lock_scalar.insert(s.name.clone());
                }
                if self.string_vars.contains(src.as_str()) {
                    self.string_vars.insert(s.name.clone());
                }
                if let Some(ty) = self.local_type(src.as_str()).cloned() {
                    self.var_types.insert(s.name.clone(), ty);
                }
            }
            // `let q = coll[i]` over a collection of `'actor`/`'guard` elements: `q` is a handle to
            // the element (the clone the index read yields is an `Arc`/`Rc` clone), used like any
            // other actor local.
            if matches!(&s_value.kind, ExprKind::Index(..) | ExprKind::LabeledIndex(..)) {
                if let Some(elem_ty) = self.resolve_expr_type(s_value) {
                    if Self::is_mutex_binding(false, &elem_ty) || Self::is_rwlock_binding(false, &elem_ty) {
                        if Self::is_mutex_task_binding(false, &elem_ty) {
                            self.var_mutex_task_types.insert(s.name.clone());
                        } else if Self::is_rwlock_task_binding(false, &elem_ty) {
                            self.var_rwlock_task_types.insert(s.name.clone());
                        } else if Self::is_mutex_binding(false, &elem_ty) {
                            self.var_mutex_types.insert(s.name.clone());
                        } else {
                            self.var_rwlock_types.insert(s.name.clone());
                        }
                        self.arc_vars.insert(s.name.clone());
                        if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                            self.rc_vars.insert(s.name.clone());
                        }
                        let inner = Self::mutex_inner(&elem_ty).or_else(|| Self::rwlock_inner(&elem_ty));
                        if inner.map(Self::is_copy_type).unwrap_or(false) {
                            self.var_lock_scalar.insert(s.name.clone());
                        }
                        self.var_types.insert(s.name.clone(), elem_ty);
                    }
                }
            }
            if let ExprKind::Field(obj_expr, field_name) = &s_value.kind {
                if let ExprKind::Var(v) = &obj_expr.kind {
                    if self.is_mutex_local(v.as_str()) {
                        let struct_ty_name = self.local_struct(v).as_ref()
                            .cloned()
                            .or_else(|| self.local_type(v.as_str()).and_then(|t| match t {
                                Type::Named(n) => Some(n.clone()),
                                Type::Qualified(inner, _) => if let Type::Named(n) = inner.as_ref() { Some(n.clone()) } else { None },
                                _ => None,
                            }));
                        if let Some(ty_name) = struct_ty_name {
                            if let Some(fields) = self.struct_fields.get(ty_name.as_str()).cloned() {
                                if let Some((_, field_ty)) = fields.iter().find(|(fname, _)| fname == field_name) {
                                    let field_ty = field_ty.clone();
                                    if Self::is_mutex_binding(false, &field_ty) || Self::is_rwlock_binding(false, &field_ty) {
                                        if Self::is_mutex_task_binding(false, &field_ty) {
                                            self.var_mutex_task_types.insert(s.name.clone());
                                        } else if Self::is_rwlock_task_binding(false, &field_ty) {
                                            self.var_rwlock_task_types.insert(s.name.clone());
                                        } else if Self::is_mutex_binding(false, &field_ty) {
                                            self.var_mutex_types.insert(s.name.clone());
                                        } else {
                                            self.var_rwlock_types.insert(s.name.clone());
                                        }
                                        self.arc_vars.insert(s.name.clone());
                                        if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                                            self.rc_vars.insert(s.name.clone());
                                        }
                                        // See `var_lock_scalar`'s doc comment.
                                        let inner = Self::mutex_inner(&field_ty).or_else(|| Self::rwlock_inner(&field_ty));
                                        if inner.map(Self::is_copy_type).unwrap_or(false) {
                                            self.var_lock_scalar.insert(s.name.clone());
                                        }
                                    }
                                    self.var_types.insert(s.name.clone(), field_ty);
                                }
                            }
                        }
                    }
                    // Track string vars when initialized from a string field of any struct.
                    let struct_ty_name = self.local_struct(v).as_ref()
                        .cloned()
                        .or_else(|| self.var_struct_type.get(v.as_str()).cloned())
                        .or_else(|| self.local_type(v.as_str()).and_then(|t| match t {
                            Type::Named(n) => Some(n.clone()),
                            Type::Qualified(inner, _) => if let Type::Named(n) = inner.as_ref() { Some(n.clone()) } else { None },
                            _ => None,
                        }));
                    if let Some(ty_name) = struct_ty_name {
                        let field_ty_opt = self.struct_fields.get(ty_name.as_str())
                            .and_then(|fields| fields.iter().find(|(fname, _)| fname == field_name))
                            .map(|(_, fty)| fty.clone());
                        if let Some(field_ty) = field_ty_opt {
                            if Self::is_string_type(&field_ty) {
                                self.string_vars.insert(s.name.clone());
                            }
                            // Propagate actor/guard qualifier from a plain struct's field to the local binding.
                            if Self::is_mutex_binding(false, &field_ty) || Self::is_rwlock_binding(false, &field_ty) {
                                if Self::is_mutex_task_binding(false, &field_ty) {
                                    self.var_mutex_task_types.insert(s.name.clone());
                                } else if Self::is_rwlock_task_binding(false, &field_ty) {
                                    self.var_rwlock_task_types.insert(s.name.clone());
                                } else if Self::is_mutex_binding(false, &field_ty) {
                                    self.var_mutex_types.insert(s.name.clone());
                                } else {
                                    self.var_rwlock_types.insert(s.name.clone());
                                }
                                self.arc_vars.insert(s.name.clone());
                                if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                                    self.rc_vars.insert(s.name.clone());
                                }
                                // See `var_lock_scalar`'s doc comment.
                                let inner = Self::mutex_inner(&field_ty).or_else(|| Self::rwlock_inner(&field_ty));
                                if inner.map(Self::is_copy_type).unwrap_or(false) {
                                    self.var_lock_scalar.insert(s.name.clone());
                                }
                            }
                            self.var_types.insert(s.name.clone(), field_ty);
                        }
                    }
                }
            }
        }
        // `let m = a.b.measurer` where the field is a `'shared` trait object: record the local's
        // type so a later `f(m)` to a `Trait&` parameter reborrows through the `Arc` (`&*m`)
        // instead of unsizing the `Arc` itself. (The one-level `v.field` case is handled above.)
        if let ExprKind::Field(obj_expr, field_name) = &s_value.kind {
            if !matches!(obj_expr.kind, ExprKind::Var(_)) && !self.has_local_type(s.name.as_str()) {
                let field_ty = self.resolve_expr_struct_type(obj_expr)
                    .and_then(|sn| self.struct_fields.get(sn.as_str()))
                    .and_then(|fs| fs.iter().find(|(f, _)| f == field_name))
                    .map(|(_, t)| t.clone());
                if let Some(ty @ Type::Qualified(_, OwnerQual::Shared)) = field_ty {
                    if matches!(&ty, Type::Qualified(i, _) if matches!(i.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str()))) {
                        self.var_types.insert(s.name.clone(), ty);
                    }
                }
            }
        }
        // `looks_like_collection(val)` is intentionally a generated-Rust heuristic, but a
        // scalar-returning call can contain a collection expression in one of its arguments:
        //
        //     let after = join_from(text.split("<"), 1, "<")
        //
        // The split argument contains `.collect::<Vec<_>>()`, so the heuristic above marks
        // `after` as a collection even though `join_from` returns `string`. String method
        // dispatch deliberately rejects variables that are also in `collection_vars`, which
        // made a later `after.split(...)` miss `try_emit_string_method` and fall back to Rust's
        // borrowed `str::split` (`Vec<&str>`). Once the declared/inferred type is known to be
        // scalar string, it is authoritative: clear the contradictory collection metadata.
        let is_typed_string = s.ty.as_ref().is_some_and(Self::is_string_type)
            || self.local_type(s.name.as_str()).is_some_and(Self::is_string_type);
        if is_typed_string {
            self.vec_vars.remove(s.name.as_str());
            self.collection_vars.remove(s.name.as_str());
        }
        false
    }

    pub(crate) fn emit_let(&mut self, s: &LetStmt, is_last: bool) {
        // A `let` initializer is never the optional tail of an enclosing match/if
        // (`expected_optional`): `let v = match k: A: 1 ...` inside an arm of a `T?` function
        // is a plain `T` unless the binding itself is declared optional (handled below).
        let prev_expected_optional = std::mem::replace(&mut self.expected_optional, false);
        self.emit_let_stmt(s, is_last);
        self.expected_optional = prev_expected_optional;
    }

    fn emit_let_stmt(&mut self, s: &LetStmt, is_last: bool) {
        if let Some(v) = &s.value { self.check_copied_field_literal(v); }
        // A local declared with a qualifier group (`Counter'many a`) whose call sites resolved it to
        // a shared handle: emit it exactly as if written with that qualifier (`Counter'actor a`).
        if let Some(ty) = s.ty.as_ref() {
            if let Type::Qualified(inner, OwnerQual::Union(members)) = ty.without_mut() {
                let is_group = !OwnerQual::Union(members.clone()).is_new();
                if let (true, Type::Named(_), Some(q)) = (is_group, inner.as_ref(), self.decided_qual(&s.name)) {
                    if matches!(q, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask | OwnerQual::Shared) {
                        let resolved = crate::transpiler::infer_qualifiers::apply_inferred_qual(inner, q);
                        let mut typed = s.clone();
                        typed.ty = Some(if matches!(ty, Type::Mut(_)) { Type::Mut(Box::new(resolved)) } else { resolved });
                        return self.emit_let(&typed, is_last);
                    }
                }
            }
        }
        // `let {string=float16|32|64} d = {"k" = 2.5}` / `let [float16] a = [1.5, 2]`: Rust literals can't infer `half::f16`,
        // so materialize each untyped numeric value literal as an explicit f16 cast.
        if let (Some(ty), Some(v)) = (&s.ty, &s.value) {
            let mut dty = ty.without_mut();
            while let Type::Qualified(inner, _) = dty { dty = inner.without_mut(); }
            let elem_ty = match (dty, &v.kind) {
                (Type::Dict(_, vt), ExprKind::Dict(_)) => Some(&**vt),
                (Type::Array(et), ExprKind::Array(_)) => Some(&**et),
                _ => None,
            };
            if let Some(vt) = elem_ty {
                let mut vt_ty = vt.without_mut();
                while let Type::Qualified(inner, _) = vt_ty { vt_ty = inner.without_mut(); }
                let float_ty = match vt_ty {
                    Type::Float16 => Some(Type::Float16),
                    Type::Float32 => Some(Type::Float32),
                    Type::Float64 => Some(Type::Float64),
                    Type::Named(n) if n == "float16" => Some(Type::Float16),
                    Type::Named(n) if n == "float32" => Some(Type::Float32),
                    Type::Named(n) if n == "float64" || n == "float" => Some(Type::Float64),
                    _ => None,
                };
                if let Some(float_ty) = float_ty {
                    let is_lit = |e: &Expr| match &e.kind {
                        ExprKind::Int(_) | ExprKind::Float(_) => true,
                        ExprKind::UnaryOp(UnaryOp::Neg, i) => matches!(i.kind, ExprKind::Int(_) | ExprKind::Float(_)),
                        _ => false,
                    };
                    let has_lit = match &v.kind {
                        ExprKind::Dict(ps) => ps.iter().any(|(_, e)| is_lit(e)),
                        ExprKind::Array(es) => es.iter().any(is_lit),
                        _ => false,
                    };
                    if has_lit {
                        let mut typed = s.clone();
                        let mut nv = v.clone();
                        let wrap = |e: &mut Expr| if is_lit(e) {
                            let inner = e.clone();
                            *e = Expr { kind: ExprKind::Cast(Box::new(inner), float_ty.clone()), ..e.clone() };
                        };
                        match &mut nv.kind {
                            ExprKind::Dict(ps) => ps.iter_mut().for_each(|(_, e)| wrap(e)),
                            ExprKind::Array(es) => es.iter_mut().for_each(wrap),
                            _ => {}
                        }
                        typed.value = Some(nv);
                        return self.emit_let_inner(&typed, is_last);
                    }
                }
            }
        }
        // `let [mut T'actor] a = [T(..)]` / `{K = mut V'actor}`: each fresh constructor element is
        // wrapped in the actor constructor when the literal is emitted.
        if let (Some(ty), Some(v)) = (&s.ty, &s.value) { self.register_elem_wrap_lits(ty, v); }
        // Untyped `let hit = dict[key]` whose name is later tested against `nil` or used in
        // an optional context is an optional lookup (`HashMap::get(..).cloned()`), not the panicking read.
        if s.ty.is_none() && self.nil_tested_vars.contains(s.name.as_str()) {
            if let Some(v) = &s.value {
                if matches!(&v.kind, ExprKind::Index(d, _) if self.expr_is_dict(d)) {
                    if let Some(elem) = self.resolve_expr_type(v) {
                        let mut typed = s.clone();
                        let opt_ty = match elem.without_mut() {
                            Type::Optional(inner) => Type::Optional(inner.clone()),
                            other => Type::Optional(Box::new(other.clone())),
                        };
                        typed.ty = Some(opt_ty);
                        return self.emit_let_inner(&typed, is_last);
                    }
                }
            }
        }
        self.emit_let_inner(s, is_last)
    }

    fn emit_let_inner(&mut self, s: &LetStmt, _is_last: bool) {
        self.var_scalar_types.remove(s.name.as_str());
        if s.ty.is_none() {
            if let Some(v) = &s.value {
                let t = if matches!(v.kind, ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_)
                    | ExprKind::Str(_) | ExprKind::StringInterp(_))
                {
                    let (no_vars, no_fields) = (Default::default(), Default::default());
                    infer_overload_expr_type(v, &no_vars, &no_vars, &no_fields)
                } else if matches!(v.kind, ExprKind::MethodCall(..)) {
                    // `let cluster = text.graphemeSlice(i, i + 1)`: a built-in method's result type.
                    self.overload_local_or_method_type(v)
                } else {
                    None
                };
                if let Some(t) = t {
                    self.var_scalar_types.insert(s.name.clone(), t);
                }
            }
        }
        // GPU targets only (see emit_kernel.rs): a `let`/`mut`/`var` initialized from a
        // `kernel Name(...)` constructor needs GPU-specific codegen, not the plain
        // tuple-constructor call the rest of this function would otherwise emit.
        if self.try_emit_kernel_let(s) {
            self.known_local_vars.insert(s.name.clone());
            return;
        }
        if self.try_emit_gpu_resident_let(s) {
            return;
        }
        if self.try_emit_gpu_resident_call_let(s) {
            return;
        }
        if self.try_emit_gpu_resident_alias_let(s) {
            return;
        }
        if self.try_emit_gpu_resident_if_let(s) {
            return;
        }
        // A GPU-qualified local inside a resident-returning GPU function is a
        // loop-carried residency slot even when its initial value is ordinary
        // host data. Start it in the Host variant so a later synthesized tensor
        // dispatch can replace it with Resident without changing the Rust type.
        // Not limited to resident-returning functions: an empty placeholder `mut
        // [T]'kernel'unified v = []` in an ordinary function is the same slot, and typing it
        // `Vec<T>` made every later `v = <resident call>` a blocking device-to-host readback
        // (a Metal batch flush). A host-typed non-literal initialiser (`mut [T]'kernel'unified v = cache.hk`) starts the slot in
        // the Host variant too. A non-empty literal stays a plain host array.
        //
        // SIMD (PROP-02 "Option A") makes every `'kernel`-typed local a slot. The real GPU
        // backends keep the narrower rule: a slot only inside a resident-returning function,
        // when initialised from an already-resident value, or as a `mut`/`var` placeholder
        // in a program that has resident-returning functions. An ordinary host array that is
        // merely *passed* to a kernel (`let [float32]'kernel'global x = [..]`, often with the
        // qualifier inferred from the callee's parameter) stays a plain `Vec<T>`, so host
        // initialisation (`x[i] = ...`) and host method calls taking `[T]` keep working.
        let declared_kernel_ty = self.is_gpu_target
            && s.ty.as_ref().is_some_and(|ty| ty.without_mut().gpu_resident_qual().is_some());
        let resident_init = s.value.as_ref().filter(|value_expr| {
            if !declared_kernel_ty { return false; }
            if self.config.is_simd_target { return true; }
            let value_is_already_resident = self.expr_is_gpu_resident_field(value_expr)
                || matches!(&value_expr.kind, ExprKind::Var(v)
                    if !self.with_open_names.contains(v.as_str())
                        && (self.resident_call_vars.contains_key(v.as_str())
                            || self.current_fn_gpu_arg_param_names.contains(v.as_str())
                            || self.current_fn_gpu_borrow_param_names.contains(v.as_str())))
                || matches!(&value_expr.kind, ExprKind::Call(callee, _)
                    if matches!(&callee.kind, ExprKind::Var(name)
                        if self.fn_returns_resident.contains_key(name.as_str())));
            self.current_fn_returns_resident.is_some()
                || value_is_already_resident
                || (s.binding.is_mutable()
                    && !self.fn_returns_resident.is_empty()
                    && !matches!(&value_expr.kind, ExprKind::Array(e) if !e.is_empty()))
        });
        if let Some(value_expr) = resident_init {
            let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
            let already_resident = self.expr_is_gpu_resident_field(value_expr)
                || matches!(&value_expr.kind, ExprKind::Var(v)
                    if self.resident_call_vars.contains_key(v.as_str())
                        || self.current_fn_gpu_arg_param_names.contains(v.as_str())
                        || self.current_fn_gpu_borrow_param_names.contains(v.as_str()))
                || matches!(&value_expr.kind, ExprKind::Call(callee, _)
                    if matches!(&callee.kind, ExprKind::Var(name)
                        if self.fn_returns_resident.contains_key(name.as_str())));
            if already_resident {
                // Already a `BoringKernelArg<T>`: share/clone it, don't re-wrap in `Host(...)`.
                let value = self.emit_expr(value_expr);
                let cloned = if value.ends_with(".clone()") { value } else { format!("{value}.clone()") };
                self.line(&format!("{kw} {} = {cloned};", escape_rust_keyword(&s.name)));
            } else {
                let value = self.emit_expr_owned(value_expr);
                self.line(&format!("{kw} {} = BoringKernelArg::Host({value});", escape_rust_keyword(&s.name)));
            }
            self.resident_call_vars.insert(s.name.clone(), s.ty.as_ref().unwrap().without_mut().clone());
            self.known_local_vars.insert(s.name.clone());
            return;
        }
        // A `'kernel`-typed local that is not a residency slot is a plain host `Vec<T>`:
        // `emit_let_value` must not wrap its initialiser in `BoringKernelArg::Host(..)`.
        // A redeclaration also drops any slot of the same name from an earlier binding.
        if declared_kernel_ty {
            self.resident_call_vars.remove(s.name.as_str());
            let prev = self.plain_kernel_let.replace(true);
            self.emit_let_inner_plain(s);
            self.plain_kernel_let.set(prev);
            return;
        }
        self.emit_let_inner_plain(s);
    }

    fn emit_let_inner_plain(&mut self, s: &LetStmt) {
        // Validate `mut` qualifier combinations.
        if s.binding == BindingKind::Mut {
            if let Some(ty) = &s.ty {
                if matches!(Self::unwrap_qual(ty), OwnerQual::Shared) {
                    self.push_error(s.line, s.col,
                        "`mut` is not allowed with the `'shared` qualifier — \
                         use `'actor` for interior mutability instead"
                    );
                }
            }
        }
        // Track every declared local variable so that field/method access can distinguish
        // instance variables (use `.`) from type/module paths (use `::`).
        self.known_local_vars.insert(s.name.clone());
        match s.value.as_ref().and_then(|v| self.fn_handle_req(v)) {
            Some(req) => { self.fn_handle_vars.insert(s.name.clone(), req); }
            None => { self.fn_handle_vars.remove(&s.name); }
        }
        // Track binding kind for parameter-passing checks (let ≤ mut ≤ var hierarchy).
        match s.binding {
            BindingKind::Let => {
                self.immutable_local_vars.insert(s.name.clone());
                self.mut_local_vars.remove(&s.name);
            }
            BindingKind::Mut => {
                self.immutable_local_vars.remove(&s.name);
                self.mut_local_vars.insert(s.name.clone());
            }
            _ => {
                // var / lazy — rebindable, not in either set
                self.immutable_local_vars.remove(&s.name);
                self.mut_local_vars.remove(&s.name);
            }
        }
        // Content-mutation permission (`def` calls, field writes) — independent
        // of the rebind-axis tracking above; see `content_mutable_local_vars`'s
        // doc and `crate::ast::binding_grants_mut`.
        if crate::ast::binding_grants_mut(&s.binding, s.var_mut, s.ty.as_ref()) {
            self.content_mutable_local_vars.insert(s.name.clone());
        } else {
            self.content_mutable_local_vars.remove(&s.name);
        }
        self.mut_checked_local_vars.insert(s.name.clone());
        // `lazy T name` — deferred write-once binding backed by OnceCell<T>.
        // `lazy` vars must NOT have an initializer; the value is provided later via `?=`.
        if s.binding == BindingKind::Lazy {
            self.lazy_vars.insert(s.name.clone());
            if let Some(ty) = &s.ty {
                self.lazy_var_types.insert(s.name.clone(), ty.clone());
                let inner_ty = self.emit_type(ty);
                let once_cell = format!("std::cell::OnceCell::<{}>::new()", inner_ty);
                self.line(&format!("let {} = {};", escape_rust_keyword(&s.name), once_cell));
            } else {
                // No type annotation — emit without the turbofish
                self.line(&format!("let {} = std::cell::OnceCell::new();", escape_rust_keyword(&s.name)));
            }
            return;
        }
        // Track `let tx = broadcast<T>(cap)` (single-binding sender).
        if let Some(val) = &s.value {
            let is_broadcast_call = matches!(&val.kind,
                ExprKind::GenericCall(callee, _, _)
                if matches!(&callee.kind, ExprKind::Var(n) if n == "broadcast"))
                || matches!(&val.kind,
                ExprKind::Call(callee, _)
                if matches!(&callee.kind, ExprKind::Var(n) if n == "broadcast"));
            if is_broadcast_call && s.name != "_" {
                self.broadcast_senders.insert(s.name.clone());
            }
        }
        // Track `let rx = tx.subscribe()` so rx is recognized as a broadcast receiver.
        if let Some(val) = &s.value {
            if let ExprKind::MethodCall(obj, method, _) = &val.kind {
                if method == "subscribe" {
                    if let ExprKind::Var(tx_name) = &obj.kind {
                        if self.broadcast_senders.contains(tx_name.as_str()) {
                            self.broadcast_receivers.insert(s.name.clone());
                        }
                    }
                }
            }
        }
        // Shadowing: clear previous struct-type tracking so a re-declared variable with a
        // different type (e.g. `let d = Doubler()` then `let d'weak = c`) doesn't inherit
        // the old struct type and incorrectly suppress `.await.unwrap()` on `.value`.
        self.var_struct_types.remove(&s.name);
        self.var_struct_type.remove(&s.name);
        // A new binding shadows any same-named one from a sibling branch/scope. The string/Arc
        // sets are flat per-fn, name-keyed, so without this reset a string `let g` in one
        // `if` branch makes a later int `let g` in the `elif` look like an `Arc<str>`
        // (`Arc::clone(&g)` passed where `isize` is expected). Every string/Arc-shaped
        // initializer re-inserts the name afterwards. Skipped for `let g = g`, whose
        // initializer still needs the outer binding's classification.
        if !matches!(s.value.as_ref().map(|v| &v.kind), Some(ExprKind::Var(v)) if v == &s.name) {
            self.string_vars.remove(&s.name);
            self.string_arc_vars.remove(&s.name);
            self.arc_vars.remove(&s.name);
            self.rc_vars.remove(&s.name);
            self.var_types.remove(&s.name);
        }
        // `let v` / `var v` — deferred initialisation: emit `let v;` and let Rust
        // enforce definite assignment via its own control-flow analysis.
        if s.value.is_none() {
            let forces_mut = s.ty.as_ref().is_some_and(Type::nested_slot_grants_mut);
            let kw = if s.binding.is_mutable() || forces_mut { "let mut" } else { "let" };
            let name = escape_rust_keyword(&s.name);
            if let Some(ty) = &s.ty {
                self.line(&format!("{} {}: {};", kw, name, self.emit_type(ty)));
            } else {
                self.line(&format!("{} {};", kw, name));
            }
            return;
        }
        let s_value = s.value.as_ref().expect("invariant: Let statement without type annotation must have an initializer value");
        // `'observed`-qualified local (docs/book.md's "'observed" section) — an explicit
        // annotation (`FormModel'actor'observed`) is recorded into `observed_locals` right
        // here (it never goes through `infer_qualifiers`'s bare-struct machinery, since
        // it's already fully concrete); a *bare* `'observed` local
        // (`FormModel'observed`) was already resolved into `observed_locals` by
        // `infer_qualifiers` before this function body's statements were emitted (see
        // that file's `observed_bare` handling). Either way, once it's in
        // `observed_locals`, emission is identical — `emit_observed_let` fully handles
        // its own tracking + `self.line(...)` emission, same contract as
        // `try_emit_qualified_let` below.
        if let Some(Type::Qualified(base_qualified, OwnerQual::Observed)) = s.ty.as_ref().map(Type::without_mut) {
            if let Type::Qualified(inner, base) = base_qualified.without_mut() {
                if let Type::Named(n) = inner.without_mut() {
                    self.observed_locals.insert(s.name.clone(), (n.clone(), base.clone()));
                }
            }
        }
        if let Some((struct_name, base)) = self.observed_locals.get(&s.name).cloned() {
            self.emit_observed_let(s, &struct_name, &base, s_value);
            return;
        }
        // T'actor / T'guard / managed-mode T' bindings — locking wrapper types that are
        // emitted entirely differently from a plain `let`, and fully handle their own
        // tracking + `self.line(...)` emission.
        if let Some(ty) = &s.ty {
            if self.try_emit_qualified_let(s, ty, s_value) {
                return;
            }
        }
        // A bare local whose use sites inferred `'actor`/`'guard` (passed to a callee that
        // demands it, captured by a closure, ...) and whose initializer is a plain
        // struct-constructor call or a function call returning a struct: emit it exactly
        // as if it were declared `T'actor x = ...` — wrapped value, registered lock handle
        // (reads/method calls lock, call sites pass `&x` instead of moving it).
        if s.ty.is_none() && !self.rc_identity_vars.contains(&s.name) {
            if let Some(qual @ (OwnerQual::Actor | OwnerQual::Guard | OwnerQual::ActorTask | OwnerQual::GuardTask)) =
                self.decided_qual(&s.name)
            {
                let is_task = matches!(qual, OwnerQual::ActorTask | OwnerQual::GuardTask);
                let is_guard = matches!(qual, OwnerQual::Guard | OwnerQual::GuardTask);
                if self.lock_handle_place(s_value, is_task, is_guard).is_none() {
                    let struct_name = match &s_value.kind {
                        ExprKind::Call(callee, _) => {
                            if let ExprKind::Var(n) = &callee.kind {
                                if n.chars().next().is_some_and(|c| c.is_uppercase())
                                    && self.struct_fields.contains_key(n.as_str())
                                    && !self.generic_struct_names.contains(n.as_str())
                                {
                                    Some(n.clone())
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }.or_else(|| {
                        let ty = self.resolve_expr_type(s_value).or_else(|| {
                            if let ExprKind::Call(callee, _) = &s_value.kind {
                                if let ExprKind::Var(fname) = &callee.kind {
                                    return self.fn_return_types.get(fname.as_str()).cloned();
                                }
                            }
                            None
                        })?;
                        if matches!(ty.without_mut(), Type::Qualified(..)) {
                            return None;
                        }
                        let mut cur = ty.without_mut();
                        while let Type::Qualified(inner, _) = cur {
                            cur = inner.without_mut();
                        }
                        if let Type::Named(n) = cur {
                            if self.struct_fields.contains_key(n.as_str())
                                && !self.generic_struct_names.contains(n.as_str())
                            {
                                return Some(n.clone());
                            }
                        }
                        None
                    });

                    if let Some(n) = struct_name {
                        let qualified_ty = crate::transpiler::infer_qualifiers::apply_inferred_qual(
                            &Type::Named(n), qual,
                        );
                        if self.try_emit_qualified_let(s, &qualified_ty, s_value) {
                            return;
                        }
                    }
                }
            }
        }
        // A bare local initialised from a lock handle (`mut c = svc.stats`, `let h = handles[0]`,
        // `let h = pick(svc)` returning `T'actor`) whose uses inferred the same lock flavour is
        // another name of that handle (`Arc::clone`), never a fresh lock around a copy.
        if s.ty.is_none() && !self.rc_identity_vars.contains(&s.name)
            && matches!(&s_value.kind, ExprKind::Field(..) | ExprKind::Index(..))
        {
            // The initializer decides the flavour: whatever the local's own uses would infer, a
            // second name of a lock handle is a lock handle of the same kind.
            let flavour = [OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask]
                .into_iter()
                .find(|q| self.lock_handle_place(
                    s_value, matches!(q, OwnerQual::ActorTask | OwnerQual::GuardTask),
                    matches!(q, OwnerQual::Guard | OwnerQual::GuardTask)).is_some());
            if let Some(qual) = flavour {
                let held = self.resolve_expr_type(s_value).and_then(|t| {
                    let mut cur = t.without_mut().clone();
                    while let Type::Qualified(inner, _) = cur { cur = inner.without_mut().clone(); }
                    matches!(cur, Type::Named(_)).then_some(cur)
                });
                if let Some(held) = held {
                    let qualified_ty = crate::transpiler::infer_qualifiers::apply_inferred_qual(&held, qual);
                    if self.try_emit_qualified_let(s, &qualified_ty, s_value) {
                        return;
                    }
                }
            }
        }
        // Infer actor/refcell type for local let bindings from function return type (no explicit annotation).
        // E.g. `let child = new_env(...)` where `new_env` returns `Env'actor` — add child to managed_refcell_vars.
        if s.ty.is_none() {
            let ret_ty = match &s_value.kind {
                ExprKind::Call(callee, _) => {
                    if let ExprKind::Var(fn_name) = &callee.kind {
                        self.fn_return_types.get(fn_name.as_str()).cloned()
                    } else { None }
                }
                _ => None,
            };
            if let Some(actor_ty @ Type::Qualified(_, crate::ast::OwnerQual::Actor)) = ret_ty {
                // Record the local's struct name too, not just the mutex/refcell membership
                // flags — `try_emit_actor_field_method` resolves the outer struct name for
                // `local.actor_field.method()` from it, and without an entry the inner
                // field's own lock was silently dropped (E0599 on `Arc<Mutex<T>>`).
                // Deliberately `var_struct_type`, not `var_types`/`var_struct_types`: those
                // also drive the non-mut-binding `def`-call diagnostic, which stays
                // permissive for a call-bound actor local (`let a = make(); a.inc()`).
                if let Type::Qualified(inner, _) = &actor_ty {
                    if let Type::Named(n) = inner.without_mut() {
                        self.var_struct_type.insert(s.name.clone(), n.clone());
                    }
                }
                match self.config.threading {
                    crate::transpiler::ThreadingMode::Multi => {
                        self.managed_mutex_vars.insert(s.name.clone());
                        // Fresh Arc from a function return: no pre-lock (may be moved, can't deadlock).
                        self.managed_mutex_fn_return_vars.insert(s.name.clone());
                    }
                    crate::transpiler::ThreadingMode::Single => {
                        self.managed_refcell_vars.insert(s.name.clone());
                    }
                }
            }
        }
        // A `mut`-qualified tuple slot (`(mut Point, string) t`) or array element
        // (`[mut Point] arr`) has no per-slot Rust representation — the *whole*
        // Rust binding must be `mut` for `t.0.move_to(...)`/`arr[0].move_to(...)`
        // to compile, even when the Boring binding keyword itself is a plain
        // `let`. See `Type::nested_slot_grants_mut`'s doc and the "Transpiler
        // honesty" invariant in docs/book.md.
        let forces_mut = s.ty.as_ref().is_some_and(Type::nested_slot_grants_mut);
        let kw = if s.binding.is_mutable() || forces_mut { "let mut" } else { "let" };
        let vis = if s.is_pub { "pub " } else { "" };
        let (ty, val, is_mutable_string_lit, is_mutable_string_ty, resolved_qualified_ty) =
            self.compute_let_ty_and_value(s, s_value);
        // A bare local whose inferred qualifier resolved to a real `Type::Qualified`
        // (see `compute_let_ty_and_value`'s doc) — record it as this binding's true type
        // so later call-site coercion (`arg_is_heap_var`/`expr_already_owned_repr`) knows
        // the value is already wrapped (`Box<T>`/`Rc<T>`/etc.) and doesn't wrap it again.
        if let Some(qualified_ty) = resolved_qualified_ty {
            self.var_types.insert(s.name.clone(), qualified_ty);
        }
        if self.track_let_metadata(s, s_value, &val, is_mutable_string_lit, is_mutable_string_ty) {
            return;
        }
        // Reference-identity wrapping: if this variable is used in `x is y` comparisons
        // (which require pointer equality), wrap the value in `Rc::new(...)` so that:
        //   - assignment from another Rc variable (`let cdb = cda`) → `cda.clone()` shares pointer
        //   - constructing a new object → `Rc::new(CDog { ... })` gives unique pointer
        // Then `Rc::ptr_eq(&cdb, &cda)` correctly returns true/false.
        if self.rc_identity_vars.contains(&s.name) && !s.is_static {
            // If value is a struct constructor call, wrap in Rc::new.
            let is_struct_ctor = if let ExprKind::Call(callee, _) = &s_value.kind {
                if let ExprKind::Var(type_name) = &callee.kind {
                    self.struct_fields.contains_key(type_name.as_str())
                } else { false }
            } else { false };
            // If value is a simple variable reference to another rc_identity var, clone as Rc.
            let is_rc_var_ref = if let ExprKind::Var(vname) = &s_value.kind {
                self.rc_identity_vars.contains(vname.as_str())
            } else { false };

            // `src.clone()` on an rc_identity var is a real copy (fresh pointer), not an Rc handle clone.
            let deep_clone_src = if let ExprKind::MethodCall(recv, m, args) = &s_value.kind {
                match &recv.kind {
                    ExprKind::Var(v) if m == "clone" && args.is_empty() && self.rc_identity_vars.contains(v.as_str()) => Some(escape_rust_keyword(v)),
                    _ => None,
                }
            } else { None };

            if let Some(src_var) = deep_clone_src {
                self.line(&format!("{}{} {}{} = Rc::new((*{}).clone());", vis, kw, escape_rust_keyword(&s.name), ty, src_var));
                self.var_types.insert(s.name.clone(), Type::Named("Rc<ref>".to_string()));
                return;
            } else if is_struct_ctor {
                let rc_val = format!("Rc::new({})", val);
                self.line(&format!("{}{} {}{} = {};", vis, kw, escape_rust_keyword(&s.name), ty, rc_val));
                self.var_types.insert(s.name.clone(), Type::Named(format!("Rc<{}>", val)));
                return;
            } else if is_rc_var_ref {
                // Clone the Rc (shares pointer), not a deep clone.
                let src_var = if let ExprKind::Var(v) = &s_value.kind { escape_rust_keyword(v) } else { val.clone() };
                let rc_val = format!("{}.clone()", src_var);
                self.line(&format!("{}{} {}{} = {};", vis, kw, escape_rust_keyword(&s.name), ty, rc_val));
                self.var_types.insert(s.name.clone(), Type::Named("Rc<ref>".to_string()));
                return;
            }
        }
        let escaped_name = escape_rust_keyword(&s.name);
        if s.is_static {
            self.line(&format!("{}static {}: {} = {};", vis, escaped_name, ty.trim_start_matches(": ").trim(), val));
        } else {
            self.line(&format!("{}{} {}{} = {};", vis, kw, escaped_name, ty, val));
            // Emit a lock guard shadow for managed mutex locals in multi-thread mode to
            // avoid deadlock when multiple fields are accessed in the same expression
            // (two separate .lock().unwrap() calls hold the guard simultaneously).
            if matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi)
                && !matches!(s.binding, crate::ast::BindingKind::Var)
                && self.managed_mutex_vars.contains(&s.name)
                && !self.managed_param_shadows.contains_key(&s.name)
                && !self.optional_vars.contains(&s.name)
                && !self.managed_mutex_fn_return_vars.contains(&s.name)
            {
                let shadow = format!("__{}_mg", s.name);
                self.line(&format!("let mut {} = {}.lock().unwrap();", shadow, escaped_name));
                self.managed_mutex_vars.remove(&s.name);
                self.managed_param_shadows.insert(s.name.clone(), shadow);
            }
        }
    }

    /// True when `v` is a function parameter whose bare `[T]`/`{K=V}`/`{T}` type was
    /// auto-ref inferred to `&Vec<T>`/`&HashMap<K,V>`/`&HashSet<T>` (see the free-function
    /// array/dict/set eligibility in `infer_qualifiers.rs`). Reading such a param into an
    /// owned context (a fresh local, a struct field, …) needs an explicit `.clone()` —
    /// Rust would otherwise infer the destination's type as the reference itself.
    fn is_borrowed_collection_param(&self, v: &str) -> bool {
        matches!(
            self.fn_current_params.get(v),
            Some(Type::Array(_) | Type::Dict(..) | Type::Set(_))
        ) && matches!(
            self.decided_qual(v).as_ref(),
            Some(OwnerQual::Borrow) | Some(OwnerQual::BorrowMut)
        )
    }

    /// True when `v` is a local/param whose declared type (looking through the `mut`
    /// wrapper — `var mut`/`mut` bindings keep `Type::Mut(..)` in `var_types`) is a
    /// built-in `[T]`/`{K=V}`/`{T}`. Reading such a name into an owned by-value position
    /// (struct/enum-variant constructor field, `let` alias, ...) needs `.clone()` to keep
    /// Boring's value semantics — passing by value never invalidates the caller's variable,
    /// whatever its `let`/`var`/`mut`/`var mut` spelling (a `&mut Vec<T>` lent param clones
    /// to an owned `Vec<T>` through auto-deref, so it is covered too).
    pub(crate) fn is_owned_collection_local(&self, v: &str) -> bool {
        if self.arc_vars.contains(v) {
            return false;
        }
        match self.local_type(v).map(Type::without_mut) {
            Some(Type::Array(_) | Type::Dict(..) | Type::Set(_)) => true,
            Some(_) => false,
            // An unannotated `let b = [1, 2, 3]` never gets a `var_types` entry; its initializer
            // (recorded for every let) still says it is an owned collection.
            None => !self.fn_current_params.contains_key(v)
                && matches!(
                    self.local_init_expr(v).map(|e| &e.kind),
                    Some(
                        ExprKind::Array(_) | ExprKind::Dict(_) | ExprKind::Set(_)
                        | ExprKind::ArrayFill { .. } | ExprKind::ArrayAlloc { .. }
                        | ExprKind::ArrayComp { .. } | ExprKind::ArrayCompIter { .. }
                    )
                ),
        }
    }

    /// `let T? name = value` — wraps a non-nil value in `Some(...)`, unless it's already
    /// known to produce `Option<T>` (an if-expression with nil/some branches, a throws call,
    /// a function/method/field known to return Optional, etc.), in which case it's passed
    /// through unwrapped to avoid double-wrapping.
    pub(crate) fn emit_let_value_optional(&self, inner: &Type, value: &Expr, is_option_cast: bool) -> String {
        // bare `T?` target with `[x, y]` for Vec2 / `[x, y, z]` for Vec3
        if let Type::Named(n) = inner.without_mut() {
            if (n == "Vec2" || n.ends_with("::Vec2")) && matches!(&value.kind, ExprKind::Array(elems) if elems.len() == 2) {
                if let ExprKind::Array(elems) = &value.kind {
                    let e0 = self.emit_expr(&elems[0]);
                    let e1 = self.emit_expr(&elems[1]);
                    return format!("Some(Vec2::new(({}) as f32, ({}) as f32))", e0, e1);
                }
            }
            if (n == "Vec3" || n.ends_with("::Vec3")) && matches!(&value.kind, ExprKind::Array(elems) if elems.len() == 3) {
                if let ExprKind::Array(elems) = &value.kind {
                    let e0 = self.emit_expr(&elems[0]);
                    let e1 = self.emit_expr(&elems[1]);
                    let e2 = self.emit_expr(&elems[2]);
                    return format!("Some(Vec3::new(({}) as f32, ({}) as f32, ({}) as f32))", e0, e1, e2);
                }
            }
        }
        // Bare `let T? x = arr.pop()`: pass `Vec::pop()`'s `Option<T>` straight through
        // raw — skip map_method's default `.unwrap_or_default()` and don't wrap it in
        // `Some(...)` below (it's already Option-shaped). Mirrors the identical check in
        // emit_stmt.rs's tail-return and emit_flow.rs's `return` — see map_method's
        // `want_raw_option` doc for why the suffix needs suppressing here specifically.
        // `let T'actor? o = map.get(k)` over `{K=T'actor}`: already `Option<Arc<..>>`, not wrapped in `Some`.
        if self.actor_dict_get_std_type(value).is_some() {
            return self.emit_expr_owned(value);
        }
        if is_bare_pop_call(value) {
            self.want_raw_option_pop.set(true);
            let raw = self.emit_expr_owned(value);
            self.want_raw_option_pop.set(false);
            return raw;
        }
        // Bare `let T? x = dict[key]`: pass `HashMap::get(...).cloned()`'s own
        // `Option<V>` straight through raw — skip `emit_expr_index`'s default
        // panic-on-missing-key suffix and don't wrap it in `Some(...)` below (it's
        // already Option-shaped). Mirrors the `is_bare_pop_call` check above and
        // its twins in emit_stmt.rs/emit_flow.rs. See
        // docs/dict-index-optional-return-bug.md.
        if let ExprKind::Index(dict_obj, _) = &value.kind {
            if self.expr_is_dict(dict_obj) {
                self.want_raw_dict_get.set(true);
                let raw = self.emit_expr_owned(value);
                self.want_raw_dict_get.set(false);
                return raw;
            }
        }
        // If-expression or match-expression with mixed branches (some nil, some non-optional): emit via a
        // sub-transpiler that has expected_optional = true so each branch
        // independently wraps non-nil values in Some() and nil → None.
        if matches!(&value.kind, ExprKind::If(_) | ExprKind::Match(_)) {
            let mut sub = self.make_sub();
            sub.expected_optional = true;
            sub.fn_return_ty = Some(Type::Optional(Box::new(inner.clone())));
            sub.suppress_ok_wrap = true;
            return sub.emit_expr(value);
        }
        if is_option_cast {
            // Cast to a numeric type with an Optional declared type: emit `.ok()` so
            // the result is Option<T>, matching the annotation.
            // e.g. `let int? v = s as int` → `s.trim().parse::<isize>().ok()`
            if let ExprKind::Cast(src, cast_ty) = &value.kind {
                let src_s = self.emit_expr(src);
                // The parser may propagate the declared optional wrapper onto the cast
                // itself (`s as float16` in a `float16?` binding becomes a cast to
                // `float16?`). Select the parser type from the wrapped element, not from
                // `Option<...>`.
                let parse_target = match cast_ty.without_mut() {
                    Type::Optional(inner) => inner.without_mut(),
                    other => other,
                };
                let cast_dst = self.emit_type(parse_target);
                if matches!(parse_target, Type::Float16)
                    || matches!(parse_target, Type::Named(n) if n == "float16" || n == "f16")
                {
                    return format!(
                        "{}.trim().parse::<f32>().ok().map(half::f16::from_f32)",
                        src_s
                    );
                }
                let parse_ty = if matches!(parse_target, Type::Float64) || matches!(parse_target, Type::Named(n) if n == "float" || n == "float64" || n == "f64") {
                    Some("f64".to_string())
                } else if matches!(parse_target, Type::Float32) || matches!(parse_target, Type::Named(n) if n == "float32" || n == "f32") {
                    Some("f32".to_string())
                } else if crate::transpiler::helpers::is_specific_numeric_type(&cast_dst) {
                    Some(cast_dst)
                } else {
                    None
                };
                if let Some(pt) = parse_ty {
                    return format!("{}.trim().parse::<{}>().ok()", src_s, pt);
                }
            }
            return self.emit_expr(value);
        }
        // Wrap non-nil value in Some(...)
        let inner_val = if Self::is_string_type(inner) {
            self.emit_expr_owned(value)
        } else if Self::is_weak_qualified(inner) {
            // T'weak? field: downgrade Rc to Weak, unless already Weak.
            let e = self.emit_expr(value);
            if self.weak_vars.contains(e.as_str()) || e.starts_with("Rc::downgrade(") {
                e
            } else {
                format!("Rc::downgrade(&{})", e)
            }
        } else if matches!(inner.without_mut(), Type::Qualified(i, OwnerQual::Shared)
                if matches!(i.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())))
            && !matches!(self.resolve_expr_type(value), Some(Type::Optional(_)))
        {
            // `Trait'shared?`: alias an existing shared pointer (never move a local that is used
            // again), wrap a concrete implementor.
            self.emit_let_value(Some(inner.without_mut()), value)
        } else {
            self.emit_expr(value)
        };
        // Detect expressions that already produce Option<T>:
        // • starts with "Some(" or equals "None"
        // • var already in optional_vars
        // • method calls known to return Option (indexOf, parseInt, parseFloat, string indexOf/find)
        //   whose emitted form ends with ".ok()" or ".map(|i| i as isize)"
        let already_opt = inner_val.starts_with("Some(") || inner_val == "None"
            || is_try_optional(value)
            || matches!(&value.kind, ExprKind::Var(v) if self.optional_vars.contains(v.as_str())
                || self.local_type(v.as_str()).map(|t| matches!(t, Type::Optional(_))).unwrap_or(false))
            || inner_val.ends_with(".ok()")
            || inner_val.ends_with(".map(|i| i as isize)")
            || inner_val.ends_with(".map(|i| __s[..i].chars().count() as isize) }")
            // Free-function call whose declared return type is Option<T>
            || matches!(&value.kind, ExprKind::Call(callee, _)
                if matches!(&callee.kind, ExprKind::Var(fn_name)
                    if self.fn_return_types.get(fn_name.as_str())
                        .map(|t| matches!(t, Type::Optional(_))).unwrap_or(false)))
            // Method call where the struct method return type is Optional
            || matches!(&value.kind, ExprKind::MethodCall(recv, method, _)
                if matches!(&recv.kind, ExprKind::Var(v)
                    if self.local_struct(v).as_ref().map(|sty| {
                        self.struct_method_return_types
                            .get(&format!("{}::{}", sty, method))
                            .map(|t| matches!(t, Type::Optional(_)))
                            .unwrap_or(false)
                    }).unwrap_or(false)))
            // Field access on a known struct where the field type is Optional
            || matches!(&value.kind, ExprKind::Field(obj, field_name) if {
                let sn = match &obj.kind {
                    ExprKind::Var(v) if v == "self" => self.self_type.clone(),
                    ExprKind::Var(v) => self.local_struct(v),
                    _ => None,
                };
                sn.and_then(|sn| self.struct_fields.get(sn.as_str()))
                    .and_then(|fs| fs.iter().find(|(n, _)| n == field_name))
                    .map(|(_, ty)| matches!(ty, Type::Optional(_)))
                    .unwrap_or(false)
            })
            // Same, generalized to non-`self`/non-bare-var receivers (a field chain, an
            // index expr) and to a `MethodCall`/implicit-self-field `Var` whose own
            // declared type is `T?` — see `expr_is_declared_optional`'s doc and
            // docs/option-return-double-some-wrap-bug.md.
            || self.expr_is_declared_optional(value)
            // A built-in method call the resolver types as `T?` (`arr.first()`, `arr.find(..)`).
            || (matches!(&value.kind, ExprKind::MethodCall(..))
                && matches!(self.resolve_expr_type(value).as_ref().map(Type::without_mut), Some(Type::Optional(_))))
            // Expression whose branches already produce Option
            || self.expr_produces_optional(value);
        if already_opt {
            // An optional field read of a local/param (`Desc(view = n.view)`) is a partial move out of
            // the struct unless it is cloned (an `Option<Arc<dyn Trait>>` is a cheap pointer clone).
            if let ExprKind::Field(obj, _) = &value.kind {
                if matches!(&obj.kind, ExprKind::Var(v) if v != "self")
                    && !inner_val.ends_with(".clone()")
                    && self.field_read_needs_clone(value)
                {
                    return format!("{}.clone()", inner_val);
                }
            }
            return inner_val;
        }
        // `T'? (Box<T>?)` or managed-mode `T'?`: wrap the value appropriately.
        let wrapped = if self.is_boxed_trait_type(inner) {
            // `Trait?` field/local = `Option<Box<dyn Trait>>`: box the concrete value.
            let tn = match inner.without_mut() {
                Type::Named(n) => n.as_str(),
                Type::Qualified(i, _) => match i.as_ref() { Type::Named(n) => n.as_str(), _ => "" },
                _ => "",
            };
            self.box_if_trait_typed(value, tn)
        } else if matches!(inner, Type::Qualified(_, q) if q.is_owned_or_new()) {
            // Managed mode: wrap in Arc<std::sync::Mutex<T>> or RefCell<T>
            if self.is_managed_owned_user(inner) {
                if inner_val.starts_with("Arc::new(std::sync::Mutex::new(")
                    || inner_val.starts_with("RefCell::new(")
                {
                    inner_val
                } else {
                    self.wrap_managed(&inner_val)
                }
            } else {
                // Strict mode: wrap in Box::new(...)
                if inner_val.starts_with("Box::new(") { inner_val }
                else { format!("Box::new({})", inner_val) }
            }
        } else {
            inner_val
        };
        format!("Some({})", wrapped)
    }

    /// `let T'task/'actor/'guard name = value` (any Arc-qualified type) → `Arc<T>`, or
    /// `Arc<Mutex<T>>`/`Arc<RwLock<T>>` for actor/guard (`Rc<RefCell<T>>`/`Rc<T>` in
    /// single-thread mode). Clones an existing Arc/Rc var instead of moving it; unboxes
    /// a `'owned` source with `*` before wrapping; `.clone()`s an `'inline` source so the
    /// original binding stays valid.
    /// `value` is `st.field` — a `Slot` cell of a lowered view state — headed for a `Slot`-typed
    /// target: the same expression with its receiver marked, so the plain-value rewrite of
    /// `state_slot_value_expr` leaves the cell itself alone.
    fn state_cell_for_slot_target(&self, target: Option<&Type>, value: &Expr) -> Option<Expr> {
        let ExprKind::Field(..) = &value.kind else { return None };
        let mut cur = target?.without_mut();
        while let Type::Qualified(inner, _) = cur { cur = inner.without_mut(); }
        if !matches!(cur, Type::Generic(g, _) if g == "Slot") { return None; }
        self.mark_state_cell(value)
    }

    /// `st.field` (a `Slot` cell of a lowered view state) with its receiver marked so
    /// `state_slot_value_expr` leaves the cell itself alone; `None` for anything else.
    pub(crate) fn mark_state_cell(&self, value: &Expr) -> Option<Expr> {
        let ExprKind::Field(obj, f) = &value.kind else { return None };
        self.state_slot_value_expr(obj, f)?;
        let mut receiver = (**obj).clone();
        receiver.len = usize::MAX;
        Some(Expr { kind: ExprKind::Field(Box::new(receiver), f.clone()), line: value.line, col: value.col, len: value.len })
    }

    pub(crate) fn emit_let_value_arc_qualified(&self, t: &Type, value: &Expr) -> String {
        if let Some(cell) = self.state_cell_for_slot_target(Some(t), value) {
            return self.emit_let_value_arc_qualified(t, &cell);
        }
        let is_actor = Self::is_mutex_binding(false, t);
        let is_guard = Self::is_rwlock_binding(false, t);
        let is_actor_or_guard = is_actor || is_guard;
        let is_single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
        let is_heap = self.arg_is_heap_var(value);
        // In single-thread mode, T'actor/T'guard = Rc<RefCell<T>> — use Rc::clone.
        if is_actor_or_guard && is_single {
            let inner = self.emit_expr(value);
            let is_existing_rc = inner.starts_with("Rc::clone(") || inner.starts_with("Rc::new(")
                || matches!(&value.kind, ExprKind::Var(v)
                    if self.is_mutex_local(v.as_str())
                    || self.is_rwlock_local(v.as_str())
                    || self.rc_vars.contains(v.as_str()))
                || (matches!(&value.kind, ExprKind::Field(..))
                    && self.resolve_lock_field_ref(value).is_some_and(|r| r.rwlock == is_guard))
                // MethodCall(obj, "clone", []) on a known rc_var — already an Rc<RefCell<T>>
                || matches!(&value.kind, ExprKind::MethodCall(obj, m, args)
                    if m == "clone" && args.is_empty()
                    && matches!(&obj.kind, ExprKind::Var(v)
                        if self.is_mutex_local(v.as_str())
                        || self.is_rwlock_local(v.as_str())
                        || self.rc_vars.contains(v.as_str())));
            return if is_existing_rc {
                if inner.starts_with("Rc::") { inner }
                else { format!("Rc::clone(&{})", inner.trim_end_matches(".clone()")) }
            } else if is_heap {
                format!("Rc::new(RefCell::new(*{}))", inner)
            } else {
                format!("Rc::new(RefCell::new({}))", inner)
            };
        }
        let inner = self.emit_expr(value);
        // Already wrapped in Arc::new/clone — pass through.
        if inner.starts_with("Arc::new(") || inner.starts_with("Arc::clone(") {
            return inner;
        }
        // If the value is an existing Arc variable, clone it instead of moving.
        let is_existing_arc =
            (is_actor && matches!(&value.kind, ExprKind::Var(v) if self.is_mutex_local(v.as_str())))
            || (is_guard && matches!(&value.kind, ExprKind::Var(v) if self.is_rwlock_local(v.as_str())))
            || matches!(&value.kind, ExprKind::Var(v) if self.arc_vars.contains(v.as_str()))
            // MethodCall(obj, "clone", []) on a known arc_var — already Arc<Mutex<T>>
            || matches!(&value.kind, ExprKind::MethodCall(obj, m, args)
                if m == "clone" && args.is_empty()
                && matches!(&obj.kind, ExprKind::Var(v)
                    if self.is_mutex_local(v.as_str()) || self.arc_vars.contains(v.as_str())))
            // A struct field that is itself a lock handle, written or inferred (`svc.stats`).
            || (matches!(&value.kind, ExprKind::Field(..))
                && self.resolve_lock_field_ref(value).is_some_and(|r| r.rwlock == is_guard))
            // Field access on a struct where the field is actor/Arc typed (e.g. interp.global_env)
            || matches!(&value.kind, ExprKind::Field(obj, field_name)
                if matches!(&obj.kind, ExprKind::Var(v) if {
                    let sn = self.local_struct(v).as_ref()
                        .cloned()
                        .or_else(|| self.local_type(v.as_str()).and_then(|t| match t {
                            Type::Named(n) => Some(n.clone()),
                            _ => None,
                        }));
                    sn.and_then(|sn| self.struct_fields.get(sn.as_str()))
                        .and_then(|fields| fields.iter().find(|(fname, _)| fname == field_name))
                        .map(|(_, fty)| Self::is_arc_qualified(fty) || Self::is_rc_qualified(fty)
                            || Self::is_mutex_binding(false, fty) || Self::is_rwlock_binding(false, fty))
                        .unwrap_or(false)
                }));
        if is_existing_arc {
            format!("Arc::clone(&{})", inner)
        } else if is_heap {
            // Unbox before wrapping in the appropriate lock type.
            if is_actor {
                self.emit_actor_new(&format!("*{}", inner))
            } else if is_guard {
                self.emit_guard_new(&format!("*{}", inner))
            } else {
                format!("Arc::new(*{})", inner)
            }
        } else if matches!(&value.kind, ExprKind::Var(_)) {
            // 'inline source: wrap with lock + .clone() to preserve the original binding.
            if is_actor {
                self.emit_actor_new(&format!("{}.clone()", inner))
            } else if is_guard {
                self.emit_guard_new(&format!("{}.clone()", inner))
            } else {
                format!("Arc::new({}.clone())", inner)
            }
        } else {
            format!("Arc::new({})", inner)
        }
    }

    /// Emits `value` for a slot declared with a bare trait type (dynamic dispatch —
    /// `Box<dyn Trait>`, see docs/book.md "Traits as types"), boxing it unless it's
    /// already known to produce a `Box<dyn Trait>` value: a variable whose own declared
    /// type is the same trait (already boxed by this same rule at its own `let`), or an
    /// expression that already emitted a `Box::new(...)` wrapper.
    /// A bare trait type, or its explicit by-value spelling `Trait'owned`: both are a
    /// `Box<dyn Trait>` slot.
    /// Whether `value` is positively known to already be a `Trait'shared` pointer
    /// (`Arc<dyn Trait>` / `Rc<dyn Trait>`) rather than a concrete implementor to wrap.
    /// A bare local whose qualifier inference resolved to `'shared`: a concrete `Rc<Impl>` /
    /// `Arc<Impl>` that still has to be unsized into a `Trait'shared` slot.
    /// A `do:` block (what a trailing array block with `if`/`for` lowers to) whose own tail value
    /// the block's body emission already wrapped into the shared pointer: wrapping the block
    /// again would build an `Arc<Arc<T>>`.
    fn do_block_tail_is_shared_pointer(value: &Expr, emitted: &str) -> bool {
        if !matches!(&value.kind, ExprKind::Do(_)) { return false; }
        let body = emitted.trim_end().strip_suffix('}').unwrap_or(emitted).trim_end();
        // The block's last statement is a shared-pointer constructor when some line starts one whose
        // closing paren is the very end of the body. (Not just "the last line starts with it": a tail
        // call's multi-line closure argument puts other text on the last lines.)
        let mut start = body.len();
        for line in body.lines().rev() {
            start -= line.len();
            if ["Arc::new(", "Arc::clone(", "Rc::new(", "Rc::clone(", "(Arc::new(", "(Arc::clone(", "(Rc::new(", "(Rc::clone("].iter().any(|p| line.trim_start().starts_with(p)) {
                let at = start + (line.len() - line.trim_start().len());
                if Self::call_spans_to_end(&body[at..]) { return true; }
            }
            start = start.saturating_sub(1);
        }
        false
    }

    /// Whether the call expression `text` begins with closes (its first `(` matches) exactly at the
    /// end of `text`. Parens inside string literals are skipped.
    fn call_spans_to_end(text: &str) -> bool {
        let mut depth = 0i32;
        let mut in_str = false;
        let mut escaped = false;
        let mut opened = false;
        for (i, c) in text.char_indices() {
            if in_str {
                if escaped { escaped = false; }
                else if c == '\\' { escaped = true; }
                else if c == '"' { in_str = false; }
                continue;
            }
            match c {
                '"' => in_str = true,
                '(' => { depth += 1; opened = true; }
                ')' => {
                    depth -= 1;
                    if opened && depth == 0 { return text[i + 1..].trim().is_empty(); }
                }
                _ => {}
            }
        }
        false
    }

    pub(crate) fn expr_is_inferred_shared_local(&self, value: &Expr) -> bool {
        matches!(&value.kind, ExprKind::Var(v)
            if matches!(self.inferred_qualifiers.get(v.as_str()), Some(OwnerQual::Shared)))
    }

    pub(crate) fn expr_is_shared_trait_object(&self, value: &Expr) -> bool {
        let is_shared_trait = |t: &Type| matches!(t.without_mut(),
            Type::Qualified(i, OwnerQual::Shared)
                if matches!(i.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())));
        if let ExprKind::Var(v) = &value.kind {
            if self.local_type(v.as_str()).is_some_and(&is_shared_trait)
                || self.fn_current_params.get(v.as_str()).is_some_and(&is_shared_trait)
            {
                return true;
            }
        }
        self.resolve_expr_type(value).is_some_and(|t| is_shared_trait(&t))
    }

    pub(crate) fn is_boxed_trait_type(&self, ty: &Type) -> bool {
        match ty.without_mut() {
            Type::Named(n) => self.trait_method_names.contains_key(n.as_str()),
            Type::Qualified(inner, OwnerQual::Owned) => {
                matches!(inner.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str()))
            }
            _ => false,
        }
    }

    pub(crate) fn box_if_trait_typed(&self, value: &Expr, trait_name: &str) -> String {
        let same_trait = |t: &Type| match t.without_mut() {
            Type::Named(n) => n.as_str() == trait_name,
            Type::Qualified(inner, OwnerQual::Owned) => matches!(inner.as_ref(), Type::Named(n) if n.as_str() == trait_name),
            _ => false,
        };
        if let ExprKind::Var(v) = &value.kind {
            if self.local_type(v.as_str()).is_some_and(&same_trait) {
                // `Box<dyn Trait>` is not `Clone`: forward the box itself (a move)
                // instead of the `.clone()` `emit_expr_owned` would add.
                return self.emit_expr(value);
            }
            if self.fn_current_params.get(v.as_str()).is_some_and(&same_trait) {
                return self.emit_expr(value);
            }
        }
        // Any other expression whose static type is already this bare trait (a `[Trait]`
        // element / loop variable, a trait-typed field, a method call returning the trait)
        // is a `Box<dyn Trait>` value: forward it as is, never re-box.
        if matches!(&value.kind, ExprKind::Field(..) | ExprKind::Index(..) | ExprKind::MethodCall(..) | ExprKind::Call(..))
            && self.resolve_expr_type(value).is_some_and(|t| same_trait(&t))
        {
            return self.emit_expr(value);
        }
        let emitted = self.emit_expr_owned(value);
        // A call to a function declared to return this same bare trait already yields a
        // `Box<dyn Trait>` (a bare trait in return position is boxed): hand it over as is.
        if let ExprKind::Call(callee, _) = &value.kind {
            if let ExprKind::Var(f) = &callee.kind {
                if matches!(self.fn_return_types.get(f.as_str()), Some(Type::Named(n)) if n.as_str() == trait_name) {
                    return emitted;
                }
            }
        }
        if emitted.starts_with("Box::new(") {
            emitted
        } else {
            format!("Box::new({})", emitted)
        }
    }

    /// Source expression reading the held value of a managed `'owned` local/param (through its
    /// `__x_mg` guard when it has one, else a fresh lock/borrow), or `None` if `v` isn't one.
    pub(crate) fn managed_owned_var_src(&self, v: &str) -> Option<String> {
        if let Some(g) = self.managed_param_shadows.get(v) {
            Some(g.clone())
        } else if self.managed_mutex_vars.contains(v) {
            Some(format!("{}.lock().unwrap()", escape_rust_keyword(v)))
        } else if self.managed_refcell_vars.contains(v) {
            Some(format!("{}.borrow()", escape_rust_keyword(v)))
        } else {
            None
        }
    }

    /// Independent wrapped copy (`Arc<Mutex<T>>`/`RefCell<T>`) of a managed `'owned` variable.
    pub(crate) fn managed_owned_var_copy(&self, e: &Expr) -> Option<String> {
        let ExprKind::Var(v) = &e.kind else { return None };
        let src = self.managed_owned_var_src(v)?;
        Some(self.wrap_managed(&format!("{}.clone()", src)))
    }

    /// True when `value`'s *own* emitted representation already matches what a
    /// `T'owned`/`T'new` target slot expects (`Box<T>` in strict mode,
    /// `Arc<Mutex<T>>`/`RefCell<T>` in managed mode — whichever `self.config.mode`
    /// is active applies uniformly, so this doesn't need to re-check which one),
    /// so wrapping it again (`Box::new(...)` / `wrap_managed(...)`) would double-box
    /// it rather than move it. Two cases:
    ///   - A variable (local or function parameter) declared, or inferred, `'owned`/
    ///     `'new` — `arg_is_heap_var`, but only trusted when the variable's own type
    ///     is itself qualified (`Type::Qualified`, e.g. an explicit `'owned`/`'new`
    ///     suffix) or it's a function parameter. `arg_is_heap_var` also consults
    ///     `inferred_qualifiers`, which — for a *bare*-typed (`Type::Named`, no
    ///     qualifier at all) local — records the representation that would satisfy
    ///     every call site without extra wrapping, NOT what its own `let` actually
    ///     emits: `emit_let`'s bare-`Type::Named` path never applies that inference to
    ///     box the local itself (only a parameter's signature gets boxed by inference,
    ///     via `emit_param`'s `apply_inferred_qual`). Trusting it for a bare local
    ///     produced a real regression: `let OItemB ii = OItemB(10); read_heap(ii)`
    ///     (`read_heap`'s param is `OItemB'new`) resolved `inferred_qualifiers["ii"]`
    ///     to `Owned` (the fallback that satisfies the `'new` call site), but `ii`
    ///     itself stayed the plain, unboxed `OItemB` — skipping the `Box::new(...)`
    ///     wrap here left a bare `OItemB` argument where `read_heap` needs `Box<OItemB>`.
    ///     E.g. (the actually-fixed case) `let Counter'owned ac = Counter(0); bump(ac)`
    ///     — `ac`'s own type IS qualified, so it's trusted: `ac` is already
    ///     `Box<Counter>`, and re-wrapping the call argument produced
    ///     `bump(Box::new(ac))`, a `Box<Box<Counter>>` that doesn't compile (E0308)
    ///     against `bump`'s `Box<Counter>` parameter.
    ///   - A call to a function whose *declared return type* is concretely `'owned`
    ///     (not the still-unresolved `'new` candidate set, for the same reason as
    ///     above — untested whether a `'new`-returning function's inferred
    ///     resolution actually lands on `Owned`) — its Rust return type is already
    ///     boxed even though the call-site text is just `fn_name(args)`, not a
    ///     literal `Box::new(...)` (that string shape is checked separately by the
    ///     `Box::new(` prefix check at each call site below, which this deliberately
    ///     doesn't duplicate).
    pub(crate) fn expr_already_owned_repr(&self, value: &Expr) -> bool {
        if let ExprKind::Var(v) = &value.kind {
            // A bare-trait (or `Trait'owned`) variable/param is itself a `Box<dyn Trait>`.
            let own_ty = self.fn_current_params.get(v.as_str()).or_else(|| self.local_type(v.as_str()));
            if own_ty.is_some_and(|t| self.is_boxed_trait_type(t)) { return true; }
            let has_qualified_own_type = matches!(
                self.local_type(v.as_str()).map(Type::without_mut),
                Some(Type::Qualified(_, _))
            );
            let is_param = self.fn_current_params.contains_key(v.as_str());
            if (has_qualified_own_type || is_param) && self.arg_is_heap_var(value) {
                return true;
            }
        }
        if let ExprKind::Call(callee, _) = &value.kind {
            if let ExprKind::Var(fn_name) = &callee.kind {
                if let Some(ret_ty) = self.fn_return_types.get(fn_name.as_str()) {
                    // A bare trait return type is itself emitted as `Box<dyn Trait>`.
                    return match ret_ty.without_mut() {
                        Type::Qualified(_, OwnerQual::Owned) => true,
                        Type::Named(n) => self.trait_method_names.contains_key(n.as_str()),
                        _ => false,
                    };
                }
            }
        }
        false
    }

    /// A collection literal built where `ty` is expected (`let [mut T'actor] a = [T()]`, a return
    /// under `[mut T'actor]`, ...): every fresh element is wrapped in the lock constructor when
    /// the literal is emitted.
    pub(crate) fn register_elem_wrap_lits(&self, ty: &Type, v: &Expr) {
        let mut dty = ty.without_mut();
        while let Type::Qualified(inner, _) = dty { dty = inner.without_mut(); }
        let elem = match (dty, &v.kind) {
            (Type::Dict(_, vt), ExprKind::Dict(_)) => Some(&**vt),
            (Type::Array(et), ExprKind::Array(_)) => Some(&**et),
            (Type::Set(et), ExprKind::Set(_)) => Some(&**et),
            _ => None,
        };
        if elem.is_some_and(|e| matches!(e.without_mut(), Type::Qualified(_, OwnerQual::Actor))) {
            self.actor_elem_lits.borrow_mut().insert((v.line, v.col));
        }
        if let Some(e) = elem.filter(|e| Self::wraps_declared_elem(e)) {
            self.declared_lock_lits.borrow_mut().insert((v.line, v.col), e.without_mut().clone());
        }
    }

    pub(crate) fn emit_let_value(&self, declared_ty: Option<&Type>, value: &Expr) -> String {
        let out = self.emit_let_value_inner(declared_ty, value);
        self.coerce_int_value(declared_ty, value, out)
    }

    /// `let int k = xs.len()` / `let int j = some_uint`: Rust has no implicit `usize` → `isize`
    /// (or any other integer-to-integer) conversion, so cast a plain integer variable, field or
    /// `len()` read whose type differs from the declared integer type. Literals and anything
    /// already cast are left alone.
    pub(crate) fn coerce_int_value(&self, declared_ty: Option<&Type>, value: &Expr, out: String) -> String {
        let Some(t) = declared_ty else { return out };
        let t = t.without_mut();
        if !matches!(value.kind, ExprKind::Var(_) | ExprKind::Field(..))
            && !matches!(&value.kind, ExprKind::MethodCall(_, m, a) if m == "len" && a.is_empty())
        {
            return out;
        }
        let lt = match t {
            Type::Named(n) => normalize_type_name(n, self.use_rc_str()),
            Type::Qualified(..) | Type::Optional(_) => return out,
            other => self.emit_type(other),
        };
        if !is_integer_rust_type(&lt) { return out; }
        match self.compound_int_rust_type(value, Some(&out)) {
            Some(rt) if rt != lt => format!("(({}) as {})", out, lt),
            _ => out,
        }
    }

    fn emit_let_value_inner(&self, declared_ty: Option<&Type>, value: &Expr) -> String {
        if let Some(t) = declared_ty { self.register_elem_wrap_lits(t, value); }
        // `let q = coll[i]` over a managed-mode `'owned` element (a bare lock cell, not a shareable
        // handle): `q` is an independent copy of the held value, like the `Box<T>` clone of strict mode.
        if matches!(&value.kind, ExprKind::Index(..) | ExprKind::LabeledIndex(..)) {
            if let Some(r) = self.resolve_lock_field_ref(value) {
                if self.is_managed_owned_user(r.field_ty.without_mut()) {
                    return format!("{}.clone()", self.lock_field_read(&r));
                }
            }
        }
        // Implicit Arc::clone for auto-ref parameters assigned to an owned context.
        // e.g. `counter = c` where `c: Counter'actor` (emitted as &Arc<Mutex<Counter>>)
        // and `counter` expects an owned Arc<Mutex<Counter>>.
        // Note: T'actor/'shared/'guard params are now by-value (owned clones at call site).
        // The regular emit_let_value coercion paths below handle Rc::clone/Arc::clone correctly.
        // Strip a `Type::Mut` wrapper (the `mut Type`/bare-`mut` binding-keyword permission
        // marker — see its doc) before dispatching on shape: it carries no distinct Rust
        // representation of its own, so every arm below (Optional, Qualified/'owned+'new,
        // arc-qualified, etc.) needs to see straight through it exactly like `without_mut()`'s
        // own doc instructs every non-checker consumer to. Without this, `mut Counter'owned c
        // = Counter(0)` (declared_ty = `Mut(Qualified(Counter, Owned))`) never matched the
        // `q.is_owned_or_new()` arm below at all — it fell through to the generic fallback,
        // which emits the bare struct literal with no `Box::new(...)` wrap, producing a
        // `Counter` where `Box<Counter>` is required (E0308) despite the emitted type
        // annotation itself (via `emit_type`, which already calls `without_mut()`) being the
        // correct `Box<Counter>`. A plain `let Counter'owned c = ...` (no `Type::Mut` wrapper)
        // was never affected — only `mut`/`var mut` bindings were.
        let declared_ty = declared_ty.map(Type::without_mut);
        if self.config.is_gpu_target
            && !self.plain_kernel_let.get()
            && declared_ty.is_some_and(|t| t.gpu_resident_qual().is_some())
        {
            if matches!(&value.kind, ExprKind::Call(callee, _)
                if matches!(&callee.kind, ExprKind::Var(name)
                    if self.fn_returns_resident.contains_key(name.as_str())))
            {
                return self.emit_expr(value);
            }
            if self.expr_is_gpu_resident_field(value)
                || matches!(&value.kind, ExprKind::Var(v)
                    if !self.with_open_names.contains(v.as_str())
                        && (self.resident_call_vars.contains_key(v.as_str())
                            || self.current_fn_gpu_arg_param_names.contains(v.as_str())
                            || self.current_fn_gpu_borrow_param_names.contains(v.as_str())))
            {
                return clone_of_place(&self.emit_expr(value));
            }
            let inner = match declared_ty.unwrap() {
                Type::Qualified(inner, _) => inner.as_ref(),
                other => other,
            };
            return format!("BoringKernelArg::Host({})", self.emit_let_value(Some(inner), value));
        }
        // `let fixed16_16 x = 1.5` / `= 3`: an untyped literal takes the declared format.
        if let Some(fmt) = declared_ty.and_then(Self::fixed_fmt_of_type) {
            if let Some(lit) = self.emit_fixed_literal(value, &fmt) {
                return lit;
            }
        }
        if let Some(ty) = declared_ty {
            if let Some(code) = self.emit_fixed_collection_literal(ty, value) {
                return code;
            }
        }
        // A lowered view state's `Slot` cell handed to a slot-typed slot (`NameEditor(name = st.name)`,
        // a `bind` argument) is the cell itself, not the value `st.name` reads as elsewhere.
        if let Some(cell) = self.state_cell_for_slot_target(declared_ty, value) {
            return self.emit_let_value(declared_ty, &cell);
        }
        // Resolve named type aliases through non_fn_type_aliases before dispatching.
        // e.g. `use Pt as LPoint'` makes `Pt` an alias for `Box<LPoint>`;
        // when calling `describe(p)` where describe expects `Pt`, we must Box::new() the arg.
        let declared_ty = if let Some(Type::Named(n)) = declared_ty {
            self.non_fn_type_aliases.get(n.as_str()).or(declared_ty)
        } else {
            declared_ty
        };
        // Coerce [x, y] to Vec2 and [x, y, z] to Vec3 when declared type is Vec2 / Vec3
        if let Some(Type::Named(n)) = declared_ty {
            if (n == "Vec2" || n.ends_with("::Vec2")) && matches!(&value.kind, ExprKind::Array(elems) if elems.len() == 2) {
                if let ExprKind::Array(elems) = &value.kind {
                    let e0 = self.emit_expr(&elems[0]);
                    let e1 = self.emit_expr(&elems[1]);
                    return format!("Vec2::new(({}) as f32, ({}) as f32)", e0, e1);
                }
            }
            if (n == "Vec3" || n.ends_with("::Vec3")) && matches!(&value.kind, ExprKind::Array(elems) if elems.len() == 3) {
                if let ExprKind::Array(elems) = &value.kind {
                    let e0 = self.emit_expr(&elems[0]);
                    let e1 = self.emit_expr(&elems[1]);
                    let e2 = self.emit_expr(&elems[2]);
                    return format!("Vec3::new(({}) as f32, ({}) as f32, ({}) as f32)", e0, e1, e2);
                }
            }
        }
        // Fixed-size array: `[val for N]` or `[val; N]` with declared type `[T, N]` → `[val; N]`
        if let Some(Type::ArrayN(elem_ty, n)) = declared_ty {
            match &value.kind {
                ExprKind::ArrayFill { value: fill_val, .. } => {
                    let v = self.emit_let_value(Some(elem_ty), fill_val);
                    return format!("[{}; {}]", v, n);
                }
                ExprKind::Array(elems) => {
                    let es: Vec<String> = elems.iter().map(|e| self.emit_let_value(Some(elem_ty), e)).collect();
                    return format!("[{}]", es.join(", "));
                }
                _ => {}
            }
        }
        // `[T?]` array literal: `some` is implicit, so each element is wrapped (or `nil` →
        // `None`) against the optional element type, like a plain `let T? x = ...`.
        if let Some(Type::Array(elem_ty)) = declared_ty {
            if matches!(elem_ty.without_mut(), Type::Optional(_)) {
                if let ExprKind::Array(elems) = &value.kind {
                    let es: Vec<String> = elems.iter().map(|e| self.emit_let_value(Some(elem_ty), e)).collect();
                    return format!("vec![{}]", es.join(", "));
                }
            }
        }
        // `{T?}` set literal: same implicit `some` per element as `[T?]` above.
        if let Some(Type::Set(elem_ty)) = declared_ty {
            if matches!(elem_ty.without_mut(), Type::Optional(_)) {
                if let ExprKind::Set(elems) = &value.kind {
                    if !elems.is_empty() {
                        let es: Vec<String> = elems.iter().map(|e| self.emit_let_value(Some(elem_ty), e)).collect();
                        return format!("HashSet::from([{}])", es.join(", "));
                    }
                }
            }
        }
        // Context-aware DotIdent: `.Variant` with a known Named enum type → `EnumType::Variant`.
        // This ensures `.South` resolves to `Direction::South` (not a later enum with same variant).
        // Also handles qualified types (e.g. Direction'inline inferred by cross-fn propagation).
        if let ExprKind::DotIdent(variant) = &value.kind {
            if let Some(Type::Named(enum_type)) = declared_ty {
                let enum_rust = normalize_type_name(enum_type, self.use_rc_str());
                return format!("{}::{}", enum_rust, variant);
            }
            if let Some(Type::Qualified(inner, qual)) = declared_ty {
                if let Type::Named(enum_type) = inner.as_ref() {
                    let enum_rust = normalize_type_name(enum_type, self.use_rc_str());
                    if qual.is_owned_or_new() {
                        return format!("Box::new({}::{})", enum_rust, variant);
                    } else {
                        return format!("{}::{}", enum_rust, variant);
                    }
                }
            }
        }
        // Context-aware static method call: `.fromSecs(1)` with type hint `Duration`
        //   → `Duration::from_secs(1)`.
        // Pattern: Call(DotIdent(method), args) + declared_ty = Named(TypeName).
        // camel_to_snake applied so Boring `.fromSecs` → Rust `from_secs`.
        if let ExprKind::Call(callee, dot_args) = &value.kind {
            if let ExprKind::DotIdent(method) = &callee.kind {
                if let Some(Type::Named(type_name)) = declared_ty {
                    let rust_type = normalize_type_name(type_name, self.use_rc_str());
                    let rust_method = camel_to_snake(method);
                    let vals: Vec<String> = dot_args.iter()
                        .map(|a| self.emit_expr(&a.value))
                        .collect();
                    return format!("{}::{}({})", rust_type, rust_method, vals.join(", "));
                }
            }
        }
        let is_nil = matches!(value.kind, ExprKind::Nil);
        // A Cast to a numeric type (or directly to Optional) already returns Option<T>
        let is_option_cast = matches!(&value.kind, ExprKind::Cast(_, ty)
            if matches!(ty, Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64
                | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128
                | Type::Named(_) | Type::Optional(_)));
        match declared_ty {
            Some(Type::Optional(inner)) if !is_nil => self.emit_let_value_optional(inner, value, is_option_cast),
            Some(t) if Self::is_str_ref_type(t) => {
                // str param (&str): literals are already &str; variables need &* to
                // coerce Arc<str> → &String → &str via Rust deref coercions.
                match &value.kind {
                    ExprKind::Str(_) => self.emit_expr(value),
                    _ => format!("&*{}", self.emit_expr(value)),
                }
            }
            // [string] / [str] param: coerce each array element to Arc<str>.
            Some(Type::Array(elem_ty)) if Self::is_string_type(elem_ty) || Self::is_str_ref_type(elem_ty) => {
                match &value.kind {
                    ExprKind::Array(elems) => {
                        let es: Vec<String> = elems.iter()
                            .map(|e| self.emit_let_value(Some(elem_ty), e))
                            .collect();
                        format!("vec![{}]", es.join(", "))
                    }
                    ExprKind::Var(v) if self.is_borrowed_collection_param(v)
                        || self.bare_self_field_collection_needs_clone(v)
                        || (self.is_owned_collection_local(v) && !self.is_last_use_move(value)) => {
                        format!("{}.clone()", self.emit_expr(value))
                    }
                    // `m.names` of a local/param struct: a plain read is a partial move out of it
                    // (E0507 when `m` is a borrowed loop element).
                    ExprKind::Field(obj, _) if matches!(&obj.kind, ExprKind::Var(ov) if ov != "self")
                        && self.field_read_needs_clone(value) => {
                        let s = self.emit_expr(value);
                        if s.ends_with(".clone()") { s } else { format!("{}.clone()", s) }
                    }
                    _ => self.emit_expr(value),
                }
            }
            // `[Trait'shared]`: each element is aliased or wrapped into the shared pointer.
            Some(Type::Array(elem_ty)) if matches!(elem_ty.without_mut(),
                Type::Qualified(i, OwnerQual::Shared) if matches!(i.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str()))) => {
                match &value.kind {
                    ExprKind::Array(elems) => {
                        let es: Vec<String> = elems.iter()
                            .map(|e| self.emit_let_value(Some(elem_ty.without_mut()), e))
                            .collect();
                        format!("vec![{}]", es.join(", "))
                    }
                    ExprKind::Var(v) if self.bare_self_field_collection_needs_clone(v) => {
                        format!("{}.clone()", self.emit_expr(value))
                    }
                    // A lent array parameter (`&Vec<Arc<dyn T>>`) in owned position: the shared
                    // pointers are `Clone`, so copy it out instead of returning the reference.
                    ExprKind::Var(v) if self.fn_current_params.contains_key(v.as_str())
                        && (matches!(self.inferred_qualifiers.get(v.as_str()), Some(OwnerQual::Borrow | OwnerQual::BorrowMut))
                            || matches!(self.fn_current_params.get(v.as_str()),
                                Some(Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut)))) => {
                        format!("{}.clone()", self.emit_expr(value))
                    }
                    _ => self.emit_expr(value),
                }
            }
            // [Trait] (dynamic dispatch): box each element into `Box<dyn Trait>` so the
            // literal matches the `Vec<Box<dyn Trait>>` type `emit_type` already produces
            // for the declared local/field/param — see docs/book.md "Traits as types".
            Some(Type::Array(elem_ty)) if matches!(elem_ty.without_mut(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())) => {
                let trait_name = match elem_ty.without_mut() {
                    Type::Named(n) => n.as_str(),
                    _ => unreachable!(),
                };
                match &value.kind {
                    ExprKind::Array(elems) => {
                        let es: Vec<String> = elems.iter()
                            .map(|e| self.box_if_trait_typed(e, trait_name))
                            .collect();
                        format!("vec![{}]", es.join(", "))
                    }
                    _ => self.emit_expr(value),
                }
            }
            // Bare trait-typed slot (dynamic dispatch): `Box<dyn Trait>` — box the
            // constructed value unless it's already known to be trait-boxed (e.g. a
            // variable that is itself declared with this trait type).
            Some(Type::Named(n)) if self.trait_method_names.contains_key(n.as_str()) => {
                self.box_if_trait_typed(value, n.as_str())
            }
            // {string} Set field: emit typed HashSet::new() for empty set literals.
            Some(Type::Dict(..)) => {
                // Empty set literal `{}` parsed as ExprKind::Set — coerce to HashMap::new().
                match &value.kind {
                    ExprKind::Set(elems) if elems.is_empty() => "HashMap::new()".to_string(),
                    _ => self.emit_expr_owned(value),
                }
            }
            Some(Type::Set(elem_ty)) if Self::is_string_type(elem_ty) || Self::is_str_ref_type(elem_ty) => {
                match &value.kind {
                    ExprKind::Set(elems) if elems.is_empty() => "HashSet::<Arc<str>>::new()".to_string(),
                    ExprKind::Var(v) if self.is_owned_collection_local(v) && !self.is_last_use_move(value) => format!("{}.clone()", self.emit_expr(value)),
                    _ => self.emit_expr(value),
                }
            }
            // Empty `{}` for any other declared element type (user struct, qualified, ...):
            // take the element type from the declaration instead of defaulting to `isize`.
            Some(Type::Set(elem_ty)) if matches!(&value.kind, ExprKind::Set(e) if e.is_empty()) => {
                format!("HashSet::<{}>::new()", self.emit_type(elem_ty))
            }
            // T'borrow (e.g. Task& or MyStruct&): pass by reference.
            Some(Type::Qualified(_, OwnerQual::Borrow)) => {
                let s = self.emit_expr(value);
                if s.starts_with('&') { s } else { format!("&{}", s) }
            }
            // T&shared (e.g. OCounter&shared) → &Arc<T> (multi) or &Rc<T> (single): pass reference.
            Some(Type::Qualified(_, OwnerQual::BorrowShared)) => {
                // Use the raw variable name (not .clone()) so the borrow is valid.
                if let ExprKind::Var(v) = &value.kind {
                    format!("&{}", v)
                } else {
                    let s = self.emit_expr(value);
                    if s.starts_with('&') { s } else { format!("&{}", s) }
                }
            }
            // 'actor / 'guard / task variants: callee receives &Arc<Mutex<T>> / &Arc<RwLock<T>>.
            // Three cases for the arg variable v:
            //   1. Owned Arc local (in var_mutex_types / var_rwlock_types, NOT a param) → &v
            //   2. &Arc param being forwarded (inferred as actor, or explicit actor param) → v
            //   3. Plain non-actor value → wrap in Arc::new(Mutex::new(v)) and borrow: &Arc::new(...)
            // A lock-handle struct field (`svc.stats`, `self.stats`, explicit or inferred): it already is
            // the `Arc<Mutex<T>>` the callee wants — lend it, never re-wrap it.
            Some(Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask))
                if self.expr_reads_qualified_field(value, &self.struct_mutex_fields)
                    || self.expr_reads_qualified_field(value, &self.struct_mutex_task_fields) =>
            {
                let h = self.emit_expr(value);
                let h = h.strip_suffix(".clone()").unwrap_or(&h);
                format!("&{}", h)
            }
            // A field/element/call that is already a lock handle of the parameter's flavour: lend it.
            Some(Type::Qualified(_, q @ (OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask)))
                if matches!(&value.kind, ExprKind::Field(..) | ExprKind::Index(..) | ExprKind::Call(..))
                    && self.lock_handle_place(value, matches!(q, OwnerQual::ActorTask | OwnerQual::GuardTask),
                                              matches!(q, OwnerQual::Guard | OwnerQual::GuardTask)).is_some() =>
            {
                let (place, _) = self.lock_handle_place(value, matches!(q, OwnerQual::ActorTask | OwnerQual::GuardTask),
                                                        matches!(q, OwnerQual::Guard | OwnerQual::GuardTask)).unwrap();
                format!("&{}", place)
            }
            Some(Type::Qualified(_, OwnerQual::Actor)) => {
                if let ExprKind::Var(v) = &value.kind {
                    let is_owned_actor = self.is_mutex_local(v.as_str())
                        && !self.fn_current_params.contains_key(v.as_str());
                    let is_borrowed_actor = self.is_mutex_local(v.as_str())
                        && self.fn_current_params.contains_key(v.as_str())
                        || matches!(self.inferred_qualifiers.get(v.as_str()), Some(crate::ast::OwnerQual::Actor | crate::ast::OwnerQual::ActorTask));
                    if is_owned_actor { format!("&{}", v) }
                    else if is_borrowed_actor { v.to_string() }
                    else { let inner = self.emit_expr(value); format!("&{}", self.emit_actor_new(&inner)) }
                } else if let ExprKind::MethodCall(recv, method, _) = &value.kind {
                    // `actor_var.clone()` already produces Arc<Mutex<T>> — don't double-wrap.
                    if method == "clone" {
                        if let ExprKind::Var(v) = &recv.kind {
                            if self.is_mutex_local(v.as_str()) {
                                return format!("{}.clone()", v);
                            }
                        }
                    }
                    let inner = self.emit_expr(value);
                    format!("&{}", self.emit_actor_new(&inner))
                } else {
                    let inner = self.emit_expr(value);
                    if inner.starts_with('&') {
                        inner
                    } else if inner.starts_with("Arc::") || inner.starts_with("Rc::") {
                        // Already an owned Arc/Rc (e.g. field access on actor or Arc::clone call)
                        // — just borrow it, don't double-wrap.
                        format!("&{}", inner)
                    } else {
                        format!("&{}", self.emit_actor_new(&inner))
                    }
                }
            }
            Some(Type::Qualified(_, OwnerQual::ActorTask)) => {
                if let ExprKind::Var(v) = &value.kind {
                    let is_owned = self.var_mutex_task_types.contains(v.as_str())
                        && !self.fn_current_params.contains_key(v.as_str());
                    let is_borrowed = self.var_mutex_task_types.contains(v.as_str())
                        && self.fn_current_params.contains_key(v.as_str())
                        || matches!(self.inferred_qualifiers.get(v.as_str()), Some(crate::ast::OwnerQual::Actor | crate::ast::OwnerQual::ActorTask));
                    if is_owned { format!("&{}", v) }
                    else if is_borrowed { v.to_string() }
                    else { let inner = self.emit_expr(value); format!("&{}", self.emit_actor_task_new(&inner)) }
                } else {
                    let inner = self.emit_expr(value);
                    if inner.starts_with('&') { inner } else { format!("&{}", self.emit_actor_task_new(&inner)) }
                }
            }
            Some(Type::Qualified(_, OwnerQual::Guard)) => {
                if let ExprKind::Var(v) = &value.kind {
                    let is_owned = self.is_rwlock_local(v.as_str())
                        && !self.fn_current_params.contains_key(v.as_str());
                    let is_borrowed = self.is_rwlock_local(v.as_str())
                        && self.fn_current_params.contains_key(v.as_str())
                        || matches!(self.inferred_qualifiers.get(v.as_str()), Some(crate::ast::OwnerQual::Guard | crate::ast::OwnerQual::GuardTask));
                    if is_owned { format!("&{}", v) }
                    else if is_borrowed { v.to_string() }
                    else { let inner = self.emit_expr(value); format!("&{}", self.emit_guard_new(&inner)) }
                } else {
                    let inner = self.emit_expr(value);
                    if inner.starts_with('&') { inner } else { format!("&{}", self.emit_guard_new(&inner)) }
                }
            }
            Some(Type::Qualified(_, OwnerQual::GuardTask)) => {
                if let ExprKind::Var(v) = &value.kind {
                    let is_owned = self.var_rwlock_task_types.contains(v.as_str())
                        && !self.fn_current_params.contains_key(v.as_str());
                    let is_borrowed = self.var_rwlock_task_types.contains(v.as_str())
                        && self.fn_current_params.contains_key(v.as_str())
                        || matches!(self.inferred_qualifiers.get(v.as_str()), Some(crate::ast::OwnerQual::Guard | crate::ast::OwnerQual::GuardTask));
                    if is_owned { format!("&{}", v) }
                    else if is_borrowed { v.to_string() }
                    else { let inner = self.emit_expr(value); format!("&{}", self.emit_guard_task_new(&inner)) }
                } else {
                    let inner = self.emit_expr(value);
                    if inner.starts_with('&') { inner } else { format!("&{}", self.emit_guard_task_new(&inner)) }
                }
            }
            // T& mutable borrow (var T&): pass &mut reference.
            Some(Type::Qualified(_, OwnerQual::BorrowMut)) => {
                if let ExprKind::Var(v) = &value.kind {
                    format!("&mut {}", v)
                } else {
                    let s = self.emit_expr(value);
                    if s.starts_with("&mut ") { s } else { format!("&mut {}", s) }
                }
            }
            Some(t) if Self::is_string_type(t) => {
                let s = self.emit_expr_owned(value);
                // emit_expr_owned may return &str for index/method results not handled specially.
                // Ensure the result is Rc/Arc<str>; if not, wrap with Rc/Arc::<str>::from(x.to_string()).
                // (A promoted top-level string constant under `use_rc_str()` already comes back
                // from `emit_expr_owned` as a fresh `Rc::<str>::from(&**NAME)` -- see that
                // function's `global_string_const_names` arm -- so it's caught by the
                // `starts_with("Rc::")` check above and never reaches the plain-`.clone()`
                // branch below, which would otherwise leave a mismatched `Arc<str>` where this
                // call site's `Rc<str>` is expected.)
                if s.starts_with("Arc::") || s.starts_with("Rc::") {
                    s
                } else if matches!(&value.kind,
                    ExprKind::Var(v) if self.arc_vars.contains(v.as_str())
                        || self.string_arc_vars.contains(v.as_str()))
                {
                    // Known Rc/Arc<str> variable — clone the pointer efficiently
                    format!("{}.clone()", s)
                } else {
                    self.str_from_expr(&format!("{}.to_string()", s))
                }
            }
            // `Trait'shared` (`Arc<dyn Trait>`): a value that is already a shared trait object
            // (a `Trait'shared` local/param/field/element) is aliased, never wrapped again; a
            // concrete implementor is wrapped into the pointer (the unsized coercion happens at
            // the `Arc::new(..)` site).
            Some(t @ Type::Qualified(inner_ty, OwnerQual::Shared))
                if matches!(inner_ty.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str()))
                    && (self.expr_is_shared_trait_object(value) || self.expr_is_inferred_shared_local(value)) =>
            {
                let inner = self.emit_expr(value);
                let ptr = match self.config.threading {
                    crate::transpiler::ThreadingMode::Single => "Rc",
                    _ => "Arc",
                };
                let aliased = if matches!(&value.kind, ExprKind::Var(_) | ExprKind::Field(..) | ExprKind::Index(..))
                    && !inner.ends_with(".clone()") && !inner.starts_with(&format!("{ptr}::clone("))
                {
                    format!("{ptr}::clone(&{inner})")
                } else {
                    inner
                };
                if self.expr_is_inferred_shared_local(value) {
                    // A concrete `'shared` local (`Rc<Impl>`): unsize it into the trait object.
                    format!("({aliased} as {})", self.emit_type(t))
                } else {
                    aliased
                }
            }
            // `Trait'shared` slot fed by a by-value bare/`'owned` trait binding (`Box<dyn Trait>`):
            // `Arc::from(boxed)` converts the box without re-wrapping or cloning it.
            Some(Type::Qualified(inner_ty, OwnerQual::Shared))
                if matches!(inner_ty.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str()))
                    && matches!(&value.kind, ExprKind::Var(v)
                        if self.fn_current_params.get(v.as_str()).or_else(|| self.local_type(v.as_str()))
                            .is_some_and(|t| self.is_boxed_trait_type(t))) =>
            {
                let ptr = match self.config.threading {
                    crate::transpiler::ThreadingMode::Single => "Rc",
                    _ => "Arc",
                };
                format!("{ptr}::from({})", self.emit_expr(value))
            }
            // T'shared → Arc<T> (multi) or Rc<T> (single): wrap accordingly.
            // 'inline source: wrap with .clone() to avoid moving the original binding.
            // 'owned source (Box<T>): dereference with * to move out of the box before wrapping.
            Some(Type::Qualified(trait_inner, OwnerQual::Shared)) => {
                let inner = self.emit_expr(value);
                let is_heap = self.arg_is_heap_var(value);
                let trait_coerce = if let Type::Named(tn) = trait_inner.as_ref() {
                    if self.trait_method_names.contains_key(tn.as_str()) && !self.expr_is_shared_trait_object(value) {
                        let ptr = match self.config.threading {
                            crate::transpiler::ThreadingMode::Single => "Rc",
                            crate::transpiler::ThreadingMode::Multi => "Arc",
                        };
                        Some(format!("{}<dyn {}>", ptr, normalize_type_name(tn, self.use_rc_str())))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let wrap_trait = |expr: String| -> String {
                    if let Some(ref tty) = trait_coerce {
                        format!("({} as {})", expr, tty)
                    } else {
                        expr
                    }
                };
                // A bare (unannotated) local assigned from a call to a `'shared`-returning
                // function (`let s = makeShared()`, no `Counter'shared` annotation) never
                // gets `s` recorded into `var_types`/`arc_vars`/`rc_vars` — those are only
                // ever populated from an EXPLICIT `'shared` annotation or a bare struct-
                // constructor RHS (see `compute_let_ty_and_value`'s "Priority 5" doc), never
                // from a plain function-call RHS. `infer_qualifiers.rs`'s candidate-narrowing
                // pass DOES correctly resolve such a local's `inferred_qualifiers` entry to
                // `Shared` (the same call-site-demand signal that already lets the
                // `'actor`/`'guard` arms below check `inferred_qualifiers` for exactly this
                // reason) — this arm just never consulted it, so `s` looked like a fresh,
                // un-shared value here and got wrapped a second time
                // (`Arc::new(s.clone())` on top of `s`'s own already-`Arc<Counter>`
                // representation) — a confirmed E0308 at the call site. Checking it here
                // too closes that gap the same way the other qualified arms already do.
                let is_inferred_shared = matches!(&value.kind, ExprKind::Var(v)
                    if matches!(self.inferred_qualifiers.get(v.as_str()), Some(OwnerQual::Shared)));
                // An `'actor` local handed to a `'shared` parameter (e.g. one local passed to a
                // `'many` parameter that resolved `'shared` and to another that resolved `'actor`):
                // the callee gets an immutable snapshot of the value under the lock.
                if let ExprKind::Var(v) = &value.kind {
                    if self.is_mutex_local(v.as_str()) && !self.fn_current_params.contains_key(v.as_str()) {
                        return wrap_trait(match self.config.threading {
                            crate::transpiler::ThreadingMode::Single => format!("Rc::new({v}.borrow().clone())"),
                            crate::transpiler::ThreadingMode::Multi => format!("Arc::new({v}.lock().unwrap().clone())"),
                        });
                    }
                }
                let shared_expr = match self.config.threading {
                    crate::transpiler::ThreadingMode::Single => {
                        let already_rc_expr = inner.starts_with("Rc::new(") || inner.starts_with("Rc::clone(")
                            || Self::do_block_tail_is_shared_pointer(value, &inner);
                        let is_existing_shared_var = matches!(&value.kind, ExprKind::Var(v)
                                if matches!(self.fn_current_params.get(v.as_str()).or_else(|| self.local_type(v.as_str())),
                                    Some(Type::Qualified(_, OwnerQual::Shared))));
                        if already_rc_expr {
                            inner
                        } else if is_existing_shared_var || is_inferred_shared
                            || matches!(&value.kind, ExprKind::Var(v) if self.rc_vars.contains(v.as_str())) {
                            format!("Rc::clone(&{})", inner)
                        } else if is_heap {
                            format!("Rc::new(*{})", inner)
                        } else if matches!(&value.kind, ExprKind::Var(_)) {
                            format!("Rc::new({}.clone())", inner)
                        } else {
                            format!("Rc::new({})", inner)
                        }
                    }
                    crate::transpiler::ThreadingMode::Multi => {
                        if inner.starts_with("Arc::new(") || inner.starts_with("Arc::clone(")
                            || Self::do_block_tail_is_shared_pointer(value, &inner)
                        {
                            return inner;
                        }
                        let is_existing_arc = matches!(&value.kind, ExprKind::Var(v)
                            if self.arc_vars.contains(v.as_str())
                                || matches!(self.fn_current_params.get(v.as_str()).or_else(|| self.local_type(v.as_str())),
                                    Some(Type::Qualified(_, OwnerQual::Shared))));
                        if is_existing_arc || is_inferred_shared {
                            format!("Arc::clone(&{})", inner)
                        } else if is_heap {
                            format!("Arc::new(*{})", inner)
                        } else if matches!(&value.kind, ExprKind::Var(_)) {
                            format!("Arc::new({}.clone())", inner)
                        } else {
                            format!("Arc::new({})", inner)
                        }
                    }
                };
                wrap_trait(shared_expr)
            }
            // T'weak → Weak<T>: downgrade from Rc or Arc, unless already Weak.
            Some(t) if Self::is_weak_qualified(t) => {
                let inner = self.emit_expr(value);
                // Don't double-downgrade a variable already declared as T'weak.
                if self.weak_vars.contains(inner.as_str())
                    || inner.starts_with("Rc::downgrade(")
                    || inner.starts_with("Arc::downgrade(")
                {
                    return inner;
                }
                // Use Arc::downgrade only in multi-thread mode for compound-weak types,
                // or when the RHS variable is known to be an Arc.
                // In single-thread mode, `T'shared` uses Rc, so all weak refs use Rc::downgrade.
                let use_arc = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi)
                    && (Self::is_arc_weak(t) || self.arc_vars.contains(inner.as_str()));
                if use_arc {
                    format!("Arc::downgrade(&{})", inner)
                } else {
                    format!("Rc::downgrade(&{})", inner)
                }
            }
            // T'task / T'actor → Arc<T> (or Arc<Mutex<T>> for actor, Rc<RefCell<T>> in single).
            // 'inline source: wrap contents with .clone().
            // 'owned source (Box<T>): dereference with * to move out of the box before wrapping.
            Some(t) if Self::is_arc_qualified(t) => self.emit_let_value_arc_qualified(t, value),
            // Tuple type: coerce each element to its declared slot type.
            // `let (int, string) t = (0, "hello")` → `let t: (i64, Arc<str>) = (0, Arc::from("hello".to_string()))`
            Some(Type::Tuple(elem_tys)) => {
                if let ExprKind::Tuple(elems) = &value.kind {
                    let parts: Vec<String> = elems.iter().enumerate().map(|(i, e)| {
                        let slot_ty = elem_tys.get(i);
                        // A lock-handle field in a slot declared with the same handle flavour is
                        // the shared handle the declaration asked for, not a copy of its value.
                        if let Some((guard, task)) = slot_ty.and_then(Self::lock_flavour) {
                            if let Some(h) = self.existing_lock_handle(e, task, guard) { return h; }
                        }
                        let v = self.emit_let_value(slot_ty, e);
                        // A lock-handle slot owns its handle: the call-argument form `&Arc::new(..)`
                        // `emit_let_value` produces for it is not an owned tuple member.
                        if slot_ty.and_then(Self::lock_flavour).is_some() {
                            if let Some(owned) = v.strip_prefix("&Arc::new(").map(|r| format!("Arc::new({r}"))
                                .or_else(|| v.strip_prefix("&Rc::new(").map(|r| format!("Rc::new({r}"))) { return owned; }
                        }
                        v
                    }).collect();
                    format!("({})", parts.join(", "))
                } else {
                    self.emit_expr(value)
                }
            }
            // T'owned (Box<T> in strict, Arc<Mutex<T>>/RefCell<T> in managed) or T'new: wrap accordingly.
            // `already_owned` catches a source expression whose *own* representation is
            // already boxed (an 'owned/'new-typed variable or param, or a call to a fn
            // that already returns one) — see `expr_already_owned_repr`'s doc for why
            // wrapping that again would double-box it instead of just moving it.
            Some(ty @ Type::Qualified(_, q)) if q.is_owned_or_new() => {
                let inner = self.emit_expr(value);
                let already_owned = self.expr_already_owned_repr(value);
                if self.is_managed_owned_user(ty) {
                    // A managed `'owned` *variable* passed/assigned to another `'owned` slot is an
                    // independent copy (strict mode: `Box<T>` clone), never a shared handle: copy the
                    // value out of its lock — through the held `__x_mg` guard when there is one, so the
                    // callee re-locking the same Mutex can't deadlock — into a fresh wrapper.
                    if already_owned {
                        if let Some(copy) = self.managed_owned_var_copy(value) {
                            return copy;
                        }
                    }
                    if already_owned
                        || inner.starts_with("Arc::new(std::sync::Mutex::new(")
                        || inner.starts_with("RefCell::new(")
                    {
                        inner
                    } else {
                        self.wrap_managed(&inner)
                    }
                } else if already_owned || inner.starts_with("Box::new(") {
                    inner
                } else {
                    format!("Box::new({})", inner)
                }
            }
            _ => self.emit_let_value_fallback(declared_ty, value),
        }
    }

    /// Coerce a value specifically for a stored struct field. Resident-qualified fields have
    /// a different Rust representation from same-qualified locals, so this must not live in
    /// the general `emit_let_value` path.
    pub(crate) fn emit_struct_field_value(&self, field_ty: Option<&Type>, value: &Expr) -> String {
        let field_ty = field_ty.map(Type::without_mut);
        if let Some(fnty) = field_ty.and_then(|t| self.resolve_fn_field_type(t)) {
            return self.emit_fn_field_value(&fnty, value);
        }
        if let Some(fnty) = field_ty.and_then(|t| self.resolve_opt_fn_field_type(t)) {
            return self.emit_opt_fn_field_value(&fnty, value);
        }
        if let Some((key, fnty)) = field_ty.and_then(|t| self.resolve_fn_coll_field_type(t)) {
            return self.emit_fn_coll_field_value(key.as_ref(), &fnty, value);
        }
        if self.config.is_gpu_target
            && field_ty.is_some_and(|t| t.gpu_resident_qual().is_some())
        {
            if matches!(&value.kind, ExprKind::Call(callee, _)
                if matches!(&callee.kind, ExprKind::Var(name)
                    if self.fn_returns_resident.contains_key(name.as_str())))
            {
                return self.emit_expr(value);
            }
            if self.expr_is_gpu_resident_field(value)
                || matches!(&value.kind, ExprKind::Var(v)
                    if !self.with_open_names.contains(v.as_str())
                        && (self.resident_call_vars.contains_key(v.as_str())
                            || self.current_fn_gpu_arg_param_names.contains(v.as_str())
                            || self.current_fn_gpu_borrow_param_names.contains(v.as_str())))
            {
                return clone_of_place(&self.emit_expr(value));
            }
            let inner = match field_ty.unwrap() {
                Type::Qualified(inner, _) => inner.as_ref(),
                other => other,
            };
            return format!("BoringKernelArg::Host({})", self.emit_let_value(Some(inner), value));
        }
        self.emit_let_value(field_ty, value)
    }

    /// Fallback for `let`/`var` bindings whose declared type didn't match any of the
    /// ownership-qualifier cases above (plain structs, enums, primitives, borrowed
    /// collection params): auto-clones `'shared`/`'actor`/`'guard` vars (Rc/Arc refcount
    /// bump, not a deep copy), struct/enum vars, borrowed collection params, and string
    /// struct fields — everywhere else Rust would otherwise move out from under the binding.
    fn emit_let_value_fallback(&self, declared_ty: Option<&Type>, value: &Expr) -> String {
        if self.config.is_gpu_target
            && declared_ty.is_none_or(|t| t.without_mut().gpu_resident_qual().is_none())
        {
            if let Some(materialized) = self.try_materialize_resident_expr(value) {
                return materialized;
            }
        }
        let s = self.emit_expr(value);
        let declared_f16 = declared_ty.is_some_and(|ty|
            matches!(ty.without_mut(), Type::Float16)
                || matches!(ty.without_mut(), Type::Named(n) if matches!(n.as_str(), "float16" | "f16")));
        if declared_f16 {
            let value_f16 = self.resolve_expr_type(value).is_some_and(|ty|
                matches!(ty.without_mut(), Type::Float16)
                    || matches!(ty.without_mut(), Type::Named(n) if matches!(n.as_str(), "float16" | "f16")))
                || self.infer_float_width(value) == Some("f16");
            return if value_f16 { s } else { format!("half::f16::from_f64(({}) as f64)", s) };
        }
        // Implicit clone for 'shared / 'actor / 'guard: cloning an Rc/Arc is just a
        // refcount increment, not a deep copy — assignment is always an alias.
        // 'inline and 'owned are owned types; move is the default there.
        if let ExprKind::Var(v) = &value.kind {
            if self.arc_vars.contains(v.as_str()) && !s.ends_with(".clone()") {
                return if self.rc_vars.contains(v.as_str()) {
                    format!("Rc::clone(&{})", v)
                } else {
                    format!("Arc::clone(&{})", v)
                };
            }
        }
        // If the value is a variable that holds a struct (non-Arc) type, clone it
        // to avoid a move. In Boring, assignment always copies; Rust structs need .clone().
        // Exception: `var` params are `&mut T` — don't clone, pass the reference directly.
        if let ExprKind::Var(v) = &value.kind {
            if self.is_struct_local(v)
                && !self.arc_vars.contains(v.as_str())
                && !self.is_mutex_local(v.as_str())
                && !self.var_primitive_params.contains(v.as_str())
                && !s.ends_with(".clone()")
                && !self.is_last_use_move(value)
            {
                return format!("{}.clone()", s);
            }
            // Strings are immutable shared values: `var a = b` must not move `b`.
            if (self.string_vars.contains(v.as_str()) || self.string_arc_vars.contains(v.as_str()))
                && !s.ends_with(".clone()")
            {
                return format!("{}.clone()", s);
            }
            // If the param type is a user-defined enum, clone to avoid moves.
            // Enum values are Clone but not Copy; re-use in loops requires cloning.
            if let Some(Type::Named(type_name)) = declared_ty {
                let is_user_enum = self.enum_variant_fields.keys()
                    .any(|k| k.starts_with(&format!("{}::", type_name)));
                if is_user_enum && !s.ends_with(".clone()") && !self.is_last_use_move(value) {
                    return format!("{}.clone()", s);
                }
            }
            // Auto-ref array/dict/set param (bare [T]/{K=V}/{T} inferred to &Vec<T>/
            // &HashMap<K,V>/&HashSet<T>): assigning it to a fresh local needs a deep
            // clone, same reasoning as the struct case above — otherwise Rust infers
            // the local's type as the reference itself, and any later mutation
            // (`.push()`, index-assign, etc.) fails to borrow it as mutable.
            if self.is_borrowed_collection_param(v) && !s.ends_with(".clone()") {
                return format!("{}.clone()", s);
            }
            // Bare implicit-self collection field read by value (`return items`): clone.
            if self.bare_self_field_collection_needs_clone(v) && !s.ends_with(".clone()") {
                return format!("{}.clone()", s);
            }
            // Local `[T]`/`{K=V}`/`{T}` (any of `let`/`var`/`mut`/`var mut`) read by value:
            // clone, same as the dict arm of `emit_let_value` — otherwise `Holder(xs)` /
            // `Wrapper.List(xs)` moves it and a later use fails rustc (E0382).
            if self.is_owned_collection_local(v) && !s.ends_with(".clone()") && !self.is_last_use_move(value) {
                return format!("{}.clone()", s);
            }
        }
        // A field read of a local/param struct (`h.xs`, `o.inner`, `o.name`) by value would be a
        // partial move out of the struct in Rust — clone every non-`Copy` field type (string,
        // collection, user struct/enum), so the struct stays usable (value semantics).
        if let ExprKind::Field(obj, _) = &value.kind {
            if let ExprKind::Var(obj_var) = &obj.kind {
                if obj_var != "self" && !s.ends_with(".clone()") && self.field_read_needs_clone(value) {
                    return format!("{}.clone()", s);
                }
            }
        }
        s
    }

    pub(crate) fn emit_let_destructure(&mut self, s: &LetDestructureStmt) {
        // `let (a, b) = (x, y)` / `= t` (t bound to a tuple literal): remember each
        // slot's initializer so literal folding can recover a fixed-point format.
        {
            let elems = match &s.value.kind {
                ExprKind::Tuple(es) => Some(es.clone()),
                ExprKind::Var(v) => match self.local_init_expr(v.as_str()).map(|e| &e.kind) {
                    Some(ExprKind::Tuple(es)) => Some(es.clone()),
                    _ => None,
                },
                _ => None,
            };
            if let Some(es) = elems.filter(|es| es.len() == s.bindings.len()) {
                for (b, init) in s.bindings.iter().zip(es) {
                    if b.name != "_" { self.var_init_exprs.insert(b.name.clone(), init); }
                }
            }
        }
        // Track all bound names as known locals, and each slot's own
        // content-mutation permission — independent per-slot, may differ from
        // the statement's overall `binding` (docs/book.md).
        for b in &s.bindings {
            if b.name != "_" {
                self.known_local_vars.insert(b.name.clone());
                if crate::ast::binding_grants_mut(&b.binding, b.var_mut, b.ty.as_ref()) {
                    self.content_mutable_local_vars.insert(b.name.clone());
                } else {
                    self.content_mutable_local_vars.remove(&b.name);
                }
                self.mut_checked_local_vars.insert(b.name.clone());
            }
        }
        // Interprocedural GPU residency, tuple case (mirrors
        // `emit_kernel::try_emit_gpu_resident_call_let` for the single-value case):
        // when `s.value` calls a `fn_returns_resident_tuple` function, its Rust
        // signature returns e.g. `(BoringKernelArg<f64>, Vec<f64>, Vec<f64>)` regardless
        // of what this call site wants — handle that before any of the ordinary
        // destructure logic below (channel/oneshot/broadcast detection etc. all
        // assume a plain value and would mis-handle a `BoringKernelArg<T>` element).
        if let ExprKind::Call(callee, _) = &s.value.kind {
            if let ExprKind::Var(fn_name) = &callee.kind {
                if let Some(flags) = self.fn_returns_resident_tuple.get(fn_name.as_str()).cloned() {
                    self.emit_resident_tuple_destructure(s, &flags);
                    return;
                }
            }
        }
        // `let [a, b] = join [f1, f2]` — parallel JoinHandle await
        if let ExprKind::JoinAll(handles) = &s.value.kind {
            let n = handles.len();
            // Emit: let (__jh0, __jh1, ...) = tokio::join!(f1, f2, ...);
            let tmp_vars: Vec<String> = (0..n).map(|i| format!("__jh{}", i)).collect();
            let handle_exprs: Vec<String> = handles.iter().map(|e| self.emit_expr(e)).collect();
            self.line(&format!("let ({}) = tokio::join!({});",
                tmp_vars.join(", "),
                handle_exprs.join(", ")));
            // Emit: let a = __jh0.unwrap(); let b = __jh1.unwrap();
            // Note: tokio::join! already resolves the futures — results are Result<T, JoinError>,
            // NOT JoinHandles — so no extra `.await` needed here.
            let unwrap_or_q = if self.in_throws || self.in_try_body { "?" } else { ".unwrap()" };
            for (i, binding) in s.bindings.iter().enumerate() {
                if binding.name == "_" { continue; }
                let tmp = &tmp_vars[i];
                let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
                // A `task … throws` handle's join result is `Result<Result<T, E>, JoinError>`:
                // the inner `Result` must be propagated (`?`) or unwrapped like `.value`.
                let is_throws_handle = matches!(&handles[i].kind, ExprKind::Var(v)
                    if self.throws_join_handle_vars.contains(v.as_str()));
                if is_throws_handle {
                    let tail = if self.in_throws || self.in_try_body { "?" } else { ".expect(\"unhandled task error\")" };
                    self.line(&format!("{} {} = {}.expect(\"task panicked\"){};", kw, binding.name, tmp, tail));
                    continue;
                }
                self.line(&format!("{} {} = {}{};", kw, binding.name, tmp, unwrap_or_q));
            }
            return;
        }
        // Detect `let tx, rx = channel<T>(n)` or `let T tx, rx = channel(n)`.
        // Must be done before building bindings so we can suppress type annotations on LHS.
        let is_channel_generic = matches!(&s.value.kind, ExprKind::GenericCall(callee, _, _)
            if matches!(&callee.kind, ExprKind::Var(n) if n == "channel"));
        let is_channel_typed = !is_channel_generic && matches!(&s.value.kind,
            ExprKind::Call(callee, _)
            if matches!(&callee.kind, ExprKind::Var(n) if n == "channel"));
        let is_channel = is_channel_generic || is_channel_typed;
        if is_channel {
            if let (Some(sender), Some(receiver)) = (s.bindings.first(), s.bindings.get(1)) {
                if sender.name != "_" { self.channel_senders.insert(sender.name.clone()); }
                if receiver.name != "_" {
                    self.channel_receivers.insert(receiver.name.clone());
                    // Track whether the channel element type is `string` so that
                    // values received from it are known to be Arc<str>.
                    let is_string_elem = match &s.value.kind {
                        ExprKind::GenericCall(_, type_args, _) => type_args.first()
                            .map(|t| matches!(t, Type::Named(n) if n == "string" || n == "String"))
                            .unwrap_or(false),
                        _ => s.bindings.first()
                            .and_then(|b| b.ty.as_ref())
                            .map(|t| matches!(t, Type::Named(n) if n == "string" || n == "String"))
                            .unwrap_or(false),
                    };
                    if is_string_elem {
                        self.string_channel_receivers.insert(receiver.name.clone());
                    }
                }
                self.has_streams = true;
            }
        }
        // Detect `let tx, rx = oneshot<T>()`.
        let is_oneshot = matches!(&s.value.kind, ExprKind::GenericCall(callee, _, _)
            if matches!(&callee.kind, ExprKind::Var(n) if n == "oneshot"))
            || matches!(&s.value.kind, ExprKind::Call(callee, _)
            if matches!(&callee.kind, ExprKind::Var(n) if n == "oneshot"));
        if is_oneshot {
            if let (Some(sender), Some(receiver)) = (s.bindings.first(), s.bindings.get(1)) {
                if sender.name != "_" { self.oneshot_senders.insert(sender.name.clone()); }
                if receiver.name != "_" { self.oneshot_receivers.insert(receiver.name.clone()); }
                self.has_streams = true;
            }
        }
        // Detect `let tx, rx = broadcast<T>(cap)`.
        let is_broadcast = matches!(&s.value.kind, ExprKind::GenericCall(callee, _, _)
            if matches!(&callee.kind, ExprKind::Var(n) if n == "broadcast"))
            || matches!(&s.value.kind, ExprKind::Call(callee, _)
            if matches!(&callee.kind, ExprKind::Var(n) if n == "broadcast"));
        if is_broadcast {
            if let (Some(sender), Some(receiver)) = (s.bindings.first(), s.bindings.get(1)) {
                if sender.name != "_" { self.broadcast_senders.insert(sender.name.clone()); }
                if receiver.name != "_" { self.broadcast_receivers.insert(receiver.name.clone()); }
                self.has_streams = true;
            }
        }
        // Detect `let tx, rx = watch<T>(initial)`.
        let is_watch = matches!(&s.value.kind, ExprKind::GenericCall(callee, _, _)
            if matches!(&callee.kind, ExprKind::Var(n) if n == "watch"))
            || matches!(&s.value.kind, ExprKind::Call(callee, _)
            if matches!(&callee.kind, ExprKind::Var(n) if n == "watch"));
        if is_watch {
            if let (Some(sender), Some(receiver)) = (s.bindings.first(), s.bindings.get(1)) {
                if sender.name != "_" { self.watch_senders.insert(sender.name.clone()); }
                if receiver.name != "_" { self.watch_receivers.insert(receiver.name.clone()); }
                self.has_streams = true;
            }
        }
        // For `let T tx, rx = channel(n)`, emit with explicit type from the binding annotation.
        let val = if is_channel_typed {
            let item_ty = s.bindings.first()
                .and_then(|b| b.ty.as_ref())
                .map(|t| self.emit_type(t))
                .unwrap_or_else(|| "_".to_string());
            let cap = if let ExprKind::Call(_, args) = &s.value.kind {
                args.first().map(|a| self.emit_expr(&a.value)).unwrap_or_else(|| "0".to_string())
            } else { "0".to_string() };
            let channel_mod = match self.config.threading {
                crate::transpiler::ThreadingMode::Single => {
                    self.uses_local_channel.set(true);
                    "local_channel::mpsc"
                }
                crate::transpiler::ThreadingMode::Multi  => "tokio::sync::mpsc",
            };
            // local_channel::mpsc::channel() is unbounded — no capacity argument.
            if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                format!("{}::channel::<{}>()", channel_mod, item_ty)
            } else {
                format!("{}::channel::<{}>({})", channel_mod, item_ty, cap)
            }
        } else {
            self.emit_expr(&s.value)
        };
        // Build binding patterns.
        // Rust does not support per-slot type annotations in tuple destructure patterns
        // (`let (a: T, b: U) = ...` is invalid).  Type information is only used on the
        // RHS (e.g. channel::<T>()) — drop it from the LHS and let type inference work.
        let bindings: Vec<String> = s.bindings.iter().map(|b| {
            if b.name == "_" { "_".into() }
            else {
                let mut_kw = if s.binding.is_mutable() { "mut " } else { "" };
                format!("{}{}", mut_kw, b.name)
            }
        }).collect();
        // Channel/broadcast/watch receiver must be `mut`; oneshot receiver is consumed once (no mut).
        let bindings_s = if (is_channel || is_broadcast || is_watch) && bindings.len() == 2 {
            format!("{}, mut {}", bindings[0], bindings[1])
        } else {
            bindings.join(", ")
        };
        self.line(&format!("let ({}) = {};", bindings_s, val));
        // Track every tuple slot's declared return type.  Besides driving later method/field
        // resolution, this is ownership metadata: `let (all, pos) = make_pair()` followed by
        // `let covered = all[0..<pos]` must let the indexed-expression inference record
        // `covered` as `[T]`.  Otherwise a later by-value constructor field sees an untyped
        // local and moves it instead of cloning it, producing E0382 when it is reused.
        //
        // Optional slots additionally go in `optional_vars` so they are not double-wrapped in
        // Some().  Explicit per-slot annotations win over the function's declared return type.
        if let ExprKind::Call(callee, _) = &s.value.kind {
            if let ExprKind::Var(fn_name) = &callee.kind {
                if let Some(Type::Tuple(elem_tys)) = self.fn_return_types.get(fn_name.as_str()).cloned() {
                    for (i, binding) in s.bindings.iter().enumerate() {
                        if binding.name == "_" { continue; }
                        if let Some(ty) = binding.ty.as_ref().or_else(|| elem_tys.get(i)) {
                            self.var_types.insert(binding.name.clone(), ty.clone());
                            if matches!(ty, Type::Optional(_)) {
                                self.optional_vars.insert(binding.name.clone());
                            }
                        }
                    }
                }
            }
        }
        // Also handle if-expression RHS: scan tuple branches to detect Optional fields.
        // e.g. `let (a, b) = if cond: (x, nil) elif ...: (x, some(y)) else: (x, nil)`
        // → `b` is Optional.
        if let ExprKind::If(if_stmt) = &s.value.kind {
            fn tuple_elem_is_optional(body: &[Stmt], idx: usize) -> bool {
                match body.last() {
                    Some(Stmt::Expr(e)) => match &e.kind {
                        ExprKind::Tuple(elems) => {
                            if let Some(elem) = elems.get(idx) {
                                matches!(&elem.kind, ExprKind::Nil)
                                    || matches!(&elem.kind, ExprKind::Call(callee, _)
                                        if matches!(&callee.kind, ExprKind::Var(v) if v == "some"))
                            } else { false }
                        }
                        _ => false,
                    },
                    _ => false,
                }
            }
            for (i, binding) in s.bindings.iter().enumerate() {
                if binding.name == "_" { continue; }
                let is_opt = if_stmt.branches.iter().any(|(_, b)| tuple_elem_is_optional(b, i))
                    || if_stmt.else_body.as_ref().map(|b| tuple_elem_is_optional(b, i)).unwrap_or(false);
                if is_opt {
                    self.optional_vars.insert(binding.name.clone());
                }
            }
        }
        // Track optional_vars from explicit binding type annotations (e.g. `let (string a, Type? b) = v`).
        for binding in s.bindings.iter() {
            if binding.name == "_" { continue; }
            if let Some(ty) = &binding.ty {
                if matches!(ty, Type::Optional(_)) {
                    self.optional_vars.insert(binding.name.clone());
                }
            }
        }
    }

    /// Destructure of a call to a `fn_returns_resident_tuple` function (see
    /// `emit_let_destructure`'s dispatch to this). A binding at a resident tuple
    /// position stays chained (registered in `resident_call_vars`) only with an
    /// *explicit* `'kernel'unified`/`'kernel'global` opt-in annotation on that one binding
    /// — the opposite default from the single-value interprocedural case (which
    /// stays resident with *no* annotation). Tuple destructuring predates this
    /// residency feature everywhere in real code, so the default has to be
    /// "materialize right here through a temp binding", matching what every
    /// existing unannotated `let (a, b, c) = some_tuple_fn(...)` already assumed —
    /// see `Checker::check_let_destructure`'s doc for the real `cargo check`
    /// failure (`test_math_gpu.br`) that an opt-*out* default caused. The call
    /// itself must run exactly once, so this can't reuse `materialize_resident_call`
    /// (which re-embeds the whole call expression per element); it destructures
    /// once into per-position temps, then downloads only the ones that didn't opt in.
    /// Whether an unannotated resident-tuple slot can skip the download at its binding
    /// because every later use in this function takes a `BoringKernelArg<T>` natively
    /// (see `helpers::resident_slot_uses_stay_resident`). Needs the enclosing function's
    /// body (`current_fn_body`); without it (a method, a closure) the old
    /// download-unless-annotated default applies.
    fn unannotated_tuple_slot_stays_resident(&self, name: &str) -> bool {
        if self.current_fn_body.is_empty() {
            return false;
        }
        let mut classify = |fn_name: &str, idx: usize, label: Option<&str>| {
            self.gpu_arg_position_qualifies_labeled(fn_name, idx, label)
        };
        super::helpers::resident_slot_uses_stay_resident(
            &self.current_fn_body,
            name,
            self.current_fn_returns_resident_tuple.as_deref(),
            &mut classify,
        )
    }

    fn emit_resident_tuple_destructure(&mut self, s: &LetDestructureStmt, flags: &[bool]) {
        let elem_tys: Vec<Type> = match &s.value.kind {
            ExprKind::Call(callee, _) => match &callee.kind {
                ExprKind::Var(fn_name) => match self.fn_return_types.get(fn_name.as_str()) {
                    Some(Type::Tuple(tys)) => tys.clone(),
                    _ => Vec::new(),
                },
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        let val = self.emit_expr(&s.value);
        let needs_materialize: Vec<bool> = s.bindings.iter().enumerate().map(|(i, b)| {
            flags.get(i).copied().unwrap_or(false)
                && !b.ty.as_ref().map(|t| t.gpu_resident_qual().is_some()).unwrap_or(false)
                && !(b.ty.is_none() && b.name != "_" && self.unannotated_tuple_slot_stays_resident(&b.name))
        }).collect();
        let names: Vec<String> = s.bindings.iter().enumerate().map(|(i, b)| {
            if b.name == "_" { "_".to_string() }
            else if needs_materialize[i] { format!("__resid_tmp_{}", i) }
            else {
                let mut_kw = if s.binding.is_mutable() { "mut " } else { "" };
                format!("{}{}", mut_kw, b.name)
            }
        }).collect();
        self.line(&format!("let ({}) = {};", names.join(", "), val));
        for (i, b) in s.bindings.iter().enumerate() {
            if b.name == "_" { continue; }
            if needs_materialize[i] {
                let elem_ty = elem_tys.get(i).cloned().unwrap_or_else(|| Type::Array(Box::new(Type::Float64)));
                let inner_ty = match &elem_ty {
                    Type::Qualified(inner, _) => super::emit_kernel::array_inner_type(inner),
                    other => super::emit_kernel::array_inner_type(other),
                };
                let host_ty = super::emit_kernel::kernel_host_element_type(&inner_ty);
                let device_ty = super::emit_kernel::kernel_host_scalar_type(&inner_ty);
                let tmp = format!("__resid_tmp_{}", i);
                let mut_kw = if s.binding.is_mutable() { "mut " } else { "" };
                if self.config.is_simd_target {
                    self.line(&format!(
                        "let {mut_kw}{name} = match {tmp} {{ BoringKernelArg::Host(v) => v }};",
                        name = b.name
                    ));
                    continue;
                }
                self.line(&format!(
                    "let {mut_kw}{name} = match {tmp} {{ BoringKernelArg::Resident(buf, _) => __boring_gpu_copy_d2h::<{device_ty}>(&__boring_gpu_device(), &__boring_gpu_queue(), &buf).iter().map(|&x| x as {host_ty}).collect::<Vec<{host_ty}>>(), BoringKernelArg::Host(v) => v }};",
                    name = b.name
                ));
            } else if flags.get(i).copied().unwrap_or(false) {
                let elem_ty = elem_tys.get(i).cloned().unwrap_or_else(|| Type::Array(Box::new(Type::Float64)));
                self.resident_call_vars.insert(b.name.clone(), elem_ty);
            }
        }
    }
}

/// `<place>.clone()` for an already-resident `BoringKernelArg` read by value (`h.b`,
/// `hs[(0) as usize].a`, a slot variable): parenthesised only when the emitted text is not a
/// plain postfix place (a leading unary operator, or a top-level space such as `x as T`), so
/// the common case reads `w = h.b.clone();`.
pub(crate) fn clone_of_place(place: &str) -> String {
    let mut depth = 0i32;
    let mut simple = !place.is_empty() && !place.starts_with(['*', '&', '-', '!']);
    for c in place.chars() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            c if depth == 0 && (c.is_whitespace() || matches!(c, '+' | '-' | '*' | '/' | '?' | '|' | '<' | '>' | '=')) => {
                simple = false;
            }
            _ => {}
        }
    }
    if simple { format!("{place}.clone()") } else { format!("({place}).clone()") }
}
