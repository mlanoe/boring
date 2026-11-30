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

/// One match arm as seen by `ref_match_plan`: patterns, guard, block body, expression body.
pub(crate) type RefMatchArm<'a> = (&'a [Pattern], Option<&'a Expr>, &'a [Stmt], Option<&'a Expr>);

/// How a nested-variant sub-pattern's temp binding must be dereferenced before the inner
/// `match` can see through it — see `Transpiler::rewrite_boxed_nested_variant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NestedFieldUnwrap {
    /// `Box<T>` (strict-mode `'owned`/`'new`, or any auto-boxed recursive field) → `.as_ref()`.
    Box,
    /// `Arc<Mutex<T>>` (multi) / `RefCell<T>` (single) — managed-mode `'owned`/`'new`, or an
    /// explicit `'actor` field → `.lock().unwrap()` / `.borrow()` (`actor_read_access`).
    Actor,
    /// `Arc<RwLock<T>>` (multi) / `RefCell<T>` (single) — explicit `'guard` field →
    /// `.read().unwrap()` / `.borrow()` (`guard_read_access`).
    Guard,
}

impl Transpiler {
    pub(crate) fn emit_if(&mut self, s: &IfStmt, is_last: bool) {
        // When this if/else is the last statement in a value-returning function,
        // use emit_body so branch tails are returned without semicolons.
        // use_value_body: emit branch tails as Rust tail expressions (non-throws).
        // use_throws_tail: in a throws function, emit branch tails as `return Ok(expr)`.
        let use_value_body = is_last && !self.fn_returns_void && (!self.in_throws || self.suppress_ok_wrap);
        let use_throws_tail = is_last && self.in_throws && !self.suppress_ok_wrap
            && !self.fn_returns_void && s.else_body.is_some();
        for (i, (cond, body)) in s.branches.iter().enumerate() {
            let kw = if i == 0 { "if" } else { "} else if" };
            let cond_s = self.emit_expr(cond);
            self.line(&format!("{} {} {{", kw, cond_s));
            // A GPU-resident local bound inside this branch must not leak into a sibling branch
            // that binds a same-named host value (`weights` below): scope the table per branch.
            let saved_resident = self.resident_call_vars.clone();
            self.indent += 1;
            if use_value_body || use_throws_tail {
                self.emit_body(body);
            } else {
                // Use emit_loop_body so nested if-branches never get Ok()/Ok(()) wrapping.
                // Ok-wrapping is only correct at the top-level function body.
                self.emit_loop_body(body);
            }
            self.indent -= 1;
            self.resident_call_vars = saved_resident;
        }
        if let Some(else_body) = &s.else_body {
            self.line("} else {");
            let saved_resident = self.resident_call_vars.clone();
            self.indent += 1;
            if use_value_body || use_throws_tail {
                self.emit_body(else_body);
            } else {
                self.emit_loop_body(else_body);
            }
            self.indent -= 1;
            self.resident_call_vars = saved_resident;
        }
        self.line("}");
    }

    pub(crate) fn emit_if_let(&mut self, s: &IfLetStmt, is_last: bool) {
        // When this if-let is the last statement in a value-returning function,
        // use emit_body so the branch tail is returned without a semicolon.
        let use_value_body = is_last && !self.fn_returns_void && (!self.in_throws || self.suppress_ok_wrap);

        // Each clause list (the initial `if let ...:` and every `elif let ...:`) is its
        // own block scope — register its bindings right before emitting its condition +
        // body, then unregister them right after, so a later `elif`/`else` (or a same-
        // named local further down the function) never sees stale tracking from a branch
        // it isn't part of. Unlike `guard let` (emit_flow.rs's `emit_guard`), which lives
        // to the end of the enclosing function and needs no cleanup at all.
        let scope = self.register_if_let_clause_bindings(&s.clauses);
        let refs = self.plan_letpat_refs(&s.clauses, &s.then_body);
        let cond_s = self.emit_cond_clauses(&s.clauses);
        for c in &s.clauses {
            if let CondClause::Let(name, expr) = c {
                if let ExprKind::Var(vname) = &expr.kind {
                    if self.is_ref_binding(vname) && !cond_s.contains(&format!("{}.clone()", vname)) {
                        self.ref_bound_vars.insert(name.clone());
                    }
                }
            }
        }
        let header_at = self.out.len();
        self.line(&format!("if {} {{", cond_s));
        self.indent += 1;
        let body_at = self.out.len();
        if use_value_body {
            self.emit_body(&s.then_body);
        } else {
            self.emit_loop_body(&s.then_body);
        }
        self.indent -= 1;
        self.end_letpat_refs(refs);
        self.unregister_if_let_clause_bindings(&scope);
        self.mark_lent_if_let_bindings(&s.clauses, header_at, body_at);
        for branch in &s.elif_branches {
            let scope = self.register_if_let_clause_bindings(&branch.clauses);
            let refs = self.plan_letpat_refs(&branch.clauses, &branch.body);
            let elif_cond_s = self.emit_cond_clauses(&branch.clauses);
            for c in &branch.clauses {
                if let CondClause::Let(name, expr) = c {
                    if let ExprKind::Var(vname) = &expr.kind {
                        if self.is_ref_binding(vname) && !elif_cond_s.contains(&format!("{}.clone()", vname)) {
                            self.ref_bound_vars.insert(name.clone());
                        }
                    }
                }
            }
            self.line(&format!("}} else if {} {{", elif_cond_s));
            self.indent += 1;
            if use_value_body {
                self.emit_body(&branch.body);
            } else {
                self.emit_loop_body(&branch.body);
            }
            self.indent -= 1;
            self.end_letpat_refs(refs);
            self.unregister_if_let_clause_bindings(&scope);
        }
        if let Some(else_body) = &s.else_body {
            self.line("} else {");
            self.indent += 1;
            if use_value_body {
                self.emit_body(else_body);
            } else {
                self.emit_loop_body(else_body);
            }
            self.indent -= 1;
        }
        self.line("}");
    }

    /// `if let Circle(r) = maybe` over an optional (`Shape?`) subject: the bare variant pattern
    /// means `Some(Circle(r))` (as it already does for `match`), which Rust needs spelled out.
    pub(crate) fn letpat_effective(&self, pat: &Pattern, subject: &Expr) -> Pattern {
        let is_variant = matches!(pat, Pattern::Variant(n, _) if !matches!(n.as_str(), "Some" | "some" | "None" | "none"));
        if is_variant && self.expr_produces_optional(subject) {
            Pattern::Some(Box::new(pat.clone()))
        } else {
            pat.clone()
        }
    }

    /// Plan a by-reference subject (`ref_match_plan`) for each payload-binding `if let Pat =
    /// subject` clause guarding `body`; the planned `ref` bindings are recorded for
    /// `emit_cond_clauses` and marked ref-bound for the body. Returns the names newly marked,
    /// for `end_letpat_refs`.
    pub(crate) fn plan_letpat_refs(&mut self, clauses: &[CondClause], body: &[Stmt]) -> (Vec<String>, Vec<RefPatternTypesScope>) {
        let mut newly = Vec::new();
        let mut scopes = Vec::new();
        for c in clauses {
            let CondClause::LetPat(pat, expr) = c else { continue };
            let pat = &self.letpat_effective(pat, expr);
            let mut bound = Vec::new();
            Self::collect_pattern_bindings(pat, &mut bound);
            if bound.iter().all(|b| b == "_") { continue; }
            if Self::subject_text_blocks_ref_match(&self.emit_expr(expr)) { continue; }
            let pats = std::slice::from_ref(pat);
            let Some(refs) = self.ref_match_plan(expr, &[(pats, None, body, None)]) else { continue };
            for r in &refs {
                if self.ref_bound_vars.insert(r.clone()) { newly.push(r.clone()); }
            }
            self.letpat_ref_plans.insert(expr as *const Expr as usize, refs);
            scopes.push(self.register_ref_pattern_types(pat, expr));
        }
        (newly, scopes)
    }

    pub(crate) fn end_letpat_refs(&mut self, (newly, scopes): (Vec<String>, Vec<RefPatternTypesScope>)) {
        for r in &newly { self.ref_bound_vars.remove(r.as_str()); }
        for s in scopes.into_iter().rev() { self.restore_ref_pattern_types(s); }
    }

    /// An `if let x = opt:` binding the body lends as `&mut x` (to a `mut` parameter) must be
    /// declared `Some(mut x)` on the Rust side. The body is already emitted, so patch the header
    /// (at `header_at` in `self.out`) when `&mut x` shows up in the body text (from `body_at`).
    fn mark_lent_if_let_bindings(&mut self, clauses: &[CondClause], header_at: usize, body_at: usize) {
        let names: Vec<&String> = clauses.iter().filter_map(|c| match c {
            CondClause::Let(n, _) => Some(n),
            _ => None,
        }).collect();
        for name in names {
            let lent = format!("&mut {}", name);
            let body = &self.out[body_at..];
            let used = body.match_indices(&lent).any(|(i, _)| {
                body[i + lent.len()..].chars().next().is_none_or(|c| !(c.is_alphanumeric() || c == '_' || c == '.'))
            });
            if !used { continue; }
            let plain = format!("let Some({}) =", name);
            if let Some(off) = self.out[header_at..body_at].find(&plain) {
                let at = header_at + off + "let Some(".len();
                self.out.insert_str(at, "mut ");
            }
        }
    }

    /// Register one `if let`/`elif let` clause list's bindings as known locals ahead of
    /// emitting its condition + body — covers actor-typed bindings, `T?`-returning-
    /// expression struct-type inference, and content-mutation checking. Returns the
    /// `CondClause::Let` names bound, for `unregister_if_let_clause_bindings` to clean up
    /// once the block this clause list guards has been fully emitted.
    fn register_if_let_clause_bindings(&mut self, clauses: &[CondClause]) -> Vec<String> {
        let mut bound_names = Vec::new();
        for clause in clauses {
            match clause {
                CondClause::Let(name, expr) => {
                    bound_names.push(name.clone());
                    self.register_optional_binding_type(name, expr);
                }
                CondClause::LetPat(pat, _) => { Self::collect_pattern_binds(pat, &mut self.known_local_vars); }
                CondClause::Expr(_) => {}
            }
        }
        bound_names
    }

    /// Registers clone-tracking / type metadata for `name`, bound to the unwrapped
    /// inner value of an `Option<T>`-producing `expr` — the shared body of an `if
    /// let`/`elif let` clause's `CondClause::Let(name, expr)` case (see
    /// `register_if_let_clause_bindings` above) and of a `while let name[ = expr]:`
    /// loop's own bound name (`emit_loop.rs`'s `emit_while_let`), so a while-let
    /// binding gets exactly the same "propagate the inner type so later reuse gets
    /// `.clone()`-inserted" treatment an if-let binding already gets, instead of
    /// falling through emission entirely untyped/untracked (see
    /// docs/while-let-clone-tracking-gap.md for the bug this closed: neither
    /// `while let`'s implicit-unwrap nor self-referencing-shorthand form registered
    /// its bound name's type at all, so a loop-body value reused 2+ times — e.g.
    /// pushed into a history array, then read again inside an `if`/`else` — never
    /// got `.clone()` inserted at any use site, an `E0382 use of moved value` at
    /// `cargo build` the Boring source itself gives no hint of).
    pub(crate) fn register_optional_binding_type(&mut self, name: &str, expr: &Expr) {
        self.known_local_vars.insert(name.to_string());
        // Unwrapping an optional function-typed field yields its handle: calls lock/borrow it.
        match self.opt_fn_handle_req(expr) {
            Some(req) => { self.fn_handle_vars.insert(name.to_string(), req); }
            None => { self.fn_handle_vars.remove(name); }
        }
        // If the expression is an optional actor field, track the binding as managed.
        let is_actor = self.expr_yields_actor(expr);
        if let Some(t) = self.actor_dict_get_std_type(expr) {
            self.var_std_types.insert(name.to_string(), t);
        }
        // A `'guard` (read-write lock) source: the binding is a lock local too.
        let is_guard = self.expr_yields_qual(expr, crate::ast::OwnerQual::Guard);
        if is_guard { self.var_rwlock_types.insert(name.to_string()); }
        if is_actor || is_guard {
            if is_actor {
                if self.actor_dict_get_std_type(expr).is_some() { self.var_mutex_types.insert(name.to_string()); }
                match self.config.threading {
                    crate::transpiler::ThreadingMode::Single => { self.managed_refcell_vars.insert(name.to_string()); }
                    crate::transpiler::ThreadingMode::Multi  => { self.managed_mutex_vars.insert(name.to_string()); }
                }
            }
            // Also track the inner struct type so method return types can be inferred.
            // e.g. `if let p = self.parent:` where parent: Env'actor? → var_struct_types["p"] = "Env"
            let struct_ty = match &expr.kind {
                crate::ast::ExprKind::Field(obj, field_name) => {
                    let sn = match &obj.kind {
                        crate::ast::ExprKind::Var(v) if v.as_str() == "self" => self.self_type.clone(),
                        crate::ast::ExprKind::Var(v) => self.local_struct(v),
                        _ => None,
                    };
                    sn.and_then(|sn| self.struct_fields.get(sn.as_str()))
                        .and_then(|fs| fs.iter().find(|(n, _)| n == field_name))
                        .and_then(|(_, ty)| match ty {
                            crate::ast::Type::Optional(inner) => match inner.as_ref() {
                                crate::ast::Type::Qualified(inner2, _) => match inner2.as_ref() {
                                    crate::ast::Type::Named(n) => Some(n.clone()),
                                    _ => None,
                                },
                                crate::ast::Type::Named(n) => Some(n.clone()),
                                _ => None,
                            },
                            crate::ast::Type::Qualified(inner, _) => match inner.as_ref() {
                                crate::ast::Type::Named(n) => Some(n.clone()),
                                _ => None,
                            },
                            _ => None,
                        })
                }
                _ => None,
            };
            if let Some(sty) = struct_ty {
                self.var_struct_types.insert(name.to_string(), sty);
            }
        } else if matches!(&expr.kind, crate::ast::ExprKind::Var(_) | crate::ast::ExprKind::Field(..)) {
            // `if let b = someOptionalVar:` / `if let b = self.field:` / `if let
            // b = bareImplicitSelfField:` — propagate the inner type (mirrors
            // `emit_flow.rs`'s `emit_guard`, `CondClause::Let` arm) so a field
            // write or `def` call through `b` below can resolve its struct type
            // and get checked. `resolve_expr_declared_type` covers a known local
            // var, an implicit bare-field self-reference, AND an explicit field
            // chain alike — a bare implicit self-field source (`if let m =
            // mutation:` where `mutation` means `self.mutation`) used to fall
            // through this branch entirely untracked, since only `var_types` was
            // consulted (implicit fields are never registered there). Without
            // this, `m`'s own field reads inside the branch body couldn't resolve
            // their declared type, so the Some(...)-wrap guards in
            // `expr_is_declared_optional` couldn't recognize them as already
            // Optional either — see docs/option-return-double-some-wrap-bug.md.
            if let Some(crate::ast::Type::Optional(inner)) = self.resolve_expr_declared_type(expr) {
                self.var_types.insert(name.to_string(), *inner.clone());
                // Set (not just insert) both memberships explicitly — `name` can be the
                // very same outer binding this is unwrapping (the `while let name:`
                // self-referencing shorthand, emit_loop.rs), which may already carry a
                // *stale* `string_vars`/`optional_vars` membership from its own
                // (Optional-shaped) pre-loop tracking; leaving a stale positive after
                // narrowing to the inner type here would wrongly keep treating the
                // now-unwrapped loop-bound value as still-Optional inside the loop body
                // (e.g. printing it via the Optional-formatting path instead of a plain
                // string one).
                if Self::is_string_type(&inner) {
                    self.string_vars.insert(name.to_string());
                } else {
                    self.string_vars.remove(name);
                }
                if matches!(*inner, crate::ast::Type::Optional(_)) {
                    self.optional_vars.insert(name.to_string());
                } else {
                    self.optional_vars.remove(name);
                }
                if let crate::ast::Type::Named(n) = inner.as_ref() {
                    if self.is_known_user_type(n.as_str()) {
                        self.var_struct_types.insert(name.to_string(), n.clone());
                    }
                }
            }
        } else if matches!(&expr.kind, crate::ast::ExprKind::Index(..)) {
            // `if let s = dict[key]:` / `if let s = arr[i]:` — an index into a declared
            // collection yields its value type `V` (or `V?` when that is itself optional,
            // in which case the binding unwraps one more level). Without recording it, a
            // string binding misses string-method dispatch (`s.parseFloat()` fell through
            // to the generic `s.parse_float()`, E0599 on `Arc<str>`).
            if let Some(ty) = self.resolve_expr_declared_type(expr) {
                let inner = match ty.without_mut() {
                    crate::ast::Type::Optional(i) => (**i).clone(),
                    other => other.clone(),
                };
                self.var_types.insert(name.to_string(), inner.clone());
                if Self::is_string_type(&inner) {
                    self.string_vars.insert(name.to_string());
                } else {
                    self.string_vars.remove(name);
                }
                if let crate::ast::Type::Named(n) = &inner {
                    if self.is_known_user_type(n.as_str()) {
                        self.var_struct_types.insert(name.to_string(), n.clone());
                    }
                }
            }
        } else if let crate::ast::ExprKind::Call(callee, _) = &expr.kind {
            // `if let b = make():` where `make()` returns `T?` — mirror the
            // `Var`/`Field` branch above using the callee's declared return type
            // instead of a variable's tracked type.
            if let crate::ast::ExprKind::Var(fn_name) = &callee.kind {
                if let Some(crate::ast::Type::Optional(inner)) = self.fn_return_types.get(fn_name.as_str()).cloned() {
                    self.var_types.insert(name.to_string(), *inner.clone());
                    if Self::is_string_type(&inner) {
                        self.string_vars.insert(name.to_string());
                    }
                    if let crate::ast::Type::Named(n) = inner.as_ref() {
                        if self.is_known_user_type(n.as_str()) {
                            self.var_struct_types.insert(name.to_string(), n.clone());
                        }
                    }
                }
            }
        } else if let crate::ast::ExprKind::MethodCall(recv, method, args) = &expr.kind {
            // `if let b = dict.get(k):` — a builtin dict lookup, not a
            // user-declared method, so there's no `struct_method_return_types`
            // entry to consult; propagate from the dict's own declared value
            // type instead (`{K=V}` → `V`). Scoped to the one-arg `.get()` form,
            // the only dict/array method whose return type is a clean `Option<V>`
            // determined purely by the receiver's own declared type (see
            // `is_option_expr`'s `ALWAYS_OPTION`/`get`-arity comment for the wider
            // "which builtin methods are unconditionally Option-shaped" context).
            // A user-declared method returning `T?` (`if let node = self.find(id):`): record the
            // inner type exactly like `guard let` does, so a later `node.field.method(...)` can
            // resolve `field`'s declared type (a `View?` field's trait-object method args then
            // get `Arc<str>` conversion instead of staying `&str`).
            if let Some(sty) = self.resolve_expr_struct_type(recv) {
                if let Some(crate::ast::Type::Optional(inner)) = self.struct_method_return_types
                    .get(&format!("{}::{}", sty, method)).cloned()
                {
                    self.var_types.insert(name.to_string(), *inner.clone());
                    if Self::is_string_type(&inner) {
                        self.string_vars.insert(name.to_string());
                    } else {
                        self.string_vars.remove(name);
                    }
                    if let crate::ast::Type::Named(n) = inner.as_ref() {
                        if self.is_known_user_type(n.as_str()) {
                            self.var_struct_types.insert(name.to_string(), n.clone());
                        }
                    }
                }
            }
            if method == "get" && args.len() == 1 {
                if let Some(crate::ast::Type::Dict(_, v)) = self.resolve_expr_declared_type(recv) {
                    if let crate::ast::Type::Named(n) = v.as_ref() {
                        if self.is_known_user_type(n.as_str()) {
                            self.var_struct_types.insert(name.to_string(), n.clone());
                        }
                    }
                }
            }
        }
        // An `if let`/`elif let`/`while let` binding has no `mut`/`var mut`
        // spelling — exactly like `guard let` (see `emit_flow.rs`'s `emit_guard`)
        // — so it is never content-mutable. Register it as *checked* so
        // `emit_expr.rs`'s field-write diagnostic and `emit_methods.rs`'s
        // `def`-call diagnostics actually fire for it, instead of silently
        // no-op'ing and letting invalid Rust reach rustc (E0594) further down
        // the pipeline. Mirrors `emit_let.rs`'s unconditional
        // `mut_checked_local_vars.insert` for a plain `let`.
        self.content_mutable_local_vars.remove(name);
        self.mut_checked_local_vars.insert(name.to_string());
    }

    /// Undo `register_if_let_clause_bindings` once the block it guards has been fully
    /// emitted, so tracking doesn't leak onto a same-named local declared later in the
    /// function (or in a sibling `elif`/`else` branch) — the same cleanup
    /// `emit_match_arm` already does for match-arm pattern bindings after each arm.
    fn unregister_if_let_clause_bindings(&mut self, names: &[String]) {
        for name in names {
            self.unregister_optional_binding_type(name);
        }
    }

    /// Undo `register_optional_binding_type` for one name — shared by
    /// `unregister_if_let_clause_bindings` above and by `emit_while_let`
    /// (`emit_loop.rs`) for its implicit-unwrap and explicit-`Some(name)`-pattern
    /// forms, whose bound name is scoped to the loop body only (unlike the
    /// self-referencing shorthand's, which IS the outer binding and instead
    /// saves/restores around this call — see `emit_while_let`'s own doc comment).
    pub(crate) fn unregister_optional_binding_type(&mut self, name: &str) {
        self.known_local_vars.remove(name);
        self.fn_handle_vars.remove(name);
        self.mut_checked_local_vars.remove(name);
        self.content_mutable_local_vars.remove(name);
        self.var_types.remove(name);
        self.var_struct_types.remove(name);
        self.string_vars.remove(name);
        self.optional_vars.remove(name);
        self.var_mutex_types.remove(name);
        self.var_rwlock_types.remove(name);
        self.managed_refcell_vars.remove(name);
        self.managed_mutex_vars.remove(name);
        self.ref_bound_vars.remove(name);
    }

    pub(crate) fn emit_cond_clauses(&self, clauses: &[CondClause]) -> String {
        clauses.iter().map(|c| match c {
            CondClause::Let(name, expr) => {
                // Narrowing numeric `as` cast scrutinee needs its own checked,
                // Option-producing codegen — the plain
                // `emit_expr` path for a numeric-to-integer cast emits an unconditional
                // infallible `(src as dst)`, which doesn't type-check against the
                // `Some(...)` pattern this function always emits below.
                if let Some(checked) = self.try_emit_checked_int_cast_as_option(expr) {
                    return format!("let Some({}) = {}", name, checked);
                }
                // `if let found = dict[key]:` (no `else`): the scrutinee is a bare
                // dict-index tail flowing directly into this `Some(...)` pattern, exactly
                // the same shape `emit_let.rs`'s bare `let T? x = dict[key]` case and
                // `emit_flow.rs`'s `return dict[key]` case already handle via
                // `want_raw_dict_get`. Without setting it here too, `emit_expr_index`'s
                // dict-access branch defaults to its panic-on-missing-key
                // `.get(...).cloned().expect("dict key not found")` suffix — which already
                // unwraps the `Option<V>` to `V` before this function wraps it in
                // `Some(...)` below, so the emitted `if let Some(found) = ...expect(...)`
                // both fails to type-check (`Some(_)` can't match a non-Option) and, even
                // if it somehow could, panics on a missing key instead of falling through
                // to `else`/the statement after the `if let` — defeating the entire point
                // of using `if let` over a plain `let` here.
                let is_dict_index = matches!(&expr.kind, ExprKind::Index(dict_obj, _) if self.expr_is_dict(dict_obj));
                if is_dict_index {
                    self.want_raw_dict_get.set(true);
                }
                let expr_s = self.emit_expr(expr);
                if is_dict_index {
                    self.want_raw_dict_get.set(false);
                }
                // Auto-clone: actor fields and general field accesses must be cloned
                // to avoid moving out of the struct.
                // A field holding a trait object can't be cloned out: match through a borrow.
                let ty_holds_dyn = |e: &Expr| self.resolve_expr_type(e)
                    .is_some_and(|t| self.type_holds_dyn(&t, false, &mut vec![]));
                let holds_dyn = !expr_s.starts_with('&')
                    && (matches!(&expr.kind, ExprKind::Field(..) | ExprKind::Var(_) | ExprKind::Index(..)))
                    && ty_holds_dyn(expr);
                let expr_s = if holds_dyn {
                    self.dyn_borrowed_vars.borrow_mut().insert(name.clone());
                    if let Some(base) = expr_s.strip_suffix(".cloned()") {
                        base.to_string()
                    } else if let Some(base) = expr_s.strip_suffix(".clone()") {
                        format!("&{}", base)
                    } else {
                        format!("&{}", expr_s)
                    }
                } else if self.expr_yields_actor(expr)
                    || (matches!(&expr.kind, ExprKind::Field(..))
                        && !expr_s.ends_with(".clone()")
                        && !expr_s.starts_with('&')
                        && !expr_s.starts_with("Arc::")
                        && !expr_s.starts_with("Rc::")
                        && !expr_s.starts_with("{ let __g"))
                {
                    format!("{}.clone()", expr_s)
                } else if matches!(&expr.kind, ExprKind::Var(_))
                    && !expr_s.starts_with('&')
                    && !expr_s.ends_with(".clone()")
                    && self.is_reused_var(expr)
                {
                    // `if let x = opt_local:` would move `opt_local`; it is used again later.
                    format!("{}.clone()", expr_s)
                } else {
                    expr_s
                };
                let pat = if self.is_non_clone_dict_get(expr) { format!("mut {}", name) } else { name.clone() };
                format!("let Some({}) = {}", pat, expr_s)
            }
            CondClause::LetPat(pat, expr) => {
                // Mirror `emit_match`'s own subject handling (see its doc comments there):
                // a field-like scrutinee (`self.field`/`other.field`, or the equivalent bare
                // implicit-self spelling) must not be moved out of a borrowed `&self`/`&mut
                // self`/`&other` by value. Previously this arm had NO such protection at
                // all (unlike `CondClause::Let`'s own elaborate handling just above) — for
                // the common bare-field spelling, `emit_expr` already auto-clones it
                // generically (so it merely happened to compile, always paying for the
                // clone), but for the explicit `self.field`/`other.field` spelling it did
                // not, which is a real E0507 ("cannot move out of ... behind a shared
                // reference") the moment the matched pattern captures a non-`Copy` payload
                // field — confirmed via `if let Labeled(name, r) = self.shape:` over a
                // `Shape::Labeled(string, float)` variant. As with `match`, borrow instead
                // of cloning when the pattern captures no payload at all (a tag-only test,
                // e.g. `if let Active = status:`) — cheap for a field-less enum (already
                // `Copy`) but a real saving for a data-carrying one; fall back to the clone
                // whenever the pattern DOES bind something, which is always correct.
                let expr_s = self.emit_expr(expr);
                let pat = &self.letpat_effective(pat, expr);
                if let Some(refs) = self.letpat_ref_plans.get(&(expr as *const Expr as usize)) {
                    let bare = expr_s.strip_suffix(".clone()").unwrap_or(expr_s.as_str());
                    return format!("let {} = &{}", self.emit_ref_pattern(pat, refs), bare);
                }
                let mut bound = Vec::new();
                Self::collect_pattern_bindings(pat, &mut bound);
                let pattern_binds_payload = !bound.is_empty();
                let is_direct_field_access = match &expr.kind {
                    ExprKind::Field(obj, _) => matches!(&obj.kind, ExprKind::Var(_)),
                    ExprKind::Var(_) => self.resolve_self_field_type(expr).is_some(),
                    _ => false,
                };
                let subject_is_field_like = matches!(&expr.kind, ExprKind::Field(..))
                    || self.resolve_self_field_type(expr).is_some();
                let subject_is_exempt_special_form = expr_s.starts_with('&')
                    || expr_s.starts_with("Arc::")
                    || expr_s.starts_with("Rc::")
                    || expr_s.starts_with("{ let __g");
                let expr_s = if is_direct_field_access && !pattern_binds_payload && !subject_is_exempt_special_form {
                    let bare = expr_s.strip_suffix(".clone()").unwrap_or(expr_s.as_str());
                    format!("&{}", bare)
                } else if subject_is_field_like && !expr_s.ends_with(".clone()") && !subject_is_exempt_special_form {
                    format!("{}.clone()", expr_s)
                } else {
                    expr_s
                };
                format!("let {} = {}", self.emit_pattern(pat), expr_s)
            }
            CondClause::Expr(e) => self.emit_expr(e),
        }).collect::<Vec<_>>().join(" && ")
    }

    /// Return the set of variable names from `bound` that are mutated (index-assigned,
    /// directly assigned, or have a `def`/mutating method called through them) anywhere in
    /// `stmts`. Used to decide which pattern bindings need `mut` on the Rust side.
    ///
    /// `bound_structs` maps a bound name to its struct type name (only populated when that
    /// type is known — e.g. a variant field typed `mut Point`, see
    /// `docs/book.md`) — needed to resolve a method call's `def`/`req` status
    /// via `method_is_req_or_task`. Names bound to a non-struct or unresolved type never
    /// need `mut` for this reason (they can still need it via direct assignment above).
    ///
    /// `subject_is_self` disables ONLY the method-call-triggered detection: matching bare
    /// `self` always matches a reference (`&Self`/`&mut Self`), which puts every bound name
    /// in Rust's implicit `ref`/`ref mut` binding mode — an explicit `mut` modifier there is
    /// a hard compile error ("cannot mutably bind by value within an implicitly-borrowing
    /// pattern"), and it's also unneeded: a field bound that way is already `&mut T` inside
    /// a `&mut self` method (see `emit_top.rs`'s `is_enum_self`), so `p.def_method()` works
    /// on the bare binding with no annotation at all. A non-`self` owned local still needs
    /// the promotion — there the bound field is an owned value moved out of the match.
    fn collect_mutated_bindings(&self, bound: &[String], bound_structs: &std::collections::HashMap<String, String>, subject_is_self: bool, stmts: &[Stmt]) -> std::collections::HashSet<String> {
        fn expr_mutated(t: &Transpiler, bound: &[String], bound_structs: &std::collections::HashMap<String, String>, subject_is_self: bool, e: &Expr, out: &mut std::collections::HashSet<String>) {
            match &e.kind {
                ExprKind::Assign(target, rhs) => {
                    // Direct assign: `name = val` — the bound var itself is mutated.
                    if let ExprKind::Var(v) = &target.kind {
                        if bound.contains(v) { out.insert(v.clone()); }
                    }
                    // Index-assign: `name[idx] = val` — the collection is mutated.
                    if let ExprKind::Index(obj, _) = &target.kind {
                        if let ExprKind::Var(v) = &obj.kind {
                            if bound.contains(v) { out.insert(v.clone()); }
                        }
                    }
                    expr_mutated(t, bound, bound_structs, subject_is_self, rhs, out);
                }
                ExprKind::MethodCall(obj, method, args) => {
                    // `p.def_method()` on a bound name whose struct type's method is
                    // mutating — needs a `mut` Rust binding to call through (except when
                    // matching `self` — see this function's doc).
                    if !subject_is_self {
                        if let ExprKind::Var(v) = &obj.kind {
                            if bound.contains(v) {
                                if let Some(struct_name) = bound_structs.get(v) {
                                    if !t.method_is_req_or_task(struct_name, method) {
                                        out.insert(v.clone());
                                    }
                                }
                            }
                        }
                    }
                    expr_mutated(t, bound, bound_structs, subject_is_self, obj, out);
                    for a in args { expr_mutated(t, bound, bound_structs, subject_is_self, &a.value, out); }
                }
                ExprKind::BinOp(_, l, r) => {
                    expr_mutated(t, bound, bound_structs, subject_is_self, l, out); expr_mutated(t, bound, bound_structs, subject_is_self, r, out);
                }
                ExprKind::Call(callee, args) => {
                    expr_mutated(t, bound, bound_structs, subject_is_self, callee, out);
                    for a in args { expr_mutated(t, bound, bound_structs, subject_is_self, &a.value, out); }
                }
                ExprKind::If(s) => {
                    for (_, b) in &s.branches {
                        for st in b { stmt_mutated(t, bound, bound_structs, subject_is_self, st, out); }
                    }
                    if let Some(eb) = &s.else_body {
                        for st in eb { stmt_mutated(t, bound, bound_structs, subject_is_self, st, out); }
                    }
                }
                _ => {}
            }
        }
        fn stmt_mutated(t: &Transpiler, bound: &[String], bound_structs: &std::collections::HashMap<String, String>, subject_is_self: bool, s: &Stmt, out: &mut std::collections::HashSet<String>) {
            match s {
                Stmt::Expr(e) => expr_mutated(t, bound, bound_structs, subject_is_self, e, out),
                Stmt::Let(l) => { if let Some(v) = &l.value { expr_mutated(t, bound, bound_structs, subject_is_self, v, out); } }
                Stmt::For(f) => {
                    for st in &f.body { stmt_mutated(t, bound, bound_structs, subject_is_self, st, out); }
                }
                Stmt::While(w) => {
                    for st in &w.body { stmt_mutated(t, bound, bound_structs, subject_is_self, st, out); }
                }
                Stmt::Match(m) => {
                    for arm in &m.arms {
                        match &arm.body {
                            MatchBody::Block(stmts) => { for st in stmts { stmt_mutated(t, bound, bound_structs, subject_is_self, st, out); } }
                            MatchBody::Expr(e) => expr_mutated(t, bound, bound_structs, subject_is_self, e, out),
                        }
                    }
                }
                _ => {}
            }
        }
        let mut out = std::collections::HashSet::new();
        for s in stmts { stmt_mutated(self, bound, bound_structs, subject_is_self, s, &mut out); }
        out
    }

    /// Recursively collects every string-typed plain-variable name that is indexed
    /// (`name[idx]`, non-constant `idx`) anywhere in `stmts`. `string[i]` transpiles to
    /// `.chars().nth(i)` (Rust can't O(1)-index a UTF-8 `str` by char position) -- fine
    /// for one-off access, but a sequential scan (`while i < s.length: ... s[i] ...`,
    /// the idiomatic way to hand-parse a string in Boring) turns into O(n^2), since
    /// every access re-walks the string from byte 0. Callers use this set to decide
    /// which string bindings are worth materializing as a `Vec<char>` once (see
    /// `emit_let`'s `__strchars_*` shadow) so indexed access becomes O(1).
    ///
    /// "String-typed" is intentionally narrow -- only names whose type is knowable
    /// without full inference (an explicit `string`/`str` parameter or `let`
    /// annotation, or a `let` with a string-literal initializer) -- because an
    /// `Index` site alone can't distinguish `s[i]` (string) from `arr[i]` (array/Vec):
    /// both parse to the same `ExprKind::Index(Var, _)` shape, and array elements are
    /// never `char`, so wrongly caching one as `Vec<char>` would be a type error at
    /// best. Under-detection here only costs a missed optimization (the access stays
    /// correct, just slow) -- it is never relied on to prove a variable safe to cache;
    /// callers separately restrict the optimization to `let` bindings and non-`var`
    /// parameters, which the checker already guarantees can't be reassigned, so the
    /// cached `Vec<char>` can never go stale.
    pub(crate) fn collect_str_index_targets(params: &[Param], stmts: &[Stmt]) -> std::collections::HashSet<String> {
        fn is_const_index(e: &Expr) -> bool {
            matches!(e.kind, ExprKind::Int(_))
        }
        // Pass 1: which names are knowable, without inference, to be string-typed?
        fn collect_string_typed(stmts: &[Stmt], out: &mut std::collections::HashSet<String>) {
            for s in stmts {
                match s {
                    Stmt::Let(l) => {
                        let is_string_annotated = l.ty.as_ref().is_some_and(Transpiler::is_string_type);
                        let is_string_literal = l.ty.is_none()
                            && matches!(l.value.as_ref().map(|v| &v.kind), Some(ExprKind::Str(_)) | Some(ExprKind::StringInterp(_)));
                        if is_string_annotated || is_string_literal {
                            out.insert(l.name.clone());
                        }
                    }
                    Stmt::If(s) => {
                        for (_, body) in &s.branches { collect_string_typed(body, out); }
                        if let Some(eb) = &s.else_body { collect_string_typed(eb, out); }
                    }
                    Stmt::IfLet(s) => {
                        collect_string_typed(&s.then_body, out);
                        for branch in &s.elif_branches { collect_string_typed(&branch.body, out); }
                        if let Some(eb) = &s.else_body { collect_string_typed(eb, out); }
                    }
                    Stmt::Match(m) => {
                        for arm in &m.arms {
                            if let MatchBody::Block(b) = &arm.body { collect_string_typed(b, out); }
                        }
                    }
                    Stmt::While(w) => collect_string_typed(&w.body, out),
                    Stmt::WhileLet(w) => collect_string_typed(&w.body, out),
                    Stmt::DoWhile(d) => collect_string_typed(&d.body, out),
                    Stmt::Loop(l) => collect_string_typed(&l.body, out),
                    Stmt::For(f) => collect_string_typed(&f.body, out),
                    Stmt::Guard(g) => collect_string_typed(&g.else_body, out),
                    Stmt::Try(t) => {
                        collect_string_typed(&t.body, out);
                        for cc in &t.catch_clauses { collect_string_typed(&cc.body, out); }
                    }
                    Stmt::Defer(body) => collect_string_typed(body, out),
                    Stmt::KernelBlock(k) => collect_string_typed(&k.body, out),
                    Stmt::With(w) => collect_string_typed(&w.body, out),
                    _ => {}
                }
            }
        }
        let mut string_typed = std::collections::HashSet::new();
        for p in params {
            if p.ty.as_ref().is_some_and(Transpiler::is_string_type) {
                string_typed.insert(p.name.clone());
            }
        }
        collect_string_typed(stmts, &mut string_typed);
        fn walk_expr(e: &Expr, string_typed: &std::collections::HashSet<String>, out: &mut std::collections::HashSet<String>) {
            match &e.kind {
                ExprKind::Index(obj, idx) => {
                    if !is_const_index(idx) {
                        if let ExprKind::Var(v) = &obj.kind {
                            if string_typed.contains(v.as_str()) { out.insert(v.clone()); }
                        }
                    }
                    walk_expr(obj, string_typed, out);
                    walk_expr(idx, string_typed, out);
                }
                ExprKind::BinOp(_, l, r) => { walk_expr(l, string_typed, out); walk_expr(r, string_typed, out); }
                ExprKind::UnaryOp(_, x) => walk_expr(x, string_typed, out),
                ExprKind::Assign(l, r) | ExprKind::QuestionAssign(l, r) => {
                    walk_expr(l, string_typed, out); walk_expr(r, string_typed, out);
                }
                ExprKind::Field(obj, _) => walk_expr(obj, string_typed, out),
                ExprKind::Call(callee, args) => {
                    walk_expr(callee, string_typed, out);
                    for a in args { walk_expr(&a.value, string_typed, out); }
                }
                ExprKind::MethodCall(obj, _, args) => {
                    walk_expr(obj, string_typed, out);
                    for a in args { walk_expr(&a.value, string_typed, out); }
                }
                ExprKind::GenericCall(callee, _, args) => {
                    walk_expr(callee, string_typed, out);
                    for a in args { walk_expr(&a.value, string_typed, out); }
                }
                ExprKind::Pipe(obj, _, args) => {
                    walk_expr(obj, string_typed, out);
                    for a in args { walk_expr(&a.value, string_typed, out); }
                }
                ExprKind::KernelLaunch { kernel, .. } => walk_expr(kernel, string_typed, out),
                ExprKind::TryElse(a, b) => { walk_expr(a, string_typed, out); walk_expr(b, string_typed, out); }
                ExprKind::TryElseBlock(body, else_body) => {
                    for s in body { walk_stmt(s, string_typed, out); }
                    for s in else_body { walk_stmt(s, string_typed, out); }
                }
                ExprKind::Array(items) | ExprKind::Tuple(items) | ExprKind::Set(items) => {
                    for it in items { walk_expr(it, string_typed, out); }
                }
                ExprKind::ArrayFill { value, count } => {
                    walk_expr(value, string_typed, out); walk_expr(count, string_typed, out);
                }
                ExprKind::ArrayAlloc { count } => walk_expr(count, string_typed, out),
                ExprKind::ArrayComp { expr, count, .. } => {
                    walk_expr(expr, string_typed, out); walk_expr(count, string_typed, out);
                }
                ExprKind::ArrayCompIter { expr, iter, .. } => {
                    walk_expr(expr, string_typed, out); walk_expr(iter, string_typed, out);
                }
                ExprKind::Dict(pairs) => {
                    for (k, v) in pairs { walk_expr(k, string_typed, out); walk_expr(v, string_typed, out); }
                }
                ExprKind::Range { start, end, .. } => {
                    walk_expr(start, string_typed, out); walk_expr(end, string_typed, out);
                }
                ExprKind::SliceRange { start, end, .. } => {
                    if let Some(s) = start { walk_expr(s, string_typed, out); }
                    if let Some(e) = end { walk_expr(e, string_typed, out); }
                }
                ExprKind::Cast(x, _) => walk_expr(x, string_typed, out),
                ExprKind::StringInterp(segs) => {
                    for seg in segs {
                        match seg {
                            StringSegment::Expr(e) | StringSegment::FormattedExpr(e, _) => walk_expr(e, string_typed, out),
                            StringSegment::Lit(_) => {}
                        }
                    }
                }
                _ => {}
            }
        }
        fn walk_cond_clause(c: &CondClause, string_typed: &std::collections::HashSet<String>, out: &mut std::collections::HashSet<String>) {
            match c {
                CondClause::Let(_, e) => walk_expr(e, string_typed, out),
                CondClause::LetPat(_, e) => walk_expr(e, string_typed, out),
                CondClause::Expr(e) => walk_expr(e, string_typed, out),
            }
        }
        fn walk_stmt(s: &Stmt, string_typed: &std::collections::HashSet<String>, out: &mut std::collections::HashSet<String>) {
            match s {
                Stmt::Let(l) => { if let Some(v) = &l.value { walk_expr(v, string_typed, out); } }
                Stmt::LetDestructure(l) => walk_expr(&l.value, string_typed, out),
                Stmt::Return(r) => { if let Some(e) = &r.value { walk_expr(e, string_typed, out); } }
                Stmt::Throw(t) => { if let Some(e) = &t.value { walk_expr(e, string_typed, out); } }
                Stmt::Break(_, Some(e)) => walk_expr(e, string_typed, out),
                Stmt::If(s) => {
                    for (cond, body) in &s.branches {
                        walk_expr(cond, string_typed, out);
                        for st in body { walk_stmt(st, string_typed, out); }
                    }
                    if let Some(eb) = &s.else_body { for st in eb { walk_stmt(st, string_typed, out); } }
                }
                Stmt::IfLet(s) => {
                    for c in &s.clauses { walk_cond_clause(c, string_typed, out); }
                    for st in &s.then_body { walk_stmt(st, string_typed, out); }
                    for branch in &s.elif_branches {
                        for c in &branch.clauses { walk_cond_clause(c, string_typed, out); }
                        for st in &branch.body { walk_stmt(st, string_typed, out); }
                    }
                    if let Some(eb) = &s.else_body { for st in eb { walk_stmt(st, string_typed, out); } }
                }
                Stmt::Match(m) => {
                    walk_expr(&m.subject, string_typed, out);
                    for arm in &m.arms {
                        if let Some(g) = &arm.guard { walk_expr(g, string_typed, out); }
                        match &arm.body {
                            MatchBody::Block(stmts) => for st in stmts { walk_stmt(st, string_typed, out); },
                            MatchBody::Expr(e) => walk_expr(e, string_typed, out),
                        }
                    }
                }
                Stmt::While(w) => {
                    walk_expr(&w.condition, string_typed, out);
                    for st in &w.body { walk_stmt(st, string_typed, out); }
                }
                Stmt::WhileLet(w) => {
                    walk_expr(&w.value, string_typed, out);
                    for st in &w.body { walk_stmt(st, string_typed, out); }
                }
                Stmt::DoWhile(d) => {
                    for st in &d.body { walk_stmt(st, string_typed, out); }
                    walk_expr(&d.condition, string_typed, out);
                }
                Stmt::Loop(l) => { for st in &l.body { walk_stmt(st, string_typed, out); } }
                Stmt::Wait(e, _) => walk_expr(e, string_typed, out),
                Stmt::For(f) => {
                    walk_expr(&f.iterable, string_typed, out);
                    for st in &f.body { walk_stmt(st, string_typed, out); }
                }
                Stmt::Guard(g) => {
                    match &g.cond {
                        GuardCond::Expr(e) => walk_expr(e, string_typed, out),
                        GuardCond::Clauses(cs) => for c in cs { walk_cond_clause(c, string_typed, out); },
                    }
                    for st in &g.else_body { walk_stmt(st, string_typed, out); }
                }
                Stmt::Try(t) => {
                    for st in &t.body { walk_stmt(st, string_typed, out); }
                    for cc in &t.catch_clauses { for st in &cc.body { walk_stmt(st, string_typed, out); } }
                }
                Stmt::Defer(body) => { for st in body { walk_stmt(st, string_typed, out); } }
                Stmt::Expr(e) => walk_expr(e, string_typed, out),
                Stmt::KernelBlock(k) => { for st in &k.body { walk_stmt(st, string_typed, out); } }
                Stmt::With(w) => { for st in &w.body { walk_stmt(st, string_typed, out); } }
                Stmt::Yield(e, _) => walk_expr(e, string_typed, out),
                _ => {}
            }
        }
        let mut out = std::collections::HashSet::new();
        for s in stmts { walk_stmt(s, &string_typed, &mut out); }
        out
    }

    /// Collect all `Bind(name)` leaves from a pattern into a set (for known_local_vars tracking).
    pub(crate) fn collect_pattern_binds(pat: &Pattern, out: &mut std::collections::HashSet<String>) {
        match pat {
            Pattern::Bind(name) => { out.insert(name.clone()); }
            Pattern::Some(inner) => Self::collect_pattern_binds(inner, out),
            Pattern::Variant(_, subs) | Pattern::Tuple(subs) => {
                for s in subs { Self::collect_pattern_binds(s, out); }
            }
            _ => {}
        }
    }

    /// The binding root of a subject that may be matched *by reference* instead of cloned:
    /// `(base, Some(field))` for a direct field read (`self.field`/`other.field`, or the bare
    /// implicit-self spelling, whose base is `self`), `(base, None)` for a plain local.
    fn ref_match_root(&self, subject: &Expr) -> Option<(String, Option<String>)> {
        match &subject.kind {
            ExprKind::Field(obj, f) => match &obj.kind {
                ExprKind::Var(b) => Some((b.clone(), Some(f.clone()))),
                _ => None,
            },
            ExprKind::Var(v) if self.resolve_self_field_type(subject).is_some() => {
                Some(("self".to_string(), Some(v.clone())))
            }
            ExprKind::Var(v) if v != "self"
                && !self.is_ref_binding(v)
                && !self.shared_ref_params.contains(v.as_str())
                && !matches!(self.local_type(v.as_str()).map(|t| t.without_mut()), Some(Type::Qualified(..))) =>
            {
                Some((v.clone(), None))
            }
            _ => None,
        }
    }

    /// The enum type of a `match`/`if let` subject, when it can be read off the subject itself.
    fn ref_match_subject_enum(&self, subject: &Expr) -> Option<String> {
        let is_enum = |n: &str| self.enum_variant_fields.keys().any(|k| k.strip_prefix(n).is_some_and(|r| r.starts_with("::")));
        self.resolve_expr_struct_type(subject).filter(|n| is_enum(n)).or_else(|| match &subject.kind {
            ExprKind::Var(v) => match self.local_type(v.as_str()).map(|t| t.without_mut()) {
                Some(Type::Named(n)) if is_enum(n) => Some(n.clone()),
                Some(Type::Optional(i)) => match i.without_mut() { Type::Named(n) if is_enum(n) => Some(n.clone()), _ => None },
                _ => None,
            },
            _ => None,
        })
    }

    /// Register the payload types of a by-reference `if let`/`while let` pattern for its body
    /// (`var_types`, `string_vars`, `var_struct_types`), so a read of a `ref` binding that
    /// needs an owned value (`return s`) is cloned. Returns what to restore afterwards.
    pub(crate) fn register_ref_pattern_types(&mut self, pat: &Pattern, subject: &Expr) -> RefPatternTypesScope {
        let subj_enum = self.ref_match_subject_enum(subject);
        let mut types: Vec<(String, Type)> = Vec::new();
        Self::collect_pattern_var_types(pat, &self.enum_variant_field_types, subj_enum.as_deref().or(self.match_subject_enum.as_deref()), &mut types);
        let mut scope = RefPatternTypesScope::default();
        for (name, ty) in types {
            scope.saved.push((
                name.clone(),
                self.var_types.get(&name).cloned(),
                self.string_vars.contains(&name),
                self.var_struct_types.get(&name).cloned(),
            ));
            if Self::is_string_type(&ty) { self.string_vars.insert(name.clone()); }
            if let Type::Named(n) = ty.without_mut() {
                if self.is_known_user_type(n.as_str()) { self.var_struct_types.insert(name.clone(), n.clone()); }
            }
            self.var_types.insert(name, ty);
        }
        scope
    }

    pub(crate) fn restore_ref_pattern_types(&mut self, scope: RefPatternTypesScope) {
        for (name, ty, was_str, st) in scope.saved {
            match ty { Some(t) => { self.var_types.insert(name.clone(), t); } None => { self.var_types.remove(&name); } }
            if was_str { self.string_vars.insert(name.clone()); } else { self.string_vars.remove(&name); }
            match st { Some(s) => { self.var_struct_types.insert(name, s); } None => { self.var_struct_types.remove(&name); } }
        }
    }

    /// An emitted subject read through a lock guard, a `RefCell` borrow or a counted handle:
    /// borrowing from it would keep the guard alive across the arms (deadlock-prone) or
    /// borrow a temporary — `ref_match_plan` is not applied to it.
    pub(crate) fn subject_text_blocks_ref_match(s: &str) -> bool {
        s.starts_with('&') || s.starts_with("Arc::") || s.starts_with("Rc::") || s.starts_with('{')
            || s.starts_with('(') || s.starts_with('*')
            || ["lock()", "borrow()", "borrow_mut()", "read()", "write()", ".get()", "unwrap"].iter().any(|k| s.contains(k))
    }

    /// Decide whether a payload-binding `match`/`if let` over a field or local can borrow its
    /// subject (`match &self.shape { &Shape::Poly(ref pts) => .. }`) instead of cloning the
    /// whole value. Returns the bindings to emit as `ref name` (the non-`Copy` ones — `Copy`
    /// payloads keep binding by value, so arithmetic/comparisons on them are unchanged), or
    /// `None` to keep the always-correct clone. Declines whenever borrowing could fail to
    /// compile: a binding of unknown/indirected type, a mutated binding, a nested or boxed
    /// sub-pattern, a whole-value binding, or an arm that could mutate (or move) the subject
    /// while the borrow is alive.
    pub(crate) fn ref_match_plan(
        &self,
        subject: &Expr,
        arms: &[RefMatchArm<'_>],
    ) -> Option<std::collections::HashSet<String>> {
        let (base, field) = self.ref_match_root(subject)?;
        fn shape_ok(p: &Pattern, top: bool) -> bool {
            match p {
                Pattern::Wildcard | Pattern::Lit(_) | Pattern::None => true,
                Pattern::Bind(n) => !top || n == "_",
                Pattern::Some(inner) => top && shape_ok(inner, true),
                Pattern::Variant(_, fs) => top && fs.iter().all(|f| matches!(f, Pattern::Wildcard | Pattern::Lit(_) | Pattern::Bind(_))),
                Pattern::Tuple(_) => false,
            }
        }
        let inferred = self.ref_match_subject_enum(subject);
        let subj_enum = inferred.as_deref().or(self.match_subject_enum.as_deref());
        let mut refs = std::collections::HashSet::new();
        for (pats, guard, stmts, body_expr) in arms {
            let mut bound = Vec::new();
            for p in pats.iter() {
                if !shape_ok(p, true) { return None; }
                Self::collect_pattern_bindings(p, &mut bound);
            }
            bound.retain(|b| b != "_");
            let mut boxed = Vec::new();
            let mut types: Vec<(String, Type)> = Vec::new();
            for p in pats.iter() {
                Self::collect_boxed_bindings(p, &self.enum_variant_field_types, &self.recursive_fields, subj_enum, &mut boxed);
                Self::collect_pattern_var_types(p, &self.enum_variant_field_types, subj_enum, &mut types);
            }
            if !boxed.is_empty() { return None; }
            let mut struct_map = std::collections::HashMap::new();
            for b in &bound {
                let ty = types.iter().find(|(n, _)| n == b).map(|(_, t)| t.without_mut())?;
                if Self::is_copy_type(ty) { continue; }
                match ty {
                    Type::Str | Type::Array(_) | Type::Dict(..) | Type::Set(_) => {}
                    Type::Named(n) if n == "string" => {}
                    Type::Named(n) if self.is_known_user_type(n.as_str()) => {
                        if self.struct_fields.contains_key(n.as_str()) {
                            struct_map.insert(b.clone(), n.clone());
                        }
                    }
                    _ => return None,
                }
                refs.insert(b.clone());
            }
            if !self.collect_mutated_bindings(&bound, &struct_map, false, stmts).is_empty() { return None; }
            // A `req` method holds `&self`: nothing in the arm can mutate a self field.
            if base == "self" && self.in_req_fn && self.in_struct_method { continue; }
            // Anything in the arm that could mutate or move the subject's root while the
            // borrow is alive: a method call on the root (`self.m()`, `s.m()`), an assignment
            // through it, a bare use of the root (passed whole somewhere), or — for a self
            // field — any mention of the matched field itself.
            let touched = std::cell::Cell::new(false);
            let bare_root = std::cell::Cell::new(0isize);
            let mut on_expr = |e: &mut Expr| match &e.kind {
                ExprKind::Var(v) if *v == base => bare_root.set(bare_root.get() + 1),
                ExprKind::Var(v) if base == "self" && field.as_deref() == Some(v.as_str()) => touched.set(true),
                ExprKind::Field(o, f) if matches!(&o.kind, ExprKind::Var(v) if *v == base) => {
                    bare_root.set(bare_root.get() - 1);
                    if field.as_deref() == Some(f.as_str()) && base == "self" { touched.set(true); }
                }
                ExprKind::MethodCall(o, _, _) if matches!(&o.kind, ExprKind::Var(v) if *v == base) => touched.set(true),
                ExprKind::Assign(t, _) | ExprKind::QuestionAssign(t, _) => {
                    let mut r = t.as_ref();
                    while let ExprKind::Field(o, _) | ExprKind::Index(o, _) = &r.kind {
                        r = o;
                    }
                    if matches!(&r.kind, ExprKind::Var(v) if *v == base) { touched.set(true); }
                }
                _ => {}
            };
            let mut on_stmt = |_: &mut Stmt| {};
            let mut w = crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt };
            if let Some(g) = guard { w.expr(&mut (*g).clone()); }
            if let Some(e) = body_expr { w.expr(&mut (*e).clone()); }
            w.stmts(&mut stmts.to_vec());
            if touched.get() || bare_root.get() > 0 { return None; }
        }
        Some(refs)
    }

    /// `pat` for a by-reference subject planned by `ref_match_plan`: `&Pattern` with the
    /// non-`Copy` bindings in `refs` written `ref name`. A pattern binding nothing is left to
    /// match ergonomics.
    pub(crate) fn emit_ref_pattern(&self, pat: &Pattern, refs: &std::collections::HashSet<String>) -> String {
        let mut bound = Vec::new();
        Self::collect_pattern_bindings(pat, &mut bound);
        if bound.iter().all(|b| b == "_") {
            return self.emit_pattern(pat);
        }
        fn rewrite(p: &Pattern, refs: &std::collections::HashSet<String>) -> Pattern {
            match p {
                Pattern::Bind(n) if refs.contains(n) => Pattern::Bind(format!("ref {}", n)),
                Pattern::Some(i) => Pattern::Some(Box::new(rewrite(i, refs))),
                Pattern::Variant(n, fs) => Pattern::Variant(n.clone(), fs.iter().map(|f| rewrite(f, refs)).collect()),
                other => other.clone(),
            }
        }
        format!("&{}", self.emit_pattern(&rewrite(pat, refs)))
    }

    /// True when any arm's guard or body mentions the variable `name`.
    fn match_arms_mention_var(arms: &[MatchArm], name: &str) -> bool {
        let found = std::cell::Cell::new(false);
        let mut on_expr = |e: &mut Expr| {
            if matches!(&e.kind, ExprKind::Var(n) if n == name) { found.set(true); }
        };
        let mut on_stmt = |_: &mut Stmt| {};
        let mut w = crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt };
        for arm in arms {
            if let Some(g) = &arm.guard { w.expr(&mut g.clone()); }
            match &arm.body {
                MatchBody::Expr(e) => w.expr(&mut e.clone()),
                MatchBody::Block(b) => w.stmts(&mut b.clone()),
            }
        }
        found.get()
    }

    pub(crate) fn emit_match(&mut self, s: &MatchStmt, is_last: bool) {
        let has_nil_arm = s.arms.iter().any(|arm| match &arm.body {
            MatchBody::Expr(e) => matches!(&e.kind, ExprKind::Nil),
            MatchBody::Block(stmts) => matches!(stmts.last(), Some(Stmt::Expr(e)) if matches!(&e.kind, ExprKind::Nil)),
        });
        let has_opt_arm = s.arms.iter().any(|arm| match &arm.body {
            MatchBody::Expr(e) => self.expr_produces_optional(e),
            MatchBody::Block(stmts) => self.body_produces_optional(stmts),
        });
        let is_optional_match = is_last && !self.fn_returns_void && (self.expected_optional || has_nil_arm || has_opt_arm);
        let prev_expected_opt = self.expected_optional;
        self.expected_optional = is_optional_match;
        // ── Special case: `match error:` with qualified enum-variant patterns ────────
        //
        // In the interpreter, `error` is the original thrown value (e.g. MyError::NotFound).
        // In the transpiler, `error` is Box<dyn Error> — direct match arms don't compile.
        //
        // When subject is `error` and the first non-wildcard arm pattern is a qualified
        // `Enum::Variant`, downcast error via BoringError before matching:
        //
        //   let __boring_error_typed = error.downcast_ref::<BoringError>()
        //     .and_then(|be| if let BoringError::Other(tid, inner) = be {
        //         if *tid == TypeId::of::<AppError>() { inner.as_any().downcast_ref::<AppError>() }
        //         else { None }
        //     } else { None });
        //   match __boring_error_typed {
        //     Some(AppError::NotFound) => body,    ← variant arms
        //     None => fallback,                    ← wildcard arm
        //   }
        //
        // This rewrite only applies when `error` is still the untyped `Box<dyn Error>`
        // from an untyped/generic catch. A typed `catch TypeName:` clause (for an enum
        // TypeName) has already downcast `error` to a concrete `&TypeName` reference
        // before this body is emitted (see emit_flow.rs's typed-catch dispatch) — in
        // that case `error_var_is_concrete_enum` is set and we must fall through to the
        // plain match below, since `error` has no `.downcast_ref::<BoringError>()` method.
        if let ExprKind::Var(vname) = &s.subject.kind {
            if vname == "error" && !self.error_var_is_concrete_enum {
                // Find enum type from first qualified variant pattern (name contains "::")
                let enum_type: Option<String> = s.arms.iter().find_map(|arm| {
                    arm.patterns.iter().find_map(|p| {
                        if let Pattern::Variant(name, _) = p {
                            name.split_once("::").map(|(et, _)| et.to_string())
                        } else { None }
                    })
                });

                if let Some(ref enum_ty) = enum_type {
                    // Emit the BoringError downcast to get Option<&EnumType>
                    self.line(&format!(
                        "let __boring_error_typed = error.downcast_ref::<BoringError>()\
                         .and_then(|__be| if let BoringError::Other(__tid, __boring_inner) = __be \
                         {{ if *__tid == std::any::TypeId::of::<{}>() \
                         {{ (**__boring_inner).as_any().downcast_ref::<{}>() }} \
                         else {{ None }} }} else {{ None }});",
                        enum_ty, enum_ty
                    ));

                    // Build a modified MatchStmt replacing the subject with __boring_error_typed
                    // and wrapping variant patterns in Some(…), wildcard → None.
                    let arms_transformed: Vec<MatchArm> = s.arms.iter().map(|arm| {
                        let new_pats: Vec<Pattern> = arm.patterns.iter().map(|p| match p {
                            Pattern::Wildcard => Pattern::Variant("None".into(), vec![]),
                            Pattern::Bind(_) => Pattern::Variant("None".into(), vec![]),
                            Pattern::Variant(name, subs) => {
                                // Rewrite qualified pattern: "AppError::NotFound" → Some(AppError::NotFound)
                                let inner = if subs.is_empty() {
                                    format!("Some({})", name)
                                } else {
                                    let sub_s: Vec<String> = subs.iter().map(|sp| match sp {
                                        Pattern::Bind(b) => b.clone(),
                                        Pattern::Wildcard => "_".into(),
                                        _ => "_".into(),
                                    }).collect();
                                    format!("Some({}({}))", name, sub_s.join(", "))
                                };
                                Pattern::Lit(LitPattern::Str(inner)) // use Str as a passthrough literal
                            }
                            other => other.clone(),
                        }).collect();
                        MatchArm { patterns: new_pats, guard: arm.guard.clone(), body: arm.body.clone(), line: arm.line, col: 0 }
                    }).collect();

                    // Emit the transformed match against __boring_error_typed
                    let use_value_body = is_last && !self.fn_returns_void;
                    self.line("match __boring_error_typed {");
                    self.indent += 1;
                    for arm in &arms_transformed {
                        for pat in &arm.patterns {
                            let pat_s = match pat {
                                Pattern::Lit(LitPattern::Str(s)) => s.clone(), // passthrough literal
                                Pattern::Variant(n, _) => n.clone(),
                                Pattern::Wildcard => "_".into(),
                                _ => "_".into(),
                            };
                            if let Some(guard) = &arm.guard {
                                self.line(&format!("{} if {} => {{", pat_s, self.emit_expr(guard)));
                            } else {
                                self.line(&format!("{} => {{", pat_s));
                            }
                        }
                        self.indent += 1;
                        match &arm.body {
                            MatchBody::Expr(e) => {
                                if use_value_body {
                                    let val = self.emit_expr_owned(e);
                                    if self.expected_optional && !self.expr_produces_optional(e) && val != "None" && !val.starts_with("Some(") {
                                        self.line(&format!("Some({})", val));
                                    } else if matches!(&e.kind, ExprKind::Nil) {
                                        self.line("None");
                                    } else {
                                        self.line(&val);
                                    }
                                } else {
                                    let val = self.emit_expr_owned(e);
                                    self.line(&format!("{};", val));
                                }
                            }
                            MatchBody::Block(stmts) => {
                                if use_value_body {
                                    if self.expected_optional {
                                        self.emit_body_optional_last(stmts);
                                    } else {
                                        self.emit_body(stmts);
                                    }
                                } else {
                                    self.emit_loop_body(stmts);
                                }
                            }
                        }
                        self.indent -= 1;
                        self.line("}");
                    }
                    self.indent -= 1;
                    self.line("}");
                    self.expected_optional = prev_expected_opt;
                    return;
                }
            }
        }

        // When the whole match is the last stmt in a value-returning function,
        // each arm body also returns its value — use emit_body instead of emit_loop_body.
        // For throws functions, emit_body produces `return Ok(expr)` for arm tails.
        let use_value_body = is_last && !self.fn_returns_void;

        // Detect if the match subject is a function type parameter being matched against
        // concrete struct types. Rust cannot match `S` (a type param) against struct patterns,
        // so we transform this into a std::any::Any downcast chain.
        // The subject variable name (e.g. `s`) may differ from the type parameter name (e.g. `S`),
        // so we look up the variable's type in var_types and check if *that* is a type param.
        let subj_is_type_param = if let ExprKind::Var(vname) = &s.subject.kind {
            if self.current_fn_type_params.contains(vname.as_str()) {
                // Variable name itself is a type param (unusual but possible)
                true
            } else {
                // Check if the variable's declared type is a type parameter.
                // Param types can be Type::Named("S") or Type::TypeParam("S").
                let ty_name = self.local_type(vname.as_str()).and_then(|t| match t {
                    Type::Named(n) => Some(n.as_str()),
                    Type::TypeParam(n) => Some(n.as_str()),
                    _ => None,
                });
                ty_name.map(|n| self.current_fn_type_params.contains(n)).unwrap_or(false)
            }
        } else {
            false
        };
        let has_struct_arm = subj_is_type_param && s.arms.iter().any(|arm| {
            arm.patterns.iter().any(|p| {
                if let Pattern::Variant(name, _) = p {
                    self.struct_fields.contains_key(name.as_str())
                } else {
                    false
                }
            })
        });

        if has_struct_arm {
            // Emit an Any-downcast chain instead of a match expression.
            let subj_var = if let ExprKind::Var(vname) = &s.subject.kind {
                vname.clone()
            } else {
                self.emit_expr(&s.subject)
            };
            let any_var = format!("__any_{}", subj_var);
            self.line(&format!("let {} = &{} as &dyn std::any::Any;", any_var, subj_var));
            let mut first = true;
            for arm in &s.arms {
                // Check if this arm's pattern is a struct type check.
                let struct_name = arm.patterns.iter().find_map(|p| {
                    if let Pattern::Variant(name, _) = p {
                        if self.struct_fields.contains_key(name.as_str()) {
                            return Some(name.clone());
                        }
                    }
                    None
                });
                let is_wildcard = arm.patterns.iter().any(|p| matches!(p, Pattern::Wildcard));

                let kw = if first { "if" } else { "} else if" };
                if let Some(sname) = struct_name {
                    self.line(&format!("{} {}.is::<{}>() {{", kw, any_var, sname));
                    self.indent += 1;
                    // Emit arm body.
                    match &arm.body {
                        MatchBody::Expr(e) => {
                            let expr_s = self.emit_expr(e);
                            if use_value_body {
                                if self.expected_optional && !self.expr_produces_optional(e) && expr_s != "None" && !expr_s.starts_with("Some(") {
                                    self.line(&format!("Some({})", expr_s));
                                } else if matches!(&e.kind, ExprKind::Nil) {
                                    self.line("None");
                                } else {
                                    self.line(&expr_s);
                                }
                            } else {
                                self.line(&format!("{};", expr_s));
                            }
                        }
                        MatchBody::Block(stmts) => {
                            if use_value_body {
                                if self.expected_optional {
                                    self.emit_body_optional_last(stmts);
                                } else {
                                    self.emit_body(stmts);
                                }
                            } else {
                                self.emit_loop_body(stmts);
                            }
                        }
                    }
                    self.indent -= 1;
                    first = false;
                } else if is_wildcard {
                    // Wildcard arm becomes the else branch.
                    self.line("} else {");
                    self.indent += 1;
                    match &arm.body {
                        MatchBody::Expr(e) => {
                            let expr_s = self.emit_expr(e);
                            if use_value_body {
                                if self.expected_optional && !self.expr_produces_optional(e) && expr_s != "None" && !expr_s.starts_with("Some(") {
                                    self.line(&format!("Some({})", expr_s));
                                } else if matches!(&e.kind, ExprKind::Nil) {
                                    self.line("None");
                                } else {
                                    self.line(&expr_s);
                                }
                            } else {
                                self.line(&format!("{};", expr_s));
                            }
                        }
                        MatchBody::Block(stmts) => {
                            if use_value_body {
                                if self.expected_optional {
                                    self.emit_body_optional_last(stmts);
                                } else {
                                    self.emit_body(stmts);
                                }
                            } else {
                                self.emit_loop_body(stmts);
                            }
                        }
                    }
                    self.indent -= 1;
                }
            }
            self.line("}");
            self.expected_optional = prev_expected_opt;
            return;
        }

        // Try to infer which enum type the match subject has, so patterns can be
        // qualified with the correct enum name when multiple enums share variant names.
        let inferred_enum = self.infer_match_enum(&s.subject, &s.arms);
        let prev_match_enum = self.match_subject_enum.clone();
        self.match_subject_enum = inferred_enum;

        let subj_raw = self.emit_expr(&s.subject);
        // Auto-clone: field accesses used as match subject would be moved out of the struct.
        // Covers both the explicit `self.field`/`obj.field` spelling (`ExprKind::Field`) and
        // the far more common implicit bare `field` spelling inside a method body (parsed as
        // a plain `ExprKind::Var`, indistinguishable from a real local at this syntax level) —
        // without the latter, `match some_field:` over a borrowed `&self`/`&mut self` field
        // tried to bind arms by value straight out of the borrow. See
        // docs/self-field-loop-match-borrow-bug.md.
        let subject_is_field_like = matches!(&s.subject.kind, ExprKind::Field(..))
            || self.resolve_self_field_type(&s.subject).is_some();
        // A *direct* field read — `self.field`/`other.field`, or the implicit bare-field
        // spelling of the same — as opposed to a nested chain (`self.inner.field`) or a
        // read through a temporary (a lock guard, a function call result). Only this
        // narrower shape is safe to match *by reference* instead of cloning: the receiver
        // (`self`/`other`) is a live binding for the whole statement, not a temporary that
        // could be dropped out from under the reference (see the Mutex-guard block below,
        // which this deliberately does not touch).
        let is_direct_field_access = match &s.subject.kind {
            ExprKind::Field(obj, _) => matches!(&obj.kind, ExprKind::Var(_)),
            ExprKind::Var(_) => self.resolve_self_field_type(&s.subject).is_some(),
            _ => false,
        };
        // When no arm pattern actually captures a variant's payload (bare variant tags,
        // wildcards, a `_` placeholder — "dispatch on the tag only", the common shape for a
        // state-machine-style match), nothing downstream needs to *own* the matched value:
        // a reference is always enough, since match ergonomics binds any (here,
        // nonexistent) pattern variables the same way whether the scrutinee is owned or
        // `&`. Skipping the clone mostly matters for a data-carrying enum (a
        // `Vec`/`Box`/nested-struct payload would otherwise be deep-copied on every call
        // just to read the tag) — a field-less enum already derives `Copy`, so its clone
        // was already free either way. An arm that DOES bind a variant's payload keeps the
        // unconditional clone below (the safe fallback) — reference-binding a payload would
        // need per-field mut/move analysis this doesn't attempt.
        let arms_bind_payload = s.arms.iter().any(|arm| {
            let mut bound = Vec::new();
            for p in &arm.patterns {
                Self::collect_pattern_bindings(p, &mut bound);
            }
            !bound.is_empty()
        });
        let subject_is_exempt_special_form = subj_raw.starts_with('&')
            || subj_raw.starts_with("Arc::")
            || subj_raw.starts_with("Rc::")
            || subj_raw.starts_with("{ let __g");
        // A payload-binding match over a direct field or a local that would otherwise be
        // cloned: borrow it instead when `ref_match_plan` proves it safe (`&Pat(ref x)`).
        let ref_plan = if arms_bind_payload && !subject_is_exempt_special_form && !Self::subject_text_blocks_ref_match(&subj_raw) {
            let arm_parts: Vec<RefMatchArm<'_>> = s.arms.iter().map(|a| match &a.body {
                MatchBody::Block(b) => (a.patterns.as_slice(), a.guard.as_ref(), b.as_slice(), None),
                MatchBody::Expr(e) => (a.patterns.as_slice(), a.guard.as_ref(), &[][..], Some(e)),
            }).collect();
            self.ref_match_plan(&s.subject, &arm_parts)
        } else {
            None
        };
        let field_ref_plan = if is_direct_field_access { ref_plan.clone() } else { None };
        let subj_raw = if field_ref_plan.is_some() {
            let bare = subj_raw.strip_suffix(".clone()").unwrap_or(subj_raw.as_str());
            format!("&{}", bare)
        } else if is_direct_field_access && !arms_bind_payload && !subject_is_exempt_special_form {
            // Strip any `.clone()` emit_expr already appended for the implicit bare-field
            // spelling (its own generic auto-clone, independent of match codegen) — the
            // borrow below makes it unnecessary.
            let bare = subj_raw.strip_suffix(".clone()").unwrap_or(subj_raw.as_str());
            format!("&{}", bare)
        } else if subject_is_field_like && !subj_raw.ends_with(".clone()") && !subject_is_exempt_special_form {
            format!("{}.clone()", subj_raw)
        } else {
            subj_raw
        };
        // If the match subject is Rc<T> or Arc<T>, dereference it so patterns can match T.
        let subj_ty = if let ExprKind::Var(vname) = &s.subject.kind {
            self.local_type(vname.as_str()).cloned()
        } else {
            None
        };
        let is_smart_ptr = matches!(&subj_ty, Some(Type::Qualified(_, q)) if matches!(q, OwnerQual::Shared) || q.is_owned_or_new());
        // Shared/actor params are passed as &Rc<T> / &Arc<T> — need double deref to reach T.
        let is_shared_ref_param = if let ExprKind::Var(vname) = &s.subject.kind {
            self.shared_ref_params.contains(vname.as_str())
        } else { false };
        // Arc<str> cannot be matched against &str patterns — emit `match &*var {` to coerce.
        let is_arc_str = matches!(&subj_ty, Some(Type::Str))
            || s.arms.iter().any(|arm| arm.patterns.iter().any(|p| matches!(p, Pattern::Lit(LitPattern::Str(_)))));
        let subj = if is_smart_ptr && is_shared_ref_param {
            format!("(**{})", subj_raw)
        } else if is_smart_ptr {
            format!("(*{})", subj_raw)
        } else if is_arc_str {
            format!("&*{}", subj_raw)
        } else {
            subj_raw
        };
        // When the match subject is `T?` (Option<T>), bare enum-variant patterns like
        // `Signal::BreakSignal(_)` must be wrapped in `Some(...)` to satisfy Rust's type checker.
        let subj_is_optional = matches!(&subj_ty, Some(Type::Optional(_)))
            || if let ExprKind::Var(vname) = &s.subject.kind {
                self.optional_vars.contains(vname.as_str())
            } else { false }
            // An optional struct field (`match cur:` / `match self.cur:` over `Tok? cur`).
            || (is_direct_field_access && self.expr_produces_optional(&s.subject));
        let arms_for_emit: Option<Vec<MatchArm>> = if subj_is_optional {
            let has_variant_arm = s.arms.iter().any(|arm| arm.patterns.iter().any(|p| {
                matches!(p, Pattern::Variant(_, _) | Pattern::Bind(_))
                    && !matches!(p, Pattern::None)
            }));
            if has_variant_arm {
                Some(s.arms.iter().map(|arm| {
                    let new_pats: Vec<Pattern> = arm.patterns.iter().map(|p| match p {
                        Pattern::Lit(LitPattern::Nil) | Pattern::None => p.clone(),
                        Pattern::Wildcard => p.clone(),
                        Pattern::Bind(n) if n == "_" => p.clone(),
                        Pattern::Variant(n, _) if matches!(n.as_str(), "Some" | "some" | "None" | "none") => p.clone(),
                        other => Pattern::Some(Box::new(other.clone())),
                    }).collect();
                    MatchArm { patterns: new_pats, guard: arm.guard.clone(), body: arm.body.clone(), line: arm.line, col: 0 }
                }).collect())
            } else {
                None
            }
        } else {
            None
        };
        let arms_ref: &[MatchArm] = arms_for_emit.as_deref().unwrap_or(&s.arms);

        // When the match subject holds a Mutex guard (e.g. `p.lock().unwrap().peek()`),
        // the guard lives for the entire match expression. If any match arm calls a function
        // that tries to lock the same Mutex, it deadlocks (std::sync::Mutex is not reentrant).
        // Fix: wrap in a block `{ expr }` so the guard is dropped before the arms execute.
        let subj = if subj.contains("lock().unwrap()") || subj.contains("borrow_mut()") || subj.contains("borrow()") {
            format!("{{ {} }}", subj)
        } else {
            subj
        };
        // Auto-clone the match subject when:
        // - it is a local optional var (optional_vars) with binding arms, AND
        // - there are non-wildcard binding arms that would partially move the subject.
        // This avoids E0382 "use of partially moved value" when the subject is also
        // used elsewhere after the match (e.g. as a return value in an else branch).
        let mut local_ref_plan: Option<std::collections::HashSet<String>> = None;
        let subj = if let ExprKind::Var(vname) = &s.subject.kind {
            let is_optional_var = self.optional_vars.contains(vname.as_str());
            let has_binding_arm = arms_ref.iter().any(|arm| arm.patterns.iter().any(|p| {
                matches!(p, Pattern::Variant(_, subs) if !subs.is_empty())
                    || matches!(p, Pattern::Some(inner) if matches!(inner.as_ref(), Pattern::Variant(_, subs) if !subs.is_empty()))
            }));
            // Same hazard for a plain owned enum local/param: a binding arm moves the payload
            // out of it, so an arm body (or guard) that mentions the subject again would hit
            // E0382 (`return v` in the fallthrough of `match v { V.Obj(inner): ... }`).
            let reused_in_arms = !is_optional_var && has_binding_arm && subj == *vname
                && !is_smart_ptr && !is_arc_str && Self::match_arms_mention_var(arms_ref, vname);
            // A subject declared outside an enclosing loop is matched again on every
            // iteration: a by-value binding arm would move the payload out on the first.
            let outer_in_loop = !is_optional_var && has_binding_arm && subj == *vname
                && !is_smart_ptr && !is_arc_str
                && self.loop_entry_locals.last().is_some_and(|entry|
                    entry.contains(vname.as_str()) || !self.known_local_vars.contains(vname.as_str()));
            // Mentioned again after the match (`last_use.rs`): the binding arm's partial move
            // would make that later read E0382.
            let reused_later = has_binding_arm && subj == *vname
                && !is_smart_ptr && !is_arc_str && self.is_reused_var(&s.subject);
            if (is_optional_var && has_binding_arm) || reused_in_arms || outer_in_loop || reused_later {
                if ref_plan.is_some() && subj == *vname && !is_smart_ptr && !is_arc_str && !self.is_ref_binding(vname) {
                    local_ref_plan = ref_plan.clone();
                    format!("&{}", vname)
                } else {
                    format!("{}.clone()", vname)
                }
            } else {
                subj
            }
        } else {
            subj
        };
        let ref_plan = field_ref_plan.or(local_ref_plan);
        // Bare `self` is always a reference in Rust (&Self/&mut Self) — matching it
        // triggers match ergonomics (implicit `ref`/`ref mut` binding mode), under which
        // an explicit `mut` binding modifier on a sub-pattern is a hard compile error
        // ("cannot mutably bind by value within an implicitly-borrowing pattern"). It's
        // also unnecessary there: a variant field bound this way is already `&mut T`
        // (inside a `&mut self` method — see `enum_has_mut_field`/`is_enum_self` in
        // emit_top.rs), so calling a `def` method straight through it needs no `mut` at
        // all. `emit_match_arm` uses this to skip its method-call-triggered `mut`
        // promotion in exactly that one case; a plain owned local (not `self`, not a
        // by-reference parameter) still needs it, since there the bound field is an owned
        // value moved out of the match, and Rust requires `let mut` to take `&mut` of it.
        let subject_is_self = subj == "self";
        let subject_is_ref = subject_is_self
            || matches!(&s.subject.kind, ExprKind::Var(vname) if subj == *vname && self.is_ref_binding(vname))
            || (is_smart_ptr && !matches!(&subj_ty, Some(Type::Qualified(_, OwnerQual::Owned))))
            || (is_direct_field_access && !arms_bind_payload && !subject_is_exempt_special_form);
        self.line(&format!("match {} {{", subj));
        self.indent += 1;
        for arm in arms_ref {
            self.emit_match_arm(arm, use_value_body, subject_is_self, subject_is_ref, ref_plan.as_ref());
        }
        self.indent -= 1;
        self.line("}");

        self.match_subject_enum = prev_match_enum;
        self.expected_optional = prev_expected_opt;
    }

    /// Infer the enum name for a match subject so we can qualify variant patterns.
    pub(crate) fn infer_match_enum(&self, subject: &Expr, arms: &[crate::ast::MatchArm]) -> Option<String> {
        // Strategy 1: subject is a named variable with a known type (from var_types).
        if let ExprKind::Var(vname) = &subject.kind {
            if let Some(ty) = self.local_type(vname.as_str()) {
                // Helper: extract the base type name, unwrapping smart-pointer qualifiers.
                let tname = match ty {
                    Type::Named(n) => Some(n.as_str()),
                    // MOpt'auto → Rc<MOpt>: extract "MOpt"
                    Type::Qualified(inner, _) => match inner.as_ref() {
                        Type::Named(n) => Some(n.as_str()),
                        _ => None,
                    },
                    // Optional(Named(n)) — unwrap the Option to get the inner enum name.
                    Type::Optional(inner) => match inner.as_ref() {
                        Type::Named(n) => Some(n.as_str()),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(tname) = tname {
                    if self.enum_variant_fields.keys().any(|k| k.starts_with(&format!("{}::", tname))) {
                        return Some(tname.to_string());
                    }
                }
            }
        }

        // Strategy 1b: subject is a struct field access — explicit (`self.signal`,
        // `obj.field`) or implicit (`signal` inside a method, meaning `self.signal`).
        // Strategy 1 above only looks at `var_types`, which never has an entry for a
        // field name (only for actual local bindings), so a match on a field whose enum
        // type has variant names shared with another enum previously fell straight
        // through to Strategy 4's ambiguous-intersection check and then to emit_pattern's
        // "last enum registered wins" fallback. resolve_expr_struct_type already knows
        // how to walk field chains and the same implicit-self-field rule emit_expr uses.
        if let Some(tname) = self.resolve_expr_struct_type(subject) {
            if self.enum_variant_fields.keys().any(|k| k.starts_with(&format!("{}::", tname))) {
                return Some(tname);
            }
        }

        // Strategy 2: look at the function parameter type for the subject variable.
        if let ExprKind::Var(vname) = &subject.kind {
            // fn_sigs is keyed by function name, not useful here directly.
            // Check if it's `self` — use self_type.
            if vname == "self" {
                // Could be matching on self in an enum method, but skip for now.
            }
        }

        // Strategy 3: look for function call that returns an enum type.
        if let ExprKind::Call(callee, _) = &subject.kind {
            if let ExprKind::Var(fn_name) = &callee.kind {
                if let Some(Type::Named(tname)) = self.fn_return_types.get(fn_name.as_str()) {
                    if self.enum_variant_fields.keys().any(|k| k.starts_with(&format!("{}::", tname))) {
                        return Some(tname.clone());
                    }
                }
            }
        }

        // Strategy 4: if all arm variant patterns uniquely belong to one enum, use it.
        // Collect all variant names from the arm patterns.
        let mut variant_names: Vec<String> = Vec::new();
        for arm in arms {
            for pat in &arm.patterns {
                collect_pattern_variants(pat, &mut variant_names);
            }
        }

        if variant_names.is_empty() {
            return None;
        }

        // Find enum(s) that contain all variant names.
        // Build a set of candidate enums.
        let mut candidates: Option<std::collections::HashSet<String>> = None;
        for vname in &variant_names {
            let enums_with_variant: std::collections::HashSet<String> = self.enum_variant_fields
                .keys()
                .filter(|k| k.ends_with(&format!("::{}", vname)))
                .filter_map(|k| k.split("::").next().map(|s| s.to_string()))
                .collect();
            if enums_with_variant.is_empty() {
                continue;
            }
            candidates = Some(match candidates.take() {
                None => enums_with_variant,
                Some(prev) => prev.intersection(&enums_with_variant).cloned().collect(),
            });
        }

        match candidates {
            Some(set) if set.len() == 1 => set.into_iter().next(),
            _ => None,
        }
    }

    pub(crate) fn emit_match_arm(&mut self, arm: &MatchArm, use_value_body: bool, subject_is_self: bool, subject_is_ref: bool, ref_plan: Option<&std::collections::HashSet<String>>) {
        // Collect bound variable names first so we can detect mutations in the arm body.
        let mut bound: Vec<String> = Vec::new();
        for p in &arm.patterns {
            Self::collect_pattern_bindings(p, &mut bound);
        }
        let mut newly_ref_bound: Vec<String> = Vec::new();
        // `ref_match_plan` collects the `ref` bindings of *all* arms by name, so a name bound
        // to a non-`Copy` payload in one arm (`BigFrac(n, _)`) would also turn a `Copy` payload
        // of the same name in another arm (`Frac(n, _)`) into a `&i64`. Narrow the plan to
        // what this arm's own patterns bind by reference.
        let arm_refs: Option<std::collections::HashSet<String>> = ref_plan.map(|refs| {
            let mut tys: Vec<(String, Type)> = Vec::new();
            for p in &arm.patterns {
                Self::collect_pattern_var_types(p, &self.enum_variant_field_types, self.match_subject_enum.as_deref(), &mut tys);
            }
            refs.iter()
                .filter(|n| tys.iter().find(|(b, _)| b == *n).is_none_or(|(_, t)| !Self::is_copy_type(t.without_mut())))
                .cloned()
                .collect()
        });
        let ref_plan = arm_refs.as_ref();
        if let Some(refs) = ref_plan {
            for b in bound.iter().filter(|b| refs.contains(*b)) {
                if self.ref_bound_vars.insert(b.clone()) {
                    newly_ref_bound.push(b.clone());
                }
            }
        } else if subject_is_ref {
            for b in &bound {
                if self.ref_bound_vars.insert(b.clone()) {
                    newly_ref_bound.push(b.clone());
                }
            }
        }
        // Infer types for match-arm bound variables from enum variant field types, ahead of
        // mutation detection below — resolving a bound name's struct type (e.g. a variant
        // field declared `mut Point`, docs/book.md) is needed there to tell a
        // `def` method call apart from a `req` one.
        // e.g. `Value.Int(a)` → var_types["a"] = Type::Int; `Value.Float(f)` → Type::Float64.
        let mut bound_types: Vec<(String, Type)> = Vec::new();
        for p in &arm.patterns {
            Self::collect_pattern_var_types(p, &self.enum_variant_field_types, self.match_subject_enum.as_deref(), &mut bound_types);
        }
        let mut bound_struct_map: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        for (name, ty) in &bound_types {
            if let Type::Named(struct_name) = ty.without_mut() {
                if self.struct_fields.contains_key(struct_name.as_str()) {
                    bound_struct_map.insert(name.clone(), struct_name.clone());
                }
            }
        }
        // Detect which bound vars are mutated (index-assigned, directly assigned, or have a
        // `def` method called through them) in the body.
        let mutated = match &arm.body {
            MatchBody::Block(stmts) => self.collect_mutated_bindings(&bound, &bound_struct_map, subject_is_self, stmts),
            MatchBody::Expr(_) => std::collections::HashSet::new(),
        };
        // Detect nested Box<T> variant sub-patterns and rewrite them to temp bindings.
        // e.g. `Wrap(A(n))` where Wrap's field is Box<NInner> → `Wrap(__boring_b0)` + nested match.
        let subj_enum_ref2 = self.match_subject_enum.as_deref();
        let mut box_counter = 0usize;
        let mut all_nested: Vec<(String, Pattern, NestedFieldUnwrap)> = vec![];
        let mut rewritten_pats: Vec<Pattern> = Vec::with_capacity(arm.patterns.len());
        for p in &arm.patterns {
            let (rp, nested) = self.rewrite_boxed_nested_variant(
                p, &self.enum_variant_field_types, subj_enum_ref2, &mut box_counter);
            all_nested.extend(nested);
            rewritten_pats.push(rp);
        }
        let effective_pats: &[Pattern] = if all_nested.is_empty() { &arm.patterns } else { &rewritten_pats };

        // Emit patterns, promoting mutated bindings to `mut name`.
        let pats: Vec<String> = effective_pats.iter().map(|p| match ref_plan {
            Some(refs) => self.emit_ref_pattern(p, refs),
            None => self.emit_pattern_with_mut(p, &mutated),
        }).collect();
        let pat_s = pats.join(" | ");
        // Register all bound variables from this arm's patterns in known_local_vars so that
        // field accesses like `s.name` on pattern-bound vars are not treated as module paths.
        // Must happen BEFORE the guard is emitted just below (`x if x < 0:` needs `x` to
        // already read as a known local when emitting the guard condition — otherwise a
        // bare guard reference to a pattern-bound name that happens to also be a promoted
        // top-level scalar `const` gets misread as that const instead of the binding,
        // confirmed via examples/hello.br's `match n: ... x if x < 0: "negative"`, which
        // wrongly emitted `x if X < 0` once top-level scalar consts started being
        // uppercased on every target, not just GPU ones).
        for b in &bound {
            self.known_local_vars.insert(b.clone());
        }
        let guard = arm.guard.as_ref().map(|g| format!(" if {}", self.emit_expr(g))).unwrap_or_default();
        let mut bound_structs: Vec<String> = Vec::new();
        let mut bound_optionals: Vec<String> = Vec::new();
        // Content-mutation bookkeeping for struct-typed bound names — mirrors `let`'s
        // unconditional `mut_checked_local_vars` + conditional `content_mutable_local_vars`
        // (emit_let.rs:880-888): once a bound name's struct type is known, it's always
        // "checked" (so `emit_method_call_fallback`'s def-on-non-mut diagnostic can fire for
        // an un-qualified variant field, exactly like it already does for a plain struct
        // field one level down — emit_methods.rs's "One level down" comment), and separately
        // "content-mutable" only when the variant field's declared type actually grants it
        // (`mut Type`, docs/book.md). Both scoped to this arm body and removed
        // afterward, like `bound_structs`.
        let mut bound_mut_checked: Vec<String> = Vec::new();
        let mut bound_dicts: Vec<String> = Vec::new();
        for (name, ty) in &bound_types {
            self.var_types.insert(name.clone(), ty.clone());
            if Self::is_string_type(ty) {
                self.string_vars.insert(name.clone());
            }
            // Register Dict-typed pattern vars so `expr_is_dict` recognizes a match-bound
            // dict (e.g. `Dict(fields): fields[key]`) and emits HashMap `.get(&key)` codegen
            // instead of falling through to the generic numeric-index codegen (`(key) as
            // usize` + `.get(idx)`), which doesn't even compile for a non-numeric key.
            // `let`/`var` locals and function params already do this (`dict_vars.insert` in
            // emit_let.rs / emit_top.rs) — match-arm bindings never did, so a variant field
            // declared `{K=V}` was silently mistreated as an array once bound by `match`.
            if matches!(ty.without_mut(), Type::Dict(..)) {
                self.dict_vars.insert(name.clone());
                bound_dicts.push(name.clone());
            }
            // Register Optional-typed pattern vars so they aren't double-wrapped in Some().
            if matches!(ty, Type::Optional(_)) {
                self.optional_vars.insert(name.clone());
                bound_optionals.push(name.clone());
            }
            // Register struct/enum-typed pattern vars so field accesses aren't mistaken for
            // JoinHandle, and so method dispatch recognizes an enum-typed variant field the
            // same way a struct-typed one already was (`is_known_user_type` covers both) —
            // e.g. `match wrap: W(b): b.position()` where `b`'s variant field type is itself
            // an enum with a `position()` method.
            if let Type::Named(struct_name) = ty.without_mut() {
                if self.is_known_user_type(struct_name.as_str()) {
                    self.var_struct_types.insert(name.clone(), struct_name.clone());
                    bound_structs.push(name.clone());
                    self.mut_checked_local_vars.insert(name.clone());
                    bound_mut_checked.push(name.clone());
                    if ty.grants_mut() {
                        self.content_mutable_local_vars.insert(name.clone());
                    }
                }
            }
        }
        // Register actor-typed pattern vars so field/method accesses get .borrow() wrapping.
        // These are scoped to this arm body and removed afterward.
        let mut bound_actors: Vec<String> = Vec::new();
        for (name, ty) in &bound_types {
            if matches!(ty.without_mut(), Type::Qualified(_, crate::ast::OwnerQual::Actor)) {
                bound_actors.push(name.clone());
                // Track actor-bound vars in var_mutex_types so emit_let_value knows they are
                // already Arc<Mutex<T>> and avoids double-wrapping them.
                self.var_mutex_types.insert(name.clone());
                match self.config.threading {
                    crate::transpiler::ThreadingMode::Single => { self.managed_refcell_vars.insert(name.clone()); }
                    crate::transpiler::ThreadingMode::Multi  => { self.managed_mutex_vars.insert(name.clone()); }
                }
            }
        }
        // `'guard` / `'guard'task` / `'actor'task` payloads: same registration as `'actor` above,
        // in the matching lock set, so a method call on the binding locks it instead of being
        // emitted on the Arc itself.
        let mut bound_guards: Vec<String> = Vec::new();
        let mut bound_lock_tasks: Vec<(String, bool)> = Vec::new();
        for (name, ty) in &bound_types {
            match ty.without_mut() {
                Type::Qualified(_, crate::ast::OwnerQual::Guard) => {
                    self.var_rwlock_types.insert(name.clone());
                    bound_guards.push(name.clone());
                }
                Type::Qualified(_, crate::ast::OwnerQual::GuardTask) => {
                    self.var_rwlock_task_types.insert(name.clone());
                    bound_lock_tasks.push((name.clone(), true));
                }
                Type::Qualified(_, crate::ast::OwnerQual::ActorTask) => {
                    self.var_mutex_task_types.insert(name.clone());
                    bound_lock_tasks.push((name.clone(), false));
                }
                _ => {}
            }
        }
        // Collect boxed bindings — pattern vars bound from recursive (Box<T>) fields.
        // We emit `let x = *x;` (or `let x = x.map(|b| *b);` for a `T?` field stored as
        // `Option<Box<T>>`) at the top of the arm body to auto-unbox them.
        let mut boxed_bindings: Vec<String> = Vec::new();
        let subj_enum_ref = self.match_subject_enum.as_deref();
        for p in &arm.patterns {
            Self::collect_boxed_bindings(p, &self.enum_variant_field_types, &self.recursive_fields, subj_enum_ref, &mut boxed_bindings);
        }
        // When there are nested indirection-wrapped variant sub-patterns, wrap the arm in
        // nested matches. e.g. `Wrap(__boring_b0)` with nested
        // [("__boring_b0", Pattern::Variant("A", [...]), Box)] emits:
        // `Wrap(__boring_b0) => match __boring_b0.as_ref() { A(n) => body, _ => unreachable!() }`
        // — or, for an Actor/Guard-wrapped field, `match __boring_b0.lock().unwrap() { ... }`
        // / `.borrow()` / `.read().unwrap()` instead of `.as_ref()` (see `NestedFieldUnwrap`).
        if !all_nested.is_empty() {
            self.line(&format!("{}{} => {{", pat_s, guard));
            self.indent += 1;
            // Emit nested matches, innermost first — each wraps the next.
            // For simplicity with one level of nesting, just emit one nested match.
            // Record the bound vars from the nested pattern so emit_body can see them.
            for (tmp_var, inner_pat, unwrap_kind) in &all_nested {
                // Save/restore match_subject_enum for inner context.
                let inner_enum = if let Pattern::Variant(vname, _) = inner_pat {
                    // Look up which enum this variant belongs to.
                    self.enum_variants.get(vname.as_str()).cloned()
                        .or_else(|| {
                            self.enum_variant_fields.keys()
                                .find(|k| k.ends_with(&format!("::{}", vname)))
                                .and_then(|k| k.split("::").next().map(|s| s.to_string()))
                        })
                } else { None };
                let prev_subj = self.match_subject_enum.clone();
                self.match_subject_enum = inner_enum;
                let inner_pat_s = self.emit_pattern(inner_pat);
                // Collect inner bindings to register in var_types.
                let mut inner_bound: Vec<String> = Vec::new();
                Self::collect_pattern_bindings(inner_pat, &mut inner_bound);
                for b in &inner_bound { self.known_local_vars.insert(b.clone()); }
                let mut inner_bound_types: Vec<(String, Type)> = Vec::new();
                Self::collect_pattern_var_types(inner_pat, &self.enum_variant_field_types, self.match_subject_enum.as_deref(), &mut inner_bound_types);
                for (n, t) in &inner_bound_types { self.var_types.insert(n.clone(), t.clone()); }
                // Actor/Guard access yields a lock guard (MutexGuard/RwLockReadGuard) or a
                // Ref<T> (RefCell::borrow()) — an extra `*` is needed to match through it to
                // the underlying T, unlike `.as_ref()` which already yields `&T`.
                let unwrap_expr = match unwrap_kind {
                    NestedFieldUnwrap::Box => format!("{}.as_ref()", tmp_var),
                    NestedFieldUnwrap::Actor => format!("*{}", self.actor_read_access(tmp_var)),
                    NestedFieldUnwrap::Guard => format!("*{}", self.guard_read_access(tmp_var)),
                };
                self.line(&format!("match {} {{", unwrap_expr));
                self.indent += 1;
                // Body of inner arm — temporarily disable in_throws so we don't emit Ok(...).
                let prev_throws = self.in_throws;
                self.in_throws = false;
                let body_s = match &arm.body {
                    MatchBody::Expr(e) => {
                        let expr_s = self.emit_expr(e);
                        if self.expected_optional && !self.expr_produces_optional(e) && expr_s != "None" && !expr_s.starts_with("Some(") {
                            format!("Some({})", expr_s)
                        } else if matches!(&e.kind, ExprKind::Nil) {
                            "None".to_string()
                        } else {
                            expr_s
                        }
                    }
                    MatchBody::Block(stmts) => {
                        // For block bodies we need a block expression.
                        let mut sub = self.make_sub();
                        sub.fn_return_ty = self.fn_return_ty.clone();
                        sub.fn_returns_void = self.fn_returns_void;
                        // Copy inner bound vars into sub.
                        for (n, t) in &inner_bound_types { sub.var_types.insert(n.clone(), t.clone()); }
                        if self.expected_optional {
                            sub.emit_body_optional_last(stmts);
                        } else {
                            sub.emit_body(stmts);
                        }
                        sub.out.trim_end_matches('\n').to_string()
                    }
                };
                self.in_throws = prev_throws;
                for b in &boxed_bindings { self.line(b); }
                self.line(&format!("{} => {},", inner_pat_s, body_s));
                self.line("_ => unreachable!(),");
                self.indent -= 1;
                self.line("}");
                self.match_subject_enum = prev_subj;
                for b in &inner_bound { self.known_local_vars.remove(b.as_str()); }
                for (n, _) in &inner_bound_types { self.var_types.remove(n.as_str()); }
            }
            self.indent -= 1;
            self.line("}");
        } else {
        match &arm.body {
            MatchBody::Expr(e) => {
                let expr_s = self.emit_expr(e);
                // If the enclosing function returns Option<T>, or match is in optional context,
                // wrap non-optional arm expressions in Some() so the caller doesn't need explicit `some(...)`.
                let expr_s = if (self.expected_optional || matches!(&self.fn_return_ty, Some(Type::Optional(_))))
                    && !self.expr_produces_optional(e)
                    && expr_s != "None"
                    && !expr_s.starts_with("Some(")
                    && !matches!(&e.kind, ExprKind::Nil)
                {
                    format!("Some({})", expr_s)
                } else if matches!(&e.kind, ExprKind::Nil) {
                    "None".to_string()
                } else {
                    expr_s
                };
                if boxed_bindings.is_empty() {
                    self.line(&format!("{}{} => {},", pat_s, guard, expr_s));
                } else {
                    // Can't emit let statements in expr position; wrap in a block.
                    self.line(&format!("{}{} => {{", pat_s, guard));
                    self.indent += 1;
                    for b in &boxed_bindings { self.line(b); }
                    self.line(&expr_s);
                    self.indent -= 1;
                    self.line("}");
                }
            }
            MatchBody::Block(stmts) => {
                self.line(&format!("{}{} => {{", pat_s, guard));
                self.indent += 1;
                for b in &boxed_bindings { self.line(b); }
                if use_value_body {
                    if self.expected_optional {
                        self.emit_body_optional_last(stmts);
                    } else {
                        self.emit_body(stmts);
                    }
                } else {
                    self.emit_loop_body(stmts);
                }
                self.indent -= 1;
                self.line("}");
            }
        }
        } // end else !all_nested.is_empty()
        for b in &bound {
            self.known_local_vars.remove(b.as_str());
        }
        for (name, _) in &bound_types {
            self.var_types.remove(name.as_str());
            self.string_vars.remove(name.as_str());
        }
        for name in &bound_dicts {
            self.dict_vars.remove(name.as_str());
        }
        for name in &bound_structs {
            self.var_struct_types.remove(name.as_str());
        }
        for name in &bound_mut_checked {
            self.mut_checked_local_vars.remove(name.as_str());
            self.content_mutable_local_vars.remove(name.as_str());
        }
        for name in &bound_optionals {
            self.optional_vars.remove(name.as_str());
        }
        for name in &bound_guards {
            self.var_rwlock_types.remove(name.as_str());
        }
        for (name, is_rw) in &bound_lock_tasks {
            if *is_rw { self.var_rwlock_task_types.remove(name.as_str()); }
            else { self.var_mutex_task_types.remove(name.as_str()); }
        }
        // Remove actor tracking added for this arm (scoped to the arm body).
        for name in &newly_ref_bound {
            self.ref_bound_vars.remove(name.as_str());
        }
        for name in &bound_actors {
            self.var_mutex_types.remove(name.as_str());
            self.managed_refcell_vars.remove(name.as_str());
            self.managed_mutex_vars.remove(name.as_str());
        }
    }

    /// Rewrite a match pattern that contains nested variant sub-patterns inside an
    /// indirection-wrapped field (`Box<T>`, or — in managed mode / explicit `'actor`/`'guard`
    /// — `Arc<Mutex<T>>`/`RefCell<T>`/`Arc<RwLock<T>>`).
    ///
    /// When a variant field type carries such a wrapper and the sub-pattern is itself a
    /// non-trivial Variant (not Bind/Wildcard), Rust cannot match directly. We replace the
    /// sub-pattern with a temp binding `__boring_bN` and return `(binding, original, unwrap_kind)`
    /// triples so the caller can emit a nested `match <unwrap>(__boring_bN) { inner => body }`,
    /// using the unwrap access appropriate to how that field is actually wrapped.
    fn rewrite_boxed_nested_variant(
        &self,
        pat: &Pattern,
        enum_variant_field_types: &std::collections::HashMap<String, Vec<Type>>,
        subject_enum: Option<&str>,
        counter: &mut usize,
    ) -> (Pattern, Vec<(String, Pattern, NestedFieldUnwrap)>) {
        let Pattern::Variant(name, fields) = pat else {
            return (pat.clone(), vec![]);
        };
        // Resolve the enum::variant key (same logic as collect_boxed_bindings).
        let field_tys_key = if enum_variant_field_types.contains_key(name.as_str()) {
            Some(name.as_str().to_string())
        } else if !name.contains("::") {
            let suffix = format!("::{}", name);
            let subject_key = subject_enum.and_then(|en| {
                let k = format!("{}::{}", en, name);
                if enum_variant_field_types.contains_key(k.as_str()) { Some(k) } else { None }
            });
            subject_key.or_else(|| {
                enum_variant_field_types.iter()
                    .filter(|(k, _)| k.ends_with(&suffix))
                    .max_by_key(|(_, v)| v.len())
                    .map(|(k, _)| k.clone())
            })
        } else { None };
        let Some(key) = field_tys_key else {
            return (pat.clone(), vec![]);
        };
        let field_types = &enum_variant_field_types[&key];
        let mut new_fields = fields.clone();
        let mut nested: Vec<(String, Pattern, NestedFieldUnwrap)> = vec![];
        for (i, sub_pat) in fields.iter().enumerate() {
            // A field that transitively references its own enum is always auto-boxed by
            // `emit_enum` (`Box<T>`, unconditionally — see emit_struct.rs's `emit_enum`),
            // regardless of its declared qualifier or the transpile mode.
            let rec_key = format!("{}::{}", key, i);
            let is_recursive = self.recursive_fields.contains(&rec_key);
            let unwrap_kind = if is_recursive {
                Some(NestedFieldUnwrap::Box)
            } else {
                match field_types.get(i) {
                    // `'owned`/`'new` (OwnerQual::is_owned_or_new): in managed mode this
                    // resolves to the Actor wrapper (`Arc<Mutex<T>>` multi / `RefCell<T>`
                    // single — see emit_top.rs's `emit_type` Union(NEW_MEMBERS) arm and
                    // `emit_managed_actor`), not `Box<T>` — `.as_ref()` doesn't exist on
                    // Mutex/RefCell. In strict mode it's still plain `Box<T>`.
                    Some(Type::Qualified(_, q)) if q.is_owned_or_new() => {
                        if self.config.mode == crate::transpiler::TranspileMode::Managed {
                            Some(NestedFieldUnwrap::Actor)
                        } else {
                            Some(NestedFieldUnwrap::Box)
                        }
                    }
                    // Explicit `'actor` / `'guard` on a variant field — always wrapped
                    // (Mutex/RefCell or RwLock/RefCell), independent of mode.
                    Some(Type::Qualified(_, OwnerQual::Actor)) => Some(NestedFieldUnwrap::Actor),
                    Some(Type::Qualified(_, OwnerQual::Guard)) => Some(NestedFieldUnwrap::Guard),
                    _ => None,
                }
            };
            let is_nested_variant = matches!(sub_pat, Pattern::Variant(_, _));
            if let (Some(kind), true) = (unwrap_kind, is_nested_variant) {
                let tmp = format!("__boring_b{}", *counter);
                *counter += 1;
                new_fields[i] = Pattern::Bind(tmp.clone());
                nested.push((tmp, sub_pat.clone(), kind));
            }
        }
        (Pattern::Variant(name.clone(), new_fields), nested)
    }

    /// Infer types for pattern-bound variables using enum_variant_field_types.
    /// e.g. Pattern::Variant("Value", "Int", [Bind("a")]) → ("a", Type::Int)
    /// Collect names of pattern bindings that are stored as Box<T> in the enum variant.
    /// These must be auto-unboxed (`let x = *x;`) at the start of the match arm body.
    /// `subject_enum` is the enum name of the match subject, used to prefer the right variant.
    fn collect_boxed_bindings(
        pat: &Pattern,
        enum_variant_field_types: &std::collections::HashMap<String, Vec<Type>>,
        recursive_fields: &std::collections::HashSet<String>,
        subject_enum: Option<&str>,
        out: &mut Vec<String>,
    ) {
        match pat {
            Pattern::Variant(qual_name, fields) => {
                // Try to find the enum variant key "Enum::Variant".
                // Prefer the match subject enum if available to avoid picking the wrong variant.
                let field_tys_key = if enum_variant_field_types.contains_key(qual_name.as_str()) {
                    Some(qual_name.as_str().to_string())
                } else if !qual_name.contains("::") {
                    let suffix = format!("::{}", qual_name);
                    // First, prefer the subject enum's variant if it exists.
                    let subject_key = subject_enum.and_then(|en| {
                        let k = format!("{}::{}", en, qual_name);
                        if enum_variant_field_types.contains_key(k.as_str()) { Some(k) } else { None }
                    });
                    subject_key.or_else(|| {
                        enum_variant_field_types.iter()
                            .filter(|(k, _)| k.ends_with(&suffix))
                            .max_by_key(|(_, v)| v.len())
                            .map(|(k, _)| k.clone())
                    })
                } else { None };
                if let Some(key) = field_tys_key {
                    let parts: Vec<&str> = key.splitn(2, "::").collect();
                    let (enum_name, variant_name) = if parts.len() == 2 { (parts[0], parts[1]) } else { return };
                    for (i, f) in fields.iter().enumerate() {
                        let rec_key = format!("{}::{}::{}", enum_name, variant_name, i);
                        if recursive_fields.contains(&rec_key) {
                            if let Pattern::Bind(name) = f {
                                let optional = matches!(
                                    enum_variant_field_types.get(&key).and_then(|t| t.get(i)).map(Type::without_mut),
                                    Some(Type::Optional(_))
                                );
                                out.push(if optional {
                                    format!("let {0} = {0}.map(|__boxed| *__boxed);", name)
                                } else {
                                    format!("let {0} = *{0};", name)
                                });
                            }
                        } else {
                            Self::collect_boxed_bindings(f, enum_variant_field_types, recursive_fields, subject_enum, out);
                        }
                    }
                }
            }
            Pattern::Some(inner) => Self::collect_boxed_bindings(inner, enum_variant_field_types, recursive_fields, subject_enum, out),
            Pattern::Tuple(fields) => {
                for f in fields { Self::collect_boxed_bindings(f, enum_variant_field_types, recursive_fields, subject_enum, out); }
            }
            _ => {}
        }
    }

    fn collect_pattern_var_types(
        pat: &Pattern,
        enum_variant_field_types: &std::collections::HashMap<String, Vec<Type>>,
        subject_enum: Option<&str>,
        out: &mut Vec<(String, Type)>,
    ) {
        match pat {
            Pattern::Variant(qual_name, fields) => {
                // qual_name may be "Enum::Variant" or just "Variant"; try both.
                // Also try all enums whose variant matches the unqualified name.
                let field_tys = enum_variant_field_types.get(qual_name.as_str())
                    .cloned()
                    .or_else(|| {
                        if !qual_name.contains("::") {
                            let suffix = format!("::{}", qual_name);
                            // Prefer the subject enum's variant if known, to avoid ambiguity
                            // (e.g. Stmt::Fn vs Value::Fn when matching on a Stmt).
                            if let Some(en) = subject_enum {
                                let subject_key = format!("{}::{}", en, qual_name);
                                if let Some(tys) = enum_variant_field_types.get(&subject_key) {
                                    return Some(tys.clone());
                                }
                            }
                            // Fallback: pick the variant with the most fields.
                            enum_variant_field_types.iter()
                                .filter(|(k, _)| k.ends_with(&suffix))
                                .max_by_key(|(_, v)| v.len())
                                .map(|(_, v)| v.clone())
                        } else { None }
                    })
                    .unwrap_or_default();
                for (i, f) in fields.iter().enumerate() {
                    if let Pattern::Bind(name) = f {
                        if let Some(ty) = field_tys.get(i) {
                            out.push((name.clone(), ty.clone()));
                        }
                    } else {
                        Self::collect_pattern_var_types(f, enum_variant_field_types, subject_enum, out);
                    }
                }
            }
            Pattern::Some(inner) => Self::collect_pattern_var_types(inner, enum_variant_field_types, subject_enum, out),
            Pattern::Tuple(fields) => {
                for f in fields { Self::collect_pattern_var_types(f, enum_variant_field_types, subject_enum, out); }
            }
            _ => {}
        }
    }

    pub(crate) fn collect_pattern_bindings(pat: &Pattern, out: &mut Vec<String>) {
        match pat {
            Pattern::Bind(n) => out.push(n.clone()),
            Pattern::Variant(_, fields) => {
                for f in fields { Self::collect_pattern_bindings(f, out); }
            }
            Pattern::Some(inner) => Self::collect_pattern_bindings(inner, out),
            Pattern::Tuple(fields) => {
                for f in fields { Self::collect_pattern_bindings(f, out); }
            }
            _ => {}
        }
    }

    /// Like `emit_pattern` but adds `mut` before each mutated binding name in the output string.
    /// Uses post-processing to avoid re-implementing enum qualification logic.
    pub(crate) fn emit_pattern_with_mut(&self, pat: &Pattern, mutated: &std::collections::HashSet<String>) -> String {
        let s = self.emit_pattern(pat);
        if mutated.is_empty() { return s; }
        let mut result = s;
        for name in mutated {
            // Insert `mut ` before the name in the common positional contexts within a pattern string.
            // Handles: `(name)`, `(name, `, `, name)`, `, name, `.
            let n = name.as_str();
            result = result
                .replace(&format!("({})", n), &format!("(mut {})", n))
                .replace(&format!("({}, ", n), &format!("(mut {}, ", n))
                .replace(&format!(", {})", n), &format!(", mut {})", n))
                .replace(&format!(", {}, ", n), &format!(", mut {}, ", n));
            // Also handle the case where the pattern IS just the name (top-level Bind).
            if result == *name {
                result = format!("mut {}", name);
            }
        }
        result
    }

    pub(crate) fn emit_pattern(&self, pat: &Pattern) -> String {
        match pat {
            Pattern::Wildcard   => "_".into(),
            Pattern::Bind(n)    => n.clone(),
            Pattern::None       => {
                // If the match subject is a user-defined enum with a `None` variant, qualify it.
                if let Some(enum_name) = &self.match_subject_enum {
                    let key = format!("{}::None", enum_name);
                    if self.enum_variant_fields.contains_key(&key) {
                        return format!("{}::None", enum_name);
                    }
                }
                "None".into()
            }
            Pattern::Some(inner) => {
                // If the match subject is a user-defined enum with a `Some` variant,
                // qualify the pattern as `EnumName::Some(...)`.
                let inner_s = self.emit_pattern(inner);
                let wildcard = matches!(inner.as_ref(), Pattern::Wildcard);
                if let Some(enum_name) = &self.match_subject_enum {
                    let key = format!("{}::Some", enum_name);
                    if self.enum_variant_fields.contains_key(&key) {
                        if wildcard {
                            return format!("{}::Some(_)", enum_name);
                        } else {
                            return format!("{}::Some({})", enum_name, inner_s);
                        }
                    }
                }
                // Boring Optional — standard Rust Option pattern
                if wildcard { "Some(_)".into() } else { format!("Some({})", inner_s) }
            }
            Pattern::Lit(lit)   => match lit {
                LitPattern::Int(n)  => n.to_string(),
                LitPattern::Float(f) => {
                    let s = format!("{}", f);
                    if s.contains('.') || s.contains('e') || s.contains('E') { s }
                    else { format!("{}.0", s) }
                }
                LitPattern::Str(s)  => format!("\"{}\"", crate::transpiler::helpers::escape_str(s)),
                LitPattern::Bool(b) => b.to_string(),
                LitPattern::Nil     => "None".into(),
            },
            Pattern::Variant(name, fields) => {
                // Pre-qualified pattern `Enum::Variant` (written as `Enum.Variant` in Boring) —
                // emit verbatim, skip all lookup / re-qualification logic.
                if name.contains("::") {
                    // `Slot.Full(p)` of a qualifier-generic enum that `qual_infer` left open: it
                    // means the instance of the match subject.
                    let mut name = name.clone();
                    if let (Some((pre, var)), Some(subj)) = (name.split_once("::"), self.match_subject_enum.as_deref()) {
                        let is_instance = self.global_instantiations.get(pre)
                            .is_some_and(|v| v.iter().any(|i| i.is_enum && i.mangled == subj));
                        if is_instance { name = format!("{subj}::{var}"); }
                    }
                    return if fields.is_empty() {
                        name
                    } else {
                        let fs: Vec<String> = fields.iter().map(|p| self.emit_pattern(p)).collect();
                        format!("{}({})", name, fs.join(", "))
                    };
                }
                // `Some(x)` and `None` — treat as Option patterns ONLY when the match
                // subject is not a user-defined enum that has a real `Some`/`None` variant.
                let subject_has_variant = self.match_subject_enum.as_deref().map(|en| {
                    self.enum_variant_fields.contains_key(&format!("{}::{}", en, name))
                }).unwrap_or(false);
                if !subject_has_variant {
                    if (name == "Some" || name == "some") && fields.len() == 1 {
                        return format!("Some({})", self.emit_pattern(&fields[0]));
                    }
                    if (name == "None" || name == "none") && fields.is_empty() {
                        return "None".into();
                    }
                }
                // If the name is a variant of the match subject enum, prefer the variant
                // interpretation — even if a struct with the same name exists.
                let is_subject_variant = self.match_subject_enum.as_deref().map(|en| {
                    self.enum_variant_fields.contains_key(&format!("{}::{}", en, name))
                }).unwrap_or(false);

                // Check if this is a struct (not an enum variant) — only when not a subject variant.
                if !is_subject_variant {
                if let Some(field_names) = self.struct_fields.get(name.as_str()) {
                    // Struct destructuring: `Point2D { x, y }` or `Point2D { x: a, y: _ }`
                    if fields.is_empty() {
                        // Type-check-only pattern: `Point2D { .. }`
                        return format!("{} {{ .. }}", name);
                    }
                    let pairs: Vec<String> = fields.iter().enumerate().map(|(i, pat)| {
                        let fname = field_names.get(i).map(|(n, _)| n.as_str()).unwrap_or("_");
                        match pat {
                            Pattern::Wildcard => format!("{}: _", fname),
                            Pattern::Bind(b) if b == fname => fname.to_string(),
                            Pattern::Bind(b) => format!("{}: {}", escape_rust_keyword(fname), b),
                            _ => format!("{}: {}", escape_rust_keyword(fname), self.emit_pattern(pat)),
                        }
                    }).collect();
                    return format!("{} {{ {} }}", name, pairs.join(", "));
                }
                } // end !is_subject_variant
                // Qualify with enum name: `Num(v)` → `ExprEnum::Num(v)`
                // Priority: 1) use the inferred enum from match subject (match_subject_enum)
                //           2) disambiguate by field count (tuple vs unit variant)
                //           3) fall back to last-registered enum_variants entry
                let qualified = if let Some(subject_enum) = &self.match_subject_enum {
                    // Use the inferred enum from the match context.
                    let key = format!("{}::{}", subject_enum, name);
                    if self.enum_variant_fields.contains_key(&key) {
                        format!("{}::{}", subject_enum, name)
                    } else if let Some(enum_name) = self.enum_variants.get(name) {
                        format!("{}::{}", enum_name, name)
                    } else {
                        name.clone()
                    }
                } else if let Some(enum_name) = self.enum_variants.get(name) {
                    if !fields.is_empty() {
                        // Check if the mapped enum's variant actually has fields.
                        let mapped_key = format!("{}::{}", enum_name, name);
                        let mapped_has_fields = self.enum_variant_fields.get(&mapped_key)
                            .map(|f| !f.is_empty())
                            .unwrap_or(false);
                        if !mapped_has_fields {
                            // Look for another enum that has this variant with fields.
                            let alt = self.enum_variant_fields.iter()
                                .find(|(k, v)| {
                                    k.ends_with(&format!("::{}", name)) && !v.is_empty()
                                })
                                .and_then(|(k, _)| k.split("::").next().map(|s| s.to_string()));
                            if let Some(alt_enum) = alt {
                                format!("{}::{}", alt_enum, name)
                            } else {
                                format!("{}::{}", enum_name, name)
                            }
                        } else {
                            format!("{}::{}", enum_name, name)
                        }
                    } else {
                        format!("{}::{}", enum_name, name)
                    }
                } else {
                    name.clone()
                };
                if fields.is_empty() {
                    // Check if the qualified variant is actually a tuple variant (has fields in Rust).
                    // If so, emit `Variant(..)` to match all fields (Boring unit pattern = wildcard).
                    let variant_has_fields = self.enum_variant_fields
                        .get(&qualified)
                        .map(|f| !f.is_empty())
                        .unwrap_or(false);
                    if variant_has_fields {
                        format!("{} (..)", qualified)
                    } else {
                        qualified
                    }
                } else {
                    let fs: Vec<String> = fields.iter().map(|p| self.emit_pattern(p)).collect();
                    format!("{}({})", qualified, fs.join(", "))
                }
            }
            Pattern::Tuple(elems) => {
                let es: Vec<String> = elems.iter().map(|p| self.emit_pattern(p)).collect();
                format!("({})", es.join(", "))
            }
        }
    }

}

/// What `register_ref_pattern_types` overwrote: per name, its previous `var_types` entry,
/// `string_vars` membership and `var_struct_types` entry.
#[derive(Default)]
pub(crate) struct RefPatternTypesScope {
    saved: Vec<(String, Option<Type>, bool, Option<String>)>,
}
