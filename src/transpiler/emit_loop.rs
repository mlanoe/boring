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

/// Snapshot of every piece of clone-tracking/type state
/// `Transpiler::register_optional_binding_type`/`unregister_optional_binding_type`
/// (emit_match.rs) can touch for one variable name. Used only by `emit_while_let`'s
/// self-referencing shorthand branch below: unlike every other `if let`/`while let`
/// binding form, whose bound name is a fresh loop/branch-scoped local that can just
/// be registered on entry and blindly unregistered on exit, the shorthand's bound
/// name IS the outer `var` binding (`while let v:` ≡ `while let v = v:`) — so
/// "unregister" must restore whatever tracking the outer binding already carried
/// before the loop shadowed it with the unwrapped inner type, not wipe it to
/// nothing.
struct OptionalBindingSnapshot {
    known_local_vars: bool,
    mut_checked_local_vars: bool,
    content_mutable_local_vars: bool,
    var_types: Option<Type>,
    var_struct_types: Option<String>,
    string_vars: bool,
    optional_vars: bool,
    var_mutex_types: bool,
    managed_refcell_vars: bool,
    managed_mutex_vars: bool,
}

fn set_membership(set: &mut std::collections::HashSet<String>, name: &str, present: bool) {
    if present { set.insert(name.to_string()); } else { set.remove(name); }
}

impl Transpiler {
    fn snapshot_optional_binding(&self, name: &str) -> OptionalBindingSnapshot {
        OptionalBindingSnapshot {
            known_local_vars: self.known_local_vars.contains(name),
            mut_checked_local_vars: self.mut_checked_local_vars.contains(name),
            content_mutable_local_vars: self.content_mutable_local_vars.contains(name),
            var_types: self.local_type(name).cloned(),
            var_struct_types: self.local_struct(name),
            string_vars: self.string_vars.contains(name),
            optional_vars: self.optional_vars.contains(name),
            var_mutex_types: self.is_mutex_local(name),
            managed_refcell_vars: self.managed_refcell_vars.contains(name),
            managed_mutex_vars: self.managed_mutex_vars.contains(name),
        }
    }

    fn restore_optional_binding(&mut self, name: &str, snap: OptionalBindingSnapshot) {
        set_membership(&mut self.known_local_vars, name, snap.known_local_vars);
        set_membership(&mut self.mut_checked_local_vars, name, snap.mut_checked_local_vars);
        set_membership(&mut self.content_mutable_local_vars, name, snap.content_mutable_local_vars);
        match snap.var_types {
            Some(t) => { self.var_types.insert(name.to_string(), t); }
            None => { self.var_types.remove(name); }
        }
        match snap.var_struct_types {
            Some(t) => { self.var_struct_types.insert(name.to_string(), t); }
            None => { self.var_struct_types.remove(name); }
        }
        set_membership(&mut self.string_vars, name, snap.string_vars);
        set_membership(&mut self.optional_vars, name, snap.optional_vars);
        set_membership(&mut self.var_mutex_types, name, snap.var_mutex_types);
        set_membership(&mut self.managed_refcell_vars, name, snap.managed_refcell_vars);
        set_membership(&mut self.managed_mutex_vars, name, snap.managed_mutex_vars);
    }

    /// Best-effort resolution of an expression's static Boring type, for the
    /// two shapes relevant to for-loop auto-enumerate detection: a plain
    /// local variable/parameter, and a struct field access. Returns `None`
    /// when the type can't be determined from local bookkeeping (e.g. a
    /// method-call result) — callers must treat that as "unknown", not
    /// "definitely not a dict/tuple-array".
    fn resolve_iterable_type(&self, expr: &Expr) -> Option<Type> {
        match &expr.kind {
            // `.or_else(bare_self_field_type)`: a bare identifier naming one of the
            // struct's own fields (implicit `self.field`) isn't in `var_types`/
            // `fn_current_params` at all — without this fallback a `{K=V}` dict field
            // referenced bare was invisible to the dict-shape check below, so a 2-var
            // `for k, v in dict_field:` wrongly fell through to the array auto-enumerate
            // path. See docs/self-field-loop-match-borrow-bug.md (repro 2).
            ExprKind::Var(v) => self.local_type(v.as_str())
                .or_else(|| self.fn_current_params.get(v.as_str()))
                .cloned()
                .or_else(|| self.bare_self_field_type(v)),
            ExprKind::Field(inner, field) => {
                let owner_ty = self.resolve_expr_struct_type(inner)?;
                self.struct_fields.get(owner_ty.as_str())?
                    .iter().find(|(fname, _)| fname == field)
                    .map(|(_, fty)| fty.clone())
            }
            _ => None,
        }
    }

    /// Shape check on an expression's own syntax only (no variable lookups):
    /// `Some(true)`/`Some(false)` when the expression is itself one of the
    /// telltale tuple-or-not shapes, `None` when it's some other kind of
    /// expression entirely (a method call, a field access, ...) and the
    /// caller needs to fall back to type-based resolution instead.
    fn literal_shape_is_tuples(&self, e: &Expr) -> Option<bool> {
        match &e.kind {
            // `.enumerate()`/`.zip(...)` already produce tuples.
            ExprKind::MethodCall(_, method, _) if method == "enumerate" || method == "zip" => Some(true),
            // Array literal: tuple-shaped iff its elements are tuple literals,
            // e.g. `[(1, "one"), (2, "two")]` vs. `[10, 20, 30]`.
            ExprKind::Array(elems) => Some(elems.first().is_some_and(|el| matches!(el.kind, ExprKind::Tuple(_)))),
            // Dict literal: `{"a" = 1}` — HashMap iteration already yields (K, V).
            ExprKind::Dict(_) => Some(true),
            _ => None,
        }
    }

    /// True when a `for <a>, <b> in <iterable>:` iterable is already
    /// tuple-shaped (a dict, an array of tuples, or an external generic
    /// container — e.g. a Bevy-ECS-style `Query<(mut Transform&, Sprite&)>`
    /// parameter — whose sole type argument is itself a tuple) — i.e. the
    /// two loop variables should destructure each item directly, per
    /// docs/book.md's "`for` with index — auto-enumerate" rule. False (or
    /// unknown, which callers treat the same as false) means the two-var
    /// form is the auto-enumerate shorthand (`for i, v in arr:` ≡
    /// `for i, v in arr.enumerate():`) and needs an explicit `.enumerate()`
    /// injected, since — unlike the tree-walk interpreter, which decides
    /// per item at runtime — the transpiler has to decide once, statically.
    fn iterable_yields_tuples(&self, iterable: &Expr) -> bool {
        if let Some(shape) = self.literal_shape_is_tuples(iterable) {
            return shape;
        }
        // A local variable: check the dict tracking set (populated even for
        // unannotated `var scores = {...}` bindings — see emit_let.rs), then
        // fall back to its recorded initializer's own literal shape (covers
        // `let pairs = [(1, "one"), ...]` with no type annotation, which
        // `var_types`/`resolve_iterable_type` below can't see at all).
        // A call to a free function imported with `use` (`for p, b in analyze(text.chars()):`):
        // an external iterator Boring cannot see the item type of. Two loop variables
        // destructure its tuple items (the Query/`Res` precedent below), never auto-enumerate.
        if let ExprKind::Call(callee, _) = &iterable.kind {
            if let ExprKind::Var(name) = &callee.kind {
                let suffix = format!("::{name}");
                if self.is_imported_external_fn(name)
                    && self.emitted_external_uses.iter().any(|u| u.ends_with(&suffix))
                {
                    return true;
                }
            }
        }
        if let ExprKind::Var(v) = &iterable.kind {
            if self.dict_vars.contains(v.as_str()) { return true; }
            if let Some(shape) = self.local_init_expr(v.as_str())
                .and_then(|init| self.literal_shape_is_tuples(init))
            {
                return shape;
            }
        }
        // Last resort: an explicit type annotation (local var, param, or
        // struct field — the latter is how the kernel-field case, e.g.
        // `for i, v in k.y:` where `y` is a declared `[float32]'unified`, gets
        // proven non-tuple without ever touching `var_types`/`dict_vars`).
        //
        // `tuple_slot_mut_flags` is reused here (not just for `mut`-prefix
        // emission below) as the general "does this type's item shape have a
        // tuple at its core" probe: it already unwraps `Array`/`Optional`/
        // `Mut`/`Qualified`, and — critically — a one-arg `Generic` type
        // (`Query<(mut Transform&, Sprite&)>`), which a plain
        // `Type::Array(Tuple)` match can't see at all. Without this, any
        // external generic whose "tuple" is actually a component-destructuring
        // pattern (not an index/value pair) fell through to `false` and got
        // wrongly `.enumerate()`-wrapped, since `Query`/`Res`-style types have
        // no `.iter()` returning `(usize, Item)` pairs — see the regression
        // this guards, `tests/for_loop_mut_tuple.rs`.
        // `.without_mut()` before the `Dict` match below: a content-mutable dict field
        // (`mut {K=V}` / `var mut {K=V}` — the common resource-struct idiom, e.g.
        // `var mut {string=int} table`) resolves through `resolve_iterable_type` (both
        // the bare-self-field and the explicit `obj.field` branches) as
        // `Type::Mut(Dict(K, V))`, not a bare `Type::Dict`. Matching the wrapped form
        // directly always missed, and `tuple_slot_mut_flags()` doesn't fill the gap
        // either — it unwraps `Mut` but has no `Type::Dict` arm of its own (by design;
        // dicts have no per-slot `mut` to report there), so it falls through to `None`
        // for a dict either way. Net effect: a 2-var `for id, v in table:` loop over
        // such a field wrongly fell through to the array-style auto-enumerate rewrite
        // below (`v` ending up bound to the whole `(id, v)` tuple instead of just the
        // value) even though the field access itself was correctly identified as a
        // borrowed dict elsewhere (`emit_for`'s own `self_field_ty`/`is_borrowed_
        // collection_field`, which already calls `.without_mut()`) — that later,
        // correctly-typed `.clone().into_iter()` base then got re-wrapped in
        // `.enumerate().map(|(i, v)| (i as isize, v))` by `needs_auto_enumerate` here.
        // See docs/self-field-loop-match-borrow-bug.md (repro 2b: a *content-mutable*
        // dict field specifically, as opposed to repro 2's plain, non-`mut` one).
        let resolved = self.resolve_iterable_type(iterable);
        matches!(resolved.as_ref().map(|ty| ty.without_mut()), Some(Type::Dict(_, _)))
            || resolved.as_ref().is_some_and(|ty| ty.tuple_slot_mut_flags().is_some())
    }

    pub(crate) fn emit_while(&mut self, s: &WhileStmt) {
        let cond = self.emit_expr(&s.condition);
        self.line(&format!("while {} {{", cond));
        self.indent += 1;
        self.emit_loop_body(&s.body);
        self.indent -= 1;
        self.line("}");
    }

    pub(crate) fn emit_while_let(&mut self, s: &WhileLetStmt) {
        // Self-referencing shorthand: `while let v:` ≡ `while let v = v:` (book.md).
        // The condition and the loop-bound name are the SAME outer `var` — naively
        // emitting `while let Some(v) = v { ...; v = next; }` shadows the outer
        // `Option`-typed `v` with the loop-pattern's own unwrapped `v`, so a body
        // reassignment (the documented idiom for advancing to the next value)
        // writes to the wrong Rust binding and either fails to type-check or is a
        // silent no-op that hangs the loop. Give the outer binding a distinct
        // internal Rust name for the duration of this loop instead.
        let self_shorthand = s.pattern.is_none()
            && matches!(&s.value.kind, ExprKind::Var(n) if n == &s.name);
        if self_shorthand {
            let outer = format!("__wl_{}", s.name);
            let val = self.emit_expr(&s.value);
            self.line("{");
            self.indent += 1;
            self.line(&format!("let mut {} = {};", outer, val));
            // The loop-bound name IS the outer binding, so — unlike every other
            // while-let/if-let form below, whose bound name is a fresh loop/
            // branch-scoped local — registering it here shadows whatever
            // clone-tracking the outer binding already carried (e.g. `var line =
            // readLine()`'s own `Optional(string)` entry) with the unwrapped
            // inner type for the loop body's duration. Snapshot it first so it
            // can be restored verbatim once the loop exits, instead of either
            // leaking the shadowed inner-type tracking past the loop or wiping
            // out the outer binding's own pre-loop tracking entirely.
            let snapshot = self.snapshot_optional_binding(&s.name);
            self.register_optional_binding_type(&s.name, &s.value);
            self.line(&format!("while let Some({}) = {} {{", s.name, outer));
            self.indent += 1;
            let prev = self.while_let_redirect.insert(s.name.clone(), outer.clone());
            // See `while_let_break_sync`'s doc comment: `emit_stmt`'s `Stmt::Break`
            // arm reads this to refill `outer` before an early exit, since the
            // loop head's `while let Some(name) = outer` match leaves `outer`
            // moved-from for the rest of the iteration otherwise. Always `None`
            // here already (the caller in `emit_stmt` clears it for every
            // loop-producing statement, this one included) — save/restore
            // anyway rather than assuming that invariant holds at every caller.
            let prev_break_sync = self.while_let_break_sync.replace((s.name.clone(), outer.clone()));
            self.emit_loop_body(&s.body);
            self.while_let_break_sync = prev_break_sync;
            match prev {
                Some(p) => { self.while_let_redirect.insert(s.name.clone(), p); }
                None => { self.while_let_redirect.remove(&s.name); }
            }
            self.restore_optional_binding(&s.name, snapshot);
            self.indent -= 1;
            self.line("}");
            // Write the final (`None`) state back to the outer binding, so code
            // after the loop sees the same value a real `while let` head would
            // leave it in.
            self.line(&format!("{} = {};", val, outer));
            self.indent -= 1;
            self.line("}");
            return;
        }
        let val = self.emit_expr(&s.value);
        if let Some(pat) = &s.pattern {
            let pat = &self.letpat_effective(pat, &s.value);
            // `while let Some(x) = expr:` — explicit pattern form
            //
            // Mirror `if let`'s own `CondClause::LetPat` handling (emit_match.rs) — a
            // field-like scrutinee (`self.field`/`other.field`, or the bare implicit-self
            // spelling) must not be moved out of a borrowed `&self`/`&mut self`/`&other` by
            // value. Borrow (no clone) when the pattern captures no payload at all (a
            // tag-only test); clone — the safe fallback, needed to avoid a real E0507 the
            // moment the pattern captures a non-`Copy` payload field — whenever it does.
            let mut bound = Vec::new();
            Self::collect_pattern_bindings(pat, &mut bound);
            let pattern_binds_payload = !bound.is_empty();
            let is_direct_field_access = match &s.value.kind {
                ExprKind::Field(obj, _) => matches!(&obj.kind, ExprKind::Var(_)),
                ExprKind::Var(_) => self.resolve_self_field_type(&s.value).is_some(),
                _ => false,
            };
            let subject_is_field_like = matches!(&s.value.kind, ExprKind::Field(..))
                || self.resolve_self_field_type(&s.value).is_some();
            let subject_is_exempt_special_form = val.starts_with('&')
                || val.starts_with("Arc::")
                || val.starts_with("Rc::")
                || val.starts_with("{ let __g");
            // A payload-binding pattern: borrow the subject too when `ref_match_plan` proves
            // it safe (`while let &Pat(ref x) = &self.field`), instead of cloning it on every
            // iteration.
            let ref_plan = if pattern_binds_payload && !Self::subject_text_blocks_ref_match(&val) {
                self.ref_match_plan(&s.value, &[(std::slice::from_ref(pat), None, &s.body, None)])
            } else {
                None
            };
            let mut newly_ref = Vec::new();
            let mut ref_types = None;
            if let Some(refs) = &ref_plan {
                for r in refs {
                    if self.ref_bound_vars.insert(r.clone()) { newly_ref.push(r.clone()); }
                }
                ref_types = Some(self.register_ref_pattern_types(pat, &s.value));
            }
            let val = if ref_plan.is_some() {
                let bare = val.strip_suffix(".clone()").unwrap_or(val.as_str());
                format!("&{}", bare)
            } else if is_direct_field_access && !pattern_binds_payload && !subject_is_exempt_special_form {
                let bare = val.strip_suffix(".clone()").unwrap_or(val.as_str());
                format!("&{}", bare)
            } else if subject_is_field_like && !val.ends_with(".clone()") && !subject_is_exempt_special_form {
                format!("{}.clone()", val)
            } else {
                val
            };
            Self::collect_pattern_binds(pat, &mut self.known_local_vars);
            let pat_s = match &ref_plan {
                Some(refs) => self.emit_ref_pattern(pat, refs),
                None => self.emit_pattern(pat),
            };
            self.line(&format!("while let {} = {} {{", pat_s, val));
            self.indent += 1;
            // The common `Some(name)` shape gets the same inner-type propagation
            // as the implicit-unwrap form just below (a nested/tuple pattern's
            // binds stay known-locals-only via `collect_pattern_binds` above,
            // same as before this fix — mirrors if-let's own `CondClause::LetPat`
            // arm, which doesn't attempt type propagation for those either).
            let simple_bind = match pat {
                Pattern::Some(inner) => match inner.as_ref() {
                    Pattern::Bind(name) => Some(name.clone()),
                    _ => None,
                },
                _ => None,
            };
            if let Some(name) = &simple_bind {
                self.register_optional_binding_type(name, &s.value);
            }
            self.emit_loop_body(&s.body);
            if let Some(name) = &simple_bind {
                self.unregister_optional_binding_type(name);
            }
            for r in &newly_ref { self.ref_bound_vars.remove(r.as_str()); }
            if let Some(scope) = ref_types { self.restore_ref_pattern_types(scope); }
            self.indent -= 1;
            self.line("}");
            return;
        }
        // `while let name = expr:` — implicit Some unwrap. `name` is a fresh
        // loop-scoped local (not the self-referencing shorthand above), so —
        // like an if-let binding — it can be registered on entry and
        // unconditionally unregistered on exit rather than snapshot/restored.
        self.register_optional_binding_type(&s.name, &s.value);
        self.line(&format!("while let Some({}) = {} {{", s.name, val));
        self.indent += 1;
        self.emit_loop_body(&s.body);
        self.unregister_optional_binding_type(&s.name);
        self.indent -= 1;
        self.line("}");
    }

    pub(crate) fn emit_do_while(&mut self, s: &DoWhileStmt) {
        self.line("loop {");
        self.indent += 1;
        self.emit_loop_body(&s.body);
        let cond = self.emit_expr(&s.condition);
        self.line(&format!("if !({}) {{ break; }}", cond));
        self.indent -= 1;
        self.line("}");
    }

    pub(crate) fn emit_loop(&mut self, s: &LoopStmt) {
        self.line("loop {");
        self.indent += 1;
        self.emit_loop_body(&s.body);
        self.indent -= 1;
        self.line("}");
    }

    fn emit_for_body(&mut self, s: &ForStmt) {
        if let Some(guard) = &s.where_expr {
            let cond = self.emit_expr(guard);
            self.line(&format!("if !({}) {{ continue; }}", cond));
        }
        self.emit_loop_body(&s.body);
    }

    pub(crate) fn emit_for(&mut self, s: &ForStmt) {
        // String-ness of loop vars is scoped to the loop: a loop var registered as a string
        // (`for i, v in fruits`) must not leak to a later `for k, v in scores` where `v` is an
        // int (`total += v` would be emitted as string concatenation). Snapshot/restore around
        // `emit_for_inner` so every exit path (early returns, stream/channel forms) is covered.
        let saved_string_membership: Vec<(String, bool, bool)> = s.vars.iter()
            .map(|v| (v.clone(), self.string_vars.contains(v.as_str()), self.string_arc_vars.contains(v.as_str())))
            .collect();
        // Same for the declared type: a loop var shadows an earlier same-named binding of another
        // branch/scope (`let i = 0.0` in one `elif`, `for i in 0..<n` in the next), so a stale
        // float entry must not make `i == 0` emit `0_f64`. Hide it for the loop, restore after.
        let saved_var_types: Vec<(String, Option<Type>)> = s.vars.iter()
            .map(|v| (v.clone(), self.var_types.remove(v.as_str())))
            .collect();
        self.emit_for_inner(s);
        for (name, ty) in saved_var_types {
            match ty {
                Some(t) => { self.var_types.insert(name, t); }
                None => { self.var_types.remove(name.as_str()); }
            }
        }
        for (name, in_string_vars, in_string_arc_vars) in saved_string_membership {
            set_membership(&mut self.string_vars, &name, in_string_vars);
            set_membership(&mut self.string_arc_vars, &name, in_string_arc_vars);
        }
    }

    fn emit_for_inner(&mut self, s: &ForStmt) {
        self.check_copied_field_literal(&s.iterable);
        // Loop variables are scoped to the for body: save outer set first so
        // that after the loop the loop vars are not visible to subsequent code.
        let saved_locals = self.known_local_vars.clone();

        if self.in_ecs_query && (s.where_clause.is_some() || s.var_types.iter().any(|t| t.is_some())) {
            if self.config.ecs_backend == EcsBackend::Boring {
                let mut with_names = Vec::new();
                for ty_opt in &s.var_types {
                    if let Some(ty) = ty_opt {
                        if !matches!(ty, Type::Optional(_)) {
                            if let Some(n) = ty.name() {
                                if n != "Entity" {
                                    with_names.push(n.to_string());
                                }
                            }
                        }
                    }
                }
                let q_expr = Self::boring_ecs_query_expr(&s.where_clause, &with_names);
                self.line(&format!("for __entity in {q_expr} {{"));
                self.indent += 1;
                let mut mut_writebacks: Vec<(String, String)> = Vec::new();
                for (v, ty) in s.vars.iter().zip(s.var_types.iter()) {
                    self.known_local_vars.insert(v.clone());
                    if let Some(t) = ty {
                        let is_opt = matches!(t, Type::Optional(_));
                        let is_mut = matches!(t, Type::Mut(_));
                        let mut_kw = if is_mut { "mut " } else { "" };
                        if let Some(name) = t.name() {
                            self.var_struct_types.insert(v.clone(), name.to_string());
                            self.var_struct_type.insert(v.clone(), name.to_string());
                            if name == "Entity" {
                                self.line(&format!("let {v} = __entity.clone();"));
                            } else if is_opt {
                                self.line(&format!(
                                    "let {mut_kw}{v}: Option<{name}> = __world.getComponent(&__entity, Arc::<str>::from(\"{name}\")).and_then(|c| c.boring_as_any().downcast_ref::<{name}>().cloned());"
                                ));
                            } else {
                                self.line(&format!(
                                    "let {mut_kw}{v}: {name} = __world.getComponent(&__entity, Arc::<str>::from(\"{name}\")).and_then(|c| c.boring_as_any().downcast_ref::<{name}>().cloned()).unwrap();"
                                ));
                            }
                            if is_mut && name != "Entity" && !is_opt {
                                mut_writebacks.push((v.clone(), name.to_string()));
                            }
                        }
                    } else {
                        self.line(&format!("let {v} = __entity.clone();"));
                    }
                }
                // A `query single/first/any (mut T)` fetch declared directly in this loop's
                // own body is a second, independent entity — not `__entity` above — so it
                // needs its own write-back alongside this loop's binder components.
                let fetch_writebacks = self.collect_ecs_fetch_writebacks(&s.body);
                self.emit_ecs_ready_stmts(&s.body, &fetch_writebacks);
                for (v, name) in mut_writebacks {
                    // `v` was just declared fresh for this entity's iteration (above) and is
                    // never read again after this line — move it into the `Arc` instead of
                    // deep-cloning the component to immediately throw the clone's source away.
                    self.line(&format!(
                        "__world.insertComponent(&__entity, Arc::<str>::from(\"{name}\"), (Arc::new({v}) as Arc<dyn Component>));"
                    ));
                }
                self.emit_ecs_fetch_writebacks(&fetch_writebacks);
                self.indent -= 1;
                self.line("}");
                self.known_local_vars = saved_locals;
                return;
            }
            let query_name = self.ecs_for_query_params.borrow().get(&(s.line, s.col)).cloned().unwrap_or_else(|| "query".to_string());
            let any_mut = s.var_types.iter().any(|t| matches!(t, Some(Type::Mut(_))));
            let ref_str = if any_mut { "&mut " } else { "&" };
            for (v, ty) in s.vars.iter().zip(s.var_types.iter()) {
                self.known_local_vars.insert(v.clone());
                if let Some(t) = ty {
                    if let Some(name) = t.name() {
                        self.var_struct_types.insert(v.clone(), name.to_string());
                        self.var_struct_type.insert(v.clone(), name.to_string());
                    }
                }
            }
            let pat = if s.vars.len() == 1 {
                s.vars[0].clone()
            } else {
                format!("({})", s.vars.join(", "))
            };
            self.line(&format!("for {} in {}{} {{", pat, ref_str, query_name));
            self.indent += 1;
            for stmt in &s.body {
                self.emit_stmt(stmt, false);
            }
            self.indent -= 1;
            self.line("}");
            self.known_local_vars = saved_locals;
            return;
        }

        // Track loop variables as known locals so field accesses inside the
        // loop body use `.` not `::`.
        for v in &s.vars {
            self.known_local_vars.insert(v.clone());
        }
        // Track variables that iterate over `.chars()` — they are Rust `char` and need
        // `.to_string()` conversion when used as dict keys (HashMap<Arc<str>, V>).
        if let ExprKind::MethodCall(_, method, _) = &s.iterable.kind {
            if method == "chars" {
                for v in &s.vars {
                    self.chars_vars.insert(v.clone());
                }
            }
        }
        // Track the array element type when iterating over a known `[T]` iterable
        // (`self.blocks`, a local `[T]` var, etc.) so the loop var inside the body resolves
        // correctly: struct elements get owned-arg cloning / qualified throws lookup instead
        // of bare-name heuristics, and primitive elements (e.g. `[int]`) are known non-string
        // so dict-key emission doesn't wrongly treat them as `Arc<str>`.
        if s.vars.len() == 1 {
            let elem_ty: Option<Type> = match &s.iterable.kind {
                ExprKind::Field(inner, field) => self.resolve_expr_struct_type(inner).and_then(|owner_ty| {
                    self.struct_fields.get(owner_ty.as_str())
                        .and_then(|fields| fields.iter().find(|(fname, _)| fname == field))
                        .and_then(|(_, fty)| match fty {
                            Type::Array(elem) => Some(elem.as_ref().clone()),
                            _ => None,
                        })
                }),
                ExprKind::Var(v) => self.local_type(v.as_str())
                    .or_else(|| self.fn_current_params.get(v.as_str()))
                    .and_then(|ty| match ty.without_mut() {
                        Type::Array(elem) => Some(elem.as_ref().clone()),
                        _ => None,
                    }),
                _ => None,
            };
            // Anything the narrow arms above don't cover (an indexed/called/qualified
            // iterable: `self.groups[i]`, `make_all()`, a `[mut T]`/`[T]'shared` local, ...)
            // resolves through the general declared-type walk.
            let elem_ty = elem_ty.or_else(|| self.resolve_expr_type(&s.iterable).and_then(|ty| {
                let mut cur = ty.without_mut();
                while let Type::Qualified(inner, _) = cur { cur = inner.without_mut(); }
                match cur { Type::Array(elem) => Some(elem.as_ref().clone()), _ => None }
            }));
            // `[Seed]` field: the loop variable is an element handle, called through its lock.
            match self.fn_coll_expr(&s.iterable) {
                Some((false, req)) => { self.fn_handle_vars.insert(s.vars[0].clone(), req); }
                _ => { self.fn_handle_vars.remove(s.vars[0].as_str()); }
            }
            // `[mut T]` elements: the loop variable is a `T` as far as dispatch goes.
            let elem_ty = elem_ty.map(|t| t.without_mut().clone());
            // `[Trait]` element: the loop variable is a `&Box<dyn Trait>`.
            if matches!(&elem_ty, Some(Type::Named(n)) if self.trait_method_names.contains_key(n.as_str())) {
                self.boxed_trait_ref_vars.insert(s.vars[0].clone());
            }
            // The loop variable shadows any earlier binding of the same name: drop its lock flags.
            for set in [&mut self.var_mutex_types, &mut self.var_mutex_task_types, &mut self.var_rwlock_types, &mut self.var_rwlock_task_types] {
                set.remove(s.vars[0].as_str());
            }
            match &elem_ty {
                // `[T'actor]` / `[T'guard]` (`'task` variants too): each element is a lock handle,
                // so the loop variable is one, locked on use and lent as a handle.
                Some(Type::Qualified(inner, q @ (OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask)))
                    if matches!(inner.without_mut(), Type::Named(n) if self.is_known_user_type(n.as_str())) => {
                    if let Type::Named(n) = inner.without_mut() {
                        self.var_struct_types.insert(s.vars[0].clone(), n.clone());
                    }
                    let v = s.vars[0].clone();
                    match q {
                        OwnerQual::Actor => { self.var_mutex_types.insert(v.clone()); }
                        OwnerQual::ActorTask => { self.var_mutex_task_types.insert(v.clone()); }
                        OwnerQual::Guard => { self.var_rwlock_types.insert(v.clone()); }
                        _ => { self.var_rwlock_task_types.insert(v.clone()); }
                    }
                    self.arc_vars.insert(v);
                }
                // `is_known_user_type` (not `struct_fields` alone) so iterating a `[SomeEnum]`
                // array (`for w in walls: w.position()`) also gets the loop var registered for
                // method dispatch — matches the struct case exactly, enums just have no fields.
                Some(Type::Named(n)) if self.is_known_user_type(n.as_str()) => {
                    self.var_struct_types.insert(s.vars[0].clone(), n.clone());
                }
                // Primitive element types: `int`/`uint`/`float`/`bool` parse as `Type::Named`
                // (lowercase source syntax), not the bare `Type::Int` etc. builtin variants —
                // match both forms.
                Some(ty @ (Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64 | Type::Bool
                    | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                    | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128)) => {
                    self.var_types.insert(s.vars[0].clone(), ty.clone());
                }
                Some(Type::Named(n)) if matches!(n.as_str(),
                    "int" | "uint" | "uint8" | "float" | "float16" | "float32" | "float64" | "bool"
                    | "int8" | "int16" | "int32" | "int64" | "int128"
                    | "uint16" | "uint32" | "uint64" | "uint128") => {
                    let canonical = match n.as_str() {
                        "int" => Type::Int,
                        "uint" => Type::Uint,
                        "uint8" => Type::Uint8,
                        "int8" => Type::Int8,
                        "int16" => Type::Int16,
                        "int32" => Type::Int32,
                        "int64" => Type::Int64,
                        "int128" => Type::Int128,
                        "uint16" => Type::Uint16,
                        "uint32" => Type::Uint32,
                        "uint64" => Type::Uint64,
                        "uint128" => Type::Uint128,
                        "float16" | "f16" => Type::Float16,
                        "float32" => Type::Float32,
                        "float" | "float64" => Type::Float64,
                        _ => Type::Bool,
                    };
                    self.var_types.insert(s.vars[0].clone(), canonical);
                }
                // `[Trait'shared]` element: the loop variable is itself a shared trait object
                // (aliased, not re-wrapped, when it is passed on).
                Some(ty @ Type::Qualified(i, OwnerQual::Shared))
                    if matches!(i.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())) => {
                    self.var_types.insert(s.vars[0].clone(), ty.clone());
                }
                // Collection/tuple element: recorded so `{row}` in an interpolation renders
                // type-driven (`typed_collection_fmt`) instead of a non-`Display` raw `Vec`.
                Some(ty @ (Type::Array(_) | Type::Set(_) | Type::Dict(_, _) | Type::Tuple(_))) => {
                    self.var_types.insert(s.vars[0].clone(), ty.clone());
                }
                // `[string]` element: recorded so a stored closure capturing the loop variable
                // knows to clone it in (see `emit_fn_field_value`).
                Some(Type::Str) | Some(Type::Named(_)) if matches!(&elem_ty, Some(Type::Str))
                    || matches!(&elem_ty, Some(Type::Named(n)) if n == "string") => {
                    self.var_types.insert(s.vars[0].clone(), Type::Str);
                }
                _ => {}
            }
        }
        // `for k, v in dict:` / `for i, v in array:` — the value/element variable of a collection
        // whose declared type is known gets the same user-type registration as the
        // single-variable case above, so a method call on it dispatches (and lends `mut`
        // arguments) through the real type's declaration.
        if s.vars.len() == 2 {
            let val_ty = self.resolve_expr_type(&s.iterable).and_then(|ty| {
                let mut cur = ty.without_mut();
                while let Type::Qualified(inner, _) = cur { cur = inner.without_mut(); }
                match cur {
                    Type::Dict(_, val) => Some(val.without_mut().clone()),
                    Type::Array(elem) => Some(elem.without_mut().clone()),
                    _ => None,
                }
            });
            if let Some(Type::Named(n)) = &val_ty {
                if self.is_known_user_type(n.as_str()) {
                    self.var_struct_types.insert(s.vars[1].clone(), n.clone());
                }
            }
            if let Some(ty @ Type::Qualified(i, OwnerQual::Shared)) = &val_ty {
                if matches!(i.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())) {
                    self.var_types.insert(s.vars[1].clone(), ty.clone());
                }
            }
        }
        // Element type of the loop variable, for overload resolution (`for ch in text.chars()`).
        for v in &s.vars { self.var_scalar_types.remove(v.as_str()); }
        if s.vars.len() == 1 {
            let elem = self.overload_arg_type(&s.iterable)
                .or_else(|| match &s.iterable.kind {
                    ExprKind::Var(v) if self.str_vec_vars.contains(v.as_str()) => Some(Type::Array(Box::new(Type::Str))),
                    _ => None,
                })
                .and_then(|t| loop_element_type(&t));
            if let Some(t) = elem { self.var_scalar_types.insert(s.vars[0].clone(), t); }
        }
        // Track loop variables from Vec<Arc<str>> iterables so string methods dispatch correctly.
        let iterable_is_str_vec = match &s.iterable.kind {
            ExprKind::Var(v) if self.str_vec_vars.contains(v.as_str()) => true,
            ExprKind::MethodCall(_, m, _) if m == "split" || m == "graphemes" => true,
            ExprKind::Array(elems) => !elems.is_empty()
                && elems.iter().all(|e| matches!(&e.kind, ExprKind::Str(_) | ExprKind::StringInterp(_))),
            _ => self.overload_arg_type(&s.iterable)
                .or_else(|| self.resolve_expr_type(&s.iterable))
                .and_then(|t| loop_element_type(&t))
                .is_some_and(|t| Self::is_string_type(&t) || matches!(t.without_mut(), Type::Named(n) if n == "str")),
        };
        if iterable_is_str_vec {
            for v in &s.vars {
                self.string_arc_vars.insert(v.clone());
                self.string_vars.insert(v.clone());
            }
        }

        // Detect `for item in stream_fn(args):` — iterator or async stream consumer.
        let stream_fn_name: Option<(String, bool)> = match &s.iterable.kind {
            ExprKind::Call(callee, _) => {
                if let ExprKind::Var(name) = &callee.kind {
                    if self.stream_iter_fns.contains(name.as_str()) {
                        Some((name.clone(), true))
                    } else if self.stream_fns.contains(name.as_str()) {
                        Some((name.clone(), false))
                    } else { None }
                } else { None }
            }
            ExprKind::MethodCall(recv, method, _) => self.stream_method_key(recv, method)
                .map(|key| {
                    let is_iter = self.stream_iter_methods.contains(&key);
                    (key, is_iter)
                }),
            _ => None,
        };
        if let Some((ref fn_name, is_iter)) = stream_fn_name {
            if is_iter {
                return self.emit_for_iter_stream(s);
            }
            return self.emit_for_stream(s, fn_name);
        }

        // Detect `for item in rx:` — channel receiver iteration.
        if let ExprKind::Var(rx_name) = &s.iterable.kind {
            if self.channel_receivers.contains(rx_name.as_str()) {
                return self.emit_for_channel(s, rx_name.clone());
            }
            // broadcast: while let Ok(msg) = rx.recv().await { body }
            if self.broadcast_receivers.contains(rx_name.as_str()) {
                return self.emit_for_broadcast(s, rx_name.clone());
            }
            // watch: while rx.changed().await.is_ok() { let msg = rx.borrow().clone(); body }
            if self.watch_receivers.contains(rx_name.as_str()) {
                return self.emit_for_watch(s, rx_name.clone());
            }
        }

        // Detect `for item in actor_var:` — actor (Arc<Mutex<Vec<T>>>) iteration.
        // Lock the mutex, iterate with `.iter().cloned()` to keep items as owned values.
        if let ExprKind::Var(actor_name) = &s.iterable.kind {
            let is_multi = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi);
            if self.is_mutex_local(actor_name.as_str()) || self.var_mutex_task_types.contains(actor_name.as_str())
            {
                let vars = if s.vars.is_empty() {
                    "_".into()
                } else {
                    s.vars.iter().map(|v| escape_rust_keyword(v)).collect::<Vec<_>>().join(", ")
                };
                let guard = format!("__guard_{}", actor_name);
                let lock_expr = self.mutex_var_write(actor_name, actor_name);
                if is_multi {
                    self.line(&format!("let {} = {};", guard, lock_expr));
                    self.line(&format!("for {} in {}.iter().cloned() {{", vars, guard));
                } else {
                    // Single-thread: snapshot the items so the body can mutate the cell.
                    self.line(&format!("let {} = {}.iter().cloned().collect::<Vec<_>>();", guard, lock_expr));
                    self.line(&format!("for {} in {} {{", vars, guard));
                }
                self.indent += 1;
                self.emit_for_body(s);
                self.indent -= 1;
                self.line("}");
                self.known_local_vars = saved_locals;
                return;
            }
        }
        // Detect `for item in guard_var:` — guard (Arc<RwLock<Vec<T>>>) iteration.
        // Acquire a read lock, iterate with `.iter().cloned()`.
        if let ExprKind::Var(guard_name) = &s.iterable.kind {
            let is_multi = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi);
            if self.is_rwlock_local(guard_name.as_str())
            {
                let vars = if s.vars.is_empty() {
                    "_".into()
                } else {
                    s.vars.iter().map(|v| escape_rust_keyword(v)).collect::<Vec<_>>().join(", ")
                };
                let rguard = format!("__rguard_{}", guard_name);
                let read_expr = if self.use_async_actors() && self.in_async {
                    format!("{}.read().await", guard_name)
                } else {
                    self.guard_read_access(guard_name)
                };
                if is_multi || self.in_async {
                    self.line(&format!("let {} = {};", rguard, read_expr));
                    self.line(&format!("for {} in {}.iter().cloned() {{", vars, rguard));
                } else {
                    self.line(&format!("let {} = {}.iter().cloned().collect::<Vec<_>>();", rguard, read_expr));
                    self.line(&format!("for {} in {} {{", vars, rguard));
                }
                self.indent += 1;
                self.emit_for_body(s);
                self.indent -= 1;
                self.line("}");
                self.known_local_vars = saved_locals;
                return;
            }
        }

        // Custom iterator protocol: struct with `def T? next():`.
        // `for x in obj:` → `{ let mut __iter = obj; while let Some(x) = __iter.next() { body } }`
        // Detect from var_struct_types (variable with known struct type) or from the call return type.
        let iterable_struct_type: Option<String> = match &s.iterable.kind {
            ExprKind::Var(v) => self.local_struct(v),
            ExprKind::Call(callee, _) => match &callee.kind {
                ExprKind::Var(fn_name) => self.fn_return_types.get(fn_name.as_str())
                    .and_then(|t| if let Type::Named(n) = t { Some(n.clone()) } else { None }),
                _ => None,
            },
            _ => None,
        };
        if let Some(ref struct_ty) = iterable_struct_type {
            if self.iterable_structs.contains(struct_ty.as_str()) {
                let iter_s = self.emit_expr(&s.iterable);
                let vars = if s.vars.is_empty() {
                    "_".into()
                } else {
                    s.vars.iter().map(|v| escape_rust_keyword(v)).collect::<Vec<_>>().join(", ")
                };
                let pat = if s.vars.len() == 1 { vars.clone() } else { format!("({})", vars) };
                self.line(&format!("let mut __iter = {};", iter_s));
                self.line(&format!("while let Some({}) = __iter.next() {{", pat));
                self.indent += 1;
                self.emit_for_body(s);
                self.indent -= 1;
                self.line("}");
                self.known_local_vars = saved_locals;
                return;
            }
        }

        let iter = self.emit_expr(&s.iterable);
        // Escape Rust keywords that might be used as loop variables (e.g. `fn`).
        let vars = if s.vars.is_empty() {
            "_".into()
        } else {
            s.vars.iter().map(|v| escape_rust_keyword(v)).collect::<Vec<_>>().join(", ")
        };
        // Range expressions iterate directly.
        // `self.field` (struct field) uses `.iter().cloned()` to avoid moving out of self.
        // All other expressions (local vars, method call results) use `.into_iter()` —
        // this handles non-Clone types like JoinHandle and is safe for owned collections.
        // For `for x in actor_var.field:` or `for k, v in actor_var.field:`,
        // the field access moves out of the MutexGuard. Clone the field first.
        if let ExprKind::Field(obj, field_name) = &s.iterable.kind {
            if let ExprKind::Var(v) = &obj.kind {
                if self.is_mutex_local(v.as_str()) || self.managed_mutex_vars.contains(v.as_str()) {
                    let access = self.mutex_var_read(v, v);
                    let cloned_field = format!("{}.{}.clone()", access, field_name);
                    let tmp = format!("__iter_{}", v);
                    self.line(&format!("let {} = {};", tmp, cloned_field));
                    let pat = if s.vars.len() > 1 { format!("({})", vars) } else { vars };
                    self.line(&format!("for {} in {}.into_iter() {{", pat, tmp));
                    self.indent += 1;
                    self.emit_for_body(s);
                    self.indent -= 1;
                    self.line("}");
                    self.known_local_vars = saved_locals;
                    return;
                }
            }
        }
        // `for i, v in arr:` auto-enumerate shorthand (docs/book.md's "`for` with
        // index" rule): two loop vars over an iterable that isn't already
        // tuple-shaped (a dict, or an array of tuples) bind vars[0] = index,
        // vars[1] = element, same as `arr.enumerate()` written out explicitly.
        // The interpreter already implements this dynamically (exec_for); the
        // transpiler has to decide statically since Rust has no such thing as
        // "iterate a Vec<T> as index+value only when T happens not to be a tuple".
        let needs_auto_enumerate = s.vars.len() == 2 && !self.iterable_yields_tuples(&s.iterable);
        // A field only borrowed through `&self`/`&mut self` — explicit `self.field` or
        // the far more common implicit bare `field` spelling — is never safe to move out
        // of directly. See docs/self-field-loop-match-borrow-bug.md: `.into_iter()` moves
        // out of `&self`, and (for a `{K=V}` dict) `.iter().cloned()` doesn't even compile
        // — `Iterator::cloned` only applies when the item is a plain `&T`, not a HashMap's
        // `(&K, &V)` pair — so dict fields get their own owned-pair path below.
        //
        // Same problem, same fix, for a field reached through an ARBITRARY local variable
        // (`for x in some_var.field:`), not just `self` — `resolve_self_field_type` only
        // ever recognizes `self.field`/bare `field`, so it falls through to `None` here and
        // the catch-all `.into_iter()` below moves the field out. That was merely wasteful
        // (not a compile error) as long as `some_var` was bound to an owned struct value —
        // but the very first Boring-source-visible variable bound to a *reference*-shaped
        // struct (`let info = w.introspect()`, `&'static IntrospectInfo` — see
        // `emit_introspect_struct_impl`'s doc comment) turned it into a real E0507 ("cannot
        // move out of ... which is behind a shared reference"), since Boring's own type
        // system doesn't distinguish "owned struct local" from "reference-to-struct local"
        // (structs are always treated as reference-like to the user) — so this gap was
        // always latent, just never observable until a reference-returning method existed.
        // `resolve_iterable_type` (emit_loop.rs, used elsewhere in this function already)
        // already resolves a field access on ANY expression, not just `self` — reuse it as
        // the fallback, but ONLY for the `Field(..)` shape specifically: `resolve_iterable_type`
        // ALSO resolves a bare `Var` (by design, for the auto-enumerate detection above), and
        // falling back to it unconditionally here would preempt the match arms further below
        // that already give bare local variables their own, more precisely differentiated
        // handling (the `[Trait]`/`JoinHandle` exceptions in particular — neither is `Clone`,
        // so routing them through this `.iter().cloned()` path instead would be a real
        // regression, not just a missed optimization).
        let self_field_ty = self.resolve_self_field_type(&s.iterable)
            .or_else(|| match &s.iterable.kind {
                ExprKind::Field(..) => self.resolve_iterable_type(&s.iterable),
                _ => None,
            })
            .map(|t| t.without_mut().clone());
        let is_borrowed_collection_field = self_field_ty.as_ref()
            .is_some_and(|t| matches!(t, Type::Dict(..) | Type::Array(_) | Type::Set(_)));
        // `[Trait]` field (`Vec<Box<dyn Trait>>`, docs/book.md "Traits as types") reached
        // through a field access (`some_struct_value.field`, including bare `self.field`) —
        // same non-`Clone` reasoning as the local-variable exception below (`Box<dyn Trait>`
        // has no object-safe blanket `Clone` impl), so this must be carved out of the
        // generic `is_borrowed_collection_field` array/set/dict handling just below (which
        // would otherwise emit `.iter().cloned()` — a hard compile error, E0277) and borrow
        // instead, exactly like the local-variable case.
        let is_trait_array_field = self_field_ty.as_ref().is_some_and(|t| matches!(t,
            Type::Array(elem) if matches!(elem.without_mut(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str()))));
        // `for n in nodes:` over a `mut [mut T]` collection whose body writes through `n`: borrow the
        // elements mutably (`iter_mut`) so the writes land in the collection, not in a clone.
        let iter_mut_loop = s.vars.len() == 1 && !needs_auto_enumerate
            && match &s.iterable.kind {
                ExprKind::Var(v) => self.content_mutable_local_vars.contains(v.as_str()),
                ExprKind::Field(..) => true,
                _ => false,
            }
            && self.resolve_iterable_type(&s.iterable).as_ref()
                .is_some_and(|t| matches!(t.without_mut(), Type::Array(elem) if elem.is_mut()))
            && self.loop_body_mutates_var(&s.body, &s.vars[0]);
        // `for c in n.children:` over heap-owning elements whose body only reads `c`: iterate by
        // reference — `.iter().cloned()` deep-clones every element (and its whole subtree) for
        // nothing. Covers struct/enum elements with no statically-known size (heap-indirect
        // fields, same test `readonly_struct_param` uses) and nested array/dict/set elements
        // (always heap, `.clone()` on them is never free whatever they contain).
        let borrow_worthy_elem = |elem: &Type| match elem.without_mut() {
            Type::Array(_) | Type::Dict(_, _) | Type::Set(_) => true,
            Type::Named(n) => (self.struct_fields.contains_key(n.as_str()) || self.all_enum_types.contains(n.as_str()))
                && !self.type_sizes.contains_key(n.as_str())
                && !self.struct_holds_dyn(n, false, &mut vec![]),
            _ => false,
        };
        let borrow_loop = s.vars.len() == 1 && !needs_auto_enumerate && !iter_mut_loop
            && matches!(&s.iterable.kind, ExprKind::Var(_) | ExprKind::Field(..))
            && self.resolve_iterable_type(&s.iterable).as_ref()
                .is_some_and(|t| matches!(t.without_mut(), Type::Array(elem) if borrow_worthy_elem(elem)))
            && !self.loop_body_mutates_var(&s.body, &s.vars[0])
            && crate::transpiler::helpers::only_read_uses(&s.body, &s.vars[0],
                &|callee, is_method| self.callee_lends_args(callee, is_method));
        // `for k, v in dict:` over a dict whose body only reads `k` and `v`:
        // iterate by reference (`dict.iter()`) instead of cloning the whole map
        // (`dict.clone().into_iter()`) or consuming it (`dict.into_iter()`).
        let dict_borrow_loop = if s.vars.len() == 2 && !needs_auto_enumerate
            && matches!(&s.iterable.kind, ExprKind::Var(_) | ExprKind::Field(..))
        {
            let body_returns_var = |name: &str| -> bool {
                let found = std::cell::Cell::new(false);
                let mut body = s.body.clone();
                let mut on_expr = |_: &mut Expr| {};
                let mut on_stmt = |st: &mut Stmt| {
                    if let Stmt::Return(r) = st {
                        if r.value.as_ref().is_some_and(|e| matches!(&e.kind, ExprKind::Var(v) if v == name)) {
                            found.set(true);
                        }
                    }
                };
                crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt }.stmts(&mut body);
                found.get()
            };
            let var_is_borrow_safe = |name: &str, ty: &Type| -> bool {
                if self.loop_body_mutates_var(&s.body, name) || body_returns_var(name) {
                    return false;
                }
                let can_pass_as_arg = match ty.without_mut() {
                    Type::Named(n) => (self.struct_fields.contains_key(n.as_str())
                        && !self.type_sizes.contains_key(n.as_str())
                        && !self.struct_holds_dyn(n, false, &mut vec![]))
                        || n == "string" || n == "str",
                    Type::Str | Type::Array(_) | Type::Dict(_, _) | Type::Set(_) => true,
                    _ => false,
                };
                crate::transpiler::helpers::only_read_uses(&s.body, name,
                    &|callee, is_method| can_pass_as_arg && self.callee_lends_args(callee, is_method))
            };
            self.resolve_iterable_type(&s.iterable).as_ref()
                .and_then(|t| match t.without_mut() {
                    Type::Dict(k, v) => Some((k.without_mut().clone(), v.without_mut().clone())),
                    _ => None,
                })
                .is_some_and(|(k_ty, v_ty)| {
                    var_is_borrow_safe(&s.vars[0], &k_ty) && var_is_borrow_safe(&s.vars[1], &v_ty)
                })
        } else {
            false
        };
        let iter_expr = match &s.iterable.kind {
            _ if iter_mut_loop => format!("{}.iter_mut()", iter),
            _ if borrow_loop || dict_borrow_loop => format!("{}.iter()", iter),
            // A bound read through a lock (`0..st.items.length` on an `'actor`/`Slot` state)
            // leaves its guard alive as a temporary for the whole `for` — the body re-locking the
            // same cell would deadlock. Evaluate the range first, so the guard dies there.
            ExprKind::Range { .. } if iter.contains(".lock()") || iter.contains(".read()")
                || iter.contains(".write()") || iter.contains(".borrow()") || iter.contains(".borrow_mut()") =>
            {
                self.line(&format!("let __boring_range = {};", iter));
                "__boring_range".to_string()
            }
            ExprKind::Range { .. } => iter,
            _ if is_trait_array_field => format!("&{}", iter),
            _ if is_borrowed_collection_field => match &self_field_ty {
                // Single var over a dict binds the key only (docs/book.md's "`for` over a
                // dict" rule) — `.keys().cloned()` matches that arity directly.
                Some(Type::Dict(_, _)) if s.vars.len() <= 1 => format!("{}.keys().cloned()", iter),
                // 2-var `for k, v in dict_field:` needs owned `(K, V)` pairs; clone the
                // whole map first (mirrors the manual `.clone()` workaround this bug
                // forced from Boring source) rather than `.iter()` + per-slot `.clone()`.
                Some(Type::Dict(_, _)) => format!("{}.clone().into_iter()", iter),
                // Array/Set field: `.iter().cloned()` borrows without consuming, same as
                // the local-variable case just below.
                _ => format!("{}.iter().cloned()", iter),
            },
            // Local variable iteration: use iter().cloned() so the variable is not moved
            // and can be reused after the loop. into_iter() would consume the collection.
            // Exception: multi-var (dict/tuple) iteration needs into_iter() to get owned pairs
            // — except the auto-enumerate case just above, which behaves like the single-var
            // case (the source array itself isn't already tuple-shaped, so it's just as
            // reusable afterward as the plain `for v in arr:` form).
            // Exception: a loop variable tracked as a task/JoinHandle var (the common
            // `for future in futures: future.wait` idiom — `futures` was built by
            // pushing `task_vars`/`join_handle_vars`-tracked values) holds
            // `tokio::task::JoinHandle<T>`, which isn't `Clone`; `.iter().cloned()`
            // is a hard compile error there (E0277). `into_iter()` is always safe for
            // this idiom since the array is never reused after awaiting every handle.
            // Exception: `[Trait]` (dynamic dispatch, `Vec<Box<dyn Trait>>` — see
            // docs/book.md "Traits as types") — `Box<dyn Trait>` isn't `Clone` either
            // (no object-safe blanket impl), same non-`Clone` problem as `JoinHandle<T>`
            // above, but `.into_iter()` would consume the collection — borrow instead
            // (`&{iter}`) so the loop var is `&Box<dyn Trait>` (auto-derefs to `&dyn
            // Trait` for method calls) and the source collection stays reusable.
            // A `[Trait]`-typed function/method PARAMETER (as opposed to a local `let`/`var`
            // binding) is already emitted as a reference in the generated signature —
            // `&Vec<Box<dyn Trait>>` (see `emit_param`: arrays are always passed by
            // reference, docs/book.md "Traits as types" / CLAUDE.md's parameter-passing
            // table) — so `iter` here already names a reference. Wrapping it in another
            // `&` would double the borrow (`&&Vec<Box<dyn Trait>>`), which fails to iterate
            // as `Box<dyn Trait>` items the same way `&Vec<Box<dyn Trait>>` does. Only a
            // local variable (an owned `Vec<Box<dyn Trait>>`) needs the explicit `&`.
            ExprKind::Var(v) if self.known_local_vars.contains(v.as_str())
                && (s.vars.len() <= 1 || needs_auto_enumerate)
                && matches!(self.resolve_iterable_type(&s.iterable).as_ref().map(Type::without_mut),
                    Some(Type::Array(elem)) if matches!(elem.without_mut(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str()))) =>
            {
                if self.fn_current_params.contains_key(v.as_str()) {
                    iter
                } else {
                    format!("&{}", iter)
                }
            }
            ExprKind::Var(v) if self.known_local_vars.contains(v.as_str())
                && (s.vars.len() <= 1 || needs_auto_enumerate)
                && !s.vars.first().is_some_and(|lv| {
                    self.task_vars.contains(lv.as_str()) || self.join_handle_vars.contains(lv.as_str())
                }) =>
            {
                format!("{}.iter().cloned()", iter)
            }
            // `for k in screen.key_events:` (simd): a `Vec<Arc<str>>` field of the long-lived `screen`.
            ExprKind::Field(o, f) if self.config.is_simd_target
                && matches!(&o.kind, ExprKind::Var(v) if v == "screen")
                && matches!(f.as_str(), "key_events" | "key_up_events") =>
            {
                format!("{}.iter().cloned()", iter)
            }
            _ => format!("{}.into_iter()", iter),
        };
        // Inject the index: `<base>.enumerate()` yields `(usize, T)`, cast to
        // `isize` to match bare `int` (see CLAUDE.md's scalar-type table) so the
        // bound index composes with ordinary `int` arithmetic in the loop body.
        let iter_expr = if needs_auto_enumerate {
            format!("{}.enumerate().map(|(i, v)| (i as isize, v))", iter_expr)
        } else {
            iter_expr
        };
        // Tuple destructuring: `for k, v in dict:` → `for (k, v) in dict { ... }`.
        // When the iterable's static type is tuple-shaped with `mut`-tagged
        // slots (e.g. a Bevy-ECS-style `Query<(mut Position&, Velocity&)>`
        // parameter), prefix the corresponding loop variable(s) with `mut` —
        // required for the item's `Mut<T>`-style wrapper (or any type whose
        // field-mutation needs a mutable binding to reborrow through) to be
        // usable in the loop body; see docs/book.md's open
        // "propagating a mut-qualified type argument through generic
        // instantiation" note.
        let pat = if s.vars.len() > 1 {
            let mut_flags: Option<Vec<bool>> = match &s.iterable.kind {
                ExprKind::Var(v) => self.local_type(v.as_str())
                    .or_else(|| self.fn_current_params.get(v.as_str()))
                    .and_then(Type::tuple_slot_mut_flags),
                _ => None,
            };
            let parts: Vec<String> = s.vars.iter().enumerate().map(|(i, v)| {
                let name = escape_rust_keyword(v);
                let is_mut = mut_flags.as_ref().and_then(|flags| flags.get(i)).copied().unwrap_or(false);
                if is_mut { format!("mut {}", name) } else { name }
            }).collect();
            format!("({})", parts.join(", "))
        } else {
            vars
        };
        self.line(&format!("for {} in {} {{", pat, iter_expr));
        self.indent += 1;
        self.emit_for_body(s);
        self.indent -= 1;
        self.line("}");
        // Restore: loop vars and any let-bindings inside the body are not
        // visible after the for loop (emit_loop_body already saved/restored
        // its own inner lets; here we restore the loop var additions).
        self.known_local_vars = saved_locals;
    }

    /// Whether `stmts` assign through `name` (`name.f = ..`, `name[i] = ..`) or call a `def` method on it.
    fn loop_body_mutates_var(&self, stmts: &[Stmt], name: &str) -> bool {
        fn root(e: &Expr) -> Option<&str> {
            match &e.kind {
                ExprKind::Var(n) => Some(n.as_str()),
                ExprKind::Field(o, _) | ExprKind::Index(o, _) => root(o),
                _ => None,
            }
        }
        let found = std::cell::Cell::new(false);
        let mut body = stmts.to_vec();
        let mut on_expr = |e: &mut Expr| match &e.kind {
            ExprKind::Assign(lhs, _) | ExprKind::QuestionAssign(lhs, _)
                if !matches!(lhs.kind, ExprKind::Var(_)) && root(lhs) == Some(name) => found.set(true),
            ExprKind::MethodCall(obj, method, _) if matches!(obj.kind, ExprKind::Var(_)) && root(obj) == Some(name) => {
                let owner = self.resolve_expr_struct_type(obj);
                if owner.is_some_and(|sn| !self.method_is_req_or_task(&sn, method)
                    && self.struct_method_names.get(&sn).is_some_and(|m| m.contains(method.as_str())))
                {
                    found.set(true);
                }
            }
            _ => {}
        };
        let mut on_stmt = |_: &mut Stmt| {};
        crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt }.stmts(&mut body);
        found.get()
    }

    /// The `Type::method` key of the `stream` method that `recv.method(..)` calls, or `None` when
    /// it is not one. The receiver's type is resolved first; if that fails, the method name alone
    /// decides, but only when every `stream` method of that name agrees on being a stream.
    pub(crate) fn stream_method_key(&self, recv: &Expr, method: &str) -> Option<String> {
        if self.stream_methods.is_empty() { return None; }
        let ty = match self.resolve_expr_type(recv) {
            Some(Type::Named(n)) => Some(n),
            Some(Type::Qualified(inner, _)) => match *inner { Type::Named(n) => Some(n), _ => None },
            _ => None,
        };
        if let Some(t) = ty {
            let key = format!("{}::{}", t, method);
            return self.stream_methods.contains(&key).then_some(key);
        }
        let suffix = format!("::{}", method);
        let mut hits = self.stream_methods.iter().filter(|k| k.ends_with(&suffix));
        let first = hits.next()?.clone();
        let all_iter = self.stream_iter_methods.contains(&first);
        hits.all(|k| self.stream_iter_methods.contains(k) == all_iter).then_some(first)
    }

    /// Emit a `for item in iter_stream_fn(args):` as a plain Rust `for` loop.
    /// The callee returns `impl Iterator<Item = T>` — no `.await`, no pinning.
    pub(crate) fn emit_for_iter_stream(&mut self, s: &ForStmt) {
        let iter_expr = self.emit_expr(&s.iterable);
        let vars = if s.vars.is_empty() {
            "_".into()
        } else {
            s.vars.iter().map(|v| crate::transpiler::helpers::escape_rust_keyword(v)).collect::<Vec<_>>().join(", ")
        };
        self.line(&format!("for {} in {} {{", vars, iter_expr));
        self.indent += 1;
        self.emit_for_body(s);
        self.indent -= 1;
        self.line("}");
    }

    /// Emit a `for item in stream_fn(args):` loop as a pinned stream consumer.
    ///
    /// ```rust
    /// {
    ///     use tokio_stream::StreamExt;
    ///     let mut __stream_N = std::pin::pin!(stream_fn(args));
    ///     while let Some(item) = __stream_N.next().await { body }
    /// }
    /// ```
    /// For `throws` streams the item is `Result<T, E>`; we unwrap with `?`.
    pub(crate) fn emit_for_stream(&mut self, s: &ForStmt, fn_name: &str) {
        let stream_expr = self.emit_expr(&s.iterable);
        let throws = self.stream_throws_fns.contains(fn_name)
            || self.stream_throws_methods.contains(fn_name);
        let vars = if s.vars.is_empty() {
            "_".into()
        } else {
            s.vars.iter().map(|v| escape_rust_keyword(v)).collect::<Vec<_>>().join(", ")
        };
        // Unique stream var name to avoid shadowing in nested stream loops
        let stream_var = format!("__stream_{}", s.iterable.line);

        self.line("{");
        self.indent += 1;
        self.line("use tokio_stream::StreamExt;");
        self.line(&format!("let mut {} = std::pin::pin!({});", stream_var, stream_expr));
        if throws {
            self.line(&format!("while let Some(__res) = {}.next().await {{", stream_var));
            self.indent += 1;
            self.line(&format!("let {} = __res?;", vars));
        } else {
            self.line(&format!("while let Some({}) = {}.next().await {{", vars, stream_var));
            self.indent += 1;
        }
        self.emit_for_body(s);
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
    }

    /// Emit `for item in rx:` as a `while let Some(item) = rx.recv().await { body }`.
    pub(crate) fn emit_for_channel(&mut self, s: &ForStmt, rx_name: String) {
        let vars = if s.vars.is_empty() {
            "_".into()
        } else {
            s.vars.iter().map(|v| escape_rust_keyword(v)).collect::<Vec<_>>().join(", ")
        };
        self.line(&format!("while let Some({}) = {}.recv().await {{", vars, rx_name));
        self.indent += 1;
        self.emit_for_body(s);
        self.indent -= 1;
        self.line("}");
    }

    pub(crate) fn emit_for_broadcast(&mut self, s: &ForStmt, rx_name: String) {
        let vars = if s.vars.is_empty() {
            "_".into()
        } else {
            s.vars.iter().map(|v| escape_rust_keyword(v)).collect::<Vec<_>>().join(", ")
        };
        // In single-thread mode, LocalBroadcastReceiver::recv() returns T (no Result).
        if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
            self.line("loop {");
            self.indent += 1;
            self.line(&format!("let {} = {}.recv().await;", vars, rx_name));
            self.emit_for_body(s);
            self.indent -= 1;
            self.line("}");
        } else {
            self.line(&format!("while let Ok({}) = {}.recv().await {{", vars, rx_name));
            self.indent += 1;
            self.emit_for_body(s);
            self.indent -= 1;
            self.line("}");
        }
    }

    pub(crate) fn emit_for_watch(&mut self, s: &ForStmt, rx_name: String) {
        let vars = if s.vars.is_empty() {
            "_".into()
        } else {
            s.vars.iter().map(|v| escape_rust_keyword(v)).collect::<Vec<_>>().join(", ")
        };
        self.line(&format!("while {}.changed().await.is_ok() {{", rx_name));
        self.indent += 1;
        self.line(&format!("let {} = {}.borrow().clone();", vars, rx_name));
        self.emit_for_body(s);
        self.indent -= 1;
        self.line("}");
    }

}
