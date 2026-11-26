use super::Transpiler;
use crate::ast::{BindingKind, Expr, ExprKind, MatchBody, OwnerQual, Stmt, Type};
use super::helpers::collect_var_names;

/// Output of `Transpiler::collect_with_await_signals`: candidate names referenced inside at
/// least one `with` block anywhere in the scanned body (`referenced` — these need lock/
/// interior-mutability semantics, never a plain auto-ref borrow, regardless of awaiting), and
/// the subset of those whose block provably holds across a genuine await (`awaited` — these
/// additionally need the `'task` lock variant). `awaited` is always a subset of `referenced`.
///
/// `unresolved_call` is a *separate* subset of `referenced`: names whose `with` block span
/// contains a call to a free function this pre-pass has no signature for (declared later, in
/// another file, or genuinely external/opaque — same notion of "unresolved" as
/// `Transpiler::unresolved_call_args`). Such a call might itself await internally; the pass has
/// no way to tell, so it is never treated as an `awaited` signal (the plain, cheaper variant
/// stays the default — see docs/qualifiers.md's residual-gap section). But combined with
/// holding the lock across that call's whole span, it is exactly the shape that can deadlock at
/// runtime with no compile error, so `infer_fn_body_qualifiers` warns on it by default when the
/// value resolves to the plain variant. `unresolved_call` is always a subset of `referenced`,
/// independent of `awaited` (a block can be in both, neither, or either alone).
#[derive(Default)]
struct WithSignals {
    referenced: std::collections::HashSet<String>,
    awaited: std::collections::HashSet<String>,
    unresolved_call: std::collections::HashSet<String>,
}

impl Transpiler {
    /// Pre-pass: walk a function body and populate `inferred_qualifiers`.
    ///
    /// Each anonymous local variable starts as a candidate for all qualifiers:
    /// {Stack, Owned, Shared, Actor, Guard}. Every usage signal eliminates
    /// incompatible qualifiers from the candidate set (constraint elimination).
    ///
    /// Resolution at the end of the pass:
    /// - exactly 1 candidate remaining → that qualifier is inferred
    /// - 0 candidates → conflict error (no qualifier satisfies all constraints)
    /// - >1 candidates → no inference (size-based fallback applies at emit time)
    ///
    /// Alias rule: `let y = x` records `y` as an alias of `x`. Constraints applied
    /// to either member are propagated to the whole group.
    pub(crate) fn infer_qualifiers(&mut self, stmts: &[Stmt]) {
        self.inferred_qualifiers.clear();
        self.scan_copied_literal_demands(stmts);
        self.observed_locals.clear();
        self.task_method_call_vars.clear();
        self.unresolved_call_args.clear();
        self.cpu_decision_notes.clear();
        self.cpu_decision_reasons.clear();

        // Re-seed `'observed`-qualified parameters right after the clear above (not in
        // `seed_param_locals`, which runs *before* this function's first call for the
        // enclosing function body — `emit_body`/`emit_body_optional_last` call
        // `infer_qualifiers` again for nested blocks too, each time clearing
        // `observed_locals` unconditionally, so registering params anywhere upstream of
        // this point would just get wiped out again here). `fn_current_params` is
        // populated once per function (name → declared type, set in `emit_fn` before
        // `emit_body` runs) and stays valid across every nested `infer_qualifiers` call
        // within the same function body, so re-seeding here on every call is redundant
        // but harmless — same idempotent shape as `observed_bare`'s own per-call
        // resolution further down. A bare (no explicit base) `'observed` param defaults
        // to `'actor'observed` via `Transpiler::resolve_bare_observed` — see that
        // function's doc for why params/fields/returns get this simpler default instead
        // of the local-binding usage-based inference the rest of this function
        // implements for bare *local* `'observed` bindings.
        for (name, ty) in self.fn_current_params.clone() {
            if let Type::Qualified(base_qualified, OwnerQual::Observed) = Self::resolve_bare_observed(&ty) {
                if let Type::Qualified(inner, base) = *base_qualified {
                    if let Type::Named(n) = *inner {
                        self.observed_locals.insert(name, (n, base));
                    }
                }
            }
        }

        let mut alias_of: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut anonymous_vars: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut var_struct_types: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut mut_bindings: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut tick_bindings: std::collections::HashSet<String> = std::collections::HashSet::new();
        // Union-typed params: maps name → initial candidate set (the Union members).
        let mut union_initial: std::collections::HashMap<String, Vec<OwnerQual>> = std::collections::HashMap::new();
        // Params eligible for auto-ref inference (bare named type, in type_sizes).
        let mut auto_ref_param_vars: std::collections::HashSet<String> = std::collections::HashSet::new();
        // Params that received a qualifier demand or storage signal during the walk.
        // If a param is NOT in this set after the walk, it is a candidate for auto-ref.
        let mut has_qualifier_constraint: std::collections::HashSet<String> = std::collections::HashSet::new();

        let return_qual = self.fn_return_ty.as_ref().and_then(qual_of_type);

        // Seed anonymous_vars with unqualified and Union-qualified parameters so that
        // body usage signals can constrain them just like local let-bindings.
        for (name, ty) in &self.fn_current_params {
            match ty {
                // Bare T parameter — full candidate set.
                // Only include parameters whose type is a user-defined struct or enum
                // (present in type_sizes). Primitives, traits, type aliases, fn-type aliases,
                // and type parameters are excluded: the fallback would infer 'inline and
                // emit_param would wrap them incorrectly (Addable'inline → "Addable" instead
                // of impl Addable, Pt'inline bypasses the non-fn alias expansion, etc.).
                // A struct literally named with one uppercase letter (`struct P`) parses its
                // uses as `Type::TypeParam` (the implicit-generic spelling); when such a
                // struct is actually declared, treat it as the named type it refers to.
                Type::Named(n) | Type::TypeParam(n) if self.type_sizes.contains_key(n.as_str())
                    || self.all_struct_types.contains(n.as_str())
                    || self.all_enum_types.contains(n.as_str()) => {
                    anonymous_vars.insert(name.clone());
                    // Track the struct/enum type name so resolve_fallback knows it's a user struct type.
                    var_struct_types.insert(name.clone(), n.clone());
                    // Eligible for auto-ref inference — free functions only, known-size types only.
                    // Structs and enums with dynamic fields (arrays/dicts/sets: in
                    // all_struct_types/all_enum_types but not type_sizes) are eligible too — they
                    // benefit most, since a by-value param would be cloned at every call site.
                    // Actor-source types (some function returns `T'actor`/`T'guard`) stay excluded:
                    // bare `T` params of those default to 'actor propagation instead.
                    if !self.in_struct_method
                        && (self.type_sizes.contains_key(n.as_str())
                            || ((self.all_struct_types.contains(n.as_str())
                                || self.all_enum_types.contains(n.as_str()))
                                && !self.actor_source_types.contains(n.as_str())))
                    {
                        auto_ref_param_vars.insert(name.clone());
                    }
                }
                // Bare [T] / {K=V} / {T} parameter — array/dict/set. Same auto-ref treatment
                // as bare struct params: free functions only (never struct methods — mirrors
                // the deliberately-unresolved struct-method case above). Unlike structs, these
                // have no entry in type_sizes/all_struct_types (they're built-in collection
                // types, not user-defined), so eligibility doesn't gate on that — only on
                // being a free-function param at all.
                Type::Array(_) | Type::Dict(_, _) | Type::Set(_) => {
                    anonymous_vars.insert(name.clone());
                    if !self.in_struct_method {
                        auto_ref_param_vars.insert(name.clone());
                    }
                }
                // T? parameter — bare optional struct: eligible for qualifier inference.
                // Optional params are never auto-ref (Option<&T> is not useful).
                Type::Optional(inner) => {
                    if let Type::Named(n) = inner.as_ref() {
                        if self.type_sizes.contains_key(n.as_str()) || self.qualified_struct_types.contains(n.as_str()) {
                            anonymous_vars.insert(name.clone());
                            var_struct_types.insert(name.clone(), n.clone());
                        }
                    }
                }
                // T'<group> parameter (includes T'new — Union([Owned, Shared, Actor, Guard]),
                // the candidate-set qualifier that replaced bare tick) — Union members as
                // candidate set. A committed `T'owned` parameter is NOT seeded here — like
                // `'shared`/`'actor`/`'guard`, it's a fixed contract, not inferred (see
                // OwnerQual::is_new's doc comment for why 'owned and 'new are distinguished).
                Type::Qualified(_, OwnerQual::Union(members)) => {
                    anonymous_vars.insert(name.clone());
                    union_initial.insert(name.clone(), members.clone());
                }
                _ => {}
            }
        }

        for stmt in stmts {
            collect_anonymous_vars(stmt, &mut anonymous_vars, &mut alias_of, &mut var_struct_types, &mut mut_bindings, &mut tick_bindings);
        }

        // A local declared with a qualifier group (`Counter'many a = ...`, `'one`/`'many`/`'mut`/`'req`
        // or `T'a|b|c`) is inferred like a group parameter: its candidates start as the group's
        // members and the call sites it is passed to narrow them (a `'many` parameter that resolved to
        // `'actor` makes `a` an `'actor` handle, reused across calls, not a throwaway wrapper).
        for stmt in stmts {
            collect_group_local_lets(stmt, &mut anonymous_vars, &mut union_initial, &mut var_struct_types, &mut mut_bindings);
        }

        // Bare `T'observed` locals (docs/book.md's "'observed" section, "Qualifier
        // inference for bare `'observed`"): represented at parse time as a single-level
        // `Qualified(Named(n), Observed)` — no base qualifier chosen yet. Judgment call
        // (see the task's own note that this is the one part of the spec most likely to
        // need one): rather than threading a whole new `Observed` member through this
        // file's general candidate-elimination lattice (every `constrain_candidates`/
        // `promote_task_variants`/`resolve_fallback` call site would need to learn about
        // it), a bare-observed local is seeded into the *exact same* `anonymous_vars`/
        // `var_struct_types`/`candidates` machinery as an ordinary bare struct local
        // (using its inner `Named` type) — every existing usage signal (task capture,
        // `def`-call, qualifier demand, `mut` binding, …) narrows it exactly as it would
        // a plain bare `FormModel` local — with exactly one extra restriction applied
        // below: `Shared` is eliminated from the candidate set up front, since
        // `'shared'observed` is never a legal resolution (rejected by the checker for an
        // explicit annotation — see `check_observed_compatibility` — and never a sane
        // *inferred* default either, since a `'shared` value has nothing for `'observed`
        // to notify about). With `Shared` gone, the existing fallback chain
        // (`'owned` > `'shared` > `'actor` > `'atomic` > `'guard`, `docs/book.md` §30)
        // already produces exactly the spec'd defaults for free: a genuine multi-owner
        // usage signal (e.g. passed to something demanding `'actor`) narrows the
        // candidate set down to `{Actor}` (or `{Actor, Guard}`) *before* the fallback
        // even runs, so it's chosen directly as the sole survivor; absent such a signal,
        // the untouched Step-1 size check (`'inline` vs continue) followed by the
        // ordered chain (`'owned` first among what's left) reproduces "otherwise resolve
        // 'inline'observed vs 'owned'observed via the size threshold" exactly. No
        // separate resolution algorithm needed — see the follow-up loop after the main
        // resolution loop below, which just reads back whatever `inferred_qualifiers`
        // this ordinary pipeline already produced and records it in `observed_locals`.
        let mut observed_bare: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        for stmt in stmts {
            collect_bare_observed_lets(stmt, &mut observed_bare);
        }
        for (name, struct_name) in &observed_bare {
            anonymous_vars.insert(name.clone());
            var_struct_types.insert(name.clone(), struct_name.clone());
        }

        // Each anonymous variable starts as a candidate for every qualifier.
        // T' → indirection-only; T'<group> → Union members; bare T → full set.
        let mut candidates: std::collections::HashMap<String, Vec<OwnerQual>> = anonymous_vars
            .iter()
            .map(|name| {
                let quals = if let Some(initial) = union_initial.get(name.as_str()) {
                    initial.clone()
                } else if tick_bindings.contains(name.as_str()) {
                    indirection_qualifiers()
                } else {
                    all_qualifiers()
                };
                (name.clone(), quals)
            })
            .collect();

        // Bare `'observed` locals: eliminate `Shared` from the candidate set up front —
        // see the long comment above `observed_bare`'s collection for why.
        for name in observed_bare.keys() {
            constrain_candidates(
                &mut candidates, name,
                &[OwnerQual::Inline, OwnerQual::Owned, OwnerQual::Actor, OwnerQual::ActorTask,
                  OwnerQual::Guard, OwnerQual::GuardTask, OwnerQual::Atomic],
                &alias_of,
            );
        }

        // Bare `'observed` locals: multi-owner usage signal ("passed to something that
        // demands `'actor`/`'guard`") — the spec's example for defaulting toward
        // `'actor'observed`. Real usage of an `'observed` local's base value always goes
        // through `.value` (`spawn_actor(c.value)`, never `spawn_actor(c)` — the bare
        // name refers to the *wrapper*, not the base value) — a shape the general
        // signal-collection walk below (`walk_expr_for_qualifiers`) does not recognize,
        // since every one of its call-site-demand checks matches only a bare
        // `ExprKind::Var` argument (see e.g. its own `Call` arm just below). Rather than
        // teach that whole general walk (and every other bare-`Var`-keyed signal check
        // alongside it — task captures, `with` blocks, …) about this one extra shape,
        // this is a narrow, dedicated scan for exactly the shape the spec's own example
        // needs: `<var>.value` passed as a direct call argument, at a statement's top
        // level, to a function whose declared parameter at that position demands
        // `'actor`/`'guard`. A deeper expression nesting (inside a binary op, a nested
        // call, a closure body, …) is not covered — a real, intentional scope
        // limitation of the bare-`'observed` inference judgment call (see this
        // session's report).
        for stmt in stmts {
            scan_observed_bare_multi_owner_signal(self, stmt, &observed_bare, &mut candidates, &alias_of);
        }

        // `mut` binding → mutation signal at declaration site: eliminates Shared.
        for var_name in &mut_bindings {
            constrain_candidates(
                &mut candidates, var_name,
                &[OwnerQual::Inline, OwnerQual::Owned, OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask],
                &alias_of,
            );
        }

        // Actor-source type constraint: if a type T is known to be produced by an 'actor-returning
        // function (recorded in actor_source_types during pre_scan), immediately constrain bare T
        // params to {Actor, Guard}. This enables automatic inference without manual annotation.
        for var_name in anonymous_vars.iter() {
            if let Some(struct_name) = var_struct_types.get(var_name.as_str()) {
                if self.actor_source_types.contains(struct_name.as_str()) {
                    constrain_candidates(
                        &mut candidates, var_name,
                        &[OwnerQual::Actor, OwnerQual::Guard],
                        &alias_of,
                    );
                    has_qualifier_constraint.insert(var_name.clone());
                }
            }
        }

        // Pre-pass: collect local variables assigned from 'actor-returning calls.
        // Recursive so nested let-bindings (inside if/for/while bodies) are found.
        self.infer_local_actor_vars.clear();
        fn collect_actor_lets(transpiler: &Transpiler, stmts: &[Stmt], out: &mut std::collections::HashSet<String>) {
            for stmt in stmts {
                match stmt {
                    Stmt::Let(s) => {
                        if let Some(val) = &s.value {
                            if transpiler.expr_returns_actor_qual(val) {
                                out.insert(s.name.clone());
                            }
                        }
                    }
                    Stmt::If(s) => {
                        for (_, body) in &s.branches { collect_actor_lets(transpiler, body, out); }
                        if let Some(eb) = &s.else_body { collect_actor_lets(transpiler, eb, out); }
                    }
                    Stmt::IfLet(s) => {
                        collect_actor_lets(transpiler, &s.then_body, out);
                        for branch in &s.elif_branches { collect_actor_lets(transpiler, &branch.body, out); }
                        if let Some(eb) = &s.else_body { collect_actor_lets(transpiler, eb, out); }
                    }
                    Stmt::While(s) => { collect_actor_lets(transpiler, &s.body, out); }
                    Stmt::For(s) => { collect_actor_lets(transpiler, &s.body, out); }
                    Stmt::Match(s) => {
                        for arm in &s.arms {
                            if let crate::ast::MatchBody::Block(body) = &arm.body {
                                collect_actor_lets(transpiler, body, out);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut local_actor_vars = std::collections::HashSet::new();
        collect_actor_lets(self, stmts, &mut local_actor_vars);
        self.infer_local_actor_vars = local_actor_vars;

        // Pre-pass: collect local variables assigned from 'shared-returning calls — the
        // 'shared counterpart of `collect_actor_lets` above. Checks `fn_return_types`
        // directly (a plain bool predicate, unlike `expr_returns_actor_qual`, since this
        // is the only caller and there's no reuse benefit to a shared helper here) rather
        // than folding into `collect_actor_lets`/`infer_local_actor_vars`: a 'shared source
        // is unambiguous (see `infer_local_shared_vars`'s doc in mod.rs) and gets
        // constrained straight to `[Shared]` below, not the `{Actor, Guard}` pair.
        self.infer_local_shared_vars.clear();
        fn collect_shared_lets(transpiler: &Transpiler, stmts: &[Stmt], out: &mut std::collections::HashSet<String>) {
            fn returns_shared(transpiler: &Transpiler, val: &Expr) -> bool {
                matches!(&val.kind, ExprKind::Call(callee, _)
                    if matches!(&callee.kind, ExprKind::Var(fn_name)
                        if matches!(transpiler.fn_return_types.get(fn_name.as_str()),
                            Some(Type::Qualified(_, OwnerQual::Shared)))))
            }
            for stmt in stmts {
                match stmt {
                    Stmt::Let(s) => {
                        if let Some(val) = &s.value {
                            if returns_shared(transpiler, val) {
                                out.insert(s.name.clone());
                            }
                        }
                    }
                    Stmt::If(s) => {
                        for (_, body) in &s.branches { collect_shared_lets(transpiler, body, out); }
                        if let Some(eb) = &s.else_body { collect_shared_lets(transpiler, eb, out); }
                    }
                    Stmt::IfLet(s) => {
                        collect_shared_lets(transpiler, &s.then_body, out);
                        for branch in &s.elif_branches { collect_shared_lets(transpiler, &branch.body, out); }
                        if let Some(eb) = &s.else_body { collect_shared_lets(transpiler, eb, out); }
                    }
                    Stmt::While(s) => { collect_shared_lets(transpiler, &s.body, out); }
                    Stmt::For(s) => { collect_shared_lets(transpiler, &s.body, out); }
                    Stmt::Match(s) => {
                        for arm in &s.arms {
                            if let crate::ast::MatchBody::Block(body) = &arm.body {
                                collect_shared_lets(transpiler, body, out);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut local_shared_vars = std::collections::HashSet::new();
        collect_shared_lets(self, stmts, &mut local_shared_vars);
        self.infer_local_shared_vars = local_shared_vars;

        // Direct 'actor constraint: any anonymous var (local or param) that is known to hold an
        // 'actor value (from infer_local_actor_vars) is constrained to {Actor, Guard} immediately.
        for var_name in self.infer_local_actor_vars.iter() {
            if anonymous_vars.contains(var_name.as_str()) {
                constrain_candidates(
                    &mut candidates, var_name,
                    &[OwnerQual::Actor, OwnerQual::Guard],
                    &alias_of,
                );
                has_qualifier_constraint.insert(var_name.clone());
            }
        }

        // Direct 'shared constraint: unambiguous (unlike Actor/Guard above), so this
        // resolves straight to a single candidate without needing a later disambiguating
        // signal (e.g. a call-site demand) to pick between multiple survivors.
        for var_name in self.infer_local_shared_vars.iter() {
            if anonymous_vars.contains(var_name.as_str()) {
                constrain_candidates(
                    &mut candidates, var_name,
                    &[OwnerQual::Shared],
                    &alias_of,
                );
                has_qualifier_constraint.insert(var_name.clone());
            }
        }

        for stmt in stmts {
            self.walk_stmt_for_qualifiers(
                stmt, &anonymous_vars, &var_struct_types, &alias_of,
                return_qual.as_ref(), &mut candidates, &auto_ref_param_vars,
                &mut has_qualifier_constraint,
            );
        }

        // Tail-expression inference: bare variable as last expression inherits return qualifier,
        // and any bare parameter returned by value escapes (suppresses auto-ref).
        if let Some(Stmt::Expr(e)) = stmts.iter().rev().find(|s| !matches!(s, Stmt::Defer(_))) {
            if let ExprKind::Var(name) = &e.kind {
                if let Some(ref rq) = return_qual {
                    if anonymous_vars.contains(name.as_str()) {
                        constrain_candidates(&mut candidates, name, std::slice::from_ref(rq), &alias_of);
                        self.mark_param_escapes(name, &alias_of, &auto_ref_param_vars, &mut has_qualifier_constraint);
                    }
                } else if self.fn_return_ty.is_some() {
                    self.mark_param_escapes(name, &alias_of, &auto_ref_param_vars, &mut has_qualifier_constraint);
                }
            }
        }

        // Local live-range analysis (extends the task-method-call heuristic above): a `with`
        // block conceptually holds its named value's lock for its whole span, so a genuine
        // await anywhere in that span — even one utterly unrelated to the guarded value, and
        // even when nothing called on the guarded value inside the block is itself declared
        // `task` — is a positive signal that the 'task lock variant is required. Scans the
        // whole body (including inside nested task/closure literals, which is exactly where a
        // captured actor/guard value is normally used) for such blocks; every named candidate
        // whose block provably holds across an await is fed into the same disambiguation signal
        // (`task_method_call_vars`) `constrain_task_captures` already populates above, whether or
        // not that var was also captured by a task/closure. See docs/qualifiers.md's "Inferring
        // 'actor'task/'guard'task from task-method calls" for the full design and worked example.
        let mut with_signals = WithSignals::default();
        self.collect_with_await_signals(stmts, &anonymous_vars, &var_struct_types, &mut with_signals);
        for name in &with_signals.referenced {
            // A `with` block always requires lock/interior-mutability semantics — never a
            // plain auto-ref borrow — regardless of whether this particular usage also
            // proves an await (mirrors the task-capture "storage signal" handling above).
            constrain_candidates(
                &mut candidates, name,
                &[OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask],
                &alias_of,
            );
            if auto_ref_param_vars.contains(name.as_str()) {
                has_qualifier_constraint.insert(name.clone());
            }
        }
        for name in &with_signals.awaited {
            promote_task_variants(&mut candidates, name, &alias_of);
            self.task_method_call_vars.insert(name.clone());
        }

        // Resolve candidates → inferred_qualifiers.
        for (var_name, remaining) in &candidates {
            // Only report for roots (not aliases) to avoid duplicate errors.
            let is_alias = alias_of.contains_key(var_name.as_str());
            // If both a plain qualifier and its 'task variant survived elimination, pick
            // one based on whether a task-declared method was called on this variable.
            let mut remaining: Vec<OwnerQual> = remaining.clone();
            let has_task_signal = self.task_method_call_vars.contains(var_name.as_str());
            let plain_chosen_by_default = !has_task_signal && [
                (OwnerQual::Actor, OwnerQual::ActorTask),
                (OwnerQual::Guard, OwnerQual::GuardTask),
            ].iter().any(|(plain, task)| {
                remaining.iter().any(|q| quals_equal(q, plain)) && remaining.iter().any(|q| quals_equal(q, task))
            });
            if plain_chosen_by_default {
                // Undecidable, not proven: say so when the value left for a function the pass
                // could not look into (the cheaper variant stays the default, see docs/qualifiers.md).
                let root = alias_of.get(var_name.as_str()).map(|s| s.as_str()).unwrap_or(var_name.as_str());
                let callee = self.unresolved_call_args.get(var_name.as_str())
                    .or_else(|| self.unresolved_call_args.get(root))
                    .or_else(|| alias_of.iter()
                        .filter(|(_, target)| target.as_str() == root)
                        .find_map(|(alias, _)| self.unresolved_call_args.get(alias.as_str())));
                if let Some(callee) = callee {
                    self.cpu_decision_notes.insert(var_name.clone(), format!(
                        "plain variant picked by default: passed to `{callee}`, whose signature is not visible \
                         here (declared later, in another file, or external); if it awaits while holding the \
                         value, annotate the `'task` variant explicitly"
                    ));
                }
            }
            disambiguate_task_variant(&mut remaining, has_task_signal);
            match remaining.len() {
                0 if !is_alias => {
                    let line = self.fn_current_param_lines.get(var_name.as_str()).copied().unwrap_or(0);
                    self.push_error(line, 0, format!(
                        "`{}` has no valid qualifier — usage constraints are incompatible\n  \
                         fix: annotate `{}` explicitly",
                        var_name, var_name
                    ));
                }
                1 => {
                    let mut why = format!("the usage constraints leave only {}", cpu_qual_text(&remaining[0]));
                    if union_initial.contains_key(var_name.as_str()) && !self.fn_current_params.contains_key(var_name.as_str()) {
                        why = format!("a local declared with a qualifier group, narrowed by the parameters it is passed to (an 'actor demand wins over a 'shared one): {why}");
                    }
                    if matches!(remaining[0], OwnerQual::ActorTask | OwnerQual::GuardTask) {
                        why.push_str(" (a task-declared method is called on it, or it is held across an await: the tokio lock)");
                    }
                    self.record_cpu_reason(var_name, why, alias_of.get(var_name.as_str()));
                    self.inferred_qualifiers.insert(var_name.clone(), remaining[0].clone());
                }
                _ => {
                    // Pre-fallback: universal borrow inference for bare parameters.
                    // If the param had no qualifier demand or storage signal during the walk,
                    // resolve to Counter& (immutable) or mut Counter& (mutable).
                    if auto_ref_param_vars.contains(var_name.as_str())
                        && !has_qualifier_constraint.contains(var_name.as_str())
                    {
                        let is_mut = self.fn_current_params_mut.contains(var_name.as_str());
                        let qual = if is_mut { OwnerQual::BorrowMut } else { OwnerQual::Borrow };
                        self.record_cpu_reason(var_name, if is_mut {
                            "no storage signal (never stored, returned or captured) and the parameter is `mut`: lent as `&mut`".to_string()
                        } else {
                            "no storage signal (never stored, returned or captured): borrowed read-only".to_string()
                        }, alias_of.get(var_name.as_str()));
                        self.inferred_qualifiers.insert(var_name.clone(), qual);
                        continue;
                    }
                    // A lent `mut` struct parameter probed unlent keeps `&mut` unless a demand
                    // narrowed it to a lock handle: the size fallback must not decide it.
                    if self.unlent_probe.contains(var_name.as_str()) { continue; }
                    // Multiple candidates remaining: apply priority-ordered fallback.
                    let type_size = var_struct_types.get(var_name.as_str())
                        .and_then(|tn| self.type_sizes.get(tn.as_str()))
                        .copied();
                    let size_boxing = self.config.mode == crate::transpiler::TranspileMode::Strict;
                    if let Some(q) = resolve_fallback(
                        &remaining, false, type_size, self.config.inline_auto_bytes, size_boxing,
                    ) {
                        let left = remaining.iter().map(cpu_qual_text).collect::<Vec<_>>().join(", ");
                        let inline_possible = remaining.iter().any(|c| quals_equal(c, &OwnerQual::Inline));
                        let chain = "the first of owned > shared > actor > atomic > guard that remains";
                        let why = if !inline_possible {
                            format!("constraints left several candidates ({left}), `'inline` ruled out by a storage signal: {chain}")
                        } else if matches!(q, OwnerQual::Inline) {
                            match type_size {
                                Some(size) if size_boxing => format!(
                                    "no constraint narrowed it ({left} remain): fallback keeps it inline, {size} bytes <= --inline-auto-bytes {}",
                                    self.config.inline_auto_bytes
                                ),
                                Some(_) => format!(
                                    "no constraint narrowed it ({left} remain): fallback keeps it inline (size boxing only applies in strict mode)"
                                ),
                                None => format!(
                                    "no constraint narrowed it ({left} remain): fallback keeps it inline (its size is not known)"
                                ),
                            }
                        } else {
                            format!(
                                "no constraint narrowed it ({left} remain), and {} bytes > --inline-auto-bytes {}: {chain}",
                                type_size.unwrap_or(0), self.config.inline_auto_bytes
                            )
                        };
                        self.record_cpu_reason(var_name, why, alias_of.get(var_name.as_str()));
                        self.inferred_qualifiers.insert(var_name.clone(), q);
                    }
                }
            }
        }

        // Default warning for the one subset of the residual gap worth flagging unconditionally
        // (see docs/qualifiers.md's "The residual gap, and what to do about it"): a value held
        // across a `with` block whose span also contains a call to a free function this pass
        // has no signature for. If that unresolved call itself awaits, holding a plain
        // (non-`'task`) lock across it deadlocks at runtime with no compile error — so when the
        // value resolved to the plain variant despite this signal, say so, with no flag needed
        // (unlike the broader, much noisier `--show-qualifiers` note for any value merely
        // escaping into an unresolved callee, `with`-held or not).
        for name in &with_signals.unresolved_call {
            if alias_of.contains_key(name.as_str()) { continue; }
            if matches!(self.inferred_qualifiers.get(name.as_str()), Some(OwnerQual::Actor | OwnerQual::Guard)) {
                let line = self.fn_current_param_lines.get(name.as_str()).copied().unwrap_or(0);
                let message = format!(
                    "`{name}` is held across a `with` block whose span calls a function with no \
                     visible signature here (declared later, in another file, or external); \
                     inferred as the plain (non-`'task`) lock variant by default. If that call \
                     awaits while `{name}` is held, this deadlocks at runtime with no compile \
                     error — annotate `{name}` as `'actor'task`/`'guard'task` explicitly if it can"
                );
                // `infer_qualifiers` runs more than once for the same real function body (a
                // pre-inference pass ahead of parameter emission, then again inside `emit_body`
                // — see emit_top.rs's "Pre-inference pass" comment); dedupe so the same site
                // isn't reported twice.
                if self.with_block_unresolved_call_warned.insert((line, message.clone())) {
                    self.push_warning(line, 0, message);
                }
            }
        }

        // `mut [T]` / `mut {K=V}` / `mut {T}` parameters lend the caller's content as `&mut`
        // (docs/book.md's "`mut` vs `var` on a struct parameter") — unconditionally, so the
        // signature a caller sees never depends on what the body happens to do with the
        // parameter (`b[0] = x` as well as `b.append(x)`), and is the same in a free function
        // and a struct method (whose call sites can't be told anything else).
        for name in self.fn_current_params_lent.clone() {
            if self.fn_current_params.contains_key(name.as_str()) {
                self.cpu_decision_reasons.insert(name.clone(),
                    "a `mut` array/dict/set parameter is always lent as `&mut`, whatever the body does".to_string());
                self.inferred_qualifiers.insert(name, OwnerQual::BorrowMut);
            }
        }

        self.pin_param_quals(stmts);

        // Bare `'observed` locals: read back whatever the ordinary bare-struct
        // resolution above just produced (`Inline`/`Owned`/`Actor`/`ActorTask`/`Guard`/
        // `GuardTask` — `Shared` was excluded up front, so it never appears here) and
        // record it in `observed_locals` for `emit_let`/`emit_methods` to consume.
        // `ActorTask`/`GuardTask` are treated the same as `Actor`/`Guard` by the
        // consumers of this map (tokio-lock variants of the same representation).
        for (name, struct_name) in &observed_bare {
            if let Some(q) = self.inferred_qualifiers.get(name).cloned() {
                self.observed_locals.insert(name.clone(), (struct_name.clone(), q));
            }
        }
    }

    /// The parameter `var_name` (or the parameter it aliases) leaves the function by value
    /// (returned, stored, forwarded to a by-value parameter, ...): no universal borrow for it.
    /// Not for a `mut` parameter: it lends the caller's own value (`&mut`, docs/book.md "`mut` vs
    /// `var` on a struct parameter") whatever the body does with it — taking it by value would
    /// silently drop the callee's writes, and forwarding it to another `mut` parameter (a bare
    /// type in `fn_sigs`, itself lent) is a reborrow, not an escape.
    /// Not on a GPU target either: the cuda/rocm/metal host emitters render every free function
    /// they own with its struct/array/dict/set parameters as `&T` and coerce call arguments from
    /// the *declared* types (`gpu_common::is_ref_worthy_type`, `fn_ref_params`), so a parameter
    /// this pass took by value would disagree with them at every call crossing the two emitters
    /// (boring-llm: `fold_cache(model, cache)`, `expected GenCache, found &GenCache`).
    fn mark_param_escapes(
        &self,
        var_name: &str,
        alias_of: &std::collections::HashMap<String, String>,
        auto_ref_param_vars: &std::collections::HashSet<String>,
        has_qualifier_constraint: &mut std::collections::HashSet<String>,
    ) {
        if self.config.is_gpu_target {
            return;
        }
        let root = alias_of.get(var_name).map(|s| s.as_str()).unwrap_or(var_name);
        for name in [root, var_name] {
            if auto_ref_param_vars.contains(name) && !self.fn_current_params_mut.contains(name) {
                has_qualifier_constraint.insert(name.to_string());
            }
        }
    }

    /// While a function body is being emitted, put its parameters back to the qualifier the
    /// signature gave them (`pinned_param_quals`, set by `emit_fn`). This pass may run on a
    /// nested slice of the body (a match arm, an `if` branch), where a parameter's uses are only
    /// partly visible: e.g. `match raw:` at the top makes `raw` owned, while the arm that merely
    /// forwards `raw` to a borrowing callee would decide it borrowed — and its call site would then
    /// pass the owned value where `&T` is expected. A name the slice itself binds (a local
    /// shadowing the parameter) is left to this pass.
    fn pin_param_quals(&mut self, stmts: &[Stmt]) {
        let Some(pinned) = self.pinned_param_quals.clone() else { return };
        let mut local_names = std::collections::HashSet::new();
        {
            let (mut alias_of, mut var_struct_types) = (std::collections::HashMap::new(), std::collections::HashMap::new());
            let (mut mut_bindings, mut tick_bindings) = (std::collections::HashSet::new(), std::collections::HashSet::new());
            let mut union_initial = std::collections::HashMap::new();
            for stmt in stmts {
                collect_anonymous_vars(stmt, &mut local_names, &mut alias_of, &mut var_struct_types, &mut mut_bindings, &mut tick_bindings);
                collect_group_local_lets(stmt, &mut local_names, &mut union_initial, &mut var_struct_types, &mut mut_bindings);
            }
        }
        for (name, q) in pinned {
            if local_names.contains(name.as_str()) || !self.fn_current_params.contains_key(name.as_str()) {
                continue;
            }
            match q {
                Some(q) => { self.inferred_qualifiers.insert(name, q); }
                None => { self.inferred_qualifiers.remove(name.as_str()); }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_stmt_for_qualifiers(
        &mut self,
        stmt: &Stmt,
        anonymous_vars: &std::collections::HashSet<String>,
        var_struct_types: &std::collections::HashMap<String, String>,
        alias_of: &std::collections::HashMap<String, String>,
        return_qual: Option<&OwnerQual>,
        candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
        auto_ref_param_vars: &std::collections::HashSet<String>,
        has_qualifier_constraint: &mut std::collections::HashSet<String>,
    ) {
        match stmt {
            Stmt::Let(s) => {
                if let Some(val) = &s.value {
                    self.walk_expr_for_qualifiers(val, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            Stmt::Expr(e) => {
                self.walk_expr_for_qualifiers(e, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            Stmt::Return(r) => {
                if let Some(e) = &r.value {
                    if let ExprKind::Var(name) = &e.kind {
                        if let Some(rq) = return_qual {
                            if anonymous_vars.contains(name.as_str()) {
                                constrain_candidates(candidates, name, std::slice::from_ref(rq), alias_of);
                            }
                        }
                        self.mark_param_escapes(name, alias_of, auto_ref_param_vars, has_qualifier_constraint);
                    }
                    self.walk_expr_for_qualifiers(e, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            Stmt::If(s) => {
                for (cond, body) in &s.branches {
                    self.walk_expr_for_qualifiers(cond, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    for st in body {
                        self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, return_qual, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                }
                if let Some(else_body) = &s.else_body {
                    for st in else_body {
                        self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, return_qual, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                }
            }
            Stmt::While(s) => {
                self.walk_expr_for_qualifiers(&s.condition, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                for st in &s.body {
                    self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, return_qual, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            Stmt::For(s) => {
                self.walk_expr_for_qualifiers(&s.iterable, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                for st in &s.body {
                    self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, return_qual, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            Stmt::Match(s) => {
                // A param used as a match subject must be owned (taken by value) so that
                // bound variables in arm patterns have their concrete field types, not references.
                // Suppress auto-ref inference for such params.
                if let ExprKind::Var(vname) = &s.subject.kind {
                    if auto_ref_param_vars.contains(vname.as_str()) {
                        has_qualifier_constraint.insert(vname.clone());
                    }
                }
                self.walk_expr_for_qualifiers(&s.subject, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                for arm in &s.arms {
                    if let Some(guard) = &arm.guard {
                        self.walk_expr_for_qualifiers(guard, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                    match &arm.body {
                        MatchBody::Expr(e) => {
                            self.walk_expr_for_qualifiers(e, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                        }
                        MatchBody::Block(stmts) => {
                            for st in stmts {
                                self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, return_qual, candidates, auto_ref_param_vars, has_qualifier_constraint);
                            }
                        }
                    }
                }
            }
            // Destructuring `let Some(x) = param.field else { ... }` requires moving out of
            // `param.field`. If `param` is auto-ref inferred as `&T`, this fails (can't move
            // out of a shared reference). Suppress auto-ref for the param.
            Stmt::LetDestructure(s) => {
                if let ExprKind::Field(obj, _) = &s.value.kind {
                    if let ExprKind::Var(vname) = &obj.kind {
                        if auto_ref_param_vars.contains(vname.as_str()) && !self.fn_current_params_mut.contains(vname.as_str()) {
                            has_qualifier_constraint.insert(vname.clone());
                        }
                    }
                }
                self.walk_expr_for_qualifiers(&s.value, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            // if-let patterns: `let Some(x) = param.field` in a CondClause moves out of
            // `param.field` — suppress auto-ref on the root param variable.
            Stmt::IfLet(s) => {
                for clause in &s.clauses {
                    self.walk_cond_clause_for_qualifiers(clause, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
                for st in &s.then_body {
                    self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, return_qual, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
                for branch in &s.elif_branches {
                    for clause in &branch.clauses {
                        self.walk_cond_clause_for_qualifiers(clause, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                    for st in &branch.body {
                        self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, return_qual, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                }
                if let Some(else_body) = &s.else_body {
                    for st in else_body {
                        self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, return_qual, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                }
            }
            // guard let Some(x) = param.field else: — same ownership constraint as IfLet/LetDestructure.
            Stmt::Guard(s) => {
                if let crate::ast::GuardCond::Clauses(clauses) = &s.cond {
                    for clause in clauses {
                        self.walk_cond_clause_for_qualifiers(clause, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                }
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_expr_for_qualifiers(
        &mut self,
        expr: &Expr,
        anonymous_vars: &std::collections::HashSet<String>,
        var_struct_types: &std::collections::HashMap<String, String>,
        alias_of: &std::collections::HashMap<String, String>,
        candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
        auto_ref_param_vars: &std::collections::HashSet<String>,
        has_qualifier_constraint: &mut std::collections::HashSet<String>,
    ) {
        match &expr.kind {
            ExprKind::Call(callee, args) => {
                self.walk_expr_for_qualifiers(callee, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                // Detect struct-constructor call: `Foo(field: expr, ...)`.
                // In boring, `field: expr` inside a call is a single-param closure `(field): expr`
                // that serves as a labeled-arg shorthand for struct construction.
                // These are NOT real closures — their bodies should be walked without capture constraints.
                let is_struct_ctor = if let ExprKind::Var(fn_name) = &callee.kind {
                    fn_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                        && self.struct_fields.contains_key(fn_name.as_str())
                } else { false };
                for arg in args {
                    // For struct-ctor calls, unwrap single-param labeled-arg closures.
                    let walk_target: &Expr = if is_struct_ctor {
                        if let ExprKind::Closure(params, _, body, _, _) = &arg.value.kind {
                            if params.len() == 1 {
                                if let crate::ast::ClosureBody::Expr(e) = body { e.as_ref() } else { &arg.value }
                            } else { &arg.value }
                        } else { &arg.value }
                    } else { &arg.value };
                    self.walk_expr_for_qualifiers(walk_target, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
                // Call site with a concrete qualifier demand: intersect to the compatible set.
                // For 'shared/'actor/'guard demands, 'inline and 'owned are also compatible
                // because a plain T or Box<T> can be wrapped at the call site.
                if let ExprKind::Var(fn_name) = &callee.kind {
                    let param_types = self.fn_sigs.get(fn_name.as_str()).cloned();
                    if param_types.is_none() && !is_struct_ctor {
                        for arg in args {
                            if let ExprKind::Var(v) = &arg.value.kind {
                                if anonymous_vars.contains(v.as_str()) {
                                    self.unresolved_call_args.entry(v.clone()).or_insert_with(|| fn_name.clone());
                                }
                                // Unresolved callee (e.g. enum variant ctor, Some(d), closure param):
                                // conservatively treat the argument as escaping by value.
                                self.mark_param_escapes(v, alias_of, auto_ref_param_vars, has_qualifier_constraint);
                            }
                        }
                    }
                    if let Some(param_types) = param_types {
                        for (i, arg) in args.iter().enumerate() {
                            let Some(param_ty) = param_types.get(i) else { continue };
                            let ExprKind::Var(var_name) = &arg.value.kind else { continue };
                            let is_borrowed_param = matches!(
                                param_ty.without_mut(),
                                Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut
                                    | OwnerQual::BorrowShared | OwnerQual::BorrowOption
                                    | OwnerQual::BorrowOptionMut | OwnerQual::BorrowOwned
                                    | OwnerQual::BorrowWeak)
                            );
                            if is_borrowed_param {
                                continue;
                            }
                            let Some(demanded) = qual_of_type(param_ty) else {
                                // Callee takes this parameter by value (no Borrow or owner qualifier):
                                // if it's a non-primitive type, the argument escapes / is consumed.
                                if matches!(
                                    param_ty.without_mut(),
                                    Type::Named(_) | Type::TypeParam(_) | Type::Array(_)
                                        | Type::Dict(_, _) | Type::Set(_) | Type::Tuple(_)
                                        | Type::Optional(_)
                                ) {
                                    self.mark_param_escapes(var_name, alias_of, auto_ref_param_vars, has_qualifier_constraint);
                                }
                                continue;
                            };
                            if anonymous_vars.contains(var_name.as_str()) {
                                // Cross-function propagation (docs/qualifiers.md's "Inferring
                                // 'actor'task/'guard'task"): the callee's own signature already
                                // demands the 'task lock variant (either because it was inferred
                                // from the callee's body — see `collect_with_await_signals` below
                                // — or explicitly annotated). `coercible_from(ActorTask/GuardTask)`
                                // only accepts the exact 'task variant, so without first widening
                                // this argument's own candidate set the same way a task/closure
                                // capture would (`promote_task_variants`), a caller whose value is
                                // still only a plain `Actor`/`Guard` candidate would have its
                                // candidate set intersected to empty here — a spurious "no valid
                                // qualifier" conflict instead of the caller silently adopting the
                                // 'task variant too (the two lock types are different concrete Rust
                                // types; the caller MUST agree with the callee, it cannot just
                                // decline). This is the only place a plain `Actor`/`Guard` candidate
                                // is ever widened outside an actual task/closure capture — it never
                                // fires unless some callee has already proven (or been told) it
                                // needs the async lock, so it can never fire from mere absence of
                                // proof (see the module doc comment's "direction 2" design note).
                                if matches!(demanded, OwnerQual::ActorTask | OwnerQual::GuardTask) {
                                    promote_task_variants(candidates, var_name, alias_of);
                                }
                                // Optional params require exact qualifier match: Option<T> cannot be
                                // auto-coerced to Option<Arc<Mutex<T>>> at the call site.
                                //
                                // A plain `'inline`/`'owned` argument would be wrapped at the call
                                // site (`run(&Arc::new(Mutex::new(st)))`), which *moves* it: the
                                // caller's own later reads then fail rustc E0382, and — worse —
                                // mutations the callee makes would never be visible to them. So
                                // an `'actor`/`'guard` demand promotes the caller's variable to
                                // that qualifier too (same as declaring it `T'actor` by hand).
                                let compatible = if matches!(param_ty, Type::Optional(_))
                                    || matches!(demanded, OwnerQual::Actor | OwnerQual::Guard)
                                {
                                    vec![demanded.clone()]
                                } else {
                                    coercible_from(demanded.clone())
                                };
                                // A caller value that is already a shared handle (its candidates hold
                                // neither `'inline` nor `'owned`, e.g. a `T'many` local) and is also
                                // demanded as `'actor` elsewhere keeps being `'actor`: a `'shared`
                                // parameter then gets an immutable snapshot of it (`Arc::new(<locked
                                // clone>)`), so the `'actor` demand wins over a `'shared` one.
                                let mut compatible = compatible;
                                if matches!(demanded, OwnerQual::Shared)
                                    && !matches!(param_ty, Type::Optional(_))
                                    && candidates.get(var_name.as_str()).is_some_and(|c|
                                        !c.iter().any(|q| matches!(q, OwnerQual::Inline | OwnerQual::Owned)))
                                {
                                    compatible.push(OwnerQual::Actor);
                                }
                                constrain_candidates(candidates, var_name, &compatible, alias_of);
                                // A concrete qualifier demand (not Borrow/BorrowMut) is a
                                // qualifier-demand signal: auto-ref inference does not apply.
                                if !matches!(demanded, OwnerQual::Borrow | OwnerQual::BorrowMut) {
                                    self.mark_param_escapes(var_name, alias_of, auto_ref_param_vars, has_qualifier_constraint);
                                }
                            }
                        }
                    }
                    // Struct constructor call: `Env(parent = x, ...)` or positional `Boxed(x)` —
                    // storing a parameter in a struct field escapes it (no universal borrow), and
                    // the member it lands in constrains its qualifier like any other demand: the
                    // labelled field, or for a positional argument the field at its position.
                    let is_struct_ctor = fn_name.chars().next()
                        .map(|c| c.is_uppercase()).unwrap_or(false)
                        && self.struct_fields.contains_key(fn_name.as_str());
                    if is_struct_ctor {
                        let fields = self.struct_fields.get(fn_name.as_str()).cloned().unwrap_or_default();
                        let mut positional = 0usize;
                        for arg in args {
                            // Resolve both explicit label (`field= x`) and closure-style (`field: x`).
                            let (field_name_opt, val_expr): (Option<&String>, &Expr) =
                                if let Some(lbl) = &arg.label {
                                    (Some(lbl), &arg.value)
                                } else if let ExprKind::Closure(params, _, body, _, _) = &arg.value.kind {
                                    if params.len() == 1 {
                                        let field_name = &params[0].name;
                                        if let crate::ast::ClosureBody::Expr(e) = body {
                                            (Some(field_name), e.as_ref())
                                        } else { (None, &arg.value) }
                                    } else { (None, &arg.value) }
                                } else {
                                    // A positional argument fills the field at its position.
                                    let field = fields.get(positional).map(|(n, _)| n);
                                    positional += 1;
                                    (field, &arg.value)
                                };
                            let ExprKind::Var(var_name) = &val_expr.kind else { continue };
                            self.mark_param_escapes(var_name, alias_of, auto_ref_param_vars, has_qualifier_constraint);
                            if !anonymous_vars.contains(var_name.as_str()) { continue; }
                            let Some(field_name) = field_name_opt else { continue };
                            let Some((_, field_ty)) = fields.iter().find(|(n, _)| n == field_name) else { continue };
                            let Some(demanded) = qual_of_type(field_ty) else { continue };
                            let compatible = if matches!(field_ty, Type::Optional(_)) {
                                vec![demanded.clone()]
                            } else {
                                coercible_from(demanded.clone())
                            };
                            constrain_candidates(candidates, var_name, &compatible, alias_of);
                        }
                    }
                }
            }
            ExprKind::MethodCall(obj, method, args) => {
                self.walk_expr_for_qualifiers(obj, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                for arg in args {
                    self.walk_expr_for_qualifiers(&arg.value, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
                // A parameter of a method declared `'actor`/`'guard` (explicitly, or inferred by
                // `infer_actor_params` for a stored `mut` parameter) takes the caller's value as
                // a shared handle: like for a free function, the argument variable is promoted.
                {
                    let recv_ty = self.method_receiver_type(obj, var_struct_types, alias_of);
                    let decl = recv_ty
                        .and_then(|t| self.struct_method_overload_decls.get(&format!("{}::{}", t, method)))
                        .filter(|ds| ds.len() == 1)
                        .map(|ds| ds[0].clone());
                    if let Some(decl) = decl {
                        for (i, arg) in args.iter().enumerate() {
                            let ExprKind::Var(var_name) = &arg.value.kind else { continue };
                            if !anonymous_vars.contains(var_name.as_str()) { continue; }
                            let Some(param_ty) = decl.params.get(i).and_then(|p| p.ty.as_ref()) else { continue };
                            let Some(demanded @ (OwnerQual::Actor | OwnerQual::Guard)) = qual_of_type(param_ty.without_mut()) else { continue };
                            constrain_candidates(candidates, var_name, &[demanded], alias_of);
                            has_qualifier_constraint.insert(var_name.clone());
                        }
                    }
                }
                // def (mutating) method call: variable must support direct mutation.
                // Eliminates Shared from the candidate set.
                // For auto-ref params declared without `mut`: this is a compile error.
                if let ExprKind::Var(var_name) = &obj.kind {
                    if anonymous_vars.contains(var_name.as_str()) {
                        let is_req = if let Some(struct_name) = var_struct_types.get(var_name.as_str()) {
                            // `method_is_req_or_task` also consults `trait_default_mutating`
                            // (via `struct_protocols`) on top of `struct_req_methods` — needed
                            // for a header-only-declared trait's methods (a user `trait ... :
                            // req/def`, or the built-in `Introspect`, see its doc comment in
                            // `mod.rs`), which never populate `struct_req_methods` themselves.
                            // Using the narrower `struct_req_methods`-only check here (as this
                            // used to) reported a false "not declared mut" diagnostic for such
                            // methods even though `emit_top.rs`'s own req/def gate — the one
                            // that actually decides whether transpilation fails — already knew
                            // better; this call keeps both checks in sync.
                            self.method_is_req_or_task(struct_name, method)
                                // `.clone()` is a built-in, read-only pass-through, not a user
                                // `def` (unless the struct declares its own `clone`): it neither
                                // needs `mut` nor pins the param to an owned qualifier.
                                || (method == "clone"
                                    && args.is_empty()
                                    && !self
                                        .struct_method_names
                                        .get(struct_name.as_str())
                                        .is_some_and(|ms| ms.contains("clone")))
                        } else {
                            // Not a user struct — check whether it's a bare array/dict/set
                            // param. Built-in collection methods are read-only unless listed
                            // in MUTATING_COLLECTION_METHODS (mirrors the ACTOR_FIELD_MUTATING
                            // check in emit_methods.rs), so e.g. `.len()`/`.contains()` on an
                            // unqualified `[T]`/`{K=V}`/`{T}` param no longer blocks auto-ref.
                            matches!(
                                self.fn_current_params.get(var_name.as_str()),
                                Some(Type::Array(_) | Type::Dict(_, _) | Type::Set(_))
                            ) && !super::helpers::MUTATING_COLLECTION_METHODS.contains(&method.as_str())
                        };
                        if !is_req {
                            let is_auto_ref_param = auto_ref_param_vars.contains(var_name.as_str());
                            let is_mut_param = self.fn_current_params_mut.contains(var_name.as_str());
                            // Error: def call on immutable auto-ref parameter.
                            if is_auto_ref_param && !is_mut_param {
                                let line = self.fn_current_param_lines.get(var_name.as_str()).copied().unwrap_or(0);
                                self.push_error(line, 0, format!(
                                    "parameter `{}` is immutable but `{}` is a `def` method \
                                     — declare `mut {} n`",
                                    var_name, method, var_name
                                ));
                            }
                            constrain_candidates(
                                candidates, var_name,
                                &[OwnerQual::Inline, OwnerQual::Owned, OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask],
                                alias_of,
                            );
                            // A def call on a non-mut auto-ref param is a constraint signal
                            // (prevents auto-ref, since &Counter can't support def calls).
                            // For mut params, def calls are expected — auto-ref still applies.
                            if is_auto_ref_param && !is_mut_param {
                                has_qualifier_constraint.insert(var_name.clone());
                            }
                        }
                    }
                }
            }
            ExprKind::BinOp(_, l, r) => {
                self.walk_expr_for_qualifiers(l, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                self.walk_expr_for_qualifiers(r, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            ExprKind::UnaryOp(_, e) => {
                self.walk_expr_for_qualifiers(e, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            ExprKind::If(if_stmt) => {
                for (cond, body) in &if_stmt.branches {
                    self.walk_expr_for_qualifiers(cond, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    for st in body {
                        self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, None, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                }
                if let Some(else_body) = &if_stmt.else_body {
                    for st in else_body {
                        self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, None, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                }
            }
            // Task capture: variables captured in task bodies need Arc-based qualifiers.
            // Receiver of method call → needs mutation → {Actor, Guard}.
            // Non-receiver → read-only → {Shared, Actor, Guard}.
            ExprKind::Task(inner) => {
                self.constrain_task_captures(inner, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                self.walk_expr_for_qualifiers(inner, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            ExprKind::TaskWithTimeout(dur, inner) => {
                self.walk_expr_for_qualifiers(dur, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                self.constrain_task_captures(inner, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                self.walk_expr_for_qualifiers(inner, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            // Assignment is a mutation signal: eliminates Shared — but only for mutation
            // *through* the value (`x.field = val`, `x[i] = val`, `x.a.b.c = val`), which
            // requires the pointee to support interior mutability. A plain whole-value
            // rebind (`x = val`) just replaces the local binding itself and is legal for
            // `'shared` (Rc/Arc) too, so it must not eliminate it.
            ExprKind::Assign(target, val) => {
                if !matches!(target.kind, ExprKind::Var(_)) {
                    if let Some(var_name) = mutation_root(target) {
                        if anonymous_vars.contains(var_name) {
                            constrain_candidates(
                                candidates, var_name,
                                &[OwnerQual::Inline, OwnerQual::Owned, OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask],
                                alias_of,
                            );
                            // Writing through a `mut` param is exactly what its universal
                            // `&mut T` borrow is for (same as a `def` call on it, above):
                            // only a write through a *non*-`mut` param is a signal that
                            // blocks the borrow (and is then rejected as immutable).
                            if auto_ref_param_vars.contains(var_name)
                                && !self.fn_current_params_mut.contains(var_name)
                            {
                                has_qualifier_constraint.insert(var_name.to_string());
                            }
                        }
                    }
                }
                // Field assignment with 'actor RHS: `param.field = actor_val`
                // → tighten the owning param's candidates to {Actor, Guard}.
                if let ExprKind::Field(obj, _) = &target.kind {
                    if let ExprKind::Var(v) = &obj.kind {
                        if anonymous_vars.contains(v.as_str()) && self.expr_returns_actor_qual(val) {
                            constrain_candidates(
                                candidates, v.as_str(),
                                &[OwnerQual::Actor, OwnerQual::Guard],
                                alias_of,
                            );
                            has_qualifier_constraint.insert(v.to_string());
                        }
                    }
                }
                self.walk_expr_for_qualifiers(target, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                self.walk_expr_for_qualifiers(val, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            // Closure captures: same logic as task captures.
            // A closure that captures x as a method receiver needs mutation → {Actor, Guard}.
            // A closure that only reads x → {Shared, Actor, Guard}.
            ExprKind::Closure(_, _, body, _, _) => {
                use crate::ast::ClosureBody;
                match body {
                    ClosureBody::Expr(e) => {
                        self.constrain_task_captures(e, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                        self.walk_expr_for_qualifiers(e, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                    ClosureBody::Block(stmts) => {
                        let block_expr = Expr {
                            kind: ExprKind::Block(stmts.clone()),
                            line: 0, col: 0, len: 0,
                        };
                        self.constrain_task_captures(&block_expr, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                        for st in stmts {
                            self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, None, candidates, auto_ref_param_vars, has_qualifier_constraint);
                        }
                    }
                }
            }
            // Match expression: a param used as match subject must be taken by value.
            ExprKind::Match(s) => {
                if let ExprKind::Var(vname) = &s.subject.kind {
                    if auto_ref_param_vars.contains(vname.as_str()) {
                        has_qualifier_constraint.insert(vname.clone());
                    }
                }
                self.walk_expr_for_qualifiers(&s.subject, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                for arm in &s.arms {
                    if let Some(guard) = &arm.guard {
                        self.walk_expr_for_qualifiers(guard, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                    match &arm.body {
                        crate::ast::MatchBody::Expr(e) => {
                            self.walk_expr_for_qualifiers(e, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                        }
                        crate::ast::MatchBody::Block(stmts) => {
                            for st in stmts {
                                self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, None, candidates, auto_ref_param_vars, has_qualifier_constraint);
                            }
                        }
                    }
                }
            }
            ExprKind::Array(elems) | ExprKind::Tuple(elems) | ExprKind::Set(elems) => {
                for elem in elems {
                    if let ExprKind::Var(v) = &elem.kind {
                        self.mark_param_escapes(v, alias_of, auto_ref_param_vars, has_qualifier_constraint);
                    }
                    self.walk_expr_for_qualifiers(elem, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            ExprKind::ArrayFill { value, count } => {
                if let ExprKind::Var(v) = &value.kind {
                    self.mark_param_escapes(v, alias_of, auto_ref_param_vars, has_qualifier_constraint);
                }
                self.walk_expr_for_qualifiers(value, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                self.walk_expr_for_qualifiers(count, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            ExprKind::Dict(pairs) => {
                for (k, v) in pairs {
                    if let ExprKind::Var(vn) = &k.kind {
                        self.mark_param_escapes(vn, alias_of, auto_ref_param_vars, has_qualifier_constraint);
                    }
                    if let ExprKind::Var(vn) = &v.kind {
                        self.mark_param_escapes(vn, alias_of, auto_ref_param_vars, has_qualifier_constraint);
                    }
                    self.walk_expr_for_qualifiers(k, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    self.walk_expr_for_qualifiers(v, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            ExprKind::Field(obj, _) | ExprKind::OptionalField(obj, _) | ExprKind::Cast(obj, _) | ExprKind::RelabelCast(obj, _) => {
                self.walk_expr_for_qualifiers(obj, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            ExprKind::Index(obj, idx) | ExprKind::TryElse(obj, idx) | ExprKind::Else(obj, idx) => {
                self.walk_expr_for_qualifiers(obj, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                self.walk_expr_for_qualifiers(idx, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            ExprKind::LabeledIndex(obj, args) | ExprKind::OptionalMethodCall(obj, _, args) => {
                self.walk_expr_for_qualifiers(obj, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                for arg in args {
                    self.walk_expr_for_qualifiers(&arg.value, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            ExprKind::Pipe(lhs, _, args) => {
                self.walk_expr_for_qualifiers(lhs, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                for arg in args {
                    self.walk_expr_for_qualifiers(&arg.value, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            ExprKind::GenericCall(callee, _, args) => {
                self.walk_expr_for_qualifiers(callee, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                for arg in args {
                    self.walk_expr_for_qualifiers(&arg.value, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            ExprKind::Block(stmts) | ExprKind::Do(stmts) => {
                for st in stmts {
                    self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, None, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            ExprKind::TryElseBlock(b1, b2) => {
                for st in b1 {
                    self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, None, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
                for st in b2 {
                    self.walk_stmt_for_qualifiers(st, anonymous_vars, var_struct_types, alias_of, None, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            ExprKind::Range { start, end, .. } => {
                self.walk_expr_for_qualifiers(start, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                self.walk_expr_for_qualifiers(end, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            ExprKind::SliceRange { start, end, .. } => {
                if let Some(s) = start {
                    self.walk_expr_for_qualifiers(s, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
                if let Some(e) = end {
                    self.walk_expr_for_qualifiers(e, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            ExprKind::ArrayComp { expr, count, .. } => {
                self.walk_expr_for_qualifiers(expr, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                self.walk_expr_for_qualifiers(count, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            ExprKind::ArrayCompIter { expr, iter, .. } => {
                self.walk_expr_for_qualifiers(expr, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                self.walk_expr_for_qualifiers(iter, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
            }
            ExprKind::LabeledArrayComp { expr, clauses } => {
                self.walk_expr_for_qualifiers(expr, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                for (_, c) in clauses {
                    self.walk_expr_for_qualifiers(c, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                }
            }
            ExprKind::StringInterp(segs) => {
                for seg in segs {
                    if let crate::ast::StringSegment::Expr(e) = seg {
                        self.walk_expr_for_qualifiers(e, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                    }
                }
            }
            _ => {}
        }
    }

    /// Walk a CondClause for qualifier constraints.
    /// Moving-out patterns (`let Some(x) = param.field`) suppress auto-ref on the root param.
    #[allow(clippy::too_many_arguments)]
    fn walk_cond_clause_for_qualifiers(
        &mut self,
        clause: &crate::ast::CondClause,
        anonymous_vars: &std::collections::HashSet<String>,
        var_struct_types: &std::collections::HashMap<String, String>,
        alias_of: &std::collections::HashMap<String, String>,
        candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
        auto_ref_param_vars: &std::collections::HashSet<String>,
        has_qualifier_constraint: &mut std::collections::HashSet<String>,
    ) {
        let expr = match clause {
            crate::ast::CondClause::Let(_, e) | crate::ast::CondClause::LetPat(_, e) => e,
            crate::ast::CondClause::Expr(e) => {
                self.walk_expr_for_qualifiers(e, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
                return;
            }
        };
        // Suppress auto-ref if the source is a field of an auto-ref param (moving-out pattern).
        // Never for a `mut` param: turning it into a by-value copy would silently drop the
        // callee's mutations (and a field read is cloned out anyway).
        if let ExprKind::Field(obj, _) = &expr.kind {
            if let ExprKind::Var(vname) = &obj.kind {
                if auto_ref_param_vars.contains(vname.as_str()) && !self.fn_current_params_mut.contains(vname.as_str()) {
                    has_qualifier_constraint.insert(vname.clone());
                }
            }
        }
        self.walk_expr_for_qualifiers(expr, anonymous_vars, var_struct_types, alias_of, candidates, auto_ref_param_vars, has_qualifier_constraint);
    }

    /// Constrain qualifiers for variables captured by a task body.
    /// All captured vars must be Arc-based (crossable across async boundaries).
    /// Receivers of method calls additionally need mutation → {Actor, Guard}.
    /// Both the plain (`Actor`/`Guard`) and `'task` (`ActorTask`/`GuardTask`) variants are
    /// kept as candidates here — the final pick between them happens in `infer_qualifiers`'s
    /// resolution loop via `disambiguate_task_variant`, based on whether a `task`-declared
    /// method was called on the captured variable (recorded here into `task_method_call_vars`).
    #[allow(clippy::too_many_arguments)]
    fn constrain_task_captures(
        &mut self,
        body: &Expr,
        anonymous_vars: &std::collections::HashSet<String>,
        var_struct_types: &std::collections::HashMap<String, String>,
        alias_of: &std::collections::HashMap<String, String>,
        candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
        auto_ref_param_vars: &std::collections::HashSet<String>,
        has_qualifier_constraint: &mut std::collections::HashSet<String>,
    ) {
        let captured: std::collections::HashSet<String> = collect_var_names(body).into_iter().collect();
        let receiver_methods = method_receivers(body);

        for var_name in &captured {
            if !anonymous_vars.contains(var_name.as_str()) { continue; }
            // Task capture is a storage signal: marks the param as non-auto-ref.
            if auto_ref_param_vars.contains(var_name.as_str()) {
                has_qualifier_constraint.insert(var_name.clone());
            }
            let called_methods = receiver_methods.get(var_name.as_str());
            promote_task_variants(candidates, var_name, alias_of);
            let compatible: &[OwnerQual] = if let Some(methods) = called_methods {
                if let Some(struct_name) = var_struct_types.get(var_name.as_str()) {
                    let is_task_call = methods.iter().any(|m| {
                        self.struct_task_methods.contains(&format!("{}::{}", struct_name, m))
                    });
                    if is_task_call {
                        self.task_method_call_vars.insert(var_name.clone());
                    }
                }
                &[OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask]
            } else {
                &[OwnerQual::Shared, OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask]
            };
            constrain_candidates(candidates, var_name, compatible, alias_of);
        }
    }

    /// Local live-range analysis for the `'actor'task`/`'guard'task` inference (see
    /// `docs/qualifiers.md`'s "Inferring `'actor'task`/`'guard'task` from task-method calls").
    ///
    /// A `with name[, name...]:` block conceptually holds each named value's lock for its
    /// entire span (see `docs/scoped-access-blocks.md`) — so a genuine await *anywhere* in
    /// that span, not just a call to a `task`-declared method on the guarded value itself, is
    /// proof the async lock variant is required. This scans `stmts` for every `with` block
    /// (recursing into `if`/`while`/`for`/`match`/`try`/`guard`/nested `with`/loop bodies —
    /// the same boundary `ast::with_block_mutates` already uses for its own read/write scan —
    /// and also into task/closure literal bodies, since that's exactly where a captured
    /// actor/guard value is normally used) and, for each one found, checks whether its own
    /// body (bounded the same way, but *not* crossing into a further-nested task/closure
    /// literal — that spawns its own, separately scheduled async context and does not block
    /// the current span) contains an unambiguous await point via `stmts_have_await`.
    ///
    /// Deliberately narrow, matching this module's "conservative toward sync" design: only
    /// three syntactic forms count as an await point — an explicit `wait(...)`, a `join […]`,
    /// or a direct call into an already-known `task`-declared function/method (`task_fns` /
    /// `struct_task_methods`, both populated by pre-scan before any body is walked). A
    /// blocking `.value`/`.wait` on a spawned task handle is a real await too, but recognizing
    /// it needs type information (`task_vars` and friends) this early pre-pass doesn't have —
    /// missing it just means staying on the plain sync variant, the safe direction, not a
    /// silent wrong answer; see docs/qualifiers.md's residual-gap paragraph.
    ///
    /// Before/after:
    /// ```boring
    /// struct Counter:
    ///     var int value = 0
    ///     def inc():             # plain `def`, not `task` — today's own heuristic alone
    ///         value += 1          # would leave `c` on the plain sync variant here
    ///
    /// task def void worker(Counter c):
    ///     with c:
    ///         c.inc()             # not a `task` method call — the OLD heuristic sees nothing
    ///         wait(Duration.fromMillis(100))   # …but this NEW scan finds the await in the
    ///                                          # same held span, so `c` still infers
    ///                                          # 'actor'task, matching `docs/qualifiers.md`'s
    ///                                          # example that used to need an explicit annotation.
    /// ```
    fn collect_with_await_signals(
        &self,
        stmts: &[Stmt],
        anonymous_vars: &std::collections::HashSet<String>,
        var_struct_types: &std::collections::HashMap<String, String>,
        out: &mut WithSignals,
    ) {
        for stmt in stmts {
            if let Stmt::With(w) = stmt {
                let has_await = self.stmts_have_await(&w.body, var_struct_types);
                let has_unresolved_call = self.stmts_have_unresolved_call(&w.body);
                for name in &w.names {
                    if !anonymous_vars.contains(name.as_str()) { continue; }
                    // Any `with`-block usage at all requires lock/interior-mutability
                    // semantics — incompatible with a plain auto-ref borrow — regardless
                    // of whether this particular block also proves an await.
                    out.referenced.insert(name.clone());
                    if has_await {
                        out.awaited.insert(name.clone());
                    }
                    if has_unresolved_call {
                        out.unresolved_call.insert(name.clone());
                    }
                }
            }
            self.collect_with_await_signals_stmt(stmt, anonymous_vars, var_struct_types, out);
        }
    }

    fn collect_with_await_signals_stmt(
        &self,
        stmt: &Stmt,
        anonymous_vars: &std::collections::HashSet<String>,
        var_struct_types: &std::collections::HashMap<String, String>,
        out: &mut WithSignals,
    ) {
        let b = |body: &[Stmt], out: &mut WithSignals| {
            self.collect_with_await_signals(body, anonymous_vars, var_struct_types, out)
        };
        match stmt {
            Stmt::With(w) => b(&w.body, out),
            Stmt::If(s) => {
                for (_, body) in &s.branches { b(body, out); }
                if let Some(eb) = &s.else_body { b(eb, out); }
            }
            Stmt::IfLet(s) => {
                b(&s.then_body, out);
                for br in &s.elif_branches { b(&br.body, out); }
                if let Some(eb) = &s.else_body { b(eb, out); }
            }
            Stmt::While(s) => b(&s.body, out),
            Stmt::WhileLet(s) => b(&s.body, out),
            Stmt::DoWhile(s) => b(&s.body, out),
            Stmt::Loop(s) => b(&s.body, out),
            Stmt::For(s) => b(&s.body, out),
            Stmt::Match(s) => {
                for arm in &s.arms {
                    if let MatchBody::Block(body) = &arm.body { b(body, out); }
                }
            }
            Stmt::Try(s) => {
                b(&s.body, out);
                for c in &s.catch_clauses { b(&c.body, out); }
            }
            Stmt::Guard(s) => b(&s.else_body, out),
            Stmt::Defer(body) => b(body, out),
            Stmt::KernelBlock(s) => b(&s.body, out),
            // `let`/`return`/expr statements: a `with` block can't appear inline in an
            // expression position (it's parsed only as a statement), but it CAN be nested
            // inside a task/closure literal or an if/match *expression* carried by one of
            // these — recurse into the expression to find those.
            Stmt::Let(s) => { if let Some(v) = &s.value { self.collect_with_await_signals_expr(v, anonymous_vars, var_struct_types, out); } }
            Stmt::Expr(e) => self.collect_with_await_signals_expr(e, anonymous_vars, var_struct_types, out),
            Stmt::Return(r) => { if let Some(v) = &r.value { self.collect_with_await_signals_expr(v, anonymous_vars, var_struct_types, out); } }
            _ => {}
        }
    }

    fn collect_with_await_signals_expr(
        &self,
        expr: &Expr,
        anonymous_vars: &std::collections::HashSet<String>,
        var_struct_types: &std::collections::HashMap<String, String>,
        out: &mut WithSignals,
    ) {
        let b = |body: &[Stmt], out: &mut WithSignals| {
            self.collect_with_await_signals(body, anonymous_vars, var_struct_types, out)
        };
        let e = |ex: &Expr, out: &mut WithSignals| {
            self.collect_with_await_signals_expr(ex, anonymous_vars, var_struct_types, out)
        };
        match &expr.kind {
            ExprKind::Task(inner) => e(inner, out),
            ExprKind::TaskWithTimeout(dur, inner) => { e(dur, out); e(inner, out); }
            ExprKind::Closure(_, _, body, _, _) => match body {
                crate::ast::ClosureBody::Expr(ex) => e(ex, out),
                crate::ast::ClosureBody::Block(stmts) => b(stmts, out),
            },
            ExprKind::Block(stmts) | ExprKind::Do(stmts) => b(stmts, out),
            ExprKind::If(s) => {
                for (c, body) in &s.branches { e(c, out); b(body, out); }
                if let Some(eb) = &s.else_body { b(eb, out); }
            }
            ExprKind::Match(s) => {
                e(&s.subject, out);
                for arm in &s.arms {
                    match &arm.body {
                        MatchBody::Expr(ex) => e(ex, out),
                        MatchBody::Block(body) => b(body, out),
                    }
                }
            }
            ExprKind::TryElseBlock(body, els) => { b(body, out); b(els, out); }
            ExprKind::Call(callee, args) | ExprKind::MethodCall(callee, _, args)
            | ExprKind::OptionalMethodCall(callee, _, args) | ExprKind::GenericCall(callee, _, args)
            | ExprKind::Pipe(callee, _, args) => {
                e(callee, out);
                for a in args { e(&a.value, out); }
            }
            ExprKind::BinOp(_, l, r) | ExprKind::Assign(l, r) | ExprKind::QuestionAssign(l, r)
            | ExprKind::Else(l, r) | ExprKind::TryElse(l, r) => { e(l, out); e(r, out); }
            ExprKind::UnaryOp(_, inner) | ExprKind::Field(inner, _) | ExprKind::OptionalField(inner, _)
            | ExprKind::Cast(inner, _) => e(inner, out),
            ExprKind::Index(o, i) => { e(o, out); e(i, out); }
            ExprKind::Array(es) | ExprKind::Tuple(es) | ExprKind::Set(es) => {
                for ex in es { e(ex, out); }
            }
            _ => {}
        }
    }

    /// Bounded await-point scan for a `with` block's own body (the "held span"). Same
    /// recursive boundary as `collect_with_await_signals_stmt` — control flow within the
    /// SAME synchronous span — except it must NOT cross into a nested `task`/`TaskWithTimeout`/
    /// `Closure` literal: that spawns a new, separately scheduled async context, so an await
    /// inside it does not block whatever is holding the `with` block's lock.
    fn stmts_have_await(&self, stmts: &[Stmt], var_struct_types: &std::collections::HashMap<String, String>) -> bool {
        stmts.iter().any(|s| self.stmt_has_await(s, var_struct_types))
    }

    fn stmt_has_await(&self, stmt: &Stmt, vst: &std::collections::HashMap<String, String>) -> bool {
        let e = |ex: &Expr| self.expr_has_await(ex, vst);
        let b = |body: &[Stmt]| self.stmts_have_await(body, vst);
        match stmt {
            Stmt::Wait(_, _) => true,
            Stmt::Let(s) => s.value.as_ref().is_some_and(e),
            Stmt::LetDestructure(s) => e(&s.value),
            Stmt::Return(r) => r.value.as_ref().is_some_and(e),
            Stmt::Throw(t) => t.value.as_ref().is_some_and(e),
            Stmt::Expr(ex) => e(ex),
            Stmt::If(s) => s.branches.iter().any(|(c, body)| e(c) || b(body))
                || s.else_body.as_ref().is_some_and(|body| b(body)),
            Stmt::IfLet(s) => {
                s.clauses.iter().any(|c| self.cond_clause_has_await(c, vst))
                    || b(&s.then_body)
                    || s.elif_branches.iter().any(|br| {
                        br.clauses.iter().any(|c| self.cond_clause_has_await(c, vst)) || b(&br.body)
                    })
                    || s.else_body.as_ref().is_some_and(|body| b(body))
            }
            Stmt::Match(s) => e(&s.subject) || s.arms.iter().any(|arm| {
                arm.guard.as_ref().is_some_and(e) || match &arm.body {
                    MatchBody::Expr(ex) => e(ex),
                    MatchBody::Block(body) => b(body),
                }
            }),
            Stmt::While(s) => e(&s.condition) || b(&s.body),
            Stmt::WhileLet(s) => e(&s.value) || b(&s.body),
            Stmt::DoWhile(s) => b(&s.body) || e(&s.condition),
            Stmt::Loop(s) => b(&s.body),
            Stmt::For(s) => e(&s.iterable) || b(&s.body),
            Stmt::Guard(s) => {
                let cond_hit = match &s.cond {
                    crate::ast::GuardCond::Expr(ex) => e(ex),
                    crate::ast::GuardCond::Clauses(cs) => cs.iter().any(|c| self.cond_clause_has_await(c, vst)),
                };
                cond_hit || b(&s.else_body)
            }
            Stmt::Try(s) => b(&s.body) || s.catch_clauses.iter().any(|c| b(&c.body)),
            Stmt::Defer(body) => b(body),
            // Nested `with` — still the same held span (see `ast::with_block_mutates`'s
            // identical treatment for its own read/write scan).
            Stmt::With(s) => b(&s.body),
            Stmt::Yield(ex, _) => e(ex),
            Stmt::Break(_, v) => v.as_ref().is_some_and(e),
            Stmt::KernelBlock(s) => b(&s.body),
            _ => false,
        }
    }

    fn cond_clause_has_await(&self, c: &crate::ast::CondClause, vst: &std::collections::HashMap<String, String>) -> bool {
        match c {
            crate::ast::CondClause::Expr(ex) => self.expr_has_await(ex, vst),
            crate::ast::CondClause::Let(_, v) | crate::ast::CondClause::LetPat(_, v) => self.expr_has_await(v, vst),
        }
    }

    fn expr_has_await(&self, expr: &Expr, vst: &std::collections::HashMap<String, String>) -> bool {
        let e = |ex: &Expr| self.expr_has_await(ex, vst);
        let b = |body: &[Stmt]| self.stmts_have_await(body, vst);
        match &expr.kind {
            // `join […]` always awaits every listed future.
            ExprKind::JoinAll(_) => true,
            // A direct call to an already-known `task`-declared free function, not spawned via
            // the `task` keyword (that's `ExprKind::Task`, handled below), is an implicit await
            // in the emitted Rust — see `emit_expr.rs`'s `is_task`/`self.task_fns` check.
            ExprKind::Call(callee, args) => {
                let direct = matches!(&callee.kind, ExprKind::Var(n) if self.task_fns.contains(n.as_str()));
                direct || e(callee) || args.iter().any(|a| e(&a.value))
            }
            // Same, for a directly-called (not spawned) `task`-declared method — this is the
            // existing "called-method-is-itself-task" signal, just reachable here too so an
            // *unrelated* receiver's task-method call still counts as an await in this span.
            // Only resolved for a bare-variable receiver whose struct type this pre-pass already
            // tracks (`var_struct_types`) — a `self.field` receiver or an explicitly-qualified
            // variable isn't resolvable this early; missing it just stays conservative (no
            // upgrade), never a false positive.
            ExprKind::MethodCall(recv, method, args) | ExprKind::OptionalMethodCall(recv, method, args) => {
                let direct = matches!(&recv.kind, ExprKind::Var(n) if vst.get(n.as_str())
                    .is_some_and(|struct_name| self.struct_task_methods.contains(&format!("{}::{}", struct_name, method))));
                direct || e(recv) || args.iter().any(|a| e(&a.value))
            }
            ExprKind::BinOp(_, l, r) | ExprKind::Assign(l, r) | ExprKind::QuestionAssign(l, r)
            | ExprKind::Else(l, r) | ExprKind::TryElse(l, r) => e(l) || e(r),
            ExprKind::UnaryOp(_, inner) | ExprKind::Field(inner, _) | ExprKind::OptionalField(inner, _)
            | ExprKind::Cast(inner, _) => e(inner),
            ExprKind::Index(o, i) => e(o) || e(i),
            ExprKind::Array(es) | ExprKind::Tuple(es) | ExprKind::Set(es) => es.iter().any(e),
            ExprKind::If(s) => s.branches.iter().any(|(c, body)| e(c) || b(body))
                || s.else_body.as_ref().is_some_and(|body| b(body)),
            ExprKind::Match(s) => e(&s.subject) || s.arms.iter().any(|arm| match &arm.body {
                MatchBody::Expr(ex) => e(ex),
                MatchBody::Block(body) => b(body),
            }),
            ExprKind::Block(stmts) | ExprKind::Do(stmts) => b(stmts),
            ExprKind::Loop(s) => b(&s.body),
            ExprKind::GenericCall(callee, _, args) | ExprKind::Pipe(callee, _, args) => {
                e(callee) || args.iter().any(|a| e(&a.value))
            }
            // New async contexts — spawned separately, do not block the current span.
            ExprKind::Task(_) | ExprKind::TaskWithTimeout(_, _) | ExprKind::Closure(_, _, _, _, _) => false,
            _ => false,
        }
    }

    /// Sibling scan to `stmts_have_await`/`expr_has_await`, same recursive boundary (does not
    /// cross into a nested `task`/`TaskWithTimeout`/`Closure` literal), but looking for a
    /// different thing: a call to a free function whose signature this pre-pass has never seen
    /// (declared later, in another file, or genuinely external — the same notion of "unresolved"
    /// `unresolved_call_args` already uses for the `--show-qualifiers` note, including its same
    /// approximation for a call this pass can't otherwise classify, e.g. an enum-variant
    /// constructor). Such a call is never itself proof of an await — unlike `task_fns`/
    /// `struct_task_methods` members, the pass has no body to look into — but it is exactly the
    /// blind spot the residual gap describes, so a `with`-held value whose span contains one
    /// gets flagged by `infer_fn_body_qualifiers` for a default warning when it resolves to the
    /// plain variant. Deliberately scoped to free-function calls only (`ExprKind::Call` with a
    /// bare-variable callee) — an external *method* call is a real gap too but is left for a
    /// future extension rather than guessed at here.
    fn stmts_have_unresolved_call(&self, stmts: &[Stmt]) -> bool {
        stmts.iter().any(|s| self.stmt_has_unresolved_call(s))
    }

    fn stmt_has_unresolved_call(&self, stmt: &Stmt) -> bool {
        let e = |ex: &Expr| self.expr_has_unresolved_call(ex);
        let b = |body: &[Stmt]| self.stmts_have_unresolved_call(body);
        match stmt {
            Stmt::Let(s) => s.value.as_ref().is_some_and(e),
            Stmt::LetDestructure(s) => e(&s.value),
            Stmt::Return(r) => r.value.as_ref().is_some_and(e),
            Stmt::Throw(t) => t.value.as_ref().is_some_and(e),
            Stmt::Expr(ex) => e(ex),
            Stmt::If(s) => s.branches.iter().any(|(c, body)| e(c) || b(body))
                || s.else_body.as_ref().is_some_and(|body| b(body)),
            Stmt::IfLet(s) => {
                s.clauses.iter().any(|c| self.cond_clause_has_unresolved_call(c))
                    || b(&s.then_body)
                    || s.elif_branches.iter().any(|br| {
                        br.clauses.iter().any(|c| self.cond_clause_has_unresolved_call(c)) || b(&br.body)
                    })
                    || s.else_body.as_ref().is_some_and(|body| b(body))
            }
            Stmt::Match(s) => e(&s.subject) || s.arms.iter().any(|arm| {
                arm.guard.as_ref().is_some_and(e) || match &arm.body {
                    MatchBody::Expr(ex) => e(ex),
                    MatchBody::Block(body) => b(body),
                }
            }),
            Stmt::While(s) => e(&s.condition) || b(&s.body),
            Stmt::WhileLet(s) => e(&s.value) || b(&s.body),
            Stmt::DoWhile(s) => b(&s.body) || e(&s.condition),
            Stmt::Loop(s) => b(&s.body),
            Stmt::For(s) => e(&s.iterable) || b(&s.body),
            Stmt::Guard(s) => {
                let cond_hit = match &s.cond {
                    crate::ast::GuardCond::Expr(ex) => e(ex),
                    crate::ast::GuardCond::Clauses(cs) => cs.iter().any(|c| self.cond_clause_has_unresolved_call(c)),
                };
                cond_hit || b(&s.else_body)
            }
            Stmt::Try(s) => b(&s.body) || s.catch_clauses.iter().any(|c| b(&c.body)),
            Stmt::Defer(body) => b(body),
            Stmt::With(s) => b(&s.body),
            Stmt::Yield(ex, _) => e(ex),
            Stmt::Break(_, v) => v.as_ref().is_some_and(e),
            Stmt::KernelBlock(s) => b(&s.body),
            _ => false,
        }
    }

    fn cond_clause_has_unresolved_call(&self, c: &crate::ast::CondClause) -> bool {
        match c {
            crate::ast::CondClause::Expr(ex) => self.expr_has_unresolved_call(ex),
            crate::ast::CondClause::Let(_, v) | crate::ast::CondClause::LetPat(_, v) => self.expr_has_unresolved_call(v),
        }
    }

    fn expr_has_unresolved_call(&self, expr: &Expr) -> bool {
        let e = |ex: &Expr| self.expr_has_unresolved_call(ex);
        let b = |body: &[Stmt]| self.stmts_have_unresolved_call(body);
        match &expr.kind {
            ExprKind::Call(callee, args) => {
                let is_unresolved = if let ExprKind::Var(fn_name) = &callee.kind {
                    let is_struct_ctor = fn_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                        && self.struct_fields.contains_key(fn_name.as_str());
                    !is_struct_ctor && !self.fn_sigs.contains_key(fn_name.as_str())
                } else { false };
                is_unresolved || e(callee) || args.iter().any(|a| e(&a.value))
            }
            ExprKind::MethodCall(recv, _, args) | ExprKind::OptionalMethodCall(recv, _, args) => {
                e(recv) || args.iter().any(|a| e(&a.value))
            }
            ExprKind::BinOp(_, l, r) | ExprKind::Assign(l, r) | ExprKind::QuestionAssign(l, r)
            | ExprKind::Else(l, r) | ExprKind::TryElse(l, r) => e(l) || e(r),
            ExprKind::UnaryOp(_, inner) | ExprKind::Field(inner, _) | ExprKind::OptionalField(inner, _)
            | ExprKind::Cast(inner, _) => e(inner),
            ExprKind::Index(o, i) => e(o) || e(i),
            ExprKind::Array(es) | ExprKind::Tuple(es) | ExprKind::Set(es) => es.iter().any(e),
            ExprKind::If(s) => s.branches.iter().any(|(c, body)| e(c) || b(body))
                || s.else_body.as_ref().is_some_and(|body| b(body)),
            ExprKind::Match(s) => e(&s.subject) || s.arms.iter().any(|arm| match &arm.body {
                MatchBody::Expr(ex) => e(ex),
                MatchBody::Block(body) => b(body),
            }),
            ExprKind::Block(stmts) | ExprKind::Do(stmts) => b(stmts),
            ExprKind::Loop(s) => b(&s.body),
            ExprKind::GenericCall(callee, _, args) | ExprKind::Pipe(callee, _, args) => {
                e(callee) || args.iter().any(|a| e(&a.value))
            }
            // New async contexts — spawned separately; an unresolved call in there is that
            // context's own problem, not this span's.
            ExprKind::Task(_) | ExprKind::TaskWithTimeout(_, _) | ExprKind::Closure(_, _, _, _, _) => false,
            _ => false,
        }
    }

    /// Infer qualifiers for private, unqualified struct fields by scanning all method bodies
    /// in the same struct, plus any `ext` block methods/setters for the same type declared in
    /// the same file. The same constraint-elimination algorithm used for local variables is
    /// applied to `self.field` accesses across all of them.
    ///
    /// Results are written directly into `struct_mutex_fields` and `struct_rwlock_fields` so
    /// the existing field-access emission infrastructure handles wrapping/unwrapping automatically.
    /// Only private fields (`is_pub == false`) with no explicit qualifier are considered.
    ///
    /// `ext` blocks in *other* files are not visible here — cross-file inference is out of scope
    /// (see docs/qualifiers.md).
    pub(crate) fn infer_struct_field_qualifiers(
        &mut self,
        s: &crate::ast::StructDecl,
        ext_methods: &[&crate::ast::FnDecl],
        ext_setters: &[&crate::ast::SetDecl],
    ) {

        let target_fields = Self::field_inference_targets(s);

        if target_fields.is_empty() { return; }

        self.task_method_call_fields.clear();

        let mut candidates: std::collections::HashMap<String, Vec<OwnerQual>> = target_fields
            .keys()
            .map(|name| (name.clone(), all_qualifiers()))
            .collect();

        let empty_alias: std::collections::HashMap<String, String> = std::collections::HashMap::new();

        // Walk every method body looking for self.field access patterns.
        let fn_params = |f: &crate::ast::FnDecl| -> Vec<(String, Type)> {
            f.params.iter().filter_map(|p| p.ty.clone().map(|t| (p.name.clone(), t))).collect()
        };
        let set_params = |st: &crate::ast::SetDecl| vec![(st.param_name.clone(), st.param_ty.clone())];
        for method in s.methods.iter().chain(ext_methods.iter().copied()) {
            self.walk_own_body_for_field_qualifiers(
                &fn_params(method), &method.body, &s.name, &target_fields, &empty_alias, &mut candidates,
            );
        }
        for setter in s.setters.iter().chain(ext_setters.iter().copied()) {
            self.walk_own_body_for_field_qualifiers(
                &set_params(setter), &setter.body, &s.name, &target_fields, &empty_alias, &mut candidates,
            );
        }

        for (field_name, q) in self.resolve_field_candidates(&target_fields, &candidates) {
            self.register_field_qualifier(format!("{}::{}", s.name, field_name), &q);
        }
    }

    /// Fields of `s` that qualifier inference considers: struct-typed, no written qualifier.
    pub(super) fn field_inference_targets(s: &crate::ast::StructDecl) -> std::collections::HashMap<String, String> {
        if s.is_data {
            return std::collections::HashMap::new();
        }
        s.fields.iter()
            .filter(|f| !matches!(f.ty.without_mut(), Type::Qualified(..)))
            .filter_map(|f| match f.ty.without_mut() {
                Type::Named(type_name) => Some((f.name.clone(), type_name.clone())),
                _ => None,
            })
            .collect()
    }

    /// Turn the surviving candidate sets of `struct_name`'s fields into one qualifier each
    /// (fields whose set is empty, or that no fallback can decide, are left out).
    pub(super) fn resolve_field_candidates(
        &self,
        target_fields: &std::collections::HashMap<String, String>,
        candidates: &std::collections::HashMap<String, Vec<OwnerQual>>,
    ) -> Vec<(String, OwnerQual)> {
        let mut out = Vec::new();
        for (field_name, remaining) in candidates {
            // If both a plain qualifier and its 'task variant survived elimination, pick
            // one based on whether a task-declared method was called on this field.
            let mut remaining: Vec<OwnerQual> = remaining.clone();
            disambiguate_task_variant(&mut remaining, self.task_method_call_fields.contains(field_name.as_str()));
            let resolved = match remaining.len() {
                0 => continue,
                1 => remaining[0].clone(),
                _ => {
                    // Multi-candidate fallback for struct fields.
                    // Struct fields are always laid out inline in the parent allocation,
                    // so 'inline is always preferred when available.
                    let type_size = target_fields.get(field_name.as_str())
                        .and_then(|tn| self.type_sizes.get(tn.as_str()))
                        .copied();
                    match resolve_fallback(
                        &remaining, true, type_size, self.config.inline_auto_bytes,
                        self.config.mode == crate::transpiler::TranspileMode::Strict,
                    ) {
                        Some(q) => q,
                        None => continue,
                    }
                }
            };
            out.push((field_name.clone(), resolved));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Record an inferred field qualifier in the registries emission reads.
    pub(super) fn register_field_qualifier(&mut self, key: String, q: &OwnerQual) {
        match q {
            OwnerQual::Actor     => { self.struct_mutex_fields.insert(key); }
            OwnerQual::ActorTask => { self.struct_mutex_task_fields.insert(key); }
            OwnerQual::Guard     => { self.struct_rwlock_fields.insert(key); }
            OwnerQual::GuardTask => { self.struct_rwlock_task_fields.insert(key); }
            // Stack / Owned / Shared: no registry needed — plain T or Box<T>.
            _ => {}
        }
    }

    /// The registry state of a field, to detect that a re-inference changed it.
    pub(super) fn field_registry_state(&self, key: &str) -> [bool; 4] {
        [
            self.struct_mutex_fields.contains(key),
            self.struct_mutex_task_fields.contains(key),
            self.struct_rwlock_fields.contains(key),
            self.struct_rwlock_task_fields.contains(key),
        ]
    }

    /// Constrain the candidate qualifiers of `struct_name`'s fields from every use of
    /// `self.field` in `stmts` (bare fields were normalized to `self.field` by the caller).
    /// The walk is the generic `ast_walk` one, so every statement and expression kind is
    /// reached: blocks, closures, task bodies, index/assignment targets, loops...
    /// `locals` maps the body's locals to their struct type, to resolve method receivers.
    pub(super) fn walk_stmts_for_field_qualifiers(
        &mut self,
        stmts: &[Stmt],
        struct_name: &str,
        target_fields: &std::collections::HashMap<String, String>,
        locals: &std::collections::HashMap<String, String>,
        alias_of: &std::collections::HashMap<String, String>,
        candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
    ) {
        let mut stmts = stmts.to_vec();
        let cell = std::cell::RefCell::new((self, candidates));
        let mut on_stmt = |st: &mut Stmt| {
            // `let [Counter'actor] arr = [svc.stats, ..]` / `{K = Counter'actor}`: a field placed in a
            // slot declared with a lock qualifier is a demand for it, like an argument.
            let Stmt::Let(l) = st else { return };
            let (Some(ty), Some(val)) = (&l.ty, &l.value) else { return };
            let mut g = cell.borrow_mut();
            let (_, cands) = &mut *g;
            match (ty.without_mut(), &val.kind) {
                (Type::Array(elem), ExprKind::Array(items)) =>
                    for it in items { Self::constrain_field_arg(it, elem, target_fields, alias_of, cands); },
                (Type::Dict(_, v), ExprKind::Dict(pairs)) =>
                    for (_, it) in pairs { Self::constrain_field_arg(it, v, target_fields, alias_of, cands); },
                _ => {}
            }
        };
        let mut on_expr = |e: &mut Expr| {
            let mut g = cell.borrow_mut();
            let (this, cands) = &mut *g;
            this.field_constraints_at(e, struct_name, target_fields, locals, alias_of, cands);
        };
        crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt }.stmts(&mut stmts);
    }

    /// `self.field` handed to a parameter that demands a concrete qualifier.
    pub(super) fn constrain_field_arg(
        arg: &Expr,
        param_ty: &Type,
        target_fields: &std::collections::HashMap<String, String>,
        alias_of: &std::collections::HashMap<String, String>,
        candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
    ) {
        let Some(demanded) = qual_of_type(param_ty) else { return };
        let Some(field_name) = self_field_name(arg) else { return };
        if !target_fields.contains_key(field_name) { return; }
        // Same cross-function widening as the local-variable Call case in
        // `walk_expr_for_qualifiers` — see its comment for why this is needed before
        // intersecting, not just for symmetry.
        if matches!(demanded, OwnerQual::ActorTask | OwnerQual::GuardTask) {
            promote_task_variants(candidates, field_name, alias_of);
        }
        // Same rule as for a local variable: an `'actor`/`'guard` demand (or an optional parameter)
        // needs the exact qualifier. A plain `'inline`/`'owned` field would be wrapped into a
        // fresh lock at the call site (`f(&Arc::new(Mutex::new(self.stats)))`), which moves the
        // field and hides the callee's mutations from every later read.
        let compatible = if matches!(param_ty, Type::Optional(_))
            || matches!(demanded, OwnerQual::Actor | OwnerQual::Guard)
        {
            vec![demanded]
        } else {
            coercible_from(demanded)
        };
        constrain_candidates(candidates, field_name, &compatible, alias_of);
    }

    /// The constraints one expression node contributes (its children are visited by the caller).
    fn field_constraints_at(
        &mut self,
        expr: &Expr,
        struct_name: &str,
        target_fields: &std::collections::HashMap<String, String>,
        locals: &std::collections::HashMap<String, String>,
        alias_of: &std::collections::HashMap<String, String>,
        candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
    ) {
        match &expr.kind {
            ExprKind::Call(callee, args) => {
                // self.field passed to a function demanding a concrete qualifier.
                if let ExprKind::Var(fn_name) = &callee.kind {
                    if let Some(param_types) = self.fn_sigs.get(fn_name.as_str()).cloned() {
                        for (i, arg) in args.iter().enumerate() {
                            if let Some(pt) = param_types.get(i) {
                                Self::constrain_field_arg(&arg.value, pt, target_fields, alias_of, candidates);
                            }
                        }
                    }
                }
            }
            ExprKind::MethodCall(obj, method, args) => {
                // self.field.method() — check if it's a def (mutating) call.
                if let Some(field_name) = self_field_name(obj) {
                    if let Some(field_struct_type) = target_fields.get(field_name) {
                        let is_req = self.struct_req_methods
                            .contains(&format!("{}::{}", field_struct_type, method));
                        if !is_req {
                            constrain_candidates(
                                candidates, field_name,
                                &[OwnerQual::Inline, OwnerQual::Owned, OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask],
                                alias_of,
                            );
                        }
                    }
                }
                // self.field passed to a *method* parameter demanding a concrete qualifier.
                let mut locals = locals.clone();
                locals.insert("self".into(), struct_name.to_string());
                if let Some(recv_ty) = self.method_receiver_type(obj, &locals, alias_of) {
                    let decl = self.struct_method_overload_decls
                        .get(&format!("{}::{}", recv_ty, method))
                        .filter(|ds| ds.len() == 1)
                        .map(|ds| ds[0].clone());
                    if let Some(decl) = decl {
                        for (i, arg) in args.iter().enumerate() {
                            if let Some(pt) = decl.params.get(i).and_then(|p| p.ty.as_ref()) {
                                Self::constrain_field_arg(&arg.value, pt, target_fields, alias_of, candidates);
                            }
                        }
                    }
                }
            }
            // Task capture: self.field captured in a task body.
            ExprKind::Task(inner) | ExprKind::TaskWithTimeout(_, inner) => {
                self.constrain_task_field_captures(inner, target_fields, alias_of, candidates);
            }
            _ => {}
        }
    }

    /// Constrain qualifiers for struct fields captured by a task body.
    /// Mirrors `constrain_task_captures`: keeps both the plain and `'task` variant as
    /// candidates, recording a task-method-call signal into `task_method_call_fields` for
    /// the later `disambiguate_task_variant` tie-break.
    fn constrain_task_field_captures(
        &mut self,
        body: &Expr,
        target_fields: &std::collections::HashMap<String, String>,
        alias_of: &std::collections::HashMap<String, String>,
        candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
    ) {
        let (accessed, receiver_methods) = self_fields_and_receivers(body);

        for field_name in &accessed {
            if !target_fields.contains_key(field_name.as_str()) { continue; }
            let called_methods = receiver_methods.get(field_name.as_str());
            promote_task_variants(candidates, field_name, alias_of);
            let compatible: &[OwnerQual] = if let Some(methods) = called_methods {
                if let Some(struct_name) = target_fields.get(field_name.as_str()) {
                    let is_task_call = methods.iter().any(|m| {
                        self.struct_task_methods.contains(&format!("{}::{}", struct_name, m))
                    });
                    if is_task_call {
                        self.task_method_call_fields.insert(field_name.clone());
                    }
                }
                &[OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask]
            } else {
                &[OwnerQual::Shared, OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask]
            };
            constrain_candidates(candidates, field_name, compatible, alias_of);
        }
    }

    /// Post-inference pass: for every call site where a parameter type is a qualifier union,
    /// check that the argument's qualifier (inferred or explicitly declared) is a member of
    /// the allowed set. Emits an error if a disallowed qualifier is found.
    pub(crate) fn validate_union_constraints(&self, stmts: &[Stmt]) {
        for stmt in stmts {
            self.validate_stmt(stmt);
        }
    }

    fn validate_stmt(&self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(s) => {
                if let Some(val) = &s.value { self.validate_expr(val); }
            }
            Stmt::Expr(e) | Stmt::Return(crate::ast::ReturnStmt { value: Some(e), .. }) => {
                self.validate_expr(e);
            }
            Stmt::If(s) => {
                for (cond, body) in &s.branches {
                    self.validate_expr(cond);
                    for st in body { self.validate_stmt(st); }
                }
                if let Some(eb) = &s.else_body {
                    for st in eb { self.validate_stmt(st); }
                }
            }
            Stmt::While(s) => {
                self.validate_expr(&s.condition);
                for st in &s.body { self.validate_stmt(st); }
            }
            Stmt::For(s) => {
                self.validate_expr(&s.iterable);
                for st in &s.body { self.validate_stmt(st); }
            }
            Stmt::Match(s) => {
                self.validate_expr(&s.subject);
                for arm in &s.arms {
                    match &arm.body {
                        MatchBody::Expr(e) => self.validate_expr(e),
                        MatchBody::Block(stmts) => {
                            for st in stmts { self.validate_stmt(st); }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn validate_expr(&self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Call(callee, args) => {
                for arg in args { self.validate_expr(&arg.value); }
                if let ExprKind::Var(fn_name) = &callee.kind {
                    let param_types = self.fn_sigs.get(fn_name.as_str()).cloned();
                    if let Some(param_types) = param_types {
                        for (i, arg) in args.iter().enumerate() {
                            let Some(param_ty) = param_types.get(i) else { continue };
                            let ExprKind::Var(var_name) = &arg.value.kind else { continue };

                            // Caller check: Union-typed parameter → argument qualifier must be in the union.
                            if let Type::Qualified(_, OwnerQual::Union(members)) = param_ty {
                                let Some(arg_qual) = self.var_qual(var_name) else { continue };
                                if !members.iter().any(|m| quals_equal(m, &arg_qual)) {
                                    let allowed: Vec<&str> = members.iter().map(|q| qual_name(q)).collect();
                                    self.push_error(expr.line, expr.col, format!(
                                        "qualifier '{}' for `{}` is not allowed here\n  \
                                         → parameter {} of `{}` accepts only: {}\n  \
                                         fix: annotate `{}` with one of the listed qualifiers",
                                        qual_name(&arg_qual), var_name,
                                        i + 1, fn_name, allowed.join("|"),
                                        var_name
                                    ));
                                }
                            }

                            // Body-compatibility check: Union-typed argument passed where a concrete
                            // qualifier is demanded — verify the demanded qualifier is in the union.
                            if let Some(demanded) = qual_of_type(param_ty) {
                                if let Some(arg_union) = self.var_union(var_name) {
                                    if !arg_union.iter().any(|m| quals_equal(m, &demanded)) {
                                        let union_s: Vec<&str> = arg_union.iter().map(|q| qual_name(q)).collect();
                                        self.push_error(expr.line, expr.col, format!(
                                            "`{}` has qualifier constraint '{}'\n  \
                                             → this call demands '{}' which is outside the constraint\n  \
                                             fix: change the qualifier constraint on `{}` to include '{}', \
                                             or pick a concrete qualifier",
                                            var_name, union_s.join("|"),
                                            qual_name(&demanded), var_name, qual_name(&demanded)
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ExprKind::MethodCall(obj, _, args) => {
                self.validate_expr(obj);
                for arg in args { self.validate_expr(&arg.value); }
            }
            ExprKind::BinOp(_, l, r) => { self.validate_expr(l); self.validate_expr(r); }
            ExprKind::UnaryOp(_, e) => { self.validate_expr(e); }
            ExprKind::If(if_stmt) => {
                for (cond, body) in &if_stmt.branches {
                    self.validate_expr(cond);
                    for st in body { self.validate_stmt(st); }
                }
                if let Some(eb) = &if_stmt.else_body {
                    for st in eb { self.validate_stmt(st); }
                }
            }
            _ => {}
        }
    }

    /// Get the resolved qualifier for a named variable:
    /// first checks inferred qualifiers, then the variable's declared type.
    fn var_qual(&self, name: &str) -> Option<OwnerQual> {
        if let Some(q) = self.inferred_qualifiers.get(name) {
            return Some(q.clone());
        }
        if let Some(ty) = self.local_type(name) {
            return qual_of_type(ty);
        }
        None
    }

    /// If the variable has a Union qualifier (declared), return the member list.
    fn var_union<'a>(&'a self, name: &str) -> Option<&'a Vec<OwnerQual>> {
        let ty = self.fn_current_params.get(name).or_else(|| self.local_type(name))?;
        if let Type::Qualified(_, OwnerQual::Union(members)) = ty.without_mut() {
            return Some(members);
        }
        None
    }

    /// Returns true if `expr` evaluates to a value whose qualifier is 'actor or 'guard.
    /// Handles: calls to functions with declared 'actor/'guard return types, and variables
    /// already known to be 'actor (via var_mutex_types, var_mutex_task_types, or
    /// infer_local_actor_vars populated by the pre-pass in infer_qualifiers).
    pub(crate) fn expr_returns_actor_qual(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Call(callee, _) => {
                if let ExprKind::Var(fn_name) = &callee.kind {
                    matches!(
                        self.fn_return_types.get(fn_name.as_str()),
                        Some(Type::Qualified(_, OwnerQual::Actor | OwnerQual::Guard))
                    )
                } else {
                    false
                }
            }
            ExprKind::Var(vname) => {
                self.infer_local_actor_vars.contains(vname.as_str())
                    || self.var_mutex_types.contains(vname.as_str())
                    || self.var_mutex_task_types.contains(vname.as_str())
            }
            _ => false,
        }
    }
}

/// Intersect the candidate set for `var_name` (and its aliases) with `compatible`.
/// Qualifiers not in `compatible` are eliminated.
fn constrain_candidates(
    candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
    var_name: &str,
    compatible: &[OwnerQual],
    alias_of: &std::collections::HashMap<String, String>,
) {
    let root = alias_of.get(var_name).map(|s| s.as_str()).unwrap_or(var_name).to_string();

    if let Some(list) = candidates.get_mut(&root) {
        list.retain(|q| compatible.iter().any(|c| quals_equal(q, c)));
    }
    for (alias, target) in alias_of {
        if target.as_str() == root.as_str() {
            if let Some(list) = candidates.get_mut(alias) {
                list.retain(|q| compatible.iter().any(|c| quals_equal(q, c)));
            }
        }
    }
}

/// Add `ActorTask`/`GuardTask` to a variable's (and its aliases') candidate set wherever
/// the corresponding plain variant (`Actor`/`Guard`) is already a candidate. Called when a
/// task/closure capture is detected — both variants remain viable until
/// `disambiguate_task_variant` picks one at resolution time.
fn promote_task_variants(
    candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
    var_name: &str,
    alias_of: &std::collections::HashMap<String, String>,
) {
    let root = alias_of.get(var_name).map(|s| s.as_str()).unwrap_or(var_name).to_string();
    let mut keys: Vec<String> = vec![root.clone()];
    for (alias, target) in alias_of {
        if target.as_str() == root.as_str() {
            keys.push(alias.clone());
        }
    }
    for key in &keys {
        if let Some(list) = candidates.get_mut(key.as_str()) {
            if list.iter().any(|q| quals_equal(q, &OwnerQual::Actor))
                && !list.iter().any(|q| quals_equal(q, &OwnerQual::ActorTask))
            {
                list.push(OwnerQual::ActorTask);
            }
            if list.iter().any(|q| quals_equal(q, &OwnerQual::Guard))
                && !list.iter().any(|q| quals_equal(q, &OwnerQual::GuardTask))
            {
                list.push(OwnerQual::GuardTask);
            }
        }
    }
}

/// When both a plain qualifier (`Actor`/`Guard`) and its `'task` variant remain as
/// candidates after constraint elimination, pick one based on whether a `task`-declared
/// method was called on the variable (`has_task_call`, from `task_method_call_vars` /
/// `task_method_call_fields`). This is the tie-break the doc's open question on
/// `'actor'task` vs `'actor` inference asked for.
fn disambiguate_task_variant(remaining: &mut Vec<OwnerQual>, has_task_call: bool) {
    let has_actor = remaining.iter().any(|q| quals_equal(q, &OwnerQual::Actor));
    let has_actor_task = remaining.iter().any(|q| quals_equal(q, &OwnerQual::ActorTask));
    if has_actor && has_actor_task {
        if has_task_call {
            remaining.retain(|q| !quals_equal(q, &OwnerQual::Actor));
        } else {
            remaining.retain(|q| !quals_equal(q, &OwnerQual::ActorTask));
        }
    }
    let has_guard = remaining.iter().any(|q| quals_equal(q, &OwnerQual::Guard));
    let has_guard_task = remaining.iter().any(|q| quals_equal(q, &OwnerQual::GuardTask));
    if has_guard && has_guard_task {
        if has_task_call {
            remaining.retain(|q| !quals_equal(q, &OwnerQual::Guard));
        } else {
            remaining.retain(|q| !quals_equal(q, &OwnerQual::GuardTask));
        }
    }
}

/// For 'shared/'actor/'guard demands, 'inline and 'owned are also acceptable
/// because a plain T or Box<T> can be wrapped at the call site.
/// For 'inline/'owned demands, only the exact qualifier is accepted.
fn coercible_from(demanded: OwnerQual) -> Vec<OwnerQual> {
    match demanded {
        OwnerQual::Shared | OwnerQual::Actor | OwnerQual::Guard | OwnerQual::Atomic =>
            vec![OwnerQual::Inline, OwnerQual::Owned, demanded],
        // Universal immutable borrow: any qualifier is accepted — no constraint on caller.
        OwnerQual::Borrow => all_qualifiers(),
        // Universal mutable borrow: any mutable qualifier ('shared excluded).
        OwnerQual::BorrowMut =>
            vec![OwnerQual::Inline, OwnerQual::Owned, OwnerQual::Actor, OwnerQual::ActorTask, OwnerQual::Guard, OwnerQual::GuardTask],
        _ => vec![demanded],
    }
}

pub(super) fn all_qualifiers() -> Vec<OwnerQual> {
    vec![
        OwnerQual::Inline,
        OwnerQual::Owned,
        OwnerQual::Shared,
        OwnerQual::Actor,
        OwnerQual::Guard,
    ]
}

/// Priority-ordered fallback when multiple qualifier candidates remain after constraint
/// elimination.
///
/// 1. If `Inline` ∈ candidates:
///    - struct field (any binding) → `'inline` (bytes are part of parent allocation)
///    - local variable, sizeof(T) ≤ inline_auto_bytes → `'inline`
///    - type too large, and size-based auto-boxing applies (`size_boxing_applies`,
///      strict mode only — see `docs/transpilation-modes.md` "Size-based auto-boxing
///      (strict mode only)") → skip `'inline`, go to ordered chain
///    - type too large, but size-based auto-boxing does NOT apply (managed mode) →
///      stay `'inline` regardless of size
///
/// 2. Ordered chain: `'owned` > `'shared` > `'actor`(/`'actor'task`) > `'guard`(/`'guard'task`)
///
/// `size_boxing_applies` is `false` in `--mode managed`: that mode's own `'owned` →
/// `Arc<Mutex<T>>`/`RefCell<T>` promotion is keyed on an explicit qualifier, never a bare
/// name (see `promote_bare_return_ty`, `src/transpiler/emit_top.rs`), so a bare oversized
/// local must stay `'inline` too — otherwise the local's own managed-wrapper type could
/// disagree with a bare, unwrapped enclosing function return type (or an unwrapped bare
/// constructor call initializing it), a real `cargo build` mismatch confirmed and documented
/// in `docs/qualifiers.md` "Managed mode and a bare oversized local variable" before this fix.
fn resolve_fallback(
    candidates: &[OwnerQual],
    is_struct_field: bool,
    type_size: Option<usize>,
    inline_auto_bytes: usize,
    size_boxing_applies: bool,
) -> Option<OwnerQual> {
    let has = |q: &OwnerQual| candidates.iter().any(|c| quals_equal(c, q));
    let fits = !size_boxing_applies || type_size.is_none_or(|s| s <= inline_auto_bytes);

    // Ordered chain: 'owned > 'shared > 'actor(/'actor'task) > 'atomic > 'guard(/'guard'task).
    // The 'task variant is checked first at each slot so that it wins when it's the one
    // that survived constraint elimination (e.g. after `disambiguate_task_variant`) —
    // by that point at most one of {Actor, ActorTask} and one of {Guard, GuardTask} remain.
    //
    // 'atomic sits after 'actor(/'actor'task) and before 'guard(/'guard'task) — but this
    // position is inert for default-selection purposes: 'actor(/'actor'task) is checked
    // first and always wins the tie-break whenever {Actor, Guard, Atomic} (or any subset
    // containing Actor) remain candidates simultaneously, exactly like 'guard already never
    // wins today. 'atomic is reachable only via an explicit `x'atomic` annotation or an
    // explicit call-site demand (a parameter typed `T'atomic`) — see
    // docs/qualifiers.md's `'atomic` section and this file's `mod tests` below, which
    // pins this inertness down as a regression test.
    fn tail_pick(has: &dyn Fn(&OwnerQual) -> bool) -> Option<OwnerQual> {
        if has(&OwnerQual::Owned) { return Some(OwnerQual::Owned); }
        if has(&OwnerQual::Shared) { return Some(OwnerQual::Shared); }
        if has(&OwnerQual::ActorTask) { return Some(OwnerQual::ActorTask); }
        if has(&OwnerQual::Actor) { return Some(OwnerQual::Actor); }
        if has(&OwnerQual::Atomic) { return Some(OwnerQual::Atomic); }
        if has(&OwnerQual::GuardTask) { return Some(OwnerQual::GuardTask); }
        if has(&OwnerQual::Guard) { return Some(OwnerQual::Guard); }
        None
    }

    // Step 1: 'inline — struct field of any binding, or small local variable.
    if has(&OwnerQual::Inline) {
        if is_struct_field {
            return Some(OwnerQual::Inline);
        }
        if fits {
            return Some(OwnerQual::Inline);
        }
        return tail_pick(&has);
    }

    // Step 2: 'inline not in candidates — first from the ordered chain.
    tail_pick(&has)
}

/// Candidate set for T'new variables: indirection is certain, kind is inferred.
fn indirection_qualifiers() -> Vec<OwnerQual> {
    vec![
        OwnerQual::Owned,
        OwnerQual::Shared,
        OwnerQual::Actor,
        OwnerQual::Guard,
    ]
}

/// Seed locals declared with a qualifier group (see the call site in `infer_qualifiers`).
fn collect_group_local_lets(
    stmt: &Stmt,
    anonymous_vars: &mut std::collections::HashSet<String>,
    union_initial: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
    var_struct_types: &mut std::collections::HashMap<String, String>,
    mut_bindings: &mut std::collections::HashSet<String>,
) {
    let mut recurse = |body: &[Stmt]| {
        for st in body { collect_group_local_lets(st, anonymous_vars, union_initial, var_struct_types, mut_bindings); }
    };
    match stmt {
        Stmt::Let(s) => {
            if let Some(Type::Qualified(inner, OwnerQual::Union(members))) = s.ty.as_ref().map(Type::without_mut) {
                if let (false, Type::Named(n)) = (OwnerQual::Union(members.clone()).is_new(), inner.as_ref()) {
                    anonymous_vars.insert(s.name.clone());
                    union_initial.insert(s.name.clone(), members.clone());
                    var_struct_types.insert(s.name.clone(), n.clone());
                    if s.binding == BindingKind::Mut || matches!(s.ty, Some(Type::Mut(_))) {
                        mut_bindings.insert(s.name.clone());
                    }
                }
            }
        }
        Stmt::If(s) => {
            for (_, body) in &s.branches { recurse(body); }
            if let Some(eb) = &s.else_body { recurse(eb); }
        }
        Stmt::While(s) => recurse(&s.body),
        Stmt::For(s) => recurse(&s.body),
        Stmt::Match(s) => {
            for arm in &s.arms {
                if let MatchBody::Block(b) = &arm.body { recurse(b); }
            }
        }
        _ => {}
    }
}

fn collect_anonymous_vars(
    stmt: &Stmt,
    anonymous_vars: &mut std::collections::HashSet<String>,
    alias_of: &mut std::collections::HashMap<String, String>,
    var_struct_types: &mut std::collections::HashMap<String, String>,
    mut_bindings: &mut std::collections::HashSet<String>,
    tick_bindings: &mut std::collections::HashSet<String>,
) {
    match stmt {
        Stmt::Let(s) => {
            // NOTE: only `'new` (Union([Owned, Shared, Actor, Guard])) is tick-like here —
            // a committed `'owned` is a fixed contract, like `'shared`/`'actor`/`'guard`,
            // and must NOT be seeded for inference (see OwnerQual::is_new's doc comment).
            let is_tick = match &s.ty {
                Some(Type::Qualified(_, q)) if q.is_new() => true,
                Some(Type::Optional(inner)) => matches!(inner.as_ref(), Type::Qualified(_, q) if q.is_new()),
                _ => false,
            };
            let is_anonymous = is_tick || match &s.ty {
                None => true,
                Some(Type::Named(_)) => true,
                Some(Type::Optional(inner)) => matches!(inner.as_ref(), Type::Named(_)),
                _ => false,
            };
            if is_anonymous {
                anonymous_vars.insert(s.name.clone());
                // T'new or T'new? binding: indirection hint, restricts to {Owned, Shared, Actor, Guard}.
                if is_tick {
                    tick_bindings.insert(s.name.clone());
                }
                // `mut` binding: mutation signal at declaration site.
                if s.binding == BindingKind::Mut {
                    mut_bindings.insert(s.name.clone());
                }
                if let Some(val) = &s.value {
                    match &val.kind {
                        ExprKind::Var(src) => {
                            alias_of.insert(s.name.clone(), src.clone());
                        }
                        // some(Counter(0)) — capture inner struct type for optional vars; must come before generic Call arm
                        ExprKind::Call(callee, args)
                            if matches!(&callee.kind, ExprKind::Var(n) if n.as_str() == "some") =>
                        {
                            if let Some(arg) = args.first() {
                                if let ExprKind::Call(inner_callee, _) = &arg.value.kind {
                                    if let ExprKind::Var(type_name) = &inner_callee.kind {
                                        if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                                            var_struct_types.insert(s.name.clone(), type_name.clone());
                                        }
                                    }
                                }
                            }
                        }
                        ExprKind::Call(callee, _) => {
                            if let ExprKind::Var(type_name) = &callee.kind {
                                if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                                    var_struct_types.insert(s.name.clone(), type_name.clone());
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Stmt::If(s) => {
            for (_, body) in &s.branches {
                for st in body { collect_anonymous_vars(st, anonymous_vars, alias_of, var_struct_types, mut_bindings, tick_bindings); }
            }
            if let Some(else_body) = &s.else_body {
                for st in else_body { collect_anonymous_vars(st, anonymous_vars, alias_of, var_struct_types, mut_bindings, tick_bindings); }
            }
        }
        Stmt::While(s) => {
            for st in &s.body { collect_anonymous_vars(st, anonymous_vars, alias_of, var_struct_types, mut_bindings, tick_bindings); }
        }
        Stmt::For(s) => {
            for st in &s.body { collect_anonymous_vars(st, anonymous_vars, alias_of, var_struct_types, mut_bindings, tick_bindings); }
        }
        Stmt::Match(s) => {
            for arm in &s.arms {
                match &arm.body {
                    MatchBody::Block(stmts) => {
                        for st in stmts { collect_anonymous_vars(st, anonymous_vars, alias_of, var_struct_types, mut_bindings, tick_bindings); }
                    }
                    MatchBody::Expr(_) => {}
                }
            }
        }
        _ => {}
    }
}

/// Narrow, dedicated scan for the bare-`'observed` "multi-owner usage" signal — see
/// the long comment at its call site in `infer_qualifiers` for why this exists as its
/// own small function instead of extending the general `walk_expr_for_qualifiers`.
/// Only recognizes a top-level call-statement shape: `fn_name(..., var.value, ...)`
/// where `fn_name`'s already-known signature (`self.fn_sigs`) demands `'actor`/
/// `'guard`(`'task`) at that argument position. Recurses into the same nested-block
/// `Stmt` shapes `collect_bare_observed_lets`/`collect_anonymous_vars` already do.
fn scan_observed_bare_multi_owner_signal(
    transpiler: &Transpiler,
    stmt: &Stmt,
    observed_bare: &std::collections::HashMap<String, String>,
    candidates: &mut std::collections::HashMap<String, Vec<OwnerQual>>,
    alias_of: &std::collections::HashMap<String, String>,
) {
    let mut scan_call = |callee: &Expr, args: &[crate::ast::Arg]| {
        let ExprKind::Var(fn_name) = &callee.kind else { return };
        let Some(param_types) = transpiler.fn_sigs.get(fn_name.as_str()) else { return };
        for (i, arg) in args.iter().enumerate() {
            let Some(param_ty) = param_types.get(i) else { continue };
            let Some(demanded) = qual_of_type(param_ty) else { continue };
            if !matches!(demanded, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask) {
                continue;
            }
            if let ExprKind::Field(inner, field) = &arg.value.kind {
                if field == "value" {
                    if let ExprKind::Var(name) = &inner.kind {
                        if observed_bare.contains_key(name.as_str()) {
                            constrain_candidates(candidates, name, &[OwnerQual::Actor, OwnerQual::Guard], alias_of);
                        }
                    }
                }
            }
        }
    };
    match stmt {
        Stmt::Expr(e) => {
            match &e.kind {
                ExprKind::Call(callee, args) => scan_call(callee, args),
                ExprKind::MethodCall(_, _, _) => {} // receiver-based, not a plain fn-name call
                _ => {}
            }
        }
        Stmt::Let(s) => {
            if let Some(ExprKind::Call(callee, args)) = s.value.as_ref().map(|v| &v.kind) {
                scan_call(callee, args);
            }
        }
        Stmt::If(s) => {
            for (_, body) in &s.branches {
                for st in body { scan_observed_bare_multi_owner_signal(transpiler, st, observed_bare, candidates, alias_of); }
            }
            if let Some(else_body) = &s.else_body {
                for st in else_body { scan_observed_bare_multi_owner_signal(transpiler, st, observed_bare, candidates, alias_of); }
            }
        }
        Stmt::While(s) => {
            for st in &s.body { scan_observed_bare_multi_owner_signal(transpiler, st, observed_bare, candidates, alias_of); }
        }
        Stmt::For(s) => {
            for st in &s.body { scan_observed_bare_multi_owner_signal(transpiler, st, observed_bare, candidates, alias_of); }
        }
        Stmt::Match(s) => {
            for arm in &s.arms {
                if let MatchBody::Block(stmts) = &arm.body {
                    for st in stmts { scan_observed_bare_multi_owner_signal(transpiler, st, observed_bare, candidates, alias_of); }
                }
            }
        }
        _ => {}
    }
}

/// Collects `let`/`mut`/`var` locals whose declared type is a *bare* `'observed`
/// annotation (`Type::Qualified(Type::Named(n), OwnerQual::Observed)`, single-level —
/// no base qualifier chosen yet, e.g. `FormModel'observed model = FormModel()`) into
/// `out` (var name → base struct type name). Mirrors `collect_anonymous_vars`'s
/// recursive shape (same `Stmt` cases) rather than reusing it directly, since it needs
/// a different, narrower match on `s.ty` and populates a different output shape.
fn collect_bare_observed_lets(stmt: &Stmt, out: &mut std::collections::HashMap<String, String>) {
    match stmt {
        Stmt::Let(s) => {
            if let Some(Type::Qualified(inner, OwnerQual::Observed)) = s.ty.as_ref().map(Type::without_mut) {
                if let Type::Named(n) = inner.as_ref() {
                    out.insert(s.name.clone(), n.clone());
                }
            }
        }
        Stmt::If(s) => {
            for (_, body) in &s.branches {
                for st in body { collect_bare_observed_lets(st, out); }
            }
            if let Some(else_body) = &s.else_body {
                for st in else_body { collect_bare_observed_lets(st, out); }
            }
        }
        Stmt::While(s) => {
            for st in &s.body { collect_bare_observed_lets(st, out); }
        }
        Stmt::For(s) => {
            for st in &s.body { collect_bare_observed_lets(st, out); }
        }
        Stmt::Match(s) => {
            for arm in &s.arms {
                if let MatchBody::Block(stmts) = &arm.body {
                    for st in stmts { collect_bare_observed_lets(st, out); }
                }
            }
        }
        _ => {}
    }
}

/// Walk an assignment target expression to find the root variable name.
/// Handles arbitrary nesting: `x`, `x.field`, `x[i]`, `x.a.b[i].c`, etc.
fn mutation_root(expr: &Expr) -> Option<&str> {
    match &expr.kind {
        ExprKind::Var(n) => Some(n.as_str()),
        ExprKind::Field(obj, _) | ExprKind::Index(obj, _) => mutation_root(obj),
        _ => None,
    }
}

fn qual_of_type(ty: &Type) -> Option<OwnerQual> {
    match ty.without_mut() {
        Type::Qualified(_, q) => match q {
            OwnerQual::Inline | OwnerQual::Owned | OwnerQual::Shared
            | OwnerQual::Actor | OwnerQual::ActorTask
            | OwnerQual::Guard | OwnerQual::GuardTask | OwnerQual::Atomic => Some(q.clone()),
            OwnerQual::Union(_) => None,
            _ => None,
        },
        // Optional<Qualified> — extract the inner qualifier.
        Type::Optional(inner) => qual_of_type(inner.as_ref()),
        _ => None,
    }
}

/// Build the correctly-nested type when applying an inferred qualifier.
/// Handles bare T, T' (tick), T?, and T'? so that the qualifier ends up
/// inside the Optional wrapper rather than outside it.
pub(crate) fn apply_inferred_qual(ty: &Type, qual: OwnerQual) -> Type {
    match ty {
        // T? or T'? — qualifier goes inside the Optional
        Type::Optional(inner) => {
            let inner_base = match inner.as_ref() {
                Type::Qualified(b, _) => b.as_ref().clone(), // strip existing qual (e.g. Owned from T')
                other => other.clone(),
            };
            Type::Optional(Box::new(Type::Qualified(Box::new(inner_base), qual)))
        }
        // T' or T'<group> — replace existing qualifier with the inferred one
        Type::Qualified(inner, _) => Type::Qualified(inner.clone(), qual),
        // bare T
        other => Type::Qualified(Box::new(other.clone()), qual),
    }
}

fn quals_equal(a: &OwnerQual, b: &OwnerQual) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

pub(super) fn qual_name(q: &OwnerQual) -> &'static str {
    match q {
        OwnerQual::Inline    => "inline",
        OwnerQual::Owned     => "owned",
        OwnerQual::Shared    => "shared",
        OwnerQual::Actor     => "actor",
        OwnerQual::ActorTask => "actor'task",
        OwnerQual::Guard     => "guard",
        OwnerQual::GuardTask => "guard'task",
        OwnerQual::Atomic    => "atomic",
        OwnerQual::Weak      => "weak",
        OwnerQual::Borrow    => "T&",
        OwnerQual::BorrowMut => "mut T&",
        _                    => "unknown",
    }
}

/// Collect variable names that appear as the object (receiver) of a method call
/// anywhere inside an expression tree, along with the set of method names called
/// on each one (used to detect `task`-method calls for 'actor'task/'guard'task inference).
fn method_receivers(expr: &Expr) -> std::collections::HashMap<String, std::collections::HashSet<String>> {
    let mut out = std::collections::HashMap::new();
    collect_receivers_in_expr(expr, &mut out);
    out
}

fn collect_receivers_in_expr(expr: &Expr, out: &mut std::collections::HashMap<String, std::collections::HashSet<String>>) {
    match &expr.kind {
        ExprKind::MethodCall(obj, method, args) | ExprKind::OptionalMethodCall(obj, method, args) => {
            if let ExprKind::Var(name) = &obj.kind {
                out.entry(name.clone()).or_default().insert(method.clone());
            }
            collect_receivers_in_expr(obj, out);
            for a in args { collect_receivers_in_expr(&a.value, out); }
        }
        ExprKind::Call(callee, args) => {
            collect_receivers_in_expr(callee, out);
            for a in args { collect_receivers_in_expr(&a.value, out); }
        }
        ExprKind::BinOp(_, l, r) => {
            collect_receivers_in_expr(l, out);
            collect_receivers_in_expr(r, out);
        }
        ExprKind::UnaryOp(_, e) | ExprKind::Field(e, _) | ExprKind::OptionalField(e, _) => {
            collect_receivers_in_expr(e, out);
        }
        ExprKind::If(s) => {
            for (cond, body) in &s.branches {
                collect_receivers_in_expr(cond, out);
                for st in body { collect_receivers_in_stmt(st, out); }
            }
            if let Some(eb) = &s.else_body {
                for st in eb { collect_receivers_in_stmt(st, out); }
            }
        }
        ExprKind::Block(stmts) => {
            for st in stmts { collect_receivers_in_stmt(st, out); }
        }
        ExprKind::Array(elems) | ExprKind::Tuple(elems) | ExprKind::Set(elems) => {
            for e in elems { collect_receivers_in_expr(e, out); }
        }
        ExprKind::Assign(target, val) => {
            collect_receivers_in_expr(target, out);
            collect_receivers_in_expr(val, out);
        }
        ExprKind::Else(e, d) | ExprKind::TryElse(e, d) => {
            collect_receivers_in_expr(e, out);
            collect_receivers_in_expr(d, out);
        }
        _ => {}
    }
}

fn collect_receivers_in_stmt(stmt: &Stmt, out: &mut std::collections::HashMap<String, std::collections::HashSet<String>>) {
    match stmt {
        Stmt::Let(s) => { if let Some(v) = &s.value { collect_receivers_in_expr(v, out); } }
        Stmt::Expr(e) | Stmt::Return(crate::ast::ReturnStmt { value: Some(e), .. }) => {
            collect_receivers_in_expr(e, out);
        }
        Stmt::If(s) => {
            for (cond, body) in &s.branches {
                collect_receivers_in_expr(cond, out);
                for st in body { collect_receivers_in_stmt(st, out); }
            }
            if let Some(eb) = &s.else_body {
                for st in eb { collect_receivers_in_stmt(st, out); }
            }
        }
        Stmt::While(s) => {
            collect_receivers_in_expr(&s.condition, out);
            for st in &s.body { collect_receivers_in_stmt(st, out); }
        }
        Stmt::For(s) => {
            collect_receivers_in_expr(&s.iterable, out);
            for st in &s.body { collect_receivers_in_stmt(st, out); }
        }
        Stmt::Match(s) => {
            collect_receivers_in_expr(&s.subject, out);
            for arm in &s.arms {
                match &arm.body {
                    MatchBody::Expr(e) => collect_receivers_in_expr(e, out),
                    MatchBody::Block(stmts) => {
                        for st in stmts { collect_receivers_in_stmt(st, out); }
                    }
                }
            }
        }
        // Same rationale as `collect_vars_in_stmt`'s `Stmt::With` arm (helpers.rs) —
        // a `with c:` block's body is ordinary nested code still calling methods on `c`.
        Stmt::With(w) => {
            for st in &w.body { collect_receivers_in_stmt(st, out); }
        }
        _ => {}
    }
}

/// If `expr` is `self.field_name`, return `field_name`.
fn self_field_name(expr: &Expr) -> Option<&str> {
    if let ExprKind::Field(obj, field) = &expr.kind {
        if let ExprKind::Var(v) = &obj.kind {
            if v == "self" {
                return Some(field.as_str());
            }
        }
    }
    None
}

/// Every `self.field` accessed anywhere under `expr`, and for each field (or plain variable)
/// that is the receiver of a method call, the methods called on it.
pub(super) fn self_fields_and_receivers(expr: &Expr) -> (
    std::collections::HashSet<String>,
    std::collections::HashMap<String, std::collections::HashSet<String>>,
) {
    let mut fields = std::collections::HashSet::new();
    let mut receivers: std::collections::HashMap<String, std::collections::HashSet<String>> = Default::default();
    let mut root = expr.clone();
    let cell = std::cell::RefCell::new((&mut fields, &mut receivers));
    let mut on_stmt = |_: &mut Stmt| {};
    let mut on_expr = |e: &mut Expr| {
        let mut g = cell.borrow_mut();
        if let Some(f) = self_field_name(e) { g.0.insert(f.to_string()); }
        if let ExprKind::MethodCall(obj, m, _) | ExprKind::OptionalMethodCall(obj, m, _) = &e.kind {
            let key = match &obj.kind {
                ExprKind::Var(n) => Some(n.as_str()),
                _ => self_field_name(obj),
            };
            if let Some(k) = key { g.1.entry(k.to_string()).or_default().insert(m.clone()); }
        }
    };
    crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt }.expr(&mut root);
    (fields, receivers)
}

#[cfg(test)]
mod tests {
    use super::*;

    // `'atomic` fallback-chain inertness (see docs/qualifiers.md's `'atomic` section
    // and this file's `resolve_fallback` doc comment): `'actor` always precedes both
    // `'atomic` and `'guard` in the ordered chain, so whenever `{Actor, Guard, Atomic}`
    // (or any subset containing `Actor`) remain candidates simultaneously, `'actor`
    // wins the tie-break regardless of where `'atomic`/`'guard` sit relative to each
    // other. `'atomic` is reachable only via an explicit annotation or an explicit
    // call-site demand — never the plain fallback.
    #[test]
    fn atomic_never_wins_fallback_when_actor_present() {
        let candidates = [OwnerQual::Actor, OwnerQual::Guard, OwnerQual::Atomic];
        let result = resolve_fallback(&candidates, false, None, 256, true);
        assert_eq!(result, Some(OwnerQual::Actor), "expected 'actor to win the tie-break, not 'atomic or 'guard");
    }

    #[test]
    fn atomic_never_wins_fallback_actor_task_present() {
        let candidates = [OwnerQual::ActorTask, OwnerQual::Atomic, OwnerQual::Guard];
        let result = resolve_fallback(&candidates, false, None, 256, true);
        assert_eq!(result, Some(OwnerQual::ActorTask), "expected 'actor'task to win the tie-break over 'atomic");
    }

    // With no 'actor/'actor'task in the running, 'atomic DOES win over 'guard —
    // confirming it participates correctly in the chain once it's actually a
    // candidate (reachable only via explicit annotation/demand, per the doc above),
    // it isn't simply dead code that never resolves to anything.
    #[test]
    fn atomic_wins_over_guard_when_actor_absent() {
        let candidates = [OwnerQual::Guard, OwnerQual::Atomic];
        let result = resolve_fallback(&candidates, false, None, 256, true);
        assert_eq!(result, Some(OwnerQual::Atomic), "expected 'atomic to win over 'guard when 'actor isn't a candidate");
    }

    #[test]
    fn atomic_alone_resolves_to_atomic() {
        let candidates = [OwnerQual::Atomic];
        let result = resolve_fallback(&candidates, false, None, 256, true);
        assert_eq!(result, Some(OwnerQual::Atomic));
    }

    #[test]
    fn owned_still_wins_over_atomic() {
        let candidates = [OwnerQual::Owned, OwnerQual::Atomic, OwnerQual::Actor];
        let result = resolve_fallback(&candidates, false, None, 256, true);
        assert_eq!(result, Some(OwnerQual::Owned), "expected 'owned to still win the whole chain");
    }
}


/// One ownership qualifier the CPU inference chose, as reported by `--show-qualifiers`.
pub struct CpuDecision {
    pub scope: String,
    pub name: String,
    pub line: usize,
    pub col: usize,
    pub qual: String,
    /// The qualifier itself (`qual` is its display text), for the `full` level of the `.bri` output.
    pub qualifier: Option<OwnerQual>,
    pub kind: &'static str,
    /// Which constraint or default decided it.
    pub why: Option<String>,
    /// Why this choice is a guess rather than a proof, when it is one.
    pub note: Option<String>,
}

thread_local! {
    static CPU_DECISIONS: std::cell::RefCell<Vec<CpuDecision>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Records a `mut` method parameter that `infer_actor_params` rewrote to `'actor`.
pub fn note_inferred_actor_param(method: &str, param: &str, line: usize, col: usize) {
    CPU_DECISIONS.with(|d| d.borrow_mut().push(CpuDecision {
        scope: method.to_string(), name: param.to_string(), line, col,
        qual: "'actor".into(), qualifier: Some(OwnerQual::Actor), kind: "param",
        why: Some("`mut` parameter stored by bare name into an 'actor member: shares the caller's object, so the caller's argument is 'actor too".into()),
        note: None,
    }));
}

/// Drains the CPU qualifiers inferred by earlier transpiles on this thread.
pub fn take_cpu_decisions() -> Vec<CpuDecision> {
    CPU_DECISIONS.with(|d| std::mem::take(&mut *d.borrow_mut()))
}

fn cpu_qual_text(q: &OwnerQual) -> String {
    match q {
        OwnerQual::Owned => "'owned".into(),
        OwnerQual::Actor => "'actor".into(),
        OwnerQual::ActorTask => "'actor'task".into(),
        OwnerQual::Guard => "'guard".into(),
        OwnerQual::GuardTask => "'guard'task".into(),
        OwnerQual::Atomic => "'atomic".into(),
        OwnerQual::Shared => "'shared".into(),
        OwnerQual::Inline => "'inline".into(),
        OwnerQual::Borrow => "& (borrow)".into(),
        OwnerQual::BorrowMut => "mut & (mutable borrow)".into(),
        other => format!("{other:?}"),
    }
}

impl Transpiler {
    /// Remembers why `var` got its qualifier; an alias (`let y = x`) says whose group it is in.
    fn record_cpu_reason(&mut self, var: &str, why: String, alias_of: Option<&String>) {
        let why = match alias_of {
            Some(root) if root != var => format!("{why}; alias of `{root}`, they share one qualifier"),
            _ => why,
        };
        self.cpu_decision_reasons.insert(var.to_string(), why);
    }

    /// Records, for `--show-qualifiers`, every qualifier `infer_qualifiers` just resolved for
    /// a parameter or `let` of `f`. Called once per function (the pre-inference pass in
    /// `emit_fn`), after `self.inferred_qualifiers` is populated.
    pub(crate) fn record_cpu_decisions(&self, f: &crate::ast::FnDecl) {
        let mut stmts = f.body.clone();
        let mut lets: Vec<(String, usize, usize)> = Vec::new();
        {
            let mut on_expr = |_: &mut Expr| {};
            let mut on_stmt = |s: &mut Stmt| {
                if let Stmt::Let(l) = s { lets.push((l.name.clone(), l.line, l.col)); }
            };
            let mut walker = crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt };
            walker.stmts(&mut stmts);
        }
        let mut out: Vec<CpuDecision> = Vec::new();
        for (name, q) in &self.inferred_qualifiers {
            let (line, col, kind) = if let Some(p) = f.params.iter().find(|p| &p.name == name) {
                (p.line, p.col, "param")
            } else if let Some((_, l, c)) = lets.iter().find(|(n, _, _)| n == name) {
                (*l, *c, "let")
            } else {
                continue;
            };
            out.push(CpuDecision { scope: f.name.clone(), name: name.clone(), line, col, qual: cpu_qual_text(q), qualifier: Some(q.clone()), kind, why: self.cpu_decision_reasons.get(name).cloned(), note: self.cpu_decision_notes.get(name).cloned() });
        }
        out.sort_by_key(|d| (d.line, d.col));
        CPU_DECISIONS.with(|d| d.borrow_mut().extend(out));
    }
}

impl Transpiler {
    /// The user type a method call's receiver evaluates to, as far as the qualifier walk can
    /// tell without the emission-time state: a local of known struct type (through `let t = s`
    /// aliases), `self` inside a method, a constructor call `Type(..)`, and `self.field` /
    /// `local.field` chains over declared struct fields.
    pub(super) fn method_receiver_type(
        &self,
        obj: &Expr,
        var_struct_types: &std::collections::HashMap<String, String>,
        alias_of: &std::collections::HashMap<String, String>,
    ) -> Option<String> {
        match &obj.kind {
            ExprKind::Var(recv) => {
                let mut root = recv.as_str();
                for _ in 0..8 {
                    if var_struct_types.contains_key(root) { break; }
                    match alias_of.get(root) { Some(next) => root = next.as_str(), None => break }
                }
                var_struct_types.get(root).cloned()
                    .or_else(|| (recv == "self").then(|| self.self_type.clone()).flatten())
            }
            ExprKind::Call(callee, _) => match &callee.kind {
                ExprKind::Var(n) if n.chars().next().is_some_and(char::is_uppercase)
                    && (self.all_struct_types.contains(n.as_str()) || self.type_sizes.contains_key(n.as_str())) =>
                    Some(n.clone()),
                _ => None,
            },
            // `[Service(..), ..]`: an array of the struct its first element constructs.
            ExprKind::Array(items) => {
                let first = items.first()?;
                let t = self.method_receiver_type(first, var_struct_types, alias_of)?;
                (!t.starts_with('[')).then(|| format!("[{t}]"))
            }
            // `arr[i]`: the element type of an array typed `[S]`.
            ExprKind::Index(arr, _) => {
                let t = self.method_receiver_type(arr, var_struct_types, alias_of)?;
                t.strip_prefix('[')?.strip_suffix(']').map(str::to_string)
            }
            ExprKind::Field(inner, field) => {
                let owner = self.method_receiver_type(inner, var_struct_types, alias_of)?;
                match self.struct_fields.get(&owner)?.iter().find(|(n, _)| n == field)?.1.without_mut() {
                    Type::Named(n) => Some(n.clone()),
                    Type::Qualified(inner, _) => match inner.without_mut() { Type::Named(n) => Some(n.clone()), _ => None },
                    Type::Array(inner) => match inner.without_mut() { Type::Named(n) => Some(format!("[{n}]")), _ => None },
                    _ => None,
                }
            }
            _ => None,
        }
    }
}
