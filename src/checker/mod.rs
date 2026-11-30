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

// Semantic checker — runs after parsing, before interpretation or transpilation.
//
// This file (`mod.rs`) holds the `Checker` struct/state and every check whose
// rule is universal to Boring's own semantics — portable as-is to any future
// transpilation backend (Swift, Kotlin, ...), not just Rust. Checks whose
// reasoning is instead an artifact of Rust's ownership/borrow model, or of the
// current Rust-only GPU codegen pipeline, live in `rust_checks.rs` (same
// `Checker` struct, same scope/binding-tracking state, split purely to keep the
// universal/Rust-specific line visible at the file level).
//
// The universal family (immutability/`mut` rules, dead code, missing return,
// call arity, match exhaustiveness incl. full enum-variant coverage) is where
// to keep investing: every check added here counts for Rust today and for any
// future backend at no extra cost. The Rust-specific family in `rust_checks.rs`
// is almost entirely a variation on "what operation does this particular Rust
// memory qualifier (`'owned`/`'shared`/`'actor`/`'guard`/`'static`/`'atomic`)
// unlock" — when a second backend actually lands, that qualifier system is what
// will need redesigning to be parameterized per backend, not these individual
// checks rewritten one by one.

mod api;
mod rust_checks;

use std::collections::HashMap;
use crate::ast::*;

// ─── Public interface ─────────────────────────────────────────────────────────

/// Shares its definition with the interpreter's/transpiler's error type (and the
/// transpiler's warning type); see `crate::errors::SourceError`'s doc comment.
pub use crate::errors::SourceError as CheckError;
pub use crate::errors::SourceError as CheckWarning;

pub struct CheckResult {
    pub errors:   Vec<CheckError>,
    pub warnings: Vec<CheckWarning>,
}

pub fn check(program: &Program) -> CheckResult {
    check_with_imports(program, &[])
}

/// `check`, plus the fn/struct/enum items of files the program `use`s
/// (`desugar_inject::collect_imported_items`). Imported items feed ONLY the
/// call-argument type check (`check_call_arg_types`); every other check still
/// sees just the entry file, as before.
pub fn check_with_imports(program: &Program, imported: &[Item]) -> CheckResult {
    let mut checker = Checker::new();
    checker.collect_imported(program, imported);
    checker.collect_signatures(program);
    // Second pass: depends on `kernel_decls` being fully populated (a function may
    // be declared before the kernel it constructs), so it can't be folded into the
    // single-pass walk above. See `Checker::scan_fn_gpu_arg_params`.
    checker.collect_gpu_arg_params(program);
    checker.check_program(program);
    // Warnings raised by the residency-inference pass that ran just before the checker.
    checker.warnings.extend(crate::desugar_tensor_quals::take_warnings());
    checker.errors.extend(crate::desugar_tensor_quals::take_errors());
    CheckResult { errors: checker.errors, warnings: checker.warnings }
}

/// Runs ONLY the declarative `view` rules (`check_view_decl`). `lower_view` consumes the
/// `state`/`bind`/`env` markers the rules are written against, so it validates with this first —
/// the full `check()` afterwards only ever sees the lowered, ordinary structs.
pub fn check_view_declarations(program: &Program) -> Vec<CheckError> {
    fn walk(c: &mut Checker, items: &[Item]) {
        for item in items {
            match item {
                Item::Struct(s) if s.is_view => c.check_view_decl(s),
                // Hand-written conformance is judged here, before lowering makes every view a
                // `View`-conforming struct itself.
                Item::Struct(s) if s.protocols.iter().any(|p| p == "View") => c.error(
                    format!("struct '{}' cannot conform to `View` by hand: a struct has neither a `body()` nor a \
                             native adapter — declare it with `view {}` instead", s.name, s.name),
                    s.line, s.col,
                ),
                Item::Mod(m) => walk(c, &m.items),
                _ => {}
            }
        }
    }
    let mut checker = Checker::new();
    walk(&mut checker, &program.items);
    checker.errors
}

/// Runs ONLY the kernel-dispatch-qualifier check (`check_kernel_dispatch_qualifier`)
/// -- every other check (`mut 'shared`, immutability, `lazy` misuse, GPU-resident
/// opacity) is walked but silenced. Used by the four GPU `emit_*` targets
/// (cuda/metal/rocm/wgpu), which never ran the full checker at all before (see
/// `check_kernel_dispatch_qualifier`'s doc). The full `check()` isn't safe to turn
/// on wholesale for those targets yet: `check_gpu_opacity` has a real, pre-existing
/// false positive on the GPU-resident-tuple-return pattern
/// (`tests/wgpu_codegen.rs`'s `test_gpu_resident_tuple_return_*` -- the transpiler's
/// `try_emit_gpu_resident_tuple_return` supports it, the checker's opacity walk
/// doesn't know about tail-position tuple returns) -- discovered by wiring the full
/// checker in and watching three previously-passing wgpu tests newly fail. That gap
/// predates and is unrelated to kernel-dispatch-qualifier rejection; fixing it is
/// its own separate task, not silently bundled in here.
pub fn check_kernel_dispatch_only(program: &Program) -> CheckResult {
    let mut checker = Checker::new();
    checker.kernel_dispatch_only = true;
    checker.collect_signatures(program);
    checker.collect_gpu_arg_params(program);
    checker.check_program(program);
    CheckResult { errors: checker.errors, warnings: checker.warnings }
}

// ─── Internal ─────────────────────────────────────────────────────────────────

/// One variable entry in the scope stack.
#[derive(Clone)]
struct Binding {
    kind: BindingKind,
    /// Declared type, when known (`let`/`var` with an explicit annotation, or a typed
    /// parameter). Needed for `with` blocks: a name's GPU-residency/actor/guard
    /// qualifier, and the struct it names for method-mutability lookup, both come
    /// from here. `None` when the type is inferred — such a binding can never be the
    /// subject of a `with` block that needs qualifier-specific codegen, only the
    /// no-op-everywhere-else path.
    ty: Option<Type>,
    /// `true` only for a `'kernel'unified`/`'kernel'global` binding initialized directly
    /// from a bare kernel-field read (`let py'kernel'unified = k.y`). This is the only
    /// case that is actually GPU-resident and opaque outside a `with` block.
    ///
    /// A `'kernel'unified`/`'kernel'global`-qualified variable initialized from anything
    /// else (an array literal/comprehension, a plain function call, ...) is just an
    /// ordinary host array up until it's passed into a kernel constructor — see
    /// `examples/saxpy.br`'s `var mut [float]'kernel'unified x = [0.0 for ..<N]`, freely
    /// indexed and assigned on the host with no `with` wrapper anywhere. Gating
    /// opacity on the initializer's shape, rather than on the qualifier alone,
    /// is what keeps that existing, working pattern legal.
    resident_from_field: bool,
    /// For `let k = SomeKernel(...)` — the kernel declaration's name, when the
    /// initializer is a call to a known `kernel Name:` type. Lets a *later*,
    /// unannotated `let result = k.y` still infer GPU residency (see
    /// `Checker::infer_gpu_resident`) without requiring `'kernel'unified`/`'kernel'global`
    /// to be written out by hand.
    kernel_type: Option<String>,
    /// For an unannotated `let h = SomeStruct(...)` — the struct's name, so a later
    /// `h.method(...)` call can still be resolved to its declaration
    /// (`check_same_object_lend`). Never set for anything but a direct constructor call.
    ctor_type: Option<String>,
    /// `true` only when the binding is *positively known* to hold a built-in collection
    /// (`[T]`/`[T, N]`/`{K=V}`/`{T}`): an explicit annotation of that shape, or (for an
    /// unannotated local) an initializer that is a collection literal/comprehension or a
    /// call to a free function declared to return one. Never guessed — see
    /// `Checker::check_collection_content_mutation`, the only consumer.
    builtin_collection: bool,
    /// Whether the binding grants *content* mutation (`mut`, `var mut`, a `T&`-style
    /// mutable borrow) as opposed to being only rebindable (`var`) or immutable. Defaults
    /// to `true` for every binding form that isn't tracked, so an untracked name is never
    /// rejected. Only meaningful together with `builtin_collection`.
    content_mutable: bool,
    /// `true` for a name bound by the language itself rather than by a declaration the
    /// user wrote: a `for`/comprehension/`query` iteration variable, a `match` arm or
    /// `if`/`guard` `let` pattern binding. The grammar has no way to spell `mut`/`var` on
    /// these, so their kind is always `Let` — which must NOT be read as "the user chose
    /// immutable" by the `var` ≥ `mut` ≥ `let` parameter-passing check
    /// (`report_mut_hierarchy_violations`): a loop variable over a collection of shared
    /// handles (`for x in handles: bump(x)`, `bump(mut Counter'actor c)`) would otherwise
    /// be unpassable with no way to fix it. Whether the element may be mutated is governed
    /// by the iterated collection's own type (`[mut T]`, `T'actor`), never by this binding.
    implicit: bool,
}

/// Enough of a free function's signature to validate a call's arity and
/// labeled arguments — collected once in `collect_fn_signature`, alongside
/// (but independent of) `fn_param_types`. See `check_call_arity`'s doc
/// comment for how this is used.
#[derive(Clone)]
struct FnArity {
    /// Declared parameter names in order, EXCLUDING a trailing variadic
    /// parameter (tracked separately in `variadic`) — index into this vec is
    /// the position a labeled argument resolves to.
    param_names: Vec<String>,
    /// Per position (same indexing as `param_names`): does this parameter
    /// have a default value, making it legal to omit at a call site?
    has_default: Vec<bool>,
    /// `Some(name)` when the function's last parameter is variadic (`T...`,
    /// docs/book.md's "Advanced — Variadic parameters") — absorbs any number
    /// (including zero) of extra positional arguments beyond `param_names`,
    /// so it is never itself "missing" and never caps how many positional
    /// arguments a call may pass.
    variadic: Option<String>,
}

/// `(param name, type)` list of an imported fn/method; `None` when never checked.
type ImportedSig = Option<Vec<(String, Option<Type>)>>;

struct Checker {
    errors:   Vec<CheckError>,
    warnings: Vec<CheckWarning>,
    /// Stack of scopes; each scope maps a name to its binding info.
    scopes:   Vec<HashMap<String, Binding>>,
    /// Names currently open in an enclosing `with` block — used to enforce that a
    /// `'kernel'unified`/`'kernel'global` value is opaque (no indexing/`.length`/iteration/
    /// interpolation) outside its own `with` wrapper. See docs/scoped-access-blocks.md.
    open_with_names: std::collections::HashSet<String>,
    /// Free function name -> which positional params are declared `var` (out-parameter).
    /// Signature-only, collected once up front — same lookup `def`/`req` legality
    /// already relies on elsewhere, reused here for the `with` mutation scan.
    fn_var_params: HashMap<String, Vec<bool>>,
    /// (struct name, method name) -> `true` if `def` (mutating), `false` if `req`.
    method_mutating: HashMap<(String, String), bool>,
    /// `kernel Name: ...` declarations, by name — collected once up front so a
    /// `let result = k.y` with no explicit qualifier can still be recognized as
    /// GPU-resident by checking `k`'s kernel type's own field declarations.
    kernel_decls: HashMap<String, KernelDecl>,
    /// Free function name -> its declared return type, for functions whose return
    /// type is `'kernel'unified`/`'kernel'global`-qualified. Lets `let fc = some_fn(...)`
    /// be recognized as GPU-resident (opaque outside `with`) the same way a bare
    /// `k.field` read already is — see `define_let`/`infer_gpu_resident` and
    /// docs/scoped-access-blocks.md's interprocedural case.
    fn_returns_resident: HashMap<String, Type>,
    /// Free function name -> per-position flags: `true` when the checker's bounded
    /// body scan (`scan_fn_gpu_arg_params`) found that parameter used *exclusively*
    /// as a bare-argument to a kernel constructor at a `'unified`/`'global` field
    /// position — the transpiler uses this to type that parameter `BoringKernelArg<T>`
    /// instead of a plain host array, and this carve-out is what lets a caller pass
    /// a GPU-resident value into such a call without a `with` block first.
    fn_gpu_arg_params: HashMap<String, Vec<bool>>,
    /// Free function name -> per-position flags, for a function whose return type is
    /// a `Type::Tuple` with at least one `'kernel'unified`/`'kernel'global`-qualified
    /// element — the tuple analogue of `fn_returns_resident`. Lets `let (sa, k, v) =
    /// mha_step_gpu(...)` infer per-binding residency from the corresponding tuple
    /// position, the same way a plain `let fc = linear_gpu(...)` infers it from the
    /// (single) return type. See `check_let_destructure`.
    fn_returns_resident_tuple: HashMap<String, Vec<bool>>,
    /// Free function name -> each positional parameter's declared type, when
    /// annotated (`None` for an unannotated/inferred parameter). Best-effort,
    /// static-annotation-only, same limitation as `Binding.ty` — used solely for
    /// the labeled multi-dim array cross-label check (`check_label_compat`),
    /// which only fires when both sides of a call are statically known to be
    /// `Type::LabeledArray`. See docs/array-multidim-proposal.md,
    /// "Cross-label compatibility between same-shape types".
    fn_param_types: HashMap<String, Vec<Option<Type>>>,
    /// Free function name -> each positional parameter's `(mutable, rebindable)` flags
    /// — `fn_param_types`'s mutability analogue, same indexing (including a trailing
    /// variadic param, filtered out the same way at use sites). Used only by
    /// `check_call_mut_hierarchy` to enforce docs/book.md's "Parameter passing
    /// hierarchy" (`var` ≥ `mut` ≥ `let`: a caller may pass a more-permissive binding
    /// into a less-permissive parameter, never the reverse).
    fn_param_mut: HashMap<String, Vec<(bool, bool)>>,
    /// Every type-parameter name declared by any fn/method/struct in the program;
    /// a `Named` type with one of these names is never treated as a concrete type
    /// by `check_call_arg_types`.
    generic_names: std::collections::HashSet<String>,
    /// Struct/enum names declared only in an imported file (see `check_with_imports`).
    imported_types: std::collections::HashSet<String>,
    /// Imported free fns: name -> `(param name, type)` list; `None` when ambiguous
    /// (declared twice) or variadic, i.e. never checked.
    imported_fns: HashMap<String, ImportedSig>,
    /// Imported struct methods, same encoding keyed by (struct, method).
    imported_methods: HashMap<(String, String), ImportedSig>,
    /// Free function name -> arity/labeled-argument info, for `check_call_arity`.
    /// Absent, or present but also listed in `fn_overloaded`, means "don't
    /// check" — see that check's own doc comment for both guards.
    fn_arity: HashMap<String, FnArity>,
    /// Free function names with more than one `FnDecl` — Boring resolves an
    /// overload by real argument *type* at the call site (docs/book.md's
    /// "Function overloading"), which this checker cannot do without type
    /// inference it doesn't have, so `check_call_arity` skips these entirely.
    /// Mirrors `struct_ctor_owned`'s identical "more than one `init` -> skip"
    /// precedent for the same kind of ambiguity.
    fn_overloaded: std::collections::HashSet<String>,
    /// Free function names whose declared return type is a built-in collection (and does
    /// not itself grant `mut`), so an unannotated `var v = make()` is known to bind a
    /// collection. Overloaded names are excluded (same reason as `fn_overloaded`).
    fn_returns_collection: std::collections::HashSet<String>,
    /// Must-use bookkeeping: free fns / (struct, method) pairs declared with a non-void
    /// (`nonvoid_*`) or void (`void_*`) return type. A bare non-tail call statement is an
    /// error only when every declaration of the name is non-void.
    nonvoid_fns: std::collections::HashSet<String>,
    void_fns: std::collections::HashSet<String>,
    nonvoid_methods: std::collections::HashSet<(String, String)>,
    void_methods: std::collections::HashSet<(String, String)>,
    /// Free function names declared `throws`.
    fn_throws: std::collections::HashSet<String>,
    /// Free function name -> declared optional return type (`T?`).
    fn_returns_optional: HashMap<String, Type>,
    /// (struct/ext name, method name) -> declared `throws`.
    method_throws: std::collections::HashSet<(String, String)>,
    /// (struct/ext name, method name) -> declared optional return type (`T?`).
    method_returns_optional: HashMap<(String, String), Type>,
    /// Names last bound by a `let`/`var` to a `task` / `task(dur)` expression (a task handle).
    /// Name-based and unscoped (a rebinding to anything else clears it): only used for the
    /// `try h.wait else <value>` diagnostic, where a stale entry just means a missed warning.
    task_handle_vars: std::collections::HashSet<String>,
    /// Field names of the struct whose inits/methods are being checked (empty outside one).
    /// A bare name that resolves only to a *global* binding but is also a field of the
    /// enclosing struct is the field (implicit `self`), not that global.
    current_struct_fields: std::collections::HashSet<String>,
    /// Inside a declaration with qualifier parameters (`struct Board<'elem>`): checks that depend
    /// on the still-unresolved qualifier are deferred to the specialised copies.
    in_qual_generic_decl: bool,
    /// Name of the struct whose inits/methods are being checked (`None` outside one).
    current_struct: Option<String>,
    /// Position of the call that is the whole of the expression statement being checked: its
    /// result is discarded (`xs.pop()` on its own line), which is what exempts it from the
    /// optional-of-an-optional rule below.
    discarded_stmt_call: Option<(usize, usize)>,
    /// Names of every user struct and enum — what makes a `mut T` parameter a lent `&mut T`
    /// (mirrors `Transpiler::is_lent_param`'s `all_struct_types` / `all_enum_types`).
    user_types: std::collections::HashSet<String>,
    /// Top-level struct/enum name -> whether it is marked `@api` (see `api.rs`'s exposure lint).
    api_types: HashMap<String, bool>,
    /// Declared traits and per-type `as` conformances — for `check_trait_downcast`.
    type_traits: crate::downcast::TypeTraits,
    /// (struct name, method name) -> the parameter list of every overload, for
    /// `check_same_object_lend`.
    struct_methods: HashMap<(String, String), Vec<Vec<Param>>>,
    /// Struct name -> its fields' declared types, for resolving `a.b.c` receiver chains.
    struct_field_types: HashMap<String, Vec<(String, Type)>>,
    /// First `transient` field of each struct that has one (emitted as a `Cell`/`RefCell`: no `Hash`).
    struct_transient_field: HashMap<String, String>,
    /// enum name -> (variant name, payload types), for `unhashable_reason`.
    enum_variant_types: HashMap<String, Vec<(String, Vec<Type>)>>,
    /// Enum name -> its variant names in declaration order, collected once up
    /// front (mirrors `kernel_decls`) for `check_enum_match_exhaustiveness`. A
    /// `native` enum (body is `native`, see `EnumDecl::is_native`) parses with
    /// an empty `variants` list — its true variant set isn't visible to this
    /// checker, so it registers empty here too, which naturally disables the
    /// check for it (an empty variant list can never have a "missing" one)
    /// rather than needing a separate skip condition.
    enums: HashMap<String, Vec<String>>,
    /// Struct name -> ordered `(param name, is-committed-'owned)` pairs for that
    /// struct's constructor, used by the use-after-move check
    /// (`check_move_read`/`owned_target_for_arg`) — see that section's header
    /// comment for why *only* constructor calls (never a plain function call)
    /// are a move source. Reuses the same "committed `'owned`" predicate
    /// `Param.owned` uses (`Type::Qualified(_, OwnerQual::Owned)` exactly, never
    /// `'new`). Sourced from the struct's own single `init(...)` when it has
    /// exactly one (mirroring `kernel_init_field_for_param`'s
    /// `decl.inits.first()` precedent), or from its field declarations in
    /// declaration order when it has no explicit `init` at all (the implicit,
    /// fully-positional constructor). A struct with more than one `init`
    /// overload is skipped entirely — matching which overload a given call
    /// resolves to needs real overload resolution this checker doesn't have;
    /// no move-check for that struct's constructor calls at all, rather than
    /// risk a false positive/negative from guessing.
    struct_ctor_owned: HashMap<String, Vec<(String, bool)>>,
    /// Use-after-move tracking for committed-`'owned` local variables
    /// (`check_move_read`/`record_move`). One frame per scope, pushed/popped in
    /// lockstep with `scopes` (see `push_scope`/`pop_scope`) — deliberately
    /// scoped to "straight-line code within the same block" only: a nested block
    /// (an `if`/`while`/`for`/... body, opened via `check_block`) gets its own
    /// fresh, empty frame, so a move recorded before the nested block isn't
    /// visible inside it, and a move recorded inside the nested block is
    /// forgotten once it's popped back out. That's a real, documented gap for
    /// conditional/loop control flow (a move down one `if` branch followed by a
    /// reuse after the `if`, or a reuse on a second loop iteration, is not
    /// caught) — full flow-sensitive analysis (tracking per-branch, merging at
    /// join points) is out of scope for this first version; see
    /// `check_move_read`'s doc for the concrete cases this does and doesn't
    /// catch. This mirrors how `open_with_names` and the `scopes` stack
    /// themselves are already block-structured, just narrower (top-frame-only
    /// lookup, not `lookup`'s walk-every-enclosing-scope).
    moved: Vec<HashMap<String, (usize, usize)>>,
    /// When `true`, every check EXCEPT `check_kernel_dispatch_qualifier` is silenced
    /// (the tree is still walked, to keep scope/binding tracking correct, but no
    /// other error is pushed). See `check_kernel_dispatch_only`'s doc for why this
    /// exists.
    kernel_dispatch_only: bool,
    /// `'static` provenance gate (docs/qualifiers.md's `'static` section): `true` while checking a
    /// top-level `let` (`check_item`'s `Item::Let` arm never touches this field, so it
    /// keeps whatever value `check_fn` last restored it to — see that field's own
    /// default below) or the body of `fn main()`. `false` everywhere else. A
    /// `T'static NAME = Ctor(...)` constructor-call initializer is only legal while
    /// this is `true` — see `check_let_stmt`'s use of it. Saved/restored around each
    /// `check_fn` call so a nested `fn` (via `Stmt::Fn`) doesn't inherit `main`'s
    /// authorization.
    in_authorized_static_site: bool,
    /// Declared return type of the enclosing fn/method; `None` at top level and inside
    /// closures (which must not inherit it). Used by `return .X` variant checking.
    current_return_ty: Option<Type>,
    /// Statement-nesting recursion-depth counter — incremented on every `check_stmt`
    /// entry, decremented on exit. The parser already bounds nested-block depth
    /// (`parser::MAX_EXPR_DEPTH`, see `tests_recursion_depth::block_nesting_is_bounded`),
    /// but that's a single line of defense; this mirrors the same bound here so the
    /// checker can never stack-overflow on its own, independently of the parser (e.g.
    /// if a future caller ever feeds it a hand-built or otherwise-sourced AST).
    depth: usize,
}

/// Mirrors `parser::MAX_EXPR_DEPTH` — see that constant's doc comment for the
/// stack-budget rationale (~15 frames per level, 200 levels safely fits the 256 MB
/// thread stack `main.rs` spawns).
const MAX_CHECK_DEPTH: usize = 200;

impl Checker {
    fn new() -> Self {
        Checker {
            errors: Vec::new(), warnings: Vec::new(), scopes: vec![HashMap::new()],
            open_with_names: std::collections::HashSet::new(),
            fn_var_params: HashMap::new(),
            method_mutating: HashMap::new(),
            kernel_decls: HashMap::new(),
            enums: HashMap::new(),
            fn_returns_resident: HashMap::new(),
            fn_gpu_arg_params: HashMap::new(),
            fn_returns_resident_tuple: HashMap::new(),
            fn_param_types: HashMap::new(),
            fn_param_mut: HashMap::new(),
            generic_names: std::collections::HashSet::new(),
            imported_types: std::collections::HashSet::new(),
            imported_fns: HashMap::new(),
            imported_methods: HashMap::new(),
            fn_arity: HashMap::new(),
            fn_overloaded: std::collections::HashSet::new(),
            fn_returns_collection: std::collections::HashSet::new(),
            nonvoid_fns: std::collections::HashSet::new(),
            void_fns: std::collections::HashSet::new(),
            nonvoid_methods: std::collections::HashSet::new(),
            void_methods: std::collections::HashSet::new(),
            fn_throws: std::collections::HashSet::new(),
            fn_returns_optional: HashMap::new(),
            method_throws: std::collections::HashSet::new(),
            method_returns_optional: HashMap::new(),
            task_handle_vars: std::collections::HashSet::new(),
            current_struct_fields: std::collections::HashSet::new(),
            in_qual_generic_decl: false,
            current_struct: None,
            discarded_stmt_call: None,
            user_types: std::collections::HashSet::new(),
            api_types: HashMap::new(),
            type_traits: crate::downcast::TypeTraits::default(),
            struct_methods: HashMap::new(),
            struct_field_types: HashMap::new(),
            struct_transient_field: HashMap::new(),
            enum_variant_types: HashMap::new(),
            struct_ctor_owned: HashMap::new(),
            moved: vec![HashMap::new()],
            kernel_dispatch_only: false,
            // Top-level `let`s are checked directly from `check_item`, never through
            // `check_fn` — this default is what makes them authorized without either
            // arm needing to set it explicitly.
            in_authorized_static_site: true,
            current_return_ty: None,
            depth: 0,
        }
    }

    // ── Scope helpers ─────────────────────────────────────────────────────────

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
        // Kept in lockstep with `scopes` — see `moved`'s own doc comment for why
        // a nested block starts with a fresh, empty move-frame instead of
        // inheriting (or writing back to) its parent's.
        self.moved.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
        self.moved.pop();
    }

    fn define(&mut self, name: &str, kind: BindingKind) {
        self.define_typed(name, kind, None);
    }

    /// Defines a binding introduced by the language rather than by a user-written
    /// declaration (loop/comprehension/query variable, pattern binding): always `Let`,
    /// flagged `implicit` so the parameter-passing hierarchy check leaves it alone.
    fn define_implicit(&mut self, name: &str) {
        self.define_typed(name, BindingKind::Let, None);
        if let Some(b) = self.scopes.last_mut().and_then(|sc| sc.get_mut(name)) {
            b.implicit = true;
        }
    }

    fn define_typed(&mut self, name: &str, kind: BindingKind, ty: Option<Type>) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string(), Binding {
                kind, ty, resident_from_field: false, kernel_type: None, ctor_type: None,
                builtin_collection: false, content_mutable: true, implicit: false,
            });
        }
    }

    /// Defines a function/method/closure parameter, tracking built-in-collection
    /// content-mutability (see `Binding::builtin_collection`). A variadic parameter's
    /// declared type is its *element* type, so it is never tracked as a collection.
    fn define_param(&mut self, p: &Param) {
        self.define_typed(&p.name, param_binding(p), p.ty.clone());
        let builtin_collection = !p.variadic && p.ty.as_ref().is_some_and(is_builtin_collection_type);
        let content_mutable = param_content_mutable(p);
        if let Some(b) = self.scopes.last_mut().and_then(|s| s.get_mut(&p.name)) {
            b.builtin_collection = builtin_collection;
            b.content_mutable = content_mutable;
        }
    }

    fn define_let(&mut self, name: &str, kind: BindingKind, var_mut: bool, ty: Option<Type>, value: Option<&Expr>) {
        if value.is_some_and(|v| matches!(v.kind, ExprKind::Task(_) | ExprKind::TaskWithTimeout(..))) {
            self.task_handle_vars.insert(name.to_string());
        } else {
            self.task_handle_vars.remove(name);
        }
        let builtin_collection = match &ty {
            Some(t) => is_builtin_collection_type(t),
            None => value.is_some_and(|v| self.is_collection_valued_expr(v)),
        };
        let content_mutable = match kind {
            // Write-once `lazy` bindings aren't part of the var/mut model — never flag.
            BindingKind::Lazy => true,
            // The `mut` keyword always requests content mutation. The parser also wraps an
            // explicit type in `Type::Mut`, but hand-built (desugared) `LetStmt`s don't.
            BindingKind::Mut => true,
            _ => crate::ast::binding_grants_mut(&kind, var_mut, ty.as_ref()),
        };
        // `let k = SomeKernel(...)` — track which kernel type `k` is an instance of,
        // so a later unannotated read of one of its fields can be recognized too.
        let kernel_type = value.and_then(|v| match &v.kind {
            ExprKind::Call(callee, _) => match &callee.kind {
                ExprKind::Var(n) if self.kernel_decls.contains_key(n.as_str()) => Some(n.clone()),
                _ => None,
            },
            _ => None,
        });

        let ctor_type = if ty.is_none() {
            value.and_then(|v| match &v.kind {
                ExprKind::Call(callee, _) => match &callee.kind {
                    ExprKind::Var(n) if self.struct_field_types.contains_key(n.as_str())
                        || (self.imported_types.contains(n.as_str()) && !self.imported_fns.contains_key(n.as_str())
                            && !self.enums.contains_key(n.as_str())) => Some(n.clone()),
                    _ => None,
                },
                _ => None,
            })
        } else { None };

        let (resident_from_field, ty) = if ty.as_ref().map(|t| t.gpu_resident_qual().is_some()).unwrap_or(false) {
            // Explicit `'kernel'unified`/`'kernel'global` annotation — resident if sourced
            // from a bare kernel-field read (same-scope case) or a call to a function
            // whose own return type is resident (interprocedural case, `let fc =
            // linear_gpu(...)` — docs/scoped-access-blocks.md).
            let resident = matches!(value, Some(e) if is_kernel_field_read(e) || self.is_resident_call(e));
            (resident, ty)
        } else if ty.is_none() {
            // No annotation at all — infer from `value`'s shape: a bare `k.field`
            // read where `k` is a tracked kernel instance and its declared field is
            // `'unified`/`'global` (device-side `GpuQual`, on the kernel struct decl).
            match self.infer_gpu_resident(value) {
                Some(inferred_ty) => (true, Some(inferred_ty)),
                None => (false, ty),
            }
        } else {
            (false, ty)
        };

        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string(), Binding {
                kind, ty, resident_from_field, kernel_type, ctor_type, builtin_collection, content_mutable,
                implicit: false,
            });
        }
    }

    /// If `value` is `k.field` where `k` is bound to a known kernel type and that
    /// kernel's `field` is declared `'unified`/`'global` (`GpuQual`), returns the
    /// equivalent host-context `Type::Qualified(_, OwnerQual::GpuUnified|GpuGlobal)` —
    /// the same type an explicit `'kernel'unified`/`'kernel'global` annotation would give.
    /// Also recognizes a call to a function whose own declared return type is
    /// already resident (`let fc = linear_gpu(...)`, no annotation) — the
    /// interprocedural counterpart to the same-scope field-read case, same rationale.
    fn infer_gpu_resident(&self, value: Option<&Expr>) -> Option<Type> {
        let value = value?;
        if let ExprKind::Call(callee, _) = &value.kind {
            if let ExprKind::Var(fn_name) = &callee.kind {
                if let Some(ret_ty) = self.fn_returns_resident.get(fn_name) {
                    return Some(ret_ty.clone());
                }
            }
        }
        let ExprKind::Field(obj, field) = &value.kind else { return None };
        let ExprKind::Var(kvar) = &obj.kind else { return None };
        let kernel_type = self.lookup(kvar)?.kernel_type.as_ref()?;
        let decl = self.kernel_decls.get(kernel_type)?;
        let field_decl = decl.fields.iter().find(|f| &f.name == field)?;
        let qual = match field_decl.qual {
            GpuQual::Unified => OwnerQual::GpuUnified,
            GpuQual::Global => OwnerQual::GpuGlobal,
            _ => return None,
        };
        Some(Type::Qualified(Box::new(field_decl.ty.clone()), qual))
    }

    /// Is `expr` a call to a function whose declared return type is already
    /// GPU-resident (`self.fn_returns_resident`)? See `infer_gpu_resident`'s doc for
    /// why this and `is_kernel_field_read` are the two initializer shapes that make a
    /// `'kernel'unified`/`'kernel'global`-annotated `let` actually opaque outside `with`.
    fn is_resident_call(&self, expr: &Expr) -> bool {
        matches!(&expr.kind, ExprKind::Call(callee, _)
            if matches!(&callee.kind, ExprKind::Var(n) if self.fn_returns_resident.contains_key(n)))
    }

    /// `n as A` where `n` is statically a trait object (a variable/parameter annotated with a
    /// bare trait) is a checked downcast (docs/book.md, "Downcasting a trait object"): `A` must be
    /// a struct/enum that implements the trait, otherwise the cast could never succeed. Sources
    /// whose static type isn't recorded here (calls, fields, indexing) are left to the backends.
    fn check_trait_downcast(&mut self, source: &Expr, target: &Type, line: usize, col: usize) {
        use crate::downcast::{cast_target_name, trait_object_source, TraitHandle};
        let ExprKind::Var(v) = &source.kind else { return };
        let Some(src_ty) = self.lookup(v).and_then(|b| b.ty.clone()) else { return };
        let tt = &self.type_traits;
        let Some((tr, handle)) = trait_object_source(&src_ty, &|n| tt.is_trait(n)) else { return };
        let Some(target_name) = cast_target_name(target) else { return };
        if !tt.is_concrete(target_name) { return; }
        if !tt.implements(target_name, &tr) {
            self.errors.push(CheckError::at(
                format!("cannot downcast `{v}` (a `{tr}`) to `{target_name}`: `{target_name}` does not implement `{tr}`, so the cast could never succeed"),
                line, col,
            ));
        } else if handle == TraitHandle::Unsupported {
            self.errors.push(CheckError::at(
                format!("cannot downcast `{v}`: a `{tr}` held behind this qualifier cannot be downcast (only a plain, `'shared` or `'actor` trait object can)"),
                line, col,
            ));
        }
    }

    fn lookup(&self, name: &str) -> Option<&Binding> {
        for scope in self.scopes.iter().rev() {
            if let Some(b) = scope.get(name) { return Some(b); }
        }
        None
    }

    // ── Signature collection (pre-pass) ───────────────────────────────────────
    // Signature-only lookup for the `with` mutation scan — never opens a callee's
    // body, matching how `def`/`req` legality is already resolved without reading
    // the called method's body.

    fn collect_imported(&mut self, program: &Program, imported: &[Item]) {
        let mut local = Checker::new();
        local.collect_signatures(program);
        fn sig(ps: &[Param]) -> Option<Vec<(String, Option<Type>)>> {
            if ps.iter().any(|p| p.variadic) { return None; }
            Some(ps.iter().map(|p| (p.name.clone(), p.ty.clone())).collect())
        }
        for it in imported {
            match it {
                Item::Fn(f) => {
                    self.generic_names.extend(f.type_params.iter().cloned());
                    let dup = self.imported_fns.contains_key(&f.name);
                    self.imported_fns.insert(f.name.clone(), if dup { None } else { sig(&f.params) });
                }
                Item::Struct(s) => {
                    self.generic_names.extend(s.type_params.iter().cloned());
                    self.imported_types.insert(s.name.clone());
                    for m in &s.methods {
                        self.generic_names.extend(m.type_params.iter().cloned());
                        let key = (s.name.clone(), m.name.clone());
                        let dup = self.imported_methods.contains_key(&key);
                        self.imported_methods.insert(key, if dup { None } else { sig(&m.params) });
                    }
                }
                Item::Enum(e) => { self.imported_types.insert(e.name.clone()); }
                // `ext T:` methods are overloads of `T`'s own (possibly in another file).
                Item::Ext(e) => {
                    for m in &e.methods {
                        self.generic_names.extend(m.type_params.iter().cloned());
                        let key = (e.type_name.clone(), m.name.clone());
                        let dup = self.imported_methods.contains_key(&key);
                        self.imported_methods.insert(key, if dup { None } else { sig(&m.params) });
                    }
                }
                _ => {}
            }
        }
        // A local `ext T:` method named like an imported one is an overload the argument
        // check can't pick by name alone.
        for it in &program.items {
            if let Item::Ext(e) = it {
                for m in &e.methods {
                    if let Some(v) = self.imported_methods.get_mut(&(e.type_name.clone(), m.name.clone())) { *v = None; }
                }
            }
        }
        // A name the entry file declares itself always wins over an imported one.
        for n in local.user_types.iter().chain(local.fn_arity.keys()) {
            self.imported_types.remove(n);
        }
        self.check_cross_file_overload_conflicts(program, imported);
        self.check_cross_file_method_conflicts(program, imported);
        // Same-named fns in the entry file and an imported file are overloads
        // (resolved by parameter type, like same-file ones): the call-argument
        // check can't pick the callee by name alone, so skip it for that name.
        for n in local.fn_arity.keys() {
            if self.imported_fns.remove(n).is_some() { self.fn_overloaded.insert(n.clone()); }
        }
        self.imported_methods.retain(|(s, _), _| !local.user_types.contains(s));
    }

    /// Overloads of one free function declared in different files must stay unambiguous, exactly
    /// like same-file ones: two declarations that both match some call (same parameter types, or
    /// a default parameter that makes a shorter call match both) are an error, never a silent
    /// pick of one file's version. Reported at the entry file's declaration when it is one of
    /// the pair, else at the first `use` line.
    fn check_cross_file_overload_conflicts(&mut self, program: &Program, imported: &[Item]) {
        fn fns<'a>(items: &'a [Item], out: &mut Vec<&'a FnDecl>) {
            for it in items {
                match it {
                    Item::Fn(f) if f.qualifier.is_none() && !f.is_native => out.push(f),
                    Item::Mod(m) => fns(&m.items, out),
                    _ => {}
                }
            }
        }
        let mut local = Vec::new();
        fns(&program.items, &mut local);
        let mut imp = Vec::new();
        fns(imported, &mut imp);
        let first_use = program.items.iter().find_map(|i| match i { Item::Use(u) => Some(u.line), _ => None }).unwrap_or(1);
        let fmt = |f: &FnDecl| format!("{}({})", f.name, f.params.iter().map(|p| {
            let ty = p.ty.as_ref().map(crate::transpiler::helpers::mangle_type_name).unwrap_or_else(|| "_".into());
            if p.default.is_some() { format!("{ty}=default") } else { ty }
        }).collect::<Vec<_>>().join(", "));
        for (i, b) in imp.iter().enumerate() {
            let others = local.iter().map(|f| (*f, true)).chain(imp[..i].iter().map(|f| (*f, false)));
            for (a, is_local) in others {
                if a.name != b.name { continue; }
                // The very same signature in two files is a redefinition, not an overload: it is
                // not an error (a project that duplicates a small helper keeps building); `run`
                // and `build` both keep the first declaration in load order.
                if fmt(a) == fmt(b) { continue; }
                let Some(n) = crate::transpiler::helpers::overloads_conflict(a, b) else { continue };
                let (line, col) = if is_local { (a.line, a.col) } else { (first_use, 0) };
                self.errors.push(CheckError::at(format!(
                    "ambiguous overload for '{}' across files — '{}' and '{}' both match a call with {} argument(s)",
                    a.name, fmt(a), fmt(b), n,
                ), line, col));
            }
        }
    }

    /// Method counterpart of `check_cross_file_overload_conflicts`: `T`'s methods declared in
    /// `T`'s own `struct` and in `ext T:` blocks of different files must not be ambiguous.
    fn check_cross_file_method_conflicts(&mut self, program: &Program, imported: &[Item]) {
        fn methods<'a>(items: &'a [Item], out: &mut Vec<(&'a str, &'a FnDecl)>) {
            for it in items {
                match it {
                    Item::Struct(s) => out.extend(s.methods.iter().map(|m| (s.name.as_str(), m))),
                    Item::Ext(e) => out.extend(e.methods.iter().map(|m| (e.type_name.as_str(), m))),
                    Item::Mod(m) => methods(&m.items, out),
                    _ => {}
                }
            }
        }
        let sig = |f: &FnDecl| f.params.iter().map(|p| {
            let ty = p.ty.as_ref().map(crate::transpiler::helpers::mangle_type_name).unwrap_or_else(|| "_".into());
            if p.default.is_some() { format!("{ty}=default") } else { ty }
        }).collect::<Vec<_>>();
        let mut local = Vec::new();
        methods(&program.items, &mut local);
        let mut imp = Vec::new();
        methods(imported, &mut imp);
        let first_use = program.items.iter().find_map(|i| match i { Item::Use(u) => Some(u.line), _ => None }).unwrap_or(1);
        for (i, (bt, b)) in imp.iter().enumerate() {
            let others = local.iter().map(|x| (*x, true)).chain(imp[..i].iter().map(|x| (*x, false)));
            for ((at, a), is_local) in others {
                if at != *bt || a.name != b.name { continue; }
                // Same signature in two files: a redefinition, not an error (see above).
                if sig(a) == sig(b) { continue; }
                let Some(n) = crate::transpiler::helpers::overloads_conflict(a, b) else { continue };
                let (line, col) = if is_local { (a.line, a.col) } else { (first_use, 0) };
                self.errors.push(CheckError::at(format!(
                    "ambiguous overload for method '{}::{}' across files — both match a call with {} argument(s)",
                    at, a.name, n,
                ), line, col));
            }
        }
    }

    fn collect_signatures(&mut self, program: &Program) {
        self.type_traits = crate::downcast::TypeTraits::collect(&program.items);
        for item in &program.items { self.collect_item_signatures(item); }
    }

    fn collect_item_signatures(&mut self, item: &Item) {
        match item {
            Item::Fn(f)     => self.collect_fn_signature(f),
            Item::Struct(s) => { self.note_api_type(&s.name, &s.attrs); self.collect_struct_signature(s) }
            Item::Kernel(k) => { self.kernel_decls.insert(k.name.clone(), k.clone()); }
            Item::Enum(e)   => { self.note_api_type(&e.name, &e.attrs); self.user_types.insert(e.name.clone()); self.enums.insert(e.name.clone(), e.variants.iter().map(|v| v.name.clone()).collect()); self.enum_variant_types.insert(e.name.clone(), e.variants.iter().map(|v| (v.name.clone(), v.fields.iter().map(|f| f.ty.clone()).collect())).collect()); }
            Item::Mod(m)    => { for i in &m.items { self.collect_item_signatures(i); } }
            // `ext T:` methods are overloads of `T`'s own methods.
            Item::Ext(e)    => {
                for m in &e.methods {
                    let key = (e.type_name.clone(), m.name.clone());
                    if m.throws {
                        self.method_throws.insert(key.clone());
                    }
                    if let Some(rt) = &m.return_ty {
                        if matches!(Self::strip_qualifiers(rt.without_mut()), Type::Optional(_)) {
                            self.method_returns_optional.insert(key.clone(), rt.clone());
                        }
                    }
                    self.struct_methods.entry((e.type_name.clone(), m.name.clone())).or_default().push(m.params.clone());
                }
            }
            Item::Stmt(s)   => self.collect_stmt_signatures(s),
            _ => {}
        }
    }

    fn collect_stmt_signatures(&mut self, stmt: &Stmt) {
        // Local (nested) fn/struct declarations are visible to `with` blocks in the
        // same or later scopes, so their signatures are worth collecting too.
        match stmt {
            Stmt::Fn(f)     => self.collect_fn_signature(f),
            Stmt::Struct(s) => self.collect_struct_signature(s),
            Stmt::Enum(e)   => { self.user_types.insert(e.name.clone()); self.enums.insert(e.name.clone(), e.variants.iter().map(|v| v.name.clone()).collect()); }
            Stmt::Mod(m)    => { for i in &m.items { self.collect_item_signatures(i); } }
            Stmt::If(s)     => { for (_, b) in &s.branches { for st in b { self.collect_stmt_signatures(st); } } if let Some(b) = &s.else_body { for st in b { self.collect_stmt_signatures(st); } } }
            Stmt::While(s)  => { for st in &s.body { self.collect_stmt_signatures(st); } }
            Stmt::For(s)    => { for st in &s.body { self.collect_stmt_signatures(st); } }
            Stmt::Loop(s)   => { for st in &s.body { self.collect_stmt_signatures(st); } }
            Stmt::DoWhile(s) => { for st in &s.body { self.collect_stmt_signatures(st); } }
            Stmt::Try(s)    => { for st in &s.body { self.collect_stmt_signatures(st); } for c in &s.catch_clauses { for st in &c.body { self.collect_stmt_signatures(st); } } }
            Stmt::Guard(s)  => { for st in &s.else_body { self.collect_stmt_signatures(st); } }
            Stmt::Defer(b)  => { for st in b { self.collect_stmt_signatures(st); } }
            Stmt::With(s)   => { for st in &s.body { self.collect_stmt_signatures(st); } }
            _ => {}
        }
    }

    /// `true` when a call to `f` yields a value that a bare statement would discard.
    fn returns_value(f: &FnDecl) -> bool {
        !f.is_native && !f.task && !f.stream
            && matches!(&f.return_ty, Some(t) if !matches!(t, Type::Void | Type::Never))
    }

    fn collect_fn_signature(&mut self, f: &FnDecl) {
        if Self::returns_value(f) { self.nonvoid_fns.insert(f.name.clone()); } else { self.void_fns.insert(f.name.clone()); }
        if f.throws {
            self.fn_throws.insert(f.name.clone());
        }
        if let Some(rt) = &f.return_ty {
            if matches!(Self::strip_qualifiers(rt.without_mut()), Type::Optional(_)) {
                self.fn_returns_optional.insert(f.name.clone(), rt.clone());
            }
        }
        let var_flags: Vec<bool> = f.params.iter().map(|p| p.rebindable).collect();
        self.fn_var_params.insert(f.name.clone(), var_flags);
        self.fn_param_types.insert(f.name.clone(), f.params.iter().map(|p| p.ty.clone()).collect());
        self.fn_param_mut.insert(f.name.clone(), f.params.iter().map(|p| (p.mutable, p.rebindable)).collect());
        self.generic_names.extend(f.type_params.iter().cloned());
        {
            let mut param_names = Vec::new();
            let mut has_default = Vec::new();
            let mut variadic = None;
            for p in &f.params {
                if p.variadic {
                    variadic = Some(p.name.clone());
                } else {
                    param_names.push(p.name.clone());
                    has_default.push(p.default.is_some());
                }
            }
            let arity = FnArity { param_names, has_default, variadic };
            if self.fn_arity.insert(f.name.clone(), arity).is_some() {
                self.fn_overloaded.insert(f.name.clone());
                self.fn_returns_collection.remove(&f.name);
            }
        }
        if !self.fn_overloaded.contains(&f.name)
            && f.return_ty.as_ref().is_some_and(|t| is_builtin_collection_type(t) && !t.grants_mut())
        {
            self.fn_returns_collection.insert(f.name.clone());
        }
        if let Some(rt) = &f.return_ty {
            if rt.gpu_resident_qual().is_some() {
                self.fn_returns_resident.insert(f.name.clone(), rt.clone());
            } else if let Type::Tuple(elems) = rt {
                let flags: Vec<bool> = elems.iter().map(|t| t.gpu_resident_qual().is_some()).collect();
                if flags.iter().any(|b| *b) {
                    self.fn_returns_resident_tuple.insert(f.name.clone(), flags);
                }
            }
        }
        for stmt in &f.body { self.collect_stmt_signatures(stmt); }
    }

    fn collect_struct_signature(&mut self, s: &StructDecl) {
        self.user_types.insert(s.name.clone());
        self.generic_names.extend(s.type_params.iter().cloned());
        for m in &s.methods { self.generic_names.extend(m.type_params.iter().cloned()); }
        self.struct_field_types.insert(s.name.clone(), s.fields.iter().map(|f| (f.name.clone(), f.ty.clone())).collect());
        if let Some(f) = s.fields.iter().find(|f| f.transient) {
            self.struct_transient_field.insert(s.name.clone(), f.name.clone());
        }
        for m in &s.methods {
            let key = (s.name.clone(), m.name.clone());
            if Self::returns_value(m) { self.nonvoid_methods.insert(key.clone()); } else { self.void_methods.insert(key.clone()); }
            if m.throws {
                self.method_throws.insert(key.clone());
            }
            if let Some(rt) = &m.return_ty {
                if matches!(Self::strip_qualifiers(rt.without_mut()), Type::Optional(_)) {
                    self.method_returns_optional.insert(key.clone(), rt.clone());
                }
            }
            self.method_mutating.insert((s.name.clone(), m.name.clone()), m.mutating);
            self.struct_methods.entry((s.name.clone(), m.name.clone())).or_default().push(m.params.clone());
        }
        // See `struct_ctor_owned`'s doc: exactly one explicit `init` -> use its
        // params; no explicit `init` -> the implicit constructor matches fields
        // positionally; more than one `init` (overloaded) -> ambiguous, skip.
        if s.inits.len() == 1 {
            let init = &s.inits[0];
            let owned: Vec<(String, bool)> = init.params.iter()
                .map(|p| (p.name.clone(), matches!(p.ty, Some(Type::Qualified(_, OwnerQual::Owned)))))
                .collect();
            self.struct_ctor_owned.insert(s.name.clone(), owned);
        } else if s.inits.is_empty() {
            let owned: Vec<(String, bool)> = s.fields.iter()
                .map(|f| (f.name.clone(), matches!(f.ty, Type::Qualified(_, OwnerQual::Owned))))
                .collect();
            self.struct_ctor_owned.insert(s.name.clone(), owned);
        }
    }

    // ── GPU-resident parameter scan (second pass) ─────────────────────────────
    // Depends on `kernel_decls` being fully populated by the pass above, so it
    // can't be folded into `collect_signatures` itself — a function may be
    // declared before the kernel type it constructs.

    /// A parameter becomes `BoringKernelArg`-dual-typed (see docs/scoped-access-blocks.md,
    /// "Kernel Constructor Interaction") when it's used *exclusively*, everywhere in
    /// its function's body, as a bare argument at a position that either (a) is a raw
    /// kernel constructor's `'unified`/`'global` array-field init position, or (b) is
    /// another Boring function whose own corresponding parameter *already* qualifies —
    /// transitively, any number of call-graph hops deep (`wrap_scale(x, n)` forwarding
    /// into `scale(x, n)` forwarding into a raw `ScaleKernel(x, n)` construction, say).
    /// Any other use anywhere (indexing, `.length`, arithmetic, a disqualifying call
    /// position, ...) disqualifies it for that parameter — no regression, just no
    /// speedup for that one parameter.
    ///
    /// Because qualification of a parameter can depend on a *callee's* qualification
    /// (computed from the same analysis), this can't be a single top-to-bottom walk —
    /// it's a fixed point over the whole program's functions: repeat full passes,
    /// each pass re-deriving every function's flags from the previous pass's known
    /// flags, until a full pass changes nothing. Each pass only ever flips a flag
    /// `false -> true` (a use only *gains* a qualifying classification as a callee's
    /// own flags fill in — see `scan_var_call_arg_uses`'s "any use that isn't
    /// qualifying disqualifies" rule), so this is a monotone dataflow problem over a
    /// finite lattice and is guaranteed to converge — a pure recursive/mutual-recursion
    /// cycle with no base case ever reaching a real kernel constructor simply never
    /// flips anything and converges immediately, qualifying nothing (correct: there's
    /// no actual kernel underneath to be resident from). File order doesn't matter —
    /// all functions in the program are gathered up front, so a callee defined *after*
    /// its caller in source is visible to every pass just like one defined before.
    fn collect_gpu_arg_params(&mut self, program: &Program) {
        let mut all_fns: Vec<&FnDecl> = Vec::new();
        for item in &program.items { Self::gather_fns_item(item, &mut all_fns); }
        let mut struct_decls: HashMap<&str, &StructDecl> = HashMap::new();
        fn gather_structs<'a>(item: &'a Item, out: &mut HashMap<&'a str, &'a StructDecl>) {
            match item {
                Item::Struct(s) => { out.insert(s.name.as_str(), s); }
                Item::Mod(m) => { for i in &m.items { gather_structs(i, out); } }
                _ => {}
            }
        }
        for item in &program.items { gather_structs(item, &mut struct_decls); }

        let mut flags_by_fn: HashMap<&str, Vec<bool>> = all_fns.iter()
            .map(|f| (f.name.as_str(), vec![false; f.params.len()]))
            .collect();

        // Defensive bound on passes: monotonicity over a lattice of this total size
        // guarantees convergence in at most (total param slots + 1) passes, so this
        // cap is never actually hit — it only guards against a future logic error
        // turning this into an infinite loop.
        let max_passes = all_fns.iter().map(|f| f.params.len()).sum::<usize>() + 2;

        for _ in 0..max_passes {
            let mut changed = false;
            for f in &all_fns {
                let mut new_flags = vec![false; f.params.len()];
                for (i, p) in f.params.iter().enumerate() {
                    let explicitly_resident = p.ty.as_ref().is_some_and(|ty| {
                        matches!(ty.without_mut(), Type::Qualified(inner, OwnerQual::GpuGlobal | OwnerQual::GpuUnified)
                            if matches!(inner.without_mut(), Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) | Type::LabeledArray(_, _)))
                    });
                    let kernel_decls = &self.kernel_decls;
                    let known = &flags_by_fn;
                    let mut classify = |fn_name: &str, arg_idx: usize, label: Option<&str>| -> bool {
                        if let Some(decl) = kernel_decls.get(fn_name) {
                            let Some(init) = decl.inits.first() else { return false };
                            let init_param = match label {
                                Some(l) => init.params.iter().find(|ip| ip.name == l),
                                None => init.params.get(arg_idx),
                            };
                            let Some(init_param) = init_param else { return false };
                            let Some(field_name) = kernel_init_field_for_param(decl, &init_param.name) else { return false };
                            let Some(field) = decl.fields.iter().find(|fd| fd.name == field_name) else { return false };
                            return matches!(field.qual, GpuQual::Unified | GpuQual::Global)
                                && matches!(field.ty, Type::Array(_) | Type::ArrayN(_, _));
                        }
                        if let Some(s) = struct_decls.get(fn_name) {
                            if s.inits.iter().all(|init| init.body.is_empty()) {
                                let field_ty = match label {
                                    Some(l) => s.fields.iter().find(|fd| fd.name == l).map(|fd| &fd.ty),
                                    None => s.fields.get(arg_idx).map(|fd| &fd.ty),
                                };
                                if let Some(ty) = field_ty {
                                    return matches!(ty.without_mut(), Type::Qualified(inner, OwnerQual::GpuGlobal | OwnerQual::GpuUnified)
                                        if matches!(inner.without_mut(), Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) | Type::LabeledArray(_, _)));
                                }
                            }
                        }
                        let param_idx = match label {
                            Some(l) => all_fns.iter().find(|g| g.name == fn_name)
                                .and_then(|g| g.params.iter().position(|gp| gp.name == l)),
                            None => Some(arg_idx),
                        };
                        param_idx.and_then(|idx| known.get(fn_name).and_then(|flags| flags.get(idx).copied())).unwrap_or(false)
                    };
                    let is_array_like_param = p.ty.as_ref().is_some_and(|ty| {
                        let inner = match ty.without_mut() {
                            Type::Qualified(inner, OwnerQual::GpuGlobal | OwnerQual::GpuUnified) => inner.without_mut(),
                            other => other,
                        };
                        matches!(inner, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) | Type::LabeledArray(_, _))
                    });
                    let (_any, only_qualifying) = crate::ast::scan_var_call_arg_uses(&f.body, &p.name, &mut classify, is_array_like_param);
                    new_flags[i] = explicitly_resident || only_qualifying;
                }
                if flags_by_fn.get(f.name.as_str()) != Some(&new_flags) {
                    changed = true;
                    flags_by_fn.insert(f.name.as_str(), new_flags);
                }
            }
            if !changed { break; }
        }

        for (name, flags) in flags_by_fn {
            if flags.iter().any(|b| *b) {
                self.fn_gpu_arg_params.insert(name.to_string(), flags);
            }
        }
    }

    fn gather_fns_item<'a>(item: &'a Item, out: &mut Vec<&'a FnDecl>) {
        match item {
            Item::Fn(f)   => out.push(f),
            Item::Mod(m)  => { for i in &m.items { Self::gather_fns_item(i, out); } }
            Item::Stmt(s) => Self::gather_fns_stmt(s, out),
            _ => {}
        }
    }

    fn gather_fns_stmt<'a>(stmt: &'a Stmt, out: &mut Vec<&'a FnDecl>) {
        match stmt {
            Stmt::Fn(f)     => out.push(f),
            Stmt::Mod(m)    => { for i in &m.items { Self::gather_fns_item(i, out); } }
            Stmt::If(s)     => { for (_, b) in &s.branches { for st in b { Self::gather_fns_stmt(st, out); } } if let Some(b) = &s.else_body { for st in b { Self::gather_fns_stmt(st, out); } } }
            Stmt::While(s)  => { for st in &s.body { Self::gather_fns_stmt(st, out); } }
            Stmt::For(s)    => { for st in &s.body { Self::gather_fns_stmt(st, out); } }
            Stmt::Loop(s)   => { for st in &s.body { Self::gather_fns_stmt(st, out); } }
            Stmt::DoWhile(s) => { for st in &s.body { Self::gather_fns_stmt(st, out); } }
            Stmt::Try(s)    => { for st in &s.body { Self::gather_fns_stmt(st, out); } for c in &s.catch_clauses { for st in &c.body { Self::gather_fns_stmt(st, out); } } }
            Stmt::Guard(s)  => { for st in &s.else_body { Self::gather_fns_stmt(st, out); } }
            Stmt::Defer(b)  => { for st in b { Self::gather_fns_stmt(st, out); } }
            Stmt::With(s)   => { for st in &s.body { Self::gather_fns_stmt(st, out); } }
            _ => {}
        }
    }

    // ── Diagnostics ───────────────────────────────────────────────────────────

    /// `try h.wait else 0`: `.wait` on a task handle produces no value (unit), so a value
    /// default can never stand in for it — Rust can't type the two arms, and `boring run`
    /// would silently yield `nil` on success. Flag a literal non-`nil` default; use
    /// `try h.wait` as a statement, `try? h.wait`, or `try h.value else d` instead.
    fn check_try_else_wait_default(&mut self, e: &Expr, d: &Expr) {
        if !matches!(d.kind, ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Bool(_) | ExprKind::UnaryOp(..)) {
            return;
        }
        let ExprKind::Field(obj, f) = &e.kind else { return };
        if f != "wait" { return; }
        let is_task = match &obj.kind {
            ExprKind::Task(_) | ExprKind::TaskWithTimeout(..) => true,
            ExprKind::Var(v) => self.task_handle_vars.contains(v.as_str()),
            _ => false,
        };
        if is_task {
            self.error(
                "`try <task>.wait else <value>`: `.wait` yields no value (unit), so the default has nothing to replace; \
                 use `try? <task>.wait`, a `try:`/`catch:` block, or `try <task>.value else <value>`",
                e.line, e.col);
        }
    }

    fn error(&mut self, msg: impl Into<String>, line: usize, col: usize) {
        self.errors.push(CheckError::at(msg, line, col));
    }

    // No current check calls this yet -- `CheckResult::warnings` is already wired up
    // end-to-end (consumed and printed by `main::report_check_result`), so this is a
    // ready extension point for the next non-fatal check, not dead infrastructure.
    #[allow(dead_code)]
    fn warning(&mut self, msg: impl Into<String>, line: usize, col: usize) {
        self.warnings.push(CheckWarning::at(msg, line, col));
    }

    // ── Qualifier constraint: `mut 'shared` / `mut 'weak` ─────────────────────

    /// `var_mut` — see `LetStmt.var_mut`'s doc: `binding == Mut` (bare/`let
    /// mut`) always requests content-mutation; `binding == Var` only does with
    /// an explicit second `mut` (`var mut`). Pass `false` for a parameter,
    /// which has no `var_mut` concept of its own.
    fn requests_mut(binding: &BindingKind, var_mut: bool) -> bool {
        matches!(binding, BindingKind::Mut) || (matches!(binding, BindingKind::Var) && var_mut)
    }

    /// Single entry point for the three `mut`-on-a-binding constraints that are
    /// always invoked together, with the same arguments, at every real `let`
    /// call site (`check_let_stmt`, `check_let_destructure`'s per-binding
    /// loop) — `check_qualifier_constraint` (`mut 'shared` is always an
    /// error), `check_tuple_mut_constraint` (`mut` on a tuple), and
    /// `check_scalar_mut_constraint` (`mut` on a scalar). Each of the three
    /// still repeats its own `kernel_dispatch_only`/`requests_mut` guard
    /// internally (unchanged, to keep each independently callable and this
    /// refactor behavior-preserving) — this just removes the need for every
    /// call site to spell out all three calls by hand.
    fn check_mut_constraints(&mut self, binding: &BindingKind, var_mut: bool, ty: &Option<Type>, value: &Option<Expr>, line: usize, col: usize) {
        self.check_qualifier_constraint(binding, var_mut, ty, line, col);
        self.check_tuple_mut_constraint(binding, var_mut, ty, value, line, col);
        self.check_scalar_mut_constraint(binding, var_mut, ty, value, line, col);
        if let Some(ty) = ty {
            if !self.kernel_dispatch_only && Self::type_has_nested_scalar_mut(ty) {
                self.report_scalar_mut("element", line, col);
            }
        }
    }

    // ── Qualifier constraint: `mut` on a tuple-typed binding ───────────────────
    //
    // A tuple has no in-place mutation surface — no field-index assignment
    // (`t.0 = v`), no user-definable methods. `mut` on an owned tuple binding
    // (`mut (T1, T2) t = ...`) would therefore never unlock anything: unlike
    // `mut Counter c` (permits `c.inc()`), there is no operation that becomes
    // legal on `t` under `mut` that wasn't already legal under `let`. `var`
    // remains meaningful — it allows reassigning `t` to a whole new tuple.
    //
    // Checked both when the tuple type is explicit (`mut (T1, T2) t = ...`)
    // and when it's only inferred from a tuple-literal initializer
    // (`mut t = (1, 2)`) — the same constraint applies either way, so the
    // absence of a type annotation must not let it slip through.
    fn check_tuple_mut_constraint(&mut self, binding: &BindingKind, var_mut: bool, ty: &Option<Type>, value: &Option<Expr>, line: usize, col: usize) {
        if self.kernel_dispatch_only { return; }
        if !Self::requests_mut(binding, var_mut) { return; }
        // `mut` always wraps the parsed type in `Type::Mut` now (§1) — strip it
        // before inspecting the shape, same as `check_qualifier_constraint`.
        let is_tuple = match ty {
            Some(ty) => matches!(ty.without_mut(), Type::Tuple(_)),
            None => matches!(value, Some(v) if matches!(v.kind, ExprKind::Tuple(_))),
        };
        if is_tuple {
            self.error(
                "cannot mark a tuple binding as `mut`: tuples have no in-place mutation — use `let` (fixed) or `var` (reassignable)",
                line, col,
            );
        }
    }

    // ── Qualifier constraint: `mut` on a scalar ────────────────────────────────
    //
    // No `def` methods exist on a primitive — nothing for `mut` to unlock.
    // Retires the historical "`mut` ≡ `var` for scalars" shortcut
    // (docs/book.md): `mut int x = 0` is a checker error now,
    // not a silent downgrade to `var int x = 0`. Checked both when the type is
    // explicit and when it's only inferred from a literal initializer, mirroring
    // `check_tuple_mut_constraint` exactly.
    fn is_scalar_type(ty: &Type) -> bool {
        ty.is_scalar_value()
    }

    fn check_scalar_mut_constraint(&mut self, binding: &BindingKind, var_mut: bool, ty: &Option<Type>, value: &Option<Expr>, line: usize, col: usize) {
        if self.kernel_dispatch_only { return; }
        if !Self::requests_mut(binding, var_mut) { return; }
        let is_scalar = match ty {
            Some(ty) => Self::is_scalar_type(ty.without_mut()),
            None => matches!(value, Some(v) if matches!(v.kind, ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_))),
        };
        if is_scalar {
            self.error(
                "cannot mark a scalar as `mut`: primitives have no `def` methods to unlock — use `var` for a rebindable scalar",
                line, col,
            );
        }
    }

    // ── Qualifier constraint: `mut` on a scalar, in every non-local position ───
    //
    // Same rule as `check_scalar_mut_constraint` (scalars have value semantics
    // and must not become aliasable mutable instances; `var` is the only way to
    // get a rebindable scalar), extended from local bindings to every other
    // place a `mut` can appear: function/method/`init`/`type def` parameters,
    // struct/enum fields, and `mut` nested inside a type (`[mut int]`,
    // `{string=mut int}`, `(mut int, string)`). Deliberately NOT applied to
    // generic positions (`Generic(_, args)`, `TypeParam`): `mut T` there is
    // resolved only at monomorphization. `mut int'atomic` (a `Qualified`
    // inner type) and `mut int&` (a borrow qualifier) are not `Type::Mut` of a
    // bare scalar, so they are untouched; `var int` params are out-params and
    // carry no `mut` at all.
    fn type_has_scalar_mut(ty: &Type) -> bool {
        match ty {
            Type::Mut(inner) => {
                Self::is_scalar_type(inner.without_mut()) || Self::type_has_scalar_mut(inner)
            }
            Type::Array(inner) | Type::ArrayN(inner, _) | Type::ArrayNExpr(inner, _)
                | Type::LabeledArray(inner, _) | Type::Optional(inner) | Type::Set(inner)
                | Type::Qualified(inner, _) => Self::type_has_scalar_mut(inner),
            Type::Dict(k, v) => Self::type_has_scalar_mut(k) || Self::type_has_scalar_mut(v),
            Type::Tuple(elems) => elems.iter().any(Self::type_has_scalar_mut),
            _ => false,
        }
    }

    /// Like `type_has_scalar_mut`, but ignores a `mut` wrapping the type itself —
    /// for a `let`, whose top-level `mut` is already reported by
    /// `check_scalar_mut_constraint`.
    fn type_has_nested_scalar_mut(ty: &Type) -> bool {
        match ty {
            Type::Mut(inner) => Self::type_has_scalar_mut(inner),
            other => Self::type_has_scalar_mut(other),
        }
    }

    fn report_scalar_mut(&mut self, what: &str, line: usize, col: usize) {
        self.error(
            format!(
                "cannot mark a scalar {what} as `mut`: scalars have value semantics and cannot be mutated in place — use `var` for a rebindable scalar (`var int` parameters are out-params)"
            ),
            line, col,
        );
    }

    /// `mut` on a scalar-typed field, or nested in a field's type.
    fn check_scalar_mut_in_type(&mut self, ty: &Type, what: &str, line: usize, col: usize) {
        if self.kernel_dispatch_only { return; }
        if Self::type_has_scalar_mut(ty) {
            self.report_scalar_mut(what, line, col);
        }
    }

    fn check_scalar_mut_param(&mut self, p: &Param) {
        if self.kernel_dispatch_only { return; }
        let Some(ty) = &p.ty else { return };
        // `mutable && !rebindable` is a plain `mut` keyword (a bare `var` also
        // sets `mutable`); `var_mut` is `var mut`, rejected for the same reason
        // `var mut int x` is for locals.
        let keyword_mut = (p.mutable && !p.rebindable) || p.var_mut;
        if (keyword_mut && Self::is_scalar_type(ty.without_mut())) || Self::type_has_scalar_mut(ty) {
            self.report_scalar_mut("parameter", p.line, p.col);
        }
    }

    // ── Qualifier constraint: `{mut T}` (set element mutability) ───────────────
    //
    // Universal invariant, not a Rust artifact: mutating a set element in place
    // can change its hash/equality behavior and silently corrupt the set's
    // internal bucket placement — true of any hash-based set on any backend, not
    // a fact about Rust's `HashSet<T>` specifically (which happens to be how
    // today's Rust backend realizes it: no `iter_mut()`/`get_mut()` at all).
    // (docs/book.md's "Sets — `{T}`" section documents the resulting rule —
    // this was, for a long time, the one item in this whole area that was
    // documented as rejected but never actually wired up). Unlike
    // `check_tuple_mut_constraint`/`check_scalar_mut_constraint`,
    // this does NOT gate on whether the *outer* binding itself requests `mut`
    // (`Self::requests_mut`) — `let {mut Point} pts = {}` is illegal even though
    // `pts` is a plain `let`, because the illegality lives on the Set's element
    // type, wherever it's nested, not on the binding. `mut {T}` (mutable on the
    // set itself — structural add/remove) is a different axis entirely and is
    // unaffected.
    fn check_set_mut_constraint(&mut self, ty: &Option<Type>, line: usize, col: usize) {
        if self.kernel_dispatch_only { return; }
        if let Some(ty) = ty {
            self.check_hashable_elements(ty, line, col);
            if ty.contains_illegal_mut_set() {
                self.error(
                    "cannot use `mut` on a set's element type (`{mut T}`): mutating a set element in place could change its hash/equality behavior and silently corrupt the set's internal bucket placement — sets never expose mutable element access for this reason; `mut {T}` (mutable on the set itself, for structural add/remove) is unaffected",
                    line, col,
                );
            }
        }
    }

    /// Why a value of type `ty` can't be a set element / dict key (a hash-based collection needs
    /// `Eq + Hash`): a `float`, an `'actor`/`'guard` handle, or a user struct holding one
    /// (transitively). `None` = hashable as far as this check can tell. Struct fields are read
    /// from `struct_field_types`; `visiting` stops recursion on self-referential structs.
    fn unhashable_reason(&self, ty: &Type, visiting: &mut Vec<String>) -> Option<String> {
        match ty {
            Type::Float16 | Type::Float32 | Type::Float64 => Some("a float is not `Eq`/`Hash`".to_string()),
            Type::Named(n) if matches!(n.as_str(), "float" | "float16" | "float32" | "float64") =>
                Some("a float is not `Eq`/`Hash`".to_string()),
            Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask) =>
                Some("an `'actor`/`'guard` handle (a lock around the value) has no hash".to_string()),
            Type::Qualified(i, _) | Type::Mut(i) | Type::Optional(i) | Type::Array(i) | Type::ArrayN(i, _) =>
                self.unhashable_reason(i, visiting),
            Type::Tuple(es) => es.iter().find_map(|e| self.unhashable_reason(e, visiting)),
            Type::Named(n) => {
                if visiting.contains(n) { return None; }
                if let Some(variants) = self.enum_variant_types.get(n) {
                    visiting.push(n.clone());
                    let r = variants.iter().find_map(|(vname, tys)| tys.iter().find_map(|t| {
                        self.unhashable_reason(t, visiting).map(|why| format!("variant `{}` of `{}`: {}", vname, n, why))
                    }));
                    visiting.pop();
                    return r;
                }
                let fields = self.struct_field_types.get(n)?;
                if let Some(f) = self.struct_transient_field.get(n) {
                    return Some(format!("field `{}` of `{}`: a `transient` field (a `Cell`/`RefCell`) has no hash", f, n));
                }
                visiting.push(n.clone());
                let r = fields.iter().find_map(|(fname, fty)| {
                    self.unhashable_reason(fty, visiting).map(|why| format!("field `{}` of `{}`: {}", fname, n, why))
                });
                visiting.pop();
                r
            }
            _ => None,
        }
    }

    /// `{T}` / `{K = V}` need `T`/`K` to be hashable: reject the ones that can never be, with a
    /// Boring diagnostic instead of a rustc "trait bound `Eq`/`Hash` is not satisfied" error.
    fn check_hashable_elements(&mut self, ty: &Type, line: usize, col: usize) {
        match ty {
            Type::Set(e) | Type::Dict(e, _) => {
                let what = if matches!(ty, Type::Set(_)) { "set element" } else { "dict key" };
                if let Some(why) = self.unhashable_reason(e, &mut vec![]) {
                    self.error(format!("this type cannot be a {what}: {why} (sets and dicts are hash-based and need `Eq` + `Hash`)"), line, col);
                }
                self.check_hashable_elements(e, line, col);
                if let Type::Dict(_, v) = ty { self.check_hashable_elements(v, line, col); }
            }
            Type::Tuple(es) => for e in es { self.check_hashable_elements(e, line, col); },
            Type::Array(i) | Type::ArrayN(i, _) | Type::ArrayNExpr(i, _) | Type::LabeledArray(i, _)
                | Type::Optional(i) | Type::Mut(i) | Type::Qualified(i, _) => self.check_hashable_elements(i, line, col),
            _ => {}
        }
    }

    /// The unannotated counterpart of `check_hashable_elements`: an element/key of a set or dict
    /// *literal* (`{Key(1.0)}`, `{Key(1.0) = 2}`) has no declared type to inspect, so it is only
    /// checked when it is a direct constructor call of a known struct, the one shape whose type is
    /// positively known here (same rule as the `let` constructor-type inference above) — anything
    /// else is left alone rather than risk a false positive.
    fn check_hashable_literal_elem(&mut self, e: &Expr, what: &str) {
        let ExprKind::Call(callee, _) = &e.kind else { return };
        let ExprKind::Var(n) = &callee.kind else { return };
        if !self.struct_field_types.contains_key(n.as_str()) { return; }
        if let Some(why) = self.unhashable_reason(&Type::Named(n.clone()), &mut vec![]) {
            self.error(format!("this type cannot be a {what}: {why} (sets and dicts are hash-based and need `Eq` + `Hash`)"), e.line, e.col);
        }
    }

    // ── Top-level ─────────────────────────────────────────────────────────────

    fn check_program(&mut self, program: &Program) {
        for item in &program.items { self.check_item(item); }
    }

    fn check_item(&mut self, item: &Item) {
        match item {
            Item::Let(s)    => {
                if s.is_asset_let() && (!matches!(s.binding, BindingKind::Let) || s.var_mut) {
                    self.error(
                        "module-level `Asset.add(...)` declaration must use `let`, not `var` or `mut`".to_string(),
                        s.line,
                        s.col,
                    );
                }
                if !s.has_schedule_attr() && s.is_startup_entity() {
                    self.check_startup_entity_let(s, false);
                } else {
                    self.check_let_stmt(s);
                }
            }
            Item::Fn(f)     => { self.check_di_provider_attrs(f); self.check_api_fn(f); self.check_fn(f); }
            Item::Struct(s) => { self.check_api_struct(s); self.check_struct(s) }
            Item::Enum(e)   => { self.check_api_enum(e); self.check_enum(e) }
            Item::Ext(e)    => self.check_ext(e),
            Item::Mod(m)    => { for i in &m.items { self.check_item(i); } }
            Item::Stmt(s)   => self.check_stmt(s),
            Item::Kernel(k) => self.check_kernel_decl(k),
            Item::Trait(t)  => self.check_trait(t),
            Item::Use(_) | Item::Alias(_) => {}
        }
    }

    // ── Labeled multi-dimensional array checks ────────────────────────────────
    // See docs/array-multidim-proposal.md. Two rules, both best-effort and
    // static-annotation-only — same limitation as `Binding.ty` elsewhere in this
    // file (silently skipped whenever a type isn't statically known; never a
    // false positive from a type this checker can't see):
    //   1. Passing a `Type::LabeledArray` across a call/assignment boundary
    //      where the target's axis labels differ from the source's requires an
    //      explicit `as [...]` mapping (`check_label_compat`).
    //   2. `as [...]` itself must be a complete bijection over the source's own
    //      axis labels — every source axis mapped exactly once
    //      (`check_relabel_cast`).

    /// Peels ownership-qualifier wrappers (`'unified`, `'global`, ...) down to
    /// the base type — a labeled array's qualifier is irrelevant to whether its
    /// axis labels match another one's.
    fn strip_qualifiers(ty: &Type) -> &Type {
        match ty {
            Type::Qualified(inner, _) => Self::strip_qualifiers(inner),
            _ => ty,
        }
    }

    /// Best-effort static type of an expression, for the labeled-array checks
    /// only. Handles exactly the two cases needed: a bound variable's declared
    /// type, and a `RelabelCast`'s own resulting type (synthesized from its
    /// mapping, so passing a relabeled value onward — or a chain of two casts —
    /// can still be checked). `None` for anything else; this is deliberately
    /// not a general type-inference pass.
    fn static_labeled_array_type(&self, expr: &Expr) -> Option<Type> {
        match &expr.kind {
            ExprKind::Var(name) => self.lookup(name)?.ty.clone(),
            ExprKind::RelabelCast(inner, pairs) => {
                let inner_ty = self.static_labeled_array_type(inner)?;
                let (elem, axes) = Self::strip_qualifiers(&inner_ty).as_labeled_array()?;
                let mut mapped = Vec::with_capacity(pairs.len());
                for (target_label, source_label) in pairs {
                    let axis = axes.iter().find(|a| &a.label == source_label)?;
                    mapped.push(LabeledAxis { label: target_label.clone(), size: axis.size.clone() });
                }
                Some(Type::LabeledArray(Box::new(elem.clone()), mapped))
            }
            _ => None,
        }
    }

    /// The core cross-label rule: if both `source_ty` and `target_ty` are
    /// (possibly qualified) `Type::LabeledArray`s with the same arity but
    /// different axis labels at some position, `source_expr` must itself be a
    /// `RelabelCast` — otherwise this is exactly the silent-transpose risk
    /// docs/array-multidim-proposal.md's "Cross-label compatibility" section
    /// exists to close off (e.g. `width, height` passed where `line, column` is
    /// expected). Does nothing when arities differ (a more basic type error,
    /// not this rule's job) or when either side isn't a labeled array at all.
    fn check_label_compat(&mut self, source_expr: &Expr, source_ty: &Type, target_ty: &Type, line: usize, col: usize) {
        let Some((_, source_axes)) = Self::strip_qualifiers(source_ty).as_labeled_array() else { return };
        let Some((_, target_axes)) = Self::strip_qualifiers(target_ty).as_labeled_array() else { return };
        if source_axes.len() != target_axes.len() { return; }
        let labels_match = source_axes.iter().zip(target_axes.iter()).all(|(s, t)| s.label == t.label);
        if labels_match { return; }
        if matches!(source_expr.kind, ExprKind::RelabelCast(..)) { return; }
        let source_labels: Vec<&str> = source_axes.iter().map(|a| a.label.as_str()).collect();
        let target_labels: Vec<&str> = target_axes.iter().map(|a| a.label.as_str()).collect();
        self.error(
            format!(
                "label sets ({}) \u{2260} ({}) — use `as [{}]` to map explicitly",
                source_labels.join(", "), target_labels.join(", "),
                target_labels.iter().zip(source_labels.iter())
                    .map(|(t, s)| format!("{t} = {s}"))
                    .collect::<Vec<_>>().join(", "),
            ),
            line, col,
        );
    }

    /// `as [...]`'s own validity: the mapping must be a complete bijection over
    /// the source's axis labels — every source axis named exactly once as some
    /// pair's `source_label`, no unknown or duplicated source axes. Silently
    /// skipped when the source's type isn't statically known (same best-effort
    /// limitation as `check_label_compat`).
    fn check_relabel_cast(&mut self, inner: &Expr, pairs: &[(String, String)], line: usize, col: usize) {
        let Some(inner_ty) = self.static_labeled_array_type(inner) else { return };
        let Some((_, axes)) = Self::strip_qualifiers(&inner_ty).as_labeled_array() else { return };
        let axes = axes.to_vec(); // release the borrow on inner_ty before pushing errors

        let mut seen_targets = std::collections::HashSet::new();
        for (target, _) in pairs {
            if !seen_targets.insert(target.as_str()) {
                self.error(format!("duplicate target axis '{target}' in `as [...]` mapping"), line, col);
            }
        }

        let mut source_use_count: HashMap<&str, usize> = HashMap::new();
        for (_, source) in pairs {
            *source_use_count.entry(source.as_str()).or_insert(0) += 1;
            if !axes.iter().any(|a| &a.label == source) {
                self.error(format!("`as [...]` mapping references unknown source axis '{source}'"), line, col);
            }
        }
        for axis in &axes {
            match source_use_count.get(axis.label.as_str()) {
                None | Some(0) => {
                    self.error(
                        format!("`as [...]` mapping is missing axis '{}' — every source axis must appear exactly once", axis.label),
                        line, col,
                    );
                }
                Some(1) => {}
                Some(n) => {
                    self.error(
                        format!("`as [...]` mapping references source axis '{}' {} times — every source axis must appear exactly once", axis.label, n),
                        line, col,
                    );
                }
            }
        }
    }

    // ── Struct / enum / ext ───────────────────────────────────────────────────

    /// `view` declaration rules (docs/design-notes/boring-ui-draft.md, §2–§3, "Implicit and explicit
    /// binding permissions", "Environment, theme, and control styles"). Purely declarative checks —
    /// default permissions and lowering are resolved later, with type information.
    fn check_view_decl(&mut self, s: &StructDecl) {
        fn has_observed(ty: &Type) -> bool {
            match ty {
                Type::Qualified(inner, q) => matches!(q, OwnerQual::Observed) || has_observed(inner),
                Type::Mut(inner) => has_observed(inner),
                _ => false,
            }
        }
        fn is_unclassifiable(ty: &Type) -> bool {
            match ty {
                Type::Mut(inner) => is_unclassifiable(inner),
                Type::Dyn(_) | Type::Impl(_) => true,
                _ => false,
            }
        }
        for f in &s.fields {
            let Some(kind) = f.view_kind else { continue };
            let word = match kind { ViewFieldKind::State => "state", ViewFieldKind::Bind => "bind", ViewFieldKind::Env => "env" };
            if f.is_pub {
                self.error(format!("`pub {word}` is not allowed: `{word}` fields are private to their view"), f.line, f.col);
            }
            match kind {
                ViewFieldKind::State => {
                    if has_observed(&f.ty) {
                        self.error(
                            format!("`state {}` cannot be `'observed`: state is exclusive to its view; \
                                     share a model with an `'observed` input field instead", f.name),
                            f.line, f.col,
                        );
                    }
                    if !f.explicit_perm && is_unclassifiable(&f.ty) {
                        self.error(
                            format!("`state {}` holds a trait object or opaque value whose mutation surface \
                                     can't be classified — write `state let`, `state var`, `state mut` or \
                                     `state var mut` explicitly", f.name),
                            f.line, f.col,
                        );
                    }
                }
                ViewFieldKind::Bind => {
                    if f.explicit_perm && !f.mutable && !f.ty.grants_mut() {
                        self.error(
                            format!("`bind let {}` is rejected: a read-only parent value is an ordinary view \
                                     input — drop `bind`", f.name),
                            f.line, f.col,
                        );
                    }
                    if f.default.is_some() {
                        self.error(
                            format!("`bind {}` has no initializer: its parent must supply it", f.name),
                            f.line, f.col,
                        );
                    }
                    if !f.explicit_perm && is_unclassifiable(&f.ty) {
                        self.error(
                            format!("`bind {}` holds a trait object or opaque value whose mutation surface \
                                     can't be classified — write `bind var`, `bind mut` or `bind var mut` explicitly", f.name),
                            f.line, f.col,
                        );
                    }
                }
                ViewFieldKind::Env => {
                    if f.mutable || f.ty.grants_mut() {
                        self.error(
                            format!("`env {}` is read-only: `env var`/`env mut` are not allowed", f.name),
                            f.line, f.col,
                        );
                    }
                    if f.default.is_some() {
                        self.error(
                            format!("`env {}` has no initializer: it is resolved from the nearest provider", f.name),
                            f.line, f.col,
                        );
                    }
                }
            }
        }
        let mut bodies = s.methods.iter().filter(|m| m.name == "body");
        if let Some(first) = bodies.next() {
            if !first.params.is_empty() {
                self.error("a view's `body()` takes no parameters".to_string(), first.line, first.col);
            }
            if let Some(dup) = bodies.next() {
                self.error(format!("view '{}' declares `body()` more than once", s.name), dup.line, dup.col);
            }
        }
    }

    fn check_struct(&mut self, s: &StructDecl) {
        // `@require(...)` (native ECS, docs/ecs.md): declares other component types to
        // auto-insert whenever this one is spawned — mirrors real Bevy's own `#[require(...)]`,
        // which is likewise only legal on a `#[derive(Component)]` type.
        if let Some(attr) = s.attrs.iter().find(|a| a.name == "require") {
            if !s.is_component {
                self.errors.push(CheckError::at(
                    format!("`@require` is only legal on a `@component` type, but '{}' is not one", s.name),
                    attr.line,
                    attr.col,
                ));
            } else if attr.args.is_empty() {
                self.errors.push(CheckError::at(
                    "`@require` needs at least one component type (`@require(Transform)`)".to_string(),
                    attr.line,
                    attr.col,
                ));
            }
        }
        if s.is_view {
            self.check_view_decl(s);
        }
        if s.is_data {
            for f in &s.fields {
                if matches!(f.ty.without_mut(), Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask | OwnerQual::Shared)) {
                    self.errors.push(CheckError::at(
                        format!("field '{}' of data '{}' cannot carry shared pointer qualifier (data types must be pure value types)", f.name, s.name),
                        f.line,
                        f.col,
                    ));
                }
            }
        }
        for f in &s.fields {
            self.check_scalar_mut_in_type(&f.ty, "field", f.line, f.col);
            self.check_set_mut_constraint(&Some(f.ty.clone()), f.line, f.col);
            self.check_atomic_compatibility(&Some(f.ty.clone()), f.line, f.col);
            self.check_observed_compatibility(&Some(f.ty.clone()), f.line, f.col);
            // `@inject` itself (docs/book.md §33) is fully resolved
            // and desugared away before the checker ever runs — see `desugar_inject.rs`,
            // which either synthesizes a real `init` for this struct or exits with a clear
            // resolution error. Nothing left for the checker to reject here.
        }
        // Implicit-`self` field names are visible bare inside the struct's inits/methods;
        // a same-named *global* must not be mistaken for them (see
        // `check_collection_content_mutation`).
        let prev_fields = std::mem::replace(
            &mut self.current_struct_fields,
            s.fields.iter().map(|f| f.name.clone()).collect(),
        );
        let prev_struct = self.current_struct.replace(s.name.clone());
        let prev_qual = std::mem::replace(&mut self.in_qual_generic_decl, s.type_params.iter().any(|p| qual_param_name(p).is_some()));
        for init in &s.inits { self.check_init(init); }
        for m in &s.methods { self.check_fn(m); }
        self.in_qual_generic_decl = prev_qual;
        self.current_struct = prev_struct;
        self.current_struct_fields = prev_fields;
        for m in &s.type_methods {
            self.push_scope();
            for p in &m.params { self.check_scalar_mut_param(p); self.define_param(p); }
            for stmt in &m.body { self.check_stmt(stmt); }
            self.pop_scope();
        }
        for sd in &s.setters { self.check_set_decl(sd); }
        for conv in &s.conversions { self.check_as_decl(conv); }
    }

    /// serde's internally-tagged form (`@serde(tag = "t")`, no `content`, not `untagged`)
    /// writes the tag inside the payload's own JSON object, so only a field-less variant
    /// or a one-field variant holding a struct or a `{string=T}` dict can be represented.
    /// `cargo` rejects a multi-field variant with an obscure derive error and a
    /// primitive/array/optional/enum payload only fails at runtime, so both backends get
    /// the same clear diagnostic here instead.
    fn check_serde_internal_tag(&mut self, e: &EnumDecl) {
        let serde_args = || e.attrs.iter().filter(|a| a.name == "serde").flat_map(|a| a.args.iter());
        let key = |arg: &str| arg.split('=').next().unwrap_or("").trim().to_string();
        let has_tag = serde_args().any(|a| key(a) == "tag");
        let has_content = serde_args().any(|a| key(a) == "content");
        let untagged = serde_args().any(|a| key(a) == "untagged");
        if !has_tag || has_content || untagged { return; }
        for v in &e.variants {
            let why = match v.fields.as_slice() {
                [] => continue,
                [f] => {
                    let mut ty = &f.ty;
                    while let Type::Qualified(inner, _) | Type::Mut(inner) = ty { ty = inner; }
                    let ok = match ty {
                        Type::Dict(..) => true,
                        Type::Named(n) => !self.enums.contains_key(n)
                            && !matches!(n.as_str(), "string" | "int" | "uint" | "float" | "bool"
                                | "int8" | "int16" | "int32" | "int64" | "int128"
                                | "uint8" | "uint16" | "uint32" | "uint64" | "uint128"
                                | "float16" | "float32" | "float64"),
                        _ => false,
                    };
                    if ok { continue; }
                    "its single field is not a struct or a `{string=T}` dict"
                }
                _ => "it has more than one field",
            };
            self.error(
                format!(
                    "enum `{}`: variant `{}` cannot use the internally tagged form \
                     `@serde(tag = \"..\")`: {}; use `@serde(tag = \"..\", content = \"..\")` instead",
                    e.name, v.name, why),
                v.line, v.col);
        }
    }

    fn check_enum(&mut self, e: &EnumDecl) {
        self.check_serde_internal_tag(e);
        for v in &e.variants {
            for f in &v.fields {
                self.check_scalar_mut_in_type(&f.ty, "field", v.line, v.col);
                self.check_set_mut_constraint(&Some(f.ty.clone()), v.line, v.col);
                self.check_atomic_compatibility(&Some(f.ty.clone()), v.line, v.col);
                self.check_observed_compatibility(&Some(f.ty.clone()), v.line, v.col);
            }
        }
        for m in &e.methods { self.check_fn(m); }
        // `type def`/`type req`/`type set` factory/static methods — mirrors
        // `check_struct`'s identical loop.
        for m in &e.type_methods {
            self.push_scope();
            for p in &m.params { self.check_scalar_mut_param(p); self.define_param(p); }
            for stmt in &m.body { self.check_stmt(stmt); }
            self.pop_scope();
        }
        for sd in &e.setters { self.check_set_decl(sd); }
        for conv in &e.conversions { self.check_as_decl(conv); }
    }

    fn check_ext(&mut self, e: &ExtDecl) {
        for m in &e.methods { self.check_fn(m); }
        for sd in &e.setters { self.check_set_decl(sd); }
        for conv in &e.conversions { self.check_as_decl(conv); }
    }

    /// `init(...)` bodies were never walked by this checker at all — none of
    /// its rules (immutability, `mut`/`'shared`/`'static`/`'weak`, ...) applied
    /// inside a constructor, so `boring run` silently accepted an illegal
    /// mutation there and `boring build --emit-rust` transpiled it into valid,
    /// running Rust. Mirrors `check_fn`'s param-binding + body-walk shape;
    /// `InitParam` has no `rebindable` axis (see its own doc comment), so
    /// there is no `Var` binding kind to consider here, unlike `param_binding`.
    fn check_init(&mut self, init: &InitDecl) {
        self.push_scope();
        for p in &init.params {
            let kind = if p.mutable { BindingKind::Mut } else { BindingKind::Let };
            if p.mutable {
                self.check_qualifier_constraint(&kind, false, &p.ty, p.line, p.col);
            }
            if let Some(ty) = &p.ty { self.check_scalar_mut_in_type(ty, "parameter", p.line, p.col); }
            self.check_set_mut_constraint(&p.ty, p.line, p.col);
            self.check_atomic_compatibility(&p.ty, p.line, p.col);
            self.check_observed_compatibility(&p.ty, p.line, p.col);
            self.define_typed(&p.name, kind, p.ty.clone());
            if let Some(b) = self.scopes.last_mut().and_then(|s| s.get_mut(&p.name)) {
                b.builtin_collection = p.ty.as_ref().is_some_and(is_builtin_collection_type);
                b.content_mutable = p.mutable || p.ty.as_ref().is_some_and(|t| t.grants_mut());
            }
            if let Some(def) = &p.default { self.check_expr(def); }
        }
        self.check_dead_code(&init.body);
        for stmt in &init.body { self.check_stmt(stmt); }
        self.pop_scope();
    }

    /// `set name(param): body` — same gap as `check_init`: the body was never
    /// walked. `SetDecl` always has exactly one parameter with an explicit
    /// type, always by-value (no `mut`/`var` on a setter's own parameter).
    fn check_set_decl(&mut self, sd: &SetDecl) {
        self.push_scope();
        self.check_set_mut_constraint(&Some(sd.param_ty.clone()), sd.line, sd.col);
        self.check_atomic_compatibility(&Some(sd.param_ty.clone()), sd.line, sd.col);
        self.check_observed_compatibility(&Some(sd.param_ty.clone()), sd.line, sd.col);
        self.define_typed(&sd.param_name, BindingKind::Let, Some(sd.param_ty.clone()));
        self.check_dead_code(&sd.body);
        for stmt in &sd.body { self.check_stmt(stmt); }
        self.pop_scope();
    }

    /// `as Type: body` conversion — same gap as `check_init`/`check_set_decl`:
    /// the body was never walked. No parameters (the conversion body only
    /// sees `self`, already in scope via the enclosing struct/enum/ext).
    fn check_as_decl(&mut self, conv: &AsDecl) {
        self.check_dead_code(&conv.body);
        for stmt in &conv.body { self.check_stmt(stmt); }
    }

    /// Trait default method bodies (`t.defaults`) — previously entirely
    /// unchecked (`Item::Trait(_) => {}` in `check_item`). Abstract
    /// signatures (`t.signatures`/`t.type_signatures`) have no body to walk.
    fn check_trait(&mut self, t: &TraitDecl) {
        for def in &t.defaults { self.check_fn(def); }
    }

    // ── Dependency injection (`@inject`/`@provide`/`@singleton`) ────────────────
    //
    // docs/book.md §33. `@singleton` (a general, DI-independent memoization
    // attribute) and `@provide`'s `pub` requirement are enforced here, on
    // **top-level** `Item::Fn` declarations only (called from `check_item`, not
    // from `check_fn` itself, precisely so it never fires on a struct method or
    // trait default method — `@provide`/`@singleton` are restricted to top-level
    // functions for now, the same restriction `'static` construction already
    // has). `@inject` itself is resolved and desugared away entirely by
    // `desugar_inject.rs`, before this checker ever runs — by the time a struct
    // reaches here, an `@inject` field has already become an ordinary,
    // omittable, defaulted `init` parameter, with nothing left for the checker
    // to specially reject.
    fn check_di_provider_attrs(&mut self, f: &FnDecl) {
        if self.kernel_dispatch_only { return; }
        if let Some(attr) = f.attrs.iter().find(|a| a.name == "singleton") {
            if f.qualifier.is_some() {
                self.error(
                    "`@singleton` is not yet supported on a method (`def Type.name()`) — only \
                     free top-level functions, for now",
                    attr.line, attr.col,
                );
            }
            if !f.params.is_empty() {
                self.error(
                    "`@singleton` requires a zero-parameter function — memoizing a function \
                     that takes arguments would silently ignore every argument after the first \
                     call",
                    attr.line, attr.col,
                );
            }
            if f.throws {
                self.error(
                    "`@singleton` does not support `throws` yet — the memoized value is shared \
                     via `.clone()`, and most error types used with `throws` are not `Clone`",
                    attr.line, attr.col,
                );
            }
            if f.task || f.stream {
                self.error(
                    "`@singleton` does not support `task`/`stream` functions yet",
                    attr.line, attr.col,
                );
            }
            self.check_singleton_owned_return(f);
        }
        if let Some(attr) = f.attrs.iter().find(|a| a.name == "provide") {
            if f.qualifier.is_some() {
                self.error(
                    "`@provide` is not yet supported on a method (`def Type.name()`) — only \
                     free top-level functions, for now",
                    attr.line, attr.col,
                );
            }
            if !f.is_pub {
                self.error(
                    "`@provide` requires `pub` — a private provider could never be found by an \
                     `@inject` site outside its own module, which is `@provide`'s entire reason \
                     to exist (docs/book.md §33)",
                    attr.line, attr.col,
                );
            }
        }
    }

    // ── Functions ─────────────────────────────────────────────────────────────

    fn check_fn(&mut self, f: &FnDecl) {
        // A qualifier parameter introduced by one occurrence in the signature and used nowhere
        // else relates to nothing: most likely a typo for another parameter's name.
        for (name, uses) in &f.implicit_quals {
            if *uses <= 1 {
                self.warning(format!(
                    "qualifier parameter `{name}` is never related to another use: it is written once in `{}` (a typo? declare it with `<'{name}>` to silence this)",
                    f.name), f.line, f.col);
            }
        }
        self.push_scope();
        // `'static` provenance gate — authorized inside `main`'s body only, never a
        // nested fn (including one declared inside `main` via `Stmt::Fn`, which would
        // otherwise wrongly inherit the saved `true` below through this same call).
        let prev_static_site = self.in_authorized_static_site;
        self.in_authorized_static_site = f.name == "main";
        let prev_return_ty = std::mem::replace(&mut self.current_return_ty, f.return_ty.clone());
        for p in &f.params {
            if p.mutable {
                self.check_qualifier_constraint(&BindingKind::Mut, false, &p.ty, p.line, p.col);
            }
            self.check_scalar_mut_param(p);
            // `{mut T}` is illegal regardless of whether the parameter itself
            // is `mut` — the illegality lives on the Set's element type.
            self.check_set_mut_constraint(&p.ty, p.line, p.col);
            self.check_atomic_compatibility(&p.ty, p.line, p.col);
            self.check_observed_compatibility(&p.ty, p.line, p.col);
            if !f.task {
                if let Some(Type::Qualified(_, q @ (OwnerQual::ActorTask | OwnerQual::GuardTask))) = &p.ty {
                    let spelled = if matches!(q, OwnerQual::ActorTask) { "'actor'task" } else { "'guard'task" };
                    self.error(format!(
                        "parameter `{}` of `{}` is `{spelled}` (a tokio lock, acquired with `.await`) but `{}` is not a `task` function; declare it `task def {}(...)`, or use `'actor`/`'guard` for synchronous code",
                        p.name, f.name, f.name, f.name), p.line, p.col);
                }
            }
            self.define_param(p);
        }
        // Return type — same `'shared'observed` rejection as params/fields/locals
        // (`check_observed_compatibility`'s doc). Not covered by the field/param loop
        // above (a return type isn't a `FieldDecl`/`Param`), so it needs its own call —
        // extending `'observed` to return-type position (this session's report) is what
        // makes this reachable at all; previously no return type could ever carry an
        // `'observed` qualifier in the first place.
        self.check_observed_compatibility(&f.return_ty, f.line, f.col);
        self.check_dead_code(&f.body);
        self.check_stmts_must_use(&f.body);
        self.check_kernel_copy_writes(f);
        self.check_lent_param_stored(f);
        self.in_authorized_static_site = prev_static_site;
        self.current_return_ty = prev_return_ty;
        self.pop_scope();
        self.check_missing_return(f);
    }

    // ── Missing return on some path ─────────────────────────────────────────────
    //
    // Universal to Boring's own control-flow model: a function that declares a
    // return type must produce a value on every path, independent of how (or
    // whether) the target language enforces that on its own. Today this exact
    // gap surfaces very differently per backend for the exact same bug: a
    // path-dependent runtime `RuntimeError` in `boring run` — only if the buggy
    // path actually executes, see `interpreter::call::call_fn_inner`'s
    // `value_matches_type` check — or a guaranteed but unfriendly rustc
    // E0317/E0308 in `boring build --emit-rust` (`emit_if` computes
    // `use_value_body` without requiring the tail `if` to have an `else` at
    // all — see `transpiler::emit_match`). This check surfaces it once,
    // uniformly, at the real Boring source line, before either backend sees it.
    //
    // Deliberately permissive/optimistic wherever true exhaustiveness can't be
    // proven from AST shape alone (see `stmt_settles`'s own doc comment) —
    // getting it wrong in the "assume it's fine" direction only costs a missed
    // detection here (match/enum exhaustiveness is a separate, not-yet-written
    // check); getting it wrong in the other direction would warn on correct
    // code, which this check must never do. A non-fatal warning for the same
    // reason — shipped conservatively pending more real-world exposure before
    // ever being considered for promotion to a hard error.
    //
    // Scope: `FnDecl` only (free functions, struct/enum methods, trait default
    // methods — everything that already routes through `check_fn`). Not yet
    // extended to `TypeMethod`/`AsDecl`, which have the same "must produce a
    // value" shape but weren't worth the extra surface for a first version.
    // Skips `f.is_native` (the body is a placeholder — the real implementation
    // lives in the runtime) and `f.stream` (produces values via `yield` over
    // time, not `return`/a tail expression — a completion model this check
    // doesn't model at all).
    fn check_missing_return(&mut self, f: &FnDecl) {
        if self.kernel_dispatch_only { return; }
        if f.is_native || f.stream { return; }
        // The parser defaults an omitted return type to `Some(Type::Void)`, not
        // `None` (see `parse_fn.rs`'s `return_ty.or(Some(Type::Void))`) — `None`
        // only occurs on a different, narrower parse path. Both spellings of
        // "no return value" must be excluded here.
        match &f.return_ty {
            None | Some(Type::Void) => return,
            _ => {}
        }
        if block_settles(&f.body, true) { return; }
        self.warning(
            format!(
                "function '{}' declares a return type but not every path returns a value \
                 — `boring build` may fail to compile the generated Rust, or `boring run` may \
                 raise a runtime type error, only on whichever path falls through",
                f.name,
            ),
            f.line, f.col,
        );
    }

    // ── Function-call arity / labeled-argument validation ───────────────────────
    //
    // Universal to Boring's own call semantics — labeled arguments, defaults,
    // and variadics are Boring language features with a meaning independent of
    // any backend (docs/book.md's "Labeled arguments" / "Default parameters" /
    // "Advanced — Variadic parameters"); a wrong-arity or bad-label call is
    // wrong regardless of target. Today this is checked nowhere for a plain
    // function call: extra positional arguments and unknown labels are
    // silently dropped by both `boring run` (`interpreter::call::
    // call_fn_inner`'s best-effort binding) and `boring build`
    // (`transpiler::emit_methods::emit_args_coerced`), and a missing required
    // argument surfaces only as a misleading runtime "expected T, got Nil"
    // error, or — worse — a raw rustc E0061, or a literal `/* missing arg */`
    // comment injected straight into the generated Rust (a downstream parse
    // error). This check surfaces the four unambiguous, purely structural
    // cases — unknown label, an argument bound twice, too many positional
    // arguments, a missing required argument — at the real call site, before
    // either backend sees it. The missing-required-argument case is a hard
    // error (see its branch below); the other three remain non-fatal
    // warnings for now, same as `check_missing_return`, pending more
    // real-world exposure before being considered for promotion.
    //
    // Scoped to plain function calls only (`ExprKind::Call(Var(name), _)`) —
    // method calls need the receiver's static type to resolve overloads, which
    // this checker doesn't reliably have (`Binding.ty` is best-effort). Two
    // guards keep this check from ever guessing:
    //   - `fn_overloaded`: Boring allows overloading by parameter *type*,
    //     resolved by the real argument types at the call site
    //     (docs/book.md's "Function overloading") — this checker has no type
    //     inference to pick the right overload, so a name with more than one
    //     declaration is skipped entirely, mirroring `struct_ctor_owned`'s
    //     identical "more than one `init` -> skip" precedent for the same
    //     kind of ambiguity.
    //   - `self.lookup(name)`: a local binding shadowing a global function
    //     name (a closure or function-typed variable/parameter) is called
    //     through the exact same `ExprKind::Call(Var(name), _)` shape — if
    //     `name` resolves to a local variable at all, this bails out rather
    //     than risk checking the call against the wrong (global) signature.
    // A spread/default-rest argument (`..expr`/bare `_`) is a struct-
    // construction-only feature (see `Arg`'s own doc comment) that shouldn't
    // reach a plain function call at all; if one somehow does, this bails out
    // rather than guess what it means here.
    /// `GPU(n)`, `Device(...)`, `Device.all()` and `new(device) Kernel(...)` were removed: the
    /// backend and device a kernel runs on are chosen at run time, not named in the source.
    /// Rejected unless the program defines its own `GPU`/`Device` type or `new` function.
    fn check_removed_device_syntax(&mut self, callee: &Expr, line: usize, col: usize) {
        let ExprKind::Var(name) = &callee.kind else { return };
        if self.lookup(name).is_some() || self.fn_arity.contains_key(name.as_str()) {
            return;
        }
        const PLACEMENT: &str = "the backend and device are chosen at run time (see `BORING_BACKEND` in a multi-target build)";
        match name.as_str() {
            "GPU" | "Device" if !self.struct_field_types.contains_key(name.as_str()) => {
                self.error(format!("`{name}(...)` was removed; {PLACEMENT}"), line, col)
            }
            "new" => self.error(format!("`new(device) Kernel(...)` was removed; {PLACEMENT}"), line, col),
            _ => {}
        }
    }

    /// `Device.all()` — the removed device enumeration.
    fn check_removed_device_enumeration(&mut self, recv: &Expr, line: usize, col: usize) {
        let ExprKind::Var(name) = &recv.kind else { return };
        if name == "Device" && self.lookup(name).is_none() && !self.struct_field_types.contains_key("Device") {
            self.error("`Device.all()` was removed; the backend and device are chosen at run time (see `BORING_BACKEND` in a multi-target build)", line, col);
        }
    }

    /// `.Variant` shorthand against a known expected enum type: reject a variant the enum
    /// doesn't declare. Without this `boring run` accepted it (the interpreter degrades an
    /// unresolved `.X` to a string marker) while `boring build` failed later in rustc with
    /// E0599. Silent for an unknown/native/generic-erased enum (empty variant list), where
    /// the true variant set isn't visible here.
    fn check_dot_variant(&mut self, value: &Expr, expected: &Type) {
        if self.kernel_dispatch_only { return; }
        let ExprKind::DotIdent(variant) = &value.kind else { return };
        let name = match Self::strip_qualifiers(expected.without_mut()) {
            Type::Named(n) => n,
            _ => return,
        };
        let Some(variants) = self.enums.get(name) else { return };
        if variants.is_empty() || variants.iter().any(|v| v == variant) { return; }
        let msg = format!(
            "enum '{}' has no variant '{}' (variants: {})",
            name, variant, variants.join(", "),
        );
        self.error(msg, value.line, value.col);
    }

    /// Apply `check_dot_variant` to the arguments of a call whose callee is a struct/view
    /// constructor (labeled args, by field type) or a non-overloaded free function
    /// (positional or labeled, by parameter type).
    fn check_call_dot_variants(&mut self, callee: &Expr, args: &[Arg]) {
        if self.kernel_dispatch_only { return; }
        let ExprKind::Var(name) = &callee.kind else { return };
        if self.lookup(name).is_some() { return; }
        let mut checks: Vec<(&Expr, Type)> = Vec::new();
        if let Some(fields) = self.struct_field_types.get(name.as_str()) {
            for a in args {
                if a.spread || a.default_rest { continue; }
                let Some(label) = &a.label else { continue };
                if let Some((_, ty)) = fields.iter().find(|(f, _)| f == label) {
                    checks.push((&a.value, ty.clone()));
                }
            }
        } else if !self.fn_overloaded.contains(name.as_str()) {
            let (Some(tys), Some(arity)) = (self.fn_param_types.get(name.as_str()), self.fn_arity.get(name.as_str())) else { return };
            if args.iter().any(|a| a.spread || a.default_rest) { return; }
            let mut pos = 0;
            for a in args {
                let idx = match &a.label {
                    Some(l) => arity.param_names.iter().position(|n| n == l),
                    None => { pos += 1; Some(pos - 1) }
                };
                let Some(i) = idx else { continue };
                if arity.param_names.len() != tys.len() { continue; }
                if let Some(Some(ty)) = tys.get(i) { checks.push((&a.value, ty.clone())); }
            }
        }
        for (v, ty) in checks { self.check_dot_variant(v, &ty); }
    }

    // ── Call-argument type check ──────────────────────────────────────────────
    // Only flags an argument whose type is positively known (constructor call,
    // literal, typed binding, cast, `x else <known>`) and whose class differs from
    // the declared parameter's: user struct/enum vs another user type, or vs
    // string/bool/numeric. Numeric-vs-numeric is never flagged (literals coerce),
    // nor is anything involving generics, traits, optionals-as-argument, aliases.

    fn is_user_type(&self, n: &str) -> bool {
        self.user_types.contains(n) || self.imported_types.contains(n)
    }

    fn type_class(&self, ty: &Type) -> Option<(ArgClass, String)> {
        let mut ty = ty;
        loop {
            match ty {
                Type::Mut(t) => ty = t,
                Type::Qualified(t, _) => ty = t,
                _ => break,
            }
        }
        match ty {
            Type::Int | Type::Uint | Type::Uint8 | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64
            | Type::Int128 | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128 | Type::Float16 | Type::Float32
            | Type::Float64 => Some((ArgClass::Num, num_type_name(ty).to_string())),
            Type::Str => Some((ArgClass::Str, "string".into())),
            Type::Bool => Some((ArgClass::Bool, "bool".into())),
            Type::Named(n) if !self.is_user_type(n) => match n.as_str() {
                "int" | "uint" | "float" | "float16" | "float32" | "float64" | "int8" | "int16" | "int32" | "int64"
                | "int128" | "uint8" | "uint16" | "uint32" | "uint64" | "uint128" | "byte" =>
                    Some((ArgClass::Num, n.clone())),
                "string" => Some((ArgClass::Str, "string".into())),
                "bool" => Some((ArgClass::Bool, "bool".into())),
                _ => None,
            },
            Type::Named(n) if self.is_user_type(n) && !self.generic_names.contains(n) =>
                Some((ArgClass::User(n.clone()), n.clone())),
            _ => None,
        }
    }

    fn arg_class(&self, e: &Expr) -> Option<(ArgClass, String)> {
        match &e.kind {
            ExprKind::Int(_) | ExprKind::UInt64(_) => Some((ArgClass::Num, "int".into())),
            ExprKind::Float(_) => Some((ArgClass::Num, "float".into())),
            ExprKind::Str(_) | ExprKind::StringInterp(_) => Some((ArgClass::Str, "string".into())),
            ExprKind::Bool(_) => Some((ArgClass::Bool, "bool".into())),
            ExprKind::Call(callee, _) => match &callee.kind {
                ExprKind::Var(n) if self.lookup(n).is_none()
                    && !self.fn_arity.contains_key(n.as_str())
                    && !self.imported_fns.contains_key(n.as_str())
                    && (self.struct_field_types.contains_key(n.as_str()) || self.enums.contains_key(n.as_str())
                        || self.imported_types.contains(n.as_str()))
                    && self.is_user_type(n) && !self.generic_names.contains(n) =>
                    Some((ArgClass::User(n.clone()), n.clone())),
                _ => None,
            },
            ExprKind::Var(n) => {
                let b = self.lookup(n)?;
                if let Some(c) = &b.ctor_type {
                    if self.is_user_type(c) && !self.generic_names.contains(c) {
                        return Some((ArgClass::User(c.clone()), c.clone()));
                    }
                }
                self.type_class(b.ty.as_ref()?)
            }
            ExprKind::Cast(_, t) => self.type_class(t),
            ExprKind::Else(_, d) => self.arg_class(d),
            _ => None,
        }
    }

    fn check_call_arg_types(&mut self, callee: &Expr, args: &[Arg]) {
        if args.iter().any(|a| a.spread || a.default_rest) { return; }
        let ExprKind::Var(name) = &callee.kind else { return };
        if self.fn_overloaded.contains(name.as_str()) || self.lookup(name).is_some() { return; }
        if self.struct_field_types.contains_key(name.as_str()) || self.imported_types.contains(name.as_str()) { return; }
        let params: Vec<(String, Option<Type>)> =
            if let (Some(tys), Some(arity)) = (self.fn_param_types.get(name.as_str()), self.fn_arity.get(name.as_str())) {
                if arity.variadic.is_some() || arity.param_names.len() != tys.len() { return; }
                arity.param_names.iter().cloned().zip(tys.iter().cloned()).collect()
            } else if let Some(Some(ps)) = self.imported_fns.get(name.as_str()) {
                ps.clone()
            } else { return };
        self.report_arg_mismatches(&name.clone(), &params, args);
    }

    /// The declared type of a collection receiver, where the checker knows it: a binding with a
    /// written type (`let [int?] xs`), a parameter, or a field of the struct being checked
    /// (`items` / `self.items`).
    fn declared_receiver_type(&self, recv: &Expr) -> Option<Type> {
        let field_of_current = |name: &str| -> Option<Type> {
            let sname = self.current_struct.as_ref()?;
            self.struct_field_types.get(sname)?.iter().find(|(n, _)| n == name).map(|(_, t)| t.clone())
        };
        match &recv.kind {
            ExprKind::Var(n) => match self.lookup(n) {
                Some(b) => b.ty.clone(),
                None => field_of_current(n),
            },
            ExprKind::Field(obj, f) if matches!(&obj.kind, ExprKind::Var(v) if v == "self") => field_of_current(f),
            _ => None,
        }
    }

    /// The built-in method call `e` is, when it always returns an optional (`T?`: `nil` when there is
    /// nothing to return): `indexOf(x)` of an array or a string, `first()`, `last()` and `find(pred)`
    /// of an array, `parseInt()` / `parseFloat*()` of a string. The receiver has to be positively a
    /// built-in array or string (a literal, a binding with a written or evident type, a field of the
    /// struct being checked): a user type may declare a method of the same name returning a plain
    /// value. Returns the method name.
    fn optional_builtin_call(&self, e: &Expr) -> Option<&'static str> {
        #[derive(PartialEq)]
        enum Recv { Array, Str }
        let ExprKind::MethodCall(recv, method, args) = &e.kind else { return None };
        let name: &'static str = match (method.as_str(), args.len()) {
            ("indexOf", 1) => "indexOf",
            ("first", 0) => "first",
            ("last", 0) => "last",
            ("find", 1) => "find",
            ("parseInt", 0) => "parseInt",
            ("parseFloat", 0) => "parseFloat",
            ("parseFloat16", 0) => "parseFloat16",
            ("parseFloat32", 0) => "parseFloat32",
            _ => return None,
        };
        let recv_kind = match &recv.kind {
            ExprKind::Array(_) => Some(Recv::Array),
            ExprKind::Str(_) | ExprKind::StringInterp(_) => Some(Recv::Str),
            _ => match self.declared_receiver_type(recv) {
                Some(ty) => match Self::strip_qualifiers(ty.without_mut()) {
                    Type::Array(_) | Type::ArrayN(..) | Type::ArrayNExpr(..) => Some(Recv::Array),
                    Type::Str => Some(Recv::Str),
                    Type::Named(n) if n == "string" => Some(Recv::Str),
                    _ => None,
                },
                // An untyped binding: a collection literal / call, or a string value.
                None => match &recv.kind {
                    ExprKind::Var(n) => match self.lookup(n) {
                        Some(b) if b.ctor_type.is_some() => None,
                        Some(b) if b.builtin_collection => Some(Recv::Array),
                        Some(_) => match self.arg_class(recv) {
                            Some((ArgClass::Str, _)) => Some(Recv::Str),
                            _ => None,
                        },
                        None => None,
                    },
                    _ => None,
                },
            },
        };
        match (name, recv_kind) {
            ("indexOf", Some(_)) => Some(name),
            ("first" | "last" | "find", Some(Recv::Array)) => Some(name),
            ("parseInt" | "parseFloat" | "parseFloat16" | "parseFloat32", Some(Recv::Str)) => Some(name),
            _ => None,
        }
    }

    /// An optional-returning built-in call (`optional_builtin_call`) stored in a binding, or returned
    /// from a function, whose declared type is not optional: `let int j = a.indexOf(1)`. `boring run`
    /// lets the `nil` through, `boring build` emits an `Option<isize>` for an `isize` (E0308), and the
    /// program is wrong either way when the item is absent. `context` completes "... `{context}` `T`".
    fn check_optional_into_plain(&mut self, value: &Expr, declared: &Type, context: &str, line: usize, col: usize) {
        if self.kernel_dispatch_only { return; }
        let Some(method) = self.optional_builtin_call(value) else { return };
        let Some((_, tyname)) = self.type_class(declared) else { return };
        let (absent, unwrap) = match method {
            "indexOf" => ("the item is absent", "`let int j = a.indexOf(x) else -1`, or `if let j = a.indexOf(x):`"),
            "first" | "last" => ("the array is empty", "`let T v = xs.first() else fallback`, or `if let v = xs.first():`"),
            "find" => ("nothing matches", "`let T v = xs.find(pred) else fallback`, or `if let v = xs.find(pred):`"),
            _ => ("the text is not a number", "`let int n = s.parseInt() else 0`, or `if let n = s.parseInt():`"),
        };
        self.error(
            format!(
                "`.{method}()` returns an optional (`nil` when {absent}), but its result is {context} `{tyname}`; \
                 fix: declare the type `{tyname}?`, or unwrap it first: {unwrap}"
            ),
            line, col,
        );
    }

    /// `first()`, `last()`, `find(pred)` and `pop()` of an array whose element is itself optional, and
    /// `get(k)` / `get(k, default)` of a dict whose value is, would be an optional of an optional:
    /// absent (`[]`), present but `nil` (`[nil, 2]`), present with a value. Boring has no `T??` --
    /// it is not even a type you can write -- and `boring run` represents both absences as
    /// `nil`, so the first two would be indistinguishable there while `boring build` tells them
    /// apart. Refused rather than guessed. A `pop()` whose result is discarded (`xs.pop()` as a
    /// statement) asks nothing of the result and stays allowed.
    fn check_nested_optional_element(&mut self, recv: &Expr, method: &str, nargs: usize, line: usize, col: usize) {
        if self.kernel_dispatch_only { return; }
        let is_array_method = matches!((method, nargs), ("first" | "last" | "pop", 0) | ("find", 1));
        let is_dict_get = method == "get" && (nargs == 1 || nargs == 2);
        if !is_array_method && !is_dict_get { return; }
        if method == "pop" && self.discarded_stmt_call == Some((line, col)) { return; }
        let Some(ty) = self.declared_receiver_type(recv) else { return };
        let ty = Self::strip_qualifiers(ty.without_mut()).clone();
        let elem = match &ty {
            Type::Array(e) | Type::ArrayN(e, _) | Type::ArrayNExpr(e, _) if is_array_method => Some(e),
            Type::Dict(_, v) if is_dict_get => Some(v),
            _ => None,
        };
        let Some(elem) = elem else { return };
        if !matches!(Self::strip_qualifiers(elem.without_mut()), Type::Optional(_)) { return; }
        let (what, fix) = match method {
            "get" => ("a dict whose values are optional",
                "test the key with `d.contains(k)`, then read `d[k]`, or keep a plain `{K=V}` dict"),
            "pop" => ("an array of optionals",
                "read the last element by index (`xs[xs.length - 1]`, after a `length` check) before removing it, \
                 or keep a plain `[T]` array; a `pop()` whose result is discarded is fine"),
            _ => ("an array of optionals",
                "look the element up by index (`xs[0]`, after a `length` check), or keep a plain `[T]` array"),
        };
        self.error(
            format!(
                "`.{method}()` on {what} would be an optional of an optional, which Boring has no type for \
                 (an absent element and a present `nil` could not be told apart); fix: {fix}"
            ),
            line, col,
        );
    }

    /// `try? f(x)` or `try? recv.m(x)` where the callee returns an optional (`T?`) but is not
    /// declared `throws`: `boring run` lets it through as a no-op, `boring build` emits `.ok()`
    /// on `Option<T>` (rustc E0599). `try?` converts a throwing call into an optional, but the
    /// callee already returns an optional.
    fn check_try_optional_not_throws(&mut self, e: &Expr, line: usize, col: usize) {
        if self.kernel_dispatch_only { return; }

        // Built-in optional calls (indexOf, first, last, find, parseInt, parseFloat*)
        if let Some(method) = self.optional_builtin_call(e) {
            self.error(
                format!(
                    "`try?` on `.{method}()`: `.{method}()` returns an optional and is not declared `throws`; \
                     `try?` converts a throwing call into an optional, not an optional into an optional; \
                     fix: call `.{method}()` directly without `try?`"
                ),
                line, col,
            );
            return;
        }

        // Dict .get(k) / .get(k, default)
        if let ExprKind::MethodCall(recv, method, args) = &e.kind {
            if method == "get" && (args.len() == 1 || args.len() == 2) {
                if let Some(ty) = self.declared_receiver_type(recv) {
                    if matches!(Self::strip_qualifiers(ty.without_mut()), Type::Dict(..)) {
                        self.error(
                            "`try?` on `.get()`: `.get()` returns an optional and is not declared `throws`; \
                             `try?` converts a throwing call into an optional, not an optional into an optional; \
                             fix: call `.get()` directly without `try?`",
                            line, col,
                        );
                        return;
                    }
                }
            }
        }

        // Free function call: f(...) or f<...>(...)
        let callee_name = match &e.kind {
            ExprKind::Call(callee, _) | ExprKind::GenericCall(callee, _, _) => match &callee.kind {
                ExprKind::Var(name) => Some(name.as_str()),
                _ => None,
            },
            _ => None,
        };
        if let Some(fn_name) = callee_name {
            if self.lookup(fn_name).is_none() && !self.fn_throws.contains(fn_name) {
                if let Some(ret_ty) = self.fn_returns_optional.get(fn_name) {
                    let ty_desc = crate::desugar_array_block::describe_type(ret_ty);
                    self.error(
                        format!(
                            "`try?` on `{fn_name}()`: `{fn_name}()` returns an optional (`{ty_desc}`) and is not declared `throws`; \
                             `try?` converts a throwing call into an optional, not an optional into an optional; \
                             fix: call `{fn_name}()` directly without `try?`"
                        ),
                        line, col,
                    );
                    return;
                }
            }
        }

        // Method call: recv.m(...)
        if let ExprKind::MethodCall(recv, method, _) = &e.kind {
            let user_struct = match self.arg_class(recv) {
                Some((ArgClass::User(s), _)) => Some(s),
                _ => match &recv.kind {
                    ExprKind::Var(v) if v == "self" => self.current_struct.clone(),
                    _ => None,
                },
            };
            if let Some(struct_name) = user_struct {
                let key = (struct_name, method.clone());
                if !self.method_throws.contains(&key) {
                    if let Some(ret_ty) = self.method_returns_optional.get(&key) {
                        let ty_desc = crate::desugar_array_block::describe_type(ret_ty);
                        self.error(
                            format!(
                                "`try?` on `.{method}()`: `.{method}()` returns an optional (`{ty_desc}`) and is not declared `throws`; \
                                 `try?` converts a throwing call into an optional, not an optional into an optional; \
                                 fix: call `.{method}()` directly without `try?`"
                            ),
                            line, col,
                        );
                    }
                }
            }
        }
    }

    fn check_method_arg_types(&mut self, recv: &Expr, method: &str, args: &[Arg]) {
        if args.iter().any(|a| a.spread || a.default_rest) { return; }
        let Some((ArgClass::User(s), _)) = self.arg_class(recv) else { return };
        let key = (s.clone(), method.to_string());
        let params: Vec<(String, Option<Type>)> = if let Some(overloads) = self.struct_methods.get(&key) {
            // Also declared in an imported file (`ext T:` here, `struct T` there, or the reverse): overloaded.
            if self.imported_methods.contains_key(&key) { return; }
            if overloads.len() != 1 || overloads[0].iter().any(|p| p.variadic) { return; }
            overloads[0].iter().map(|p| (p.name.clone(), p.ty.clone())).collect()
        } else if let Some(Some(ps)) = self.imported_methods.get(&key) {
            ps.clone()
        } else { return };
        self.report_arg_mismatches(&format!("{}.{}", s, method), &params, args);
    }

    fn report_arg_mismatches(&mut self, fname: &str, params: &[(String, Option<Type>)], args: &[Arg]) {
        let mut pos = 0;
        let mut found: Vec<(usize, String, String, String, usize, usize)> = Vec::new();
        let mut gpu_found: Vec<(usize, String, usize, usize)> = Vec::new();
        for a in args {
            let idx = match &a.label {
                Some(l) => params.iter().position(|p| &p.0 == l),
                None => { pos += 1; Some(pos - 1) }
            };
            let Some(i) = idx else { continue };
            let Some((pn, Some(pty))) = params.get(i) else { continue };
            let pty = match Self::strip_qualifiers(pty) {
                Type::Optional(inner) => (**inner).clone(),
                t => t.clone(),
            };
            if matches!(Self::gpu_resident_qual(&params[i].1), Some(OwnerQual::GpuUnified))
                && matches!(self.arg_gpu_resident_qual(&a.value), Some(OwnerQual::GpuGlobal))
            {
                gpu_found.push((i + 1, pn.clone(), a.value.line, a.value.col));
            }
            if self.kernel_dispatch_only { continue; }
            let Some((pc, pname)) = self.type_class(&pty) else { continue };
            let Some((ac, aname)) = self.arg_class(&a.value) else { continue };
            if pc == ac || (pc == ArgClass::Num && ac == ArgClass::Num) { continue; }
            found.push((i + 1, pn.clone(), pname, aname, a.value.line, a.value.col));
        }
        for (n, pn, pname, aname, line, col) in found {
            self.error(
                format!("argument {} of {} (parameter '{}') expects {}, got {}", n, fname, pn, pname, aname),
                line, col,
            );
        }
        for (n, pn, line, col) in gpu_found {
            self.error(
                format!(
                    "argument {} of {} (parameter '{}') expects `'kernel'unified` (host-visible), got a device-only `'kernel'global` value; \
                     only `'unified` -> `'global` is accepted (declare the source `'unified`)",
                    n, fname, pn,
                ),
                line, col,
            );
        }
    }

    /// docs/book.md "Parameter passing hierarchy" (`var` ≥ `mut` ≥ `let`): a `mut`/`var`
    /// parameter requires the caller's own argument binding to be at least as permissive,
    /// never less — passing a `let` binding into a `var` parameter, or a `let` binding
    /// into a `mut` one, is rejected instead of silently compiling (previously a
    /// documented gap: CLAUDE.md "Parameter passing hierarchy"). Best-effort and
    /// conservative like `check_collection_content_mutation`: only fires for a bare
    /// variable argument (`ExprKind::Var`) whose binding is statically known in the
    /// current scope — never guessed for a field, index, or call-result argument.
    fn check_call_mut_hierarchy(&mut self, callee: &Expr, args: &[Arg]) {
        if self.kernel_dispatch_only { return; }
        if args.iter().any(|a| a.spread || a.default_rest) { return; }
        let ExprKind::Var(name) = &callee.kind else { return };
        if self.fn_overloaded.contains(name.as_str()) || self.lookup(name).is_some() { return; }
        let (Some(mutflags), Some(arity)) = (self.fn_param_mut.get(name.as_str()), self.fn_arity.get(name.as_str())) else { return };
        if arity.variadic.is_some() || arity.param_names.len() != mutflags.len() { return; }
        let params: Vec<(String, bool, bool)> = arity.param_names.iter().cloned()
            .zip(mutflags.iter().cloned())
            .map(|(n, (m, r))| (n, m, r))
            .collect();
        self.report_mut_hierarchy_violations(&name.clone(), &params, args);
    }

    /// Method-call analogue of `check_call_mut_hierarchy`, reusing `struct_methods`'
    /// full `Param` list (mutable/rebindable already on hand, unlike the free-function
    /// path, which only tracks types in `fn_param_types` and needs `fn_param_mut`
    /// alongside it). Same restrictions as `check_method_arg_types`: skipped when the
    /// method is overloaded or also declared in an imported file (ambiguous without
    /// real argument-type resolution).
    fn check_method_mut_hierarchy(&mut self, recv: &Expr, method: &str, args: &[Arg]) {
        if self.kernel_dispatch_only { return; }
        if args.iter().any(|a| a.spread || a.default_rest) { return; }
        let Some((ArgClass::User(s), _)) = self.arg_class(recv) else { return };
        let key = (s.clone(), method.to_string());
        let params: Vec<(String, bool, bool)> = if let Some(overloads) = self.struct_methods.get(&key) {
            if self.imported_methods.contains_key(&key) { return; }
            if overloads.len() != 1 || overloads[0].iter().any(|p| p.variadic) { return; }
            overloads[0].iter().map(|p| (p.name.clone(), p.mutable, p.rebindable)).collect()
        } else { return };
        self.report_mut_hierarchy_violations(&format!("{}.{}", s, method), &params, args);
    }

    /// Shared by `check_call_mut_hierarchy` and `check_method_mut_hierarchy`: matches
    /// `args` to `params` (name, mutable, rebindable) the same positional/labeled way
    /// `report_arg_mismatches` does, then flags any bare-variable argument whose
    /// binding's hierarchy rank falls short of the matched parameter's.
    fn report_mut_hierarchy_violations(&mut self, fname: &str, params: &[(String, bool, bool)], args: &[Arg]) {
        let mut pos = 0;
        let mut found: Vec<(String, String, bool, BindingKind, usize, usize)> = Vec::new();
        for a in args {
            let idx = match &a.label {
                Some(l) => params.iter().position(|p| &p.0 == l),
                None => { pos += 1; Some(pos - 1) }
            };
            let Some(i) = idx else { continue };
            let Some((pname, mutable, rebindable)) = params.get(i) else { continue };
            let required = param_required_rank(*mutable, *rebindable);
            if required == 0 { continue; }
            let ExprKind::Var(arg_name) = &a.value.kind else { continue };
            let Some(binding) = self.lookup(arg_name) else { continue };
            // A loop/pattern/comprehension variable has no `mut`/`var` spelling: exempt.
            if binding.implicit || mut_hierarchy_rank(&binding.kind) >= required { continue; }
            found.push((arg_name.clone(), pname.clone(), *rebindable, binding.kind.clone(), a.value.line, a.value.col));
        }
        for (arg_name, pname, rebindable, actual, line, col) in found {
            let (need_kw, need_desc) = if rebindable { ("var", "`var` or `var mut`") } else { ("mut", "`mut` or `var mut`") };
            let actual_desc = match actual {
                BindingKind::Let => "immutable (`let`)",
                BindingKind::Lazy => "`lazy` (write-once, not rebindable)",
                BindingKind::Mut => "`mut` (fixed, not rebindable)",
                BindingKind::Var => unreachable!("rank 2 always satisfies any required rank"),
            };
            self.error(
                format!(
                    "cannot pass `{arg_name}` ({actual_desc}) to the `{need_kw}` parameter `{pname}` of `{fname}`: \
                     the caller's own binding must be at least as permissive (`var` ≥ `mut` ≥ `let`); \
                     fix: declare `{arg_name}` as {need_desc}"
                ),
                line, col,
            );
        }
    }

    /// The GPU residency qualifier (`GpuUnified`/`GpuGlobal`) written on a type, looking through `mut`.
    fn gpu_resident_qual(ty: &Option<Type>) -> Option<OwnerQual> {
        fn go(t: &Type) -> Option<OwnerQual> {
            match t {
                Type::Qualified(_, q @ (OwnerQual::GpuUnified | OwnerQual::GpuGlobal)) => Some(q.clone()),
                Type::Qualified(i, _) | Type::Mut(i) => go(i),
                _ => None,
            }
        }
        go(ty.as_ref()?)
    }

    /// Best-effort residency qualifier of a call argument: a bound variable's declared type, or
    /// `obj.field` where `obj` is a variable of a known user struct type. `None` when not evident.
    fn arg_gpu_resident_qual(&self, e: &Expr) -> Option<OwnerQual> {
        match &e.kind {
            ExprKind::Var(n) => Self::gpu_resident_qual(&self.lookup(n)?.ty),
            ExprKind::Field(obj, f) => {
                let ExprKind::Var(v) = &obj.kind else { return None };
                let mut ty = self.lookup(v)?.ty.clone()?;
                while let Type::Mut(i) | Type::Qualified(i, _) = ty { ty = *i; }
                let Type::Named(sn) = ty else { return None };
                let fty = self.struct_field_types.get(&sn)?.iter().find(|(n, _)| n == f)?.1.clone();
                Self::gpu_resident_qual(&Some(fty))
            }
            _ => None,
        }
    }

    fn check_call_arity(&mut self, callee: &Expr, args: &[Arg], line: usize, col: usize) {
        if self.kernel_dispatch_only { return; }
        let ExprKind::Var(name) = &callee.kind else { return };
        if self.fn_overloaded.contains(name.as_str()) { return; }
        if self.lookup(name).is_some() { return; }
        // Cloned rather than borrowed: every branch below needs `&mut self`
        // (via `self.warning`), which a live borrow of `self.fn_arity` would
        // otherwise conflict with.
        let Some(arity) = self.fn_arity.get(name.as_str()).cloned() else { return };
        if args.iter().any(|a| a.spread || a.default_rest) { return; }

        let n_pos = args.iter().filter(|a| a.label.is_none()).count();

        if arity.variadic.is_none() && n_pos > arity.param_names.len() {
            self.warning(
                format!(
                    "too many positional arguments in call to '{}': expected at most {}, got {}",
                    name, arity.param_names.len(), n_pos,
                ),
                line, col,
            );
            // Positional overflow alone already makes every position-based
            // conclusion below unreliable — stop rather than pile on a second,
            // less useful diagnostic about the same call.
            return;
        }

        let mut bound = vec![false; arity.param_names.len()];
        for slot in bound.iter_mut().take(n_pos) { *slot = true; }

        for a in args {
            let Some(label) = &a.label else { continue };
            if arity.variadic.as_deref() == Some(label.as_str()) { continue; }
            match arity.param_names.iter().position(|n| n == label) {
                None => {
                    self.warning(
                        format!("unknown labeled argument '{}' in call to '{}'", label, name),
                        line, col,
                    );
                }
                Some(p) if bound[p] => {
                    self.warning(
                        format!("argument '{}' is bound twice in call to '{}'", label, name),
                        line, col,
                    );
                }
                Some(p) => bound[p] = true,
            }
        }

        for (i, pname) in arity.param_names.iter().enumerate() {
            if !bound[i] && !arity.has_default[i] {
                // A hard error, unlike the three cases above: a missing
                // required argument never yields a working program on any
                // path (`boring build` emits Rust that rustc rejects with
                // E0061, `boring run` binds the slot to an undeclared `nil`),
                // and as a warning it once let a dropped argument reach CI
                // in boring-self-interpreter unnoticed. A `T?` parameter
                // without `= nil` is still required — Boring has no implicit
                // `nil` default (docs/book.md "Default parameters").
                self.error(
                    format!("missing required argument '{}' in call to '{}'", pname, name),
                    line, col,
                );
            }
        }
    }

    // ── Statements ────────────────────────────────────────────────────────────

    fn check_stmt(&mut self, stmt: &Stmt) {
        self.depth += 1;
        if self.depth > MAX_CHECK_DEPTH {
            self.depth -= 1;
            self.error(
                format!("statement nested too deeply (limit: {})", MAX_CHECK_DEPTH),
                0, 0,
            );
            return;
        }
        self.check_stmt_inner(stmt);
        self.depth -= 1;
    }

    fn check_stmt_inner(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(s) => self.check_let_stmt(s),
            Stmt::LetDestructure(s) => self.check_let_destructure(s),
            Stmt::Expr(e)      => {
                self.discarded_stmt_call = Some((e.line, e.col));
                self.check_expr(e);
                self.discarded_stmt_call = None;
            }
            Stmt::Return(r)    => {
                if let Some(v) = &r.value {
                    self.check_expr(v);
                    if let Some(rt) = self.current_return_ty.clone() {
                        self.check_dot_variant(v, &rt);
                        self.check_optional_into_plain(v, &rt, "returned from a function declared to return", v.line, v.col);
                    }
                }
            }
            Stmt::Throw(t)     => { if let Some(v) = &t.value { self.check_expr(v); } }
            Stmt::If(s)        => self.check_if(s),
            Stmt::IfLet(s)     => self.check_if_let(s),
            Stmt::While(s)     => {
                self.check_expr(&s.condition);
                self.check_block(&s.body);
            }
            Stmt::WhileLet(s)  => {
                self.check_expr(&s.value);
                // Self-referencing shorthand: `while let v:` ≡ `while let v = v:`
                // (book.md) — the loop-bound name IS the outer binding (unwrapped),
                // so it inherits the outer binding's actual mutability instead of
                // the fixed `Let` every other while-let form gets. Otherwise a body
                // reassignment (the documented idiom for advancing to the next
                // value, e.g. a stdin read loop) is wrongly rejected as an assignment
                // to an immutable binding even when the outer variable was `var`.
                let self_shorthand = s.pattern.is_none()
                    && matches!(&s.value.kind, ExprKind::Var(n) if n == &s.name);
                let outer_kind = if self_shorthand {
                    self.lookup(&s.name).map(|b| b.kind.clone())
                } else {
                    None
                };
                self.push_scope();
                self.define(&s.name, outer_kind.unwrap_or(BindingKind::Let));
                self.check_block_in_current_scope(&s.body);
                self.pop_scope();
            }
            Stmt::DoWhile(s)   => {
                self.check_block(&s.body);
                self.check_expr(&s.condition);
            }
            Stmt::Loop(s)      => self.check_block(&s.body),
            Stmt::For(s)       => {
                if let Some(k) = &s.key {
                    self.error(
                        "`for … with <key>` is only valid directly inside a trailing array-block \
                         that collects views (e.g. `Column:`); an ordinary loop has no iteration identity",
                        k.line, k.col,
                    );
                }
                self.check_expr(&s.iterable);
                self.push_scope();
                for v in &s.vars { self.define_implicit(v); }
                if let Some(w) = &s.where_expr {
                    self.check_expr(w);
                }
                self.check_block_in_current_scope(&s.body);
                self.pop_scope();
            }
            Stmt::Match(s)     => self.check_match_stmt(s),
            Stmt::Guard(s)     => {
                match &s.cond {
                    GuardCond::Expr(e)      => self.check_expr(e),
                    GuardCond::Clauses(cs)  => self.check_cond_clauses(cs),
                }
                self.check_block(&s.else_body);
            }
            Stmt::Try(s)       => {
                self.check_block(&s.body);
                for clause in &s.catch_clauses { self.check_block(&clause.body); }
            }
            Stmt::Defer(body)  => self.check_block(body),
            Stmt::Yield(e, _)  => self.check_expr(e),
            Stmt::Wait(e, _)   => self.check_expr(e),
            Stmt::Break(_, v)  => { if let Some(e) = v { self.check_expr(e); } }
            Stmt::Fn(f)        => self.check_fn(f),
            Stmt::Struct(s)    => self.check_struct(s),
            Stmt::Enum(e)      => self.check_enum(e),
            Stmt::Mod(m)       => { for i in &m.items { self.check_item(i); } }
            Stmt::Continue(_) | Stmt::Alias(_) | Stmt::Comment(_) => {}
            Stmt::KernelBlock(s) => {
                self.check_dead_code(&s.body);
                for stmt in &s.body { self.check_stmt(stmt); }
            }
            Stmt::With(s) => self.check_with_stmt(s),
        }
    }

    fn check_entity_spawn_args(&mut self, args: &[Arg]) {
        for a in args {
            if a.label.as_deref() == Some("children") {
                if let ExprKind::Array(items) = &a.value.kind {
                    for item in items {
                        match &item.kind {
                            ExprKind::Call(callee, child_args)
                                if matches!(&callee.kind, ExprKind::Var(n) if n == "Entity") =>
                            {
                                self.check_entity_spawn_args(child_args);
                            }
                            _ => {
                                self.error(
                                    "children of `Entity(...)` must be `Entity(...)` expressions".to_string(),
                                    item.line,
                                    item.col,
                                );
                                self.check_expr(item);
                            }
                        }
                    }
                } else {
                    self.error(
                        "`children` of `Entity(...)` must be a list of `Entity(...)` expressions".to_string(),
                        a.value.line,
                        a.value.col,
                    );
                }
            } else {
                self.check_expr(&a.value);
            }
        }
    }

    fn check_scheduled_entity_let(&mut self, s: &LetStmt) -> bool {
        if !s.has_schedule_attr() {
            return false;
        }
        self.check_startup_entity_let(s, true);
        true
    }

    fn check_startup_entity_let(&mut self, s: &LetStmt, require_startup_attr: bool) {
        if require_startup_attr {
            let has_non_startup = s.attrs.iter().any(|a| {
                matches!(
                    a.name.to_ascii_lowercase().as_str(),
                    "update" | "fixedupdate" | "fixed_update" | "postupdate" | "post_update" | "render"
                ) || (a.name.eq_ignore_ascii_case("schedule")
                    && (a.args.is_empty() || a.args.iter().any(|x| !x.eq_ignore_ascii_case("startup"))))
            });
            let has_startup_attr = s.attrs.iter().any(|a| {
                a.name.eq_ignore_ascii_case("startup")
                    || (a.name.eq_ignore_ascii_case("schedule")
                        && a.args.iter().any(|x| x.eq_ignore_ascii_case("startup")))
            });
            if has_non_startup || !has_startup_attr {
                self.error(
                    "`@schedule(...)` on a `let` binding only supports `Startup` (recurring schedules like `Update` or `FixedUpdate` are not allowed)".to_string(),
                    s.line,
                    s.col,
                );
            }
        }
        if !matches!(s.binding, BindingKind::Let) || s.var_mut {
            self.error(
                if require_startup_attr {
                    "`@schedule(Startup)` entity declarations must use `let`, not `var` or `mut`".to_string()
                } else {
                    "module-level `Entity(...)` declarations must use `let`, not `var` or `mut`".to_string()
                },
                s.line,
                s.col,
            );
        }
        if let Some(ty) = &s.ty {
            if ty.name() != Some("Entity") {
                self.error(
                    "`@schedule(Startup)` entity binding must have type `Entity`".to_string(),
                    s.line,
                    s.col,
                );
            }
        }
        let is_entity_call = match &s.value {
            Some(v) => match &v.kind {
                ExprKind::Call(callee, args) => {
                    if matches!(&callee.kind, ExprKind::Var(n) if n == "Entity") {
                        self.check_entity_spawn_args(args);
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            },
            None => false,
        };
        if !is_entity_call {
            self.error(
                "`@schedule(Startup)` on a `let` binding requires an `Entity(...)` initializer".to_string(),
                s.line,
                s.col,
            );
            if let Some(v) = &s.value {
                self.check_expr(v);
            }
        }
        self.define_let(
            &s.name,
            BindingKind::Let,
            false,
            Some(Type::Named("Entity".to_string())),
            None,
        );
    }

    fn check_let_stmt(&mut self, s: &LetStmt) {
        if self.check_scheduled_entity_let(s) {
            return;
        }
        self.check_static_provenance(&s.ty, s.value.as_ref(), s.line, s.col);
        self.check_mut_constraints(&s.binding, s.var_mut, &s.ty, &s.value, s.line, s.col);
        self.check_set_mut_constraint(&s.ty, s.line, s.col);
        self.check_atomic_compatibility(&s.ty, s.line, s.col);
        self.check_observed_compatibility(&s.ty, s.line, s.col);
        if let Some(v) = &s.value { self.check_expr(v); }
        if let (Some(ty), Some(v)) = (&s.ty, &s.value) {
            self.check_dot_variant(v, ty);
            self.check_optional_into_plain(v, ty, &format!("stored in `{}`, declared", s.name), v.line, v.col);
        }
        // Labeled multi-dim array cross-label check — only when this `let` has
        // an explicit type annotation to check the initializer against.
        if let (Some(target_ty), Some(v)) = (&s.ty, &s.value) {
            if let Some(source_ty) = self.static_labeled_array_type(v) {
                self.check_label_compat(v, &source_ty, target_ty, s.line, s.col);
            }
        }
        self.define_let(&s.name, s.binding.clone(), s.var_mut, s.ty.clone(), s.value.as_ref());
    }

    /// Tuple analogue of `define_let`'s interprocedural case: if `s.value` is a call
    /// to a `fn_returns_resident_tuple` function, a destructured binding at a
    /// resident tuple position stays resident only with an *explicit*
    /// `'kernel'unified`/`'kernel'global` opt-in annotation (e.g. `let
    /// ([float]'kernel'unified sa, ...) = mha_step_gpu(...)`) — the opposite default
    /// from the single-value interprocedural case (`let fc = linear_gpu(...)`
    /// stays resident with *no* annotation at all). Tuple destructuring predates
    /// this residency feature everywhere in real code, so every existing
    /// unannotated `let (a, b, c) = some_tuple_fn(...)` was written expecting a
    /// plain, already-materialized value it can index/iterate immediately — an
    /// opt-in default would silently change that. Confirmed against a real
    /// `cargo check` failure otherwise: `test_math_gpu.br`'s `let (step_out, ...) =
    /// mha_step_gpu(...)` indexes `step_out` right away with no annotation, which
    /// only compiles if the default is "materialize unless told otherwise".
    fn check_let_destructure(&mut self, s: &LetDestructureStmt) {
        self.check_expr(&s.value);
        let tuple_flags: Option<Vec<bool>> = match &s.value.kind {
            ExprKind::Call(callee, _) => match &callee.kind {
                ExprKind::Var(fn_name) => self.fn_returns_resident_tuple.get(fn_name).cloned(),
                _ => None,
            },
            _ => None,
        };
        // Corresponding tuple-literal element, when the RHS is a literal tuple —
        // lets each slot's `mut` constraints see an inferred-type value the same
        // way a plain `let_stmt`'s `check_scalar_mut_constraint`/
        // `check_tuple_mut_constraint` already do for `mut t = (1, 2)`.
        let literal_elems: Option<&Vec<Expr>> = match &s.value.kind {
            ExprKind::Tuple(elems) => Some(elems),
            _ => None,
        };
        for (i, b) in s.bindings.iter().enumerate() {
            if b.bare_unmarked_after_keyworded_sibling {
                self.warning(
                    format!(
                        "`{}` is unmarked in a bare destructure right after a differently-keyworded slot — it defaults to plain `let`, not the previous slot's keyword; write it explicitly if that's not what you meant",
                        b.name,
                    ),
                    s.line, s.col,
                );
            }
            if b.name != "_" {
                let elem_value = literal_elems.and_then(|elems| elems.get(i)).cloned();
                self.check_mut_constraints(&b.binding, b.var_mut, &b.ty, &elem_value, s.line, s.col);
                self.check_set_mut_constraint(&b.ty, s.line, s.col);
                self.check_atomic_compatibility(&b.ty, s.line, s.col);
                self.check_observed_compatibility(&b.ty, s.line, s.col);
            }
            if b.name == "_" { continue; }
            let position_resident = tuple_flags.as_ref().and_then(|f| f.get(i).copied()).unwrap_or(false);
            let has_explicit_resident_ty = b.ty.as_ref().map(|t| t.gpu_resident_qual().is_some()).unwrap_or(false);
            let resident_from_field = position_resident && has_explicit_resident_ty;
            if let Some(scope) = self.scopes.last_mut() {
                // Each slot's own resolved binding, not the statement's overall
                // one (they can now differ per-element — docs/book.md
                // §4).
                scope.insert(b.name.clone(), Binding {
                    kind: b.binding.clone(),
                    ty: b.ty.clone(),
                    resident_from_field,
                    kernel_type: None,
                    ctor_type: None,
                    builtin_collection: b.ty.as_ref().is_some_and(is_builtin_collection_type),
                    content_mutable: crate::ast::binding_grants_mut(&b.binding, b.var_mut, b.ty.as_ref()),
                    implicit: false,
                });
            }
        }
    }

    fn check_if(&mut self, s: &IfStmt) {
        for (cond, body) in &s.branches {
            self.check_expr(cond);
            self.check_block(body);
        }
        if let Some(body) = &s.else_body { self.check_block(body); }
    }

    fn check_if_let(&mut self, s: &IfLetStmt) {
        self.push_scope();
        self.check_cond_clauses(&s.clauses);
        self.check_block_in_current_scope(&s.then_body);
        self.pop_scope();
        for branch in &s.elif_branches {
            self.push_scope();
            self.check_cond_clauses(&branch.clauses);
            self.check_block_in_current_scope(&branch.body);
            self.pop_scope();
        }
        if let Some(body) = &s.else_body { self.check_block(body); }
    }

    fn check_cond_clauses(&mut self, clauses: &[CondClause]) {
        for clause in clauses {
            match clause {
                CondClause::Expr(e)       => self.check_expr(e),
                CondClause::Let(name, e)  => {
                    self.check_expr(e);
                    self.define_implicit(name);
                }
                CondClause::LetPat(_, e)  => self.check_expr(e),
            }
        }
    }

    // ── Match exhaustiveness (`bool` / optional subjects) ───────────────────────
    //
    // Universal to Boring's own control-flow model: a non-exhaustive match
    // silently no-ops as a statement (`interpreter::exec::exec_match` falls
    // through and returns `Ok(())`) or silently evaluates to `Nil` as an
    // expression (`interpreter::eval_expr::eval_match_expr`) in `boring run`,
    // and raises rustc E0004 in `boring build` — a real behavioral divergence
    // between the two backends for the same bug. Scoped to the subject shapes
    // this checker can verify without real type inference — a subject
    // statically known to be `bool` (a boolean literal, a comparison/logical/
    // identity expression, or a `Var` whose declared type is `bool`), an
    // optional (`T?`, a `Var` whose declared type is `Type::Optional`), or a
    // user-declared enum (a `Var` whose declared type resolves to a name in
    // the `enums` registry — see `check_enum_match_exhaustiveness` further
    // down for full variant-coverage tracking).
    //
    // An arm with a `guard` clause never counts toward covering its
    // pattern(s) — the guard may reject it at runtime, exactly like real
    // Rust's own match-guard semantics (a guarded arm alone never satisfies
    // rustc's exhaustiveness check either). A guard-free `Pattern::Wildcard`/
    // `Pattern::Bind(_)` anywhere covers every remaining case unconditionally
    // — deliberately not required to be the *last* arm, since this checker
    // has no reachability analysis and reachability of earlier arms isn't
    // this check's job.
    fn check_match_exhaustiveness(&mut self, m: &MatchStmt) {
        if self.kernel_dispatch_only { return; }
        match self.static_bool_or_optional_subject(&m.subject) {
            Some(true) => { self.check_bool_match_exhaustiveness(m); return; }
            Some(false) => { self.check_optional_match_exhaustiveness(m); return; }
            None => {}
        }
        if let Some(enum_name) = self.static_enum_subject(&m.subject) {
            self.check_enum_match_exhaustiveness(m, &enum_name);
        }
    }

    /// The user-declared enum name a subject is statically known to be an
    /// instance of, when this checker can tell — same `Var`-only, best-effort
    /// limitation as `static_bool_or_optional_subject` (not a type-checker).
    /// Peels `mut`/ownership-qualifier wrappers first (`Color'actor c` still
    /// resolves to `Color`) via the same helpers `check_label_compat` uses.
    fn static_enum_subject(&self, expr: &Expr) -> Option<String> {
        let ExprKind::Var(name) = &expr.kind else { return None; };
        let ty = self.lookup(name)?.ty.as_ref()?;
        match Self::strip_qualifiers(ty.without_mut()) {
            Type::Named(n) if self.enums.contains_key(n) => Some(n.clone()),
            Type::Generic(n, _) if self.enums.contains_key(n) => Some(n.clone()),
            _ => None,
        }
    }

    /// Full variant-coverage exhaustiveness for a user-declared enum, the
    /// generalization `check_bool_match_exhaustiveness`/
    /// `check_optional_match_exhaustiveness` were deliberately scoped short of
    /// until the `enums` registry (name -> variant names, collected up front
    /// like `kernel_decls`) existed to back it. Same guard-arm semantics as
    /// the other two: a guarded arm never counts toward
    /// coverage on its own. A qualified pattern (`Error.Expired`, stored as
    /// `Pattern::Variant("Error::Expired", _)` — see the parser) is matched by
    /// its trailing segment only; a qualifier naming a different enum than the
    /// subject's is not cross-checked here; at worst this under-reports rather
    /// than false-positives, same conservative direction as every other check
    /// in this family.
    fn check_enum_match_exhaustiveness(&mut self, m: &MatchStmt, enum_name: &str) {
        let Some(variants) = self.enums.get(enum_name) else { return; };
        if variants.is_empty() { return; }
        let mut covered: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut has_wild = false;
        for arm in &m.arms {
            if arm.guard.is_some() { continue; }
            for pat in &arm.patterns {
                match pat {
                    Pattern::Variant(name, _) => {
                        covered.insert(name.rsplit("::").next().unwrap_or(name));
                    }
                    Pattern::Wildcard | Pattern::Bind(_) => has_wild = true,
                    _ => {}
                }
            }
        }
        if has_wild { return; }
        let missing: Vec<&str> = variants.iter()
            .map(|v| v.as_str())
            .filter(|v| !covered.contains(v))
            .collect();
        if missing.is_empty() { return; }
        let noun = if missing.len() > 1 { "variants" } else { "variant" };
        self.warning(
            format!("non-exhaustive match over `{enum_name}`: missing {noun} `{}`", missing.join("`, `")),
            m.line, m.col,
        );
    }

    /// `Some(true)` for a subject statically known to be `bool`, `Some(false)`
    /// for one statically known to be an optional (`T?`), `None` when this
    /// checker can't tell (not a type-checker — best-effort, same limitation
    /// as `Binding.ty` elsewhere in this file).
    fn static_bool_or_optional_subject(&self, expr: &Expr) -> Option<bool> {
        match &expr.kind {
            ExprKind::Bool(_) => Some(true),
            ExprKind::BinOp(BinOp::Eq | BinOp::NotEq | BinOp::RefEq | BinOp::Lt | BinOp::Gt
                | BinOp::LtEq | BinOp::GtEq | BinOp::And | BinOp::Or
                | BinOp::Is | BinOp::IsNot, _, _) => Some(true),
            ExprKind::UnaryOp(UnaryOp::Not, _) => Some(true),
            ExprKind::Var(name) => {
                let ty = self.lookup(name)?.ty.as_ref()?.without_mut();
                match ty {
                    Type::Bool => Some(true),
                    Type::Named(n) if n == "bool" => Some(true),
                    Type::Optional(_) => Some(false),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn check_bool_match_exhaustiveness(&mut self, m: &MatchStmt) {
        let (mut has_true, mut has_false, mut has_wild) = (false, false, false);
        for arm in &m.arms {
            if arm.guard.is_some() { continue; }
            for pat in &arm.patterns {
                match pat {
                    Pattern::Lit(LitPattern::Bool(true))  => has_true = true,
                    Pattern::Lit(LitPattern::Bool(false)) => has_false = true,
                    Pattern::Wildcard | Pattern::Bind(_)  => has_wild = true,
                    _ => {}
                }
            }
        }
        if has_wild || (has_true && has_false) { return; }
        let missing = match (has_true, has_false) {
            (true, false) => "false",
            (false, true) => "true",
            _ => "true and false",
        };
        self.warning(
            format!("non-exhaustive match over `bool`: missing case `{}`", missing),
            m.line, m.col,
        );
    }

    fn check_optional_match_exhaustiveness(&mut self, m: &MatchStmt) {
        let (mut has_some, mut has_none, mut has_wild) = (false, false, false);
        for arm in &m.arms {
            if arm.guard.is_some() { continue; }
            for pat in &arm.patterns {
                match pat {
                    Pattern::Some(_)                     => has_some = true,
                    Pattern::None                         => has_none = true,
                    Pattern::Wildcard | Pattern::Bind(_)  => has_wild = true,
                    _ => {}
                }
            }
        }
        if has_wild || (has_some && has_none) { return; }
        let missing = match (has_some, has_none) {
            (true, false) => "nil",
            (false, true) => "a present value",
            _ => "a present value and nil",
        };
        self.warning(
            format!("non-exhaustive match over an optional: missing case `{}`", missing),
            m.line, m.col,
        );
    }

    fn check_match_stmt(&mut self, s: &MatchStmt) {
        self.check_expr(&s.subject);
        self.check_match_exhaustiveness(s);
        for arm in &s.arms {
            if let Some(g) = &arm.guard { self.check_expr(g); }
            self.push_scope();
            for pat in &arm.patterns {
                bind_in_pattern(pat, arm.line, arm.col, &mut |name, _line, _col| {
                    self.define_implicit(name);
                });
            }
            match &arm.body {
                MatchBody::Expr(e)      => self.check_expr(e),
                MatchBody::Block(stmts) => self.check_block_in_current_scope(stmts),
            }
            self.pop_scope();
        }
    }

    // ── Block helpers ─────────────────────────────────────────────────────────

    fn check_block(&mut self, stmts: &[Stmt]) {
        self.check_dead_code(stmts);
        self.push_scope();
        self.check_stmts_must_use(stmts);
        self.pop_scope();
    }

    fn check_block_in_current_scope(&mut self, stmts: &[Stmt]) {
        self.check_dead_code(stmts);
        self.check_stmts_must_use(stmts);
    }

    /// Checks each statement, flagging a bare call whose non-void result is discarded.
    /// The block's last statement is exempt: it may be the tail value (`boring run`
    /// treats it as the function's result), and without type inference a miss there is
    /// only a false negative.
    fn check_stmts_must_use(&mut self, stmts: &[Stmt]) {
        for (i, stmt) in stmts.iter().enumerate() {
            if i + 1 < stmts.len() {
                if let Stmt::Expr(e) = stmt { self.check_discarded_call(e); }
            }
            self.check_stmt(stmt);
        }
    }

    /// Must-use (CHANGELOG: bare non-void call results are a compile-time
    /// error): same message as the interpreter. Only fires when the callee is known
    /// statically (free fn, or method on a variable of a known user struct).
    fn check_discarded_call(&mut self, e: &Expr) {
        if self.kernel_dispatch_only { return; }
        let hit = match &e.kind {
            ExprKind::Call(callee, _) => match &callee.kind {
                ExprKind::Var(n) => self.lookup(n).is_none()
                    && self.nonvoid_fns.contains(n.as_str()) && !self.void_fns.contains(n.as_str())
                    && !self.imported_fns.contains_key(n.as_str()),
                _ => false,
            },
            ExprKind::MethodCall(recv, m, _) => match self.arg_class(recv) {
                Some((ArgClass::User(s), _)) => {
                    let key = (s, m.clone());
                    self.nonvoid_methods.contains(&key) && !self.void_methods.contains(&key)
                        && !self.imported_methods.contains_key(&key)
                }
                _ => false,
            },
            _ => false,
        };
        if hit {
            self.error("return value discarded — bind it with `let`, discard with `_ = f()`", e.line, e.col);
        }
    }

    // ── Dead / unreachable code ─────────────────────────────────────────────────
    //
    // Universal to Boring's own control-flow model, not a Rust artifact: a
    // statement that structurally can never run is a real bug (or at best a
    // leftover) regardless of target language. Purely structural — no type
    // inference needed, see `stmt_always_exits`'s own doc comment for exactly
    // what is and isn't recognized as "always exits". A non-fatal warning
    // (`Checker::warning`, previously a ready-but-unused extension point — see
    // its own doc comment) rather than a hard error: unlike e.g. the
    // `'owned`-use-after-move check, dead code doesn't by itself make a Boring
    // program fail to run or transpile, so this stays advisory. Called from
    // `check_block`/`check_block_in_current_scope` (covering every nested
    // block — if/elif/else branches, loop bodies, match-arm blocks, `try`/
    // `catch`/`guard`/`defer`/`with` bodies) plus every top-level body walk
    // that doesn't route through either of those (`check_fn`, `check_init`,
    // `check_set_decl`, `check_as_decl`, `Stmt::KernelBlock`).
    fn check_dead_code(&mut self, stmts: &[Stmt]) {
        if self.kernel_dispatch_only { return; }
        for (i, stmt) in stmts.iter().enumerate() {
            if stmt_always_exits(stmt) {
                if let Some(next) = stmts.get(i + 1) {
                    let (line, col) = stmt_line_col(next);
                    // `while true:`/`do...while true:` are dead-in-Boring-semantics the
                    // same way a bare `loop:` with no break is (see `stmt_settles`), but
                    // unlike `loop:` — which the transpiler lowers straight to a Rust
                    // `loop { }` that rustc itself recognizes as diverging (`!`) — a Boring
                    // `while true:` transpiles to a literal Rust `while true { }`, which
                    // rustc's own divergence analysis never gives the `!` treatment to
                    // regardless of the condition (a well-known Rust quirk); a `do...while`
                    // lowers to `loop { ...; if !(cond) { break; } }`, so it always carries
                    // a syntactic `break` rustc sees, denying `!` there too. So today,
                    // deleting the dead statement after one of these two forms specifically
                    // would currently break `boring build`, even though the statement never
                    // runs — confirmed against real code: scratch-boring's
                    // `interpreter.br` keeps exactly such a trailing fallback with a comment
                    // explaining this exact tradeoff. Say so, rather than giving advice that
                    // would regress a real `boring build`.
                    let caveat = match stmt {
                        Stmt::While(w) if is_literal_true(&w.condition) => Some(
                            "; note: unlike a bare `loop:`, today's transpiler lowers `while \
                             true:` to a literal Rust `while true { }`, which rustc does not \
                             recognize as diverging — removing this statement may currently \
                             break `boring build` even though it never runs",
                        ),
                        Stmt::DoWhile(d) if is_literal_true(&d.condition) => Some(
                            "; note: today's transpiler's `do...while` lowering always emits a \
                             Rust `break`, so rustc does not recognize this loop as diverging \
                             either — removing this statement may currently break `boring \
                             build` even though it never runs",
                        ),
                        _ => None,
                    };
                    self.warning(
                        format!(
                            "unreachable code: control flow can never reach this statement — \
                             the statement above it always returns, throws, breaks, or \
                             continues{}",
                            caveat.unwrap_or(""),
                        ),
                        line, col,
                    );
                }
                // One warning per dead-code region is enough — don't cascade a
                // warning for every further statement in the same now-dead tail.
                return;
            }
        }
    }

    // ── Expressions ───────────────────────────────────────────────────────────

    fn check_expr(&mut self, expr: &Expr) {
        if tensor::is_tensor_call(expr) {
            self.check_host_tensor_call(expr);
            return;
        }
        match &expr.kind {
            // ── Assignment — the core immutability check ──────────────────
            ExprKind::Assign(lhs, rhs) => {
                self.check_expr(rhs);
                self.check_assign_target(lhs, expr.line, expr.col);
                // Still recurse into lhs for nested expressions (e.g. index sub-expr).
                match &lhs.kind {
                    ExprKind::Var(_) => {}
                    _ => self.check_expr(lhs),
                }
                // Labeled multi-dim array cross-label check — best-effort, only
                // fires when the target `Var`'s declared type is statically known.
                if let ExprKind::Var(name) = &lhs.kind {
                    let target_ty = self.lookup(name).and_then(|b| b.ty.clone());
                    if let Some(target_ty) = target_ty {
                        if let Some(source_ty) = self.static_labeled_array_type(rhs) {
                            self.check_label_compat(rhs, &source_ty, &target_ty, expr.line, expr.col);
                        }
                    }
                }
            }
            ExprKind::QuestionAssign(lhs, rhs) => {
                // `?=` is always legal (lazy initialisation / nil-coalescing).
                self.check_expr(rhs);
                self.check_expr(lhs);
            }

            // ── Recurse into sub-expressions ──────────────────────────────
            ExprKind::BinOp(_, l, r) => { self.check_expr(l); self.check_expr(r); }
            ExprKind::UnaryOp(_, e)  => self.check_expr(e),
            ExprKind::Field(e, _) => self.check_expr(e),
            ExprKind::OptionalField(e, _) => self.check_expr(e),
            ExprKind::Index(obj, idx) => {
                self.check_expr(obj);
                self.check_expr(idx);
            }
            ExprKind::LabeledIndex(obj, args) => {
                self.check_expr(obj);
                for a in args { self.check_expr(&a.value); }
            }
            ExprKind::Call(callee, args) => {
                self.check_expr(callee);
                // `k(block = ...)` inside a `kernel:` block is a dispatch call, not a
                // constructor call (a constructor's callee is the kernel TYPE name,
                // e.g. `Scale(data)`; only an actual instance VARIABLE bound to a
                // known kernel type can reach here as `callee`) -- see
                // `check_kernel_dispatch_qualifier`'s doc for why this needs checking.
                // Note: `ExprKind::KernelLaunch` looks like the obvious place for this
                // (and is also checked there, defensively), but the parser never
                // actually constructs that node for the `kernel:` block's `k(...)`
                // call sites -- they parse as an ordinary `Call`, confirmed by
                // grepping every parser file for `KernelLaunch` construction (none).
                self.check_kernel_dispatch_qualifier(callee, expr.line, expr.col);
                self.check_launch_placement(callee, args);
                self.check_removed_device_syntax(callee, expr.line, expr.col);
                self.check_call_arity(callee, args, expr.line, expr.col);
                self.check_call_dot_variants(callee, args);
                self.check_call_arg_types(callee, args);
                self.check_call_mut_hierarchy(callee, args);
                // A resident value passed as a bare argument at a position the callee
                // is known to consume residently (`fn_gpu_arg_params`, populated by
                // `scan_fn_gpu_arg_params`) is legal without `with` first — that's the
                // whole point of the interprocedural carve-out (docs/scoped-access-
                // blocks.md's "Kernel Constructor Interaction"). Every other
                // host-materializing use of a resident `Var` still bottoms out at the
                // `ExprKind::Var` leaf below and gets flagged as usual.
                let gpu_arg_positions: Option<Vec<bool>> = match &callee.kind {
                    ExprKind::Var(n) => self.fn_gpu_arg_params.get(n.as_str()).cloned(),
                    _ => None,
                };
                for (i, a) in args.iter().enumerate() {
                    let carved_out = matches!(&a.value.kind, ExprKind::Var(_))
                        && gpu_arg_positions.as_ref().map(|flags| flags.get(i).copied().unwrap_or(false)).unwrap_or(false);
                    if !carved_out {
                        self.check_expr(&a.value);
                    }
                    // Use-after-move: this argument is a bare `Var` landing on a
                    // committed-`'owned` constructor init-param/field (never a
                    // plain function call — see `owned_target_for_arg`'s doc and
                    // its section header comment for why) — record the move
                    // *after* checking the argument above (so this, the moving
                    // occurrence itself, is never flagged as a read-after-move),
                    // immediately rather than batched at the end of the loop (so
                    // two owned fields filled with the same variable in one call,
                    // e.g. `Pair(ac, ac)`, still catch the second one). Spread/
                    // default-rest args are never move sources — see
                    // `owned_target_for_arg`'s section header doc.
                    if !a.spread && !a.default_rest {
                        if let ExprKind::Var(name) = &a.value.kind {
                            if self.owned_target_for_arg(callee, i, a.label.as_deref()) {
                                self.record_move(name, expr.line, expr.col);
                            }
                        }
                    }
                    // Labeled multi-dim array cross-label check (best-effort,
                    // positional args only — a labeled/named call argument isn't
                    // matched back to its declared parameter position here).
                    // See docs/array-multidim-proposal.md.
                    if a.label.is_none() {
                        if let ExprKind::Var(fn_name) = &callee.kind {
                            let target_ty: Option<Type> = self.fn_param_types.get(fn_name.as_str())
                                .and_then(|types| types.get(i))
                                .and_then(|t| t.clone());
                            if let Some(target_ty) = &target_ty {
                                if let Some(source_ty) = self.static_labeled_array_type(&a.value) {
                                    self.check_label_compat(&a.value, &source_ty, target_ty, expr.line, expr.col);
                                }
                            }
                            self.check_static_arg_provenance(target_ty.as_ref(), &a.value, expr.line, expr.col);
                        }
                    }
                }
            }
            ExprKind::MethodCall(recv, method, args) | ExprKind::OptionalMethodCall(recv, method, args) => {
                if matches!(&expr.kind, ExprKind::MethodCall(..))
                    && matches!(&recv.kind, ExprKind::Var(n) if n == "Asset")
                    && method == "add"
                {
                    if args.len() != 1 {
                        self.error(
                            "`Asset.add(...)` expects exactly 1 argument".to_string(),
                            expr.line,
                            expr.col,
                        );
                    }
                    for a in args {
                        self.check_expr(&a.value);
                    }
                    return;
                }
                self.check_removed_device_enumeration(recv, expr.line, expr.col);
                self.check_expr(recv);
                for a in args { self.check_expr(&a.value); }
                if matches!(&expr.kind, ExprKind::MethodCall(..))
                    && MUTATING_BUILTIN_COLLECTION_METHODS.contains(&method.as_str())
                {
                    self.check_collection_content_mutation(
                        recv, Some(method), &format!("call `.{method}()` on it"),
                    );
                }
                if matches!(&expr.kind, ExprKind::MethodCall(..)) {
                    self.check_nested_optional_element(recv, method, args.len(), expr.line, expr.col);
                    self.check_same_object_lend(recv, method, args);
                    self.check_actor_param_args(recv, method, args);
                    self.check_method_arg_types(recv, method, args);
                    self.check_method_mut_hierarchy(recv, method, args);
                }
            }
            ExprKind::GenericCall(callee, _, args) => {
                self.check_expr(callee);
                for a in args { self.check_expr(&a.value); }
            }
            ExprKind::Pipe(lhs, _, args) => {
                self.check_expr(lhs);
                for a in args { self.check_expr(&a.value); }
            }
            ExprKind::Cast(e, ty) => {
                self.check_expr(e);
                self.check_trait_downcast(e, ty, expr.line, expr.col);
            }
            ExprKind::Else(e, d)  => { self.check_expr(e); self.check_expr(d); }
            ExprKind::TryElse(e, d) => {
                self.check_try_else_wait_default(e, d);
                self.check_try_optional_not_throws(e, expr.line, expr.col);
                self.check_expr(e);
                self.check_expr(d);
            }
            ExprKind::TryElseBlock(body, els) => {
                // Inline `try e else d` parses to a one-statement body/else pair.
                if let ([Stmt::Expr(e)], [Stmt::Expr(d)]) = (body.as_slice(), els.as_slice()) {
                    self.check_try_else_wait_default(e, d);
                }
                self.check_block(body);
                self.check_block(els);
            }
            ExprKind::Array(elems) => { for e in elems { self.check_expr(e); } }
            ExprKind::ArrayFill { value, count } => {
                self.check_expr(value); self.check_expr(count);
            }
            ExprKind::ArrayAlloc { count } => { self.check_expr(count); }
            ExprKind::ArrayComp { expr, var, count } => {
                self.check_expr(count);
                self.push_scope();
                self.define_implicit(var);
                self.check_expr(expr);
                self.pop_scope();
            }
            ExprKind::ArrayCompIter { expr, var, iter } => {
                self.check_expr(iter);
                self.push_scope();
                self.define_implicit(var);
                self.check_expr(expr);
                self.pop_scope();
            }
            // Full shape/cross-label validation lands in the checker's labeled-array
            // pass (docs/array-multidim-proposal.md); this recurses so undefined-var/
            // GPU-opacity checks still see every sub-expression in the meantime.
            ExprKind::LabeledArrayComp { expr, clauses } => {
                self.push_scope();
                for (var, count) in clauses {
                    self.check_expr(count);
                    self.define_implicit(var);
                }
                self.check_expr(expr);
                self.pop_scope();
            }
            ExprKind::RelabelCast(inner, pairs) => {
                self.check_expr(inner);
                self.check_relabel_cast(inner, pairs, expr.line, expr.col);
            }
            // Resolved and rewritten away by `desugar_array_block` right after
            // parsing, before this checker ever runs (see
            // `ExprKind::TrailingArrayBlock`'s own doc comment) — recursed into
            // defensively anyway, same as `RelabelCast` above, so undefined-var/
            // GPU-opacity checks still see every sub-expression if this is ever
            // reached on a not-yet-desugared program. `body` is a plain
            // `Vec<Stmt>` (same shape as `Block`/`Do`), so it reuses `check_block`.
            ExprKind::TrailingArrayBlock { callee, args, body, .. } => {
                self.check_expr(callee);
                for a in args { self.check_expr(&a.value); }
                self.check_block(body);
            }
            ExprKind::Tuple(elems) => { for e in elems { self.check_expr(e); } }
            ExprKind::Dict(pairs)  => {
                for (k, v) in pairs {
                    self.check_hashable_literal_elem(k, "dict key");
                    self.check_expr(k); self.check_expr(v);
                }
            }
            ExprKind::Set(elems)   => {
                for e in elems {
                    self.check_hashable_literal_elem(e, "set element");
                    self.check_expr(e);
                }
            }
            ExprKind::Range { start, end, .. } => { self.check_expr(start); self.check_expr(end); }
            ExprKind::SliceRange { start, end, .. } => {
                if let Some(s) = start { self.check_expr(s); }
                if let Some(e) = end   { self.check_expr(e); }
            }
            ExprKind::StringInterp(segs) => {
                for seg in segs {
                    if let StringSegment::Expr(e) | StringSegment::FormattedExpr(e, _) = seg {
                        self.check_expr(e);
                    }
                }
            }
            ExprKind::If(s)    => self.check_if(s),
            ExprKind::Match(s) => self.check_match_stmt(s),
            ExprKind::Block(stmts) | ExprKind::Do(stmts) => self.check_block(stmts),
            ExprKind::Loop(s)  => self.check_block(&s.body),
            ExprKind::Task(e)  => self.check_expr(e),
            ExprKind::TaskWithTimeout(dur, e) => { self.check_expr(dur); self.check_expr(e); }
            ExprKind::JoinAll(exprs) => { for e in exprs { self.check_expr(e); } }
            ExprKind::KernelLaunch { kernel, config } => {
                if matches!(kernel.kind, ExprKind::Block(_)) {
                    self.error(
                        "inline kernel must end with a GPU buffer variable or a tuple of GPU buffer variables",
                        expr.line,
                        expr.col,
                    );
                }
                self.check_expr(kernel);
                self.check_kernel_dispatch_qualifier(kernel, expr.line, expr.col);
                if let Some(b) = &config.block { self.check_expr(b); }
                if let Some(g) = &config.grid  { self.check_expr(g); }
            }
            ExprKind::Closure(params, _, body, _, _) => {
                let prev_return_ty = self.current_return_ty.take();
                self.push_scope();
                for p in params { self.define_param(p); }
                match body {
                    ClosureBody::Expr(e)      => self.check_expr(e),
                    ClosureBody::Block(stmts) => self.check_block_in_current_scope(stmts),
                }
                self.pop_scope();
                self.current_return_ty = prev_return_ty;
            }
            ExprKind::MacroCall { args, .. } => {
                for a in args { self.check_expr(a); }
            }

            // A bare variable reference is where every host-materializing use of a
            // GPU-resident name bottoms out — indexing, `.length`, iteration, string
            // interpolation, an argument in a call — since check_expr always recurses
            // down to this leaf for each of those. One check here covers all of them.
            ExprKind::Var(name) => {
                self.check_gpu_opacity(name, expr.line, expr.col);
                self.check_move_read(name, expr.line, expr.col);
            }

            ExprKind::Query(q) => {
                self.check_expr(&q.iterable);
                self.push_scope();
                for v in &q.vars {
                    self.define_implicit(v);
                }
                if let Some(w) = &q.where_clause {
                    self.check_expr(w);
                }
                if let Some(p) = &q.projection {
                    self.check_expr(p);
                }
                self.pop_scope();
            }

            // Leaves — nothing to recurse into.
            ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_)
            | ExprKind::Str(_) | ExprKind::Bool(_) | ExprKind::Nil
            | ExprKind::Void | ExprKind::DotIdent(_) | ExprKind::EcsFetch(_) => {}
        }
    }


    // ── Content-mutation check for built-in collections ─────────────────────────
    //
    // docs/book.md ("Variables and Mutability"): a bare `var` binding is only
    // *rebindable*; mutating the contents of a value needs `mut` or `var mut`.
    // User structs/enums enforce this in the transpiler (`def` calls, field writes);
    // this is the same rule for the built-in collections `[T]`, `{K=V}` and `{T}`
    // — in the checker, so `boring run` and `boring build` agree.
    //
    // Only fires when the receiver is positively known to be a built-in collection
    // (`Binding::builtin_collection`: an explicit collection annotation, a collection
    // literal initializer, or a call to a free function declared to return one), so an
    // unannotated binding of unknown type is never rejected — same "better a missed
    // diagnostic than a false positive" stance as the other type-less checks here.

    /// Is `e` an expression that is certainly a fresh built-in collection value?
    fn is_collection_valued_expr(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Array(_) | ExprKind::ArrayFill { .. } | ExprKind::ArrayAlloc { .. }
            | ExprKind::ArrayComp { .. } | ExprKind::ArrayCompIter { .. }
            | ExprKind::LabeledArrayComp { .. } | ExprKind::Dict(_) | ExprKind::Set(_) => true,
            ExprKind::Call(callee, _) => matches!(
                &callee.kind,
                ExprKind::Var(n) if self.fn_returns_collection.contains(n.as_str()) && self.lookup(n).is_none()
            ),
            _ => false,
        }
    }

    /// `container` is the expression whose contents are about to change in place:
    /// the receiver of a mutating method call (`v.push(..)` → `v`), or the object of an
    /// index assignment (`v[i] = ..` → `v`, `m[i][j] = ..` → `m[i]`). `action` is the
    /// human-readable description for the diagnostic. Reports an error when the root
    /// binding is a known built-in collection that doesn't grant content mutation.
    ///
    /// For a nested place (`m[i].push(..)`, `m[i][j] = ..`) the element type is consulted:
    /// `[mut [int]] m` lets `m[i]` be mutated in place even though `m` itself can't grow
    /// (docs/book.md's element-mutability), so an element type that grants `mut` anywhere
    /// along the path permits it. Nested places on a binding with no element type
    /// information (an inferred literal) are not checked.
    fn check_collection_content_mutation(&mut self, container: &Expr, method: Option<&str>, action: &str) {
        if self.kernel_dispatch_only { return; }
        // Walk `container` down to its root variable through plain index steps.
        let mut depth = 0usize;
        let mut cur = container;
        let root = loop {
            match &cur.kind {
                ExprKind::Var(name) => break name,
                ExprKind::Index(obj, _) | ExprKind::LabeledIndex(obj, _) => { depth += 1; cur = obj; }
                _ => return,
            }
        };
        let Some(binding) = self.lookup(root) else { return };
        if !binding.builtin_collection || binding.content_mutable { return; }
        if self.current_struct_fields.contains(root.as_str()) && self.scopes.len() > 1
            && !self.scopes[1..].iter().any(|sc| sc.contains_key(root.as_str()))
        {
            return; // resolves to a global only; inside the struct that name is its field
        }
        // The type of the thing actually being mutated, when statically known.
        let mut target_is_collection = depth == 0;
        if depth > 0 {
            let Some(mut t) = binding.ty.as_ref() else { return };
            for _ in 0..depth {
                let Some(elem) = t.index_element_type() else { return };
                if elem.grants_mut() { return; }
                t = elem;
            }
            target_is_collection = is_builtin_collection_type(t);
            if !target_is_collection { return; }
        }
        // A method call on a non-collection element (e.g. a struct with its own `push`)
        // is the struct rules' business, not this check's.
        if method.is_some() && !target_is_collection { return; }
        let kind = match binding.kind {
            BindingKind::Var => "`var` (rebindable only, not content-mutable)",
            _ => "immutable",
        };
        let msg = format!("`{root}` is {kind} — cannot {action}; fix: declare it `mut` or `var mut`");
        self.error(msg, container.line, container.col);
    }

    // ── Immutability check on assignment targets ───────────────────────────────

    fn check_assign_target(&mut self, lhs: &Expr, assign_line: usize, assign_col: usize) {
        if self.kernel_dispatch_only { return; }
        if let ExprKind::Var(name) = &lhs.kind {
            // `_` is the discard wildcard — never an error as assignment target.
            if name == "_" { return; }
            // Resolves to a global only: inside a struct method that name is its field.
            if self.current_struct_fields.contains(name.as_str()) && self.scopes.len() > 1
                && !self.scopes[1..].iter().any(|sc| sc.contains_key(name.as_str()))
            {
                return;
            }
            if let Some(binding) = self.lookup(name) {
                // ── `'atomic`-qualified scalar bindings ─────────────────────────
                //
                // A scalar `'atomic` var's own assignment — a plain store `x = v`,
                // or a compound-assign `x += v`/`x -= v` (both desugar to this same
                // `Assign(Var, ...)` node at parse time, see
                // `src/transpiler/emit_expr.rs`'s `emit_expr_assign` `var_atomic_types`
                // branch) — is a content-mutation through the shared lock-free cell,
                // never a rebind of the Boring binding (see `Type::is_atomic_qualified`'s
                // doc comment for why). Gate it the same way `'actor`/`'guard` gate a
                // struct's `def` method calls: `mut`/`var mut` required, bare `let`/
                // `var` is read-only. This bypasses the generic rebind-permission
                // match below entirely — that rule would (and, before this fix, did)
                // instead demand `var` and reject `mut`, backwards for a type whose
                // only "assignment" IS the mutation.
                if let Some(ty) = binding.ty.as_ref() {
                    if ty.is_atomic_qualified() {
                        if !ty.grants_mut() {
                            self.error(
                                format!(
                                    "`{name}` is not declared `mut` — cannot mutate an `'atomic` \
                                     binding (compound assignment or plain store) on a non-mut \
                                     binding; fix: declare it `mut` or `var mut` to permit content \
                                     mutation"
                                ),
                                assign_line, assign_col,
                            );
                        }
                        return;
                    }
                }
                match binding.kind {
                    BindingKind::Let => {
                        self.error(
                            format!("cannot assign to `{name}`: declared as `let` (immutable)"),
                            assign_line, assign_col,
                        );
                    }
                    BindingKind::Lazy => {
                        self.error(
                            format!("cannot assign to `{name}` with `=`: `lazy` bindings are written with `?=`"),
                            assign_line, assign_col,
                        );
                    }
                    // `mut` is never rebindable — docs/book.md
                    // decided this with no exception (retiring the historical
                    // "mut ≡ var for scalars" shortcut). Previously this arm was
                    // `Mut | Var => {}`, silently allowing reassignment through a
                    // `mut` binding for any type, not just scalars — a bug this
                    // document's model corrects.
                    BindingKind::Mut => {
                        self.error(
                            format!("cannot assign to `{name}`: declared as `mut` (fixed) — use `var mut` for a reassignable, content-mutable binding"),
                            assign_line, assign_col,
                        );
                    }
                    BindingKind::Var => {}
                }
            }
            // Unknown variable — undefined-var check belongs to the interpreter/transpiler.
        }
        // Element assignment into a built-in collection (`v[i] = x`, `m[i][j] = x`):
        // content mutation of the indexed container — see
        // `check_collection_content_mutation`. Other index/field targets (a struct
        // field, an unknown type) still need type information this pass lacks.
        if let ExprKind::Index(obj, _) | ExprKind::LabeledIndex(obj, _) = &lhs.kind {
            self.check_collection_content_mutation(obj, None, "assign to its elements");
        }
    }

}

// ─── Helpers ─────────────────────────────────────────────────────────────────

// ── Control-flow terminator analysis (dead code + missing return) ────────────
//
// Shared by `check_dead_code` and `check_missing_return` — see both functions'
// own doc comments for how each one uses this and why it's deliberately
// conservative in opposite directions for the two (never claim dead code that
// might not be; never claim a missing return that might actually be covered).

/// Does `stmt`, when reached, unconditionally leave the enclosing block —
/// `return`/`throw`/`break`/`continue`, a fully-covered `if`/`if let`/`match`
/// whose every branch itself always exits, or a `loop`/`while true`/
/// `do...while true` with no `break` at its own nesting level (a deeper
/// nested loop's own `break` doesn't count — see `loop_body_has_own_break`)?
/// Purely structural, no type inference. Thin wrapper over `stmt_settles`
/// with `tail == false` — see that function's doc comment for the shared
/// engine and the exhaustiveness caveat.
fn stmt_always_exits(stmt: &Stmt) -> bool {
    stmt_settles(stmt, false)
}

/// Shared engine behind `stmt_always_exits` (dead-code detection, `tail ==
/// false` everywhere) and `check_missing_return` (`tail == true` only for the
/// statement in a function body's own tail position, propagated down into the
/// tail position of each branch of a tail `if`/`if let`/`match`, mirroring
/// Boring's own implicit-tail-expression-return sugar — see book.md's
/// `int add(int a, int b): a + b`). `tail` is what lets a bare `Stmt::Expr`
/// count as "produces the function's return value" only when it's genuinely
/// the last thing that runs — mid-block, a bare expression statement settles
/// nothing (its value, if any, is simply discarded).
///
/// Deliberately does NOT require a `match`'s arms/guards, or an `if`/`if let`
/// chain, to be *provably* exhaustive beyond "there is an `else`" — proving
/// real exhaustiveness for an arbitrary condition needs type information this
/// checker doesn't reliably have (`check_match_exhaustiveness` handles the
/// bool/optional/enum subjects it *can* verify separately) and isn't either of
/// these checks' job. Assuming the
/// arms/branches as written already cover every real case is the deliberately
/// optimistic default: for `check_dead_code` it only costs a missed detection
/// (a false negative — fine); for `check_missing_return` it's what keeps that
/// check from false-positiving on ordinary, correct pattern matches (a false
/// positive there would warn on correct code, which it must never do).
fn stmt_settles(stmt: &Stmt, tail: bool) -> bool {
    match stmt {
        Stmt::Return(_) | Stmt::Throw(_) | Stmt::Break(_, _) | Stmt::Continue(_) => true,
        Stmt::Expr(_) => tail,
        Stmt::If(s) => {
            s.else_body.is_some()
                && s.branches.iter().all(|(_, body)| block_settles(body, tail))
                && block_settles(s.else_body.as_ref().unwrap(), tail)
        }
        Stmt::IfLet(s) => {
            s.else_body.is_some()
                && block_settles(&s.then_body, tail)
                && s.elif_branches.iter().all(|b| block_settles(&b.body, tail))
                && block_settles(s.else_body.as_ref().unwrap(), tail)
        }
        Stmt::Match(s) => {
            !s.arms.is_empty()
                && s.arms.iter().all(|arm| match &arm.body {
                    MatchBody::Block(stmts) => block_settles(stmts, tail),
                    MatchBody::Expr(_) => tail,
                })
        }
        Stmt::Loop(l) => !loop_body_has_own_break(&l.body),
        Stmt::While(w) if is_literal_true(&w.condition) => !loop_body_has_own_break(&w.body),
        Stmt::DoWhile(d) if is_literal_true(&d.condition) => !loop_body_has_own_break(&d.body),
        _ => false,
    }
}

/// Does this statement list, run start to end, always settle (per
/// `stmt_settles`) before falling off its own end? Any non-tail statement that
/// settles makes the whole list settle (whatever follows never runs); the
/// list's own last statement is checked with the caller's `tail` flag, so a
/// tail call into an empty block (e.g. a `match` arm with no body — not
/// possible today — or a genuinely empty function body) correctly reports
/// `false`, matching that an empty body can never satisfy a declared
/// non-void return type.
fn block_settles(stmts: &[Stmt], tail: bool) -> bool {
    match stmts.split_last() {
        None => false,
        Some((last, init)) => init.iter().any(|s| stmt_settles(s, false)) || stmt_settles(last, tail),
    }
}

fn is_literal_true(expr: &Expr) -> bool {
    matches!(expr.kind, ExprKind::Bool(true))
}

/// Does `stmts` contain a `break` that targets THIS loop specifically — i.e.
/// found without crossing into a nested loop's own body first? Boring's
/// `Stmt::Break` carries no loop label (`Stmt::Break(usize, Option<Expr>)` —
/// the `usize` is a line number, not a label, confirmed against every existing
/// call site), so any break found this way unambiguously belongs to the loop
/// being scanned, and any break inside a nested loop unambiguously doesn't —
/// this is exact, not an approximation. Used only to decide whether a bare
/// `loop:`/`while true:`/`do...while true:` can fall through by breaking, for
/// `stmt_settles`'s purposes.
fn loop_body_has_own_break(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        Stmt::Break(_, _) => true,
        Stmt::If(s) => s.branches.iter().any(|(_, body)| loop_body_has_own_break(body))
            || s.else_body.as_ref().is_some_and(|b| loop_body_has_own_break(b)),
        Stmt::IfLet(s) => loop_body_has_own_break(&s.then_body)
            || s.elif_branches.iter().any(|b| loop_body_has_own_break(&b.body))
            || s.else_body.as_ref().is_some_and(|b| loop_body_has_own_break(b)),
        Stmt::Match(s) => s.arms.iter().any(|arm| match &arm.body {
            MatchBody::Block(stmts) => loop_body_has_own_break(stmts),
            MatchBody::Expr(_) => false,
        }),
        Stmt::Try(t) => loop_body_has_own_break(&t.body)
            || t.catch_clauses.iter().any(|c| loop_body_has_own_break(&c.body)),
        Stmt::Guard(g) => loop_body_has_own_break(&g.else_body),
        Stmt::Defer(body) => loop_body_has_own_break(body),
        Stmt::KernelBlock(s) => loop_body_has_own_break(&s.body),
        Stmt::With(s) => loop_body_has_own_break(&s.body),
        // A nested loop's own `break` targets that loop, never this one — its
        // body is deliberately not scanned.
        Stmt::While(_) | Stmt::WhileLet(_) | Stmt::DoWhile(_) | Stmt::Loop(_) | Stmt::For(_) => false,
        _ => false,
    })
}

/// Best-effort line/col for an arbitrary `Stmt`, used only to place the
/// dead-code warning's caret. Mirrors `transpiler::wgpu::host::stmt_line_col`
/// (duplicated rather than shared — the checker doesn't depend on the
/// transpiler, an explicit design boundary elsewhere in this file).
/// `Stmt::Comment`/`Stmt::Defer` carry no position of their own; `(0, 0)`
/// matches `SourceError::at_line`'s "position unknown" convention.
fn stmt_line_col(stmt: &Stmt) -> (usize, usize) {
    match stmt {
        Stmt::Let(s) => (s.line, s.col),
        Stmt::LetDestructure(s) => (s.line, s.col),
        Stmt::Return(s) => (s.line, s.col),
        Stmt::Break(line, _) => (*line, 0),
        Stmt::Continue(line) => (*line, 0),
        Stmt::Throw(s) => (s.line, s.col),
        Stmt::If(s) => (s.line, s.col),
        Stmt::IfLet(s) => (s.line, s.col),
        Stmt::Match(s) => (s.line, s.col),
        Stmt::While(s) => (s.line, s.col),
        Stmt::WhileLet(s) => (s.line, s.col),
        Stmt::DoWhile(s) => (s.line, s.col),
        Stmt::Loop(s) => (s.line, s.col),
        Stmt::Wait(e, line) => (*line, e.col),
        Stmt::For(s) => (s.line, s.col),
        Stmt::Guard(s) => (s.line, s.col),
        Stmt::Try(s) => (s.line, s.col),
        Stmt::Expr(e) => (e.line, e.col),
        Stmt::Fn(s) => (s.line, s.col),
        Stmt::Struct(s) => (s.line, s.col),
        Stmt::Enum(s) => (s.line, s.col),
        Stmt::Mod(s) => (s.line, s.col),
        Stmt::Alias(s) => (s.line, s.col),
        Stmt::Yield(e, line) => (*line, e.col),
        Stmt::KernelBlock(s) => (s.line, s.col),
        Stmt::With(s) => (s.line, s.col),
        Stmt::Defer(_) | Stmt::Comment(_) => (0, 0),
    }
}

/// Does `expr` look like a bare kernel-field read (`k.field`)? Purely syntactic —
/// the checker doesn't track which names are kernel instances (that's transpiler
/// state); the shape alone is enough to distinguish "sourced from a kernel field"
/// from "a plain array literal/expression", which is what `resident_from_field`
/// needs. See `Binding::resident_from_field`.
fn is_kernel_field_read(expr: &Expr) -> bool {
    matches!(&expr.kind, ExprKind::Field(obj, _) if matches!(&obj.kind, ExprKind::Var(_)))
}

/// Which field a kernel's `init` assigns a given parameter name to (`field = param`,
/// the only pattern kernel-constructor codegen understands — mirrors the
/// transpiler's own `emit_kernel::kernel_param_to_field_map`, duplicated here rather
/// than shared since the checker doesn't depend on the transpiler).
fn kernel_init_field_for_param<'a>(decl: &'a KernelDecl, param_name: &str) -> Option<&'a str> {
    let init = decl.inits.first()?;
    for stmt in &init.body {
        if let Stmt::Expr(e) = stmt {
            if let ExprKind::Assign(lhs, rhs) = &e.kind {
                if let (ExprKind::Var(field), ExprKind::Var(param)) = (&lhs.kind, &rhs.kind) {
                    if param == param_name { return Some(field.as_str()); }
                }
            }
        }
    }
    None
}

/// Does this parameter grant *content* mutation (structural collection mutation, `def`
/// calls, field writes)? A bare `var` parameter is rebindable only — `Param.mutable` is
/// `true` for both `var` and `mut`, so the two must be told apart via `rebindable`/`var_mut`.
/// Mirrors `Transpiler::content_mutable_params`.
fn param_content_mutable(p: &Param) -> bool {
    (p.mutable && !p.rebindable) || p.var_mut || p.ty.as_ref().is_some_and(|t| t.grants_mut())
}

/// Is `ty` (looking through `mut`, qualifiers) one of the built-in collection types —
/// `[T]`, `[T, N]`, labeled multi-dim arrays, `{K=V}`, `{T}`?
fn is_builtin_collection_type(ty: &Type) -> bool {
    match ty {
        Type::Mut(inner) | Type::Qualified(inner, _) => is_builtin_collection_type(inner),
        Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) | Type::LabeledArray(_, _)
        | Type::Dict(_, _) | Type::Set(_) => true,
        _ => false,
    }
}

/// Built-in collection methods that mutate their receiver in place. Deliberately narrower
/// than `transpiler::helpers::MUTATING_COLLECTION_METHODS` (which is conservative for
/// `'actor` gating / by-ref inference): `removeAt`/`remove_at` return a *new* collection
/// (`BoringArrayIndex::remove_at(&self) -> Vec<T>`), so they are not content mutation.
const MUTATING_BUILTIN_COLLECTION_METHODS: &[&str] = &[
    "push", "pop", "append", "extend", "insert", "remove", "add", "set", "put", "clear",
    "sort", "sortBy", "sort_by", "reverse", "shuffle", "dedup", "retain", "truncate", "drain",
    "swap", "fill", "move", "removeIndices",
];

fn param_binding(p: &Param) -> BindingKind {
    if p.rebindable { BindingKind::Var }
    else if p.mutable { BindingKind::Mut }
    else { BindingKind::Let }
}

/// Rank in docs/book.md's "Parameter passing hierarchy" (`var` ≥ `mut` ≥ `let`):
/// a binding may be passed into a parameter that requires its own rank or lower,
/// never a higher one. `Lazy` (write-once, never rebound and never gated `mut`/
/// `var mut` the way a collection or `'actor`/`'guard` binding is) ranks with
/// `let` — the safe, conservative default, same spirit as `content_mutable`
/// defaulting to `true` for untracked binding forms elsewhere in this checker.
fn mut_hierarchy_rank(kind: &BindingKind) -> u8 {
    match kind {
        BindingKind::Var => 2,
        BindingKind::Mut => 1,
        BindingKind::Let | BindingKind::Lazy => 0,
    }
}

/// The rank a parameter's own `(mutable, rebindable)` flags require of the
/// caller's argument binding, same scale as `mut_hierarchy_rank`.
fn param_required_rank(mutable: bool, rebindable: bool) -> u8 {
    if rebindable { 2 } else if mutable { 1 } else { 0 }
}

fn bind_in_pattern(pat: &Pattern, line: usize, col: usize, f: &mut impl FnMut(&str, usize, usize)) {
    match pat {
        Pattern::Bind(name)       => f(name, line, col),
        Pattern::Some(inner)      => bind_in_pattern(inner, line, col, f),
        Pattern::Variant(_, sub)  => { for p in sub { bind_in_pattern(p, line, col, f); } }
        Pattern::Tuple(sub)       => { for p in sub { bind_in_pattern(p, line, col, f); } }
        Pattern::Wildcard | Pattern::None | Pattern::Lit(_) => {}
    }
}

#[cfg(test)]
mod tuple_mut_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    #[test]
    fn a_struct_field_tensor_operand_is_explained() {
        let src = "struct Layer:\n    let [float32, k = 2, m = 2]'kernel'global w\n    mut [float32, n = 2, m = 2]'kernel'unified out\n    def go([float32, n = 2, k = 2]'kernel'global x) throws:\n        kernel.tensors.matmul(x, self.w, self.out)\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("`w` is a struct field") && e.contains("as a parameter")), "{errs:?}");
    }

    #[test]
    fn a_bare_struct_field_tensor_operand_is_explained() {
        let src = "struct Layer:\n    let [float32, k = 2, m = 2]'kernel'global w\n    mut [float32, n = 2, m = 2]'kernel'unified out\n    def go([float32, n = 2, k = 2]'kernel'global x) throws:\n        kernel.tensors.matmul(x, w, out)\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("it is a field of `Layer`")), "{errs:?}");
    }

    #[test]
    fn an_undefined_tensor_operand_keeps_the_plain_message() {
        let src = "def go() throws:\n    kernel.tensors.matmul(a, b, c)\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e == "undefined tensor operand 'a'"), "{errs:?}");
    }

    #[test]
    fn mut_on_typed_tuple_variable_is_rejected() {
        let src = "def main():\n    mut (int, int) t = (1, 2)\n    print t.0\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("tuple") && e.contains("mut")), "expected a tuple/mut rejection, got {errs:?}");
    }

    #[test]
    fn let_on_typed_tuple_variable_is_fine() {
        let src = "def main():\n    let (int, int) t = (1, 2)\n    print t.0\n";
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn var_on_typed_tuple_variable_is_fine() {
        let src = "def main():\n    var (int, int) t = (1, 2)\n    t = (9, 9)\n    print t.0\n";
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn mut_on_tuple_destructure_is_unaffected() {
        // `mut (a, b) = t` applies `mut` to the two extracted variables
        // individually, not to the tuple as a whole — that part is still legal.
        // Retired by docs/book.md ("no exceptions"): `a`/`b` are
        // `int` here, and `mut` is never rebindable regardless of type (the
        // historical "mut ≡ var for scalars" shortcut this test used to pin
        // down) — `a = 5` is now a compiler-flagged error, exactly like a plain
        // `mut a = 1; a = 5` local binding already was before this document.
        let src = "def main():\n    mut (a, b) = (1, 2)\n    a = 5\n    print a\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("mut") && e.contains("a")), "expected a reassign-to-mut rejection, got {errs:?}");
    }

    #[test]
    fn mut_on_inferred_tuple_type_is_rejected() {
        // No explicit `(int, int)` annotation — the tuple type is only
        // inferred from the literal initializer. The constraint must still
        // fire; only checking the explicit annotation would let this slip.
        let src = "def main():\n    mut t = (1, 2)\n    print t.0\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("tuple") && e.contains("mut")), "expected a tuple/mut rejection, got {errs:?}");
    }

    #[test]
    fn let_on_inferred_tuple_type_is_fine() {
        let src = "def main():\n    let t = (1, 2)\n    print t.0\n";
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }
}

#[cfg(test)]
mod set_mut_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    #[test]
    fn mut_set_element_type_is_rejected_on_a_let_binding() {
        // Illegal regardless of the outer binding's own mutability — `pts` is
        // a plain `let` here, but the element type itself is `mut`.
        let src = "struct Point:\n    var float x\ndef main():\n    let {mut Point} pts = {}\n    print \"ok\"\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("set") && e.contains("mut")), "expected a set/mut rejection, got {errs:?}");
    }

    #[test]
    fn mut_on_the_set_itself_is_unaffected() {
        // `mut {T}`/`var mut {T}` (structural mutation of the set) is a
        // different axis and must stay legal.
        let src = "struct Point:\n    var int x\ndef main():\n    var mut {Point} pts = {}\n    pts.add(Point(1))\n    print \"ok\"\n";
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn mut_set_element_type_is_rejected_when_nested_in_an_array() {
        let src = "struct Point:\n    var float x\ndef main():\n    let [{mut Point}] arr = []\n    print \"ok\"\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("set") && e.contains("mut")), "expected a set/mut rejection, got {errs:?}");
    }

    #[test]
    fn mut_set_element_type_is_rejected_on_a_struct_field() {
        let src = "struct Point:\n    var float x\nstruct Holder:\n    {mut Point} pts\ndef main():\n    print \"ok\"\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("set") && e.contains("mut")), "expected a set/mut rejection, got {errs:?}");
    }

    #[test]
    fn mut_set_element_type_is_rejected_on_a_parameter() {
        let src = "struct Point:\n    var float x\ndef takes({mut Point} pts):\n    print \"ok\"\ndef main():\n    takes({})\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("set") && e.contains("mut")), "expected a set/mut rejection, got {errs:?}");
    }
}

#[cfg(test)]
mod with_stmt_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    #[test]
    fn with_block_grants_indexing_of_gpu_resident_value() {
        let src = r#"
let k = Kernel()
let [float]'kernel'unified fc = k.y
with fc:
    print "{fc[0]}"
"#;
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn indexing_gpu_resident_value_outside_with_is_an_error() {
        let src = r#"
let k = Kernel()
let [float]'kernel'unified fc = k.y
print "{fc[0]}"
"#;
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("with fc:")), "expected an opacity error, got {errs:?}");
    }

    #[test]
    fn length_of_gpu_resident_value_outside_with_is_an_error() {
        let src = r#"
let k = Kernel()
let [float]'kernel'global tok_emb = k.embeddings
let int n = tok_emb.length
"#;
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("tok_emb")), "expected an opacity error, got {errs:?}");
    }

    #[test]
    fn iterating_gpu_resident_value_outside_with_is_an_error() {
        let src = r#"
let k = Kernel()
let [float]'kernel'unified fc = k.y
for x in fc:
    print "{x}"
"#;
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("fc")), "expected an opacity error, got {errs:?}");
    }

    #[test]
    fn string_interpolation_of_gpu_resident_value_outside_with_is_an_error() {
        let src = r#"
let k = Kernel()
let [float]'kernel'unified fc = k.y
print "value: {fc}"
"#;
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("fc")), "expected an opacity error, got {errs:?}");
    }

    #[test]
    fn nested_with_on_same_name_is_double_acquire_error() {
        let src = r#"
let k = Kernel()
let [float]'kernel'unified fc = k.y
with fc:
    with fc:
        print "{fc[0]}"
"#;
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("double-acquire")), "expected a double-acquire error, got {errs:?}");
    }

    #[test]
    fn nested_with_on_different_names_is_fine() {
        let src = r#"
let k = Kernel()
let [float]'kernel'unified fc = k.y
let [float]'kernel'unified act = k.z
with fc:
    with act:
        print "{fc[0]} {act[0]}"
"#;
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn plain_gpu_qualified_array_literal_is_unrestricted() {
        // examples/saxpy.br's real pattern: a 'kernel'unified array literal, not sourced
        // from a kernel field, is just a plain host array — freely indexed/assigned
        // with no `with` wrapper required anywhere.
        let src = r#"
var mut [float]'kernel'unified x = [0.0, 0.0, 0.0]
x[0] = 1.0
print "{x[0]}"
for v in x:
    print "{v}"
"#;
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    // ── Inferred GPU residency (no explicit 'kernel'unified/'kernel'global annotation) ──

    const KERNEL_DECL: &str = r#"
kernel Saxpy:
    mut [float]'unified y
    def ():
        y[0] = 1.0
"#;

    #[test]
    fn unannotated_kernel_field_read_infers_residency_and_needs_with() {
        let src = format!("{KERNEL_DECL}\nlet k = Saxpy()\nlet result = k.y\nprint \"{{result[0]}}\"\n");
        let errs = errors_for(&src);
        assert!(errs.iter().any(|e| e.contains("result")), "expected an inferred opacity error, got {errs:?}");
    }

    #[test]
    fn unannotated_kernel_field_read_with_block_is_fine() {
        let src = format!("{KERNEL_DECL}\nlet k = Saxpy()\nlet result = k.y\nwith result:\n    print \"{{result[0]}}\"\n");
        let errs = errors_for(&src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn unannotated_read_of_non_kernel_field_is_not_gpu_resident() {
        // `k.y` only infers residency when `k` is actually bound to a known kernel
        // type. An ordinary struct field read is unaffected.
        let src = r#"
struct Point:
    float y

let k = Point(1.0)
let result = k.y
print "{result}"
"#;
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    // ── Kernel dispatch qualifier rejection ────────────────────────────────────

    #[test]
    fn shared_qualified_kernel_instance_cannot_be_dispatched() {
        let src = format!("{KERNEL_DECL}\nlet k'shared = Saxpy()\nkernel:\n    k(block = 256)\n");
        let errs = errors_for(&src);
        assert!(errs.iter().any(|e| e.contains("'shared")), "expected a qualifier-rejection error, got {errs:?}");
    }

    #[test]
    fn actor_qualified_kernel_instance_cannot_be_dispatched() {
        let src = format!("{KERNEL_DECL}\nlet k'actor = Saxpy()\nkernel:\n    k(block = 256)\n");
        let errs = errors_for(&src);
        assert!(errs.iter().any(|e| e.contains("'actor")), "expected a qualifier-rejection error, got {errs:?}");
    }

    #[test]
    fn guard_qualified_kernel_instance_cannot_be_dispatched() {
        let src = format!("{KERNEL_DECL}\nlet k'guard = Saxpy()\nkernel:\n    k(block = 256)\n");
        let errs = errors_for(&src);
        assert!(errs.iter().any(|e| e.contains("'guard")), "expected a qualifier-rejection error, got {errs:?}");
    }

    #[test]
    fn unqualified_kernel_instance_dispatch_is_fine() {
        let src = format!("{KERNEL_DECL}\nmut k = Saxpy()\nkernel:\n    k(block = 256)\n");
        let errs = errors_for(&src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

}

// ── Labeled multi-dimensional arrays (docs/array-multidim-proposal.md) ─────────
// Separate from `with_stmt_tests` — new syntax, new rules, no shared fixtures.

#[cfg(test)]
mod labeled_array_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    // ── Shape validation ──────────────────────────────────────────────────

    #[test]
    fn valid_dynamic_and_fixed_kernel_fields_are_accepted() {
        let src = r#"
kernel K:
    mut [float, width, height]'unified a
    mut [float, width = 16, height = 16]'actor b
    def ():
        pass
"#;
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn duplicate_axis_label_is_rejected() {
        let src = r#"
kernel K:
    mut [float, width, width]'unified a
    def ():
        pass
"#;
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("duplicate axis label")), "expected a duplicate-label error, got {errs:?}");
    }

    #[test]
    fn more_than_three_axes_is_rejected_for_kernel_fields() {
        let src = r#"
kernel K:
    mut [float, a, b, c, d]'unified x
    def ():
        pass
"#;
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("at most 3 axes")), "expected an axis-count-cap error, got {errs:?}");
    }

    // ── Cross-label compatibility ─────────────────────────────────────────

    #[test]
    fn matching_labels_pass_through_with_no_error() {
        let src = r#"
def use_grid([float, width, height] grid):
    pass

let [float, width, height] a
use_grid(a)
"#;
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn mismatched_labels_as_a_call_argument_is_rejected() {
        let src = r#"
def use_grid([float, line, column] grid):
    pass

let [float, width, height] a
use_grid(a)
"#;
        let errs = errors_for(src);
        assert!(
            errs.iter().any(|e| e.contains("width") && e.contains("line") && e.contains("as [")),
            "expected a cross-label error suggesting `as [...]`, got {errs:?}"
        );
    }

    #[test]
    fn relabel_cast_at_a_call_site_silences_the_cross_label_error() {
        let src = r#"
def use_grid([float, line, column] grid):
    pass

let [float, width, height] a
use_grid(a as [line = width, column = height])
"#;
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn mismatched_labels_in_assignment_is_rejected() {
        let src = r#"
let [float, width, height] a
var [float, line, column] b
b = a
"#;
        let errs = errors_for(src);
        assert!(
            errs.iter().any(|e| e.contains("width") && e.contains("line")),
            "expected a cross-label error, got {errs:?}"
        );
    }

    #[test]
    fn matching_labels_in_assignment_is_fine() {
        let src = r#"
let [float, width, height] a
var [float, width, height] b
b = a
"#;
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn mismatched_labels_in_let_initializer_is_rejected() {
        let src = r#"
let [float, width, height] a
let [float, line, column] b = a
"#;
        let errs = errors_for(src);
        assert!(
            errs.iter().any(|e| e.contains("width") && e.contains("line")),
            "expected a cross-label error, got {errs:?}"
        );
    }

    // ── `as [...]` bijection completeness ──────────────────────────────────

    #[test]
    fn complete_relabel_mapping_is_accepted() {
        let src = r#"
let [float, width, height, depth] a
let b = a as [x = width, y = height, z = depth]
"#;
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn relabel_mapping_missing_an_axis_is_rejected() {
        let src = r#"
let [float, width, height, depth] a
let b = a as [x = width, y = height]
"#;
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("missing axis 'depth'")), "expected a missing-axis error, got {errs:?}");
    }

    #[test]
    fn relabel_mapping_with_unknown_source_axis_is_rejected() {
        let src = r#"
let [float, width, height] a
let b = a as [x = width, y = height, z = bogus]
"#;
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("unknown source axis 'bogus'")), "expected an unknown-axis error, got {errs:?}");
    }

    #[test]
    fn relabel_mapping_with_duplicated_source_axis_is_rejected() {
        let src = r#"
let [float, width, height] a
let b = a as [x = width, y = width]
"#;
        let errs = errors_for(src);
        assert!(
            errs.iter().any(|e| e.contains("missing axis 'height'"))
                && errs.iter().any(|e| e.contains("2 times")),
            "expected both a missing-axis and a duplicated-source-axis error, got {errs:?}"
        );
    }

    #[test]
    fn relabel_mapping_with_duplicated_target_axis_is_rejected() {
        let src = r#"
let [float, width, height] a
let b = a as [x = width, x = height]
"#;
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("duplicate target axis 'x'")), "expected a duplicate-target error, got {errs:?}");
    }
}

#[cfg(test)]
mod check_stmt_depth_tests {
    use super::*;

    /// The parser already bounds nested-block depth at `parser::MAX_EXPR_DEPTH`
    /// (200), so a `.br` source string can never actually hand the checker an
    /// AST nested deeper than that. To verify the checker's *own* independent
    /// depth guard (defense in depth, not reachable via `parse` alone), build a
    /// deeply nested `if` statement directly as AST nodes, bypassing the parser
    /// entirely, and check it straight through `Checker::check_block`.
    #[test]
    fn deeply_nested_if_is_bounded_independently_of_the_parser() {
        let cond = Expr { kind: ExprKind::Bool(true), line: 1, col: 1, len: 1 };
        let mut body: Vec<Stmt> = vec![Stmt::Return(ReturnStmt { value: None, line: 1, col: 1 })];
        for _ in 0..(MAX_CHECK_DEPTH + 100) {
            body = vec![Stmt::If(IfStmt {
                branches: vec![(cond.clone(), body)],
                else_body: None,
                line: 1, col: 1,
            })];
        }
        let mut checker = Checker::new();
        checker.check_block(&body);
        let msgs: Vec<&str> = checker.errors.iter().map(|e| e.message.as_str()).collect();
        assert!(
            msgs.iter().any(|m| m.contains("nested too deeply")),
            "expected a 'nested too deeply' checker error, got {msgs:?}"
        );
    }
}

#[cfg(test)]
mod dead_code_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn warnings_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).warnings.into_iter().map(|w| w.message).collect()
    }

    #[test]
    fn code_after_unconditional_return_is_flagged() {
        let src = "def void f():\n    return\n    print \"after\"\n";
        let warns = warnings_for(src);
        assert!(warns.iter().any(|w| w.contains("unreachable")), "expected an unreachable-code warning, got {warns:?}");
    }

    #[test]
    fn code_after_if_else_both_returning_is_flagged() {
        let src = "def void f(bool cond):\n    if cond:\n        return\n    else:\n        return\n    print \"after\"\n";
        let warns = warnings_for(src);
        assert!(warns.iter().any(|w| w.contains("unreachable")), "expected an unreachable-code warning, got {warns:?}");
    }

    #[test]
    fn code_after_if_with_no_else_is_not_flagged() {
        // No `else` — the "fall through without returning" path is real, so
        // whatever follows is genuinely reachable.
        let src = "def void f(bool cond):\n    if cond:\n        return\n    print \"after\"\n";
        let warns = warnings_for(src);
        assert!(warns.iter().all(|w| !w.contains("unreachable")), "expected no unreachable-code warning, got {warns:?}");
    }

    #[test]
    fn code_after_plain_conditional_while_is_not_flagged() {
        let src = "def void f(bool cond):\n    while cond:\n        print \"loop\"\n    print \"after\"\n";
        let warns = warnings_for(src);
        assert!(warns.iter().all(|w| !w.contains("unreachable")), "expected no unreachable-code warning, got {warns:?}");
    }

    #[test]
    fn code_after_infinite_loop_with_no_break_is_flagged_without_caveat() {
        let src = "def void f():\n    loop:\n        return\n    print \"after\"\n";
        let warns = warnings_for(src);
        assert!(warns.iter().any(|w| w.contains("unreachable") && !w.contains("while true")), "expected a plain unreachable-code warning, got {warns:?}");
    }

    #[test]
    fn code_after_while_true_with_no_break_is_flagged_with_transpiler_caveat() {
        // Real-world-validated case (boring's own self-hosted interpreter and
        // scratch-boring both keep this exact trailing statement on purpose) —
        // see `check_dead_code`'s own doc comment for why the message must
        // call this out rather than suggest an unqualified deletion.
        let src = "def bool f():\n    while true:\n        return true\n    false\n";
        let warns = warnings_for(src);
        assert!(warns.iter().any(|w| w.contains("unreachable") && w.contains("while true")), "expected an unreachable-code warning with the while-true caveat, got {warns:?}");
    }

    #[test]
    fn break_inside_loop_prevents_flagging_code_after_it() {
        let src = "def void f(bool cond):\n    loop:\n        if cond:\n            break\n    print \"after\"\n";
        let warns = warnings_for(src);
        assert!(warns.iter().all(|w| !w.contains("unreachable")), "expected no unreachable-code warning, got {warns:?}");
    }

    #[test]
    fn nested_loop_break_does_not_count_for_the_outer_loop() {
        // The inner `while true:`'s own `break` belongs to the inner loop, not
        // the outer bare `loop:` — the outer loop still never falls through on
        // its own, so code after IT is still genuinely unreachable.
        let src = "def void f():\n    loop:\n        while true:\n            break\n    print \"after\"\n";
        let warns = warnings_for(src);
        assert!(warns.iter().any(|w| w.contains("unreachable")), "expected an unreachable-code warning, got {warns:?}");
    }
}

#[cfg(test)]
mod missing_return_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn warnings_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).warnings.into_iter().map(|w| w.message).collect()
    }

    fn has_missing_return_warning(warns: &[String]) -> bool {
        warns.iter().any(|w| w.contains("not every path returns a value"))
    }

    #[test]
    fn tail_expression_counts_as_implicit_return() {
        let src = "int add(int a, int b):\n    a + b\n";
        let warns = warnings_for(src);
        assert!(!has_missing_return_warning(&warns), "expected no missing-return warning, got {warns:?}");
    }

    #[test]
    fn if_else_both_branches_returning_counts_as_return() {
        let src = "def int f(bool cond):\n    if cond:\n        return 1\n    else:\n        return 2\n";
        let warns = warnings_for(src);
        assert!(!has_missing_return_warning(&warns), "expected no missing-return warning, got {warns:?}");
    }

    #[test]
    fn if_with_no_else_in_tail_position_is_flagged() {
        let src = "def int f(bool cond):\n    if cond:\n        return 1\n";
        let warns = warnings_for(src);
        assert!(has_missing_return_warning(&warns), "expected a missing-return warning, got {warns:?}");
    }

    #[test]
    fn match_with_every_arm_returning_counts_as_return() {
        let src = "enum Shape:\n    Circle(float)\n    Rect(float, float)\ndef float f(Shape s):\n    match s:\n        Circle(r):\n            return r\n        Rect(w, h):\n            return w * h\n";
        let warns = warnings_for(src);
        assert!(!has_missing_return_warning(&warns), "expected no missing-return warning, got {warns:?}");
    }

    #[test]
    fn plain_let_as_last_statement_is_flagged() {
        let src = "def int f():\n    let x = 1\n";
        let warns = warnings_for(src);
        assert!(has_missing_return_warning(&warns), "expected a missing-return warning, got {warns:?}");
    }

    #[test]
    fn void_function_is_never_flagged() {
        let src = "def void f():\n    let x = 1\n";
        let warns = warnings_for(src);
        assert!(!has_missing_return_warning(&warns), "expected no missing-return warning on a void function, got {warns:?}");
    }

    #[test]
    fn no_return_type_at_all_is_never_flagged() {
        let src = "def f():\n    let x = 1\n";
        let warns = warnings_for(src);
        assert!(!has_missing_return_warning(&warns), "expected no missing-return warning with no declared return type, got {warns:?}");
    }

    #[test]
    fn trailing_infinite_loop_with_no_break_counts_as_return() {
        // Same idiom validated against real code in `dead_code_tests` — a
        // `loop:` with no break never falls through, so it satisfies "every
        // path returns" even with no trailing value after it.
        let src = "def int f():\n    loop:\n        return 1\n";
        let warns = warnings_for(src);
        assert!(!has_missing_return_warning(&warns), "expected no missing-return warning, got {warns:?}");
    }
}

#[cfg(test)]
mod call_arity_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn warnings_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).warnings.into_iter().map(|w| w.message).collect()
    }

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    #[test]
    fn missing_required_argument_is_flagged() {
        // The real-world regression this check closes — see
        // tests/cases/error_variadic_too_few_args.br and
        // tests/variadic_arity_no_panic.rs's own header comment: this exact
        // call shape used to reach the transpiler unvalidated and panic it.
        let src = "def void greet(string name, string tags...):\n    print name\ngreet()\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|w| w.contains("missing required argument") && w.contains("name")), "expected a missing-argument error, got {errs:?}");
    }

    #[test]
    fn missing_optional_typed_argument_without_default_is_an_error() {
        // `int? c` with no `= nil` is still required: no implicit nil default.
        let src = "def int f(int a, int b, int? c):\n    return a + b\n\nprint(f(1, 2))\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|w| w.contains("missing required argument 'c' in call to 'f'")), "expected a missing-argument error, got {errs:?}");
    }

    #[test]
    fn omitted_defaulted_argument_is_not_an_error() {
        let src = "def int f(int a, int? c = nil):\n    return a\n\nprint(f(1))\n";
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn too_many_positional_arguments_is_flagged() {
        let src = "def void f(int a):\n    print \"{a}\"\ndef main():\n    f(1, 2)\n";
        let warns = warnings_for(src);
        assert!(warns.iter().any(|w| w.contains("too many positional arguments")), "expected a too-many-arguments warning, got {warns:?}");
    }

    #[test]
    fn unknown_labeled_argument_is_flagged() {
        let src = "def void greet(string name):\n    print name\ndef main():\n    greet(namee = \"Bob\")\n";
        let warns = warnings_for(src);
        assert!(warns.iter().any(|w| w.contains("unknown labeled argument")), "expected an unknown-label warning, got {warns:?}");
    }

    #[test]
    fn argument_bound_both_positionally_and_by_label_is_flagged() {
        let src = "def void greet(string name):\n    print name\ndef main():\n    greet(\"Alice\", name = \"Bob\")\n";
        let warns = warnings_for(src);
        assert!(warns.iter().any(|w| w.contains("bound twice")), "expected a bound-twice warning, got {warns:?}");
    }

    #[test]
    fn correct_positional_call_is_not_flagged() {
        let src = "string greet(string name, string greeting):\n    \"{greeting}, {name}!\"\ndef main():\n    greet(\"Alice\", \"Hello\")\n";
        let warns = warnings_for(src);
        assert!(warns.is_empty(), "expected no warnings, got {warns:?}");
    }

    #[test]
    fn labels_out_of_declaration_order_are_not_flagged() {
        // book.md's own "Labeled arguments" example.
        let src = "string greet(string name, string greeting):\n    \"{greeting}, {name}!\"\ndef main():\n    greet(greeting = \"Hi\", name = \"Bob\")\n";
        let warns = warnings_for(src);
        assert!(warns.is_empty(), "expected no warnings, got {warns:?}");
    }

    #[test]
    fn omitting_a_defaulted_parameter_is_not_flagged() {
        let src = "string say(string msg = \"hi\"):\n    msg\ndef main():\n    say()\n";
        let warns = warnings_for(src);
        assert!(warns.is_empty(), "expected no warnings, got {warns:?}");
    }

    #[test]
    fn variadic_absorbs_any_number_of_extra_positional_arguments() {
        let src = "int sum(int values...):\n    var total = 0\n    for v in values:\n        total = total + v\n    total\ndef main():\n    sum(1, 2, 3, 4, 5)\n";
        let warns = warnings_for(src);
        assert!(warns.is_empty(), "expected no warnings, got {warns:?}");
    }

    #[test]
    fn overloaded_function_name_is_never_checked() {
        // Real overload resolution needs argument *types* this checker
        // doesn't infer — skip entirely rather than guess which declaration
        // a given call resolves to (docs/book.md's "Function overloading").
        let src = "string describe(int n):\n    \"{n}\"\nstring describe(string s, string extra):\n    \"{s}{extra}\"\ndef main():\n    describe(1, 2, 3)\n";
        let warns = warnings_for(src);
        assert!(warns.iter().all(|w| !w.contains("positional") && !w.contains("argument")), "expected no arity warning on an overloaded name, got {warns:?}");
    }

    #[test]
    fn local_variable_shadowing_a_function_name_is_never_checked() {
        // `f` here is a local closure-typed binding, not the global function
        // `f` — calling it with a different arity than the global `f`'s
        // signature must not be checked against that unrelated signature.
        let src = "def void f(int a):\n    print \"{a}\"\ndef main():\n    let f = (): print \"local\"\n    f()\n";
        let warns = warnings_for(src);
        assert!(warns.iter().all(|w| !w.contains("positional") && !w.contains("argument")), "expected no arity warning on a shadowed name, got {warns:?}");
    }
}

#[cfg(test)]
mod match_exhaustiveness_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn warnings_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).warnings.into_iter().map(|w| w.message).collect()
    }

    fn has_exhaustiveness_warning(warns: &[String]) -> bool {
        warns.iter().any(|w| w.contains("non-exhaustive match"))
    }

    #[test]
    fn bool_match_missing_false_is_flagged() {
        let src = "def string f(bool flag):\n    match flag:\n        true: \"yes\"\ndef main():\n    print f(true)\n";
        let warns = warnings_for(src);
        assert!(has_exhaustiveness_warning(&warns), "expected a non-exhaustive-match warning, got {warns:?}");
    }

    #[test]
    fn bool_match_covering_both_cases_is_not_flagged() {
        let src = "def string f(bool flag):\n    match flag:\n        true: \"yes\"\n        false: \"no\"\ndef main():\n    print f(true)\n";
        let warns = warnings_for(src);
        assert!(!has_exhaustiveness_warning(&warns), "expected no warning, got {warns:?}");
    }

    #[test]
    fn bool_match_with_wildcard_is_not_flagged() {
        let src = "def string f(bool flag):\n    match flag:\n        true: \"yes\"\n        _: \"no\"\ndef main():\n    print f(true)\n";
        let warns = warnings_for(src);
        assert!(!has_exhaustiveness_warning(&warns), "expected no warning, got {warns:?}");
    }

    #[test]
    fn optional_match_missing_none_is_flagged() {
        let src = "def string f(int? n):\n    match n:\n        Some(v): \"{v}\"\ndef main():\n    print f(5)\n";
        let warns = warnings_for(src);
        assert!(has_exhaustiveness_warning(&warns), "expected a non-exhaustive-match warning, got {warns:?}");
    }

    #[test]
    fn optional_match_covering_both_cases_is_not_flagged() {
        let src = "def string f(int? n):\n    match n:\n        Some(v): \"{v}\"\n        None: \"nothing\"\ndef main():\n    print f(5)\n";
        let warns = warnings_for(src);
        assert!(!has_exhaustiveness_warning(&warns), "expected no warning, got {warns:?}");
    }

    #[test]
    fn inline_match_guarded_arm_does_not_count_toward_coverage() {
        let src = "def string f(bool flag):\n    match flag with true if flag: \"yes\", false: \"no\"\ndef main():\n    print f(true)\n";
        let warns = warnings_for(src);
        assert!(has_exhaustiveness_warning(&warns), "expected a non-exhaustive-match warning, got {warns:?}");
    }

    #[test]
    fn inline_match_alternatives_cover_both_cases() {
        let src = "def string f(bool flag):\n    match flag with true | false: \"any\"\ndef main():\n    print f(true)\n";
        let warns = warnings_for(src);
        assert!(!has_exhaustiveness_warning(&warns), "expected no warning, got {warns:?}");
    }

    #[test]
    fn inline_match_enum_missing_variant_is_flagged() {
        let src = "enum Shape:\n    Circle(float)\n    Rect(float, float)\ndef string f(Shape s):\n    match s with Circle(r): \"{r}\"\ndef main():\n    print f(Shape.Circle(1.0))\n";
        let warns = warnings_for(src);
        assert!(has_exhaustiveness_warning(&warns), "expected a non-exhaustive-match warning, got {warns:?}");
    }

    #[test]
    fn guarded_arm_does_not_count_toward_coverage() {
        // A guarded `true` arm may reject at runtime — a plain `false` arm
        // alongside it still leaves `true` uncovered, exactly like real
        // Rust's own match-guard semantics.
        let src = "def string f(bool flag):\n    match flag:\n        true if flag: \"yes\"\n        false: \"no\"\ndef main():\n    print f(true)\n";
        let warns = warnings_for(src);
        assert!(has_exhaustiveness_warning(&warns), "expected a non-exhaustive-match warning, got {warns:?}");
    }

    #[test]
    fn unresolvable_subject_type_is_never_flagged() {
        // A call expression, not a `Var` — this checker only resolves a
        // statically-typed binding, same limitation as bool/optional above.
        let src = "enum Shape:\n    Circle(float)\n    Rect(float, float)\ndef Shape make():\n    Shape.Circle(1.0)\ndef string f():\n    match make():\n        Circle(r): \"{r}\"\ndef main():\n    print f()\n";
        let warns = warnings_for(src);
        assert!(!has_exhaustiveness_warning(&warns), "expected no warning on an unresolvable (non-`Var`) subject, got {warns:?}");
    }

    #[test]
    fn enum_match_missing_variant_is_flagged() {
        let src = "enum Shape:\n    Circle(float)\n    Rect(float, float)\ndef string f(Shape s):\n    match s:\n        Circle(r): \"{r}\"\ndef main():\n    print f(Shape.Circle(1.0))\n";
        let warns = warnings_for(src);
        assert!(has_exhaustiveness_warning(&warns), "expected a non-exhaustive-match warning, got {warns:?}");
        assert!(warns.iter().any(|w| w.contains("Rect")), "expected the missing variant `Rect` to be named, got {warns:?}");
    }

    #[test]
    fn enum_match_covering_all_variants_is_not_flagged() {
        let src = "enum Shape:\n    Circle(float)\n    Rect(float, float)\ndef string f(Shape s):\n    match s:\n        Circle(r): \"{r}\"\n        Rect(w, h): \"{w}x{h}\"\ndef main():\n    print f(Shape.Circle(1.0))\n";
        let warns = warnings_for(src);
        assert!(!has_exhaustiveness_warning(&warns), "expected no warning, got {warns:?}");
    }

    #[test]
    fn enum_match_with_wildcard_is_not_flagged() {
        let src = "enum Shape:\n    Circle(float)\n    Rect(float, float)\ndef string f(Shape s):\n    match s:\n        Circle(r): \"{r}\"\n        _: \"other\"\ndef main():\n    print f(Shape.Circle(1.0))\n";
        let warns = warnings_for(src);
        assert!(!has_exhaustiveness_warning(&warns), "expected no warning, got {warns:?}");
    }

    #[test]
    fn enum_match_no_payload_variants_all_covered_is_not_flagged() {
        let src = "enum Color:\n    Red\n    Green\n    Blue\ndef string f(Color c):\n    match c:\n        Red: \"r\"\n        Green: \"g\"\n        Blue: \"b\"\ndef main():\n    print f(Color.Red)\n";
        let warns = warnings_for(src);
        assert!(!has_exhaustiveness_warning(&warns), "expected no warning, got {warns:?}");
    }

    #[test]
    fn enum_match_qualified_variant_pattern_counts_toward_coverage() {
        // `Error.Expired` parses as `Pattern::Variant("Error::Expired", _)` —
        // must still be recognized as covering the `Expired` variant.
        let src = "enum Error:\n    Expired\n    NotFound\ndef string f(Error e):\n    match e:\n        Error.Expired: \"expired\"\n        NotFound: \"missing\"\ndef main():\n    print f(Error.Expired)\n";
        let warns = warnings_for(src);
        assert!(!has_exhaustiveness_warning(&warns), "expected no warning, got {warns:?}");
    }

    #[test]
    fn enum_guarded_arm_does_not_count_toward_coverage() {
        let src = "enum Shape:\n    Circle(float)\n    Rect(float, float)\ndef string f(Shape s):\n    match s:\n        Circle(r) if r > 0.0: \"{r}\"\n        Rect(w, h): \"{w}x{h}\"\ndef main():\n    print f(Shape.Circle(1.0))\n";
        let warns = warnings_for(src);
        assert!(has_exhaustiveness_warning(&warns), "expected a non-exhaustive-match warning, got {warns:?}");
        assert!(warns.iter().any(|w| w.contains("Circle")), "expected the missing variant `Circle` to be named, got {warns:?}");
    }

    #[test]
    fn native_enum_is_never_flagged() {
        // `native` body parses with an empty `variants` list — nothing to be
        // "missing" against, so the check naturally never fires for it.
        let src = "enum Weekday: native\ndef string f(Weekday d):\n    match d:\n        Monday: \"mon\"\ndef main():\n    print f(Weekday.Monday)\n";
        let warns = warnings_for(src);
        assert!(!has_exhaustiveness_warning(&warns), "expected no warning on a native enum, got {warns:?}");
    }
}

pub(crate) mod tensor;

/// Content mutation of built-in collections (`[T]`, `{K=V}`, `{T}`) requires `mut` /
/// `var mut` — a bare `var` is rebindable only (docs/book.md "Variables and Mutability").
#[cfg(test)]
mod collection_content_mut_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    fn assert_rejected(src: &str, name: &str) {
        let errs = errors_for(src);
        assert!(
            errs.iter().any(|e| e.contains(&format!("`{name}`")) && (e.contains("`var`") || e.contains("immutable")) && e.contains("`mut` or `var mut`")),
            "expected a content-mutation rejection for `{name}`, got {errs:?}"
        );
    }

    fn assert_ok(src: &str) {
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn var_array_push_is_rejected() {
        assert_rejected("def main():\n    var [int] v = [1]\n    v.push(2)\n", "v");
    }

    #[test]
    fn var_array_index_assign_is_rejected() {
        assert_rejected("def main():\n    var [int] v = [1]\n    v[0] = 5\n", "v");
    }

    #[test]
    fn var_array_compound_index_assign_is_rejected() {
        assert_rejected("def main():\n    var [int] v = [1]\n    v[0] += 5\n", "v");
    }

    #[test]
    fn var_inferred_array_literal_is_rejected() {
        assert_rejected("def main():\n    var v = [1, 2]\n    v.push(3)\n", "v");
        assert_rejected("def main():\n    var v = [0 for i in 0..<3]\n    v[1] = 1\n", "v");
    }

    #[test]
    fn var_dict_mutation_is_rejected() {
        assert_rejected("def main():\n    var {string=int} d = {\"a\" = 1}\n    d[\"b\"] = 2\n", "d");
        assert_rejected("def main():\n    var {string=int} d = {\"a\" = 1}\n    d.remove(\"a\")\n", "d");
        assert_rejected("def main():\n    var d = {\"a\" = 1}\n    d[\"b\"] = 2\n", "d");
    }

    #[test]
    fn var_set_mutation_is_rejected() {
        assert_rejected("def main():\n    var {int} s = {1}\n    s.add(2)\n", "s");
        assert_rejected("def main():\n    var {int} s = {1}\n    s.remove(1)\n", "s");
    }

    #[test]
    fn every_mutating_method_is_rejected_on_var() {
        for m in ["pop()", "clear()", "sort()", "reverse()", "append([2])", "insert(0, 1)", "remove(0)", "extend([2])", "truncate(0)", "retain((x): true)"] {
            assert_rejected(&format!("def main():\n    var [int] v = [1]\n    v.{m}\n"), "v");
        }
    }

    #[test]
    fn let_collection_mutation_is_rejected() {
        assert_rejected("def main():\n    let [int] v = [1]\n    v.push(2)\n", "v");
        assert_rejected("def main():\n    let [int] v = [1]\n    v[0] = 2\n", "v");
    }

    #[test]
    fn mut_and_var_mut_locals_are_fine() {
        assert_ok("def main():\n    var mut [int] w = [1]\n    w.push(2)\n    w[0] = 5\n    mut [int] m = [1]\n    m.push(2)\n    m[0] = 3\n");
        assert_ok("def main():\n    var mut {string=int} d = {\"a\" = 1}\n    d[\"b\"] = 2\n    mut {int} s = {1}\n    s.add(2)\n");
        assert_ok("def main():\n    var mut w = [1]\n    w.push(2)\n    var mut d = {\"a\" = 1}\n    d[\"b\"] = 2\n");
    }

    #[test]
    fn rebinding_and_reading_a_var_collection_is_fine() {
        assert_ok("def main():\n    var [int] v = [1]\n    v = [1, 2, 3]\n    v = v.map((x): x * 2)\n    print v[0]\n    print v.length\n    var w = v.sorted()\n    w = w.removeAt(w.firstIndex())\n");
    }

    #[test]
    fn var_param_mutation_is_rejected() {
        assert_rejected("def f(var [int] b):\n    b.push(1)\n", "b");
        assert_rejected("def f(var [int] b):\n    b[0] = 1\n", "b");
        assert_rejected("def f(var {string=int} d):\n    d[\"k\"] = 1\n", "d");
        assert_rejected("def f(var {int} s):\n    s.add(1)\n", "s");
    }

    #[test]
    fn plain_param_mutation_is_rejected() {
        assert_rejected("def f([int] b):\n    b.push(1)\n", "b");
    }

    #[test]
    fn mut_and_var_mut_params_are_fine() {
        assert_ok("def f(mut [int] b):\n    b.push(1)\n    b[0] = 1\n");
        assert_ok("def f(var mut [int] b):\n    b.push(1)\n    b[0] = 1\n    b = [2]\n");
        assert_ok("def f(mut {string=int} d, mut {int} s):\n    d[\"k\"] = 1\n    s.add(1)\n");
    }

    #[test]
    fn var_param_rebinding_is_still_fine() {
        assert_ok("def f(var [int] b):\n    b = [1, 2]\n");
    }

    #[test]
    fn nested_index_mutation_blames_the_root_binding() {
        assert_rejected("def main():\n    var [[int]] m = [[1]]\n    m[0].push(2)\n", "m");
        assert_rejected("def main():\n    var [[int]] m = [[1]]\n    m[0][0] = 2\n", "m");
        assert_ok("def main():\n    var mut [[int]] m = [[1]]\n    m[0].push(2)\n    m[0][0] = 2\n");
    }

    #[test]
    fn mut_element_type_permits_in_place_element_mutation() {
        // `[mut [int]] m`: `m` can't grow/shrink, but each element can be mutated.
        assert_ok("def main():\n    var [mut [int]] m = [[1]]\n    m[0].push(2)\n    m[0][0] = 3\n");
        assert_rejected("def main():\n    var [mut [int]] m = [[1]]\n    m.push([2])\n", "m");
        assert_rejected("def main():\n    var [mut [int]] m = [[1]]\n    m[0] = [2]\n", "m");
    }

    #[test]
    fn function_return_type_infers_a_collection() {
        assert_rejected("[int] make():\n    return [1]\n\ndef main():\n    var v = make()\n    v.push(2)\n", "v");
        assert_ok("[int] make():\n    return [1]\n\ndef main():\n    var mut v = make()\n    v.push(2)\n");
    }

    #[test]
    fn discarded_non_void_calls_are_must_use_errors() {
        let free = errors_for("def int f(): 5\n\ndef main():\n    f()\n    print \"x\"\n");
        assert!(free.iter().any(|m| m.contains("return value discarded")), "{free:?}");
        let method = errors_for("struct C:\n    req int get(): 1\n\ndef main():\n    let c = C()\n    c.get()\n    print \"x\"\n");
        assert!(method.iter().any(|m| m.contains("return value discarded")), "{method:?}");
    }

    #[test]
    fn must_use_exempts_bound_discarded_void_and_tail_calls() {
        let src = "def int f(): 5\ndef g(): print \"g\"\n\ndef main():\n    _ = f()\n    let x = f()\n    g()\n    f()\n";
        let errs = errors_for(src);
        assert!(!errs.iter().any(|m| m.contains("return value discarded")), "{errs:?}");
    }

    #[test]
    fn unknown_receiver_types_are_never_flagged() {
        // `x`'s type is unknown to the checker (opaque call result): no diagnostic.
        assert_ok("def main():\n    var x = unknown_fn()\n    x.push(2)\n    x[0] = 1\n");
    }

    #[test]
    fn user_struct_method_named_like_a_collection_method_is_not_this_checks_business() {
        // `Bag.push` is the struct's own method — the struct `def`/`req` rules own it.
        assert_ok("struct Bag:\n    var int n = 0\n    def push(int k):\n        n = n + k\n\ndef main():\n    mut Bag b = Bag(0)\n    b.push(1)\n");
    }

    #[test]
    fn implicit_self_field_is_not_confused_with_a_same_named_global() {
        let src = "var [int] items = [1]\n\nstruct Bag:\n    var mut [int] items = []\n    def add_item(int k):\n        items.push(k)\n\ndef main():\n    mut Bag b = Bag([])\n    b.add_item(1)\n";
        assert_ok(src);
    }

    #[test]
    fn shadowing_uses_the_innermost_binding() {
        assert_ok("def main():\n    var [int] v = [1]\n    if true:\n        var mut [int] v = [2]\n        v.push(3)\n");
    }

    #[test]
    fn mutating_a_captured_var_collection_in_a_closure_is_rejected() {
        assert_rejected("def main():\n    var [int] v = [1]\n    let f = (): v.push(2)\n    f()\n", "v");
    }
}

/// docs/book.md "Parameter passing hierarchy" (`var` ≥ `mut` ≥ `let`): a caller may pass
/// a more-permissive binding into a less-permissive parameter, never the reverse.
/// Previously a documented gap (CLAUDE.md): passing a `let` binding into a `var`
/// parameter compiled and ran silently.
#[cfg(test)]
mod call_mut_hierarchy_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    fn assert_rejected(src: &str, arg: &str, kw: &str) {
        let errs = errors_for(src);
        assert!(
            errs.iter().any(|e| e.contains(&format!("`{arg}`")) && e.contains(&format!("`{kw}` parameter")) && e.contains("`var` ≥ `mut` ≥ `let`")),
            "expected a mut-hierarchy rejection for `{arg}` into a `{kw}` parameter, got {errs:?}\nsrc:\n{src}"
        );
    }

    fn assert_ok(src: &str) {
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}\nsrc:\n{src}");
    }

    #[test]
    fn let_into_var_param_is_rejected() {
        assert_rejected(
            "def add_one(var int x):\n    x += 1\ndef main():\n    let n = 5\n    add_one(n)\n",
            "n", "var",
        );
    }

    #[test]
    fn mut_into_var_param_is_rejected() {
        // `mut` is fixed (not rebindable) — insufficient for a `var` parameter, which
        // may reseat the caller's own variable.
        assert_rejected(
            "def reseat(var int x):\n    x = 9\ndef main():\n    mut n = 5\n    reseat(n)\n",
            "n", "var",
        );
    }

    #[test]
    fn let_into_mut_param_is_rejected() {
        assert_rejected(
            "struct Point:\n    var float x\n    var float y\ndef mutate(mut Point p):\n    p.x = 7.0\ndef main():\n    let q = Point(1.0, 2.0)\n    mutate(q)\n",
            "q", "mut",
        );
    }

    #[test]
    fn let_into_mut_collection_param_is_rejected() {
        assert_rejected(
            "def fill(mut [int] b):\n    b.push(1)\ndef main():\n    let buf = [1]\n    fill(buf)\n",
            "buf", "mut",
        );
    }

    #[test]
    fn var_satisfies_mut_param() {
        assert_ok("struct Point:\n    var float x\n    var float y\ndef mutate(mut Point p):\n    p.x = 7.0\ndef main():\n    var p = Point(1.0, 2.0)\n    mutate(p)\n");
    }

    #[test]
    fn var_satisfies_var_param() {
        assert_ok("def reseat(var int x):\n    x = 9\ndef main():\n    var n = 5\n    reseat(n)\n");
    }

    #[test]
    fn var_mut_satisfies_var_struct_param() {
        assert_ok("struct Point:\n    var float x\n    var float y\ndef reseat(var Point p):\n    p = Point(0.0, 0.0)\ndef main():\n    var mut p = Point(1.0, 2.0)\n    reseat(p)\n");
    }

    #[test]
    fn mut_satisfies_mut_param() {
        assert_ok("struct Point:\n    var float x\n    var float y\ndef mutate(mut Point p):\n    p.x = 7.0\ndef main():\n    mut p = Point(1.0, 2.0)\n    mutate(p)\n");
    }

    #[test]
    fn let_into_let_param_is_fine() {
        assert_ok("def show(Point p):\n    print p.x\nstruct Point:\n    float x\n    float y\ndef main():\n    let p = Point(1.0, 2.0)\n    show(p)\n");
    }

    #[test]
    fn let_into_mut_struct_method_param_is_rejected() {
        assert_rejected(
            "struct Box:\n    var int value = 0\n    def set_from(mut Box other):\n        value = other.value\ndef main():\n    let b1 = Box(5)\n    mut b2 = Box(0)\n    b2.set_from(b1)\n",
            "b1", "mut",
        );
    }

    #[test]
    fn mut_satisfies_mut_struct_method_param() {
        assert_ok("struct Box:\n    var int value = 0\n    def set_from(mut Box other):\n        value = other.value\ndef main():\n    mut b1 = Box(5)\n    mut b2 = Box(0)\n    b2.set_from(b1)\n");
    }

    #[test]
    fn non_variable_argument_is_never_flagged() {
        // Only a bare variable argument is checked — a field, index, or call-result
        // argument is never guessed at.
        assert_ok("struct Box:\n    var int value = 0\ndef fill(mut [int] b):\n    b.push(1)\ndef main():\n    mut Box h = Box(0)\n    fill([1])\n");
    }

    // A loop / pattern / comprehension variable cannot be written `mut` (the grammar has
    // no spelling for it), so it is exempt from the hierarchy check — otherwise
    // `for x in handles: bump(x)` into a `mut` parameter would be unfixable.
    const BUMP: &str = "struct Counter:\n    var int n = 0\n    def inc():\n        n += 1\ndef bump(mut Counter'actor c):\n    c.inc()\nstruct Runner:\n    def go(mut Counter'actor c):\n        c.inc()\n";

    #[test]
    fn for_variable_into_mut_param_is_fine() {
        assert_ok(&format!("{BUMP}def main():\n    let [Counter'actor] hs = []\n    for x in hs:\n        bump(x)\n"));
    }

    #[test]
    fn for_variable_into_mut_method_param_is_fine() {
        assert_ok(&format!("{BUMP}def main():\n    mut r = Runner()\n    let [Counter'actor] hs = []\n    for x in hs:\n        r.go(x)\n"));
    }

    #[test]
    fn for_variable_into_var_param_is_fine() {
        assert_ok("def reseat(var int x):\n    x = 9\ndef main():\n    for i in [1, 2]:\n        reseat(i)\n");
    }

    #[test]
    fn match_pattern_variable_into_mut_param_is_fine() {
        assert_ok(&format!("{BUMP}enum Slot:\n    Full(Counter'actor)\n    Empty\ndef f(Slot s):\n    match s:\n        Full(c): bump(c)\n        Empty: print 0\n"));
    }

    #[test]
    fn for_variable_exemption_does_not_leak_to_a_let_local() {
        // The same name, declared with `let` inside the loop body, is still checked.
        assert_rejected(
            &format!("{BUMP}def main():\n    for x in [1]:\n        let c = Counter()\n        bump(c)\n"),
            "c", "mut",
        );
        // And a `let` shadowing the loop variable re-arms the check.
        assert_rejected(
            &format!("{BUMP}def main():\n    for c in [1]:\n        let c = Counter()\n        bump(c)\n"),
            "c", "mut",
        );
    }

    #[test]
    fn labeled_argument_is_matched_by_name() {
        assert_rejected(
            "def mutate(var int first, int second):\n    first += second\ndef main():\n    let n = 1\n    mutate(second = 2, first = n)\n",
            "n", "var",
        );
    }
}

#[cfg(test)]
mod scalar_mut_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    fn assert_rejected(src: &str) {
        let errs = errors_for(src);
        assert!(
            errs.iter().any(|e| e.contains("scalar") && e.contains("`var`")),
            "expected a scalar/mut rejection pointing to `var`, got {errs:?}\nsrc:\n{src}"
        );
    }

    fn assert_ok(src: &str) {
        let errs = errors_for(src);
        assert!(errs.is_empty(), "expected no errors, got {errs:?}\nsrc:\n{src}");
    }

    #[test]
    fn mut_scalar_param_is_rejected() {
        assert_rejected("def f(mut int n):\n    n = n + 1\n\ndef main():\n    f(1)\n");
        assert_rejected("def f(mut float x):\n    print x\n\ndef main():\n    f(1.0)\n");
        assert_rejected("def f(mut bool b):\n    print b\n\ndef main():\n    f(true)\n");
        assert_rejected("def f(mut int32 n):\n    print n\n\ndef main():\n    f(1)\n");
    }

    #[test]
    fn var_mut_scalar_param_is_rejected() {
        assert_rejected("def f(var mut int n):\n    n = n + 1\n\ndef main():\n    f(1)\n");
    }

    #[test]
    fn var_scalar_param_out_param_is_fine() {
        assert_ok("def f(var int n):\n    n = n + 1\n\ndef main():\n    var int x = 1\n    f(x)\n");
    }

    #[test]
    fn plain_scalar_param_is_fine() {
        assert_ok("def f(int n):\n    print n\n\ndef main():\n    f(1)\n");
    }

    #[test]
    fn mut_struct_param_is_fine() {
        assert_ok(
            "struct C:\n    var int n\n    def inc():\n        self.n = self.n + 1\n\ndef f(mut C c):\n    c.inc()\n\ndef main():\n    var C c = C(n: 0)\n    f(c)\n",
        );
    }

    #[test]
    fn mut_scalar_method_param_is_rejected() {
        assert_rejected(
            "struct S:\n    int v\n    def bump(mut int by):\n        print by\n\ndef main():\n    let S s = S(v: 1)\n    s.bump(1)\n",
        );
    }

    #[test]
    fn mut_scalar_init_param_nested_is_rejected() {
        assert_rejected(
            "struct S:\n    int v\n    init([mut int] xs):\n        self.v = 0\n\ndef main():\n    let S s = S([1])\n",
        );
    }

    #[test]
    fn mut_scalar_field_is_rejected() {
        assert_rejected("struct S:\n    mut int n\n\ndef main():\n    let S s = S(n: 1)\n");
        assert_rejected("struct S:\n    var mut int n\n\ndef main():\n    let S s = S(n: 1)\n");
    }

    #[test]
    fn plain_and_var_scalar_fields_are_fine() {
        assert_ok("struct S:\n    int a\n    var int b\n\ndef main():\n    let S s = S(a: 1, b: 2)\n");
    }

    #[test]
    fn mut_struct_field_is_fine() {
        assert_ok("struct C:\n    var int n\n\nstruct S:\n    mut C c\n\ndef main():\n    let S s = S(c: C(n: 1))\n");
    }

    #[test]
    fn mut_scalar_array_element_is_rejected() {
        assert_rejected("def main():\n    var [mut int] xs = [1, 2]\n    print xs[0]\n");
        assert_rejected("def f([mut int] xs):\n    print xs[0]\n\ndef main():\n    f([1])\n");
        assert_rejected("struct S:\n    [mut int] xs\n\ndef main():\n    let S s = S(xs: [1])\n");
    }

    #[test]
    fn mut_struct_array_element_is_fine() {
        assert_ok("struct C:\n    var int n\n\ndef f([mut C] cs):\n    print cs[0].n\n\ndef main():\n    f([C(n: 1)])\n");
    }

    #[test]
    fn mut_scalar_dict_value_is_rejected() {
        assert_rejected("def main():\n    var {string=mut int} d = {}\n    print d.len()\n");
        assert_rejected("struct S:\n    {string=mut int} d\n\ndef main():\n    print 1\n");
    }

    #[test]
    fn mut_scalar_tuple_slot_is_rejected() {
        assert_rejected("def main():\n    let (mut int, string) t = (1, \"a\")\n    print t.1\n");
        assert_rejected("def f((mut int, string) t):\n    print t.1\n\ndef main():\n    f((1, \"a\"))\n");
    }

    #[test]
    fn plain_tuple_slot_is_fine() {
        assert_ok("def main():\n    let (int, string) t = (1, \"a\")\n    print t.1\n");
    }

    #[test]
    fn mut_atomic_scalar_still_works() {
        assert_ok("def main():\n    mut counter'atomic = 0\n    print counter\n");
    }
}

#[cfg(test)]
mod view_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    fn has(errs: &[String], needle: &str) -> bool { errs.iter().any(|e| e.contains(needle)) }

    #[test]
    fn well_formed_view_is_accepted() {
        let src = "struct Profile:\n    var string name = \"\"\n\nview Badge:\n    string title\n    state int count = 0\n    state let string token = \"t\"\n    state var mut Profile profile = Profile()\n    bind string name\n    bind var mut Profile owner\n    env string theme\n\n    body():\n        print title\n";
        assert_eq!(errors_for(src), Vec::<String>::new());
    }

    #[test]
    fn native_body_and_contextual_names_are_accepted() {
        let src = "view Leaf:\n    body(): native\n\ndef main():\n    let state = 1\n    let view = state + 1\n    print view\n";
        assert_eq!(errors_for(src), Vec::<String>::new());
    }

    #[test]
    fn pub_state_is_rejected() {
        assert!(has(&errors_for("view V:\n    pub state int n = 0\n"), "`pub state` is not allowed"));
    }

    #[test]
    fn observed_state_is_rejected() {
        let errs = errors_for("struct M:\n    var int x = 0\n\nview V:\n    state M'actor'observed m = M()\n");
        assert!(has(&errs, "cannot be `'observed`"), "{errs:?}");
    }

    #[test]
    fn bind_let_is_rejected() {
        assert!(has(&errors_for("view V:\n    bind let string name\n"), "`bind let name` is rejected"));
    }

    #[test]
    fn bind_with_initializer_is_rejected() {
        assert!(has(&errors_for("view V:\n    bind string name = \"x\"\n"), "has no initializer"));
    }

    #[test]
    fn env_var_and_mut_are_rejected() {
        assert!(has(&errors_for("view V:\n    env var string theme\n"), "`env theme` is read-only"));
        assert!(has(&errors_for("struct T:\n    var int x = 0\n\nview V:\n    env mut T theme\n"), "`env theme` is read-only"));
    }

    #[test]
    fn env_let_is_redundant_but_accepted() {
        assert_eq!(errors_for("view V:\n    env let string theme\n"), Vec::<String>::new());
    }

    #[test]
    fn manual_view_conformance_is_rejected() {
        let tokens = lex("trait View:\n    req string label()\n\nstruct Foo as View:\n    req string label(): \"x\"\n").unwrap();
        let program = parse(tokens).unwrap();
        let errs: Vec<String> = super::check_view_declarations(&program).into_iter().map(|e| e.message).collect();
        assert!(has(&errs, "cannot conform to `View` by hand"), "{errs:?}");
    }

    #[test]
    fn body_with_parameters_and_duplicate_body_are_rejected() {
        assert!(has(&errors_for("view V:\n    body(int x): native\n"), "takes no parameters"));
        assert!(has(&errors_for("view V:\n    body(): native\n    body(): native\n"), "more than once"));
    }
}

#[cfg(test)]
mod dot_variant_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    const ENUM: &str = "enum Axis:\n    Leading\n    Center\n    Trailing\n\n";

    fn assert_names_enum(src: &str) {
        let errs = errors_for(&format!("{ENUM}{src}"));
        assert!(
            errs.iter().any(|e| e.contains("enum 'Axis' has no variant 'Top'") && e.contains("Leading, Center, Trailing")),
            "expected an unknown-variant error naming the enum and its variants, got {errs:?}"
        );
    }

    fn assert_clean(src: &str) {
        let errs = errors_for(&format!("{ENUM}{src}"));
        assert!(errs.is_empty(), "expected no errors, got {errs:?}");
    }

    #[test]
    fn unknown_variant_in_labeled_ctor_arg_is_rejected() {
        assert_names_enum("struct Box:\n    Axis alignment = .Center\n\ndef main():\n    let b = Box(alignment = .Top)\n");
    }

    #[test]
    fn unknown_variant_in_view_ctor_arg_is_rejected() {
        assert_names_enum("view Row:\n    Axis alignment = .Center\n    body(): native\n\ndef main():\n    let r = Row(alignment = .Top)\n");
    }

    #[test]
    fn unknown_variant_in_fn_arg_is_rejected() {
        assert_names_enum("def f(Axis a):\n    print \"{a}\"\n\ndef main():\n    f(.Top)\n    f(a = .Top)\n");
    }

    #[test]
    fn unknown_variant_in_typed_let_is_rejected() {
        assert_names_enum("def main():\n    let Axis a = .Top\n");
    }

    #[test]
    fn unknown_variant_in_return_is_rejected() {
        assert_names_enum("Axis pick():\n    return .Top\n\ndef main():\n    print \"{pick()}\"\n");
    }

    #[test]
    fn valid_return_variant_and_closure_return_are_fine() {
        assert_clean("Axis pick():\n    return .Center\n\ndef main():\n    print \"{pick()}\"\n");
    }

    #[test]
    fn nested_fn_and_closure_do_not_inherit_enclosing_return_type() {
        assert_clean("enum Other:\n    Top\n\nAxis pick():\n    def Other inner():\n        return .Top\n    let f = (int n): inner()\n    return .Center\n\ndef main():\n    print \"{pick()}\"\n");
    }

    #[test]
    fn valid_variants_and_unknown_expected_types_are_fine() {
        assert_clean("struct Box:\n    Axis alignment = .Center\n\ndef f(Axis a):\n    print \"{a}\"\n\ndef main():\n    let b = Box(alignment = .Leading)\n    f(.Trailing)\n    let Axis a = .Center\n");
        // Expected type is not a known enum: nothing to check against.
        assert_clean("struct Box:\n    int n\n\ndef main():\n    let x = .Top\n");
    }
}

#[derive(Debug, Clone, PartialEq)]
enum ArgClass { User(String), Str, Bool, Num }

fn num_type_name(ty: &Type) -> &'static str {
    match ty {
        Type::Int => "int", Type::Uint => "uint", Type::Uint8 => "uint8", Type::Int8 => "int8",
        Type::Int16 => "int16", Type::Int32 => "int32", Type::Int64 => "int64", Type::Int128 => "int128",
        Type::Uint16 => "uint16", Type::Uint32 => "uint32", Type::Uint64 => "uint64", Type::Uint128 => "uint128",
        Type::Float16 => "float16", Type::Float32 => "float32", _ => "float",
    }
}

#[cfg(test)]
mod call_arg_type_tests {
    use crate::lexer::lex;
    use crate::parser::parse;

    fn errors_for(src: &str) -> Vec<String> {
        let tokens = lex(src).expect("lex error");
        let program = parse(tokens).expect("parse error");
        super::check(&program).errors.into_iter().map(|e| e.message).collect()
    }

    const DECLS: &str = "struct Runtime:\n    var int n = 0\nstruct Handle:\n    int id\nint sel(Runtime rt, Handle h):\n    1\n";

    #[test]
    fn swapped_struct_arguments_are_rejected() {
        let src = format!("{DECLS}def main():\n    let rt = Runtime()\n    let h = Handle(1)\n    print sel(h, rt)\n");
        let errs = errors_for(&src);
        assert!(errs.iter().any(|e| e.contains("argument 1 of sel") && e.contains("expects Runtime, got Handle")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("argument 2 of sel") && e.contains("expects Handle, got Runtime")), "{errs:?}");
    }

    #[test]
    fn constructor_else_and_labeled_arguments_are_rejected() {
        let src = format!("{DECLS}def f(Runtime rt, Handle? o):\n    print sel(o else (Handle(-1)), rt)\n    print sel(rt = Handle(1), h = rt)\n");
        let errs = errors_for(&src);
        assert!(errs.iter().any(|e| e.contains("argument 1 of sel")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("argument 2 of sel")), "{errs:?}");
    }

    #[test]
    fn primitive_mismatch_is_rejected() {
        let errs = errors_for("int f(int a, string s):\n    a\ndef main():\n    print f(\"x\", 3)\n");
        assert_eq!(errs.len(), 2, "{errs:?}");
    }

    #[test]
    fn method_argument_mismatch_is_rejected() {
        let src = "struct Apple:\n    int x\nstruct Berry:\n    int y\nstruct Crate:\n    req int take(Apple a):\n        1\ndef main():\n    let c = Crate()\n    print c.take(Berry(1))\n";
        let errs = errors_for(src);
        assert!(errs.iter().any(|e| e.contains("argument 1 of Crate.take") && e.contains("expects Apple, got Berry")), "{errs:?}");
    }

    #[test]
    fn legitimate_coercions_and_unknowns_pass() {
        let src = "struct A:\n    int x\ntrait T:\n    req int v()\nstruct B as T:\n    int y\n    req int v():\n        y\nfloat f(float a, A? o, T t):\n    a\nU id<U>(U u):\n    u\ndef g(A a):\n    print f(1, a, B(1))\n    print f(2.5, nil, B(2))\n    print id(A(1))\n    print id(3)\n";
        let errs = errors_for(src);
        assert!(errs.is_empty(), "{errs:?}");
    }
}
