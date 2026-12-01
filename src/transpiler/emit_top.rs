use super::*;
use super::Transpiler;
use super::helpers::*;

impl Transpiler {
    pub(crate) fn emit_item(&mut self, item: &Item) {
        match item {
            Item::Use(u)    => self.emit_use(u),
            Item::Fn(f) if f.attrs.iter().any(|a| a.name == "singleton") => {
                // `@singleton` (docs/book.md §33) — the checker
                // (`check_di_provider_attrs`) already guarantees, by this point, that `f` is
                // a free top-level function (`f.qualifier.is_none()`, never `main`), takes no
                // parameters, doesn't `throw`/`task`/`stream`, and its return type isn't
                // `'owned` — see that function for why each of those is required for the
                // `LazyLock` + `.clone()` codegen below to be sound.
                self.emit_singleton_fn(f);
            }
            Item::Fn(f) => {
                // Top-level `def TypeName.method():` → emit inside its own `impl TypeName {}`.
                // Multiple impl blocks for the same type are valid in Rust.
                if let Some(type_name) = &f.qualifier.clone() {
                    let prev_self = self.self_type.replace(type_name.clone());
                    self.line(&format!("impl {} {{", type_name));
                    self.indent += 1;
                    self.emit_fn(f, Some(type_name));
                    self.blank();
                    self.indent -= 1;
                    self.line("}");
                    self.blank();
                    self.self_type = prev_self;
                } else if f.name == "main" {
                    // Hoist every `T'static` local in `main`'s body to a module-level
                    // static BEFORE emitting the function itself — `Stmt::Let`'s handling
                    // (emit_stmt.rs) skips re-emitting these as ordinary locals once
                    // `currently_in_main` is set, since the value now lives at module
                    // scope under the same name and resolves there via ordinary Rust
                    // scoping. See docs/qualifiers.md's `'static` section, "Authorized
                    // construction sites" — `main`-scope is promoted identically to top-level.
                    for stmt in &f.body {
                        if let Stmt::Let(s) = stmt {
                            if self.let_type_is_static(s) {
                                self.emit_static_qualified_let_item(s, "");
                            }
                        }
                    }
                    self.currently_in_main = true;
                    self.emit_fn(f, None);
                    self.currently_in_main = false;
                } else {
                    self.emit_fn(f, None);
                }
            }
            Item::Struct(s) => { self.emit_struct(s); self.emit_any_cast_impl(&s.name, &s.type_params); }
            Item::Enum(e)   => { self.emit_enum(e); self.emit_any_cast_impl(&e.name, &e.type_params); }
            Item::Trait(t)  => self.emit_trait(t),
            Item::Ext(e)    => self.emit_ext(e),
            Item::Mod(m)    => self.emit_mod(m),
            Item::Alias(a)  => self.emit_alias(a),
            Item::Let(s)    => {
                if s.is_startup_entity() {
                    let struct_name = format!("Res_{}", s.name);
                    if self.config.ecs_backend == EcsBackend::Bevy {
                        self.line("#[derive(bevy::prelude::Resource, Debug, Clone, Copy, PartialEq, Eq)]");
                        self.line(&format!("pub struct {}(pub Entity);", struct_name));
                        self.line(&format!("impl Default for {} {{", struct_name));
                        self.indent += 1;
                        self.line(&format!("fn default() -> Self {{ {}(Entity::PLACEHOLDER) }}", struct_name));
                        self.indent -= 1;
                        self.line("}");
                    } else {
                        self.line("#[derive(Debug, Clone, PartialEq)]");
                        self.line(&format!("pub struct {}(pub Entity);", struct_name));
                        self.line(&format!("impl Resource for {} {{}}", struct_name));
                        self.line(&format!("impl BoringAnyCast for {} {{ fn boring_as_any(&self) -> &dyn std::any::Any {{ self }} }}", struct_name));
                        self.line(&format!("impl Default for {} {{", struct_name));
                        self.indent += 1;
                        self.line(&format!("fn default() -> Self {{ {}(Entity::default()) }}", struct_name));
                        self.indent -= 1;
                        self.line("}");
                    }
                    return;
                }
                if s.is_asset_let() {
                    let asset_ty = match &s.value {
                        Some(Expr { kind: ExprKind::MethodCall(_, _, args), .. }) if args.len() == 1 => {
                            self.resolve_asset_add_type(&args[0].value)
                        }
                        _ => "Mesh".to_string(),
                    };
                    let struct_name = format!("Res_{}", s.name);
                    if self.config.ecs_backend == EcsBackend::Bevy {
                        self.line("#[derive(bevy::prelude::Resource, Debug, Clone, PartialEq, Eq)]");
                        self.line(&format!("pub struct {}(pub Handle<{}>);", struct_name, asset_ty));
                        self.line(&format!("impl Default for {} {{", struct_name));
                        self.indent += 1;
                        self.line(&format!("fn default() -> Self {{ {}(Handle::default()) }}", struct_name));
                        self.indent -= 1;
                        self.line("}");
                    } else {
                        self.line("#[derive(Debug, Clone, PartialEq)]");
                        self.line(&format!("pub struct {}(pub Handle<{}>);", struct_name, asset_ty));
                        self.line(&format!("impl Resource for {} {{}}", struct_name));
                        self.line(&format!("impl BoringAnyCast for {} {{ fn boring_as_any(&self) -> &dyn std::any::Any {{ self }} }}", struct_name));
                        self.line(&format!("impl Default for {} {{", struct_name));
                        self.indent += 1;
                        self.line(&format!("fn default() -> Self {{ {}(Handle::default()) }}", struct_name));
                        self.indent -= 1;
                        self.line("}");
                    }
                    return;
                }
                if s.is_resource {
                    let vis = "pub ";
                    let ty_s = match &s.ty {
                        Some(t) => self.emit_type(t),
                        None => match &s.value {
                            Some(v) => match &v.kind {
                                ExprKind::Int(_) => "i64".to_string(),
                                ExprKind::UInt64(_) => "u64".to_string(),
                                ExprKind::Float(_) => "f64".to_string(),
                                ExprKind::Bool(_) => "bool".to_string(),
                                ExprKind::Str(_) => "String".to_string(),
                                _ => "()".to_string(),
                            },
                            None => "()".to_string(),
                        },
                    };
                    let struct_name = format!("Res_{}", s.name);
                    if self.config.ecs_backend == EcsBackend::Bevy {
                        self.line("#[derive(bevy::prelude::Resource, Debug, Clone, PartialEq)]");
                    } else {
                        self.line("#[derive(Debug, Clone, PartialEq)]");
                    }
                    self.line(&format!("{}struct {}(pub {});", vis, struct_name, ty_s));
                    if self.config.ecs_backend == EcsBackend::Boring {
                        self.line(&format!("impl Resource for {} {{}}", struct_name));
                        self.line(&format!("impl BoringAnyCast for {} {{ fn boring_as_any(&self) -> &dyn std::any::Any {{ self }} }}", struct_name));
                    }
                    if let Some(val) = &s.value {
                        let val_s = self.emit_expr(val);
                        self.line(&format!("impl Default for {} {{", struct_name));
                        self.indent += 1;
                        self.line(&format!("fn default() -> Self {{ {}({}) }}", struct_name, val_s));
                        self.indent -= 1;
                        self.line("}");
                    } else {
                        self.line(&format!("impl Default for {} {{", struct_name));
                        self.indent += 1;
                        self.line(&format!("fn default() -> Self {{ {}(Default::default()) }}", struct_name));
                        self.indent -= 1;
                        self.line("}");
                    }
                    return;
                }
                // Top-level `static let` → emit as `const` at module scope. GPU targets
                // treat every top-level `let` this way too -- see `emit_program_items`'s
                // classification of `Item::Let` (gated on `is_gpu_target`, not on
                // `kernel_decls` being non-empty). Non-GPU targets do the same, either for
                // a constant `pre_scan` found referenced outside the synthesized `fn
                // main()` (`global_lets_used_elsewhere`) or -- unconditionally, regardless
                // of in-file usage -- for any `pub let` (public API by declaration, same as
                // `pub struct`/`pub def`/`pub enum`) -- see that same classification's
                // third `Item::Let` arm, which this condition must stay in sync with: that
                // arm is the only caller that reaches this point with neither `is_static`
                // nor `is_gpu_target` true, so if its condition ever admits a case this one
                // doesn't, the `else` branch below silently emits an invalid local `pub
                // let` (or drops the item) instead of a module-level item.
                if s.is_static || self.let_type_is_static(s) || self.is_gpu_target || s.is_pub || self.global_lets_used_elsewhere.contains(&s.name) {
                    // A call into an external/opaque type (`Color.srgb(...)`, `Vec2.new(...)`)
                    // or a plain string literal (`top_level_let_is_string_literal`) that isn't
                    // itself scalar-safe -- `top_level_let_is_const_safe` still declines both,
                    // so `top_level_let_is_promotable`'s only other ways to reach here are
                    // `top_level_let_external_call` and `top_level_let_is_string_literal`.
                    // `external_call` is forced `None` under `is_gpu_target` just below (the
                    // external-call detection is host-code-only, unrelated to string literals),
                    // so GPU targets (metal/cuda/wgpu/rocm) never take the external-call branch
                    // -- but DO take the string-literal branch just like any other target: their
                    // *host* Rust is ordinary `std`, same `std::sync::LazyLock`/`Arc` available
                    // as anywhere else. Only the wholly separate `no_std` kernel-module backend
                    // (`transpiler::kernel`, Rust-for-Linux) truly lacks both, and it never
                    // reaches this file's `emit_item` at all (its own `Item::Let` handling
                    // lives in `transpiler/kernel/mod.rs`).
                    // `pub let` at module scope → `pub const`/`pub static`, mirroring `pub
                    // struct`/`pub def`/`pub enum` elsewhere. A bare `let` (no `pub`) keeps
                    // emitting a private item, matching prior behavior for code that never
                    // intended cross-module access.
                    let vis = if s.is_pub { "pub " } else { "" };
                    let external_call = if self.is_gpu_target { None } else { self.top_level_let_external_call(s) };
                    if let Some((type_name, method)) = external_call.filter(|_| !self.top_level_let_is_const_safe(s)) {
                        let rust_ty = self.top_level_let_promoted_type(s, &type_name);
                        let val_str = s.value.as_ref().map(|v| self.emit_expr(v)).unwrap_or_else(|| "()".to_string());
                        if self.is_known_external_const_fn(&type_name, &method)
                            || Self::is_external_enum_variant_construction(&method)
                        {
                            self.line(&format!("{}const {}: {} = {};", vis, s.name, rust_ty, val_str));
                        } else {
                            // Neither a hand-verified const fn nor an enum tuple-variant
                            // construction (see `is_external_enum_variant_construction`) --
                            // `std::sync::LazyLock` compiles regardless of whether the external
                            // call actually is const, unlike guessing `const` and being wrong
                            // (E0015). Already imported: the prelude always emits `use
                            // std::sync::{Mutex, RwLock};` for the multi-threaded fast path and
                            // other cases pull in `std::sync::Arc`, so fully qualifying here
                            // (`std::sync::LazyLock`) rather than adding yet another conditional
                            // prelude import is simplest.
                            self.line(&format!(
                                "{}static {}: std::sync::LazyLock<{}> = std::sync::LazyLock::new(|| {});",
                                vis, s.name, rust_ty, val_str
                            ));
                        }
                    } else if self.top_level_let_is_string_literal(s) {
                        // A plain string literal (`pub let OP_ADD = "operator_add"` / `pub let
                        // string OP_ADD = "operator_add"`) -- never a `const`, since
                        // `Rc/Arc::<str>::from(...)` isn't a const fn, so this always takes the
                        // same lazily-initialized `static` form as a non-const-fn external call
                        // above. Name is emitted verbatim (not uppercased) -- like the external-
                        // call branch above and unlike the scalar fallback below, nothing rewrites
                        // read sites to an uppercased name for this case (see
                        // `gpu_top_level_const_names`'s doc comment), so the emitted name must
                        // match what `.br` source (and `emit_expr`/`emit_expr_owned`) already
                        // reference verbatim.
                        //
                        // Always `Arc<str>` here, NEVER `self.str_ptr()`/`self.str_from` (which
                        // pick `Rc` in single-thread mode) -- a `static` item must be `Sync`
                        // regardless of the target's threading mode, and `Rc<str>` isn't. Same
                        // reasoning as the module-level mutable-`var`-global static just above
                        // (`std::sync::LazyLock<std::sync::Mutex<Arc<str>>>`, hardcoded `Arc<str>`
                        // there too) -- and same fixup: `transpile_with_config`'s single-thread
                        // `Arc<str>` → `Rc<str>` blanket replace would wrongly rewrite this literal
                        // `Arc<str>` too, so it carries a matching undo rule
                        // (`std::sync::LazyLock<Rc<str>>` → `std::sync::LazyLock<Arc<str>>`) that
                        // must stay in sync with the exact literal text emitted here.
                        let rust_ty = "Arc<str>".to_string();
                        let ExprKind::Str(lit) = &s.value.as_ref().expect("string-literal let always has a value").kind else {
                            unreachable!("top_level_let_is_string_literal guarantees an ExprKind::Str value")
                        };
                        let val_str = format!("Arc::<str>::from(\"{}\")", escape_str(lit));
                        self.line(&format!(
                            "{}static {}: std::sync::LazyLock<{}> = std::sync::LazyLock::new(|| {});",
                            vis, s.name, rust_ty, val_str
                        ));
                    } else if let Some((vec_name, _)) = self.top_level_let_is_vec_array(s) {
                        let val = s.value.as_ref().unwrap();
                        let ExprKind::Array(elems) = &val.kind else { unreachable!() };
                        let val_str = if vec_name == "Vec2" {
                            let e0 = self.emit_expr(&elems[0]);
                            let e1 = self.emit_expr(&elems[1]);
                            format!("Vec2::new(({}) as f32, ({}) as f32)", e0, e1)
                        } else {
                            let e0 = self.emit_expr(&elems[0]);
                            let e1 = self.emit_expr(&elems[1]);
                            let e2 = self.emit_expr(&elems[2]);
                            format!("Vec3::new(({}) as f32, ({}) as f32, ({}) as f32)", e0, e1, e2)
                        };
                        let const_name = s.name.to_uppercase();
                        self.line(&format!("{}const {}: {} = {};", vis, const_name, vec_name, val_str));
                    } else if self.top_level_let_is_typed_array(s) {
                        let rust_ty = match &s.ty {
                            Some(ty) => self.emit_type(ty),
                            None => format!("Vec<{}>", crate::transpiler::helpers::untyped_array_literal_elem(s).expect("untyped promoted array has a literal element type")),
                        };
                        let val_str = s.value.as_ref().map(|v| self.emit_expr_owned(v)).unwrap_or_else(|| "Vec::new()".to_string());
                        self.line(&format!(
                            "{}static {}: std::sync::LazyLock<{}> = std::sync::LazyLock::new(|| {});",
                            vis, s.name.to_uppercase(), rust_ty, val_str
                        ));
                    } else if self.let_type_is_static(s) {
                        self.emit_static_qualified_let_item(s, vis);
                    } else {
                        // `_` is not a valid const item type in Rust (E0121) -- unlike a `let`,
                        // where the compiler can infer it. Without an explicit boring type
                        // annotation, infer one from a scalar literal initializer (the only
                        // shape `top_level_let_is_const_safe`, in `emit_program_items`, allows
                        // through without a declared type) -- unwrapping a leading unary op
                        // first, same as `top_level_let_is_const_safe` itself, so a negative
                        // constant (`let x = -450.0`) still infers `f64` instead of falling
                        // through to the invalid `_` placeholder.
                        //
                        // An untyped integer literal defaults to `isize`, matching `int`'s own
                        // `emit_type` mapping (Type::Int -> "isize") and how an ordinary untyped
                        // local `let x = 5` already behaves -- NOT `i64`. An untyped top-level
                        // constant is otherwise indistinguishable, at any comparison/arithmetic
                        // site, from a `let`-bound `int` value (itself `isize`), so giving it a
                        // narrower fixed-width Rust type here breaks type-checking the moment the
                        // two are compared, even though `boring build` itself reports success and
                        // only the later `cargo build` surfaces the mismatch.
                        fn literal_ty_str(v: &Expr) -> Option<&'static str> {
                            match &v.kind {
                                ExprKind::Int(_)   => Some("isize"),
                                ExprKind::Float(_) => Some("f64"),
                                ExprKind::Bool(_)  => Some("bool"),
                                ExprKind::UnaryOp(_, inner) => literal_ty_str(inner),
                                _ => None,
                            }
                        }
                        let ty_str = s.ty.as_ref().map(|t| self.emit_type(t)).unwrap_or_else(|| {
                            s.value.as_ref().and_then(literal_ty_str).unwrap_or("_").to_string()
                        });
                        let fixed_lit = s.ty.as_ref().and_then(Self::fixed_fmt_of_type)
                            .and_then(|fmt| s.value.as_ref().and_then(|v| self.emit_fixed_literal(v, &fmt)));
                        let val_str = fixed_lit.unwrap_or_else(|| s.value.as_ref().map(|v| self.emit_expr(v)).unwrap_or_else(|| "()".to_string()));
                        // Uppercase the Rust identifier, on every target (not just GPU —
                        // see the matching, now target-agnostic comment on
                        // `gpu_top_level_const_names`'s population site, mod.rs). A fn
                        // parameter (or pattern binding, e.g. `while let Some(n) = ...`)
                        // whose name matches an in-scope `const` is parsed by Rust as a
                        // refutable pattern matching that constant's *value*, not a fresh
                        // binding -- a hard error the moment the types differ, or an
                        // outright "function parameters cannot shadow constants" (E0308 /
                        // E0530). Kernel constructors commonly use `width`/`height` as
                        // parameter names (see `wgpu::host::emit_kernel_new`), which
                        // collides with exactly the top-level names the docs' own
                        // examples use (`let width = 800`, see examples/game_of_life.br)
                        // -- and a plain CPU program hits the identical restriction with
                        // any common short name (`let n = 255` vs. `fn countdown(n)`,
                        // confirmed via examples/hello.br). `map_builtin_var` does the
                        // matching read-side rewrite via `gpu_top_level_const_names`.
                        let const_name = s.name.to_uppercase();
                        self.line(&format!("{}const {}: {} = {};", vis, const_name, ty_str, val_str));
                    }
                } else {
                    self.emit_let(s, false);
                }
            }
            Item::Stmt(s)   => self.emit_stmt(s, false),
            // Real GPU targets (cuda/metal/wgpu/rocm) never reach this arm for their
            // kernels: `is_gpu_target` configs emit device code through their own
            // separate pipeline (see e.g. `transpiler::wgpu::transpile_wgpu`) and only
            // splice this transpiler's *host* Rust in around it. Reaching here with
            // `is_gpu_target` false means the `std` target -- which has no GPU backend
            // at all -- silently dropped the whole kernel struct, along with its device
            // code and any `k(...)`/`kernel:` dispatch that referenced it.
            Item::Kernel(k) => {
                if !self.is_gpu_target {
                    self.push_warning(k.line, k.col, format!(
                        "GPU kernel '{}' has no effect under the 'std' transpile target and is dropped \
                         entirely -- build with `--target cuda`, `--target metal`, `--target wgpu`, or \
                         `--target rocm` to emit its device code",
                        k.name
                    ));
                }
            }
        }
    }

    /// Emits a `T'static NAME = Ctor(...)` binding as a module-level
    /// `static NAME: LazyLock<T> = LazyLock::new(|| Ctor(...));`. Shared by two
    /// callers: a top-level `Item::Let` (via `emit_item` above) and a `main`-scope
    /// `let` (via `emit_fn`'s pre-scan, since a `main`-scope `T'static` binding is
    /// promoted to the exact same module-level item — see docs/qualifiers.md's
    /// `'static` section, "Authorized construction sites", which treats the two
    /// identically).
    /// Always takes the `LazyLock` form rather than trying to prove const-safety
    /// first (a `const` for the provably-safe subset is a valid future optimization,
    /// not attempted yet). Name emitted verbatim (not uppercased) — matches the
    /// external-call/string-literal convention in `emit_item`'s `Item::Let` arm, not
    /// the bare-scalar branch there, since nothing rewrites read sites to an
    /// uppercased name for this case.
    pub(crate) fn emit_static_qualified_let_item(&mut self, s: &LetStmt, vis: &str) {
        let Type::Qualified(inner_ty, OwnerQual::Static) = s.ty.as_ref().expect("caller guarantees let_type_is_static") else {
            unreachable!("caller guarantees a Qualified(_, Static) type")
        };
        if let Some(reason) = self.static_sync_violation(inner_ty, &mut std::collections::HashSet::new()) {
            self.push_error(s.line, s.col, format!(
                "'{}' cannot be 'static under --threading single — {} is not thread-safe \
                 (Rc/RefCell) in this mode; use a static-safe form or build with --threading multi",
                s.name, reason
            ));
        }
        let rust_ty = self.emit_type(inner_ty);
        let val_str = s.value.as_ref().map(|v| self.emit_expr(v)).unwrap_or_else(|| "()".to_string());
        self.line(&format!(
            "{}static {}: std::sync::LazyLock<{}> = std::sync::LazyLock::new(|| {});",
            vis, s.name, rust_ty, val_str
        ));
        self.static_backing_names.insert(s.name.clone());
    }

    /// The `'static` `Sync` gate (docs/qualifiers.md's `'static` section, "`Sync`
    /// requirement, independent of `--threading`"): a Rust `static`/`LazyLock<T>` requires
    /// `T: Sync` regardless of the project's `--threading` flag. Under
    /// `ThreadingMode::Multi` every qualifier already resolves to an `Arc`/`Mutex`/
    /// `RwLock`-based form, all `Sync` — nothing to check. Under `Single`,
    /// `'shared`/`'weak` map to `Rc`/`Weak` and `'actor`/`'guard` both collapse to
    /// `Rc<RefCell<T>>` (`docs/qualifiers.md:577-590`) — none of those are `Sync`.
    /// Recurses into named struct fields (`self.struct_fields`) so a violation
    /// nested inside another struct is still caught, not just one at the outermost
    /// qualifier — `seen` guards against infinite recursion on a cyclic struct
    /// definition. Returns `Some(reason)` naming the first violation found, else
    /// `None`.
    fn static_sync_violation(&self, ty: &Type, seen: &mut std::collections::HashSet<String>) -> Option<String> {
        if !matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
            return None;
        }
        match ty {
            Type::Qualified(inner, OwnerQual::Shared) =>
                Some(format!("a nested 'shared value ({})", self.emit_type(inner))),
            Type::Qualified(inner, OwnerQual::Actor | OwnerQual::ActorTask) =>
                Some(format!("a nested 'actor value ({})", self.emit_type(inner))),
            Type::Qualified(inner, OwnerQual::Guard | OwnerQual::GuardTask) =>
                Some(format!("a nested 'guard value ({})", self.emit_type(inner))),
            Type::Qualified(inner, OwnerQual::Weak) =>
                Some(format!("a nested 'weak value ({})", self.emit_type(inner))),
            Type::Qualified(inner, _) => self.static_sync_violation(inner, seen),
            Type::Optional(inner) | Type::Array(inner) | Type::ArrayN(inner, _) | Type::ArrayNExpr(inner, _) | Type::Set(inner) =>
                self.static_sync_violation(inner, seen),
            Type::Dict(k, v) => self.static_sync_violation(k, seen).or_else(|| self.static_sync_violation(v, seen)),
            Type::Tuple(elems) => elems.iter().find_map(|t| self.static_sync_violation(t, seen)),
            Type::Named(n) => {
                if !seen.insert(n.clone()) { return None; }
                self.struct_fields.get(n.as_str())
                    .and_then(|fields| fields.iter().find_map(|(_, fty)| self.static_sync_violation(fty, seen)))
            }
            _ => None,
        }
    }

    // ── use declarations ─────────────────────────────────────────────────────

    pub(crate) fn emit_use(&mut self, u: &UseDecl) {
        // `use boring_mod.*` / `use boring_mod.x` — `emit_mod` inlines items directly into the
        // current scope (no Rust `mod` block), so any `use` pointing at a Boring module would
        // produce an unresolvable `use boring_mod::*`.  Skip such imports entirely.
        if let Some(root) = u.path.first() {
            if self.boring_mod_names.contains(root.as_str()) {
                return;
            }
            // `use super.*` emitted from inside a Boring `mod` that is being inlined into the
            // top-level file also has no meaning (there is no enclosing Rust module).
            if root == "super" {
                return;
            }
            if self.config.ecs_backend == EcsBackend::Boring && root == "ecs" {
                return;
            }
            // `use boring.<module>` — first-party stdlib, resolved against the embedded
            // source in `stdlib_embed` rather than `source_dir` (there is no file on disk).
            // Must be checked before the `source_dir`-relative existence check below, which
            // would otherwise fall through to emitting a broken literal `use boring::x;`.
            if root == "boring" {
                let module = u.path.get(1).map(String::as_str).unwrap_or("");
                match crate::stdlib_embed::lookup(module) {
                    Some(src) => self.inline_boring_stdlib_use(module, src, u.line, u.col),
                    None => self.push_error(u.line, u.col, format!("unknown boring stdlib module '{module}'")),
                }
                return;
            }
            // `use <name>.xxx` where `name` is a project dependency declared in the current
            // project's boring.toml `[deps]` (see `BoringToml::resolve_deps`,
            // docs/cross-project-code-sharing-gap.md). Checked after `boring` (which `[deps]`
            // can never shadow) and before the `source_dir`-relative check below, since a
            // named dependency always resolves against its own root, never the current
            // project's directory. An ordinary external crate (`use rand.Rng`, not a
            // declared dependency name) falls through unaffected.
            if let Some(dep_root) = self.deps.get(root.as_str()) {
                let rel: std::path::PathBuf = u.path[1..].iter().collect::<std::path::PathBuf>().with_extension("br");
                let candidate = dep_root.join(&rel);
                if candidate.exists() {
                    self.inline_boring_use(&candidate, u.line, u.col);
                } else {
                    self.push_error(u.line, u.col, format!(
                        "cannot find '{}' in dependency '{}' (looked in {})",
                        rel.display(), root, dep_root.display()
                    ));
                }
                return;
            }
        }

        // Check if this resolves to a Boring source file — if so, inline it.
        let rel: std::path::PathBuf = u.path.iter().collect::<std::path::PathBuf>().with_extension("br");
        let candidate = self.source_dir.join(&rel);
        if candidate.exists() {
            self.inline_boring_use(&candidate, u.line, u.col);
            return;
        }

        // Track external crate dependencies for Cargo.toml generation.
        if let Some(root) = u.path.first() {
            if root == "reqwest" {
                self.uses_reqwest = true;
            }
        }

        let path = if u.path.first().map(|s| s.as_str()) == Some("ecs") {
            let sub = u.path.get(1).map(String::as_str);
            match sub {
                Some("input") => {
                    if u.path.get(2).map(String::as_str) == Some("keyboard") {
                        "bevy::input::keyboard".to_string()
                    } else {
                        "bevy::input".to_string()
                    }
                }
                Some("render") => "bevy::render::render_resource".to_string(),
                Some("sprite") => "bevy::sprite".to_string(),
                Some("audio") => "bevy::audio".to_string(),
                Some("asset") => "bevy::asset".to_string(),
                Some("window") => "bevy::window".to_string(),
                Some("time") => "bevy::time".to_string(),
                Some("ui") => "bevy::ui".to_string(),
                None => "bevy::prelude".to_string(),
                Some(other) => format!("bevy::{}", other),
            }
        } else {
            u.path.join("::")
        };

        // Filter out items already imported by the standard/ECS prelude to avoid
        // "defined multiple times" errors (e.g. `use std.collections.HashMap`).
        let prelude_types = [
            "HashMap", "HashSet", "Duration",
            "Extent3d", "TextureDimension", "TextureFormat", "RenderAssetUsages",
            "Anchor", "KeyboardInput", "ButtonState", "Volume",
            "Camera2D", "Camera3D", "Camera2d", "Camera3d",
            "Transform", "Sprite", "Commands", "Entity", "Vec2", "Vec3", "Time", "ClearColor",
        ];
        let is_time_path = matches!(path.as_str(), "std::time" | "tokio::time");
        let is_ecs_or_prelude_path = path.starts_with("bevy") || path.starts_with("std::collections") || is_time_path;
        let filtered_items: Vec<&String> = if is_ecs_or_prelude_path {
            u.items.iter().filter(|item| !prelude_types.contains(&item.as_str())).collect()
        } else {
            u.items.iter().collect()
        };
        // If all items were filtered out, or the single unqualified import is already covered, skip.
        let full_path_in_prelude = matches!(path.as_str(),
            "std::collections::HashMap" | "std::collections::HashSet"
        );
        if full_path_in_prelude { return; }
        if u.items.is_empty() && full_path_in_prelude { return; }
        // Every `.br` file of a project (and every `--target` GPU flattening of it) ends up in
        // ONE Rust namespace — `include!`d into `main.rs`, or concatenated into a single
        // `main.rs` — so two sibling modules that both `use std.fs.File` would otherwise emit
        // `use std::fs::File;` twice and hit E0252 ("defined multiple times"). Dedupe on the
        // fully-qualified imported name, per item, so `use std.fs.File` followed by
        // `use std.fs.File, Read` only re-imports what is actually new. Two *different* paths
        // importing the same bare name stay a genuine collision and are left to rustc.
        let s = if u.glob {
            if !self.emitted_external_uses.insert(format!("{path}::*")) { return; }
            format!("use {}::*;", path)
        } else if filtered_items.is_empty() {
            return;
        } else {
            let fresh: Vec<&String> = filtered_items.iter().copied()
                .filter(|item| self.emitted_external_uses.insert(format!("{path}::{item}")))
                .collect();
            match fresh.as_slice() {
                [] => return,
                [one] => format!("use {}::{};", path, one),
                many => format!("use {}::{{{}}};", path, many.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")),
            }
        };
        self.line(&s);
    }

    /// Recursively pre-scan all reachable `.br` use files without marking them as `loaded`.
    /// This populates fn_throws, fn_sigs, struct_fields, etc. for all files before any code is
    /// emitted, so forward references to throws functions work correctly across file boundaries.
    pub(crate) fn deep_pre_scan(&mut self, program: &crate::ast::Program, visited: &mut std::collections::HashSet<std::path::PathBuf>) {
        let rewritten;
        let program = if self.dyn_fact_pass || self.shared_dyn_traits.is_empty() {
            program
        } else {
            let mut cloned = program.clone();
            let view = self.trait_borrow_resolved.then_some(share_dyn_traits::BorrowView {
                fns: &self.trait_borrowed_fns,
                methods: &self.trait_borrowed_methods,
                by_name: &self.trait_borrowed_method_by_name,
            });
            share_dyn_traits::rewrite_program(&mut cloned, &self.shared_dyn_traits, view.as_ref());
            rewritten = cloned;
            &rewritten
        };
        // Qualifier arguments (`Board<elem'actor>`) become their specialised names before anything
        // is registered (see `monomorphize::rewrite_qual_program`).
        let qual_rewritten;
        let mut qual_uses = Vec::new();
        let program = match monomorphize::rewrite_qual_program(program) {
            Some((p, uses)) => {
                self.has_qual_generics = true;
                qual_uses = uses;
                qual_rewritten = p;
                &qual_rewritten
            }
            None => program,
        };
        // An `'observed` chain given as a qualifier argument only becomes a type of the emitted
        // program in the specialised copy, which may live in another file than the entry one
        // whose syntactic scan decides on the runtime support (`program_uses_observed`).
        if qual_uses.iter().any(|u| u.type_args.iter().any(|a| matches!(a, Type::QualArg(c) if c.contains(&OwnerQual::Observed)))) {
            self.uses_observed.set(true);
        }
        if self.dyn_fact_pass {
            self.dyn_facts.collect(program);
            return self.deep_pre_scan_uses(program, visited);
        }
        self.pre_scan(program);
        self.deep_scanned_programs.push(program.clone());
        if self.is_gpu_target {
            self.compute_gpu_device_only_fns(program);
        }
        self.collect_trait_borrow_facts(program);
        // Cross-file monomorphization (see `monomorphize.rs`'s module doc comment):
        // fold two more things into this same recursive walk over every reachable
        // file, so the whole file graph's generic decls and turbofish call sites end
        // up visible to each other without any extra re-parse. By the time the
        // OUTERMOST `deep_pre_scan` call returns, both are fully populated for the
        // entire reachable graph regardless of visit order.
        for item in &program.items {
            match item {
                crate::ast::Item::Struct(s) => {
                    if !s.type_params.is_empty() {
                        self.global_generic_structs.entry(s.name.clone()).or_insert_with(|| s.clone());
                    }
                    // Generic-method registry (`obj.method<T>(...)`): ANY struct
                    // (generic or not) may declare a method with its own, separate
                    // type param — see `global_generic_methods`'s doc comment.
                    for m in &s.methods {
                        let own_type_params: Vec<String> = m.type_params.iter()
                            .filter(|p| !s.type_params.contains(p))
                            .cloned()
                            .collect();
                        if !own_type_params.is_empty() {
                            self.global_generic_methods.entry(m.name.clone())
                                .or_default()
                                .push((s.name.clone(), monomorphize::MethodOwnerKind::Struct, own_type_params, m.clone()));
                        }
                    }
                }
                // Free functions only — mirrors `monomorphize_program`'s own local
                // scan (see that module for why the qualifier exclusion is defensive
                // rather than load-bearing).
                crate::ast::Item::Fn(f) if !f.type_params.is_empty() && f.qualifier.is_none() => {
                    self.global_generic_fns.entry(f.name.clone()).or_insert_with(|| f.clone());
                }
                // Same generic-method registry as the struct arm above, for an
                // `ext TypeName: def m<U>(...): ...` block's own methods — the
                // "owner name" is the ext block's extended type name
                // (`ExtDecl::type_name`) rather than a struct's own `name`.
                crate::ast::Item::Ext(ext) => {
                    if monomorphize::is_qual_generic_item(item) {
                        self.global_qual_exts.push(ext.clone());
                        self.has_qual_generics = true;
                    }
                    for m in &ext.methods {
                        let own_type_params: Vec<String> = m.type_params.iter()
                            .filter(|p| !ext.type_params.contains(p))
                            .cloned()
                            .collect();
                        if !own_type_params.is_empty() {
                            self.global_generic_methods.entry(m.name.clone())
                                .or_default()
                                .push((ext.type_name.clone(), monomorphize::MethodOwnerKind::Ext, own_type_params, m.clone()));
                        }
                    }
                }
                // Same generic-method registry, for an enum's own methods.
                crate::ast::Item::Enum(en) => {
                    if monomorphize::has_qual_params(&en.type_params) {
                        self.global_qual_enums.entry(en.name.clone()).or_insert_with(|| en.clone());
                        self.has_qual_generics = true;
                    }
                    for m in &en.methods {
                        let own_type_params: Vec<String> = m.type_params.iter()
                            .filter(|p| !en.type_params.contains(p))
                            .cloned()
                            .collect();
                        if !own_type_params.is_empty() {
                            self.global_generic_methods.entry(m.name.clone())
                                .or_default()
                                .push((en.name.clone(), monomorphize::MethodOwnerKind::Enum, own_type_params, m.clone()));
                        }
                    }
                }
                _ => {}
            }
        }
        let candidates = monomorphize::collect_candidate_calls(program);
        // Method calls resolved by qualifier inference (`g.merge(b)`) are reported under the
        // method's name behind a dot: they feed the method registry, not the free one.
        let (method_uses, qual_uses): (Vec<_>, Vec<_>) = qual_uses.into_iter().partition(|u| u.name.starts_with('.'));
        self.pending_method_call_candidates.extend(method_uses.into_iter().map(|u| monomorphize::MethodCandidateCall {
            method_name: u.name[1..].to_string(), type_args: u.type_args, enclosing_type_params: u.enclosing_type_params,
        }));
        self.pending_generic_call_candidates.extend(qual_uses);
        self.pending_generic_call_candidates.extend(candidates.free);
        self.pending_method_call_candidates.extend(candidates.methods);
        self.deep_pre_scan_uses(program, visited);
        // Qualifier inference needs every struct this file's functions mention, including
        // those declared in the files it `use`s (their fields decide whether a loop variable
        // over `m.children` is a known struct, i.e. whether a recursive call passes `&c`) —
        // so it runs after the imported files have been pre-scanned, not before.
        // Deferred to the end of the whole scan (`run_pending_pre_infer`): a file can mention
        // a struct that a *later* `use` in the entry file registers (e.g. `use values` before
        // `use numlib.big_num.*`), which this per-file pass would not know yet.
        self.pending_pre_infer.push(program.clone());
    }

    /// Run the speculative qualifier pre-inference for every file queued by `deep_pre_scan`,
    /// now that every struct of every reachable file is registered.
    pub(crate) fn run_pending_pre_infer(&mut self) {
        let programs = std::mem::take(&mut self.pending_pre_infer);
        for program in &programs {
            self.pre_infer_fn_qualifiers(program);
        }
        // Struct field qualifiers seen from every file (see `infer_field_cross_file.rs`). A field
        // that changes can change what the signatures infer (and the reverse), so alternate to a
        // fixed point; each round only ever narrows candidate sets, so it terminates.
        for _ in 0..8 {
            if !self.infer_cross_file_field_qualifiers(&programs) { break; }
            for program in &programs {
                self.pre_infer_fn_qualifiers(program);
            }
        }
    }

    /// The recursion half of `deep_pre_scan`: visit every file `program` `use`s.
    /// An imported file as the real emission will see it: `view` declarations lowered (their
    /// generated state downcasts, `View` methods, ... are what pre-scan facts such as
    /// `downcast_traits` have to be collected from). A file that fails to lower is left raw —
    /// emission reports the real error.
    fn lowered_for_pre_scan(program: crate::ast::Program) -> crate::ast::Program {
        crate::lower_view::lower_module(program.clone()).unwrap_or(program)
    }

    fn deep_pre_scan_uses(&mut self, program: &crate::ast::Program, visited: &mut std::collections::HashSet<std::path::PathBuf>) {
        for item in &program.items {
            if let crate::ast::Item::Use(u) = item {
                // `use boring.<module>` — pre-scan the embedded stdlib source the same way
                // as a real file, so forward references into it (e.g. a stdlib fn called
                // before its `use` line) resolve correctly. See `emit_use`'s matching check
                // for why this must run before the `source_dir`-relative existence check.
                if u.path.first().map(String::as_str) == Some("boring") {
                    let module = u.path.get(1).map(String::as_str).unwrap_or("");
                    let Some(src) = crate::stdlib_embed::lookup(module) else { continue };
                    let synthetic = crate::stdlib_embed::synthetic_path(module);
                    if !visited.insert(synthetic) { continue; }
                    let Ok(mut tokens) = crate::lexer::lex(src) else { continue };
                    crate::errors::shift_token_lines(&mut tokens, crate::errors::register_merged_file(std::path::Path::new(&format!("boring.{module}")), Some(src)));
                    let Ok(sub_program) = crate::parser::parse(tokens) else { continue };
                    let sub_program = Self::lowered_for_pre_scan(sub_program);
                    self.deep_pre_scan(&sub_program, visited);
                    continue;
                }
                // `use <name>.xxx` for a declared [deps] dependency — pre-scan against that
                // dependency's own root instead of `source_dir`. See `emit_use`'s matching
                // check for the full rationale; unlike `emit_use`, a missing file here is
                // silently skipped (this pass never reports errors — `emit_use` will surface
                // the same "not found" error for real when it runs).
                if let Some(root) = u.path.first() {
                    if let Some(dep_root) = self.deps.get(root.as_str()) {
                        let rel: std::path::PathBuf = u.path[1..].iter().collect::<std::path::PathBuf>().with_extension("br");
                        let candidate = dep_root.join(&rel);
                        if !candidate.exists() { continue; }
                        let canonical = match candidate.canonicalize() {
                            Ok(p) => p,
                            Err(_) => continue,
                        };
                        if !visited.insert(canonical.clone()) { continue; }
                        let Ok(source) = std::fs::read_to_string(&canonical) else { continue };
                        let Ok(mut tokens) = crate::lexer::lex(&source) else { continue };
                        crate::errors::shift_token_lines(&mut tokens, crate::errors::register_merged_file(&canonical, None));
                        let Ok(sub_program) = crate::parser::parse(tokens) else { continue };
                        let sub_program = Self::lowered_for_pre_scan(sub_program);
                    self.deep_pre_scan(&sub_program, visited);
                        continue;
                    }
                }
                let rel: std::path::PathBuf = u.path.iter().collect::<std::path::PathBuf>().with_extension("br");
                let candidate = self.source_dir.join(&rel);
                if !candidate.exists() { continue; }
                let canonical = match candidate.canonicalize() {
                    Ok(p) => p,
                    Err(_) => continue,
                };
                if !visited.insert(canonical.clone()) { continue; }
                let source = match std::fs::read_to_string(&canonical) {
                    Ok(s) => s,
                    Err(_) => continue,
                };
                let mut tokens = match crate::lexer::lex(&source) {
                    Ok(t) => t,
                    Err(_) => continue,
                };
                crate::errors::shift_token_lines(&mut tokens, crate::errors::register_merged_file(&canonical, None));
                let sub_program = match crate::parser::parse(tokens) {
                    Ok(p) => p,
                    Err(_) => continue,
                };
                let prev_dir = self.source_dir.clone();
                if let Some(dir) = canonical.parent() {
                    self.source_dir = dir.to_path_buf();
                }
                let sub_program = Self::lowered_for_pre_scan(sub_program);
                    self.deep_pre_scan(&sub_program, visited);
                self.source_dir = prev_dir;
            }
        }
    }

    /// Pre-pass: compute every free function's parameter-qualifier inference up front (in
    /// declaration order, independent of emission order) and propagate the results into
    /// `fn_sigs` — mirrors the cross-function propagation `emit_fn` performs after its own
    /// `emit_body` (see the comment there), just run for every function in the file before any
    /// of them are actually emitted. Without this, a caller emitted *earlier* in the file than
    /// a callee (or, thanks to `deep_pre_scan`'s recursion, in another file) would see the
    /// callee's stale unqualified signature and never learn it takes e.g. `&Vec<T>` — this
    /// bit both bare-struct params (rare in practice) and bare array/dict/set params (the
    /// common case in a call-heavy file like a hand-written recursive-descent parser).
    /// The decisions pass: runs `infer_qualifiers` on every function and method body of `program` the way
    /// `emit_fn` does just before emitting it (same parameter facts, the signature's forced borrows applied
    /// afterwards) and keeps the result in `decision_table`, so the qualifiers of a body are known before any
    /// of it is emitted. `decided_qual` then reads the table (`type_table.rs`).
    pub(crate) fn decide_program(&mut self, program: &crate::ast::Program) {
        for (self_ty, f) in Self::qualifier_inference_targets(program) {
            if f.is_native { continue; }
            let mut sub = self.make_sub();
            sub.fn_current_params_lent = sub.fn_lent_param_names(f, self_ty.is_some());
            sub.fn_current_params = f.params.iter()
                .filter_map(|p| p.ty.as_ref().map(|ty| (p.name.clone(), ty.clone())))
                .collect();
            sub.fn_current_param_lines = f.params.iter().map(|p| (p.name.clone(), p.line)).collect();
            sub.fn_current_param_cols = f.params.iter().map(|p| (p.name.clone(), p.col)).collect();
            sub.fn_current_params_mut = f.params.iter().filter(|p| p.mutable).map(|p| p.name.clone()).collect();
            sub.fn_current_params_rebind_only = f.params.iter()
                .filter(|p| p.mutable && !p.grants_content_mut())
                .map(|p| p.name.clone())
                .collect();
            let forced_borrows = sub.method_borrow_positions(f, self_ty);
            sub.in_struct_method = self_ty.is_some() && forced_borrows.is_empty();
            sub.fn_return_ty = f.return_ty.clone();
            sub.self_type = self_ty.map(str::to_string);
            sub.infer_qualifiers(&f.body);
            for &i in &forced_borrows {
                sub.inferred_qualifiers.insert(f.params[i].name.clone(), crate::ast::OwnerQual::Borrow);
            }
            let scope = format!("{}::{}", self_ty.unwrap_or(""), f.name);
            // The clone-or-move decision of each by-value read of a local (`last_use.rs`) is a function of the
            // body alone: known before emission. Two bodies of one scope (overloads) are bound to none.
            {
                let f_lu = self.with_inferred_trait_borrows(f, self_ty);
                let f_ref = f_lu.as_ref().unwrap_or(f);
                let sites = crate::transpiler::last_use::last_use_sites(&f_ref.params, &f_ref.body);
                let mut lu = self.last_use_table.borrow_mut();
                match lu.get(&scope) {
                    Some(prev) if prev.as_ref() != Some(&sites) => { lu.insert(scope.clone(), None); }
                    Some(_) => {}
                    None => { lu.insert(scope.clone(), Some(sites)); }
                }
            }
            let mut table = self.decision_table.borrow_mut();
            table.retain(|(s, _), _| *s != scope);
            for (name, q) in &sub.inferred_qualifiers { table.insert((scope.clone(), name.clone()), q.clone()); }
        }
        // The file's own statements are one body, the synthesized `main` (scope `""`, the walk's name for it): the
        // qualifier inference `emit_program_items` runs on them just before emitting them, made here with the
        // others. Top-level `let`s are its locals, as `Stmt::Let`.
        let top_stmts: Vec<crate::ast::Stmt> = program.items.iter().filter_map(|i| match i {
            crate::ast::Item::Let(s) => Some(crate::ast::Stmt::Let(s.clone())),
            crate::ast::Item::Stmt(s) => Some(s.clone()),
            _ => None,
        }).collect();
        {
            let mut table = self.decision_table.borrow_mut();
            table.retain(|(s, _), _| !s.is_empty());
        }
        if !top_stmts.is_empty() {
            let mut sub = self.make_sub();
            sub.fn_current_params.clear();
            sub.fn_current_params_lent.clear();
            sub.fn_current_params_mut.clear();
            sub.fn_current_params_rebind_only.clear();
            sub.in_struct_method = false;
            sub.self_type = None;
            sub.infer_qualifiers(&top_stmts);
            let mut table = self.decision_table.borrow_mut();
            for (name, q) in &sub.inferred_qualifiers { table.insert((String::new(), name.clone()), q.clone()); }
        }
    }

    pub(crate) fn pre_infer_fn_qualifiers(&mut self, program: &crate::ast::Program) {
        // A caller declared before its callee only learns the callee's qualifier from the next
        // round, and a chain of N functions in reverse order needs N rounds: iterate to a fixed
        // point (bounded by the function count). `applied` remembers what this pass wrote into
        // each signature slot, so a later round may refine it but never overrides a qualifier
        // the user wrote.
        let fn_count = Self::qualifier_inference_targets(program).len();
        let mut applied: std::collections::HashMap<(String, usize), crate::ast::OwnerQual> =
            std::collections::HashMap::new();
        for _round in 0..=fn_count {
            if !self.pre_infer_fn_qualifiers_round(program, &mut applied, None) { break; }
        }
    }

    /// Same fixed point as `pre_infer_fn_qualifiers`, restricted to the functions/methods that
    /// could possibly see a different result after `changed` free functions' signatures were
    /// edited out from under them (see `unqualify_host_only_gpu_array_params`'s call site): every
    /// method (its own by-reference decisions are call-site driven, not this pass's main output —
    /// see `pre_infer_fn_qualifiers_round`'s `apply_to`, which only ever writes a method's own
    /// signature for an Actor/Guard result), plus every free function that is one of `changed` or
    /// transitively calls one of them by name (`targets_affected_by`). A free function the walk
    /// cannot reach from `changed` has the exact same body and the exact same callee signatures as
    /// before this edit, so re-running inference on it would reproduce the result already on file
    /// from the whole-program pass that ran earlier in `global_pre_scan` — this only skips
    /// recomputing results that can't have changed, it never widens what counts as "changed".
    pub(crate) fn pre_infer_fn_qualifiers_scoped(
        &mut self,
        program: &crate::ast::Program,
        changed: &std::collections::HashSet<String>,
    ) {
        let included = Self::targets_affected_by(program, changed);
        let scope_size = included.iter().filter(|b| **b).count();
        let mut applied: std::collections::HashMap<(String, usize), crate::ast::OwnerQual> =
            std::collections::HashMap::new();
        for _round in 0..=scope_size {
            if !self.pre_infer_fn_qualifiers_round(program, &mut applied, Some(&included)) { break; }
        }
    }

    /// `included[i]` for `qualifier_inference_targets(program)[i]`: every method (unconditionally
    /// — see `pre_infer_fn_qualifiers_scoped`'s doc), plus every free function in `changed` or
    /// reachable backwards from it through direct, by-name free-function calls (the only call
    /// shape `collect_called_names` records, which is also the only shape this pass's signature
    /// edits can ever flow through: a method is never called by a bare name).
    fn targets_affected_by(program: &crate::ast::Program, changed: &std::collections::HashSet<String>) -> Vec<bool> {
        let targets = Self::qualifier_inference_targets(program);
        let mut included = vec![false; targets.len()];
        // A name may name several overloads: keep every matching index, not just one.
        let mut free_fn_idx: std::collections::HashMap<&str, Vec<usize>> = std::collections::HashMap::new();
        let mut direct_calls: Vec<Vec<String>> = Vec::with_capacity(targets.len());
        for (i, (self_ty, f)) in targets.iter().enumerate() {
            if self_ty.is_some() {
                included[i] = true;
            } else {
                free_fn_idx.entry(f.name.as_str()).or_default().push(i);
            }
            let mut names = Vec::new();
            crate::transpiler::helpers::collect_called_names(&f.body, &mut names);
            direct_calls.push(names);
        }
        // Reverse edges, free-function names only: who calls this name directly.
        let mut callers_of: std::collections::HashMap<&str, Vec<usize>> = std::collections::HashMap::new();
        for (i, names) in direct_calls.iter().enumerate() {
            for n in names { callers_of.entry(n.as_str()).or_default().push(i); }
        }
        let mut worklist: Vec<String> = changed.iter().cloned().collect();
        let mut queued: std::collections::HashSet<String> = worklist.iter().cloned().collect();
        while let Some(name) = worklist.pop() {
            if let Some(idxs) = free_fn_idx.get(name.as_str()) {
                for &idx in idxs { included[idx] = true; }
            }
            if let Some(callers) = callers_of.get(name.as_str()) {
                for &idx in callers {
                    if included[idx] { continue; }
                    included[idx] = true;
                    let (self_ty, f) = &targets[idx];
                    if self_ty.is_none() && queued.insert(f.name.clone()) {
                        worklist.push(f.name.clone());
                    }
                }
            }
        }
        included
    }

    /// Every function body the pre-pass infers: free functions (`None`) and the methods of
    /// structs, enums and `ext` blocks (`Some(type name)`).
    fn qualifier_inference_targets(program: &crate::ast::Program) -> Vec<(Option<&str>, &crate::ast::FnDecl)> {
        use crate::ast::Item;
        let mut out = Vec::new();
        for item in &program.items {
            match item {
                Item::Fn(f) if f.qualifier.is_none() => out.push((None, f)),
                Item::Struct(s) => out.extend(s.methods.iter().map(|m| (Some(s.name.as_str()), m))),
                Item::Enum(e) => out.extend(e.methods.iter().map(|m| (Some(e.name.as_str()), m))),
                Item::Ext(e) => out.extend(e.methods.iter().map(|m| (Some(e.type_name.as_str()), m))),
                _ => {}
            }
        }
        out
    }

    /// One pass of `pre_infer_fn_qualifiers`; `true` when it changed any signature.
    /// `included`, when given, restricts the round to the targets `targets_affected_by` flagged
    /// (by index into `qualifier_inference_targets(program)`, which is deterministic across
    /// rounds since `program` itself is never mutated between them) — see
    /// `pre_infer_fn_qualifiers_scoped`.
    fn pre_infer_fn_qualifiers_round(
        &mut self,
        program: &crate::ast::Program,
        applied: &mut std::collections::HashMap<(String, usize), crate::ast::OwnerQual>,
        included: Option<&[bool]>,
    ) -> bool {
        let mut changed = false;
        for (i, (self_ty, f)) in Self::qualifier_inference_targets(program).into_iter().enumerate() {
            if let Some(incl) = included { if !incl[i] { continue; } }
            if f.is_native { continue; }
            // A method's parameter types live in `struct_method_overload_decls`, not `fn_sigs`.
            // Methods whose borrowed parameters were already resolved by trait-borrow
            // inference keep the signature the call sites were given.
            if self_ty.is_some() && !self.method_borrow_positions(f, self_ty).is_empty() { continue; }
            if self_ty.is_none() && f.attrs.iter().any(|a| a.name == "singleton") { continue; }

            // Run the inference on a throwaway clone (make_sub), never on `self` directly.
            // infer_qualifiers is normally only ever run as part of a function's real emission,
            // where it's the sole thing observing/mutating this per-function scratch state; here
            // we're running it speculatively, once per function, before anything else in the
            // file has been emitted — doing that against `self` risks leaking half-computed
            // state into unrelated emission (a prior attempt at this corrupted enum-variant
            // handling in a completely unrelated file). The clone already carries everything
            // infer_qualifiers reads (fn_sigs, type_sizes, struct_fields, etc.) from pre_scan.
            let mut sub = self.make_sub();
            sub.fn_current_params = f.params.iter()
                .filter_map(|p| p.ty.as_ref().map(|ty| (p.name.clone(), ty.clone())))
                .collect();
            sub.fn_current_param_lines = f.params.iter().map(|p| (p.name.clone(), p.line)).collect();
            sub.fn_current_param_cols = f.params.iter().map(|p| (p.name.clone(), p.col)).collect();
            sub.fn_current_params_mut = f.params.iter()
                .filter(|p| p.mutable)
                .map(|p| p.name.clone())
                .collect();
            sub.fn_current_params_lent = sub.fn_lent_param_names(f, self_ty.is_some());
            // A `mut` struct parameter of a method is lent as `&mut T` unless the body hands it to
            // something that demands a shared lock handle: try it unlent, keep that only when the
            // inference does resolve it to `'actor`/`'guard`.
            let lent_candidates: Vec<String> = if self_ty.is_some() {
                f.params.iter()
                    .filter(|p| sub.fn_current_params_lent.contains(&p.name) && !crate::transpiler::helpers::is_lent_collection_param(p))
                    .map(|p| p.name.clone()).collect()
            } else { vec![] };
            for n in &lent_candidates { sub.fn_current_params_lent.remove(n); }
            sub.unlent_probe = lent_candidates.iter().cloned().collect();
            sub.fn_return_ty = f.return_ty.clone();
            sub.self_type = self_ty.map(str::to_string);
            sub.in_struct_method = self_ty.is_some();

            sub.infer_qualifiers(&f.body);
            sub.scan_atomic_promotions(&f.body);
            let pre_inferred: std::collections::HashMap<String, crate::ast::OwnerQual> = f.params.iter()
                .filter_map(|p| sub.inferred_qualifiers.get(&p.name).map(|q| (p.name.clone(), q.clone())))
                .collect();
            for p in f.params.iter().filter(|p| lent_candidates.contains(&p.name)) {
                if matches!(pre_inferred.get(&p.name), Some(crate::ast::OwnerQual::Actor | crate::ast::OwnerQual::Guard))
                    && self.unlent_method_params.insert((p.name.clone(), p.line, p.col)) { changed = true; }
            }

            // Update both the plain-name entry and the mangled-name entry (pre_register_fn
            // always registers both — see its comment — regardless of whether this name turns
            // out overloaded). Overload dispatch (emit_call) looks calls up by the mangled key,
            // so it must carry the propagated qualifier too. Do NOT gate this on
            // `self.overloaded_fn_names.contains(&f.name)`: that flag is filled in cumulatively
            // as pre_scan walks files one at a time (deep_pre_scan runs pre_scan then this pass
            // per file before moving to the next), so a same-named overload declared in a
            // not-yet-visited file wouldn't be known about yet, and this update would silently
            // skip the mangled entry the real overloaded call site actually looks up.
            let mangled = mangle_overload_name(&f.name, &f.params);
            let mut apply_to = |param_ty: &mut crate::ast::Type, i: usize, key: String, changed: &mut bool| {
                let Some(param) = f.params.get(i) else { return };
                let Some(inferred_qual) = pre_inferred.get(&param.name).cloned() else { return };
                // Do not propagate 'inline: it's the default fallback, not a real signal
                // (see the identical exclusion in emit_fn's post-emit_body propagation).
                if matches!(inferred_qual, crate::ast::OwnerQual::Inline) { return; }
                // A method's by-reference passing (`&T`, `&mut T`, lent `mut` parameters) is
                // decided by its own call-site machinery, which reads the declared parameter
                // type: only a shared-handle demand is a signal callers must learn here.
                if self_ty.is_some()
                    && !matches!(inferred_qual, crate::ast::OwnerQual::Actor | crate::ast::OwnerQual::Guard)
                { return; }
                let already_qualified = matches!(param_ty, crate::ast::Type::Qualified(..))
                    && !matches!(param_ty, crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Owned))
                    && !matches!(param_ty, crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Union(_)));
                // Written by an earlier round of this pass (not by the user): may be refined.
                let ours = match (applied.get(&(key.clone(), i)), &*param_ty) {
                    (Some(prev), crate::ast::Type::Qualified(_, q)) => q == prev,
                    (Some(prev), crate::ast::Type::Optional(inner)) =>
                        matches!(inner.as_ref(), crate::ast::Type::Qualified(_, q) if q == prev),
                    _ => false,
                };
                if !already_qualified || ours {
                    let new_ty = crate::transpiler::infer_qualifiers::apply_inferred_qual(param_ty, inferred_qual.clone());
                    if new_ty != *param_ty { *changed = true; }
                    *param_ty = new_ty;
                    applied.insert((key, i), inferred_qual);
                }
            };
            if let Some(ty_name) = self_ty {
                let method_key = format!("{}::{}", ty_name, f.name);
                let Some(decls) = self.struct_method_overload_decls.get_mut(&method_key) else { continue };
                for decl in decls.iter_mut().filter(|d| mangle_overload_name(&d.name, &d.params) == mangled) {
                    let key = format!("{}#{}", method_key, mangled);
                    for i in 0..decl.params.len() {
                        if let Some(ty) = decl.params[i].ty.as_mut() {
                            apply_to(ty, i, key.clone(), &mut changed);
                        }
                    }
                }
            } else {
                for key in [f.name.clone(), mangled.clone()] {
                    let Some(sig) = self.fn_sigs.get_mut(&key) else { continue };
                    for i in 0..f.params.len() {
                        if let Some(param_ty) = sig.get_mut(i) {
                            apply_to(param_ty, i, key.clone(), &mut changed);
                        }
                    }
                }
            }
        }
        changed
    }

    fn inline_boring_use(&mut self, path: &std::path::Path, use_line: usize, use_col: usize) {
        let canonical = match path.canonicalize() {
            Ok(p) => p,
            Err(e) => {
                self.push_error(use_line, use_col, format!("cannot resolve '{}': {}", path.display(), e));
                return;
            }
        };
        // Circular / duplicate import guard.
        if self.loaded.contains(&canonical) {
            return;
        }
        self.loaded.insert(canonical.clone());

        let source = match std::fs::read_to_string(&canonical) {
            Ok(s) => s,
            Err(e) => {
                self.push_error(use_line, use_col, format!("cannot read '{}': {}", canonical.display(), e));
                return;
            }
        };
        let mut tokens = match crate::lexer::lex(&source) {
            Ok(t) => t,
            Err(e) => {
                self.push_error(use_line, use_col, format!("lex error in '{}': {}", canonical.display(), e));
                return;
            }
        };
        // Keep this file's identity in every line of its items, so an error found while
        // emitting them is reported against this file (see `errors::register_merged_file`).
        crate::errors::shift_token_lines(&mut tokens, crate::errors::register_merged_file(&canonical, None));
        let program = match crate::parser::parse(tokens) {
            Ok(p) => p,
            Err(e) => {
                // The parse error's own (file-tagged) line: reported against the sibling, not the `use`.
                let _ = (use_line, use_col);
                self.push_error(e.line(), e.col(), e.msg());
                return;
            }
        };
        // Array-block sugar in the imported module, resolved against its own imports and `[deps]`.
        let program = match crate::desugar_array_block::desugar_array_block_with_imports(program, canonical.parent(), &self.deps) {
            Ok(p) => p,
            Err(e) => {
                self.push_error(use_line, use_col, format!("in '{}': {}", canonical.display(), e.msg()));
                return;
            }
        };
        let program = match crate::lower_view::lower_module_with_imports(program, canonical.parent(), &self.deps) {
            Ok(p) => p,
            Err(e) => {
                self.push_error(use_line, use_col, format!("in '{}': {}", canonical.display(), e.msg()));
                return;
            }
        };
        // Derive module name from file stem (e.g. "eval.br" → "eval").
        let module_name = canonical.file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "module".to_string());

        // Buffer this file's output separately so it can be written as its own .rs file.
        // Save the current output buffer, emit into a fresh one, then restore.
        let saved_out = std::mem::take(&mut self.out);
        let prev_source_dir = self.source_dir.clone();
        if let Some(dir) = canonical.parent() {
            self.source_dir = dir.to_path_buf();
        }
        self.emit_program(&program);
        self.source_dir = prev_source_dir;
        let module_code = std::mem::take(&mut self.out);
        self.out = saved_out;

        self.imported_programs.push(program.clone());
        self.modules.push((module_name, module_code));
    }

    /// `use boring.<module>` counterpart of `inline_boring_use` — same emission
    /// strategy (own output buffer → `self.modules`), but the source comes from
    /// `stdlib_embed` instead of a file on disk, so there is no path to
    /// canonicalize and `source_dir` is left untouched (stdlib modules don't
    /// `use` project-local files).
    fn inline_boring_stdlib_use(&mut self, module: &str, source: &str, use_line: usize, use_col: usize) {
        let synthetic = crate::stdlib_embed::synthetic_path(module);
        // Circular / duplicate import guard.
        if self.loaded.contains(&synthetic) {
            return;
        }
        self.loaded.insert(synthetic);

        let mut tokens = match crate::lexer::lex(source) {
            Ok(t) => t,
            Err(e) => {
                self.push_error(use_line, use_col, format!("lex error in boring.{module}: {e}"));
                return;
            }
        };
        crate::errors::shift_token_lines(&mut tokens, crate::errors::register_merged_file(std::path::Path::new(&format!("boring.{module}")), Some(source)));
        let program = match crate::parser::parse(tokens) {
            Ok(p) => p,
            Err(e) => {
                self.push_error(use_line, use_col, format!("parse error in boring.{module}: {e}"));
                return;
            }
        };
        let program = match crate::desugar_array_block::desugar_array_block_with_imports(program, None, &self.deps) {
            Ok(p) => p,
            Err(e) => {
                self.push_error(use_line, use_col, format!("in boring.{module}: {}", e.msg()));
                return;
            }
        };
        let program = match crate::lower_view::lower_module_with_imports(program, None, &self.deps) {
            Ok(p) => p,
            Err(e) => {
                self.push_error(use_line, use_col, format!("in boring.{module}: {}", e.msg()));
                return;
            }
        };

        let saved_out = std::mem::take(&mut self.out);
        self.emit_program(&program);
        let module_code = std::mem::take(&mut self.out);
        self.out = saved_out;

        self.imported_programs.push(program.clone());
        self.modules.push((module.to_string(), module_code));
    }

    // ── type aliases ──────────────────────────────────────────────────────────

    pub(crate) fn emit_alias(&mut self, a: &AliasDecl) {
        if a.newtype {
            return self.emit_newtype(a);
        }
        // Only emit type aliases for non-function types.
        // Function type aliases (`use F as int(str) throws`) require a trait object
        // or a concrete type, which is not straightforward in Rust.
        // For simple primitive / named aliases, emit `type Alias = RustType;`.
        match &a.ty {
            Type::Fn(_, _, _, _, _) => {
                // Fn types: stored as fn_type_aliases and expanded inline at usage sites.
                // No code emitted here — the alias is invisible in Rust output.
            }
            _ => {
                // Store non-fn type aliases so call-site argument coercion can resolve them.
                self.non_fn_type_aliases.insert(a.name.clone(), a.ty.clone());
                let rust_ty = self.emit_type(&a.ty);
                self.line(&format!("type {} = {};", a.name, rust_ty));
            }
        }
    }

    pub(crate) fn emit_newtype(&mut self, a: &AliasDecl) {
        let inner_raw = self.emit_type(&a.ty);
        // Newtype structs hold owned values — `&str` and `Arc<str>` both become `String`
        // so there are no lifetime parameters on the struct definition.
        let inner = match inner_raw.as_str() {
            "&str" | "Arc<str>" => "String".to_string(),
            other => other.to_string(),
        };
        // Register before emitting so constructors in the same file resolve correctly.
        self.newtype_types.insert(a.name.clone());
        self.newtype_inner.insert(a.name.clone(), inner.clone());

        // Derive Copy for primitive inner types (stack values, no heap allocation).
        // f64 cannot be Eq/Hash (NaN); String cannot be Copy.
        let derives = match inner.as_str() {
            "half::f16" | "f64" | "f32" => "#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]",
            "u64" | "i64" | "u32" | "i32" | "u8" | "i8" | "u16" | "i16" |
            "u128" | "i128" | "usize" | "isize" | "bool" =>
                "#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]",
            _ => "#[derive(Debug, Clone, PartialEq, Eq, Hash)]",
        };
        self.line(derives);
        self.line(&format!("struct {}({});", a.name, inner));
        self.line("");
        // From<inner> for Name — construction
        self.line(&format!("impl From<{}> for {} {{", inner, a.name));
        self.indent += 1;
        self.line(&format!("fn from(v: {}) -> Self {{ {}(v) }}", inner, a.name));
        self.indent -= 1;
        self.line("}");
        // From<Name> for inner — unwrap
        self.line(&format!("impl From<{}> for {} {{", a.name, inner));
        self.indent += 1;
        self.line(&format!("fn from(v: {}) -> {} {{ v.0 }}", a.name, inner));
        self.indent -= 1;
        self.line("}");
        // Display — delegate to inner
        self.line(&format!("impl std::fmt::Display for {} {{", a.name));
        self.indent += 1;
        self.line("fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {");
        self.indent += 1;
        self.line("write!(f, \"{}\", self.0)");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("");
    }

    // ── mod ───────────────────────────────────────────────────────────────────

    pub(crate) fn emit_mod(&mut self, m: &ModDecl) {
        // In Boring, mod items are accessible from the outer scope (duck-typed namespacing).
        // Emit items directly without a Rust mod block to keep them in scope.
        for item in &m.items {
            self.emit_item(item);
            self.blank();
        }
    }

    // ── Functions ─────────────────────────────────────────────────────────────

    /// A bare (unqualified) return type gets promoted to `Type::Qualified(_, OwnerQual::Owned)`
    /// exactly when strict-mode size-based auto-boxing (`emit_named_type`'s Priority 6)
    /// would render it as `Box<T>` anyway. Without this, that rendering decision lived
    /// *only* inside `emit_type`, a pure string-rendering function with no way to also
    /// tell the body emitter (`self.fn_return_ty`, `emit_constructor`, `emit_return`'s
    /// explicit `return`, tail-expression handling) that the value itself must be
    /// `Box::new(...)`-wrapped — so a function returning an oversized bare struct got a
    /// `Box<T>` signature with an unwrapped `T` body (confirmed via a real `cargo build`:
    /// `error[E0308]: mismatched types`, `expected Box<Big>, found Big`).
    ///
    /// Promoting the *type itself* (once, here) instead of teaching each return/tail-
    /// expression call site a second, ad hoc box-wrap check means every one of those
    /// existing `'owned`/`'new`-aware code paths — already correct for an explicit
    /// `T'owned` annotation — now also fires for this bare, size-triggered case, and
    /// signature/body can no longer disagree by construction.
    ///
    /// No-op for anything but a bare `Type::Named` naming an actual oversized struct/enum
    /// present in `type_sizes`: a trait name is excluded (that return type is `impl Trait`,
    /// a separate mechanism `compute_fn_return_type` below applies before this could ever
    /// matter) and non-strict modes never populate this size-based path at all (managed
    /// mode's own `'owned` → `Arc<Mutex<T>>`/`RefCell<T>` boxing is keyed on an explicit
    /// qualifier, not a bare name — see `docs/transpilation-modes.md` "Size-based
    /// auto-boxing").
    pub(crate) fn promote_bare_return_ty(&self, ty: Option<Type>) -> Option<Type> {
        let ty = match ty {
            Some(Type::Named(n))
                if self.config.mode == crate::transpiler::TranspileMode::Strict
                    && !self.trait_method_names.contains_key(n.as_str())
                    && self.type_sizes.get(n.as_str())
                        .is_some_and(|&size| size > self.config.inline_auto_bytes) =>
            {
                Some(Type::Qualified(Box::new(Type::Named(n)), OwnerQual::Owned))
            }
            other => other,
        };
        // A bare (no explicit base) `'observed` return type needs the same
        // default-to-`'actor'observed` resolution as a bare field/param — see
        // `resolve_bare_observed`'s doc. Composed with the promotion above via a
        // second pass (harmless/no-op for anything the branch above already handled,
        // since that never produces an `Observed`-qualified type).
        ty.map(|t| Self::resolve_bare_observed(&t))
    }

    /// Resolves a *bare* (no explicit base written) `'observed` type —
    /// `Type::Qualified(Type::Named(n), OwnerQual::Observed)`, single-level, exactly
    /// what the parser produces for `FormModel'observed` with nothing before it (see
    /// `OwnerQual::Observed`'s doc in `ast/mod.rs`) — to its fully concrete form,
    /// defaulting the unwritten base qualifier to `'actor'observed`.
    ///
    /// This is a **narrower** rule than a bare `'observed` *local* binding gets: a
    /// local (`FormModel'observed x = ...`) resolves its base through the full
    /// usage-based candidate-elimination/priority-fallback pipeline in
    /// `infer_qualifiers.rs` (multi-owner usage signal → `'actor'observed`, else the
    /// size threshold decides `'inline'observed` vs `'owned'observed` — see
    /// docs/book.md's "Qualifier inference for bare `'observed`"). A struct field,
    /// function/method parameter, or return type has no equally narrow, single-body
    /// usage signal to analyze at its OWN declaration site — a field's real "usage" is
    /// external access from arbitrary call sites across the whole program (the same
    /// reason `infer_struct_field_qualifiers` only infers a qualifier for a
    /// *completely unqualified* field, never fires for one that already carries an
    /// explicit qualifier suffix at all), and a parameter's/return's real "usage" spans
    /// every caller, not just this one function body. Rather than build three new,
    /// unproven cross-body/cross-call-site inference passes for this extension,
    /// defaulting straight to the shared, lockable `'actor'observed` base is the
    /// simpler, safe choice for exactly the positions most likely to cross an
    /// ownership boundary in the first place (a field/param/return is definitionally
    /// how a value moves between two different owners) — a deliberate, documented
    /// scope decision for this extension, not an oversight. See this session's report.
    ///
    /// A no-op for any other type (an explicit-base `'observed` composition, or no
    /// `'observed` at all) — `Type::Mut` is recursed into so `mut FormModel'observed x`
    /// resolves its inner type the same way a bare (unwrapped) one does.
    pub(crate) fn resolve_bare_observed(ty: &Type) -> Type {
        match ty {
            Type::Mut(inner) => Type::Mut(Box::new(Self::resolve_bare_observed(inner))),
            Type::Qualified(inner, OwnerQual::Observed) if matches!(inner.as_ref(), Type::Named(_)) => {
                Type::Qualified(Box::new(Type::Qualified(inner.clone(), OwnerQual::Actor)), OwnerQual::Observed)
            }
            other => other.clone(),
        }
    }

    /// `@singleton` (docs/book.md §33) — memoizes a function's
    /// result behind a compiler-synthesized `LazyLock`, first-call-wins from anywhere
    /// (an `@inject` site once that exists, or an ordinary direct call, identically).
    ///
    /// Implementation shape, deliberately the least invasive one available: emit the
    /// *original* function body completely unchanged, under a mangled, private name
    /// (reusing 100% of `emit_fn`'s existing machinery — async detection, overloads,
    /// GPU residency, etc. — none of which needs to know `@singleton` exists at all),
    /// then add two small new lines: a module-level `LazyLock` static that calls the
    /// renamed function exactly once, and a public wrapper under the function's real
    /// name that just clones out of it. This is the exact "Illustrative Rust
    /// equivalent" the design doc itself shows for `@provide`+`@singleton`, generalized
    /// to any function. `check_di_provider_attrs` (checker/mod.rs) is what guarantees,
    /// before this ever runs, that `f` is a zero-parameter, non-generic, non-throwing,
    /// non-task/stream free function whose return type isn't `'owned` — every one of
    /// those is required for `.clone()` on a `LazyLock<RetTy>` to even compile.
    fn emit_singleton_fn(&mut self, f: &FnDecl) {
        let ret_ty = self.compute_fn_return_type(f);
        // A `static`/`LazyLock<T>` requires `T: Sync` regardless of `--threading` —
        // exactly the same constraint `'static` already enforces (`static_sync_violation`,
        // just below), reused verbatim rather than duplicated: under `--threading single`,
        // `'actor`/`'guard`/`'shared` collapse to `Rc`/`RefCell`-based forms, none of them
        // `Sync`, so a `@singleton` return type built on any of them can't back a
        // `LazyLock` in this mode. Caught here, at the one place that actually emits the
        // `LazyLock`, rather than earlier in the checker (which has no `--threading`
        // config to consult at all).
        if let Some(reason) = self.static_sync_violation(
            f.return_ty.as_ref().unwrap_or(&Type::Void),
            &mut std::collections::HashSet::new(),
        ) {
            self.push_error(f.line, f.col, format!(
                "'{}' cannot be `@singleton` under --threading single -- {} is not thread-safe \
                 (Rc/RefCell) in this mode; build with --threading multi instead",
                f.name, reason
            ));
        }
        let internal_name = format!("__boring_singleton_impl_{}", f.name);
        let static_name = format!("__BORING_SINGLETON_{}", f.name.to_uppercase());
        let internal_f = FnDecl {
            name: internal_name.clone(),
            is_pub: false,
            attrs: Vec::new(),
            ..f.clone()
        };
        self.emit_fn(&internal_f, None);
        self.blank();
        self.line(&format!(
            "static {}: std::sync::LazyLock<{}> = std::sync::LazyLock::new(|| {}());",
            static_name, ret_ty, internal_name
        ));
        let vis = if f.is_pub { "pub " } else { "" };
        self.line(&format!(
            "{}fn {}() -> {} {{ {}.clone() }}",
            vis, f.name, ret_ty, static_name
        ));
        self.blank();
    }

    /// Computes a function's Rust return-type string: GPU-resident substitution
    /// (`BoringKernelArg<T>`, including the resident-tuple-slot variant), `impl Trait`
    /// for a return type that names a known trait, `throws` → `Result<T, Box<dyn Error>>`,
    /// and bare `Result` return-type inference (`Ok`/`Err` return-statement scan).
    fn compute_fn_return_type(&self, f: &FnDecl) -> String {
        let promoted_return_ty = self.promote_bare_return_ty(f.return_ty.clone());
        let base_ret = promoted_return_ty.as_ref()
            .map(|t| {
                // Interprocedural GPU residency (docs/scoped-access-blocks.md): an
                // explicit `'kernel'unified`/`'kernel'global` return type means this
                // function's tail expression (a bare `k.field` read — see
                // `emit_kernel::try_emit_gpu_resident_return`, invoked from
                // `emit_stmt.rs`'s tail-expression handling) returns
                // `BoringKernelArg::Resident(...)` instead of a materialized `Vec<T>`.
                if t.gpu_resident_qual().is_some() {
                    let unqualified = match t {
                        Type::Qualified(inner, _) => inner.as_ref(),
                        other => other,
                    };
                    let inner_ty = super::emit_kernel::array_inner_type(unqualified);
                    let host_ty = super::emit_kernel::kernel_host_element_type(&inner_ty);
                    return format!("BoringKernelArg<{}>", host_ty);
                }
                // Tuple analogue of the above: `([float]'kernel'unified, [float], [float])`
                // (`mha_step_gpu`-style) -- substitute `BoringKernelArg<T>` at whichever
                // positions `fn_returns_resident_tuple` flagged resident, leaving the
                // rest as their ordinary Rust type.
                if let Type::Tuple(elems) = t {
                    if let Some(flags) = self.fn_returns_resident_tuple.get(&f.name) {
                        let parts: Vec<String> = elems.iter().enumerate().map(|(i, elem_ty)| {
                            if flags.get(i).copied().unwrap_or(false) {
                                let unqualified = match elem_ty {
                                    Type::Qualified(inner, _) => inner.as_ref(),
                                    other => other,
                                };
                                let inner_ty = super::emit_kernel::array_inner_type(unqualified);
                                let host_ty = super::emit_kernel::kernel_host_element_type(&inner_ty);
                                format!("BoringKernelArg<{}>", host_ty)
                            } else {
                                self.emit_type(elem_ty)
                            }
                        }).collect();
                        return format!("({})", parts.join(", "));
                    }
                }
                // A bare trait name as a return type means dynamic dispatch, `Box<dyn Trait>`
                // (docs/book.md "Traits as types"); static dispatch is the `<Trait>` shorthand.
                if let Type::Named(n) = t {
                    if self.trait_method_names.contains_key(n.as_str()) {
                        return format!("Box<dyn {}>", normalize_type_name(n, self.use_rc_str()));
                    }
                }
                self.emit_type(t)
            })
            .unwrap_or_else(|| "()".to_string());
        // Helper: check if declared return type is the bare `Result` name → infer generics.
        let declared_result = matches!(&f.return_ty, Some(Type::Named(n)) if n == "Result");
        if f.throws {
            // Always use Box<dyn std::error::Error + Send + Sync> to stay consistent with trait signatures
            // (emit_fn_sig always uses Box<dyn Error> for trait method declarations).
            // This ensures trait + impl return types always match.
            format!("Result<{}, Box<dyn std::error::Error + Send + Sync>>", base_ret)
        } else if declared_result {
            // Infer Result<T, E> from Ok/Err return statements.
            // Build a param-type map for variable type lookup inside Ok/Err arguments.
            // Note: boring uses lowercase type aliases (`int`, `uint`, etc.) which the
            // parser stores as `Type::Named("int")`, not as the primitive `Type::Int`.
            let param_tys: std::collections::HashMap<String, String> = f.params.iter()
                .filter_map(|p| {
                    let ty_s = match p.ty.as_ref()? {
                        Type::Int   => Some("isize".to_string()),
                        Type::Uint  => Some("usize".to_string()),
                        Type::Uint8 => Some("u8".to_string()),
                        Type::Int8   => Some("i8".to_string()),
                        Type::Int16  => Some("i16".to_string()),
                        Type::Int32  => Some("i32".to_string()),
                        Type::Int64  => Some("i64".to_string()),
                        Type::Int128 => Some("i128".to_string()),
                        Type::Uint16 => Some("u16".to_string()),
                        Type::Uint32 => Some("u32".to_string()),
                        Type::Uint64 => Some("u64".to_string()),
                        Type::Uint128 => Some("u128".to_string()),
                        Type::Float16 => Some("half::f16".to_string()),
                        Type::Float32 => Some("f32".to_string()),
                        Type::Float64 => Some("f64".to_string()),
                        Type::Bool  => Some("bool".to_string()),
                        Type::Str   => Some(if self.use_rc_str() { "Rc<str>" } else { "Arc<str>" }.to_string()),
                        Type::Named(n) => match n.as_str() {
                            "int" | "isize" => Some("isize".to_string()),
                            "uint" | "usize" => Some("usize".to_string()),
                            "uint8" | "u8" => Some("u8".to_string()),
                            "int8" | "i8" => Some("i8".to_string()),
                            "int16" | "i16" => Some("i16".to_string()),
                            "int32" | "i32" => Some("i32".to_string()),
                            "int64" | "i64" => Some("i64".to_string()),
                            "int128" | "i128" => Some("i128".to_string()),
                            "uint16" | "u16" => Some("u16".to_string()),
                            "uint32" | "u32" => Some("u32".to_string()),
                            "uint64" | "u64" => Some("u64".to_string()),
                            "uint128" | "u128" => Some("u128".to_string()),
                            // Pre-existing bug fixed alongside float32/float64: "f32" used to
                            // return "f64" here regardless (docs/float-width-types.md).
                            "float16" | "f16" => Some("half::f16".to_string()),
                            "float32" | "f32" => Some("f32".to_string()),
                            "float" | "float64" | "f64" => Some("f64".to_string()),
                            "bool"   => Some("bool".to_string()),
                            "string" | "str" => Some(if self.use_rc_str() { "Rc<str>" } else { "Arc<str>" }.to_string()),
                            _ => None,
                        },
                        _ => None,
                    }?;
                    Some((p.name.clone(), ty_s))
                })
                .collect();
            let (ok_ty, err_ty) = body_returns_result(&f.body, &param_tys);
            let t = ok_ty.as_deref().unwrap_or("()");
            let e = err_ty.as_deref().unwrap_or("()");
            format!("Result<{}, {}>", t, e)
        } else {
            base_ret
        }
    }

    /// Computes a function/method's full Rust parameter list: `BoringKernelArg<T>` typing
    /// for interprocedural-GPU-residency params, the `&self`/`&mut self` receiver for
    /// struct methods (with the arc-qualified-type validation for external `task fn`
    /// declarations), and the implicit `__task_cancel` parameter for cancellable
    /// top-level task fns.
    fn compute_fn_all_params(&self, f: &FnDecl, self_ty: Option<&str>, is_cancellable: bool) -> String {
        // Interprocedural GPU residency (docs/scoped-access-blocks.md): a parameter
        // `Checker::scan_fn_gpu_arg_params`/its transpiler-side mirror found used
        // *exclusively* as a kernel-constructor argument gets typed `BoringKernelArg<T>`
        // instead of a plain host array, so a caller can pass an already-resident
        // value straight through (`emit_expr::emit_call`) with no upload. Free
        // functions only — `fn_gpu_arg_params` is keyed by plain fn name and only
        // ever populated for top-level `Item::Fn` (see `pre_scan`).
        let gpu_arg_param_flags: Option<Vec<bool>> = if self_ty.is_none() {
            self.fn_gpu_arg_params.get(&f.name).cloned()
        } else {
            None
        };
        let is_bevy_system = self_ty.is_none() && self.is_bevy_system_fn(f);
        let params_s: Vec<String> = f.params.iter().enumerate().map(|(i, p)| {
            let is_gpu_arg_param = gpu_arg_param_flags.as_ref()
                .map(|flags| flags.get(i).copied().unwrap_or(false))
                .unwrap_or(false);
            if is_gpu_arg_param {
                // The param's own declared type is usually a plain, unqualified array
                // (`[float] x`) — the exclusive-ctor-arg scan doesn't require an
                // explicit `'kernel'unified`/`'kernel'global` annotation — but strip one off
                // if present, same as the return-type case below.
                let unqualified = p.ty.as_ref().map(|ty| match ty.without_mut() {
                    Type::Qualified(inner, _) => inner.without_mut().clone(),
                    other => other.clone(),
                });
                let inner_ty = unqualified.as_ref()
                    .map(super::emit_kernel::array_inner_type)
                    .unwrap_or(Type::Float64);
                let host_ty = super::emit_kernel::kernel_host_element_type(&inner_ty);
                let borrowed = self_ty.is_none()
                    && self.fn_gpu_borrow_params.get(&f.name).and_then(|fl| fl.get(i)).copied().unwrap_or(false);
                format!("{}: {}BoringKernelArg<{}>", p.name, if borrowed { "&" } else { "" }, host_ty)
            } else if is_bevy_system {
                self.emit_bevy_system_param(p)
            } else {
                self.emit_param(p, self_ty.is_some())
            }
        }).collect();
        match self_ty {
            Some(_) => {
                // For struct methods, use &mut self (def) or &self (req/task).
                // External `task fn` declarations (`task T.method()`, `f.qualifier = Some(_)`)
                // are called via Arc<Self> — either directly (`'shared`, "Task methods — self
                // must be T'shared") or through `task w.method()` spawn — which provides &Self
                // only (no DerefMut), so those always take &self even when mutating.
                // Inline struct methods (`task void method():` etc. declared in the struct
                // body, `f.qualifier = None`) are NOT required to go through Arc<Self> — they
                // may be called as a plain `w.method().await` on an ordinary `mut`/`var mut`
                // binding, same as any other async method — so a mutating one gets &mut self
                // like `def` does. The T'actor Arc<Mutex<T>> wrapping is handled at call sites
                // via .lock().await regardless of the self-reference chosen here.
                // Exception: inside a trait impl block, mutating task methods must match the
                // trait signature (which uses &mut self), since calls go through .lock().await.
                // Enum methods: by default enums have no mutable fields, so always use
                // &self even for `def` (mutating) methods — otherwise the method can't be
                // called on non-mut vars (docs/book.md's "Enum methods — req and def").
                // Exception: an enum with at least one variant field declared `mut Type`
                // (docs/book.md) behaves like a struct for `def` — it needs
                // real `&mut self` to reach into that field mutably through `match self:
                // ...`; match ergonomics then binds the matched field as `&mut T`
                // automatically, no extra codegen needed. Checked per enum TYPE, not per
                // method body — a `def` method that happens not to touch the mut field
                // still gets `&mut self` if its enum has one anywhere (conservative but
                // simple; callers needing only `req`-style access should use `req`).
                let is_enum_self = self_ty.map(|t| {
                    let is_enum = self.enum_variant_fields.keys().any(|k| k.starts_with(&format!("{}::", t)));
                    is_enum && !self.enum_has_mut_field(t)
                }).unwrap_or(false);
                // Validate: an external `task fn` declaration (`def T.method()` outside the
                // struct body) relies on the receiver being accessed through `Arc<Self>`.
                // That is guaranteed only when `T` is arc-qualified (`'task`, `'actor`, or
                // `'guard`) somewhere in the program. Inline struct methods (declared inside
                // the struct body, `f.qualifier = None`) are exempt — they may be async for
                // other reasons (calling task fns) without requiring Arc semantics.
                if f.task && f.qualifier.is_some() && !self.inside_trait_impl && !is_enum_self {
                    let sname = self_ty.unwrap_or("");
                    if !sname.is_empty() && !self.arc_qualified_types.contains(sname) {
                        self.push_error(f.line, f.col, format!(
                            "`task fn` method '{}::{}' requires '{}' to be used with a \
                             'task, 'actor, or 'guard qualifier at least once in the program \
                             (no arc-qualified binding found)",
                            sname, f.name, sname
                        ));
                    }
                }
                let self_s = if f.mutating && !is_enum_self
                    && (!f.task || f.qualifier.is_none() || self.inside_trait_impl)
                {
                    "&mut self"
                } else {
                    "&self"
                };
                if params_s.is_empty() {
                    self_s.to_string()
                } else {
                    format!("{}, {}", self_s, params_s.join(", "))
                }
            }
            None => {
                let mut all = Vec::new();
                // For cancellable task fns, prepend the implicit cancel token parameter.
                if is_cancellable {
                    all.push("__task_cancel: tokio_util::sync::CancellationToken".to_string());
                }
                all.extend(params_s);
                if self.fns_needing_ecs_context.contains(&f.name) {
                    all.push("ecs: &mut EcsContext".to_string());
                }
                all.join(", ")
            }
        }
    }

    /// Computes a function's `<...>` generic-parameter clause: implicit lifetimes
    /// collected from the (already concrete-type-filtered) param/return types, merged
    /// with explicit type params (each bounded `Clone`, plus `std::any::Any` when used
    /// in a generic struct-pattern match, plus any `where`-clause trait bounds), and an
    /// extra `__BoringFut__: Future<Output=...>` bound when a param is a `task` closure.
    fn compute_fn_type_params_str(&self, f: &FnDecl, has_task_fn_param: bool) -> String {
        // Collect lifetimes used implicitly in the signature (params + return type).
        // These are emitted as bare `'a` params without any explicit <'a> declaration in Boring.
        let mut implicit_lifetimes: Vec<String> = Vec::new();
        for p in &f.params {
            if let Some(ty) = &p.ty { collect_lifetimes(ty, &mut implicit_lifetimes); }
        }
        if let Some(ret) = &f.return_ty { collect_lifetimes(ret, &mut implicit_lifetimes); }

        let all_type_params: Vec<String> = {
            let mut merged = implicit_lifetimes.iter()
                .map(|lt| format!("'{}", lt))
                .filter(|lt| !f.type_params.contains(lt))
                .collect::<Vec<_>>();
            merged.extend(f.type_params.iter().cloned());
            // Filter out type params already declared at the impl<...> level
            // (set by emit_ext for generic impl blocks). Re-declaring them on the
            // method would cause "type parameter shadows outer type parameter" errors.
            merged.retain(|p| !self.impl_type_params.contains(p));
            merged
        };
        // Determine the return type of the task fn param (for the Future bound).
        let task_fn_output_ty: Option<String> = if has_task_fn_param {
            f.params.iter().find_map(|p| {
                let ty = p.ty.as_ref();
                let resolved = ty.and_then(|t| if let Type::Named(n) = t {
                    self.fn_type_aliases.get(n.as_str())
                } else { None }).or(ty);
                if let Some(Type::Fn(ret, _, throws, true, _)) = resolved {
                    let base = ret.as_ref().map(|r| self.emit_type(r)).unwrap_or("()".to_string());
                    let r = if *throws {
                        format!("Result<{}, Box<dyn std::error::Error + Send + Sync>>", base)
                    } else { base };
                    Some(r)
                } else { None }
            })
        } else { None };
        // Determine which type params are used in struct-pattern matches (need Any bound).
        // Identify which type params are used in generic-struct pattern matches.
        // A match `match s: MCircle(_): ...` where `s: S` (type param) needs Any bound.
        // Build: (1) map from param variable name → type-param name (e.g. "s" → "S"),
        //        (2) set of variable names typed with a type param,
        //        (3) which of those type params appear in struct match arms.
        let struct_match_type_params: std::collections::HashSet<String> = {
            let struct_names: std::collections::HashSet<String> =
                self.struct_fields.keys().cloned().collect();
            let type_param_set: std::collections::HashSet<&str> =
                f.type_params.iter().map(|s| s.as_str()).collect();
            // Collect variable names (params) whose type is a function type parameter.
            // Param types can be either Type::Named("S") or Type::TypeParam("S").
            let mut tp_var_names: std::collections::HashSet<String> = std::collections::HashSet::new();
            for param in &f.params {
                if let Some(ty) = &param.ty {
                    let ty_name = match ty {
                        Type::Named(n) => Some(n.as_str()),
                        Type::TypeParam(n) => Some(n.as_str()),
                        _ => None,
                    };
                    if let Some(tn) = ty_name {
                        if type_param_set.contains(tn) {
                            tp_var_names.insert(param.name.clone());
                        }
                    }
                }
            }
            // Also include type param names themselves (in case the var name == type param name).
            for p in &f.type_params { tp_var_names.insert(p.clone()); }

            if tp_var_names.is_empty() || !stmts_have_struct_match(&f.body, &tp_var_names, &struct_names) {
                std::collections::HashSet::new()
            } else {
                // Return the set of type param names that correspond to matched variables.
                // We check each type param: is there a var with that type that participates?
                f.type_params.iter()
                    .filter(|p| {
                        // Find vars typed as this param and check if those vars are used in struct matches.
                        let this_tp_vars: std::collections::HashSet<String> = f.params.iter()
                            .filter(|param| matches!(&param.ty, Some(Type::Named(tn)) if tn == *p)
                                || matches!(&param.ty, Some(Type::TypeParam(tn)) if tn == *p))
                            .map(|param| param.name.clone())
                            .collect();
                        // Also include if var name == type param name.
                        let mut check_vars = this_tp_vars;
                        check_vars.insert((**p).clone());
                        stmts_have_struct_match(&f.body, &check_vars, &struct_names)
                    })
                    .cloned()
                    .collect()
            }
        };

        if all_type_params.is_empty() && task_fn_output_ty.is_none() {
            String::new()
        } else {
            let mut bounded: Vec<String> = all_type_params.iter()
                .map(|p| {
                    // Lifetime parameters: emit bare `'a`, no bounds.
                    if p.starts_with('\'') { return p.clone(); }
                    // Const generic parameters: emit `const N: usize`, no Clone bound.
                    if p.starts_with('$') { return emit_generic_param(p); }
                    // Collect extra trait bounds from the where clause.
                    let extra: Vec<String> = f.where_clause.iter()
                        .filter(|(tp, _)| tp == p)
                        .map(|(_, trait_name)| map_trait_bound(trait_name))
                        .collect();
                    // Type params used in generic struct-pattern matches need Any bound.
                    let needs_any = struct_match_type_params.contains(p.as_str());
                    let base = if needs_any { "Clone + std::any::Any" } else { "Clone" };
                    if extra.is_empty() {
                        format!("{}: {}", p, base)
                    } else {
                        format!("{}: {} + {}", p, base, extra.join(" + "))
                    }
                })
                .collect();
            // Add a generic type parameter for the Future returned by task fn params.
            if let Some(output_ty) = task_fn_output_ty {
                bounded.push(format!("__BoringFut__: std::future::Future<Output={}>", output_ty));
            }
            format!("<{}>", bounded.join(", "))
        }
    }

    /// Pre-seeds `known_local_vars`, `var_types`, `string_vars`, `dict_vars`,
    /// mutex/rwlock/managed/arc tracking, and `var_struct_types` from a parameter list —
    /// shared by `emit_fn` (regular functions and instance methods) and
    /// `emit_type_method` (type-level `type def`/`type req`/`type set` methods, which
    /// have no `self` receiver but otherwise need the same per-param local-variable
    /// bookkeeping so their bodies emit correctly — e.g. `.length` on a `string`
    /// param, or a struct-typed param's field/method access). Extracted verbatim from
    /// `emit_fn`'s param loop; only ever reads `p.name`/`p.ty`/`p.mutable`, nothing
    /// `FnDecl`-specific, so it applies equally to both callers.
    pub(crate) fn seed_param_locals(&mut self, params: &[Param]) {
        for p in params {
            self.known_local_vars.insert(p.name.clone());
            if let Some(ty) = &p.ty {
                self.var_types.insert(p.name.clone(), ty.clone());
                // Track dict-typed (`{K=V}`) params so `.get()`/`.insert()` subscript
                // dispatch and dict method-name mapping (`.contains` → `.contains_key`,
                // etc.) work for parameters, not just `let`/`var` locals (which
                // `emit_let.rs` already tracks in `dict_vars`) — without this, a
                // dict-typed parameter fell through to the Vec-shaped `as usize`
                // indexing path and produced invalid Rust. `.without_mut()` strips
                // the `Type::Mut(..)` wrapper a `mut {K=V}` param carries.
                if matches!(ty.without_mut(), Type::Dict(..)) {
                    self.dict_vars.insert(p.name.clone());
                }
                // Same for set-typed (`{T}`) params: `set_vars` drives `.add` -> `.insert`,
                // `.remove(v)` -> `.remove(&v)` and the other set-method dispatch, which is
                // otherwise only populated for `let`/`var` locals (`emit_let.rs`).
                if matches!(ty.without_mut(), Type::Set(_)) {
                    self.set_vars.insert(p.name.clone());
                }
                // Track string params for string concatenation detection.
                if Self::is_string_type(ty) {
                    self.string_vars.insert(p.name.clone());
                }
                // A bare (unqualified) param whose 'actor'/'actor'task/'guard'/'guard'task
                // qualifier comes from inference rather than an explicit source-level
                // annotation must still populate the mutex/rwlock/arc tracking sets below —
                // otherwise the signature (emit_param, which already applies
                // `inferred_qualifiers`) says `Arc<Mutex<T>>` but the body never routes
                // through `.lock()`/`.lock().await`/`.read()`/`.write()`, producing invalid
                // Rust (`no method named `foo` found for reference &Arc<Mutex<T>>`).
                // Mirrors emit_param's `effective_ty`/`apply_inferred_qual` logic exactly —
                // same `needs_inference` gate, same fallback to the declared type when no
                // inference result exists for this param name.
                let inferred_ty;
                let needs_inference = !matches!(ty, Type::Qualified(..))
                    || matches!(ty, Type::Qualified(_, OwnerQual::Owned))
                    || matches!(ty, Type::Qualified(_, OwnerQual::Union(_)))
                    || matches!(ty, Type::Optional(inner)
                        if matches!(inner.as_ref(), Type::Named(_)
                            | Type::Qualified(_, OwnerQual::Owned)
                            | Type::Qualified(_, OwnerQual::Union(_))));
                let effective_ty = if needs_inference {
                    if let Some(qual) = self.decided_qual(&p.name).as_ref() {
                        inferred_ty = crate::transpiler::infer_qualifiers::apply_inferred_qual(ty, qual.clone());
                        &inferred_ty
                    } else {
                        ty
                    }
                } else {
                    ty
                };
                // T'actor / T'actor'task params → mutex tracking.
                if Self::is_mutex_binding(p.mutable, effective_ty) {
                    if Self::is_mutex_task_binding(p.mutable, effective_ty) {
                        self.var_mutex_task_types.insert(p.name.clone());
                    } else {
                        self.var_mutex_types.insert(p.name.clone());
                    }
                    self.arc_vars.insert(p.name.clone());
                    if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                        self.rc_vars.insert(p.name.clone());
                    }
                }
                // T'guard / T'guard'task params → rwlock tracking.
                if Self::is_rwlock_binding(p.mutable, effective_ty) {
                    if Self::is_rwlock_task_binding(p.mutable, effective_ty) {
                        self.var_rwlock_task_types.insert(p.name.clone());
                    } else {
                        self.var_rwlock_types.insert(p.name.clone());
                    }
                    self.arc_vars.insert(p.name.clone());
                }
                // Arc/Rc-qualified and string params must be cloned before capture in `async move {}` blocks.
                if Self::is_arc_qualified(effective_ty) || Self::is_rc_qualified(effective_ty) || Self::is_string_type(ty) {
                    self.arc_vars.insert(p.name.clone());
                    // In single-thread mode, T'shared → Rc<T>; mark for Rc::clone.
                    if Self::is_rc_qualified(effective_ty) && matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                        self.rc_vars.insert(p.name.clone());
                    }
                    // Params are now by-value (owned clone), so single deref (*var) suffices for match.
                }
                if matches!(ty, Type::Optional(_)) {
                    self.optional_vars.insert(p.name.clone());
                }
                // Managed mode T' params (OwnerQual::Owned over user type) → managed tracking.
                // Also resolve non-function type aliases (e.g. `use Pt as LPoint'` → LPoint').
                let resolved_ty_for_managed = if let Type::Named(n) = ty {
                    self.non_fn_type_aliases.get(n.as_str()).unwrap_or(ty)
                } else { ty };
                if crate::transpiler::Transpiler::is_managed_user_owned(
                    &self.config, &self.user_types, &self.unit_enums, resolved_ty_for_managed)
                {
                    match self.config.threading {
                        crate::transpiler::ThreadingMode::Multi => {
                            self.managed_mutex_vars.insert(p.name.clone());
                            self.arc_vars.insert(p.name.clone());
                        }
                        crate::transpiler::ThreadingMode::Single => {
                            self.managed_refcell_vars.insert(p.name.clone());
                        }
                    }
                }
                // Unqualified params whose type is a known actor-source type are inferred as 'actor.
                // Register them in var_mutex_types so field access and method calls emit .lock().
                if let Type::Named(n) = ty {
                    if self.actor_source_types.contains(n.as_str()) {
                        self.var_mutex_types.insert(p.name.clone());
                        self.arc_vars.insert(p.name.clone());
                    }
                }
                // Task fn params: calling them produces a Future → needs .await.
                // Throws fn params: calling them returns Result → needs `?` in throws context.
                {
                    let resolved = if let Type::Named(n) = ty {
                        self.fn_type_aliases.get(n.as_str()).unwrap_or(ty)
                    } else { ty };
                    if matches!(resolved, Type::Fn(_, _, _, true, _)) {
                        self.task_vars.insert(p.name.clone());
                    }
                    // Track non-task fn params that throw: `int f() throws` → Result-returning closure
                    if matches!(resolved, Type::Fn(_, _, true, false, _)) {
                        self.throws_fn_params.insert(p.name.clone());
                    }
                }
                // Plain Named struct/enum params → var_struct_types (direct field/method
                // dispatch — `is_known_user_type` covers both, see its doc comment).
                // Smart-pointer-qualified types (T'auto, T'weak, etc.) are excluded here;
                // they have their own dispatch path.
                // A lent struct parameter (`T&`, written or desugared from a read-only bare one)
                // is a reference to a known struct too: direct field/method dispatch applies.
                if let crate::ast::Type::Qualified(inner, OwnerQual::Borrow) = ty {
                    if let crate::ast::Type::Named(tname) = inner.as_ref() {
                        if self.is_known_user_type(tname.as_str()) {
                            self.var_struct_types.insert(p.name.clone(), tname.clone());
                        }
                    }
                }
                if let crate::ast::Type::Named(tname) = ty {
                    if self.is_known_user_type(tname.as_str()) {
                        self.var_struct_types.insert(p.name.clone(), tname.clone());
                    }
                    // Newtype params: `fn f(UserId id)` → track so `id as uint` → `id.0`.
                    if self.newtype_types.contains(tname.as_str()) {
                        self.var_newtype_type.insert(p.name.clone(), tname.clone());
                    }
                }
            }
        }
    }

    pub(crate) fn emit_fn(&mut self, f: &FnDecl, self_ty: Option<&str>) {
        let is_ecs = match self_ty {
            Some(st) => self.is_ecs_component_method(st, f),
            None => self.is_ecs_fn(f),
        };
        if is_ecs {
            self.emit_ecs_fn(f, self_ty);
            return;
        }
        let previous_scope = std::mem::replace(&mut self.type_scope, format!("{}::{}", self_ty.unwrap_or(""), f.name));
        let previous_pos = self.cur_pos.replace((0, 0));
        self.emit_fn_scoped(f, self_ty);
        self.cur_pos.set(previous_pos);
        self.type_scope = previous_scope;
    }

    fn emit_fn_scoped(&mut self, f: &FnDecl, self_ty: Option<&str>) {
        // A `pub` function with an untyped parameter used by a method call has no generic Rust
        // form: its callers carry a typed copy (`specialize_untyped.rs`).
        if crate::specialize_untyped::is_specialise_only(f) { return; }
        // Bare-trait params inferred borrowed (`infer_trait_borrow.rs`) are emitted exactly as
        // if the author had written `Trait& p`.
        if let Some(patched) = self.with_inferred_trait_borrows(f, self_ty) {
            return self.emit_fn(&patched, self_ty);
        }
        // Register param types for ALL top-level functions — including native stdlib ones
        // (wait, timeout, …) — so that DotIdent type hints can be resolved at call sites:
        //   wait(.fromSecs(1))  →  wait(Duration::from_secs(1))
        // Use `entry().or_insert` so user-defined overloads win over native declarations.
        if self_ty.is_none() {
            let param_types: Vec<Type> = f.params.iter()
                .filter_map(sig_param_type)
                .collect();
            self.fn_sigs.entry(f.name.clone()).or_insert(param_types);
            let rebindable_flags: Vec<bool> = f.params.iter().map(|p| p.rebindable).collect();
            self.fn_rebindable.entry(f.name.clone()).or_insert(rebindable_flags);
            let mutable_flags: Vec<bool> = f.params.iter().map(|p| p.mutable).collect();
            self.fn_mutable.entry(f.name.clone()).or_insert(mutable_flags);
            let param_names: Vec<String> = f.params.iter()
                .map(|p| p.name.clone())
                .collect();
            self.fn_param_names.entry(f.name.clone()).or_insert(param_names);
        }

        if f.is_native {
            // Native task functions (wait, timeout, …) must still be in task_fns so that
            // body_calls_task_fn() detects them and auto-promotes callers to async.
            if f.task && self_ty.is_none() {
                self.task_fns.insert(f.name.clone());
            }
            return;
        }
        if self.is_gpu_target
            && self_ty.is_none()
            && f.name != "main"
            && (self.gpu_device_only_fns.contains(&f.name)
                || crate::interpreter::eval_gpu::stmts_use_gpu_device_builtins(&f.body))
        {
            return;
        }

        // Attributes → #[...]. `singleton`/`provide`/`inject` (docs/book.md §33) carry
        // compiler-synthesized meaning, not pass-through Rust attribute syntax —
        // `singleton` is handled entirely by `emit_singleton_fn` (which renames the
        // function before delegating to `emit_fn`, so this loop never even sees it under
        // its original name in practice); `provide` never needs any Rust-side marker at
        // all; `inject` is fully resolved and desugared away by `desugar_inject.rs`
        // before the transpiler ever runs (see `emit_struct.rs`'s own note on this).
        for attr in &f.attrs {
            // `api` is a Boring-side contract marker (checker/api.rs), not Rust attribute syntax.
            if matches!(attr.name.to_ascii_lowercase().as_str(), "singleton" | "provide" | "inject" | "api" | "schedule" | "startup" | "update" | "fixedupdate" | "fixed_update" | "after" | "before" | "chain" | "observer" | "observe") { continue; }
            let args_s = if attr.args.is_empty() {
                String::new()
            } else {
                format!("({})", attr.args.join(", "))
            };
            self.line(&format!("#[{}{}]", attr.name, args_s));
        }
        // Managed mode: add #[track_caller] so panic messages report the call site rather
        // than the panic site inside the function body.
        if self.config.mode == crate::transpiler::TranspileMode::Managed
            && !f.is_native
            && !(f.name == "main" && self_ty.is_none())
        {
            self.line("#[track_caller]");
        }
        // Auto-detect: a function that declares T'actor locals or consumes stream functions
        // will generate .await calls and therefore implicitly needs to be async.
        // Also implicit async when a param is a `task` closure (fn type with task=true).
        let has_task_fn_param = fn_has_task_closure_param(f, &self.fn_type_aliases);
        let implicit_async = !f.task && self_ty.is_none()
            && (body_has_stream_for(&f.body, &self.stream_fns, &self.stream_async_method_names)
                || body_has_channel_or_task(&f.body)
                || has_task_fn_param
                // Also implicit async when the body calls another function already known to
                // be async (wait, timeout, a user-defined `task` fn, or a plain function
                // promoted to async by this very check on an earlier call, since functions
                // are processed in source/use order and `task_fns` accumulates as we go).
                // This used to be checked only for `f.name == "main"` (`def main():` working
                // without the `task` qualifier), but any free function calling an
                // already-async function needs exactly the same promotion to be able to
                // `.await` that call — not just the program's entry point.
                || body_calls_task_fn(&f.body, &self.task_fns)
                // `f` itself may already be in `task_fns` without any of the checks above ever
                // being true FOR ITS OWN BODY — `compute_implicit_async_fns`'s (async_analysis.rs)
                // whole-program fixed point inserts a function directly on a seed like "its body
                // calls a tokio-dual-type method on one of its own parameters"
                // (`fn_body_has_direct_tokio_async_call`), which is a property of what `f`'s body
                // does with ITS OWN name, not a call TO its own name — `body_calls_task_fn` above
                // only ever matches a call to some OTHER already-async function. Without this,
                // such a leaf function (e.g. a `write_text(sock, ...)` wrapping a raw
                // `sock.write_all(...)`) stayed a plain `fn` forever despite being correctly
                // registered in `task_fns`, even though every CALLER of it got promoted fine
                // (confirmed via boring-llm's ROCm-target server: `write_text`/`read_some`
                // themselves never flipped async, while `respond`/`dispatch_request`/`serve_conn`,
                // which merely call them by name, did).
                || self.task_fns.contains(&f.name));
        let is_async = f.task || implicit_async;
        // A method is never implicitly async (its callers would need `.await` too, which is
        // resolved from the declaration alone), so a `for` over an async stream inside a
        // non-`task` method would emit `.await` in a plain `fn` — rustc E0728, invisible from
        // the Boring source. Name the fix instead.
        if self_ty.is_some() && !f.task && !f.stream
            && body_has_stream_for(&f.body, &self.stream_fns, &self.stream_async_method_names)
        {
            self.push_error(f.line, f.col, format!(
                "method '{}' iterates an async stream (`for x in ...:`) so it must be declared `task` — \
                 write `task def {}(...)` (or `task req`)", f.name, f.name));
        }
        // Register implicitly-async functions in task_fns so callers can add .await.
        if implicit_async && self_ty.is_none() {
            self.task_fns.insert(f.name.clone());
        }

        // `main` with any async content needs the tokio runtime entry point.
        if is_async && f.name == "main" && self_ty.is_none() {
            match self.config.threading {
                crate::transpiler::ThreadingMode::Single =>
                    self.line("#[tokio::main(flavor = \"current_thread\")]"),
                crate::transpiler::ThreadingMode::Multi =>
                    self.line("#[tokio::main]"),
            }
        }

        // Visibility + async keyword + fn
        // Rust forbids explicit visibility qualifiers on trait-impl items (E0449: "trait items
        // always share the visibility of their trait") -- suppress `pub` when this method is
        // being emitted into an `impl Trait for Struct {}` block (`inside_trait_impl`, set by
        // the `proto_impl_names` loop in `emit_struct`). Methods marked `pub` in Boring source
        // still emit `pub` normally everywhere else (the plain `impl Struct {}` block, free
        // functions, ...).
        let vis = if f.is_pub && !self.inside_trait_impl { "pub " } else { "" };
        let async_kw = if is_async { "async " } else { "" };

        // Type parameters — add Clone bound so Vec<T>[i].clone() works.
        // Also incorporate where_clause constraints (e.g. `T as Display` → `T: std::fmt::Display`).
        // Lifetime parameters (starting with `'`) never receive trait bounds.
        // Explicit <'a> declarations in f.type_params are merged with implicit ones.
        //
        // Important: if a single-letter uppercase name that the parser auto-collected as a
        // type parameter (e.g. `A`, `X`) actually refers to a known concrete enum or struct,
        // it must NOT be emitted as a generic `<X: Clone>`.  Filter those names out here.
        let concrete_type_names: std::collections::HashSet<String> = {
            let mut s: std::collections::HashSet<String> = self.struct_fields.keys().cloned().collect();
            // All enum type names (values of enum_variants map) are also concrete.
            s.extend(self.enum_variants.values().cloned());
            s
        };
        // Rebuild type_params without names that are concrete types.
        // We work from a filtered copy so the rest of the function stays unchanged.
        let f_type_params_filtered: Vec<String> = f.type_params.iter()
            .filter(|p| !concrete_type_names.contains(p.as_str()))
            .cloned()
            .collect();
        let f = &FnDecl { type_params: f_type_params_filtered, ..f.clone() };
        let type_params = self.compute_fn_type_params_str(f, has_task_fn_param);

        // Build the full parameter list: [&[mut] self,] params...
        // Detect cancellable task functions: if this is a task def and uses Task.cancelled(),
        // register it and inject an implicit __task_cancel parameter.
        let is_cancellable = f.task && self_ty.is_none() && stmts_use_task_cancelled(&f.body);
        if is_cancellable {
            self.cancellable_task_fns.insert(f.name.clone());
            self.uses_tokio_util.set(true);
        }
        // Pre-inference pass: run qualifier inference before emitting params so that
        // unqualified parameters can be emitted with their inferred qualifier.
        // emit_body will re-run it (it clears first), so there is no double-application.
        // We also snapshot the param-level inferred qualifiers here so that the fn_sigs
        // update (below) uses the correct result. emit_body may call infer_qualifiers
        // recursively for nested arm/block bodies (with fn_current_params still set),
        // which would overwrite inferred_qualifiers before the fn_sigs update runs.
        let pre_inferred_param_quals: std::collections::HashMap<String, crate::ast::OwnerQual>;
        {
            let prev = std::mem::take(&mut self.fn_current_params);
            let prev_param_lines = std::mem::take(&mut self.fn_current_param_lines);
            let prev_param_cols = std::mem::take(&mut self.fn_current_param_cols);
            let prev_mut = std::mem::take(&mut self.fn_current_params_mut);
            let prev_lent = std::mem::take(&mut self.fn_current_params_lent);
            self.fn_current_params_lent = self.fn_lent_param_names(f, self_ty.is_some());
            self.fn_current_params = f.params.iter()
                .filter_map(|p| p.ty.as_ref().map(|ty| (p.name.clone(), ty.clone())))
                .collect();
            self.fn_current_param_lines = f.params.iter()
                .map(|p| (p.name.clone(), p.line))
                .collect();
            self.fn_current_param_cols = f.params.iter()
                .map(|p| (p.name.clone(), p.col))
                .collect();
            self.fn_current_params_mut = f.params.iter()
                .filter(|p| p.mutable)
                .map(|p| p.name.clone())
                .collect();
            let prev_rebind_only = std::mem::replace(&mut self.fn_current_params_rebind_only, f.params.iter()
                .filter(|p| p.mutable && !p.grants_content_mut())
                .map(|p| p.name.clone())
                .collect());
            let prev_in_struct_method = self.in_struct_method;
            let forced_borrows = self.method_borrow_positions(f, self_ty);
            // A method whose parameters were resolved to `&T` is inferred like a free function.
            self.in_struct_method = self_ty.is_some() && forced_borrows.is_empty();
            // Infer in this function's own context, as `decide_program` / `pre_infer_fn_qualifiers`
            // do: its return type (a parameter returned by value escapes), and no enclosing
            // function's pinned parameters.
            let prev_ret_for_infer = std::mem::replace(&mut self.fn_return_ty, f.return_ty.clone());
            let prev_pinned_for_infer = self.pinned_param_quals.take();
            self.infer_qualifiers(&f.body);
            self.fn_return_ty = prev_ret_for_infer;
            self.pinned_param_quals = prev_pinned_for_infer;
            for &i in &forced_borrows {
                // The signature the call sites were given is authoritative.
                self.inferred_qualifiers.insert(f.params[i].name.clone(), OwnerQual::Borrow);
            }
            self.record_cpu_decisions(f);
            self.scan_atomic_promotions(&f.body);
            self.in_struct_method = prev_in_struct_method;
            // Snapshot only the qualifiers for THIS function's params.
            pre_inferred_param_quals = f.params.iter()
                .filter_map(|p| {
                    self.decided_qual(&p.name).as_ref()
                        .map(|q| (p.name.clone(), q.clone()))
                })
                .collect();
            self.fn_current_params = prev;
            self.fn_current_param_lines = prev_param_lines;
            self.fn_current_param_cols = prev_param_cols;
            self.fn_current_params_mut = prev_mut;
            self.fn_current_params_rebind_only = prev_rebind_only;
            self.fn_current_params_lent = prev_lent;
        }
        // `compute_fn_all_params`/`compute_fn_return_type` render each declared type via
        // `emit_type`, which resolves a dual sync/async stdlib type (`TcpStream`, ... — see
        // `emit_type`'s `Type::Named` arm) to its tokio form when `self.in_async` is true.
        // `self.in_async` itself isn't set to THIS function's own `is_async` until body
        // emission further down, so without this, a function's signature always reads the
        // PREVIOUS function's `in_async` value instead of its own — confirmed via boring-llm's
        // ROCm-target server: every async-promoted handler (`respond`, `write_text`, ...) kept
        // emitting a plain, unqualified `TcpStream` parameter (resolving to `std::net::
        // TcpStream` via the top-of-file `use`) even once correctly declared `async fn`, so its
        // tokio-flavored caller's argument and its own `.read()`/`.write_all()` calls (needing
        // the tokio form to type-check as `impl Future`) never matched. Scoped tightly around
        // just these two calls (not the whole function) so the existing, separately-managed
        // `self.in_async` lifecycle below (body emission, and the `f.stream` branch's own
        // `emit_iter_stream_fn`/`emit_stream_fn`, which set their own) is untouched.
        let prev_in_async_for_sig = self.in_async;
        self.in_async = is_async;
        let all_params = self.compute_fn_all_params(f, self_ty, is_cancellable);

        // ── Stream functions: iterator (sequential) or async_stream (async) ──
        if f.stream {
            self.in_async = prev_in_async_for_sig;
            let is_iter = match self_ty {
                Some(t) => self.stream_iter_methods.contains(&format!("{}::{}", t, f.name)),
                None => self.stream_iter_fns.contains(&f.name),
            };
            if is_iter {
                return self.emit_iter_stream_fn(f, &type_params, &all_params, self_ty.is_some());
            }
            return self.emit_stream_fn(f, &type_params, &all_params, self_ty.is_some());
        }

        let ret_ty = self.compute_fn_return_type(f);
        self.in_async = prev_in_async_for_sig;

        // Use mangled name for overloaded functions/methods so each variant compiles as a distinct Rust fn.
        let is_free_overload = self_ty.is_none() && self.overloaded_fn_names.contains(&f.name);
        let is_method_overload = self_ty.is_some() && {
            let key = format!("{}::{}", self_ty.expect("invariant: guarded by is_some() check above"), f.name);
            self.overloaded_method_keys.contains(&key)
        };
        let rust_fn_name = if f.name.is_empty() {
            // Anonymous call operator `def ()` / `req ()` → emit as `__call__`
            "__call__".to_string()
        } else if is_free_overload || is_method_overload {
            mangle_overload_name(&f.name, &f.params)
        } else {
            escape_rust_keyword(&f.name)
        };
        let sig = format!(
            "{}{}fn {}{}({}) -> {}",
            vis, async_kw, rust_fn_name, type_params, all_params, ret_ty
        );

        // Body
        if f.body.is_empty() {
            self.line(&format!("{} {{}}", sig));
            return;
        }

        self.line(&format!("{} {{", sig));
        self.indent += 1;
        let prev_throws   = self.in_throws;
        let prev_req_fn   = self.in_req_fn;
        let prev_async         = self.in_async;
        let prev_fn_returns_void = self.fn_returns_void;
        let prev_fn_declared_void = self.fn_declared_void;
        // Interprocedural GPU residency (docs/scoped-access-blocks.md): ambient,
        // function-scoped state for the deeper body-emission helpers that don't have
        // `f` in scope (`emit_kernel::try_emit_gpu_resident_return`,
        // `emit_kernel_construction`'s buffer-argument branch). Free functions only —
        // both maps are keyed by plain fn name and only ever populated for top-level
        // `Item::Fn` (see `pre_scan`).
        let prev_current_fn_returns_resident = self.current_fn_returns_resident.take();
        let prev_current_fn_returns_resident_tuple = self.current_fn_returns_resident_tuple.take();
        let prev_current_fn_body = std::mem::take(&mut self.current_fn_body);
        let prev_current_fn_gpu_arg_params = std::mem::take(&mut self.current_fn_gpu_arg_params);
        let prev_current_fn_gpu_arg_param_names = std::mem::take(&mut self.current_fn_gpu_arg_param_names);
        let prev_current_fn_gpu_borrow_param_names = std::mem::take(&mut self.current_fn_gpu_borrow_param_names);
        // `resident_call_vars` is genuinely per-function/method local state (a local
        // `let`/`var` name -> its resident Type), not signature-derived like the maps
        // above -- so it must be reset to empty (not repopulated from any lookup) at
        // the start of every function/method and restored after, exactly like
        // `known_local_vars`/`var_types` already are elsewhere. Without this, a
        // resident local in one function whose name happens to be reused by an
        // ordinary (non-resident) local of the same name in another function leaks
        // across the boundary -- confirmed via a real `cargo check` failure on
        // whisper-boring: encoder.br's resident `h2` leaking into decoder.br's own,
        // unrelated, genuinely-plain `h2`, causing it to pass through unwrapped where
        // `BoringKernelArg::Host(..)` was required.
        let prev_current_fn_name = self.current_fn_name.clone();
        if self_ty.is_none() {
            self.current_fn_name = Some(f.name.clone());
        }
        let prev_resident_call_vars = std::mem::take(&mut self.resident_call_vars);
        if self_ty.is_none() {
            self.current_fn_returns_resident = self.fn_returns_resident.get(&f.name).cloned();
            self.current_fn_returns_resident_tuple = self.fn_returns_resident_tuple.get(&f.name).cloned();
            if !self.fn_returns_resident_tuple.is_empty() {
                self.current_fn_body = f.body.clone();
            }
            self.current_fn_gpu_arg_params = self.fn_gpu_arg_params.get(&f.name).cloned().unwrap_or_default();
            let borrow_flags = self.fn_gpu_borrow_params.get(&f.name).cloned().unwrap_or_default();
            self.current_fn_gpu_borrow_param_names = f.params.iter().enumerate()
                .filter(|(i, _)| {
                    self.current_fn_gpu_arg_params.get(*i).copied().unwrap_or(false)
                        && borrow_flags.get(*i).copied().unwrap_or(false)
                })
                .map(|(_, p)| p.name.clone())
                .collect();
            self.current_fn_gpu_arg_param_names = f.params.iter().enumerate()
                .filter(|(i, _)| self.current_fn_gpu_arg_params.get(*i).copied().unwrap_or(false))
                .map(|(_, p)| p.name.clone())
                .collect();
        }
        // Track the current function's type parameters for generic match detection.
        let prev_fn_type_params = std::mem::replace(
            &mut self.current_fn_type_params,
            f.type_params.iter().cloned().collect(),
        );
        let prev_fn_type_bounds = std::mem::replace(
            &mut self.current_fn_type_bounds,
            f.where_clause.clone(),
        );
        // A function is "void" if it has no declared return type, or returns () / Nil / Void,
        // and is not a throws function (which wraps in Result<(),...>).
        let declared_void = match &f.return_ty {
            None => true,
            Some(Type::Void) | Some(Type::Nil) => true,
            Some(Type::Named(n)) if n == "void" || n == "nil" => true,
            _ => false,
        };
        let is_void_ret = !f.throws && declared_void;
        self.fn_returns_void = is_void_ret;
        self.fn_declared_void = declared_void;
        let prev_task_vars     = std::mem::take(&mut self.task_vars);
        let prev_arc_vars      = std::mem::take(&mut self.arc_vars);
        let prev_rc_vars       = std::mem::take(&mut self.rc_vars);
        let prev_shared_ref_params = std::mem::take(&mut self.shared_ref_params);
        let prev_weak_vars     = std::mem::take(&mut self.weak_vars);
        // var_struct_types / var_mutex_types / var_rwlock_types accumulate across the whole program;
        // save/restore so variable names from one function body don't shadow another.
        let prev_var_struct_types  = std::mem::take(&mut self.var_struct_types);
        let prev_var_struct_type   = std::mem::take(&mut self.var_struct_type);
        let prev_var_mutex_types   = std::mem::take(&mut self.var_mutex_types);
        // `var_mutex_types`'s 'actor'task sibling — was missing from this save/restore
        // entirely (unlike every other per-function var-tracking set here), so a name
        // like `todo_list` inserted by one function's `'actor'task` binding leaked into
        // every later function reusing that name, wrongly emitting `.lock().await` on an
        // unrelated plain (non-Mutex) local of the same name (confirmed via
        // examples/todo.br's `@test` fns, which redeclare `todo_list` as a bare local).
        let prev_var_mutex_task_types = std::mem::take(&mut self.var_mutex_task_types);
        let prev_var_rwlock_types  = std::mem::take(&mut self.var_rwlock_types);
        let prev_known_local_vars  = std::mem::take(&mut self.known_local_vars);
        let prev_ref_bound_vars    = std::mem::take(&mut self.ref_bound_vars);
        self.fn_handle_vars.clear();
        let prev_optional_vars    = std::mem::take(&mut self.optional_vars);
        let prev_var_types        = std::mem::take(&mut self.var_types);
        let prev_string_vars      = std::mem::take(&mut self.string_vars);
        let prev_string_arc_vars  = std::mem::take(&mut self.string_arc_vars);
        // Re-seed promoted top-level string-literal constants (`OP_ADD`-shaped `pub let`s,
        // see `global_string_const_names`'s doc comment) into both sets on every function/
        // method entry -- unlike a param, such a constant is never locally declared inside
        // the body reading it, so without this `emit_expr_owned`'s `Var` arm has no signal
        // that a bare read of it (e.g. as a by-value call argument) needs `.clone()`.
        self.string_vars.extend(self.global_string_const_names.iter().cloned());
        self.string_arc_vars.extend(self.global_string_const_names.iter().cloned());
        // Which string bindings get indexed (`name[idx]`, non-constant idx) anywhere in
        // this function -- see `collect_str_index_targets` for why that's worth caching.
        let prev_str_index_cache_vars = std::mem::replace(
            &mut self.str_index_cache_vars,
            Self::collect_str_index_targets(&f.params, &f.body),
        );
        let prev_vec_vars         = std::mem::take(&mut self.vec_vars);
        let prev_collection_vars  = std::mem::take(&mut self.collection_vars);
        let prev_dict_vars        = std::mem::take(&mut self.dict_vars);
        let prev_set_vars         = std::mem::take(&mut self.set_vars);
        let prev_managed_refcell_vars = std::mem::take(&mut self.managed_refcell_vars);
        let prev_managed_mutex_vars   = std::mem::take(&mut self.managed_mutex_vars);
        // Pre-seed known_local_vars, var_struct_types, var_types, and var_mutex_types from params.
        self.seed_param_locals(&f.params);
        self.in_throws = f.throws;
        self.in_req_fn = !f.mutating;
        self.in_struct_method = self_ty.is_some() && self.method_borrow_positions(f, self_ty).is_empty();
        self.in_async  = is_async;
        let prev_fn_return_ty = self.fn_return_ty.clone();
        // See `promote_bare_return_ty`'s doc: a bare oversized return type is rewritten
        // to `Type::Qualified(_, OwnerQual::Owned)` so the body emitted below (`return`
        // statements, tail expressions, constructor calls) agrees with the `Box<T>`
        // signature `compute_fn_return_type` already renders for it.
        self.fn_return_ty = self.promote_bare_return_ty(f.return_ty.clone());
        let prev_fn_current_params = std::mem::take(&mut self.fn_current_params);
        self.fn_current_params = f.params.iter()
            .filter_map(|p| p.ty.as_ref().map(|ty| (p.name.clone(), ty.clone())))
            .collect();
        let prev_fn_current_param_lines = std::mem::take(&mut self.fn_current_param_lines);
        self.fn_current_param_lines = f.params.iter()
            .map(|p| (p.name.clone(), p.line))
            .collect();
        let prev_fn_current_param_cols = std::mem::take(&mut self.fn_current_param_cols);
        self.fn_current_param_cols = f.params.iter()
            .map(|p| (p.name.clone(), p.col))
            .collect();
        let prev_fn_current_params_lent = std::mem::take(&mut self.fn_current_params_lent);
        self.fn_current_params_lent = self.fn_lent_param_names(f, self_ty.is_some());
        let prev_fn_current_params_mut = std::mem::take(&mut self.fn_current_params_mut);
        self.fn_current_params_mut = f.params.iter()
            .filter(|p| p.mutable)
            .map(|p| p.name.clone())
            .collect();
        let prev_fn_current_params_rebind_only = std::mem::replace(&mut self.fn_current_params_rebind_only, f.params.iter()
            .filter(|p| p.mutable && !p.grants_content_mut())
            .map(|p| p.name.clone())
            .collect());
        let prev_immutable_local_vars = std::mem::take(&mut self.immutable_local_vars);
        // Plain params (neither `mut` nor `var`) are immutable.
        self.immutable_local_vars = f.params.iter()
            .filter(|p| !p.mutable && !p.rebindable)
            .map(|p| p.name.clone())
            .collect();
        let prev_mut_local_vars = std::mem::take(&mut self.mut_local_vars);
        // `mut` params are mutable but non-rebindable.
        self.mut_local_vars = f.params.iter()
            .filter(|p| p.mutable && !p.rebindable)
            .map(|p| p.name.clone())
            .collect();
        let prev_content_mutable_local_vars = std::mem::take(&mut self.content_mutable_local_vars);
        // Any `mut`/`var` param still grants full content access, unchanged —
        // the parameter model's own split isn't enforced yet (see
        // `content_mutable_local_vars`'s doc).
        self.content_mutable_local_vars = f.params.iter()
            .filter(|p| p.mutable)
            .map(|p| p.name.clone())
            .collect();
        let prev_mut_checked_local_vars = std::mem::take(&mut self.mut_checked_local_vars);
        let prev_auto_ref_params = std::mem::take(&mut self.auto_ref_params);
        self.auto_ref_params = f.params.iter()
            .filter(|p| matches!(&p.ty,
                Some(Type::Qualified(inner, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::Guard | OwnerQual::Weak))
                if !matches!(inner.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str()))
            ))
            .map(|p| p.name.clone())
            .collect();
        let prev_dyn_borrowed_vars = std::mem::take(&mut *self.dyn_borrowed_vars.borrow_mut());
        *self.dyn_borrowed_vars.borrow_mut() = f.params.iter()
            .filter(|p| matches!(&p.ty, Some(Type::Qualified(inner, OwnerQual::Borrow))
                if self.type_holds_dyn(inner, false, &mut vec![])))
            .map(|p| p.name.clone())
            .collect();
        let prev_var_primitive_params = std::mem::take(&mut self.var_primitive_params);
        self.var_primitive_params = f.params.iter()
            .filter(|p| p.rebindable && !matches!(&p.ty,
                Some(Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::Guard | OwnerQual::Weak))
            ))
            .map(|p| p.name.clone())
            .collect();
        let prev_content_mutable_params = std::mem::take(&mut self.content_mutable_params);
        self.content_mutable_params = f.params.iter()
            .filter(|p| (p.mutable && !p.rebindable) || p.var_mut || p.ty.as_ref().is_some_and(|t| t.grants_mut()))
            .map(|p| p.name.clone())
            .collect();
        let prev_in_cancellable_fn = self.in_cancellable_fn;
        if is_cancellable {
            self.in_cancellable_fn = true;
            // Register __task_cancel as a known local so emit_expr can resolve it.
            self.known_local_vars.insert("__task_cancel".to_string());
        }
        if self.fns_needing_ecs_context.contains(&f.name) {
            self.known_local_vars.insert("ecs".to_string());
        }
        // Managed multi-thread: emit a lock guard let-binding for each managed param
        // to avoid double-lock deadlock when the same param's fields are accessed
        // more than once in a single expression (std::sync::Mutex is not reentrant).
        let prev_managed_param_shadows = std::mem::take(&mut self.managed_param_shadows);
        if matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi) {
            for p in &f.params {
                // A param moved whole (passed bare as an argument, e.g. `cells.push(p)`)
                // can't keep a live lock guard: the move would hit E0505.
                if self.managed_mutex_vars.contains(&p.name)
                    && !param_moved_in_body(&p.name, &f.body)
                {
                    let shadow = format!("__{}_mg", p.name);
                    self.line(&format!("let mut {shadow} = {name}.lock().unwrap();",
                        shadow = shadow, name = p.name));
                    self.managed_mutex_vars.remove(&p.name);
                    self.managed_param_shadows.insert(p.name.clone(), shadow);
                }
            }
        }
        if self.config.instrument {
            let span_label = if let Some(ty) = self_ty {
                format!("{}::{}", ty, f.name)
            } else {
                f.name.clone()
            };
            if f.name == "main" && self_ty.is_none() {
                self.line("let _boring_dump = __boring_instrument::DumpGuard;");
            }
            self.line(&format!("let _boring_span = __boring_instrument::Span::enter(\"{}\");", span_label));
        }
        // A string parameter that's indexed (`name[idx]`) somewhere in the body and can
        // never be reassigned (plain param, neither `mut` nor `var`) gets its `Vec<char>`
        // cache materialized once, up front, so the shared index codegen in
        // `emit_expr.rs` can read from it in O(1) instead of `.chars().nth(idx)`.
        for p in &f.params {
            if self.str_index_cache_vars.contains(p.name.as_str())
                && self.immutable_local_vars.contains(p.name.as_str())
            {
                self.line(&format!("let __strchars_{name}: Vec<char> = {name}.chars().collect();", name = p.name));
            }
        }
        let sites = self.last_use_for(f);
        let prev_last_use_sites = std::mem::replace(&mut self.last_use_sites, sites);
        // Every `infer_qualifiers` run inside this body (one per nested slice) keeps the
        // parameters at the qualifier the signature above gave them (`pinned_param_quals`).
        let pinned: std::collections::HashMap<String, Option<crate::ast::OwnerQual>> = f.params.iter()
            .filter(|p| p.ty.is_some())
            .map(|p| (p.name.clone(), pre_inferred_param_quals.get(&p.name).cloned()))
            .collect();
        let prev_pinned_param_quals = self.pinned_param_quals.replace(pinned);
        self.emit_body(&f.body);
        self.pinned_param_quals = prev_pinned_param_quals;
        self.last_use_sites = prev_last_use_sites;
        // Cross-function propagation: update fn_sigs with inferred param qualifiers so that
        // callers defined after this function see the qualified signature and can propagate
        // the constraint to their own anonymous variables.
        // Use pre_inferred_param_quals (snapshotted before emit_body) rather than
        // self.inferred_qualifiers, which may have been overwritten by nested infer_qualifiers
        // calls made during arm/block body emission.
        if self_ty.is_none() {
            if let Some(sig) = self.fn_sigs.get_mut(&f.name) {
                for (i, param) in f.params.iter().enumerate() {
                    if let Some(inferred_qual) = pre_inferred_param_quals.get(&param.name).cloned() {
                        // Do not propagate 'inline back into fn_sigs: it is the default fallback and
                        // would prevent actor_source_types inference from propagating downstream.
                        // Only non-default qualifiers (actor/guard/shared/owned) are meaningful signals.
                        if matches!(inferred_qual, crate::ast::OwnerQual::Inline) {
                            continue;
                        }
                        if let Some(param_ty) = sig.get_mut(i) {
                            let already_qualified = matches!(param_ty, crate::ast::Type::Qualified(..))
                                && !matches!(param_ty, crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Owned))
                                && !matches!(param_ty, crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Union(_)));
                            if !already_qualified {
                                *param_ty = crate::transpiler::infer_qualifiers::apply_inferred_qual(
                                    param_ty, inferred_qual,
                                );
                            }
                        }
                    }
                }
            }
        }
        self.managed_param_shadows = prev_managed_param_shadows;
        self.in_cancellable_fn = prev_in_cancellable_fn;
        self.in_throws         = prev_throws;
        self.in_req_fn         = prev_req_fn;
        self.fn_returns_void   = prev_fn_returns_void;
        self.fn_declared_void  = prev_fn_declared_void;
        self.fn_return_ty      = prev_fn_return_ty;
        self.current_fn_returns_resident = prev_current_fn_returns_resident;
        self.current_fn_returns_resident_tuple = prev_current_fn_returns_resident_tuple;
        self.current_fn_body = prev_current_fn_body;
        self.resident_call_vars = prev_resident_call_vars;
        self.current_fn_gpu_arg_params = prev_current_fn_gpu_arg_params;
        self.current_fn_gpu_arg_param_names = prev_current_fn_gpu_arg_param_names;
        self.current_fn_gpu_borrow_param_names = prev_current_fn_gpu_borrow_param_names;
        self.fn_current_params      = prev_fn_current_params;
        self.fn_current_param_lines = prev_fn_current_param_lines;
        self.fn_current_param_cols  = prev_fn_current_param_cols;
        self.fn_current_params_mut  = prev_fn_current_params_mut;
        self.fn_current_params_rebind_only = prev_fn_current_params_rebind_only;
        self.fn_current_params_lent = prev_fn_current_params_lent;
        self.immutable_local_vars   = prev_immutable_local_vars;
        self.mut_local_vars         = prev_mut_local_vars;
        self.content_mutable_local_vars = prev_content_mutable_local_vars;
        self.mut_checked_local_vars = prev_mut_checked_local_vars;
        self.auto_ref_params       = prev_auto_ref_params;
        self.var_primitive_params  = prev_var_primitive_params;
        *self.dyn_borrowed_vars.borrow_mut() = prev_dyn_borrowed_vars;
        self.content_mutable_params = prev_content_mutable_params;
        self.task_vars             = prev_task_vars;
        self.arc_vars          = prev_arc_vars;
        self.rc_vars           = prev_rc_vars;
        self.shared_ref_params = prev_shared_ref_params;
        self.weak_vars         = prev_weak_vars;
        self.var_struct_types  = prev_var_struct_types;
        self.var_struct_type   = prev_var_struct_type;
        self.var_mutex_types   = prev_var_mutex_types;
        self.var_mutex_task_types = prev_var_mutex_task_types;
        self.var_rwlock_types  = prev_var_rwlock_types;
        self.known_local_vars  = prev_known_local_vars;
        self.ref_bound_vars    = prev_ref_bound_vars;
        self.optional_vars     = prev_optional_vars;
        self.var_types         = prev_var_types;
        self.string_vars       = prev_string_vars;
        self.string_arc_vars   = prev_string_arc_vars;
        self.str_index_cache_vars = prev_str_index_cache_vars;
        self.vec_vars          = prev_vec_vars;
        self.collection_vars   = prev_collection_vars;
        self.dict_vars         = prev_dict_vars;
        self.set_vars          = prev_set_vars;
        self.managed_refcell_vars = prev_managed_refcell_vars;
        self.managed_mutex_vars   = prev_managed_mutex_vars;
        self.in_async          = prev_async;
        self.current_fn_type_params = prev_fn_type_params;
        self.current_fn_type_bounds = prev_fn_type_bounds;
        self.current_fn_name = prev_current_fn_name;
        self.indent -= 1;
        self.line("}");
    }

    /// Emit a purely-sequential `stream` function as `impl Iterator<Item = T>`.
    /// `yield expr` → `__items.push(expr)`, body runs eagerly, returns `vec.into_iter()`.
    pub(crate) fn emit_iter_stream_fn(&mut self, f: &FnDecl, type_params: &str, all_params: &str, is_method: bool) {
        let vis = if f.is_pub { "pub " } else { "" };
        let item_ty = f.return_ty.as_ref()
            .map(|t| self.emit_stream_item_type(t))
            .unwrap_or_else(|| "()".to_string());

        // A method's stream borrows `self` (and any reference parameter): Rust 2021 does not
        // capture those lifetimes in `impl Trait` implicitly.
        let capture = if is_method { " + '_" } else { "" };
        let sig = format!(
            "{}fn {}{}({}) -> impl Iterator<Item = {}>{}",
            vis, escape_rust_keyword(&f.name), type_params, all_params, item_ty, capture
        );
        self.line(&format!("{} {{", sig));
        self.indent += 1;
        self.line(&format!("let mut __items: Vec<{}> = Vec::new();", item_ty));

        let prev_fn_returns_void = self.fn_returns_void;
        let prev_fn_return_ty    = self.fn_return_ty.clone();
        let prev_known           = std::mem::take(&mut self.known_local_vars);
        self.fn_handle_vars.clear();
        let prev_iter_stream     = self.in_iter_stream;
        self.fn_returns_void = true;
        self.fn_return_ty    = None;
        self.in_iter_stream  = true;
        for p in &f.params { self.known_local_vars.insert(p.name.clone()); }

        self.emit_body(&f.body);

        self.fn_returns_void  = prev_fn_returns_void;
        self.fn_return_ty     = prev_fn_return_ty;
        self.known_local_vars = prev_known;
        self.in_iter_stream   = prev_iter_stream;

        self.line("__items.into_iter()");
        self.indent -= 1;
        self.line("}");
    }

    /// Emit a `stream` function: returns `impl Stream<Item = T>` and wraps the body
    /// in `async_stream::stream! { ... }` (or `try_stream!` when `throws` is set).
    pub(crate) fn emit_stream_fn(&mut self, f: &FnDecl, type_params: &str, all_params: &str, is_method: bool) {
        let vis = if f.is_pub { "pub " } else { "" };
        // Stream items are owned values — map `string`/`str` → `String` (not Arc<str>/&str).
        let base_item_ty = f.return_ty.as_ref()
            .map(|t| self.emit_stream_item_type(t))
            .unwrap_or_else(|| "()".to_string());
        // !Send warning: stream item type is Rc/RefCell in single-thread mode.
        if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single)
            && (base_item_ty.contains("Rc<") || base_item_ty.contains("RefCell<"))
        {
            self.push_warning(f.line, f.col, format!("stream `{}` item type `{}` is !Send in single-thread mode; stream<N> requires Send on the item type", f.name, base_item_ty));
        }

        let (macro_name, item_ty) = if f.throws {
            let err_ty = f.throws_ty.as_ref()
                .map(|t| self.emit_type(t))
                .unwrap_or_else(|| "Box<dyn std::error::Error + Send + Sync>".into());
            ("try_stream", format!("Result<{}, {}>", base_item_ty, err_ty))
        } else {
            ("stream", base_item_ty.clone())
        };

        let capture = if is_method { " + '_" } else { "" };
        let sig = format!(
            "{}fn {}{}({}) -> impl futures_core::Stream<Item = {}>{}",
            vis, escape_rust_keyword(&f.name), type_params, all_params, item_ty, capture
        );
        self.line(&format!("{} {{", sig));
        self.indent += 1;
        self.line(&format!("async_stream::{}! {{", macro_name));
        self.indent += 1;

        // Emit the body with throws/async context (try_stream! supports `?` and `.await`)
        let prev_throws = self.in_throws;
        let prev_async  = self.in_async;
        let prev_fn_returns_void = self.fn_returns_void;
        let prev_fn_return_ty = self.fn_return_ty.clone();
        let prev_known  = std::mem::take(&mut self.known_local_vars);
        self.fn_handle_vars.clear();
        let prev_try_stream = self.in_try_stream;
        self.in_try_stream = f.throws;
        self.in_throws = f.throws;
        self.in_async  = true; // stream bodies are implicitly async (macros support .await)
        self.fn_returns_void = true; // yield is not a return
        self.fn_return_ty = None;
        for p in &f.params { self.known_local_vars.insert(p.name.clone()); }

        self.emit_body(&f.body);

        self.in_try_stream     = prev_try_stream;
        self.in_throws         = prev_throws;
        self.in_async          = prev_async;
        self.fn_returns_void   = prev_fn_returns_void;
        self.fn_return_ty      = prev_fn_return_ty;
        self.known_local_vars  = prev_known;

        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
    }

    /// Returns a borrow-compatible key expression for `HashMap<Arc<str>, V>::get()`.
    /// With `Arc<str>`, `.get()` takes `&str` directly.
    /// - String literals   → `"lit"`                (&str)
    /// - chars_vars (char) → `&ch.to_string()`      (&String coerces to &str)
    /// - Arc<str> vars     → `&*var`                (&str via Deref)
    pub(crate) fn emit_dict_key_borrow(&self, key: &Expr) -> String {
        match &key.kind {
            ExprKind::Str(s) => format!("\"{}\"", escape_str(s)),
            ExprKind::Var(v) if self.chars_vars.contains(v.as_str()) =>
                format!("&{}.to_string()", v),
            // Known-primitive keys (e.g. a `{int=string}` dict keyed by a loop var of type
            // int/uint/float/bool) are Copy types, not Arc<str> — a plain reference, no Deref.
            // Lowercase source syntax (`int`, `uint`, ...) parses as `Type::Named`, not the
            // bare builtin variants — match both forms.
            ExprKind::Var(v) if matches!(
                self.local_type(v.as_str()),
                Some(Type::Int | Type::Uint | Type::Float16 | Type::Float32 | Type::Float64 | Type::Bool)
            ) || matches!(
                self.local_type(v.as_str()),
                Some(Type::Named(n)) if matches!(n.as_str(), "int" | "uint" | "float" | "float16" | "float32" | "float64" | "bool")
            ) => format!("&{}", v),
            // Untracked local (e.g. `let id = ids[i]` over `d.keys()`): fall back on the
            // resolved expression type before assuming `Arc<str>`.
            ExprKind::Var(v) if matches!(
                self.resolve_expr_type(key),
                Some(Type::Int | Type::Uint | Type::Float16 | Type::Float32 | Type::Float64 | Type::Bool)
            ) || matches!(
                self.resolve_expr_type(key),
                Some(Type::Named(n)) if matches!(n.as_str(), "int" | "uint" | "float" | "float16" | "float32" | "float64" | "bool")
            ) => format!("&{}", v),
            ExprKind::Var(v) => format!("&*{}", v), // Arc<str> → &str via Deref
            _ => {
                let k = self.emit_expr(key);
                format!("&{}", k)
            }
        }
    }

    /// Returns an owned `Arc<str>` key expression for `HashMap::insert()`.
    /// - String literals → `Arc::<str>::from("lit")`
    /// - chars_vars (Rust `char`) → `Arc::<str>::from(ch.to_string())`
    /// - Other vars (Arc<str>) → `var.clone()`
    pub(crate) fn emit_dict_key_owned(&self, key: &Expr) -> String {
        match &key.kind {
            ExprKind::Str(s) => self.str_from(&escape_str(s)),
            ExprKind::Var(v) if self.chars_vars.contains(v.as_str()) =>
                self.str_from_expr(&format!("{}.to_string()", escape_rust_keyword(v))),
            ExprKind::Var(v) => format!("{}.clone()", escape_rust_keyword(v)),
            _ => self.emit_expr_owned(key),
        }
    }

    /// Returns true when an expression is a function call whose return type is a collection,
    /// or a struct field access (`p.scores`, possibly chained: `p.home.tags`) whose declared
    /// field type is a collection. Used to select `{:?}`/`BoringFmt` formatting in println!
    /// for HashMap/Vec/HashSet-shaped values — without this, `print "{p.scores}"` on a
    /// `[int]` field emitted a bare `println!("{}", p.scores)`, which fails to compile
    /// (`Vec<isize>` has no `Display` impl) even though the same array in a local variable
    /// is caught by the `ExprKind::Array`/`vec_vars` checks alongside this call.
    pub(crate) fn expr_returns_collection(&self, expr: &Expr) -> bool {
        if let ExprKind::Call(callee, _) = &expr.kind {
            if let ExprKind::Var(fn_name) = &callee.kind {
                if let Some(ty) = self.fn_return_types.get(fn_name.as_str()) {
                    return is_collection_type(Some(ty));
                }
            }
        }
        if let ExprKind::Field(base, field) = &expr.kind {
            if let Some(struct_name) = self.resolve_struct_name(base) {
                if let Some(fields) = self.struct_fields.get(struct_name.as_str()) {
                    if let Some((_, fty)) = fields.iter().find(|(fname, _)| fname == field) {
                        return is_collection_type(Some(fty));
                    }
                }
            }
        }
        false
    }

    /// Returns true when a struct field access (`p.scores`, possibly chained) resolves
    /// to a declared `[T]` (array/Vec) field type. Narrower than `expr_returns_collection`
    /// above — used to route these through `BoringFmt` (unquoted Display, matching how a
    /// plain `[T]` local variable already prints) rather than the `{:?}` fallback that
    /// merely makes them compile.
    pub(crate) fn expr_field_is_array(&self, expr: &Expr) -> bool {
        if let ExprKind::Field(base, field) = &expr.kind {
            if let Some(struct_name) = self.resolve_struct_name(base) {
                if let Some(fields) = self.struct_fields.get(struct_name.as_str()) {
                    if let Some((_, fty)) = fields.iter().find(|(fname, _)| fname == field) {
                        let fty = fty.without_mut();
                        return matches!(fty, Type::Array(_))
                            || matches!(fty, Type::Named(n) if n == "Vec");
                    }
                }
            }
        }
        false
    }

    /// Is `p` lent to the callee as a plain `&mut` of the caller's own place — never cloned,
    /// never moved? docs/book.md's "`mut` vs `var` on a struct parameter": a `mut` (non-`var`)
    /// parameter lets the callee mutate the caller's content. Always true for a `mut` built-in
    /// collection (`is_lent_collection_param`). A `mut` user struct/enum parameter of a
    /// *method* (`in_method`, also a trait method signature) is lent too: a free function's
    /// bare struct parameter is instead resolved by qualifier inference (a universal `&mut T`
    /// borrow, `infer_qualifiers`), which is excluded for methods — leaving the by-value
    /// `mut p: T` whose call site clones its argument, so the callee's mutation was lost.
    pub(crate) fn is_lent_param(&self, p: &Param, in_method: bool) -> bool {
        if is_lent_collection_param(p) { return true; }
        in_method && is_mut_user_type_param_shape(p).is_some_and(|n| {
            self.all_struct_types.contains(n) || self.all_enum_types.contains(n)
        }) && !self.unlent_method_params.contains(&(p.name.clone(), p.line, p.col))
    }

    pub(crate) fn fn_lent_param_names(&self, f: &FnDecl, in_method: bool) -> std::collections::HashSet<String> {
        let mut names = f.params.iter()
            .filter(|p| self.is_lent_param(p, in_method))
            .map(|p| p.name.clone())
            .collect::<std::collections::HashSet<_>>();
        if in_method { return names; }

        let mut candidates = f.params.iter().filter_map(|p| {
            let type_name = is_mut_user_type_param_shape(p)?;
            if self.qualified_struct_types.contains(type_name) { return None; }
            let fields = self.struct_fields.get(type_name)?;
            let mutable_collections = fields.iter().filter_map(|(name, ty)| match ty {
                Type::Mut(inner) if matches!(inner.as_ref(), Type::Array(_) | Type::Dict(_, _) | Type::Set(_)) => Some(name.clone()),
                Type::Mut(inner) if matches!(inner.as_ref(), Type::Named(value) if value == "string" || value == "String") => Some(name.clone()),
                _ => None,
            }).collect::<std::collections::HashSet<_>>();
            (!mutable_collections.is_empty()).then(|| (p.name.clone(), mutable_collections))
        }).collect::<std::collections::HashMap<_, _>>();
        if candidates.is_empty() { return names; }

        const MUTATING_METHODS: &[&str] = &[
            "append", "clear", "insert", "move", "pop", "push", "remove", "removeAt",
            "remove_at", "removeAll", "remove_all", "removeIndices", "remove_indices",
            "reverse", "sort", "sortBy", "sort_by",
        ];
        crate::ast::walk_stmts(&f.body, &mut |node| {
            let crate::ast::WalkNode::Expr(expr) = node else { return };
            let ExprKind::MethodCall(receiver, method, _) = &expr.kind else { return };
            if !MUTATING_METHODS.contains(&method.as_str()) { return; }
            let ExprKind::Field(base, field) = &receiver.kind else { return };
            let ExprKind::Var(param) = &base.kind else { return };
            if candidates.get(param).is_some_and(|fields| fields.contains(field)) {
                names.insert(param.clone());
                candidates.remove(param);
            }
        });
        names
    }

    pub(crate) fn emit_param(&self, p: &Param, in_method: bool) -> String {
        // FnMut closure params need `mut` so the closure can be called.
        // `req` function params (Fn) do not need mut.
        let resolved_ty = p.ty.as_ref().and_then(|ty| {
            if let Type::Named(n) = ty { self.fn_type_aliases.get(n.as_str()) } else { None }
        }).or(p.ty.as_ref());
        let is_fnmut = matches!(resolved_ty, Some(Type::Fn(_, _, _, _, req)) if !req);
        // An optional function-typed parameter (`Hook? h`) is `Option<handle>` — the same shape as
        // an optional fn field (`impl Trait` cannot sit inside `Option` in a parameter), so
        // `s.maybe` is passed as-is and a call goes through the handle.
        if !p.variadic {
            if let Some(fnty) = p.ty.as_ref().and_then(|t| self.resolve_opt_fn_field_type(t)) {
                return format!("{}: Option<{}>", escape_rust_keyword(&p.name), self.emit_fn_field_type(&fnty));
            }
        }
        // `mut` is added only when explicitly declared in Boring (`mut T param` or `var T param`).
        // FnMut closure params also need `mut` so the closure can be called.
        // Struct params do NOT get `mut` automatically — the developer must declare `mut`.
        let escaped_name = escape_rust_keyword(&p.name);
        // A lent `mut [T]` param is itself an `&mut Vec<T>` (see `is_lent_collection_param`):
        // the binding is never reassigned, so no `mut` on the name.
        let lent = self.is_lent_param(p, in_method);
        // A `mut T&` parameter is already an `&mut` reference: a `mut` binding would only be an
        // unused-mut warning, and is a hard error in a trait method signature without a body.
        let is_mut_borrow = matches!(&p.ty, Some(Type::Qualified(_, OwnerQual::BorrowMut)));
        // A `mut T'actor`/`T'guard` parameter (declared or inferred) is a handle reached through its
        // lock, never reassigned: `mut` on the binding would only warn.
        let is_lock_handle = !p.rebindable && matches!(p.ty.as_ref().map(Type::without_mut), Some(Type::Qualified(_, OwnerQual::Actor | OwnerQual::Guard)));
        let name = if (p.mutable && !lent && !is_mut_borrow && !is_lock_handle) || is_fnmut { format!("mut {}", escaped_name) } else { escaped_name };
        match &p.ty {
            Some(ty) if p.variadic => format!("{}: Vec<{}>", name, self.emit_type(ty)),
            Some(ty) => {
                // If the param has no explicit qualifier but inference resolved one, apply it.
                let inferred_ty;
                let needs_inference = !matches!(ty, crate::ast::Type::Qualified(..))
                    || matches!(ty, crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Owned))
                    || matches!(ty, crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Union(_)))
                    || matches!(ty, crate::ast::Type::Optional(inner)
                        if matches!(inner.as_ref(), crate::ast::Type::Named(_)
                            | crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Owned)
                            | crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Union(_))));
                let lent_ty;
                let borrowed_gpu_ty;
                let effective_ty = if in_method && crate::transpiler::helpers::is_shared_gpu_array_param(p) {
                    borrowed_gpu_ty = crate::transpiler::infer_qualifiers::apply_inferred_qual(ty, OwnerQual::Borrow);
                    &borrowed_gpu_ty
                } else if lent {
                    // Set directly rather than read from `inferred_qualifiers`: a header-only
                    // trait method has no body to infer from, yet its signature must match
                    // the implementing methods' exactly.
                    lent_ty = crate::transpiler::infer_qualifiers::apply_inferred_qual(ty, OwnerQual::BorrowMut);
                    &lent_ty
                } else if self.config.ecs_backend == EcsBackend::Boring && matches!(ty.name(), Some("KeyCode")) {
                    ty
                } else if needs_inference {
                    if let Some(qual) = self.decided_qual(&p.name).as_ref() {
                        inferred_ty = crate::transpiler::infer_qualifiers::apply_inferred_qual(ty, qual.clone());
                        &inferred_ty
                    } else {
                        ty
                    }
                } else {
                    ty
                };
                // A bare (no explicit base) `'observed` param type — `FormModel'observed
                // model` — needs the same default-to-`'actor'observed` resolution as a
                // bare return type (see `resolve_bare_observed`'s doc): otherwise this
                // signature would render `BoringObserved<FormModel>` (missing the base
                // wrapper entirely) instead of `&BoringObserved<Rc<RefCell<FormModel>>>`/
                // `&BoringObserved<Arc<Mutex<FormModel>>>`. A no-op for an explicit-base
                // `'observed` param or any other type.
                let observed_resolved_ty = Self::resolve_bare_observed(effective_ty);
                let effective_ty = &observed_resolved_ty;
                // A bare trait name in parameter position means dynamic dispatch, same as
                // return/local/field position (docs/book.md "Traits as types"): the value
                // is heap-allocated, `Box<dyn TraitName>` — not `impl TraitName` (static
                // dispatch/monomorphization is the distinct `<TraitName>` shorthand,
                // parsed into its own `Type::Impl` AST node and handled separately below,
                // never reaching this `Type::Named` branch).
                let ty_s = if let crate::ast::Type::Named(n) = effective_ty {
                    if self.trait_method_names.contains_key(n.as_str()) {
                        format!("Box<dyn {}>", normalize_type_name(n, self.use_rc_str()))
                    } else {
                        self.emit_type(effective_ty)
                    }
                } else {
                    self.emit_type(effective_ty)
                };
                // `var` on any stack/primitive/heap param → out-param `&mut T`.
                // 'actor/'guard params (and task variants) are passed by reference to avoid atomic
                // refcount increments. Callers pass `&val`; the callee can still clone if needed.
                // 'shared and 'weak are passed by owned value (BorrowShared handles &Rc/&Arc separately).
                let ty_s = match effective_ty {
                    Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask) => format!("&{}", ty_s),
                    Type::Qualified(_, OwnerQual::Guard | OwnerQual::GuardTask) => format!("&{}", ty_s),
                    // `'observed` param (docs/book.md's "'observed" section) — passed by
                    // reference, matching `is_auto_ref_param`'s matching call-site fix and
                    // the "structs always pass by reference automatically" convention (see
                    // that fn's doc for why this matters more than usual here).
                    Type::Qualified(_, OwnerQual::Observed) => format!("&{}", ty_s),
                    Type::Qualified(_, OwnerQual::Shared | OwnerQual::Weak) => ty_s,
                    // Borrow/BorrowMut already carry their own &/&mut — don't double-wrap.
                    Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut) => ty_s,
                    _ if p.rebindable => format!("&mut {}", ty_s),
                    _ => ty_s,
                };
                format!("{}: {}", name, ty_s)
            }
            None     => name,
        }
    }

    pub(crate) fn emit_bevy_system_param(&self, p: &Param) -> String {
        if p.name == "commands" && p.ty.is_none() {
            return "mut commands: Commands".to_string();
        }
        let escaped_name = escape_rust_keyword(&p.name);
        if let Some(ty) = &p.ty {
            let ty_str = self.emit_type(ty);
            let is_already_res = ty_str.starts_with("Res<") || ty_str.starts_with("ResMut<");
            let is_special = ty_str == "Commands"
                || ty_str.starts_with("Commands<")
                || ty_str == "TextUiWriter"
                || ty_str.starts_with("Single<")
                || ty_str.starts_with("Query<")
                || ty_str.starts_with("On<")
                || ty_str.starts_with("Local<")
                || ty_str.starts_with("EventReader<")
                || ty_str.starts_with("EventWriter<")
                || ty_str.starts_with("MessageReader<")
                || ty_str.starts_with("MessageWriter<");

            if !is_already_res && !is_special && self.is_resource_type(ty) {
                if p.mutable {
                    return format!("mut {}: ResMut<{}>", escaped_name, ty_str);
                } else {
                    return format!("{}: Res<{}>", escaped_name, ty_str);
                }
            }

            let is_mut = p.mutable || ty_str == "Commands" || ty_str.starts_with("ResMut<");
            if is_mut {
                format!("mut {}: {}", escaped_name, ty_str)
            } else {
                format!("{}: {}", escaped_name, ty_str)
            }
        } else {
            self.emit_param(p, false)
        }
    }

    /// True when `expr` is a bare read of an owned local that is provably the last use of that
    /// variable in the current function (`last_use.rs`) — a by-value read here may be a Rust
    /// *move* instead of a `.clone()`. Declines (→ clone, the always-correct default) for
    /// anything that might be a Rust reference or a shared pointer rather than an owned value.
    /// `expr` is a bare local read that is mentioned again later in the function (`last_use.rs`):
    /// a by-value consumer (e.g. `if let x = opt:`) must clone rather than move it.
    pub(crate) fn is_reused_var(&self, expr: &Expr) -> bool {
        let ExprKind::Var(v) = &expr.kind else { return false };
        self.last_use_sites.contains(&(format!("{}{}", crate::transpiler::last_use::REUSED_PREFIX, v), expr.line, expr.col))
    }

    /// True when `v` is currently a Rust reference (`&T` / `&mut T`), e.g. a borrowed/rebindable
    /// parameter or a pattern variable bound by matching a reference.
    pub(crate) fn is_ref_binding(&self, v: &str) -> bool {
        if self.ref_bound_vars.contains(v)
            || self.dyn_borrowed_vars.borrow().contains(v)
            || self.fn_current_params_lent.contains(v)
            || self.fn_current_params_rebind_only.contains(v)
        {
            return true;
        }
        if let Some(ty) = self.fn_current_params.get(v) {
            if matches!(
                ty.without_mut(),
                Type::Qualified(
                    _,
                    OwnerQual::Borrow
                        | OwnerQual::BorrowMut
                        | OwnerQual::BorrowOwned
                        | OwnerQual::BorrowOption
                        | OwnerQual::BorrowOptionMut
                        | OwnerQual::BorrowWeak
                        | OwnerQual::BorrowShared
                        | OwnerQual::Actor
                        | OwnerQual::ActorTask
                        | OwnerQual::Guard
                        | OwnerQual::GuardTask
                        | OwnerQual::Observed
                )
            ) {
                return true;
            }
            if matches!(
                self.decided_qual(v).as_ref(),
                Some(
                    OwnerQual::Borrow
                        | OwnerQual::BorrowMut
                        | OwnerQual::Actor
                        | OwnerQual::ActorTask
                        | OwnerQual::Guard
                        | OwnerQual::GuardTask
                        | OwnerQual::Observed
                )
            ) {
                return true;
            }
        }
        false
    }

    pub(crate) fn is_last_use_move(&self, expr: &Expr) -> bool {
        let ExprKind::Var(v) = &expr.kind else { return false };
        self.last_use_sites.contains(&(v.clone(), expr.line, expr.col))
            && self.last_use_representation_ok(v)
            // A bare implicit-self field is behind `&self`, never an owned local to move out of.
            && self.bare_self_field_type(v).is_none()
            // Only a plain owned value: an inferred `'inline` / `'owned` local is a Rust `T` /
            // `Box<T>` (a move is fine); a borrow, `'weak`, `'observed`, optional, ... may be a
            // reference or a differently-typed wrapper, where a move would change the type.
            && match self.local_type(v.as_str()).map(|t| t.without_mut()) {
                Some(Type::Qualified(_, OwnerQual::Inline | OwnerQual::Owned)) | None => true,
                Some(Type::Qualified(..) | Type::Optional(_)) => false,
                Some(_) => true,
            }
    }

    /// Emit an expression, coercing string literals to `Arc<str>` (not `&str`).
    /// Use this at binding/call/return sites where `Arc<str>` is expected.
    pub(crate) fn emit_expr_owned(&self, expr: &Expr) -> String {
        match &expr.kind {
            ExprKind::Str(s) => self.str_from(&escape_str(s)),
            ExprKind::StringInterp(_) => {
                // format!(...) gives String; wrap in Rc/Arc
                self.str_from_expr(&self.emit_expr(expr))
            }
            // self.field in owned context → .clone() so Arc<T> fields don't move out of &self
            ExprKind::Field(obj, field) => {
                // `screen.clipboard` (simd): lazy `Screen::clipboard()` call, not a field.
                if self.config.is_simd_target && field == "clipboard" && matches!(&obj.kind, ExprKind::Var(v) if v == "screen") {
                    return "screen.clipboard()".to_string();
                }
                if let Some(code) = self.try_emit_string_prop(obj, field) {
                    return code;
                }
                // GPU kernel field read (e.g. a kernel wrapper's `.unified`/`.global` array
                // field used as a throws function's tail expression, wrapped in `Ok(...)`
                // via emit_expr_owned rather than emit_expr) — same conversion as emit_expr's
                // Field arm, so the f32 GPU buffer element type doesn't leak into host code.
                if let Some(code) = self.try_emit_kernel_field_read(obj, field) {
                    return code;
                }
                // Type-level access: delegate to emit_expr which handles Counter::X
                if let ExprKind::Var(type_name) = &obj.kind {
                    if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                        let key = format!("{}::{}", type_name, field);
                        if self.struct_type_var_names.contains(&key)
                            || self.struct_type_mut_var_names.contains(&key) {
                            return self.emit_expr(expr);
                        }
                        // Enum variant or external PascalCase type: TokenKind.Let → TokenKind::Let
                        if self.enum_variant_fields.contains_key(&key)
                            || !self.known_local_vars.contains(type_name.as_str())
                        {
                            return format!("{}::{}", type_name, field);
                        }
                    }
                    // oneshot rx.value → rx.await.unwrap() (receive the single value)
                    if field == "value" && self.oneshot_receivers.contains(type_name.as_str()) {
                        return if self.in_throws || self.in_try_body {
                            format!("{}.await?", type_name)
                        } else {
                            format!("{}.await.expect(\"oneshot channel sender dropped\")", type_name)
                        };
                    }
                    // watch rx.value → current value without waiting
                    if field == "value" && self.watch_receivers.contains(type_name.as_str()) {
                        return format!("{}.borrow().clone()", type_name);
                    }
                    // future.value / future.wait — delegate to emit_expr so throws JoinHandle
                    // vars get the correct .await.unwrap()? treatment (not just .await.unwrap()).
                    if (field == "value" || field == "wait")
                        && type_name != "self"
                        && !self.is_mutex_local(type_name.as_str())
                        && !self.is_rwlock_local(type_name.as_str())
                        && self.task_vars.contains(type_name.as_str())
                    {
                        return self.emit_expr(expr);
                    }
                }
                // Inline TaskWithTimeout: `.value` / `.wait` — delegate to emit_expr which
                // has the full throws-aware .await.unwrap()? logic for this case.
                if (field == "value" || field == "wait")
                    && matches!(&obj.kind, ExprKind::TaskWithTimeout(..))
                {
                    return self.emit_expr(expr);
                }
                // Inline `(task: f()).value` / `.wait`: emit_expr's Field arm owns the
                // throws-body handling (propagate / `.expect`) and the plain-task await.
                if (field == "value" || field == "wait")
                    && matches!(&obj.kind, ExprKind::Task(_))
                {
                    return self.emit_expr(expr);
                }
                // Field read through an `'actor`/`'guard` struct field: `emit_expr` locks and clones.
                if self.resolve_lock_field_ref(obj).is_some() {
                    return self.emit_expr(expr);
                }
                // `arr[idx].field` / `dict[key].field` fusion: `emit_expr` projects `.field`
                // directly out of the indexed place and clones only the field.
                if matches!(&obj.kind, ExprKind::Index(..)) {
                    return self.emit_expr(expr);
                }
                let obj_s = self.emit_expr(obj);
                // Mutex var access (owned context): w.field → w.lock().await.field (multi) or w.borrow().field (single)
                if let ExprKind::Var(v) = &obj.kind {
                    if self.is_mutex_local(v.as_str()) || self.var_mutex_task_types.contains(v.as_str()) {
                        let access = self.mutex_var_read(v, v);
                        // If the field itself is an actor (Rc/Arc<RefCell/Mutex<T>>), clone it
                        // to avoid moving out of a temporary borrow/lock guard.
                        let tracked_struct = self.local_struct(v);
                        let field_ty_opt = self.struct_fields.get(
                                self.local_type(v.as_str())
                                    .and_then(|t| match t { Type::Named(n) => Some(n.as_str()), Type::Qualified(inner, _) => if let Type::Named(n) = inner.as_ref() { Some(n.as_str()) } else { None }, _ => None })
                                    .or(tracked_struct.as_deref())
                                    .unwrap_or("")
                            ).and_then(|fields| fields.iter().find(|(fname,_)| fname == field))
                            .map(|(_, fty)| fty.clone());
                        let field_is_shared = field_ty_opt.as_ref()
                            .map(|fty| Self::is_arc_qualified(fty) || Self::is_rc_qualified(fty))
                            .unwrap_or(false);
                        let field_is_string = field_ty_opt.as_ref()
                            .map(Self::is_string_type)
                            .unwrap_or(false);
                        return if field_is_shared {
                            match self.config.threading {
                                crate::transpiler::ThreadingMode::Single =>
                                    format!("Rc::clone(&{}.{})", access, field),
                                crate::transpiler::ThreadingMode::Multi =>
                                    format!("Arc::clone(&{}.{})", access, field),
                            }
                        } else if field_is_string {
                            // Arc<str> fields can't be moved out of a MutexGuard — clone them.
                            format!("{}.{}.clone()", access, field)
                        } else {
                            self.clone_out_of_guard_read(expr, format!("{}.{}", access, field))
                        };
                    }
                    // Managed param shadow: use pre-locked guard variable.
                    if let Some(shadow) = self.managed_param_shadows.get(v.as_str()) {
                        return format!("{}.{}", shadow, field);
                    }
                    // Managed-mode mutex var (std::sync::Mutex, synchronous):
                    if self.managed_mutex_vars.contains(v.as_str()) {
                        return self.clone_out_of_guard_read(expr, format!("{}.lock().unwrap().{}", v, field));
                    }
                    // Managed-mode RefCell var (single-thread):
                    if self.managed_refcell_vars.contains(v.as_str()) {
                        return self.clone_out_of_guard_read(expr, format!("{}.borrow().{}", v, field));
                    }
                }
                // RwLock var access (owned context): c.field → c.read().await.field (async) or c.read().unwrap().field (sync)
                if let ExprKind::Var(v) = &obj.kind {
                    if self.is_rwlock_local(v.as_str()) || self.var_rwlock_task_types.contains(v.as_str()) {
                        let access = if self.var_rwlock_task_types.contains(v.as_str()) {
                            self.guard_task_read_access(v)
                        } else {
                            self.guard_read_access(v)
                        };
                        return self.clone_out_of_guard_read(expr, format!("{}.{}", access, field));
                    }
                }
                // Mutex struct field (owned context): self.worker.field → self.worker.lock().[await|unwrap()].field
                if let ExprKind::Field(inner_obj, mutex_field) = &obj.kind {
                    if let ExprKind::Var(v) = &inner_obj.kind {
                        if v == "self" {
                            let key = self.self_type.as_deref()
                                .map(|t| format!("{}::{}", t, mutex_field));
                            if let Some(k) = key {
                                if self.struct_mutex_fields.contains(&k) || self.struct_mutex_task_fields.contains(&k) {
                                    let guard = self.mutex_field_write(&k, &format!("self.{}", mutex_field));
                                    return format!("{}.{}", guard, field);
                                }
                            }
                        }
                    }
                }
                // RwLock struct field (owned context): self.data.field → self.data.read().[await|unwrap()].field
                if let ExprKind::Field(inner_obj, rwlock_field) = &obj.kind {
                    if let ExprKind::Var(v) = &inner_obj.kind {
                        if v == "self" {
                            let key = self.self_type.as_deref()
                                .map(|t| format!("{}::{}", t, rwlock_field));
                            if let Some(k) = key {
                                if self.struct_rwlock_fields.contains(&k) || self.struct_rwlock_task_fields.contains(&k) {
                                    let guard = self.rwlock_field_write(&k, &format!("self.{}", rwlock_field));
                                    return format!("{}.{}", guard, field);
                                }
                            }
                        }
                    }
                }
                // Transient field read (owned context): use Cell.get() or RefCell.borrow().clone()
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
                // Don't apply map_field to known user struct fields (same logic as
                // emit_expr's `emit_expr_field` -- see that function's comment for why
                // this must resolve the receiver's struct type via
                // `resolve_expr_struct_type` rather than only matching `self`).
                let is_user_field = self.resolve_expr_struct_type(obj)
                    .and_then(|t| self.struct_fields.get(t.as_str()))
                    .map(|fields| fields.iter().any(|(fname, _)| fname == field))
                    .unwrap_or(false);
                let field_s = if is_user_field { field.as_str() } else { map_field(field) };
                let field_holds_dyn = is_user_field && self.resolve_expr_type(expr)
                    .is_some_and(|t| self.type_holds_dyn(&t, false, &mut vec![]));
                // `pair.0` of an `accept()` tuple, or a field declared `TcpStream`: not `Clone`, so a
                // by-value read is a move (`EXTERNAL_NON_CLONE_TYPES`).
                let field_holds_dyn = field_holds_dyn
                    || self.let_field_read_is_external_non_clone(None, expr)
                    || (is_user_field && self.resolve_expr_type(expr)
                        .is_some_and(|t| self.is_external_non_clone_type(Some(&t))));
                let result = if field_holds_dyn {
                    // Not `Clone` (holds a trait object): read in place, never `.clone()`.
                    format!("{}.{}", obj_s, field_s)
                } else if (obj_s == "self" || field.chars().all(|c| c.is_ascii_digit())) && !field_s.ends_with(')') {
                    // self.field or tuple index .0/.1/... — always clone in owned context (value semantics)
                    format!("{}.{}.clone()", obj_s, field_s)
                } else if is_user_field && self.field_read_needs_clone(expr) {
                    // `h.xs` of a local/param struct in owned position: a plain `h.xs` would be a
                    // partial move out of `h`, so any later use of `h` fails rustc (E0382).
                    format!("{}.{}.clone()", obj_s, field_s)
                } else {
                    format!("{}.{}", obj_s, field_s)
                };
                if field_s.contains(" as ") { format!("({})", result) } else { result }
            }
            // Method calls that produce &str (e.g. `.trim()`) need Arc::<str>::from(x.to_string())
            // when used in an owned string (Arc<str>) context.
            ExprKind::MethodCall(_, method, _)
                if matches!(method.as_str(), "trim") =>
            {
                let s = self.emit_expr(expr);
                self.str_from_expr(&format!("{}.to_string()", s))
            }
            // A closure-typed PARAMETER (`impl FnMut(..)`, which is not `Clone`) forwarded to
            // another function: move it (a later reuse is the caller's own problem, as in
            // Rust), never `.clone()`.
            ExprKind::Var(v) if self.fn_current_params.get(v.as_str())
                .is_some_and(|t| self.resolve_fn_field_type(t).is_some()) =>
            {
                self.emit_expr(expr)
            }
            // Struct variable in owned position: clone to avoid moving out.
            // In Boring, structs are copy-by-value semantics; Rust requires explicit .clone().
            // Exception: `var` params are `&mut T` — emit as-is (the &mut is already the reference).
            ExprKind::Var(v) if self.is_struct_local(v)
                && !self.arc_vars.contains(v.as_str())
                && !self.is_mutex_local(v.as_str())
                && !self.var_primitive_params.contains(v.as_str()) =>
            {
                // A struct that (transitively) holds a trait object isn't `Clone`: forward it
                // as-is (a borrowed param re-borrows, an owned local moves).
                if self.local_struct(v).as_ref()
                    .is_some_and(|n| self.struct_holds_dyn(n, false, &mut vec![]))
                {
                    return self.emit_expr(expr);
                }
                // Last use of an owned local: move it instead of cloning (see `last_use.rs`).
                if self.is_last_use_move(expr) {
                    self.emit_expr(expr)
                } else {
                    format!("{}.clone()", self.emit_expr(expr))
                }
            }
            // Promoted top-level string-literal constant (`global_string_const_names`) in
            // owned position under single-thread mode: its declaration is ALWAYS `Arc<str>`
            // (a `static` must stay `Sync` even under `use_rc_str()`, see
            // `top_level_let_is_string_literal`'s emission), so a plain `.clone()` (the next
            // arm below) would still be an `Arc<str>` -- mismatching every other local/
            // param's ambient `Rc<str>` convention (E0308) at a return, call-argument, or
            // array/dict-literal site. Bridge through a fresh `Rc<str>` here instead --
            // `LazyLock<Arc<str>>` derefs twice (`LazyLock` → `Arc<str>` → `str`) to reach
            // `&str`, which `Rc<str>: From<&str>` accepts. Multi-thread mode's ambient
            // convention IS `Arc<str>`, so the plain-`.clone()` arm just below is already
            // correct and cheaper there -- this only special-cases the mismatched
            // single-thread combination.
            ExprKind::Var(v) if self.use_rc_str() && self.global_string_const_names.contains(v.as_str()) => {
                format!("Rc::<str>::from(&**{})", v)
            }
            // String variable in owned position: clone to avoid moving Rc<str>.
            ExprKind::Var(v) if self.string_vars.contains(v.as_str())
                || self.string_arc_vars.contains(v.as_str()) =>
            {
                format!("{}.clone()", escape_rust_keyword(v))
            }
            // Arc/Rc var in owned position (actor/shared params passed by ref): clone the pointer.
            ExprKind::Var(v) if self.arc_vars.contains(v.as_str())
                || self.is_mutex_local(v.as_str())
                || self.managed_mutex_vars.contains(v.as_str())
                || self.managed_refcell_vars.contains(v.as_str()) =>
            {
                format!("{}.clone()", escape_rust_keyword(v))
            }
            // Non-Copy named types (user enums/structs tracked in var_types): clone to preserve value semantics.
            // `var_types` keeps a `mut`/`var mut` binding's `Type::Mut(..)` wrapper
            // (no Rust representation of its own), so strip it first — otherwise a
            // `var mut {K=V} m` would be moved by `Holder(m)` while the identical
            // `var {K=V} m` gets `.clone()`d, and any later reuse fails rustc (E0382).
            ExprKind::Var(v) if matches!(
                self.local_type(v.as_str()).map(|t| t.without_mut()),
                Some(crate::ast::Type::Named(_) | crate::ast::Type::Array(_) | crate::ast::Type::Dict(..) | crate::ast::Type::Set(_))
            ) || self.is_owned_collection_local(v) => {
                // Holds a trait object (not `Clone`): forward, never `.clone()`.
                if self.local_type(v.as_str()).is_some_and(|t| self.type_holds_dyn(t, false, &mut vec![])) {
                    return escape_rust_keyword(v);
                }
                // Last use of an owned local: move it instead of cloning (see `last_use.rs`).
                if self.is_last_use_move(expr) { escape_rust_keyword(v) } else { format!("{}.clone()", escape_rust_keyword(v)) }
            }
            // Bare implicit-self field (`items` meaning `self.items`) in owned/return position:
            // a collection field is behind `&self`, so it must be cloned out exactly like the
            // explicit `self.items` read above. Not applicable to locals/params (those are
            // matched by the arms above via var_types) and never to a field holding a trait
            // object (not `Clone`; read in place).
            ExprKind::Var(v) if self.bare_self_field_collection_needs_clone(v) => {
                format!("{}.clone()", self.emit_expr(expr))
            }
            _ => self.emit_expr(expr),
        }
    }

    /// Emit a function body, wrapping the last expression in Ok() for throws functions.
    /// Handles `defer` statements: collects them and emits in LIFO order before the
    /// final return value.
    /// Like `emit_body` but wraps the last expression in `Some(...)` when it is not already
    /// nil/None/optional. Used for if-expression branches in an `Option<T>` context.
    pub(crate) fn emit_body_optional_last(&mut self, stmts: &[Stmt]) {
        if stmts.is_empty() {
            self.line("None");
            return;
        }
        // Temporarily set fn_return_ty to trigger Some() wrapping in emit_stmt for the last expr.
        let saved_return_ty = self.fn_return_ty.take();
        self.fn_return_ty = Some(crate::ast::Type::Optional(Box::new(crate::ast::Type::Named("__opt__".to_string()))));
        // Emit all but last normally, then last with Optional context.
        // We must run qualifier inference on the full slice first.
        self.infer_qualifiers(stmts);
        self.scan_atomic_promotions(stmts);
        self.validate_union_constraints(stmts);
        let non_defers: Vec<&Stmt> = stmts.iter().filter(|s| !matches!(s, Stmt::Defer(_))).collect();
        let last_idx = non_defers.len().saturating_sub(1);
        for (i, stmt) in non_defers.iter().enumerate() {
            if i < last_idx {
                // Non-last stmts: emit without the slice's Optional tail context, but with the
                // return type in force on entry — a `return (a, b)` there leaves the enclosing
                // function (a match arm in tail position of an `Option` function: `Some(..)`),
                // and an if-expression's own branches enter with `None` already.
                // Nor is a non-last statement the optional tail (`expected_optional`).
                let saved = std::mem::replace(&mut self.fn_return_ty, saved_return_ty.clone());
                let saved_opt = std::mem::replace(&mut self.expected_optional, false);
                self.emit_stmt(stmt, false);
                self.expected_optional = saved_opt;
                self.fn_return_ty = saved;
            } else {
                // Last stmt: emit with Optional context so nil→None, T→Some(T).
                match stmt {
                    Stmt::Expr(e) if matches!(&e.kind, ExprKind::Nil) => {
                        self.fn_return_ty = saved_return_ty.clone();
                        self.line("None");
                        self.fn_return_ty = Some(crate::ast::Type::Optional(Box::new(crate::ast::Type::Named("__opt__".to_string()))));
                    }
                    _ => {
                        self.emit_stmt(stmt, true);
                    }
                }
            }
        }
        self.fn_return_ty = saved_return_ty;
    }

    pub(crate) fn emit_body(&mut self, stmts: &[Stmt]) {
        if stmts.is_empty() { return; }
        let saved = self.nil_tested_vars.clone();
        let mut vars = saved.clone();
        self.collect_nil_tested_vars(stmts, &mut vars);
        self.nil_tested_vars = vars;
        self.emit_body_inner(stmts);
        self.nil_tested_vars = saved;
    }

    fn emit_body_inner(&mut self, stmts: &[Stmt]) {
        // Priority 5: use-site qualifier inference — runs before size-based decisions, all modes.
        self.infer_qualifiers(stmts);
        self.scan_atomic_promotions(stmts);
        // After inference: validate union constraints (both caller-side and body-side).
        self.validate_union_constraints(stmts);
        // Collect defer bodies (preserve order; will emit LIFO at end).
        let defers: Vec<&[Stmt]> = stmts.iter().filter_map(|s| {
            if let Stmt::Defer(d) = s { Some(d.as_slice()) } else { None }
        }).collect();
        let non_defers: Vec<&Stmt> = stmts.iter().filter(|s| !matches!(s, Stmt::Defer(_))).collect();

        if defers.is_empty() {
            let last_idx = non_defers.len().saturating_sub(1);
            for (i, stmt) in non_defers.iter().enumerate() {
                self.emit_stmt(stmt, i == last_idx);
            }
            // For throws functions whose last statement is NOT an expression (e.g. a for loop),
            // add implicit `Ok(())` so the function satisfies `Result<(), E>`.
            // Skip when suppress_ok_wrap is set — we're emitting a branch of an if/match expression,
            // not a function body, so the last value is already correct without a sentinel.
            // `try_stream!` bodies end by simply finishing the stream: no `Ok(())` / sentinel.
            if self.in_throws && !self.suppress_ok_wrap && !self.in_try_stream {
                let last_stmt = non_defers.last();
                let needs_ok = match last_stmt {
                    Some(Stmt::Expr(_)) | Some(Stmt::Return(_)) | Some(Stmt::Throw(_)) => false,
                    // A complete if/else or match covers all paths — no unreachable!() needed.
                    Some(Stmt::If(s)) if s.else_body.is_some() => false,
                    Some(Stmt::Match(_)) => false,
                    _ => true,
                };
                if needs_ok {
                    if self.fn_declared_void {
                        self.line("Ok(())");
                    } else {
                        self.line("unreachable!()");
                    }
                }
            }
            return;
        }

        // With defers: wrap non-defer body in an immediately-invoked closure so that
        // early returns (guard, explicit return, throw) are all captured. Then run defers LIFO.
        //
        // Special case: function with only defers (no non-defer body) — emit defers and return.
        if non_defers.is_empty() {
            for defer_body in defers.iter().rev() {
                for ds in *defer_body {
                    self.emit_stmt(ds, false);
                }
            }
            return;
        }

        // Determine the return type annotation for the inner closure.
        // For throws functions: `Result<T, Box<dyn std::error::Error + Send + Sync>>`
        // For void functions: `()` — no `let __deferred_ret = ...` needed
        let fn_returns_void = self.fn_returns_void;
        let in_throws = self.in_throws;

        if fn_returns_void && !in_throws {
            // Void function: just emit body then defers (no capture needed).
            // Early returns in Boring void functions don't return a value.
            self.line("{");
            self.indent += 1;
            let last_idx = non_defers.len().saturating_sub(1);
            for (i, stmt) in non_defers.iter().enumerate() {
                self.emit_stmt(stmt, i == last_idx);
            }
            self.indent -= 1;
            self.line("}");
            for defer_body in defers.iter().rev() {
                for ds in *defer_body {
                    self.emit_stmt(ds, false);
                }
            }
            return;
        }

        // Non-void function with defers.
        //
        // If there are no early returns in the non-defer body (no `return`, `throw`,
        // or `guard`), we can emit the body inline — all body stmts first (non-tail),
        // then defers LIFO, then the last body statement as the tail (return value).
        // This avoids the closure-wrapper borrow issue where a var moved into the
        // closure is inaccessible to defer bodies that follow.
        let non_defer_stmts_owned: Vec<Stmt> =
            non_defers.iter().map(|s| (*s).clone()).collect();
        let has_early_return = body_has_early_return(&non_defer_stmts_owned);

        if !has_early_return {
            // Inline path: emit all but last stmt as non-tail, defers LIFO, then last as tail.
            let body_len = non_defers.len();
            for (i, stmt) in non_defers.iter().enumerate() {
                if i + 1 < body_len {
                    self.emit_stmt(stmt, false);
                }
                // The last stmt is emitted AFTER the defers (below).
            }
            // Defers in LIFO order
            for defer_body in defers.iter().rev() {
                for ds in *defer_body {
                    self.emit_stmt(ds, false);
                }
            }
            // Emit last stmt as tail (implicit return value).
            if let Some(last) = non_defers.last() {
                self.emit_stmt(last, true);
            }
            return;
        }

        // Non-void function with defers AND early returns: wrap body in closure
        // so that early returns are captured, then run defers after.
        let ret_ty = if in_throws {
            if let Some(ty) = &self.fn_return_ty {
                let inner = self.emit_type(ty);
                format!("Result<{}, Box<dyn std::error::Error + Send + Sync>>", inner)
            } else {
                "Result<(), Box<dyn std::error::Error + Send + Sync>>".into()
            }
        } else if let Some(ty) = &self.fn_return_ty {
            self.emit_type(ty)
        } else {
            "()".into()
        };

        self.line(&format!("let __deferred_ret = (|| -> {} {{", ret_ty));
        self.indent += 1;
        let last_idx = non_defers.len().saturating_sub(1);
        for (i, stmt) in non_defers.iter().enumerate() {
            self.emit_stmt(stmt, i == last_idx);
        }
        self.indent -= 1;
        self.line("})();");
        // Defers in LIFO order
        for defer_body in defers.iter().rev() {
            for ds in *defer_body {
                self.emit_stmt(ds, false);
            }
        }
        // Return the captured value
        self.line("__deferred_ret");
    }

    /// Emit loop body: all statements get semicolons (no implicit return).
    ///
    /// `known_local_vars` is saved and restored so that variables declared
    /// *inside* a block (if/for/while body) do not leak into the enclosing
    /// scope and incorrectly shadow implicit-self field references.
    pub(crate) fn emit_loop_body(&mut self, stmts: &[Stmt]) {
        // Save the outer set of known locals.  Any `let` emitted inside this
        // block will be inserted into known_local_vars; restoring the saved
        // snapshot on exit removes those inner-scope names from the outer view.
        let saved_locals = self.known_local_vars.clone();
        // Inside a Boring-backend ECS system: a `let` directly in this block bound to a
        // mutable `query single/first/any` fetch needs its component(s) written back to
        // `__world` before the block (an `if`/`while`/`for`/match-arm body — always
        // statement position, so appending more statements here is always safe) closes.
        // See `collect_ecs_fetch_writebacks`.
        let ecs_writebacks = if self.in_ecs_query && self.config.ecs_backend == EcsBackend::Boring {
            self.collect_ecs_fetch_writebacks(stmts)
        } else {
            Vec::new()
        };
        self.emit_ecs_ready_stmts(stmts, &ecs_writebacks);
        self.emit_ecs_fetch_writebacks(&ecs_writebacks);
        self.known_local_vars = saved_locals;
    }

    // ── Types ─────────────────────────────────────────────────────────────────

    /// Returns true when a binding declared `T'actor` should become `Arc<Mutex<T>>`.
    /// Extract the top-level `OwnerQual` from a `Type::Qualified`, if present.
    /// Returns a placeholder variant that matches nothing if the type is not qualified.
    pub(crate) fn unwrap_qual(ty: &Type) -> &OwnerQual {
        // `mut T'actor` etc. wraps the whole qualified type in `Type::Mut`
        // (docs/book.md) — strip it first, same as every other
        // qualifier-dispatch helper below. `mut` itself is never an `OwnerQual`.
        if let Type::Qualified(_, q) = ty.without_mut() { q } else { &OwnerQual::Inline }
    }

    /// Only applies to user-defined struct types (PascalCase names), not primitives or `string`.
    /// The `mutable` parameter is ignored — `T'actor` is always mutex regardless of let/var.
    pub(crate) fn is_mutex_binding(_mutable: bool, ty: &Type) -> bool {
        matches!(ty.without_mut(), Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask))
    }

    pub(crate) fn is_mutex_task_binding(_mutable: bool, ty: &Type) -> bool {
        matches!(ty.without_mut(), Type::Qualified(_, OwnerQual::ActorTask))
    }

    /// True if `enum_name` has at least one variant with a field declared `mut Type`
    /// (docs/book.md — an enum variant field can carry `mut` the same way a
    /// tuple slot or collection element can). Such an enum behaves like a struct for its
    /// own `def` methods: it gets a real `&mut self` receiver (see this file's
    /// `compute_fn_all_params`, `is_enum_self`) and its instances need `mut`/`var mut` to
    /// call a `def` method, exactly like a struct (see `emit_methods.rs`'s non-mut-binding
    /// diagnostic). Returns `false` for a plain struct name or an unknown type — this is
    /// enum-specific, not a general "has a mut field" query.
    pub(crate) fn enum_has_mut_field(&self, enum_name: &str) -> bool {
        let prefix = format!("{}::", enum_name);
        self.enum_variant_field_types.iter()
            .filter(|(k, _)| k.starts_with(prefix.as_str()))
            .any(|(_, fields)| fields.iter().any(|ty| ty.grants_mut()))
    }

    /// Resolves a local var's struct/enum type name for the non-mut-binding `def`-call
    /// diagnostic, same intent as the `.or_else` fallback in `emit_method_call_fallback` —
    /// but also needed by `try_emit_rwlock_method`/`try_emit_mutex_method`, whose receiver
    /// is `'guard`/`'actor`-qualified, not a bare struct/enum type. `var_struct_types` is
    /// only ever populated from a bare `TypeName(args)` constructor call
    /// (`emit_let.rs`'s `try_emit_qualified_let`) — an enum-variant constructor
    /// (`Holder::Value(...)`, parsed as a `Field` callee, not a bare `Var`) never reaches
    /// it, so an `'actor`/`'guard`-qualified enum local falls through to `var_types`
    /// instead, where the declared type is still qualifier-wrapped
    /// (`Type::Qualified(Named("Holder"), Actor)`) — one more unwrap than the plain
    /// `.without_mut()` idiom handles, hence this dedicated helper.
    pub(crate) fn resolve_receiver_type_name(&self, v: &str) -> String {
        self.local_struct(v).unwrap_or_else(|| {
            self.local_type(v).and_then(|t| {
                let inner = match t.without_mut() {
                    Type::Qualified(inner, _) => inner.without_mut(),
                    other => other,
                };
                if let Type::Named(n) = inner { Some(n.clone()) } else { None }
            }).unwrap_or_default()
        })
    }

    /// True if calling `method` on a `struct_name` receiver is known NOT to
    /// require content-mutation permission (a `req` method — `struct_req_methods`
    /// already includes `task req` methods, since it's populated from `!m.mutating`
    /// regardless of `m.task`). Checks the struct's own body first
    /// (`struct_req_methods`); if the method isn't there at all, it may be an
    /// un-overridden trait default dispatched through the trait's own Rust
    /// default impl (see `trait_default_mutating`'s doc) — check every trait the
    /// struct conforms to before giving up. Returns `false` (assume mutating —
    /// the conservative default) only when none of these positively say
    /// otherwise.
    ///
    /// Deliberately does NOT also treat `struct_task_methods` membership as
    /// exempt: that set tracks *inline* `task` methods declared in the struct
    /// body (mod.rs's `struct_task_methods.insert` loop), used elsewhere purely
    /// to disambiguate `'actor'task`/`'guard'task` qualifier inference. An
    /// inline `task` method that is mutating (explicit `task def`, or the
    /// shorthand `task R f(...):` which defaults to `def`) still compiles to a
    /// real `&mut self` (see `emit_fn_sig`'s `self_s` — only an *external*,
    /// qualifier-based `task T.method()` dispatched through `Arc<Self>` avoids
    /// `&mut self`), so it needs exactly the same caller-side `mut`-binding gate
    /// as a plain `def` method. Blanket-exempting every `struct_task_methods`
    /// entry here used to let a mutating inline `task` method be called on a
    /// plain, non-`mut` local without complaint, then fail at the generated-Rust
    /// stage with "cannot borrow as mutable" instead.
    pub(crate) fn method_is_req_or_task(&self, struct_name: &str, method: &str) -> bool {
        let key = format!("{}::{}", struct_name, method);
        if self.struct_req_methods.contains(&key) {
            return true;
        }
        if let Some(protocols) = self.struct_protocols.get(struct_name) {
            for trait_name in protocols {
                if let Some(defaults) = self.trait_default_mutating.get(trait_name) {
                    if let Some(&mutating) = defaults.get(method) {
                        return !mutating;
                    }
                }
            }
        }
        false
    }

    /// True if a bare `def`-method call directly on local/parameter `v` would
    /// be rejected as "not declared `mut`" by `emit_method_call_fallback`'s two
    /// non-mut-binding diagnostics (parameter case and plain-local case) — used
    /// to also gate one level down, `v.field.method()`/`v.field = x`, which
    /// needs `v` ITSELF to grant `mut`, not just `field`'s own type (see the
    /// call sites' doc comments; docs/book.md's "Known
    /// implementation bugs" — `let o = ...; o.d.bump()` used to succeed
    /// through a `var mut` field `d` with `o` itself a plain `let`).
    /// `'actor`/`'guard`-backed types gate mutation through the lock itself
    /// (handled by their own dedicated codegen paths), not through this flag,
    /// so they're excluded here exactly like both diagnostics already exclude
    /// them. Mirrors each branch's condition precisely; permissive (`false`)
    /// for anything neither branch can speak to confidently, matching their
    /// existing behavior — this never turns previously-silent code into a new
    /// false-positive error on its own.
    pub(crate) fn owner_var_denies_mut(&self, v: &str) -> bool {
        if v == "self" { return false; }
        if self.is_mutex_local(v) || self.var_mutex_task_types.contains(v)
            || self.is_rwlock_local(v) || self.var_rwlock_task_types.contains(v)
        {
            return false;
        }
        if self.fn_current_params.contains_key(v) {
            return !self.fn_current_params_mut.contains(v) || self.fn_current_params_rebind_only.contains(v);
        }
        self.known_local_vars.contains(v)
            && !self.content_mutable_local_vars.contains(v)
            && self.mut_checked_local_vars.contains(v)
    }

    /// Extract the inner `T` from a `T'actor` or `T'actor'task` mutex type.
    pub(crate) fn mutex_inner(ty: &Type) -> Option<&Type> {
        if let Type::Qualified(inner, OwnerQual::Actor | OwnerQual::ActorTask) = ty.without_mut() {
            Some(inner)
        } else {
            None
        }
    }

    /// Whether `e` is a plain field read (`st.name`, `self.slot`, implicit-self `slot`) of a struct field recorded in
    /// `fields` (one of the `struct_{mutex,mutex_task,rwlock,rwlock_task}_fields` key sets, covering
    /// explicit and inferred qualifiers). Such a read already yields the field's shared handle, so
    /// passing it into another struct's same-qualified field must clone the handle, not re-wrap it.
    pub(crate) fn expr_reads_qualified_field(&self, e: &Expr, fields: &std::collections::HashSet<String>) -> bool {
        match &e.kind {
            ExprKind::Field(base, field) => self.resolve_expr_struct_type(base)
                .is_some_and(|sn| fields.contains(&format!("{}::{}", sn, field))),
            // Implicit-self field (`name` inside a method of the declaring struct).
            ExprKind::Var(v) => !self.known_local_vars.contains(v.as_str())
                && self.self_type.as_deref()
                    .is_some_and(|sn| fields.contains(&format!("{}::{}", sn, v))),
            _ => false,
        }
    }

    /// True when `e` is a call to a free function whose declared return type is exactly
    /// `T'<qual>` — i.e. the call already yields a ready-made actor/guard handle, so a
    /// constructor argument for a matching qualified field must not wrap it again.
    pub(crate) fn call_returns_qualified(&self, e: &Expr, qual: OwnerQual) -> bool {
        if let ExprKind::Call(callee, _) = &e.kind {
            if let ExprKind::Var(fn_name) = &callee.kind {
                return matches!(
                    self.fn_return_types.get(fn_name.as_str()).map(|t| t.without_mut()),
                    Some(Type::Qualified(_, q)) if *q == qual
                );
            }
        }
        false
    }

    /// Whether an expression reads a struct field whose declared representation is a
    /// `BoringKernelArg<T>` on GPU targets.
    pub(crate) fn expr_is_gpu_resident_field(&self, e: &Expr) -> bool {
        let ExprKind::Field(base, field) = &e.kind else { return false };
        let Some(struct_name) = self.resolve_struct_name(base) else { return false };
        self.struct_fields.get(struct_name.as_str())
            .and_then(|fields| fields.iter().find(|(name, _)| name == field))
            .is_some_and(|(_, ty)| ty.without_mut().gpu_resident_qual().is_some())
    }

    pub(crate) fn struct_field_type_from_expr(&self, e: &Expr) -> Option<&Type> {
        let ExprKind::Field(base, field) = &e.kind else { return None };
        let struct_name = self.resolve_struct_name(base)?;
        self.struct_fields.get(struct_name.as_str())
            .and_then(|fields| fields.iter().find(|(name, _)| name == field))
            .map(|(_, ty)| ty)
    }

    pub(crate) fn is_atomic_binding(ty: &Type) -> bool {
        matches!(ty.without_mut(), Type::Qualified(_, OwnerQual::Atomic))
    }

    pub(crate) fn atomic_inner(ty: &Type) -> Option<&Type> {
        if let Type::Qualified(inner, OwnerQual::Atomic) = ty.without_mut() {
            Some(inner)
        } else {
            None
        }
    }

    /// Returns true if the program uses async actors (tokio::sync::Mutex/RwLock).
    /// When no task or stream functions exist, all actor access is synchronous and
    /// std::sync::Mutex is used instead, avoiding the need for async fn and .await.
    pub(crate) fn use_async_actors(&self) -> bool {
        matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi)
            && (!self.task_fns.is_empty() || !self.stream_fns.is_empty())
    }

    /// Wrap `inner_expr` in the appropriate actor constructor for the current threading mode.
    /// multi + async fns → `Arc::new(tokio::sync::Mutex::new(v))`, multi + no async → `Arc::new(Mutex::new(v))`,
    /// single → `Rc::new(RefCell::new(v))`.
    // ── 'actor (std::sync::Mutex) ─────────────────────────────────────────────
    pub(crate) fn emit_actor_new(&self, inner_expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("Arc::new(std::sync::Mutex::new({}))", inner_expr),
            crate::transpiler::ThreadingMode::Single => format!("Rc::new(RefCell::new({}))", inner_expr),
        }
    }

    fn emit_trait_or_inner_type(&self, inner: &Type) -> String {
        if let Type::Named(n) = inner {
            if self.trait_method_names.contains_key(n.as_str()) {
                return format!("dyn {}", normalize_type_name(n, self.use_rc_str()));
            }
        }
        self.emit_type(inner)
    }

    pub(crate) fn emit_actor_type(&self, inner: &Type) -> String {
        let inner_s = self.emit_trait_or_inner_type(inner);
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("Arc<std::sync::Mutex<{}>>", inner_s),
            crate::transpiler::ThreadingMode::Single => format!("Rc<RefCell<{}>>", inner_s),
        }
    }

    pub(crate) fn emit_mutex_type(&self, inner: &Type) -> String { self.emit_actor_type(inner) }

    /// actor read: `.lock().unwrap()` (multi), `.borrow()` (single).
    pub(crate) fn actor_read_access(&self, expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("{}.lock().unwrap()", expr),
            crate::transpiler::ThreadingMode::Single => format!("{}.borrow()", expr),
        }
    }

    /// actor write: `.lock().unwrap()` (multi), `.borrow_mut()` (single).
    pub(crate) fn actor_write_guard(&self, expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("{}.lock().unwrap()", expr),
            crate::transpiler::ThreadingMode::Single => format!("{}.borrow_mut()", expr),
        }
    }

    // ── 'actor'task / 'task (tokio::sync::Mutex) ─────────────────────────────

    pub(crate) fn emit_actor_task_new(&self, inner_expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("Arc::new(tokio::sync::Mutex::new({}))", inner_expr),
            crate::transpiler::ThreadingMode::Single => format!("Rc::new(RefCell::new({}))", inner_expr),
        }
    }

    pub(crate) fn emit_actor_task_type(&self, inner: &Type) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("Arc<tokio::sync::Mutex<{}>>", self.emit_type(inner)),
            crate::transpiler::ThreadingMode::Single => format!("Rc<RefCell<{}>>", self.emit_type(inner)),
        }
    }

    /// actor'task read: `.lock().await` (multi+async), `.lock().unwrap()` (multi+sync), `.borrow()` (single).
    pub(crate) fn actor_task_read_access(&self, expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi if self.in_async => format!("{}.lock().await", expr),
            crate::transpiler::ThreadingMode::Multi                  => format!("{}.lock().unwrap()", expr),
            crate::transpiler::ThreadingMode::Single                 => format!("{}.borrow()", expr),
        }
    }

    /// actor'task write: `.lock().await` (multi+async), `.lock().unwrap()` (multi+sync), `.borrow_mut()` (single).
    pub(crate) fn actor_task_write_guard(&self, expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi if self.in_async => format!("{}.lock().await", expr),
            crate::transpiler::ThreadingMode::Multi                  => format!("{}.lock().unwrap()", expr),
            crate::transpiler::ThreadingMode::Single                 => format!("{}.borrow_mut()", expr),
        }
    }

    // ── 'guard (std::sync::RwLock) ────────────────────────────────────────────

    pub(crate) fn emit_guard_new(&self, inner_expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("Arc::new(std::sync::RwLock::new({}))", inner_expr),
            crate::transpiler::ThreadingMode::Single => format!("Rc::new(RefCell::new({}))", inner_expr),
        }
    }

    pub(crate) fn emit_guard_type(&self, inner: &Type) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("Arc<std::sync::RwLock<{}>>", self.emit_type(inner)),
            crate::transpiler::ThreadingMode::Single => format!("Rc<RefCell<{}>>", self.emit_type(inner)),
        }
    }

    /// guard write: `.write().unwrap()` (multi), `.borrow_mut()` (single).
    pub(crate) fn guard_write_guard(&self, expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("{}.write().unwrap()", expr),
            crate::transpiler::ThreadingMode::Single => format!("{}.borrow_mut()", expr),
        }
    }

    /// guard read: `.read().unwrap()` (multi), `.borrow()` (single).
    pub(crate) fn guard_read_access(&self, expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("{}.read().unwrap()", expr),
            crate::transpiler::ThreadingMode::Single => format!("{}.borrow()", expr),
        }
    }

    // ── 'atomic (std::sync::atomic::AtomicX / Cell<X>) ───────────────────────

    /// The `std::sync::atomic` type name for an atomic-eligible scalar Boring type.
    /// `None` for anything else (float, struct, enum, collection, ...) — the checker
    /// (`check_atomic_compatibility`, src/checker/mod.rs) rejects those before a
    /// `'atomic`-qualified binding of that shape can ever reach codegen, so the `None`
    /// arm here is unreachable in a checked program; it exists only so this function
    /// stays total rather than panicking if ever called on unchecked/interpreter paths.
    /// `int128`/`uint128` are deliberately excluded — there is no `AtomicI128`/`AtomicU128`
    /// in stable `std::sync::atomic`.
    pub(crate) fn atomic_scalar_name(inner: &Type) -> Option<&'static str> {
        match inner {
            Type::Int    => Some("AtomicIsize"),
            Type::Uint   => Some("AtomicUsize"),
            Type::Bool   => Some("AtomicBool"),
            Type::Int8   => Some("AtomicI8"),
            Type::Int16  => Some("AtomicI16"),
            Type::Int32  => Some("AtomicI32"),
            Type::Int64  => Some("AtomicI64"),
            Type::Uint8  => Some("AtomicU8"),
            Type::Uint16 => Some("AtomicU16"),
            Type::Uint32 => Some("AtomicU32"),
            Type::Uint64 => Some("AtomicU64"),
            // Lowercase Boring keywords parse as `Type::Named` and are only resolved to
            // the variants above later — see `Type::is_atomic_eligible_scalar`'s doc.
            Type::Named(n) => match n.as_str() {
                "int" | "isize"  => Some("AtomicIsize"),
                "uint" | "usize" => Some("AtomicUsize"),
                "bool"           => Some("AtomicBool"),
                "int8" | "i8"    => Some("AtomicI8"),
                "int16" | "i16"  => Some("AtomicI16"),
                "int32" | "i32"  => Some("AtomicI32"),
                "int64" | "i64"  => Some("AtomicI64"),
                "uint8" | "u8"   => Some("AtomicU8"),
                "uint16" | "u16" => Some("AtomicU16"),
                "uint32" | "u32" => Some("AtomicU32"),
                "uint64" | "u64" => Some("AtomicU64"),
                _ => None,
            },
            _ => None,
        }
    }

    /// `T'atomic` → `Arc<std::sync::atomic::AtomicX>` (multi) / `Rc<std::cell::Cell<X>>`
    /// (single — no real concurrency single-threaded, so this collapses to the same
    /// lighter-weight `Cell<T>` precedent already used for `transient` fields, see
    /// `emit_struct.rs`'s `is_copy_type`-gated `Cell`/`RefCell` choice).
    pub(crate) fn emit_atomic_type(&self, inner: &Type) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi => match Self::atomic_scalar_name(inner) {
                Some(name) => format!("Arc<std::sync::atomic::{}>", name),
                None => format!("Arc<std::sync::Mutex<{}>>", self.emit_type(inner)), // unreachable — see doc above
            },
            crate::transpiler::ThreadingMode::Single => format!("Rc<std::cell::Cell<{}>>", self.emit_type(inner)),
        }
    }

    /// Construction expression for a fresh `'atomic` binding: `Arc::new(AtomicIsize::new(v))`
    /// (multi) / `Rc::new(Cell::new(v))` (single).
    pub(crate) fn emit_atomic_new(&self, inner: &Type, inner_expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi => match Self::atomic_scalar_name(inner) {
                Some(name) => format!("Arc::new(std::sync::atomic::{}::new({}))", name, inner_expr),
                None => format!("Arc::new(std::sync::Mutex::new({}))", inner_expr), // unreachable — see emit_atomic_type
            },
            crate::transpiler::ThreadingMode::Single => format!("Rc::new(std::cell::Cell::new({}))", inner_expr),
        }
    }

    /// atomic load: `.load(Ordering::SeqCst)` (multi), `.get()` (single).
    /// `SeqCst` is the fixed, conservative default ordering for this first version —
    /// see `docs/qualifiers.md`'s `'atomic` section; no ordering-tuning surface yet.
    pub(crate) fn atomic_load(&self, expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("{}.load(std::sync::atomic::Ordering::SeqCst)", expr),
            crate::transpiler::ThreadingMode::Single => format!("{}.get()", expr),
        }
    }

    /// atomic store: `.store(v, Ordering::SeqCst)` (multi), `.set(v)` (single).
    pub(crate) fn atomic_store(&self, expr: &str, val: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("{}.store({}, std::sync::atomic::Ordering::SeqCst)", expr, val),
            crate::transpiler::ThreadingMode::Single => format!("{}.set({})", expr, val),
        }
    }

    /// atomic fetch_add/fetch_sub: `.fetch_add(v, Ordering::SeqCst)` (multi) — no
    /// direct fetch_add on `Cell`, so single-thread reads-then-sets:
    /// `{ let __v = expr.get(); expr.set(__v + v); __v }` (matching `fetch_add`'s own
    /// "returns the previous value" semantics, for behavioral parity across threading modes).
    pub(crate) fn atomic_fetch_op(&self, expr: &str, op: &str, val: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi =>
                format!("{}.{}({}, std::sync::atomic::Ordering::SeqCst)", expr, op, val),
            crate::transpiler::ThreadingMode::Single => {
                let bin = match op { "fetch_add" => "+", "fetch_sub" => "-", _ => unreachable!("atomic_fetch_op: unsupported op {op}") };
                format!("{{ let __v = {expr}.get(); {expr}.set(__v {bin} ({val})); __v }}")
            }
        }
    }

    /// atomic swap: `.swap(v, Ordering::SeqCst)` (multi), `.replace(v)` (single).
    pub(crate) fn atomic_swap(&self, expr: &str, val: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("{}.swap({}, std::sync::atomic::Ordering::SeqCst)", expr, val),
            crate::transpiler::ThreadingMode::Single => format!("{}.replace({})", expr, val),
        }
    }

    // ── 'guard'task (tokio::sync::RwLock) ────────────────────────────────────

    pub(crate) fn emit_guard_task_new(&self, inner_expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("Arc::new(tokio::sync::RwLock::new({}))", inner_expr),
            crate::transpiler::ThreadingMode::Single => format!("Rc::new(RefCell::new({}))", inner_expr),
        }
    }

    pub(crate) fn emit_guard_task_type(&self, inner: &Type) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("Arc<tokio::sync::RwLock<{}>>", self.emit_type(inner)),
            crate::transpiler::ThreadingMode::Single => format!("Rc<RefCell<{}>>", self.emit_type(inner)),
        }
    }

    /// guard'task write: `.write().await` (multi+async), `.write().unwrap()` (multi+sync), `.borrow_mut()` (single).
    pub(crate) fn guard_task_write_guard(&self, expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi if self.in_async => format!("{}.write().await", expr),
            crate::transpiler::ThreadingMode::Multi                  => format!("{}.write().unwrap()", expr),
            crate::transpiler::ThreadingMode::Single                 => format!("{}.borrow_mut()", expr),
        }
    }

    /// guard'task read: `.read().await` (multi+async), `.read().unwrap()` (multi+sync), `.borrow()` (single).
    pub(crate) fn guard_task_read_access(&self, expr: &str) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi if self.in_async => format!("{}.read().await", expr),
            crate::transpiler::ThreadingMode::Multi                  => format!("{}.read().unwrap()", expr),
            crate::transpiler::ThreadingMode::Single                 => format!("{}.borrow()", expr),
        }
    }

    // ── Dispatch helpers: var / field ─────────────────────────────────────────
    // These check the tracking sets and route to the right access variant.

    /// Read access for a local/param variable that may be `'actor` or `'actor'task`.
    pub(crate) fn mutex_var_read(&self, var: &str, expr: &str) -> String {
        if self.var_mutex_task_types.contains(var) {
            self.actor_task_read_access(expr)
        } else {
            self.actor_read_access(expr)
        }
    }

    /// Write access for a local/param variable that may be `'actor` or `'actor'task`.
    pub(crate) fn mutex_var_write(&self, var: &str, expr: &str) -> String {
        if self.var_mutex_task_types.contains(var) {
            self.actor_task_write_guard(expr)
        } else {
            self.actor_write_guard(expr)
        }
    }

    /// Write access for a struct field; key = "StructName::field_name".
    pub(crate) fn mutex_field_write(&self, key: &str, expr: &str) -> String {
        if self.struct_mutex_task_fields.contains(key) {
            self.actor_task_write_guard(expr)
        } else {
            self.actor_write_guard(expr)
        }
    }

    /// Read access for a struct field; key = "StructName::field_name".
    pub(crate) fn mutex_field_read(&self, key: &str, expr: &str) -> String {
        if self.struct_mutex_task_fields.contains(key) {
            self.actor_task_read_access(expr)
        } else {
            self.actor_read_access(expr)
        }
    }

    /// Write access for a guard (rwlock) struct field.
    pub(crate) fn rwlock_field_write(&self, key: &str, expr: &str) -> String {
        if self.struct_rwlock_task_fields.contains(key) {
            self.guard_task_write_guard(expr)
        } else {
            self.guard_write_guard(expr)
        }
    }

    /// Read access for a guard (rwlock) struct field.
    pub(crate) fn rwlock_field_read(&self, key: &str, expr: &str) -> String {
        if self.struct_rwlock_task_fields.contains(key) {
            self.guard_task_read_access(expr)
        } else {
            self.guard_read_access(expr)
        }
    }

    /// Emit the managed-mode actor type for anonymous T/T':
    /// multi → `Arc<std::sync::Mutex<T>>` (sync-compatible, no async needed in managed mode),
    /// single → `RefCell<T>` (local interior mutability — not shared, no Rc needed).
    pub(crate) fn emit_managed_actor(&self, inner: &Type) -> String {
        match self.config.threading {
            crate::transpiler::ThreadingMode::Multi  => format!("Arc<std::sync::Mutex<{}>>", self.emit_type(inner)),
            crate::transpiler::ThreadingMode::Single => format!("RefCell<{}>", self.emit_type(inner)),
        }
    }

    /// Returns true when a binding declared `T'guard` or `T'guard'task` should become `Arc<RwLock<T>>`.
    pub(crate) fn is_rwlock_binding(_mutable: bool, ty: &Type) -> bool {
        matches!(ty.without_mut(), Type::Qualified(_, OwnerQual::Guard | OwnerQual::GuardTask))
    }

    pub(crate) fn is_rwlock_task_binding(_mutable: bool, ty: &Type) -> bool {
        matches!(ty.without_mut(), Type::Qualified(_, OwnerQual::GuardTask))
    }

    /// Extract the inner `T` from a `T'guard` or `T'guard'task` rwlock type.
    pub(crate) fn rwlock_inner(ty: &Type) -> Option<&Type> {
        if let Type::Qualified(inner, OwnerQual::Guard | OwnerQual::GuardTask) = ty.without_mut() {
            Some(inner)
        } else {
            None
        }
    }

    /// If `ty` is `T'shared`, `T'actor`, or `T'guard`, return the name of the inner named type.
    /// Used by `pre_scan` to populate `arc_qualified_types`.
    pub(crate) fn arc_inner_type_name(ty: &Type) -> Option<&str> {
        match ty.without_mut() {
            Type::Qualified(inner, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask) => {
                if let Type::Named(n) = inner.as_ref() { Some(n.as_str()) } else { None }
            }
            _ => None,
        }
    }

    /// Walks a function/method body collecting `arc_qualified_types` from every local
    /// `let`/`var` binding's type annotation (`let Worker'shared w = ...`), recursing
    /// into every nested-block statement kind. Struct fields and function/method
    /// *parameters* were already scanned by their own dedicated loops in `pre_scan`
    /// (and `pre_scan_ext_item`) — this covers the gap that left a *local* binding's
    /// `'shared`/`'actor`/`'guard` qualifier invisible to the `task fn` "requires an
    /// arc-qualified binding somewhere in the program" validation (`emit_param`, just
    /// above), which otherwise only ever sees struct-field/param declarations. A real
    /// program can (and the motivating case, examples/hello.br's `Worker`, does) only
    /// ever arc-qualify a type via a local `let`/`var` inside a function body, never
    /// as a field or param type — that case reported a false "no arc-qualified binding
    /// found" error even though `let Worker'shared w = Worker(...)` is right there.
    pub(crate) fn collect_arc_qualified_lets_stmts(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            self.collect_arc_qualified_lets_stmt(stmt);
        }
    }

    fn collect_arc_qualified_lets_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(s) => {
                if let Some(ty) = &s.ty {
                    if let Some(n) = Self::arc_inner_type_name(ty) {
                        self.arc_qualified_types.insert(n.to_string());
                    }
                }
            }
            Stmt::If(s) => {
                for (_, body) in &s.branches { self.collect_arc_qualified_lets_stmts(body); }
                if let Some(b) = &s.else_body { self.collect_arc_qualified_lets_stmts(b); }
            }
            Stmt::IfLet(s) => {
                self.collect_arc_qualified_lets_stmts(&s.then_body);
                for branch in &s.elif_branches { self.collect_arc_qualified_lets_stmts(&branch.body); }
                if let Some(b) = &s.else_body { self.collect_arc_qualified_lets_stmts(b); }
            }
            Stmt::Match(s) => {
                for arm in &s.arms {
                    match &arm.body {
                        MatchBody::Block(b) => self.collect_arc_qualified_lets_stmts(b),
                        MatchBody::Expr(_) => {}
                    }
                }
            }
            Stmt::While(s) => self.collect_arc_qualified_lets_stmts(&s.body),
            Stmt::WhileLet(s) => self.collect_arc_qualified_lets_stmts(&s.body),
            Stmt::DoWhile(s) => self.collect_arc_qualified_lets_stmts(&s.body),
            Stmt::Loop(s) => self.collect_arc_qualified_lets_stmts(&s.body),
            Stmt::For(s) => self.collect_arc_qualified_lets_stmts(&s.body),
            Stmt::With(s) => self.collect_arc_qualified_lets_stmts(&s.body),
            Stmt::Try(s) => {
                self.collect_arc_qualified_lets_stmts(&s.body);
                for c in &s.catch_clauses { self.collect_arc_qualified_lets_stmts(&c.body); }
            }
            Stmt::Guard(s) => self.collect_arc_qualified_lets_stmts(&s.else_body),
            Stmt::Defer(body) => self.collect_arc_qualified_lets_stmts(body),
            _ => {}
        }
    }

    /// True when reading the struct field `expr` (an `ExprKind::Field`) by value must clone it:
    /// its declared type is a non-`Copy` value type that is `Clone` — a string, built-in
    /// collection, user struct/enum, or an optional of one. Anything not positively known
    /// (trait objects, closures, channels, type parameters, ...) is left as a plain read.
    pub(crate) fn field_read_needs_clone(&self, expr: &Expr) -> bool {
        fn needs(t: &Transpiler, ty: &Type) -> bool {
            // Holds a trait object → not `Clone`; a read can only move/borrow it.
            if t.type_holds_dyn(ty, false, &mut vec![]) { return false; }
            match ty.without_mut() {
                Type::Str | Type::Array(_) | Type::ArrayN(..) | Type::Dict(..) | Type::Set(_) | Type::Tuple(_) => true,
                Type::Named(n) => n == "string"
                    || t.struct_fields.contains_key(n.as_str())
                    || t.all_enum_types.contains(n.as_str()),
                // A one-letter user struct/enum name (`V`) parses as a type param; it is still a
                // concrete declared type when the program declares it.
                Type::TypeParam(n) => t.struct_fields.contains_key(n.as_str())
                    || t.all_enum_types.contains(n.as_str()),
                Type::Optional(inner) => needs(t, inner),
                // `Rc`/`Arc`: an owned read is a (cheap) pointer clone, never a move out of the struct.
                Type::Qualified(_, OwnerQual::Shared) => true,
                // Host-side GPU buffer (`[float32]'kernel'unified` → `BoringKernelArg<f32>`): not
                // `Copy`, but `Clone` (a cheap handle/Vec clone) — a by-value read must clone like
                // the plain array it wraps, else it moves out of the struct (E0507/E0382).
                Type::Qualified(inner, OwnerQual::GpuUnified | OwnerQual::GpuGlobal
                    | OwnerQual::GpuActorGlobal | OwnerQual::GpuActorUnified) => needs(t, inner),
                _ => false,
            }
        }
        self.resolve_expr_type(expr).is_some_and(|ty| needs(self, &ty))
    }

    /// `code` is an owned-context read of the field `expr` straight out of a lock guard
    /// (`x.lock().unwrap().field`). A non-`Copy` value cannot be moved out of a guard (E0507), so
    /// when the field's type is positively `Clone` (`type_is_known_clone`) the read is cloned,
    /// matching the by-value read of a plain struct local. Anything else is left unchanged.
    pub(crate) fn clone_out_of_guard_read(&self, expr: &Expr, code: String) -> String {
        if code.ends_with(".clone()") { return code; }
        match self.guarded_field_type(expr) {
            Some(ty) if !Self::is_copy_type(&ty) && self.type_is_known_clone(&ty) => format!("{}.clone()", code),
            _ => code,
        }
    }

    /// Returns true if the Boring type maps to a `Copy` Rust type.
    /// Determines whether a `transient` field should use `Cell<T>` (Copy) or `RefCell<T>` (!Copy).
    pub(crate) fn is_copy_type(ty: &Type) -> bool {
        match ty {
            Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64 | Type::Bool | Type::Nil | Type::Void => true,
            Type::Fixed(_) => true,
            Type::Named(n) if crate::fixed::FixedFmt::from_name(n).is_some() => true,
            Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128 => true,
            // Lowercase aliases: `int`, `float`, `bool`, `uint` parse as Named in the user source.
            // `f32`/`f64` are included here too — a pre-existing gap (this list covered
            // every fixed-width int alias but not the float ones) closed alongside
            // adding float32/float64 (docs/float-width-types.md).
            Type::Named(n) => matches!(n.as_str(),
                "int" | "uint" | "uint8" | "float" | "float16" | "float32" | "float64" | "bool"
                | "int8" | "int16" | "int32" | "int64" | "int128"
                | "uint16" | "uint32" | "uint64" | "uint128"
                | "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
                | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "f32" | "f64"),
            Type::Optional(inner) => Self::is_copy_type(inner),
            Type::Mut(inner) => Self::is_copy_type(inner),
            _ => false,
        }
    }

    /// Like `emit_type` but for stream item types: string/str map to `String` (owned),
    /// not Arc<str>/<&str>, since stream items are yielded as owned values.
    pub(crate) fn emit_stream_item_type(&self, ty: &Type) -> String {
        self.emit_type(ty)
    }

    /// Body of `emit_type`'s `Type::Named` arm, factored out so the `'owned`/`'new`
    /// qualified-type recursion below (`Type::Qualified(Type::Named(n), Owned)`) can
    /// call it directly with `suppress_size_box: true` — that recursion already
    /// committed to `Box<T>` from the qualifier itself, so re-running Priority 6 on
    /// `n` here (the normal `emit_type` path, `suppress_size_box: false`) would
    /// double-box an oversized `T` as `Box<Box<T>>`. See the call site's comment.
    fn emit_named_type(&self, n: &str, suppress_size_box: bool) -> String {
        // Const-encoded type arg `"$N:usize"` → emit just the name `N` at use sites.
        if let Some(rest) = n.strip_prefix('$') {
            if let Some((name, _)) = rest.split_once(':') {
                return name.to_string();
            }
        }
        // Expand function type aliases (e.g. `use Pure as req int(int)`) inline.
        if let Some(fn_ty) = self.fn_type_aliases.get(n) {
            return self.emit_type(&fn_ty.clone());
        }
        // Inside a trait impl block, associated type names must be qualified as `Self::Name`
        // in return types / parameter types (bare names are not in scope in Rust impl blocks).
        if self.current_trait_assoc_names.contains(n) {
            return format!("Self::{}", n);
        }
        // Priority 4: `dyn Trait` positions — auto-box when T is a known trait name.
        // Params use `impl Trait` (handled in emit_param before calling emit_type).
        // Function return types use `impl Trait` (handled in emit_fn before calling emit_type).
        // All other positions (struct fields, collections, etc.) → Box<dyn Trait>.
        if self.trait_method_names.contains_key(n) {
            return format!("Box<dyn {}>", normalize_type_name(n, self.use_rc_str()));
        }
        // Priority 6: size-based auto-boxing (strict mode only).
        // If the type exceeds inline_auto_bytes, silently promote to Box<T>.
        if !suppress_size_box && self.config.mode == crate::transpiler::TranspileMode::Strict {
            if let Some(&size) = self.type_sizes.get(n) {
                if size > self.config.inline_auto_bytes {
                    return format!("Box<{}>", normalize_type_name(n, self.use_rc_str()));
                }
            }
        }
        normalize_type_name(n, self.use_rc_str())
    }

    pub(crate) fn emit_type(&self, ty: &Type) -> String {
        match ty {
            Type::Int   => "isize".into(),
            Type::Uint  => "usize".into(),
            Type::Uint8 => "u8".into(),
            Type::Int8   => "i8".into(),
            Type::Int16  => "i16".into(),
            Type::Int32  => "i32".into(),
            Type::Int64  => "i64".into(),
            Type::Int128 => "i128".into(),
            Type::Uint16 => "u16".into(),
            Type::Uint32 => "u32".into(),
            Type::Uint64 => "u64".into(),
            Type::Uint128 => "u128".into(),
            Type::Float16 => "half::f16".into(),
            Type::Fixed(fmt) => fmt.rust_name(),
            Type::Float32 => "f32".into(),
            Type::Float64 => "f64".into(),
            Type::Str   => if self.use_rc_str() { "Rc<str>".into() } else { "Arc<str>".into() },
            Type::Bool  => "bool".into(),
            Type::Nil | Type::Void => "()".into(),
            Type::Never => "!".into(),
            Type::Named(n) => {
                // A dual sync/async stdlib type (`TcpListener`/`TcpStream`/...) used as a plain
                // declared type (a parameter, a local's annotation, ...) inside an async function
                // must resolve to its tokio form here too, not just at a `.bind()`/`.accept()`
                // call site (see `tokio_async_module_for`'s doc comment and
                // `TOKIO_ASYNC_STATIC_TYPE`/`TOKIO_ASYNC_METHODS` in emit_methods.rs) — otherwise
                // a function like `def serve_conn(mut TcpStream sock)` declares a `std::net::
                // TcpStream` parameter while every caller (inside a `task:`-using async fn) passes
                // the tokio one, a real E0308 confirmed via boring-llm's ROCm-target server.
                if self.in_async {
                    if let Some(module) = Self::tokio_async_module_for(n) {
                        return format!("{module}::{n}");
                    }
                }
                self.emit_named_type(n, false)
            }
            Type::TypeParam(n) => n.clone(),
            Type::Optional(inner) => format!("Option<{}>", self.emit_type(inner)),
            Type::Array(inner)    => format!("Vec<{}>", self.emit_type(inner)),
            Type::ArrayN(inner, n) => format!("[{}; {}]", self.emit_type(inner), n),
            Type::ArrayNExpr(inner, _) => format!("[{}; _]", self.emit_type(inner)), // resolved during monomorphisation
            // Always a flat contiguous buffer at runtime, fixed or dynamic shape alike
            // (see docs/array-multidim-proposal.md) — Vec<T> is correct here regardless
            // of whether the labeled-array desugar pass already ran on this field.
            Type::LabeledArray(inner, _) => format!("Vec<{}>", self.emit_type(inner)),
            Type::ConstInt(n) => n.to_string(),
            Type::Dict(k, v)      => format!("HashMap<{}, {}>", self.emit_type(k), self.emit_type(v)),
            Type::Set(inner)      => format!("HashSet<{}>", self.emit_type(inner)),
            Type::Tuple(elems)    => format!("({})", elems.iter().map(|t| self.emit_type(t)).collect::<Vec<_>>().join(", ")),
            // Index<CollectionType> — opaque collection index; maps to Option<natural-index-type>:
            //   Index<[T]>     → Option<usize>  (array position)
            //   Index<{K:V}>   → Option<K>      (dict key)
            //   Index<{T}>     → Option<usize>  (set position)
            // The Option wrapper is correct because firstIndex()/nextIndex() return nil when exhausted.
            Type::Generic(name, args) if name == "Index" => {
                match args.first() {
                    Some(Type::Dict(k, _)) => format!("Option<{}>", self.emit_type(k)),
                    _ => "Option<usize>".into(),  // array and set both use positional usize
                }
            }
            Type::Generic(name, args) => format!("{}<{}>", name, args.iter().map(|t| self.emit_type(t)).collect::<Vec<_>>().join(", ")),
            Type::QualArg(_) => "compile_error!(\"unresolved qualifier argument\")".into(),
            Type::SelfAssoc(name) => format!("Self::{}", name),
            // `LinkedList.Index` → resolved concrete type if known, else `LinkedList::Index`.
            // For generic bases `Tree<T>.Node` we use only the base type name for the lookup.
            Type::AssocOf(base, assoc) => {
                let base_name = match base.as_ref() {
                    Type::Named(n)      => n.clone(),
                    Type::Generic(n, _) => n.clone(),
                    _ => return self.emit_type(base),
                };
                // Resolve to the concrete type if available (avoids inherent-assoc-type issues).
                if let Some(assoc_map) = self.struct_assoc_types.get(&base_name) {
                    if let Some(concrete) = assoc_map.get(assoc.as_str()) {
                        return self.emit_type(&concrete.clone());
                    }
                }
                // Fallback: emit `StructName::AssocName` (valid when defined in a trait impl).
                format!("{}::{}", normalize_type_name(&base_name, self.use_rc_str()), assoc)
            }
            Type::Impl(inner) => {
                // `impl Trait` — emit the trait name directly (not Box<dyn Trait>).
                let inner_s = match inner.as_ref() {
                    Type::Named(n) => normalize_type_name(n, self.use_rc_str()),
                    other => self.emit_type(other),
                };
                format!("impl {}", inner_s)
            }
            Type::Dyn(inner) => format!("Box<dyn {}>", self.emit_type(inner)),
            Type::Fn(ret, params, throws, task, req) => {
                let ps = params.iter().map(|t| self.emit_type(t)).collect::<Vec<_>>().join(", ");
                let base = ret.as_ref().map(|r| self.emit_type(r)).unwrap_or_else(|| "()".into());
                let r = if *throws { format!("Result<{}, Box<dyn std::error::Error + Send + Sync>>", base) } else { base };
                // For task (async) closures, use `impl Future<Output=T>` in the closure return.
                // This requires the function to declare a generic Fut type parameter.
                // See emit_fn which adds <Fut: Future<Output=T>> when has_task_fn_param.
                let r = if *task {
                    // Use a generic type parameter for the future (avoids RPITIT restriction).
                    // The type parameter name is derived from the return type to avoid conflicts.
                    "__BoringFut__".to_string()
                } else { r };
                // `req` → pure closure (Fn), default → mutating (FnMut)
                let trait_name = if *req { "Fn" } else { "FnMut" };
                format!("impl {}({}) -> {}", trait_name, ps, r)
            }
            Type::Qualified(inner, qual) => match qual {
                OwnerQual::Owned | OwnerQual::Inline => {
                    // Managed mode: T'owned → Arc<Mutex<T>> (multi) or RefCell<T> (single).
                    // Strict mode: Owned = Box<T>, Inline = T (default).
                    // A trait object is `Box<dyn Trait>` in every mode (handled just below).
                    if matches!(qual, OwnerQual::Owned) && self.config.mode == crate::transpiler::TranspileMode::Managed
                        && !matches!(inner.as_ref(), Type::Named(n) if self.unit_enums.contains(n.as_str())
                            || self.trait_method_names.contains_key(n.as_str()))
                    {
                        self.emit_managed_actor(inner)
                    } else if matches!(qual, OwnerQual::Owned) {
                        // A trait name inner already renders as `Box<dyn Trait>` on its own
                        // (Priority 4 in `emit_named_type`) — `'owned` on a trait type is
                        // that exact same representation, not an extra layer of boxing, so
                        // return it directly instead of falling into the `Box<{}>` wrap below
                        // (which would otherwise produce `Box<Box<dyn Trait>>`, confirmed via
                        // a real `cargo build` on `Trait'owned` — see docs/book.md §33's
                        // `'owned` transient-dependency case).
                        if let Type::Named(n) = inner.as_ref() {
                            if self.trait_method_names.contains_key(n.as_str()) {
                                return format!("Box<dyn {}>", normalize_type_name(n, self.use_rc_str()));
                            }
                        }
                        // For a bare Named inner, go through `emit_named_type` with size-based
                        // auto-boxing suppressed: this qualifier already committed to `Box<T>`,
                        // so recursing through the ordinary `emit_type` path (which re-checks
                        // Priority 6 on `inner` itself) would double-box an oversized `T` as
                        // `Box<Box<T>>` — confirmed via a real `cargo build` on `T'owned` over
                        // a >256-byte struct. Still routes through `emit_named_type` (not a bare
                        // `normalize_type_name`, unlike the `'inline` arm below) so a
                        // `$`-const/type-alias inner still gets its ordinary treatment.
                        let inner_s = match inner.as_ref() {
                            Type::Named(n) => self.emit_named_type(n, true),
                            _ => self.emit_type(inner),
                        };
                        format!("Box<{}>", inner_s)
                    } else {
                        // T'inline: explicit inline — skip auto-boxing even if size > threshold.
                        match inner.as_ref() {
                            Type::Named(n) => normalize_type_name(n, self.use_rc_str()),
                            _ => self.emit_type(inner),
                        }
                    }
                }
                // T'shared — threading-aware: Arc<T> (multi) or Rc<T> (single).
                OwnerQual::Shared => {
                    // For T'shared where T is a trait: Arc<dyn Trait> / Rc<dyn Trait>.
                    // Use normalize_type_name (not emit_type) to avoid double-boxing.
                    let dyn_s = if let Type::Named(n) = inner.as_ref() {
                        if self.trait_method_names.contains_key(n.as_str()) {
                            format!("dyn {}", normalize_type_name(n, self.use_rc_str()))
                        } else {
                            self.emit_type(inner)
                        }
                    } else {
                        self.emit_type(inner)
                    };
                    match self.config.threading {
                        crate::transpiler::ThreadingMode::Single => format!("Rc<{}>", dyn_s),
                        crate::transpiler::ThreadingMode::Multi  => format!("Arc<{}>", dyn_s),
                    }
                }
                OwnerQual::Actor     => self.emit_actor_type(inner),
                OwnerQual::ActorTask => self.emit_actor_task_type(inner),
                OwnerQual::Guard     => self.emit_guard_type(inner),
                OwnerQual::GuardTask => self.emit_guard_task_type(inner),
                OwnerQual::Atomic    => self.emit_atomic_type(inner),
                OwnerQual::Weak    => {
                    match inner.as_ref() {
                        Type::Qualified(base, OwnerQual::Shared) =>
                            match self.config.threading {
                                crate::transpiler::ThreadingMode::Single => format!("Weak<{}>", self.emit_type(base)),
                                crate::transpiler::ThreadingMode::Multi  => format!("std::sync::Weak<{}>", self.emit_type(base)),
                            },
                        Type::Qualified(base, OwnerQual::Actor) =>
                            match self.config.threading {
                                crate::transpiler::ThreadingMode::Single => format!("Weak<RefCell<{}>>", self.emit_type(base)),
                                crate::transpiler::ThreadingMode::Multi  => format!("std::sync::Weak<std::sync::Mutex<{}>>", self.emit_type(base)),
                            },
                        Type::Qualified(base, OwnerQual::ActorTask) =>
                            match self.config.threading {
                                crate::transpiler::ThreadingMode::Single => format!("Weak<RefCell<{}>>", self.emit_type(base)),
                                crate::transpiler::ThreadingMode::Multi  => format!("std::sync::Weak<tokio::sync::Mutex<{}>>", self.emit_type(base)),
                            },
                        Type::Qualified(base, OwnerQual::Guard) =>
                            match self.config.threading {
                                crate::transpiler::ThreadingMode::Single => format!("Weak<RefCell<{}>>", self.emit_type(base)),
                                crate::transpiler::ThreadingMode::Multi  => format!("std::sync::Weak<std::sync::RwLock<{}>>", self.emit_type(base)),
                            },
                        Type::Qualified(base, OwnerQual::GuardTask) =>
                            match self.config.threading {
                                crate::transpiler::ThreadingMode::Single => format!("Weak<RefCell<{}>>", self.emit_type(base)),
                                crate::transpiler::ThreadingMode::Multi  => format!("std::sync::Weak<tokio::sync::RwLock<{}>>", self.emit_type(base)),
                            },
                        _ => format!("Weak<{}>", self.emit_type(inner)),
                    }
                }
                OwnerQual::Borrow  => {
                    if matches!(**inner, Type::Str)
                    || matches!(**inner, Type::Named(ref n) if n == "str" || n == "String")
                    { "&str".into() }
                    else {
                        // For a bare Named inner, suppress size-based auto-boxing (Priority 6):
                        // this qualifier already committed to a plain borrow (`&T`), so recursing
                        // through the ordinary `emit_type` path (which re-checks Priority 6 on
                        // `inner` itself) would render `&Box<T>` for an oversized `T` while call
                        // sites still pass a plain `&T` — confirmed via a real `cargo build` on a
                        // bare oversized-struct param with no other usage signal (auto-ref-inferred
                        // to `Borrow`). Same double-application-of-Priority-6 class of bug already
                        // fixed for `OwnerQual::Owned` above; mirrors that fix. A non-`Named` inner
                        // (e.g. already `Qualified(_, Owned)` from an explicit `T'owned` that's also
                        // borrowed) still goes through the ordinary `self.emit_type(inner)` path
                        // below, unaffected — that recursion resolves its own qualifier correctly.
                        // A bare trait name is dynamic dispatch: a borrow of it is `&dyn Trait`,
                        // not `&Box<dyn Trait>` — a fresh value (`&Four {}`) unsizes to it with
                        // no `Box`, and a forwarded borrow is a plain reference copy
                        // (docs/qualifiers.md "Design: borrow inference for bare-trait parameters").
                        if let Type::Named(n) = inner.as_ref() {
                            if self.trait_method_names.contains_key(n.as_str()) {
                                return format!("&dyn {}", normalize_type_name(n, self.use_rc_str()));
                            }
                        }
                        let inner_s = match inner.as_ref() {
                            Type::Named(n) => self.emit_named_type(n, true),
                            _ => self.emit_type(inner),
                        };
                        format!("&{}", inner_s)
                    }
                }
                OwnerQual::BorrowMut    => {
                    if let Type::Named(n) = inner.as_ref() {
                        if self.trait_method_names.contains_key(n.as_str()) {
                            return format!("&mut dyn {}", normalize_type_name(n, self.use_rc_str()));
                        }
                    }
                    let inner_s = match inner.as_ref() {
                        Type::Named(n) => self.emit_named_type(n, true),
                        _ => self.emit_type(inner),
                    };
                    format!("&mut {}", inner_s)
                }
                OwnerQual::BorrowOwned  => format!("&Box<{}>",  self.emit_type(inner)),
                OwnerQual::BorrowOption    => format!("&Option<{}>",     self.emit_type(inner)),
                OwnerQual::BorrowOptionMut => format!("&mut Option<{}>", self.emit_type(inner)),
                OwnerQual::BorrowWeak   => format!("&Weak<{}>", self.emit_type(inner)),
                OwnerQual::BorrowShared => match self.config.threading {
                    crate::transpiler::ThreadingMode::Single => format!("&Rc<{}>",  self.emit_type(inner)),
                    crate::transpiler::ThreadingMode::Multi  => format!("&Arc<{}>", self.emit_type(inner)),
                },
                OwnerQual::Lifetime(lt) => {
                    // `mut T&a` is encoded as Lifetime(BorrowMut(T)) → emit `&'a mut T`.
                    if let Type::Qualified(inner2, OwnerQual::BorrowMut) = inner.as_ref() {
                        return format!("&'{} mut {}", lt, self.emit_type(inner2));
                    }
                    // `str` already resolves to `&str` — avoid `&'a &str`.
                    let is_str_slice = matches!(**inner, Type::Str)
                        || matches!(**inner, Type::Named(ref n) if n == "str");
                    if is_str_slice { format!("&'{} str", lt) }
                    else { format!("&'{} {}", lt, self.emit_type(inner)) }
                }
                // T'static → &'static T. See docs/qualifiers.md's `'static` section
                // (provenance gate, authorized construction sites, Sync requirement) — this
                // arm only handles the emitted Rust *type*; the checker enforces legality
                // and the `static`/`LazyLock` backing is emitted at the declaration site.
                OwnerQual::Static => {
                    let is_str_slice = matches!(**inner, Type::Str)
                        || matches!(**inner, Type::Named(ref n) if n == "str");
                    if is_str_slice { "&'static str".to_string() }
                    else if let Type::Named(n) = inner.as_ref() {
                        if self.trait_method_names.contains_key(n.as_str()) {
                            // A trait name inner already renders as `Box<dyn Trait>` on its
                            // own (Priority 4 in `emit_named_type`) — wrapping that in
                            // `&'static {}` would double up to `&'static Box<dyn Trait>`.
                            // Same double-boxing class of bug already fixed for
                            // `OwnerQual::Owned` above; emit the plain trait-object borrow.
                            format!("&'static dyn {}", normalize_type_name(n, self.use_rc_str()))
                        } else {
                            format!("&'static {}", self.emit_type(inner))
                        }
                    } else {
                        format!("&'static {}", self.emit_type(inner))
                    }
                }
                // 'new pseudo-qualifier (Union([Owned, Shared, Actor, Guard]) — replaces the
                // old dedicated OwnerQual::New variant): a struct field's resolved qualifier
                // only gets a dedicated registry entry (struct_mutex_fields/struct_rwlock_fields,
                // see this file's field-type emission) for an Actor/Guard outcome — an
                // Owned/Shared/Inline outcome has none ("no registry needed", per
                // infer_qualifiers.rs's struct-field resolution loop), so THIS call is what
                // must reproduce the fallback-chain default for those un-registered cases
                // (struct fields, and method/fn return types — see emit_struct.rs's
                // `emit_fn_sig`/method-signature emission, which — unlike `emit_param` — emits
                // a return type's raw declared type directly with no `apply_inferred_qual`
                // substitution step first). The fallback chain picks 'owned first when nothing
                // narrows it further, so this mirrors the `OwnerQual::Owned` arm above exactly
                // (same managed-mode check) rather than hardcoding `Box<T>` unconditionally —
                // otherwise a `T'new` field/return type would silently skip managed-mode
                // wrapping while a `T'new` parameter (which does go through
                // `apply_inferred_qual`) correctly picks it up, a real mismatch a caller can
                // observe (e.g. `.borrow()` on what's actually a `Box<T>`). Must come before
                // the generic Union arm below (checked first — Rust match order matters here).
                OwnerQual::Union(members) if members.as_slice() == OwnerQual::NEW_MEMBERS => {
                    if self.config.mode == crate::transpiler::TranspileMode::Managed
                        && !matches!(inner.as_ref(), Type::Named(n) if self.unit_enums.contains(n.as_str()))
                    {
                        self.emit_managed_actor(inner)
                    } else {
                        format!("Box<{}>", self.emit_type(inner))
                    }
                }
                // Qualifier union / named group (`'one`, `'many`, `'mut`, `'req`, `T'a|b|c`).
                // Emits as the plain inner type — the union is a Boring-level constraint only.
                OwnerQual::Union(_) => self.emit_type(inner),
                // `T'observed` — composable suffix (docs/book.md's "'observed" section).
                // `inner` is already the fully base-qualified type (`T'actor'observed` →
                // `Qualified(Qualified(T, Actor), Observed)`, so `inner` here is
                // `Qualified(T, Actor)`) — recursing through `emit_type` reuses every
                // existing base-qualifier representation decision (threading mode,
                // managed mode, etc.) unchanged, then wraps it in the runtime support
                // type emitted once per file by `emit_observed_prelude` (`mod.rs`).
                // A still-bare `Qualified(Named, Observed)` (unresolved bare `'observed`)
                // should never reach codegen — `infer_qualifiers.rs` resolves it to a
                // concrete base first (see `Transpiler::observed_locals`) — but falls
                // back to wrapping the bare inner type directly rather than panicking.
                OwnerQual::Observed => format!("BoringObserved<{}>", self.emit_type(inner)),
                // A qualifier parameter is substituted by `monomorphize` before emission.
                OwnerQual::Param(p) => format!("compile_error!(\"unresolved qualifier parameter '{}'\") /* {} */", p, self.emit_type(inner)),
                // Host-context `'kernel'unified`/`'kernel'global`: emits as the plain inner
                // type. Confirmed against real usage (`examples/saxpy.br`'s
                // `var mut [float]'kernel'unified x = [0.0 for ..N]`, freely indexed/assigned
                // as an ordinary host array with no wrapper) — the qualifier only
                // matters at the point the value is passed into a kernel constructor
                // (upload happens there, see `emit_kernel::emit_kernel_construction`)
                // or read from a kernel field inside a `with` block (see
                // `emit_kernel::try_emit_gpu_resident_let`, `emit_stmt::emit_with`);
                // neither needs a special Rust-level wrapper type.
                OwnerQual::GpuUnified | OwnerQual::GpuGlobal => self.emit_type(inner),
                // Kernel-context-only qualifiers with no host-context form (see
                // docs/scoped-access-blocks.md) — still placeholders if ever annotated
                // on an ordinary host variable, which is not a legal/meaningful thing
                // to do in the first place.
                OwnerQual::GpuActorGlobal  => format!("*mut {}", self.emit_type(inner)),
                OwnerQual::GpuActorUnified => format!("*mut {}", self.emit_type(inner)),
                OwnerQual::GpuLocal   => self.emit_type(inner), // local = stack in Rust
                OwnerQual::GpuConst   => format!("*const {}", self.emit_type(inner)),
                OwnerQual::GpuSurface => format!("*mut {}", self.emit_type(inner)),
            }
            // `mut Type` (owned form) is a Boring-only permission — no distinct Rust
            // type behind it (see `Type::Mut`'s doc). Emit the inner type; the
            // checker/interpreter are what enforce the permission itself.
            Type::Mut(inner) => self.emit_type(inner),
        }
    }

    /// Like `emit_type` but for struct/enum field positions.
    /// `impl Trait` is not a valid field type in Rust — use `Rc<dyn Fn(...)>` instead.
    /// `Rc` (rather than `Box`) is used so the field is `Clone`, matching auto-derived Clone on
    /// the containing struct/enum.
    pub(crate) fn emit_field_type(&self, ty: &Type, _rebindable: bool) -> String {
        match ty {
            // Stored resident arrays must retain their Host/Resident state across scopes.
            Type::Qualified(inner, OwnerQual::GpuUnified | OwnerQual::GpuGlobal)
                if self.config.is_gpu_target =>
            {
                let elem = super::emit_kernel::array_inner_type(inner);
                format!("BoringKernelArg<{}>", super::emit_kernel::kernel_host_element_type(&elem))
            }
            Type::Fn(ret, params, throws, _task, _req) => {
                let ps = params.iter().map(|t| self.emit_type(t)).collect::<Vec<_>>().join(", ");
                let base = ret.as_ref().map(|r| self.emit_type(r)).unwrap_or_else(|| "()".into());
                let r = if *throws {
                    format!("Result<{}, Box<dyn std::error::Error + Send + Sync>>", base)
                } else {
                    base
                };
                // Always Fn (not FnMut): called through Rc so mutation would need RefCell anyway.
                // Rc makes the field Clone without any extra work.
                format!("Rc<dyn Fn({}) -> {}>", ps, r)
            }
            // All bare-T struct fields are always inline in the parent struct's allocation —
            // suppress size-based auto-boxing regardless of rebindability (var/let/mut).
            // A var field is still stored in-place inside the struct; boxing it would add
            // unnecessary indirection and fragment the allocation.
            Type::Named(n) => {
                if let Some(rest) = n.strip_prefix('$') {
                    if let Some((name, _)) = rest.split_once(':') {
                        return name.to_string();
                    }
                }
                if let Some(fn_ty) = self.fn_type_aliases.get(n.as_str()) {
                    return self.emit_type(&fn_ty.clone());
                }
                if self.current_trait_assoc_names.contains(n.as_str()) {
                    return format!("Self::{}", n);
                }
                // Priority 4 (dyn Trait) still applies — correctness constraint.
                if self.trait_method_names.contains_key(n.as_str()) {
                    return format!("Box<dyn {}>", normalize_type_name(n, self.use_rc_str()));
                }
                // Size-based auto-boxing is suppressed: field bytes are part of the parent layout.
                normalize_type_name(n, self.use_rc_str())
            }
            // `mut Type` field — no distinct Rust type; recurse so the inner type
            // still gets this function's field-specific treatment (auto-boxing
            // suppression, etc.), not `emit_type`'s generic handling.
            Type::Mut(inner) => self.emit_field_type(inner, _rebindable),
            other => self.emit_type(other),
        }
    }

    // ── Structs ───────────────────────────────────────────────────────────────

    /// Collects every variable name used in an optional context (`x == nil`, `x != nil`,
    /// `x is nil`, `x is not nil`, passed to an Optional parameter, returned as Optional,
    /// assigned to an Optional place, or unwrapped via `if let`/`while let`/`guard let`/`else`).
    fn collect_nil_tested_vars(&self, stmts: &[Stmt], out: &mut std::collections::HashSet<String>) {
        let mut local_opt_vars = std::collections::HashSet::new();
        for stmt in stmts {
            if let Stmt::Let(s) = stmt {
                if let Some(ty) = &s.ty {
                    if matches!(ty.without_mut(), Type::Optional(_)) {
                        local_opt_vars.insert(s.name.clone());
                    }
                }
            }
        }

        // Tail expression in an Optional-returning function:
        if matches!(self.fn_return_ty.as_ref().map(Type::without_mut), Some(Type::Optional(_))) {
            if let Some(Stmt::Expr(e)) = stmts.last() {
                if let ExprKind::Var(name) = &e.kind {
                    out.insert(name.clone());
                }
            }
        }

        let out_cell = std::cell::RefCell::new(std::collections::HashSet::new());
        let mut owned = stmts.to_vec();
        let mut on_expr = |e: &mut Expr| {
            match &e.kind {
                ExprKind::BinOp(op, l, r) => {
                    if matches!(op, BinOp::Eq | BinOp::NotEq | BinOp::Is | BinOp::IsNot) {
                        let v = if matches!(r.kind, ExprKind::Nil) { Some(l) }
                            else if matches!(l.kind, ExprKind::Nil) { Some(r) } else { None };
                        if let Some(v) = v {
                            if let ExprKind::Var(name) = &v.kind { out_cell.borrow_mut().insert(name.clone()); }
                        }
                    }
                }
                ExprKind::Else(l, _) => {
                    if let ExprKind::Var(name) = &l.kind {
                        out_cell.borrow_mut().insert(name.clone());
                    }
                }
                ExprKind::OptionalField(obj, _)
                | ExprKind::OptionalMethodCall(obj, _, _) => {
                    if let ExprKind::Var(name) = &obj.kind {
                        out_cell.borrow_mut().insert(name.clone());
                    }
                }
                ExprKind::Assign(lhs, rhs) | ExprKind::QuestionAssign(lhs, rhs) => {
                    if let ExprKind::Var(vname) = &rhs.kind {
                        let is_opt_dest = match &lhs.kind {
                            ExprKind::Var(tname) => {
                                local_opt_vars.contains(tname)
                                    || self.optional_vars.contains(tname.as_str())
                                    || self.fn_current_params.get(tname.as_str())
                                        .is_some_and(|t| matches!(t.without_mut(), Type::Optional(_)))
                            }
                            ExprKind::Field(obj, fname) => {
                                let struct_name = match &obj.kind {
                                    ExprKind::Var(v) if v == "self" => self.self_type.clone(),
                                    _ => self.resolve_expr_struct_type(obj),
                                };
                                struct_name.and_then(|sn| self.struct_fields.get(sn.as_str()))
                                    .and_then(|fs| fs.iter().find(|(n, _)| n == fname))
                                    .is_some_and(|(_, ty)| matches!(ty.without_mut(), Type::Optional(_)))
                            }
                            _ => false,
                        };
                        if is_opt_dest {
                            out_cell.borrow_mut().insert(vname.clone());
                        }
                    }
                }
                ExprKind::Call(callee, args) | ExprKind::GenericCall(callee, _, args) => {
                    if let ExprKind::Var(fn_name) = &callee.kind {
                        let local_ft = self.local_fn_type(fn_name.as_str());
                        let param_types = self.fn_sigs.get(fn_name.as_str())
                            .or(match &local_ft {
                                Some(Type::Fn(_, ptys, ..)) => Some(ptys),
                                _ => None,
                            });
                        if let Some(pts) = param_types {
                            let pnames = self.fn_param_names.get(fn_name.as_str());
                            for (i, arg) in args.iter().enumerate() {
                                if let ExprKind::Var(vname) = &arg.value.kind {
                                    let p_idx = if let Some(lbl) = &arg.label {
                                        pnames.and_then(|pns| pns.iter().position(|n| n == lbl)).unwrap_or(i)
                                    } else {
                                        i
                                    };
                                    if pts.get(p_idx).is_some_and(|pt| matches!(pt.without_mut(), Type::Optional(_))) {
                                        out_cell.borrow_mut().insert(vname.clone());
                                    }
                                }
                            }
                        } else {
                            for (k, pts) in &self.fn_sigs {
                                if k == fn_name || k.starts_with(&format!("{fn_name}__")) {
                                    let pnames = self.fn_param_names.get(k.as_str());
                                    for (i, arg) in args.iter().enumerate() {
                                        if let ExprKind::Var(vname) = &arg.value.kind {
                                            let p_idx = if let Some(lbl) = &arg.label {
                                                pnames.and_then(|pns| pns.iter().position(|n| n == lbl)).unwrap_or(i)
                                            } else {
                                                i
                                            };
                                            if pts.get(p_idx).is_some_and(|pt| matches!(pt.without_mut(), Type::Optional(_))) {
                                                out_cell.borrow_mut().insert(vname.clone());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                ExprKind::MethodCall(recv, method, args) => {
                    let struct_name = match &recv.kind {
                        ExprKind::Var(v) if v == "self" => self.self_type.clone(),
                        _ => self.resolve_expr_struct_type(recv),
                    };
                    let method_key = struct_name.map(|sn| format!("{sn}::{method}"));
                    let decls = method_key.as_ref()
                        .and_then(|k| self.struct_method_overload_decls.get(k))
                        .map(|ds| ds.as_slice());
                    if let Some(decls) = decls {
                        for decl in decls {
                            for (i, arg) in args.iter().enumerate() {
                                if let ExprKind::Var(vname) = &arg.value.kind {
                                    let p_idx = if let Some(lbl) = &arg.label {
                                        decl.params.iter().position(|p| p.name == *lbl).unwrap_or(i)
                                    } else {
                                        i
                                    };
                                    if decl.params.get(p_idx).and_then(|p| p.ty.as_ref())
                                        .is_some_and(|pt| matches!(pt.without_mut(), Type::Optional(_)))
                                    {
                                        out_cell.borrow_mut().insert(vname.clone());
                                    }
                                }
                            }
                        }
                    } else {
                        let suffix = format!("::{method}");
                        for (k, ds) in &self.struct_method_overload_decls {
                            if k.ends_with(&suffix) {
                                for decl in ds {
                                    for (i, arg) in args.iter().enumerate() {
                                        if let ExprKind::Var(vname) = &arg.value.kind {
                                            let p_idx = if let Some(lbl) = &arg.label {
                                                decl.params.iter().position(|p| p.name == *lbl).unwrap_or(i)
                                            } else {
                                                i
                                            };
                                            if decl.params.get(p_idx).and_then(|p| p.ty.as_ref())
                                                .is_some_and(|pt| matches!(pt.without_mut(), Type::Optional(_)))
                                            {
                                                out_cell.borrow_mut().insert(vname.clone());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        };

        let mut on_stmt = |stmt: &mut Stmt| {
            match stmt {
                Stmt::Return(r) => {
                    if matches!(self.fn_return_ty.as_ref().map(Type::without_mut), Some(Type::Optional(_))) {
                        if let Some(v) = &r.value {
                            if let ExprKind::Var(name) = &v.kind {
                                out_cell.borrow_mut().insert(name.clone());
                            }
                        }
                    }
                }
                Stmt::IfLet(i) => {
                    for c in i.clauses.iter().chain(i.elif_branches.iter().flat_map(|b| b.clauses.iter())) {
                        if let CondClause::Let(_, e) | CondClause::LetPat(_, e) = c {
                            if let ExprKind::Var(name) = &e.kind {
                                out_cell.borrow_mut().insert(name.clone());
                            }
                        }
                    }
                }
                Stmt::WhileLet(w) => {
                    if let ExprKind::Var(name) = &w.value.kind {
                        out_cell.borrow_mut().insert(name.clone());
                    }
                }
                Stmt::Guard(g) => {
                    if let GuardCond::Clauses(cs) = &g.cond {
                        for c in cs {
                            if let CondClause::Let(_, e) | CondClause::LetPat(_, e) = c {
                                if let ExprKind::Var(name) = &e.kind {
                                    out_cell.borrow_mut().insert(name.clone());
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        };

        crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt }.stmts(&mut owned);
        out.extend(out_cell.into_inner());
    }
}

/// True when `name` appears as a bare `Var` argument of a call/method call or as a bare
/// array/tuple element anywhere in `body` (a by-value use that moves a managed param).
fn param_moved_in_body(name: &str, body: &[Stmt]) -> bool {
    let is_var = |e: &Expr| matches!(&e.kind, ExprKind::Var(v) if v == name);
    let mut found = false;
    crate::ast::walk_stmts(body, &mut |n| {
        if let crate::ast::WalkNode::Expr(e) = n {
            match &e.kind {
                ExprKind::Call(_, args) | ExprKind::MethodCall(_, _, args)
                | ExprKind::GenericCall(_, _, args) | ExprKind::Pipe(_, _, args)
                    if args.iter().any(|a| is_var(&a.value)) => { found = true; }
                ExprKind::Array(es) | ExprKind::Tuple(es)
                if es.iter().any(is_var) => { found = true; }
                _ => {}
            }
        }
    });
    found
}
