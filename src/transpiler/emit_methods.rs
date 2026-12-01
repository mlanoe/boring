use super::*;
use super::Transpiler;
use super::helpers::*;

/// Bevy system-param/deref wrapper generics that transparently carry a real value of
/// their first type argument (`Res<T>`, `ResMut<T>`, `Mut<T>`) or of a filtered slot
/// where the first type argument is still the value type (`Single<T, Filter>`) — all
/// implement `Deref`/`DerefMut` straight through to `T`, so `res.count` at the Rust
/// level is a field access on `T` via auto-deref, not on the wrapper itself. Deliberately
/// a fixed whitelist, not "peel any `Type::Generic`'s first argument": an arbitrary
/// user-defined generic struct (`Container<Score>`) is NOT deref-transparent to its type
/// argument, and treating `container.count` as `Score`'s field would be wrong — Container
/// has its own, unrelated fields. Only wrappers Boring/Bevy itself guarantees are
/// deref-transparent belong here.
const TRANSPARENT_WRAPPER_GENERICS: &[&str] = &["Res", "ResMut", "Single", "Mut"];

/// If `ty` is one of `TRANSPARENT_WRAPPER_GENERICS`, returns the `Type::Named` name
/// carried by its first type argument (stripping one level of `mut`/borrow-qualifier,
/// e.g. `Single<mut Transform&, With<Paddle>>`'s first argument). `None` for anything
/// else, including a wrapper whose first argument isn't (or doesn't resolve to) a bare
/// named type.
fn transparent_wrapper_inner_name(ty: &Type) -> Option<&str> {
    let Type::Generic(name, args) = ty else { return None };
    if !TRANSPARENT_WRAPPER_GENERICS.contains(&name.as_str()) { return None }
    match args.first()?.without_mut() {
        Type::Named(n) => Some(n.as_str()),
        Type::Qualified(inner, OwnerQual::Borrow | OwnerQual::BorrowMut
            | OwnerQual::BorrowOption | OwnerQual::BorrowOptionMut) => {
            if let Type::Named(n) = inner.as_ref() { Some(n.as_str()) } else { None }
        }
        _ => None,
    }
}

/// Unwraps a field's declared `Type` down to a bare `Type::Named`'s name, stripping
/// `mut` and every level of ownership qualifier — e.g. `Type::Named("Counter")`,
/// `Type::Qualified(Named("Counter"), Actor)` (an `'actor`/`'guard`-qualified field),
/// and the doubly-nested `Type::Qualified(Qualified(Named("Counter"), Actor),
/// Observed)` an `'actor'observed` field parses to (see `OwnerQual::Observed`'s doc)
/// all yield `"Counter"`. Peels an arbitrary number of `Qualified` layers, not just
/// one — a single-level strip used to leave a still-`Qualified` (never `Named`) type
/// for any qualifier chain of two or more, silently resolving to `None` instead of
/// the real struct name (confirmed missing `check_field_def_call_mut_gate`
/// enforcement for exactly this shape before this fix). Mirrors
/// `resolve_receiver_type_name`'s identical unwrap for a local var's declared type
/// (emit_top.rs), just for the `self.field`-declared-type shape instead of
/// `var_types`. Used to check whether a `self.field`-rooted mutex/rwlock/observed
/// method receiver is a known user struct/enum before deciding whether to preserve
/// the method name verbatim or run it through `map_method`'s builtin table, and by
/// `check_field_def_call_mut_gate` to resolve the field's content type for its own
/// `req`-vs-`def` lookup.
pub(super) fn qualified_named_type_name(ty: &Type) -> Option<String> {
    let mut cur = ty.without_mut();
    while let Type::Qualified(inner, _) = cur {
        cur = inner.without_mut();
    }
    if let Type::Named(n) = cur { Some(n.clone()) } else { None }
}

/// A struct field backed by a lock handle, resolved by `Transpiler::resolve_lock_field_ref`.
pub(crate) struct LockFieldRef {
    /// `"Struct::field"` — key into the `struct_{mutex,rwlock}[_task]_fields` sets.
    pub key: String,
    /// Rust place expression of the handle (`self.bn`, `st.name`).
    pub handle: String,
    pub rwlock: bool,
    /// Declared field type (`mut Slot<string>'actor`).
    pub field_ty: Type,
}

/// Like `qualified_named_type_name`, but also looks through the trait-object / `impl Trait`
/// spellings (`Type::Dyn`/`Type::Impl`) a bare trait name in type position can parse to —
/// (and a generic `T`'s bare name) — the receiver-resolution entry point for "which user
/// type/trait does this value have?".
pub(super) fn receiver_type_name(ty: &Type) -> Option<String> {
    let mut cur = ty.without_mut();
    loop {
        match cur {
            Type::Qualified(inner, _) | Type::Dyn(inner) | Type::Impl(inner) | Type::Optional(inner) => cur = inner.without_mut(),
            Type::Named(n) | Type::TypeParam(n) => return Some(n.clone()),
            _ => return None,
        }
    }
}

/// The type of one element obtained by indexing a value of type `ty`: `[T]`/`[T, N]` → `T`,
/// `{K=V}` → `V` (looking through `mut` and ownership qualifiers on the container).
pub(super) fn indexed_elem_type(ty: &Type) -> Option<&Type> {
    let mut cur = ty.without_mut();
    while let Type::Qualified(inner, _) = cur { cur = inner.without_mut(); }
    match cur {
        Type::Array(elem) | Type::ArrayN(elem, _) => Some(elem.as_ref()),
        Type::Dict(_, val) => Some(val.as_ref()),
        _ => None,
    }
}

impl Transpiler {
    /// Resolve the user struct type name of an expression, walking `self`/local-var roots
    /// and field chains (`self.encoder`, `a.b.c`). Also resolves bare implicit-self-field
    /// names (`signal` inside a method meaning `self.signal`) the same way `emit_expr`'s
    /// `ExprKind::Var` arm lowers them — otherwise callers relying on this helper see a
    /// field access as an unresolvable local, even though `emit_expr` will emit `self.<name>`
    /// for the exact same expression a few lines later. Returns None for anything else
    /// (locals of non-struct type, method-call results, etc.) — callers should treat that
    /// as "not a known user struct".
    ///
    /// Also sees through `Res<T>`/`ResMut<T>`/`Single<T, F>`/`Mut<T>` (see
    /// `TRANSPARENT_WRAPPER_GENERICS`) to `T` — a Bevy system parameter declared
    /// `Res<Score> score` resolves to `Score`, not to the unresolvable wrapper name
    /// `Res`, so `score.count` finds `Score`'s real `count` field instead of falling
    /// through to the `.count`/`.length` builtin.
    /// True when local `v`'s struct type is known and declares a method named `method`.
    fn var_struct_has_method(&self, v: &str, method: &str) -> bool {
        self.var_struct_type.get(v).is_some_and(|sn| {
            self.struct_method_names.get(sn).is_some_and(|ms| ms.contains(method))
        })
    }

    pub(crate) fn resolve_expr_struct_type(&self, expr: &Expr) -> Option<String> {
        use super::type_table::TypeTableMode;
        if self.type_table_mode == TypeTableMode::Off || !matches!(expr.kind, ExprKind::Var(_) | ExprKind::Field(..)) {
            return self.resolve_expr_struct_type_inner(expr);
        }
        let what = match &expr.kind { ExprKind::Var(n) => format!("v:{n}"), ExprKind::Field(_, n) => format!("f:{n}"), _ => String::new() };
        // Bodies the emitter does not reach through `emit_fn` (inits, setters, conversions) have the scope of
        // their owner.
        let scope = if self.type_scope.is_empty() { self.self_type.as_ref().map(|o| format!("{o}::")).unwrap_or_default() } else { self.type_scope.clone() };
        let key = (scope, expr.line, expr.col, what);
        if self.type_table_mode == TypeTableMode::Walk {
            // The `self` of a method is its owner: asked about expressions the emitter builds itself
            // (an implicit `self.field`), which no walk over the AST can find.
            if key.3 == "v:self" {
                if let Some(owner) = key.0.split("::").next().filter(|o| !o.is_empty()) {
                    self.type_table.borrow_mut().hits += 1;
                    return Some(owner.to_string());
                }
            }
            if let Some(Some(name)) = self.built_struct_names.borrow().get(&key) {
                self.type_table.borrow_mut().hits += 1;
                return Some(name.clone());
            }
            self.type_table.borrow_mut().misses += 1;
            let answer = self.resolve_expr_struct_type_inner(expr);
            if answer.is_some() {
                self.type_table.borrow_mut().missed_known += 1;
                if std::env::var_os("BORING_TYPE_TABLE_WHY").is_some() { eprintln!("WALKMISS {:?} emitter {:?}", key, answer); }
            }
            return answer;
        }
        if self.type_table_mode == TypeTableMode::Check {
            let answer = self.resolve_expr_struct_type_inner(expr);
            let claim = if key.3 == "v:self" {
                key.0.split("::").next().filter(|o| !o.is_empty()).map(str::to_string)
            } else {
                match self.built_struct_names.borrow().get(&key) { Some(Some(n)) => Some(n.clone()), _ => None }
            };
            if let Some(c) = claim {
                if answer.as_deref() != Some(c.as_str()) {
                    self.type_table.borrow_mut().conflicts += 1;
                    if let Some(path) = std::env::var_os("BORING_TYPE_TABLE_LOG") {
                        use std::io::Write;
                        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                            let _ = writeln!(f, "TYPEMISMATCH {:?} walk {:?} emitter {:?}", key, c, answer);
                        }
                    }
                } else {
                    self.type_table.borrow_mut().hits += 1;
                }
            }
            return answer;
        }
        if self.type_table_mode == TypeTableMode::Replay {
            let known = self.type_table.borrow().struct_answer(&key);
            match known {
                Some(answer) => { self.type_table.borrow_mut().hits += 1; return answer; }
                None => { self.type_table.borrow_mut().misses += 1; }
            }
        }
        let answer = self.resolve_expr_struct_type_inner(expr);
        if self.type_table_mode == TypeTableMode::Record {
            self.type_table.borrow_mut().record_struct(key, answer.clone());
        }
        answer
    }

    fn resolve_expr_struct_type_inner(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Var(v) if v == "self" => self.self_type.clone(),
            ExprKind::Var(v) => self
                .var_struct_types
                .get(v.as_str())
                .cloned()
                .or_else(|| self.var_struct_type.get(v.as_str()).cloned())
                .or_else(|| {
                    if self.in_ecs_query && !self.known_local_vars.contains(v.as_str()) {
                        if let Some(info) = self.ecs_resource_info.get(v.as_str()) {
                            if info.is_type {
                                return Some(info.rust_type.clone());
                            }
                        }
                    }
                    if let Some(inner) = self
                        .var_types
                        .get(v.as_str())
                        .and_then(transparent_wrapper_inner_name)
                    {
                        return Some(inner.to_string());
                    }
                    // A local whose declared type is a user struct/enum but that was never
                    // given a `var_struct_types` entry — including a `T&`/`mut T&` param or
                    // alias and `let p = params[i]` over `[Param]`. Peel `mut` and ownership
                    // qualifiers before checking the pointee/element's real struct name.
                    if let Some(n) = self.local_type(v.as_str()).and_then(receiver_type_name) {
                        if self.struct_fields.contains_key(n.as_str()) {
                            return Some(n);
                        }
                    }
                    if self.known_local_vars.contains(v.as_str()) {
                        return None;
                    }
                    let struct_name = self.self_type.as_ref()?;
                    let (_, fty) = self
                        .struct_fields
                        .get(struct_name.as_str())?
                        .iter()
                        .find(|(fname, _)| fname == v)?;
                    qualified_named_type_name(fty)
                }),
            ExprKind::DotIdent(name) => {
                if self.in_ecs_query {
                    if let Some(info) = self.ecs_resource_info.get(name) {
                        if info.is_type {
                            return Some(info.rust_type.clone());
                        }
                    }
                }
                None
            }
            ExprKind::Field(inner, field) => {
                if is_ecs_resource_obj(inner) {
                    if let Some(info) = self.ecs_resource_info.get(field) {
                        if info.is_type {
                            return Some(info.rust_type.clone());
                        }
                    }
                    let pascal = snake_to_pascal(&camel_to_snake(field));
                    if self.struct_fields.contains_key(&pascal) {
                        return Some(pascal);
                    }
                }
                if self.in_ecs_query {
                    if let ExprKind::DotIdent(d) = &inner.kind {
                        if d == "resource" {
                            if let Some(info) = self.ecs_resource_info.get(field) {
                                if info.is_type {
                                    return Some(info.rust_type.clone());
                                }
                            }
                            let pascal = snake_to_pascal(&camel_to_snake(field));
                            if self.struct_fields.contains_key(&pascal) {
                                return Some(pascal);
                            }
                        }
                    }
                }
                let inner_ty = self.resolve_expr_struct_type(inner)?;
                self.struct_fields.get(inner_ty.as_str())?
                    .iter()
                    .find(|(fname, _)| fname == field)
                    .and_then(|(_, fty)| qualified_named_type_name(fty))
            }
            // `arr[i]` — resolve the array's declared element type (not `arr`'s own
            // type): `self.blocks[i]` needs `self.blocks`'s field type to be
            // `Type::Array(Named("DecoderBlock"))` to know indexing it yields a
            // DecoderBlock, one level further than the Field case above. Sees through
            // `mut` on the collection and on its element (`[mut T]`), ownership qualifiers
            // and trait-object spellings, and indexes a dict to its value type too.
            ExprKind::Index(..) | ExprKind::LabeledIndex(..) => {
                self.resolve_expr_type(expr).as_ref().and_then(receiver_type_name)
            }
            // `make()` / `obj.make()` — the callee's declared return type.
            ExprKind::Call(..) | ExprKind::MethodCall(..) | ExprKind::OptionalMethodCall(..) | ExprKind::OptionalField(..) => {
                self.resolve_expr_type(expr).as_ref().and_then(receiver_type_name)
            }
            _ => None,
        }
    }

    /// Declared return type of a call to the free function `name`, resolving overloads by argument.
    pub(crate) fn call_return_type(&self, name: &str, args: &[Arg]) -> Option<Type> {
        if self.overloaded_fn_names.contains(name) {
            return self.overloaded_call_return_type(name, args);
        }
        self.fn_return_types.get(name).cloned()
    }

    /// Type of a call argument for overload resolution: the quick inference, then the declared-type
    /// walk, then the scalar type of an unannotated literal-initialised local (`let s = "x"`).
    pub(crate) fn overload_arg_type(&self, e: &Expr) -> Option<Type> {
        infer_overload_expr_type(e, &self.var_types, &self.fn_return_types, &self.struct_fields)
            .or_else(|| self.resolve_expr_type(e))
            .or_else(|| self.overload_local_or_method_type(e))
    }

    /// Overload-resolution type of a literal-initialised local (`var_scalar_types`) or of a built-in
    /// string/array method call (`text.graphemeSlice(i, i + 1)`), typed from its receiver.
    pub(crate) fn overload_local_or_method_type(&self, e: &Expr) -> Option<Type> {
        match &e.kind {
            ExprKind::Var(v) => self.local_scalar_type(v.as_str()),
            ExprKind::MethodCall(recv, m, _) => {
                let recv_ty = self.overload_arg_type(recv)?;
                builtin_method_result_type(&recv_ty, m)
            }
            _ => None,
        }
    }

    /// Return type of a call to an overloaded free function: the overloads whose arity and
    /// (inferable) argument types match the call. `fn_return_types` holds only the last
    /// registered overload's return type, which is wrong for a call that resolves to another
    /// one. Several matching overloads with different return types yield `None`.
    fn overloaded_call_return_type(&self, name: &str, args: &[Arg]) -> Option<Type> {
        let decls = self.fn_overload_decls.get(name)?;
        let matching: Vec<&FnDecl> = decls.iter().filter(|decl| {
            let min_a = decl.params.iter().filter(|p| p.default.is_none() && !p.variadic).count();
            let max_a = decl.params.len();
            if args.len() < min_a || (args.len() > max_a && !decl.params.iter().any(|p| p.variadic)) { return false; }
            decl.params.iter().zip(args.iter()).all(|(p, a)| match &p.ty {
                None => true,
                Some(expected) => {
                    if let ExprKind::DotIdent(variant) = &a.value.kind {
                        self.dotident_matches_enum_type(variant, expected)
                    } else {
                        let actual = self.overload_arg_type(&a.value);
                        match actual {
                            Some(actual) => types_compatible(expected, &actual),
                            None => true,
                        }
                    }
                }
            })
        }).collect();
        let first = matching.first()?.return_ty.clone();
        if matching.iter().all(|d| d.return_ty == first) { first } else { None }
    }

    /// The static type of `expr` when it can be read off declarations alone: a local/parameter's
    /// declared type, a struct field's declared type (through any receiver
    /// `resolve_expr_struct_type` can resolve), the element/value type of an indexed collection,
    /// a free function's declared return type, a struct constructor, or a method's declared
    /// return type. `None` means "unknowable here" — a closure parameter without a type, the
    /// result of a call to something undeclared, ... — callers must not guess from names.
    pub(crate) fn resolve_expr_type(&self, expr: &Expr) -> Option<Type> {
        match &expr.kind {
            // A downcast of a trait object (`n as A`) is optional: `A?`.
            ExprKind::Cast(inner, ty) if self.trait_downcast_source(inner, ty).is_some() => {
                let (_, _, target) = self.trait_downcast_source(inner, ty)?;
                Some(Type::Optional(Box::new(Type::Named(target))))
            }
            // An explicit cast determines the expression's type even when the
            // operand itself is otherwise not statically resolvable here.  In
            // particular this lets an unannotated `[1.0 as float32, ...]`
            // literal retain its element width when bound to a local.
            ExprKind::Cast(_, ty) => Some(ty.clone()),
            // A string literal / interpolation is a `string` (so `["a", "b"]` is `[string]`).
            ExprKind::Str(_) | ExprKind::StringInterp(_) => Some(Type::Named("string".to_string())),
            ExprKind::Dict(pairs) => {
                let (k, v) = pairs.first()?;
                Some(Type::Dict(Box::new(self.resolve_expr_type(k)?), Box::new(self.resolve_expr_type(v)?)))
            }
            ExprKind::Array(items) => items.first()
                .and_then(|item| self.resolve_expr_type(item))
                .map(|ty| Type::Array(Box::new(ty))),
            // If-expression locals are common for selecting between resident
            // GPU buffers. Preserve a type when branches unify, treating mixed T and T? (or nil) as T?.
            ExprKind::If(if_stmt) => {
                let tail_info = |body: &[Stmt]| -> (Option<Type>, bool) {
                    match body.last() {
                        Some(Stmt::Expr(e)) if matches!(&e.kind, ExprKind::Nil) => (None, true),
                        Some(Stmt::Expr(tail)) => (self.resolve_expr_type(tail), false),
                        _ => (None, false),
                    }
                };
                let mut infos: Vec<(Option<Type>, bool)> = if_stmt.branches.iter()
                    .map(|(_, body)| tail_info(body)).collect();
                if let Some(eb) = &if_stmt.else_body {
                    infos.push(tail_info(eb));
                } else {
                    return None;
                }
                let mut non_nil_types = Vec::new();
                let mut any_opt = false;
                for (ty_opt, is_nil) in infos {
                    if is_nil {
                        any_opt = true;
                    } else if let Some(ty) = ty_opt {
                        non_nil_types.push(ty);
                    } else {
                        return None;
                    }
                }
                if non_nil_types.is_empty() { return None; }
                let mut inner_types = Vec::new();
                for ty in &non_nil_types {
                    if let Type::Optional(inner) = ty.without_mut() {
                        any_opt = true;
                        inner_types.push(inner.as_ref().clone());
                    } else {
                        inner_types.push(ty.clone());
                    }
                }
                let first = inner_types.first()?.clone();
                if inner_types.iter().all(|t| t == &first) {
                    if any_opt {
                        Some(Type::Optional(Box::new(first)))
                    } else {
                        Some(first)
                    }
                } else {
                    None
                }
            }
            ExprKind::Match(match_stmt) => {
                let tail_info = |arm: &MatchArm| -> (Option<Type>, bool) {
                    match &arm.body {
                        MatchBody::Expr(e) if matches!(&e.kind, ExprKind::Nil) => (None, true),
                        MatchBody::Expr(e) => (self.resolve_expr_type(e), false),
                        MatchBody::Block(stmts) => match stmts.last() {
                            Some(Stmt::Expr(e)) if matches!(&e.kind, ExprKind::Nil) => (None, true),
                            Some(Stmt::Expr(e)) => (self.resolve_expr_type(e), false),
                            _ => (None, false),
                        },
                    }
                };
                let infos: Vec<(Option<Type>, bool)> = match_stmt.arms.iter().map(tail_info).collect();
                if infos.is_empty() { return None; }
                let mut non_nil_types = Vec::new();
                let mut any_opt = false;
                for (ty_opt, is_nil) in infos {
                    if is_nil {
                        any_opt = true;
                    } else if let Some(ty) = ty_opt {
                        non_nil_types.push(ty);
                    } else {
                        return None;
                    }
                }
                if non_nil_types.is_empty() { return None; }
                let mut inner_types = Vec::new();
                for ty in &non_nil_types {
                    if let Type::Optional(inner) = ty.without_mut() {
                        any_opt = true;
                        inner_types.push(inner.as_ref().clone());
                    } else {
                        inner_types.push(ty.clone());
                    }
                }
                let first = inner_types.first()?.clone();
                if inner_types.iter().all(|t| t == &first) {
                    if any_opt {
                        Some(Type::Optional(Box::new(first)))
                    } else {
                        Some(first)
                    }
                } else {
                    None
                }
            }
            // `<T?-typed expr> else default` unwraps the optional to its inner `T`.
            ExprKind::Else(inner, _) => match self.resolve_expr_type(inner)? {
                Type::Optional(t) => Some(*t),
                // `dict[key] else d` / `arr[i] else d`: the index's own type is the
                // (possibly missing) value type `V`, so the `else` yields `V`.
                ty if matches!(&inner.kind, ExprKind::Index(..)) => Some(ty),
                _ => None,
            },
            ExprKind::Var(v) if v == "self" => self.self_type.clone().map(Type::Named),
            ExprKind::Var(v) => self.local_type(v.as_str())
                .or_else(|| self.fn_current_params.get(v.as_str()))
                .or_else(|| self.local_std_type(v.as_str()))
                .cloned()
                .or_else(|| self.local_struct(v).map(Type::Named))
                .or_else(|| self.bare_self_field_type(v))
                .or_else(|| self.global_var_types.get(v.as_str()).cloned().flatten()),
            // `slot.value` of a `Slot<T>'actor` (a lowered view's `state`/`bind`) is the `T`.
            ExprKind::Field(inner, field) if field == "value" && matches!(
                self.resolve_expr_type(inner).as_ref().map(slot_value_type), Some(Some(_))) =>
            {
                slot_value_type(&self.resolve_expr_type(inner)?)
            }
            // `k.out` on a tracked kernel instance: the field's declared type (an array
            // field reads back as a host `Vec` of that element type, see
            // `try_emit_kernel_field_read`), so `k.out[i] as uint` is a numeric cast.
            ExprKind::Field(inner, field) if self.kernel_field_decl(inner, field).is_some() => {
                self.kernel_field_decl(inner, field).map(|f| f.ty.clone())
            }
            // `t.0` on a tuple-typed receiver: the declared element type.
            ExprKind::Field(inner, field) if field.parse::<usize>().is_ok()
                && matches!(self.resolve_expr_type(inner).as_ref().map(Type::without_mut), Some(Type::Tuple(_))) =>
            {
                match self.resolve_expr_type(inner)?.without_mut() {
                    Type::Tuple(ts) => ts.get(field.parse::<usize>().ok()?).cloned(),
                    _ => None,
                }
            }
            ExprKind::Field(inner, field) => {
                if let Some(owner) = self.resolve_expr_struct_type(inner) {
                    if let Some(fty) = self.struct_fields.get(owner.as_str())
                        .and_then(|fs| fs.iter().find(|(fname, _)| fname == field))
                        .map(|(_, fty)| fty.clone())
                    {
                        return Some(fty);
                    }
                }
                // `[external_fields]`: a field of an external type declared in `boring.toml`.
                let owner = self.resolve_expr_type(inner).as_ref().and_then(receiver_type_name)?;
                self.config.external_field_types.iter()
                    .find(|(t, f, _)| *t == owner && f == field)
                    .map(|(_, _, fty)| Type::Named(fty.clone()))
            }
            ExprKind::Index(inner, index) => {
                let inner_ty = self.resolve_expr_type(inner)?;
                // A range index materializes another collection (`a[lo..<hi]` emits
                // `.to_vec()`), not one element of it.  Keeping the receiver's array type is
                // essential ownership metadata for an unannotated local bound to the slice.
                if matches!(&index.kind, ExprKind::SliceRange { .. }) {
                    Some(inner_ty)
                } else if let Some(sn) = self.resolve_expr_struct_type(inner) {
                    if let Some(decl) = self.struct_decls.get(&sn) {
                        if let Some(m) = decl.methods.iter().find(|m| m.name == "get") {
                            if let Some(ret) = &m.return_ty {
                                return Some(ret.clone());
                            }
                        }
                    }
                    indexed_elem_type(&inner_ty).cloned()
                } else {
                    indexed_elem_type(&inner_ty).cloned()
                }
            }
            ExprKind::LabeledIndex(inner, _) => {
                if let Some(sn) = self.resolve_expr_struct_type(inner) {
                    if let Some(decl) = self.struct_decls.get(&sn) {
                        if let Some(m) = decl.methods.iter().find(|m| m.name == "get") {
                            if let Some(ret) = &m.return_ty {
                                return Some(ret.clone());
                            }
                        }
                    }
                }
                indexed_elem_type(&self.resolve_expr_type(inner)?).cloned()
            }
            ExprKind::Call(callee, call_args) => {
                let ExprKind::Var(name) = &callee.kind else { return None };
                if self.known_local_vars.contains(name.as_str()) { return None; }
                match name.as_str() {
                    "int" => return Some(Type::Int),
                    "uint" => return Some(Type::Uint),
                    "int8" => return Some(Type::Int8),
                    "int16" => return Some(Type::Int16),
                    "int32" => return Some(Type::Int32),
                    "int64" => return Some(Type::Int64),
                    "int128" => return Some(Type::Int128),
                    "uint8" => return Some(Type::Uint8),
                    "uint16" => return Some(Type::Uint16),
                    "uint32" => return Some(Type::Uint32),
                    "uint64" => return Some(Type::Uint64),
                    "uint128" => return Some(Type::Uint128),
                    "float16" => return Some(Type::Float16),
                    "float32" => return Some(Type::Float32),
                    "float" | "float64" => return Some(Type::Float64),
                    "min" | "max" | "clamp" | "sign" if !call_args.is_empty() => {
                        return self.resolve_expr_type(&call_args[0].value);
                    }
                    _ => {}
                }
                if self.struct_fields.contains_key(name.as_str()) {
                    return Some(Type::Named(name.clone()));
                }
                if self.overloaded_fn_names.contains(name.as_str()) {
                    return self.overloaded_call_return_type(name, call_args);
                }
                self.fn_return_types.get(name.as_str()).cloned()
            }
            ExprKind::MethodCall(_, method, _) if method == "parseFloat16" => {
                Some(Type::Optional(Box::new(Type::Float16)))
            }
            // `<T?-typed expr>.unwrap_or(x)` (and the other unwrap-style adapters) is the
            // optional's inner `T`.
            ExprKind::MethodCall(recv, method, _)
                if matches!(method.as_str(), "unwrap_or" | "unwrap" | "expect" | "unwrap_or_default")
                    && matches!(self.resolve_expr_type(recv), Some(Type::Optional(_))) =>
            {
                match self.resolve_expr_type(recv)? {
                    Type::Optional(inner) => Some(*inner),
                    _ => None,
                }
            }
            // `arr.indexOf(x)` is `int?` (`nil` when absent), in both modes.
            ExprKind::MethodCall(recv, method, margs)
                if method == "indexOf" && margs.len() == 1 && self.array_elem_type(recv).is_some() =>
            {
                Some(Type::Optional(Box::new(Type::Int)))
            }
            // The string methods that return an optional: `indexOf`, `parseInt`, `parseFloat*`.
            ExprKind::MethodCall(recv, method, margs)
                if matches!((method.as_str(), margs.len()),
                        ("indexOf", 1) | ("parseInt", 0) | ("parseFloat", 0) | ("parseFloat32", 0))
                    && self.expr_is_string_receiver(recv) =>
            {
                Some(Type::Optional(Box::new(match method.as_str() {
                    "parseFloat" => Type::Float64,
                    "parseFloat32" => Type::Float32,
                    _ => Type::Int,
                })))
            }
            // `arr.first()`/`last()`/`find(..)` are `T?` of the element type: a print or an
            // interpolation hole then renders `nil` or the value instead of handing rustc an
            // `Option<T>` with no `Display`. (`pop` is not here: outside an optional context
            // it is emitted unwrapped.)
            ExprKind::MethodCall(recv, method, margs)
                if matches!((method.as_str(), margs.len()), ("first" | "last", 0) | ("find", 1))
                    && !self.expr_receiver_is_known_user_type(recv) =>
            {
                match self.resolve_expr_type(recv)?.without_mut() {
                    Type::Array(inner) | Type::ArrayN(inner, _) | Type::ArrayNExpr(inner, _) =>
                        Some(Type::Optional(Box::new(inner.without_mut().clone()))),
                    _ => None,
                }
            }
            ExprKind::MethodCall(recv, method, _)
                if matches!(method.as_str(), "sum" | "min" | "max") =>
            {
                match self.resolve_expr_type(recv)?.without_mut() {
                    Type::Array(inner) | Type::ArrayN(inner, _) | Type::ArrayNExpr(inner, _)
                        | Type::LabeledArray(inner, _) => Some((**inner).clone()),
                    _ => None,
                }
            }
            // Element-preserving array methods keep the receiver's array type, so
            // `let sorted = arr.sorted()` then `sorted[0] as float64` resolves its element.
            ExprKind::MethodCall(recv, method, _)
                if matches!(method.as_str(), "sorted" | "reversed" | "clone")
                    && matches!(self.resolve_expr_type(recv).as_ref().map(Type::without_mut),
                        Some(Type::Array(_) | Type::ArrayN(..) | Type::ArrayNExpr(..))) =>
            {
                self.resolve_expr_type(recv).map(|t| t.without_mut().clone())
            }
            // `dict.get(k)` is the (possibly missing) value type `V?`.
            ExprKind::MethodCall(recv, method, _) if method == "get"
                && matches!(self.resolve_expr_type(recv).as_ref().map(Type::without_mut), Some(Type::Dict(..))) =>
            {
                match self.resolve_expr_type(recv)?.without_mut() {
                    Type::Dict(_, v) => Some(Type::Optional(Box::new(v.without_mut().clone()))),
                    _ => None,
                }
            }
            ExprKind::OptionalMethodCall(recv, method, _) if method == "get" => {
                let inner_opt = self.resolve_expr_type(recv)?;
                let inner_ty = match inner_opt.without_mut() {
                    Type::Optional(inner) => inner.without_mut(),
                    other => other,
                };
                match inner_ty {
                    Type::Dict(_, v) => Some(Type::Optional(Box::new(v.without_mut().clone()))),
                    _ => None,
                }
            }
            ExprKind::OptionalMethodCall(recv, method, _) => {
                let inner_opt = self.resolve_expr_type(recv)?;
                let inner_ty = match inner_opt.without_mut() {
                    Type::Optional(inner) => inner.without_mut(),
                    other => other,
                };
                let owner = receiver_type_name(inner_ty)?;
                let ret = self.struct_method_return_types.get(&format!("{}::{}", owner, method))?.clone();
                match ret {
                    Type::Optional(_) => Some(ret),
                    other => Some(Type::Optional(Box::new(other))),
                }
            }
            ExprKind::OptionalField(recv, field) => {
                let inner_opt = self.resolve_expr_type(recv)?;
                let inner_ty = match inner_opt.without_mut() {
                    Type::Optional(inner) => inner.without_mut(),
                    other => other,
                };
                let owner = receiver_type_name(inner_ty)?;
                let fty = self.struct_fields.get(owner.as_str())?
                    .iter().find(|(fname, _)| fname == field)
                    .map(|(_, fty)| fty.clone())?;
                match fty {
                    Type::Optional(_) => Some(fty),
                    other => Some(Type::Optional(Box::new(other))),
                }
            }
            // `dict.keys()` / `dict.values()` are arrays of the key / value type, so an
            // unannotated `let id = ks[i]` over them resolves to the (primitive) key type.
            ExprKind::MethodCall(recv, method, _) if matches!(method.as_str(), "keys" | "values")
                && matches!(self.resolve_expr_type(recv).as_ref().map(Type::without_mut), Some(Type::Dict(..))) =>
            {
                match self.resolve_expr_type(recv)?.without_mut() {
                    Type::Dict(k, v) => Some(Type::Array(Box::new(
                        if method == "keys" { k.without_mut().clone() } else { v.without_mut().clone() }))),
                    _ => None,
                }
            }
            ExprKind::MethodCall(recv, method, _) => {
                // A call through a trait object (a trait-typed local/param/field) is typed by the
                // trait's own declaration.
                let owner = self.resolve_expr_struct_type(recv).or_else(|| {
                    self.resolve_expr_type(recv).as_ref().and_then(receiver_type_name)
                        .filter(|n| self.trait_method_names.contains_key(n.as_str()))
                })?;
                self.struct_method_return_types.get(&format!("{}::{}", owner, method)).cloned()
            }
            _ => None,
        }
    }

    /// `inner as ty` is a checked downcast of a trait object when `inner`'s static type is a
    /// bare declared trait and `ty` names a user struct/enum: `(trait, how it is held, target)`.
    /// See `downcast.rs` and docs/book.md, "Downcasting a trait object".
    pub(crate) fn trait_downcast_source(&self, inner: &Expr, ty: &Type)
        -> Option<(String, crate::downcast::TraitHandle, String)>
    {
        let target = crate::downcast::cast_target_name(ty)?;
        if !self.type_traits.is_concrete(target) { return None; }
        let src_ty = self.resolve_expr_type(inner)?;
        let (tr, handle) = crate::downcast::trait_object_source(
            &src_ty, &|n| self.trait_method_names.contains_key(n))?;
        Some((tr, handle, target.to_string()))
    }

    /// Rust for `src as A` on a trait object: `src.boring_as_any().downcast_ref::<A>().cloned()`
    /// (`Option<A>`; `src` is reached through `Box`/`Arc`/`&` by auto-deref, through the lock
    /// for an `'actor`). `None` when the cast is not a trait-object downcast. A target that does
    /// not implement the trait, or a trait object behind an unsupported qualifier, is a
    /// transpile error instead of invalid Rust.
    pub(crate) fn emit_trait_downcast(&self, inner: &Expr, src: &str, ty: &Type) -> Option<String> {
        use crate::downcast::TraitHandle;
        let (tr, handle, target) = self.trait_downcast_source(inner, ty)?;
        if !self.type_traits.implements(&target, &tr) {
            self.push_error(inner.line, inner.col, format!(
                "cannot downcast a `{tr}` to `{target}`: `{target}` does not implement `{tr}`, so the cast could never succeed"));
            return Some("None".into());
        }
        let rust_target = normalize_type_name(&target, self.use_rc_str());
        let tail = format!("boring_as_any().downcast_ref::<{rust_target}>().cloned()");
        Some(match handle {
            TraitHandle::Plain | TraitHandle::Shared => format!("{src}.{tail}"),
            TraitHandle::Actor => match self.config.threading {
                crate::transpiler::ThreadingMode::Single => format!("{src}.borrow().{tail}"),
                crate::transpiler::ThreadingMode::Multi => format!("{src}.lock().unwrap().{tail}"),
            },
            TraitHandle::Unsupported => {
                self.push_error(inner.line, inner.col, format!(
                    "cannot downcast a `{tr}` held behind this qualifier (only a plain, `'shared` or `'actor` trait object can be downcast)"));
                return Some("None".into());
            }
        })
    }

    /// The declared type of a bare identifier that resolves to an implicit `self.field`
    /// access — i.e. `name` is one of the current struct's own fields, referenced without
    /// an explicit `self.` prefix, and not shadowed by a local variable/parameter of the
    /// same name. Mirrors the precedence rule `emit_expr`'s `ExprKind::Var` arm already
    /// applies when lowering such a reference to `self.<name>` Rust code — this lets
    /// codegen paths that need to inspect the iterable/subject's *type* before `emit_expr`
    /// renders anything (for-loop and match borrow-safety, see `resolve_self_field_type`
    /// below) recognize the same implicit-self-field case. `None` for a genuine local, a
    /// method-type-param, or any name that isn't a field of `self_type` at all.
    pub(crate) fn bare_self_field_type(&self, name: &str) -> Option<Type> {
        if self.known_local_vars.contains(name) { return None; }
        let struct_name = self.self_type.as_ref()?;
        self.struct_fields.get(struct_name.as_str())?
            .iter().find(|(f, _)| f == name)
            .map(|(_, ty)| ty.clone())
    }

    /// Is bare `name` an implicit-self `[T]`/`{K=V}`/`{T}` field (behind `&self`, so it can't
    /// be moved out) whose type is `Clone`? Not for a field holding a plain trait object
    /// (`[Trait]` is `Vec<Box<dyn Trait>>`, not `Clone`): that is read in place.
    pub(crate) fn bare_self_field_collection_needs_clone(&self, name: &str) -> bool {
        self.bare_self_field_type(name).is_some_and(|t| {
            matches!(t.without_mut(), Type::Array(_) | Type::Dict(..) | Type::Set(_))
                && !self.type_holds_dyn(&t, false, &mut vec![])
        })
    }

    /// The declared type of `expr` when it names one of the struct's own fields under a
    /// borrowed `self` — either written explicitly (`self.field`) or bare (`field`, via
    /// `bare_self_field_type` above). `None` for anything else: a field of some other
    /// object (`other.field`), a local variable, a method-call result, etc.
    ///
    /// Used by for-loop/match codegen to detect "the iterated/matched expression is a
    /// field only borrowed through `&self`/`&mut self`, never safe to move out of or bind
    /// by value directly" — see docs/self-field-loop-match-borrow-bug.md. Before this
    /// existed, that borrow-safety check only recognized the explicit `self.field`
    /// spelling (`ExprKind::Field`); the far more common bare spelling (`field`, parsed as
    /// a plain `ExprKind::Var` exactly like a real local variable) fell through
    /// undetected, so a `for`/`match` directly over a bare field never got the
    /// clone-before-consuming treatment its explicit-`self.`-prefixed twin already got.
    pub(crate) fn resolve_self_field_type(&self, expr: &Expr) -> Option<Type> {
        match &expr.kind {
            ExprKind::Field(obj, field) if matches!(&obj.kind, ExprKind::Var(v) if v == "self") => {
                let struct_name = self.self_type.as_ref()?;
                self.struct_fields.get(struct_name.as_str())?
                    .iter().find(|(f, _)| f == field)
                    .map(|(_, ty)| ty.clone())
            }
            ExprKind::Var(v) => self.bare_self_field_type(v),
            _ => None,
        }
    }

    /// Fallback for `external_fn_arg_borrows`'s receiver-type lookup when `resolve_expr_struct_type`
    /// declines. That function deliberately resolves only a Boring-*known* user struct/enum type
    /// (`is_known_user_type`/`struct_fields`) — by design, to avoid misattributing one type's
    /// method/field to an unrelated type that happens to share a name (see its own doc comment
    /// and `is_known_user_type`'s). An `[external_fns]` whitelist entry is keyed on the opposite
    /// case: a type Boring never parsed a `struct`/`enum` for at all (a real external crate type
    /// like `zip`'s `ZipFile`), so its name can only come from the variable's own explicit type
    /// annotation (tracked in `var_types` for *any* named type, known-user or not — see
    /// `emit_let.rs`'s unconditional `self.var_types.insert(s.name.clone(), ty.clone())` for a
    /// `let`/`var` with an explicit annotation), never from `struct_fields`.
    ///
    /// Deliberately narrow: only a plain `Var` receiver, only when it carries a bare
    /// `Type::Named(..)` annotation. `[external_fns]`'s only documented receiver shape is a local
    /// variable declared with the external type's name (`let ZipFile entry = ...`) — this doesn't
    /// attempt `self`/field-access/array-index resolution the way `resolve_expr_struct_type` does
    /// for genuine user types, since there's no realistic external-type equivalent of "a struct
    /// field typed as some other external type" in the cases this table exists for.
    ///
    /// Also follows a *chain* on a temporary — `Render.new(src).format(f).render(sc, g)` — where
    /// the receiver of each later call is itself an external call, with no local to read an
    /// annotation from. The result type of such a call is tracked under the builder-pattern
    /// assumption that it is `Self` (so the next call resolves against the same type's
    /// `[external_fns]` entries): a static call `T.new/default/from*/with*(..)` on a type name
    /// that is not a local (or any static call with an `[external_fns]` entry), or any method call
    /// on an already-tracked receiver. A wrong guess is harmless — it only ever selects a table key, so a chained call
    /// that isn't in the table is emitted exactly as before.
    pub(crate) fn resolve_expr_external_type_name(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Var(v) => {
                if let Some(Type::Named(n)) = self.local_type(v.as_str()) {
                    return Some(n.clone());
                }
                None
            }
            ExprKind::MethodCall(obj, method, _) => {
                let rust_method = camel_to_snake(method);
                if let ExprKind::Var(t) = &obj.kind {
                    let is_type_path = t.chars().next().is_some_and(|c| c.is_uppercase())
                        && !self.has_local_type(t.as_str())
                        && !self.known_local_vars.contains(t.as_str())
                        && !self.is_known_user_type(t);
                    if !is_type_path { return None; }
                    let ctor_like = rust_method == "new" || rust_method == "default"
                        || rust_method.starts_with("from") || rust_method.starts_with("with");
                    return (ctor_like || self.external_fn_arg_borrows(t, &rust_method).is_some())
                        .then(|| t.clone());
                }
                // Any further call on a tracked external receiver keeps the type (builder
                // pattern; `format`/`offset` need no table entry of their own to stay in the chain).
                self.resolve_expr_external_type_name(obj)
            }
            _ => None,
        }
    }

    /// A list literal passed to a `"&"` slot of an `[external_fns]` entry (`Render.new([Source.Outline])`
    /// with `"Render::new" = ["&"]`) would emit `Render::new(&vec![..])`: a temporary dropped at the end
    /// of the statement while the call's result may still borrow it (E0716). Collects each such
    /// literal reachable from `expr` (through call receivers/arguments, not into closures) so
    /// `emit_stmt` can bind it to a hidden local in the enclosing block first.
    pub(crate) fn collect_external_borrowed_arrays<'a>(&self, expr: &'a Expr, out: &mut Vec<&'a Expr>) {
        match &expr.kind {
            ExprKind::MethodCall(obj, method, args) => {
                self.collect_external_borrowed_arrays(obj, out);
                for a in args { self.collect_external_borrowed_arrays(&a.value, out); }
                let rust_method = camel_to_snake(method);
                let qualifier = match &obj.kind {
                    ExprKind::Var(t) if t.chars().next().is_some_and(|c| c.is_uppercase())
                        && !self.has_local_type(t.as_str())
                        && !self.known_local_vars.contains(t.as_str())
                        && !self.is_known_user_type(t) => Some(t.clone()),
                    _ => self.resolve_expr_external_type_name(obj),
                };
                let Some(borrows) = qualifier.and_then(|q| self.external_fn_arg_borrows(&q, &rust_method)) else { return };
                for (i, a) in args.iter().enumerate() {
                    if borrows.get(i).map(String::as_str) == Some("&")
                        && matches!(&a.value.kind, ExprKind::Array(e) if !e.is_empty())
                    {
                        out.push(&a.value);
                    }
                }
            }
            ExprKind::Call(c, args) => {
                self.collect_external_borrowed_arrays(c, out);
                for a in args { self.collect_external_borrowed_arrays(&a.value, out); }
            }
            ExprKind::Field(x, _) | ExprKind::Cast(x, _) | ExprKind::UnaryOp(_, x) => {
                self.collect_external_borrowed_arrays(x, out)
            }
            _ => {}
        }
    }

    /// Emits `let __ext_L_C = vec![..];` for every literal `collect_external_borrowed_arrays` finds
    /// in `expr`, and records the name so the literal then emits as that local (and the call
    /// borrows it as `&__ext_L_C`, which outlives the statement).
    pub(crate) fn hoist_external_borrowed_arrays(&mut self, expr: &Expr) {
        let mut found = Vec::new();
        self.collect_external_borrowed_arrays(expr, &mut found);
        for arr in found {
            let key = (arr.line, arr.col);
            if self.hoisted_ext_arrays.borrow().contains_key(&key) { continue; }
            let code = self.emit_expr(arr);
            let name = format!("__ext_{}_{}", arr.line, arr.col);
            self.line(&format!("let {} = {};", name, code));
            self.hoisted_ext_arrays.borrow_mut().insert(key, name);
        }
    }

    /// Is `name` a real user-declared type (struct or enum)? The shared "is this receiver a
    /// user type with its own members, or should builtin Iterator/collection name tables
    /// apply?" check — used by both method-call dispatch (`is_user_struct_receiver` below)
    /// and field-access dispatch (`map_field` call sites in emit_expr.rs/emit_top.rs) so a
    /// user method/field named `position`, `count`, `find`, etc. always wins over the
    /// same-named builtin adapter, on structs AND enums alike. Before this existed, every
    /// such check consulted `struct_fields` alone, so an enum receiver (which is never a key
    /// in `struct_fields`) silently fell through to the builtin tables no matter what it
    /// actually declared.
    pub(crate) fn is_known_user_type(&self, name: &str) -> bool {
        self.struct_fields.contains_key(name) || self.all_enum_types.contains(name)
            // A bare trait name in type position (dynamic dispatch, `Box<dyn Trait>` —
            // see docs/book.md "Traits as types"): its receiver's members are its own
            // declared trait methods, same as a concrete struct/enum, so it needs the
            // same "dispatch through my own declared members" treatment — otherwise a
            // trait-typed receiver's method calls fall through to the generic
            // camelCase→snake_case fallback instead of being preserved verbatim.
            || self.trait_method_names.contains_key(name)
    }

    /// Resolves whether `obj`'s receiver type is a known user struct/enum — i.e. whether the
    /// call should dispatch through its own declared members rather than any of the
    /// Vec/HashMap/HashSet/String/Iterator-name-only special cases (`try_emit_array_special_method`
    /// and `emit_method_call_fallback`'s `is_user_struct_receiver`). Shared between the two so a
    /// user struct/enum method named `min`/`max`/`sum`/`count`/`indexOf`/`position`/etc. is never
    /// hijacked by a same-named builtin adapter that runs earlier in the dispatch chain and, unlike
    /// `try_emit_dict_method`/`try_emit_set_method`/`try_emit_string_method`, used to have no
    /// receiver-type guard of its own at all — it fired on method name (and sometimes arg shape)
    /// alone, for any receiver.
    pub(crate) fn expr_receiver_is_known_user_type(&self, obj: &Expr) -> bool {
        match &obj.kind {
            ExprKind::Var(v) => {
                if v == "self" {
                    // Inside a method body, self_type names the current struct/enum.
                    self.self_type.as_deref()
                        .map(|t| self.is_known_user_type(t))
                        .unwrap_or(false)
                } else if self.local_type(v.as_str()).is_some_and(Self::is_weak_qualified) {
                    // A `T'weak` local is a `Weak<T>`, not a `T`: its only operations are
                    // `.upgrade()`/`.clone()` (see the checker's `'weak` rule), so it must go
                    // through `map_method` (which unwraps `upgrade()`'s `Option`), never be
                    // dispatched verbatim as a user-struct method.
                    false
                } else {
                    // `var_struct_types` is the primary source (also gates the
                    // mut/content-mutation diagnostics), but it's only reliably populated for
                    // *struct*-typed vars in some binding shapes -- an enum bound via a bare
                    // unit-variant reference (`let b = Bar.B`, parsed as `ExprKind::Field`, not
                    // `MethodCall` -- see `parse_postfix_inner`) is never routed through any of
                    // the `var_struct_types.insert` call sites, only through `var_types`
                    // (emit_let.rs's "Track enum type for variables initialized from enum
                    // constructors"). Fall back to `var_types` for exactly that case, mirroring
                    // the same struct-then-enum fallback emit_expr.rs's field-access `is_getter`
                    // check already uses. Also fall back to `transparent_wrapper_inner_name` so a
                    // Bevy system parameter declared `Res<T>`/`ResMut<T>`/`Single<T, F>`/`Mut<T>`
                    // resolves to `T` the same way `resolve_expr_struct_type` already does --
                    // otherwise a call like `widgets.remove(...)` on a `mut ResMut<Widgets>
                    // widgets` parameter falls through to the builtin Vec/HashMap/HashSet
                    // `.remove` codegen below instead of dispatching to `Widgets`'s own `remove`
                    // method, even though the wrapper is fully deref-transparent to `Widgets`.
                    let type_name = self.local_struct(v)
                        .or_else(|| self.local_type(v.as_str()).and_then(receiver_type_name))
                        .or_else(|| self.local_type(v.as_str())
                            .and_then(transparent_wrapper_inner_name)
                            .map(|n| n.to_string()));
                    type_name.map(|t| self.is_known_user_type(t.as_str())).unwrap_or(false)
                }
            }
            ExprKind::Field(..) | ExprKind::Index(..) | ExprKind::Call(..) | ExprKind::MethodCall(..) => self.resolve_expr_struct_type(obj)
                .map(|t| self.is_known_user_type(t.as_str()))
                .unwrap_or(false),
            _ => false,
        }
    }

    /// Whether `obj` is a "path receiver" — a module/type path (`mem.swap(...)`,
    /// `mpsc.channel(32)`, `tokio::time.sleep()`) rather than an instance value being called
    /// through `.method()`. Standalone duplicate of the heuristic `emit_method_call_fallback`
    /// computes inline for its own `is_path_receiver` local (kept as a literal copy rather
    /// than a shared extraction so a change to either site can't silently affect the other):
    /// `self`/a known local var/a top-level constant is never a path even if it happens to be
    /// uppercase; a lowercase bare identifier is a path unless it's an implicit `self.<field>`
    /// access; anything else is a path only when its emitted form contains `::` and doesn't
    /// look like a call/struct-literal result.
    ///
    /// Used as an early-return guard by dispatchers (`try_emit_array_special_method`) whose
    /// builtin method tables key purely on method *name* (`take`, `drop`, `any`, `count`, ...)
    /// with no receiver-type check of their own — without this guard, an external free
    /// function whose name happens to collide with one of those (the motivating case:
    /// `mem.take(t)`, meant as `std::mem::take`, was being rewritten into
    /// `mem.iter().cloned().take(...)`, a plain Vec adapter applied to the `mem` module path)
    /// would be misidentified as a collection method purely by name — the same
    /// false-positive-by-name bug class `expr_receiver_is_known_user_type`'s doc comment
    /// already documents for the "user struct/enum" receiver shape, just for the "external
    /// free function" receiver shape instead.
    pub(crate) fn expr_is_path_receiver(&self, obj: &Expr) -> bool {
        match &obj.kind {
            ExprKind::Var(v) => {
                if v == "self"
                    || self.known_local_vars.contains(v.as_str())
                    || self.user_top_level_names.contains(v.as_str())
                    || (self.in_ecs_query && matches!(v.as_str(), "commands" | "input" | "time" | "resource" | "ecs"))
                    || (self.in_ecs_query && self.ecs_resource_vars.contains(v.as_str()))
                {
                    false
                }
                else if v.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) { true }
                else {
                    let is_struct_field = self.self_type.as_ref()
                        .and_then(|sn| self.struct_fields.get(sn.as_str()))
                        .map(|fields| fields.iter().any(|(f, _)| f == v.as_str()))
                        .unwrap_or(false);
                    !is_struct_field
                }
            }
            _ => {
                let obj_s = self.emit_expr(obj);
                obj_s.contains("::") && !obj_s.ends_with(')') && !obj_s.ends_with('}')
            }
        }
    }

    /// Returns true when an expression is likely to produce an `Option<T>` value,
    /// used to avoid wrapping Option-chain methods in `.iter().cloned().collect()`
    /// (`try_emit_option_chain_method`). Was a free function in helpers.rs; moved to a
    /// `&self` method (and given the `expr_receiver_is_known_user_type` guard below) once
    /// a user struct/enum method sharing one of these names (`and_then`, `map`, `filter`,
    /// ...) was found to be misidentified as an Option chain purely by name — e.g. a
    /// struct with its own `.and_then()` had `x.and_then(f).map(g)` treated as an Option
    /// chain regardless of `x`'s actual type.
    pub(crate) fn is_option_expr(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::OptionalMethodCall(..) | ExprKind::OptionalField(..) => true,
            ExprKind::MethodCall(recv, method, args) | ExprKind::Pipe(recv, method, args) => {
                // A call whose own receiver is a known user struct/enum is never guessed to
                // be Option-shaped from name alone — its methods are real declared members,
                // not Option's, whatever they happen to be named.
                if self.expr_receiver_is_known_user_type(recv) { return false; }
                // Unambiguously Option-producing (not Vec methods):
                const OPTION_ONLY: &[&str] = &["and_then", "or_else", "flatten", "as_ref", "as_deref"];
                if OPTION_ONLY.contains(&method.as_str()) { return true; }
                // Also unambiguous, but easy to mistake for the "ambiguous" bucket below:
                // these names exist on Vec *and* happen to read like Option methods, but
                // Boring's own native array/dict surface declares every one of them `T?`/`V?`
                // (docs/book.md's Built-in Types & Functions Reference — array.pop/first/
                // last/find, dict.get) regardless of the receiver's shape. Unlike the truly
                // ambiguous names just below, there is no Boring-native meaning of
                // `pop`/`first`/`last`/`find` that returns a bare (non-Optional) value,
                // so — unlike those — they don't need a receiver check at all. Found wiring
                // `boring.collections`'s `Stack<T>`/`Queue<T>` (docs/cross-project-code-
                // sharing-gap.md's stdlib work): `def T? pop(): items.pop()` was getting a
                // spurious extra `Some(...)` wrapped around the already-`Option<T>` `Vec::
                // pop()` call, because this function said "not proven Optional" for a plain
                // array receiver.
                const ALWAYS_OPTION: &[&str] = &["pop", "first", "last", "find", "parseInt", "parseFloat", "parseFloat16", "parseFloat32"];
                if ALWAYS_OPTION.contains(&method.as_str()) { return true; }
                // `indexOf` is `int?` on the built-in array and string; a user type may
                // declare its own with another return type, hence the receiver check.
                if method == "indexOf" && args.len() == 1
                    && (self.array_elem_type(recv).is_some() || self.expr_is_string_receiver(recv)) {
                    return true;
                }
                // `get(k)` (1-arg dict form, try_emit_dict_method) is the same story as the
                // names above -- always Option<T>. The 2-arg `get(k, default)` form unwraps
                // instead (`.unwrap_or(default)`), so only the 1-arg call is unconditionally
                // Option-shaped; the 2-arg form falls through to `false` below.
                if method == "get" && args.len() == 1 { return true; }
                // Genuinely ambiguous (exists on both Vec/iterator and Option with different
                // return shapes): propagate — only treat as Option if the receiver is itself
                // Option-like.
                const MAYBE_OPTION: &[&str] = &["filter", "map", "next", "cloned", "copied"];
                if MAYBE_OPTION.contains(&method.as_str()) {
                    return self.is_option_expr(recv);
                }
                false
            }
            ExprKind::Var(name) => name.ends_with('?'),
            _ => false,
        }
    }

    /// The declared `Type` of an arbitrary expression, where statically knowable — a
    /// known local var's own declared type (`var_types`), an implicit `self.field`
    /// bare-name reference's field type (mirrors `emit_expr`'s own implicit-self
    /// lowering — a struct method body's bare `mutation` meaning `self.mutation`), or
    /// an explicit field-access chain's field type (via `resolve_expr_struct_type` on
    /// the receiver). `None` for anything else a caller can't cheaply resolve a
    /// declared type for (method-call results, literals, ...) — those callers should
    /// treat `None` as "not statically knowable here", not as "definitely not
    /// Optional". Used by `register_if_let_clause_bindings` (emit_match.rs) to
    /// propagate an `if let`/`elif let` binding's inner type from its source
    /// expression, including sources plain `var_types`-only lookups can't see.
    pub(crate) fn resolve_expr_declared_type(&self, expr: &Expr) -> Option<Type> {
        match &expr.kind {
            ExprKind::Var(v) if v == "self" => None,
            ExprKind::Var(v) => {
                if let Some(t) = self.local_type(v.as_str()) { return Some(t.clone()); }
                if !self.known_local_vars.contains(v.as_str()) {
                    let sn = self.self_type.as_ref()?;
                    let (_, fty) = self.struct_fields.get(sn.as_str())?
                        .iter().find(|(fname, _)| fname == v)?;
                    return Some(fty.clone());
                }
                None
            }
            ExprKind::Field(obj, field_name) => {
                let sn = self.resolve_expr_struct_type(obj)?;
                let (_, fty) = self.struct_fields.get(sn.as_str())?
                    .iter().find(|(fname, _)| fname == field_name)?;
                Some(fty.clone())
            }
            // `outer[key]`'s declared type is `outer`'s own declared element/value
            // type (`index_element_type` — array element or dict value, one level
            // stripped). Recurses through `resolve_expr_declared_type` on `obj` so a
            // chained `outer[k1][k2]` (dict-of-dicts) resolves too — needed by
            // `expr_is_dict` to recognize a nested dict index as itself dict-shaped
            // for double-index assignment codegen (`local_table[k1][k2] = v`).
            ExprKind::Index(obj, _) => {
                self.resolve_expr_declared_type(obj)?
                    .without_mut()
                    .index_element_type()
                    .cloned()
            }
            _ => None,
        }
    }

    /// Is `expr`'s own *declared* type statically known to already be `Option<T>` —
    /// a field read of a `T?`-declared field (explicit `obj.field` or an implicit
    /// bare-field self-reference), or a call to a function/method whose declared
    /// return type is `T?`? Consulted by every "auto-wrap a `T?`-context value in
    /// `Some(...)`" call site (`emit_stmt.rs`'s tail-return, `emit_flow.rs`'s
    /// `return`, `emit_expr.rs`'s plain-assignment wrap, and `emit_let.rs`'s
    /// `emit_let_value_optional`) so none of them re-wraps an already-`Option<T>`
    /// value into `Option<Option<T>>` — see docs/option-return-double-some-wrap-bug.md
    /// for the three repros this closes. Deliberately declared-type-only (no
    /// string-sniffing of the emitted Rust, unlike each call site's own
    /// `Some(`/`.ok()`/`optional_vars` checks) so it's safe to share verbatim: it
    /// only trusts `struct_fields`/`fn_return_types`/`struct_method_return_types`,
    /// which are already fully populated by the time any of these sites run.
    ///
    /// Uses `resolve_expr_struct_type` for the method-call receiver, not a bare
    /// `ExprKind::Var` check — that also covers a non-var receiver like
    /// `items[0].as_str()` (an `Index` expr), which a `Var`-only check misses.
    pub(crate) fn expr_is_declared_optional(&self, expr: &Expr) -> bool {
        match &expr.kind {
            // A local var already tracked as Optional (explicit annotation or
            // inferred elsewhere), or a bare implicit `self.field` reference
            // (see `emit_expr`'s own `ExprKind::Var` arm) whose field is
            // declared `T?`.
            ExprKind::Var(v) => {
                self.optional_vars.contains(v.as_str())
                    || self.local_type(v.as_str()).map(|t| matches!(t, Type::Optional(_))).unwrap_or(false)
                    || (!self.known_local_vars.contains(v.as_str())
                        && self.self_type.as_ref()
                            .and_then(|sn| self.struct_fields.get(sn.as_str()))
                            .and_then(|fs| fs.iter().find(|(n, _)| n == v))
                            .map(|(_, ty)| matches!(ty, Type::Optional(_)))
                            .unwrap_or(false))
            }
            // Explicit field access (`self.next`, `obj.field`, a longer chain) on a
            // known struct whose field is declared `T?`.
            ExprKind::Field(obj, field_name) => self.resolve_expr_struct_type(obj)
                .and_then(|sn| self.struct_fields.get(sn.as_str()))
                .and_then(|fs| fs.iter().find(|(n, _)| n == field_name))
                .map(|(_, ty)| matches!(ty, Type::Optional(_)))
                .unwrap_or(false),
            // Free-function call whose declared return type is `T?`.
            ExprKind::Call(callee, _) => matches!(&callee.kind, ExprKind::Var(fn_name)
                if self.fn_return_types.get(fn_name.as_str())
                    .map(|t| matches!(t, Type::Optional(_))).unwrap_or(false)),
            // Method call whose receiver resolves to a known struct and whose
            // declared method return type is `T?` — any receiver shape, not just
            // a bare local var.
            ExprKind::MethodCall(recv, method, _) => self.resolve_expr_struct_type(recv)
                .map(|sty| self.struct_method_return_types
                    .get(&format!("{}::{}", sty, method))
                    .map(|t| matches!(t, Type::Optional(_)))
                    .unwrap_or(false))
                .unwrap_or(false),
            _ => false,
        }
    }

    /// Checks whether an arbitrary expression produces an `Option<T>` (or `nil` / `None`).
    pub(crate) fn expr_produces_optional(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Nil => true,
            _ if is_try_optional(expr) => true,
            ExprKind::Call(callee, _) => {
                if let ExprKind::Var(v) = &callee.kind {
                    if v == "some" {
                        return true;
                    }
                    if self.fn_return_types.get(v.as_str()).map(|t| matches!(t, Type::Optional(_))).unwrap_or(false) {
                        return true;
                    }
                }
                self.expr_is_declared_optional(expr)
                    || matches!(self.resolve_expr_type(expr).as_ref().map(Type::without_mut), Some(Type::Optional(_)))
            }
            ExprKind::Var(v) => {
                self.optional_vars.contains(v.as_str())
                    || self.local_type(v.as_str()).map(|t| matches!(t, Type::Optional(_))).unwrap_or(false)
                    || v.ends_with('?')
                    || self.bare_self_field_type(v).map(|t| matches!(t, Type::Optional(_))).unwrap_or(false)
            }
            ExprKind::Field(obj, fname) => {
                let sn = self.resolve_expr_struct_type(obj);
                sn.and_then(|sn| self.struct_fields.get(sn.as_str()))
                    .and_then(|fs| fs.iter().find(|(n, _)| n == fname))
                    .map(|(_, ty)| matches!(ty, Type::Optional(_)))
                    .unwrap_or(false)
                    || self.expr_is_declared_optional(expr)
                    || matches!(self.resolve_expr_type(expr).as_ref().map(Type::without_mut), Some(Type::Optional(_)))
            }
            ExprKind::MethodCall(recv, method, _) => {
                if self.is_option_expr(expr) {
                    return true;
                }
                if let Some(sn) = self.resolve_expr_struct_type(recv) {
                    if self.struct_method_return_types
                        .get(&format!("{}::{}", sn, method))
                        .map(|t| matches!(t, Type::Optional(_)))
                        .unwrap_or(false)
                    {
                        return true;
                    }
                }
                self.expr_is_declared_optional(expr)
                    || matches!(self.resolve_expr_type(expr).as_ref().map(Type::without_mut), Some(Type::Optional(_)))
            }
            ExprKind::OptionalField(..) | ExprKind::OptionalMethodCall(..) => true,
            ExprKind::If(if_stmt) => {
                if_stmt.branches.iter().any(|(_, b)| self.body_produces_optional(b))
                    || if_stmt.else_body.as_ref().map(|b| self.body_produces_optional(b)).unwrap_or(false)
            }
            ExprKind::Match(match_stmt) => {
                match_stmt.arms.iter().any(|arm| match &arm.body {
                    crate::ast::MatchBody::Expr(e) => self.expr_produces_optional(e),
                    crate::ast::MatchBody::Block(stmts) => self.body_produces_optional(stmts),
                })
            }
            ExprKind::Block(stmts) | ExprKind::Do(stmts) => self.body_produces_optional(stmts),
            _ => {
                self.is_option_expr(expr)
                    || self.expr_is_declared_optional(expr)
                    || matches!(self.resolve_expr_type(expr).as_ref().map(Type::without_mut), Some(Type::Optional(_)))
            }
        }
    }

    /// Checks whether the tail of a statement slice produces an `Option<T>` (or `nil` / `None`).
    pub(crate) fn body_produces_optional(&self, body: &[Stmt]) -> bool {
        match body.last() {
            Some(Stmt::Expr(e)) => self.expr_produces_optional(e),
            _ => false,
        }
    }

    /// Does `expected` name an enum that actually has a variant called `variant`? Used by
    /// overload resolution (here and in emit_expr.rs's free-function overload lookup) to
    /// judge a `.Variant` argument against a candidate's declared param type.
    /// `infer_overload_expr_type` has no case for `ExprKind::DotIdent` — it returns `None`,
    /// and the overload predicate's `None => true` then "optimistically" treats `.Variant`
    /// as compatible with *every* candidate, so the first one in declaration order wins
    /// regardless of whether its param type actually has that variant. This gives that
    /// predicate a real answer for the `.Variant` case instead of the optimistic default.
    pub(crate) fn dotident_matches_enum_type(&self, variant: &str, expected: &Type) -> bool {
        let base = match expected {
            Type::Named(n) => n.as_str(),
            Type::Qualified(inner, _) => match inner.as_ref() {
                Type::Named(n) => n.as_str(),
                _ => return false,
            },
            _ => return false,
        };
        self.enum_variant_fields.contains_key(&format!("{}::{}", base, variant))
    }

    /// Built-in `fs` module namespace calls — intercepted before any other method-call dispatch.
    fn try_emit_builtin_namespace_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        if let ExprKind::Var(v) = &obj.kind {
            if v == "fs" {
                return Some(self.emit_fs_call(method, args));
            }
            // `kernel.lastChoice(k)`: the backend `k`'s most recent launch ran on. Every kernel
            // target defines `__boring_last_choice` (a multi-target build asks its router).
            if v == "kernel" && method == "backends" && self.is_gpu_target {
                return Some("__boring_backends()".to_string());
            }
            if v == "kernel" && method == "lastChoice" && self.is_gpu_target {
                let kernel = args.first().and_then(|a| match &a.value.kind {
                    ExprKind::Var(name) => self.kernel_vars.get(name.as_str()),
                    _ => None,
                });
                return Some(match kernel {
                    Some(kernel) => format!("__boring_last_choice(\"{kernel}\")"),
                    None => "compile_error!(\"kernel.lastChoice takes a kernel variable\")".to_string(),
                });
            }
        }
        None
    }

    /// `.clone()` pass-through, plus `Task`-cancellation method calls: `Task.cancelled()`
    /// (inside a cancellable `def` task fn), `v.cancel()` on a spawned join-handle var, and
    /// `future.done()` — a non-blocking poll on a `JoinHandle`.
    fn try_emit_clone_and_task_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        // .clone() — pass-through to Rust's Clone trait. Used in .br source when a value
        // needs to be used multiple times (Boring has reference semantics; Rust needs explicit clone).
        if method == "clone" && args.is_empty() {
            let obj_s = self.emit_expr(obj);
            return Some(format!("{}.clone()", obj_s));
        }
        // Task.cancelled() → __task_cancel.cancelled() (inside a cancellable task def fn)
        if method == "cancelled" && args.is_empty() {
            if let ExprKind::Var(v) = &obj.kind {
                if v == "Task" {
                    self.uses_tokio_util.set(true);
                    return Some("__task_cancel.cancelled()".to_string());
                }
            }
        }
        // v.cancel() where v is a join_handle_var → use the cancel token
        if method == "cancel" && args.is_empty() {
            if let ExprKind::Var(v) = &obj.kind {
                if self.join_handle_vars.contains(v.as_str()) {
                    self.uses_tokio_util.set(true);
                    if let Some(cancel_var) = self.cancel_token_vars.get(v.as_str()) {
                        return Some(format!("{}.cancel()", cancel_var));
                    }
                    // Fallback: abort the JoinHandle
                    return Some(format!("{}.abort()", v));
                }
            }
        }
        // Future.done() — non-blocking poll on a JoinHandle
        if method == "done" && args.is_empty() {
            if let ExprKind::Var(v) = &obj.kind {
                if self.task_vars.contains(v.as_str()) || self.join_handle_vars.contains(v.as_str()) {
                    return Some(format!(
                        "tokio::time::timeout(std::time::Duration::ZERO, {}).await.is_ok()",
                        v
                    ));
                }
            }
            // Fallback below covers a JoinHandle/Future reached through a field
            // (`self.handle.done()`) or another expression not tracked in the var-level
            // sets above — but never a known user struct/enum with its own zero-arg
            // `done()` method (e.g. a `Job.done()` status check), which must dispatch
            // through its own declared method instead.
            if self.expr_receiver_is_known_user_type(obj) {
                return None;
            }
            let obj_s = self.emit_expr(obj);
            return Some(format!(
                "tokio::time::timeout(std::time::Duration::ZERO, {}).await.is_ok()",
                obj_s
            ));
        }
        None
    }

    /// Channel operations: sender `.send()` (mpsc/oneshot/watch/broadcast, each with its
    /// own sync-vs-async and error-handling shape), `.subscribe()` on a broadcast sender,
    /// and receiver `.recv()` (oneshot/broadcast/watch). `tx.clone()` needs no special
    /// case — Rust's derived `Clone` handles channel senders natively.
    fn try_emit_channel_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        // Channel sender: `tx.send(value)` → `tx.send(value).await.unwrap()`
        // Use emit_expr_owned so string literals are wrapped in Arc::from(...) to match the
        // channel's Arc<str> item type.
        if method == "send" {
            if let ExprKind::Var(var_name) = &obj.kind {
                if self.channel_senders.contains(var_name.as_str()) {
                    let val = args.first().map(|a| self.emit_expr_owned(&a.value)).unwrap_or_default();
                    // In single-thread mode, local_channel::mpsc::send() is synchronous (not async).
                    let is_single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
                    return Some(if is_single {
                        if self.in_throws || self.in_try_body {
                            format!("{}.send({}).map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?", var_name, val)
                        } else {
                            format!("{}.send({}).expect(\"channel receiver dropped\")", var_name, val)
                        }
                    } else if self.in_throws || self.in_try_body {
                        format!("{}.send({}).await.map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?", var_name, val)
                    } else {
                        format!("{}.send({}).await.expect(\"channel receiver dropped\")", var_name, val)
                    });
                }
                // oneshot/watch senders: non-async, swallow error with .ok()
                if self.oneshot_senders.contains(var_name.as_str())
                    || self.watch_senders.contains(var_name.as_str())
                {
                    let val = args.first().map(|a| self.emit_expr_owned(&a.value)).unwrap_or_default();
                    return Some(format!("{}.send({}).ok()", var_name, val));
                }
                // broadcast sender: single-thread LocalBroadcastSender::send() returns ();
                // multi-thread tokio::sync::broadcast::Sender::send() returns Result.
                if self.broadcast_senders.contains(var_name.as_str()) {
                    let val = args.first().map(|a| self.emit_expr_owned(&a.value)).unwrap_or_default();
                    return Some(if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                        format!("{}.send({})", var_name, val)
                    } else {
                        format!("{}.send({}).ok()", var_name, val)
                    });
                }
            }
        }
        // broadcast tx.subscribe() → tx.subscribe()
        if method == "subscribe" {
            if let ExprKind::Var(var_name) = &obj.kind {
                if self.broadcast_senders.contains(var_name.as_str()) {
                    return Some(format!("{}.subscribe()", var_name));
                }
            }
        }
        // oneshot receiver: rx.recv() → rx.await.unwrap() (consumed once)
        if method == "recv" {
            if let ExprKind::Var(var_name) = &obj.kind {
                if self.oneshot_receivers.contains(var_name.as_str()) {
                    return Some(if self.in_throws || self.in_try_body {
                        format!("{}.await?", var_name)
                    } else {
                        format!("{}.await.expect(\"oneshot channel sender dropped\")", var_name)
                    });
                }
                // broadcast receiver: rx.recv() → rx.recv().await
                // In single-thread mode, LocalBroadcastReceiver::recv() returns T directly (no Result).
                if self.broadcast_receivers.contains(var_name.as_str()) {
                    if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                        return Some(format!("{}.recv().await", var_name));
                    }
                    return Some(if self.in_throws || self.in_try_body {
                        format!("{}.recv().await.map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?", var_name)
                    } else {
                        format!("{}.recv().await.expect(\"broadcast channel error: sender dropped or lagged\")", var_name)
                    });
                }
                // watch receiver: rx.recv() → { rx.changed().await.ok(); rx.borrow().clone() }
                if self.watch_receivers.contains(var_name.as_str()) {
                    return Some(format!("{{ {}.changed().await.ok(); {}.borrow().clone() }}", var_name, var_name));
                }
            }
        }
        None
    }

    /// `TypeName.method(args)` — an enum variant constructor (`Color.Green(x, y)` →
    /// `Color::Green(x, y)`, uppercase-first method name), a registered type/static
    /// method (`Counter.zero()` → `Counter::zero()`), or the camelCase→snake_case
    /// fallback for external Rust types (`Duration.fromMillis(100)`). Returns `None`
    /// when `obj` isn't a type/module path — including a local var that happens to be
    /// uppercase, which must fall through to ordinary instance-method dispatch.
    pub(crate) fn try_emit_type_method_call(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let ExprKind::Var(type_name) = &obj.kind else { return None };
        // A known local variable that happens to start with an uppercase letter
        // (e.g. `var Qh = []`), or a top-level `let` constant (`PADDLE_SIZE`,
        // conventionally UPPER_SNAKE_CASE) -- is still a value, not a type/module path --
        // must fall through to ordinary instance-method dispatch further down, not the
        // `TypeName::method(...)` treatment below. See `emit_expr.rs`'s matching guard on
        // the field-access side (`is_top_level_let_value`) for the same reasoning.
        let is_type = !self.known_local_vars.contains(type_name.as_str())
            && !self.user_top_level_names.contains(type_name.as_str())
            && type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
        if !is_type { return None; }
        let is_variant = method.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
        if is_variant {
            let key = format!("{}::{}", type_name, method);
            if self.enum_variant_fields.contains_key(&key) {
                // Enum variant: `EnumType.Variant(args)` → `EnumType::Variant(...)`
                // Use emit_let_value so string args are coerced to Arc<str>.
                let field_tys = self.enum_variant_field_types.get(&key).cloned().unwrap_or_default();
                let vals: Vec<String> = args.iter().enumerate().map(|(i, a)| {
                    let ty = field_tys.get(i);
                    let raw = self.emit_let_value(ty, &a.value);
                    // enum variant fields are owned — strip the leading `&` that
                    // emit_let_value adds for actor-typed function params, and add .clone()
                    // so the original Arc<Mutex<T>> variable can still be used afterward.
                    let raw = if matches!(ty,
                        Some(Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask))
                    ) {
                        if let Some(stripped) = raw.strip_prefix('&') {
                            format!("{}.clone()", stripped)
                        } else {
                            raw
                        }
                    } else {
                        raw
                    };
                    let rec_key = format!("{}::{}::{}", type_name, method, i);
                    if self.recursive_fields.contains(&rec_key) {
                        if matches!(ty, Some(Type::Optional(_))) {
                            format!("{}.map(Box::new)", raw)
                        } else {
                            format!("Box::new({})", raw)
                        }
                    } else {
                        raw
                    }
                }).collect();
                // When the user defines their own Result<T,E> enum, Rust can't infer
                // both type params from one variant's args. Add turbofish to disambiguate.
                let type_turbofish = if self.user_defines_result && type_name == "Result" {
                    if method == "Ok" { "::<_, ()>" } else { "::<(), _>" }
                } else { "" };
                return Some(format!("{}{}::{}({})", type_name, type_turbofish, method, vals.join(", ")));
            }
        }
        // Type method (lowercase): `Counter.zero()` → `Counter::zero()`
        // For type set methods: `Counter.count(v)` → `Counter::set_count(v)`
        if let Some(sigs) = self.struct_type_method_sigs.get(type_name.as_str()) {
            let (rust_name, is_setter) = sigs.get(method)
                .map(|kind| match kind {
                    TypeMethodKind::Set => (format!("set_{}", method), true),
                    _ => (method.to_string(), false),
                })
                .unwrap_or_else(|| (method.to_string(), false));
            // emit_expr_owned (not emit_expr) so a string-literal argument is coerced to
            // Arc<str>/Rc<str> to match the generated signature (Boring `string` params map
            // to Arc<str>/Rc<str>) -- same reasoning as the user-struct instance-method-call
            // arg coercion elsewhere in this file. Without this, `Foo.make("literal")` against
            // a `type def Foo make(string s)` left the arg as a raw `&'static str`, an
            // `Arc<str>` vs `&str` mismatch confirmed via tests/cases/type_def_typed_throws.br.
            // A `mut` user-struct/enum/collection parameter is lent as `&mut place` (see
            // `is_lent_param`) — the signature `emit_type_method` renders — never cloned.
            let lent: Vec<bool> = self.struct_type_method_params
                .get(&format!("{}::{}", type_name, method))
                .map(|ps| ps.iter().map(|p| self.is_lent_param(p, true)).collect())
                .unwrap_or_default();
            let vals: Vec<String> = args.iter().enumerate().map(|(i, a)| {
                if lent.get(i).copied().unwrap_or(false) {
                    self.emit_lent_arg(&a.value)
                } else {
                    self.emit_expr_owned(&a.value)
                }
            }).collect();
            let _ = is_setter;
            let call = format!("{}::{}({})", type_name, rust_name, vals.join(", "));
            // Propagate `?` when the called type-level method throws -- mirrors the
            // instance-method call-site logic above (`emit_method_call`'s qualified
            // "StructName::method" lookup in `struct_method_throws`). Unlike the instance
            // case, `type_name` here IS the struct name already, so no receiver-type
            // resolution is needed -- just check the qualified key directly.
            let throws = self.struct_method_throws.contains(&format!("{}::{}", type_name, method));
            return Some(if (self.in_throws || self.in_try_body) && throws {
                format!("{}?", call)
            } else {
                call
            });
        }
        // `is_variant` (computed above) is true but the type wasn't found in
        // `enum_variant_fields` -- this is a *genuinely external* enum's tuple
        // variant (`FontSize.Px(33.0)` → `FontSize::Px(33.0)`), one Boring never
        // parsed a declaration for (e.g. from a `use bevy.prelude.*`-style
        // import), so it has no entry to look up. A real Rust method name is
        // never capitalized, so a capitalized `method` here can only ever be a
        // variant (or associated constant) — emit it verbatim. Applying
        // camelCase→snake_case below would silently mangle it (`Px` → `px`,
        // a method that doesn't exist) and only ever produce a bad Rust name,
        // since a genuine external method call never reaches this branch
        // capitalized in the first place.
        if is_variant {
            let vals: Vec<String> = args.iter().map(|a| self.emit_expr(&a.value)).collect();
            return Some(format!("{}::{}({})", type_name, method, vals.join(", ")));
        }
        // Fallback for any uppercase type not registered in the transpiler
        // (external types like Duration, File, Path, BufReader, etc.):
        // `Duration.fromMillis(100)` (Boring camelCase) → `Duration::from_millis(100)` (Rust)
        let rust_method = camel_to_snake(method);
        // A hand-verified (or `boring.toml [external_fns]`-declared) argument-borrow entry for
        // this static call, keyed on the type name itself as the qualifier — e.g.
        // `"Tree::from_str"` for `Tree.from_str(text, opt)` needing `opt: &Options`. This is a
        // *third*, distinct call shape from the two `KNOWN_EXTERNAL_FN_BORROWS` doc comment
        // names (the lowercase-module free-function path and the generic instance-method
        // fallback) — an uppercase `Type.staticMethod(args)` call with no user-registered
        // `struct_type_method_sigs` entry, which reaches here rather than either of those.
        // Found missing via the `resvg::render`/`usvg::Tree::from_str` real-crate repro:
        // `resvg.render(...)` (a free function) got its borrows applied fine, but
        // `Tree.from_str(text, opt)` — same whitelist, same `boring.toml`, just a static
        // Type-call instead — silently emitted `opt` by value, since this function had never
        // been wired to consult the table at all.
        let vals: Vec<String> = {
            match self.external_fn_arg_borrows(type_name, &rust_method) {
                Some(borrows) => Self::apply_arg_borrows(&borrows,
                    args.iter().map(|a| self.emit_expr(&a.value)).collect()),
                None => args.iter().map(|a| self.emit_external_fallback_arg(&a.value)).collect(),
            }
        };
        let call = format!("{}::{}({})", type_name, rust_method, vals.join(", "));
        // Known async static methods need .await (+ ? in throws context) in async context
        if self.in_async && Self::TOKIO_ASYNC_STATIC_TYPE.iter().any(|&m| m == rust_method) {
            // `type_name` may be a dual sync/async stdlib type (`std.net.TcpListener`,
            // `std.fs.File`, ... — see `EXTERNAL_NON_CLONE_TYPES`): the `use` import this
            // file emitted (`emit_use`) always brings in the plain `std::` path, since it
            // can't know at that point whether THIS particular call happens inside an
            // async function — the same imported name can also be called from a sync
            // function elsewhere in the same file. Fully-qualify with tokio's async module
            // here instead of relying on that unqualified `std::`-resolved name, so the
            // `.await` below actually awaits a real `Future` rather than being applied to
            // std's already-resolved `Result` (confirmed via the real-world repro: ROCm
            // target, `std.net.TcpListener.bind(..)` called from a `task:`-using `async
            // fn` — see `tests.rs`'s `tcp_listener_bind_awaits_tokio_form_in_async_fn`).
            let call = match Self::tokio_async_module_for(type_name.as_str()) {
                Some(module) => format!("{module}::{type_name}::{rust_method}({})", vals.join(", ")),
                None => call,
            };
            let awaited = format!("{}.await", call);
            // In throws/try context, propagate the Result error with `?`
            return Some(if self.in_throws || self.in_try_body {
                format!("{}?", awaited)
            } else {
                awaited
            });
        }
        Some(call)
    }

    /// `<observedVar>.subscribe(callback)` — docs/book.md's "'observed" section.
    /// `callback` takes exactly one parameter: a reference to the *same* observed
    /// struct (`value` + `subscribers`) the receiver itself is, supplied fresh at
    /// each notification call — see `BoringObserved::subscribe`'s generated
    /// signature (`mod.rs`'s `emit_observed_prelude`), `impl FnMut(&BoringObserved<V>)
    /// + 'static` (+ `Send + Sync` in multi-thread mode). A reference, deliberately
    /// not a clone: `'actor'observed`/`'guard'observed` could cheaply clone an
    /// Arc-based handle, but `'inline'observed`/`'owned'observed` have no shareable
    /// handle at all (`value` is a bare `T`/`Box<T>`, no `Clone` guaranteed) — a
    ///   borrow is the only representation that works uniformly across all four legal
    ///   base compositions.
    ///
    /// The callback must itself be `'static` (it's stored in `BoringObservedSubs`,
    /// which outlives this statement), but Boring's ordinary closure-literal
    /// transpilation (`emit_expr_closure`, reused here via
    /// `emit_expr_closure_with_observed`) produces a plain borrow-capturing
    /// `|param| { ... }` — correct for a short-lived callee like `forEach`/`map`,
    /// wrong here. Wrapped in `move` plus explicit `Arc`/`Rc` clones for any captured
    /// actor/guard variable, exactly the same technique `emit_task`'s blocking-spawn
    /// closure already uses for the identical `'static` requirement (see the doc
    /// comment there).
    ///
    /// `emit_expr_closure_with_observed` registers the callback's own parameter name
    /// in the closure body's `observed_locals`, keyed on the exact same
    /// `(struct_name, base)` entry the receiver `v` itself resolved to — this is what
    /// lets the callback body read `<param>.value...` (and dispatch method calls
    /// transparently) without ever needing to separately capture `v` or any handle
    /// to it.
    fn try_emit_observed_subscribe(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        if method != "subscribe" { return None; }
        let ExprKind::Var(v) = &obj.kind else { return None };
        let entry = self.observed_locals.get(v.as_str())?.clone();
        self.observed_subscribe_expr(&escape_rust_keyword(v), entry, args)
    }

    /// `self.field.subscribe(callback)` — the struct-field equivalent of
    /// `try_emit_observed_subscribe` above (see `observed_fields`'s doc in `mod.rs`).
    /// Scoped to `self.field` only (not an arbitrary `outer_var.field`) — mirrors a
    /// pre-existing gap in `try_emit_actor_field_method`'s own analogous `'actor` case
    /// (confirmed via a real `cargo build`: `outer_var.field.method()` on a plain
    /// `'actor` field mistranspiles to `.clone().method()`, an E0599 — flagged
    /// separately as its own pre-existing bug, not fixed here; `self.field` access is
    /// unaffected and already correctly supported for `'actor`/`'guard` today).
    fn try_emit_observed_field_subscribe(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        if method != "subscribe" { return None; }
        let (receiver, entry) = self.resolve_observed_field_receiver(obj)?;
        self.observed_subscribe_expr(&receiver, entry, args)
    }

    /// Shared lowering for `<observed>.subscribe(callback)`, where `<observed>` is
    /// either a bare local/param (`escape_rust_keyword(v)`) or a `self.field` access
    /// expression — see the two callers above.
    fn observed_subscribe_expr(&self, receiver: &str, entry: (String, OwnerQual), args: &[Arg]) -> Option<String> {
        let [arg] = args else { return None };
        let ExprKind::Closure(params, _ret_ty, body, throws, task) = &arg.value.kind else { return None };
        // `subscribe()`'s callback must take exactly one parameter — the observed
        // value reference — per the fix described above. A malformed call (wrong
        // arity) still transpiles as best-effort (falls back to the plain,
        // unregistered closure emission) so this diagnostic is the only failure,
        // rather than a confusing downstream Rust type error.
        if params.len() != 1 {
            self.push_error(arg.value.line, arg.value.col, format!(
                "`subscribe()`'s callback must take exactly one parameter (a reference \
                 to the observed value itself, e.g. `.subscribe((obj): ...)`) — got {} \
                 parameter(s)",
                params.len()
            ));
        }
        let param_name = params.first().map(|p| p.name.as_str());
        let inner = match param_name {
            Some(name) => self.emit_expr_closure_with_observed(params, body, *throws, *task, Some((name, entry))),
            None => self.emit_expr_closure(params, body, *throws, *task),
        };
        // `inner` is `"|param| { ... }"` or `"|param| expr"` — even after
        // `emit_stmt_inline`'s own `Assign`/`QuestionAssign` void-suppression (see its
        // doc comment), don't rely on `inner` being unit-returning here: an `Expr`
        // closure body (`(param): expr`, no block) is always emitted as a bare tail
        // expression regardless of its shape, and any future non-Assign
        // statement-like construct could reintroduce the same gap.
        // `subscribe`'s own signature demands exactly `impl FnMut(&BoringObserved<V>)`
        // (shorthand for `FnMut(&BoringObserved<V>) -> ()`), so this is the first
        // place such a bound actually bites.
        // Worked around locally and robustly (regardless of `inner`'s own return type)
        // by calling it as an inner closure and discarding the result as a statement,
        // so the *outer* closure literal handed to `subscribe` is unconditionally
        // unit-returning.
        let captured = collect_var_names(&arg.value);
        let arc_captures: Vec<&str> = captured.iter()
            .filter(|name| self.arc_vars.contains(*name))
            .map(String::as_str)
            .collect();
        // The outer closure's own parameter — reuses the same (unescaped) name as the
        // inner closure's, matching how `emit_expr_closure`'s own `ps` list never
        // escapes a param name either; shadowing between the two nested closures is
        // fine, they're never both in scope at once.
        let outer_param = param_name.unwrap_or("__boring_obs_v");
        let closure = if arc_captures.is_empty() {
            format!(
                "move |{p}| {{ let mut __boring_cb = {}; __boring_cb({p}); }}",
                inner, p = outer_param
            )
        } else {
            let clones: String = arc_captures.iter()
                .map(|name| {
                    if self.rc_vars.contains(*name) {
                        format!("let {} = Rc::clone(&{});", name, name)
                    } else {
                        format!("let {} = Arc::clone(&{});", name, name)
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            format!(
                "{{ {} move |{p}| {{ let mut __boring_cb = {}; __boring_cb({p}); }} }}",
                clones, inner, p = outer_param
            )
        };
        Some(format!("{}.subscribe({})", receiver, closure))
    }

    /// `'observed` method dispatch (docs/book.md's "'observed" section): a `def`/`req`
    /// call reaching into an `'observed` local's base value through `.value` —
    /// `obs.value.method(args)`. `.value` is registered nowhere else as a "real" struct
    /// field (`BoringObserved` isn't a Boring `struct`), so this must be its own
    /// dedicated dispatch function rather than reusing the generic `recv.field.method()`
    /// machinery elsewhere in this file (which keys off `self.struct_fields`).
    ///
    /// Lowering by base qualifier: `Inline`/`Owned` — plain passthrough (`Box<T>` auto-
    /// derefs for method calls same as `T`, so both cases render identically); `Actor`/
    /// `ActorTask` — `.lock().unwrap()` (multi) / `.borrow_mut()` (single); `Guard`/
    /// `GuardTask` — `.write().unwrap()` (multi) / `.borrow_mut()` (single) — mirrors
    /// `try_emit_mutex_method`/`try_emit_rwlock_method`'s own lowering exactly, just
    /// rooted at `{v}.value` instead of `{v}` directly.
    ///
    /// Mut-gating mirrors those two functions' own rule: `'actor'observed`/
    /// `'guard'observed` follow the same row as bare `'actor`/`'guard` (`var` alone does
    /// not unlock a `def` call into `.value`; `mut`/`var mut` does — see
    /// `content_mutable_local_vars`, populated from `crate::ast::binding_grants_mut`,
    /// which already treats this uniformly regardless of the specific qualifier nested
    /// inside `Type::Mut`).
    ///
    /// Write notification: a `def` (mutating) call fires every registered subscriber
    /// callback synchronously, after the value's own lock (if any) has been released —
    /// achieved by evaluating the call in an inner block, binding its result, THEN
    /// calling `__notify()` as a separate statement (the temporary lock guard from
    /// `.lock().unwrap()`/`.write().unwrap()`/`.borrow_mut()` is dropped at the end of
    /// the `let` statement, strictly before the following `__notify()` statement runs).
    /// A `req` (read-only) call never notifies — nothing was mutated.
    /// `c.method(args)` — direct call on the `'observed`-qualified receiver itself, no
    /// `.value` needed. Design correction (see this session's report): `'actor`/`'guard`
    /// already dispatch method calls *transparently* (`c.increment()` →
    /// `c.lock().unwrap().increment()`, docs/book.md §21 — no explicit unwrap/field
    /// step). `'observed` must follow the same convention rather than requiring
    /// `.value` for the ordinary case — this is the primary, everyday path; `.value`
    /// (`try_emit_observed_method` below) becomes the explicit *silent* escape hatch
    /// (skips the write-notification, for a deliberately-silent read/mutation) instead
    /// of the only way to reach a method at all.
    ///
    /// Checked before `try_emit_observed_method` in the dispatch chain, and before
    /// `try_emit_mutex_method`/`try_emit_rwlock_method` (which would otherwise never
    /// match anyway — `v` here is `'observed`-registered, never in
    /// `var_mutex_types`/`var_rwlock_types`, since those track the *base* qualifier
    /// alone, not a `BoringObserved`-wrapped one).
    fn try_emit_observed_method_direct(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let ExprKind::Var(v) = &obj.kind else { return None };
        let (struct_name, base) = self.observed_locals.get(v.as_str())?.clone();
        let escaped_v = escape_rust_keyword(v);
        let (call_expr, is_req) = self.observed_call_expr(obj, v, &escaped_v, &struct_name, &base, method, args, false);
        if is_req {
            Some(call_expr)
        } else {
            Some(format!("{{ let __boring_obs_r = {}; {}.__boring_notify(); __boring_obs_r }}", call_expr, escaped_v))
        }
    }

    /// `c.value.method(args)` — the explicit, silent escape hatch: reaches into the
    /// `'observed` local's base value exactly like the direct-call path above (same
    /// lock/borrow lowering, same mut-gating), but **never** notifies subscribers —
    /// see `try_emit_observed_method_direct`'s doc for why `.value` is the escape
    /// hatch, not the primary path, after this session's design correction. `.value`
    /// is registered nowhere else as a "real" struct field (`BoringObserved` isn't a
    /// Boring `struct`), so this must be its own dedicated dispatch function rather
    /// than reusing the generic `recv.field.method()` machinery elsewhere in this file
    /// (which keys off `self.struct_fields`).
    fn try_emit_observed_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let ExprKind::Field(inner_obj, field_name) = &obj.kind else { return None };
        if field_name != "value" { return None; }
        let ExprKind::Var(v) = &inner_obj.kind else { return None };
        let (struct_name, base) = self.observed_locals.get(v.as_str())?.clone();
        let escaped_v = escape_rust_keyword(v);
        let (call_expr, _is_req) = self.observed_call_expr(obj, v, &escaped_v, &struct_name, &base, method, args, true);
        Some(call_expr)
    }

    /// Resolves `self.field` — deliberately only `self.field`, not an arbitrary
    /// `outer_var.field` — to `(receiver Rust expr string, (struct_name, base))` when
    /// `field` is a registered `'observed` field of the enclosing struct
    /// (`self.observed_fields`, `mod.rs`). See `try_emit_observed_field_subscribe`'s
    /// doc for why this is scoped to `self.field` only: a pre-existing gap already
    /// affecting the analogous `'actor` case for an arbitrary `outer_var.field`
    /// (`try_emit_actor_field_method`), confirmed via a real `cargo build`, flagged
    /// separately rather than fixed/replicated here.
    fn resolve_observed_field_receiver(&self, obj: &Expr) -> Option<(String, (String, OwnerQual))> {
        let ExprKind::Field(inner_obj, field_name) = &obj.kind else { return None };
        let ExprKind::Var(v) = &inner_obj.kind else { return None };
        if v != "self" { return None; }
        let struct_name = self.self_type.as_deref()?;
        let key = format!("{}::{}", struct_name, field_name);
        let entry = self.observed_fields.get(&key)?.clone();
        Some((format!("self.{}", field_name), entry))
    }

    /// `self.field.method(args)` — the struct-field equivalent of
    /// `try_emit_observed_method_direct` above (transparent dispatch: locks, calls,
    /// unlocks, notifies).
    fn try_emit_observed_field_method_direct(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let (receiver, (struct_name, base)) = self.resolve_observed_field_receiver(obj)?;
        // Same field-scoped mut-gating as a plain (non-observed) 'actor/'guard
        // field — see `check_field_def_call_mut_gate`'s doc for why this was
        // previously missing here (and there) alike.
        if let ExprKind::Field(_, field_name) = &obj.kind {
            self.check_field_def_call_mut_gate(obj, field_name, method);
        }
        let (call_expr, is_req) = self.observed_call_expr(obj, &receiver, &receiver, &struct_name, &base, method, args, false);
        if is_req {
            Some(call_expr)
        } else {
            Some(format!("{{ let __boring_obs_r = {}; {}.__boring_notify(); __boring_obs_r }}", call_expr, receiver))
        }
    }

    /// `self.field.value.method(args)` — the struct-field equivalent of the `.value`
    /// escape hatch (`try_emit_observed_method` above) — same lock/borrow lowering,
    /// never notifies.
    fn try_emit_observed_field_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let ExprKind::Field(field_obj, value_name) = &obj.kind else { return None };
        if value_name != "value" { return None; }
        // `field_obj` is `Var("field")` for a bare implicit-self receiver
        // (`field.value.method()`) rather than the `Field(Var("self"), "field")`
        // shape `resolve_observed_field_receiver` matches on — normalize it first,
        // same fix as `emit_method_call`'s own normalization for the non-`.value`
        // call shape.
        let normalized_field_obj = self.normalize_implicit_self_field(field_obj);
        let field_obj = normalized_field_obj.as_ref().unwrap_or(field_obj.as_ref());
        let (receiver, (struct_name, base)) = self.resolve_observed_field_receiver(field_obj)?;
        // Same field-scoped mut-gating as the direct-dispatch path above — the
        // `.value` escape hatch skips notification, not the mut/var-mut
        // permission check itself.
        if let ExprKind::Field(_, field_name) = &field_obj.kind {
            self.check_field_def_call_mut_gate(field_obj, field_name, method);
        }
        let (call_expr, _is_req) = self.observed_call_expr(obj, &receiver, &receiver, &struct_name, &base, method, args, true);
        Some(call_expr)
    }

    /// Shared lowering for both `'observed` call shapes above: the mut-gating
    /// diagnostic (mirrors `try_emit_mutex_method`/`try_emit_rwlock_method`'s own
    /// rule) and the lock/borrow dance by base qualifier (`Actor`/`ActorTask` →
    /// `.lock()`/`.borrow_mut()`; `Guard`/`GuardTask` → `.write()`/`.borrow_mut()`;
    /// managed-mode `Owned` → same as `Actor`; everything else → plain passthrough,
    /// `Box<T>` auto-derefs same as `T`). Returns `(call_expr, is_req)` — callers
    /// decide whether/how to notify. `via_value` only changes the mut-gating error
    /// message's wording (`"through .value"` vs plain).
    #[allow(clippy::too_many_arguments)]
    fn observed_call_expr(
        &self, obj: &Expr, v: &str, escaped_v: &str, struct_name: &str, base: &OwnerQual,
        method: &str, args: &[Arg], via_value: bool,
    ) -> (String, bool) {
        let is_req = self.method_is_req_or_task(struct_name, method);
        // Permissive when the struct type isn't even known (mirrors
        // try_emit_mutex_method/try_emit_rwlock_method's own gate on
        // `self.struct_fields.contains_key`).
        if !is_req
            && self.known_local_vars.contains(v)
            && !self.content_mutable_local_vars.contains(v)
            && self.mut_checked_local_vars.contains(v)
            && self.struct_fields.contains_key(struct_name)
        {
            let msg = if via_value {
                format!(
                    "`{}` is not declared `mut` — cannot call `def` method `.{}()` through `.value` on a non-mut binding; fix: declare it `mut {} {}` or `var mut {} {}`",
                    v, method, struct_name, v, struct_name, v
                )
            } else {
                format!(
                    "`{}` is not declared `mut` — cannot call `def` method `.{}()` on a non-mut binding; fix: declare it `mut {} {}` or `var mut {} {}`",
                    v, method, struct_name, v, struct_name, v
                )
            };
            self.push_error(obj.line, obj.col, msg);
        }

        // Preserve the real method name for a known user struct/enum receiver — same
        // fix as `try_emit_mutex_method`/`try_emit_rwlock_method`'s own
        // `is_known_user_type` check. Pre-existing bug found and fixed here (blocking
        // this extension's own field-dispatch verification, not merely cosmetic — the
        // camelCase→snake_case fallback mapping produces a call to a method name the
        // struct never declared, e.g. `.set_name(...)` for a real `setName` method, an
        // E0599 that fails the build outright): `observed_call_expr` is the ONE shared
        // lowering both the pre-existing local-binding dispatch AND this session's new
        // `self.field` dispatch go through, and it never had this check at all — task
        // report note in the codebase's own history flagged the identical class of bug
        // for bare 'actor/'guard locals (task_6702019d) but this function's own
        // independent `map_method` call was missed.
        let (rust_method, extra_wrap) = if self.is_known_user_type(struct_name) {
            (method.to_string(), None)
        } else {
            map_method(method, args.len(), self.want_raw_option_pop.get())
        };
        let mut args_s: Vec<String> = self.emit_user_method_args(Some(struct_name), method, args);
        let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
        // The generated Rust always needs the `.value` hop to reach `BoringObserved<V>`'s
        // actual payload — `via_value` only changes the *Boring-source* spelling
        // (`c.inc()` vs `c.value.inc()`) and whether the caller notifies afterward, not
        // this internal lowering. Confirmed via a real `cargo build` E0599 (`no method
        // named 'lock' found for struct 'BoringObserved<V>'`) when this used to branch
        // on `via_value` here too.
        let base_path = format!("{}.value", escaped_v);
        let call_expr = match self.observed_locked_base(escaped_v, struct_name, base) {
            Some(locked) => format!("{}.{}({})", locked, rust_method, args_s.join(", ")),
            // Inline/strict-mode-Owned — direct call; Box<T> auto-derefs, same syntax as plain T.
            None => format!("{}.{}({})", base_path, rust_method, args_s.join(", ")),
        };
        let call_expr = Self::with_hoisted_args(&hoisted, call_expr);
        let call_expr = if let Some(wrap) = extra_wrap { format!("{}{}", call_expr, wrap) } else { call_expr };
        (call_expr, is_req)
    }

    /// The locked/borrowed path to an `'observed` base value's inner struct payload
    /// (`c.value.lock().unwrap()`-shaped) — factored out of `observed_call_expr` above
    /// so the `.value` escape hatch's field-read/write dispatch below can share the
    /// exact same lock/borrow dance a method call already gets. Returns `None` for
    /// `'inline`/strict-mode `'owned` (a bare `T`/`Box<T>` with real fields directly on
    /// `.value` — no lock needed, and the ordinary field-access/assignment emission
    /// already handles that shape correctly), so callers can fall through to it rather
    /// than reimplementing the passthrough case.
    ///
    /// Managed mode maps `'owned` over a user type to `Arc<Mutex<T>>`/`RefCell<T>` (see
    /// `emit_type`'s own `OwnerQual::Owned` arm and `emit_observed_let`'s matching
    /// construction-side fix) — needs the same lock/borrow dance as `Actor` in that
    /// case, not a plain passthrough.
    pub(crate) fn observed_locked_base(&self, escaped_v: &str, struct_name: &str, base: &OwnerQual) -> Option<String> {
        let base_path = format!("{}.value", escaped_v);
        let owned_ty_for_mode_check = Type::Qualified(Box::new(Type::Named(struct_name.to_string())), OwnerQual::Owned);
        let is_managed_owned = matches!(base, OwnerQual::Owned) && self.is_managed_owned_user(&owned_ty_for_mode_check);
        match base {
            OwnerQual::Actor | OwnerQual::ActorTask => Some(match self.config.threading {
                crate::transpiler::ThreadingMode::Single => format!("{}.borrow_mut()", base_path),
                crate::transpiler::ThreadingMode::Multi  => format!("{}.lock().unwrap()", base_path),
            }),
            OwnerQual::Guard | OwnerQual::GuardTask => Some(match self.config.threading {
                crate::transpiler::ThreadingMode::Single => format!("{}.borrow_mut()", base_path),
                crate::transpiler::ThreadingMode::Multi  => format!("{}.write().unwrap()", base_path),
            }),
            OwnerQual::Owned if is_managed_owned => Some(match self.config.threading {
                crate::transpiler::ThreadingMode::Single => format!("{}.borrow_mut()", base_path),
                crate::transpiler::ThreadingMode::Multi  => format!("{}.lock().unwrap()", base_path),
            }),
            _ => None,
        }
    }

    /// Resolves the `.value`-escape-hatch base of a field-read/write target
    /// (`c.value` or `self.field.value`, i.e. `value_field_obj` is the `Field(_, "value")`
    /// expression) to `(receiver Rust expr, struct_name, base qualifier)` — shared by
    /// the read side (`try_emit_observed_value_field_read` below) and the write side
    /// (`emit_expr_assign` in `emit_expr.rs`) of the field-access fix. `None` when
    /// `value_field_obj` isn't actually a `.value` hop off a registered `'observed`
    /// local or `self.field`.
    pub(crate) fn resolve_observed_value_base(&self, value_field_obj: &Expr) -> Option<(String, String, OwnerQual)> {
        let ExprKind::Field(inner_obj, value_name) = &value_field_obj.kind else { return None };
        if value_name != "value" { return None; }
        if let ExprKind::Var(v) = &inner_obj.kind {
            if let Some((struct_name, base)) = self.observed_locals.get(v.as_str()).cloned() {
                return Some((escape_rust_keyword(v), struct_name, base));
            }
        }
        // `inner_obj` is `Var("field")` for a bare implicit-self receiver
        // (`field.value.property`) rather than the `Field(Var("self"), "field")`
        // shape `resolve_observed_field_receiver` matches on — normalize it first,
        // same fix as `emit_method_call`'s own normalization.
        let normalized_inner = self.normalize_implicit_self_field(inner_obj);
        let inner_obj = normalized_inner.as_ref().unwrap_or(inner_obj.as_ref());
        if let Some((receiver, (struct_name, base))) = self.resolve_observed_field_receiver(inner_obj) {
            return Some((receiver, struct_name, base));
        }
        None
    }

    /// `c.value.field` / `self.field.value.field2` — the field-*read* counterpart of
    /// the `.value` method-call escape hatch's transparent dispatch. A bare field read
    /// through `.value` previously fell straight through to a plain `obj.value.field`
    /// emission, which is wrong when `value`'s Rust type is `Arc<Mutex<T>>`/
    /// `Arc<RwLock<T>>` (no such field exists directly on the wrapper — E0609/E0599).
    /// This routes it through the same lock/borrow as a method call already gets.
    /// Returns `None` (letting the caller fall through to the ordinary field-access
    /// emission) both when the base isn't a registered `'observed` value at all, and
    /// when it is but needs no lock (`'inline`/strict `'owned` — see
    /// `observed_locked_base`'s doc).
    pub(crate) fn try_emit_observed_value_field_read(&self, obj: &Expr, field: &str) -> Option<String> {
        let (receiver, struct_name, base) = self.resolve_observed_value_base(obj)?;
        let locked = self.observed_locked_base(&receiver, &struct_name, &base)?;
        Some(format!("{}.{}", locked, field))
    }

    /// Field-scoped mut-gating for a `def` (mutating) method dispatched through
    /// `self.field` — the struct-field counterpart of the mut-gating diagnostic
    /// `try_emit_mutex_method`/`try_emit_rwlock_method`'s own *local-var* branches
    /// already push (via `known_local_vars`/`mut_checked_local_vars`, which only
    /// ever track local bindings, never a struct field). Content-mutation
    /// permission for a field comes from the field's own declared *type*
    /// (`ty.grants_mut()`, i.e. `mut`/`var mut Field` — docs/book.md's "Mutable
    /// fields"), independent of the `'actor`/`'guard` lock/borrow mechanism
    /// itself, exactly as `FieldDecl::mutable`'s doc distinguishes reassignment
    /// from content mutation. Used by `try_emit_mutex_method`/
    /// `try_emit_rwlock_method`'s `self.field` branches and by the `'observed`
    /// field-dispatch functions below (`try_emit_observed_field_method_direct`/
    /// `try_emit_observed_field_method`), which previously deliberately skipped
    /// this check for parity with those two — see this function's callers for the
    /// fix that closed that gap.
    ///
    /// Permissive (pushes no error) whenever the enclosing struct, the field, or
    /// the field's element type can't be resolved, or the method is `req`/task —
    /// same "permissive on unknown" convention every other gate in this file
    /// follows.
    fn check_field_def_call_mut_gate(&self, obj: &Expr, field_name: &str, method: &str) {
        let Some(owner) = self.self_type.as_deref() else { return };
        let Some(fields) = self.struct_fields.get(owner) else { return };
        let Some((_, ty)) = fields.iter().find(|(n, _)| n == field_name) else { return };
        if ty.grants_mut() { return; }
        let Some(field_struct_name) = qualified_named_type_name(ty) else { return };
        if self.method_is_req_or_task(&field_struct_name, method) { return; }
        self.push_error(obj.line, obj.col, format!(
            "`{}` is not declared `mut` — cannot call `def` method `.{}()` on a non-mut field; fix: declare it `mut {} {}` or `var mut {} {}`",
            field_name, method, field_struct_name, field_name, field_struct_name, field_name
        ));
    }

    /// `RwLock`-backed (`'guard`/`'guard'task`) method dispatch: a local var of type
    /// `T'guard` or a `self.field` of that type. `req` methods take a `.read()` lock,
    /// mutating (`def`) methods take `.write()`; `'guard'task` (tokio `RwLock`) awaits
    /// the lock acquisition in async context.
    fn try_emit_rwlock_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        // RwLock local var method: c.method(args) → c.read/write()[.await|.unwrap()].method(args)
        // req methods use .read(), def methods use .write().
        // 'guard → std::sync::RwLock (unwrap), 'guard'task → tokio::sync::RwLock (await in async ctx).
        if let ExprKind::Var(v) = &obj.kind {
            if self.is_rwlock_local(v.as_str()) || self.var_rwlock_task_types.contains(v.as_str()) {
                let is_task = self.var_rwlock_task_types.contains(v.as_str());
                let struct_name = self.resolve_receiver_type_name(v.as_str());
                // Preserve the real method name for a known user struct/enum receiver —
                // see the matching comment/fix in `try_emit_mutex_method`.
                let (rust_method, extra_wrap) = if self.is_known_user_type(struct_name.as_str()) {
                    (method.to_string(), None)
                } else {
                    map_method(method, args.len(), self.want_raw_option_pop.get())
                };
                let mut args_s: Vec<String> = self.emit_user_method_args(Some(struct_name.as_str()), method, args);
                let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                let is_req = self.method_is_req_or_task(&struct_name, method);
                // `'guard` (RwLock) gets no exception from the general rule —
                // docs/book.md: mutation goes through the lock
                // rather than `&mut self`, but Boring still gates it on the
                // binding, same as every other type. `var T'guard x` alone no
                // longer suffices; only `var mut T'guard x` does. Rust's own
                // type system wouldn't catch this (the RwLock always allows
                // `.write()` regardless of Boring's own `mut` bookkeeping).
                if !is_req && self.known_local_vars.contains(v.as_str())
                    && !self.content_mutable_local_vars.contains(v.as_str())
                    && self.mut_checked_local_vars.contains(v.as_str())
                    // Permissive when the receiver's struct type couldn't even
                    // be resolved — see the matching comment in
                    // `try_emit_mutex_method`. A struct always gets this check;
                    // an enum only when it has a `mut`-qualified variant field
                    // (`enum_has_mut_field`) — see this file's general fallback
                    // diagnostic for the non-actor/guard case.
                    && (self.struct_fields.contains_key(struct_name.as_str()) || self.enum_has_mut_field(struct_name.as_str()))
                {
                    self.push_error(obj.line, obj.col, format!("`{}` is not declared `mut` — cannot call `def` method `.{}()` on a non-mut binding; fix: declare it `mut {} {}` or `var mut {} {}`", v, method, struct_name, v, struct_name, v));
                }
                if !is_req && v != "self" && self.fn_current_params.contains_key(v.as_str())
                    && (!self.fn_current_params_mut.contains(v.as_str()) || self.fn_current_params_rebind_only.contains(v.as_str()))
                    && (self.struct_fields.contains_key(struct_name.as_str()) || self.enum_has_mut_field(struct_name.as_str()))
                {
                    let line = self.fn_current_param_lines.get(v.as_str()).copied().unwrap_or(0);
                    let col = self.fn_current_param_cols.get(v.as_str()).copied().unwrap_or(0);
                    self.push_error(line, col, format!("`{}` is not declared `mut` — cannot call `def` method `.{}()` on an immutable binding; fix: declare the parameter as `mut {} {}` or `var mut {} {}`", v, method, struct_name, v, struct_name, v));
                }
                let guard = if is_req {
                    if is_task { self.guard_task_read_access(v) } else { self.guard_read_access(v) }
                } else {
                    if is_task { self.guard_task_write_guard(v) } else { self.guard_write_guard(v) }
                };
                let call = Self::with_hoisted_args(&hoisted, format!("{}.{}({})", guard, rust_method, args_s.join(", ")));
                let call = if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call };
                const TOKIO_ASYNC_INSTANCE: &[&str] = &["recv", "send", "write_all", "read_line", "acquire", "flush"];
                let needs_await = self.instance_task_methods.contains(method)
                    || TOKIO_ASYNC_INSTANCE.contains(&method);
                return Some(if self.in_async && needs_await {
                    format!("{}.await", call)
                } else {
                    call
                });
            }
        }
        // RwLock struct field method: self.data.method() → self.data.read/write().await.method()
        if let ExprKind::Field(inner_obj, rwlock_field) = &obj.kind {
            if let ExprKind::Var(v) = &inner_obj.kind {
                // `self.field` or `outer_var.field`; an outer var that is itself a lock handle needs
                // its own lock first, which this branch does not do.
                let outer_type: Option<String> = if v == "self" {
                    self.self_type.clone()
                } else if self.is_mutex_local(v.as_str()) || self.var_mutex_task_types.contains(v.as_str())
                    || self.is_rwlock_local(v.as_str()) || self.var_rwlock_task_types.contains(v.as_str())
                    || self.managed_mutex_vars.contains(v.as_str()) || self.managed_refcell_vars.contains(v.as_str())
                {
                    None
                } else {
                    self.local_struct(v).as_ref().or_else(|| self.var_struct_type.get(v.as_str())).cloned()
                };
                if let Some(outer_type) = outer_type {
                    let key = Some(format!("{}::{}", outer_type, rwlock_field));
                    if let Some(k) = key {
                        if self.struct_rwlock_fields.contains(&k) || self.struct_rwlock_task_fields.contains(&k) {
                            self.check_field_def_call_mut_gate(obj, rwlock_field, method);
                            // Preserve the real method name for a known user struct/enum
                            // field — see the matching comment/fix in
                            // `try_emit_mutex_method`'s struct-field branch.
                            let field_struct_name = self.struct_fields.get(outer_type.as_str())
                                .and_then(|fs| fs.iter().find(|(n, _)| n == rwlock_field))
                                .and_then(|(_, ty)| qualified_named_type_name(ty));
                            let is_known = field_struct_name.as_deref()
                                .map(|n| self.is_known_user_type(n)).unwrap_or(false);
                            let (rust_method, extra_wrap) = if is_known {
                                (method.to_string(), None)
                            } else {
                                map_method(method, args.len(), self.want_raw_option_pop.get())
                            };
                            let mut args_s: Vec<String> = if is_known {
                                self.emit_user_method_args(field_struct_name.as_deref(), method, args)
                            } else {
                                args.iter().map(|a| self.emit_expr(&a.value)).collect()
                            };
                            let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                            // `req`-ness belongs to the method of the type the field holds.
                            let is_req = match field_struct_name.as_deref() {
                                Some(held) if self.is_known_user_type(held) => self.method_is_req_or_task(held, method),
                                _ => self.struct_req_methods.contains(&format!("{}::{}", outer_type, method)),
                            };
                            let field_expr = if v == "self" { format!("self.{}", rwlock_field) }
                                else { format!("{}.{}", self.emit_expr(inner_obj), rwlock_field) };
                            let guard = if is_req {
                                self.rwlock_field_read(&k, &field_expr)
                            } else {
                                self.rwlock_field_write(&k, &field_expr)
                            };
                            let call = Self::with_hoisted_args(&hoisted, format!("{}.{}({})", guard, rust_method, args_s.join(", ")));
                            let call = if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call };
                            return Some(if self.in_async && self.instance_task_methods.contains(method) {
                                format!("{}.await", call)
                            } else {
                                call
                            });
                        }
                    }
                }
            }
        }
        None
    }

    /// `Mutex`-backed (`'actor`/`'actor'task`) method dispatch: a local var or `self.field`
    /// of that type, plus managed-mode (implicit `Arc<Mutex<T>>`/`RefCell<T>`) vars. Locks
    /// via `.lock()`/`.borrow_mut()` (or `.borrow()` for `req` methods in single-thread
    /// mode), awaits the lock in async 'actor'task context, and propagates `throws` errors.
    /// `x.swap(n)` on an `'atomic`-qualified local → `.swap(n, Ordering::SeqCst)`
    /// (multi) / `.replace(n)` (single) — see `emit_top.rs`'s `atomic_swap`. The only
    /// method Part 1 supports on an `'atomic` scalar today; a recognizable
    /// compare-and-swap pattern (`if x == a: x = b`) is deliberately left as a
    /// documented gap (docs/qualifiers.md's `'atomic` section) rather than a
    /// fragile heuristic here.
    fn try_emit_atomic_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let ExprKind::Var(v) = &obj.kind else { return None };
        if !self.var_atomic_types.contains(v.as_str()) { return None; }
        // Mut-gating: `.swap()` is a content-mutation on the shared atomic cell,
        // same family as `'actor`/`'guard`'s own `def`-method gate
        // (`try_emit_mutex_method`/`try_emit_rwlock_method` just below/above) — bare
        // `let`/`var` is read-only, `mut`/`var mut` required. See
        // `check_assign_target`'s matching gate on plain store/compound-assign
        // (`src/checker/mod.rs`) for the other half of `'atomic`'s recognized
        // mutating-operation set.
        //
        // Skipped for a name in `promoted_atomic_vars`: that name was NOT written
        // as `'atomic` in the source at all — it's a `'actor`/`'guard` local the
        // automatic promotion pass (`promote_atomic.rs`) rewrote to the atomic
        // representation. That promotion is purely additive/behavior-preserving
        // (docs/qualifiers.md's `'atomic` section) and must not retroactively
        // impose a stricter permission than the pre-promotion `'actor`/`'guard`
        // scalar already required — checked here rather than relying on the
        // checker to have already rejected it, since the checker only sees the
        // pre-promotion `'actor`/`'guard` qualifier, never `'atomic`, for these
        // names. Also skipped for a parameter — the parameter mut/var model isn't
        // enforced yet (see `content_mutable_local_vars`'s own doc comment),
        // unchanged, same exclusion `try_emit_mutex_method` makes.
        if method == "swap"
            && !self.promoted_atomic_vars.contains(v.as_str())
            && !self.fn_current_params.contains_key(v.as_str())
            && self.mut_checked_local_vars.contains(v.as_str())
            && !self.content_mutable_local_vars.contains(v.as_str())
        {
            self.push_error(
                obj.line, obj.col,
                format!(
                    "`{}` is not declared `mut` — cannot call `.swap()` on an `'atomic` \
                     binding on a non-mut binding; fix: declare it `mut` or `var mut` to \
                     permit content mutation",
                    v
                ),
            );
        }
        match (method, args) {
            ("swap", [arg]) => {
                let val_s = self.emit_expr_owned(&arg.value);
                Some(self.atomic_swap(v, &val_s))
            }
            _ => None,
        }
    }

    fn try_emit_mutex_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        // Mutex local var method: w.method(args) → w.lock().await.method(args)
        if let ExprKind::Var(v) = &obj.kind {
            if self.is_mutex_local(v.as_str()) || self.var_mutex_task_types.contains(v.as_str()) {
                // Resolved once up front — used both by the mut-gating diagnostic below
                // and by the user-struct-name-preservation check just after it.
                let struct_name = self.resolve_receiver_type_name(v.as_str());
                // `'actor` gets no exception from the general rule either — see
                // the matching check/comment in `try_emit_rwlock_method`.
                // Params are excluded (unchanged, still-unenforced parameter
                // model — see `content_mutable_local_vars`'s doc); only a
                // genuine local binding is checked here.
                if self.fn_current_params.contains_key(v.as_str()) {
                    if v != "self"
                        && (!self.fn_current_params_mut.contains(v.as_str()) || self.fn_current_params_rebind_only.contains(v.as_str()))
                        && (self.struct_fields.contains_key(struct_name.as_str()) || self.enum_has_mut_field(struct_name.as_str()))
                        && !self.method_is_req_or_task(&struct_name, method)
                    {
                        let line = self.fn_current_param_lines.get(v.as_str()).copied().unwrap_or(0);
                        let col = self.fn_current_param_cols.get(v.as_str()).copied().unwrap_or(0);
                        self.push_error(line, col, format!("`{}` is not declared `mut` — cannot call `def` method `.{}()` on an immutable binding; fix: declare the parameter as `mut {} {}` or `var mut {} {}`", v, method, struct_name, v, struct_name, v));
                    }
                } else if self.known_local_vars.contains(v.as_str())
                    && !self.content_mutable_local_vars.contains(v.as_str())
                    && self.mut_checked_local_vars.contains(v.as_str())
                {
                    // If we can't even resolve the receiver's struct type (a
                    // real inference gap independent of this diagnostic — e.g.
                    // an inferred `let cur = interp.current_env` chained field
                    // read), we have no basis to call it mutating either;
                    // don't guess. Same permissive-on-unknown shape as the
                    // general local-binding check in `emit_method_call_fallback`
                    // (gated on `self.struct_fields.contains_key(sn)`). A struct
                    // always gets this check; an enum only when it has a
                    // `mut`-qualified variant field (`enum_has_mut_field`).
                    if (self.struct_fields.contains_key(struct_name.as_str()) || self.enum_has_mut_field(struct_name.as_str()))
                        && !self.method_is_req_or_task(&struct_name, method)
                    {
                        self.push_error(obj.line, obj.col, format!("`{}` is not declared `mut` — cannot call `def` method `.{}()` on a non-mut binding; fix: declare it `mut {} {}` or `var mut {} {}`", v, method, struct_name, v, struct_name, v));
                    }
                }
                // A known user struct/enum receiver dispatches through its own declared
                // members verbatim — mirrors `emit_method_call_fallback`'s
                // `is_user_struct_receiver` handling (see that function's doc). Without
                // this, any camelCase-named user method on an `'actor`/`'actor'task`
                // local silently got run through `map_method`'s builtin
                // camelCase→snake_case fallback instead, emitting a call to a method
                // name the struct never declared (see bug report: `getValue()` on a
                // `Counter'actor` local transpiled to a call on `get_value`, an E0599).
                let (mut rust_method, extra_wrap) = if self.is_known_user_type(struct_name.as_str()) {
                    (method.to_string(), None)
                } else {
                    map_method(method, args.len(), self.want_raw_option_pop.get())
                };
                // `append(xs)` where xs is a collection → use `extend` instead of `push`
                // so that Vec<T> arguments are flattened into the actor collection.
                if rust_method == "push" && args.len() == 1 {
                    let arg_is_collection = match &args[0].value.kind {
                        ExprKind::Var(arg_v) => self.vec_vars.contains(arg_v.as_str()),
                        ExprKind::Array(_) => true,
                        _ => false,
                    };
                    if arg_is_collection { rust_method = "extend".into(); }
                }
                // Use emit_expr_owned so string interpolations/trim results get Arc<str> wrapping.
                let mut args_s: Vec<String> = self.emit_user_method_args(Some(struct_name.as_str()), method, args);
                let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                    // Single-thread: T'actor = Rc<RefCell<T>>.
                    // Use borrow() for req (read-only) methods, borrow_mut() for def methods.
                    let borrow_kind = {
                        let struct_name = self.fn_current_params.get(v.as_str())
                            .and_then(|ty| if let crate::ast::Type::Qualified(inner, _) = ty {
                                if let crate::ast::Type::Named(n) = inner.as_ref() { Some(n.clone()) } else { None }
                            } else { None });
                        let is_req = struct_name.is_some_and(|sn| {
                            self.struct_req_methods.contains(&format!("{}::{}", sn, method))
                        });
                        if is_req { "borrow" } else { "borrow_mut" }
                    };
                    let call = Self::with_hoisted_args(&hoisted, format!("{}.{}().{}({})", v, borrow_kind, rust_method, args_s.join(", ")));
                    let call = if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call };
                    let throws = (self.in_throws || self.in_try_body)
                        && ((!self.var_struct_has_method(v, method) && self.fn_throws.contains(method)) || self.struct_method_throws.contains(method));
                    return Some(if throws { format!("{}?", call) } else { call });
                }
                let guard_expr = self.mutex_var_write(v, v);
                let call = Self::with_hoisted_args(&hoisted, format!("{}.{}({})", guard_expr, rust_method, args_s.join(", ")));
                let call = if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call };
                // Add .await for user task methods AND known tokio async instance methods (recv, etc.)
                const TOKIO_ASYNC_INSTANCE: &[&str] = &["recv", "send", "write_all", "read_line", "acquire", "flush"];
                let needs_await = self.instance_task_methods.contains(method)
                    || TOKIO_ASYNC_INSTANCE.contains(&method);
                let throws = (self.in_throws || self.in_try_body)
                    && ((!self.var_struct_has_method(v, method) && self.fn_throws.contains(method)) || self.struct_method_throws.contains(method));
                // `.await` must come before `?` — a `Future` isn't `Try`, only its
                // resolved `Result` output is, so `call?.await` (await-after-throw)
                // is invalid Rust (E0277); `call.await?` is what actually compiles.
                let call = if self.in_async && needs_await {
                    format!("{}.await", call)
                } else {
                    call
                };
                return Some(if throws { format!("{}?", call) } else { call });
            }
        }
        // Managed-mode mutex var method: w.method(args) → w.lock().unwrap().method(args)
        // Uses std::sync::Mutex (synchronous), no .await needed.
        if let ExprKind::Var(v) = &obj.kind {
            // A local/param whose lock is already held in a `__x_mg` shadow guard (multi-thread
            // managed `T'` / `T'actor`): call through the guard, never re-lock (not reentrant) nor
            // call the method on the bare `Arc<Mutex<T>>` (E0599).
            if let Some(shadow) = self.managed_param_shadows.get(v.as_str()).cloned() {
                let (rust_method, extra_wrap) = map_method(method, args.len(), self.want_raw_option_pop.get());
                let mut args_s: Vec<String> = self.emit_user_method_args(self.resolve_expr_struct_type(obj).as_deref(), method, args);
                let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                let call = Self::with_hoisted_args(&hoisted, format!("{}.{}({})", shadow, rust_method, args_s.join(", ")));
                let call = if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call };
                return Some(call);
            }
            if self.managed_mutex_vars.contains(v.as_str()) {
                let (rust_method, extra_wrap) = map_method(method, args.len(), self.want_raw_option_pop.get());
                let mut args_s: Vec<String> = self.emit_user_method_args(self.resolve_expr_struct_type(obj).as_deref(), method, args);
                let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                let call = Self::with_hoisted_args(&hoisted, format!("{}.lock().unwrap().{}({})", v, rust_method, args_s.join(", ")));
                let call = if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call };
                return Some(call);
            }
            // Managed-mode RefCell var method: w.method(args) → w.borrow_mut().method(args)
            if self.managed_refcell_vars.contains(v.as_str()) {
                let (rust_method, extra_wrap) = map_method(method, args.len(), self.want_raw_option_pop.get());
                let mut args_s: Vec<String> = self.emit_user_method_args(self.resolve_expr_struct_type(obj).as_deref(), method, args);
                let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                let call = Self::with_hoisted_args(&hoisted, format!("{}.borrow_mut().{}({})", v, rust_method, args_s.join(", ")));
                let call = if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call };
                return Some(call);
            }
        }
        // Mutex struct field method: self.worker.method(args) → self.worker.lock().await.method(args)
        if let ExprKind::Field(inner_obj, mutex_field) = &obj.kind {
            if let ExprKind::Var(v) = &inner_obj.kind {
                if v == "self" {
                    let key = self.self_type.as_deref()
                        .map(|t| format!("{}::{}", t, mutex_field));
                    if let Some(k) = key {
                        // A read-only builtin method on a plain collection behind the field
                        // (`memo.contains(k)`) goes through the generic collection dispatch on a
                        // locked read of the field, which knows the element/key types.
                        if method == "contains" && args.len() == 1 {
                            if let Some((r, coll_ty)) = self.actor_collection_field(obj) {
                                let key_ref = match coll_ty {
                                    Type::Array(_) => format!("&{}", self.emit_expr(&args[0].value)),
                                    _ => self.emit_dict_key_borrow(&args[0].value),
                                };
                                let op = if matches!(coll_ty, Type::Dict(..)) { "contains_key" } else { "contains" };
                                return Some(format!("{{ let __k = {}; let __r = {}.{}(__k); __r }}", key_ref, self.lock_field_read(&r), op));
                            }
                        }
                        let read_only_coll_call = self.actor_collection_field(obj).is_some()
                            && !MUTATING_COLLECTION_METHODS.contains(&method);
                        if !read_only_coll_call && (self.struct_mutex_fields.contains(&k) || self.struct_mutex_task_fields.contains(&k)) {
                            self.check_field_def_call_mut_gate(obj, mutex_field, method);
                            // Preserve the real method name for a known user struct/enum
                            // field, same as the local-var case above and
                            // `emit_method_call_fallback`'s `is_user_struct_receiver` —
                            // otherwise a camelCase-named method on a `self.field'actor`
                            // silently mis-transpiles to `map_method`'s builtin mapping.
                            let field_struct_name = self.self_type.as_deref()
                                .and_then(|sn| self.struct_fields.get(sn))
                                .and_then(|fs| fs.iter().find(|(n, _)| n == mutex_field))
                                .and_then(|(_, ty)| qualified_named_type_name(ty));
                            let is_known = field_struct_name.as_deref()
                                .map(|n| self.is_known_user_type(n)).unwrap_or(false);
                            let (rust_method, extra_wrap) = if is_known {
                                (method.to_string(), None)
                            } else {
                                map_method(method, args.len(), self.want_raw_option_pop.get())
                            };
                            let mut args_s: Vec<String> = if is_known {
                                self.emit_user_method_args(field_struct_name.as_deref(), method, args)
                            } else {
                                args.iter().map(|a| self.emit_expr(&a.value)).collect()
                            };
                            let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                            let guard_expr = self.mutex_field_write(&k, &format!("self.{}", mutex_field));
                            let call = Self::with_hoisted_args(&hoisted, format!("{}.{}({})", guard_expr, rust_method, args_s.join(", ")));
                            let call = if self.struct_mutex_task_fields.contains(&k) { call }
                                else { self.scope_std_lock_read(field_struct_name.as_deref(), method, call) };
                            let call = if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call };
                            return Some(if self.in_async && self.instance_task_methods.contains(method) {
                                format!("{}.await", call)
                            } else {
                                call
                            });
                        }
                    }
                }
            }
        }
        None
    }

    /// Actor-qualified struct-field method dispatch: `outer.actor_field.method(args)` where
    /// `actor_field`'s declared type is `T'actor`/`T'actor'task` (either on `outer: struct`
    /// via `self.actor_field...` / `some_struct_var.actor_field...`, or on `outer: T'actor`
    /// itself for methods requiring write access to a nested field).
    fn try_emit_actor_field_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        // `lock_field.sub.method(args)` — a method on a field *held inside* an `'actor`/`'guard`
        // struct field (`bind.value.rename(s)`): lock the handle, then call on the projected field.
        // The path below the handle may be deeper than one field (`item.value.hist.push(..)`, a
        // lowered `bind` slot's projected collection): peel field layers until a lock handle shows.
        // `coll[i].method(args)` / `holder.owned_field.method(args)`: the receiver is itself a lock
        // handle (an element of a collection of `'actor`/`'guard` values, or a managed-mode
        // `T'owned` member), so call through its guard. Plain `self.field` `'actor` members keep
        // their dedicated dispatch below/above.
        if matches!(&obj.kind, ExprKind::Index(..) | ExprKind::LabeledIndex(..) | ExprKind::Field(..)) {
            if let Some(r) = self.resolve_lock_field_ref(obj) {
                let held = {
                    let mut cur = r.field_ty.without_mut();
                    while let Type::Qualified(inner, _) = cur { cur = inner.without_mut(); }
                    receiver_type_name(cur)
                };
                // A lock field reached through anything but a plain local/`self` (`svcs[0].stats`,
                // `make().stats`) has no dedicated dispatch: call through its guard here.
                // (`r.key` is empty for an element/tuple-slot handle, which is the lock itself.)
                let via_handle = !matches!(&obj.kind, ExprKind::Field(..)) || r.key.is_empty() || self.is_managed_owned_user(r.field_ty.without_mut())
                    || matches!(&obj.kind, ExprKind::Field(inner, _) if matches!(&inner.kind, ExprKind::Index(..) | ExprKind::LabeledIndex(..) | ExprKind::Call(..)));
                if via_handle && held.as_deref().is_some_and(|n| self.is_known_user_type(n)) {
                    let mut args_s: Vec<String> = self.emit_user_method_args(held.as_deref(), method, args);
                    let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                    let call = format!("{}.{}({})", self.lock_field_write(&r), method, args_s.join(", "));
                    return Some(Self::with_hoisted_args(&hoisted, call));
                }
            }
        }
        if let Some((r, peeled, sub_ty)) = self.resolve_lock_subfield(obj) {
            {
                let sub_path = peeled.join(".");
                let sub = &sub_path;
                let sub_struct = sub_ty.as_ref().and_then(receiver_type_name);
                let is_known = sub_struct.as_deref().map(|n| self.is_known_user_type(n)).unwrap_or(false);
                // A read-only builtin collection method (`join`, `contains`, `indexOf`, `map`, ...)
                // on a collection held in the cell (`__st.log.value.join(",")`, a lowered
                // `state [string]`): the name-keyed `map_method` below knows nothing of the
                // receiver's element type (its `join`/`contains` args come out as owned `Arc<str>`
                // instead of `&str`/`&Arc<str>`). Let the collection dispatchers handle it — they emit
                // the cell as a locked, cloned read like `.length`/indexing do. Only mutating methods
                // need the in-place guard below.
                if !is_known
                    && sub_ty.as_ref().is_some_and(|t| matches!(t.without_mut(), Type::Array(_) | Type::Dict(..) | Type::Set(_)))
                    && !matches!(method, "push" | "pop" | "append" | "extend" | "insert" | "remove" | "add"
                        | "set" | "put" | "clear" | "sort" | "sortBy" | "reverse" | "shuffle" | "dedup"
                        | "retain" | "truncate" | "drain" | "swap" | "fill" | "move" | "removeIndices")
                {
                    return None;
                }
                // A string held in the cell (`state string`, e.g. `__st.draft.value.parseFloat()` or
                // `__st.filterText.value.toLower()`): delegate to `try_emit_string_method` so all
                // string methods use the same Arc<str>/Option<f64> lowering and release the lock
                // before evaluating arguments.
                if !is_known
                    && sub_ty.as_ref().is_some_and(|t| Self::is_string_type(t)
                        || matches!(t.without_mut(), Type::Named(n) if n == "str"))
                {
                    return None;
                }
                // A set/dict held in the cell (`state {T}` / `state {K=V}`): `add`/`set`/`put` are
                // `insert`, and `remove` takes the key by reference.
                let coll_op = if is_known { None } else {
                    match (sub_ty.as_ref().map(|t| t.without_mut()), method) {
                        (Some(Type::Set(_)), "add" | "insert") if args.len() == 1 => Some(("insert", false)),
                        (Some(Type::Dict(..)), "set" | "put" | "insert") if args.len() == 2 => Some(("insert", false)),
                        (Some(Type::Set(_) | Type::Dict(..)), "remove") if args.len() == 1 => Some(("remove", true)),
                        _ => None,
                    }
                };
                if let Some((op, by_ref)) = coll_op {
                    let mut args_s: Vec<String> = args.iter().map(|a| self.emit_expr_owned(&a.value)).collect();
                    if by_ref { args_s[0] = format!("&{}", args_s[0]); }
                    let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                    let guard = self.lock_field_write(&r);
                    let call = format!("{}.{}.{}({})", guard, sub, op, args_s.join(", "));
                    let call = Self::with_hoisted_args(&hoisted, call);
                    // `insert`/`remove` return a value; the statement form discards it.
                    return Some(format!("{{ {}; }}", call));
                }
                // A string held in the cell (`state string`): `split`/`contains`/`startsWith`/`endsWith`
                // take a `&str` pattern (`Arc<str>` is not a `Pattern`), as on a plain string receiver.
                if !is_known && matches!(method, "split" | "contains" | "startsWith" | "hasPrefix" | "endsWith" | "hasSuffix")
                    && args.len() == 1
                    && sub_ty.as_ref().is_some_and(|t| matches!(t.without_mut(), Type::Str)
                        || matches!(t.without_mut(), Type::Named(n) if n == "string" || n == "str"))
                {
                    let needs_coerce = Self::string_pattern_needs_as_ref(&args[0].value);
                    let mut pat = self.emit_expr(&args[0].value);
                    if needs_coerce { pat = format!("{}.as_ref()", pat); }
                    let guard = self.lock_field_write(&r);
                    let recv = format!("{}.{}", guard, sub);
                    return Some(match method {
                        "split" => {
                            let str_ty = if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) { "Rc::<str>" } else { "Arc::<str>" };
                            format!("{}.split({}).map(|p| {}::from(p.to_string())).collect::<Vec<_>>()", recv, pat, str_ty)
                        }
                        "contains" => format!("{}.contains({})", recv, pat),
                        "startsWith" | "hasPrefix" => format!("{}.starts_with({})", recv, pat),
                        _ => format!("{}.ends_with({})", recv, pat),
                    });
                }
                let (rust_method, extra_wrap) = if is_known {
                    (method.to_string(), None)
                } else {
                    map_method(method, args.len(), self.want_raw_option_pop.get())
                };
                let mut args_s: Vec<String> = self.emit_user_method_args(sub_struct.as_deref(), method, args);
                let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                let guard = self.lock_field_write(&r);
                let call = format!("{}.{}.{}({})", guard, sub, rust_method, args_s.join(", "));
                let call = Self::with_hoisted_args(&hoisted, call);
                // `trim*` borrow from the guard temporary; `let clean = slot.value.trim()` would then
                // outlive it (E0716). Own the result inside the full expression, as a plain string's
                // `trim` does.
                if matches!(method, "trim" | "trimStart" | "trimEnd") && !is_known
                    && sub_ty.as_ref().is_none_or( |t| matches!(t.without_mut(), Type::Str)
                        || matches!(t.without_mut(), Type::Named(n) if n == "string" || n == "str"))
                {
                    let str_ty = if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) { "Rc::<str>" } else { "Arc::<str>" };
                    return Some(format!("{}::from({})", str_ty, call));
                }
                return Some(if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call });
            }
        }
        // Actor-typed field method call: `outer.actor_field.method(args)`.
        // When `actor_field` has type `T'actor` (Rc<RefCell<T>> in single-thread),
        // emit `outer.actor_field.borrow_mut().method(args)`.
        if let ExprKind::Field(inner_obj, field_name) = &obj.kind {
            if let ExprKind::Var(v) = &inner_obj.kind {
                // Determine the struct type of the outer variable.
                let outer_struct = self.local_struct(v).as_ref()
                    .or_else(|| self.var_struct_type.get(v.as_str()))
                    .cloned()
                    .or_else(|| {
                        if self.managed_refcell_vars.contains(v.as_str())
                            || self.managed_mutex_vars.contains(v.as_str())
                            || self.is_mutex_local(v.as_str())
                            || self.var_mutex_task_types.contains(v.as_str())
                        {
                            self.local_type(v.as_str()).and_then(|t| {
                                match t {
                                    crate::ast::Type::Named(n) => Some(n.clone()),
                                    crate::ast::Type::Qualified(inner, _) => {
                                        if let crate::ast::Type::Named(n) = inner.as_ref() { Some(n.clone()) } else { None }
                                    }
                                    _ => None,
                                }
                            })
                        } else { None }
                    });
                if let Some(struct_name) = outer_struct {
                    // Look up the field's declared type.
                    let field_ty = self.struct_fields.get(struct_name.as_str())
                        .and_then(|fs| fs.iter().find(|(n, _)| n == field_name))
                        .map(|(_, ty)| ty.clone());
                    // Fields are commonly declared `mut Counter'actor field` (the field
                    // needs its own `mut`/`var mut` permission to allow `def` calls at
                    // all — see book.md's field mutability table), so the stored type is
                    // `Type::Mut(Qualified(_, Actor))`, not a bare `Qualified` — strip the
                    // wrapper before matching, same as `qualified_named_type_name` already
                    // does a few lines below. Without this, `outer_var.field.method(args)`
                    // (any non-`self` receiver) fell all the way through to the generic
                    // fallback, which emits a `.clone()` instead of a lock/borrow guard —
                    // a real E0599 in the generated Rust (confirmed via `boring build` +
                    // `cargo build`).
                    // A field whose qualifier was inferred (cross-file or from its own struct's
                    // uses) is a bare type here: the recorded sets are the source of truth.
                    let field_key = format!("{}::{}", struct_name, field_name);
                    let is_actor_field = matches!(field_ty.as_ref().map(|t| t.without_mut()),
                        Some(crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Actor | crate::ast::OwnerQual::ActorTask)))
                        || self.struct_mutex_fields.contains(&field_key)
                        || self.struct_mutex_task_fields.contains(&field_key);
                    let read_only_coll_call = is_actor_field
                        && self.actor_collection_field(obj).is_some()
                        && !MUTATING_COLLECTION_METHODS.contains(&method);
                    if is_actor_field && !read_only_coll_call {
                        // Preserve the real method name for a known user struct/enum
                        // field — see the matching comment/fix in `try_emit_mutex_method`.
                        let field_struct_name = field_ty.as_ref().and_then(qualified_named_type_name);
                        let is_known = field_struct_name.as_deref()
                            .map(|n| self.is_known_user_type(n)).unwrap_or(false);
                        let (rust_method, extra_wrap) = if is_known {
                            (method.to_string(), None)
                        } else {
                            map_method(method, args.len(), self.want_raw_option_pop.get())
                        };
                        let mut args_s: Vec<String> = self.emit_user_method_args(field_struct_name.as_deref(), method, args);
                        let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                        // Build the field path directly (`v.field_name`) rather than through
                        // `self.emit_expr(obj)` — the generic field-read path adds an
                        // `Arc::clone`/`Rc::clone` to any Arc-qualified field so it's safe to
                        // read out as a standalone value (see its own doc: "so the value is
                        // not moved out of the struct"). That's unneeded here: `.lock()`/
                        // `.borrow_mut()` only needs `&self` on the field in place, never
                        // moves it, so cloning first just pays for an extra atomic
                        // refcount bump on every call. Mirrors the `self.field.method()`
                        // branch above, which already builds its base the same direct way
                        // (`format!("self.{}", mutex_field)`) for the same reason.
                        //
                        // BUT: when the outer variable itself is ALSO actor/managed-mutex
                        // qualified (e.g. `outer_struct` was resolved via the var_mutex_types/
                        // managed_* fallback a few lines up, not via var_struct_types), `v`'s
                        // Rust type is itself `Arc<Mutex<Struct>>`/`Rc<RefCell<Struct>>`, not a
                        // plain `&Struct` — `self.emit_expr(inner_obj)` deliberately returns
                        // the bare handle name for such a var (see emit_expr.rs's `var_lock_scalar`
                        // doc comment: "field-write/method-call paths already route mutation
                        // through the lock"), so plain `v.field_name` is invalid Rust (no such
                        // field on the Arc/Rc wrapper itself). Lock/borrow `v` first in that
                        // case, mirroring the `MUTATING_COLLECTION_METHODS` branch just below,
                        // which already does this correctly for the same shape of receiver.
                        let outer_access = if self.is_mutex_local(v.as_str()) || self.var_mutex_task_types.contains(v.as_str()) {
                            self.mutex_var_read(v.as_str(), v.as_str())
                        } else if self.managed_mutex_vars.contains(v.as_str()) {
                            format!("{}.lock().unwrap()", v)
                        } else if self.managed_refcell_vars.contains(v.as_str()) {
                            format!("{}.borrow()", v)
                        } else {
                            self.emit_expr(inner_obj)
                        };
                        let obj_s = format!("{}.{}", outer_access, field_name);
                        // Same `Type::Mut` wrapper as `is_actor_field` above — strip it here too.
                        let is_task_field = matches!(field_ty.as_ref().map(|t| t.without_mut()),
                            Some(crate::ast::Type::Qualified(_, crate::ast::OwnerQual::ActorTask)))
                            || self.struct_mutex_task_fields.contains(&field_key);
                        let call = if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                            format!("{}.borrow_mut().{}({})", obj_s, rust_method, args_s.join(", "))
                        } else if is_task_field {
                            { let g = self.actor_task_write_guard(&obj_s); format!("{}.{}({})", g, rust_method, args_s.join(", ")) }
                        } else {
                            let g = self.actor_write_guard(&obj_s);
                            self.scope_std_lock_read(field_struct_name.as_deref(), method, format!("{}.{}({})", g, rust_method, args_s.join(", ")))
                        };
                        let call = Self::with_hoisted_args(&hoisted, call);
                        let call = if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call };
                        return Some(call);
                    }
                }
            }
        }
        // Actor local-var field mutating method: `actor_var.field.method(args)`.
        // When `actor_var` is `T'actor` (Rc<RefCell<T>> / Arc<Mutex<T>>), field reads use
        // `borrow()` / `lock().unwrap()`, but *mutating* method calls on those fields need
        // write access. Emit `actor_var.borrow_mut().field.method(args)` (single) or
        // `actor_var.lock().unwrap().field.method(args)` (multi).
        // Only applies to methods that require `&mut self` on the field — read-only methods
        // (get, len, contains, …) fall through to more specific handlers below.
        if MUTATING_COLLECTION_METHODS.contains(&method) {
            if let ExprKind::Field(inner_obj, field_name) = &obj.kind {
                if let ExprKind::Var(v) = &inner_obj.kind {
                    if self.is_mutex_local(v.as_str()) || self.var_mutex_task_types.contains(v.as_str()) {
                        let (rust_method, extra_wrap) = map_method(method, args.len(), self.want_raw_option_pop.get());
                        let mut args_s: Vec<String> = args.iter().map(|a| self.emit_expr_owned(&a.value)).collect();
                        // An argument reading `v` again must be evaluated before the write guard.
                        let hoisted = Self::hoist_lent_conflicts_locked(&mut args_s);
                        let guard = self.mutex_var_write(v, v);
                        let call = Self::with_hoisted_args(&hoisted, format!("{}.{}.{}({})", guard, field_name, rust_method, args_s.join(", ")));
                        let call = if let Some(wrap) = extra_wrap { format!("{}{}", call, wrap) } else { call };
                        return Some(call);
                    }
                }
            }
        }
        None
    }

    /// Special-cased method emits that don't fit any general category: `read_line` into
    /// a tracked mutable string var (Arc<str> is immutable, so round-trips through a
    /// temporary `String` buffer), `.clear()` on a mutable string var, and array
    /// `.filter(closure)` (rebinds the closure param to an owned clone, since
    /// `Iterator::filter` passes `&Item` but Boring closures expect an owned value).
    fn try_emit_special_case_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        // Special case: read_line(string_arc_var) — Arc<str> is immutable so we use a
        // temporary String buffer then assign back.
        // tokio BufReader (local var) → async (.await.unwrap_or(0))
        // std::io::stdin() (call result) → sync (.unwrap_or(0), no await)
        if method == "read_line" && !self.expr_receiver_is_known_user_type(obj) {
            if let Some(arg) = args.first() {
                if let ExprKind::Var(v) = &arg.value.kind {
                    if self.string_arc_vars.contains(v.as_str()) {
                        let obj_s = self.emit_expr(obj);
                        return Some(if matches!(&obj.kind, ExprKind::Var(_)) {
                            // async tokio reader
                            format!(
                                "{{ let mut __boring_buf = String::new(); \
                                 let __boring_n = {}.read_line(&mut __boring_buf).await.unwrap_or(0); \
                                 {} = Arc::from(__boring_buf); __boring_n }}",
                                obj_s, v
                            )
                        } else {
                            // sync std::io::Stdin
                            format!(
                                "{{ let mut __boring_buf = String::new(); \
                                 let __boring_n = {}.read_line(&mut __boring_buf).unwrap_or(0); \
                                 {} = Arc::from(__boring_buf); __boring_n }}",
                                obj_s, v
                            )
                        });
                    }
                }
            }
        }
        // Special case: string_arc_var.clear() — reassign to empty Arc<str>
        if method == "clear" {
            if let ExprKind::Var(v) = &obj.kind {
                if self.string_arc_vars.contains(v.as_str()) {
                    return Some(format!("{} = Arc::from(\"\")", v));
                }
            }
        }
        // Array filter: Rust's Iterator::filter passes &Item to the predicate, but Boring
        // closures expect owned values (e.g. `n: n > 0`).  Wrap the closure param with a
        // `.clone()` rebind so `n` inside the body is an owned T, not a &T.
        // Only applies to array filter — not Option::filter (handled below) and not
        // dict::filter (handled in the recv_is_dict block below with a 2-param closure).
        // Also never applies to a user struct/enum's own `filter(closure)` method — this
        // used to have no receiver-type check at all (unlike try_emit_dict_method/
        // try_emit_set_method/try_emit_array_special_method, each gated on their own
        // `expr_is_*`/`expr_receiver_is_known_user_type` check).
        // `arr.reduce(0, (acc, n): acc + n)` over an integer array: the accumulator's type
        // comes from the seed alone, and an untyped literal leaves `acc.wrapping_add(n)` on an
        // ambiguous `{integer}` (E0689). Pin the seed to the element type.
        if matches!(method, "reduce" | "fold") && args.len() == 2 {
            let seed = &args[0].value;
            let literal = match &seed.kind {
                ExprKind::Int(_) | ExprKind::UInt64(_) => true,
                ExprKind::UnaryOp(UnaryOp::Neg, inner) => matches!(inner.kind, ExprKind::Int(_) | ExprKind::UInt64(_)),
                _ => false,
            };
            if literal && self.int_array_elem_rust_ty(obj).is_some() {
                if let Some(elem) = self.array_elem_type(obj) {
                    let mut pinned = args.to_vec();
                    pinned[0].value = Expr { kind: ExprKind::Cast(Box::new(seed.clone()), elem), ..seed.clone() };
                    return Some(self.emit_method_call_inner(obj, method, &pinned));
                }
            }
        }
        // `arr.shuffle()`: `Vec` has no `shuffle` (that is the `rand` crate's). In-place
        // Fisher-Yates on xorshift64, seeded from the OS entropy behind `RandomState` -- the
        // same generator as the interpreter's (`call_array_method`), no dependency.
        if method == "shuffle" && args.is_empty() && self.array_elem_type(obj).is_some() {
            return Some(format!(
                "{{ let __v = &mut {}; let mut __s = {{ use std::hash::{{BuildHasher, Hasher}}; std::collections::hash_map::RandomState::new().build_hasher().finish() }} | 1; for __i in (1..__v.len()).rev() {{ __s ^= __s << 13; __s ^= __s >> 7; __s ^= __s << 17; __v.swap(__i, (__s % (__i as u64 + 1)) as usize); }} }}",
                self.emit_expr(obj)
            ));
        }
        // `arr.drain(a..<b)`: the removed elements as an array. `Vec::drain` wants a
        // `Range<usize>` (Boring's bounds are `int`) and returns a lazy iterator.
        if method == "drain" && args.len() == 1 && self.array_elem_type(obj).is_some() {
            if let ExprKind::Range { start, end, inclusive } = &args[0].value.kind {
                return Some(format!(
                    "{}.drain((({}) as usize)..{}(({}) as usize)).collect::<Vec<_>>()",
                    self.emit_expr(obj), self.emit_expr(start), if *inclusive { "=" } else { "" }, self.emit_expr(end)
                ));
            }
        }
        // `find`/`retain` hand the predicate a `&T` like `filter` below does: same owned
        // rebinding, or a scalar comparison (`x > 1`) compares a reference with a value.
        if matches!(method, "find" | "retain") && args.len() == 1 && !self.is_option_expr(obj)
            && !self.expr_is_dict(obj) && !self.expr_receiver_is_known_user_type(obj)
            && self.array_elem_type(obj).is_some() {
            if let Some(closure_s) = self.emit_owned_closure(&args[0], 0) {
                let obj_s = self.emit_expr(obj);
                return Some(if method == "find" {
                    format!("{}.iter().cloned().find({})", obj_s, closure_s)
                } else {
                    format!("{}.retain({})", obj_s, closure_s)
                });
            }
        }
        if method == "filter" && !self.is_option_expr(obj) && !self.expr_is_dict(obj)
            && !self.expr_receiver_is_known_user_type(obj) {
            if let Some(first_arg) = args.first() {
                if let ExprKind::Closure(params, _, body, _, _) = &first_arg.value.kind {
                    if let Some(param) = params.first() {
                        let pname = &param.name;
                        let mut sub = self.make_sub();
                        self.bind_closure_params(&mut sub, params);
                        let body_s = match body {
                            ClosureBody::Expr(e) => sub.emit_expr(e),
                            ClosureBody::Block(stmts) => {
                                let inner: Vec<String> = stmts.iter().map(|s| sub.emit_stmt_inline(s)).collect();
                                format!("{{ {} }}", inner.join(" "))
                            }
                        };
                        let obj_s = self.emit_expr(obj);
                        let closure_s = format!("|{}| {{ let {} = {}.clone(); {} }}", pname, pname, pname, body_s);
                        return Some(format!("{}.iter().cloned().filter({}).collect::<Vec<_>>()", obj_s, closure_s));
                    }
                }
            }
        }
        None
    }

    /// `x` as an element of a collection whose element type is `T?` (`[int?]`, `{string?}`):
    /// a non-nil value is wrapped in `Some(..)` like any store into a `T?` slot. `None` when the
    /// receiver's element type is not optional (or `x` is the `nil` literal, emitted as is).
    fn optional_elem_arg(&self, obj: &Expr, x: &Expr) -> Option<String> {
        if matches!(x.kind, ExprKind::Nil) { return None; }
        let ty = self.resolve_expr_type(obj)?;
        let elem = match ty.without_mut() {
            Type::Array(e) | Type::ArrayN(e, _) | Type::ArrayNExpr(e, _) | Type::Set(e) => e.without_mut().clone(),
            _ => return None,
        };
        match elem {
            Type::Optional(inner) => Some(self.emit_let_value_optional(&inner, x, false)),
            _ => None,
        }
    }

    /// The element type of a receiver positively known to be an array.
    fn array_elem_type(&self, obj: &Expr) -> Option<Type> {
        match self.resolve_expr_type(obj)?.without_mut() {
            Type::Array(inner) | Type::ArrayN(inner, _) | Type::ArrayNExpr(inner, _) =>
                Some(inner.without_mut().clone()),
            _ => None,
        }
    }

    /// The Rust type of the elements of an array of integers (`isize` for `[int]`), `None`
    /// for any other receiver.
    fn int_array_elem_rust_ty(&self, obj: &Expr) -> Option<String> {
        let ty = self.emit_type(&self.array_elem_type(obj)?);
        super::helpers::is_integer_rust_type(&ty).then_some(ty)
    }

    /// Emits a closure argument with its first (and optionally second) parameter rebound
    /// to an owned clone: iterator adapters like `.filter()`/`.any()` pass `&Item` to the
    /// predicate, but Boring closures expect an owned value. `extra_params > 0` produces a
    /// two-param tuple-destructuring closure (dict `map`/`filter` over `(k, v)`).
    fn emit_owned_closure(&self, arg: &Arg, extra_params: usize) -> Option<String> {
        if let ExprKind::Closure(params, _, body, _, _) = &arg.value.kind {
            if let Some(param) = params.first() {
                let pname = &param.name;
                let mut sub = self.make_sub();
                self.bind_closure_params(&mut sub, params);
                let body_s = match body {
                    ClosureBody::Expr(e) => sub.emit_expr(e),
                    ClosureBody::Block(stmts) => {
                        let inner: Vec<String> = stmts.iter().map(|s| sub.emit_stmt_inline(s)).collect();
                        format!("{{ {} }}", inner.join(" "))
                    }
                };
                let closure_s = if extra_params == 0 {
                    format!("|{}| {{ let {} = {}.clone(); {} }}", pname, pname, pname, body_s)
                } else {
                    // two-param closure (e.g. dict map/filter with (k, v))
                    let p2 = params.get(1).map(|p| p.name.as_str()).unwrap_or("__v");
                    format!("|({}, {})| {{ let {} = {}.clone(); let {} = {}.clone(); {} }}", pname, p2, pname, pname, p2, p2, body_s)
                };
                return Some(closure_s);
            }
        }
        None
    }

    /// Tuple-specific methods (`length`/`count`/`isEmpty`/`first`/`last`/`map`/`all`/`any`).
    /// Tuples are heterogeneous, so only this limited set applies; arity is resolved from
    /// a literal receiver or from `tuple_vars`. `map`/`all`/`any` apply the closure to each
    /// slot independently via a scoped `let`-bind (not a single Rust closure — the slots
    /// can have different types), joined with `,`/`&&`/`||` respectively.
    fn try_emit_tuple_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let tuple_arity: Option<usize> = match &obj.kind {
            ExprKind::Tuple(elems) => Some(elems.len()),
            ExprKind::Var(v) => self.tuple_vars.get(v.as_str()).copied(),
            _ => None,
        };
        let arity = tuple_arity?;
        let obj_s = self.emit_expr(obj);
        match method {
            "length" | "count" if args.is_empty() => {
                return Some(format!("{}", arity));
            }
            "isEmpty" if args.is_empty() => {
                return Some(format!("{}", arity == 0));
            }
            "first" if args.is_empty() && arity > 0 => {
                return Some(format!("{}.0", obj_s));
            }
            "last" if args.is_empty() && arity > 0 => {
                return Some(format!("{}.{}", obj_s, arity - 1));
            }
            "map" if args.len() == 1 && arity > 0 => {
                // Heterogeneous tuple map: apply the closure to each slot independently.
                // Result is a tuple of the same arity with each element transformed.
                // Each slot is emitted as `(|pname| body)(__boring_t.i.clone())` — a Rust
                // closure applied immediately. This lets Rust infer a distinct result type per
                // slot (heterogeneous-safe) and resolves `.value` / struct field accesses
                // correctly via Rust's own type inference rather than the sub-transpiler.
                if let ExprKind::Closure(params, _, body, _, task_flag) = &args[0].value.kind {
                    let pname = params.first().map(|p| p.name.as_str()).unwrap_or("__x");
                    let mut sub = self.make_sub();
                    sub.known_local_vars.insert(pname.to_string());
                    // Mark the closure param as a non-future local so that field accesses
                    // like `.value` are emitted as plain field access, not `.await.unwrap()`.
                    // An empty string as the struct type is enough to satisfy is_known_struct
                    // without incorrectly dispatching any struct method lookups.
                    sub.var_struct_types.insert(pname.to_string(), String::new());
                    if *task_flag { sub.in_async = true; }
                    let body_s = match body {
                        ClosureBody::Expr(e) => sub.emit_expr(e),
                        ClosureBody::Block(stmts) => {
                            let inner: Vec<String> = stmts.iter().map(|s| sub.emit_stmt_inline(s)).collect();
                            format!("{{ {} }}", inner.join(" "))
                        }
                    };
                    // Emit each slot as a scoped let-bind + body.
                    // Using `let pname = t.i.clone(); body` rather than an immediately-invoked
                    // closure so Rust can infer pname's type from the assignment RHS.
                    let slots: Vec<String> = (0..arity)
                        .map(|i| format!("{{ let {} = (__boring_t).{}.clone(); {} }}", pname, i, body_s))
                        .collect();
                    return Some(format!("{{ let __boring_t = {}; ({},) }}", obj_s, slots.join(", ")));
                }
            }
            "all" | "any" if args.len() == 1 && arity > 0 => {
                if let ExprKind::Closure(params, _, body, _, task_flag) = &args[0].value.kind {
                    let pname = params.first().map(|p| p.name.as_str()).unwrap_or("__x");
                    let mut sub = self.make_sub();
                    sub.known_local_vars.insert(pname.to_string());
                    sub.var_struct_types.insert(pname.to_string(), String::new());
                    if *task_flag { sub.in_async = true; }
                    let body_s = match body {
                        ClosureBody::Expr(e) => sub.emit_expr(e),
                        ClosureBody::Block(stmts) => {
                            let inner: Vec<String> = stmts.iter().map(|s| sub.emit_stmt_inline(s)).collect();
                            format!("{{ {} }}", inner.join(" "))
                        }
                    };
                    let op = if method == "all" { " && " } else { " || " };
                    // Wrap each slot in parens: `{ ... } || { ... }` would be parsed by
                    // Rust as an empty-params closure `|| { ... }` — use `({ ... })` instead.
                    let slots: Vec<String> = (0..arity)
                        .map(|i| format!("({{ let {} = (__boring_t).{}.clone(); {} }})", pname, i, body_s))
                        .collect();
                    return Some(format!("{{ let __boring_t = {}; {} }}", obj_s, slots.join(op)));
                }
            }
            _ => {}
        }
        None
    }

    /// A string-method pattern argument (`s.contains(x)`, `split`, `startsWith`, ...) is an
    /// `Rc<str>`/`Arc<str>` that must be coerced with `.as_ref()`, unless it is a literal (already
    /// `&str`) or the source already wrote the coercion itself (`x.asRef()`), which stays as is.
    fn string_pattern_needs_as_ref(arg: &Expr) -> bool {
        match &arg.kind {
            ExprKind::Str(_) => false,
            ExprKind::MethodCall(_, m, margs) => !(margs.is_empty() && (m == "asRef" || m == "as_ref")),
            _ => true,
        }
    }

    /// Emit an argument for an external call whose Rust signature is unknown to Boring.
    /// Literals already are `&str`; non-literal Boring strings need dereferencing from
    /// their `Arc<str>`/`Rc<str>` representation. Explicit `[external_fns]` metadata
    /// bypasses this fallback, which preserves owned arguments where an API requires one.
    pub(crate) fn emit_external_fallback_arg(&self, arg: &Expr) -> String {
        // `x.chars()` handed to an external callee: pass the real `str::chars()` iterator
        // (Item = `char`), not the builtin's `Vec<Arc<str>>` of one-scalar strings — external
        // APIs bounded on `char` (`swash::text::analyze`, `String::from_iter`, ...) cannot
        // accept the latter.
        if let ExprKind::MethodCall(recv, m, margs) = &arg.kind {
            if m == "chars" && margs.is_empty() && self.expr_is_string_receiver(recv) {
                return format!("(&*{}).chars()", self.emit_expr(recv));
            }
        }
        let raw = self.emit_expr(arg);
        let is_string = self.is_string_expr(arg)
            || self.expr_is_string_receiver(arg)
            || self.resolve_expr_type(arg)
                .is_some_and(|ty| Self::is_string_type(&ty));
        if is_string && !matches!(&arg.kind, ExprKind::Str(_)) {
            format!("(&*{})", raw)
        } else {
            raw
        }
    }

    /// Whether `obj` is confirmed to be a string receiver: in `string_vars`/`string_arc_vars`
    /// AND not also tracked as a collection (which would be a false positive), cross-checked
    /// against `var_types` — or a string/interpolation literal directly.
    pub(crate) fn expr_is_string_receiver(&self, obj: &Expr) -> bool {
        match &obj.kind {
            ExprKind::Var(v) => {
                // Must be in string_vars AND confirmed NOT a collection type.
                // string_vars can have false positives (e.g. when a var is also
                // tracked as a Vec), so we cross-check var_types.
                let in_string_set = self.string_arc_vars.contains(v.as_str())
                    || self.string_vars.contains(v.as_str());
                let not_collection = !self.vec_vars.contains(v.as_str())
                    && !self.collection_vars.contains(v.as_str());
                let type_confirms = {
                    let vt = self.local_type(v.as_str());
                    vt.is_none()
                    || matches!(vt, Some(Type::Str))
                    || matches!(vt, Some(Type::Named(n)) if n == "string" || n == "str")
                };
                in_string_set && not_collection && type_confirms
            }
            ExprKind::Str(_) | ExprKind::StringInterp(_) => true,
            // `(d["k"] else ("1")).parseFloat()` / `valueOf(p, "k").parseFloat()`: a
            // defaulted lookup or a call whose declared type is `string`.
            ExprKind::Else(..) | ExprKind::Call(..) => self.resolve_expr_type(obj).is_some_and(|ty| {
                matches!(ty.without_mut(), Type::Str)
                    || matches!(ty.without_mut(), Type::Named(n) if n == "string" || n == "str")
            }),
            // A struct field whose declared type is `string` (`p.txt.parseFloat()`), or a
            // string held in a view/actor lock cell (`__st.draft.value.parseFloat()`).
            ExprKind::Field(_, _) => self.resolve_expr_type(obj).is_some_and(|ty| {
                Self::is_string_type(&ty)
                    || matches!(ty.without_mut(), Type::Named(n) if n == "str")
            }) || self.resolve_lock_subfield(obj).and_then(|(_, _, ty)| ty).is_some_and(|ty| {
                Self::is_string_type(&ty)
                    || matches!(ty.without_mut(), Type::Named(n) if n == "str")
            }),
            // A chained call to a method that itself always returns a string
            // (`line.trim().split(",")`) — without this, the receiver `line.trim()`
            // fails this check (it's a `MethodCall`, not a bare `Var`/literal), so the
            // outer call misses this file's owned-`Arc<str>`-per-element special cases
            // (e.g. `split`'s `.map(|p| Arc::from(p.to_string()))`) and falls back to
            // the generic method emission instead, which — combined with `.trim()`'s own
            // result being wrapped in a fresh owned `Arc::<str>::from(...)` elsewhere —
            // produced `Arc::<str>::from(line.trim()).split(",").collect::<Vec<_>>()`:
            // a `Vec<&str>` borrowing from a temporary that's dropped at the end of the
            // statement (E0716). Recursing into the receiver mirrors the `Var` case's
            // intent for the common "trim then transform" chain.
            ExprKind::MethodCall(inner, m, _) => {
                const STRING_RETURNING_METHODS: &[&str] = &[
                    "trim", "trimStart", "trimEnd",
                    "upper", "toUpper", "toUpperCase", "uppercased",
                    "lower", "toLower", "toLowerCase", "lowercased",
                    "replace", "slice", "repeat", "graphemeSlice",
                ];
                STRING_RETURNING_METHODS.contains(&m.as_str()) && self.expr_is_string_receiver(inner)
            }
            // Indexing a string collection yields a string value too.  The declared-type
            // route covers ordinary `[string]` arrays/dicts; the method-call route is
            // needed for builtin `split`/`chars`, whose return types are synthesized by
            // this emitter rather than recorded in `struct_method_return_types`.
            //
            // Without this, `s.split("\n")[0].split(" ")` missed string dispatch and
            // reached the generic fallback.  Its rendered receiver contains `Arc::<str>`
            // (or `Rc::<str>`), which the fallback mistook for a path and joined to the
            // method with `::`, producing the invalid `]::split(`.
            ExprKind::Index(inner, _) => {
                let declared_string = self.resolve_expr_type(obj).is_some_and(|ty| {
                    matches!(ty.without_mut(), Type::Str)
                        || matches!(ty.without_mut(), Type::Named(n) if n == "string" || n == "str")
                });
                let builtin_string_collection = matches!(&inner.kind,
                    ExprKind::MethodCall(recv, m, _)
                        if matches!(m.as_str(), "split" | "chars" | "graphemes")
                            && self.expr_is_string_receiver(recv)
                );
                declared_string || builtin_string_collection
            }
            _ => false,
        }
    }

    /// Rust expression for the Unicode-scalar-value count of the string expression `obj_s`
    /// (`isize`, parenthesised). `str::len` would be the UTF-8 byte count.
    pub(crate) fn str_scalar_len(obj_s: &str) -> String {
        format!("(AsRef::<str>::as_ref(&{}).chars().count() as isize)", obj_s)
    }

    /// String pseudo-fields: `length` (scalar values), `graphemeCount` (UAX #29 clusters) and
    /// `displayWidth` (terminal cells, each cluster 0..=2). `None` for a non-string receiver
    /// (or a mutex-guarded one), which keeps the generic `map_field` path.
    pub(crate) fn try_emit_string_prop(&self, obj: &Expr, field: &str) -> Option<String> {
        if !matches!(field, "length" | "len" | "count" | "graphemeCount" | "displayWidth") { return None; }
        if let ExprKind::Var(v) = &obj.kind {
            if self.is_mutex_local(v.as_str()) || self.var_mutex_task_types.contains(v.as_str()) {
                return None;
            }
        }
        // A user struct field of this name on a struct-typed receiver is never a string builtin.
        let resolved_str = || self.resolve_expr_type(obj).is_some_and(|ty| {
            matches!(ty.without_mut(), Type::Str)
                || matches!(ty.without_mut(), Type::Named(n) if n == "string" || n == "str")
        });
        // Implicit-self struct field (`label.length` inside a method of the struct declaring
        // a `string label`): not in the local string sets, but declared `string`.
        let implicit_self_str = matches!(&obj.kind, ExprKind::Var(v)
            if !self.known_local_vars.contains(v.as_str())
                && self.self_type.as_deref()
                    .and_then(|t| self.struct_fields.get(t))
                    .and_then(|fs| fs.iter().find(|(n, _)| n == v))
                    .is_some_and(|(_, ty)| matches!(ty.without_mut(), Type::Str)
                        || matches!(ty.without_mut(), Type::Named(n) if n == "string" || n == "str")));
        let is_str = self.expr_is_string_receiver(obj)
            || (matches!(&obj.kind, ExprKind::BinOp(..)) && self.is_string_expr(obj))
            || implicit_self_str
            || resolved_str();
        if !is_str { return None; }
        let obj_s = self.emit_expr(obj);
        Some(match field {
            "graphemeCount" => {
                self.uses_unicode.set(true);
                format!("(unicode_segmentation::UnicodeSegmentation::graphemes(AsRef::<str>::as_ref(&{}), true).count() as isize)", obj_s)
            }
            "displayWidth" => {
                self.uses_unicode.set(true);
                format!("(unicode_segmentation::UnicodeSegmentation::graphemes(AsRef::<str>::as_ref(&{}), true).map(|g| unicode_width::UnicodeWidthStr::width(g).min(2)).sum::<usize>() as isize)", obj_s)
            }
            _ => Self::str_scalar_len(&obj_s),
        })
    }

    /// String-specific methods: `parseInt`/`parseFloat`, `chars`/`split` (threading-mode-aware
    /// `Rc<str>`/`Arc<str>` element type), `indexOf`/`slice`/`startsWith`/`endsWith`/`contains`/
    /// `replace`/`repeat`/`trim*`/`toUpper*`/`toLower*`. Coerces non-literal pattern args with
    /// `.as_ref()` since `Rc<str>`/`Arc<str>` don't implement `Pattern` directly.
    fn try_emit_string_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        if !self.expr_is_string_receiver(obj) { return None; }
        let obj_s = self.emit_expr(obj);
        match method {
            "parseInt" => {
                return Some(format!("{}.trim().parse::<isize>().ok()", obj_s));
            }
            "parseFloat" => {
                return Some(format!("{}.trim().parse::<f64>().ok()", obj_s));
            }
            "parseFloat32" => {
                return Some(format!("{}.trim().parse::<f32>().ok()", obj_s));
            }
            "parseFloat16" => {
                return Some(format!("{}.trim().parse::<f32>().ok().map(half::f16::from_f32)", obj_s));
            }
            "chars" => {
                // Use threading-mode-aware string type (Rc<str> in single-thread, Arc<str> in multi).
                let str_ty = if self.use_rc_str() { "Rc::<str>" } else { "Arc::<str>" };
                let vec_ty = if self.use_rc_str() { "Rc<str>" } else { "Arc<str>" };
                return Some(format!(
                    "{}.chars().map(|c| {}::from(c.to_string())).collect::<Vec<{}>>()",
                    obj_s, str_ty, vec_ty
                ));
            }
            "indexOf" => {
                let sub_s = args.first().map(|a| self.emit_expr(&a.value))
                    .unwrap_or_else(|| "\"\"".to_string());
                // `AsRef::<str>::as_ref(&arg)` yields a `&str` for the needle whatever its
                // reference depth: `Rc<str>`/`Arc<str>`, `&Rc<str>`/`&Arc<str>` (a payload
                // borrowed by a `match`/`if let`), `&str` or `String` (`&*arg` only peels one
                // layer, so a borrowed `Arc<str>` stayed `&Arc<str>`, not a `Pattern`). `find`
                // yields a UTF-8 byte offset; Boring offsets are Unicode scalar values (the
                // unit of `length`/`slice`/`s[i]`), so convert by counting the prefix's chars.
                return Some(format!(
                    "{{ let __s: &str = &*{}; __s.find(AsRef::<str>::as_ref(&{})).map(|i| __s[..i].chars().count() as isize) }}",
                    obj_s, sub_s
                ));
            }
            // `length` is the Unicode-scalar-value count (not `str::len`'s UTF-8 byte count).
            "len" | "length" if args.is_empty() => {
                return Some(Self::str_scalar_len(&obj_s));
            }
            "graphemes" if args.is_empty() => {
                self.uses_unicode.set(true);
                let str_ty = if self.use_rc_str() { "Rc::<str>" } else { "Arc::<str>" };
                let vec_ty = if self.use_rc_str() { "Rc<str>" } else { "Arc<str>" };
                return Some(format!(
                    "unicode_segmentation::UnicodeSegmentation::graphemes(AsRef::<str>::as_ref(&{}), true).map(|g| {}::from(g)).collect::<Vec<{}>>()",
                    obj_s, str_ty, vec_ty
                ));
            }
            "graphemeSlice" if args.len() >= 2 => {
                self.uses_unicode.set(true);
                let from_s = self.emit_expr(&args[0].value);
                let to_s   = self.emit_expr(&args[1].value);
                let str_ty = if self.use_rc_str() { "Rc::<str>" } else { "Arc::<str>" };
                // Out-of-range bounds clamp to [0, graphemeCount]; an inverted range is "".
                // `let __o = &recv` extends a temporary receiver's lifetime (a field receiver renders as
                // `c.text.clone()`; borrowing it inside the `let __s` call would drop it, E0716) without
                // moving a plain variable receiver.
                return Some(format!(
                    "{{ let __o = &{}; let __s: &str = AsRef::<str>::as_ref(__o); let __n = unicode_segmentation::UnicodeSegmentation::graphemes(__s, true).count() as i64; let __from = (({}) as i64).clamp(0, __n) as usize; let __to = (({}) as i64).clamp(0, __n) as usize; {}::from(unicode_segmentation::UnicodeSegmentation::graphemes(__s, true).skip(__from).take(__to.saturating_sub(__from)).collect::<String>().as_str()) }}",
                    obj_s, from_s, to_s, str_ty
                ));
            }
            "slice" if args.len() >= 2 => {
                let start_s = self.emit_expr(&args[0].value);
                let end_s   = self.emit_expr(&args[1].value);
                // Bind start to a local so it is not double-evaluated (fix #23).
                // Wrap in Rc<str>/Arc<str> (threading-mode aware) so the result type is `string`.
                let is_single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
                let str_ty = if is_single { "Rc::<str>" } else { "Arc::<str>" };
                return Some(format!(
                    "{{ let __start = ({}) as usize; {}::from({}.chars().skip(__start).take(({}) as usize - __start).collect::<String>().as_str()) }}",
                    start_s, str_ty, obj_s, end_s
                ));
            }
            // `s.lines()` is a `[string]` like `split` (the book's string reference), not Rust's
            // lazy `Lines` iterator, which has no `len()` and yields `&str`.
            "lines" if args.is_empty() => {
                let is_single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
                let str_ty = if is_single { "Rc::<str>" } else { "Arc::<str>" };
                return Some(format!("{}.lines().map(|p| {}::from(p)).collect::<Vec<_>>()", obj_s, str_ty));
            }
            // Pattern methods: Rc<str>/Arc<str> doesn't implement Pattern, need .as_ref().
            // For &str literals, no coercion needed (already &str which implements Pattern).
            "split" => {
                let sep_arg = args.first();
                let needs_coerce = sep_arg.map(|a| Self::string_pattern_needs_as_ref(&a.value)).unwrap_or(false);
                let sep_s = sep_arg.map(|a| self.emit_expr(&a.value))
                    .unwrap_or_else(|| "\"\"".to_string());
                let sep_s = if needs_coerce { format!("{}.as_ref()", sep_s) } else { sep_s };
                let is_single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
                let str_ty = if is_single { "Rc::<str>" } else { "Arc::<str>" };
                return Some(format!(
                    "{}.split({}).map(|p| {}::from(p.to_string())).collect::<Vec<_>>()",
                    obj_s, sep_s, str_ty
                ));
            }
            "startsWith" | "hasPrefix" => {
                let arg = args.first();
                let needs_coerce = arg.map(|a| Self::string_pattern_needs_as_ref(&a.value)).unwrap_or(false);
                let arg_s = arg.map(|a| self.emit_expr(&a.value)).unwrap_or_else(|| "\"\"".to_string());
                let arg_s = if needs_coerce { format!("{}.as_ref()", arg_s) } else { arg_s };
                return Some(format!("{}.starts_with({})", obj_s, arg_s));
            }
            "endsWith" | "hasSuffix" => {
                let arg = args.first();
                let needs_coerce = arg.map(|a| Self::string_pattern_needs_as_ref(&a.value)).unwrap_or(false);
                let arg_s = arg.map(|a| self.emit_expr(&a.value)).unwrap_or_else(|| "\"\"".to_string());
                let arg_s = if needs_coerce { format!("{}.as_ref()", arg_s) } else { arg_s };
                return Some(format!("{}.ends_with({})", obj_s, arg_s));
            }
            "contains" => {
                let arg = args.first();
                let needs_coerce = arg.map(|a| Self::string_pattern_needs_as_ref(&a.value)).unwrap_or(false);
                let arg_s = arg.map(|a| self.emit_expr(&a.value)).unwrap_or_else(|| "\"\"".to_string());
                let arg_s = if needs_coerce { format!("{}.as_ref()", arg_s) } else { arg_s };
                return Some(format!("{}.contains({})", obj_s, arg_s));
            }
            "replace" | "replaceAll" => {
                let from_arg = args.first();
                let to_arg = args.get(1);
                let from_needs_coerce = from_arg.map(|a| !matches!(&a.value.kind, ExprKind::Str(_))).unwrap_or(false);
                let to_needs_coerce = to_arg.map(|a| !matches!(&a.value.kind, ExprKind::Str(_))).unwrap_or(false);
                let from_s = from_arg.map(|a| self.emit_expr(&a.value)).unwrap_or_else(|| "\"\"".to_string());
                let to_s = to_arg.map(|a| self.emit_expr(&a.value)).unwrap_or_else(|| "\"\"".to_string());
                let from_s = if from_needs_coerce { format!("{}.as_ref()", from_s) } else { from_s };
                let to_s = if to_needs_coerce { format!("{}.as_ref()", to_s) } else { to_s };
                let is_single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
                let str_ty = if is_single { "Rc::<str>" } else { "Arc::<str>" };
                return Some(format!(
                    "{}::from({}.replace({}, {}).as_str())",
                    str_ty, obj_s, from_s, to_s
                ));
            }
            "repeat" if !args.is_empty() => {
                let n_s = self.emit_expr(&args[0].value);
                let is_single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
                let str_ty = if is_single { "Rc::<str>" } else { "Arc::<str>" };
                return Some(format!("{}::from({}.repeat(({}) as usize).as_str())", str_ty, obj_s, n_s));
            }
            "trim" | "trimStart" | "trimEnd" => {
                let is_single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
                let str_ty = if is_single { "Rc::<str>" } else { "Arc::<str>" };
                let rust_m = match method { "trimStart" => "trim_start", "trimEnd" => "trim_end", _ => "trim" };
                return Some(format!("{}::from({}.{}())", str_ty, obj_s, rust_m));
            }
            "toUpperCase" | "uppercased" | "upper" | "to_upper" | "toUpper" => {
                let is_single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
                let str_ty = if is_single { "Rc::<str>" } else { "Arc::<str>" };
                return Some(format!("{}::from({}.to_uppercase().as_str())", str_ty, obj_s));
            }
            "toLowerCase" | "lowercased" | "lower" | "to_lower" | "toLower" => {
                let is_single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
                let str_ty = if is_single { "Rc::<str>" } else { "Arc::<str>" };
                return Some(format!("{}::from({}.to_lowercase().as_str())", str_ty, obj_s));
            }
            _ => {}
        }
        None
    }

    /// Dict (`HashMap`)-specific methods: `keys`/`values`/`get`(+default)/`set`|`put`/
    /// `contains`|`containsKey`|`has`/`remove`/`map`/`filter` (the latter two via
    /// `emit_owned_closure` with a 2-param `(k, v)` closure).
    fn try_emit_dict_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        if !self.expr_is_dict(obj) { return None; }
        let obj_s = self.emit_expr(obj);
        match method {
            "keys" => {
                return Some(format!("{}.keys().cloned().collect::<Vec<_>>()", obj_s));
            }
            "values" => {
                return Some(format!("{}.values().cloned().collect::<Vec<_>>()", obj_s));
            }
            "get" if args.len() >= 2 => {
                let key_s = self.emit_dict_key_borrow(&args[0].value);
                let def_s = self.emit_expr(&args[1].value);
                return Some(format!("{}.get({}).cloned().unwrap_or({})", obj_s, key_s, def_s));
            }
            "get" if args.len() == 1 => {
                let key_s = self.emit_dict_key_borrow(&args[0].value);
                // Non-`Clone` std handle values (`{int=TcpListener}`): lend `Option<&V>` instead of
                // cloning (E0277); method calls auto-borrow through the reference.
                if self.dict_value_is_external_non_clone(obj) {
                    return Some(format!("{}.get({})", obj_s, key_s));
                }
                return Some(format!("{}.get({}).cloned()", obj_s, key_s));
            }
            "set" | "put" if args.len() >= 2 => {
                let key_s = self.emit_expr_owned(&args[0].value);
                let val_s = self.emit_dict_value_store(obj, &args[1].value);
                return Some(format!("{}.insert({}, {})", obj_s, key_s, val_s));
            }
            "contains" | "containsKey" | "has" if !args.is_empty() => {
                let key_s = self.emit_dict_key_borrow(&args[0].value);
                return Some(format!("{}.contains_key({})", obj_s, key_s));
            }
            "remove" if !args.is_empty() => {
                let key_s = self.emit_dict_key_borrow(&args[0].value);
                return Some(format!("{}.remove({})", obj_s, key_s));
            }
            "map" => {
                if let Some(first_arg) = args.first() {
                    if let ExprKind::Closure(params, _, body, _, _) = &first_arg.value.kind {
                        let kname = params.first().map(|p| p.name.as_str()).unwrap_or("k");
                        let vname = params.get(1).map(|p| p.name.as_str()).unwrap_or("v");
                        let mut sub = self.make_sub();
                        self.bind_closure_params(&mut sub, params);
                        let body_s = match body {
                            ClosureBody::Expr(e) => sub.emit_expr(e),
                            ClosureBody::Block(stmts) => {
                                let inner: Vec<String> = stmts.iter().map(|s| sub.emit_stmt_inline(s)).collect();
                                format!("{{ {} }}", inner.join(" "))
                            }
                        };
                        return Some(format!(
                            "{}.iter().map(|({}, {})| {{ let {} = {}.clone(); let {} = {}.clone(); ({}.clone(), {}) }}).collect::<HashMap<_,_>>()",
                            obj_s, kname, vname, kname, kname, vname, vname, kname, body_s
                        ));
                    }
                }
            }
            "filter" => {
                if let Some(first_arg) = args.first() {
                    if let Some(closure_s) = self.emit_owned_closure(first_arg, 1) {
                        return Some(format!(
                            "{}.clone().into_iter().filter({}).collect::<HashMap<_,_>>()",
                            obj_s, closure_s
                        ));
                    }
                }
            }
            _ => {}
        }
        None
    }

    /// Set (`HashSet`)-specific methods: `toArray`, `union`/`intersection`/`difference`,
    /// `add`|`insert`, `remove`, `contains`.
    fn try_emit_set_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        if !self.expr_is_set(obj) { return None; }
        let obj_s = self.emit_expr(obj);
        match method {
            "toArray" => {
                return Some(format!("{}.iter().cloned().collect::<Vec<_>>()", obj_s));
            }
            "union" => {
                let other_s = args.first().map(|a| self.emit_expr(&a.value))
                    .unwrap_or_else(|| "Default::default()".to_string());
                return Some(format!("{}.union(&{}).cloned().collect::<HashSet<_>>()", obj_s, other_s));
            }
            "intersection" => {
                let other_s = args.first().map(|a| self.emit_expr(&a.value))
                    .unwrap_or_else(|| "Default::default()".to_string());
                return Some(format!("{}.intersection(&{}).cloned().collect::<HashSet<_>>()", obj_s, other_s));
            }
            "difference" => {
                let other_s = args.first().map(|a| self.emit_expr(&a.value))
                    .unwrap_or_else(|| "Default::default()".to_string());
                return Some(format!("{}.difference(&{}).cloned().collect::<HashSet<_>>()", obj_s, other_s));
            }
            // `HashSet::is_subset` takes the other set by reference.
            "isSubset" | "isSuperset" if args.len() == 1 => {
                let other_s = self.emit_expr(&args[0].value);
                let rust = if method == "isSubset" { "is_subset" } else { "is_superset" };
                return Some(format!("{}.{}(&{})", obj_s, rust, other_s));
            }
            "add" | "insert" if !args.is_empty() => {
                let val_s = self.optional_elem_arg(obj, &args[0].value)
                    .unwrap_or_else(|| self.emit_expr_owned(&args[0].value));
                return Some(format!("{}.insert({})", obj_s, val_s));
            }
            "remove" if !args.is_empty() => {
                let val_s = self.optional_elem_arg(obj, &args[0].value)
                    .unwrap_or_else(|| self.emit_expr_owned(&args[0].value));
                return Some(format!("{}.remove(&{})", obj_s, val_s));
            }
            "contains" | "has" if !args.is_empty() => {
                let val_s = self.optional_elem_arg(obj, &args[0].value)
                    .unwrap_or_else(|| self.emit_expr_owned(&args[0].value));
                return Some(format!("{}.contains(&{})", obj_s, val_s));
            }
            _ => {}
        }
        None
    }

    /// Array/iterator methods needing special emit beyond the generic `map_method` fallback
    /// (closures with owned-rebind, or block-expr construction): `future.value()`/`.wait()`,
    /// `joined`/`join`, `any`/`all`/`flatMap`/`count` (closure form), `sortBy`/`sortedBy`/
    /// `sorted`, `flat`, `zip`, `enumerate`, `slice`/`take`/`drop`, `min`/`max`/`sum`, `indexOf`.
    fn try_emit_array_special_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        // Unlike try_emit_dict_method/try_emit_set_method/try_emit_string_method (each gated on
        // `expr_is_dict`/`expr_is_set`/`expr_is_string_receiver`), the cases below used to have no
        // receiver-type guard at all — `min`/`max`/`sum`/`count`/`indexOf`/`any`/`all`/etc. fired
        // on method name alone. A user struct/enum method sharing one of those names must dispatch
        // through emit_method_call_fallback's own-member resolution instead; see
        // `expr_receiver_is_known_user_type`'s doc.
        if self.expr_receiver_is_known_user_type(obj) {
            return None;
        }
        // An external module/type path receiver (`mem.take(t)`, meant as `std::mem::take`)
        // must never be misidentified as a collection method purely by name — see
        // `expr_is_path_receiver`'s doc comment for the motivating bug (`mem.take(t)` was
        // being rewritten into `mem.iter().cloned().take(...)`).
        if self.expr_is_path_receiver(obj) {
            return None;
        }
        // `future.value()` and `future.wait()` — method-call syntax for task results.
        // Equivalent to the field-access forms `future.value` / `future.wait`.
        // Delegate to emit_expr for the Field variant, which has the full
        // throws-aware .await.unwrap()? logic.
        if (method == "value" || method == "wait") && args.is_empty() {
            if let ExprKind::Var(v) = &obj.kind {
                if self.task_vars.contains(v.as_str())
                    || self.join_handle_vars.contains(v.as_str())
                {
                    // Delegate to emit_expr(Field(obj, method)) which has the full
                    // throws-aware .await.unwrap()? / .await.unwrap() logic.
                    let field_expr = crate::ast::Expr {
                        kind: crate::ast::ExprKind::Field(Box::new(obj.clone()), method.to_string()),
                        line: obj.line, col: obj.col, len: 0,
                    };
                    return Some(self.emit_expr(&field_expr));
                }
            }
        }

        // `joined(sep)` — join a Vec<Arc<str>> with a separator.
        // `Vec<Arc<str>>::join()` needs &str as separator (Arc<str> is emitted by the
        // standard arg-coercion path). We deref with &* to obtain &str.
        if method == "joined" || method == "join" {
            let obj_s = self.emit_expr(obj);
            let sep_s = args.first()
                .map(|a| self.emit_expr_owned(&a.value))
                .unwrap_or_else(|| self.str_from(""));
            // Wrapped in `Arc<str>` so the result is a boring `string` everywhere
            // (return type, `assert_eq` against a literal, ...), not a bare `String`.
            return Some(format!("Arc::<str>::from({}.iter().map(|__s| __s.as_ref()).collect::<Vec<&str>>().join(&*{}))", obj_s, sep_s));
        }

        // `any(closure)` → iter().cloned().any(|x| { let x = x.clone(); body })
        if method == "any" {
            if let Some(first_arg) = args.first() {
                if let Some(closure_s) = self.emit_owned_closure(first_arg, 0) {
                    let obj_s = self.emit_expr(obj);
                    return Some(format!("{}.iter().cloned().any({})", obj_s, closure_s));
                }
            }
        }
        // `all(closure)` → iter().cloned().all(...)
        if method == "all" {
            if let Some(first_arg) = args.first() {
                if let Some(closure_s) = self.emit_owned_closure(first_arg, 0) {
                    let obj_s = self.emit_expr(obj);
                    return Some(format!("{}.iter().cloned().all({})", obj_s, closure_s));
                }
            }
        }
        // `flatMap(closure)` → iter().cloned().flat_map(...).collect::<Vec<_>>()
        if method == "flatMap" {
            if let Some(first_arg) = args.first() {
                if let Some(closure_s) = self.emit_owned_closure(first_arg, 0) {
                    let obj_s = self.emit_expr(obj);
                    return Some(format!("{}.iter().cloned().flat_map({}).collect::<Vec<_>>()", obj_s, closure_s));
                }
            }
        }
        // `count(closure?)` → with closure: filter+count; without: len() as i64
        if method == "count" {
            if let Some(first_arg) = args.first() {
                if let Some(closure_s) = self.emit_owned_closure(first_arg, 0) {
                    let obj_s = self.emit_expr(obj);
                    return Some(format!("({}.iter().cloned().filter({}).count() as i64)", obj_s, closure_s));
                }
            }
            // No closure: fallthrough to map_method which maps "count" → "len" as i64.
        }
        // Rust floats only implement `PartialOrd`, so their in-place sort must use
        // the same partial-comparison policy as `sorted()`/`min()`/`max()` below.
        // This includes `half::f16`, as well as f32/f64 arrays that would otherwise
        // fail to compile because Vec::sort requires Ord.
        if method == "sort" && args.is_empty() && self.float_array_elem_ty(obj).is_some() {
            let obj_s = self.emit_expr(obj);
            return Some(format!(
                "{}.sort_by(|__a, __b| __a.partial_cmp(__b).unwrap_or(std::cmp::Ordering::Equal))",
                obj_s
            ));
        }
        // `sortBy(closure)` — in-place sort by key extractor (mutating).
        // Emits: obj.sort_by_key(|param| key_expr)
        if method == "sortBy" {
            if let Some(first_arg) = args.first() {
                if let ExprKind::Closure(params, _, body, _, _) = &first_arg.value.kind {
                    if let Some(param) = params.first() {
                        let pname = &param.name;
                        let mut sub = self.make_sub();
                        self.bind_closure_params(&mut sub, params);
                        let body_s = match body {
                            ClosureBody::Expr(e) => sub.emit_expr(e),
                            ClosureBody::Block(stmts) => {
                                let inner: Vec<String> = stmts.iter().map(|s| sub.emit_stmt_inline(s)).collect();
                                format!("{{ {} }}", inner.join(" "))
                            }
                        };
                        let obj_s = self.emit_expr(obj);
                        return Some(format!(
                            "{}.sort_by(|{}, __boring_b| {{ let __boring_ka = {{ let {} = {}.clone(); {} }}; let __boring_kb = {{ let {} = __boring_b.clone(); {} }}; __boring_ka.partial_cmp(&__boring_kb).unwrap_or(std::cmp::Ordering::Equal) }})",
                            obj_s, pname, pname, pname, body_s, pname, body_s
                        ));
                    }
                }
            }
        }
        // `sortedBy(closure)` → { let mut __v = obj.clone(); __v.sort_by_key(...); __v.iter().cloned().collect::<Vec<_>>() }
        // The collect at the end makes looks_like_collection() return true so print wraps with BoringFmt.
        if method == "sortedBy" {
            if let Some(first_arg) = args.first() {
                if let ExprKind::Closure(params, _, body, _, _) = &first_arg.value.kind {
                    if let Some(param) = params.first() {
                        let pname = &param.name;
                        let mut sub = self.make_sub();
                        self.bind_closure_params(&mut sub, params);
                        let body_s = match body {
                            ClosureBody::Expr(e) => sub.emit_expr(e),
                            ClosureBody::Block(stmts) => {
                                let inner: Vec<String> = stmts.iter().map(|s| sub.emit_stmt_inline(s)).collect();
                                format!("{{ {} }}", inner.join(" "))
                            }
                        };
                        let obj_s = self.emit_expr(obj);
                        return Some(format!(
                            "{{ let mut __boring_v = {}.clone(); __boring_v.sort_by_key(|{}| {{ let {} = {}.clone(); {} }}); __boring_v.iter().cloned().collect::<Vec<_>>() }}",
                            obj_s, pname, pname, pname, body_s
                        ));
                    }
                }
            }
        }
        // `sorted()` → { let mut __v = obj.clone(); __v.sort_by(...); __v.iter().cloned().collect::<Vec<_>>() }
        // The collect at the end makes looks_like_collection() return true so print wraps with BoringFmt.
        if method == "sorted" && args.is_empty() {
            let obj_s = self.emit_expr(obj);
            return Some(format!(
                "{{ let mut __boring_v = {}.clone(); __boring_v.sort_by(|__a, __b| __a.partial_cmp(__b).unwrap_or(std::cmp::Ordering::Equal)); __boring_v.iter().cloned().collect::<Vec<_>>() }}",
                obj_s
            ));
        }
        // `flat()` → into_iter().flatten().collect::<Vec<_>>()
        if method == "flat" && args.is_empty() {
            let obj_s = self.emit_expr(obj);
            return Some(format!("{}.into_iter().flatten().collect::<Vec<_>>()", obj_s));
        }
        // `zip(other)` → iter().cloned().zip(other.iter().cloned()).map(|(a,b)| (a,b)).collect::<Vec<_>>()
        if method == "zip" {
            if let Some(other_arg) = args.first() {
                let obj_s   = self.emit_expr(obj);
                let other_s = self.emit_expr(&other_arg.value);
                return Some(format!(
                    "{}.iter().cloned().zip({}.iter().cloned()).map(|(a,b)| (a,b)).collect::<Vec<_>>()",
                    obj_s, other_s
                ));
            }
        }
        // `enumerate()` → iter().cloned().enumerate().map(|(i,x)| (i as i64,x)).collect::<Vec<_>>()
        if method == "enumerate" && args.is_empty() {
            let obj_s = self.emit_expr(obj);
            return Some(format!(
                "{}.iter().cloned().enumerate().map(|(i,x)| (i as i64,x)).collect::<Vec<_>>()",
                obj_s
            ));
        }
        // `slice(start, end)` on arrays → [start..end].iter().cloned().collect::<Vec<_>>()
        // Using .iter().cloned().collect instead of .to_vec() so looks_like_collection() detects it.
        if method == "slice" && args.len() >= 2 && !self.expr_is_string_receiver(obj) {
            let obj_s   = self.emit_expr(obj);
            let start_s = self.emit_expr(&args[0].value);
            let end_s   = self.emit_expr(&args[1].value);
            return Some(format!("{}[({}) as usize..({}) as usize].iter().cloned().collect::<Vec<_>>()", obj_s, start_s, end_s));
        }
        // `take(n)` → iter().cloned().take(n as usize).collect::<Vec<_>>()
        if method == "take" {
            if let Some(n_arg) = args.first() {
                let obj_s = self.emit_expr(obj);
                let n_s   = self.emit_expr(&n_arg.value);
                return Some(format!(
                    "{}.iter().cloned().take(({}) as usize).collect::<Vec<_>>()",
                    obj_s, n_s
                ));
            }
        }
        // `drop(n)` → iter().cloned().skip(n as usize).collect::<Vec<_>>()
        if method == "drop" {
            if let Some(n_arg) = args.first() {
                let obj_s = self.emit_expr(obj);
                let n_s   = self.emit_expr(&n_arg.value);
                return Some(format!(
                    "{}.iter().cloned().skip(({}) as usize).collect::<Vec<_>>()",
                    obj_s, n_s
                ));
            }
        }
        // `min()` → iter().cloned().min_by(|a,b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or_default()
        if method == "min" && args.is_empty() {
            let obj_s = self.emit_expr(obj);
            return Some(format!(
                "{}.iter().cloned().min_by(|__a,__b| __a.partial_cmp(__b).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or_default()",
                obj_s
            ));
        }
        // `max()` → iter().cloned().max_by(...)
        if method == "max" && args.is_empty() {
            let obj_s = self.emit_expr(obj);
            return Some(format!(
                "{}.iter().cloned().max_by(|__a,__b| __a.partial_cmp(__b).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or_default()",
                obj_s
            ));
        }
        // `sum()` → iter().cloned().sum::<T>() where T is the receiver's known element
        // type. A hardcoded `::<i64>()` broke summing a `[float]` (Sum<f64> isn't
        // implemented for i64); omitting the turbofish entirely instead broke callers
        // with no surrounding type context to infer from (e.g. `print arr.sum()`).
        // Default to i64 (the historical behavior) unless the receiver is positively
        // known to be a float array.
        if method == "sum" && args.is_empty() {
            let obj_s = self.emit_expr(obj);
            // An integer array sums in its own element type (`[int]` is `Vec<isize>`: there is
            // no `Sum<isize>` for `i64`).
            let elem_ty = self.float_array_elem_ty(obj).map(str::to_string)
                .or_else(|| self.int_array_elem_rust_ty(obj))
                .unwrap_or_else(|| "i64".to_string());
            return Some(format!("{}.iter().cloned().sum::<{}>()", obj_s, elem_ty));
        }
        // `indexOf(val)` on arrays → iter().position(|x| *x == val).map(|i| i as i64)
        // Note: the map_method fallback maps indexOf → iter().position which returns Option<usize>;
        // we need Option<isize> to match interpreter semantics (indexOf returns `int`).
        // `indexOf((t): pred)` — a closure/predicate argument (the same shorthand
        // `.find()` accepts) must be passed straight through to `.position()` as the
        // predicate itself, not compared with `==`: `__x == &(|t| ...)` doesn't even
        // type-check (comparing an element to a closure), which is what this emitted
        // before this fix whenever `indexOf`'s argument was a closure instead of a
        // plain value.
        if method == "indexOf" && !self.expr_is_string_receiver(obj) {
            if let Some(val_arg) = args.first() {
                let obj_s = self.emit_expr(obj);
                if matches!(&val_arg.value.kind, ExprKind::Closure(..)) {
                    let pred_s = self.emit_expr(&val_arg.value);
                    return Some(format!(
                        "{}.iter().position({}).map(|i| i as isize)",
                        obj_s, pred_s
                    ));
                }
                let val_s = self.optional_elem_arg(obj, &val_arg.value)
                    .unwrap_or_else(|| self.emit_expr(&val_arg.value));
                return Some(format!(
                    "{}.iter().position(|__x| __x == &({})).map(|i| i as isize)",
                    obj_s, val_s
                ));
            }
        }
        None
    }

    /// Option-chain short-circuit: when the receiver is `Option`-like and the method is one
    /// that operates on `Option` directly (`map`, `filter`, `or`/`or_else`, `flatten`,
    /// `and_then`), emit it without the `iter`/`collect` wrapping the generic fallback would
    /// otherwise add for `Vec` receivers.
    fn try_emit_option_chain_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        const OPTION_CHAIN_METHODS: &[&str] = &["map", "filter", "or", "or_else", "flatten", "and_then"];
        if !(OPTION_CHAIN_METHODS.contains(&method) && self.is_option_expr(obj)) { return None; }
        let obj_s = self.emit_expr(obj);
        let closure_args: Vec<String> = args.iter().map(|a| self.emit_expr(&a.value)).collect();
        let call = format!("{}.{}({})", obj_s, method, closure_args.join(", "));
        Some(if self.in_async && self.instance_task_methods.contains(method) {
            format!("{}.await", call)
        } else {
            call
        })
    }

    /// Float math methods (`sqrt`/`abs`/`floor`/trig/`pow`/`log`/`atan2`/`clamp`/etc.), mapped
    /// to their Rust `f64` equivalents. Only intercepts when the receiver is known to be a
    /// numeric primitive (literal, tracked numeric var, or numeric cast) — not a struct, so a
    /// user-defined method of the same name on a numeric-like struct still dispatches normally.
    fn try_emit_float_math_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let receiver_is_float = match &obj.kind {
            ExprKind::Float(_) => true,
            ExprKind::Int(_)   => true,
            ExprKind::Var(_) | ExprKind::Cast(_, _) => self.resolve_expr_type(obj).as_ref()
                .and_then(Self::numeric_scalar_is_float).is_some()
                || self.infer_float_width(obj).is_some(),
            _ => self.resolve_expr_type(obj).as_ref()
                .and_then(Self::numeric_scalar_is_float).is_some()
                || self.infer_float_width(obj).is_some(),
        };
        if !receiver_is_float { return None; }
        const FLOAT_UNARY_METHODS: &[(&str, &str)] = &[
            ("sqrt",  "sqrt"),  ("cbrt",   "cbrt"),  ("abs",   "abs"),
            ("floor", "floor"), ("ceil",   "ceil"),  ("round", "round"),
            ("exp",   "exp"),   ("exp2",   "exp2"),  ("ln",    "ln"),
            ("log2",  "log2"),  ("log10",  "log10"),
            ("sin",   "sin"),   ("cos",    "cos"),   ("tan",   "tan"),
            ("asin",  "asin"),  ("acos",   "acos"),  ("atan",  "atan"),
            ("sinh",  "sinh"),  ("cosh",   "cosh"),  ("tanh",  "tanh"),
            ("signum","signum"),("recip",  "recip"),
            ("toRadians","to_radians"), ("toDegrees","to_degrees"),
        ];
        if let Some(&(_, rust_name)) = FLOAT_UNARY_METHODS.iter().find(|&&(n, _)| n == method) {
            let ty = self.math_builtin_float_ty(obj);
            let obj_s = self.emit_math_operand(obj, ty);
            return Some(self.wrap_math_result(obj, format!("{}.{}()", obj_s, rust_name)));
        }
        if method == "log" {
            let ty = self.math_builtin_float_ty(obj);
            let obj_s = self.emit_math_operand(obj, ty);
            let base = args.first().map(|a| self.emit_math_operand(&a.value, ty))
                .unwrap_or_else(|| format!("std::{ty}::consts::E"));
            return Some(self.wrap_math_result(obj, format!("{}.log({})", obj_s, base)));
        }
        if method == "atan2" {
            let ty = self.math_builtin_float_ty(obj);
            let obj_s = self.emit_math_operand(obj, ty);
            let other = args.first().map(|a| self.emit_math_operand(&a.value, ty))
                .unwrap_or_else(|| format!("0.0 as {ty}"));
            return Some(self.wrap_math_result(obj, format!("{}.atan2({})", obj_s, other)));
        }
        if method == "clamp" && args.len() >= 2 {
            let ty = self.math_builtin_float_ty(obj);
            let obj_s = self.emit_math_operand(obj, ty);
            let lo = self.emit_math_operand(&args[0].value, ty);
            let hi = self.emit_math_operand(&args[1].value, ty);
            return Some(self.wrap_math_result(obj, format!("{}.clamp({}, {})", obj_s, lo, hi)));
        }
        None
    }

    /// `Some(true)` when `ty` is a known FLOAT scalar type, `Some(false)` for a known
    /// INT/UINT scalar type, `None` for anything else (including a struct's own
    /// `Type::Named`, which must fall through undisturbed so a real user-defined `.pow()`
    /// method on it still dispatches normally via the generic fallback). Recognizes both
    /// the canonical `Type` enum variants (`Type::Float32`, `Type::Int`, ...) — produced
    /// only by the rare capitalized alias spelling in source (`Float32`, see
    /// `parse_type_base`) — and the lowercase Boring source spelling (`Type::Named
    /// ("float32")`, `Type::Named("int")`, ...) that ordinary `float32 x`/`int x`
    /// declarations actually parse into; mirrors the equivalent int+float match already
    /// used by `is_known_numeric_scalar_type` (`emit_expr.rs`).
    pub(crate) fn numeric_scalar_is_float(ty: &Type) -> Option<bool> {
        match ty {
            Type::Float16 | Type::Float32 | Type::Float64 => Some(true),
            Type::Int | Type::Uint | Type::Uint8
            | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
            | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128 => Some(false),
            Type::Named(n) => match n.as_str() {
                "float16" | "float32" | "float64" | "float" | "f16" | "f32" | "f64" => Some(true),
                "int" | "uint" | "uint8" | "int8" | "int16" | "int32" | "int64" | "int128"
                | "uint16" | "uint32" | "uint64" | "uint128"
                | "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
                | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    /// `x.pow(y)`/`x.powf(y)` on a float receiver → Rust's `x.powf(y)` — `f32`/`f64` have
    /// no `.pow()` method at all (only `.powf(y: T) -> T`), so the generic method-call
    /// fallback's literal `.pow(...)` passthrough is invalid Rust for one. Boring documents
    /// `.pow()`/the free-function `pow(x, y)` as a purely float operation (`docs/book.md`'s
    /// Math table: `pow(x, y)` → `x.powf(y)`) and the interpreter agrees — it has no int
    /// `.pow()` case at all (`no method 'pow' on Int`).
    ///
    /// A bare literal (`ExprKind::Float`) and an explicit cast (`ExprKind::Cast`, via
    /// `numeric_scalar_is_float`) are checked directly; everything else (a typed or
    /// untyped local, a function parameter, a struct field, an arithmetic expression, a
    /// float-returning call/method-call, …) is delegated to `infer_float_width` — the
    /// same width-inference walk the free-function `pow(x, y)` builtin already uses
    /// (`emit_builtin_call`'s `"pow"` arm, via `math_builtin_float_ty`) — which only ever
    /// returns `Some` when it can positively trace the expression to an actual
    /// `float32`/`float64` type, so it never produces a false positive on an int- or
    /// struct-typed receiver.
    ///
    /// Width-aware (`f32` vs `f64`, via `math_builtin_float_ty`) rather than a hardcoded
    /// `f64` cast — hardcoding `f64` here would itself be a bug for a `float32`-returning
    /// function (`expected f32, found f64` on the real `cargo build`), the same class of
    /// issue already fixed for the free-function form — see CHANGELOG.
    ///
    /// An int/uint receiver's `.pow()` is a separate case, handled below by the same
    /// function: Rust's real `isize::pow`/`usize::pow` (`pow(self, exp: u32) -> Self`)
    /// already exists, so the generic fallback's literal passthrough of the receiver is
    /// correct — but its passthrough of the EXPONENT argument is not. `isize`/`usize` are
    /// not `u32`, so a non-literal exponent (a variable or parameter, not a bare integer
    /// literal — see CHANGELOG) fails `cargo build` with `E0308: expected u32, found isize`;
    /// only a bare literal exponent happens to compile, because Rust's untyped-integer-
    /// literal inference resolves it to `u32` from context. Casting the exponent to `u32`
    /// unconditionally fixes the variable/parameter case and is a no-op for the literal
    /// case (`2 as u32` is still `2u32`), so there is no need to special-case literals.
    /// Gated on `is_int_scalar_receiver` (not just "not float") so this never hijacks a call
    /// to a user struct's own real `.pow()` method — `is_int_scalar_receiver` only returns
    /// true when the receiver is POSITIVELY traced to an int/uint scalar type, the same
    /// "positive trace, not just absence of the other" discipline `infer_float_width` uses
    /// above.
    ///
    /// `as u32` truncates/wraps on a negative or out-of-`u32`-range exponent rather than
    /// panicking, matching every other numeric narrowing cast this transpiler already emits
    /// (Vec/array index coercion just above in `emit_method_call_fallback`, GPU dispatch
    /// sizes in `emit_kernel.rs`, `bitsToFloat`/`chr` in `emit_expr.rs` — none of them use
    /// `.try_into().expect(...)` either) rather than a novel panicking conversion introduced
    /// just for this one call site.
    fn try_emit_pow_method(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        if method != "pow" && method != "powf" { return None; }
        let is_float = match &obj.kind {
            ExprKind::Float(_) => true,
            ExprKind::Cast(_, ty) => Self::numeric_scalar_is_float(ty)?,
            _ => self.resolve_expr_type(obj).as_ref()
                .and_then(Self::numeric_scalar_is_float) == Some(true)
                || self.infer_float_width(obj).is_some(),
        };
        if is_float {
            let ty = self.math_builtin_float_ty(obj);
            let obj_s = self.emit_math_operand(obj, ty);
            let exp = args.first().map(|a| self.emit_math_operand(&a.value, ty))
                .unwrap_or_else(|| format!("1.0 as {ty}"));
            return Some(self.wrap_math_result(obj, format!("{}.powf({})", obj_s, exp)));
        }
        if method == "pow" && self.is_int_scalar_receiver(obj) {
            let obj_s = self.emit_expr(obj);
            let exp = args.first().map(|a| self.emit_expr(&a.value)).unwrap_or_else(|| "1".to_string());
            return Some(format!("{}.pow(({}) as u32)", obj_s, exp));
        }
        None
    }

    /// `Some(true)`-equivalent counterpart to `numeric_scalar_is_float`'s use in the float
    /// branch above — positively identifies an int/uint scalar `.pow()` RECEIVER (not the
    /// exponent argument, which is cast unconditionally regardless of its own type) so
    /// `try_emit_pow_method` can apply the `as u32` exponent fix only where it is actually
    /// needed, never on a struct receiver with its own unrelated `.pow()` method. Mirrors
    /// `infer_float_width_inner`'s `Var`/`Field` cases (`var_types` lookup, implicit-
    /// `self`-field fallback via `self_type`/`struct_fields`, explicit `x.field` via
    /// `resolve_struct_name`) but only needs to recognize "definitely int/uint", so it
    /// doesn't need that function's full BinOp/UnaryOp/Index/Call recursion — those shapes
    /// fall through to `false` (no cast applied), same pre-existing behavior as today for
    /// any receiver this doesn't confidently classify.
    fn is_int_scalar_receiver(&self, obj: &Expr) -> bool {
        match &obj.kind {
            ExprKind::Int(_) | ExprKind::UInt64(_) => true,
            ExprKind::Cast(_, ty) => Self::numeric_scalar_is_float(ty) == Some(false),
            ExprKind::Var(v) => {
                if let Some(ty) = self.local_type(v.as_str()) {
                    return Self::numeric_scalar_is_float(ty) == Some(false);
                }
                if !self.known_local_vars.contains(v.as_str()) {
                    if let Some(struct_name) = &self.self_type {
                        if let Some(fields) = self.struct_fields.get(struct_name.as_str()) {
                            if let Some((_, fty)) = fields.iter().find(|(fname, _)| fname == v) {
                                return Self::numeric_scalar_is_float(fty) == Some(false);
                            }
                        }
                    }
                }
                false
            }
            ExprKind::Field(base, field) => {
                let Some(struct_name) = self.resolve_struct_name(base) else { return false };
                let Some(fields) = self.struct_fields.get(struct_name.as_str()) else { return false };
                let Some((_, fty)) = fields.iter().find(|(fname, _)| fname == field) else { return false };
                Self::numeric_scalar_is_float(fty) == Some(false)
            }
            _ => false,
        }
    }

    /// Intercepts the five reflection-handle method calls — `get`/`set` on a
    /// `Field`, `request`/`modify`/`call` on a `Method` — directly, bypassing the generic
    /// per-struct method-call/coercion pipeline entirely. `Field`/`Method` are hand-
    /// registered pseudo-structs (`Transpiler::new`'s `struct_fields` seeding), never real
    /// Boring `struct ...:` declarations with real `FnDecl` bodies, so there is no per-
    /// struct method table for these five to be found in anyway — this is the ONE place
    /// that knows how to emit them, mirroring v1's `emit_introspect_struct_impl` being the
    /// one place that knew how to synthesize the old flat API's methods. There is no
    /// `getMut` — dropped post-ship, see the design memo (never a real capability: a
    /// scalar field can't be `mut`-qualified in Boring at all, and every other field type
    /// would have fallen back to an opaque, Boring-source-unconsumable handle anyway).
    ///
    /// Each of the five has exactly one Rust-level signature EXCEPT `get`/`set`,
    /// which fold an instance-scoped and a type-level form into the same Boring-source
    /// name via arity (argument COUNT, not any declared overload — there is none) — see
    /// `emit_introspect_prelude`'s `FieldAccess`/`MethodAccess` doc comment for the full
    /// reasoning. The instance argument is wrapped in an explicit `&`/`&mut` here, computed
    /// directly rather than routed through the generic struct-argument coercion pipeline
    /// (`emit_args_coerced`), which only auto-references for known `fn_sigs`/struct-method
    /// signatures — neither of which exists for these hand-rolled Rust methods.
    ///
    /// A trailing `?` is appended whenever the call site is itself a `throws`/`try`
    /// context (`self.in_throws || self.in_try_body`) — every one of these five is
    /// `throws` per the language design (docs/book.md), so the calling Boring function
    /// must itself be a `throws` context (or wrap the call in `try`), same requirement as
    /// any other throwing call. Unlike a real user-declared `throws` method, the Boring
    /// checker does not yet verify this specifically for these five (a known, documented
    /// gap — misuse surfaces as a raw rustc "the `?` operator can only be used in a
    /// function that returns `Result`" instead of a Boring-level diagnostic).
    ///
    /// Checking `in_throws`/`in_try_body` (rather than always appending `?`, as this used
    /// to do unconditionally) matters for `try? expr` specifically: `ExprKind::TryElse`
    /// (emit_expr.rs) emits its inner expression through a sub-transpiler with both flags
    /// cleared, expecting back a raw `Result<T, E>` so it can append its own `.ok()` —
    /// always appending `?` here regardless of context produced `expr?.ok()`, calling
    /// `.ok()` on the already-unwrapped `FieldValue` (a real compile error), the same
    /// "double-handling" class of bug already fixed once for `fromJson`/`fs.*` (see
    /// docs/try-wrap-double-handling-bug.md).
    /// True when `expr` (an `instance` argument to `get`/`set`/`request`/`modify`) is
    /// ALREADY a Rust reference — so `try_emit_introspect_handle_call` must NOT wrap it
    /// in another `&`/`&mut`. Covers two shapes: `self` (always `&Self`/`&mut Self`
    /// inside a method body), and a bare `Var` naming the CURRENT function's own
    /// parameter, when that parameter's Boring-level type is a struct/enum/trait name
    /// with no explicit qualifier (Boring's default auto-ref convention — see
    /// `emit_param`, emit_top.rs — always emits such a parameter as `&T` in Rust, never
    /// an owned `T`) or an explicit `'actor`/`'guard`(`'task`) qualifier (`emit_param`
    /// wraps those in `&` explicitly too) or an explicit borrow (`T&`). Anything else
    /// (a `let`/`var` LOCAL binding, a field access, a method-call result, an `'owned`/
    /// `'shared`-qualified param, …) is conservatively treated as NOT already a
    /// reference — `&(...)` around it is correct/needed, matching this function's
    /// original, simpler behavior before this check existed.
    fn introspect_instance_arg_is_already_ref(&self, expr: &Expr) -> bool {
        let ExprKind::Var(name) = &expr.kind else { return false };
        if name == "self" { return true; }
        let Some(ty) = self.fn_current_params.get(name.as_str()) else { return false };
        let mut ty = ty;
        while let Type::Mut(inner) = ty { ty = inner; }
        match ty {
            Type::Named(n) => self.is_known_user_type(n.as_str()),
            Type::Qualified(_, OwnerQual::Borrow) => true,
            Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask
                | OwnerQual::Guard | OwnerQual::GuardTask) => true,
            Type::Qualified(_, OwnerQual::Static) => true,
            _ => false,
        }
    }

    pub(crate) fn try_emit_introspect_handle_call(&self, recv: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let recv_ty = self.resolve_expr_struct_type(recv)?;
        if recv_ty != "Field" && recv_ty != "Method" { return None; }
        let recv_s = self.emit_expr(recv);
        let a = |i: usize| self.emit_expr(&args[i].value);
        // The `instance` argument (`get`/`set`/`request`/`modify`'s first arg) is wrapped
        // in an explicit `&`/`&mut` UNLESS the expression is already reference-typed —
        // see `introspect_instance_arg_is_already_ref`'s doc comment for why this check
        // exists (a real regression found via `examples/introspect_enum_demo.br`: a
        // struct/enum-typed function PARAMETER is already `&T` by Boring's own default
        // auto-ref convention, and wrapping it again gives `&&T`, which does NOT coerce
        // to `&dyn Introspect` — confirmed a hard `cargo build` error, not just a lint).
        let inst = |i: usize, mutable: bool| {
            let e = a(i);
            if self.introspect_instance_arg_is_already_ref(&args[i].value) {
                e
            } else if mutable {
                format!("&mut ({})", e)
            } else {
                format!("&({})", e)
            }
        };
        let out = match (recv_ty.as_str(), method, args.len()) {
            ("Field", "get", 1)      => format!("{}.get({})", recv_s, inst(0, false)),
            ("Field", "get", 0)      => format!("{}.getStatic()", recv_s),
            ("Field", "set", 2)      => format!("{}.set({}, {})", recv_s, inst(0, true), self.emit_expr_owned(&args[1].value)),
            ("Field", "set", 1)      => format!("{}.setStatic({})", recv_s, self.emit_expr_owned(&args[0].value)),
            ("Method", "request", 2) => format!("{}.request({}, &({}))", recv_s, inst(0, false), a(1)),
            ("Method", "modify", 2)  => format!("{}.modify({}, &({}))", recv_s, inst(0, true), a(1)),
            ("Method", "call", 1)    => format!("{}.call(&({}))", recv_s, a(0)),
            _ => return None,
        };
        if self.in_throws || self.in_try_body {
            Some(format!("{}?", out))
        } else {
            Some(out)
        }
    }

    /// Implicit self ("bare field access inside a method resolves to `self.field`
    /// automatically" — see book.md/CLAUDE.md's "implicit self") is a source-level
    /// convention only: the parser hands every shape-based receiver recognizer in
    /// this file (`try_emit_mutex_method`/`try_emit_rwlock_method`/
    /// `try_emit_actor_field_method`/`resolve_observed_field_receiver` and friends)
    /// a bare `ExprKind::Var(name)` node, never the `ExprKind::Field(Var("self"),
    /// name)` shape those recognizers actually pattern-match on — that shape only
    /// exists when the source text itself wrote `self.field`. Left alone, a bare
    /// `field.method()` on an `'actor`/`'guard`/`'observed` field silently misses
    /// every one of those recognizers (and the `check_field_def_call_mut_gate` gate
    /// they call), falls through to the plain fallback, and emits an unlocked,
    /// unnotified call straight on the field's real wrapper type
    /// (`Rc<RefCell<T>>`/`Arc<Mutex<T>>`/`BoringObserved<T>`) — usually a hard
    /// `cargo build` E0599, but with the mut-gate diagnostic silently skipped even
    /// when it should fire. This normalizes a bare implicit-self-field receiver into
    /// the equivalent explicit `self.field` `Expr` shape up front, so the rest of
    /// the dispatch chain (and the fallback) can't tell the two forms apart.
    pub(crate) fn normalize_implicit_self_field(&self, obj: &Expr) -> Option<Expr> {
        let ExprKind::Var(n) = &obj.kind else { return None };
        if n == "self" { return None; }
        if self.known_local_vars.contains(n.as_str()) { return None; }
        let struct_name = self.self_type.as_deref()?;
        let fields = self.struct_fields.get(struct_name)?;
        if !fields.iter().any(|(f, _)| f == n) { return None; }
        Some(Expr {
            kind: ExprKind::Field(
                Box::new(Expr {
                    kind: ExprKind::Var("self".to_string()),
                    line: obj.line, col: obj.col, len: 0,
                }),
                n.clone(),
            ),
            line: obj.line, col: obj.col, len: 0,
        })
    }

    /// Rust std types that are deliberately not `Clone` (OS handles, I/O adapters, channel
    /// ends, ...). Boring's value-semantics auto-clone of a by-value argument
    /// (`emit_args_coerced`) must not be applied to these: `.clone()` is E0599 on them, and the
    /// honest Rust behavior is a move (a later use is a use-after-move error, fixed with the
    /// type's own `try_clone()` — same as writing the Rust by hand).
    const EXTERNAL_NON_CLONE_TYPES: &'static [&'static str] = &[
        "TcpStream", "TcpListener", "UdpSocket", "UnixStream", "UnixListener", "UnixDatagram",
        "File", "Stdin", "Stdout", "Stderr", "StdinLock", "StdoutLock", "StderrLock",
        "BufReader", "BufWriter", "LineWriter", "Cursor",
        "Child", "ChildStdin", "ChildStdout", "ChildStderr", "Command",
        "JoinHandle", "Receiver", "Mutex", "RwLock",
    ];

    /// Dual sync/async stdlib *instance* methods (`sock.read(..)`, `sock.write_all(..)`, ...)
    /// that need `.await` once the receiver is a tokio type — i.e. once the function calling
    /// them is `async fn`. Single source of truth for both the call-site `.await` insertion
    /// further down this file and `compute_implicit_async_fns`'s (async_analysis.rs) whole-
    /// program fixed point, which seeds a function as needing async on a direct call to one of
    /// these (on a parameter typed as a `tokio_async_module_for` dual type) regardless of what
    /// its own caller does — the two forms' return types differ (`Result<_,_>` vs `impl
    /// Future`), so this is a real, caller-independent async requirement.
    pub(crate) const TOKIO_ASYNC_METHODS: &[&str] = &[
        "read", "read_line", "write_all", "acquire", "recv",
        // `TcpListener`/`UnixListener::accept` (dual sync/async stdlib type, see
        // `tokio_async_module_for` above — same real-world repro: a `task:`-using `async
        // fn` server loop's `listener.accept()`).
        "accept",
    ];

    /// Dual sync/async stdlib type's own *static* constructors (`TcpListener::bind`,
    /// `File::open`, ...) — the static-call analogue of `TOKIO_ASYNC_METHODS` above, same
    /// shared-source-of-truth role.
    pub(crate) const TOKIO_ASYNC_STATIC_TYPE: &[&str] = &["open", "create", "connect", "bind"];

    /// The `tokio` module a dual sync/async stdlib type's async form lives in, for the
    /// handful of `EXTERNAL_NON_CLONE_TYPES` that have one (`std::net::TcpListener` /
    /// `tokio::net::TcpListener`, etc.). `None` for every other external type, including
    /// ones from `EXTERNAL_NON_CLONE_TYPES` with no real tokio counterpart (`Stdin`,
    /// `Command`, ...) — callers keep the plain `std::`-resolved call for those.
    pub(crate) fn tokio_async_module_for(type_name: &str) -> Option<&'static str> {
        match type_name {
            "TcpListener" | "TcpStream" | "UdpSocket"
            | "UnixListener" | "UnixStream" | "UnixDatagram" => Some("tokio::net"),
            "File" => Some("tokio::fs"),
            _ => None,
        }
    }

    /// Whether the dict expression `obj` has a declared value type from `EXTERNAL_NON_CLONE_TYPES`.
    pub(crate) fn dict_value_is_external_non_clone(&self, obj: &Expr) -> bool {
        self.dict_value_type(obj).is_some_and(|v| self.is_external_non_clone_type(Some(&v)))
    }

    /// Whether `ty` names a std type from `EXTERNAL_NON_CLONE_TYPES` that no Boring `struct`/
    /// `enum`/`trait` shadows.
    pub(crate) fn is_external_non_clone_type(&self, ty: Option<&Type>) -> bool {
        let name = match ty.map(Type::without_mut) {
            Some(Type::Named(n)) | Some(Type::Generic(n, _)) => n,
            _ => return false,
        };
        Self::EXTERNAL_NON_CLONE_TYPES.contains(&name.as_str()) && !self.is_known_user_type(name)
    }

    /// Small return-type table for the std calls whose result Boring cannot otherwise type when the
    /// `let` carries no annotation: `(receiver type, method) -> result type`, spelled in Boring
    /// types. Deliberately a fixed table, not general inference — it exists only so the auto
    /// field-read `.clone()` of `let s = pair.0` (E0599 on a non-`Clone` handle) can be skipped for
    /// the well-known tuple/struct results below (`infer_std_type`). A receiver type enters it only
    /// through a std constructor (`TcpListener.bind`), a declared type, or another table hit.
    pub(crate) fn std_call_return_type(recv_ty: &str, method: &str) -> Option<Type> {
        let named = |n: &str| Type::Named(n.to_string());
        match (recv_ty, method) {
            ("TcpListener", "accept") => Some(Type::Tuple(vec![named("TcpStream"), named("SocketAddr")])),
            ("UnixListener", "accept") => Some(Type::Tuple(vec![named("UnixStream"), named("SocketAddr")])),
            ("TcpListener", "bind") => Some(named("TcpListener")),
            ("UnixListener", "bind") => Some(named("UnixListener")),
            ("Command", "new") => Some(named("Command")),
            ("Command", "arg" | "args" | "env" | "current_dir" | "stdin" | "stdout" | "stderr") => Some(named("Command")),
            ("Command", "spawn") => Some(named("Child")),
            _ => None,
        }
    }

    /// Best-effort std type of `expr`, via `std_call_return_type` only — `None` whenever any link of
    /// the chain is unknown, or when a Boring `struct`/`enum` shadows the std name (then the type is
    /// the user's own, and `is_known_user_type` keeps every user-visible behavior unchanged).
    /// Follows `try? e` (-> `T?`), tuple-index reads of a known tuple (`pair.0`), `Child`'s
    /// `stdin`/`stdout`/`stderr` fields (-> `ChildStdin?`, ...), and locals bound from such an
    /// expression (`var_types` for a declared type, else `var_std_types`; params as last resort).
    pub(crate) fn infer_std_type(&self, expr: &Expr) -> Option<Type> {
        let named_ok = |t: &Type| -> bool {
            match t.without_mut() {
                Type::Named(n) | Type::Generic(n, _) => !self.is_known_user_type(n.as_str()),
                _ => true,
            }
        };
        let ty = match &expr.kind {
            ExprKind::Var(v) => self.local_type(v.as_str())
                .or_else(|| self.local_std_type(v.as_str()))
                .or_else(|| (!self.known_local_vars.contains(v.as_str()))
                    .then(|| self.fn_current_params.get(v.as_str())).flatten())
                .map(|t| t.without_mut().clone()),
            ExprKind::TryElse(inner, d) if matches!(d.kind, ExprKind::Nil) => {
                self.infer_std_type(inner).map(|t| Type::Optional(Box::new(t)))
            }
            ExprKind::MethodCall(recv, method, _) => {
                let recv_ty = match &recv.kind {
                    // `TcpListener.bind(..)`: a bare type name that is not a local.
                    ExprKind::Var(v) if !self.known_local_vars.contains(v.as_str())
                        && !self.has_local_type(v.as_str())
                        && v.chars().next().is_some_and(|c| c.is_ascii_uppercase()) => v.clone(),
                    _ => match self.infer_std_type(recv)? {
                        Type::Named(n) => n,
                        _ => return None,
                    },
                };
                if self.is_known_user_type(recv_ty.as_str()) { return None; }
                Self::std_call_return_type(recv_ty.as_str(), method)
            }
            ExprKind::Field(obj, field) => match self.infer_std_type(obj)? {
                Type::Tuple(elems) => elems.get(field.parse::<usize>().ok()?).cloned(),
                Type::Named(n) if n == "Child" => match field.as_str() {
                    "stdin" => Some(Type::Optional(Box::new(Type::Named("ChildStdin".into())))),
                    "stdout" => Some(Type::Optional(Box::new(Type::Named("ChildStdout".into())))),
                    "stderr" => Some(Type::Optional(Box::new(Type::Named("ChildStderr".into())))),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }?;
        named_ok(&ty).then_some(ty)
    }

    /// Record (or, on shadowing, forget) the inferred std type of the local `name` just bound from
    /// `value`. `unwrap_optional` for a `guard let`/`if let` binding: `guard let pair = p` binds
    /// the payload of `p: (TcpStream, SocketAddr)?`.
    pub(crate) fn track_std_binding(&mut self, name: &str, value: &Expr, unwrap_optional: bool) {
        self.var_std_types.remove(name);
        self.external_rooted_locals.remove(name);
        if self.receiver_is_external_value(value) || self.resolve_expr_external_type_name(value).is_some() {
            self.external_rooted_locals.insert(name.to_string());
        }
        let Some(mut ty) = self.infer_std_type(value) else { return };
        if unwrap_optional {
            let Type::Optional(inner) = ty else { return };
            ty = *inner;
        }
        self.var_std_types.insert(name.to_string(), ty);
    }

    /// Whether the (declared or inferred) type of the field-read `value` bound by `s` is a
    /// non-`Clone` std type, i.e. the let's auto field-read `.clone()` must become a move. An
    /// `Optional` of one counts too (`Option<ChildStdin>` is not `Clone` either), but only on the
    /// inferred path — a *declared* `T?` keeps its existing handling.
    pub(crate) fn let_field_read_is_external_non_clone(&self, declared: Option<&Type>, value: &Expr) -> bool {
        if declared.is_some() {
            return self.is_external_non_clone_type(declared);
        }
        match self.infer_std_type(value) {
            Some(Type::Optional(inner)) => self.is_external_non_clone_type(Some(&inner)),
            Some(t) => self.is_external_non_clone_type(Some(&t)),
            None => false,
        }
    }

    /// External (Rust std / third-party, not Boring-declared) methods that *fill* a caller-owned
    /// byte buffer through a `&mut [u8]` / `&mut Vec<u8>` parameter — the `std::io::Read` /
    /// `std::net::{TcpStream,UdpSocket}` / `std::os::unix::fs::FileExt` family. The receiver
    /// type is open-ended (`File`, `TcpStream`, `Stdin`, `BufReader<_>`, `Cursor<_>`, a
    /// decompressor, ...), so — unlike `KNOWN_EXTERNAL_FN_BORROWS`, which is keyed on a single
    /// declared receiver type — these are matched by method name. That is only safe because
    /// `is_external_mut_buffer_call` additionally requires the argument to be a *mutable array
    /// binding* (a `var`/`mut` local or a `var`/`mut` parameter of array type): an array the
    /// caller declared mutable and passed to `read`/`recv`/... can only mean "fill this". No
    /// other external method is touched, so by-value moves of a `var` array (`tx.send(buf)`,
    /// `list.extend(buf)`) keep working.
    ///
    /// The emitted `&mut buf` / `&mut *buf` is a `&mut Vec<u8>`, which deref-coerces to
    /// `&mut [u8]` at a non-generic parameter and is also exactly what `read_to_end` wants.
    const EXTERNAL_MUT_BUFFER_METHODS: &'static [&'static str] = &[
        "read", "read_exact", "read_to_end", "read_at", "read_exact_at",
        "recv", "recv_from", "peek", "peek_from",
    ];

    /// How the array binding `name` can be lent out as a buffer: `Some((reborrow, content_mutable))`
    /// where `reborrow` = the binding already is a `&mut Vec<_>` (a `mut`/`var` array parameter,
    /// lent with `&mut *name`) rather than an owned `Vec<_>` place (`&mut name`), and
    /// `content_mutable` = Boring lets the binding change the array's contents (`mut`, `var mut`,
    /// `mut T`). A bare `var` is only rebindable, so it is `content_mutable = false` and the
    /// call is rejected with a diagnostic. `None` = not a mutable-capable array binding (not an
    /// array, or an immutable `let`/plain parameter, left to rustc as before).
    fn array_buffer_binding(&self, name: &str) -> Option<(bool, bool)> {
        let ty = self.local_type(name)?;
        if !matches!(ty.without_mut(), Type::Array(_)) { return None; }
        // `var` (rebindable) params are `&mut Vec<_>`; so are `mut` (content-mutable) array
        // params, which the qualifier inference types as `BorrowMut`.
        if self.var_primitive_params.contains(name)
            || matches!(self.decided_qual(name).as_ref(), Some(OwnerQual::BorrowMut))
        {
            Some((true, self.content_mutable_params.contains(name)))
        } else if !self.immutable_local_vars.contains(name) {
            // An untracked local (no `mut_checked` entry) stays permissive, as for `def` calls.
            let content_mutable = self.content_mutable_local_vars.contains(name)
                || !self.mut_checked_local_vars.contains(name);
            Some((false, content_mutable))
        } else {
            None
        }
    }

    /// Whether `obj` is positively a value of an external (non-user) Rust type: a local typed as
    /// one, or a field/method-call result hanging off such a value (`para.level` with `para:
    /// ParagraphInfo`), where the field's own type is unknowable here. A Rust-side call, even
    /// when a user trait declares the same Boring method name.
    fn receiver_is_external_value(&self, obj: &Expr) -> bool {
        if let Some(ty) = self.resolve_expr_type(obj) {
            let mut cur = ty.without_mut();
            while let Type::Qualified(inner, _) = cur { cur = inner.without_mut(); }
            let name = match cur { Type::Generic(n, _) => Some(n.clone()), t => receiver_type_name(t) };
            if let Some(n) = name { return self.is_external_type_name(&n); }
        }
        match &obj.kind {
            ExprKind::Var(v) => self.external_rooted_locals.contains(v.as_str()),
            ExprKind::Field(inner, _) | ExprKind::MethodCall(inner, ..) | ExprKind::Index(inner, _) =>
                self.receiver_is_external_value(inner),
            _ => false,
        }
    }

    fn is_external_type_name(&self, n: &str) -> bool {
        !self.struct_fields.contains_key(n) && !self.all_enum_types.contains(n)
            && !self.trait_method_names.contains_key(n)
            && !self.struct_method_overload_decls.keys().any(|k| k.starts_with(&format!("{}::", n)))
            && n.chars().next().is_some_and(|c| c.is_uppercase())
    }

    /// Whether `rust_method(args)` on a non-user receiver is an `EXTERNAL_MUT_BUFFER_METHODS`
    /// call: listed name, not a method any Boring `trait` declares, and some argument is an
    /// array binding that could be a buffer (see `array_buffer_binding`).
    fn is_external_mut_buffer_call(&self, rust_method: &str, args: &[Arg]) -> bool {
        Self::EXTERNAL_MUT_BUFFER_METHODS.contains(&rust_method)
            && !self.trait_method_names.values().any(|ms| ms.contains(rust_method))
            && args.iter().any(|a| matches!(&a.value.kind,
                ExprKind::Var(v) if self.array_buffer_binding(v).is_some()))
    }

    /// One argument of an `is_external_mut_buffer_call`: an array binding becomes a mutable
    /// borrow (an error if the binding is only `var`, i.e. not content-mutable); anything else
    /// (an `offset` for `read_at`, ...) is emitted as usual.
    fn emit_external_mut_buffer_arg(&self, method: &str, arg: &Expr) -> String {
        if let ExprKind::Var(v) = &arg.kind {
            if let Some((reborrow, content_mutable)) = self.array_buffer_binding(v) {
                if !content_mutable {
                    let (kind, fix) = if reborrow {
                        ("parameter", format!("declare the parameter `mut`, e.g. `mut [uint8] {}`", v))
                    } else {
                        ("binding", format!("declare it `mut` or `var mut`, e.g. `var mut [uint8] {}`", v))
                    };
                    self.push_error(arg.line, arg.col, format!(
                        "cannot pass `{v}` as a mutable buffer to `.{method}()` — `{v}` is `var` (rebindable only, not content-mutable); {fix}. `var` {kind}s cannot have their contents changed.",
                    ));
                }
                return if reborrow { format!("&mut *{}", v) } else { format!("&mut {}", v) };
            }
        }
        self.emit_expr(arg)
    }

    /// Iterator-style array methods whose closure takes the element as its first parameter
    /// (`reduce`/`fold` take it as the second — see `record_closure_param_hints`).
    const ELEMENT_CLOSURE_METHODS: &'static [&'static str] = &[
        "map", "filter", "any", "all", "find", "forEach", "for_each", "flatMap", "flat_map",
        "filterMap", "filter_map", "takeWhile", "skipWhile", "partition", "position", "count",
    ];

    /// Registers a closure's parameters in the sub-transpiler its body is emitted with: each is
    /// a known local (so `param.method()` isn't read as a module path); an outer variable of the
    /// same name no longer lends its struct type; and a parameter whose type is declared — or
    /// hinted by the collection the closure is applied to (`record_closure_param_hints`) —
    /// resolves as a receiver of that type (dispatch and `mut`-argument lending).
    pub(crate) fn bind_closure_params(&self, sub: &mut Transpiler, params: &[Param]) {
        for p in params {
            sub.known_local_vars.insert(p.name.clone());
            sub.var_struct_types.remove(&p.name);
            let hinted = p.ty.clone()
                .or_else(|| self.closure_param_hints.borrow().get(&(p.line, p.col)).cloned());
            if let Some(ty) = hinted {
                if let Type::Named(n) = ty.without_mut() {
                    if self.is_known_user_type(n.as_str()) {
                        sub.var_struct_types.insert(p.name.clone(), n.clone());
                    }
                }
                sub.var_types.insert(p.name.clone(), ty);
            }
        }
    }

    /// For `arr.map((s): ...)`-shaped calls over a collection whose element type is declared
    /// (`resolve_expr_type`), remember that element type for the closure's untyped element
    /// parameter, keyed by the parameter's source position (`closure_param_hints`), so the
    /// closure body can resolve `s`'s type.
    fn record_closure_param_hints(&self, obj: &Expr, method: &str, args: &[Arg]) {
        let (closure_arg, param_idx) = match method {
            "reduce" | "fold" => (args.len().saturating_sub(1), 1),
            m if Self::ELEMENT_CLOSURE_METHODS.contains(&m) => (0, 0),
            _ => return,
        };
        let Some(ExprKind::Closure(params, ..)) = args.get(closure_arg).map(|a| &a.value.kind) else { return };
        let Some(p) = params.get(param_idx).filter(|p| p.ty.is_none()) else { return };
        let Some(obj_ty) = self.resolve_expr_type(obj) else { return };
        let Some(Type::Array(elem)) = Some(obj_ty.without_mut()) else { return };
        self.closure_param_hints.borrow_mut().insert((p.line, p.col), elem.without_mut().clone());
    }

    /// Storing a plain struct value into a `Struct'shared`/`'actor`/`'owned` slot (a field or a
    /// collection element): wrap an independent copy in the slot's pointer. A value already
    /// known to be qualified is aliased through `emit_let_value` instead (never double-wrapped).
    /// `None` when the slot type is not such a qualified user struct.
    pub(crate) fn emit_qualified_struct_store(&self, slot_ty: &Type, value: &Expr) -> Option<String> {
        let Type::Qualified(inner, q @ (OwnerQual::Shared | OwnerQual::Actor | OwnerQual::Guard | OwnerQual::Owned)) = slot_ty.without_mut() else { return None };
        if !matches!(inner.as_ref(), Type::Named(n) if self.struct_fields.contains_key(n.as_str())) { return None; }
        let qualified_ty = |t: &Type| matches!(t.without_mut(), Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::Guard | OwnerQual::Owned | OwnerQual::ActorTask | OwnerQual::GuardTask));
        let already = match &value.kind {
            // A parameter's own declared type is authoritative (`inferred_qualifiers` is keyed by bare name).
            ExprKind::Var(v) if self.fn_current_params.contains_key(v.as_str()) =>
                self.fn_current_params.get(v.as_str()).is_some_and(qualified_ty),
            ExprKind::Var(v) => self.inferred_qualifiers.get(v.as_str()).is_some_and(|q| !matches!(q, OwnerQual::Inline))
                || self.local_type(v.as_str()).is_some_and(qualified_ty)
                || self.arc_vars.contains(v.as_str()) || self.rc_vars.contains(v.as_str())
                || self.is_mutex_local(v.as_str()) || self.is_rwlock_local(v.as_str()),
            _ => self.resolve_expr_type(value).is_some_and(|t| qualified_ty(&t)),
        };
        if already {
            // A qualified parameter is a borrowed handle (`&Arc<..>`): store a clone of the handle,
            // aliasing the caller's object (a `mut` struct parameter inferred `'actor`).
            if let ExprKind::Var(v) = &value.kind {
                if self.fn_current_params.get(v.as_str()).is_some_and(|t| matches!(t.without_mut(), Type::Qualified(_, OwnerQual::Actor | OwnerQual::Shared))) {
                    return Some(format!("{v}.clone()"));
                }
            }
            return Some(self.emit_let_value(Some(slot_ty), value));
        }
        let raw = self.emit_expr_owned(value);
        let single = matches!(self.config.threading, crate::transpiler::ThreadingMode::Single);
        Some(match q {
            OwnerQual::Shared => format!("{}::new({raw})", if single { "Rc" } else { "Arc" }),
            OwnerQual::Actor => self.emit_actor_new(&raw),
            OwnerQual::Guard => self.emit_guard_new(&raw),
            _ if self.is_managed_owned_user(slot_ty.without_mut()) => {
                if single { format!("RefCell::new({raw})") } else { self.emit_actor_new(&raw) }
            }
            _ => format!("Box::new({raw})"),
        })
    }

    /// Arguments of `dict.insert(k, v)` whose value type is a qualified
    /// user struct and whose stored argument is wrapped by `emit_qualified_struct_store`.
    fn qualified_dict_set_store_args(&self, obj: &Expr, rust_method: &str, args: &[Arg]) -> Option<Vec<String>> {
        if rust_method != "insert" || args.len() != 2 { return None; }
        let ty = self.resolve_expr_type(obj)?;
        let (slot, idx) = match (ty.without_mut(), args.len()) {
            (Type::Dict(_, v), 2) => (v.without_mut().clone(), 1),
            _ => return None,
        };
        let stored = self.emit_qualified_struct_store(&slot, &args[idx].value)?;
        let mut out: Vec<String> = Vec::new();
        for (i, a) in args.iter().enumerate() {
            out.push(if i == idx { stored.clone() } else { self.emit_dict_key_owned(&a.value) });
        }
        Some(out)
    }

    /// The value stored into `dict[key] = v` / `dict.set(k, v)`: wrapped for a `'shared`/`'actor`/
    /// `'owned` struct value type (see `emit_qualified_struct_store`), plainly owned otherwise.
    pub(crate) fn emit_dict_value_store(&self, dict: &Expr, value: &Expr) -> String {
        // A non-`Clone` std handle is moved into the dict, never `.clone()`d (E0599).
        if self.dict_value_is_external_non_clone(dict) {
            return self.emit_expr(value);
        }
        self.dict_value_type(dict)
            .and_then(|vt| self.emit_qualified_struct_store(&vt, value))
            .unwrap_or_else(|| self.emit_expr_owned(value))
    }

    /// Value type of a dict-typed expression, resolving a bare name as an implicit-self field too.
    pub(crate) fn dict_value_type(&self, dict: &Expr) -> Option<Type> {
        let ty = self.resolve_expr_type(dict).or_else(|| match &dict.kind {
            ExprKind::Var(f) if !self.known_local_vars.contains(f.as_str()) => self.self_type.as_ref()
                .and_then(|t| self.struct_fields.get(t))
                .and_then(|fs| fs.iter().find(|(n, _)| n == f))
                .map(|(_, t)| t.clone()),
            _ => None,
        })?;
        match ty.without_mut() { Type::Dict(_, v) => Some(v.without_mut().clone()), _ => None }
    }

    /// An element argument to a mutating collection call (`xs.push(v)`), emitted owned. A
    /// `.len()` argument is `usize` in Rust; into a `[int]` (`Vec<isize>`) it is cast to `isize`
    /// (and `[uint]` keeps `usize`), so `xs.push(xs.len())` type-checks.
    fn emit_collection_elem_arg(&self, obj: &Expr, value: &Expr) -> String {
        let s = self.emit_expr_owned(value);
        let is_len = matches!(&value.kind, ExprKind::MethodCall(_, m, a) if m == "len" && a.is_empty());
        if is_len {
            let int_elem = self.resolve_expr_type(obj).is_some_and(|t| match t.without_mut() {
                Type::Array(e) => matches!(e.without_mut(), Type::Named(n) if n == "int"),
                _ => false,
            });
            if int_elem {
                if let Some(base) = s.strip_suffix(" as usize") {
                    return format!("{base} as isize");
                }
            }
        }
        s
    }

    /// `G.push(x)` / `G.sort()` / ... on a top-level mutable `var` global. A global is read as
    /// `G.lock()...clone()`, so the plain emission would mutate a throwaway clone (silent no-op).
    /// Take the write guard once for the whole call instead, with every by-value argument
    /// evaluated into a temporary *first* (an argument that reads the global would otherwise
    /// re-lock the non-reentrant Mutex while the guard is held: deadlock).
    fn try_emit_global_mutating_call(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        const MUTATING: &[&str] = &[
            "append", "clear", "insert", "move", "pop", "push", "remove", "removeAt", "remove_at",
            "removeAll", "remove_all", "removeIndices", "remove_indices", "reverse", "sort", "sortBy",
            "sort_by", "add", "extend", "set", "put", "shuffle", "dedup", "retain", "truncate",
            "drain", "swap", "fill",
        ];
        let ExprKind::Var(name) = &obj.kind else { return None };
        if !MUTATING.contains(&method) || !self.global_vars_used_in_fns.contains(name.as_str()) {
            return None;
        }
        let lock = format!("{}.lock().unwrap_or_else(|e| e.into_inner())", name.to_uppercase());
        let clone_recv = format!("{{ let __a = {lock}.clone(); __a }}");
        let mut prelude = String::new();
        let mut new_args: Vec<Arg> = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
            let simple = a.spread || matches!(a.value.kind,
                ExprKind::Int(_) | ExprKind::Var(_) | ExprKind::Closure(..));
            let simple = simple && !matches!(&a.value.kind, ExprKind::Var(v) if self.global_vars_used_in_fns.contains(v.as_str()));
            if simple { new_args.push(a.clone()); continue; }
            let tmp = format!("__garg{i}");
            prelude.push_str(&format!("let {} = {}; ", tmp, self.emit_collection_elem_arg(obj, &a.value)));
            let mut na = a.clone();
            na.value.kind = ExprKind::Var(tmp);
            new_args.push(na);
        }
        let call = self.emit_method_call_inner(obj, method, &new_args);
        let rest = call.strip_prefix(&clone_recv)?;
        Some(format!("{{ {prelude}let mut __g = {lock}; (*__g){rest} }}"))
    }

    /// The `throws` fn type behind a parameter type (an inline fn type or an alias to one).
    fn throws_fn_param_type<'a>(&'a self, ty: &'a Type) -> Option<&'a Type> {
        let t = match ty.without_mut() {
            Type::Named(n) => self.fn_type_aliases.get(n.as_str())?,
            t => t,
        };
        match t { Type::Fn(_, _, true, false, _) => Some(t), _ => None }
    }

    /// Arguments passed to `throws` fn-typed parameters (`ptys[i]`): a non-throwing closure literal
    /// is emitted as a throwing one, and a plain non-throwing top-level fn name is wrapped in a
    /// throwing closure -- like a stored fn field (`emit_fn_field_value`), so a plain callable is
    /// accepted wherever a `throws` callable is. `None` when nothing needs rewriting.
    pub(crate) fn coerce_throws_fn_args(&self, ptys: &[Option<&Type>], args: &[Arg]) -> Option<Vec<Arg>> {
        let mut out: Option<Vec<Arg>> = None;
        for (i, a) in args.iter().enumerate() {
            if a.label.is_some() || a.spread { continue; }
            let Some(Some(pty)) = ptys.get(i) else { continue };
            let Some(Type::Fn(_, fptys, ..)) = self.throws_fn_param_type(pty) else { continue };
            let new_kind = match &a.value.kind {
                ExprKind::Closure(params, ret, body, false, false) =>
                    ExprKind::Closure(params.clone(), ret.clone(), body.clone(), true, false),
                ExprKind::Var(name) if self.fn_sigs.contains_key(name.as_str())
                    && !self.fn_throws.contains(name.as_str())
                    && !self.known_local_vars.contains(name.as_str()) => {
                    let mk = |kind| Expr { kind, line: a.value.line, col: a.value.col, len: a.value.len };
                    let params: Vec<Param> = (0..fptys.len()).map(|k| Param {
                        name: format!("__a{k}"), ty: None, mutable: false, rebindable: false, var_mut: false,
                        owned: false, variadic: false, default: None, line: a.value.line, col: a.value.col,
                    }).collect();
                    let call_args: Vec<Arg> = params.iter().map(|p| Arg {
                        label: None, value: mk(ExprKind::Var(p.name.clone())), spread: false, default_rest: false,
                    }).collect();
                    let call = mk(ExprKind::Call(Box::new(a.value.clone()), call_args));
                    ExprKind::Closure(params, None, ClosureBody::Expr(Box::new(call)), true, false)
                }
                _ => continue,
            };
            let v = out.get_or_insert_with(|| args.to_vec());
            v[i].value.kind = new_kind;
        }
        out
    }

    pub(crate) fn emit_method_call(&self, obj: &Expr, method: &str, args: &[Arg]) -> String {
        if method == "collect" && args.is_empty() {
            return format!("{}.collect::<Vec<_>>()", self.emit_expr(obj));
        }
        if self.in_ecs_query {
            if is_ecs_qualifier_obj(obj) {
                if method == "despawn" {
                    return "commands.entity(__entity).despawn()".to_string();
                }
                if method == "spawn" {
                    let args_s = args.iter().map(|a| self.emit_expr(&a.value)).collect::<Vec<_>>().join(", ");
                    return if args.len() == 1 {
                        format!("commands.spawn(({},))", args_s)
                    } else {
                        format!("commands.spawn(({}))", args_s)
                    };
                }
            }
            if is_time_qualifier_obj(obj) {
                let rust_method = camel_to_snake(method);
                match rust_method.as_str() {
                    "delta" | "delta_secs" => return "(time.delta_secs() as f64)".to_string(),
                    "delta_secs_f32" => return "time.delta_secs()".to_string(),
                    "delta_secs_f64" => return "time.delta_secs_f64()".to_string(),
                    "elapsed" | "elapsed_secs" | "elapsed_secs_f64" => return "(time.elapsed_secs_f64())".to_string(),
                    "elapsed_secs_f32" => return "time.elapsed_secs()".to_string(),
                    _ => return format!("time.{}({})", rust_method, self.emit_args(args)),
                }
            }
            if is_input_qualifier_obj(obj) {
                let key = if let Some(arg) = args.first() {
                    match &arg.value.kind {
                        ExprKind::Str(s) => format!("KeyCode::{}", s),
                        ExprKind::DotIdent(s) => format!("KeyCode::{}", s),
                        _ => self.emit_expr(&arg.value),
                    }
                } else {
                    "KeyCode::Space".to_string()
                };
                let rust_method = camel_to_snake(method);
                match rust_method.as_str() {
                    "is_key_pressed" | "pressed" => return format!("input.pressed({})", key),
                    "is_key_just_pressed" | "just_pressed" => return format!("input.just_pressed({})", key),
                    "is_key_just_released" | "just_released" => return format!("input.just_released({})", key),
                    _ => {}
                }
            }
        }
        if let Some(code) = self.try_emit_fixed_method(obj, method, args) {
            return code;
        }
        // A closure / plain fn passed to a `throws` fn-typed parameter of a user method.
        if let Some(sn) = self.resolve_struct_name(obj) {
            if let Some(m) = self.struct_decls.get(&sn).and_then(|d| d.methods.iter().find(|m| m.name == method)) {
                let ptys: Vec<Option<&Type>> = m.params.iter().map(|p| p.ty.as_ref()).collect();
                if let Some(new_args) = self.coerce_throws_fn_args(&ptys, args) {
                    return self.emit_method_call(obj, method, &new_args);
                }
            }
        }
        if let Some(r) = self.try_emit_global_mutating_call(obj, method, args) { return r; }
        self.emit_method_call_inner(obj, method, args)
    }

    fn emit_method_call_inner(&self, obj: &Expr, method: &str, args: &[Arg]) -> String {
        let normalized_self_field;
        let obj = if let Some(f) = self.normalize_implicit_self_field(obj) {
            normalized_self_field = f;
            &normalized_self_field
        } else {
            obj
        };
        // `screen.setClipboard(s)` (simd): borrow `s` (a literal, `string` or `screen.text`) rather than move it.
        if self.config.is_simd_target
            && method == "setClipboard"
            && args.len() == 1
            && matches!(&obj.kind, ExprKind::Var(v) if v == "screen")
        {
            return format!("screen.set_clipboard(&*({}))", self.emit_expr(&args[0].value));
        }
        let slot_value_receiver;
        let obj = if let Some(v) = self.state_slot_receiver_value(obj) {
            slot_value_receiver = v;
            &slot_value_receiver
        } else {
            obj
        };
        // CPU/SIMD `screen.present(k.pixels)`: the pixel buffer is a plain `Vec<u32>`
        // kernel field, lent to the display runtime by reference every frame.
        if self.config.is_simd_target && method == "present" && args.len() == 1
            && matches!(&obj.kind, ExprKind::Var(_))
            && matches!(&args[0].value.kind, ExprKind::Field(_, _))
        {
            return format!("{}.present(&{})", self.emit_expr(obj), self.emit_expr(&args[0].value));
        }
        self.record_closure_param_hints(obj, method, args);
        if let Some(r) = self.try_emit_fn_field_call(obj, method, args) { return r; }
        // `t.many.push(closure)` on a `[Seed]` field stores the closure behind its handle; the
        // other mutators (`insert`/`set`/`put`/`append`/`extend`) wrap every closure the same way.
        if let (Some((is_dict, _)), Some(fnty)) = (self.fn_coll_expr(obj), self.fn_coll_elem_type(obj)) {
            let wrap = |a: &Arg| -> String {
                match &a.value.kind {
                    ExprKind::Array(es) => format!("{{ let __v: Vec<{}> = vec![{}]; __v }}", self.emit_fn_field_type(&fnty), es.iter().map(|e| self.emit_fn_field_value(&fnty, e)).collect::<Vec<_>>().join(", ")),
                    _ => self.emit_fn_field_value(&fnty, &a.value),
                }
            };
            let recv = self.emit_expr(obj);
            match (is_dict, method, args.len()) {
                (false, "push", 1) => return format!("{}.push({})", recv, self.emit_fn_field_value(&fnty, &args[0].value)),
                (false, "insert", 2) => return format!("{}.insert(({}) as usize, {})", recv, self.emit_expr(&args[0].value), self.emit_fn_field_value(&fnty, &args[1].value)),
                (false, "append" | "extend", 1) if matches!(args[0].value.kind, ExprKind::Array(_)) =>
                    return format!("{}.extend({})", recv, wrap(&args[0])),
                (false, "append", 1) => return format!("{}.push({})", recv, self.emit_fn_field_value(&fnty, &args[0].value)),
                (true, "insert" | "set" | "put", 2) => return format!("{}.insert({}, {})", recv, self.emit_dict_key_owned(&args[0].value), self.emit_fn_field_value(&fnty, &args[1].value)),
                _ => {}
            }
        }
        if let Some(r) = self.try_emit_host_tensor_cpu(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_introspect_handle_call(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_builtin_namespace_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_clone_and_task_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_channel_method(obj, method, args) { return r; }

        if let Some(r) = self.try_emit_type_method_call(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_observed_subscribe(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_observed_method_direct(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_observed_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_observed_field_subscribe(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_observed_field_method_direct(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_observed_field_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_atomic_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_rwlock_method(obj, method, args) { return self.scope_req_lock_call(obj, method, r); }
        if let Some(r) = self.try_emit_mutex_method(obj, method, args) { return self.scope_req_lock_call(obj, method, r); }
        if let Some(r) = self.try_emit_actor_field_method(obj, method, args) { return self.scope_req_lock_call(obj, method, r); }
        if let Some(r) = self.try_emit_special_case_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_tuple_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_string_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_dict_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_set_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_array_special_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_option_chain_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_pow_method(obj, method, args) { return r; }
        if let Some(r) = self.try_emit_float_math_method(obj, method, args) { return r; }

        self.emit_method_call_fallback(obj, method, args)
    }

    /// Portable host fallback for the ordinary Rust target. GPU backends reject
    /// host tensor calls until their automatic kernel-dispatch synthesis is wired.
    fn try_emit_host_tensor_cpu(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let ExprKind::Field(gpu, namespace) = &obj.kind else { return None };
        if namespace != "tensor" || !matches!(&gpu.kind, ExprKind::Var(name) if name == "gpu") {
            return None;
        }
        if self.config.is_simd_target && method == "linear" {
            let operand_count = args.iter().position(|arg| arg.label.is_some());
            let format = operand_count.and_then(|start| {
                args[start..]
                    .iter()
                    .find(|arg| arg.label.as_deref() == Some("format"))
            });
            if let Some(ExprKind::Str(value)) = format.map(|arg| &arg.value.kind) {
                if matches!(value.as_str(), "q4_1" | "q5_1" | "q5_k" | "f16" | "bf16") {
                    // GPU (Metal, wgpu, CUDA, ROCm) and the interpreter handle these; the CPU SIMD
                    // dequantizers do not cover them yet. Fail with a readable message.
                    return Some(format!("compile_error!(\"kernel.tensors.linear format '{value}' is not implemented for the simd target (use a GPU target or the interpreter)\")"));
                }
            }
            if matches!(format.map(|arg| &arg.value.kind), Some(ExprKind::Str(value)) if matches!(value.as_str(), "q8_0" | "q5_0" | "q4_0" | "iq4_nl" | "q6_k" | "q4_k" | "q3_k" | "q2_k")) {
                let format_name = match format.map(|arg| &arg.value.kind) {
                    Some(ExprKind::Str(value)) => value.as_str(),
                    _ => unreachable!(),
                };
                let (block_elements, block_bytes, scale_offset, decode) = match format_name {
                    "q8_0" => (
                        32usize,
                        34usize,
                        0usize,
                        "let __boring_tensor_weight = __boring_f16_to_f32(__boring_tensor_scale_bits) * (__boring_tensor_b[__boring_tensor_block + 2 + (__boring_tensor_flat % 32)] as i8 as f32);",
                    ),
                    "q4_0" => (
                        32usize,
                        18usize,
                        0usize,
                        "let __boring_tensor_position = __boring_tensor_flat % 32;\n                        let __boring_tensor_packed = __boring_tensor_b[__boring_tensor_block + 2 + (__boring_tensor_position % 16)];\n                        let __boring_tensor_nibble = if __boring_tensor_position < 16 { __boring_tensor_packed & 0x0f } else { __boring_tensor_packed >> 4 };\n                        let __boring_tensor_weight = __boring_f16_to_f32(__boring_tensor_scale_bits) * ((__boring_tensor_nibble as i32 - 8) as f32);",
                    ),
                    "q5_0" => (
                        32usize,
                        22usize,
                        0usize,
                        "let __boring_tensor_position = __boring_tensor_flat % 32;\n                        let __boring_tensor_packed = __boring_tensor_b[__boring_tensor_block + 6 + (__boring_tensor_position % 16)];\n                        let __boring_tensor_nibble = if __boring_tensor_position < 16 { __boring_tensor_packed & 0x0f } else { __boring_tensor_packed >> 4 };\n                        let __boring_tensor_high_bits = u32::from_le_bytes([__boring_tensor_b[__boring_tensor_block + 2], __boring_tensor_b[__boring_tensor_block + 3], __boring_tensor_b[__boring_tensor_block + 4], __boring_tensor_b[__boring_tensor_block + 5]]);\n                        let __boring_tensor_high = (__boring_tensor_high_bits >> __boring_tensor_position) & 1;\n                        let __boring_tensor_quantized = (__boring_tensor_nibble as u32 | (__boring_tensor_high << 4)) as i32 - 16;\n                        let __boring_tensor_weight = __boring_f16_to_f32(__boring_tensor_scale_bits) * (__boring_tensor_quantized as f32);",
                    ),
                    "iq4_nl" => (
                        32usize,
                        18usize,
                        0usize,
                        "let __boring_tensor_position = __boring_tensor_flat % 32;\n                        let __boring_tensor_packed = __boring_tensor_b[__boring_tensor_block + 2 + (__boring_tensor_position % 16)];\n                        let __boring_tensor_nibble = if __boring_tensor_position < 16 { __boring_tensor_packed & 0x0f } else { __boring_tensor_packed >> 4 };\n                        let __boring_tensor_quantized = [-127i32, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113][__boring_tensor_nibble as usize];\n                        let __boring_tensor_weight = __boring_f16_to_f32(__boring_tensor_scale_bits) * (__boring_tensor_quantized as f32);",
                    ),
                    "q6_k" => (
                        256usize,
                        210usize,
                        208usize,
                        "let __boring_tensor_position = __boring_tensor_flat % 256;\n                        let __boring_tensor_iteration = __boring_tensor_position / 128;\n                        let __boring_tensor_within = __boring_tensor_position % 128;\n                        let __boring_tensor_group = __boring_tensor_within / 32;\n                        let __boring_tensor_lane = __boring_tensor_within % 32;\n                        let __boring_tensor_half = __boring_tensor_lane / 16;\n                        let __boring_tensor_ql_base = __boring_tensor_block + __boring_tensor_iteration * 64;\n                        let __boring_tensor_qh_base = __boring_tensor_block + 128 + __boring_tensor_iteration * 32;\n                        let __boring_tensor_scale_base = __boring_tensor_block + 192 + __boring_tensor_iteration * 8;\n                        let __boring_tensor_low0 = __boring_tensor_b[__boring_tensor_ql_base + __boring_tensor_lane];\n                        let __boring_tensor_low32 = __boring_tensor_b[__boring_tensor_ql_base + __boring_tensor_lane + 32];\n                        let __boring_tensor_nibble = match __boring_tensor_group { 0 => __boring_tensor_low0 & 0x0f, 1 => __boring_tensor_low32 & 0x0f, 2 => __boring_tensor_low0 >> 4, _ => __boring_tensor_low32 >> 4 };\n                        let __boring_tensor_high = (__boring_tensor_b[__boring_tensor_qh_base + __boring_tensor_lane] >> (__boring_tensor_group * 2)) & 3;\n                        let __boring_tensor_subscale = __boring_tensor_b[__boring_tensor_scale_base + __boring_tensor_half + __boring_tensor_group * 2] as i8 as f32;\n                        let __boring_tensor_quantized = ((__boring_tensor_nibble | (__boring_tensor_high << 4)) as i32 - 32) as f32;\n                        let __boring_tensor_weight = __boring_f16_to_f32(__boring_tensor_scale_bits) * __boring_tensor_subscale * __boring_tensor_quantized;",
                    ),
                    "q4_k" => (
                        256usize,
                        144usize,
                        0usize,
                        "let __boring_tensor_position = __boring_tensor_flat % 256;\n                        let __boring_tensor_chunk = __boring_tensor_position / 64;\n                        let __boring_tensor_within = __boring_tensor_position % 64;\n                        let __boring_tensor_half = __boring_tensor_within / 32;\n                        let __boring_tensor_lane = __boring_tensor_within % 32;\n                        let __boring_tensor_subblock = __boring_tensor_chunk * 2 + __boring_tensor_half;\n                        let __boring_tensor_scales = __boring_tensor_block + 4;\n                        let __boring_tensor_subscale = if __boring_tensor_subblock < 4 { __boring_tensor_b[__boring_tensor_scales + __boring_tensor_subblock] & 63 } else { (__boring_tensor_b[__boring_tensor_scales + __boring_tensor_subblock + 4] & 15) | ((__boring_tensor_b[__boring_tensor_scales + __boring_tensor_subblock - 4] >> 6) << 4) };\n                        let __boring_tensor_submin = if __boring_tensor_subblock < 4 { __boring_tensor_b[__boring_tensor_scales + __boring_tensor_subblock + 4] & 63 } else { (__boring_tensor_b[__boring_tensor_scales + __boring_tensor_subblock + 4] >> 4) | ((__boring_tensor_b[__boring_tensor_scales + __boring_tensor_subblock] >> 6) << 4) };\n                        let __boring_tensor_packed = __boring_tensor_b[__boring_tensor_block + 16 + __boring_tensor_chunk * 32 + __boring_tensor_lane];\n                        let __boring_tensor_nibble = if __boring_tensor_half == 0 { __boring_tensor_packed & 0x0f } else { __boring_tensor_packed >> 4 };\n                        let __boring_tensor_min_bits = u16::from(__boring_tensor_b[__boring_tensor_block + 2]) | (u16::from(__boring_tensor_b[__boring_tensor_block + 3]) << 8);\n                        let __boring_tensor_weight = __boring_f16_to_f32(__boring_tensor_scale_bits) * (__boring_tensor_subscale as f32) * (__boring_tensor_nibble as f32) - __boring_f16_to_f32(__boring_tensor_min_bits) * (__boring_tensor_submin as f32);",
                    ),
                    "q3_k" => (
                        256usize,
                        110usize,
                        108usize,
                        "let __boring_tensor_position = __boring_tensor_flat % 256;\n                        let __boring_tensor_outer = __boring_tensor_position / 128;\n                        let __boring_tensor_remainder = __boring_tensor_position % 128;\n                        let __boring_tensor_group = __boring_tensor_remainder / 32;\n                        let __boring_tensor_within32 = __boring_tensor_remainder % 32;\n                        let __boring_tensor_sub = __boring_tensor_within32 / 16;\n                        let __boring_tensor_lane = __boring_tensor_within32 % 16;\n                        let __boring_tensor_scale_index = __boring_tensor_outer * 8 + __boring_tensor_group * 2 + __boring_tensor_sub;\n                        let __boring_tensor_scale_word = __boring_tensor_scale_index / 4;\n                        let __boring_tensor_scale_lane = __boring_tensor_scale_index % 4;\n                        let __boring_tensor_scale_byte = __boring_tensor_b[__boring_tensor_block + 96 + (__boring_tensor_scale_word % 2) * 4 + __boring_tensor_scale_lane];\n                        let __boring_tensor_scale_low = if __boring_tensor_scale_word < 2 { __boring_tensor_scale_byte & 15 } else { __boring_tensor_scale_byte >> 4 };\n                        let __boring_tensor_scale_high = (__boring_tensor_b[__boring_tensor_block + 104 + __boring_tensor_scale_lane] >> (__boring_tensor_scale_word * 2)) & 3;\n                        let __boring_tensor_subscale = (__boring_tensor_scale_low | (__boring_tensor_scale_high << 4)) as i32 - 32;\n                        let __boring_tensor_packed = __boring_tensor_b[__boring_tensor_block + 32 + __boring_tensor_outer * 32 + __boring_tensor_sub * 16 + __boring_tensor_lane];\n                        let __boring_tensor_quantized_low = (__boring_tensor_packed >> (__boring_tensor_group * 2)) & 3;\n                        let __boring_tensor_high_mask = __boring_tensor_b[__boring_tensor_block + __boring_tensor_sub * 16 + __boring_tensor_lane] & (1u8 << (__boring_tensor_outer * 4 + __boring_tensor_group));\n                        let __boring_tensor_high_offset = if __boring_tensor_high_mask == 0 { 4 } else { 0 };\n                        let __boring_tensor_quantized = __boring_tensor_quantized_low as i32 - __boring_tensor_high_offset;\n                        let __boring_tensor_weight = __boring_f16_to_f32(__boring_tensor_scale_bits) * (__boring_tensor_subscale * __boring_tensor_quantized) as f32;",
                    ),
                    "q2_k" => (
                        256usize,
                        84usize,
                        80usize,
                        "let __boring_tensor_position = __boring_tensor_flat % 256;\n                        let __boring_tensor_outer = __boring_tensor_position / 128;\n                        let __boring_tensor_remainder = __boring_tensor_position % 128;\n                        let __boring_tensor_group = __boring_tensor_remainder / 32;\n                        let __boring_tensor_within32 = __boring_tensor_remainder % 32;\n                        let __boring_tensor_sub = __boring_tensor_within32 / 16;\n                        let __boring_tensor_lane = __boring_tensor_within32 % 16;\n                        let __boring_tensor_scale_index = __boring_tensor_outer * 8 + __boring_tensor_group * 2 + __boring_tensor_sub;\n                        let __boring_tensor_scale_byte = __boring_tensor_b[__boring_tensor_block + __boring_tensor_scale_index];\n                        let __boring_tensor_packed = __boring_tensor_b[__boring_tensor_block + 16 + __boring_tensor_outer * 32 + __boring_tensor_sub * 16 + __boring_tensor_lane];\n                        let __boring_tensor_quantized = (__boring_tensor_packed >> (__boring_tensor_group * 2)) & 3;\n                        let __boring_tensor_min_bits = u16::from(__boring_tensor_b[__boring_tensor_block + 82]) | (u16::from(__boring_tensor_b[__boring_tensor_block + 83]) << 8);\n                        let __boring_tensor_weight = __boring_f16_to_f32(__boring_tensor_scale_bits) * ((__boring_tensor_scale_byte & 15) as f32) * (__boring_tensor_quantized as f32) - __boring_f16_to_f32(__boring_tensor_min_bits) * ((__boring_tensor_scale_byte >> 4) as f32);",
                    ),
                    _ => unreachable!(),
                };
                // The block scale is converted once per block, outside the per-element decode.
                let decode = decode.replace("__boring_f16_to_f32(__boring_tensor_scale_bits)", "__boring_tensor_scale");
                // Sub blocks of the opt-in int8 schedule: one per 32-element block, 32-wide for Q4_K,
                // 16-wide for Q6_K/Q3_K/Q2_K; Q4_K and Q2_K also carry a per-sub-block minimum.
                let nsub = match format_name { "q4_k" => 8usize, "q6_k" | "q3_k" | "q2_k" => 16usize, _ => 1usize };
                let has_min = matches!(format_name, "q4_k" | "q2_k");
                let operand_count = operand_count?;
                if !matches!(operand_count, 3 | 4) {
                    return None;
                }
                let names: Option<Vec<&str>> = args[..operand_count]
                    .iter()
                    .map(|arg| match &arg.value.kind {
                        ExprKind::Var(name) if arg.label.is_none() => Some(name.as_str()),
                        _ => None,
                    })
                    .collect();
                let names = names?;
                let element_type = |name: &str| -> Option<&Type> {
                    let mut ty = self.local_type(name)
                        .or_else(|| self.global_var_types.get(name).and_then(|ty| ty.as_ref()))?;
                    while let Type::Qualified(inner, _) | Type::Mut(inner) = ty { ty = inner; }
                    match ty {
                        Type::Array(element) | Type::LabeledArray(element, _) => Some(element.without_mut()),
                        _ => None,
                    }
                };
                let float16 = matches!(element_type(names[0]), Some(Type::Float16))
                    || matches!(element_type(names[0]), Some(Type::Named(name)) if matches!(name.as_str(), "float16" | "Float16" | "f16"));
                let dimension = |label: &str| {
                    args[operand_count..]
                        .iter()
                        .find(|arg| arg.label.as_deref() == Some(label))
                        .map(|arg| self.emit_expr(&arg.value))
                };
                let (m, n, k) = (dimension("m")?, dimension("n")?, dimension("k")?);
                let output = names[operand_count - 1];
                let a = if float16 { "__boring_tensor_half_a" } else { names[0] };
                let c = if float16 { "__boring_tensor_half_c" } else { output };
                let (bias_check, bias_ref, initial) = if operand_count == 4 {
                    (
                        format!("assert_eq!({}.len(), __boring_tensor_n, \"tensor bias length mismatch\");", names[2]),
                        format!("let __boring_tensor_bias = &{};", if float16 { "__boring_tensor_half_bias" } else { names[2] }),
                        "__boring_tensor_bias[__boring_tensor_col]",
                    )
                } else {
                    (String::new(), String::new(), "0.0f32")
                };
                let half_prefix = if float16 {
                    let bias = if operand_count == 4 {
                        format!("let __boring_tensor_half_bias: Vec<f32> = {}.iter().map(|value| value.to_f32()).collect();\n", names[2])
                    } else { String::new() };
                    format!("let __boring_tensor_half_a: Vec<f32> = {}.iter().map(|value| value.to_f32()).collect();\n{bias}let mut __boring_tensor_half_c: Vec<f32> = {output}.iter().map(|value| value.to_f32()).collect();\n", names[0])
                } else { String::new() };
                let half_suffix = if float16 {
                    format!("\nfor (__boring_tensor_dst, __boring_tensor_value) in {output}.iter_mut().zip(__boring_tensor_half_c.into_iter()) {{ *__boring_tensor_dst = half::f16::from_f32(__boring_tensor_value); }}")
                } else { String::new() };
                return Some(format!(
                    "{{\n{half_prefix}let (__boring_tensor_m, __boring_tensor_n, __boring_tensor_k) = (({m}) as usize, ({n}) as usize, ({k}) as usize);\nassert!(__boring_tensor_m > 0 && __boring_tensor_n > 0 && __boring_tensor_k > 0, \"tensor dimensions must be positive\");\nassert_eq!(__boring_tensor_k % {block_elements}, 0, \"{format_name} tensor inner dimension must be divisible by {block_elements}\");\nassert_eq!({a}.len(), __boring_tensor_m * __boring_tensor_k, \"tensor left operand length mismatch\");\nassert_eq!({b}.len(), __boring_tensor_n * (__boring_tensor_k / {block_elements}) * {block_bytes}, \"quantized tensor weight byte length mismatch\");\n{bias_check}\nassert_eq!({c}.len(), __boring_tensor_m * __boring_tensor_n, \"tensor destination length mismatch\");\nlet __boring_tensor_work = __boring_tensor_m.saturating_mul(__boring_tensor_n).saturating_mul(__boring_tensor_k);\nlet __boring_tensor_workers = if __boring_tensor_work < __boring_simd_quant_threshold() {{ 1 }} else {{ __boring_simd_threads().min(__boring_tensor_m * __boring_tensor_n) }};\n// Finer tasks than workers, pulled from a shared queue, keep heterogeneous (P/E) cores busy.\nlet __boring_tensor_pieces = if __boring_tensor_workers == 1 {{ 1 }} else {{ __boring_tensor_workers * 8 }};\nlet __boring_tensor_narrow = __boring_tensor_pieces > __boring_tensor_m;\nlet __boring_tensor_a = &{a};\nlet __boring_tensor_b = &{b};\nlet __boring_tensor_reference = __boring_simd_quant_reference();\nlet __boring_tensor_int8_mode = if __boring_tensor_reference || __boring_tensor_m != 1 {{ 0 }} else {{ __boring_simd_quant_int8() }};\nlet __boring_tensor_int8 = __boring_tensor_int8_mode == 1;\nlet __boring_tensor_rounded = if __boring_tensor_int8_mode == 2 {{ Some(BoringKernelArg::Host(__boring_round_activations(&__boring_tensor_a[0..__boring_tensor_k]))) }} else {{ None }};\nlet __boring_tensor_a = match &__boring_tensor_rounded {{ Some(__boring_tensor_r) => __boring_tensor_r, None => __boring_tensor_a }};\nlet (__boring_tensor_qa, __boring_tensor_act_scales, __boring_tensor_act_sums) = if __boring_tensor_int8 {{ __boring_quantize_activations(&__boring_tensor_a[0..__boring_tensor_k]) }} else {{ (Vec::new(), Vec::new(), Vec::new()) }};\n{bias_ref}\nlet __boring_tensor_task = |(__boring_tensor_row_base, __boring_tensor_col0, __boring_tensor_chunk): (usize, usize, &mut [f32])| {{\n            let __boring_tensor_row0 = __boring_tensor_row_base;\n            let __boring_tensor_cols = if __boring_tensor_narrow {{ __boring_tensor_chunk.len() }} else {{ __boring_tensor_n }};\n            let __boring_tensor_rows = __boring_tensor_chunk.len() / __boring_tensor_cols;\n            let mut __boring_tensor_sums = vec![0f32; __boring_tensor_rows];\n            // Default schedule: sixteen float lanes per row kept across blocks, reduced once per column.\n            let mut __boring_tensor_lanes = vec![[0f32; 16]; __boring_tensor_rows];\n            for __boring_tensor_col in __boring_tensor_col0..__boring_tensor_col0 + __boring_tensor_cols {{\n                for __boring_tensor_sum in __boring_tensor_sums.iter_mut() {{ *__boring_tensor_sum = {initial}; }}\n                for __boring_tensor_lane in __boring_tensor_lanes.iter_mut() {{ *__boring_tensor_lane = [0f32; 16]; }}\n                if __boring_tensor_int8 {{\n                    __boring_tensor_sums[0] += __boring_int8_column::<{block_elements}, {nsub}, {has_min}>(&__boring_tensor_b[..], __boring_tensor_col, __boring_tensor_k / {block_elements}, {block_bytes}, {scale_offset}, __boring_intq_{format_name}, &__boring_tensor_qa, &__boring_tensor_act_scales, &__boring_tensor_act_sums);\n                }} else {{\n                for __boring_tensor_blk in 0usize..(__boring_tensor_k / {block_elements}) {{\n                    let mut __boring_tensor_w = [0f32; {block_elements}];\n                    let __boring_tensor_block = (__boring_tensor_col * (__boring_tensor_k / {block_elements}) + __boring_tensor_blk) * {block_bytes};\n                    let __boring_tensor_scale_at = __boring_tensor_block + {scale_offset};\n                    let __boring_tensor_scale_bits = u16::from(__boring_tensor_b[__boring_tensor_scale_at]) | (u16::from(__boring_tensor_b[__boring_tensor_scale_at + 1]) << 8);\n                    let __boring_tensor_scale = __boring_f16_to_f32(__boring_tensor_scale_bits);\n                    if __boring_tensor_reference {{\n                    for __boring_tensor_pos in 0usize..{block_elements} {{\n                        let __boring_tensor_inner = __boring_tensor_blk * {block_elements} + __boring_tensor_pos;\n                        let __boring_tensor_flat = __boring_tensor_col * __boring_tensor_k + __boring_tensor_inner;\n                        {decode}\n                        __boring_tensor_w[__boring_tensor_pos] = __boring_tensor_weight;\n                    }}\n                    }} else {{\n                        __boring_dequant_{format_name}(&__boring_tensor_b[__boring_tensor_block..__boring_tensor_block + {block_bytes}], __boring_tensor_scale, &mut __boring_tensor_w);\n                    }}\n                    for __boring_tensor_local_row in 0usize..__boring_tensor_rows {{\n                        let __boring_tensor_base = (__boring_tensor_row0 + __boring_tensor_local_row) * __boring_tensor_k + __boring_tensor_blk * {block_elements};\n                        if __boring_tensor_reference {{\n                            __boring_tensor_sums[__boring_tensor_local_row] = __boring_dot(&__boring_tensor_a[__boring_tensor_base..__boring_tensor_base + {block_elements}], &__boring_tensor_w, __boring_tensor_sums[__boring_tensor_local_row]);\n                        }} else {{\n                            __boring_dot_lanes(&__boring_tensor_a[__boring_tensor_base..__boring_tensor_base + {block_elements}], &__boring_tensor_w, &mut __boring_tensor_lanes[__boring_tensor_local_row]);\n                        }}\n                    }}\n                }}\n                }}\n                if !__boring_tensor_reference && !__boring_tensor_int8 {{\n                    for __boring_tensor_local_row in 0usize..__boring_tensor_rows {{\n                        let mut __boring_tensor_total = __boring_tensor_sums[__boring_tensor_local_row];\n                        for __boring_tensor_lane in __boring_tensor_lanes[__boring_tensor_local_row] {{ __boring_tensor_total += __boring_tensor_lane; }}\n                        __boring_tensor_sums[__boring_tensor_local_row] = __boring_tensor_total;\n                    }}\n                }}\n                for __boring_tensor_local_row in 0usize..__boring_tensor_rows {{ __boring_tensor_chunk[__boring_tensor_local_row * __boring_tensor_cols + (__boring_tensor_col - __boring_tensor_col0)] = __boring_tensor_sums[__boring_tensor_local_row]; }}\n            }}\n}};\nlet __boring_tensor_queue = std::sync::Mutex::new(__boring_tensor_tasks(&mut {c}[..], __boring_tensor_m, __boring_tensor_n, __boring_tensor_pieces));\nif __boring_tensor_workers == 1 {{\n    loop {{ let __boring_tensor_next = __boring_tensor_queue.lock().unwrap().pop(); match __boring_tensor_next {{ Some(__boring_tensor_item) => __boring_tensor_task(__boring_tensor_item), None => break }} }}\n}} else {{\n    std::thread::scope(|__boring_tensor_scope| {{\n        for _ in 0..__boring_tensor_workers {{\n            __boring_tensor_scope.spawn(|| loop {{ let __boring_tensor_next = __boring_tensor_queue.lock().unwrap().pop(); match __boring_tensor_next {{ Some(__boring_tensor_item) => __boring_tensor_task(__boring_tensor_item), None => break }} }});\n        }}\n    }});\n}}{half_suffix}\n}}",
                    a = a, b = names[1],
                ));
            }
        }
        if (method == "linear" && matches!(args.len(), 6 | 7))
            || (matches!(method, "matmul" | "mma") && args.len() == 6)
        {
            let operand_count = args.len() - 3;
            let names: Option<Vec<&str>> = args[..operand_count].iter().map(|arg| match &arg.value.kind {
                ExprKind::Var(name) if arg.label.is_none() => Some(name.as_str()),
                _ => None,
            }).collect();
            let names = names?;
            let element_type = |name: &str| -> Option<&Type> {
                let mut ty = self.local_type(name)
                    .or_else(|| self.global_var_types.get(name).and_then(|ty| ty.as_ref()))?;
                while let Type::Qualified(inner, _) | Type::Mut(inner) = ty { ty = inner; }
                match ty {
                    Type::Array(element) | Type::LabeledArray(element, _) => Some(element.without_mut()),
                    _ => None,
                }
            };
            let float16 = matches!(element_type(names[0]), Some(Type::Float16))
                || matches!(element_type(names[0]), Some(Type::Named(name)) if matches!(name.as_str(), "float16" | "Float16" | "f16"));
            let dimension = |label: &str| args[operand_count..].iter()
                .find(|arg| arg.label.as_deref() == Some(label))
                .map(|arg| self.emit_expr(&arg.value));
            let (m, n, k) = (dimension("m")?, dimension("n")?, dimension("k")?);
            let (bias_check, initial, c) = if method == "linear" && operand_count == 4 {
                let value = format!("{}[__boring_tensor_col]", names[2]);
                (format!("assert_eq!({}.len(), __boring_tensor_n, \"tensor bias length mismatch\");", names[2]), if float16 { format!("f32::from({value})") } else { value }, names[3])
            } else if method == "mma" {
                let value = format!("{}[__boring_tensor_row * __boring_tensor_n + __boring_tensor_col]", names[2]);
                (String::new(), if float16 { format!("f32::from({value})") } else { value }, names[2])
            } else { (String::new(), "0.0f32".into(), names[2]) };
            let right_index = if method == "linear" {
                "__boring_tensor_col * __boring_tensor_k + __boring_tensor_inner"
            } else {
                "__boring_tensor_inner * __boring_tensor_n + __boring_tensor_col"
            };
            if self.config.is_simd_target && !float16 {
                let bias_ref = if method == "linear" && operand_count == 4 {
                    format!("let __boring_tensor_bias = &{};", names[2])
                } else {
                    String::new()
                };
                let row_body = if method == "linear" {
                    let bias_arg = if operand_count == 4 { "Some(&__boring_tensor_bias[..])" } else { "None" };
                    format!("                if __boring_tensor_local_row == 0 {{ __boring_linear(__boring_tensor_a, __boring_tensor_k, __boring_tensor_row_base, __boring_tensor_chunk.len() / __boring_tensor_cols, __boring_tensor_b, __boring_tensor_k, __boring_tensor_col0, __boring_tensor_cols, __boring_tensor_k, {bias_arg}, &mut __boring_tensor_chunk[..], __boring_tensor_cols); }}\n")
                } else {
                    let zero = if method == "mma" { "" } else { "for __boring_tensor_value in __boring_tensor_chunk.iter_mut() {{ *__boring_tensor_value = 0.0f32; }} " };
                    format!("                if __boring_tensor_local_row == 0 {{ {zero}__boring_gemm(__boring_tensor_a, __boring_tensor_k, __boring_tensor_row_base, __boring_tensor_chunk.len() / __boring_tensor_cols, __boring_tensor_b, __boring_tensor_n, __boring_tensor_col0, __boring_tensor_cols, __boring_tensor_k, &mut __boring_tensor_chunk[..], __boring_tensor_cols); }}\n")
                };
                return Some(format!(
                    "{{\nlet (__boring_tensor_m, __boring_tensor_n, __boring_tensor_k) = (({m}) as usize, ({n}) as usize, ({k}) as usize);\nassert!(__boring_tensor_m > 0 && __boring_tensor_n > 0 && __boring_tensor_k > 0, \"tensor dimensions must be positive\");\nassert_eq!({a}.len(), __boring_tensor_m * __boring_tensor_k, \"tensor left operand length mismatch\");\nassert_eq!({b}.len(), __boring_tensor_n * __boring_tensor_k, \"tensor right operand length mismatch\");\n{bias_check}\nassert_eq!({c}.len(), __boring_tensor_m * __boring_tensor_n, \"tensor destination length mismatch\");\nlet __boring_tensor_work = __boring_tensor_m.saturating_mul(__boring_tensor_n).saturating_mul(__boring_tensor_k);\nlet __boring_tensor_workers = if __boring_tensor_work < __boring_simd_parallel_threshold() {{ 1 }} else {{ __boring_simd_threads().min(__boring_tensor_m * __boring_tensor_n) }};\nlet __boring_tensor_narrow = __boring_tensor_workers > __boring_tensor_m;\nstd::thread::scope(|__boring_tensor_scope| {{\n    for (__boring_tensor_row_base, __boring_tensor_col0, __boring_tensor_chunk) in __boring_tensor_tasks(&mut {c}[..], __boring_tensor_m, __boring_tensor_n, __boring_tensor_workers) {{\n        let __boring_tensor_a = &{a};\n        let __boring_tensor_b = &{b};\n        {bias_ref}\n        let mut __boring_tensor_task = move || {{\n            let __boring_tensor_cols = if __boring_tensor_narrow {{ __boring_tensor_chunk.len() }} else {{ __boring_tensor_n }};\n            for __boring_tensor_local_row in 0usize..(__boring_tensor_chunk.len() / __boring_tensor_cols) {{\n                let __boring_tensor_row = __boring_tensor_row_base + __boring_tensor_local_row;\n{row_body}            }}\n        }};\n        if __boring_tensor_workers == 1 {{ __boring_tensor_task(); }} else {{ __boring_tensor_scope.spawn(__boring_tensor_task); }}\n    }}\n}});\n}}",
                    a = names[0], b = names[1],
                ));
            }
            let left = format!("{}[__boring_tensor_row * __boring_tensor_k + __boring_tensor_inner]", names[0]);
            let right = format!("{}[{right_index}]", names[1]);
            let (left, right, result) = if float16 {
                (format!("f32::from({left})"), format!("f32::from({right})"), "half::f16::from_f32(__boring_tensor_sum)")
            } else {
                (left, right, "__boring_tensor_sum")
            };
            return Some(format!(
                "{{\nlet (__boring_tensor_m, __boring_tensor_n, __boring_tensor_k) = (({m}) as usize, ({n}) as usize, ({k}) as usize);\nassert!(__boring_tensor_m > 0 && __boring_tensor_n > 0 && __boring_tensor_k > 0, \"tensor dimensions must be positive\");\nassert_eq!({a}.len(), __boring_tensor_m * __boring_tensor_k, \"tensor left operand length mismatch\");\nassert_eq!({b}.len(), __boring_tensor_n * __boring_tensor_k, \"tensor right operand length mismatch\");\n{bias_check}\nassert_eq!({c}.len(), __boring_tensor_m * __boring_tensor_n, \"tensor destination length mismatch\");\nfor __boring_tensor_row in 0usize..__boring_tensor_m {{\n    for __boring_tensor_col in 0usize..__boring_tensor_n {{\n        let mut __boring_tensor_sum: f32 = {initial};\n        for __boring_tensor_inner in 0usize..__boring_tensor_k {{\n            __boring_tensor_sum = {left}.mul_add({right}, __boring_tensor_sum);\n        }}\n        {c}[__boring_tensor_row * __boring_tensor_n + __boring_tensor_col] = {result};\n    }}\n}}\n}}",
                a = names[0], b = names[1],
            ));
        }
        if !matches!(method, "matmul" | "mma" | "linear") || args.len() != 3 {
            return None;
        }
        let names: Option<Vec<&str>> = args.iter().map(|arg| match &arg.value.kind {
            ExprKind::Var(name) => Some(name.as_str()),
            _ => None,
        }).collect();
        let names = names?;
        let type_of = |name: &str| {
            self.local_type(name)
                .or_else(|| self.global_var_types.get(name).and_then(|ty| ty.as_ref()))
        };
        let element_type = |name: &str| -> Option<&Type> {
            let mut ty = type_of(name)?;
            while let Type::Qualified(inner, _) | Type::Mut(inner) = ty { ty = inner; }
            match ty {
                Type::LabeledArray(element, _) => Some(element.without_mut()),
                _ => None,
            }
        };
        let float16 = matches!(element_type(names[0]), Some(Type::Float16))
            || matches!(element_type(names[0]), Some(Type::Named(name)) if matches!(name.as_str(), "float16" | "Float16" | "f16"));
        let shape = |name: &str| -> Option<[usize; 2]> {
            let mut ty = type_of(name)?;
            while let Type::Qualified(inner, _) | Type::Mut(inner) = ty {
                ty = inner;
            }
            let Type::LabeledArray(_, axes) = ty else { return None };
            if axes.len() != 2 { return None; }
            let extent = |i: usize| match &axes[i].size.as_ref()?.0.kind {
                ExprKind::Int(value) => usize::try_from(*value).ok(),
                _ => None,
            };
            Some([extent(0)?, extent(1)?])
        };
        let a_shape = shape(names[0])?;
        let b_shape = shape(names[1])?;
        let c_shape = shape(names[2])?;
        let (k, m) = (a_shape[0], a_shape[1]);
        let transpose_b = method == "linear";
        let n = if transpose_b { b_shape[1] } else { b_shape[0] };
        let right_k = if transpose_b { b_shape[0] } else { b_shape[1] };
        if right_k != k || c_shape != [n, m] { return None; }
        let initial = if method == "mma" {
            let value = format!("{}[__boring_tensor_row * {n} + __boring_tensor_col]", names[2]);
            if float16 { format!("f32::from({value})") } else { value }
        } else {
            "0.0f32".to_string()
        };
        let right_index = if transpose_b {
            format!("__boring_tensor_col * {k} + __boring_tensor_k")
        } else {
            format!("__boring_tensor_k * {n} + __boring_tensor_col")
        };
        if self.config.is_simd_target && !float16 {
            let chunk_body = if transpose_b {
                format!("            __boring_linear(__boring_tensor_a, {k}, __boring_tensor_row_base, __boring_tensor_chunk.len() / __boring_tensor_cols, __boring_tensor_b, {k}, __boring_tensor_col0, __boring_tensor_cols, {k}, None, &mut __boring_tensor_chunk[..], __boring_tensor_cols);")
            } else {
                let zero = if method == "mma" { "" } else { "for __boring_tensor_value in __boring_tensor_chunk.iter_mut() {{ *__boring_tensor_value = 0.0f32; }} " };
                format!("            {zero}__boring_gemm(__boring_tensor_a, {k}, __boring_tensor_row_base, __boring_tensor_chunk.len() / __boring_tensor_cols, __boring_tensor_b, {n}, __boring_tensor_col0, __boring_tensor_cols, {k}, &mut __boring_tensor_chunk[..], __boring_tensor_cols);")
            };
            return Some(format!(
                "{{\nif {m}usize > 0 && {n}usize > 0 {{\nlet __boring_tensor_work = {m}usize.saturating_mul({n}usize).saturating_mul({k}usize);\nlet __boring_tensor_workers = if __boring_tensor_work < __boring_simd_parallel_threshold() {{ 1 }} else {{ __boring_simd_threads().min({m}usize * {n}usize) }};\nlet __boring_tensor_narrow = __boring_tensor_workers > {m}usize;\nstd::thread::scope(|__boring_tensor_scope| {{\n    for (__boring_tensor_row_base, __boring_tensor_col0, __boring_tensor_chunk) in __boring_tensor_tasks(&mut {c}[..], {m}usize, {n}usize, __boring_tensor_workers) {{\n        let __boring_tensor_a = &{a};\n        let __boring_tensor_b = &{b};\n        let mut __boring_tensor_task = move || {{\n            let __boring_tensor_cols = if __boring_tensor_narrow {{ __boring_tensor_chunk.len() }} else {{ {n}usize }};\n{chunk_body}\n        }};\n        if __boring_tensor_workers == 1 {{\n            __boring_tensor_task();\n        }} else {{\n            __boring_tensor_scope.spawn(__boring_tensor_task);\n        }}\n    }}\n}});\n}}\n}}",
                a = names[0], b = names[1], c = names[2],
            ));
        }
        let left = format!("{}[__boring_tensor_row * {k} + __boring_tensor_k]", names[0]);
        let right = format!("{}[{right_index}]", names[1]);
        let (left, right, result) = if float16 {
            (format!("f32::from({left})"), format!("f32::from({right})"), "half::f16::from_f32(__boring_tensor_sum)")
        } else {
            (left, right, "__boring_tensor_sum")
        };
        Some(format!(
            "{{\nfor __boring_tensor_row in 0usize..{m}usize {{\n    for __boring_tensor_col in 0usize..{n}usize {{\n        let mut __boring_tensor_sum: f32 = {initial};\n        for __boring_tensor_k in 0usize..{k}usize {{\n            __boring_tensor_sum = {left}.mul_add({right}, __boring_tensor_sum);\n        }}\n        {c}[__boring_tensor_row * {n} + __boring_tensor_col] = {result};\n    }}\n}}\n}}",
            c = names[2],
        ))
    }

    /// Resolves the struct name for a parameter whose Rust binding is a *direct* value —
    /// `T` or `Box<T>`, no `&`/`Arc<Mutex<_>>`/`Arc<RwLock<_>>` indirection — so the
    /// "not declared `mut`" `def`-method/field-assign diagnostic applies to it the same
    /// way it already does to a bare `Type::Named` param. Covers:
    /// - `Type::Named(n)` — a bare struct param (pre-inference; auto-ref decides `&`/`&mut`
    ///   later, but `emit_param` never adds `mut` on its own either way).
    /// - `Type::Qualified(_, OwnerQual::Owned | OwnerQual::Inline)` — a committed `'owned`/
    ///   `'inline` param. `emit_param` emits `Box<T>`/`T` with no `&`, gated on `p.mutable`
    ///   the same as a bare param (see its doc: "`mut` is added only when explicitly
    ///   declared in Boring... Struct params do NOT get `mut` automatically") — but until
    ///   this fix, nothing here actually enforced that, so `boring build` "succeeded" and
    ///   only `cargo build` on the emitted project caught the missing `mut` (rustc E0596).
    /// - `Type::Qualified(_, OwnerQual::Union(_))` (`'new`) resolved by qualifier inference
    ///   to `Owned`/`Inline` — same Rust shape once resolved, just not knowable until
    ///   `infer_qualifiers` has run for this function (`emit_body` runs it before any
    ///   statement is emitted, so `self.inferred_qualifiers` is already populated here).
    ///   Any other resolution (`Shared`/`Actor`/`Guard`/a borrow/…) is intentionally excluded
    ///   — those are references or go through their own dedicated mutation diagnostics
    ///   (`try_emit_mutex_method`/`try_emit_rwlock_method`), not this direct-value contract.
    pub(crate) fn param_direct_struct_name(&self, param_name: &str) -> Option<String> {
        match self.fn_current_params.get(param_name)? {
            crate::ast::Type::Named(n) => Some(n.clone()),
            crate::ast::Type::Qualified(inner, crate::ast::OwnerQual::Owned | crate::ast::OwnerQual::Inline) => {
                if let crate::ast::Type::Named(n) = inner.as_ref() { Some(n.clone()) } else { None }
            }
            crate::ast::Type::Qualified(inner, crate::ast::OwnerQual::Union(_)) => {
                match self.decided_qual(param_name).as_ref() {
                    Some(crate::ast::OwnerQual::Owned) | Some(crate::ast::OwnerQual::Inline) => {
                        if let crate::ast::Type::Named(n) = inner.as_ref() { Some(n.clone()) } else { None }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The generic method-call fallback, reached once every specialized dispatch above has
    /// declined: path receivers (`mpsc::channel`, `tokio::time::sleep`), the immutable-param
    /// `def`-method diagnostic, user-struct method-name/overload resolution, Boring→Rust
    /// method-name mapping (`map_method`), arg coercion (dict keys, usize-index methods,
    /// `Option<usize>` index-arg wrapping), and the final `.await`/`?` propagation.
    fn emit_method_call_fallback(&self, obj: &Expr, method: &str, args: &[Arg]) -> String {
        // A method-call receiver that's an array/dict index (`arr[i].method(...)`) must
        // be a genuine place expression, not a fresh clone of the element — cloning here
        // silently drops any mutation a `def` (mutating) method makes, since it would
        // then be mutating the throwaway clone instead of the actual array element (e.g.
        // `blocks[i].step(...)` updating a per-element KV cache). `in_lhs_assign` already
        // signals exactly this ("don't clone, give me the real place") for the assignment-
        // target case in emit_expr's Index arm — reuse it here for the same effect.
        let obj_s = if matches!(&obj.kind, ExprKind::Index(_, _)) {
            self.in_lhs_assign.set(true);
            let s = self.emit_expr(obj);
            self.in_lhs_assign.set(false);
            s
        } else {
            self.emit_expr(obj)
        };
        // Use `::` for module/type path receivers (not instance variable method calls).
        // Lowercase non-local vars: `mpsc.channel(32)` → `mpsc::channel(32)`
        // Cascaded paths: `tokio::time.sleep()` → `tokio::time::sleep()`,
        // but NOT call results: `Path::new(x).exists()` uses `.` (result is a value).
        let is_path_receiver = match &obj.kind {
            ExprKind::Var(v) => {
                // `self`, any known local variable that happens to start with an
                // uppercase letter (e.g. `var Qh = []`), and a top-level `let` constant
                // (`PADDLE_SIZE`) are still values, not type/module paths, and must
                // dispatch as `.method()` -- checked before the uppercase heuristic below.
                if v == "self"
                    || self.known_local_vars.contains(v.as_str())
                    || self.user_top_level_names.contains(v.as_str())
                    || (self.in_ecs_query && matches!(v.as_str(), "commands" | "input" | "time" | "resource" | "ecs"))
                    || (self.in_ecs_query && self.ecs_resource_vars.contains(v.as_str()))
                {
                    false
                }
                else if v.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) { true }
                else {
                    // Struct fields accessed without `self.` in method bodies are NOT path receivers.
                    let is_struct_field = self.self_type.as_ref()
                        .and_then(|sn| self.struct_fields.get(sn.as_str()))
                        .map(|fields| fields.iter().any(|(f, _)| f == v.as_str()))
                        .unwrap_or(false);
                    !is_struct_field
                }
            }
            // A field chain rooted in a call result (`Theme().measurer`, `Outer().a.b`) is a value
            // however its rendered text looks (the inlined constructor may itself contain `::`).
            ExprKind::Field(..) if {
                let mut root = obj;
                while let ExprKind::Field(inner, _) = &root.kind { root = inner; }
                matches!(root.kind, ExprKind::Call(..) | ExprKind::MethodCall(..) | ExprKind::Index(..))
            } => false,
            // A unit enum variant (`Shape.Unit` → `Shape::Unit`) is a value, not a module path:
            // `Shape.Unit.introspect()` must stay a method call on it.
            ExprKind::Field(inner, variant) if matches!(&inner.kind, ExprKind::Var(en)
                if self.enum_variant_fields.contains_key(&format!("{}::{}", en, variant))) => false,
            _ => obj_s.contains("::") && !obj_s.ends_with(')') && !obj_s.ends_with('}'),
        };
        if is_path_receiver {
            // Normalize bare stdlib module names to their fully-qualified forms.
            // `io.stdin()` → `std::io::stdin()`;  `io::Error` already handled in normalize_type_name.
            // `mem` joins this list purely so a free-function whitelist entry keyed on the
            // fully-qualified `"std::mem"` (see `KNOWN_EXTERNAL_FN_BORROWS`) matches regardless
            // of whether the call site wrote `mem.swap(...)` or `std.mem.swap(...)` — both now
            // normalize to the same qualifier before the whitelist lookup below.
            let obj_qualified = match obj_s.as_str() {
                "io" => "std::io".to_string(),
                "fs" => "std::fs".to_string(),
                "mem" => "std::mem".to_string(),
                other => other.to_string(),
            };
            let rust_method_name = camel_to_snake(method);
            let vals: Vec<String> = {
                match self.external_fn_arg_borrows(&obj_qualified, &rust_method_name) {
                    Some(borrows) => Self::apply_arg_borrows(&borrows,
                        args.iter().map(|a| self.emit_expr(&a.value)).collect()),
                    None => args.iter().map(|a| self.emit_external_fallback_arg(&a.value)).collect(),
                }
            };
            let call = format!("{}::{}({})", obj_qualified, rust_method_name, vals.join(", "));
            // Known tokio async static methods (File::open, File::create, etc.) need .await
            if self.in_async && Self::TOKIO_ASYNC_STATIC_TYPE.iter().any(|&m| m == rust_method_name) {
                return format!("{}.await", call);
            }
            return call;
        }
        // Diagnostic: calling a `def` (mutating) method on a non-`mut` parameter is an error.
        // The developer must declare the parameter `mut T param` in Boring.
        if let ExprKind::Var(v) = &obj.kind {
            if v != "self"
                && self.fn_current_params.contains_key(v.as_str())
                && (!self.fn_current_params_mut.contains(v.as_str()) || self.fn_current_params_rebind_only.contains(v.as_str()))
                && !self.is_mutex_local(v.as_str())
                && !self.var_mutex_task_types.contains(v.as_str())
                && !self.is_rwlock_local(v.as_str())
                && !self.var_rwlock_task_types.contains(v.as_str())
            {
                // Check if the param's type is a known user struct and the method is `def` (not `req`).
                let struct_name = self.param_direct_struct_name(v.as_str());
                if let Some(sn) = struct_name {
                    // A struct always gets this check (unchanged); an enum only when it has
                    // at least one `mut`-qualified variant field — see this function's other
                    // branch below, and `enum_has_mut_field`'s doc.
                    if self.struct_fields.contains_key(sn.as_str()) {
                        let req_key = format!("{}::{}", sn, method);
                        let is_req = self.struct_req_methods.contains(&req_key);
                        if !is_req {
                            let line = self.fn_current_param_lines.get(v.as_str()).copied().unwrap_or(0);
                            let col = self.fn_current_param_cols.get(v.as_str()).copied().unwrap_or(0);
                            self.push_error(line, col, format!("`{}` is not declared `mut` — cannot call `def` method `.{}()` on an immutable binding; fix: declare the parameter as `mut {} {}` or `var mut {} {}`", v, method, sn, v, sn, v));
                        }
                    } else if self.enum_has_mut_field(sn.as_str()) && !self.method_is_req_or_task(sn.as_str(), method) {
                        let line = self.fn_current_param_lines.get(v.as_str()).copied().unwrap_or(0);
                        let col = self.fn_current_param_cols.get(v.as_str()).copied().unwrap_or(0);
                        self.push_error(line, col, format!("`{}` is not declared `mut` — cannot call `def` method `.{}()` on an immutable binding; fix: declare the parameter as `mut {} {}` or `var mut {} {}`", v, method, sn, v, sn, v));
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
                // Same diagnostic as above, for a plain local binding rather than
                // a parameter — `var Point p` alone no longer grants
                // `p.inc()`; only `mut`/`var mut` does (see docs/book.md's
                // "Variables and Mutability" chapter). Rust's own borrow
                // checker would NOT catch this on its own (the emitted binding
                // is `let mut` either way — see `BindingKind::is_mutable`'s
                // doc), so this has to be a Boring-level check.
                let struct_name = self.local_struct(v)
                    .or_else(|| self.local_type(v.as_str()).and_then(|t| {
                        if let crate::ast::Type::Named(n) = t.without_mut() { Some(n.clone()) } else { None }
                    }));
                if let Some(sn) = struct_name {
                    // A struct always gets this check; an enum only when it has at least
                    // one `mut`-qualified variant field (`enum_has_mut_field`) — every
                    // other enum keeps `def` == `req` (docs/book.md's "Enum methods"),
                    // so gating those would reject calls that work fine today.
                    let is_gated_type = self.struct_fields.contains_key(sn.as_str())
                        || self.enum_has_mut_field(sn.as_str());
                    if is_gated_type && !self.method_is_req_or_task(sn.as_str(), method) {
                        self.push_error(obj.line, obj.col, format!("`{}` is not declared `mut` — cannot call `def` method `.{}()` on a non-mut binding; fix: declare it `mut {} {}` or `var mut {} {}`", v, method, sn, v, sn, v));
                    }
                }
            }
        }
        // One level down: `recv.field.method()` (including `self.field.method()`)
        // needs `field`'s own declared type to grant `mut` — the reassign/
        // content-mutate split docs/book.md gives struct
        // fields, independent of whatever `recv` itself allows (checked
        // above). `struct_fields` already carries each field's declared
        // `Type` (already `Type::Mut`-wrapped by the parser where
        // applicable), so no separate lookup of the struct's own AST is
        // needed. Only a bare `Var` owner is resolved (a deeper chain,
        // `a.b.field.method()`, is not — matches the interpreter's identical
        // scope in `eval_expr.rs`).
        if let ExprKind::Field(inner_obj, field_name) = &obj.kind {
            let owner_struct: Option<String> = match &inner_obj.kind {
                ExprKind::Var(v) if v == "self" => self.self_type.clone(),
                ExprKind::Var(v) => self.local_struct(v)
                    .or_else(|| self.local_type(v.as_str()).and_then(|t| {
                        if let crate::ast::Type::Named(n) = t.without_mut() { Some(n.clone()) } else { None }
                    })),
                _ => None,
            };
            if let Some(owner) = owner_struct {
                let field_ty = self.struct_fields.get(owner.as_str())
                    .and_then(|fs| fs.iter().find(|(n, _)| n == field_name).map(|(_, t)| t.clone()));
                if let Some(field_ty) = field_ty {
                    let field_struct_name = match field_ty.without_mut() {
                        crate::ast::Type::Named(n) => Some(n.clone()),
                        _ => None,
                    };
                    let method_is_mutating = field_struct_name.as_deref()
                        .map(|fsn| self.struct_fields.contains_key(fsn) && !self.method_is_req_or_task(fsn, method))
                        .unwrap_or(false);
                    if method_is_mutating {
                        if !field_ty.grants_mut() {
                            self.push_error(obj.line, obj.col, format!(
                                "cannot call mutating method `.{}()` on field `.{}` — its declared type doesn't grant content mutation; declare the field `mut {}`/`var mut {}`",
                                method, field_name, field_name, field_name
                            ));
                        } else if let ExprKind::Var(v) = &inner_obj.kind {
                            // The field's own type may grant `mut`, but reaching it at
                            // all still requires the *owning* binding itself to be
                            // `mut`/`var mut` — a real, undocumented gap: `let o = ...;
                            // o.d.bump()` used to succeed through a `var mut` field `d`
                            // with `o` a plain `let` (docs/book.md's
                            // "Known implementation bugs"; mirrors the interpreter's
                            // identical fix in `eval_expr.rs`).
                            if self.owner_var_denies_mut(v) {
                                self.push_error(obj.line, obj.col, format!(
                                    "`{}` is not declared `mut` — cannot call `.{}()` through field `.{}` on a non-mut binding; fix: declare it `mut {} {}` or `var mut {} {}`",
                                    v, method, field_name, owner, v, owner, v
                                ));
                            }
                        }
                    }
                }
            }
        }

        // One more level down: `arr[i].method()` (or `dict[k].method()`)
        // needs the collection's own declared *element*/*value* type to
        // grant `mut` — `[mut Point] arr` vs plain `[Point] arr`
        // (docs/book.md). Only resolved for a bare `Var`
        // collection receiver with an explicit type in `var_types` — an
        // inferred-type collection isn't checked, matching the interpreter's
        // identical scope in `eval_expr.rs`.
        if let ExprKind::Index(inner_obj, _idx) = &obj.kind {
            if let ExprKind::Var(coll_name) = &inner_obj.kind {
                if let Some(coll_ty) = self.local_type(coll_name.as_str()) {
                    if let Some(elem_ty) = coll_ty.index_element_type() {
                        if !elem_ty.grants_mut() {
                            let elem_struct_name = match elem_ty.without_mut() {
                                crate::ast::Type::Named(n) => Some(n.clone()),
                                _ => None,
                            };
                            if let Some(esn) = elem_struct_name {
                                if self.struct_fields.contains_key(esn.as_str())
                                    && !self.method_is_req_or_task(esn.as_str(), method)
                                {
                                    self.push_error(obj.line, obj.col, format!(
                                        "cannot call mutating method `.{}()` on an element of `{}` — its declared element type doesn't grant content mutation; declare it `[mut {}]`/`{{K = mut {}}}`",
                                        method, coll_name, esn, esn
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        // If the receiver is a known user struct, preserve method names (don't remap to Rust builtins).
        // Field chains (e.g. `self.encoder`, a struct field holding another struct instance)
        // are resolved the same way so args to `self.encoder.forward(mel)` get the owned/clone
        // treatment struct methods expect, not the bare emit_expr fallback.
        let is_user_struct_receiver = self.expr_receiver_is_known_user_type(obj);
        // Map boring method names → Rust equivalents
        // For HashSet vars, `add` maps to `insert` (not Vec::push).
        // For dict vars, `contains` maps to `contains_key` (HashMap has no `contains`).
        // Uses expr_is_set/expr_is_dict (not a bare Var check) so a Set/Dict-typed
        // struct field — `self.seen.add(x)` from inside the struct, or
        // `some_struct.seen.add(x)` from outside it — is recognized too, not just
        // a local variable tracked in set_vars/dict_vars.
        let receiver_is_set_var = self.expr_is_set(obj);
        let receiver_is_dict_var = self.expr_is_dict(obj);
        // Declared param types of the struct method actually being called, used below to
        // resolve `.Variant` enum shorthand args by the *parameter's* type rather than
        // falling back to the transpiler's flat "last enum registered wins" lookup — see
        // resolve_expr_struct_type / struct_method_overload_decls for the same struct-type
        // resolution used by overload matching just below.
        let mut struct_method_param_types: Vec<Option<Type>> = Vec::new();
        // Per-param `var` (rebindable out-parameter) flags of that same method decl — the
        // arguments for these are lent as `&mut <place>` (see the `is_user_struct_receiver`
        // arm of `args_s` below), mirroring `emit_args_coerced`'s free-function handling.
        let mut struct_method_param_rebindable: Vec<bool> = Vec::new();
        // Per-param lent `mut [T]`/`mut {K=V}`/`mut {T}` flags (`is_lent_collection_param`) of
        // that same decl — lent as `&mut <place>`, never cloned/moved.
        let mut struct_method_param_lent: Vec<bool> = Vec::new();
        // Per-param plain `'kernel'global`/`'kernel'unified` array flags (`&Vec<T>` parameters).
        let mut struct_method_param_shared_gpu: Vec<bool> = Vec::new();
        let (rust_method, extra_wrap) = if is_user_struct_receiver {
            // Check for overloaded struct methods — pick the best-matching overload.
            // An enum-typed local is not a struct: its type name comes from `var_types`.
            let struct_type_opt = self.resolve_expr_struct_type(obj)
                .or_else(|| self.resolve_expr_type(obj).as_ref().and_then(receiver_type_name));
            let chosen_decl = struct_type_opt.as_ref().and_then(|type_name| {
                let key = format!("{}::{}", type_name, method);
                let overloads = self.struct_method_overload_decls.get(&key)?;
                if self.overloaded_method_keys.contains(&key) {
                    // Find best matching overload by arity and inferred arg types
                    Some(overloads.iter().find(|decl| {
                        let min_a = decl.params.iter().filter(|p| p.default.is_none()).count();
                        let max_a = decl.params.len();
                        if args.len() < min_a || args.len() > max_a { return false; }
                        decl.params.iter().zip(args.iter()).all(|(p, a)| {
                            match &p.ty {
                                None => true,
                                Some(expected) => {
                                    if let ExprKind::DotIdent(variant) = &a.value.kind {
                                        self.dotident_matches_enum_type(variant, expected)
                                    } else {
                                        match infer_overload_expr_type(&a.value, &self.var_types, &self.fn_return_types, &self.struct_fields) {
                                            Some(actual) => types_compatible(expected, &actual),
                                            None => true,
                                        }
                                    }
                                }
                            }
                        })
                    }).unwrap_or_else(|| overloads.first().unwrap()))
                } else {
                    overloads.first()
                }
            });
            struct_method_param_types = chosen_decl
                .map(|decl| decl.params.iter().map(|p| p.ty.clone()).collect())
                .unwrap_or_default();
            // Bare-trait params inferred borrowed (`infer_trait_borrow.rs`) read as `Trait&`.
            let override_ty = struct_type_opt.clone()
                .or_else(|| self.resolve_expr_type(obj).as_ref().and_then(receiver_type_name));
            if let Some(t) = &override_ty {
                // An enum (or `ext`) receiver has no registered declaration: start from the table.
                if let Some(tbl) = self.trait_borrowed_methods.get(&format!("{}::{}", t, method)) {
                    if struct_method_param_types.len() < tbl.len() { struct_method_param_types.resize(tbl.len(), None); }
                }
                for (i, slot) in struct_method_param_types.iter_mut().enumerate() {
                    if let Some(ty) = self.inferred_method_param_type(t, method, i) {
                        *slot = Some(ty.clone());
                    }
                }
            }
            // What is still a bare shared trait after the borrow overrides is by value: `Trait'shared`.
            for (i, slot) in struct_method_param_types.iter_mut().enumerate() {
                let by_value = chosen_decl.and_then(|d| d.params.get(i)).is_some_and(|p| !p.mutable);
                if by_value {
                    if let Some(ty) = slot { *ty = super::share_dyn_traits::shared_if_bare(ty, &self.shared_dyn_traits); }
                }
            }
            struct_method_param_rebindable = chosen_decl
                .map(|decl| decl.params.iter().map(|p| p.rebindable).collect())
                .unwrap_or_default();
            struct_method_param_lent = chosen_decl
                .map(|decl| decl.params.iter().map(|p| self.is_lent_param(p, true)).collect())
                .unwrap_or_default();
            struct_method_param_shared_gpu = chosen_decl
                .map(|decl| decl.params.iter().map(super::helpers::is_shared_gpu_array_param).collect())
                .unwrap_or_default();
            let overloaded_name = chosen_decl.filter(|_| {
                struct_type_opt.as_ref()
                    .map(|t| self.overloaded_method_keys.contains(&format!("{}::{}", t, method)))
                    .unwrap_or(false)
            }).map(|decl| mangle_overload_name(method, &decl.params));
            (overloaded_name.unwrap_or_else(|| method.to_string()), None)
        } else if receiver_is_set_var && method == "add" {
            ("insert".to_string(), None)
        } else if receiver_is_dict_var && (method == "contains" || method == "containsKey" || method == "has") {
            ("contains_key".to_string(), None)
        } else if receiver_is_dict_var && (method == "set" || method == "put") {
            // dict.set(key, val) / dict.put(key, val) → dict.insert(key, val)
            ("insert".to_string(), None)
        } else if matches!(method, "map" | "filter") && args.len() == 1
            && matches!(&args[0].value.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_) | ExprKind::Cast(..) | ExprKind::BinOp(..))
        {
            // `x.map(65 as uint32)` — an argument that cannot be a callable means this is not
            // an iterator `map`/`filter` (e.g. `swash::Charmap::map(codepoint)`): plain method call.
            (method.to_string(), None)
        } else if matches!(method, "map" | "filter") && args.len() == 1
            && !matches!(&args[0].value.kind, ExprKind::Closure(..))
            && self.resolve_expr_type(obj).as_ref().and_then(receiver_type_name).is_some_and(|n| {
                // A typed external value (`let Charmap charmap = ...`) given a plain variable:
                // not an iterator adaptor. Collection/iterator/Option-like names stay `map`.
                !["Iter", "Option", "Result", "Range", "Map", "Vec", "Set", "Stream", "Chars", "Bytes"]
                    .iter().any(|k| n.contains(k))
            })
        {
            (method.to_string(), None)
        } else {
            let (m, w) = map_method(method, args.len(), self.want_raw_option_pop.get());
            // A receiver whose type could not be resolved (`let node = found else (...)`, a
            // closure param, ...) must not lose the casing of a method some `trait` declares:
            // the generic camel→snake fallback would call a method that doesn't exist.
            if w.is_none() && m == camel_to_snake(method) && m != method
                && (self.trait_method_names.values().any(|ms| ms.contains(method))
                    || self.unresolved_user_method_call(obj, method))
                && !self.receiver_is_external_value(obj)
            {
                (method.to_string(), None)
            } else {
                (m, w)
            }
        };
        // A hand-verified (or `boring.toml [external_fns]`-declared) argument-borrow entry
        // for this exact (receiver type, method) pair — see `KNOWN_EXTERNAL_FN_BORROWS`'s doc
        // comment. Only ever `Some` for a non-user-struct receiver (`is_user_struct_receiver`
        // is false, so this can't collide with a user-defined method of the same name on an
        // unrelated struct — same qualify-by-type lesson that comment documents) whose
        // Boring-declared type name resolves via `resolve_expr_struct_type` — e.g. a local
        // bound `let ZipFile entry = ...`. Checked first, ahead of every other args_s branch
        // below: an explicit whitelist entry is a stronger signal than any of the built-in
        // Vec/HashMap/HashSet name-based guesses that follow, and should never be shadowed by
        // one of them.
        let external_arg_borrows: Option<Vec<String>> = if is_user_struct_receiver {
            None
        } else {
            self.resolve_expr_struct_type(obj)
                .or_else(|| self.resolve_expr_external_type_name(obj))
                .and_then(|qualifier| self.external_fn_arg_borrows(&qualifier, &rust_method))
        };
        // HashSet::contains needs a plain reference; HashMap::contains_key needs &String.
        let args_s: Vec<String> = if let Some(borrows) = &external_arg_borrows {
            let raw: Vec<String> = args.iter().map(|a| self.emit_expr(&a.value)).collect();
            Self::apply_arg_borrows(borrows, raw)
        } else if !is_user_struct_receiver && self.is_external_mut_buffer_call(&rust_method, args) {
            // `std::io::Read`-style buffer fill (`sock.read(buf)`): see
            // `EXTERNAL_MUT_BUFFER_METHODS`.
            args.iter().map(|a| self.emit_external_mut_buffer_arg(&rust_method, &a.value)).collect()
        } else if rust_method == "contains_key" && receiver_is_dict_var {
            // Use emit_dict_key_borrow so the key is &str (Arc<str> via Deref).
            args.iter().map(|a| self.emit_dict_key_borrow(&a.value)).collect()
        } else if receiver_is_dict_var && rust_method == "insert" {
            // dict.insert(key, val) — key must be owned Arc<str>, val is emit_expr_owned.
            args.iter().enumerate().map(|(i, a)| {
                if i == 0 { self.emit_dict_key_owned(&a.value) }
                else { self.emit_expr_owned(&a.value) }
            }).collect()
        } else if !is_user_struct_receiver && (rust_method == "contains" || rust_method == "contains_key") {
            // Vec/HashSet::contains and HashMap::contains_key both take a reference.
            // Guarded on `!is_user_struct_receiver` so a user struct's own `contains`
            // method (preserved as-is above) isn't mistaken for the builtin — same
            // false-positive-by-name bug class as `.position()`/`.count` (see
            // `try_emit_array_special_method`'s `expr_receiver_is_known_user_type` guard).
            // A string literal is `&'static str` unless owned: `Vec<Arc<str>>::contains(&"x")` is
            // `&&str` against `&Arc<str>`.
            let recv_is_string_array = match &obj.kind {
                ExprKind::Var(v) if self.str_vec_vars.contains(v.as_str()) => true,
                _ => self.resolve_expr_type(obj).is_some_and(|t| {
                    let mut cur = t.without_mut();
                    while let Type::Qualified(inner, _) = cur { cur = inner.without_mut(); }
                    matches!(cur, Type::Array(elem) if Self::is_string_type(elem))
                }),
            };
            args.iter().map(|a| {
                if let Some(elem) = self.optional_elem_arg(obj, &a.value) {
                    return format!("&{}", elem);
                }
                match &a.value.kind {
                    ExprKind::Str(_) if recv_is_string_array => format!("&{}", self.emit_expr_owned(&a.value)),
                    _ => format!("&{}", self.emit_expr(&a.value)),
                }
            }).collect()
        } else if is_user_struct_receiver {
            // User-defined struct methods: coerce string literals to Arc<str> to match
            // generated method signatures (Boring `string` params map to `Arc<str>`).
            // `.Variant` enum shorthand args are resolved against the method's own
            // declared param type (struct_method_param_types) instead of falling through
            // to emit_expr_owned's flat "last enum registered wins" DotIdent lookup —
            // this is what lets `obj.method(.Left)` pick the right enum when multiple
            // enums share a `Left` variant.
            args.iter().enumerate().map(|(i, a)| {
                // An untyped numeric literal for a fixed-point parameter takes its format.
                if let Some(Some(pt)) = struct_method_param_types.get(i) {
                    if let Some(lit) = Self::fixed_fmt_of_type(pt).and_then(|fmt| self.emit_fixed_literal(&a.value, &fmt)) {
                        return lit;
                    }
                }
                // `var` (rebindable) out-parameter: lend the caller's own place as
                // `&mut <place>` instead of the by-value clone `emit_expr_owned` would
                // produce — the callee's signature is `&mut T`, and a clone would also
                // silently discard its mutations.
                if struct_method_param_rebindable.get(i).copied().unwrap_or(false)
                    && !matches!(struct_method_param_types.get(i),
                        Some(Some(Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor
                            | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask
                            | OwnerQual::Weak | OwnerQual::Borrow | OwnerQual::BorrowMut))))
                {
                    let param_ty = struct_method_param_types.get(i).and_then(|t| t.as_ref());
                    return self.emit_rebindable_arg(param_ty, &a.value);
                }
                if struct_method_param_lent.get(i).copied().unwrap_or(false) {
                    return self.emit_lent_arg(&a.value);
                }
                if struct_method_param_shared_gpu.get(i).copied().unwrap_or(false) {
                    if let Some(s) = self.emit_plain_borrow_arg(false, &a.value) { return s; }
                }
                // An `'actor`/`'guard` handle param (`mut Counter'actor c` too) is declared
                // `&Arc<Mutex<T>>`: lend the handle by reference, never move or clone it.
                if let Some(Some(pt)) = struct_method_param_types.get(i) {
                    if matches!(pt.without_mut(), Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask
                        | OwnerQual::Guard | OwnerQual::GuardTask))
                    {
                        let e = self.emit_expr(&a.value);
                        let e = e.strip_suffix(".clone()").map(str::to_owned).unwrap_or(e);
                        if let Type::Qualified(inner, q) = pt.without_mut() {
                            if let Type::Named(tn) = inner.as_ref() {
                                if self.trait_method_names.contains_key(tn.as_str()) {
                                    let trait_ty = self.emit_type(&Type::Qualified(inner.clone(), q.clone()));
                                    let clone_fn = match self.config.threading {
                                        crate::transpiler::ThreadingMode::Multi => "Arc::clone",
                                        crate::transpiler::ThreadingMode::Single => "Rc::clone",
                                    };
                                    let base = e.strip_prefix('&').unwrap_or(&e);
                                    return format!("&({clone_fn}(&{base}) as {trait_ty})");
                                }
                            }
                        }
                        return if e.starts_with('&') { e } else { format!("&{e}") };
                    }
                }
                if matches!(&a.value.kind, ExprKind::DotIdent(_)) {
                    if let Some(Some(param_ty)) = struct_method_param_types.get(i) {
                        return self.emit_let_value(Some(param_ty), &a.value);
                    }
                }
                // Bare trait-typed param (dynamic dispatch, `Box<dyn Trait>` — see
                // docs/book.md "Traits as types"): route through `emit_let_value` so
                // a struct/enum literal (or other) argument gets boxed to match the
                // method's own `Box<dyn Trait>` parameter — mirrors what
                // `emit_args_coerced` already does for plain (non-method) function
                // calls. Without this, `obj.method(Circle(...))` against a `def
                // method(Drawable item)` left the argument unboxed (E0308: expected
                // `Box<dyn Drawable>`, found `Circle`).
                if let Some(Some(param_ty @ Type::Named(n))) = struct_method_param_types.get(i) {
                    if self.trait_method_names.contains_key(n.as_str()) {
                        return self.emit_let_value(Some(param_ty), &a.value);
                    }
                }
                // A by-value bare param of a shared trait is `Trait'shared`: alias or wrap.
                if let Some(Some(param_ty @ Type::Qualified(inner, OwnerQual::Shared))) = struct_method_param_types.get(i) {
                    if matches!(inner.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())) {
                        return self.emit_let_value(Some(param_ty), &a.value);
                    }
                }
                // `Trait'owned` (by-value opt-out of the trait contract): the same boxing.
                if let Some(Some(param_ty)) = struct_method_param_types.get(i) {
                    if self.is_boxed_trait_type(param_ty) {
                        return self.emit_let_value(Some(param_ty), &a.value);
                    }
                }
                // Explicit `Trait&` / `mut Trait&` (`&dyn Trait`): same call-site shapes as the
                // free-function path in `emit_args_coerced_vec`.
                if let Some(Some(Type::Qualified(inner, q @ (OwnerQual::Borrow | OwnerQual::BorrowMut)))) = struct_method_param_types.get(i) {
                    if let Some(s) = self.emit_borrow_arg_any(inner, matches!(q, OwnerQual::BorrowMut), &a.value) {
                        return s;
                    }
                }
                self.emit_expr_owned(&a.value)
            }).collect()
        } else if let Some(args_s) = self.qualified_dict_set_store_args(obj, &rust_method, args) {
            // `d.insert(k, p)` into a `'shared`/`'actor`/`'owned` struct value type.
            args_s
        } else if (rust_method == "push" || rust_method == "extend" || (rust_method == "insert" && args.len() == 2)) && {
            // Use emit_expr_owned for any vec push so non-Copy values (e.g. Value enum) are cloned.
            match &obj.kind {
                ExprKind::Var(v) => self.vec_vars.contains(v.as_str()) || self.str_vec_vars.contains(v.as_str())
                    // A bare struct-field array (`items.push(item)` inside a method of a
                    // generic `Queue<T>` instantiated with `string`) is not in `vec_vars`;
                    // without this it fell through to the external-call fallback and
                    // emitted `push((&*item))` (`&str` into a `Vec<Arc<str>>`).
                    || self.resolve_expr_type(obj).is_some_and(|t| matches!(t.without_mut(), Type::Array(_))),
                _ => self.resolve_expr_type(obj).is_some_and(|t| matches!(t.without_mut(), Type::Array(_))),
            }
        } {
            // `.push(x)`/`.extend(x)` onto a `[dyn Trait]`-typed Vec (dynamic
            // dispatch, `Vec<Box<dyn Trait>>` — see docs/book.md "Traits as
            // types") needs `x` boxed the same way an array-literal element
            // assigned into a `[Trait]`-typed slot already is
            // (`box_if_trait_typed`) — nothing pushes into such a Vec in
            // practice except the trailing array-block sugar's control-flow
            // desugaring (`desugar_array_block`), which pushes each element
            // raw and relies on this to box it.
            let trait_name = match &obj.kind {
                ExprKind::Var(v) => self.local_type(v.as_str()).and_then(|t| match t.without_mut() {
                    Type::Array(inner) => match inner.without_mut() {
                        Type::Named(n) if self.trait_method_names.contains_key(n.as_str()) => Some(n.clone()),
                        _ => None,
                    },
                    _ => None,
                }),
                _ => None,
            };
            // `[Trait'shared]` local: alias/wrap each pushed element into the shared pointer.
            let shared_elem = self.resolve_expr_type(obj).and_then(|t| match t.without_mut() {
                Type::Array(inner) => match inner.without_mut() {
                    t @ Type::Qualified(i, OwnerQual::Shared)
                        if matches!(i.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())) => Some(t.clone()),
                    _ => None,
                },
                _ => None,
            });
            let struct_elem = self.resolve_expr_type(obj).and_then(|t| match t.without_mut() {
                Type::Array(inner) => Some(inner.without_mut().clone()),
                _ => None,
            }).filter(|e| matches!(e, Type::Qualified(i, _) if matches!(i.as_ref(), Type::Named(n) if self.struct_fields.contains_key(n.as_str()))));
            if let (Some(elem), "push") = (&struct_elem, method) {
                args.iter().map(|a| self.emit_qualified_struct_store(elem, &a.value).unwrap_or_else(|| self.emit_collection_elem_arg(obj, &a.value))).collect()
            } else if let (Some(elem), "push") = (&shared_elem, method) {
                args.iter().map(|a| self.emit_let_value(Some(elem), &a.value)).collect()
            } else if let (Some(elem), "insert", 2) = (&shared_elem, method, args.len()) {
                // `xs.insert(i, v)` into a `[Trait'shared]`: only the element is wrapped.
                vec![self.emit_collection_elem_arg(obj, &args[0].value), self.emit_let_value(Some(elem), &args[1].value)]
            } else {
            match trait_name {
                Some(tn) => args.iter().map(|a| self.box_if_trait_typed(&a.value, tn.as_str())).collect(),
                None => args.iter().map(|a| self.emit_collection_elem_arg(obj, &a.value)).collect(),
            }
            }
        } else if self.receiver_trait_method_params(obj, method).is_some() {
            // A call to a method the receiver's trait declares (`self.width(s, size)` from a
            // trait default body): the trait's own signature takes `string` as the owned
            // `Rc<str>`/`Arc<str>`, so pass it that way, not as the external `(&*s)` `&str`.
            args.iter().map(|a| self.emit_expr_owned(&a.value)).collect()
        } else if self.unresolved_user_method_call(obj, method)
            && !self.receiver_is_external_value(obj)
        {
            // Unresolved receiver, user-declared method name: the callee takes owned
            // (by-value) parameters like every resolved user-method call, not external `&str`s.
            args.iter().map(|a| self.emit_expr_owned(&a.value)).collect()
        } else {
            args.iter().map(|a| self.emit_external_fallback_arg(&a.value)).collect()
        };
        // A trait-typed receiver (`Box<dyn Trait>`, a bare-trait param/local/field) has no struct
        // decl, so the arm above found no param flags for it: lend each `mut` parameter of the *trait's own*
        // method declaration as `&mut <place>` too, matching the `&mut T` signature every
        // implementer (and the trait's own header) was given.
        let mut args_s = args_s;
        if let Some(trait_params) = self.receiver_trait_method_params(obj, method) {
            for (i, a) in args.iter().enumerate() {
                if trait_params.get(i).is_some_and(|p| self.is_lent_param(p, true)) {
                    if let Some(slot) = args_s.get_mut(i) {
                        *slot = self.emit_lent_arg(&a.value);
                    }
                } else if trait_params.get(i).and_then(|p| p.ty.as_ref()).is_some_and(|t| matches!(t,
                    Type::Qualified(i, OwnerQual::Shared)
                        if matches!(i.as_ref(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())))) {
                    // `Trait'shared`: alias an existing shared pointer, wrap a concrete value.
                    if let Some(slot) = args_s.get_mut(i) {
                        *slot = self.emit_let_value(trait_params[i].ty.as_ref(), &a.value);
                    }
                } else if trait_params.get(i).and_then(|p| p.ty.as_ref()).is_some_and(|t| matches!(t, Type::Qualified(_, OwnerQual::Owned)) && self.is_boxed_trait_type(t)) {
                    // `Trait'owned`: by value, boxed like a bare trait slot.
                    if let Some(slot) = args_s.get_mut(i) {
                        *slot = self.emit_let_value(trait_params[i].ty.as_ref(), &a.value);
                    }
                } else if let Some(Type::Named(n)) = trait_params.get(i)
                    .filter(|p| self.param_trait_name(p).is_some())
                    .and_then(|p| p.ty.as_ref())
                {
                    // Trait contract: a bare-trait param is borrowed unless `'owned`.
                    if let Some(slot) = args_s.get_mut(i) {
                        *slot = self.emit_borrow_arg_any(&Type::Named(n.clone()), trait_params[i].mutable, &a.value)
                            .unwrap_or_else(|| slot.clone());
                    }
                } else if let Some(Type::Qualified(inner, q @ (OwnerQual::Borrow | OwnerQual::BorrowMut))) =
                    trait_params.get(i).and_then(|p| p.ty.as_ref())
                {
                    if let Some(s) = self.emit_borrow_arg_any(inner, matches!(q, OwnerQual::BorrowMut), &a.value) {
                        if let Some(slot) = args_s.get_mut(i) { *slot = s; }
                    }
                }
            }
        }
        // A receiver whose type is unknown here: a method inferred to borrow bare-trait params
        // is identified by its program-wide unique name (`infer_trait_borrow.rs`).
        // A receiver that is a known type outside the struct path (an enum, an `ext` type) is
        // looked up by its own type instead.
        let typed_table = if !is_user_struct_receiver && external_arg_borrows.is_none() {
            self.resolve_expr_struct_type(obj)
                .or_else(|| self.resolve_expr_type(obj).as_ref().and_then(receiver_type_name))
                .and_then(|tn| self.trait_borrowed_methods.get(&format!("{}::{}", tn, method)))
        } else { None };
        if !is_user_struct_receiver && external_arg_borrows.is_none()
            && (typed_table.is_some() || (self.resolve_expr_type(obj).is_none()
                && self.resolve_expr_struct_type(obj).is_none()))
            && !MUTATING_COLLECTION_METHODS.contains(&method)
            && !Self::ELEMENT_CLOSURE_METHODS.contains(&method)
        {
            if let Some(tys) = typed_table.or_else(|| self.inferred_method_param_types_by_name(method)) {
                for (i, a) in args.iter().enumerate() {
                    if let Some(Some(Type::Qualified(inner, q))) = tys.get(i) {
                        if let Some(slot) = args_s.get_mut(i) {
                            if let Some(s) = self.emit_borrow_arg_any(inner, matches!(q, OwnerQual::BorrowMut), &a.value) {
                                *slot = s;
                            }
                        }
                    }
                }
            }
        }
        if !is_user_struct_receiver && external_arg_borrows.is_none() {
            self.check_unresolved_receiver_lent_args(obj, method, args);
        }
        // A `def` method's inferred `&T` parameter, handed a place that overlaps the receiver
        // (`self.m(self.items)`, `c.m(c.items)`), would hold a shared borrow across `&mut self`
        // (E0502): pass a copy instead, which is what the by-value convention did anyway.
        if !self.borrowed_def_methods.is_empty() {
            let key = self.resolve_expr_struct_type(obj)
                .or_else(|| self.resolve_expr_type(obj).as_ref().and_then(receiver_type_name))
                .map(|t| format!("{}::{}", t, method))
                .filter(|k| self.trait_borrowed_methods.contains_key(k))
                .or_else(|| self.trait_borrowed_method_by_name.get(method).cloned());
            if let Some(key) = key.filter(|k| self.borrowed_def_methods.contains(k)) {
                let tys = self.trait_borrowed_methods.get(&key);
                for (i, a) in args.iter().enumerate() {
                    let borrowed = matches!(tys.and_then(|t| t.get(i)),
                        Some(Some(Type::Qualified(_, OwnerQual::Borrow))));
                    if borrowed && self.places_overlap(obj, &a.value) {
                        if let Some(slot) = args_s.get_mut(i) {
                            let e = self.emit_expr(&a.value);
                            let e = if e.ends_with(".clone()") { e } else { format!("{e}.clone()") };
                            *slot = format!("&{e}");
                        }
                    }
                }
            }
        }
        // Rust collection methods that take a positional usize index:
        // Boring's `uint` maps to u64, so cast the first argument to usize.
        // Exception: `remove` on HashMap/HashSet takes &K/&T (not a usize index).
        // We use self_type (the type being impl'd) to distinguish Vec::remove from
        // HashMap::remove / HashSet::remove.
        const USIZE_INDEX_METHODS: &[&str] = &[
            "nth", "insert", "split_at", "split_off",
            "drain", "truncate", "rotate_left", "rotate_right", "swap",
        ];
        // HashSet::insert takes T (not usize), so exclude set vars from usize coercion.
        // HashMap::insert takes (K, V) — also exclude dict vars from usize coercion.
        // (Set/Dict-typed struct fields included via expr_is_set/expr_is_dict — see
        // receiver_is_set_var/receiver_is_dict_var above.)
        let receiver_is_set = receiver_is_set_var;
        // Guarded on `!is_user_struct_receiver` so a Boring-declared struct's own `swap`/`insert`/
        // `drain`/... method (name-collides with the builtin Vec/iterator methods) keeps its
        // declared parameter types instead of getting `(arg as usize)` -- same
        // false-positive-by-name bug class as the `contains`/`contains_key`/`remove` guards.
        let args_s: Vec<String> = if !is_user_struct_receiver && USIZE_INDEX_METHODS.contains(&rust_method.as_str()) && !args_s.is_empty() && !receiver_is_set && !receiver_is_dict_var {
            let mut v = args_s;
            v[0] = format!("({} as usize)", v[0]);
            v
        } else if !is_user_struct_receiver && rust_method == "remove" && !args_s.is_empty() {
            // HashMap::remove(&K) and HashSet::remove(&T) take a reference.
            // Vec::remove(usize) and all other cases (field-accessed vecs, etc.) take usize.
            // Guarded on `!is_user_struct_receiver` so a user struct's own `remove` method
            // (preserved as-is above) isn't mistaken for the builtin Vec/HashMap/HashSet
            // remove and given bogus negative-index-wrapping codegen for its argument —
            // same false-positive-by-name bug class as the `contains`/`contains_key` guard
            // just above.
            let self_is_hash = matches!(self.self_type.as_deref(),
                Some("HashMap") | Some("HashSet"));
            let receiver_is_set = receiver_is_set_var;
            let mut v = args_s;
            if self_is_hash || receiver_is_set || receiver_is_dict_var {
                // For dict vars, the key must be a &String (same Borrow rule as .get())
                if receiver_is_dict_var {
                    // Re-emit the key as a borrow-compatible &String reference
                    if let Some(first_arg) = args.first() {
                        v[0] = self.emit_dict_key_borrow(&first_arg.value);
                    }
                } else {
                    v[0] = format!("&{}", v[0]);
                }
            } else {
                // Vec::remove(usize): support negative indices (Boring Python-style).
                // Emit a bounds-safe index expression: if i < 0 → len + i, else i.
                let recv_s = self.emit_expr(obj);
                v[0] = format!(
                    "{{ let __boring_idx = {} as i64; if __boring_idx < 0 {{ ({}.len() as i64 + __boring_idx) as usize }} else {{ __boring_idx as usize }} }}",
                    v[0], recv_s
                );
            }
            v
        } else {
            args_s
        };
        // `nextIndex(idx)` / `getAt(idx)` / `removeAt(idx)` — the arg `idx` is bound by
        // `while let Some(idx) = i` (usize), but these methods expect `Option<usize>`.
        // Wrap the first argument in `Some(...)` when it is not already an index_var.
        // `nextIndex(idx)` / `getAt(idx)` / `removeAt(idx)` — when the first arg is a plain
        // variable bound by `while let Some(idx) = i` (type usize), these Rust methods expect
        // `Option<usize>`. Wrap such non-index-var Var args in `Some(...)`.
        // Only applies when the arg is a Var that is NOT already in index_vars (which carry
        // Option<usize> directly). Non-Var expressions (method calls like `first_index()`)
        // already return Option<usize> and must not be wrapped.
        const INDEX_ARG_METHODS: &[&str] = &["next_index", "get_at", "remove_at"];
        let args_s: Vec<String> = if INDEX_ARG_METHODS.contains(&rust_method.as_str()) && !args_s.is_empty() {
            let needs_wrap = args.first()
                .map(|a| match &a.value.kind {
                    ExprKind::Var(v) => !self.index_vars.contains(v.as_str()),
                    _ => false, // method calls / literals already return Option<usize>
                })
                .unwrap_or(false);
            if needs_wrap {
                let raw_first = args_s[0].clone();
                let mut v = args_s;
                v[0] = format!("Some({})", raw_first);
                v
            } else {
                args_s
            }
        } else {
            args_s
        };
        let mut args_s = args_s;
        // `self.m(x.f(self))`: the outer `&mut *self` autoref is already reserved while the
        // argument reborrows `self` mutably (E0499) — evaluate the arguments first.
        let hoisted = if obj_s == "self" && args_s.iter().any(|a| Self::mentions_place(a, "self")) {
            Self::hoist_args(&mut args_s)
        } else {
            Self::hoist_lent_conflicts_locked(&mut args_s)
        };
        let call = Self::with_hoisted_args(&hoisted, format!("{}.{}({})", obj_s, rust_method, args_s.join(", ")));
        let call = if let Some(wrap) = extra_wrap {
            format!("{}{}", call, wrap)
        } else {
            call
        };
        // Add .await for task (async) instance methods when inside an async context.
        // Also await known tokio async I/O methods that aren't declared in Boring source.
        // These names are specific enough to tokio/async-std that sync conflicts are unlikely.
        // Checked against `rust_method` (the already snake_cased Rust name), not the raw
        // `method` (Boring source casing, e.g. `writeAll`) — `TOKIO_ASYNC_METHODS` is written
        // in Rust's own snake_case, so comparing it against `method` directly only ever
        // matched a call a Boring author happened to spell in snake_case already (confirmed
        // via boring-llm's `sock.writeAll(...)`: `method` = "writeAll", never in the list,
        // so `.await` silently never got appended for the camelCase spelling every real
        // caller actually uses). Guarded on `!is_user_struct_receiver` so a user-declared
        // struct's own method of the same name (e.g. a `Reader`-style struct's `read()`) is
        // never mistaken for the external/tokio one — same false-positive-by-name lesson as
        // the `contains`/`remove`/... guards elsewhere in this function.
        let is_tokio_async = !is_user_struct_receiver && Self::TOKIO_ASYNC_METHODS.contains(&rust_method.as_str());
        // When the receiver's struct type is known, check the qualified
        // "StructName::method" key ONLY -- otherwise a same-named-but-non-throwing
        // method on a different struct (e.g. EncoderBlock.forward vs
        // AudioEncoder.forward, both "forward") would incorrectly pick up a stray
        // `?` from the bare-name entry. Fall back to the bare-name check only when
        // the receiver's struct type can't be resolved here.
        //
        // Resolved via `resolve_expr_struct_type` (not just a bare `ExprKind::Var`
        // match on `self`/a local) so a field-of-field receiver like
        // `self.numerator.mul(...)` also gets its real type (`Inner`) looked up --
        // the old narrower match here
        // only handled `self` and a plain local var, so any other receiver shape
        // (chained field access) fell through to `None` and hit the bare-name
        // fallback below, picking up `?` from an unrelated same-named throwing
        // method on a completely different type.
        let receiver_struct = self.resolve_expr_struct_type(obj)
            .or_else(|| match &obj.kind {
                ExprKind::Var(v) => self.var_struct_type.get(v.as_str()).cloned(),
                _ => None,
            });
        let struct_throws = match &receiver_struct {
            Some(sn) => self.struct_method_throws.contains(&format!("{}::{}", sn, method)),
            None => self.struct_method_throws.contains(method),
        };
        // A top-level `throws` fn only colours this call when the receiver's struct has no
        // method of that name — otherwise the method's own throws-ness (`struct_throws`) rules.
        let receiver_has_method = receiver_struct.as_ref().is_some_and(|sn| {
            self.struct_method_names.get(sn).is_some_and(|ms| ms.contains(method))
        });
        // `std::time::SystemTime::duration_since` returns Result. Treat its
        // camelCase spelling like a declared Boring `throws` method so normal
        // Boring call sites propagate it automatically in a throws context.
        let external_throws = method == "durationSince" && match &obj.kind {
            ExprKind::MethodCall(base, static_method, _) if static_method == "now" =>
                matches!(&base.kind, ExprKind::Var(type_name) if type_name == "SystemTime"),
            ExprKind::Var(name) => matches!(self.local_type(name.as_str()),
                Some(Type::Named(type_name)) if type_name == "SystemTime"),
            _ => false,
        };
        let propagates_throw = (self.in_throws || self.in_try_body)
            && (((!receiver_has_method && self.fn_throws.contains(method)) || struct_throws)
                || external_throws);
        if self.in_async && (self.instance_task_methods.contains(method) || is_tokio_async) {
            let awaited = if propagates_throw { format!("{}.await?", call) } else { format!("{}.await", call) };
            // Unlike the sync `std::io::Read`/`Write` methods (always in scope via the
            // prelude), their tokio async equivalents dispatch through an extension trait that
            // must be imported — `AsyncReadExt`/`AsyncBufReadExt`/`AsyncWriteExt` aren't
            // otherwise referenced anywhere in the generated file, so without this the call
            // is a plain "method not found" error (confirmed via boring-llm's `write_text`:
            // `sock.write_all(...)` on a `tokio::net::TcpStream` needs `AsyncWriteExt` in
            // scope). A scoped `use ... as _;` inside a block expression (same pattern
            // `emit_methods.rs`'s `OpenOptions`/`write_all` literal-append path already uses
            // just below) keeps this local to the one call site rather than adding a
            // file-wide import that would need its own "does anything in this file actually
            // need it" tracking.
            match is_tokio_async.then_some(rust_method.as_str()).and_then(|m| match m {
                "read" => Some("tokio::io::AsyncReadExt"),
                "read_line" => Some("tokio::io::AsyncBufReadExt"),
                "write_all" => Some("tokio::io::AsyncWriteExt"),
                _ => None,
            }) {
                Some(trait_path) => format!("{{ use {trait_path} as _; {awaited} }}"),
                None => awaited,
            }
        } else if propagates_throw {
            if external_throws { format!("({}?)", call) } else { format!("{}?", call) }
        } else {
            call
        }
    }

    /// Resolve a leading-dot expression with a known type name.
    ///
    /// Returns `Some(String)` when `expr` is a dot-call or dot-ident:
    ///   `.fromSecs(5)` + `"Duration"` → `Some("Duration::from_secs(5)")`
    ///   `.Expired`     + `"Error"`    → `Some("Error::Expired")`
    ///
    /// Returns `None` for all other expressions — callers fall back to `emit_expr`.
    pub(crate) fn resolve_dot_with_type(&self, expr: &Expr, type_name: &str) -> Option<String> {
        match &expr.kind {
            // `.method(args)` → `TypeName::method(args)`
            ExprKind::Call(callee, dot_args) => {
                if let ExprKind::DotIdent(method) = &callee.kind {
                    let rust_method = camel_to_snake(method);
                    let vals: Vec<String> = dot_args.iter()
                        .map(|a| self.resolve_dot_with_type(&a.value, type_name)
                            .unwrap_or_else(|| self.emit_expr(&a.value)))
                        .collect();
                    return Some(format!("{}::{}({})", type_name, rust_method, vals.join(", ")));
                }
                None
            }
            // `.Variant` → `TypeName::Variant`
            ExprKind::DotIdent(variant) => {
                Some(format!("{}::{}", type_name, variant))
            }
            _ => None,
        }
    }

    /// Emit an expression with an optional type hint.
    ///
    /// When the hint is a `Named` type and the expression is a leading-dot call
    /// or ident (`.fromSecs(5)`, `.Expired`), the type prefix is prepended:
    ///   `.fromSecs(5)`  + `Duration`  →  `Duration::from_secs(5)`
    ///   `.Expired`      + `Error`     →  `Error::Expired`
    /// Falls back to `emit_expr` when no hint applies.
    pub(crate) fn emit_args(&self, args: &[Arg]) -> String {
        args.iter().map(|a| self.emit_expr_owned(&a.value)).collect::<Vec<_>>().join(", ")
    }

    /// Like emit_args but coerces non-nil values to Some(v) when the param is Optional,
    /// handles string-type params via emit_expr_owned, and fills missing args with defaults.
    /// Also reorders labeled (named) arguments to match the declared parameter order.
    /// Returns the arguments left separate, so a call site can run `hoist_lent_conflicts`
    /// over them before assembling the call.
    /// Guard-acquiring expression (`c.lock().unwrap()`, `self.stats.borrow_mut()`, ...) for an
    /// argument that is a lock handle, or `None` when it is not one. Handles locals/parameters
    /// (via the variable registries) and `recv.field` (via the field registries, the receiver's
    /// struct type resolved like for a method call). Reports the same `.await`-held-guard error
    /// as before for a plain lock handed to a `task` function.
    fn lock_arg_access(&self, arg: &Expr, emitted: &str, mutable: bool, fn_name: &str) -> Option<String> {
        #[derive(PartialEq)]
        enum K { Actor, ActorTask, Guard, GuardTask }
        let kind = match &arg.kind {
            ExprKind::Var(v) => {
                if self.var_mutex_task_types.contains(v.as_str()) { K::ActorTask }
                else if self.is_mutex_local(v.as_str()) { K::Actor }
                else if self.var_rwlock_task_types.contains(v.as_str()) { K::GuardTask }
                else if self.is_rwlock_local(v.as_str()) { K::Guard }
                else {
                    match self.inferred_qualifiers.get(v.as_str()) {
                        Some(OwnerQual::ActorTask) => K::ActorTask,
                        Some(OwnerQual::Actor) => K::Actor,
                        Some(OwnerQual::GuardTask) => K::GuardTask,
                        Some(OwnerQual::Guard) => K::Guard,
                        _ => return None,
                    }
                }
            }
            ExprKind::Field(obj, f) => {
                let owner = self.resolve_expr_struct_type(obj)?;
                let key = format!("{owner}::{f}");
                if self.struct_mutex_task_fields.contains(&key) { K::ActorTask }
                else if self.struct_mutex_fields.contains(&key) { K::Actor }
                else if self.struct_rwlock_task_fields.contains(&key) { K::GuardTask }
                else if self.struct_rwlock_fields.contains(&key) { K::Guard }
                else { return None }
            }
            _ => return None,
        };
        if matches!(kind, K::Actor | K::Guard) && self.task_fns.contains(fn_name) {
            let what = if kind == K::Actor { ("'actor", "a MutexGuard") } else { ("'guard", "an RwLockGuard") };
            self.push_error(arg.line, arg.col, format!("cannot pass {} argument to `mut Counter&` in async function `{}` — holding {} across .await makes the future !Send. Acquire the lock inside the callee body instead.", what.0, fn_name, what.1));
        }
        let raw = match &arg.kind {
            ExprKind::Var(v) => escape_rust_keyword(v),
            _ => emitted.strip_prefix('&').unwrap_or(emitted).trim_end_matches(".clone()").to_string(),
        };
        Some(match kind {
            K::Actor => if mutable { self.actor_write_guard(&raw) } else { self.actor_read_access(&raw) },
            K::ActorTask => if mutable { self.actor_task_write_guard(&raw) } else { self.actor_task_read_access(&raw) },
            K::Guard => if mutable { self.guard_write_guard(&raw) } else { self.guard_read_access(&raw) },
            K::GuardTask => if mutable { self.guard_task_write_guard(&raw) } else { self.guard_task_read_access(&raw) },
        })
    }

    pub(crate) fn emit_args_coerced_vec(&self, fn_name: &str, args: &[Arg]) -> Vec<String> {
        let sig = self.fn_sigs.get(fn_name).cloned().unwrap_or_default();
        let coerced_args;
        let args = {
            let ptys: Vec<Option<&Type>> = sig.iter().map(Some).collect();
            match self.coerce_throws_fn_args(&ptys, args) {
                Some(v) => { coerced_args = v; &coerced_args[..] }
                None => args,
            }
        };
        let rebindable_flags = self.fn_rebindable.get(fn_name).cloned().unwrap_or_default();
        let mutable_flags = self.fn_mutable.get(fn_name).cloned().unwrap_or_default();
        let defaults = self.fn_defaults.get(fn_name).cloned().unwrap_or_default();
        let variadic_idx = self.fn_variadic.get(fn_name).copied();
        let param_names = self.fn_param_names.get(fn_name).cloned().unwrap_or_default();
        // If any arg has a label and we know the param names, reorder args to parameter order.
        let args: Vec<&Arg> = if !param_names.is_empty() && args.iter().any(|a| a.label.is_some()) {
            let mut ordered: Vec<Option<&Arg>> = vec![None; param_names.len()];
            let mut positional_idx = 0;
            for a in args.iter() {
                if let Some(label) = &a.label {
                    // Named arg: find its position in param_names.
                    if let Some(pos) = param_names.iter().position(|n| n == label) {
                        ordered[pos] = Some(a);
                    }
                } else {
                    // Positional arg: fill the next unoccupied slot.
                    while positional_idx < ordered.len() && ordered[positional_idx].is_some() {
                        positional_idx += 1;
                    }
                    if positional_idx < ordered.len() {
                        ordered[positional_idx] = Some(a);
                        positional_idx += 1;
                    }
                }
            }
            ordered.into_iter().flatten().collect()
        } else {
            args.iter().collect()
        };
        let n_params = sig.len().max(args.len());
        let mut result: Vec<String> = Vec::new();
        let mut i = 0;
        while i < n_params {
            if variadic_idx == Some(i) {
                // Collect all remaining args into vec![...]. `i` can exceed
                // `args.len()` when the call site passes fewer arguments than
                // the declared variadic position (never validated by the
                // checker) — clamp instead of a raw `args[i..]` slice, which
                // panics on an out-of-bounds start index.
                let elem_ty = sig.get(i);
                let elems: Vec<String> = args.get(i.min(args.len())..).unwrap_or(&[]).iter()
                    .map(|a| self.emit_let_value(elem_ty, &a.value))
                    .collect();
                result.push(format!("vec![{}]", elems.join(", ")));
                break;
            }
            if let Some(a) = args.get(i) {
                // An untyped numeric literal passed for a fixed-point parameter takes its format.
                if let Some(lit) = sig.get(i).and_then(Self::fixed_fmt_of_type)
                    .and_then(|fmt| self.emit_fixed_literal(&a.value, &fmt))
                {
                    result.push(lit);
                    i += 1;
                    continue;
                }
                // Interprocedural GPU residency (docs/scoped-access-blocks.md): this
                // position is known, via the checker's bounded body scan (mirrored
                // here in `fn_gpu_arg_params`), to be consumed *only* as a kernel-
                // constructor argument in the callee — by construction its declared
                // type is always a plain, unqualified array, so none of the richer
                // per-position coercion below (weak-ref checks, Borrow handling,
                // hierarchy checks) can ever actually apply to it. Short-circuit
                // straight to the `BoringKernelArg<T>` wrap instead: pass an already-
                // resident value through directly (`resident_call_vars` — an
                // `Arc::clone` inside, no data copy), otherwise wrap the plain host
                // value as `BoringKernelArg::Host(...)` for upload as today. Caller keeps
                // ownership either way (`.clone()` on a bare variable), matching
                // Boring's normal by-value argument semantics.
                let is_gpu_arg_pos = self.fn_gpu_arg_params.get(fn_name).and_then(|flags| flags.get(i)).copied().unwrap_or(false);
                let borrowed_pos = is_gpu_arg_pos
                    && self.fn_gpu_borrow_params.get(fn_name).and_then(|flags| flags.get(i)).copied().unwrap_or(false);
                if borrowed_pos {
                    // `&BoringKernelArg<T>` position (`compute_gpu_borrow_params`): lend the
                    // caller's value — a reborrow of the enclosing function's own borrowed
                    // parameter, `&local`, `&obj.field`, a resident call, or a temporary for a host array.
                    let is_mut_borrow = sig.get(i).map(|t| {
                        matches!(t.without_mut(), crate::ast::Type::Qualified(_, crate::ast::OwnerQual::BorrowMut | crate::ast::OwnerQual::BorrowOptionMut))
                    }).unwrap_or(false);
                    let amp = if is_mut_borrow { "&mut " } else { "&" };

                    let lent = if let ExprKind::Var(vname) = &a.value.kind {
                        if !self.with_open_names.contains(vname.as_str())
                            && self.current_fn_gpu_borrow_param_names.contains(vname.as_str())
                        {
                            escape_rust_keyword(vname)
                        } else if !self.with_open_names.contains(vname.as_str())
                            && (self.resident_call_vars.contains_key(vname.as_str())
                                || self.current_fn_gpu_arg_param_names.contains(vname.as_str()))
                        {
                            format!("{}{}", amp, vname)
                        } else {
                            format!("{}BoringKernelArg::Host({}.clone())", amp, vname)
                        }
                    } else if self.expr_is_gpu_resident_field(&a.value) {
                        format!("{}{}", amp, self.emit_expr(&a.value))
                    } else if let Some(arg_s) = self.try_emit_resident_call_as_kernel_arg(&a.value, sig.get(i)) {
                        format!("{}({})", amp, arg_s)
                    } else {
                        format!("{}BoringKernelArg::Host(({}).clone())", amp, self.emit_expr(&a.value))
                    };
                    result.push(lent);
                    i += 1;
                    continue;
                }
                if is_gpu_arg_pos {
                    let wrapped = if let ExprKind::Var(vname) = &a.value.kind {
                        // Already a `BoringKernelArg<T>`-typed Rust binding either way:
                        // `resident_call_vars` (a same-function local bound to a
                        // `fn_returns_resident` call) or `current_fn_gpu_arg_param_names`
                        // (the *enclosing* function's own transitively-qualifying
                        // parameter, forwarded straight through — the two-hop wrapper
                        // case: `wrap_scale`'s `x` is itself `BoringKernelArg<T>`, so
                        // re-wrapping it in `Host(...)` on the way into `scale(x, n)`
                        // would be a type error, not just a missed optimization).
                        if !self.with_open_names.contains(vname.as_str())
                            && (self.resident_call_vars.contains_key(vname.as_str())
                                || self.current_fn_gpu_arg_param_names.contains(vname.as_str()))
                        {
                            format!("{}.clone()", vname)
                        } else {
                            format!("BoringKernelArg::Host({}.clone())", vname)
                        }
                    } else if self.expr_is_gpu_resident_field(&a.value) {
                        format!("({}).clone()", self.emit_expr(&a.value))
                    } else if let Some(arg_s) = self.try_emit_resident_call_as_kernel_arg(&a.value, sig.get(i)) {
                        arg_s
                    } else {
                        // Any other expression shape (most commonly a struct field —
                        // `linear_gpu(x, self.mlp_fc_w, ...)`) needs the same clone the
                        // `Var` branch above gives a bare local: `self.mlp_fc_w` is
                        // behind `&self`/`&mut self`, and moving it into
                        // `BoringKernelArg::Host(...)` without cloning is a real E0507,
                        // confirmed against a real `cargo check` on whisper-boring's
                        // actual call sites (every weight-matrix argument is a struct
                        // field, never a bare local).
                        format!("BoringKernelArg::Host(({}).clone())", self.emit_expr(&a.value))
                    };
                    result.push(wrapped);
                    i += 1;
                    continue;
                }
                // Interprocedural GPU residency, the materializing counterpart to the
                // `fn_gpu_arg_params` branch above: this position does NOT want a
                // `BoringKernelArg<T>`, so any resident local/param or resident-returning
                // call passed here must materialize back to a host `Vec<T>`.
                if let Some(materialized) = self.try_materialize_resident_expr(&a.value) {
                    let param_ty_here = sig.get(i);
                    let param_mutable = mutable_flags.get(i).copied().unwrap_or(false);
                    let is_borrow_mut = param_mutable || matches!(param_ty_here, Some(Type::Qualified(_, OwnerQual::BorrowMut)));
                    if is_borrow_mut {
                        if let ExprKind::Var(vname) = &a.value.kind {
                            let match_expr = if self.config.is_simd_target {
                                format!("match &mut {vname} {{ BoringKernelArg::Host(v) => v }}")
                            } else {
                                format!("match &mut {vname} {{ BoringKernelArg::Resident(..) => panic!(\"cannot borrow GPU-resident buffer mutably as host Vec\"), BoringKernelArg::Host(v) => v }}")
                            };
                            result.push(match_expr);
                            i += 1;
                            continue;
                        }
                    }
                    let needs_ref = matches!(
                        param_ty_here,
                        Some(Type::Qualified(_, OwnerQual::Borrow))
                    );
                    result.push(if needs_ref {
                        format!("&({})", materialized)
                    } else {
                        materialized
                    });
                    i += 1;
                    continue;
                }
                // `mut Counter'actor c` is `Mut(Qualified(Counter, Actor))`: the content-mutability
                // marker is irrelevant to how the handle is passed, so look through it for the
                // `'actor`/`'guard` family and apply the same by-reference convention.
                let param_ty = match sig.get(i) {
                    Some(Type::Mut(inner)) if matches!(inner.without_mut(),
                        Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask
                            | OwnerQual::Guard | OwnerQual::GuardTask)) => Some(inner.without_mut()),
                    other => other,
                };
                let param_rebindable = rebindable_flags.get(i).copied().unwrap_or(false);
                let param_mutable = mutable_flags.get(i).copied().unwrap_or(false);
                // Under `--ecs boring`, a system body (`in_ecs_query`) binds every `mut`
                // Resource/Component system parameter to a plain OWNED value fetched from
                // the World by clone — never a real `&mut T` reference, unlike the SAME
                // `mut T param` convention on an ORDINARY (non-system) function, which really
                // is `&mut T` (`emit_boring_ecs_fn`'s own system-param binding is the only
                // thing that diverges; parameter mutability itself is tracked by the separate
                // `Param.mutable`/`fn_current_params_mut` flag, not a `Type::Mut(...)` wrapper
                // on `p.ty` — that wrapper is for field/tuple-slot/collection-element types,
                // see CLAUDE.md's "mut composes into any type position"). Forwarding such a
                // variable BY NAME into another function's own `mut T` parameter needs an
                // explicit `&mut` the ordinary case doesn't — the generic clone-vs-borrow
                // logic below has no way to see which codegen path actually bound the
                // variable, so it treats it as "already a reference, pass bare" and produces a
                // real type mismatch (E0308: expected `&mut T`, found `T`). Gating on
                // `in_ecs_query` alone is enough to keep the ordinary (ALREADY `&mut T`,
                // correctly passed bare today) case untouched: it is only ever true while
                // emitting an ECS system's own body. Found via a `ButtonInput<MouseButton>`/
                // `mut Resource` forwarded from one system to a plain helper function.
                if self.in_ecs_query && param_mutable {
                    if let ExprKind::Var(vname) = &a.value.kind {
                        if self.fn_current_params_mut.contains(vname.as_str()) {
                            result.push(format!("&mut {}", escape_rust_keyword(vname)));
                            i += 1;
                            continue;
                        }
                    }
                }
                // When passing a `throws` function where a non-throws fn param is expected,
                // wrap it in a closure that unwraps the Result.
                let coerced = if let ExprKind::Var(fn_name) = &a.value.kind {
                    if self.fn_throws.contains(fn_name.as_str()) {
                        // Check if the expected param type is a non-throws fn type.
                        let param_is_nothrows_fn = match param_ty {
                            Some(Type::Fn(_, params, false, _, _)) => Some(params.clone()),
                            Some(Type::Named(n)) => {
                                if let Some(Type::Fn(_, params, false, _, _)) = self.fn_type_aliases.get(n.as_str()) {
                                    Some(params.clone())
                                } else { None }
                            }
                            _ => None,
                        };
                        if let Some(param_types) = param_is_nothrows_fn {
                            // Build closure: |p0, p1, ...| fn_name(p0, p1, ...).unwrap_or_default()
                            let param_names: Vec<String> = (0..param_types.len())
                                .map(|j| format!("__p{}", j)).collect();
                            let params_s = param_names.join(", ");
                            Some(format!("|{}| {fn_name}({}).unwrap_or_default()",
                                params_s, params_s, fn_name = fn_name))
                        } else { None }
                    } else { None }
                } else { None };
                // Error: 'weak argument passed to a non-weak parameter.
                // upgrade() returns Option — the transpiler cannot insert it implicitly.
                if let ExprKind::Var(vname) = &a.value.kind {
                    let arg_ty = self.fn_current_params.get(vname.as_str())
                        .or_else(|| self.local_type(vname.as_str()));
                    let arg_is_weak = matches!(arg_ty, Some(Type::Qualified(_, OwnerQual::Weak)));
                    let param_is_non_weak = matches!(param_ty,
                        Some(Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::Guard)) |
                        Some(Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut))
                    );
                    if arg_is_weak && param_is_non_weak {
                        self.push_error(a.value.line, a.value.col, format!("cannot pass `{}` (weak reference) to a non-weak parameter — weak references may be invalid. Call .upgrade() first and handle the Option.", vname));
                    }
                    // Hierarchy check: let < mut < var — caller cannot pass up the hierarchy.
                    // let → mut param: immutable argument passed to a mutable (non-rebindable) parameter.
                    if param_mutable && !param_rebindable && self.immutable_local_vars.contains(vname.as_str()) {
                        self.push_error(a.value.line, a.value.col, format!(
                            "cannot pass `{}` to a `mut` parameter — `{}` is immutable (`let` binding). Use `var` or `mut` instead.",
                            vname, vname
                        ));
                    }
                }
                // For Borrow/BorrowMut params, pass the inner type to emit_let_value so it does
                // not prepend a `&` — the Borrow branch below is responsible for adding `&`.
                let borrow_inner: Option<&Type> = match param_ty {
                    Some(Type::Qualified(inner, OwnerQual::Borrow | OwnerQual::BorrowMut)) => Some(inner.as_ref()),
                    _ => None,
                };
                // `Trait& b` (bare trait, dynamic dispatch) is `&dyn Trait`: its own call-site
                // shapes, none of which add a `Box` or a `.clone()`.
                if let Some(Type::Named(tn)) = borrow_inner {
                    if self.trait_method_names.contains_key(tn.as_str()) {
                        let mutable = matches!(param_ty, Some(Type::Qualified(_, OwnerQual::BorrowMut)));
                        result.push(self.emit_trait_borrow_arg(tn, mutable, &a.value));
                        i += 1;
                        continue;
                    }
                }
                // When borrow_inner is a named alias that resolves to a smart-pointer type
                // (e.g. `ONode& n` where `ONode = OTree'shared = Rc<OTree>`), the Rust param
                // is `&Rc<OTree>`, not `&OTree`. Detect this early and pass `&var` directly.
                let borrow_inner_is_smart_ptr = borrow_inner.map(|bi| {
                    if let Type::Named(n) = bi {
                        matches!(
                            self.non_fn_type_aliases.get(n.as_str()),
                            Some(Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::Guard
                                | OwnerQual::ActorTask | OwnerQual::GuardTask))
                        )
                    } else { false }
                }).unwrap_or(false);
                // A fn-field handle (`r.onCommand`, or a local bound to one) passed where a function
                // value (`impl FnMut`/`impl Fn`) is expected: the handle itself is not callable, so
                // hand over a closure that locks/borrows it per call.
                if coerced.is_none() {
                    if let (Some(req), Some(Type::Fn(_, fparams, ..))) = (
                        self.fn_handle_req(&a.value),
                        param_ty.and_then(|t| self.resolve_fn_field_type(t)),
                    ) {
                        result.push(self.emit_fn_handle_adapter(&a.value, req, fparams.len()));
                        i += 1;
                        continue;
                    }
                }
                // An optional function-typed parameter takes `Option<handle>`: nil → `None`, a closure
                // → `Some(handle)`, an optional fn field / parameter is cloned.
                if coerced.is_none() {
                    if let Some(fnty) = param_ty.and_then(|t| self.resolve_opt_fn_field_type(t)) {
                        result.push(self.emit_opt_fn_field_value(&fnty, &a.value));
                        i += 1;
                        continue;
                    }
                }
                let emit_ty = borrow_inner.map(Some).unwrap_or(param_ty);
                let emitted = coerced.unwrap_or_else(|| self.emit_let_value(emit_ty, &a.value));
                // Strip a trailing `.clone()` added by emit_let_value for struct variables when
                // the param is Borrow/BorrowMut — the Borrow branch below provides the `&`, so
                // cloning just before taking a reference is wasteful.
                let emitted = if borrow_inner.is_some() {
                    emitted.strip_suffix(".clone()").map(str::to_owned).unwrap_or(emitted)
                } else {
                    emitted
                };
                // Auto-clone: boring has value semantics (no moves).
                // Field accesses can never be moved out of a struct in Rust; non-Copy variables
                // may be used again after the call. Add .clone() unless:
                //   - the param type is Copy (int/float/bool/uint/reference)
                //   - the emitted string already ends with .clone()
                //   - the emitted string starts with & (already a reference)
                //   - emit_let_value already produced a fresh owned value (Arc::, Rc::, Vec::,
                //     actor borrow block, etc.) — cloning further would be wrong/wasteful
                let emitted_needs_clone = !emitted.ends_with(".clone()")
                    && !emitted.starts_with('&')
                    && !emitted.starts_with("Arc::")
                    && !emitted.starts_with("Rc::")
                    && !emitted.starts_with("Vec::")
                    // A bare trait-typed param (`Box<dyn Trait>` — see docs/book.md "Traits
                    // as types") already went through `emit_let.rs`'s `box_if_trait_typed`,
                    // which produced a fresh `Box::new(...)` — same "fresh owned value,
                    // don't clone further" reasoning as the Arc::/Rc::/Vec:: cases above.
                    && !emitted.starts_with("Box::new(")
                    && !emitted.starts_with("{ let __g")
                    // A trait-typed variable forwarded to a bare-trait param (`Box<dyn Trait>`
                    // isn't `Clone`): the box itself is handed over.
                    && !param_ty.is_some_and(|t| self.is_boxed_trait_type(t))
                    && !param_ty_is_copy(param_ty)
                    && !param_rebindable
                    // A closure-typed parameter (`impl FnMut`) isn't `Clone`: forwarding moves it.
                    && !matches!(&a.value.kind, ExprKind::Var(vname) if self.fn_current_params.get(vname.as_str())
                        .is_some_and(|t| self.resolve_fn_field_type(t).is_some()))
                    // Last use of an owned local/param/pattern-binding: move it instead of cloning.
                    && !self.is_last_use_move(&a.value)
                    // Borrow params take a reference — no clone needed, the Borrow branch adds `&`.
                    && !matches!(param_ty, Some(Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut)));
                let emitted = if emitted_needs_clone {
                    match &a.value.kind {
                        ExprKind::Field(..) if self.let_field_read_is_external_non_clone(None, &a.value) => emitted,
                        ExprKind::Field(..) => format!("{}.clone()", emitted),
                        ExprKind::Var(vname) if
                            self.is_struct_local(vname)
                            || self.collection_vars.contains(vname.as_str())
                            || self.vec_vars.contains(vname.as_str())
                            || self.dict_vars.contains(vname.as_str())
                            || self.set_vars.contains(vname.as_str())
                            || self.string_arc_vars.contains(vname.as_str())
                            || self.tuple_vars.contains_key(vname.as_str())
                            // Function params with non-Copy types.
                            || matches!(
                                self.fn_current_params.get(vname.as_str()),
                                Some(Type::Named(_) | Type::Generic(..) | Type::Array(_) | Type::Dict(..) | Type::Set(_) | Type::Optional(_))
                            ) && !self.is_external_non_clone_type(self.fn_current_params.get(vname.as_str()))
                            // Local variables whose type was tracked as a named/collection type.
                            || matches!(
                                self.local_type(vname.as_str()),
                                Some(Type::Named(_) | Type::Generic(..) | Type::Array(_) | Type::Dict(..) | Type::Set(_) | Type::Optional(_))
                            ) && !self.is_external_non_clone_type(self.local_type(vname.as_str())) => {
                            format!("{}.clone()", emitted)
                        }
                        _ => emitted,
                    }
                } else {
                    emitted
                };
// Counter& coercion: parameter expects &T (Borrow/BorrowMut), caller may hold
                // any qualifier. Wrap the emitted argument with the appropriate deref.
                let emitted = if matches!(param_ty, Some(Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut))) {
                    let mutable = matches!(param_ty, Some(Type::Qualified(_, OwnerQual::BorrowMut)));
                    let ref_prefix = if mutable { "&mut " } else { "&" };
                    // borrow_inner is a smart-pointer alias (e.g. ONode = OTree'shared).
                    // The Rust param is &Rc<T>, so pass `&var` directly — no clone, no deref.
                    if borrow_inner_is_smart_ptr {
                        let base = if let ExprKind::Var(vname) = &a.value.kind {
                            escape_rust_keyword(vname)
                        } else {
                            emitted.strip_prefix("Rc::clone(&")
                                .and_then(|s| s.strip_suffix(')'))
                                .or_else(|| emitted.strip_prefix("Arc::clone(&").and_then(|s| s.strip_suffix(')')))
                                .unwrap_or(&emitted)
                                .to_owned()
                        };
                        result.push(format!("{}{}", ref_prefix, base));
                        i += 1;
                        continue;
                    }
                    // A lock handle (`'actor`/`'guard`, `'task` variants too) — a local or a struct
                    // field, written or inferred — handed to a borrowed parameter: the call
                    // borrows through a guard that lives as a temporary of the call's statement
                    // (`f(&*c.lock().unwrap())`), released when the statement ends.
                    if let Some(access) = self.lock_arg_access(&a.value, &emitted, mutable, fn_name) {
                        result.push(format!("{}*{}", ref_prefix, access));
                        i += 1;
                        continue;
                    }
                    let _actor_placeholder;
                    let _guard_placeholder;
                    let _shared_placeholder;
                    let _borrow_placeholder;
                    let _borrow_mut_placeholder;
                    let arg_qual = if let ExprKind::Var(vname) = &a.value.kind {
                        if self.is_mutex_local(vname.as_str()) {
                            _actor_placeholder = Type::Qualified(Box::new(Type::Named(String::new())), OwnerQual::Actor);
                            Some(&_actor_placeholder)
                        } else if self.is_rwlock_local(vname.as_str()) {
                            _guard_placeholder = Type::Qualified(Box::new(Type::Named(String::new())), OwnerQual::Guard);
                            Some(&_guard_placeholder)
                        } else if self.arc_vars.contains(vname.as_str()) {
                            _shared_placeholder = Type::Qualified(Box::new(Type::Named(String::new())), OwnerQual::Shared);
                            Some(&_shared_placeholder)
                        } else if matches!(self.inferred_qualifiers.get(vname.as_str()), Some(OwnerQual::Borrow)) {
                            _borrow_placeholder = Type::Qualified(Box::new(Type::Named(String::new())), OwnerQual::Borrow);
                            Some(&_borrow_placeholder)
                        } else if matches!(self.inferred_qualifiers.get(vname.as_str()), Some(OwnerQual::BorrowMut)) {
                            _borrow_mut_placeholder = Type::Qualified(Box::new(Type::Named(String::new())), OwnerQual::BorrowMut);
                            Some(&_borrow_mut_placeholder)
                        } else {
                            self.fn_current_params.get(vname.as_str())
                                .or_else(|| self.local_type(vname.as_str()))
                        }
                    } else { None };
                    // Q4: 'shared → mut Counter& is a compile error — 'shared has no interior mutability.
                    if mutable && matches!(arg_qual, Some(Type::Qualified(_, OwnerQual::Shared))) {
                        if let ExprKind::Var(vname) = &a.value.kind {
                            self.push_error(a.value.line, a.value.col, format!("cannot pass `{}` ('shared) to `mut Counter&` — 'shared does not support mutable references. Use 'actor (Arc<Mutex<T>>) or 'guard (Arc<RwLock<T>>) instead.", vname));
                        }
                    }
                    match arg_qual {
                        Some(Type::Qualified(_, OwnerQual::Inline)) =>
                            format!("{}{}", ref_prefix, emitted),   // &val (T inline, no deref needed)
                        Some(Type::Qualified(_, OwnerQual::Owned)) =>
                            format!("{}*{}", ref_prefix, emitted),  // &*box_val (Box<T> → T)
                        Some(Type::Qualified(_, OwnerQual::Shared)) =>
                            format!("{}*{}", ref_prefix, emitted), // &*rc (Rc<T>/Arc<T> → T, one deref)
                        Some(Type::Qualified(_, OwnerQual::Actor)) => {
                            // Q5: MutexGuard held across .await — reject the combination.
                            if self.task_fns.contains(fn_name) {
                                self.push_error(a.value.line, a.value.col, format!("cannot pass 'actor argument to `mut Counter&` in async function `{}` — holding a MutexGuard across .await makes the future !Send. Acquire the lock inside the callee body instead.", fn_name));
                            }
                            // Use the raw variable name (not the auto-ref'd form) for lock acquisition,
                            // so the guard lifetime is correct: `let __g = ac.borrow()` not `&ac.borrow()`.
                            let raw = if let ExprKind::Var(vname) = &a.value.kind {
                                escape_rust_keyword(vname)
                            } else {
                                emitted.strip_prefix('&').unwrap_or(&emitted).to_string()
                            };
                            let lock_method = if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                                if mutable { "borrow_mut" } else { "borrow" }
                            } else { "lock" };
                            format!("{{ let __g = {}.{}(); {}*__g }}", raw, lock_method, ref_prefix)
                        }
                        Some(Type::Qualified(_, OwnerQual::Guard)) => {
                            // Q5: RwLockGuard held across .await — same issue.
                            if self.task_fns.contains(fn_name) {
                                self.push_error(a.value.line, a.value.col, format!("cannot pass 'guard argument to `mut Counter&` in async function `{}` — holding an RwLockGuard across .await makes the future !Send. Acquire the lock inside the callee body instead.", fn_name));
                            }
                            let raw = if let ExprKind::Var(vname) = &a.value.kind {
                                escape_rust_keyword(vname)
                            } else {
                                emitted.strip_prefix('&').unwrap_or(&emitted).to_string()
                            };
                            let lock_method = if matches!(self.config.threading, crate::transpiler::ThreadingMode::Single) {
                                if mutable { "borrow_mut" } else { "borrow" }
                            } else if mutable { "write" } else { "read" };
                            format!("{{ let __g = {}.{}(); {}*__g }}", raw, lock_method, ref_prefix)
                        }
                        // Arg is already a borrow (Counter&): pass through without adding another &.
                        Some(Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut)) => {
                            if let ExprKind::Var(vname) = &a.value.kind {
                                escape_rust_keyword(vname)
                            } else {
                                emitted.strip_prefix('&').unwrap_or(&emitted).to_string()
                            }
                        }
                        // Arg is already `&'static T` — pass through without adding another &.
                        // Rust's deref coercion happens to paper over the double-reference in
                        // many concrete-type contexts, but not universally (trait objects,
                        // generics) — see docs/qualifiers.md's `'static` section, and
                        // `introspect_instance_arg_is_already_ref` below for a case where an
                        // identical double-`&` bug was a hard error.
                        Some(Type::Qualified(_, OwnerQual::Static)) => {
                            if let ExprKind::Var(vname) = &a.value.kind {
                                escape_rust_keyword(vname)
                            } else {
                                emitted.strip_prefix('&').unwrap_or(&emitted).to_string()
                            }
                        }
                        // A `mut` borrow must reach the real storage, so it is never cloned.
                        _ => match (!mutable).then(|| self.clone_field_out_of_guard(&a.value, &emitted)).flatten() {
                            Some(released) => released,
                            None => format!("{}{}", ref_prefix, emitted),
                        },
                    }
                // T'static param: the argument must already be a 'static-typed reference —
                // either another 'static-typed binding/param (pass through unchanged, same
                // "already a reference" reasoning as the Borrow/BorrowMut branch above), or
                // a bare reference to a promoted top-level `static NAME: LazyLock<T>` global
                // (its own Rust type is `LazyLock<T>`, not `T` — take a reference and let
                // Rust's deref coercion produce `&'static T` at this exact call site, per
                // docs/qualifiers.md's `'static` section). The checker's
                // `check_static_arg_provenance` (src/checker/mod.rs) enforces the provenance
                // requirement ahead of this point, so a value reaching this branch is already
                // known-'static.
                } else if matches!(param_ty, Some(Type::Qualified(_, OwnerQual::Static))) {
                    // Two distinct Rust shapes share the same Boring-level `'static`
                    // type — see `static_backing_names`'s doc comment. A backing
                    // `static NAME: LazyLock<T>` item needs `&` (a bare value, not yet
                    // a reference); anything else already IS `&'static T` (a parameter,
                    // or a local aliasing an existing 'static value) and passes through
                    // unchanged.
                    let is_backing_static = matches!(&a.value.kind, ExprKind::Var(vname) if self.static_backing_names.contains(vname.as_str()));
                    if is_backing_static {
                        format!("&{}", emitted)
                    } else if let ExprKind::Var(vname) = &a.value.kind {
                        escape_rust_keyword(vname)
                    } else {
                        emitted.strip_prefix('&').unwrap_or(&emitted).to_string()
                    }
                // Qualified smart-pointer params ('shared/'actor/'guard/'weak) are passed by
                // owned value — emit_let_value already handles Rc::clone / Arc::clone.
                // Exception: trait object wrappers (Rc<dyn Trait> / Arc<dyn Trait>) also pass
                // by value (unsized coercion requires an owned value anyway).
                } else if is_auto_ref_param(param_ty) || is_unqualified_actor_source_param(param_ty, &self.actor_source_types) {
                    // Actor/Guard params (explicit or inferred) are declared as `&Arc<Mutex<T>>`.
                    // Pass by reference: strip the auto-added `.clone()` and prepend `&`.
                    let is_actor_or_guard = matches!(param_ty,
                        Some(Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask))
                    ) || is_unqualified_actor_source_param(param_ty, &self.actor_source_types);
                    // `'observed` param — `BoringObserved<V>` is a plain struct, never
                    // itself Rc/Arc-wrapped at the top level (unlike 'actor/'guard
                    // directly, whose OWN value is the Rc/Arc), so none of the
                    // `.clone()`/`Rc::`/`Arc::` stripping below applies — just borrow
                    // the argument expression directly.
                    let is_observed_param = matches!(param_ty, Some(Type::Qualified(_, OwnerQual::Observed)));
                    if is_observed_param {
                        if emitted.starts_with('&') { emitted } else { format!("&{}", emitted) }
                    } else if is_actor_or_guard {
                        if emitted.starts_with('&') {
                            // Already a reference — pass through.
                            emitted
                        } else if let Some(inner) = emitted.strip_prefix("Rc::clone(&").and_then(|s| s.strip_suffix(')'))
                            .or_else(|| emitted.strip_prefix("Arc::clone(&").and_then(|s| s.strip_suffix(')')))
                        {
                            // Rc::clone(&x) / Arc::clone(&x) → &x (borrow without refcount bump).
                            format!("&{}", inner)
                        } else if emitted.starts_with("Arc::") || emitted.starts_with("Rc::") {
                            // Other Rc::/Arc:: expressions (e.g. Rc::new(...)): take a reference.
                            format!("&{}", emitted)
                        } else {
                            let base = emitted.strip_suffix(".clone()").unwrap_or(&emitted);
                            format!("&{}", base)
                        }
                    } else {
                        emitted
                    }
                // var (rebindable) param: out-parameter, pass &mut for all stack/primitive types.
                // 'actor'task/'guard'task (OwnerQual::ActorTask/GuardTask) belong in the same
                // exclusion as their non-task counterparts just above — they're passed by
                // Arc-clone/shared reference (see `is_actor_or_guard` right above this arm),
                // never by `&mut`, so a `var T'actor'task` param must not demand a `var`
                // binding at the call site (this arm previously only excluded `Actor`/`Guard`,
                // wrongly rejecting `let x'actor'task = ...` callers with a bogus "pass `var`
                // instead" diagnostic).
                } else if param_rebindable && !matches!(param_ty,
                    Some(Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::ActorTask
                        | OwnerQual::Guard | OwnerQual::GuardTask | OwnerQual::Weak))
                ) {
                    self.check_out_param_arg(&a.value);
                    // A bare local/param passed directly to a `var` (rebindable) parameter
                    // must be referenced in place — `&mut` must point at the real variable,
                    // not at a temporary. `emitted` may already carry a trailing `.clone()`
                    // here: the struct-value-semantics heuristic in `emit_let.rs`'s
                    // `emit_let_value_fallback` doesn't know this call's parameter is
                    // rebindable (that information only exists here), so for a struct-typed
                    // argument it unconditionally clones. `&mut v.clone()` takes a mutable
                    // reference to that throwaway clone, silently discarding every mutation
                    // the callee makes — the opposite of "var param passes &mut T; changes
                    // are visible at the call site" (see CLAUDE.md). Only strip the clone for
                    // a plain `Var` argument (an existing place) — a computed/temporary
                    // expression still needs whatever `emit_let_value` produced for it.
                    let emitted = Self::borrow_place_arg(&a.value, emitted);
                    format!("&mut {}", emitted)
                } else {
                    emitted
                };
                result.push(emitted);
            } else {
                // No default for a parameter the call does not supply: omit it (rustc then reports
                // the arity mismatch). Never write a placeholder -- a trailing `/* missing arg */`
                // used to compile by luck (`add(10, )`) when a nested `def` shadowed a global one
                // whose signature has more parameters.
                if let Some(d) = defaults.get(i).and_then(|d| d.clone()) {
                    // A borrowed parameter (`&T`) takes the default by reference too.
                    let borrowed = matches!(sig.get(i), Some(Type::Qualified(_, OwnerQual::Borrow)));
                    result.push(if borrowed && !d.starts_with('&') { format!("&{}", d) } else { d });
                }
            }
            i += 1;
        }
        result
    }

    /// Rust two-phase borrows do not apply to a plain `&mut place` argument, so a call that lends a
    /// place (`&mut v` / `&mut *v` / `&mut self.f`) to a `mut` parameter while another argument
    /// reads that same place (`Holder { xs: v.clone() }`) is rejected by rustc (E0502). Boring's
    /// value semantics say the by-value read sees the content *before* the call, so every
    /// by-value argument is evaluated first into a temporary (`let __arg1 = ..;`, left to right) and
    /// the call uses the temporaries. Returns the `let` prelude (empty when no argument conflicts —
    /// the common case, which leaves the emitted call untouched); `args` is rewritten in place.
    pub(crate) fn hoist_lent_conflicts(args: &mut [String]) -> String {
        Self::release_guard_temps(args);
        let lent: Vec<String> = args.iter()
            .filter_map(|a| a.strip_prefix("&mut ").map(|p| p.trim_start_matches('*').trim().to_string()))
            .collect();
        if lent.is_empty() { return String::new(); }
        let conflicts = args.iter().any(|a| !a.starts_with("&mut ")
            && lent.iter().any(|place| Self::mentions_place(a, place)));
        if !conflicts { return String::new(); }
        Self::hoist_args(args)
    }

    /// `hoist_lent_conflicts` for a method call whose *receiver* is locked (`x.lock().unwrap().m(..)`,
    /// `x.borrow_mut().m(..)`, `self.f.lock()..m(..)`): the receiver's guard is taken before the
    /// arguments are evaluated and lives through the whole call, so an argument that itself locks
    /// the same value (`x.bump(x.hits)`) self-deadlocks even once `release_guard_temps` has scoped
    /// its own guard. When any argument takes a lock, every hoistable argument is therefore
    /// evaluated into a `let __argN` temporary, left to right, *before* the receiver is locked.
    pub(crate) fn hoist_lent_conflicts_locked(args: &mut [String]) -> String {
        for a in args.iter_mut() {
            if let Some(owned) = Self::own_borrow_into_guard(a) { *a = owned; }
        }
        Self::release_guard_temps(args);
        if args.iter().any(|a| Self::is_guard_released_block(a)) {
            return Self::hoist_args(args);
        }
        Self::hoist_lent_conflicts(args)
    }

    /// `&x.lock().unwrap().field` passed to a *locked-receiver* call (universal borrow inference makes
    /// by-value struct/collection parameters `&T`): the reference points into a second guard of the
    /// same non-reentrant lock the receiver already holds -> self-deadlock. Snapshot the place
    /// instead (`&{ let __a = x.lock().unwrap().field.clone(); __a }`): the guard is dropped at the
    /// inner `;`, and the temporary lives to the end of the call statement. Only plain field paths
    /// (no calls besides the lock accessors) are rewritten.
    fn own_borrow_into_guard(a: &str) -> Option<String> {
        let rest = a.strip_prefix('&')?;
        if rest.starts_with("mut ") || rest.starts_with('{') || rest.starts_with("Arc::clone(") || rest.starts_with("Rc::clone(") { return None; }
        if !Self::LOCK_TOKENS.iter().any(|t| rest.contains(t)) { return None; }
        let mut plain = rest.to_string();
        for t in [".lock().unwrap()", ".read().unwrap()", ".write().unwrap()", ".borrow_mut()", ".borrow()"] {
            plain = plain.replace(t, "");
        }
        if plain.contains('(') || plain.contains('[') || plain.contains(' ') { return None; }
        Some(format!("&{{ let __a = {}.clone(); __a }}", rest))
    }

    /// Evaluate every by-value argument into a `let __argN` temporary (left to right) and replace
    /// it by the temporary; `&mut ..` lends and closures stay inline. Returns the `let` prelude.
    fn hoist_args(args: &mut [String]) -> String {
        let mut prelude = String::new();
        for (i, a) in args.iter_mut().enumerate() {
            let is_closure = a.starts_with('|') || a.starts_with("move |");
            if a.starts_with("&mut ") || is_closure || Self::is_ref_into_guard(a) { continue; }
            let tmp = format!("__arg{}", i);
            prelude.push_str(&format!("let {} = {}; ", tmp, a));
            *a = tmp;
        }
        prelude
    }

    /// `({ let __a = <read>; __a })` / `({ let __a = <read>; __a }).clone()` (one parenthesised block
    /// spanning the whole argument) -> `{ let __a = <read>; __a }`.
    fn unwrap_scoped_read(a: &str) -> Option<String> {
        if !a.starts_with("({ let __a = ") { return None; }
        let mut depth = 0i32;
        let mut end = None;
        for (i, c) in a.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => { depth -= 1; if depth == 0 { end = Some(i); break; } }
                _ => {}
            }
        }
        let end = end?;
        let tail = &a[end + 1..];
        if !(tail.is_empty() || tail == ".clone()") || !a[..end].ends_with("; __a }") { return None; }
        Some(a[1..end].to_string())
    }

    /// An argument `release_guard_temps` wrapped: `{ let __a = ..; __a }` / `&{ let __a = ..; __a }`.
    fn is_guard_released_block(a: &str) -> bool {
        a.trim_start_matches('&').starts_with("{ let __a = ")
    }

    /// `&x.lock().unwrap().field` — a borrow *into* a guard temporary. Hoisting it into a `let`
    /// would drop the guard while the reference is still used (E0716), so it stays inline.
    fn is_ref_into_guard(a: &str) -> bool {
        a.starts_with('&') && !Self::is_guard_released_block(a) && Self::LOCK_TOKENS.iter().any(|t| a.contains(t))
    }

    /// Emitted-Rust spellings of "takes a lock / `RefCell` borrow" — a guard temporary follows.
    const LOCK_TOKENS: [&'static str; 5] = [".lock()", ".read()", ".write()", ".borrow()", ".borrow_mut()"];

    /// An argument that reads a field of an `'actor` / `'guard` / `'observed` value is emitted as
    /// `x.lock().unwrap().field` (or `Arc::clone(&x.lock().unwrap().field)`). The `MutexGuard` is a
    /// temporary of the *enclosing call statement*, so it stays alive until the whole call returns —
    /// and a callee that locks the same value again (`helper(x, 1, x.field)` where `helper` takes
    /// `x`) self-deadlocks on the non-reentrant `std::sync::Mutex`: no panic, 0% CPU, forever
    /// (`RefCell::borrow_mut` panics instead in single-threaded builds). Wrap such an argument in
    /// `{ let __a = <expr>; __a }`: the guard is a temporary of the inner `let`, dropped at its `;`,
    /// before the call is made — evaluation order is untouched, no hoisting needed.
    ///
    /// Only owned-valued shapes are wrapped: a `&Arc::clone(..)` / `&Rc::clone(..)` keeps its
    /// leading `&` outside the block, a closure, a `&mut ..` lend and any other `&..` (a reference
    /// into the guard, which a block would leave dangling) are left alone.
    pub(crate) fn release_guard_temps(args: &mut [String]) {
        for a in args.iter_mut() {
            if a.starts_with('|') || a.starts_with("move |") || a.starts_with("&mut ") { continue; }
            // An argument already scoped by `scoped_guard_read` (`({ let __a = ..; __a })`, possibly
            // with a redundant `.clone()` of a Copy value) is normalised to the single block form.
            if let Some(block) = Self::unwrap_scoped_read(a) { *a = block; continue; }
            let (prefix, core) = match a.strip_prefix('&') {
                Some(rest) if rest.starts_with("Arc::clone(") || rest.starts_with("Rc::clone(") => ("&", rest),
                Some(_) => continue,
                None => ("", a.as_str()),
            };
            if core.starts_with('{') || !Self::LOCK_TOKENS.iter().any(|t| core.contains(t)) { continue; }
            *a = format!("{}{{ let __a = {}; __a }}", prefix, core);
        }
    }

    /// True when `ty` (transitively, through user structs' fields) holds a trait object
    /// (`Box<dyn Trait>`): such a type cannot be `Clone`/`PartialEq`, and is `Debug` only if
    /// the trait requires it. `debug_only` asks the `Debug` question alone.
    pub(crate) fn type_holds_dyn(&self, ty: &Type, debug_only: bool, visiting: &mut Vec<String>) -> bool {
        match ty {
            Type::Mut(i) | Type::Optional(i) | Type::Array(i) | Type::ArrayN(i, _) | Type::Set(i) => {
                self.type_holds_dyn(i, debug_only, visiting)
            }
            Type::Dict(k, v) => self.type_holds_dyn(k, debug_only, visiting) || self.type_holds_dyn(v, debug_only, visiting),
            Type::Tuple(es) => es.iter().any(|e| self.type_holds_dyn(e, debug_only, visiting)),
            Type::Qualified(i, OwnerQual::Owned | OwnerQual::Inline) => self.type_holds_dyn(i, debug_only, visiting),
            Type::Named(n) => {
                if self.trait_method_names.contains_key(n.as_str()) {
                    return !debug_only || !self.trait_requires_debug(n.as_str());
                }
                self.struct_holds_dyn(n, debug_only, visiting)
            }
            // A one-uppercase-letter struct name (`struct M`) parses its uses as `TypeParam`.
            Type::TypeParam(n) if self.struct_fields.contains_key(n.as_str()) => {
                self.struct_holds_dyn(n, debug_only, visiting)
            }
            _ => false,
        }
    }

    /// True when `ty` (transitively, through user structs' fields) holds a *shared* trait object
    /// (`Arc<dyn Trait>`, see `share_dyn_traits.rs`): always `Clone`, but never `PartialEq`, and
    /// `Debug` only if the trait requires it (`debug_only` asks the `Debug` question alone).
    pub(crate) fn type_holds_shared_dyn(&self, ty: &Type, debug_only: bool, visiting: &mut Vec<String>) -> bool {
        match ty {
            Type::Mut(i) | Type::Optional(i) | Type::Array(i) | Type::ArrayN(i, _) | Type::Set(i) => {
                self.type_holds_shared_dyn(i, debug_only, visiting)
            }
            Type::Dict(k, v) => self.type_holds_shared_dyn(k, debug_only, visiting) || self.type_holds_shared_dyn(v, debug_only, visiting),
            Type::Tuple(es) => es.iter().any(|e| self.type_holds_shared_dyn(e, debug_only, visiting)),
            Type::Qualified(i, OwnerQual::Shared) => match i.as_ref() {
                Type::Named(n) if self.trait_method_names.contains_key(n.as_str()) => {
                    !debug_only || !self.trait_requires_debug(n.as_str())
                }
                other => self.type_holds_shared_dyn(other, debug_only, visiting),
            },
            Type::Qualified(i, OwnerQual::Owned | OwnerQual::Inline) => self.type_holds_shared_dyn(i, debug_only, visiting),
            Type::Named(n) | Type::TypeParam(n) if !self.trait_method_names.contains_key(n.as_str()) => {
                if visiting.iter().any(|v| v == n) { return false; }
                let Some(fields) = self.struct_fields.get(n.as_str()) else { return false };
                visiting.push(n.clone());
                let r = fields.iter().any(|(_, t)| self.type_holds_shared_dyn(t, debug_only, visiting));
                visiting.pop();
                r
            }
            _ => false,
        }
    }

    /// `return x` / tail `x` where `x` is a borrow of a non-`Clone` trait-object-holding value
    /// (a `T&` param, or an `if let` binding matched by borrow) in a function whose return type
    /// itself holds a bare trait object (`Box<dyn Trait>`): Rust can neither clone nor move it
    /// out of the borrow, so say so here instead of emitting `E0308`.
    pub(crate) fn check_dyn_borrow_escape(&self, e: &Expr) {
        let Some(ret) = &self.fn_return_ty else { return };
        if !self.type_holds_dyn(ret, false, &mut vec![]) { return; }
        let ExprKind::Var(v) = &e.kind else { return };
        if !self.dyn_borrowed_vars.borrow().contains(v.as_str()) { return; }
        self.push_error(e.line, e.col, format!(
            "cannot return `{v}`: it is borrowed from a value holding a trait object (`Box<dyn Trait>`), \
             which can be neither cloned nor moved out of the borrow. Make the trait all-`req` (it is then \
             shared automatically), or declare the field/return type `Trait'shared`, or return a plain \
             value derived from it instead"));
    }

    pub(crate) fn struct_holds_dyn(&self, name: &str, debug_only: bool, visiting: &mut Vec<String>) -> bool {
        if visiting.iter().any(|v| v == name) { return false; }
        let Some(fields) = self.struct_fields.get(name) else { return false };
        visiting.push(name.to_string());
        let r = fields.iter().any(|(_, t)| self.type_holds_dyn(t, debug_only, visiting));
        visiting.pop();
        r
    }

    /// Whether a value of Boring type `ty` is *positively known* to implement Rust `Clone` in the
    /// generated code. Stricter than `field_read_needs_clone`, which only asks "is a by-value read
    /// of this a non-`Copy` value type" and so says yes to every `[T]` whatever `T` is: a
    /// `[Box<dyn Trait>]` field is not `Clone`, and `.clone()` on it would not compile. Anything
    /// not provable — a trait object, closure, channel, type parameter, external/unknown type,
    /// a struct that does not derive `Clone` — answers `false`.
    pub(crate) fn type_is_known_clone(&self, ty: &Type) -> bool {
        match ty {
            Type::Mut(inner) | Type::Optional(inner) | Type::Array(inner) | Type::ArrayN(inner, _)
                | Type::Set(inner) => self.type_is_known_clone(inner),
            Type::Dict(k, v) => self.type_is_known_clone(k) && self.type_is_known_clone(v),
            Type::Tuple(elems) => elems.iter().all(|e| self.type_is_known_clone(e)),
            // `Rc<T>` / `Arc<T>` (and the lock wrappers around them) are `Clone` whatever `T` is.
            Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::ActorTask
                | OwnerQual::Guard | OwnerQual::GuardTask) => true,
            // `Box<T>` is `Clone` exactly when `T` is.
            Type::Qualified(inner, OwnerQual::Owned | OwnerQual::Inline) => self.type_is_known_clone(inner),
            Type::Named(n) | Type::TypeParam(n)
                if !matches!(ty, Type::TypeParam(_))
                    || self.struct_fields.contains_key(n.as_str()) || self.all_enum_types.contains(n.as_str()) => {
                if self.trait_method_names.contains_key(n.as_str()) { return false; }
                if Self::is_copy_type(ty) || n == "string" { return true; }
                (self.struct_derives_clone.contains(n.as_str()) && !self.struct_holds_dyn(n, false, &mut vec![])) || self.all_enum_types.contains(n.as_str())
            }
            Type::Str => true,
            Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64 | Type::Bool
                | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128 => true,
            _ => false,
        }
    }

    /// Declared type of the field read `arg` (`x.field`). `resolve_expr_type` alone misses a
    /// receiver whose own type is ownership-qualified (an explicit `Interp'actor interp` parameter
    /// has no `var_struct_types` entry), so fall back to peeling the receiver's qualifiers.
    pub(crate) fn guarded_field_type(&self, arg: &Expr) -> Option<Type> {
        if let Some(t) = self.resolve_expr_type(arg) { return Some(t); }
        let ExprKind::Field(obj, field) = &arg.kind else { return None };
        let owner = qualified_named_type_name(&self.resolve_expr_type(obj)?)?;
        self.struct_fields.get(owner.as_str())?
            .iter().find(|(fname, _)| fname == field)
            .map(|(_, fty)| fty.clone())
    }

    /// A `[T]` / `{K=V}` / `{T}` field of an `'actor` / `'guard` value passed to a by-reference
    /// (`T&`) parameter is emitted `&x.lock().unwrap().field`: a borrow *into* the lock guard,
    /// which — being a temporary of the enclosing call statement — lives for the whole call, so a
    /// callee that locks `x` again self-deadlocks (`release_guard_temps` cannot scope it: moving
    /// out of a guard does not compile). When the field's type is positively known to be `Clone`
    /// (`type_is_known_clone`) the value is cloned out of the guard inside its own block
    /// instead — `&{ let __a = x.lock().unwrap().field.clone(); __a }` — so the guard is dropped
    /// at the inner `;`, before the call. This is the same clone a by-value read of the field
    /// makes (Boring value semantics), only taken one step earlier. `None` — keep the borrow —
    /// when the argument takes no lock, is not a field read, or its type is not provably `Clone`.
    pub(crate) fn clone_field_out_of_guard(&self, arg: &Expr, emitted: &str) -> Option<String> {
        if !matches!(arg.kind, ExprKind::Field(..)) || emitted.starts_with('&') { return None; }
        if !Self::LOCK_TOKENS.iter().any(|t| emitted.contains(t)) { return None; }
        let ty = self.guarded_field_type(arg)?;
        if !self.type_is_known_clone(&ty) { return None; }
        let owned = emitted.strip_suffix(".clone()").unwrap_or(emitted);
        Some(format!("&{{ let __a = {}.clone(); __a }}", owned))
    }

    /// `call` preceded by the `hoist_lent_conflicts` prelude, as a single expression.
    /// A `req` (read-only) call made through a lock handle (`e.get()` with `e` an `'actor`/`'guard`
    /// local, field or element): the guard is a temporary of the *enclosing statement*, so two such
    /// calls in one expression on the same lock (`print "{e.get()} {arr[0].get()}"` with `e` aliasing
    /// `arr[0]`, `a.get() + b.get()`, `f(a.get(), b.get())`) hold it while taking it again — a
    /// deadlock with `std::sync::Mutex`, a `BorrowMutError` panic with `RefCell`. The call returns an
    /// owned value, so read it into a block: the guard drops right after the call.
    fn scope_req_lock_call(&self, obj: &Expr, method: &str, call: String) -> String {
        if call.starts_with('{') || call.starts_with("({") || call.contains(".await") { return call; }
        if !Self::LOCK_TOKENS.iter().any(|t| call.contains(t)) { return call; }
        let struct_name = self.resolve_expr_struct_type(obj)
            .or_else(|| if let ExprKind::Var(v) = &obj.kind { Some(self.resolve_receiver_type_name(v.as_str())) } else { None })
            .filter(|n| !n.is_empty());
        let is_req = match struct_name {
            Some(n) => self.struct_req_methods.contains(&format!("{}::{}", n, method)),
            // Receiver type unknown (an inferred alias `mut e = arr[0]`): decide by method name —
            // every struct declaring `method` must declare it `req`, otherwise leave the call alone.
            None => {
                let owners: Vec<&String> = self.struct_method_names.iter()
                    .filter(|(_, ms)| ms.contains(method)).map(|(n, _)| n).collect();
                !owners.is_empty() && owners.iter().all(|n| self.struct_req_methods.contains(&format!("{}::{}", n, method)))
            }
        };
        if !is_req { return call; }
        format!("({{ let __r = {}; __r }})", call)
    }

    /// A `req` call through a std (`'actor`) lock inside an async fn: the guard is a temporary that
    /// would live to the end of the enclosing statement, so a later `.await` in the same expression
    /// (`s.stats.get() + s.jobs.get()` with `jobs` a `'task` tokio lock) holds it across the await and
    /// the future is no longer `Send`. Read into a block so the guard drops right after the call.
    fn scope_std_lock_read(&self, struct_name: Option<&str>, method: &str, call: String) -> String {
        let is_req = struct_name.is_some_and(|n| self.struct_req_methods.contains(&format!("{}::{}", n, method)));
        if is_req && self.in_async && matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi) {
            format!("{{ let __r = {}; __r }}", call)
        } else { call }
    }

    pub(crate) fn with_hoisted_args(prelude: &str, call: String) -> String {
        if prelude.is_empty() { call } else { format!("({{ {}{} }})", prelude, call) }
    }

    /// Does the emitted Rust `code` mention `place` (a local or a `self.field` path) as a whole
    /// path — not as a suffix of a longer identifier or of another receiver (`h.v`)?
    fn mentions_place(code: &str, place: &str) -> bool {
        let is_ident = |c: char| c.is_alphanumeric() || c == '_';
        let mut from = 0;
        while let Some(pos) = code[from..].find(place) {
            let start = from + pos;
            let end = start + place.len();
            let before_ok = code[..start].chars().next_back().is_none_or(|c| !is_ident(c) && c != '.');
            let after_ok = code[end..].chars().next().is_none_or(|c| !is_ident(c));
            if before_ok && after_ok { return true; }
            from = start + 1;
            while !code.is_char_boundary(from) { from += 1; }
        }
        false
    }

    /// `let`/`mut` diagnostics for a bare local passed to a `var` (rebindable) out-parameter.
    /// Shared by free-function calls (`emit_args_coerced`) and user-struct method calls.
    fn check_out_param_arg(&self, arg: &Expr) {
        if let ExprKind::Var(vname) = &arg.kind {
            if self.immutable_local_vars.contains(vname.as_str()) {
                self.push_error(arg.line, arg.col, format!(
                    "cannot pass `{}` to a `var` out-parameter — `{}` is immutable (`let` binding). Use `var` instead.",
                    vname, vname
                ));
            } else if self.mut_local_vars.contains(vname.as_str()) {
                self.push_error(arg.line, arg.col, format!(
                    "cannot pass `{}` to a `var` out-parameter — `{}` is `mut` (non-rebindable). Use `var` instead.",
                    vname, vname
                ));
            }
        }
    }

    /// Strip the trailing `.clone()` the by-value heuristics add to an argument that is an
    /// existing place (a plain local/param, or a field), so `&mut <place>` points at the
    /// real storage rather than at a throwaway clone. A computed/temporary expression keeps
    /// whatever it was emitted as.
    fn borrow_place_arg(arg: &Expr, emitted: String) -> String {
        if matches!(&arg.kind, ExprKind::Var(_) | ExprKind::Field(..)) {
            // Managed mode wraps an `'owned` struct value as `RefCell::new(x.borrow().clone())`:
            // the place to lend is `x` itself (a `&mut RefCell<T>` already, for a lent parameter).
            if let Some(place) = emitted.strip_prefix("RefCell::new(").and_then(|s| s.strip_suffix(".borrow().clone())")) {
                return place.to_owned();
            }
            if let Some(place) = emitted.strip_prefix("Arc::new(std::sync::Mutex::new(").and_then(|s| s.strip_suffix(".lock().unwrap().clone()))")) {
                return place.to_owned();
            }
            emitted.strip_suffix(".clone()").map(str::to_owned).unwrap_or(emitted)
        } else {
            emitted
        }
    }

    /// Whether any user struct/enum declares a method named `method` (`Type::method` key in
    /// `struct_method_overload_decls`). Lets a call on a receiver of unresolved type keep the
    /// declared (camelCase) emitted name instead of the external camel→snake fallback.
    fn user_type_declares_method(&self, method: &str) -> bool {
        let suffix = format!("::{}", method);
        self.struct_method_overload_decls.keys().any(|k| k.ends_with(&suffix))
    }

    /// `user_type_declares_method`, restricted to receivers that are a call result or a plain
    /// variable of unresolved type — a field/index receiver is typically a builtin collection
    /// (`self.items.isEmpty()`) whose camel→snake builtin mapping must stay.
    fn unresolved_user_method_call(&self, obj: &Expr, method: &str) -> bool {
        matches!(&obj.kind, ExprKind::Call(..) | ExprKind::MethodCall(..) | ExprKind::Var(_))
            && self.resolve_expr_type(obj).is_none()
            && self.user_type_declares_method(method)
    }

    /// The declared parameters of `method` on the trait that `obj`'s static type names, if `obj`
    /// is a bare trait-typed local/parameter/field (dynamic dispatch). `None` for anything else.
    ///
    /// Also covers a receiver whose static type is a generic type parameter of the enclosing
    /// function bounded by a trait (`def f<T as Poker>(mut T p)`): the bound trait declaring
    /// `method` is the contract the call is checked against.
    fn receiver_trait_method_params(&self, obj: &Expr, method: &str) -> Option<&Vec<Param>> {
        let ty_name = self.resolve_expr_type(obj).as_ref().and_then(receiver_type_name)
            .or_else(|| self.resolve_expr_struct_type(obj))?;
        if !self.trait_method_names.contains_key(ty_name.as_str()) {
            // A struct/enum receiver calling a trait *default* method it does not declare:
            // the trait's own parameter list is the signature (a unique declaring trait).
            if self.struct_fields.contains_key(ty_name.as_str())
                && !self.struct_method_overload_decls.contains_key(&format!("{}::{}", ty_name, method))
            {
                let mut found = self.trait_method_names.iter()
                    .filter(|(_, ms)| ms.contains(method))
                    .filter_map(|(t, _)| self.trait_method_params.get(&format!("{}::{}", t, method)));
                if let (Some(p), None) = (found.next(), found.next()) { return Some(p); }
            }
            if !self.current_fn_type_params.contains(ty_name.as_str()) { return None; }
            return self.current_fn_type_bounds.iter()
                .filter(|(tp, _)| *tp == ty_name)
                .find_map(|(_, bound)| self.trait_method_params.get(&format!("{}::{}", bound, method)));
        }
        self.trait_method_params.get(&format!("{}::{}", ty_name, method))
    }

    /// A call whose receiver type is unknowable (`resolve_expr_type` finds nothing: an untyped
    /// closure parameter or local, the result of a call/method with no declared return type, an
    /// element of a collection of unknown type) cannot lend a `mut` argument — the callee's
    /// signature, which the call site must mirror (`&mut T`, never a by-value clone), is the very
    /// thing the missing type would select. When some user type/trait declares `method` with a
    /// lent `mut` parameter at the position of a passed argument, say so in Boring terms instead of
    /// emitting a by-value argument that rustc rejects (E0308) — or that would silently drop the
    /// callee's writes. Receivers that are provably builtin collections/strings and the builtin
    /// mutating-method names (`MUTATING_COLLECTION_METHODS`) are never second-guessed.
    fn check_unresolved_receiver_lent_args(&self, obj: &Expr, method: &str, args: &[Arg]) {
        if args.is_empty()
            || MUTATING_COLLECTION_METHODS.contains(&method)
            || Self::ELEMENT_CLOSURE_METHODS.contains(&method)
        { return; }
        let recv_name = match &obj.kind {
            ExprKind::Var(v) => {
                // A path (`mem.swap(..)`, an uppercase type name) or a non-local name is not an
                // instance value of unknown type; an implicit-self field was resolved above.
                if !self.known_local_vars.contains(v.as_str()) { return; }
                format!("`{}`", v)
            }
            ExprKind::Call(..) | ExprKind::MethodCall(..) | ExprKind::Index(..) | ExprKind::Field(..) => {
                "this expression".to_string()
            }
            _ => return,
        };
        if self.resolve_expr_type(obj).is_some() || self.expr_is_dict(obj) || self.expr_is_set(obj) { return; }
        let suffix = format!("::{}", method);
        let mut lent_at: Vec<bool> = Vec::new();
        let mut note = |flags: Vec<bool>| {
            if lent_at.len() < flags.len() { lent_at.resize(flags.len(), false); }
            for (i, f) in flags.into_iter().enumerate() { lent_at[i] |= f; }
        };
        for (key, decls) in &self.struct_method_overload_decls {
            if key.ends_with(&suffix) {
                for d in decls { note(d.params.iter().map(|p| self.is_lent_param(p, true)).collect()); }
            }
        }
        for (key, params) in &self.trait_method_params {
            if key.ends_with(&suffix) { note(params.iter().map(|p| self.is_lent_param(p, true)).collect()); }
        }
        if let Some(a) = args.iter().enumerate().find(|(i, _)| lent_at.get(*i).copied().unwrap_or(false)).map(|(_, a)| a) {
            let arg_name = match &a.value.kind { ExprKind::Var(v) => format!("`{}`", v), _ => "this argument".to_string() };
            self.push_error(obj.line, obj.col, format!(
                "cannot lend {} to the `mut` parameter of `.{}()`: the type of {} is not known here, so the method (and which of its parameters are `mut`) can't be resolved; declare its type (`<Type> name` for a local or a closure parameter, or a return type on the function that produces it)",
                arg_name, method, recv_name
            ));
        }
    }

    /// The lent-`mut` flags (`is_lent_param`) of each parameter of `type_name::method`: read
    /// from the struct/enum method's own decl, or — for a trait name — the trait's declaration.
    /// `None` when the type/method is unknown or the method is overloaded (its by-arity decl is
    /// picked by `emit_method_call_fallback`, which this flag lookup doesn't redo).
    fn lent_param_flags(&self, type_name: &str, method: &str) -> Option<Vec<bool>> {
        let key = format!("{}::{}", type_name, method);
        if let Some(params) = self.trait_method_params.get(&key) {
            return Some(params.iter().map(|p| self.is_lent_param(p, true)).collect());
        }
        if self.overloaded_method_keys.contains(&key) { return None; }
        let decl = self.struct_method_overload_decls.get(&key)?.first()?;
        Some(decl.params.iter().map(|p| self.is_lent_param(p, true)).collect())
    }

    /// Arguments of a call to the user-type method `struct_name::method` that is reached
    /// through a lock/guard wrapper (`'actor`/`'guard`/`'observed` locals and fields — the
    /// dedicated dispatchers that don't go through `emit_method_call_fallback`): each lent `mut`
    /// parameter gets `&mut <place>` (`emit_lent_arg`), every other argument the by-value
    /// `emit_expr_owned` those dispatchers always used.
    fn emit_user_method_args(&self, struct_name: Option<&str>, method: &str, args: &[Arg]) -> Vec<String> {
        let flags = struct_name.and_then(|t| self.lent_param_flags(t, method)).unwrap_or_default();
        // `Trait&` parameters, explicit or inferred (`infer_trait_borrow.rs`).
        let decl_params = struct_name.and_then(|t| {
            let key = format!("{}::{}", t, method);
            if self.overloaded_method_keys.contains(&key) { return None; }
            self.struct_method_overload_decls.get(&key)?.first().map(|d| d.params.clone())
        });
        args.iter().enumerate().map(|(i, a)| {
            if flags.get(i).copied().unwrap_or(false) { return self.emit_lent_arg(&a.value); }
            let ty = struct_name.and_then(|t| self.inferred_method_param_type(t, method, i))
                .or_else(|| decl_params.as_ref().and_then(|ps| ps.get(i)).and_then(|p| p.ty.as_ref()));
            if let Some(Type::Qualified(inner, q @ (OwnerQual::Borrow | OwnerQual::BorrowMut))) = ty {
                if let Some(s) = self.emit_borrow_arg_any(inner, matches!(q, OwnerQual::BorrowMut), &a.value) {
                    return s;
                }
            }
            self.emit_expr_owned(&a.value)
        }).collect()
    }

    /// One argument for an explicit `T&` / `mut T&` parameter of a method, whatever `T` is:
    /// a trait (`&dyn Trait`, see `emit_trait_borrow_arg`), or a struct/enum/collection
    /// (`&T`). `None` for the shapes this does not handle (a `str` borrow, an alias to a
    /// smart pointer, an `'actor`/`'guard` argument that needs its lock held) — the caller
    /// then keeps its by-value emission.
    fn emit_borrow_arg_any(&self, inner: &Type, mutable: bool, arg: &Expr) -> Option<String> {
        // A `'kernel'global`/`'kernel'unified` array is a plain host `Vec<T>` here: borrow it as one.
        let mut inner = inner;
        loop {
            match inner {
                Type::Mut(t) => inner = t,
                Type::Qualified(t, OwnerQual::GpuGlobal | OwnerQual::GpuUnified) => inner = t,
                _ => break,
            }
        }
        match inner {
            Type::Named(n) if self.trait_method_names.contains_key(n.as_str()) => {
                if mutable {
                    if let ExprKind::Var(v) = &arg.kind {
                        if self.immutable_local_vars.contains(v.as_str()) {
                            self.push_error(arg.line, arg.col, format!(
                                "cannot pass `{}` to a `mut` parameter — `{}` is immutable (`let` binding). Use `var` or `mut` instead.", v, v));
                        }
                    }
                }
                Some(self.emit_trait_borrow_arg(n, mutable, arg))
            }
            Type::Named(n) if n == "str" || n == "String"
                || self.non_fn_type_aliases.contains_key(n.as_str()) => None,
            Type::Named(_) | Type::Array(_) | Type::ArrayN(..) | Type::ArrayNExpr(..) | Type::LabeledArray(..) | Type::Dict(..) | Type::Set(_) =>
                self.emit_plain_borrow_arg(mutable, arg),
            _ => None,
        }
    }

    /// `&place` / `&mut place` for a borrowed non-trait argument: a place is borrowed in place
    /// (never cloned), a parameter that already is a reference is reborrowed or passed through,
    /// and an `'owned`/`'shared` binding is borrowed through its pointer.
    fn emit_plain_borrow_arg(&self, mutable: bool, arg: &Expr) -> Option<String> {
        let r = if mutable { "&mut " } else { "&" };
        if !mutable {
            if let Some(materialized) = self.try_materialize_resident_expr(arg) {
                return Some(format!("&({})", materialized));
            }
        }
        let ExprKind::Var(v) = &arg.kind else {
            return Some(format!("{}{}", r, self.emit_expr(arg)));
        };
        let decl = self.fn_current_params.get(v.as_str()).or_else(|| self.local_type(v.as_str()))
            .map(Type::without_mut);
        let inferred = self.inferred_qualifiers.get(v.as_str());
        let is_ref_mut = matches!(decl, Some(Type::Qualified(_, OwnerQual::BorrowMut)))
            || matches!(inferred, Some(OwnerQual::BorrowMut))
            || self.var_primitive_params.contains(v.as_str());
        let is_ref = matches!(decl, Some(Type::Qualified(_, OwnerQual::Borrow)))
            || matches!(inferred, Some(OwnerQual::Borrow));
        if is_ref_mut {
            return Some(if mutable { format!("&mut *{}", v) } else { format!("&*{}", v) });
        }
        if is_ref {
            if mutable {
                self.push_error(arg.line, arg.col, format!(
                    "cannot pass `{}` (an immutable borrow) to a `mut` borrowed parameter", v));
            }
            return Some(v.clone());
        }
        if matches!(decl, Some(Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask
            | OwnerQual::Guard | OwnerQual::GuardTask | OwnerQual::Weak | OwnerQual::Observed))) {
            return None;
        }
        // An implicit-self field (`self.v` written bare inside a method).
        let is_self_field = !self.known_local_vars.contains(v.as_str())
            && self.self_type.as_deref()
                .and_then(|t| self.struct_fields.get(t))
                .is_some_and(|fs| fs.iter().any(|(f, _)| f == v));
        if is_self_field { return Some(format!("{}self.{}", r, v)); }
        if mutable && self.immutable_local_vars.contains(v.as_str()) {
            self.push_error(arg.line, arg.col, format!(
                "cannot pass `{}` to a `mut` parameter — `{}` is immutable (`let` binding). Use `var` or `mut` instead.", v, v));
        }
        if matches!(decl, Some(Type::Qualified(_, OwnerQual::Owned | OwnerQual::Shared))) {
            return Some(format!("{}*{}", r, v));
        }
        Some(format!("{}{}", r, v))
    }

    /// One argument for a `Trait&` / `mut Trait&` parameter (`&dyn Trait` / `&mut dyn Trait`).
    /// `&box` does not coerce to `&dyn Trait` (rustc unsizes the `Box` itself), so a
    /// trait-typed place is reborrowed through its box (`&*b`); an already-borrowed param is
    /// passed through; anything else (a fresh value, a concrete-typed local) unsizes directly.
    fn emit_trait_borrow_arg(&self, trait_name: &str, mutable: bool, arg: &Expr) -> String {
        let r = if mutable { "&mut " } else { "&" };
        // A bare trait is `Box<dyn Trait>`; a shared trait object (`share_dyn_traits.rs`) is
        // `Arc<dyn Trait>`. Both reborrow as `&dyn Trait` with a single `*`.
        let is_trait = |t: &Type| match t.without_mut() {
            Type::Named(n) => n == trait_name,
            Type::Qualified(i, OwnerQual::Shared) => matches!(i.as_ref(), Type::Named(n) if n == trait_name),
            _ => false,
        };
        let is_dyn_ref = |t: &Type| matches!(t.without_mut(), Type::Qualified(inner, OwnerQual::Borrow | OwnerQual::BorrowMut)
            if matches!(inner.as_ref(), Type::Named(n) if n == trait_name));
        match &arg.kind {
            ExprKind::Var(v) if !mutable && self.boxed_trait_ref_vars.contains(v.as_str())
                && !self.fn_current_params.contains_key(v.as_str())
                && !self.has_local_type(v.as_str()) => format!("&**{}", v),
            ExprKind::Var(v) => {
                let ty = self.fn_current_params.get(v.as_str()).or_else(|| self.local_type(v.as_str()));
                match ty {
                    Some(t) if is_dyn_ref(t) => {
                        if mutable { format!("&mut *{}", v) } else { self.emit_expr(arg) }
                    }
                    Some(t) if is_trait(t) => format!("{}*{}", r, self.emit_expr(arg)),
                    // Implicit-self field (`self.b` written as bare `b`) of trait type.
                    None if !self.known_local_vars.contains(v.as_str()) => {
                        let fty = self.self_type.as_deref()
                            .and_then(|s| self.struct_fields.get(s))
                            .and_then(|fs| fs.iter().find(|(f, _)| f == v))
                            .map(|(_, t)| t);
                        if fty.map(is_trait).unwrap_or(false) {
                            format!("{}*self.{}", r, v)
                        } else {
                            format!("{}{}", r, self.emit_expr(arg))
                        }
                    }
                    _ => format!("{}{}", r, self.emit_expr(arg)),
                }
            }
            // A call to a function declared to return this trait yields a `Box<dyn Trait>`.
            ExprKind::Call(callee, _) if matches!(&callee.kind, ExprKind::Var(f)
                if self.fn_return_types.get(f.as_str()).is_some_and(&is_trait)) =>
                format!("{}*{}", r, self.emit_expr(arg)),
            ExprKind::Field(obj, field) => {
                let fty = self.resolve_expr_struct_type(obj)
                    .and_then(|s| self.struct_fields.get(s.as_str()))
                    .and_then(|fs| fs.iter().find(|(f, _)| f == field))
                    .map(|(_, t)| t);
                if fty.map(is_trait).unwrap_or(false) {
                    format!("{}*{}", r, self.emit_expr(arg))
                } else {
                    format!("{}{}", r, self.emit_expr(arg))
                }
            }
            _ => format!("{}{}", r, self.emit_expr(arg)),
        }
    }

    /// The place `e` names as a path from its root variable (`self.a.b` → `["self","a","b"]`);
    /// a bare name that is a field of the enclosing struct is `self.<name>`. `None` for anything
    /// that is not a plain place (a call, a literal, ...).
    fn place_path(&self, e: &Expr) -> Option<Vec<String>> {
        match &e.kind {
            ExprKind::Var(v) => {
                let implicit_field = !self.known_local_vars.contains(v.as_str()) && v != "self"
                    && self.self_type.as_deref()
                        .and_then(|t| self.struct_fields.get(t))
                        .is_some_and(|fs| fs.iter().any(|(n, _)| n == v));
                Some(if implicit_field { vec!["self".to_string(), v.clone()] } else { vec![v.clone()] })
            }
            ExprKind::Field(obj, name) => {
                let mut p = self.place_path(obj)?;
                p.push(name.clone());
                Some(p)
            }
            ExprKind::Index(obj, _) => self.place_path(obj),
            _ => None,
        }
    }

    /// Whether borrowing `arg` while `recv` is mutably borrowed conflicts: one place is a prefix
    /// of the other (disjoint fields of the same struct do not).
    fn places_overlap(&self, recv: &Expr, arg: &Expr) -> bool {
        let (Some(r), Some(a)) = (self.place_path(recv), self.place_path(arg)) else { return false };
        let n = r.len().min(a.len());
        r[..n] == a[..n]
    }

    /// One argument for a lent `mut` parameter of a user-struct method (`is_lent_param`: a
    /// `mut [T]`/`mut {K=V}`/`mut {T}` collection or a `mut` user struct/enum): the caller's own
    /// value as `&mut`, after the `let < mut < var` hierarchy check. A caller binding that already is a
    /// `&mut` (a lent `mut` parameter of the enclosing function) is reborrowed (`&mut *name`).
    /// Mirrors `emit_args_coerced`'s `BorrowMut` handling for free functions.
    fn emit_lent_arg(&self, arg: &Expr) -> String {
        if let ExprKind::Var(v) = &arg.kind {
            // Implicit-self field (`self.bump(inner)` inside a method of the struct that
            // declares `inner`): the place to lend is `self.inner`, not a local.
            let is_implicit_self_field = !self.known_local_vars.contains(v.as_str())
                && self.self_type.as_deref()
                    .and_then(|t| self.struct_fields.get(t))
                    .map(|fields| fields.iter().any(|(fname, _)| fname == v))
                    .unwrap_or(false);
            if is_implicit_self_field {
                return format!("&mut self.{}", v);
            }
            if self.immutable_local_vars.contains(v.as_str()) {
                self.push_error(arg.line, arg.col, format!(
                    "cannot pass `{}` to a `mut` parameter — `{}` is immutable (`let` binding). Use `var` or `mut` instead.",
                    v, v
                ));
            }
            // `self` inside a `&mut self` method already is the `&mut` borrow: pass it on (an
            // implicit reborrow), `&mut self` would borrow the binding itself and fail (E0596).
            if v == "self" {
                return "self".to_string();
            }
            // `self` inside a `&mut self` method already is the `&mut` borrow: pass it on (an
            // implicit reborrow); `&mut self` would borrow the binding itself (E0596).
            if v == "self" {
                return "self".to_string();
            }
            // An `'actor` binding (declared, or promoted by a stored `mut` parameter,
            // `infer_actor_params`) is an `Arc<Mutex<T>>`: lend the locked value. The guard is a
            // temporary living to the end of the call statement.
            if !self.fn_current_params.contains_key(v.as_str())
                && matches!(self.inferred_qualifiers.get(v.as_str()), Some(OwnerQual::Actor)) {
                return format!("&mut *{}", self.actor_write_guard(v));
            }
            let already_ref = self.var_primitive_params.contains(v.as_str())
                || matches!(self.inferred_qualifiers.get(v.as_str()), Some(OwnerQual::BorrowMut));
            return if already_ref { format!("&mut *{}", v) } else { format!("&mut {}", v) };
        }
        format!("&mut {}", Self::borrow_place_arg(arg, self.emit_expr_owned(arg)))
    }

    /// One argument for a `var` (rebindable) parameter of a user-struct method: the
    /// out-parameter diagnostics, then `&mut <place>`. Mirrors the rebindable arm of
    /// `emit_args_coerced`, which handles free functions.
    fn emit_rebindable_arg(&self, param_ty: Option<&Type>, arg: &Expr) -> String {
        self.check_out_param_arg(arg);
        let emitted = Self::borrow_place_arg(arg, self.emit_let_value(param_ty, arg));
        format!("&mut {}", emitted)
    }

    pub(crate) fn emit_macro(&self, name: &str, args: &[Expr]) -> String {
        // Most macros pass through; some need special handling
        match name {
            "println" | "print" | "eprintln" | "eprint" | "format" => {
                if let Some(first) = args.first() {
                    let rest: Vec<String> = args.iter().skip(1).map(|e| self.emit_expr(e)).collect();
                    // Literal string first arg: pass through as a raw Rust format string.
                    // The `{}` holes in it are Rust format placeholders — do NOT escape them.
                    let fmt_str = match &first.kind {
                        ExprKind::Str(s) => Some((escape_str_macro(s), Vec::new())),
                        ExprKind::StringInterp(segs) => {
                            // Boring interpolation: rebuild as Rust format string, along
                            // with the emitted expression for each `{}` / `{:spec}` hole.
                            Some(self.build_macro_format_string(segs))
                        }
                        _ => None,
                    };
                    if let Some((fmt, interp_args)) = fmt_str {
                        let all_args: Vec<String> = interp_args.into_iter().chain(rest).collect();
                        return if all_args.is_empty() {
                            format!("{}!(\"{}\")", name, fmt)
                        } else {
                            format!("{}!(\"{}\", {})", name, fmt, all_args.join(", "))
                        };
                    }
                }
                let args_s: Vec<String> = args.iter().map(|e| self.emit_expr(e)).collect();
                format!("{}!({})", name, args_s.join(", "))
            }
            "vec" => {
                let args_s: Vec<String> = args.iter().map(|e| self.emit_expr(e)).collect();
                format!("vec![{}]", args_s.join(", "))
            }
            "assert" | "assert_eq" | "assert_ne" | "panic" | "todo" | "unimplemented" | "unreachable" | "dbg" => {
                let args_s: Vec<String> = args.iter().map(|e| self.emit_expr(e)).collect();
                format!("{}!({})", name, args_s.join(", "))
            }
            _ => {
                let args_s: Vec<String> = args.iter().map(|e| self.emit_expr(e)).collect();
                format!("{}!({})", name, args_s.join(", "))
            }
        }
    }

    // ── String interpolation ──────────────────────────────────────────────────

    /// Emit `e` for use as a `format!`/`println!` argument (a Display-formatting
    /// position, `{}`/`{:spec}`) rather than as an ordinary value. A promoted
    /// top-level string constant (`global_string_const_names` — see
    /// `top_level_let_is_string_literal`'s emission in emit_top.rs) is declared as
    /// `static NAME: std::sync::LazyLock<Arc<str>> = ...` — `LazyLock<T>` never
    /// implements `Display` even when `T` does (unlike a method call, which Rust
    /// resolves through `Deref` automatically, `{}` formatting needs the concrete
    /// argument type itself to implement `Display`), so a bare `self.emit_expr(e)`
    /// here would hand `format!` a `LazyLock<Arc<str>>` argument and fail to compile
    /// with `E0277`. One explicit `*` reaches the inner `Arc<str>`, which does
    /// implement `Display`. Every other read of such a constant (a method call, a
    /// `&`-coerced call argument) already works through ordinary `Deref` and needs no
    /// special case — this is scoped to Display-formatting call sites only
    /// (`build_format_string`/`build_macro_format_string`/`build_positional_format`).
    fn emit_display_arg(&self, e: &Expr) -> String {
        if let ExprKind::Var(n) = &e.kind {
            if self.global_string_const_names.contains(n.as_str()) {
                return format!("*{}", n);
            }
        }
        self.emit_expr(e)
    }

    /// True if `s` contains a `::` outside every `()`/`[]`/`{}` group — i.e. the emitted
    /// receiver text is itself a path, not merely a call/macro whose arguments mention one.
    pub(crate) fn has_top_level_path_sep(s: &str) -> bool {
        let b = s.as_bytes();
        let (mut depth, mut i) = (0i32, 0);
        while i < b.len() {
            match b[i] {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth -= 1,
                b':' if depth == 0 && b.get(i + 1) == Some(&b':') => return true,
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// Emit the two operands of `assert_eq`/`assert_neq`. A bare string literal
    /// opposite a non-literal operand is promoted to `Rc/Arc::<str>::from(..)` — same
    /// rule as the `==` operator — because the other side is typically an owned
    /// `Rc<str>`/`Arc<str>` and `assert_eq!(Arc<str>, &str)` fails with E0308.
    /// Skipped when the other side is a known `&str` variable.
    pub(crate) fn emit_assert_cmp_args(&self, l: &Expr, r: &Expr) -> (String, String) {
        let l_lit = matches!(&l.kind, ExprKind::Str(_));
        let r_lit = matches!(&r.kind, ExprKind::Str(_));
        let is_str_ref = |e: &Expr| matches!(&e.kind, ExprKind::Var(v)
            if self.local_type(v.as_str()).map(Self::is_str_ref_type).unwrap_or(false));
        let wrap = (l_lit != r_lit) && !is_str_ref(l) && !is_str_ref(r);
        let emit = |e: &Expr, is_lit: bool| match (&e.kind, is_lit && wrap) {
            (ExprKind::Str(s), true) => self.str_from(&escape_str(s)),
            _ => self.emit_expr(e),
        };
        (emit(l, l_lit), emit(r, r_lit))
    }

    /// Rust expression (a `String`) rendering `ex` of type `ty` interpreter-style, recursing
    /// through arrays, dicts, sets, tuples and optionals; anything else is a `Display` leaf.
    fn show_expr(&self, ty: &Type, ex: &str, depth: usize) -> String {
        let ty = ty.without_mut();
        let ty = match ty { Type::Qualified(inner, _) => inner.without_mut(), t => t };
        let v = format!("x{}", depth);
        let w = format!("y{}", depth);
        match ty {
            Type::Array(el) => format!("bw_seq(&({}), |{}| {})", ex, v, self.show_expr(el, &v, depth + 1)),
            Type::Set(el) => format!("bw_set(&({}), |{}| {})", ex, v, self.show_expr(el, &v, depth + 1)),
            Type::Dict(k, val) => format!("bw_map(&({}), |{}| {}, |{}| {})", ex,
                v, self.show_expr(k, &v, depth + 1), w, self.show_expr(val, &w, depth + 1)),
            Type::Tuple(ts) if ts.len() > 1 => {
                let fmt = vec!["{}"; ts.len()].join(", ");
                let parts: Vec<String> = ts.iter().enumerate()
                    .map(|(i, t)| self.show_expr(t, &format!("({}).{}", ex, i), depth + 1)).collect();
                format!("format!(\"({})\", {})", fmt, parts.join(", "))
            }
            Type::Optional(el) => format!("match &({}) {{ Some({}) => {}, None => \"nil\".to_string() }}",
                ex, v, self.show_expr(el, &v, depth + 1)),
            _ => format!("format!(\"{{}}\", {})", ex),
        }
    }

    /// True when `ty` is a collection/tuple/optional that contains a collection or tuple
    /// (or is itself a tuple): the shapes the flat `BoringFmt*` wrappers cannot render.
    fn needs_deep_show(ty: &Type) -> bool {
        let ty = ty.without_mut();
        let ty = match ty { Type::Qualified(inner, _) => inner.without_mut(), t => t };
        let nested = |t: &Type| {
            let t = t.without_mut();
            is_collection_type(Some(t)) || matches!(t, Type::Optional(_) | Type::Tuple(_))
        };
        match ty {
            Type::Tuple(ts) => ts.len() > 1,
            Type::Array(el) | Type::Set(el) => nested(el),
            Type::Dict(k, v) => nested(k) || nested(v),
            Type::Optional(el) => is_collection_type(Some(el.without_mut())) || Self::needs_deep_show(el),
            _ => false,
        }
    }

    /// Interpolation-hole formatting driven by the hole's *resolved type*: an array/dict/set
    /// whose elements are plain displayable values renders like the interpreter
    /// (`[1, 2]`, `[a, b]`, `{k: 1}`, `{7}`). `None` when the type is unknown or nested, so
    /// the caller falls back to its name-based heuristics.
    pub(crate) fn typed_collection_fmt(&self, e: &Expr, expr_s: &str) -> Option<(String, &'static str)> {
        let ty = self.resolve_expr_type(e)?;
        if Self::needs_deep_show(&ty) {
            return Some((self.show_expr(&ty, expr_s, 0), "{}"));
        }
        let ty = ty.without_mut();
        let ty = match ty { Type::Qualified(inner, _) => inner.without_mut(), t => t };
        let flat = |t: &Type| !is_collection_type(Some(t))
            && !matches!(t.without_mut(), Type::Optional(_) | Type::Tuple(_));
        match ty {
            Type::Array(el) if flat(el) => Some((format!("BoringFmt(&{})", expr_s), "{}")),
            Type::Dict(k, v) if flat(k) && flat(v) => Some((format!("BoringFmtMap(&{})", expr_s), "{}")),
            Type::Set(el) if flat(el) => Some((format!("BoringFmtSet(&{})", expr_s), "{}")),
            _ => None,
        }
    }

    /// `"12" as int` outside a `try:` body is emitted as `.trim().parse::<T>().ok()`: an
    /// `Option<T>` (`nil` when the text is not a number), although the cast's own type is `T`.
    /// `emitted` is the cast's emitted Rust.
    pub(crate) fn cast_is_string_parse(&self, e: &Expr, emitted: &str) -> bool {
        matches!(&e.kind, ExprKind::Cast(..))
            && emitted.contains(".trim().parse::<")
            && (emitted.ends_with(">().ok()") || emitted.ends_with(".ok().map(half::f16::from_f32)"))
    }

    /// An interpolation hole whose resolved type is `T?` (e.g. `d.get("k") as float64`,
    /// `int? o`): `Option<T>` has no `Display`, so render `nil` or the value like the interpreter.
    /// Collection-bearing optionals are left to `typed_collection_fmt`.
    fn optional_hole_fmt(&self, e: &Expr, expr_s: &str) -> Option<String> {
        // `opt as <numeric>` is emitted as `.map(|v| v as U)` (emit_expr_cast), still an `Option`.
        let cast_opt = match &e.kind {
            ExprKind::Cast(inner, cty) if super::emit_expr::is_known_numeric_scalar_type(cty.without_mut()) =>
                matches!(self.resolve_expr_type(inner).as_ref().map(Type::without_mut),
                    Some(Type::Optional(t)) if super::emit_expr::is_known_numeric_scalar_type(t.without_mut())),
            _ => false,
        };
        if cast_opt || self.cast_is_string_parse(e, expr_s) {
            return Some(format!("({}).as_ref().map_or_else(|| \"nil\".to_string(), |v| format!(\"{{}}\", v))", expr_s));
        }
        let Some(ty) = self.resolve_expr_type(e) else {
            // An untyped `let k = a.indexOf(9)` records no type, only `optional_vars`: the same
            // predicate `print k` consults.
            return matches!(&e.kind, ExprKind::Var(n) if self.optional_vars.contains(n.as_str()))
                .then(|| format!("({}).as_ref().map_or_else(|| \"nil\".to_string(), |v| format!(\"{{}}\", v))", expr_s));
        };
        let ty = ty.without_mut();
        let ty = match ty { Type::Qualified(inner, _) => inner.without_mut(), t => t };
        let Type::Optional(el) = ty else { return None };
        if is_collection_type(Some(el.without_mut())) || Self::needs_deep_show(ty) { return None; }
        Some(format!("({}).as_ref().map_or_else(|| \"nil\".to_string(), |v| format!(\"{{}}\", v))", expr_s))
    }

    pub(crate) fn emit_interp(&self, segs: &[StringSegment]) -> String {
        let (fmt, args) = self.build_format_string(segs);
        let str_ty = match self.config.threading {
            crate::transpiler::ThreadingMode::Single => "Rc::<str>",
            crate::transpiler::ThreadingMode::Multi  => "Arc::<str>",
        };
        if args.is_empty() {
            format!("{}::from(\"{}\")", str_ty, fmt)
        } else {
            let fmt_call = format!("format!(\"{}\"{})", fmt,
                args.iter().map(|a| format!(", {}", a)).collect::<String>());
            format!("{}::from({}.as_str())", str_ty, fmt_call)
        }
    }

    /// Build (format_string, [arg_exprs]) from interpolation segments.
    pub(crate) fn build_format_string(&self, segs: &[StringSegment]) -> (String, Vec<String>) {
        let mut fmt = String::new();
        let mut args = Vec::new();
        for seg in segs {
            match seg {
                StringSegment::Lit(s) => {
                    for c in s.chars() {
                        match c {
                            '{' => fmt.push_str("{{"),
                            '}' => fmt.push_str("}}"),
                            '"' => fmt.push_str("\\\""),
                            '\\' => fmt.push_str("\\\\"),
                            '\n' => fmt.push_str("\\n"),
                            '\r' => fmt.push_str("\\r"),
                            '\t' => fmt.push_str("\\t"),
                            c   => fmt.push(c),
                        }
                    }
                }
                StringSegment::Expr(e) => {
                    let expr_s = self.emit_display_arg(e);
                    // Vec collections: wrap in BoringFmt for Display without debug quotes.
                    // HashMap/HashSet: keep {:?} (no Display impl).
                    let is_vec_var = matches!(&e.kind, ExprKind::Var(n) if self.vec_vars.contains(n.as_str()))
                        || self.expr_field_is_array(e);
                    let is_col = looks_like_collection(&expr_s)
                        || matches!(&e.kind, ExprKind::Var(n) if self.collection_vars.contains(n))
                        || matches!(&e.kind, ExprKind::Array(_))
                        || self.expr_returns_collection(e);
                    let (expr_s, spec) = self.typed_collection_fmt(e, &expr_s)
                        .or_else(|| self.optional_hole_fmt(e, &expr_s).map(|s| (s, "{}")))
                        .unwrap_or_else(|| boring_vec_fmt(expr_s, is_col, is_vec_var));
                    fmt.push_str(spec);
                    args.push(expr_s);
                }
                StringSegment::FormattedExpr(e, spec) => {
                    let rust_spec = spec.trim_end_matches(['f', 'd', 's', 'g', 'G']);
                    fmt.push_str(&format!("{{:{}}}", rust_spec));
                    args.push(self.emit_display_arg(e));
                }
            }
        }
        (fmt, args)
    }

    /// Build the format string portion of a macro call (println!, format!, etc.),
    /// along with the emitted Rust expressions for each `{}` / `{:spec}` placeholder.
    /// Unlike build_format_string, literal `{}` segments are passed through as `{}`
    /// (Rust format placeholders) rather than being escaped to `{{}}`.
    pub(crate) fn build_macro_format_string(&self, segs: &[StringSegment]) -> (String, Vec<String>) {
        let mut fmt = String::new();
        let mut args = Vec::new();
        for seg in segs {
            match seg {
                StringSegment::Lit(s) => {
                    for c in s.chars() {
                        match c {
                            '"'  => fmt.push_str("\\\""),
                            '\\' => fmt.push_str("\\\\"),
                            '\n' => fmt.push_str("\\n"),
                            '\r' => fmt.push_str("\\r"),
                            '\t' => fmt.push_str("\\t"),
                            c    => fmt.push(c),
                        }
                    }
                }
                StringSegment::Expr(e) => {
                    // Boring interpolation inside a macro format string → keep as {}
                    fmt.push_str("{}");
                    let a = self.emit_display_arg(e);
                    args.push(self.optional_hole_fmt(e, &a).unwrap_or(a));
                }
                StringSegment::FormattedExpr(e, spec) => {
                    let rust_spec = spec.trim_end_matches(['f', 'd', 's', 'g', 'G']);
                    fmt.push_str(&format!("{{:{}}}", rust_spec));
                    args.push(self.emit_display_arg(e));
                }
            }
        }
        (fmt, args)
    }

    /// Build a Rust format string + combined arg list for positional print:
    ///   `print "x={}, y={}", a, b`  →  `("x={}, y={}", ["a", "b"])`
    ///
    /// Processes segments left-to-right:
    /// - `Lit("{}")` → `{}` in fmt, consumes next positional arg
    /// - `Expr(e)`   → `{}` in fmt, appends inline expr at its natural position
    /// - `Lit(s)`    → escapes `{`/`}` normally (not positional placeholders)
    pub(crate) fn build_positional_format(&self, segs: &[StringSegment], positional: &[String])
        -> (String, Vec<String>)
    {
        let mut fmt = String::new();
        let mut combined = Vec::new();
        let mut pos_idx = 0usize;
        for seg in segs {
            match seg {
                StringSegment::Lit(s) if s == "{}" => {
                    // Empty hole → positional placeholder
                    fmt.push_str("{}");
                    if pos_idx < positional.len() {
                        combined.push(positional[pos_idx].clone());
                        pos_idx += 1;
                    }
                }
                StringSegment::Lit(s) => {
                    for c in s.chars() {
                        match c {
                            '{' => fmt.push_str("{{"),
                            '}' => fmt.push_str("}}"),
                            '"'  => fmt.push_str("\\\""),
                            '\\' => fmt.push_str("\\\\"),
                            '\n' => fmt.push_str("\\n"),
                            '\r' => fmt.push_str("\\r"),
                            '\t' => fmt.push_str("\\t"),
                            c    => fmt.push(c),
                        }
                    }
                }
                StringSegment::Expr(e) => {
                    let expr_s = self.emit_display_arg(e);
                    let is_vec_var = matches!(&e.kind, ExprKind::Var(n) if self.vec_vars.contains(n.as_str()))
                        || self.expr_field_is_array(e);
                    let is_col = looks_like_collection(&expr_s)
                        || matches!(&e.kind, ExprKind::Var(n) if self.collection_vars.contains(n))
                        || matches!(&e.kind, ExprKind::Array(_))
                        || self.expr_returns_collection(e);
                    let (expr_s, spec) = self.typed_collection_fmt(e, &expr_s)
                        .unwrap_or_else(|| boring_vec_fmt(expr_s, is_col, is_vec_var));
                    fmt.push_str(spec);
                    combined.push(expr_s);
                }
                StringSegment::FormattedExpr(e, spec) => {
                    let rust_spec = spec.trim_end_matches(['f', 'd', 's', 'g', 'G']);
                    fmt.push_str(&format!("{{:{}}}", rust_spec));
                    combined.push(self.emit_display_arg(e));
                }
            }
        }
        (fmt, combined)
    }

    // ── Receiver-type helpers ─────────────────────────────────────────────────

    /// Return true when `expr` produces a `HashMap` (dict) value.
    ///
    /// Covers four cases so that dict-specific methods work beyond simple
    /// local variables:
    ///   1. `Var(v)` that is tracked in `dict_vars`
    ///   2. A dict literal `{ k = v, … }`
    ///   3. A chained call whose result is still a dict:
    ///      `d.map(…)`, `d.filter(…)`, `d.set(…)`, `d.put(…)`, `d.remove(…)`
    ///   4. A function call whose declared return type is `Dict(…)` in
    ///      `fn_return_types`
    pub(crate) fn expr_is_dict(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Var(v) => {
                if self.dict_vars.contains(v.as_str()) { return true; }
                // Struct fields accessed as bare vars inside method bodies.
                // `.without_mut()`: a `var mut {K=V} field` declaration wraps the field's
                // type in `Type::Mut(..)` (see `wrap_type_mut`), so a direct match against
                // `Type::Dict(..)` misses every mut/var-mut dict field.
                self.self_type.as_ref()
                    .and_then(|sn| self.struct_fields.get(sn.as_str()))
                    .and_then(|fs| fs.iter().find(|(n, _)| n == v.as_str()))
                    .map(|(_, ty)| matches!(ty.without_mut(), crate::ast::Type::Dict(..)))
                    .unwrap_or(false)
            }
            ExprKind::Dict(_) => true,
            // `slot.value` of a lowered view's `Slot<{K=V}>` state cell.
            ExprKind::Field(_, f) if f == "value"
                && matches!(self.resolve_expr_type(expr).as_ref().map(|t| t.without_mut()), Some(Type::Dict(..))) => true,
            // Field access: look up the field type in struct_fields
            ExprKind::Field(..) if matches!(self.actor_subfield_collection(expr), Some((_, _, Type::Dict(..)))) => true,
            ExprKind::Field(obj, field_name) => {
                let struct_name = match &obj.kind {
                    ExprKind::Var(v) if v.as_str() == "self" => self.self_type.clone(),
                    // `resolve_expr_struct_type` (not just the two `var_struct_type(s)` maps)
                    // so a param whose declared type isn't a bare `Named` (e.g. one that
                    // `seed_param_locals` records only in `var_types`) still resolves.
                    ExprKind::Var(_) => self.resolve_expr_struct_type(obj),
                    // `d[k].slots` / `xs[i].slots`: the element's struct type, when known.
                    ExprKind::Index(..) => self.resolve_expr_struct_type(obj),
                    // `make().props` / `obj.method().props`: the callee's declared return type.
                    ExprKind::Call(..) | ExprKind::MethodCall(..) => self.resolve_expr_struct_type(obj),
                    _ => None,
                };
                struct_name.and_then(|sn| self.struct_fields.get(sn.as_str()))
                    .and_then(|fs| fs.iter().find(|(n, _)| n == field_name))
                    .map(|(_, ty)| matches!(ty.without_mut(), crate::ast::Type::Dict(..)))
                    .unwrap_or(false)
            }
            // Chained dict → dict methods
            ExprKind::MethodCall(inner, m, _) => {
                const DICT_RETURNING: &[&str] = &["map", "filter", "set", "put", "remove"];
                DICT_RETURNING.contains(&m.as_str()) && self.expr_is_dict(inner)
            }
            // Function call whose return type is Dict(…)
            ExprKind::Call(callee, call_args) => {
                if let ExprKind::Var(fn_name) = &callee.kind {
                    matches!(self.call_return_type(fn_name, call_args), Some(Type::Dict(..)))
                } else {
                    false
                }
            }
            // Chained/nested dict index (`outer[k1]` inside `outer[k1][k2]`, a
            // dict-of-dicts): dict-shaped iff the *base* being indexed has a
            // declared dict value type. Needed so double-index assignment
            // (`local_table[k1][k2] = v`) can recognize `local_table[k1]` itself
            // as a dict target — see `emit_expr_assign`'s chained dict-subscript
            // branch, which falls through to broken array-index LHS codegen
            // without this (docs/dict-index-optional-return-bug.md's sibling bug).
            ExprKind::Index(obj, _) => {
                self.resolve_expr_declared_type(obj)
                    .and_then(|t| t.without_mut().index_element_type().cloned())
                    .map(|elem_ty| matches!(elem_ty.without_mut(), Type::Dict(..)))
                    .unwrap_or(false)
            }
            _ => matches!(self.resolve_expr_type(expr).as_ref().map(Type::without_mut), Some(Type::Dict(..))),
        }
    }

    /// `coll[i]` / `dict[k]` whose element is itself a lock handle — the same test as the
    /// `Index` arm of `resolve_lock_field_ref`, without emitting anything. A field read on such
    /// an element must go through that lock, never through the fused `coll[i].field`
    /// projection (`emit_expr_field`).
    pub(crate) fn index_elem_is_lock_handle(&self, obj: &Expr) -> bool {
        if !matches!(&obj.kind, ExprKind::Index(..) | ExprKind::LabeledIndex(..)) {
            return false;
        }
        self.resolve_expr_type(obj).is_some_and(|t| {
            let cur = t.without_mut();
            matches!(cur, Type::Qualified(_, OwnerQual::Actor | OwnerQual::Guard))
                || self.is_managed_owned_user(cur)
        })
    }

    /// Resolves `obj` to a struct field whose declared type is `'actor`/`'actor'task`/`'guard`/
    /// `'guard'task` (a bare implicit-self field `bn`, `self.bn`, or `some_struct_var.bn`): the lock
    /// handle's Rust place expression plus the field's declared type. A field accessed *through* such a
    /// handle (`bn.value`) must lock it rather than project directly — see the callers in
    /// `emit_expr_field`, `emit_expr_assign` and `try_emit_actor_field_method`.
    /// Resolve a chain of field accesses rooted at a lock field (`__st.draft.value`),
    /// returning the lock reference, peeled field names, and the leaf field's declared type.
    fn resolve_lock_subfield<'a>(&self, obj: &'a Expr) -> Option<(LockFieldRef, Vec<&'a str>, Option<Type>)> {
        let mut peeled: Vec<&'a str> = Vec::new();
        let mut cur = obj;
        let lock_ref = loop {
            let ExprKind::Field(inner, f) = &cur.kind else { return None };
            peeled.insert(0, f.as_str());
            if let Some(r) = self.resolve_lock_field_ref(inner) { break r; }
            cur = inner;
        };
        let mut sub_ty = self.lock_subfield_type(&lock_ref, peeled[0]);
        for f in &peeled[1..] {
            let sn = sub_ty.as_ref().and_then(receiver_type_name);
            sub_ty = sn.and_then(|n| self.struct_fields.get(n.as_str())
                .and_then(|fs| fs.iter().find(|(fname, _)| fname == f).map(|(_, t)| t.clone())));
        }
        Some((lock_ref, peeled, sub_ty))
    }

    pub(crate) fn resolve_lock_field_ref(&self, obj: &Expr) -> Option<LockFieldRef> {
        let (struct_name, field, base) = match &obj.kind {
            ExprKind::Var(v) if v != "self"
                && !self.known_local_vars.contains(v.as_str())
                && self.self_type.as_deref()
                    .and_then(|t| self.struct_fields.get(t))
                    .is_some_and(|fs| fs.iter().any(|(n, _)| n == v)) =>
            {
                (self.self_type.clone()?, v.clone(), "self".to_string())
            }
            // `t.0` where slot 0 of the tuple `t` is declared `'actor`/`'guard`: the slot is itself
            // the lock handle, locked in place like an indexed element.
            ExprKind::Field(inner, f) if f.parse::<usize>().is_ok()
                && matches!(self.resolve_expr_type(inner).as_ref().map(|t| t.without_mut()),
                    Some(Type::Tuple(ts)) if ts.get(f.parse::<usize>().unwrap_or(usize::MAX)).is_some_and(|t| Self::lock_flavour(t).is_some() || self.is_managed_owned_user(t.without_mut()))) =>
            {
                let Some(Type::Tuple(ts)) = self.resolve_expr_type(inner) else { return None };
                let slot = ts[f.parse::<usize>().ok()?].without_mut().clone();
                let rwlock = Self::lock_flavour(&slot).is_some_and(|(guard, _)| guard);
                let old = self.in_lhs_assign.replace(true);
                let rendered = self.emit_expr(obj);
                self.in_lhs_assign.set(old);
                let handle = rendered.strip_suffix(".clone()").unwrap_or(&rendered).to_string();
                return Some(LockFieldRef { key: String::new(), handle, rwlock, field_ty: slot });
            }
            ExprKind::Field(inner, f) => {
                // A receiver that is itself a lock handle is not a plain struct place.
                if let ExprKind::Var(v) = &inner.kind {
                    if self.is_mutex_local(v.as_str()) || self.var_mutex_task_types.contains(v.as_str())
                        || self.is_rwlock_local(v.as_str()) || self.var_rwlock_task_types.contains(v.as_str())
                        || self.managed_mutex_vars.contains(v.as_str()) || self.managed_refcell_vars.contains(v.as_str())
                        || self.managed_param_shadows.contains_key(v.as_str())
                    {
                        return None;
                    }
                }
                (self.resolve_expr_struct_type(inner)?, f.clone(), self.emit_expr(inner))
            }
            // `coll[i]` whose element is an `'actor`/`'guard` (or managed-mode `'owned`) value: the
            // element is itself the lock handle, so the lock is taken on the indexed place (never
            // on the `.clone()` an index read of a non-Copy element normally yields).
            ExprKind::Index(..) | ExprKind::LabeledIndex(..) => {
                let elem_ty = self.resolve_expr_type(obj)?;
                let cur = elem_ty.without_mut();
                let rwlock = matches!(cur, Type::Qualified(_, OwnerQual::Guard | OwnerQual::GuardTask));
                if !matches!(cur, Type::Qualified(_, OwnerQual::Actor | OwnerQual::Guard))
                    && !self.is_managed_owned_user(cur)
                {
                    return None;
                }
                let old = self.in_lhs_assign.replace(true);
                let rendered = self.emit_expr(obj);
                self.in_lhs_assign.set(old);
                let handle = rendered.strip_suffix(".clone()").unwrap_or(&rendered).to_string();
                return Some(LockFieldRef { key: String::new(), handle, rwlock, field_ty: elem_ty });
            }
            _ => return None,
        };
        let key = format!("{}::{}", struct_name, field);
        let rwlock = self.struct_rwlock_fields.contains(&key) || self.struct_rwlock_task_fields.contains(&key);
        let field_ty = self.struct_fields.get(struct_name.as_str())?
            .iter().find(|(n, _)| *n == field).map(|(_, t)| t.clone())?;
        // A managed-mode `T'owned` field is an `Arc<Mutex<T>>` (multi) / `RefCell<T>` (single): read
        // and written through the same guard as an `'actor` field.
        if !rwlock && !self.struct_mutex_fields.contains(&key) && !self.struct_mutex_task_fields.contains(&key)
            && !self.is_managed_owned_user(field_ty.without_mut())
        {
            return None;
        }
        Some(LockFieldRef { key, handle: format!("{}.{}", base, field), rwlock, field_ty })
    }

    /// An overload parameter declared as a trait (`View`, `View'shared`, ...) accepts an argument
    /// whose type is a struct/enum implementing that trait.
    pub(crate) fn struct_implements_param_trait(&self, param_ty: &Type, arg_ty: &Type) -> bool {
        let mut p = param_ty.without_mut();
        while let Type::Qualified(inner, _) = p { p = inner.without_mut(); }
        let mut a = arg_ty.without_mut();
        while let Type::Qualified(inner, _) = a { a = inner.without_mut(); }
        match (p, a) {
            (Type::Named(tr), Type::Named(ty)) =>
                self.trait_method_names.contains_key(tr.as_str()) && self.type_traits.implements(ty, tr),
            _ => false,
        }
    }

    /// `st.field` where `st` is a lowered `view` state (`V__State`) and `field` one of its
    /// `Slot` cells: in transpiled output every state field is a shared `Slot` handle (see
    /// `lower_view`), yet source code outside the view reads/writes it as the plain value
    /// (`st.taps = st.taps + 1`, exactly as under `boring run`). Returns `st.field.value`.
    pub(crate) fn state_slot_value_expr(&self, obj: &Expr, field: &str) -> Option<Expr> {
        // The rewritten access re-emits `st.field` as its own receiver (marked by `len`): that
        // one is the `Slot` handle itself and must not be rewritten again.
        if obj.len == STATE_SLOT_RECEIVER { return None; }
        // Inside the view itself (`__st`), `lower_view` already spells out `.value` where the cell's
        // content is meant and passes the bare cell to a child's `bind`.
        if matches!(&obj.kind, ExprKind::Var(v) if v == "__st") { return None; }
        let owner = self.resolve_expr_struct_type(obj)?;
        if !owner.ends_with("__State") { return None; }
        let (_, fty) = self.struct_fields.get(owner.as_str())?.iter().find(|(n, _)| n == field)?;
        let mut cur = fty.without_mut();
        let is_slot_cell = loop {
            match cur {
                Type::Qualified(inner, OwnerQual::Actor | OwnerQual::Guard) => {
                    break matches!(inner.without_mut(), Type::Generic(g, _) if g == "Slot");
                }
                Type::Qualified(inner, _) => cur = inner.without_mut(),
                _ => break false,
            }
        };
        if !is_slot_cell { return None; }
        let mut receiver = obj.clone();
        receiver.len = STATE_SLOT_RECEIVER;
        let inner = Expr {
            kind: ExprKind::Field(Box::new(receiver), field.to_string()),
            line: obj.line, col: obj.col, len: 0,
        };
        Some(Expr {
            kind: ExprKind::Field(Box::new(inner), "value".to_string()),
            line: obj.line, col: obj.col, len: 0,
        })
    }

    /// `st.field` (a lowered `view` state cell read from outside the view) used as the *receiver*
    /// of a further member access/call (`st.log.length`, `st.log.join(",")`): rewrite it to the
    /// cell's content `st.log.value` so the member resolves against the plain collection — as
    /// `boring run` sees it — instead of against the `Slot` handle.
    pub(crate) fn state_slot_receiver_value(&self, obj: &Expr) -> Option<Expr> {
        let ExprKind::Field(inner, field) = &obj.kind else { return None };
        self.state_slot_value_expr(inner, field)
    }

    /// `obj` resolves to a struct field declared `'actor`/`'guard` whose payload is a plain
    /// built-in collection (`let {string=float}'actor memo`): the lock handle plus the
    /// collection type. Indexing, `.length`, `.contains(..)` and index assignment on such a field
    /// must take the lock first — the Rust field is an `Arc<Mutex<HashMap<..>>>`, not the map.
    pub(crate) fn actor_collection_field(&self, obj: &Expr) -> Option<(LockFieldRef, Type)> {
        let r = self.resolve_lock_field_ref(obj)?;
        let mut cur = r.field_ty.without_mut();
        let mut qualified = false;
        while let Type::Qualified(inner, _) = cur { cur = inner.without_mut(); qualified = true; }
        if qualified && matches!(cur, Type::Array(_) | Type::Dict(..) | Type::Set(_)) {
            let coll = cur.clone();
            Some((r, coll))
        } else {
            None
        }
    }

    /// `handle.sub` where `handle` is an `'actor`/`'guard` struct field and `sub` is a plain
    /// built-in collection field of the struct it holds (`memo.memory.placed`, `memory` being
    /// `LayoutMemory'actor`): the lock handle, the sub-field name and the collection type.
    /// The guard of the handle must be taken first and the collection projected from it.
    pub(crate) fn actor_subfield_collection(&self, obj: &Expr) -> Option<(LockFieldRef, String, Type)> {
        let ExprKind::Field(inner, sub) = &obj.kind else { return None };
        let r = self.resolve_lock_field_ref(inner)?;
        let ty = self.lock_subfield_type(&r, sub)?;
        let cur = ty.without_mut();
        if matches!(cur, Type::Array(_) | Type::Dict(..) | Type::Set(_)) {
            let coll = cur.clone();
            Some((r, sub.clone(), coll))
        } else {
            None
        }
    }

    /// Read guard (`.lock().unwrap()` / `.read().unwrap()` / `.borrow()`) of a resolved lock field.
    /// Declared type of `field` on the struct behind the `'actor` local/param `var`.
    pub(crate) fn var_mutex_field_type(&self, var: &str, field: &str) -> Option<Type> {
        let tname = self.local_type(var).and_then(|t| {
            let mut cur = t.without_mut();
            while let Type::Qualified(inner, _) = cur { cur = inner.without_mut(); }
            if let Type::Named(n) = cur { Some(n.clone()) } else { None }
        }).or_else(|| self.local_struct(var))?;
        self.struct_fields.get(tname.as_str())?.iter().find(|(f, _)| f == field).map(|(_, t)| t.clone())
    }

    /// `{ let __a = <read>; __a }` for a guard-taking read of a Copy / string value (cloned), so the
    /// guard is a temporary of the inner `let` only. `None` for any other (maybe non-`Clone`) type.
    pub(crate) fn scoped_guard_read(read: &str, ty: &Type) -> Option<String> {
        let t = ty.without_mut();
        let is_string = matches!(t, Type::Str) || matches!(t, Type::Named(n) if n == "string" || n == "str");
        if is_string {
            Some(format!("({{ let __a = {}.clone(); __a }})", read))
        } else if Self::is_copy_type(t) {
            Some(format!("({{ let __a = {}; __a }})", read))
        } else {
            None
        }
    }

    pub(crate) fn lock_field_read(&self, r: &LockFieldRef) -> String {
        if r.rwlock { self.rwlock_field_read(&r.key, &r.handle) } else { self.mutex_field_read(&r.key, &r.handle) }
    }

    /// Write guard of a resolved lock field.
    pub(crate) fn lock_field_write(&self, r: &LockFieldRef) -> String {
        if r.rwlock { self.rwlock_field_write(&r.key, &r.handle) } else { self.mutex_field_write(&r.key, &r.handle) }
    }

    /// The type of `field` on the value held inside a resolved lock field (`Slot<string>'actor` →
    /// `string` for `value`), substituting the held struct's own type arguments.
    pub(crate) fn lock_subfield_type(&self, r: &LockFieldRef, field: &str) -> Option<Type> {
        let mut cur = r.field_ty.without_mut();
        while let Type::Qualified(inner, _) = cur { cur = inner.without_mut(); }
        let (sn, args): (&str, &[Type]) = match cur {
            Type::Generic(n, a) => (n.as_str(), a.as_slice()),
            Type::Named(n) => (n.as_str(), &[]),
            _ => return None,
        };
        let ty = self.struct_fields.get(sn)?.iter().find(|(n, _)| n == field).map(|(_, t)| t.clone())?;
        if let Type::Named(n) | Type::TypeParam(n) = ty.without_mut() {
            if let Some(i) = self.struct_type_param_names.get(sn).and_then(|ps| ps.iter().position(|p| p == n)) {
                return args.get(i).cloned();
            }
        }
        Some(ty)
    }

    /// Return true when `expr` yields an actor-qualified value (Rc<RefCell<T>> or Arc<Mutex<T>>).
    /// Used to detect if-let bindings that need to be tracked as managed vars.
    pub(crate) fn expr_yields_actor(&self, expr: &crate::ast::Expr) -> bool {
        self.expr_yields_qual(expr, crate::ast::OwnerQual::Actor)
    }

    /// `expr_yields_actor` for any one owner qualifier (`'guard` for the read-write lock family).
    pub(crate) fn expr_yields_qual(&self, expr: &crate::ast::Expr, qual: crate::ast::OwnerQual) -> bool {
        use crate::ast::{ExprKind, Type, OwnerQual};
        match &expr.kind {
            ExprKind::Var(v) => {
                if let Some(ty) = self.local_type(v.as_str()) {
                    let ty = ty.without_mut();
                    return matches!(ty, Type::Qualified(_, q) if *q == qual)
                        || matches!(ty, Type::Optional(inner) if matches!(inner.without_mut(), Type::Qualified(_, q) if *q == qual));
                }
                // A bare name that is a field of `self` (implicit `self.field`).
                let bare_field = self.self_type.as_ref()
                    .and_then(|sn| self.struct_fields.get(sn.as_str()))
                    .and_then(|fs| fs.iter().find(|(n, _)| n == v.as_str()))
                    .map(|(_, ty)| {
                        let ty = ty.without_mut();
                        matches!(ty, Type::Qualified(_, q) if *q == qual)
                            || matches!(ty, Type::Optional(inner) if matches!(inner.without_mut(), Type::Qualified(_, q) if *q == qual))
                    });
                if let Some(b) = bare_field { return b; }
                if qual == OwnerQual::Guard { return self.var_rwlock_types.contains(v.as_str()); }
                self.managed_refcell_vars.contains(v.as_str()) || self.managed_mutex_vars.contains(v.as_str())
            }
            ExprKind::Field(obj, field_name) => {
                let struct_name = match &obj.kind {
                    ExprKind::Var(v) if v.as_str() == "self" => self.self_type.clone(),
                    ExprKind::Var(v) => self.local_struct(v).as_ref()
                        .or_else(|| self.var_struct_type.get(v.as_str()))
                        .cloned(),
                    _ => None,
                };
                struct_name.and_then(|sn| self.struct_fields.get(sn.as_str()))
                    .and_then(|fs| fs.iter().find(|(n, _)| n == field_name))
                    .map(|(_, ty)| {
                        let ty = ty.without_mut();
                        matches!(ty, Type::Qualified(_, q) if *q == qual)
                            || matches!(ty, Type::Optional(inner) if matches!(inner.without_mut(), Type::Qualified(_, q) if *q == qual))
                    })
                    .unwrap_or(false)
            }
            // `dict.get(k)` of a `{K=V'actor}`: the (optional) value is the shared handle itself.
            // Compared with `qual`, not `'actor`: asked about `'guard`, an actor value must
            // answer no, or its binding is registered as a read-write lock (`.write()` on a mutex).
            ExprKind::MethodCall(recv, m, margs) if m == "get" && margs.len() == 1 && self.expr_is_dict(recv) => {
                matches!(self.resolve_expr_type(recv).as_ref().map(Type::without_mut),
                    Some(Type::Dict(_, v)) if matches!(v.without_mut(), Type::Qualified(_, q) if *q == qual))
            }
            _ => false,
        }
    }

    /// Std type wrapped by the actor value of a `dict.get(k)` over `{K=V'actor}` (`TcpListener`
    /// for `{int=TcpListener'actor}`), so `infer_std_type` can follow calls made on the binding.
    pub(crate) fn actor_dict_get_std_type(&self, expr: &Expr) -> Option<Type> {
        let ExprKind::MethodCall(recv, m, margs) = &expr.kind else { return None };
        if m != "get" || margs.len() != 1 || !self.expr_is_dict(recv) { return None; }
        match self.dict_value_type(recv)? {
            Type::Qualified(inner, OwnerQual::Actor) => Some(inner.without_mut().clone()),
            _ => None,
        }
    }

    /// `dict.get(k)` over a `{K=V}` whose `V` is a non-`Clone` std handle: it yields `Option<&V>`
    /// (no `.cloned()`), so the `if let`/`guard let` binding is a `&V` that is declared `mut` for
    /// `&mut self` calls through `impl Read/Write for &TcpStream` / `&File`.
    pub(crate) fn is_non_clone_dict_get(&self, expr: &Expr) -> bool {
        matches!(&expr.kind, ExprKind::MethodCall(recv, m, margs)
            if m == "get" && margs.len() == 1 && self.expr_is_dict(recv) && self.dict_value_is_external_non_clone(recv))
    }

    /// Return true when `expr` produces a `HashSet` value.
    ///
    /// Analogous to `expr_is_dict` (mirrors its five cases, including the
    /// `.without_mut()` unwrap so a `mut {T}`/`var mut {T}` field still
    /// matches):
    ///   1. `Var(v)` tracked in `set_vars`, or a bare field name resolved
    ///      against `self_type`'s `struct_fields` (used inside the struct's
    ///      own methods, e.g. `seen.add(x)` for a `var {string} seen` field)
    ///   2. A set literal `{ a, b, … }`
    ///   3. Field access from outside the struct: `obj.field.add(x)`
    ///   4. Chained set → set methods: `union`, `intersection`, `difference`,
    ///      `add`, `remove`
    ///   5. Function call returning `Set(…)`
    pub(crate) fn expr_is_set(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Var(v) => {
                if self.set_vars.contains(v.as_str()) { return true; }
                // Struct fields accessed as bare vars inside method bodies.
                self.self_type.as_ref()
                    .and_then(|sn| self.struct_fields.get(sn.as_str()))
                    .and_then(|fs| fs.iter().find(|(n, _)| n == v.as_str()))
                    .map(|(_, ty)| matches!(ty.without_mut(), crate::ast::Type::Set(_)))
                    .unwrap_or(false)
            }
            ExprKind::Set(_) => true,
            // `slot.value` of a lowered view's `Slot<{T}>` state cell.
            ExprKind::Field(_, f) if f == "value"
                && matches!(self.resolve_expr_type(expr).as_ref().map(|t| t.without_mut()), Some(Type::Set(_))) => true,
            // Field access: look up the field type in struct_fields
            ExprKind::Field(obj, field_name) => {
                let struct_name = match &obj.kind {
                    ExprKind::Var(v) if v.as_str() == "self" => self.self_type.clone(),
                    ExprKind::Var(v) => self.local_struct(v).as_ref()
                        .or_else(|| self.var_struct_type.get(v.as_str()))
                        .cloned(),
                    _ => None,
                };
                struct_name.and_then(|sn| self.struct_fields.get(sn.as_str()))
                    .and_then(|fs| fs.iter().find(|(n, _)| n == field_name))
                    .map(|(_, ty)| matches!(ty.without_mut(), crate::ast::Type::Set(_)))
                    .unwrap_or(false)
            }
            ExprKind::MethodCall(inner, m, _) => {
                const SET_RETURNING: &[&str] = &["union", "intersection", "difference", "add", "remove"];
                SET_RETURNING.contains(&m.as_str()) && self.expr_is_set(inner)
            }
            ExprKind::Call(callee, _) => {
                if let ExprKind::Var(fn_name) = &callee.kind {
                    matches!(self.fn_return_types.get(fn_name.as_str()), Some(Type::Set(_)))
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    // ── Sub-transpiler ────────────────────────────────────────────────────────

    pub(crate) fn make_sub(&self) -> Transpiler {
        Transpiler {
            config: self.config.clone(),
            out: String::new(),
            errors: std::cell::RefCell::new(Vec::new()),
            ecs_child_spawner_vars: self.ecs_child_spawner_vars.clone(),
            hoisted_ext_arrays: Default::default(),
            copied_literal_demand: self.copied_literal_demand.clone(),
            actor_elem_lits: Default::default(),
            declared_lock_lits: Default::default(),
            warnings: std::cell::RefCell::new(Vec::new()),
            indent: self.indent,
            in_throws: self.in_throws,
            in_async: self.in_async,
            in_iter_stream: self.in_iter_stream,
            in_try_stream: self.in_try_stream,
            in_ecs_query: self.in_ecs_query,
            ecs_deref_structs: self.ecs_deref_structs.clone(),
            ecs_fetch_params: std::cell::RefCell::new(self.ecs_fetch_params.borrow().clone()),
            ecs_for_query_params: std::cell::RefCell::new(self.ecs_for_query_params.borrow().clone()),
            ecs_query_throws: self.ecs_query_throws,
            ecs_fetch_entity_override: std::cell::RefCell::new(self.ecs_fetch_entity_override.borrow().clone()),
            ecs_resource_vars: self.ecs_resource_vars.clone(),
            ecs_asset_handle_vars: self.ecs_asset_handle_vars.clone(),
            ecs_resource_info: self.ecs_resource_info.clone(),
            ecs_resource_mutating_methods: self.ecs_resource_mutating_methods.clone(),
            fns_needing_ecs_context: self.fns_needing_ecs_context.clone(),
            fn_ecs_usage: self.fn_ecs_usage.clone(),
            ecs_context_resource_types: self.ecs_context_resource_types.clone(),
            ecs_context_mut_resource_types: self.ecs_context_mut_resource_types.clone(),
            ecs_component_types: self.ecs_component_types.clone(),
            phantom_structs: self.phantom_structs.clone(),
            component_requires: self.component_requires.clone(),
            current_fn_name: self.current_fn_name.clone(),
            deep_scanned_programs: self.deep_scanned_programs.clone(),
            self_type: self.self_type.clone(),
            collection_vars: self.collection_vars.clone(),
            vec_vars: self.vec_vars.clone(),
            str_vec_vars: self.str_vec_vars.clone(),
            set_vars: self.set_vars.clone(),
            tuple_vars: self.tuple_vars.clone(),
            dict_vars: self.dict_vars.clone(),
            instant_vars: self.instant_vars.clone(),
            chars_vars: self.chars_vars.clone(),
            boxed_trait_ref_vars: self.boxed_trait_ref_vars.clone(),
            fn_return_types: self.fn_return_types.clone(),
            index_vars: self.index_vars.clone(),
            fn_sigs: self.fn_sigs.clone(),
            fn_rebindable: self.fn_rebindable.clone(),
            fn_mutable: self.fn_mutable.clone(),
            enum_variants: self.enum_variants.clone(),
            enum_variant_fields: self.enum_variant_fields.clone(),
            enum_variant_field_types: self.enum_variant_field_types.clone(),
            optional_vars: self.optional_vars.clone(),
            nil_tested_vars: self.nil_tested_vars.clone(),
            fn_defaults: self.fn_defaults.clone(),
            struct_fields: self.struct_fields.clone(),
            generic_struct_names: self.generic_struct_names.clone(),
            struct_has_specialization: self.struct_has_specialization.clone(),
            global_generic_structs: self.global_generic_structs.clone(),
            global_generic_fns: self.global_generic_fns.clone(),
            global_qual_enums: self.global_qual_enums.clone(),
            global_qual_exts: self.global_qual_exts.clone(),
            has_qual_generics: self.has_qual_generics,
            pending_generic_call_candidates: self.pending_generic_call_candidates.clone(),
            global_instantiations: self.global_instantiations.clone(),
            global_generic_methods: self.global_generic_methods.clone(),
            pending_method_call_candidates: self.pending_method_call_candidates.clone(),
            global_method_instantiations: self.global_method_instantiations.clone(),
            struct_field_reassignable: self.struct_field_reassignable.clone(),
            struct_field_defaults: self.struct_field_defaults.clone(),
            structs_needing_default: self.structs_needing_default.clone(),
            type_sizes: self.type_sizes.clone(),
            qualified_struct_types: self.qualified_struct_types.clone(),
            actor_source_types: self.actor_source_types.clone(),
            all_struct_types: self.all_struct_types.clone(),
            all_enum_types: self.all_enum_types.clone(),
            struct_assoc_types: self.struct_assoc_types.clone(),
            fn_throws: self.fn_throws.clone(),
            typed_error_enums: self.typed_error_enums.clone(),
            display_types: self.display_types.clone(),
            task_fns: self.task_fns.clone(),
            instance_task_methods: self.instance_task_methods.clone(),
            struct_task_methods: self.struct_task_methods.clone(),
            task_method_call_fields: std::collections::HashSet::new(),
            task_method_call_vars: std::collections::HashSet::new(),
            unresolved_call_args: std::collections::HashMap::new(),
            cpu_decision_notes: std::collections::HashMap::new(),
            with_block_unresolved_call_warned: std::collections::HashSet::new(),
            cpu_decision_reasons: std::collections::HashMap::new(),
            task_vars: self.task_vars.clone(),
            throws_fn_params: self.throws_fn_params.clone(),
            arc_vars: self.arc_vars.clone(),
            weak_vars: self.weak_vars.clone(),
            fn_variadic: self.fn_variadic.clone(),
            in_try_body: self.in_try_body,
            error_var_is_concrete_enum: self.error_var_is_concrete_enum,
            in_type_setter: self.in_type_setter,
            in_instance_setter: self.in_instance_setter.clone(),
            in_init_body: self.in_init_body,
            struct_type_var_names: self.struct_type_var_names.clone(),
            struct_type_mut_var_names: self.struct_type_mut_var_names.clone(),
            struct_type_static_var_names: self.struct_type_static_var_names.clone(),
            struct_type_method_sigs: self.struct_type_method_sigs.clone(),
            struct_type_method_params: self.struct_type_method_params.clone(),
            struct_getters: self.struct_getters.clone(),
            enum_field_getters: self.enum_field_getters.clone(),
            struct_setters: self.struct_setters.clone(),
            transient_fields: self.transient_fields.clone(),
            var_struct_types: self.var_struct_types.clone(),
            var_mutex_types: self.var_mutex_types.clone(),
            var_atomic_types: self.var_atomic_types.clone(),
            var_lock_scalar: self.var_lock_scalar.clone(),
            promoted_atomic_vars: self.promoted_atomic_vars.clone(),
            var_mutex_task_types: self.var_mutex_task_types.clone(),
            struct_mutex_fields: self.struct_mutex_fields.clone(),
            struct_mutex_task_fields: self.struct_mutex_task_fields.clone(),
            var_rwlock_types: self.var_rwlock_types.clone(),
            var_rwlock_task_types: self.var_rwlock_task_types.clone(),
            struct_rwlock_fields: self.struct_rwlock_fields.clone(),
            struct_rwlock_task_fields: self.struct_rwlock_task_fields.clone(),
            struct_req_methods: self.struct_req_methods.clone(),
            struct_protocols: self.struct_protocols.clone(),
            struct_derives_clone: self.struct_derives_clone.clone(),
            struct_decls: self.struct_decls.clone(),
            enum_decls: self.enum_decls.clone(),
            shared_dyn_traits: self.shared_dyn_traits.clone(),
            dyn_fact_pass: false,
            dyn_facts: Default::default(),
            trait_default_mutating: self.trait_default_mutating.clone(),
            trait_method_params: self.trait_method_params.clone(),
            closure_param_hints: std::cell::RefCell::new(std::collections::HashMap::new()),
            current_fn_type_bounds: self.current_fn_type_bounds.clone(),
            fn_var_params: self.fn_var_params.clone(),
            with_open_names: self.with_open_names.clone(),
            iterable_structs: self.iterable_structs.clone(),
            known_local_vars: self.known_local_vars.clone(),
            loop_entry_locals: self.loop_entry_locals.clone(),
            fn_handle_vars: self.fn_handle_vars.clone(),
            while_let_redirect: self.while_let_redirect.clone(),
            // A nested fn/closure body is its own Rust item — a bare `break` inside
            // it can never target an enclosing Boring loop (Rust itself rejects
            // that), so there is no outer while-let-shorthand loop for a `break`
            // emitted in here to sync back into. Always start clear, never inherited.
            while_let_break_sync: None,
            fn_returns_void: self.fn_returns_void,
            fn_declared_void: self.fn_declared_void,
            suppress_ok_wrap: false,
            trait_method_names: self.trait_method_names.clone(),
            trait_parents: self.trait_parents.clone(),
            type_traits: self.type_traits.clone(),
            downcast_traits: self.downcast_traits.clone(),
            any_cast_helper_emitted: self.any_cast_helper_emitted,
            trait_type_method_names: self.trait_type_method_names.clone(),
            user_conv_targets: self.user_conv_targets.clone(),
            string_arc_vars: self.string_arc_vars.clone(),
            impl_type_params: self.impl_type_params.clone(),
            fn_return_ty: self.fn_return_ty.clone(),
            expected_optional: self.expected_optional,
            newtype_types: self.newtype_types.clone(),
            newtype_inner: self.newtype_inner.clone(),
            var_newtype_type: self.var_newtype_type.clone(),
            stream_fns: self.stream_fns.clone(),
            stream_iter_fns: self.stream_iter_fns.clone(),
            stream_throws_fns: self.stream_throws_fns.clone(),
            stream_methods: self.stream_methods.clone(),
            stream_async_method_names: self.stream_async_method_names.clone(),
            stream_iter_methods: self.stream_iter_methods.clone(),
            stream_throws_methods: self.stream_throws_methods.clone(),
            has_streams: self.has_streams,
            channel_receivers: self.channel_receivers.clone(),
            string_channel_receivers: self.string_channel_receivers.clone(),
            channel_senders: self.channel_senders.clone(),
            oneshot_receivers: self.oneshot_receivers.clone(),
            oneshot_senders: self.oneshot_senders.clone(),
            broadcast_receivers: self.broadcast_receivers.clone(),
            broadcast_senders: self.broadcast_senders.clone(),
            watch_receivers: self.watch_receivers.clone(),
            watch_senders: self.watch_senders.clone(),
            join_handle_vars: self.join_handle_vars.clone(),
            throws_join_handle_vars: self.throws_join_handle_vars.clone(),
            trait_assoc_type_names: self.trait_assoc_type_names.clone(),
            inside_trait_impl: self.inside_trait_impl,
            match_subject_enum: self.match_subject_enum.clone(),
            var_types: self.var_types.clone(),
            var_scalar_types: self.var_scalar_types.clone(),
            var_init_exprs: self.var_init_exprs.clone(),
            var_std_types: self.var_std_types.clone(),
            external_rooted_locals: self.external_rooted_locals.clone(),
            string_vars: self.string_vars.clone(),
            str_index_cache_vars: self.str_index_cache_vars.clone(),
            struct_operator_methods: self.struct_operator_methods.clone(),
            struct_operator_param_types: self.struct_operator_param_types.clone(),
            var_struct_type: self.var_struct_type.clone(),
            type_table: self.type_table.clone(),
            type_table_mode: self.type_table_mode,
            type_scope: self.type_scope.clone(),
            built_struct_names: self.built_struct_names.clone(),
            built_locals: self.built_locals.clone(),
            built_local_types: self.built_local_types.clone(),
            built_scalar_types: self.built_scalar_types.clone(),
            built_std_types: self.built_std_types.clone(),
            built_inits: self.built_inits.clone(),
            built_binders: self.built_binders.clone(),
            cur_pos: std::cell::Cell::new(self.cur_pos.get()),
            walk_top_types: self.walk_top_types.clone(),
            decision_table: self.decision_table.clone(),
            fn_param_names: self.fn_param_names.clone(),
            user_defines_box: self.user_defines_box,
            user_defines_result: self.user_defines_result,
            struct_has_init_body: self.struct_has_init_body.clone(),
            struct_init_defaults: self.struct_init_defaults.clone(),
            struct_init_param_types: self.struct_init_param_types.clone(),
            struct_init_param_names: self.struct_init_param_names.clone(),
            global_var_types: self.global_var_types.clone(),
            global_var_inits: self.global_var_inits.clone(),
            global_vars_used_in_fns: self.global_vars_used_in_fns.clone(),
            global_lets_used_elsewhere: self.global_lets_used_elsewhere.clone(),
            global_string_const_names: self.global_string_const_names.clone(),
            optional_numeric_vars: self.optional_numeric_vars.clone(),
            always_none_vars: self.always_none_vars.clone(),
            fn_type_aliases: self.fn_type_aliases.clone(),
            non_fn_type_aliases: self.non_fn_type_aliases.clone(),
            current_fn_type_params: self.current_fn_type_params.clone(),
            struct_ext_method_overrides: self.struct_ext_method_overrides.clone(),
            rc_identity_vars: self.rc_identity_vars.clone(),
            boring_mod_names: self.boring_mod_names.clone(),
            // Share Rc so any set(true) in a sub is immediately visible in the parent —
            // fixes silent loss of feature flags when code using log/serde/etc. appears
            // inside try: blocks or other sub-transpiled contexts.
            uses_log: std::rc::Rc::clone(&self.uses_log),
            uses_thiserror: std::rc::Rc::clone(&self.uses_thiserror),
            uses_reqwest: self.uses_reqwest,
            current_trait_assoc_names: self.current_trait_assoc_names.clone(),
            cancellable_task_fns: self.cancellable_task_fns.clone(),
            cancel_token_vars: self.cancel_token_vars.clone(),
            in_cancellable_fn: self.in_cancellable_fn,
            uses_tokio_util: std::rc::Rc::clone(&self.uses_tokio_util),
            uses_serde: std::rc::Rc::clone(&self.uses_serde),
            uses_unicode: std::rc::Rc::clone(&self.uses_unicode),
            uses_introspect: std::rc::Rc::clone(&self.uses_introspect),
            uses_observed: std::rc::Rc::clone(&self.uses_observed),
            fn_overload_decls: self.fn_overload_decls.clone(),
            overloaded_fn_names: self.overloaded_fn_names.clone(),
            trait_borrow_facts: Default::default(),
            trait_borrow_resolved: self.trait_borrow_resolved,
            trait_borrowed_fns: self.trait_borrowed_fns.clone(),
            trait_borrowed_methods: self.trait_borrowed_methods.clone(),
            trait_borrowed_method_by_name: self.trait_borrowed_method_by_name.clone(),
            borrowed_def_methods: self.borrowed_def_methods.clone(),
            inferred_borrow_methods: self.inferred_borrow_methods.clone(),
            struct_method_overload_decls: self.struct_method_overload_decls.clone(),
            overloaded_method_keys: self.overloaded_method_keys.clone(),
            arc_qualified_types: self.arc_qualified_types.clone(),
            unit_enums: self.unit_enums.clone(),
            recursive_fields: self.recursive_fields.clone(),
            user_types: self.user_types.clone(),
            uses_local_channel: std::rc::Rc::clone(&self.uses_local_channel),
            uses_local_broadcast: std::rc::Rc::clone(&self.uses_local_broadcast),
            rc_vars: self.rc_vars.clone(),
            shared_ref_params: self.shared_ref_params.clone(),
            var_primitive_params: self.var_primitive_params.clone(),
            dyn_borrowed_vars: std::cell::RefCell::new(self.dyn_borrowed_vars.borrow().clone()),
            content_mutable_params: self.content_mutable_params.clone(),
            managed_mutex_vars: self.managed_mutex_vars.clone(),
            managed_mutex_fn_return_vars: self.managed_mutex_fn_return_vars.clone(),
            in_lhs_assign: std::cell::Cell::new(false),
            struct_type_param_names: self.struct_type_param_names.clone(),
            want_raw_option_pop: std::cell::Cell::new(false),
            want_raw_dict_get: std::cell::Cell::new(false),
            plain_kernel_let: std::cell::Cell::new(false),
            managed_refcell_vars: self.managed_refcell_vars.clone(),
            managed_param_shadows: self.managed_param_shadows.clone(),
            struct_method_return_types: self.struct_method_return_types.clone(),
            struct_method_throws: self.struct_method_throws.clone(),
            struct_method_names: self.struct_method_names.clone(),
            pending_pre_infer: Vec::new(),
            inferred_qualifiers: self.inferred_qualifiers.clone(),
            observed_locals: self.observed_locals.clone(),
            observed_fields: self.observed_fields.clone(),
            infer_local_actor_vars: std::collections::HashSet::new(),
            infer_local_shared_vars: std::collections::HashSet::new(),
            source_dir: self.source_dir.clone(),
            deps: self.deps.clone(),
            loaded: self.loaded.clone(),
            emitted_external_uses: self.emitted_external_uses.clone(),
            prelude_emitted: self.prelude_emitted,
            builtins_seeded: self.builtins_seeded,
            emitted_fn_sigs: self.emitted_fn_sigs.clone(),
            fn_current_params: self.fn_current_params.clone(),
            fn_current_param_lines: self.fn_current_param_lines.clone(),
            fn_current_param_cols: self.fn_current_param_cols.clone(),
            fn_current_params_mut: self.fn_current_params_mut.clone(),
            fn_current_params_rebind_only: self.fn_current_params_rebind_only.clone(),
            fn_current_params_lent: std::collections::HashSet::new(),
            unlent_method_params: self.unlent_method_params.clone(),
            unlent_probe: std::collections::HashSet::new(),
            last_use_sites: self.last_use_sites.clone(),
            ref_bound_vars: self.ref_bound_vars.clone(),
            letpat_ref_plans: std::collections::HashMap::new(),
            pinned_param_quals: self.pinned_param_quals.clone(),
            last_use_table: self.last_use_table.clone(),
            immutable_local_vars: self.immutable_local_vars.clone(),
            mut_local_vars: self.mut_local_vars.clone(),
            content_mutable_local_vars: self.content_mutable_local_vars.clone(),
            mut_checked_local_vars: self.mut_checked_local_vars.clone(),
            auto_ref_params: self.auto_ref_params.clone(),
            in_req_fn: self.in_req_fn,
            in_struct_method: self.in_struct_method,
            modules: Vec::new(),
            imported_programs: Vec::new(),
            lazy_vars: self.lazy_vars.clone(),
            lazy_var_types: self.lazy_var_types.clone(),
            callable_structs: self.callable_structs.clone(),
            kernel_decls: self.kernel_decls.clone(),
            kernel_vars: self.kernel_vars.clone(),
            gpu_resident_vars: self.gpu_resident_vars.clone(),
            fn_returns_resident: self.fn_returns_resident.clone(),
            fn_gpu_arg_params: self.fn_gpu_arg_params.clone(),
            gpu_struct_fields: self.gpu_struct_fields.clone(),
            fn_gpu_borrow_params: self.fn_gpu_borrow_params.clone(),
            current_fn_gpu_borrow_param_names: self.current_fn_gpu_borrow_param_names.clone(),
            fn_returns_resident_tuple: self.fn_returns_resident_tuple.clone(),
            resident_call_vars: self.resident_call_vars.clone(),
            current_fn_returns_resident: self.current_fn_returns_resident.clone(),
            current_fn_returns_resident_tuple: self.current_fn_returns_resident_tuple.clone(),
            current_fn_body: Vec::new(),
            current_fn_gpu_arg_params: self.current_fn_gpu_arg_params.clone(),
            current_fn_gpu_arg_param_names: self.current_fn_gpu_arg_param_names.clone(),
            is_gpu_target: self.is_gpu_target,
            gpu_device_only_fns: self.gpu_device_only_fns.clone(),
            currently_in_main: self.currently_in_main,
            static_backing_names: self.static_backing_names.clone(),
            user_top_level_names: self.user_top_level_names.clone(),
            gpu_main_emitted: std::cell::Cell::new(false),
            screen_setup_fields: std::cell::RefCell::new(Vec::new()),
            gpu_top_level_const_names: self.gpu_top_level_const_names.clone(),
        }
    }

    // ── Inline statement emit (for closures) ──────────────────────────────────

    pub(crate) fn emit_stmt_inline(&self, stmt: &Stmt) -> String {
        match stmt {
            // `Assign`/`QuestionAssign` are statement-like in Boring's own semantics —
            // never a value a caller reads — but some lowerings are non-unit Rust
            // expressions (`'atomic` `x += n` → `x.fetch_add(n, ..)`, which returns the
            // *previous* value; `lazy ?= v` → `x.get_or_init(|| v)`, which returns `&T`).
            // A trailing `;` here forces the block back to `()`, matching how a `def`
            // function with no declared return type already treats its own last
            // statement (see `emit_stmt.rs`'s "Void function or non-last" branch) — a
            // closure literal has no declared return type to consult, so this is the
            // only place that distinction can be recovered for it. Without it, a closure
            // literal like `(): counter += 1` (from `try_emit_observed_subscribe` or any
            // other consumer requiring a concrete `Fn()`/`FnMut()` bound) fails to compile
            // with E0308 the moment its body's last statement is one of these.
            Stmt::Expr(e) if matches!(&e.kind, ExprKind::Assign(_, _) | ExprKind::QuestionAssign(_, _)) => {
                format!("{};", self.emit_expr(e))
            }
            Stmt::Expr(e) => self.emit_expr(e),
            Stmt::Return(s) => match &s.value {
                Some(e) => format!("return {};", self.emit_expr(e)),
                None    => "return;".into(),
            },
            Stmt::Let(s) => {
                let kw = if s.binding.is_mutable() { "let mut" } else { "let" };
                let ty = s.ty.as_ref().map(|t| format!(": {}", self.emit_type(t))).unwrap_or_default();
                let value = s.value.as_ref().expect("invariant: Let statement in expression context must have an initializer value");
                // A declared type drives the same value conversion a non-closure typed `let`
                // gets (string literal -> Arc/Rc<str>, `[]`, `nil`, ...).
                let v = match &s.ty {
                    Some(t) => self.emit_let_value(Some(t), value),
                    None => self.emit_expr(value),
                };
                format!("{} {}{} = {};", kw, s.name, ty, v)
            }
            Stmt::If(s) => {
                // Emit if-expression inline using a sub-transpiler
                let mut sub = self.make_sub();
                sub.emit_if(s, false);
                sub.out.trim_end().to_string()
            }
            // Every other statement kind (`for`, `while`, `loop`, `LetDestructure`, ...)
            // goes through the regular statement emitter on a sub-transpiler — a
            // placeholder comment here silently dropped the whole statement (e.g. a
            // multi-statement closure whose body is a `for` loop became `|x| { }`).
            _ => {
                let mut sub = self.make_sub();
                sub.emit_stmt(stmt, false);
                sub.out.trim_end().to_string()
            }
        }
    }

    // ── Variable/builtin name mapping ─────────────────────────────────────────

    // ─── Built-in `fs` module ─────────────────────────────────────────────────
    //
    // `fs.read("path")` etc.  In async contexts emits tokio::fs; otherwise std::fs.
    // All fallible operations add `?` in throws/try_body, `.unwrap()` otherwise, or
    // `.ok()` for `try?` (see `emit_fs_call_try_optional`).
    //
    // `emit_fs_call_bare` builds every fallible operation as a single, self-contained
    // `Result<T, io::Error>`-typed Rust expression with NO trailing `?`/`.unwrap()`/
    // `.ok()` — every caller (this fn, and `emit_fs_call_try_optional`) applies exactly
    // one suffix on top. This used to be inverted (each match arm baked its own `?` or
    // `.unwrap()` in, sometimes deep inside a `{ let x = …; transform(x) }` block whose
    // *outer* value wasn't a `Result` at all) which made `try? fs.read(path)` etc. add a
    // second, incompatible layer of handling on top of the first — see
    // docs/try-wrap-double-handling-bug.md. Rewriting `read`/`readLines`/`list` to end
    // in `.map(...)`/`.and_then(...)` instead of an internal `?`/`.unwrap()` means the
    // *whole* expression is always a real `Result`, so one suffix at the call site is
    // always enough and always correct — including a `.ok()` that gracefully yields
    // `None` on a real failure instead of panicking.

    pub(crate) fn emit_fs_call(&self, method: &str, args: &[Arg]) -> String {
        match method {
            // Never fallible — no Result involved, nothing for `?`/`.unwrap()` to attach to.
            "exists" | "isDir" | "isFile" => self.emit_fs_infallible_call(method, args),
            _ => {
                let bare = self.emit_fs_call_bare(method, args);
                if self.in_throws || self.in_try_body {
                    format!("({})?", bare)
                } else {
                    format!("({}).unwrap()", bare)
                }
            }
        }
    }

    /// `try? fs.X(...)` — the graceful, panic-free counterpart to `emit_fs_call`. Reuses
    /// the same bare `Result`-typed expression and applies exactly one `.ok()`, so a real
    /// read/write/etc. failure becomes `None` instead of the `.unwrap()`-based panic
    /// `emit_fs_call`'s plain form would otherwise produce (see module doc comment above
    /// and docs/try-wrap-double-handling-bug.md).
    pub(crate) fn emit_fs_call_try_optional(&self, method: &str, args: &[Arg]) -> String {
        match method {
            // Not fallible in the first place — pass through unchanged (there's no
            // Result to turn into an Option; `try?` on these isn't meaningful, but this
            // at least avoids emitting a bogus extra `.ok()` on a bare `bool`).
            "exists" | "isDir" | "isFile" => self.emit_fs_infallible_call(method, args),
            _ => {
                let bare = self.emit_fs_call_bare(method, args);
                format!("({}).ok()", bare)
            }
        }
    }

    /// `fs.exists`/`fs.isDir`/`fs.isFile` — always return `bool` directly, never a `Result`.
    fn emit_fs_infallible_call(&self, method: &str, args: &[Arg]) -> String {
        let a = |i: usize| -> String {
            args.get(i).map(|a| self.emit_expr(&a.value)).unwrap_or_default()
        };
        let pth = |i: usize| -> String { format!("&*({})", a(i)) };
        match method {
            "exists" => {
                let path = pth(0);
                if self.in_async {
                    format!("tokio::fs::metadata({}).await.is_ok()", path)
                } else {
                    format!("std::path::Path::new({}).exists()", path)
                }
            }
            "isDir" => format!("std::path::Path::new({}).is_dir()", pth(0)),
            "isFile" => format!("std::path::Path::new({}).is_file()", pth(0)),
            _ => unreachable!("emit_fs_infallible_call called with fallible method {method}"),
        }
    }

    /// Builds one `fs.<method>(...)` call as a bare `Result<T, io::Error>`-typed Rust
    /// expression — no `?`, `.unwrap()`, or `.ok()` suffix. See the module doc comment
    /// on `emit_fs_call` above for why every method is built this way now.
    pub(crate) fn emit_fs_call_bare(&self, method: &str, args: &[Arg]) -> String {
        // Await suffix only — error propagation is left to the caller (see above).
        // We always emit tokio::fs in Boring — all programs run under tokio.
        let aw = if self.in_async { ".await" } else { "" };

        // Shorthand: emit the i-th arg value as an expression.
        let a = |i: usize| -> String {
            args.get(i).map(|a| self.emit_expr(&a.value)).unwrap_or_default()
        };

        // Path args go through functions bound on `impl AsRef<Path>` — `Rc<str>`/`Arc<str>`
        // (boring's `string`) only implements `AsRef<str>`, not `AsRef<Path>`, so a bare
        // string *variable* (unlike a `&'static str` literal) fails to compile. Deref-reborrow
        // to `&str` first, which does implement `AsRef<Path>` — harmless on literals too.
        let pth = |i: usize| -> String { format!("&*({})", a(i)) };

        // Which fs module to use (tokio for async, std for sync).
        let fs_mod = if self.in_async { "tokio::fs" } else { "std::fs" };
        let p = self.str_ptr();

        match method {
            // fs.read("path") → Result<Arc<str>, io::Error>
            "read" => {
                let path = pth(0);
                format!(
                    "{}::read_to_string({}){aw}.map(|__boring_s| {p}::<str>::from(__boring_s.as_str()))",
                    fs_mod, path, aw = aw, p = p
                )
            }

            // fs.readLines("path") → Result<Vec<Arc<str>>, io::Error>
            "readLines" => {
                let path = pth(0);
                format!(
                    "{}::read_to_string({}){aw}.map(|__boring_s| __boring_s.lines().map(|l| {p}::<str>::from(l)).collect::<Vec<{p}<str>>>())",
                    fs_mod, path, aw = aw, p = p
                )
            }

            // fs.write("path", content) → Result<(), io::Error>
            "write" => {
                let path    = pth(0);
                let content = a(1);
                // content is Arc<str>; Deref<Target=str> → .as_bytes() works.
                format!("{}::write({}, ({}).as_bytes()){aw}", fs_mod, path, content, aw = aw)
            }

            // fs.append("path", content) → Result<(), io::Error> — OpenOptions::append
            "append" => {
                let path    = pth(0);
                let content = a(1);
                if self.in_async {
                    format!(
                        "{{ use tokio::io::AsyncWriteExt as _; match {}::OpenOptions::new().append(true).create(true).open({}).await {{ Ok(mut __boring_f) => __boring_f.write_all(({}).as_bytes()).await, Err(__boring_e) => Err(__boring_e), }} }}",
                        fs_mod, path, content
                    )
                } else {
                    format!(
                        "{{ use std::io::Write as _; std::fs::OpenOptions::new().append(true).create(true).open({}).and_then(|mut __boring_f| __boring_f.write_all(({}).as_bytes())) }}",
                        path, content
                    )
                }
            }

            // fs.mkdir("path") → Result<(), io::Error> — create_dir_all
            "mkdir" => {
                let path = pth(0);
                format!("{}::create_dir_all({}){aw}", fs_mod, path, aw = aw)
            }

            // fs.remove("path") → Result<(), io::Error> — remove file or directory tree
            "remove" => {
                let path = pth(0);
                // Smart remove: directory tree if it's a dir, single file otherwise.
                // Both branches are bare Results — the whole if/else is Result<(), io::Error>.
                if self.in_async {
                    format!(
                        "{{ if std::path::Path::new({path}).is_dir() {{ tokio::fs::remove_dir_all({path}).await }} else {{ tokio::fs::remove_file({path}).await }} }}",
                        path = path
                    )
                } else {
                    format!(
                        "{{ if std::path::Path::new({path}).is_dir() {{ std::fs::remove_dir_all({path}) }} else {{ std::fs::remove_file({path}) }} }}",
                        path = path
                    )
                }
            }

            // fs.rename("old", "new") / fs.move(...) → Result<(), io::Error>
            "rename" | "move" => {
                let from = pth(0);
                let to   = pth(1);
                format!("{}::rename({}, {}){aw}", fs_mod, from, to, aw = aw)
            }

            // fs.copy("src", "dst") → Result<(), io::Error>
            // std::fs::copy/tokio::fs::copy return u64 (bytes copied); discard it via .map
            // so the bare expression stays a plain Result<(), io::Error> like the rest.
            "copy" => {
                let from = pth(0);
                let to   = pth(1);
                format!("{}::copy({}, {}){aw}.map(|_| ())", fs_mod, from, to, aw = aw)
            }

            // fs.list("path") → Result<Vec<Arc<str>>, io::Error> of entry names
            "list" => {
                if self.in_async {
                    let path = pth(0);
                    format!(
                        "{{ async {{ let mut __boring_dir = {}::read_dir({}).await?; let mut __boring_entries: Vec<{p}<str>> = Vec::new(); while let Some(__boring_e) = __boring_dir.next_entry().await? {{ __boring_entries.push({p}::<str>::from(__boring_e.file_name().to_string_lossy().as_ref())); }} Ok::<_, std::io::Error>(__boring_entries) }}.await }}",
                        fs_mod, path, p = p
                    )
                } else {
                    let path = pth(0);
                    format!(
                        "{}::read_dir({}).map(|__boring_dir| __boring_dir.filter_map(|e| e.ok()).map(|e| {p}::<str>::from(e.file_name().to_string_lossy().as_ref())).collect::<Vec<{p}<str>>>())",
                        fs_mod, path, p = p
                    )
                }
            }

            // fs.readBytes("path") → Result<Vec<u8>, io::Error>, matching boring's [uint8]
            // directly — no per-element widening needed since uint8 is a real 1-byte type.
            "readBytes" => {
                let path = pth(0);
                format!("{}::read({}){aw}", fs_mod, path, aw = aw)
            }

            // fs.writeBytes("path", bytes) → Result<(), io::Error> — bytes is already Vec<u8> ([uint8]).
            "writeBytes" => {
                let path  = pth(0);
                let bytes = a(1);
                format!("{}::write({}, &{}){aw}", fs_mod, path, bytes, aw = aw)
            }

            // Fallback: emit as a generic path call
            other => {
                let vals: Vec<String> = args.iter().map(|a| self.emit_expr(&a.value)).collect();
                format!("{}::{}({}){aw}", fs_mod, other, vals.join(", "), aw = aw)
            }
        }
    }

    pub(crate) fn map_builtin_var(&self, name: &str) -> String {
        match name {
            "PI"  => "PI".into(),
            "E"   => "E".into(),
            "TAU" => "TAU".into(),
            "INF" => "f64::INFINITY".into(),
            "NAN" => "f64::NAN".into(),
            "nil" => "None".into(),
            "self" => "self".into(),
            n => {
                // Global mutable var accessed anywhere (both functions and main):
                // emit as `NAME.lock().unwrap().clone()`.
                if self.global_vars_used_in_fns.contains(n) {
                    let static_name = n.to_uppercase();
                    // Scoped read: the guard is dropped at the inner `;`, so an expression
                    // that reads the same global twice (`g * 2 + g`) doesn't hold two
                    // guards of one non-reentrant Mutex at once.
                    return format!("{{ let __a = {}.lock().unwrap_or_else(|e| e.into_inner()).clone(); __a }}", static_name);
                }
                // GPU-target top-level scalar const, uppercased at emission (see
                // `emit_item`'s `Item::Let` case) to avoid colliding with a same-named fn
                // parameter elsewhere in the file. A genuine local of the same name in
                // THIS scope (e.g. a fn parameter actually called `width`) must still
                // shadow it, matching ordinary Rust scoping -- only rewrite when there
                // isn't one.
                if self.gpu_top_level_const_names.contains(n) && !self.known_local_vars.contains(n) {
                    return n.to_uppercase();
                }
                // Bare PascalCase enum variant not in known_local_vars — qualify it.
                // e.g. `Nil` (Value::Nil) or `Uninitialized` (Value::Uninitialized)
                if n.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                    && !self.known_local_vars.contains(n)
                    && !self.struct_fields.contains_key(n)
                {
                    if let Some(enum_type) = self.enum_variants.get(n) {
                        return format!("{}::{}", enum_type, n);
                    }
                }
                escape_rust_keyword(n)
            }
        }
    }
}


/// `Expr::len` sentinel on the receiver of a `state_slot_value_expr` rewrite.
const STATE_SLOT_RECEIVER: usize = usize::MAX;

fn is_auto_ref_param(ty: Option<&Type>) -> bool {
    matches!(ty,
        Some(Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::Guard)) |
        Some(Type::Qualified(_, OwnerQual::Weak)) |
        // `'observed` param (docs/book.md's "'observed" section, function/method
        // parameter support) — `BoringObserved<V>` is a plain struct (never itself
        // Rc/Arc-wrapped, unlike 'actor/'guard directly), but the same "structs are
        // always passed by reference automatically" rule applies, and matters more
        // here than usual: passing it by value would move the caller's binding away,
        // breaking the ordinary pattern of subscribing then continuing to mutate it
        // from the caller's own scope.
        Some(Type::Qualified(_, OwnerQual::Observed))
    )
}

/// Returns true if the param type is an unqualified Named type whose name is a known actor-source type.
/// These are emitted as `&Arc<Mutex<T>>` by qualifier inference, so call sites must add `&`.
fn is_unqualified_actor_source_param(ty: Option<&Type>, actor_source_types: &std::collections::HashSet<String>) -> bool {
    match ty {
        Some(Type::Named(n)) => actor_source_types.contains(n.as_str()),
        _ => false,
    }
}

/// Returns true when param_ty is a primitive Copy type that never needs .clone().
fn param_ty_is_copy(ty: Option<&Type>) -> bool {
    matches!(ty,
        Some(Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64 | Type::Bool
            | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
            | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128) |
        Some(Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut))
    )
}

/// `T` of a `Slot<T>` (any `mut`/qualifier wrapping), else `None`.
fn slot_value_type(ty: &Type) -> Option<Type> {
    match ty {
        Type::Mut(t) | Type::Qualified(t, _) => slot_value_type(t),
        Type::Generic(g, args) if g == "Slot" && args.len() == 1 => Some(args[0].clone()),
        _ => None,
    }
}
