use super::*;
use super::Transpiler;
use super::helpers::*;

fn field_is_boxed_trait<'a>(
    ty: &'a Type,
    trait_method_names: &std::collections::HashMap<String, std::collections::HashSet<String>>,
) -> Option<&'a str> {
    match ty {
        Type::Optional(inner) => field_is_boxed_trait(inner.without_mut(), trait_method_names),
        Type::Named(n) if trait_method_names.contains_key(n.as_str()) => Some(n.as_str()),
        Type::Qualified(inner, OwnerQual::Owned) => match inner.as_ref() {
            Type::Named(n) if trait_method_names.contains_key(n.as_str()) => Some(n.as_str()),
            _ => None,
        },
        _ => None,
    }
}

impl Transpiler {

    /// True when some field of `s` has a type with no `Clone`/`PartialEq` (atomics, boxed trait
    /// objects, dyn-holding structs) — such a struct drops those derives.
    pub(crate) fn struct_has_non_clone_field(&self, s: &StructDecl) -> bool {
        const NON_CLONE_TYPES: &[&str] = &[
            "AtomicUsize", "AtomicIsize", "AtomicU8", "AtomicU16", "AtomicU32", "AtomicU64",
            "AtomicI8", "AtomicI16", "AtomicI32", "AtomicI64", "AtomicBool",
        ];
        s.fields.iter().any(|f| {
            // `mut AtomicUsize` (docs/book.md) wraps the field type in
            // `Type::Mut` to unlock `.fetch_add()`-style calls in Boring's own
            // content-mutation bookkeeping — peel it off first so a `mut`-qualified
            // atomic field is still recognized here, same as a bare one.
            let mut ty = &f.ty;
            while let Type::Mut(inner) = ty { ty = inner; }
            matches!(ty, Type::Named(n) if NON_CLONE_TYPES.contains(&n.as_str()))
                // `[Trait]` (dynamic dispatch, `Vec<Box<dyn Trait>>` — docs/book.md
                // "Traits as types") — same non-Clone/non-PartialEq problem as an
                // atomic field above: `Box<dyn Trait>` has no object-safe blanket
                // `Clone`/`PartialEq` impl, so a struct holding one can't derive
                // either without a compile error.
                || matches!(ty, Type::Array(elem) if matches!(
                    elem.without_mut(), Type::Named(n) if self.trait_method_names.contains_key(n.as_str())))
                || field_is_boxed_trait(ty, &self.trait_method_names).is_some()
                || self.type_holds_dyn(ty, false, &mut vec![s.name.clone()])
                // `TcpStream`/`File`/... directly or inside a collection (`{int=TcpStream}`).
                || self.type_holds_external_non_clone(ty)
        })
        }

    /// Whether `ty` is, or holds by value (optional/array/set/dict/tuple/owned), a std type from
    /// `EXTERNAL_NON_CLONE_TYPES`. A shared handle (`'actor`/`'shared`/`'weak`) is `Clone`
    /// whatever it wraps, so it stops the search.
    pub(crate) fn type_holds_external_non_clone(&self, ty: &Type) -> bool {
        match ty {
            Type::Mut(i) | Type::Optional(i) | Type::Array(i) | Type::ArrayN(i, _) | Type::Set(i) =>
                self.type_holds_external_non_clone(i),
            Type::Dict(k, v) => self.type_holds_external_non_clone(k) || self.type_holds_external_non_clone(v),
            Type::Tuple(es) => es.iter().any(|e| self.type_holds_external_non_clone(e)),
            Type::Qualified(i, q) => !matches!(q, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Shared | OwnerQual::Weak)
                && self.type_holds_external_non_clone(i),
            _ => self.is_external_non_clone_type(Some(ty)),
        }
    }

    /// True when the `#[derive(..)]` the struct `name` ends up with lacks `PartialEq` — decided
    /// from its own fields (same rules `emit_struct` applies) and transitively from the structs
    /// its fields hold. Recursive types are assumed derivable until a field proves otherwise.
    pub(crate) fn struct_lacks_partial_eq(&self, name: &str, visiting: &mut Vec<String>) -> bool {
        if visiting.iter().any(|v| v == name) { return false; }
        let Some(s) = self.struct_decls.get(name) else { return false };
        if s.attrs.iter().any(|a| a.name == "derive") {
            return !s.attrs.iter().filter(|a| a.name == "derive")
                .flat_map(|a| a.args.iter()).any(|a| a == "PartialEq")
                && !s.protocols.iter().any(|p| p == "PartialEq");
        }
        if self.struct_local_drops_partial_eq(s) { return true; }
        visiting.push(name.to_string());
        let r = s.fields.iter().any(|f| self.type_lacks_partial_eq(&f.ty, visiting));
        visiting.pop();
        r
    }

    /// True when a value of type `ty` can't be compared with `==` because a user struct it
    /// (transitively) holds doesn't derive `PartialEq`.
    pub(crate) fn type_lacks_partial_eq(&self, ty: &Type, visiting: &mut Vec<String>) -> bool {
        match ty {
            Type::Mut(i) | Type::Optional(i) | Type::Array(i) | Type::ArrayN(i, _) | Type::Set(i)
            | Type::Qualified(i, _) => self.type_lacks_partial_eq(i, visiting),
            Type::Dict(k, v) => self.type_lacks_partial_eq(k, visiting) || self.type_lacks_partial_eq(v, visiting),
            Type::Tuple(es) => es.iter().any(|e| self.type_lacks_partial_eq(e, visiting)),
            Type::Named(n) | Type::TypeParam(n) => self.struct_lacks_partial_eq(n, visiting),
            _ => false,
        }
    }

    /// True when the struct `name` ends up WITHOUT `Eq + Hash` (so a `HashSet<Name>` /
    /// `HashMap<Name, _>` over it can't compile). Auto-derived structs get `Eq, Hash` exactly when
    /// they get `PartialEq` and every field type is hashable (`type_lacks_hash`); an explicit
    /// `@derive(...)` is taken at its word (it must list `Hash`).
    pub(crate) fn struct_lacks_hash(&self, name: &str, visiting: &mut Vec<String>) -> bool {
        if visiting.iter().any(|v| v == name) { return false; }
        let Some(s) = self.struct_decls.get(name) else { return true };
        if s.is_native { return true; }
        if s.attrs.iter().any(|a| a.name == "derive") {
            return !s.attrs.iter().filter(|a| a.name == "derive")
                .flat_map(|a| a.args.iter()).any(|a| a == "Hash")
                && !s.protocols.iter().any(|p| p == "Hash");
        }
        if self.struct_lacks_partial_eq(name, &mut vec![]) { return true; }
        // A `transient` field is a `Cell`/`RefCell`, which has no `Hash`.
        if s.fields.iter().any(|f| f.transient) { return true; }
        // So is an inferred lock handle (`Rc<RefCell<T>>` single-threaded: `PartialEq` but no `Hash`).
        if s.fields.iter().any(|f| self.field_is_lock_handle(&s.name, &f.name)) { return true; }
        visiting.push(name.to_string());
        let r = s.fields.iter().any(|f| self.type_lacks_hash(&f.ty, visiting));
        visiting.pop();
        r
    }

    /// True when the (non-unit) enum `name` ends up WITHOUT `Eq + Hash`: it derives them exactly
    /// when `emit_enum`'s auto-derive does (no actor/guard/shared field, every variant field type
    /// hashable); an explicit `@derive(...)` must list `Hash` itself.
    pub(crate) fn enum_lacks_hash(&self, name: &str, visiting: &mut Vec<String>) -> bool {
        if visiting.iter().any(|v| v == name) { return false; }
        let Some(e) = self.enum_decls.get(name) else { return true };
        if e.is_native || !e.type_params.is_empty() { return true; }
        if e.attrs.iter().any(|a| a.name == "derive") {
            return !e.attrs.iter().filter(|a| a.name == "derive")
                .flat_map(|a| a.args.iter()).any(|a| a == "Hash")
                && !e.protocols.iter().any(|p| p == "Hash");
        }
        self.enum_fields_lack_hash(e, visiting)
    }

    /// The field-based half of `enum_lacks_hash` (ignores attrs): some variant field isn't hashable.
    fn enum_fields_lack_hash(&self, e: &EnumDecl, visiting: &mut Vec<String>) -> bool {
        if e.is_native || !e.type_params.is_empty() { return true; }
        visiting.push(e.name.clone());
        let r = e.variants.iter().any(|v| v.fields.iter().any(|f| self.type_lacks_hash(&f.ty, visiting)));
        visiting.pop();
        r
    }

    /// Whether `emit_enum` should add `Eq, Hash` to its auto-derive (explicit `Eq`/`Hash` in a
    /// user `@derive` would otherwise be derived twice).
    fn enum_auto_eq_hash(&self, e: &EnumDecl) -> bool {
        !e.attrs.iter().filter(|a| a.name == "derive").flat_map(|a| a.args.iter())
            .any(|a| a == "Eq" || a == "Hash")
            && !e.protocols.iter().any(|p| p == "Eq" || p == "Hash")
            && !self.enum_fields_lack_hash(e, &mut vec![])
    }

    /// True when a value of type `ty` can't be `Hash`ed in the generated Rust: floats (not `Eq`/`Hash`
    /// in Rust), sets/dicts, actor/guard handles, and any user type that doesn't derive `Eq + Hash`.
    /// Unknown (external) types count as unhashable — the derive is simply withheld.
    pub(crate) fn type_lacks_hash(&self, ty: &Type, visiting: &mut Vec<String>) -> bool {
        match ty {
            Type::Mut(i) | Type::Optional(i) | Type::Array(i) | Type::ArrayN(i, _) => self.type_lacks_hash(i, visiting),
            Type::Qualified(i, q) if matches!(q, OwnerQual::Shared) || q.is_owned_or_new() => self.type_lacks_hash(i, visiting),
            Type::Tuple(es) => es.iter().any(|e| self.type_lacks_hash(e, visiting)),
            Type::Int | Type::Uint | Type::Uint8 | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64
            | Type::Int128 | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128 | Type::Str | Type::Bool => false,
            Type::Named(n) => match n.as_str() {
                "int" | "uint" | "string" | "bool" | "char" | "int8" | "int16" | "int32" | "int64" | "int128"
                | "uint8" | "uint16" | "uint32" | "uint64" | "uint128" => false,
                _ if self.struct_decls.contains_key(n.as_str()) => self.struct_lacks_hash(n, visiting),
                _ if self.unit_enums.contains(n.as_str()) => false,
                _ if self.enum_decls.contains_key(n.as_str()) => self.enum_lacks_hash(n, visiting),
                _ => true,
            },
            _ => true,
        }
    }

    /// A field whose qualifier was inferred (not written) to a lock handle.
    fn field_is_lock_handle(&self, strukt: &str, field: &str) -> bool {
        let k = format!("{}::{}", strukt, field);
        self.struct_mutex_fields.contains(&k) || self.struct_mutex_task_fields.contains(&k)
            || self.struct_rwlock_fields.contains(&k) || self.struct_rwlock_task_fields.contains(&k)
    }

    /// The field-local reasons an auto-derived struct drops `PartialEq` (mirrors the branch
    /// chain in `emit_struct`; the transitive reason is `struct_lacks_partial_eq`).
    fn struct_local_drops_partial_eq(&self, s: &StructDecl) -> bool {
        let has_fn_field = s.fields.iter().any(|f| self.resolve_fn_field_type(&f.ty).is_some() || self.resolve_opt_fn_field_type(&f.ty).is_some() || self.resolve_fn_coll_field_type(&f.ty).is_some());
        if has_fn_field || self.struct_has_non_clone_field(s) { return true; }
        let has_custom_cmp = ["eq", "ne", "lt", "le", "gt", "ge"].iter().any(|m| {
            self.struct_operator_methods.contains(&format!("{}::{}", s.name, m))
        });
        let has_sync_mutex_field = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi)
            && (s.fields.iter().any(|f| Self::holds_lock_handle(&f.ty) || self.holds_managed_owned(&f.ty) || self.field_is_lock_handle(&s.name, &f.name)) || s.fields.iter().any(|f| {
                self.observed_fields.get(&format!("{}::{}", s.name, f.name))
                    .is_some_and(|(_, base)| matches!(base,
                        OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask))
            }));
        let has_shared_dyn_field = s.fields.iter()
            .any(|f| self.type_holds_shared_dyn(&f.ty, false, &mut vec![s.name.clone()]));
        has_custom_cmp || has_sync_mutex_field || has_shared_dyn_field
    }

    /// A declaration with no type annotation reached an emitter that needs one: report it
    /// (instead of writing a `/* unknown */` placeholder into the Rust output) and return `_`.
    pub(crate) fn missing_type_error(&self, name: &str, line: usize, col: usize, what: &str) -> String {
        self.push_error(line, col, format!(
            "{} `{}` has no type and none can be inferred here — add an explicit type annotation (`{}: T`)",
            what, name, name,
        ));
        "_".to_string()
    }

    pub(crate) fn emit_struct(&mut self, s: &StructDecl) {
        if s.is_view {
            // Parsed and checked, but not lowered yet (draft, "Implementation sequence", step 1):
            // emitting it as a plain struct would produce invalid Rust (`impl View` has no definition).
            self.push_error(s.line, s.col, format!(
                "`view {}` cannot be transpiled yet: view lowering (state slots, bindings, the UI runtime) \
                 is not implemented — `view` declarations currently only parse and type-check",
                s.name,
            ));
            return;
        }
        if s.is_native { return; }
        // Auto-derive Clone (and Debug) for all structs so that Vec<Struct>.iter().cloned()
        // and {:?} format work without requiring explicit annotations.
        // Skip Clone when any field has a known non-Clone type (e.g. AtomicUsize/AtomicI64).
        let has_derive = s.attrs.iter().any(|a| a.name == "derive");
        // Header protocols (`struct X as Trait1, Trait2:`) that are known derive macros
        // (built-in `KNOWN_DERIVABLE_TRAITS` or the project's `boring.toml` `[derives]`
        // supplement) are routed into the derive list below instead of the header-conformance
        // `impl Trait for X { ... }` loop further down — see `is_known_derivable_trait`'s doc
        // comment for why (no method body exists for a proc-macro-derived trait to attach to).
        let (proto_derive_names, proto_impl_names): (Vec<String>, Vec<String>) = s.protocols
            .iter()
            .filter(|p| !(self.config.ecs_backend == EcsBackend::Boring && matches!(p.as_str(), "Deref" | "DerefMut")))
            .cloned()
            .partition(|p| self.is_known_derivable_trait(p) || (self.config.ecs_backend == EcsBackend::Bevy && matches!(p.as_str(), "Event" | "Resource" | "Component" | "Deref" | "DerefMut")));
        // `Introspect` is neither a real `#[derive(...)]` macro nor a custom trait whose
        // methods the user wrote by hand — its `impl` body is synthesized directly from
        // `s.fields` (see `emit_introspect_struct_impl`), so it's pulled out of
        // `proto_impl_names` before that loop (further down) re-emits user-written methods
        // for every remaining header protocol.
        let (has_introspect, proto_impl_names): (Vec<String>, Vec<String>) = proto_impl_names
            .into_iter()
            .partition(|p| p == "Introspect");
        let has_introspect = !has_introspect.is_empty();
        let mut derive_names: Vec<String> = if has_derive {
            // Merge every explicit `@derive(...)` attr's args verbatim (preserves user order),
            // then qualify any bare Serialize/Deserialize — see `qualify_serde_derive_args`.
            let raw: Vec<String> = s.attrs.iter()
                .filter(|a| a.name == "derive")
                .flat_map(|a| a.args.iter().cloned())
                .collect();
            let mut args = self.qualify_serde_derive_args(&raw, s.line, s.col);
            // `Eq`/`Hash`/`Ord`/`PartialOrd` all need `PartialEq` on every field type too.
            if s.fields.iter().any(|f| self.type_lacks_partial_eq(&f.ty, &mut vec![s.name.clone()])) {
                args.retain(|a| !matches!(a.as_str(), "PartialEq" | "Eq" | "Hash" | "Ord" | "PartialOrd"));
            }
            if self.config.ecs_backend == EcsBackend::Boring
                && (s.is_resource || s.is_component || s.protocols.iter().any(|p| p == "Resource" || p == "Component"))
            {
                if !args.iter().any(|a| a == "Clone") {
                    args.push("Clone".to_string());
                }
                if !args.iter().any(|a| a == "Default") {
                    args.push("Default".to_string());
                }
            }
            args
        } else {
            // A single (non-array) field whose own type is a trait name — bare
            // (`Greeter greeter`) or `'owned`-qualified (`Greeter'owned greeter`) — also
            // renders to `Box<dyn Trait>` (see `emit_field_type`/`emit_type`'s Priority-4
            // "dyn Trait positions" rule), same object-safe-derive problem as a `[Trait]`
            // array field just below. Confirmed via a real `cargo build` on a plain
            // `Greeter'owned greeter` field: E0277 (`dyn Greeter: Clone`/`Debug` not
            // satisfied) and E0369 (`PartialEq`), same as the array case.
            let has_non_clone_field = self.struct_has_non_clone_field(s);
            // `Box<dyn Trait>: Debug` (needed for the struct's own auto-derived `Debug`,
            // kept below even when `has_non_clone_field` drops `Clone`/`PartialEq`) only
            // holds when `Trait` itself requires `Debug` (directly or transitively via its
            // own supertraits — see `trait_requires_debug`). A `[Trait]` field (or a single
            // bare/`'owned` trait field, see `field_is_boxed_trait` above) whose trait
            // doesn't guarantee that must drop `Debug` too, or the struct's `#[derive(Debug)]`
            // fails to compile the same way an unconditional `Clone`/`PartialEq` would.
            let has_non_debug_trait_array_field = s.fields.iter().any(|f| {
                let mut ty = &f.ty;
                while let Type::Mut(inner) = ty { ty = inner; }
                matches!(ty, Type::Array(elem) if matches!(elem.without_mut(),
                    Type::Named(n) if self.trait_method_names.contains_key(n.as_str())
                        && !self.trait_requires_debug(n.as_str())))
                    || field_is_boxed_trait(ty, &self.trait_method_names).is_some_and(|n| !self.trait_requires_debug(n))
                    || self.type_holds_dyn(ty, true, &mut vec![s.name.clone()])
            });
            // `Arc<dyn Trait>` (a shared trait object, see `share_dyn_traits.rs`) is `Clone` but has
            // no `PartialEq`, and `Debug` only when the trait requires it.
            let has_shared_dyn_field = s.fields.iter()
                .any(|f| self.type_holds_shared_dyn(&f.ty, false, &mut vec![s.name.clone()]));
            let has_non_debug_shared_dyn = s.fields.iter()
                .any(|f| self.type_holds_shared_dyn(&f.ty, true, &mut vec![s.name.clone()]));
            // Don't derive PartialEq when the struct has any comparison operator method —
            // emit_operator_trait_impls will generate PartialEq/PartialOrd impls that would conflict.
            let has_custom_cmp = ["eq", "ne", "lt", "le", "gt", "ge"].iter().any(|m| {
                self.struct_operator_methods.contains(&format!("{}::{}", s.name, m))
            });
            // In non-async multi-thread mode, actor fields map to Arc<std::sync::Mutex<T>> which
            // does NOT implement PartialEq — skip the derive to avoid a compile error.
            // `'actor'observed`/`'guard'observed` fields have the exact same problem one
            // level down (docs/book.md's "'observed" section): `BoringObserved<V>`'s own
            // manual `PartialEq` (`emit_observed_derived_impls`, `mod.rs`) requires
            // `V: PartialEq`, and `V` is `Arc<Mutex<T>>`/`Arc<RwLock<T>>` here, same as a
            // plain (non-observed) actor/guard field — `Self::is_arc_qualified` alone
            // doesn't see it (it matches the field's OUTER qualifier directly, which is
            // `Observed`, not `Actor`/`Guard`), so it's checked separately via
            // `observed_fields` rather than trying to make `is_arc_qualified` itself
            // recurse through an extra `Observed` layer.
            // Any lock handle drops it, the `tokio` ones of a program with tasks as well as the std
            // ones (neither `Arc<Mutex<T>>` nor `Arc<RwLock<T>>` is `PartialEq`), `'task` variants included.
            let has_sync_mutex_field = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi)
                && (s.fields.iter().any(|f| Self::holds_lock_handle(&f.ty) || self.holds_managed_owned(&f.ty) || self.field_is_lock_handle(&s.name, &f.name)) || s.fields.iter().any(|f| {
                    self.observed_fields.get(&format!("{}::{}", s.name, f.name))
                        .is_some_and(|(_, base)| matches!(base,
                            OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask))
                }));
            // Constructed somewhere with the `_` fill-rest marker (`Transform(x = 1.0, _)`,
            // see `helpers::collect_default_rest_targets`) → that call lowers to a trailing
            // `..Default::default()`, so the struct needs `Default` too.
            let is_boring_ecs_handle = self.config.ecs_backend == EcsBackend::Boring
                && !s.type_params.is_empty()
                && matches!(s.name.as_str(), "Handle" | "Assets" | "MeshMaterial2d" | "MeshMaterial3d" | "ButtonInput" | "MessageReader");
            let all_fields_have_default = s.fields.iter().all(|f| f.default.is_some() || matches!(&f.ty, Type::Optional(_)));
            let needs_default = !is_boring_ecs_handle && (self.structs_needing_default.contains(&s.name)
                || (self.config.ecs_backend == EcsBackend::Boring
                    && all_fields_have_default
                    && (s.is_resource
                        || s.is_component
                        || s.protocols.iter().any(|p| p == "Resource" || p == "Component")
                        || s.name.starts_with("Handle_")
                        || matches!(s.name.as_str(), "Entity" | "Vec2" | "Vec3" | "Color" | "Mesh" | "AudioSource" | "Quat"))));
            // A function-typed field is an `Rc<RefCell<dyn FnMut..>>`/`Rc<dyn Fn..>` handle: `Clone`
            // works (shared handle), but `dyn FnMut` has no `Debug`/`PartialEq`/`Default`.
            let has_fn_field = s.fields.iter().any(|f| self.resolve_fn_field_type(&f.ty).is_some() || self.resolve_opt_fn_field_type(&f.ty).is_some() || self.resolve_fn_coll_field_type(&f.ty).is_some());
            // A field whose own (user) struct holds a function-typed field is just as `Debug`-less.
            let holds_fn_struct = s.fields.iter().any(|f| self.type_holds_fn_field(&f.ty, &mut vec![s.name.clone()]));
            let mut names: Vec<String> = if has_non_debug_trait_array_field || has_non_debug_shared_dyn || has_fn_field || holds_fn_struct { vec![] } else { vec!["Debug".to_string()] };
            if has_fn_field {
                names.push("Clone".to_string());
            } else if has_non_clone_field {
                if self.config.ecs_backend == EcsBackend::Boring
                    && (s.is_resource || s.is_component || s.protocols.iter().any(|p| p == "Resource" || p == "Component"))
                {
                    names.push("Clone".to_string());
                }
                if needs_default { names.push("Default".to_string()); }
            } else if has_custom_cmp || has_sync_mutex_field || has_shared_dyn_field {
                names.push("Clone".to_string());
                if needs_default { names.push("Default".to_string()); }
            } else {
                names.push("Clone".to_string());
                if needs_default { names.push("Default".to_string()); }
                // A field whose own (user) struct can't derive `PartialEq` — it holds an
                // actor/dyn/fn field, say — makes this struct's derive fail with E0369.
                if !s.fields.iter().any(|f| self.type_lacks_partial_eq(&f.ty, &mut vec![s.name.clone()])) {
                    names.push("PartialEq".to_string());
                }
                // `Eq + Hash` too when every field supports them, so the struct can be a set
                // element / dict key (`{Key}`, `{Key = V}` → `HashSet<Key>` / `HashMap<Key, V>`).
                if names.iter().any(|n| n == "PartialEq")
                    && (self.config.ecs_backend != EcsBackend::Boring || s.name != "Assets")
                    && !s.fields.iter().any(|f| f.transient)
                    && !s.fields.iter().any(|f| self.field_is_lock_handle(&s.name, &f.name))
                    // managed single-thread `T'owned` is a `RefCell<T>`: `PartialEq` but no `Hash`.
                    && !s.fields.iter().any(|f| self.holds_managed_owned(&f.ty))
                    && !s.fields.iter().any(|f| self.type_lacks_hash(&f.ty, &mut vec![s.name.clone()]))
                {
                    names.push("Eq".to_string());
                    names.push("Hash".to_string());
                }
            }
            names
        };
        for name in &proto_derive_names {
            if !derive_names.contains(name) {
                derive_names.push(name.clone());
            }
        }
        if s.is_component {
            if self.config.ecs_backend == EcsBackend::Bevy && !derive_names.iter().any(|d| d == "Component") {
                derive_names.push("Component".to_string());
            }
            if !has_derive && s.fields.is_empty() {
                if !derive_names.iter().any(|d| d == "Copy") {
                    derive_names.push("Copy".to_string());
                }
                if !derive_names.iter().any(|d| d == "Default") {
                    derive_names.push("Default".to_string());
                }
            }
        }
        if self.config.ecs_backend == EcsBackend::Bevy && (s.is_resource || s.is_game) && !derive_names.iter().any(|d| d == "Resource") {
            derive_names.push("Resource".to_string());
        }
        if !has_derive && (s.is_resource || s.is_game) && !derive_names.iter().any(|d| d == "Default")
            && !(self.config.ecs_backend == EcsBackend::Boring && !s.type_params.is_empty() && matches!(s.name.as_str(), "Handle" | "Assets" | "MeshMaterial2d" | "MeshMaterial3d" | "ButtonInput" | "MessageReader"))
        {
            derive_names.push("Default".to_string());
        }
        if !derive_names.is_empty() {
            self.line(&format!("#[derive({})]", derive_names.join(", ")));
        }
        // Any other explicit attrs (not `derive`, already folded into `derive_names` above)
        // still emit verbatim, unchanged.
        for attr in &s.attrs {
            if attr.name == "derive" || attr.name == "api" || attr.name == "component" || attr.name == "resource" || attr.name.eq_ignore_ascii_case("game") || (self.config.ecs_backend == EcsBackend::Boring && attr.name == "require") { continue; }
            let args_s = if attr.args.is_empty() { String::new() } else { format!("({})", attr.args.join(", ")) };
            self.line(&format!("#[{}{}]", attr.name, args_s));
        }
        let vis = if s.is_pub { "pub " } else { "" };
        let tp = type_params_str(&s.type_params);
        self.line(&format!("{}struct {}{} {{", vis, s.name, tp));
        self.indent += 1;

        // Fields from field declarations
        for f in &s.fields {
            // Per-field attributes (`@serde(rename = "...")`, etc.) — emitted verbatim
            // immediately above the field, same generic pass-through as struct-level attrs
            // above. See `FieldDecl::attrs`'s doc comment for why this exists: a struct-wide
            // `@serde(rename_all = "...")` can't cover a field whose JSON key doesn't
            // correspond to any single Boring spelling of its name. `@inject` (docs/book.md
            // §33) is excluded — it's fully resolved and desugared away
            // by `desugar_inject.rs` before the transpiler ever runs (into a synthesized
            // `init`, `s.inits`), but the attribute itself is left on the field's own AST
            // node — it carries no Rust-side meaning at all, unlike `@serde`/`@derive`.
            for attr in &f.attrs {
                if attr.name == "inject" { continue; }
                let args_s = if attr.args.is_empty() { String::new() } else { format!("({})", attr.args.join(", ")) };
                self.line(&format!("#[{}{}]", attr.name, args_s));
            }
            let fvis = if f.is_pub { "pub " } else { "" };
            let ty_s = if let Some(fnty) = self.resolve_fn_field_type(&f.ty) {
                if matches!(fnty, Type::Fn(_, _, _, true, _)) {
                    self.push_error(s.line, s.col, format!(
                        "field `{}` of `{}` has a `task` function type, which is not supported in struct fields yet",
                        f.name, s.name));
                }
                self.emit_fn_field_type(&fnty)
            } else if let Some(fnty) = self.resolve_opt_fn_field_type(&f.ty) {
                if matches!(fnty, Type::Fn(_, _, _, true, _)) {
                    self.push_error(s.line, s.col, format!(
                        "field `{}` of `{}` has a `task` function type, which is not supported in struct fields yet",
                        f.name, s.name));
                }
                format!("Option<{}>", self.emit_fn_field_type(&fnty))
            } else if let Some((key, fnty)) = self.resolve_fn_coll_field_type(&f.ty) {
                let h = self.emit_fn_field_type(&fnty);
                match key {
                    Some(k) => format!("HashMap<{}, {}>", self.emit_type(&k), h),
                    None => format!("Vec<{}>", h),
                }
            } else if f.transient {
                let inner = self.emit_type(&f.ty);
                if Self::is_copy_type(&f.ty) {
                    format!("std::cell::Cell<{}>", inner)
                } else {
                    format!("std::cell::RefCell<{}>", inner)
                }
            } else if let Some(inner) = Self::mutex_inner(&f.ty) {
                // `'task` is the async (tokio) lock, as for params, locals and constructors.
                if Self::is_mutex_task_binding(f.mutable, &f.ty) {
                    self.emit_actor_task_type(inner)
                } else {
                    self.emit_mutex_type(inner)
                }
            } else if let Some(inner) = Self::rwlock_inner(&f.ty) {
                // Explicit `T'guard`/`T'guard'task` field — mirrors the `mutex_inner` branch
                // just above (which already correctly handles the analogous `T'actor`/
                // `T'actor'task` case). Without this, an EXPLICITLY `'guard`-qualified field
                // fell through to the `struct_rwlock_fields.contains(&rec_key)` branch below
                // — which ALSO matches an explicit qualifier, not just an inferred one (see
                // its own registration in `pre_scan_struct_item`) — and called
                // `emit_guard_type(&f.ty)` with `f.ty` STILL carrying its own `'guard`
                // qualifier, double-wrapping the field as `Arc<RwLock<Arc<RwLock<T>>>>`
                // (confirmed via a real `cargo build`, reproduces with zero Introspect
                // involvement — a plain `struct Outer: Inner'guard g` already hit this).
                if Self::is_rwlock_task_binding(f.mutable, &f.ty) {
                    self.emit_guard_task_type(inner)
                } else {
                    self.emit_guard_type(inner)
                }
            } else if let Some((inner_struct_name, base)) = self.observed_fields.get(&format!("{}::{}", s.name, f.name)).cloned() {
                // `'observed`-qualified field (docs/book.md's "'observed" section, struct
                // field support) — covers BOTH an explicit fully-qualified field (`f.ty`
                // already fully concrete) and a bare one (`f.ty` still single-level,
                // base-less at this point — `observed_fields` is what actually carries the
                // resolved base; `f.ty` alone can't render it correctly, unlike the
                // explicit case, which `emit_field_type`'s generic fallback further below
                // would have handled fine on its own). Building the fully-qualified type
                // fresh from `observed_fields` and reusing `emit_type`'s generic
                // `OwnerQual::Observed` arm (`emit_top.rs`) keeps ONE rendering path for
                // both cases instead of two.
                let full = Type::Qualified(
                    Box::new(Type::Qualified(Box::new(Type::Named(inner_struct_name)), base)),
                    OwnerQual::Observed,
                );
                let fmut = if f.mutable { "/* var */ " } else { "" };
                format!("{}{}", fmut, self.emit_type(&full))
            } else {
                let rec_key = format!("{}::{}", s.name, f.name);
                // Inferred actor/guard qualifier (from method/ext-block usage, no explicit
                // annotation on the field) — wrap the declared type to match the access
                // pattern (`.lock()`/`.read()`/`.write()`) that inference already assumes.
                if self.struct_mutex_fields.contains(&rec_key) {
                    self.emit_actor_type(&f.ty)
                } else if self.struct_mutex_task_fields.contains(&rec_key) {
                    self.emit_actor_task_type(&f.ty)
                } else if self.struct_rwlock_fields.contains(&rec_key) {
                    self.emit_guard_type(&f.ty)
                } else if self.struct_rwlock_task_fields.contains(&rec_key) {
                    self.emit_guard_task_type(&f.ty)
                } else {
                    let fmut = if f.mutable { "/* var */ " } else { "" };
                    if self.recursive_fields.contains(&rec_key) {
                        // Recursive struct field — wrap in Box<> to break the infinite-size cycle.
                        match &f.ty {
                            Type::Optional(inner) =>
                                format!("{}Option<Box<{}>>", fmut, self.emit_type(inner)),
                            other =>
                                format!("{}Box<{}>", fmut, self.emit_type(other)),
                        }
                    } else if self.config.ecs_backend == EcsBackend::Boring && s.name == "TextRef" && f.name == "pointee" {
                        format!("{}String", fmut)
                    } else {
                        format!("{}{}", fmut, self.emit_field_type(&f.ty, f.mutable))
                    }
                }
            };
            self.line(&format!("{}{}: {},", fvis, escape_rust_keyword(&f.name), ty_s));
        }
        if self.config.ecs_backend == EcsBackend::Boring && matches!(s.name.as_str(), "Handle" | "Assets" | "ButtonInput" | "MessageReader") && !s.type_params.is_empty() {
            self.phantom_structs.insert(s.name.clone());
            let tp_name = &s.type_params[0];
            self.line(&format!("pub _phantom: std::marker::PhantomData<fn() -> {}>,", tp_name));
            if s.name == "Assets" {
                self.line(&format!("pub items: std::collections::HashMap<isize, {}>,", tp_name));
            }
        }

        // Fields from init (no-body form)
        for init in &s.inits {
            if init.body.is_empty() {
                for p in &init.params {
                    let fvis = if p.is_pub { "pub " } else { "" };
                    let fmut = if p.mutable { "/* var */ " } else { "" };
                    let ty = p.ty.as_ref().map(|t| self.emit_type(&Self::resolve_bare_observed(t))).unwrap_or_else(|| self.missing_type_error(&p.name, p.line, p.col, "parameter"));
                    self.line(&format!("{}{}{}: {},", fvis, fmut, p.name, ty));
                }
            }
        }

        self.indent -= 1;
        self.line("}");
        self.blank();

        // Auto-emit Display for all structs (delegates to Debug) so that:
        //  - BoringFmt<T: Display> works for Vec<Struct>
        //  - String interpolation can use `{}` on struct values
        // Skip when the type already has (or will get) a Display impl from `as string:` (struct or ext).
        // The `display_types` set is populated during pre_scan for both struct and ext declarations.
        let has_derive_display = s.attrs.iter().any(|a| a.name == "derive" && a.args.iter().any(|arg| arg == "Display"));
        // This delegates to `{:?}` (Debug), so it must not be emitted for a struct that won't
        // actually have Debug — true whenever the struct has an explicit `@derive(...)` (the
        // `has_derive` branch above uses the user's list verbatim, unlike the auto-derive
        // `else` branch, which always includes Debug) that doesn't itself list Debug. Found via
        // docs/book.md's own `json`/`fromJson` example (`@derive(Serialize, Deserialize)`, no
        // Debug) failing to compile with "`Target` doesn't implement `Debug`" pointing straight
        // at this generated impl.
        let will_have_debug = derive_names.iter().any(|d| d == "Debug");
        if !self.display_types.contains(&s.name) && !has_derive_display && will_have_debug {
            // Build impl type params: add `+ std::fmt::Debug` so that `write!(f, "{:?}", self)` compiles
            // for generic structs (e.g. `impl<T: Clone + Debug> Display for Foo<T>`).
            let tp_impl_disp = if s.type_params.is_empty() {
                String::new()
            } else {
                let bounded: Vec<String> = s.type_params.iter()
                    .map(|p| if p.starts_with('\'') { p.clone() }
                             else if p.starts_with('$') { emit_generic_param(p) }
                             else { format!("{}: Clone + std::fmt::Debug", p) })
                    .collect();
                format!("<{}>", bounded.join(", "))
            };
            let tp_use_disp = type_params_use_str(&s.type_params);
            let impl_header = format!("impl{} std::fmt::Display for {}{} {{", tp_impl_disp, s.name, tp_use_disp);
            self.line(&impl_header);
            self.indent += 1;
            self.line("fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {");
            self.indent += 1;
            self.line("write!(f, \"{:?}\", self)");
            self.indent -= 1;
            self.line("}");
            self.indent -= 1;
            self.line("}");
            self.blank();
        }
        if self.typed_error_enums.contains(&s.name) {
            self.line(&format!("impl std::error::Error for {} {{}}", s.name));
            self.blank();
        }

        // impl block for methods + inits
        let prev = self.self_type.replace(s.name.clone());
        let tp_use = type_params_use_str(&s.type_params);
        // Use impl-bounded type params: `impl<T: Clone>` so method bodies can call `.clone()`.
        let tp_impl = type_params_impl_bounded_str(&s.type_params, &s.where_clause);
        // Register the struct's type params as impl-level so that methods
        // with the same type param name don't re-declare them (E0403).
        let prev_impl_type_params = std::mem::replace(&mut self.impl_type_params, s.type_params.clone());
        self.line(&format!("impl{} {}{} {{", tp_impl, s.name, tp_use));
        self.indent += 1;

        // Constructors
        for init in &s.inits {
            self.emit_init(init, &s.name, &s.fields);
        }

        // Auto-generate new() if no explicit init or type-level new() exists and all fields have defaults.
        if s.inits.is_empty() && !s.fields.is_empty()
            && !s.type_methods.iter().any(|tm| tm.name == "new")
            && s.fields.iter().all(|f| f.default.is_some() || matches!(&f.ty, Type::Optional(_)))
        {
            self.line("pub fn new() -> Self {");
            self.indent += 1;
            self.line(&format!("{} {{", s.name));
            self.indent += 1;
            for f in &s.fields {
                let struct_name_ref = s.name.clone();
                let key = format!("{}::{}", struct_name_ref, f.name);
                let is_transient = self.transient_fields.contains_key(&key);
                if self.config.ecs_backend == EcsBackend::Boring && s.name == "TextRef" && f.name == "pointee" {
                    self.line("pointee: String::new(),");
                } else if let Some(def) = &f.default {
                    let val = self.emit_field_default_value(&s.name, &f.name, &f.ty, def);
                    self.line(&format!("{}: {},", escape_rust_keyword(&f.name), val));
                } else if is_transient {
                    // transient fields without explicit default → Cell/RefCell::new(None)
                    let is_copy = Self::is_copy_type(&f.ty);
                    let init = if is_copy { "std::cell::Cell::new(None)" } else { "std::cell::RefCell::new(None)" };
                    self.line(&format!("{}: {},", escape_rust_keyword(&f.name), init));
                } else {
                    self.line(&format!("{}: None,", escape_rust_keyword(&f.name)));
                }
            }
            if self.config.ecs_backend == EcsBackend::Boring && matches!(s.name.as_str(), "Handle" | "Assets" | "ButtonInput" | "MessageReader") && !s.type_params.is_empty() {
                self.line("_phantom: std::marker::PhantomData,");
                if s.name == "Assets" {
                    self.line("items: std::collections::HashMap::new(),");
                }
            }
            self.indent -= 1;
            self.line("}");
            self.indent -= 1;
            self.line("}");
            self.blank();
        }

        // Collect every method name that belongs to at least one declared protocol.
        // Done eagerly (cloned into an owned set) to avoid holding a borrow on `self`
        // across the subsequent `emit_fn` calls.
        let trait_method_set: std::collections::HashSet<String> = s.protocols.iter()
            .flat_map(|proto| {
                self.trait_method_names
                    .get(proto.as_str())
                    .into_iter()
                    .flat_map(|names| names.iter().cloned())
            })
            .collect();
        // Emit plain (non-trait) methods in `impl Struct {}`.
        // If there are no declared protocols, emit everything here (no trait to split against).
        let has_protocols = !s.protocols.is_empty();
        for f in &s.methods {
            if self.is_ecs_component_method(&s.name, f) { continue; }
            if self.config.ecs_backend == EcsBackend::Boring && s.name == "Assets" && f.name == "add" {
                continue;
            }
            // Skip methods overridden by an ext block — the ext block's version takes precedence.
            let overridden = self.struct_ext_method_overrides
                .contains(&format!("{}::{}", s.name, mangle_overload_name(&f.name, &f.params)));
            if overridden { continue; }
            if !has_protocols || !trait_method_set.contains(&f.name) {
                self.emit_fn(f, Some(&s.name));
                self.blank();
            }
        }

        // Setters → fn set_X(&mut self, val: T)
        for setter in &s.setters {
            self.emit_setter(setter);
            self.blank();
        }

        // Type methods (no self) + type consts
        for tc in &s.type_vars {
            self.emit_type_var_const(tc);
            self.blank();
        }
        // `stdlib/ui.br`'s unrelated `view Image:` (a UI widget: `source`/`width`/`height`/
        // `label`/`decorative` fields) lowers to an ordinary `Struct` before this point
        // (`lower_view.rs` unconditionally clears `is_view` once lowered), so it reaches
        // here indistinguishable from `stdlib/ecs.br`'s real ECS `Image` by name alone —
        // matching on `s.name == "Image"` without this field-shape check hijacked the UI
        // widget too (the hardcoded `newFill`/`new_fill` below referencing ECS-only
        // `Extent3d`/`TextureDimension`/etc. and field names `width_px`/`height_px`/`data`
        // that don't exist on the UI struct), breaking every `view_*` test as soon as
        // Boring became the default ECS backend. `width_px` only exists on the real one.
        let is_ecs_image = s.name == "Image" && s.fields.iter().any(|f| f.name == "width_px");
        for tm in &s.type_methods {
            if self.config.ecs_backend == EcsBackend::Boring && is_ecs_image && matches!(tm.name.as_str(), "newFill" | "new_fill") {
                continue;
            }
            self.emit_type_method(tm, &s.name);
            self.blank();
        }
        if self.config.ecs_backend == EcsBackend::Boring && is_ecs_image {
            self.line("pub fn new_fill(size: Extent3d, _dimension: TextureDimension, pixel: impl AsRef<[u8]>, _format: TextureFormat, _asset_usage: RenderAssetUsages) -> Image {");
            self.indent += 1;
            self.line("let px = pixel.as_ref();");
            self.line("let count = (size.width as usize) * (size.height as usize);");
            self.line("let mut buf = Vec::with_capacity(count * px.len().max(4));");
            self.line("for _ in 0..count { buf.extend_from_slice(px); }");
            self.line("Image { width_px: size.width as isize, height_px: size.height as isize, data: Some(buf) }");
            self.indent -= 1;
            self.line("}");
            self.line("pub fn newFill(size: Extent3d, dimension: TextureDimension, pixel: impl AsRef<[u8]>, format: TextureFormat, asset_usage: RenderAssetUsages) -> Image {");
            self.indent += 1;
            self.line("Self::new_fill(size, dimension, pixel, format, asset_usage)");
            self.indent -= 1;
            self.line("}");
            self.blank();
        }

        // as-conversions — skip `as string` (emitted as Display impl below)
        for conv in &s.conversions {
            if !Self::is_string_conversion(conv) {
                self.emit_conversion(conv);
                self.blank();
            }
        }

        if self.config.ecs_backend == EcsBackend::Boring && s.name == "Assets" {
            self.line("pub fn add<U: Into<T>>(&mut self, asset: U) -> Handle<T> {");
            self.indent += 1;
            self.line("let id = self.next_handle;");
            self.line("self.next_handle += 1;");
            self.line("self.items.insert(id, asset.into());");
            self.line("Handle { id, _phantom: std::marker::PhantomData }");
            self.indent -= 1;
            self.line("}");
            self.line("pub fn get(&self, handle: &Handle<T>) -> Option<&T> {");
            self.indent += 1;
            self.line("self.items.get(&handle.id)");
            self.indent -= 1;
            self.line("}");
            self.line("pub fn get_mut(&mut self, handle: &Handle<T>) -> Option<&mut T> {");
            self.indent += 1;
            self.line("self.items.get_mut(&handle.id)");
            self.indent -= 1;
            self.line("}");
            self.blank();
        }
        if self.config.ecs_backend == EcsBackend::Boring && s.name == "App" {
            self.line("pub fn insert_resource<T: Resource + 'static>(&mut self, res: T) {");
            self.indent += 1;
            self.line("let full = std::any::type_name::<T>();");
            self.line("let short = full.rsplit(\"::\").next().unwrap_or(full);");
            self.line("let base = short.split('<').next().unwrap_or(short);");
            self.line("self.world.insertResource(Arc::<str>::from(base), Arc::new(res) as Arc<dyn Resource>);");
            self.indent -= 1;
            self.line("}");
            self.blank();
        }

        self.indent -= 1;
        self.line("}");
        if self.config.ecs_backend == EcsBackend::Boring && s.name == "ColorMaterial" {
            self.blank();
            self.line("impl From<Color> for ColorMaterial {");
            self.indent += 1;
            self.line("fn from(c: Color) -> Self { ColorMaterial { color: c } }");
            self.indent -= 1;
            self.line("}");
        }
        if self.config.ecs_backend == EcsBackend::Boring && s.name == "Mesh" {
            self.blank();
            self.line("impl From<Circle> for Mesh {");
            self.indent += 1;
            self.line("fn from(c: Circle) -> Self { Mesh { kind: 0, size_x: c.radius, size_y: c.radius, size_z: c.radius } }");
            self.indent -= 1;
            self.line("}");
            self.line("impl From<Cuboid> for Mesh {");
            self.indent += 1;
            self.line("fn from(c: Cuboid) -> Self { Mesh { kind: 1, size_x: c.half_x * 2.0, size_y: c.half_y * 2.0, size_z: c.half_z * 2.0 } }");
            self.indent -= 1;
            self.line("}");
            self.line("impl From<Sphere> for Mesh {");
            self.indent += 1;
            self.line("fn from(s: Sphere) -> Self { Mesh { kind: 0, size_x: s.radius, size_y: s.radius, size_z: s.radius } }");
            self.indent -= 1;
            self.line("}");
            self.line("impl From<Plane3d> for Mesh {");
            self.indent += 1;
            self.line("fn from(_p: Plane3d) -> Self { Mesh { kind: 2, size_x: 1.0, size_y: 0.0, size_z: 1.0 } }");
            self.indent -= 1;
            self.line("}");
        }

        // ECS methods declared inside a component struct: emit as ECS systems.
        for m in &s.methods {
            if self.is_ecs_component_method(&s.name, m) {
                self.emit_ecs_fn(m, Some(&s.name));
            }
        }

        // Protocol conformances declared in header: `struct X as Trait1, Trait2:`.
        // Emit `impl Trait for X { methods... }` so all trait methods are fulfilled.
        // Whitelisted derive-macro names (`proto_derive_names`) were already folded into the
        // `#[derive(...)]` line above and are excluded here — only genuine
        // manually-implemented conformances reach this loop.
        for proto in &proto_impl_names {
            {
                self.blank();
                let tp = self.trait_impl_generics(s, proto, &tp);
                self.line(&format!("impl{} {} for {}{} {{", tp, proto, s.name, tp_use));
                self.indent += 1;
                // Emit associated type bindings that this trait requires.
                let trait_assoc_names: Option<std::collections::HashSet<String>> =
                    self.trait_assoc_type_names.get(proto.as_str()).cloned();
                // Make assoc type names available to emit_type so it can emit `Self::Foo`.
                let prev_assoc_names = std::mem::replace(
                    &mut self.current_trait_assoc_names,
                    trait_assoc_names.clone().unwrap_or_default(),
                );
                for atd in &s.assoc_type_defs {
                    let belongs = trait_assoc_names.as_ref()
                        .is_some_and(|names| names.contains(&atd.name));
                    if belongs {
                        let ty_s = self.emit_type(&atd.ty);
                        self.line(&format!("type {} = {};", atd.name, ty_s));
                    }
                }
                // Emit only the struct methods that belong to this trait.
                // If the trait is unknown (no declaration in scope), fall back to all methods.
                // Clone the known names eagerly to avoid a borrow-checker conflict with emit_fn.
                let known: Option<std::collections::HashSet<String>> =
                    self.trait_method_names.get(proto.as_str()).cloned();
                let prev_in_trait = self.inside_trait_impl;
                self.inside_trait_impl = true;
                for f in &s.methods {
                    if known.as_ref().is_none_or(|names| names.contains(&f.name)) {
                        self.emit_fn(f, Some(&s.name));
                        self.blank();
                    }
                }
                // Same split for type-level (`type def`/`type req`, no `self`) members: a
                // trait can require these via `type_signatures` (see "Type-level methods in
                // traits" in book.md), and the struct's matching `type_methods` must land in
                // this `impl Trait for Struct {}` block too -- they are ALSO always emitted
                // unconditionally into the plain `impl Struct {}` block above (that pass is
                // unfiltered by trait membership), which is fine: Rust allows an inherent
                // associated fn and a trait's fn of the same name to coexist on one type
                // (inherent resolution wins), so this is additive, not a conflict.
                let known_type: Option<std::collections::HashSet<String>> =
                    self.trait_type_method_names.get(proto.as_str()).cloned();
                for tm in &s.type_methods {
                    if known_type.as_ref().is_none_or(|names| names.contains(&tm.name)) {
                        self.emit_type_method(tm, &s.name);
                        self.blank();
                    }
                }
                self.inside_trait_impl = prev_in_trait;
                self.current_trait_assoc_names = prev_assoc_names;
                self.indent -= 1;
                self.line("}");
            }
        }

        if has_introspect {
            self.emit_introspect_struct_impl(s);
        }

        // Implicit trait conformance: if the struct has all methods required by a trait
        // (and hasn't already declared `as Trait`), auto-emit `impl Trait for Struct`.
        {
            let struct_method_names: std::collections::HashSet<String> =
                s.methods.iter().map(|m| m.name.clone()).collect();
            let struct_type_method_names: std::collections::HashSet<String> =
                s.type_methods.iter().map(|m| m.name.clone()).collect();
            let already_conforms: std::collections::HashSet<String> =
                s.protocols.iter().cloned().collect();
            // Clone to avoid borrow conflict with emit_fn (which borrows self mutably).
            let trait_names: Vec<String> = self.trait_method_names.keys().cloned().collect();
            for trait_name in &trait_names {
                // Skip traits explicitly declared in the header (already emitted above).
                if already_conforms.contains(trait_name.as_str()) { continue; }
                let required: std::collections::HashSet<String> =
                    self.trait_method_names.get(trait_name.as_str())
                        .cloned()
                        .unwrap_or_default();
                // Type-level (`type def`/`type req`) requirements -- see `trait_type_method_names`.
                let required_type: std::collections::HashSet<String> =
                    self.trait_type_method_names.get(trait_name.as_str())
                        .cloned()
                        .unwrap_or_default();
                if required.is_empty() && required_type.is_empty() { continue; }
                // Don't auto-generate if all the required methods are already claimed by
                // some explicit protocol impl — that would create duplicate method impls.
                let already_covered = already_conforms.iter().any(|explicit_proto| {
                    let explicit_required = self.trait_method_names.get(explicit_proto.as_str())
                        .cloned()
                        .unwrap_or_default();
                    let explicit_required_type = self.trait_type_method_names.get(explicit_proto.as_str())
                        .cloned()
                        .unwrap_or_default();
                    required.iter().all(|m| explicit_required.contains(m))
                        && required_type.iter().all(|m| explicit_required_type.contains(m))
                });
                if already_covered { continue; }
                // Check that the struct has every (instance + type-level) member the trait requires.
                if required.iter().all(|m| struct_method_names.contains(m))
                    && required_type.iter().all(|m| struct_type_method_names.contains(m))
                {
                    self.blank();
                    let tp = self.trait_impl_generics(s, trait_name, &tp);
                    self.line(&format!("impl{} {} for {}{} {{", tp, trait_name, s.name, tp_use));
                    self.indent += 1;
                    let prev_in_trait = self.inside_trait_impl;
                    self.inside_trait_impl = true;
                    for f in &s.methods {
                        if required.contains(&f.name) {
                            self.emit_fn(f, Some(&s.name));
                            self.blank();
                        }
                    }
                    for tm in &s.type_methods {
                        if required_type.contains(&tm.name) {
                            self.emit_type_method(tm, &s.name);
                            self.blank();
                        }
                    }
                    self.inside_trait_impl = prev_in_trait;
                    self.indent -= 1;
                    self.line("}");
                }
            }
        }

        // Display impl for `as string:` conversions
        for conv in &s.conversions {
            if Self::is_string_conversion(conv) {
                self.blank();
                self.emit_display_impl(conv, &s.name, &s.type_params);
            }
        }
        if self.config.ecs_backend == EcsBackend::Boring {
            if s.is_component && !s.protocols.iter().any(|p| p == "Component") {
                self.blank();
                self.line(&format!("impl Component for {} {{}}", s.name));
                self.line(&format!("impl BoringAnyCast for {} {{ fn boring_as_any(&self) -> &dyn std::any::Any {{ self }} }}", s.name));
            }
            if (s.is_resource || s.is_game) && !s.protocols.iter().any(|p| p == "Resource") {
                self.blank();
                self.line(&format!("impl Resource for {} {{}}", s.name));
                self.line(&format!("impl BoringAnyCast for {} {{ fn boring_as_any(&self) -> &dyn std::any::Any {{ self }} }}", s.name));
            }
            // Guarded on the real ECS `Vec2`'s own field *type* (`float32`), not just the
            // name: a test/user program is free to declare its own unrelated `struct Vec2:`
            // (e.g. `tests/cases/operators.br`'s own `float`-fielded one, exercising its own
            // hand-written operator overloads) — matching on `s.name == "Vec2"` alone
            // hijacked that one too (a hardcoded `f32` op-overload colliding with its real
            // `f64` fields, E0277), the same `view Image:`/ECS-`Image` collision this file's
            // `is_ecs_image` check above exists to avoid. (The stdlib's own fields reach this
            // point as `Named("float32")`, not `Type::Float32` — see `is_float32_ty`.)
            if s.name == "Vec2" && s.fields.iter().any(|f| f.name == "x" && is_float32_ty(&f.ty)) {
                self.blank();
                self.line("impl Vec2 { pub const ONE: Vec2 = Vec2 { x: 1.0, y: 1.0 }; }");
                self.line("impl std::ops::Mul<f32> for Vec2 { type Output = Vec2; fn mul(self, rhs: f32) -> Vec2 { Vec2 { x: self.x * rhs, y: self.y * rhs } } }");
            }
            // `Transform.IDENTITY` (no parens — a bare associated constant, not a type
            // method call) is real Bevy spelling used directly by sibling projects (e.g.
            // `scratch-boring/boring/scratch.br`'s `commands.spawn((Transform.IDENTITY, ...))`).
            // Hardcoded the same way as `Vec2::ONE` just above: `rotation`/`scale` as
            // identity values, matching real Bevy's own `Transform::IDENTITY`.
            // Same name-vs-shape collision as `Vec2`/`Image` above: a test program is free
            // to declare its own unrelated `struct Transform:` (`tests/cases/default_rest.br`'s
            // own `float x/y/scale; string label` one) -- guard on the real ECS Transform's
            // own `translation` field so the hardcoded `Vec3`/`Quat`-typed const isn't
            // injected into a same-named struct that has neither type in scope.
            if s.name == "Transform" && s.fields.iter().any(|f| f.name == "translation") {
                self.blank();
                self.line("impl Transform { pub const IDENTITY: Transform = Transform { translation: Vec3 { x: 0.0, y: 0.0, z: 0.0 }, rotation: Quat { x: 0.0, y: 0.0, z: 0.0, w: 1.0 }, scale: Vec3 { x: 1.0, y: 1.0, z: 1.0 } }; }");
            }
            // `PlaybackSettings.DESPAWN` (no parens), same bare-associated-constant
            // convention as `Transform.IDENTITY` above — real Bevy's own
            // `PlaybackSettings::DESPAWN` is `{ mode: PlaybackMode::Despawn, ..DEFAULT
            // }`; this stub has no `mode` field at all (no real audio engine exists to
            // honor "despawn on finish" anyway — see this file's own "Headless Audio
            // Config Stubs" comment), so it's just the same values `default()` gives.
            if self.config.ecs_backend == EcsBackend::Boring && s.name == "PlaybackSettings" {
                // DESPAWN is now declared as `pub type let` in stdlib/ecs.br
            }
            if matches!(s.name.as_str(), "Handle" | "Assets" | "MeshMaterial2d" | "MeshMaterial3d" | "ButtonInput" | "MessageReader") && !s.type_params.is_empty() {
                let tp = &s.type_params[0];
                self.blank();
                if s.name == "Handle" {
                    self.line(&format!("impl<{tp}> Default for Handle<{tp}> {{ fn default() -> Self {{ Handle {{ id: 0, _phantom: std::marker::PhantomData }} }} }}"));
                } else if s.name == "Assets" {
                    self.line(&format!("impl<{tp}> Default for Assets<{tp}> {{ fn default() -> Self {{ Assets {{ next_handle: 1, items: std::collections::HashMap::new(), _phantom: std::marker::PhantomData }} }} }}"));
                } else if s.name == "ButtonInput" {
                    // No `T: Debug` needed here (unlike the inherent `impl<T: Clone +
                    // Debug> ButtonInput<T>` block below, which does call `{key:?}`) —
                    // a Rust impl block's own bounds are independent per block, and
                    // this one only ever constructs empty collections + PhantomData.
                    self.line(&format!("impl<{tp}> Default for ButtonInput<{tp}> {{ fn default() -> Self {{ ButtonInput {{ held: Default::default(), just_pressed: Default::default(), just_released: Default::default(), _phantom: std::marker::PhantomData }} }} }}"));
                } else if s.name == "MessageReader" {
                    self.line(&format!("impl<{tp}> Default for MessageReader<{tp}> {{ fn default() -> Self {{ MessageReader {{ events: Vec::new(), _phantom: std::marker::PhantomData }} }} }}"));
                } else if s.name == "MeshMaterial3d" {
                    self.line(&format!("impl<{tp}> Default for MeshMaterial3d<{tp}> {{ fn default() -> Self {{ MeshMaterial3d {{ material: Handle::default() }} }} }}"));
                } else {
                    self.line(&format!("impl<{tp}> Default for MeshMaterial2d<{tp}> {{ fn default() -> Self {{ MeshMaterial2d {{ material: Handle::default() }} }} }}"));
                }
            }
            if s.protocols.iter().any(|p| p == "Deref") && s.fields.len() == 1 {
                self.ecs_deref_structs.insert(s.name.clone(), s.fields[0].name.clone());
            }
        }

        // Module-level statics for `type var`/non-scalar `type let` fields. Named
        // `{STRUCT}_{FIELD}` (struct-name-prefixed), not just `{FIELD}` — two
        // structs with a same-named field (e.g. both called `default`) would
        // otherwise collide on the same Rust static name, a pre-existing bug fixed
        // here as part of generalizing this path for `type let`'s implicit
        // `'static` (docs/qualifiers.md's `'static` section).
        for tv in &s.type_vars {
            let is_scalar = tv.ty.as_ref().map(Self::type_is_scalar_primitive).unwrap_or(false);
            if !tv.mutable && is_scalar { continue; } // unchanged plain `const`, handled above
            let mangled = format!("{}_{}", s.name.to_uppercase(), tv.name.to_uppercase());
            let vis = if tv.is_pub { "pub " } else { "" };
            let ty_s = tv.ty.as_ref().map(|t| self.emit_type(t)).unwrap_or_else(|| self.missing_type_error(&tv.name, tv.line, tv.col, "type variable"));
            let val_s = self.emit_let_value(tv.ty.as_ref(), &tv.default);
            self.blank();
            if tv.mutable {
                self.line(&format!(
                    // `LazyLock` so a non-const initializer (`Arc::from("a")`, a `Vec`, ...) is legal in a static.
                    "{}static {}: std::sync::LazyLock<std::sync::Mutex<{}>> = std::sync::LazyLock::new(|| std::sync::Mutex::new({}));",
                    vis, mangled, ty_s, val_s
                ));
            } else {
                // `type let`, non-scalar → implicitly 'static (never annotated — see
                // `emit_type_var_const`'s doc comment). A Rust static/LazyLock cannot be
                // generic — reject rather than silently emit an invalid `impl<T>`-scoped
                // item (docs/qualifiers.md's `'static` section, "Generic structs").
                if !s.type_params.is_empty() && tv.ty.as_ref().map(|t| Self::type_mentions_type_params(t, &s.type_params)).unwrap_or(false) {
                    // A concrete Boring-side specialization exists for this struct
                    // (`monomorphize::monomorphize_program` found ≥1 fully-concrete
                    // turbofish construction site) — that specialized copy has empty
                    // `type_params`, so `type_mentions_type_params` naturally returns
                    // false for it and it gets its own concrete, correctly-typed static
                    // through this same path, unaffected. The *generic* (unspecialized)
                    // copy still can't have a generic static, so just silently omit this
                    // one static from it rather than hard-erroring — there is no longer
                    // "zero concrete instantiations anywhere" to justify the error.
                    if self.struct_has_specialization.contains(&s.name) {
                        continue;
                    }
                    self.push_error(tv.line, tv.col, format!(
                        "type let '{}' cannot depend on {}'s own generic type parameter — a Rust \
                         static/LazyLock cannot be generic, so there is no single instance to share \
                         across every instantiation of {}<{}>",
                        tv.name, s.name, s.name, s.type_params.join(", ")
                    ));
                    continue;
                }
                self.line(&format!(
                    "{}static {}: std::sync::LazyLock<{}> = std::sync::LazyLock::new(|| {});",
                    vis, mangled, ty_s, val_s
                ));
            }
        }

        self.self_type = prev;
        self.impl_type_params = prev_impl_type_params;
    }

    pub(crate) fn is_string_conversion(conv: &AsDecl) -> bool {
        matches!(&conv.ty, Type::Str)
            || matches!(&conv.ty, Type::Named(n) if n == "string")
    }

    pub(crate) fn emit_display_impl(&mut self, conv: &AsDecl, type_name: &str, type_params: &[String]) {
        let tp = type_params_str(type_params);
        let tp_use = type_params_use_str(type_params);
        self.line(&format!("impl{} std::fmt::Display for {}{} {{", tp, type_name, tp_use));
        self.indent += 1;
        self.line("fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {");
        self.indent += 1;
        let body = &conv.body;
        if body.is_empty() {
            self.line("write!(f, \"\")");
        } else {
            let last = body.len() - 1;
            for (i, stmt) in body.iter().enumerate() {
                if i == last {
                    // Normalize: `return expr` → treat as expression stmt for Display purposes.
                    let effective_stmt: &Stmt;
                    let owned_expr: Stmt;
                    if let Stmt::Return(r) = stmt {
                        if let Some(e) = &r.value {
                            owned_expr = Stmt::Expr(e.clone());
                            effective_stmt = &owned_expr;
                        } else {
                            effective_stmt = stmt;
                        }
                    } else {
                        effective_stmt = stmt;
                    }
                    match effective_stmt {
                        Stmt::Expr(e) => {
                            match &e.kind {
                                ExprKind::StringInterp(segs) => {
                                    let (fmt_s, args) = self.build_format_string(segs);
                                    let args_str = if args.is_empty() {
                                        String::new()
                                    } else {
                                        format!(", {}", args.join(", "))
                                    };
                                    self.line(&format!("write!(f, \"{}\"{})", fmt_s, args_str));
                                }
                                ExprKind::Str(s) => {
                                    self.line(&format!("write!(f, \"{}\")", escape_str(s)));
                                }
                                _ => {
                                    let s = self.emit_expr(e);
                                    self.line(&format!("write!(f, \"{{}}\", {})", s));
                                }
                            }
                        }
                        _ => {
                            // For other statement forms (e.g. Stmt::Match returning a string),
                            // emit as a value block: `write!(f, "{}", { body... })`
                            // This handles match/if expressions as the last statement.
                            // We temporarily emit as a value-expression.
                            // Emit previous (non-last) stmts as normal, then wrap last in write!.
                            // Since this is a single stmt (i == last && i == 0 for typical conversions),
                            // emit it as an expression via a block.
                            let prev_void = self.fn_returns_void;
                            let prev_throws = self.in_throws;
                            self.fn_returns_void = false;
                            self.in_throws = false;
                            self.line("let __disp_val = {");
                            self.indent += 1;
                            self.emit_stmt(stmt, true);
                            self.indent -= 1;
                            self.line("};");
                            self.fn_returns_void = prev_void;
                            self.in_throws = prev_throws;
                            self.line("write!(f, \"{}\", __disp_val)");
                        }
                    }
                } else {
                    self.emit_stmt(stmt, false);
                }
            }
        }
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
    }

    pub(crate) fn emit_init(&mut self, init: &InitDecl, struct_name: &str, fields: &[FieldDecl]) {
        if init.body.is_empty() {
            // Auto-field init: fn new(x: T, y: T) -> Self { Self { x, y } }
            let params_s: Vec<String> = init.params.iter().map(|p| {
                let p_ty = p.ty.as_ref().or_else(|| fields.iter().find(|f| f.name == p.name).map(|f| &f.ty));
                let ty = if self.config.is_gpu_target && p_ty.is_some_and(|t| t.gpu_resident_qual().is_some()) {
                    let unqualified = match p_ty.unwrap().without_mut() {
                        Type::Qualified(inner, _) => inner.as_ref(),
                        other => other,
                    };
                    let inner_ty = super::emit_kernel::array_inner_type(unqualified);
                    let host_ty = super::emit_kernel::kernel_host_element_type(&inner_ty);
                    format!("BoringKernelArg<{}>", host_ty)
                } else {
                    p.ty.as_ref().map(|t| self.emit_type(&Self::resolve_bare_observed(t))).unwrap_or_else(|| self.missing_type_error(&p.name, p.line, p.col, "parameter"))
                };
                let mut_kw = if p.mutable { "mut " } else { "" };
                format!("{}{}:{}", mut_kw, p.name, ty)
            }).collect();
            // Pad: field has default but param doesn't need to be listed... keep simple
            let params_joined = params_s.join(", ");
            self.line(&format!("pub fn new({}) -> Self {{", params_joined));
            self.indent += 1;
            self.line(&format!("{} {{", struct_name));
            self.indent += 1;
            for p in &init.params {
                self.line(&format!("{},", p.name));
            }
            // Fields with defaults not in init
            for f in fields {
                if !init.params.iter().any(|p| p.name == f.name) {
                    if let Some(def) = &f.default {
                        let key = format!("{}::{}", struct_name, f.name);
                        let is_actor = self.struct_mutex_fields.contains(&key);
                        let is_actor_task = self.struct_mutex_task_fields.contains(&key);
                        let is_guard = self.struct_rwlock_fields.contains(&key);
                        let is_guard_task = self.struct_rwlock_task_fields.contains(&key);
                        if let Some((inner_struct_name, base)) = self.observed_fields.get(&key).cloned() {
                            // `'observed`-qualified field default — see the matching
                            // branch/doc in the auto-`new()` path above.
                            let raw = self.emit_let_value(Some(&Type::Named(inner_struct_name.clone())), def);
                            let wrapped = self.wrap_observed_base(&inner_struct_name, &base, &raw);
                            self.line(&format!("{}: BoringObserved::new({}),", escape_rust_keyword(&f.name), wrapped));
                        } else if is_actor || is_actor_task {
                            let inner = Self::mutex_inner(&f.ty).unwrap_or(&f.ty);
                            let raw = self.emit_let_value(Some(inner), def);
                            let init = if is_actor_task { self.emit_actor_task_new(&raw) } else { self.emit_actor_new(&raw) };
                            self.line(&format!("{}: {},", escape_rust_keyword(&f.name), init));
                        } else if is_guard || is_guard_task {
                            let inner = Self::rwlock_inner(&f.ty).unwrap_or(&f.ty);
                            let raw = self.emit_let_value(Some(inner), def);
                            let init = if is_guard_task { self.emit_guard_task_new(&raw) } else { self.emit_guard_new(&raw) };
                            self.line(&format!("{}: {},", escape_rust_keyword(&f.name), init));
                        } else {
                            let val = self.emit_let_value(Some(&f.ty), def);
                            if f.transient {
                                let is_copy = Self::is_copy_type(&f.ty);
                                let wrapped = if is_copy {
                                    format!("std::cell::Cell::new({})", val)
                                } else {
                                    format!("std::cell::RefCell::new({})", val)
                                };
                                self.line(&format!("{}: {},", escape_rust_keyword(&f.name), wrapped));
                            } else {
                                self.line(&format!("{}: {},", escape_rust_keyword(&f.name), val));
                            }
                        }
                    }
                }
            }
            self.indent -= 1;
            self.line("}");
            self.indent -= 1;
            self.line("}");
        } else {
            // Body init: fn new(params) -> Self { body }
            let params_s: Vec<String> = init.params.iter().map(|p| {
                let p_ty = p.ty.as_ref().or_else(|| fields.iter().find(|f| f.name == p.name).map(|f| &f.ty));
                let ty = if self.config.is_gpu_target && p_ty.is_some_and(|t| t.gpu_resident_qual().is_some()) {
                    let unqualified = match p_ty.unwrap().without_mut() {
                        Type::Qualified(inner, _) => inner.as_ref(),
                        other => other,
                    };
                    let inner_ty = super::emit_kernel::array_inner_type(unqualified);
                    let host_ty = super::emit_kernel::kernel_host_element_type(&inner_ty);
                    format!("BoringKernelArg<{}>", host_ty)
                } else {
                    p.ty.as_ref().map(|t| self.emit_type(&Self::resolve_bare_observed(t))).unwrap_or_else(|| self.missing_type_error(&p.name, p.line, p.col, "parameter"))
                };
                format!("{}: {}", p.name, ty)
            }).collect();
            self.line(&format!("pub fn new({}) -> Self {{", params_s.join(", ")));
            self.indent += 1;
            // Add init params to known_local_vars so bare param names don't resolve to self.field.
            for p in &init.params { self.known_local_vars.insert(p.name.clone()); }
            let prev_fn_current_params = std::mem::take(&mut self.fn_current_params);
            self.fn_current_params = init.params.iter()
                .filter_map(|p| {
                    let p_ty = p.ty.as_ref().or_else(|| fields.iter().find(|f| f.name == p.name).map(|f| &f.ty))?;
                    Some((p.name.clone(), p_ty.clone()))
                })
                .collect();
            let mut resident_init_params: Vec<String> = Vec::new();
            for p in &init.params {
                let p_ty = p.ty.as_ref().or_else(|| fields.iter().find(|f| f.name == p.name).map(|f| &f.ty));
                if self.config.is_gpu_target && p_ty.is_some_and(|t| t.gpu_resident_qual().is_some()) {
                    self.current_fn_gpu_arg_param_names.insert(p.name.clone());
                    self.resident_call_vars.insert(p.name.clone(), p_ty.unwrap().without_mut().clone());
                    resident_init_params.push(p.name.clone());
                }
            }
            // `'observed`-typed init params (the `@ObservedObject`-shaped case,
            // docs/design-notes/boring-ui-draft.md — a constructor receiving an
            // already-observed value from outside rather than only ever constructing
            // one inline) — register into `observed_locals` so the init body can call
            // `.subscribe(...)`/dispatch methods on the param directly, not just
            // assign it straight into a field (the common case, needing no dispatch at
            // all). `emit_init` bodies don't run through `infer_qualifiers` (unlike an
            // ordinary fn/method body), so this doesn't fall out for free the way a
            // plain function parameter's registration does (`infer_qualifiers.rs`).
            for p in &init.params {
                if let Some(ty) = &p.ty {
                    if let Type::Qualified(base_qualified, OwnerQual::Observed) = Self::resolve_bare_observed(ty) {
                        if let Type::Qualified(inner, base) = *base_qualified {
                            if let Type::Named(n) = *inner {
                                self.observed_locals.insert(p.name.clone(), (n, base));
                            }
                        }
                    }
                }
            }
            // A statement's assignment target counts as a "field assign" for the fast-path
            // struct-literal codegen below when it's either `self.field = expr` OR a bare
            // `field = expr` — per book.md, bare assignment to a field name inside a method
            // implicitly means `self.field` (mirrors the read-side implicit-self resolution
            // in `emit_expr`'s `ExprKind::Var` arm). Recognizing the bare form here lets this
            // fast path cover the common init() style (`c1 = a` rather than `self.c1 = a`),
            // which used to always fall into the "general case" below — one that zero-prefills
            // every field via `Default::default()`, hard-failing to compile for any field
            // whose type doesn't implement `Default` (virtually every Boring struct/enum, and
            // 'actor/'guard-wrapped ones whose inner type doesn't either).
            // A bare name only counts as a field assign if it isn't shadowed by an init
            // param of the same name (already inserted into `known_local_vars` above).
            let field_assign_name = |target: &Expr| -> Option<String> {
                match &target.kind {
                    ExprKind::Field(obj, field) if matches!(&obj.kind, ExprKind::Var(v) if v == "self") => {
                        Some(field.clone())
                    }
                    ExprKind::Var(v) if !self.known_local_vars.contains(v.as_str())
                        && fields.iter().any(|f| &f.name == v) =>
                    {
                        Some(v.clone())
                    }
                    _ => None,
                }
            };
            // Check if the body consists entirely of field-assign statements (see above).
            // If so, emit a struct literal instead of using `self` directly.
            let all_self_assigns = init.body.iter().all(|stmt| {
                match stmt {
                    Stmt::Expr(e) | Stmt::Return(ReturnStmt { value: Some(e), .. }) => {
                        matches!(&e.kind, ExprKind::Assign(target, _) if field_assign_name(target).is_some())
                    }
                    _ => false,
                }
            });
            if all_self_assigns && !init.body.is_empty() {
                // Collect field → value assignments in order.
                let mut field_vals: Vec<(String, String)> = Vec::new();
                for stmt in &init.body {
                    let e = match stmt {
                        Stmt::Expr(e) => e,
                        Stmt::Return(ReturnStmt { value: Some(e), .. }) => e,
                        _ => continue,
                    };
                    if let ExprKind::Assign(target, value) = &e.kind {
                        if let Some(field) = field_assign_name(target) {
                            let field_decl = fields.iter().find(|f| f.name == field);
                            let field_ty = field_decl.map(|f| &f.ty);
                            let val_s = self.emit_ctor_field_value(struct_name, &field, field_ty, value);
                            field_vals.push((field.clone(), val_s));
                        }
                    }
                }
                // Also collect fields with known defaults that weren't assigned.
                let assigned: std::collections::HashSet<&str> = field_vals.iter()
                    .map(|(f, _)| f.as_str()).collect();
                let mut extras: Vec<String> = Vec::new();
                for f in fields {
                    if !assigned.contains(f.name.as_str()) {
                        let observed_entry = self.observed_fields.get(&format!("{}::{}", struct_name, f.name)).cloned();
                        if let (Some(def), Some((inner_struct_name, base))) = (&f.default, observed_entry) {
                            // `'observed`-qualified field default, not otherwise assigned by
                            // this init's body — see the matching branch/doc in the
                            // auto-`new()` path above.
                            let raw = self.emit_let_value(Some(&Type::Named(inner_struct_name.clone())), def);
                            let wrapped = self.wrap_observed_base(&inner_struct_name, &base, &raw);
                            extras.push(format!("{}: BoringObserved::new({})", escape_rust_keyword(&f.name), wrapped));
                        } else if let Some(def) = &f.default {
                            let val = self.emit_let_value(Some(&f.ty), def);
                            extras.push(format!("{}: {}", escape_rust_keyword(&f.name), val));
                        } else if matches!(f.ty, Type::Optional(_)) {
                            extras.push(format!("{}: None", escape_rust_keyword(&f.name)));
                        } else if self.config.is_gpu_target && f.ty.gpu_resident_qual().is_some() {
                            extras.push(format!("{}: BoringKernelArg::Host(Vec::new())", escape_rust_keyword(&f.name)));
                        } else {
                            // Zero-initialize numeric/bool fields
                            let zero = match &f.ty {
                                Type::Float16 => "half::f16::ZERO".to_string(),
                                Type::Float32 | Type::Float64 => "0.0".to_string(),
                                Type::Bool  => "false".to_string(),
                                Type::Str   => "Arc::<str>::from(\"\")".to_string(),
                                _           => "Default::default()".to_string(),
                            };
                            extras.push(format!("{}: {}", escape_rust_keyword(&f.name), zero));
                        }
                    }
                }
                let mut all_fields: Vec<String> = field_vals.iter()
                    .map(|(f, v)| format!("{}: {}", escape_rust_keyword(f), v)).collect();
                all_fields.extend(extras);
                self.line(&format!("{} {{ {} }}", struct_name, all_fields.join(", ")));
            } else {
                // General case: emit body as-is (may use self).
                // Wrap in a local `let mut __self = ...` pattern.
                let zero_fields: Vec<String> = fields.iter().map(|f| {
                    if self.config.is_gpu_target && f.ty.gpu_resident_qual().is_some() {
                        return format!("{}: BoringKernelArg::Host(Vec::new())", escape_rust_keyword(&f.name));
                    }
                    let zero = match &f.ty {
                        Type::Float16 => "half::f16::ZERO".to_string(),
                        Type::Float32 | Type::Float64 => "0.0".to_string(),
                        Type::Bool  => "false".to_string(),
                        Type::Str   => "Arc::<str>::from(\"\")".to_string(),
                        _           => "Default::default()".to_string(),
                    };
                    format!("{}: {}", escape_rust_keyword(&f.name), zero)
                }).collect();
                if !zero_fields.is_empty() {
                    self.line(&format!("let mut __self = {} {{ {} }};", struct_name, zero_fields.join(", ")));
                } else {
                    self.line(&format!("let mut __self = {} {{}};", struct_name));
                }
                // Emit body with `self` rewritten to `__self`.
                // All statements must be terminated with `;` — the actual return
                // value is the `__self` local emitted explicitly below.
                let prev_init = std::mem::replace(&mut self.in_init_body, true);
                for stmt in &init.body {
                    self.emit_stmt(stmt, false);
                }
                self.in_init_body = prev_init;
                self.line("__self");
            }
            self.indent -= 1;
            self.line("}");
            // Clean up init param names from known_local_vars.
            self.fn_current_params = prev_fn_current_params;
            for p in &init.params { self.known_local_vars.remove(p.name.as_str()); }
            for name in &resident_init_params {
                self.current_fn_gpu_arg_param_names.remove(name);
                self.resident_call_vars.remove(name);
            }
        }
        self.blank();
    }

    /// Whether `ty` is a primitive scalar — mirrors the `is_scalar` heuristic
    /// `top_level_let_is_const_safe` (`mod.rs`) uses for top-level `let`s. A
    /// `type let` field of one of these types keeps the existing plain-`const`
    /// emission unconditionally; anything else (struct/array/dict/etc.) is where
    /// `type let`'s `const` emission was unconditionally wrong for a non-const-safe
    /// initializer — see `emit_type_var_const`'s doc comment.
    pub(crate) fn type_is_scalar_primitive(ty: &Type) -> bool {
        match ty {
            Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64 | Type::Bool => true,
            Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128 => true,
            Type::Named(n) => matches!(n.as_str(),
                "int" | "uint" | "uint8" | "float" | "float16" | "float32" | "float64" | "bool"
                | "int8" | "int16" | "int32" | "int64" | "int128"
                | "uint16" | "uint32" | "uint64" | "uint128"
                | "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
                | "u8" | "u16" | "u32" | "u64" | "u128" | "usize"),
            Type::Optional(inner) | Type::Qualified(inner, _) => Self::type_is_scalar_primitive(inner),
            _ => false,
        }
    }

    /// Whether `ty` mentions any of `params` (a struct's own generic type
    /// parameters), directly or nested inside a generic argument/collection/
    /// qualifier — used to reject a `type let` field whose type depends on the
    /// struct's own `T`, since a Rust `static`/`LazyLock` cannot be generic (see
    /// docs/qualifiers.md's `'static` section, "Generic structs").
    pub(crate) fn type_mentions_type_params(ty: &Type, params: &[String]) -> bool {
        match ty {
            Type::Named(n) => params.iter().any(|p| p == n),
            Type::TypeParam(n) => params.iter().any(|p| p == n),
            Type::Optional(inner) | Type::Array(inner) | Type::ArrayN(inner, _)
                | Type::ArrayNExpr(inner, _) | Type::Set(inner) | Type::Qualified(inner, _)
                | Type::Dyn(inner) | Type::Impl(inner) =>
                Self::type_mentions_type_params(inner, params),
            Type::Dict(k, v) => Self::type_mentions_type_params(k, params) || Self::type_mentions_type_params(v, params),
            Type::Tuple(elems) => elems.iter().any(|t| Self::type_mentions_type_params(t, params)),
            Type::Generic(_, args) => args.iter().any(|t| Self::type_mentions_type_params(t, params)),
            _ => false,
        }
    }

    /// `type let`/`type var` — the class-scoped member forms
    /// (`docs/book.md`'s "Type-level members"). `type let` is always implicitly
    /// `'static` (docs/qualifiers.md's `'static` section) — there is no
    /// annotation to write or check, only a representation choice:
    ///
    /// - Primitive scalar type -> plain `const` inside `impl` (unchanged, already
    ///   correct — a scalar constant has no reference semantics to speak of).
    /// - Everything else -> emitted as a marker comment here; the real module-level
    ///   `static NAME: LazyLock<T>` is emitted by the loop just below
    ///   (`emit_struct`'s "Module-level statics" section), the same place `type
    ///   var`'s `Mutex`-wrapped statics already live, because Rust forbids a
    ///   `static` item inside `impl`. This replaces the previous unconditional
    ///   `const` emission for `type let`, which silently produced invalid Rust
    ///   the moment the constructor had a real `init` body (`Config::new(...)`
    ///   is never `const fn`) — a pre-existing bug documented and now fixed as
    ///   part of the `'static` qualifier work.
    pub(crate) fn emit_type_var_const(&mut self, tv: &TypeVar) {
        let vis = if tv.is_pub { "pub " } else { "" };
        let ty_s = tv.ty.as_ref().map(|t| self.emit_type(t)).unwrap_or_else(|| self.missing_type_error(&tv.name, tv.line, tv.col, "type variable"));
        let val_s = self.emit_let_value(tv.ty.as_ref(), &tv.default);
        let is_scalar = tv.ty.as_ref().map(Self::type_is_scalar_primitive).unwrap_or(false);
        if tv.mutable {
            // type var is emitted as a module-level static Mutex — see below impl block.
            // We emit a marker comment here so the impl block is clean.
            self.line(&format!("// type var {}: {} = {} — see static below", tv.name, ty_s, val_s));
        } else if is_scalar {
            // type let (scalar) → associated const, unchanged.
            self.line(&format!("{}const {}: {} = {};", vis, tv.name.to_uppercase(), ty_s, val_s));
        } else {
            // type let (non-scalar, implicitly 'static) → module-level LazyLock static,
            // see below impl block.
            self.line(&format!("// type let {}: {} = {} — see static below", tv.name, ty_s, val_s));
        }
    }

    pub(crate) fn emit_type_method(&mut self, tm: &TypeMethod, type_name: &str) {
        use crate::ast::TypeMethodKind;
        // Rust forbids explicit visibility qualifiers on trait-impl items (E0449: "trait items
        // always share the visibility of their trait") -- suppress `pub` when this type method
        // is being emitted into an `impl Trait for Struct {}` block (see the `proto_impl_names`
        // loop in `emit_struct`, which sets `inside_trait_impl` around this call). The same
        // method is still emitted `pub` in the plain `impl Struct {}` block it also always
        // lands in.
        let vis = if tm.is_pub && !self.inside_trait_impl { "pub " } else { "" };
        let (fn_name, params_s) = match tm.kind {
            TypeMethodKind::Set => {
                let p = tm.params.first().map(|p| {
                    let ty = p.ty.as_ref().map(|t| self.emit_type(&Self::resolve_bare_observed(t))).unwrap_or_default();
                    format!("{}: {}", p.name, ty)
                }).unwrap_or_default();
                (format!("set_{}", tm.name), p)
            }
            _ => {
                let ps: Vec<String> = tm.params.iter().map(|p| {
                    // A `mut` user-struct/enum/collection parameter is lent: `&mut T`
                    // (see `is_lent_param`), matching what `try_emit_type_method_call` passes.
                    if self.is_lent_param(p, true) { return self.emit_param(p, true); }
                    let ty = p.ty.as_ref().map(|t| self.emit_type(&Self::resolve_bare_observed(t))).unwrap_or_default();
                    format!("{}: {}", p.name, ty)
                }).collect();
                (tm.name.clone(), ps.join(", "))
            }
        };
        // A method is "void" if it has no declared return type, or returns () / Nil / Void --
        // mirrors emit_fn's `declared_void` (emit_top.rs) so a throwing type method's Ok(())
        // wrapping (in emit_stmt's tail-expression handling) matches a regular throwing
        // function's.
        let declared_void = match &tm.return_ty {
            None => true,
            Some(Type::Void) | Some(Type::Nil) => true,
            Some(Type::Named(n)) if n == "void" || n == "nil" => true,
            _ => false,
        };
        // See `promote_bare_return_ty`'s doc: a bare oversized return type is rewritten to
        // `Type::Qualified(_, OwnerQual::Owned)` here (consistently with the `emit_fn`
        // signature path in emit_top.rs) so the body emitted below agrees with the
        // `Box<T>` signature this renders.
        let promoted_return_ty = self.promote_bare_return_ty(tm.return_ty.clone());
        let base_ret = if declared_void {
            "()".to_string()
        } else {
            promoted_return_ty.as_ref().map(|t| self.emit_type(t)).unwrap_or_else(|| "()".into())
        };
        // `throws`/`throws Type:` on a type-level method previously had NO effect on codegen
        // at all: no `Result<_, _>` wrapping here, so `throw` inside the body fell through to
        // `emit_flow::emit_throw`'s `not_throws` branch and emitted a bare `panic!(...)`
        // instead of `return Err(...)`. As with a regular throwing `FnDecl` (see
        // `compute_fn_return_type` in emit_top.rs), the typed vs untyped distinction doesn't
        // change this wrapping -- both use `Box<dyn Error>` here; what a typed `throws Type:`
        // actually buys is `Type` being registered in `typed_error_enums` (done in
        // `pre_scan`/`transpiler/mod.rs`), which drives the enum's Display/Error impls and
        // `BoringError::Other` routing at the throw site.
        let ret_ty = if tm.throws {
            format!("Result<{}, Box<dyn std::error::Error + Send + Sync>>", base_ret)
        } else {
            base_ret
        };
        let ret_s = if ret_ty == "()" { String::new() } else { format!(" -> {}", ret_ty) };
        let const_kw = if self.config.ecs_backend == EcsBackend::Boring
            && !self.inside_trait_impl
            && !tm.throws
            && matches!(type_name, "Color" | "Vec2" | "Vec3")
            && matches!(tm.name.as_str(), "srgb" | "srgba" | "new" | "splat")
        {
            "const "
        } else {
            ""
        };
        self.line(&format!("{}{}fn {}({}){} {{", vis, const_kw, fn_name, params_s, ret_s));
        self.indent += 1;
        let prev_setter = std::mem::replace(&mut self.in_type_setter, matches!(tm.kind, TypeMethodKind::Set));
        // Same save/restore-around-emit_body dance as emit_fn (emit_top.rs) -- `in_throws`
        // gates `emit_throw`'s Err(...)-vs-panic! choice and the tail-expression Ok(...)
        // wrapping in emit_stmt.rs; `fn_return_ty` is consulted by `emit_return` for
        // explicit `return expr` statements.
        let prev_throws = self.in_throws;
        let prev_returns_void = self.fn_returns_void;
        let prev_declared_void = self.fn_declared_void;
        let prev_fn_return_ty = self.fn_return_ty.clone();
        self.in_throws = tm.throws;
        self.fn_returns_void = !tm.throws && declared_void;
        self.fn_declared_void = declared_void;
        self.fn_return_ty = promoted_return_ty;
        // A type-level method's params were never fed into the per-function-body
        // local-variable bookkeeping `seed_param_locals` populates (emit_top.rs) --
        // unlike `emit_fn`, which does this for every regular function/instance method.
        // Confirmed real gap, not just a throws-adjacent nicety: a plain (non-throwing)
        // `type def`/`type req` taking a `string` param already mis-transpiled `s.length`
        // as `s::length` (treating the unregistered param as a type/module path) --
        // exercised by tests/cases/type_def_typed_throws.br once it's wired into
        // tests/transpile.rs. Save/take/restore the same sets `seed_param_locals` writes
        // to, so entries seeded here don't leak into the next item's body (same rationale
        // as emit_fn's own per-function save/restore of these sets).
        let prev_known_local_vars   = std::mem::take(&mut self.known_local_vars);
        let prev_var_types          = std::mem::take(&mut self.var_types);
        let prev_dict_vars          = std::mem::take(&mut self.dict_vars);
        let prev_set_vars           = std::mem::take(&mut self.set_vars);
        let prev_string_vars        = std::mem::take(&mut self.string_vars);
        let prev_var_mutex_types    = std::mem::take(&mut self.var_mutex_types);
        let prev_var_mutex_task_types = std::mem::take(&mut self.var_mutex_task_types);
        let prev_var_rwlock_types   = std::mem::take(&mut self.var_rwlock_types);
        let prev_var_rwlock_task_types = std::mem::take(&mut self.var_rwlock_task_types);
        let prev_arc_vars           = std::mem::take(&mut self.arc_vars);
        let prev_rc_vars            = std::mem::take(&mut self.rc_vars);
        let prev_optional_vars      = std::mem::take(&mut self.optional_vars);
        let prev_managed_mutex_vars = std::mem::take(&mut self.managed_mutex_vars);
        let prev_managed_refcell_vars = std::mem::take(&mut self.managed_refcell_vars);
        let prev_var_struct_types   = std::mem::take(&mut self.var_struct_types);
        let prev_var_struct_type    = std::mem::take(&mut self.var_struct_type);
        let prev_task_vars          = std::mem::take(&mut self.task_vars);
        let prev_throws_fn_params   = std::mem::take(&mut self.throws_fn_params);
        let prev_var_newtype_type   = std::mem::take(&mut self.var_newtype_type);
        // `seed_param_locals` also consults `self.inferred_qualifiers` (to populate the
        // mutex/rwlock/arc tracking sets for a BARE param whose 'actor'/'guard' qualifier
        // came from inference rather than an explicit annotation — see its own doc comment).
        // Unlike `emit_fn`, nothing runs `infer_qualifiers` for `tm`'s own params/body before
        // this call, so `self.inferred_qualifiers` here is still whatever the *previously*
        // emitted item's body left behind — a stale map keyed by unrelated variable names.
        // Left in place, a `tm` param that happens to share a name with one of those stale
        // entries would wrongly be treated as mutex/rwlock/arc-qualified regardless of its
        // own (possibly primitive) declared type — confirmed via a real `cargo build`
        // regression: a plain `int c` type-method param emitted `Arc::clone(&c)` on an
        // `isize`. Clear it before seeding so the lookup finds nothing (never wired up for
        // type-method params to begin with — see the gap noted above) and restore the
        // caller's map afterward, same save/take/restore rationale as every other set here.
        let prev_inferred_qualifiers = std::mem::take(&mut self.inferred_qualifiers);
        // Lent `mut` params are `&mut T` bindings: record that so a forwarded argument is
        // reborrowed (`&mut *c`, `emit_lent_arg`) and a buffer call sees a reference.
        let lent_names: Vec<String> = tm.params.iter()
            .filter(|p| self.is_lent_param(p, true)).map(|p| p.name.clone()).collect();
        for n in &lent_names { self.inferred_qualifiers.insert(n.clone(), OwnerQual::BorrowMut); }
        // `emit_body` re-runs `infer_qualifiers`, which clears the map above and re-adds
        // `BorrowMut` for exactly `fn_current_params_lent` — so seed that (and only the
        // lent params in `fn_current_params`, so no other inference is switched on for a
        // type method's params, whose signature is rendered without it).
        let prev_fn_current_params = std::mem::take(&mut self.fn_current_params);
        let prev_fn_current_params_lent = std::mem::take(&mut self.fn_current_params_lent);
        self.fn_current_params = tm.params.iter()
            .filter(|p| lent_names.contains(&p.name))
            .filter_map(|p| p.ty.as_ref().map(|ty| (p.name.clone(), ty.clone())))
            .collect();
        self.fn_current_params_lent = lent_names.iter().cloned().collect();
        let prev_fn_current_params_mut = std::mem::replace(&mut self.fn_current_params_mut, lent_names.iter().cloned().collect());
        let prev_content_mutable_params = std::mem::take(&mut self.content_mutable_params);
        self.content_mutable_params = lent_names.into_iter().collect();
        self.seed_param_locals(&tm.params);
        self.emit_body(&tm.body);
        self.fn_current_params = prev_fn_current_params;
        self.fn_current_params_lent = prev_fn_current_params_lent;
        self.fn_current_params_mut = prev_fn_current_params_mut;
        self.inferred_qualifiers = prev_inferred_qualifiers;
        self.content_mutable_params = prev_content_mutable_params;
        self.var_newtype_type   = prev_var_newtype_type;
        self.throws_fn_params   = prev_throws_fn_params;
        self.task_vars          = prev_task_vars;
        self.var_struct_types   = prev_var_struct_types;
        self.var_struct_type    = prev_var_struct_type;
        self.managed_refcell_vars = prev_managed_refcell_vars;
        self.managed_mutex_vars = prev_managed_mutex_vars;
        self.optional_vars      = prev_optional_vars;
        self.rc_vars            = prev_rc_vars;
        self.arc_vars           = prev_arc_vars;
        self.var_rwlock_task_types = prev_var_rwlock_task_types;
        self.var_rwlock_types   = prev_var_rwlock_types;
        self.var_mutex_task_types = prev_var_mutex_task_types;
        self.var_mutex_types    = prev_var_mutex_types;
        self.string_vars        = prev_string_vars;
        self.dict_vars          = prev_dict_vars;
        self.set_vars           = prev_set_vars;
        self.var_types          = prev_var_types;
        self.known_local_vars   = prev_known_local_vars;
        self.fn_return_ty = prev_fn_return_ty;
        self.fn_declared_void = prev_declared_void;
        self.fn_returns_void = prev_returns_void;
        self.in_throws = prev_throws;
        self.in_type_setter = prev_setter;
        self.indent -= 1;
        self.line("}");
    }

    pub(crate) fn emit_setter(&mut self, setter: &SetDecl) {
        let vis = if setter.is_pub { "pub " } else { "" };
        let param = format!("{}: {}", setter.param_name, self.emit_type(&setter.param_ty));
        self.line(&format!("{}fn set_{}(&mut self, {}) {{", vis, setter.name, param));
        self.indent += 1;
        // Register the setter's own parameter as a known local — same reason and
        // pattern as `emit_init` above: without this, `set balance(balance): self.balance
        // = balance`'s RHS `balance` is (wrongly) resolved as an implicit `self.balance`
        // access (`emit_expr.rs`'s `Var` resolution), so the emitted Rust becomes the
        // silent no-op `self.balance = self.balance;` instead of assigning the parameter.
        self.known_local_vars.insert(setter.param_name.clone());
        // Guard against recursive setter dispatch — same pattern and reason as
        // `in_type_setter` (see its own doc comment): the setter body's own
        // `self.<field> = ...` (for the same field this setter writes) must be a
        // plain field write, not another call into this exact setter.
        let prev_in_instance_setter = self.in_instance_setter.replace(setter.name.clone());
        self.emit_body(&setter.body);
        self.in_instance_setter = prev_in_instance_setter;
        self.known_local_vars.remove(setter.param_name.as_str());
        self.indent -= 1;
        self.line("}");
    }

    /// If the conversion body is a bare `self.field` access, return the Rust field name.
    /// In that case we can emit a reference-returning pair (&T / &mut T) instead of a
    /// value-returning method (T by clone).
    pub(crate) fn self_field_access_body(body: &[Stmt]) -> Option<String> {
        if let [Stmt::Expr(e)] = body {
            if let ExprKind::Field(obj, field) = &e.kind {
                if matches!(&obj.kind, ExprKind::Var(v) if v == "self") {
                    return Some(field.clone());
                }
            }
        }
        None
    }

    /// The generics of `impl<..> Trait for Generic<..>`: a generic struct's trait implementations
    /// call its inherent methods, so they carry the inherent impl's bounds (`Clone`, the
    /// `where_clause` ones), and in multi-threaded output also `Send + Sync` when `Trait` is a
    /// declared non-generic trait (those have `Send + Sync` supertraits, see `emit_trait`).
    /// A non-generic struct keeps `plain`.
    fn trait_impl_generics(&self, s: &StructDecl, trait_name: &str, plain: &str) -> String {
        if s.type_params.is_empty() {
            return plain.to_string();
        }
        let send_sync = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi)
            && !trait_name.contains('<')
            && self.trait_method_names.contains_key(trait_name);
        let needs_static = self.downcast_traits.contains(trait_name)
            || (self.config.ecs_backend == EcsBackend::Boring && matches!(trait_name, "Component" | "Resource"));
        let extra = match (send_sync, needs_static) {
            (true, true) => " + Send + Sync + 'static",
            (true, false) => " + Send + Sync",
            (false, true) => " + 'static",
            (false, false) => "",
        };
        type_params_impl_bounded_extra_str(&s.type_params, &s.where_clause, extra)
    }

    pub(crate) fn emit_conversion(&mut self, conv: &AsDecl) {
        let ty = self.emit_type(&conv.ty);
        let method_name = format!("into_{}", ty.to_lowercase());
        let vis = if conv.is_pub { "pub " } else { "" };

        if let Some(field) = Self::self_field_access_body(&conv.body) {
            // Body is `self.field` — emit a value-returning immutable method (for `d as T` casts)
            // plus a mutable-reference method `into_T_mut` (for mutation of the inner field).
            self.line(&format!("{}fn {}(&self) -> {} {{", vis, method_name, ty));
            self.indent += 1;
            self.line(&format!("self.{}.clone()", field));
            self.indent -= 1;
            self.line("}");
            self.blank();
            let mut_method = format!("{}_mut", method_name);
            self.line(&format!("{}fn {}(&mut self) -> &mut {} {{", vis, mut_method, ty));
            self.indent += 1;
            self.line(&format!("&mut self.{}", field));
            self.indent -= 1;
            self.line("}");
        } else {
            // Computed body — emit a single value-returning method.
            self.line(&format!("{}fn {}(&self) -> {} {{", vis, method_name, ty));
            self.indent += 1;
            self.emit_body(&conv.body);
            self.indent -= 1;
            self.line("}");
        }
    }

    /// Rewrites a `@derive(...)` argument list, qualifying bare `Serialize`/`Deserialize` to
    /// `serde::Serialize`/`serde::Deserialize`. Rust's derive-macro position accepts a path
    /// there (stable since edition 2018), so this sidesteps ever needing to emit a `use
    /// serde::{Serialize, Deserialize};` import — Boring emits no such import today, so the
    /// bare spelling docs/book.md's `json`/`fromJson` section actually documents
    /// (`@derive(Serialize, Deserialize)`) failed to compile: "cannot find derive macro
    /// `Deserialize` in this scope" / an unsatisfied `serde::Deserialize` trait bound.
    /// Mirrors the existing `thiserror::Error` auto-qualification in `emit_enum` below.
    ///
    /// Also flips `uses_serde` (Cargo.toml gets the `serde` dependency) on any qualifying
    /// name, not just when this file also happens to call `json()`/`fromJson()` — e.g. a
    /// struct declared in one file and (de)serialized from another.
    ///
    /// Also rejects `Introspect` here — the natural first mistake for anyone used to
    /// `@derive(Debug, Clone, ...)` is to reach for `@derive(Introspect)` too, but
    /// `Introspect`'s `impl` body is transpiler-synthesized (`emit_introspect_struct_impl`/
    /// `emit_introspect_enum_impl`), not a real proc-macro derive — left unqualified, it
    /// would silently emit `#[derive(Introspect)]`, which fails downstream with a confusing
    /// "cannot find derive macro `Introspect`" from rustc instead of a clear Boring-level
    /// error pointing at the fix (`as Introspect` in the header).
    fn qualify_serde_derive_args(&self, args: &[String], line: usize, col: usize) -> Vec<String> {
        args.iter().filter_map(|a| match a.as_str() {
            "Serialize" => { self.uses_serde.set(true); Some("serde::Serialize".to_string()) }
            "Deserialize" => { self.uses_serde.set(true); Some("serde::Deserialize".to_string()) }
            "serde::Serialize" | "serde::Deserialize" => { self.uses_serde.set(true); Some(a.clone()) }
            "Introspect" => {
                self.push_error(line, col,
                    "'Introspect' cannot be added via '@derive(...)' — it is not a real \
                     derive macro (its impl is synthesized by the compiler, not a proc macro). \
                     Declare it in the header instead: 'struct X as Introspect:' / \
                     'enum X as Introspect:'");
                None
            }
            _ => Some(a.clone()),
        }).collect()
    }

    /// Resolves a Boring field/param type to the Rust primitive type name it maps to, or
    /// `None` when it isn't one of the plain scalars/string `FieldValue` can
    /// represent (a nested struct/enum, a collection, `Option`, an actor/guard wrapper, a
    /// generic type-param, ...). Shared by every introspect codegen helper below — both the
    /// "produce a `FieldValue`" direction (`introspect_field_value_expr`, always total —
    /// falls back to `Other`/Debug for a `None` here) and the "consume a `FieldValue`"
    /// direction (`introspect_extract_expr`, genuinely partial — a `None` here means the
    /// field/param can't be round-tripped, so the caller must leave it out of the reflected
    /// `Field`/`Method` entirely rather than emit a setter/unpacker that would always fail).
    ///
    /// Primitive Boring type keywords (`int`, `float`, `bool`, `string`, ...) parse as
    /// `Type::Named("int")` etc, NOT the dedicated `Type::Int`/`Type::Float64`/... variants
    /// (those are reserved for the capitalized spellings, `Int`/`Float`/...) — see
    /// `parse_type_base`. Resolved through `normalize_type_name` (the same helper
    /// `emit_type`/`emit_field_type` use) to get the actual Rust primitive name regardless of
    /// which spelling/form was used, rather than duplicating that whole alias table here.
    fn introspect_resolve_ty(&self, ty: &Type) -> Option<String> {
        let mut ty = ty;
        while let Type::Mut(inner) = ty { ty = inner; }
        match ty {
            Type::Named(n) => {
                let r = normalize_type_name(n, self.use_rc_str());
                match r.as_str() {
                    "isize" | "usize" | "i8" | "i16" | "i32" | "i64" | "i128"
                    | "u8" | "u16" | "u32" | "u64" | "u128"
                    | "f32" | "f64" | "bool" | "Rc<str>" | "Arc<str>" => Some(r),
                    _ => None,
                }
            }
            Type::Int => Some("isize".to_string()),
            Type::Uint => Some("usize".to_string()),
            Type::Int8 => Some("i8".to_string()),
            Type::Int16 => Some("i16".to_string()),
            Type::Int32 => Some("i32".to_string()),
            Type::Int64 => Some("i64".to_string()),
            Type::Int128 => Some("i128".to_string()),
            Type::Uint8 => Some("u8".to_string()),
            Type::Uint16 => Some("u16".to_string()),
            Type::Uint32 => Some("u32".to_string()),
            Type::Uint64 => Some("u64".to_string()),
            Type::Uint128 => Some("u128".to_string()),
            Type::Float16 => Some("half::f16".to_string()),
            Type::Float32 => Some("f32".to_string()),
            Type::Float64 => Some("f64".to_string()),
            Type::Bool => Some("bool".to_string()),
            Type::Str => Some(if self.use_rc_str() { "Rc<str>" } else { "Arc<str>" }.to_string()),
            _ => None,
        }
    }

    /// Resolves a Boring field type to its `FieldValue` constructor expression, given the Rust
    /// expression string that reads the field's value. Shared by `emit_introspect_struct_impl`
    /// (`access` = `"s.x"`, a direct place through a downcast reference — no deref needed even
    /// for a scalar) and `emit_introspect_enum_impl` (`access` = a match-arm-bound variable
    /// name — e.g. `"f0"` — which, under Rust's default match ergonomics, binds as `&T` when
    /// matching through `&self`, so `is_ref_binding` must be `true` there to insert the `*` a
    /// scalar/bool cast needs; `Str`'s `.clone()` and `Other`'s `{:?}` work unchanged either
    /// way). Always total — a type `introspect_resolve_ty` doesn't recognize falls back to
    /// `FieldValue::Other`, Debug-formatted (needs no per-kind unwrapping logic: `{:?}` already
    /// works uniformly as long as the wrapped value itself is `Debug`, which every Boring
    /// struct/enum already derives by default).
    fn introspect_field_value_expr(&self, ty: &Type, access: &str, is_ref_binding: bool, allow_nested: bool) -> String {
        let resolved = self.introspect_resolve_ty(ty);
        let deref = if is_ref_binding { "*" } else { "" };
        match resolved.as_deref() {
            Some("isize") | Some("usize")
            | Some("i8") | Some("i16") | Some("i32") | Some("i64") | Some("i128")
            | Some("u8") | Some("u16") | Some("u32") | Some("u64") | Some("u128")
                => format!("FieldValue::Int({}{} as isize)", deref, access),
            Some("f32") | Some("f64")
                => format!("FieldValue::Float({}{} as f64)", deref, access),
            Some("bool")
                => format!("FieldValue::Bool({}{})", deref, access),
            Some("Rc<str>") | Some("Arc<str>")
                => format!("FieldValue::Str({}.clone())", access),
            _ => {
                // `allow_nested` restricts `Nested`/`Actor`/`Guard` detection to the two
                // call sites that reach a real struct FIELD (instance or type-level `type
                // let`) — see `introspect_nested_field_value_expr`'s doc comment for why
                // this is a separate flag from `is_ref_binding` (both struct fields and
                // method-return-value conversions call this fn with `is_ref_binding:
                // false`, but only fields are in scope for this iteration).
                if allow_nested {
                    if let Some(expr) = self.introspect_nested_field_value_expr(ty, access, is_ref_binding) {
                        return expr;
                    }
                }
                format!("FieldValue::Other(format!(\"{{:?}}\", {}))", access)
            }
        }
    }

    /// Detects whether a struct/type-level FIELD's own declared type qualifies for
    /// `FieldValue::Nested`/`Actor`/`Guard` instead of the `Other`/Debug fallback — see
    /// the `boring_introspect_trait_design` memo's "`Nested`/`Actor`/`Guard` FieldValue
    /// variants" section for the full design. `None` means "keep falling back to
    /// `Other`", exactly today's behavior — this check is purely additive.
    ///
    /// Only reachable via `introspect_field_value_expr`'s `allow_nested` flag, which is
    /// `true` only at the two call sites that resolve a real FIELD (`s.field` for an
    /// instance field, `Type::CONST` for a `type let`) — never for a method's return
    /// value, and never for an enum variant field (out of scope this round, see the
    /// design memo's scope note).
    ///
    /// A field qualifies only when its own type is itself a struct/enum that declares
    /// `as Introspect` in its header (checked via `struct_protocols`, which — see
    /// `pre_scan`/`pre_scan_struct_item` — is populated for both structs AND enums,
    /// despite the field's name predating enum support). For the `'inline`/`'owned`
    /// qualifiers (→ `FieldValue::Nested`, `T`/`Box<T>` in Rust) the target type must
    /// ALSO be `Clone` (`Box::new(access.clone())`/`access.clone()` needs `T: Clone` —
    /// checked via `struct_derives_clone`, or `all_enum_types` since every enum always
    /// derives `Clone`, see `emit_enum`). `'shared`/`'actor`/`'actor'task`/`'guard`/
    /// `'guard'task` need NO such check — `access.clone()` there only ever clones the
    /// OUTER handle (`Rc`/`Arc`, a cheap refcount bump — `impl<T: ?Sized> Clone for
    /// Rc<T>`/`Arc<T>` has no `T: Clone` bound at all), never `T` itself; the blanket
    /// `Rc<T>`/`Arc<T>` (strong) and `RefCell<T>`/`Mutex<T>`/`RwLock<T>`/tokio
    /// equivalents (weak) delegate impls in `emit_introspect_prelude` make the
    /// resulting `Box<Rc<RefCell<T>>>`-shaped value coerce to `Box<dyn Introspect>`
    /// with no `T: Clone` bound anywhere in the chain.
    fn introspect_nested_field_value_expr(&self, ty: &Type, access: &str, is_ref_binding: bool) -> Option<String> {
        let mut ty = ty;
        while let Type::Mut(inner) = ty { ty = inner; }
        let deref = if is_ref_binding { "*" } else { "" };

        // (FieldValue variant tag, the qualifier's inner type, whether the constructor
        // needs an explicit `Box::new(...)` wrapper — `'owned` doesn't, its `access` is
        // already a `Box<T>` that coerces directly — and whether `T: Clone` is required).
        let (variant, inner_ty, needs_box_new, needs_clone): (&str, &Type, bool, bool) = match ty {
            // Bare `Point` (no qualifier written) — struct fields are always inline in
            // the parent's own allocation by default (see `emit_field_type`'s doc), same
            // Rust shape as an explicit `'inline`.
            Type::Named(_) => ("Nested", ty, true, true),
            Type::Qualified(inner, OwnerQual::Inline) => ("Nested", inner.as_ref(), true, true),
            Type::Qualified(inner, OwnerQual::Owned) => ("Nested", inner.as_ref(), false, true),
            Type::Qualified(inner, OwnerQual::Shared) => ("Nested", inner.as_ref(), true, false),
            Type::Qualified(inner, OwnerQual::Actor | OwnerQual::ActorTask) => ("Actor", inner.as_ref(), true, false),
            Type::Qualified(inner, OwnerQual::Guard | OwnerQual::GuardTask) => ("Guard", inner.as_ref(), true, false),
            _ => return None,
        };
        let type_name = match inner_ty {
            Type::Named(n) => n.as_str(),
            _ => return None,
        };
        let implements_introspect = self.struct_protocols.get(type_name)
            .map(|protocols| protocols.iter().any(|p| p == "Introspect"))
            .unwrap_or(false);
        if !implements_introspect { return None; }
        if needs_clone {
            let is_clone = self.all_enum_types.contains(type_name)
                || (self.struct_derives_clone.contains(type_name) && !self.struct_holds_dyn(type_name, false, &mut vec![]));
            if !is_clone { return None; }
        }
        let cloned = format!("{}{}.clone()", deref, access);
        let payload = if needs_box_new { format!("Box::new({})", cloned) } else { cloned };
        Some(format!("FieldValue::{}({})", variant, payload))
    }

    /// The reverse of `introspect_field_value_expr`: given a Rust expression evaluating to
    /// `&FieldValue` and the *target* Boring type, produces a Rust match-expression that
    /// extracts a concrete value of that type — or `None` when the type isn't one of the
    /// typed `FieldValue` variants (genuinely partial, unlike the two helpers above: a
    /// `FieldValue::Other(String)` only ever holds an already-flattened Debug string, so there
    /// is no way to reconstruct an arbitrary field/param type from it). Callers use `None` to
    /// mean "leave this field's setter / this method out of `introspect()`'s reflected list
    /// entirely" rather than emit code that would always fail at runtime.
    fn introspect_extract_expr(&self, ty: &Type, src: &str, label: &str) -> Option<String> {
        let resolved = self.introspect_resolve_ty(ty)?;
        Some(match resolved.as_str() {
            "isize" | "usize" | "i8" | "i16" | "i32" | "i64" | "i128"
            | "u8" | "u16" | "u32" | "u64" | "u128" => format!(
                "match {src} {{ FieldValue::Int(v) => *v as {resolved}, _ => return Err(\"wrong argument type for '{label}': expected an integer\".into()) }}"
            ),
            "f32" | "f64" => format!(
                "match {src} {{ FieldValue::Float(v) => *v as {resolved}, _ => return Err(\"wrong argument type for '{label}': expected a float\".into()) }}"
            ),
            "bool" => format!(
                "match {src} {{ FieldValue::Bool(v) => *v, _ => return Err(\"wrong argument type for '{label}': expected a bool\".into()) }}"
            ),
            "Rc<str>" | "Arc<str>" => format!(
                "match {src} {{ FieldValue::Str(v) => v.clone(), _ => return Err(\"wrong argument type for '{label}': expected a string\".into()) }}"
            ),
            _ => return None,
        })
    }

    /// True when `m` should appear in `introspect()`'s `methods` list AT ALL — per the
    /// "Method visibility expansion" (see the `boring_introspect_trait_design` memo),
    /// `native` (body is runtime-implemented, nothing Boring-level to call) is the ONLY
    /// true exclusion; `m.qualifier.is_some()` (a `def Type.method()` ext-style method,
    /// structurally not a plain method of the type whose `s.methods`/`e.methods` list is
    /// being walked) is excluded too, defensively, though it should never actually appear
    /// there. Every other shape — `task`/`stream`/`throws`/variadic/defaulted/non-typed-
    /// param methods — is now visible; whether a real call body exists for it is a
    /// SEPARATE question, answered by `introspect_method_is_callable` below.
    fn introspect_method_is_visible(&self, m: &FnDecl) -> bool {
        if m.is_native { return false; }
        if m.qualifier.is_some() { return false; }
        true
    }

    /// True when a real, working call body can be generated for `m`'s `request`/`modify`
    /// entry — this is the EXACT predicate that gates both `Method.isCallable` and whether
    /// `MethodAccess`'s dispatch slot is `Some`/`None` (built from this same check at the
    /// same call site in `build_introspect_methods`, so the two can never disagree, same
    /// discipline as the `isRebindable`/setter-availability fix). `task`/`stream` are
    /// excluded — invoking either is a genuinely different call shape (a `Future`/an
    /// iterator of `FieldValue`s, not one synchronous value) that `request`/`modify` don't
    /// attempt this iteration. A non-primitive PARAMETER type is excluded too — see
    /// `introspect_extract_expr`'s doc comment for why (no way to round-trip an arbitrary
    /// type back out of a `[FieldValue]` args array) — likewise variadic/defaulted params
    /// (no argument-count-with-defaults resolution attempted). `throws` is NOT excluded —
    /// genuinely callable now (the generated body propagates the underlying `Result` via
    /// `?`, since a `throws` method's real Rust return type, `Result<T, Box<dyn
    /// std::error::Error + Send + Sync>>`, is exactly `IntrospectError`'s alias target, no
    /// conversion needed). The return type is never a reason to exclude a method —
    /// `introspect_field_value_expr` is total (falls back to `Other`/Debug).
    fn introspect_method_is_callable(&self, m: &FnDecl) -> bool {
        if !self.introspect_method_is_visible(m) { return false; }
        if m.task || m.stream { return false; }
        for p in &m.params {
            if p.variadic || p.default.is_some() { return false; }
            match &p.ty {
                Some(ty) => if self.introspect_resolve_ty(ty).is_none() { return false; },
                None => return false,
            }
        }
        true
    }

    /// The `MethodKind` for `m` — `Task`/`Stream` when it's declared that way, `Plain`
    /// otherwise (including `throws` methods, which are orthogonal to this tag).
    pub(crate) fn introspect_method_kind_expr(m: &FnDecl) -> &'static str {
        if m.task { "MethodKind::Task" }
        else if m.stream { "MethodKind::Stream" }
        else { "MethodKind::Plain" }
    }

    /// Builds the free dispatch functions (one per reflectable method) for `methods`, and
    /// returns `(entry_literals, fn_item_texts)` — the `Method { ... }` entry-literal strings
    /// (in the same order) to place inside `introspect()`'s `methods: vec![...]`, and the raw
    /// Rust free-fn item text for each, to be emitted by the caller *after* the enclosing
    /// `impl Introspect for ... { fn introspect() { ... } }` block has been closed (this
    /// function does not emit anything itself — it only builds strings — precisely so a caller
    /// assembling `introspect()`'s body doesn't interleave top-level `fn` items into the middle
    /// of that body's own text stream). Shared verbatim by the struct and enum paths — an
    /// enum's methods are scoped to the WHOLE type regardless of variant (see
    /// `emit_introspect_enum_impl`'s doc comment), so the codegen is identical to a struct's:
    /// downcast `&dyn Introspect`/`&mut dyn Introspect` back to the concrete (possibly generic)
    /// type, unpack `args: &[FieldValue]` positionally, call the real method, re-wrap the
    /// return value.
    fn build_introspect_methods(
        &self, type_name: &str, methods: &[FnDecl], tp_impl: &str, tp_use: &str,
    ) -> (Vec<String>, Vec<String>) {
        let str_ty = if self.use_rc_str() { "Rc" } else { "Arc" };
        let mut entries = Vec::new();
        let mut fns: Vec<String> = Vec::new();
        for m in methods {
            if !self.introspect_method_is_visible(m) { continue; }
            let is_callable = self.introspect_method_is_callable(m);
            let tpg = if tp_impl.is_empty() { String::new() } else { format!("::{}", tp_use) };
            let fn_ref = if is_callable {
                let fn_name = format!("__introspectCall_{}_{}", type_name, m.name);
                let mut body: Vec<String> = Vec::new();
                let instance_ty = if m.mutating { "&mut dyn Introspect" } else { "&dyn Introspect" };
                let (as_any, downcast) = if m.mutating {
                    ("__introspectAsAnyMut", "downcast_mut")
                } else {
                    ("__introspectAsAny", "downcast_ref")
                };
                body.push(format!(
                    "let s = instance.{as_any}().{downcast}::<{type_name}{tp_use}>().ok_or(\"wrong instance type for method '{}'\")?;",
                    m.name
                ));
                body.push(format!(
                    "if args.len() != {} {{ return Err(\"wrong argument count for method '{}'\".into()); }}",
                    m.params.len(), m.name
                ));
                let mut arg_names = Vec::new();
                for (i, p) in m.params.iter().enumerate() {
                    let ty = p.ty.as_ref().expect("checked callable");
                    let extracted = self.introspect_extract_expr(ty, &format!("&args[{}]", i), &p.name)
                        .expect("checked callable");
                    let an = format!("a{}", i);
                    body.push(format!("let {} = {};", an, extracted));
                    arg_names.push(an);
                }
                // `throws` methods are genuinely callable now: their real Rust return
                // type is `Result<T, Box<dyn std::error::Error + Send + Sync>>` — exactly
                // `IntrospectError`'s alias target — so `?` propagates the underlying
                // error with no conversion needed.
                let call_expr = format!("s.{}({})", m.name, arg_names.join(", "));
                let call_expr = if m.throws { format!("{}?", call_expr) } else { call_expr };
                match &m.return_ty {
                    Some(rty) if !matches!(rty, Type::Void) => {
                        body.push(format!("let r = {};", call_expr));
                        body.push(format!("Ok({})", self.introspect_field_value_expr(rty, "r", false, false)));
                    }
                    _ => {
                        body.push(format!("{};", call_expr));
                        body.push("Ok(FieldValue::Other(\"()\".to_string()))".to_string());
                    }
                }
                fns.push(format!(
                    "#[allow(non_snake_case)]\nfn {fn_name}{tp_impl}({instance_arg}: {instance_ty}, args: &[FieldValue]) -> Result<FieldValue, IntrospectError> {{\n    {body}\n}}",
                    fn_name = fn_name, tp_impl = tp_impl, instance_arg = "instance", instance_ty = instance_ty,
                    body = body.join("\n    "),
                ));
                format!("Some({}{})", fn_name, tpg)
            } else {
                "None".to_string()
            };
            let access = if m.mutating {
                format!("MethodAccess::InstanceDef({})", fn_ref)
            } else {
                format!("MethodAccess::InstanceReq({})", fn_ref)
            };
            entries.push(format!(
                "Method {{ name: {str_ty}::from(\"{}\"), isPublic: {}, isInstance: true, isMutable: {}, isCallable: {}, isThrowing: {}, kind: {}, access: {} }}",
                m.name, m.is_pub, m.mutating, is_callable, m.throws, Self::introspect_method_kind_expr(m), access,
            ));
        }
        (entries, fns)
    }

    /// Builds type-level (`type let`/`type def`/`type req`) `Field`/`Method` reflection
    /// entries — the no-`instance` overloads (see `emit_introspect_prelude`'s
    /// `FieldAccess`/`MethodAccess::Type` doc). Also used for enums (which have no
    /// `type let`/`type var`, so they pass an empty `type_vars` and only get methods) and
    /// NON-GENERIC-ONLY (a `type let`/`type def` inside `impl<T> Struct<T>` has no single
    /// T-independent Rust item to reference from a plain, non-generic `fn() -> ...`
    /// pointer — the call site gates this by only calling here when `s.type_params` is
    /// empty). Also `type let` only, never `type var` — a mutable type-level var lowers to
    /// a module-level `static ... Mutex<...>` (see `emit_type_var_const`), and wiring
    /// `getStatic`/`setStatic` through a lock is deferred, not attempted here (documented
    /// gap; there is no `getMutStatic` — `getMut()` was dropped entirely, see the design
    /// memo). `type set` type-methods are skipped too (a property-setter-
    /// shaped type method, distinct from a plain callable — same "not attempted yet"
    /// reason, see `introspect_type_method_is_visible`).
    fn build_introspect_type_members(
        &self, type_name: &str, type_vars: &[TypeVar], type_methods: &[TypeMethod],
    ) -> (Vec<String>, Vec<String>, Vec<String>) {
        let str_ty = if self.use_rc_str() { "Rc" } else { "Arc" };
        let mut field_entries = Vec::new();
        let mut method_entries = Vec::new();
        let mut fns: Vec<String> = Vec::new();

        for tv in type_vars {
            let Some(ty) = &tv.ty else { continue };
            if tv.mutable {
                // `type var` → module-level `static {STRUCT}_{FIELD}: Mutex<T>` (see
                // `emit_struct`). Getter locks and converts; setter exists only when the
                // type round-trips through `FieldValue` (same rule as instance fields),
                // and — like a direct `Type.x = v` — goes through `type set x` if declared.
                let mangled = format!("{}_{}", type_name.to_uppercase(), tv.name.to_uppercase());
                let get_fn = format!("__introspectGetStatic_{}_{}", type_name, tv.name);
                // A static's string is always `Arc<str>` (statics must be `Sync`), while
                // `FieldValue::Str` holds the program's own string type (`Rc<str>` under
                // single threading) — convert through `&str` on both sides.
                let is_str = matches!(self.introspect_resolve_ty(ty).as_deref(), Some("Rc<str>") | Some("Arc<str>"));
                let value_expr = if is_str { "FieldValue::Str((&*(*g)).into())".to_string() }
                    else { self.introspect_field_value_expr(ty, "(*g)", false, false) };
                fns.push(format!(
                    "#[allow(non_snake_case)]\nfn {get_fn}() -> Result<FieldValue, IntrospectError> {{\n    let g = {mangled}.lock().unwrap_or_else(|e| e.into_inner());\n    Ok({value_expr})\n}}",
                ));
                let setter = match self.introspect_extract_expr(ty, "&value", &tv.name) {
                    Some(extracted) => {
                        let set_fn = format!("__introspectSetStatic_{}_{}", type_name, tv.name);
                        let has_type_set = type_methods.iter().any(|tm|
                            matches!(tm.kind, crate::ast::TypeMethodKind::Set) && tm.name == tv.name);
                        let store = if has_type_set {
                            format!("{}::set_{}(v);", type_name, tv.name)
                        } else if is_str {
                            format!("*{mangled}.lock().unwrap_or_else(|e| e.into_inner()) = (&*v).into();")
                        } else {
                            format!("*{mangled}.lock().unwrap_or_else(|e| e.into_inner()) = v;")
                        };
                        fns.push(format!(
                            "#[allow(non_snake_case)]\nfn {set_fn}(value: FieldValue) -> Result<(), IntrospectError> {{\n    let v = {extracted};\n    {store}\n    Ok(())\n}}"
                        ));
                        format!("Some({set_fn})")
                    }
                    None => "None".to_string(),
                };
                field_entries.push(format!(
                    "Field {{ name: {str_ty}::from(\"{}\"), isPublic: {}, isInstance: false, isMutable: false, isRebindable: {}, access: FieldAccess::Type {{ getter: {get_fn}, setter: {setter} }} }}",
                    tv.name, tv.is_pub, setter != "None",
                ));
                continue;
            }
            let const_ref = format!("{}::{}", type_name, tv.name.to_uppercase());
            let fn_name = format!("__introspectGetStatic_{}_{}", type_name, tv.name);
            fns.push(format!(
                "#[allow(non_snake_case)]\nfn {fn_name}() -> Result<FieldValue, IntrospectError> {{\n    Ok({})\n}}",
                self.introspect_field_value_expr(ty, &const_ref, false, true),
            ));
            field_entries.push(format!(
                "Field {{ name: {str_ty}::from(\"{}\"), isPublic: {}, isInstance: false, isMutable: false, isRebindable: false, access: FieldAccess::Type {{ getter: {fn_name}, setter: None }} }}",
                tv.name, tv.is_pub,
            ));
        }

        for tm in type_methods {
            if !self.introspect_type_method_is_visible(tm) { continue; }
            let is_callable = self.introspect_type_method_is_callable(tm);
            let fn_ref = if is_callable {
                let fn_name = format!("__introspectCallStatic_{}_{}", type_name, tm.name);
                let mut body: Vec<String> = Vec::new();
                body.push(format!(
                    "if args.len() != {} {{ return Err(\"wrong argument count for method '{}'\".into()); }}",
                    tm.params.len(), tm.name,
                ));
                let mut arg_names = Vec::new();
                for (i, p) in tm.params.iter().enumerate() {
                    let ty = p.ty.as_ref().expect("checked callable");
                    let extracted = self.introspect_extract_expr(ty, &format!("&args[{}]", i), &p.name)
                        .expect("checked callable");
                    let an = format!("a{}", i);
                    body.push(format!("let {} = {};", an, extracted));
                    arg_names.push(an);
                }
                // Same `throws` handling as the instance-scoped path above — the real
                // Rust return type already matches `IntrospectError`, so `?` alone works.
                let call_expr = format!("{}::{}({})", type_name, tm.name, arg_names.join(", "));
                let call_expr = if tm.throws { format!("{}?", call_expr) } else { call_expr };
                match &tm.return_ty {
                    Some(rty) if !matches!(rty, Type::Void) => {
                        body.push(format!("let r = {};", call_expr));
                        body.push(format!("Ok({})", self.introspect_field_value_expr(rty, "r", false, false)));
                    }
                    _ => {
                        body.push(format!("{};", call_expr));
                        body.push("Ok(FieldValue::Other(\"()\".to_string()))".to_string());
                    }
                }
                fns.push(format!(
                    "#[allow(non_snake_case)]\nfn {fn_name}(args: &[FieldValue]) -> Result<FieldValue, IntrospectError> {{\n    {}\n}}",
                    body.join("\n    "),
                ));
                format!("Some({})", fn_name)
            } else {
                "None".to_string()
            };
            let kind = if tm.task { "MethodKind::Task" } else { "MethodKind::Plain" };
            method_entries.push(format!(
                "Method {{ name: {str_ty}::from(\"{}\"), isPublic: {}, isInstance: false, isMutable: {}, isCallable: {}, isThrowing: {}, kind: {}, access: MethodAccess::Type({}) }}",
                tm.name, tm.is_pub, matches!(tm.kind, crate::ast::TypeMethodKind::Def), is_callable, tm.throws, kind, fn_ref,
            ));
        }

        (field_entries, method_entries, fns)
    }

    /// True when `m` should appear in `introspect()`'s type-level `methods` at all —
    /// `TypeMethodKind::Set` is excluded outright (a property-setter-shaped type method,
    /// structurally closer to `Field.set()` than to a plain callable — not attempted here,
    /// see `build_introspect_type_members`'s doc comment); every other `type def`/`type
    /// req` (including `task`/`throws`) is visible. `TypeMethod` has no `native` concept
    /// at all (no runtime-implemented type-level members), so unlike the instance-method
    /// version there is no other exclusion.
    fn introspect_type_method_is_visible(&self, m: &TypeMethod) -> bool {
        !matches!(m.kind, crate::ast::TypeMethodKind::Set)
    }

    /// True when a real call body can be generated for `m`'s type-level `call()` entry —
    /// same discipline as `introspect_method_is_callable`: this exact check gates both
    /// `Method.isCallable` and whether `MethodAccess::Type`'s slot is `Some`/`None`.
    /// `task` is excluded (different call shape, same reasoning as the instance-method
    /// case); `throws` is NOT excluded — genuinely callable, same `?`-propagation as the
    /// instance-scoped path (see `build_introspect_type_members`).
    fn introspect_type_method_is_callable(&self, m: &TypeMethod) -> bool {
        if !self.introspect_type_method_is_visible(m) { return false; }
        if m.task { return false; }
        for p in &m.params {
            if p.variadic || p.default.is_some() { return false; }
            match &p.ty {
                Some(ty) => if self.introspect_resolve_ty(ty).is_none() { return false; },
                None => return false,
            }
        }
        true
    }

    /// Emits the free-fn item texts `build_introspect_methods` built, each preceded by a
    /// blank line — call only after the enclosing `impl Introspect for ...` block is closed.
    fn emit_introspect_method_fns(&mut self, fns: &[String]) {
        for f in fns {
            self.blank();
            self.out.push_str(f);
            self.out.push('\n');
        }
    }

    /// Synthesizes `impl Introspect for {StructName} { ... }` from the struct's field/method
    /// list — see `emit_introspect_prelude`'s doc comment for why this can't be a
    /// `#[derive(...)]`, and the module-level `boring_introspect_trait_design` memo for the
    /// overall v2 handle-based design this implements.
    ///
    /// Covers both ways a struct's fields reach the generated Rust struct: the `struct X:
    /// <fields>` block form (`s.fields`, used directly), and the no-body-`init` form (`struct
    /// X: init(int a, int b):` with an empty body — see the "Fields from init (no-body form)"
    /// pass in `emit_struct` above, which emits each such init's params as the struct's own
    /// Rust fields when `s.fields` itself is empty). `introspect_fields` below normalizes both
    /// into one list so the rest of this function doesn't care which form produced them.
    ///
    /// Each field gets one generated free getter function (always emitted — `get()`/
    /// `introspect_field_value_expr` is total), plus a setter only when the field is
    /// reassignable (`f.mutable`) AND its type round-trips through `FieldValue`
    /// (`introspect_extract_expr`). `isMutable` (from `ty.grants_mut()`) is reported on
    /// `Field` as informational metadata only — there is no `getMut()`/write-in-place form
    /// (dropped post-ship: a scalar field can never be `mut`-qualified in Boring at all, so
    /// the only fields it could ever apply to are non-scalar and would need an opaque,
    /// Boring-source-unconsumable handle regardless — see the design memo). Methods are
    /// handled by the shared `emit_introspect_methods` helper.
    pub(crate) fn emit_introspect_struct_impl(&mut self, s: &StructDecl) {
        // Bounded impl type params, same pattern as the auto-Display impl above: a generic
        // field with a bare type-param type (`T`) hits the `Other` fallback, which needs
        // `T: Debug` (`Clone` alone isn't enough) — plus `'static`, required here (unlike
        // Display) because `Introspect: std::any::Any` needs `Self: 'static`, which for a
        // generic impl only holds when every type param is itself bounded `'static`.
        let tp_impl = if s.type_params.is_empty() {
            String::new()
        } else {
            let bounded: Vec<String> = s.type_params.iter()
                .map(|p| if p.starts_with('\'') { p.clone() }
                         else if p.starts_with('$') { emit_generic_param(p) }
                         else { format!("{}: Clone + std::fmt::Debug + 'static", p) })
                .collect();
            format!("<{}>", bounded.join(", "))
        };
        let tp_use = type_params_use_str(&s.type_params);

        let introspect_fields: Vec<(String, Type)> = if !s.fields.is_empty() {
            s.fields.iter().map(|f| (f.name.clone(), f.ty.clone())).collect()
        } else {
            let mut fields = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for init in &s.inits {
                if init.body.is_empty() {
                    for p in &init.params {
                        if seen.insert(p.name.clone()) {
                            let ty = p.ty.clone().unwrap_or_else(|| Type::Named("_unknown".to_string()));
                            fields.push((p.name.clone(), ty));
                        }
                    }
                }
            }
            fields
        };
        // Field-level pub/mutable/rebindable metadata only exists on the `s.fields` block
        // form (`FieldDecl`) — a no-body-init-derived "field" has no such bookkeeping (see
        // `pre_scan_struct_item`'s identical limitation), so those default to
        // `isPublic: true, isMutable: false, isRebindable: false` (permissive read, no
        // write-through), matching how the plain Rust field emission above already treats
        // init-only fields as always `pub`.
        let field_meta = |name: &str| -> (bool, bool, bool) {
            s.fields.iter().find(|f| f.name == name)
                .map(|f| (f.is_pub, f.ty.grants_mut(), f.mutable))
                .unwrap_or((true, false, false))
        };

        let str_ty = if self.use_rc_str() { "Rc" } else { "Arc" };
        // Turbofish suffix for referencing a generic free fn as a value from inside
        // `impl<T: ...> Introspect for StructName<T>` — e.g. `__introspectGet_Foo_x::<T>`.
        let tpg = if tp_impl.is_empty() { String::new() } else { format!("::{}", tp_use) };

        self.blank();
        self.line("#[allow(non_snake_case)]");
        self.line(&format!("impl{} Introspect for {}{} {{", tp_impl, s.name, tp_use));
        self.indent += 1;
        self.line("fn __introspectAsAny(&self) -> &dyn std::any::Any { self }");
        self.line("fn __introspectAsAnyMut(&mut self) -> &mut dyn std::any::Any { self }");
        // Backed by a per-type cache, not rebuilt on every call — `IntrospectInfo`'s own
        // structural data (names, fn pointers, booleans) never depends on any particular
        // instance, so computing the `Vec<Field>`/`Vec<Method>` once and handing back a
        // `&'static` reference from then on avoids reallocating both vecs (plus cloning every
        // Field/Method name string) on every `.introspect()` call. A static cache, not a Boring-language feature, since Boring already treats
        // every struct-typed value as reference-like (see the parameter-passing rules), this
        // is transparent to Boring source: `let info = w.introspect()` behaves identically
        // whether the Rust-level return is owned or `&'static`.
        //
        // Multi (`Arc<str>` fields, `Sync`): a plain `static OnceLock<IntrospectInfo>` works
        // directly — `static` items are checked for `Sync` unconditionally, and `Arc<str>` is.
        // Single (`Rc<str>` fields, `!Sync`): `Rc<...>`-bearing `IntrospectInfo` can never
        // live in a `static OnceLock` (E0277 — `static` needs `Sync` regardless of whether the
        // Boring program ever actually crosses a thread). Use a `thread_local!` `OnceCell`
        // instead — per-thread, so no `Sync` bound at all — holding a `Box::leak`ed (i.e.
        // deliberately, permanently leaked, matching the `static` case's "never freed for the
        // process's lifetime" behavior) `&'static IntrospectInfo` computed once per thread.
        self.line("fn introspect(&self) -> &'static IntrospectInfo {");
        self.indent += 1;
        if self.use_rc_str() {
            self.line("thread_local! { static INFO: std::cell::OnceCell<&'static IntrospectInfo> = std::cell::OnceCell::new(); }");
            self.line("INFO.with(|cell| *cell.get_or_init(|| Box::leak(Box::new(IntrospectInfo {");
        } else {
            self.line("static INFO: std::sync::OnceLock<IntrospectInfo> = std::sync::OnceLock::new();");
            self.line("INFO.get_or_init(|| IntrospectInfo {");
        }
        self.indent += 1;
        self.line(&format!("typeName: {str_ty}::from(\"{}\"),", s.name));
        self.line(&format!("variantName: {str_ty}::from(\"{}\"),", s.name));
        self.line("variantIndex: 0,");
        let mut field_entries: Vec<String> = Vec::new();
        for (fname, fty) in &introspect_fields {
            let (is_pub, grants_mut, rebindable) = field_meta(fname);
            // `isRebindable` must promise exactly what `set()` can deliver, not just echo the
            // language-level `var`/`mut` qualifier: a `var`-qualified field whose type doesn't
            // round-trip through `FieldValue` (anything falling back to `Other`/Debug — see
            // `introspect_extract_expr`'s doc comment) gets no setter fn generated at all, so
            // reporting `isRebindable: true` for it would be a lie `set()` immediately
            // contradicts at runtime ("has no setter"). Gate the *reported flag* on the same
            // condition that gates *emitting the setter fn*, so the two can never disagree.
            let has_setter = rebindable && self.introspect_extract_expr(fty, "&value", fname).is_some();
            let setter = if has_setter {
                format!("Some(__introspectSet_{}_{}{})", s.name, fname, tpg)
            } else { "None".to_string() };
            field_entries.push(format!(
                "Field {{ name: {str_ty}::from(\"{fname}\"), isPublic: {is_pub}, isInstance: true, isMutable: {grants_mut}, isRebindable: {has_setter}, access: FieldAccess::Instance {{ getter: __introspectGet_{sname}_{fname}{tpg}, setter: {setter} }} }}",
                sname = s.name,
            ));
        }
        let (method_entries, method_fns) = self.build_introspect_methods(&s.name, &s.methods, &tp_impl, &tp_use);
        let mut method_entries = method_entries;
        // Type-level (`type let`/`type def`/`type req`) members — see
        // `build_introspect_type_members`'s doc comment for the scope this covers
        // (struct only, non-generic only, `type let` only — no `type var`/`type set`).
        let (type_field_entries, type_method_entries, type_member_fns) = if s.type_params.is_empty() {
            self.build_introspect_type_members(&s.name, &s.type_vars, &s.type_methods)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        field_entries.extend(type_field_entries);
        method_entries.extend(type_method_entries);
        if field_entries.is_empty() {
            self.line("fields: vec![],");
        } else {
            self.line("fields: vec![");
            self.indent += 1;
            for e in &field_entries { self.line(&format!("{},", e)); }
            self.indent -= 1;
            self.line("],");
        }
        if method_entries.is_empty() {
            self.line("methods: vec![],");
        } else {
            self.line("methods: vec![");
            self.indent += 1;
            for e in &method_entries { self.line(&format!("{},", e)); }
            self.indent -= 1;
            self.line("],");
        }
        self.indent -= 1;
        if self.use_rc_str() {
            self.line("}))))");
        } else {
            self.line("})");
        }
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.blank();

        // Free getter/setter functions — one per field. `get()` is always emitted (total);
        // `set` only when the field is rebindable.
        for (fname, fty) in &introspect_fields {
            let (_, _, rebindable) = field_meta(fname);
            self.blank();
            self.line("#[allow(non_snake_case)]");
            self.line(&format!(
                "fn __introspectGet_{}_{}{}(instance: &dyn Introspect) -> Result<FieldValue, IntrospectError> {{",
                s.name, fname, tp_impl,
            ));
            self.indent += 1;
            self.line(&format!(
                "let s = instance.__introspectAsAny().downcast_ref::<{}{}>().ok_or(\"wrong instance type for field '{}'\")?;",
                s.name, tp_use, fname,
            ));
            self.line(&format!("Ok({})", self.introspect_field_value_expr(fty, &format!("s.{}", fname), false, true)));
            self.indent -= 1;
            self.line("}");

            if rebindable {
                if let Some(extracted) = self.introspect_extract_expr(fty, "&value", fname) {
                    self.blank();
                    self.line("#[allow(non_snake_case)]");
                    self.line(&format!(
                        "fn __introspectSet_{}_{}{}(instance: &mut dyn Introspect, value: FieldValue) -> Result<(), IntrospectError> {{",
                        s.name, fname, tp_impl,
                    ));
                    self.indent += 1;
                    self.line(&format!(
                        "let s = instance.__introspectAsAnyMut().downcast_mut::<{}{}>().ok_or(\"wrong instance type for field '{}'\")?;",
                        s.name, tp_use, fname,
                    ));
                    self.line(&format!("s.{} = {};", fname, extracted));
                    self.line("Ok(())");
                    self.indent -= 1;
                    self.line("}");
                }
            }
        }
        self.emit_introspect_method_fns(&method_fns);
        self.emit_introspect_method_fns(&type_member_fns);
        self.blank();
    }

    /// Synthesizes `impl Introspect for {EnumName}` from `e.variants`/`e.methods`. Mirrors
    /// `emit_introspect_struct_impl`'s reasoning, with one structural difference per the v2
    /// design: `introspect()`'s `fields` are scoped to the CURRENT runtime variant (only its
    /// named fields — same rule v1 used), matched once inside `introspect()` itself, while
    /// `methods` is the same list regardless of variant (an enum's methods don't vary by
    /// variant, only its fields do) — handled by the shared `emit_introspect_methods` helper,
    /// identical to the struct path.
    ///
    /// Only NAMED variant fields (`VariantField.name.is_some()`) are exposed — a purely
    /// positional field (no name in the Boring source) has no string to key a `Field` by, so
    /// it's bound (to stay pattern-exhaustive) but otherwise ignored, same as v1. Rust always
    /// emits enum variants tuple-style regardless of whether the Boring source named its
    /// fields, so a named field's position — not its name — is what the generated Rust
    /// pattern actually binds; the name is Boring-side-only bookkeeping (`VariantField.name`)
    /// recovered here at transpile time.
    ///
    /// Per-field getter free functions are generated once per (variant, field) pair — keyed
    /// `__introspectGet_{Enum}_{Variant}_{field}` — since, unlike a struct, the downcast+match
    /// needed to reach the field is itself variant-specific. No setter (enum variant fields
    /// have no `var`/`mut` mechanism, see below) and no getMut (dropped entirely, see the
    /// design memo — never provided a real capability, see `emit_introspect_struct_impl`'s
    /// doc comment for why).
    pub(crate) fn emit_introspect_enum_impl(&mut self, e: &EnumDecl) {
        let tp_impl = if e.type_params.is_empty() {
            String::new()
        } else {
            let bounded: Vec<String> = e.type_params.iter()
                .map(|p| if p.starts_with('\'') { p.clone() }
                         else if p.starts_with('$') { emit_generic_param(p) }
                         else { format!("{}: Clone + std::fmt::Debug + 'static", p) })
                .collect();
            format!("<{}>", bounded.join(", "))
        };
        let tp_use = type_params_use_str(&e.type_params);
        let str_ty = if self.use_rc_str() { "Rc" } else { "Arc" };

        let bindings_for = |v: &EnumVariant| -> Vec<String> {
            v.fields.iter().enumerate()
                .map(|(idx, f)| if f.name.is_some() { format!("f{}", idx) } else { "_".to_string() })
                .collect()
        };
        let pat_for = |v: &EnumVariant| -> String {
            if v.fields.is_empty() { format!("{}::{}", e.name, v.name) }
            else { format!("{}::{}({})", e.name, v.name, bindings_for(v).join(", ")) }
        };

        self.blank();
        self.line("#[allow(non_snake_case)]");
        self.line(&format!("impl{} Introspect for {}{} {{", tp_impl, e.name, tp_use));
        self.indent += 1;
        self.line("fn __introspectAsAny(&self) -> &dyn std::any::Any { self }");
        self.line("fn __introspectAsAnyMut(&mut self) -> &mut dyn std::any::Any { self }");
        // Backed by a per-type `OnceLock<Vec<IntrospectInfo>>` (one entry per variant), not
        // rebuilt on every call — see `emit_introspect_struct_impl`'s doc comment for the full
        // rationale. Every variant's structural data (names, fn pointers, booleans) is
        // computed once regardless of which instance/variant is asking; only the final "which
        // entry is THIS instance" step actually needs to look at `self`.
        self.line("fn introspect(&self) -> &'static IntrospectInfo {");
        self.indent += 1;
        // See `emit_introspect_struct_impl`'s doc comment for the Single/Multi split: a
        // `Vec<IntrospectInfo>` holding `Rc<str>` fields (Single) is `!Sync` and can't live in
        // a `static OnceLock`, so it goes through a `thread_local!` `OnceCell` holding a
        // `Box::leak`ed `&'static Vec<IntrospectInfo>` instead — same "compute once, return
        // `&'static`" contract, no `Sync` bound required.
        if self.use_rc_str() {
            self.line("thread_local! { static VARIANTS: std::cell::OnceCell<&'static Vec<IntrospectInfo>> = std::cell::OnceCell::new(); }");
            self.line("let variants = VARIANTS.with(|cell| *cell.get_or_init(|| {");
        } else {
            self.line("static VARIANTS: std::sync::OnceLock<Vec<IntrospectInfo>> = std::sync::OnceLock::new();");
            self.line("let variants = VARIANTS.get_or_init(|| {");
        }
        self.indent += 1;
        let (method_entries, method_fns) = self.build_introspect_methods(&e.name, &e.methods, &tp_impl, &tp_use);
        let mut method_entries = method_entries;
        let mut method_fns = method_fns;
        // Type-level `type def`/`type req` methods — non-generic enums only (same reason as
        // structs: no single T-independent Rust item to point a plain `fn` at). Enums have
        // no `type let`/`type var`, so `build_introspect_type_members` yields no fields here.
        if e.type_params.is_empty() {
            let (_f, tm_entries, tm_fns) = self.build_introspect_type_members(&e.name, &[], &e.type_methods);
            method_entries.extend(tm_entries);
            method_fns.extend(tm_fns);
        }
        if method_entries.is_empty() {
            self.line("let __methods: Vec<Method> = vec![];");
        } else {
            self.line("let __methods: Vec<Method> = vec![");
            self.indent += 1;
            for m in &method_entries { self.line(&format!("{},", m)); }
            self.indent -= 1;
            self.line("];");
        }
        if self.use_rc_str() {
            self.line("Box::leak(Box::new(vec![");
        } else {
            self.line("vec![");
        }
        self.indent += 1;
        for (i, v) in e.variants.iter().enumerate() {
            let named_fields: Vec<(usize, &str, &Type)> = v.fields.iter().enumerate()
                .filter_map(|(idx, f)| f.name.as_deref().map(|n| (idx, n, &f.ty)))
                .collect();
            let fields_expr = if named_fields.is_empty() {
                "vec![]".to_string()
            } else {
                // Enum variant fields have no `var`/`mut` mechanism at all in Boring —
                // `VariantField` carries only a name/type, no mutability flag (unlike a
                // struct's `FieldDecl`) — so `isRebindable` is always `false` and no setter
                // is ever generated: there is no Boring-source syntax (`shape.radius = x`)
                // that would grant this permission in the first place. `isMutable` still
                // follows the field's own type (`grants_mut()`) as informational metadata,
                // same as a struct field, but gates nothing (no `getMut()` exists).
                let entries: Vec<String> = named_fields.iter().map(|(idx, fname, fty)| {
                    let _ = idx;
                    format!(
                        "Field {{ name: {str_ty}::from(\"{fname}\"), isPublic: true, isInstance: true, isMutable: {gm}, isRebindable: false, access: FieldAccess::Instance {{ getter: __introspectGet_{ename}_{vname}_{fname}{tpg}, setter: None }} }}",
                        ename = e.name, vname = v.name, gm = fty.grants_mut(),
                        tpg = if tp_impl.is_empty() { String::new() } else { format!("::{}", tp_use) },
                    )
                }).collect();
                format!("vec![{}]", entries.join(", "))
            };
            self.line(&format!(
                "IntrospectInfo {{ typeName: {str_ty}::from(\"{ename}\"), variantName: {str_ty}::from(\"{vname}\"), variantIndex: {i}, fields: {fields_expr}, methods: __methods.clone() }},",
                ename = e.name, vname = v.name,
            ));
        }
        self.indent -= 1;
        if self.use_rc_str() {
            self.line("]))");
        } else {
            self.line("]");
        }
        self.indent -= 1;
        if self.use_rc_str() {
            self.line("}));");
        } else {
            self.line("});");
        }
        self.line("let __idx: usize = match self {");
        self.indent += 1;
        for (i, v) in e.variants.iter().enumerate() {
            self.line(&format!("{} => {},", pat_for(v), i));
        }
        self.indent -= 1;
        self.line("};");
        self.line("&variants[__idx]");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.emit_introspect_method_fns(&method_fns);
        self.blank();

        // Per-(variant, field) getter free functions (no setter — see the doc comment above).
        for v in &e.variants {
            let named_fields: Vec<(usize, &str, &Type)> = v.fields.iter().enumerate()
                .filter_map(|(idx, f)| f.name.as_deref().map(|n| (idx, n, &f.ty)))
                .collect();
            for (idx, fname, fty) in named_fields {
                let bindings = bindings_for(v);
                let bind_var = &bindings[idx];
                self.blank();
                self.line("#[allow(non_snake_case)]");
                self.line(&format!(
                    "fn __introspectGet_{}_{}_{}{}(instance: &dyn Introspect) -> Result<FieldValue, IntrospectError> {{",
                    e.name, v.name, fname, tp_impl,
                ));
                self.indent += 1;
                self.line(&format!(
                    "let s = instance.__introspectAsAny().downcast_ref::<{}{}>().ok_or(\"wrong instance type for field '{}'\")?;",
                    e.name, tp_use, fname,
                ));
                self.line("match s {");
                self.indent += 1;
                self.line(&format!("{} => Ok({}),", pat_for(v), self.introspect_field_value_expr(fty, bind_var, true, false)));
                self.line("_ => Err(\"field is not present on the current runtime variant\".into()),");
                self.indent -= 1;
                self.line("}");
                self.indent -= 1;
                self.line("}");

                // No setter free-fn for enum fields — see the doc comment above where
                // `isRebindable`/`setter` are hardcoded `false`/`None`: there is no
                // Boring-source mechanism that grants field reassignment on enum
                // variant data at all, so a setter here would never be referenced.
            }
        }
        self.blank();
    }

    // ── Enums ─────────────────────────────────────────────────────────────────

    pub(crate) fn emit_enum(&mut self, e: &EnumDecl) {
        if e.is_native { return; }
        // Always derive Clone so Vec<EnumType>.iter().cloned() works.
        // When used as a typed error (`throws CalcError`), also derive Debug (required by Error).
        let is_error_type = self.typed_error_enums.contains(&e.name);
        let has_clone_derive = e.attrs.iter().any(|a| a.name == "derive" && a.args.iter().any(|arg| arg.contains("Clone")));
        let has_debug_derive = e.attrs.iter().any(|a| a.name == "derive" && a.args.iter().any(|arg| arg.contains("Debug")));
        // Pre-check for @error variant attrs so we know whether thiserror will add Debug.
        let has_variant_error_attr = e.variants.iter().any(|v| v.attrs.iter().any(|a| a.name == "error"));
        // Non-parametric enums (all unit variants) are inferred as Copy.
        let is_unit_enum = self.unit_enums.contains(&e.name);
        // Non-unit enums can derive PartialEq only when no variant field is actor/shared
        // (those map to Rc<RefCell<T>>/Arc<Mutex<T>> which don't implement PartialEq).
        // A non-recursive `'owned`/`'new` field (OwnerQual::is_owned_or_new) is included too
        // when in managed mode: it resolves to the same Actor wrapper there (see emit_type's
        // Union(NEW_MEMBERS) arm / `emit_managed_actor`), not `Box<T>` — a recursive field is
        // excluded since `emit_enum` always boxes those unconditionally (`Box<T>` does
        // implement PartialEq when T does).
        let has_actor_field = !is_unit_enum && e.variants.iter().any(|v| {
            v.fields.iter().enumerate().any(|(fi, f)| match &f.ty {
                Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask | OwnerQual::Shared) => true,
                Type::Qualified(_, q) if q.is_owned_or_new() => {
                    self.config.mode == crate::transpiler::TranspileMode::Managed
                        && !self.recursive_fields.contains(&format!("{}::{}::{}", e.name, v.name, fi))
                }
                _ => false,
            })
        });
        // Auto-derive `Eq, Hash` too when every variant field is hashable (set element / dict key).
        let eq_hash = if !is_unit_enum && !has_actor_field && self.enum_auto_eq_hash(e) { ", Eq, Hash" } else { "" };
        if !has_clone_derive {
            // When thiserror will auto-inject Debug below, omit Debug here to avoid duplicates.
            let thiserror_will_add_debug = has_variant_error_attr && !has_debug_derive;
            if is_unit_enum {
                if thiserror_will_add_debug {
                    self.line("#[derive(Clone, Copy, PartialEq, Eq, Hash)]");
                } else {
                    self.line("#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]");
                }
            } else if has_actor_field {
                if thiserror_will_add_debug {
                    self.line("#[derive(Clone)]");
                } else {
                    self.line("#[derive(Debug, Clone)]");
                }
            } else {
                if thiserror_will_add_debug {
                    self.line(&format!("#[derive(Clone, PartialEq{})]", eq_hash));
                } else {
                    self.line(&format!("#[derive(Debug, Clone, PartialEq{})]", eq_hash));
                }
            }
        }
        // Auto-inject thiserror when any variant has @error("..."), unless already
        // declared explicitly via @derive(thiserror::Error, ...).
        let already_has_thiserror = e.attrs.iter().any(|a| {
            a.name == "derive" && a.args.iter().any(|arg| arg.contains("thiserror"))
        });
        if has_variant_error_attr && !already_has_thiserror {
            self.uses_thiserror.set(true);
            // thiserror requires Debug; add it if not already present.
            if !has_debug_derive {
                self.line("#[derive(Debug, thiserror::Error)]");
            } else {
                self.line("#[derive(thiserror::Error)]");
            }
        }
        // Header protocols (`enum X as Trait1, Trait2:`) that are known derive macros
        // (built-in `KNOWN_DERIVABLE_TRAITS` or the project's `boring.toml` `[derives]`
        // supplement) are routed into an extra `#[derive(...)]` line here instead of the
        // header-conformance `impl Trait for X { ... }` loop further down — same rationale
        // as the struct path (see `is_known_derivable_trait`'s doc comment). Rust allows
        // multiple stacked `#[derive(...)]` attributes, so this is a pure addition on top of
        // the (intentionally untouched) derive logic above — it never rewrites those lines,
        // it only tracks which names they already cover so nothing gets derived twice.
        let (proto_derive_names, proto_impl_names): (Vec<String>, Vec<String>) = e.protocols
            .iter()
            .cloned()
            .partition(|p| self.is_known_derivable_trait(p) || (self.config.ecs_backend == EcsBackend::Bevy && matches!(p.as_str(), "Event" | "Resource" | "Component" | "Deref" | "DerefMut")));
        // Same "Introspect" carve-out as the struct path — see the comment at that
        // partition site (`emit_struct`) for why.
        let (has_introspect, proto_impl_names): (Vec<String>, Vec<String>) = proto_impl_names
            .into_iter()
            .partition(|p| p == "Introspect");
        let has_introspect = !has_introspect.is_empty();
        let mut emitted_derives: std::collections::HashSet<String> = std::collections::HashSet::new();
        if !has_clone_derive {
            let thiserror_will_add_debug = has_variant_error_attr && !has_debug_derive;
            if is_unit_enum {
                if !thiserror_will_add_debug { emitted_derives.insert("Debug".to_string()); }
                emitted_derives.extend(["Clone", "Copy", "PartialEq", "Eq", "Hash"].map(String::from));
            } else if has_actor_field {
                if !thiserror_will_add_debug { emitted_derives.insert("Debug".to_string()); }
                emitted_derives.insert("Clone".to_string());
            } else {
                if !thiserror_will_add_debug { emitted_derives.insert("Debug".to_string()); }
                emitted_derives.extend(["Clone", "PartialEq"].map(String::from));
                if self.enum_auto_eq_hash(e) {
                    emitted_derives.extend(["Eq", "Hash"].map(String::from));
                }
            }
        }
        if has_variant_error_attr && !already_has_thiserror {
            emitted_derives.insert("thiserror::Error".to_string());
            if !has_debug_derive { emitted_derives.insert("Debug".to_string()); }
        }
        for a in e.attrs.iter().filter(|a| a.name == "derive") {
            emitted_derives.extend(a.args.iter().cloned());
        }
        let extra_derives: Vec<String> = proto_derive_names.into_iter()
            .filter(|p| !emitted_derives.contains(p))
            .collect();
        if !extra_derives.is_empty() {
            self.line(&format!("#[derive({})]", extra_derives.join(", ")));
        }
        for attr in &e.attrs {
            if attr.name == "api" { continue; }
            // `derive` args go through the same bare-Serialize/Deserialize qualification as
            // the struct path — enums have no equivalent `derive_names` merge step of their
            // own, so this attr is otherwise emitted completely verbatim.
            let args_s = if attr.name == "derive" {
                let qualified = self.qualify_serde_derive_args(&attr.args, attr.line, attr.col);
                if qualified.is_empty() { String::new() } else { format!("({})", qualified.join(", ")) }
            } else if attr.args.is_empty() {
                String::new()
            } else {
                format!("({})", attr.args.join(", "))
            };
            self.line(&format!("#[{}{}]", attr.name, args_s));
        }
        let vis = if e.is_pub { "pub " } else { "" };
        let tp = type_params_str(&e.type_params);
        self.line(&format!("{}enum {}{} {{", vis, e.name, tp));
        self.indent += 1;
        for v in &e.variants {
            // Per-variant attributes: @error("msg") → #[error("msg")]
            for attr in &v.attrs {
                let args_s = if attr.args.is_empty() {
                    String::new()
                } else {
                    format!("({})", attr.args.join(", "))
                };
                self.line(&format!("#[{}{}]", attr.name, args_s));
            }
            if v.fields.is_empty() {
                self.line(&format!("{},", v.name));
            } else {
                // Always emit tuple-style so match patterns Variant(x, y) work directly.
                // Unwrap `Owned`/Box qualifiers for enum variant fields (non-recursive) so that
                // nested pattern matching works: `Wrap(A(n))` would fail if the field is Box<T>.
                // Recursive enums that genuinely need Box wrap themselves (Box<Self>); other
                // `T'` annotations on variant fields are treated as plain T to avoid pattern issues.
                let fields_s: Vec<String> = v.fields.iter()
                    .enumerate()
                    .map(|(idx, f)| {
                        let rec_key = format!("{}::{}::{}", e.name, v.name, idx);
                        let is_recursive = self.recursive_fields.contains(&rec_key);
                        if is_recursive {
                            // Auto-inferred recursive field — wrap in Box to break the cycle.
                            // A `T?` payload boxes the inside (`Option<Box<T>>`), the shape the
                            // constructor (`.map(Box::new)`) and a struct field already use.
                            match &f.ty {
                                Type::Optional(inner) => format!("Option<Box<{}>>", self.emit_type(inner)),
                                other => format!("Box<{}>", self.emit_type(other)),
                            }
                        } else {
                            // Non-recursive: unwrap explicit Owned/Box qualifiers so that
                            // nested pattern matching works without Box wrapping.
                            let unwrapped = match &f.ty {
                                Type::Qualified(inner, OwnerQual::Owned) => inner.as_ref().clone(),
                                other => other.clone(),
                            };
                            self.emit_field_type(&unwrapped, true)
                        }
                    })
                    .collect();
                self.line(&format!("{}({}),", v.name, fields_s.join(", ")));
            }
        }
        self.indent -= 1;
        self.line("}");
        self.blank();

        // Auto-emit Display for enums (delegates to Debug), mirroring the identical
        // auto-Display struct behavior above, so that:
        //  - BoringFmt<T: Display> works for Vec<Enum>
        //  - String interpolation / `print` can use `{}` on a plain enum value directly,
        //    not just on its pattern-matched fields or an explicit `as string:` conversion
        //    — this is what `print Foo.make()`/`print z` in
        //    tests/cases/enum_type_def{,_throws}.br exercise: those are plain,
        //    non-error enums with no Display impl otherwise.
        // This also covers typed error enums (`throws CalcError`), which previously had
        // their own copy of this exact same Display impl gated on `is_error_type` only —
        // folded into this general case; `impl Error` below is still emitted only for those.
        // Skipped when: thiserror will generate Display itself (has_variant_error_attr), the
        // enum (or a same-named `ext` block) already declares its own `as string:` conversion
        // (`display_types`, emitted as a real Display impl further down / in the ext path), or
        // the enum explicitly opts out via `@derive(Display)`.
        // Also skipped when the enum won't actually have a `Debug` impl for `{:?}` to use —
        // the same `will_have_debug` gate the struct auto-Display above already has, which
        // the enum path was missing: an explicit `@derive(Clone, Serialize, Deserialize)`
        // (used verbatim, so no Debug is auto-added) generated an `impl Display` that failed
        // to compile with "`X` doesn't implement `Debug`". `emitted_derives` is exactly the
        // set of derive names the lines above emitted (auto Debug/Clone/..., thiserror's
        // injected Debug, and the enum's own `@derive(...)` args); `extra_derives` is the
        // header-protocol addition on top.
        let has_derive_display = e.attrs.iter().any(|a| a.name == "derive" && a.args.iter().any(|arg| arg == "Display"));
        let will_have_debug = emitted_derives.iter().any(|d| d == "Debug")
            || extra_derives.iter().any(|d| d == "Debug");
        if !has_variant_error_attr && !self.display_types.contains(&e.name) && !has_derive_display && will_have_debug {
            let name = &e.name;
            // Bounded impl type params (`+ Debug`) plus bare use-site params, same as the
            // struct auto-Display above — needed for generic enums like `Result<T, E>`.
            let tp_impl_disp = if e.type_params.is_empty() {
                String::new()
            } else {
                let bounded: Vec<String> = e.type_params.iter()
                    .map(|p| if p.starts_with('\'') { p.clone() }
                             else if p.starts_with('$') { emit_generic_param(p) }
                             else { format!("{}: Clone + std::fmt::Debug", p) })
                    .collect();
                format!("<{}>", bounded.join(", "))
            };
            let tp_use_disp = type_params_use_str(&e.type_params);
            self.line(&format!("impl{} std::fmt::Display for {}{} {{", tp_impl_disp, name, tp_use_disp));
            self.indent += 1;
            self.line("fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {");
            self.indent += 1;
            self.line("write!(f, \"{:?}\", self)");
            self.indent -= 1;
            self.line("}");
            self.indent -= 1;
            self.line("}");
            self.blank();
        }
        if is_error_type && !has_variant_error_attr {
            self.line(&format!("impl std::error::Error for {} {{}}", e.name));
            self.blank();
        }

        // Collect named variant fields to generate getters for direct field access.
        // e.g. `enum EPair { Both(int first, int second) }` → `fn first(&self) -> i64`
        // Group by field name to avoid duplicate method definitions when multiple variants
        // share the same field name (e.g. `Add(int left, int right)` and `Mul(int left, int right)`).
        #[allow(clippy::type_complexity)]
        let mut named_field_getters: Vec<(String, Vec<(usize, &VariantField, &str)>)> = Vec::new();
        for v in &e.variants {
            for (idx, field) in v.fields.iter().enumerate() {
                if let Some(ref fname) = field.name {
                    if let Some(existing) = named_field_getters.iter_mut().find(|(n, _)| n == fname) {
                        existing.1.push((idx, field, v.name.as_str()));
                    } else {
                        named_field_getters.push((fname.clone(), vec![(idx, field, v.name.as_str())]));
                    }
                }
            }
        }
        // Skip getters where variants share the same field name but have DIFFERENT types —
        // a single getter cannot return multiple types without generics.
        named_field_getters.retain(|(_, cases)| {
            if cases.len() <= 1 { return true; }
            let first_ty = &cases[0].1.ty;
            cases.iter().all(|(_, f, _)| &f.ty == first_ty)
        });

        // impl block
        let prev = self.self_type.replace(e.name.clone());
        let tp_use = type_params_use_str(&e.type_params);
        let has_named_fields = !named_field_getters.is_empty();
        // Build set of method names belonging to declared protocols, so we can split them.
        let proto_method_set: std::collections::HashSet<String> = e.protocols.iter()
            .flat_map(|proto| {
                self.trait_method_names.get(proto.as_str())
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
            })
            .collect();
        let has_protocols = !e.protocols.is_empty();
        // Methods NOT in any protocol go in `impl EnumName {}`.
        let plain_methods: Vec<&FnDecl> = e.methods.iter()
            .filter(|f| !has_protocols || !proto_method_set.contains(&f.name))
            .collect();
        if !plain_methods.is_empty() || !e.conversions.is_empty() || !e.setters.is_empty()
            || has_named_fields || !e.type_methods.is_empty() {
            self.line(&format!("impl{} {}{} {{", tp, e.name, tp_use));
            self.indent += 1;
            for f in &plain_methods {
                self.emit_fn(f, Some(&e.name));
                self.blank();
            }
            for setter in &e.setters {
                self.emit_setter(setter);
                self.blank();
            }
            // Type methods (`type def`/`type req`/`type set`) — same production and same
            // emission logic already used for a struct's type_methods (see emit_struct
            // above); `emit_type_method` takes a plain type-name string, so it was already
            // generic over struct vs. enum with no changes needed here beyond calling it.
            for tm in &e.type_methods {
                self.emit_type_method(tm, &e.name);
                self.blank();
            }
            for conv in &e.conversions {
                // Skip `as string:` — emitted as Display impl below (not as into_* method).
                if !Self::is_string_conversion(conv) {
                    self.emit_conversion(conv);
                    self.blank();
                }
            }
            // Generate field accessor methods for named variant fields.
            for (fname, cases) in &named_field_getters {
                // Use the return type from the first case (assume consistent types across variants).
                // Unwrap Owned qualifier so the return type is T instead of Box<T> — enum variant
                // fields that had `own T` should store T directly (Box wrapping was removed from
                // the variant definition), so the accessor must also return T.
                let raw_field_ty = &cases[0].1.ty;
                let unwrapped_field_ty = match raw_field_ty {
                    Type::Qualified(inner, OwnerQual::Owned) => *inner.clone(),
                    other => other.clone(),
                };
                let ret_ty = self.emit_type(&unwrapped_field_ty);
                self.line(&format!("fn {}(&self) -> Option<{}> {{", fname, ret_ty));
                self.indent += 1;
                // Generate one if-let arm per variant that has this field.
                // Only use double-deref for fields actually stored as Box<T> (recursive fields).
                // Explicit Owned/Box qualifiers on non-recursive fields are unwrapped at storage
                // time, so the Rust field is T, not Box<T> — a single clone() suffices.
                let field_is_boxed = cases.iter().any(|(idx, _, variant_name)| {
                    let rec_key = format!("{}::{}::{}", e.name, variant_name, idx);
                    self.recursive_fields.contains(&rec_key)
                });
                // An optional recursive field is stored as `Option<Box<T>>`, so unbox inside the Option.
                let clone_expr = if field_is_boxed {
                    if matches!(raw_field_ty, Type::Optional(_)) {
                        "__fv.as_ref().map(|__b| (**__b).clone())"
                    } else { "(**__fv).clone()" }
                } else { "__fv.clone()" };
                for (idx, _field, variant_name) in cases {
                    let n_fields = e.variants.iter()
                        .find(|v| v.name == *variant_name)
                        .map(|v| v.fields.len())
                        .unwrap_or(1);
                    let pats: Vec<String> = (0..n_fields).map(|i| {
                        if i == *idx { "__fv".to_string() } else { "_".to_string() }
                    }).collect();
                    self.line(&format!("if let {}::{}({}) = self {{ return Some({}); }}",
                        e.name, variant_name, pats.join(", "), clone_expr));
                }
                self.line("None");
                self.indent -= 1;
                self.line("}");
                self.blank();
                // Register as an enum field getter so `var.field` → `var.field().expect(...)`.
                let getter_key = format!("{}::{}", e.name, fname);
                self.enum_field_getters.insert(getter_key);
            }
            self.indent -= 1;
            self.line("}");
        }
        // Display impl for `as string:` conversions
        for conv in &e.conversions {
            if Self::is_string_conversion(conv) {
                self.blank();
                self.emit_display_impl(conv, &e.name, &e.type_params);
            }
        }

        // Whitelisted derive-macro names (`proto_derive_names`) were already folded into an
        // extra `#[derive(...)]` line above and are excluded here — only genuine
        // manually-implemented conformances reach this loop.
        for proto in &proto_impl_names {
            self.blank();
            self.line(&format!("impl{} {} for {}{} {{", tp, proto, e.name, tp_use));
            self.indent += 1;
            let required = self.trait_method_names.get(proto.as_str()).cloned();
            for f in &e.methods {
                let in_trait = required.as_ref()
                    .map(|r| r.contains(f.name.as_str()))
                    .unwrap_or(true);
                if in_trait {
                    self.inside_trait_impl = true;
                    self.emit_fn(f, Some(&e.name));
                    self.inside_trait_impl = false;
                    self.blank();
                }
            }
            self.indent -= 1;
            self.line("}");
        }

        if has_introspect {
            self.emit_introspect_enum_impl(e);
        }

        // Implicit trait conformance for enums: if the enum has all methods required by a trait
        // (and hasn't already declared `as Trait`), auto-emit `impl Trait for Enum`.
        // This mirrors the same logic in emit_struct for structural conformance.
        {
            let enum_method_names: std::collections::HashSet<String> =
                e.methods.iter().map(|m| m.name.clone()).collect();
            let already_conforms: std::collections::HashSet<String> =
                e.protocols.iter().cloned().collect();
            let trait_names: Vec<String> = self.trait_method_names.keys().cloned().collect();
            for trait_name in &trait_names {
                if already_conforms.contains(trait_name.as_str()) { continue; }
                let required: std::collections::HashSet<String> =
                    self.trait_method_names.get(trait_name.as_str())
                        .cloned()
                        .unwrap_or_default();
                if required.is_empty() { continue; }
                if required.iter().all(|m| enum_method_names.contains(m)) {
                    self.blank();
                    self.line(&format!("impl{} {} for {}{} {{", tp, trait_name, e.name, tp_use));
                    self.indent += 1;
                    let prev_in_trait = self.inside_trait_impl;
                    self.inside_trait_impl = true;
                    for f in &e.methods {
                        if required.contains(&f.name) {
                            self.emit_fn(f, Some(&e.name));
                            self.blank();
                        }
                    }
                    self.inside_trait_impl = prev_in_trait;
                    self.indent -= 1;
                    self.line("}");
                }
            }
        }

        // Same name-vs-shape collision as `Vec2`/`Transform`/ECS-`Image` above: a test/user
        // program is free to declare its own unrelated enum reusing one of these stdlib
        // names (`tests/cases/optional_reuse_and_array_concat.br`'s own `enum Val: Text(string);
        // Num(int); Nil`, no `Auto` variant at all) — guard each on the real stdlib enum's
        // own distinguishing variant actually being present before injecting a `Default`
        // impl that names it, or the hardcoded variant reference itself is a real E0599.
        if self.config.ecs_backend == EcsBackend::Boring && e.type_params.is_empty() {
            let has_variant = |name: &str| e.variants.iter().any(|v| v.name == name);
            if e.name == "FontSize" && has_variant("Px") {
                self.blank();
                self.line("impl Default for FontSize { fn default() -> Self { FontSize::Px(0.0) } }");
            } else if e.name == "Val" && has_variant("Auto") {
                self.blank();
                self.line("impl Default for Val { fn default() -> Self { Val::Auto } }");
            } else if e.name == "Volume" && has_variant("Linear") {
                self.blank();
                self.line("impl Default for Volume { fn default() -> Self { Volume::Linear(1.0) } }");
            }
        }
        if self.config.ecs_backend == EcsBackend::Boring && self.downcast_traits.contains("Resource") && is_unit_enum && e.type_params.is_empty() && !e.variants.is_empty() && e.name != "Schedule" {
            self.blank();
            self.line(&format!("impl Resource for {} {{}}", e.name));
            // Skip this hand-rolled `BoringAnyCast` line when the enum ALSO really conforms
            // to some other downcastable trait (e.g. a `Visibility`-style enum declared
            // `enum X as Component:`, which is a unit enum too) — `emit_any_cast_impl`
            // (`emit_top.rs`'s `Item::Enum` arm, called right after this whole function
            // returns) already emits one generically for any such type, and firing both is
            // a real `E0119` conflicting-impl error (found via scratch-boring's own
            // `Visibility` port). This broad "every unit enum is Resource-downcastable"
            // fallback predates that case entirely — every other unit enum (`KeyCode`,
            // `PositionType`, …) has no other real protocol, so `all_traits_of` is empty
            // for them and this line stays their only `BoringAnyCast` source, unchanged.
            if !self.type_traits.all_traits_of(&e.name).iter().any(|t| self.downcast_traits.contains(t)) {
                self.line(&format!("impl BoringAnyCast for {} {{ fn boring_as_any(&self) -> &dyn std::any::Any {{ self }} }}", e.name));
            }
            if !e.attrs.iter().any(|a| a.name == "derive" && a.args.iter().any(|x| x == "Default")) {
                self.line(&format!("impl Default for {} {{ fn default() -> Self {{ {}::{} }} }}", e.name, e.name, e.variants[0].name));
            }
        }
        // NOTE: an enum-typed ECS component (e.g. a Bevy-shaped `Visibility`-style enum
        // declared `enum X as Component:`) needs no dedicated emission here at all — both
        // `impl Component for X { }` (the `proto_impl_names` loop a few lines up already
        // emits this unconditionally for any header-declared protocol, structs and enums
        // alike) and `impl BoringAnyCast for X { }` (`emit_any_cast_impl`, called
        // unconditionally for every struct/enum right after this function returns — see
        // `emit_top.rs`'s `Item::Enum` arm) are already handled generically. An earlier
        // version of this fix duplicated both here, which produced a real `E0119`
        // conflicting-impl error (found via scratch-boring's own `Visibility` port) against
        // those two existing mechanisms.

        self.self_type = prev;
    }

    // ── Trait-object downcast (`n as A`) ──────────────────────────────────────

    /// Emits the `BoringAnyCast` helper trait once. Every trait that can be downcast has it as
    /// a supertrait, and every struct/enum implementing such a trait gets a one-line impl
    /// (`emit_any_cast_impl`) — a per-implementor impl rather than a blanket `impl<T: Any>`,
    /// because a blanket impl would also cover `Box<dyn Trait>` itself and make
    /// `boxed.boring_as_any()` resolve to the *box* (a downcast that silently never matches).
    pub(crate) fn emit_any_cast_helper(&mut self) {
        if self.any_cast_helper_emitted { return; }
        self.any_cast_helper_emitted = true;
        self.line("pub trait BoringAnyCast {");
        self.line("    fn boring_as_any(&self) -> &dyn std::any::Any;");
        self.line("}");
        self.blank();
    }

    /// `impl BoringAnyCast for S` when `S` implements a downcastable trait.
    pub(crate) fn emit_any_cast_impl(&mut self, name: &str, type_params: &[String]) {
        if !self.type_traits.all_traits_of(name).iter().any(|t| self.downcast_traits.contains(t)) {
            return;
        }
        let (generics, args) = if type_params.is_empty() {
            (String::new(), String::new())
        } else {
            let bounded: Vec<String> = type_params.iter().map(|p| format!("{p}: 'static")).collect();
            (format!("<{}>", bounded.join(", ")), format!("<{}>", type_params.join(", ")))
        };
        self.blank();
        self.line(&format!("impl{generics} BoringAnyCast for {name}{args} {{"));
        self.line("    fn boring_as_any(&self) -> &dyn std::any::Any { self }");
        self.line("}");
    }

    // ── Traits ────────────────────────────────────────────────────────────────

    pub(crate) fn emit_trait(&mut self, t: &TraitDecl) {
        let mut supers: Vec<String> = t.parents.iter()
            .map(|p| Self::qualify_supertrait_name(p).to_string())
            .collect();
        // A trait whose implementors can be the target of an `as` downcast exposes
        // `boring_as_any` (see `emit_any_cast_helper`).
        if self.downcast_traits.contains(&t.name) {
            self.emit_any_cast_helper();
            supers.push("BoringAnyCast".to_string());
        }
        // Multi-threaded output: a trait object must be `Send + Sync` so a struct holding an
        // `Arc<dyn Trait>` (a view's `[View] children`) can be snapshotted into a stored closure
        // (`self.clone()` moved into a callback) without E0277.
        if matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi)
            && t.type_params.is_empty()
            && !supers.iter().any(|s| s == "Send")
        {
            supers.push("Send".to_string());
            supers.push("Sync".to_string());
        }
        let parents = if supers.is_empty() {
            String::new()
        } else {
            format!(": {}", supers.join(" + "))
        };
        let tp = type_params_str(&t.type_params);
        self.line(&format!("pub trait {}{}{} {{", t.name, tp, parents));
        self.indent += 1;
        // Abstract associated type declarations: `type Item;` or `type Item: Trait;`
        // GAT lifetime params (`type Item<'a>`) are intentionally dropped: Boring's method
        // signatures never reference the lifetime explicitly, so emitting a plain associated
        // type keeps trait and impl declarations consistent without needing `Self::Item<'_>`.
        for assoc in &t.assoc_types {
            if let Some(constraint) = &assoc.constraint {
                // A declared trait used as a bound is emitted by name — `emit_type` would turn a
                // bare trait name into `Box<dyn Trait>`, which is not a valid bound.
                let c = match constraint {
                    Type::Named(n) if self.trait_method_names.contains_key(n.as_str()) => n.clone(),
                    _ => self.emit_type(constraint),
                };
                // Only emit the bound if it's a trait name (a PascalCase identifier),
                // not a concrete type like `Arc<str>`, `i64`, etc.
                // Concrete type constraints from `type X as string` are dropped (emit plain `type X;`).
                let is_trait_bound = matches!(constraint,
                    Type::Named(n) if n.chars().next().map(|c| c.is_uppercase()).unwrap_or(false))
                    || matches!(constraint, Type::Generic(_, _));
                if is_trait_bound {
                    self.line(&format!("type {}: {};", assoc.name, c));
                } else {
                    self.line(&format!("type {};", assoc.name));
                }
            } else {
                self.line(&format!("type {};", assoc.name));
            }
        }
        for sig in &t.signatures {
            self.emit_fn_sig(sig, true);
        }
        for sig in &t.type_signatures {
            self.emit_fn_sig(sig, false);
        }
        // Default method implementations — use Some("") so &self is emitted
        // `self` in a default body is the trait itself, so `self.sibling(..)` resolves
        // against the trait's own method signatures.
        let prev_self_type = self.self_type.replace(t.name.clone());
        for default in &t.defaults {
            match self.contract_borrowed_params(&default.params) {
                Some(params) => {
                    let patched = FnDecl { params, ..default.clone() };
                    self.emit_fn(&patched, Some(""));
                }
                None => self.emit_fn(default, Some("")),
            }
            self.blank();
        }
        self.self_type = prev_self_type;
        self.indent -= 1;
        self.line("}");
        // `IdentityKey` is a marker with a native blanket implementation (boring-ui draft,
        // "`IdentityKey` and `Identifiable`"): every owned `Clone + Eq + Hash` type is a key,
        // so applications never write `as IdentityKey` themselves.
        if t.name == "IdentityKey" && t.signatures.is_empty() && t.type_params.is_empty() {
            // Multi-thread mode adds `Send + Sync` supertraits (above), so the blanket impl
            // must require them too.
            if matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi) {
                self.line("impl<T: Clone + Eq + std::hash::Hash + Send + Sync> IdentityKey for T {}");
            } else {
                self.line("impl<T: Clone + Eq + std::hash::Hash> IdentityKey for T {}");
            }
        }
    }

    /// Emit a trait method signature.
    /// `with_self` = true for instance methods (adds `&self` / `&mut self`),
    /// false for associated functions (no self receiver).
    pub(crate) fn emit_fn_sig(&mut self, sig: &FnSignature, with_self: bool) {
        // Trait contract (infer_trait_borrow.rs): a bare-trait param is `&dyn Trait` unless `'owned`.
        let contract_sig;
        let sig = if with_self {
            match self.contract_borrowed_params(&sig.params) {
                Some(params) => { contract_sig = FnSignature { params, ..sig.clone() }; &contract_sig }
                None => sig,
            }
        } else { sig };
        let params_s: Vec<String> = sig.params.iter().map(|p| self.emit_param(p, with_self)).collect();
        let all_params = if with_self {
            let self_ref = if sig.mutating { "&mut self" } else { "&self" };
            if params_s.is_empty() {
                self_ref.to_string()
            } else {
                format!("{}, {}", self_ref, params_s.join(", "))
            }
        } else {
            params_s.join(", ")
        };
        let base = sig.return_ty.as_ref().map(|t| {
            // Bare trait name in return position → `Box<dyn TraitName>` (docs/book.md
            // "Traits as types"); must agree with `compute_fn_return_type` on the impl side.
            if let Type::Named(n) = t {
                if self.trait_method_names.contains_key(n.as_str()) {
                    return format!("Box<dyn {}>", normalize_type_name(n, self.use_rc_str()));
                }
            }
            self.emit_type(t)
        }).unwrap_or_else(|| "()".into());
        let ret = if sig.throws {
            format!("Result<{}, Box<dyn std::error::Error + Send + Sync>>", base)
        } else {
            base
        };
        let asynckw = if sig.task { "async " } else { "" };
        self.line(&format!("{}fn {}({}) -> {};", asynckw, sig.name, all_params, ret));
    }

    // ── Ext (impl Trait for Type) ─────────────────────────────────────────────

    pub(crate) fn emit_ext(&mut self, e: &ExtDecl) {
        // Build the fully-qualified type name: "Vec<T>", "HashMap<K, V>", or just "Foo"
        let full_type = if e.type_args.is_empty() {
            e.type_name.clone()
        } else {
            let args: Vec<String> = e.type_args.iter().map(|t| self.emit_type(t)).collect();
            format!("{}<{}>", e.type_name, args.join(", "))
        };

        // Build the generic params header: "<T: Clone>" or empty
        let generics = if e.type_params.is_empty() {
            String::new()
        } else {
            let params: Vec<String> = e.type_params.iter().map(|p| {
                let bounds: Vec<&str> = e.where_clause.iter()
                    .filter(|(name, _)| name == p)
                    .map(|(_, bound)| bound.as_str())
                    .collect();
                if bounds.is_empty() { p.clone() }
                else { format!("{}: {}", p, bounds.join(" + ")) }
            }).collect();
            format!("<{}>", params.join(", "))
        };

        let prev = self.self_type.replace(e.type_name.clone());
        // Set impl_type_params so methods don't re-declare type params already on the impl block.
        let prev_impl_type_params = std::mem::replace(&mut self.impl_type_params, e.type_params.clone());
        if e.traits.is_empty() {
            // Plain ext — just add methods to the type
            self.line(&format!("impl{} {} {{", generics, full_type));
        } else {
            // Multiple traits: emit one impl per trait, only including methods for that trait.
            let mut emitted_count = 0;
            for trait_name in &e.traits {
                // A derive-macro name (`Component`, `Debug`, ...) has no valid translation
                // here: Rust can't retroactively attach `#[derive(...)]` to a struct/enum
                // defined by a separate item, which is exactly what an `ext` block is. Report
                // it instead of falling into the "unknown trait → emit every method" fallback
                // below, which would silently produce nonsense (or invalid) Rust for it.
                if self.is_known_derivable_trait(trait_name) {
                    self.push_error(e.line, e.col, format!(
                        "'{}' is a derive macro and cannot be added via 'ext {} as {}:' — \
                         declare 'as {}' (or '@derive({})') on {}'s own struct/enum definition instead",
                        trait_name, e.type_name, trait_name, trait_name, trait_name, e.type_name
                    ));
                    continue;
                }
                if emitted_count > 0 { self.blank(); }
                emitted_count += 1;
                self.line(&format!("impl{} {} for {} {{", generics, trait_name, full_type));
                self.indent += 1;
                // Emit associated type definitions
                for atd in &e.assoc_type_defs {
                    self.line(&format!("type {} = {};", atd.name, self.emit_type(&atd.ty)));
                }
                // Only emit methods that are members of this trait.
                // If we have trait_method_names for this trait, filter; otherwise emit all.
                let required = self.trait_method_names.get(trait_name.as_str()).cloned();
                for f in &e.methods {
                    let in_trait = required.as_ref()
                        .map(|r| r.contains(f.name.as_str()))
                        .unwrap_or(true); // No info: emit all (fallback)
                    if in_trait {
                        self.inside_trait_impl = true;
                        self.emit_fn(f, Some(&e.type_name));
                        self.inside_trait_impl = false;
                        self.blank();
                    }
                }
                self.indent -= 1;
                self.line("}");
            }
            self.impl_type_params = prev_impl_type_params;
            self.self_type = prev;
            return;
        }
        self.indent += 1;
        // Emit associated type definitions in plain impl block too
        for atd in &e.assoc_type_defs {
            self.line(&format!("type {} = {};", atd.name, self.emit_type(&atd.ty)));
        }
        for f in &e.methods {
            self.emit_fn(f, Some(&e.type_name));
            self.blank();
        }
        for setter in &e.setters {
            self.emit_setter(setter);
            self.blank();
        }
        for conv in &e.conversions {
            // Skip `as string:` — emitted as Display impl below (not as into_* method).
            if !Self::is_string_conversion(conv) {
                self.emit_conversion(conv);
                self.blank();
            }
        }
        self.indent -= 1;
        self.line("}");

        // Emit Rust operator trait impls for boring operator methods (add, sub, mul, etc.)
        self.emit_operator_trait_impls(e, &full_type, &generics);

        // Emit Display impl if the ext block adds an `as string:` conversion.
        for conv in &e.conversions {
            if Self::is_string_conversion(conv) {
                self.blank();
                self.emit_display_impl(conv, &e.type_name, &e.type_params);
            }
        }

        self.impl_type_params = prev_impl_type_params;
        self.self_type = prev;
    }

    /// Record which structs have operator methods for call-site dispatch.
    /// Also emit PartialEq/PartialOrd impls needed by the compiler.
    pub(crate) fn emit_operator_trait_impls(&mut self, e: &ExtDecl, full_type: &str, _generics: &str) {
        // Register operator methods so BinOp can emit `a.clone().add(b.clone())` instead of `(a + b)`.
        for f in &e.methods {
            let is_op = matches!(f.name.as_str(),
                "add" | "sub" | "mul" | "div" | "rem" | "neg" |
                "eq" | "ne" | "lt" | "le" | "gt" | "ge");
            if is_op {
                // Store: "StructName::method_name"
                let key = format!("{}::{}", e.type_name, f.name);
                self.struct_operator_methods.insert(key.clone());
                // Store param types for boxing at call site.
                let param_types: Vec<Type> = f.params.iter()
                    .filter_map(|p| p.ty.clone())
                    .collect();
                self.struct_operator_param_types.insert(key, param_types);
            }
        }

        // For structs that define `eq`, we need `PartialEq` for Rust.
        // The `#[derive(PartialEq)]` on the struct covers basic cases, but if the struct
        // has a custom `eq` method, emit a delegation impl.
        for f in &e.methods {
            if f.name == "eq" || f.name == "lt" {
                // We need PartialEq for PartialOrd to work.
                // Emit `impl PartialEq for TypeName` based on field-wise equality.
                // When the method param is Box<T> (strict T'owned), we must Box::new(rhs.clone()).
                // In managed mode, T'owned → Arc<Mutex<T>>, so wrap with Arc::new(Mutex::new(...)).
                let param_ty = f.params.first().and_then(|p| p.ty.as_ref());
                let param_is_box = param_ty
                    .map(|t| matches!(t, Type::Qualified(_, q) if q.is_owned_or_new()))
                    .unwrap_or(false);
                let param_is_managed = param_is_box && param_ty.map(|t|
                    crate::transpiler::Transpiler::is_managed_user_owned(
                        &self.config, &self.user_types, &self.unit_enums, t)
                ).unwrap_or(false);
                let rhs_arg = if param_is_managed {
                    match self.config.threading {
                        crate::transpiler::ThreadingMode::Multi =>
                            "Arc::new(std::sync::Mutex::new(rhs.clone()))".to_string(),
                        crate::transpiler::ThreadingMode::Single =>
                            "RefCell::new(rhs.clone())".to_string(),
                    }
                } else if param_is_box {
                    "Box::new(rhs.clone())".to_string()
                } else {
                    "rhs.clone()".to_string()
                };
                if f.name == "eq" {
                    self.blank();
                    self.line(&format!("impl PartialEq for {} {{", full_type));
                    self.indent += 1;
                    self.line("fn eq(&self, rhs: &Self) -> bool {");
                    self.indent += 1;
                    self.line(&format!("self.clone().eq({})", rhs_arg));
                    self.indent -= 1;
                    self.line("}");
                    self.indent -= 1;
                    self.line("}");
                }
                if f.name == "lt" {
                    let rhs_arg2 = rhs_arg.clone();
                    self.blank();
                    self.line(&format!("impl PartialEq for {} {{", full_type));
                    self.indent += 1;
                    self.line("fn eq(&self, rhs: &Self) -> bool {");
                    self.indent += 1;
                    let self_rhs = if param_is_managed {
                        match self.config.threading {
                            crate::transpiler::ThreadingMode::Multi =>
                                "Arc::new(std::sync::Mutex::new(self.clone()))".to_string(),
                            crate::transpiler::ThreadingMode::Single =>
                                "RefCell::new(self.clone())".to_string(),
                        }
                    } else if param_is_box {
                        "Box::new(self.clone())".to_string()
                    } else {
                        "self.clone()".to_string()
                    };
                    self.line(&format!("!self.clone().lt({rhs}) && !rhs.clone().lt({self_rhs})",
                        rhs = rhs_arg, self_rhs = self_rhs));
                    self.indent -= 1;
                    self.line("}");
                    self.indent -= 1;
                    self.line("}");
                    self.blank();
                    self.line(&format!("impl PartialOrd for {} {{", full_type));
                    self.indent += 1;
                    self.line("fn partial_cmp(&self, rhs: &Self) -> Option<std::cmp::Ordering> {");
                    self.indent += 1;
                    let rhs_box = if param_is_managed {
                        match self.config.threading {
                            crate::transpiler::ThreadingMode::Multi =>
                                "Arc::new(std::sync::Mutex::new(rhs.clone()))".to_string(),
                            crate::transpiler::ThreadingMode::Single =>
                                "RefCell::new(rhs.clone())".to_string(),
                        }
                    } else if param_is_box { "Box::new(rhs.clone())".to_string() } else { "rhs.clone()".to_string() };
                    let self_box = if param_is_managed {
                        match self.config.threading {
                            crate::transpiler::ThreadingMode::Multi =>
                                "Arc::new(std::sync::Mutex::new(self.clone()))".to_string(),
                            crate::transpiler::ThreadingMode::Single =>
                                "RefCell::new(self.clone())".to_string(),
                        }
                    } else if param_is_box { "Box::new(self.clone())".to_string() } else { "self.clone()".to_string() };
                    self.line(&format!("if self.clone().lt({rhs}) {{ Some(std::cmp::Ordering::Less) }}", rhs = rhs_box));
                    self.line(&format!("else if rhs.clone().lt({self_}) {{ Some(std::cmp::Ordering::Greater) }}", self_ = self_box));
                    self.line("else { Some(std::cmp::Ordering::Equal) }");
                    self.indent -= 1;
                    self.line("}");
                    self.indent -= 1;
                    self.line("}");
                    let _ = rhs_arg2;
                }
            }
        }
    }

    // ── Statements ────────────────────────────────────────────────────────────

}

impl Transpiler {
    /// Owned value for a struct field's declared `= expr` default, wrapped per the
    /// field's qualifier (`'observed`/`'actor`/`'guard`/transient). Shared by the
    /// generated `new()` and the zero-arg struct-literal path so both agree — a bare
    /// `emit_let_value` would yield the by-reference call-argument form (`&Arc::new(..)`).
    pub(crate) fn emit_field_default_value(&self, struct_name: &str, fname: &str, fty: &Type, def: &Expr) -> String {
        let key = format!("{}::{}", struct_name, fname);
        let is_actor = self.struct_mutex_fields.contains(&key);
        let is_actor_task = self.struct_mutex_task_fields.contains(&key);
        let is_guard = self.struct_rwlock_fields.contains(&key);
        let is_guard_task = self.struct_rwlock_task_fields.contains(&key);
        if let Some((inner_struct_name, base)) = self.observed_fields.get(&key).cloned() {
            // `'observed`-qualified field default (docs/book.md's "'observed" section):
            // build the raw base-typed value, wrap it like a local `'observed` `let`,
            // then `BoringObserved::new(...)` for a fresh, empty subscriber list.
            let raw = self.emit_let_value(Some(&Type::Named(inner_struct_name.clone())), def);
            let wrapped = self.wrap_observed_base(&inner_struct_name, &base, &raw);
            format!("BoringObserved::new({})", wrapped)
        } else if is_actor || is_actor_task {
            // Inferred fields carry the bare inner type already; explicit
            // `T'actor`/`T'actor'task` fields need unwrapping via mutex_inner.
            let inner = Self::mutex_inner(fty).unwrap_or(fty);
            let raw = self.emit_let_value(Some(inner), def);
            if is_actor_task { self.emit_actor_task_new(&raw) } else { self.emit_actor_new(&raw) }
        } else if is_guard || is_guard_task {
            let inner = Self::rwlock_inner(fty).unwrap_or(fty);
            let raw = self.emit_let_value(Some(inner), def);
            if is_guard_task { self.emit_guard_task_new(&raw) } else { self.emit_guard_new(&raw) }
        } else if let Some(fnty) = self.resolve_fn_field_type(fty) {
            self.emit_fn_field_value(&fnty, def)
        } else if let Some(fnty) = self.resolve_opt_fn_field_type(fty) {
            self.emit_opt_fn_field_value(&fnty, def)
        } else if let Some((key, fnty)) = self.resolve_fn_coll_field_type(fty) {
            self.emit_fn_coll_field_value(key.as_ref(), &fnty, def)
        } else {
            let val = self.emit_let_value(Some(fty), def);
            if self.transient_fields.contains_key(&key) {
                if Self::is_copy_type(fty) {
                    format!("std::cell::Cell::new({})", val)
                } else {
                    format!("std::cell::RefCell::new({})", val)
                }
            } else {
                val
            }
        }
    }

    /// True when `ty` is (transitively, through user structs' fields) a user struct that has a
    /// function-typed field: such a struct can't derive `Debug`, so neither can its holders.
    pub(crate) fn type_holds_fn_field(&self, ty: &Type, visiting: &mut Vec<String>) -> bool {
        match ty {
            Type::Mut(i) | Type::Optional(i) | Type::Array(i) | Type::ArrayN(i, _) | Type::Set(i)
                | Type::Qualified(i, _) => self.type_holds_fn_field(i, visiting),
            Type::Dict(k, v) => self.type_holds_fn_field(k, visiting) || self.type_holds_fn_field(v, visiting),
            Type::Tuple(es) => es.iter().any(|e| self.type_holds_fn_field(e, visiting)),
            Type::Named(n) | Type::TypeParam(n) => {
                if visiting.iter().any(|v| v == n) { return false; }
                let Some(fields) = self.struct_fields.get(n.as_str()) else { return false };
                visiting.push(n.clone());
                let r = fields.iter().any(|(_, t)| {
                    self.resolve_fn_field_type(t).is_some() || self.resolve_opt_fn_field_type(t).is_some()
                        || self.resolve_fn_coll_field_type(t).is_some() || self.type_holds_fn_field(t, visiting)
                });
                visiting.pop();
                r
            }
            _ => false,
        }
    }

    /// The resolved `Type::Fn` when `ty` — a struct field's declared type — is a function type,
    /// written inline or through a `use Alias as def void()`-style alias (peeling `mut`).
    pub(crate) fn resolve_fn_field_type(&self, ty: &Type) -> Option<Type> {
        match ty.without_mut() {
            t @ Type::Fn(..) => Some(t.clone()),
            Type::Named(n) => self.fn_type_aliases.get(n.as_str()).filter(|t| matches!(t, Type::Fn(..))).cloned(),
            _ => None,
        }
    }

    /// The inner `Type::Fn` when `ty` is an OPTIONAL function type (`Seed?` / `(def int())?`),
    /// written inline or through a `use` alias. Such a field is `Option<handle>`.
    pub(crate) fn resolve_opt_fn_field_type(&self, ty: &Type) -> Option<Type> {
        match ty.without_mut() {
            Type::Optional(inner) => self.resolve_fn_field_type(inner),
            _ => None,
        }
    }

    /// `([key type], fn type)` when `ty` is a collection of function values: `[Seed]` (no key)
    /// or `{K=Seed}`. Such a field is a `Vec<handle>` / `HashMap<K, handle>`.
    pub(crate) fn resolve_fn_coll_field_type(&self, ty: &Type) -> Option<(Option<Type>, Type)> {
        match ty.without_mut() {
            Type::Array(e) => Some((None, self.resolve_fn_field_type(e)?)),
            Type::Dict(k, v) => Some((Some((**k).clone()), self.resolve_fn_field_type(v)?)),
            _ => None,
        }
    }

    /// `(is_dict, req)` when `e` reads a `[Seed]` / `{K=Seed}` struct field: its elements are handles.
    pub(crate) fn fn_coll_expr(&self, e: &Expr) -> Option<(bool, bool)> {
        let ExprKind::Field(..) = &e.kind else { return None };
        let ty = self.resolve_expr_type(e)?;
        let (key, fnty) = self.resolve_fn_coll_field_type(&ty)?;
        match fnty {
            Type::Fn(_, _, _, false, req) => Some((key.is_some(), req)),
            _ => None,
        }
    }

    /// The fn type of the elements of the fn-collection field `e` (see `fn_coll_expr`).
    pub(crate) fn fn_coll_elem_type(&self, e: &Expr) -> Option<Type> {
        let ty = self.resolve_expr_type(e)?;
        self.resolve_fn_coll_field_type(&ty).map(|(_, f)| f)
    }

    /// Value stored into a `[Seed]` / `{K=Seed}` field: literals wrap every closure in its handle.
    pub(crate) fn emit_fn_coll_field_value(&self, fk: Option<&Type>, fnty: &Type, value: &Expr) -> String {
        match &value.kind {
            ExprKind::Array(elems) => {
                let es: Vec<String> = elems.iter().map(|e| self.emit_fn_field_value(fnty, e)).collect();
                format!("vec![{}]", es.join(", "))
            }
            ExprKind::Dict(pairs) if pairs.is_empty() => "HashMap::new()".into(),
            ExprKind::Dict(pairs) => {
                // Explicit value type: `Arc::new(..)` only coerces to the handle where it is known.
                let h = self.emit_fn_field_type(fnty);
                let k_ty = match fk { Some(k) => self.emit_type(k), None => "_".into() };
                let ins: String = pairs.iter()
                    .map(|(k, v)| format!("__m.insert({}, {}); ", self.emit_expr_owned(k), self.emit_fn_field_value(fnty, v)))
                    .collect();
                format!("{{ let mut __m = HashMap::<{}, {}>::new(); {}__m }}", k_ty, h, ins)
            }
            _ => self.emit_expr(value),
        }
    }

    /// Rust type of a function-typed struct field. `impl Trait` is illegal in a field, so the
    /// closure is stored behind a shared handle: `def` (FnMut) → `Rc<RefCell<dyn FnMut..>>` /
    /// `Arc<Mutex<dyn FnMut.. + Send>>`; `req` (Fn) → `Rc<dyn Fn..>` / `Arc<dyn Fn.. + Send + Sync>`.
    /// Sharing keeps the struct `Clone`, and lets a `let` binding call a `def` closure field.
    pub(crate) fn emit_fn_field_type(&self, fnty: &Type) -> String {
        let Type::Fn(ret, params, throws, _task, req) = fnty else { return self.emit_type(fnty) };
        let ps = params.iter().map(|t| self.emit_type(t)).collect::<Vec<_>>().join(", ");
        let base = ret.as_ref().map(|r| self.emit_type(r)).unwrap_or_else(|| "()".into());
        let r = if *throws { format!("Result<{}, Box<dyn std::error::Error + Send + Sync>>", base) } else { base };
        let multi = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi);
        match (*req, multi) {
            (true, false) => format!("Rc<dyn Fn({}) -> {}>", ps, r),
            (true, true) => format!("Arc<dyn Fn({}) -> {} + Send + Sync>", ps, r),
            (false, false) => format!("Rc<RefCell<dyn FnMut({}) -> {}>>", ps, r),
            (false, true) => format!("Arc<std::sync::Mutex<dyn FnMut({}) -> {} + Send>>", ps, r),
        }
    }

    /// Value stored into a function-typed field: a closure literal / fn value is boxed behind
    /// the handle `emit_fn_field_type` names; a read of another fn field is just cloned.
    pub(crate) fn emit_fn_field_value(&self, fnty: &Type, value: &Expr) -> String {
        // A `throws` fn type also accepts a non-throwing callable: a closure literal is simply emitted
        // as a throwing one, a plain top-level fn name is wrapped in `|a..| Ok(f(a..))`.
        if let Type::Fn(_, ptys, true, false, _) = fnty {
            match &value.kind {
                ExprKind::Closure(params, ret, body, false, false) => {
                    let typed = Expr {
                        kind: ExprKind::Closure(params.clone(), ret.clone(), body.clone(), true, false),
                        line: value.line, col: value.col, len: value.len,
                    };
                    return self.emit_fn_field_value(fnty, &typed);
                }
                ExprKind::Var(name) if self.fn_sigs.contains_key(name.as_str())
                    && !self.fn_throws.contains(name.as_str())
                    && !self.known_local_vars.contains(name.as_str()) => {
                    let ps: Vec<String> = (0..ptys.len()).map(|i| format!("__a{i}")).collect();
                    let call = format!("move |{}| Ok({}({}))", ps.join(", "), escape_rust_keyword(name), ps.join(", "));
                    let multi = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi);
                    let Type::Fn(_, _, _, _, req) = fnty else { unreachable!() };
                    return match (*req, multi) {
                        (true, false) => format!("Rc::new({})", call),
                        (true, true) => format!("Arc::new({})", call),
                        (false, false) => format!("Rc::new(RefCell::new({}))", call),
                        (false, true) => format!("Arc::new(std::sync::Mutex::new({}))", call),
                    };
                }
                _ => {}
            }
        }
        // An inline closure's untyped params take the field's declared parameter types, so the
        // body is emitted with them known (`(s): s.len()` -> `isize`, not a raw `usize`).
        if let (Type::Fn(_, ptys, ..), ExprKind::Closure(params, ret, body, throws, task)) = (fnty, &value.kind) {
            if params.len() == ptys.len() && params.iter().any(|p| p.ty.is_none()) {
                let mut params = params.clone();
                for (p, t) in params.iter_mut().zip(ptys) {
                    if p.ty.is_none() { p.ty = Some(t.clone()); }
                }
                let typed = Expr {
                    kind: ExprKind::Closure(params, ret.clone(), body.clone(), *throws, *task),
                    line: value.line, col: value.col, len: value.len,
                };
                return self.emit_fn_field_value(fnty, &typed);
            }
        }
        if let Type::Fn(_, _, _, true, _) = fnty {
            // Reported once per struct at the field declaration (`emit_struct`).
            return self.emit_expr(value);
        }
        if let ExprKind::Field(obj, fname) = &value.kind {
            if let Some(sn) = self.resolve_struct_name(obj) {
                if self.struct_fields.get(&sn).and_then(|fs| fs.iter().find(|(n, _)| n == fname))
                    .is_some_and(|(_, t)| self.resolve_fn_field_type(t).is_some())
                {
                    return format!("{}.clone()", self.emit_expr(value));
                }
            }
        }
        // A bare read of this struct's own fn-typed field (`Inner(onSelect = onSelect)`) is already
        // the handle: clone it rather than wrapping it a second time.
        if let ExprKind::Var(v) = &value.kind {
            if self.bare_self_field_type(v).is_some_and(|t| self.resolve_fn_field_type(&t).is_some()) {
                return format!("{}.clone()", self.emit_expr(value));
            }
        }
        // A stored closure must be `'static`: `move` it, first cloning what it captures so the
        // enclosing code stays usable afterwards and nothing borrowed from the enclosing frame
        // leaks in. That is every shared handle (actor/`Arc`/`Rc` binding — possibly only a
        // borrowed `&Arc<..>` param), every captured local of a `Clone` user struct type (a loop
        // element, a lowered view's `__st` bundle of slot handles), and `self` (a snapshot,
        // seen inside the closure as `__self`).
        let is_closure = matches!(&value.kind, ExprKind::Closure(..));
        let mut prelude = String::new();
        let mut alias_self = false;
        let mut cloned_locals: Vec<String> = Vec::new();
        if let ExprKind::Closure(params, ..) = &value.kind {
            let names = collect_var_names(value);
            let is_param = |v: &str| params.iter().any(|p| p.name == v);
            alias_self = self.self_type.is_some() && !self.in_init_body
                && names.iter().any(|v| v == "self"
                    || (!is_param(v) && self.bare_self_field_type(v).is_some()));
            if alias_self {
                if let Some(sn) = &self.self_type {
                    if self.struct_holds_dyn(sn, false, &mut vec![]) {
                        self.push_error(value.line, value.col, format!(
                            "closure stored in a function-typed field captures `self`, but struct `{sn}` is not Clone \
                             (it holds a `Box<dyn Trait>`); the closure must own its captures — capture the needed \
                             fields into locals first, or make the held trait `'shared`"));
                    }
                }
                prelude.push_str("let __self = self.clone(); ");
            }
            for v in &names {
                if v == "self" || is_param(v) || self.arc_vars.contains(v) { continue; }
                if !self.known_local_vars.contains(v.as_str()) { continue; }
                let resolved = self.resolve_expr_type(&Expr { kind: ExprKind::Var(v.clone()), line: 0, col: 0, len: 0 });
                // Loop variables over `[string]` are tracked only as string-ness flags.
                let ty = match &resolved {
                    Some(t) => t.without_mut(),
                    None if self.string_vars.contains(v.as_str()) || self.string_arc_vars.contains(v.as_str()) => &Type::Str,
                    None => continue,
                };
                // Owned, non-`Copy` value types (strings, collections, optionals, tuples) are
                // cloned in too, so a captured loop variable stays usable after the closure.
                let is_value_type = match ty {
                    Type::Named(n) => self.struct_fields.contains_key(n.as_str()),
                    Type::Str | Type::Array(_) | Type::Dict(..) | Type::Set(_)
                        | Type::Optional(_) | Type::Tuple(_) => true,
                    _ => false,
                };
                if is_value_type && !self.type_holds_dyn(ty, false, &mut vec![]) {
                    prelude.push_str(&format!("let mut {v} = {v}.clone(); "));
                    cloned_locals.push(v.clone());
                }
            }
        }
        let mut raw = self.emit_expr(value);
        if alias_self {
            raw = rename_self_token(&raw, "__self");
            // The snapshot is a plain owned local: a closure that calls one of this struct's
            // mutating (`def`, `&mut self`) methods through it needs the binding declared `mut`
            // (E0596 otherwise). Decided per closure from the emitted body, so sibling closures
            // stay consistent.
            if let Some(sn) = &self.self_type {
                let calls_mutating = self.struct_method_names.get(sn).is_some_and(|ms| {
                    ms.iter().any(|m| !self.method_is_req_or_task(sn, m)
                        && raw.contains(&format!("__self.{m}(")))
                });
                if calls_mutating {
                    prelude = prelude.replacen("let __self = self.clone(); ", "let mut __self = self.clone(); ", 1);
                }
            }
        }
        // The clone is a plain owned local, no longer the `&mut` parameter it was copied from:
        // an emitted reborrow (`&mut *v`, `&*v`) of it becomes a plain borrow.
        for v in &cloned_locals {
            for (from, to) in [(format!("&mut *{v}"), format!("&mut {v}")), (format!("&*{v}"), format!("&{v}"))] {
                let mut out = String::new();
                let mut rest = raw.as_str();
                while let Some(i) = rest.find(&from) {
                    let after = &rest[i + from.len()..];
                    let ident_continues = after.chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_');
                    out.push_str(&rest[..i]);
                    out.push_str(if ident_continues { &from } else { &to });
                    rest = after;
                }
                out.push_str(rest);
                raw = out;
            }
        }
        if is_closure {
            let clones: String = collect_var_names(value).iter()
                .filter(|v| self.arc_vars.contains(*v))
                .map(|v| if self.rc_vars.contains(v) {
                    format!("let {v} = Rc::clone(&{v}); ")
                } else {
                    format!("let {v} = Arc::clone(&{v}); ")
                })
                .collect();
            let clones = format!("{prelude}{clones}");
            raw = if clones.is_empty() { format!("move {}", raw) } else { format!("{{ {}move {} }}", clones, raw) };
        }
        let Type::Fn(_, _, _, _, req) = fnty else { return raw };
        let multi = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi);
        match (*req, multi) {
            (true, false) => format!("Rc::new({})", raw),
            (true, true) => format!("Arc::new({})", raw),
            (false, false) => format!("Rc::new(RefCell::new({}))", raw),
            (false, true) => format!("Arc::new(std::sync::Mutex::new({}))", raw),
        }
    }

    /// Value stored into an optional function-typed field: `nil` is `None`, a read of another
    /// optional fn field is cloned, anything else is a handle wrapped in `Some`.
    pub(crate) fn emit_opt_fn_field_value(&self, fnty: &Type, value: &Expr) -> String {
        if matches!(value.kind, ExprKind::Nil) { return "None".into(); }
        // An optional fn parameter forwarded on is cloned (`Option<handle>`).
        if matches!(&value.kind, ExprKind::Var(v) if self.fn_current_params.get(v.as_str())
            .is_some_and(|t| self.resolve_opt_fn_field_type(t).is_some()))
        {
            return format!("{}.clone()", self.emit_expr(value));
        }
        if let ExprKind::Field(obj, fname) = &value.kind {
            if let Some(sn) = self.resolve_struct_name(obj) {
                if self.struct_fields.get(&sn).and_then(|fs| fs.iter().find(|(n, _)| n == fname))
                    .is_some_and(|(_, t)| self.resolve_opt_fn_field_type(t).is_some())
                {
                    return format!("{}.clone()", self.emit_expr(value));
                }
            }
        }
        format!("Some({})", self.emit_fn_field_value(fnty, value))
    }

    /// `Some(req)` when `e` reads a function-typed struct field's handle (`r.onCommand`) or a local
    /// already bound to one; `req` is whether the callee is `Fn` (no lock) rather than `FnMut`.
    pub(crate) fn fn_handle_req(&self, e: &Expr) -> Option<bool> {
        match &e.kind {
            ExprKind::Var(v) => self.fn_handle_vars.get(v).copied(),
            ExprKind::Field(obj, fname) => {
                let sn = self.resolve_struct_name(obj)?;
                let fty = &self.struct_fields.get(&sn)?.iter().find(|(n, _)| n == fname)?.1;
                match self.resolve_fn_field_type(fty)? {
                    Type::Fn(_, _, _, false, req) => Some(req),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `Some(req)` when `e` reads an OPTIONAL function-typed struct field (`s.make`, `Seed?`):
    /// once unwrapped (`if let f = s.make`) the binding is that field's handle.
    pub(crate) fn opt_fn_handle_req(&self, e: &Expr) -> Option<bool> {
        // A bare implicit-self field (`if let f = make` inside a method) reads as `self.make`.
        if let Some(norm) = self.normalize_implicit_self_field(e) {
            return self.opt_fn_handle_req(&norm);
        }
        // `t.named["a"]` on a `{K=Seed}` field: the dict lookup is an optional handle.
        if let ExprKind::Index(obj, _) = &e.kind {
            return match self.fn_coll_expr(obj) { Some((true, req)) => Some(req), _ => None };
        }
        // A parameter of optional function type (`Hook? h`) is itself the optional handle.
        if let ExprKind::Var(v) = &e.kind {
            return match self.fn_current_params.get(v.as_str()).and_then(|t| self.resolve_opt_fn_field_type(t)) {
                Some(Type::Fn(_, _, _, false, req)) => Some(req),
                _ => None,
            };
        }
        let ExprKind::Field(obj, fname) = &e.kind else { return None };
        let sn = self.resolve_struct_name(obj).or_else(|| match &obj.kind {
            // A parameter whose struct type carries an ownership qualifier is not in
            // `var_struct_types`; read its declared type directly.
            ExprKind::Var(v) => match self.fn_current_params.get(v.as_str())?.without_mut() {
                Type::Named(n) | Type::TypeParam(n) => Some(n.clone()),
                Type::Qualified(inner, _) => match inner.without_mut() {
                    Type::Named(n) | Type::TypeParam(n) => Some(n.clone()),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        })?;
        let fty = &self.struct_fields.get(&sn)?.iter().find(|(n, _)| n == fname)?.1;
        match self.resolve_opt_fn_field_type(fty)? {
            Type::Fn(_, _, _, false, req) => Some(req),
            _ => None,
        }
    }

    /// A closure forwarding to the fn-field handle `e` (see `fn_handle_req`), for passing it to a
    /// parameter typed `impl Fn`/`impl FnMut`: the handle is cloned in, locked/borrowed per call.
    pub(crate) fn emit_fn_handle_adapter(&self, e: &Expr, req: bool, arity: usize) -> String {
        let h = self.emit_expr(e);
        let ps: Vec<String> = (0..arity).map(|j| format!("__a{j}")).collect();
        let ps = ps.join(", ");
        let multi = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi);
        let call = match (req, multi) {
            (true, _) => format!("(__h)({ps})"),
            (false, false) => format!("(__h.borrow_mut())({ps})"),
            (false, true) => format!("(__h.lock().unwrap())({ps})"),
        };
        format!("{{ let __h = {h}.clone(); move |{ps}| {call} }}")
    }

    /// Call of a local holding a fn-field handle: lock/borrow, then call.
    pub(crate) fn emit_fn_handle_call(&self, name: &str, req: bool, args: &[Arg]) -> String {
        let recv = if name.contains('.') { name.to_string() } else { escape_rust_keyword(name) };
        let args_s = self.emit_args(args);
        let multi = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi);
        match (req, multi) {
            (true, _) => format!("({})({})", recv, args_s),
            (false, false) => format!("({}.borrow_mut())({})", recv, args_s),
            (false, true) => format!("({}.lock().unwrap())({})", recv, args_s),
        }
    }

    /// `recv.field(args)` where `field` is a function-typed struct field (and not a method).
    pub(crate) fn try_emit_fn_field_call(&self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let sn = self.resolve_struct_name(obj)?;
        if self.struct_method_names.get(&sn).is_some_and(|m| m.contains(method)) { return None; }
        let fty = self.struct_fields.get(&sn)?.iter().find(|(n, _)| n == method)?.1.clone();
        // An optional field (`Seed? make`) called directly is a call through the force-unwrapped handle.
        let (fnty, unwrap) = match self.resolve_fn_field_type(&fty) {
            Some(t) => (t, ""),
            None => (self.resolve_opt_fn_field_type(&fty)?, ".as_ref().unwrap()"),
        };
        let Type::Fn(_, _, throws, _, req) = fnty else { return None };
        let recv = self.emit_expr(obj);
        let args_s = self.emit_args(args);
        let multi = matches!(self.config.threading, crate::transpiler::ThreadingMode::Multi);
        // A `throws` fn-typed field returns a `Result`: propagate it like any throwing call.
        let q = if throws && (self.in_throws || self.in_try_body) { "?" } else { "" };
        Some(match (req, multi) {
            (true, _) => format!("({}.{}{})({}){}", recv, method, unwrap, args_s, q),
            (false, false) => format!("({}.{}{}.borrow_mut())({}){}", recv, method, unwrap, args_s, q),
            (false, true) => format!("({}.{}{}.lock().unwrap())({}){}", recv, method, unwrap, args_s, q),
        })
    }
}

/// Rewrites every `self` token of emitted Rust (outside string literals) to `to`: a stored
/// closure cannot capture the `&self` it was built in, so it works on a `self.clone()` snapshot
/// bound under another name. Sites that spell `self.` literally (assignments to a field, locked
/// slots, ...) make a textual pass the one mechanism that covers them all.
fn rename_self_token(code: &str, to: &str) -> String {
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let chars: Vec<char> = code.chars().collect();
    let mut out = String::with_capacity(code.len() + 16);
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '"' {
            out.push(c);
            i += 1;
            while i < chars.len() {
                out.push(chars[i]);
                if chars[i] == '\\' && i + 1 < chars.len() { out.push(chars[i + 1]); i += 2; continue; }
                i += 1;
                if chars[i - 1] == '"' { break; }
            }
            continue;
        }
        let is_self = chars[i..].starts_with(&['s', 'e', 'l', 'f'])
            && (i == 0 || !(is_ident(chars[i - 1]) || chars[i - 1] == '.'))
            && chars.get(i + 4).is_none_or( |&n| !is_ident(n));
        if is_self {
            out.push_str(to);
            i += 4;
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// Whether `ty` is the 32-bit float, however the field got there: `Type::Float32` once resolved,
/// or still the bare `Named("float32"|"f32")` the parser leaves a stdlib-declared field's type as
/// (the shape-guard on the real ECS `Vec2` must accept both, or the stdlib type silently loses
/// its `ONE` constant / `Mul<f32>` impl). A user type's `float` (f64) never matches.
fn is_float32_ty(ty: &Type) -> bool {
    match ty {
        Type::Float32 => true,
        Type::Named(n) => n == "float32" || n == "f32",
        Type::Mut(inner) => is_float32_ty(inner),
        _ => false,
    }
}
