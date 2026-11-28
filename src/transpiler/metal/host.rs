// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Rust host-side code emitter for the Metal backend.
// Uses the `metal` crate (objc2-metal migration planned).

use crate::transpiler::host_types::actor_elem_coll;
use crate::fixed::FixedFmt;
use crate::ast::*;
use crate::transpiler::helpers::{
    camel_to_snake, desugared_labeled_array_shadow_fields, labeled_array_grid_dim_expr,
    shadow_grid_axes,
};
use crate::transpiler::gpu_common::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_host_rs(
    program: &Program,
    kernel_names: &[String],
    kernel_touching: &std::collections::HashSet<String>,
    struct_methods: &std::collections::HashMap<String, std::collections::HashSet<String>>,
    general_code: &str,
    has_boring_main: bool,
    boring_main_throws: bool,
    top_level_kernel_touching: bool,
    setup_fields: &[(String, String)],
    needs_async_runtime: bool,
    threading: crate::transpiler::ThreadingMode,
) -> String {
    let mut e = HostEmitter::new(kernel_names);
    e.setup_fields = setup_fields.to_vec();
    e.emit_program(program, kernel_names, kernel_touching, struct_methods, general_code, has_boring_main, boring_main_throws, top_level_kernel_touching, needs_async_runtime, threading);
    e.out
}

struct HostEmitter {
    out: String,
    indent: usize,
    kernel_names: std::collections::HashSet<String>,
    kernel_decls: std::collections::HashMap<String, KernelDecl>,
    var_kernel_type: std::collections::HashMap<String, String>,
    // Top-level scalar lets (name → Rust expression), used to inline scalars
    // that are in scope in main() but not in kernel new() functions.
    top_level_scalars: std::collections::HashMap<String, String>,
    // Top-level non-scalar bindings hoisted to module-scope statics by the general pass
    // (name -> true when a `mut` global behind a `Mutex`, false for an immutable
    // `LazyLock<Vec<T>>`). Reads/writes inside a function body must go through the
    // uppercased static unless a parameter/local of the same name shadows it.
    global_statics: std::collections::HashMap<String, bool>,
    fn_locals: std::collections::HashSet<String>,
    // Screen / display support
    screen_var: Option<String>,
    screen_width_expr: String,
    screen_height_expr: String,
    screen_title: String,
    screen_on_demand: bool,
    /// `(name, type)` of the values `__boring_screen_setup` returns (locals of `main`).
    setup_fields: Vec<(String, String)>,
    // true while emitting render loop body (? → .expect() for kernel launches)
    in_render_loop: bool,
    /// Local variables (by name, unscoped) whose declared type or initializer is a
    /// `{K=V}` dict literal/type — used so `d[key]`/`d[key] = v` emit `HashMap`
    /// `.get(&key).cloned()`/`.insert(key, v)` instead of Vec-style `[key as usize]`
    /// indexing (see `is_dict_obj`). Mirrors `cuda::host`'s identical fields.
    dict_vars: std::collections::HashSet<String>,
    /// `'actor` collections / handles (`track_actor_var`).
    actor_coll_vars: std::collections::HashSet<String>,
    actor_vars: std::collections::HashSet<String>,
    /// Struct field names (flat, not namespaced by struct) declared with a `{K=V}`
    /// dict type, so `self.field[key]`/`self.field[key] = v` get the same HashMap
    /// treatment as `dict_vars`. Populated once from every `Item::Struct`.
    dict_fields: std::collections::HashSet<String>,
    /// Local variable names (by name, unscoped) whose declared type or initializer
    /// marks them as `string` -- used so `s[i]`/`s[a..<b]` emit char-safe
    /// `.chars().nth(...)`/`.chars().skip().take().collect::<String>()` access
    /// instead of Vec-style `s[i as usize]`/`s[a..b].to_vec()` indexing, which
    /// doesn't compile at all against Rust's `str`/`String` (no `Index<usize>`,
    /// no `.to_vec()`). Same scope limitation as `dict_vars` (Stmt::Let only, no
    /// function-parameter tracking) -- see `track_string_var`/`is_str_obj`.
    string_vars: std::collections::HashSet<String>,
    /// Struct field names (flat, not namespaced by struct) declared with a
    /// `string` type, so `self.field[i]`/`obj.field[i]` get the same char-safe
    /// treatment as `string_vars`. Populated once from every `Item::Struct`,
    /// mirrors `dict_fields`.
    string_fields: std::collections::HashSet<String>,
    /// Struct fields already represented as `BoringKernelArg` values.
    gpu_fields: std::collections::HashSet<String>,
    /// Rust representation chosen by the general pass for Boring `string`.
    /// The specialized Metal host emitter must use the same ABI at splice
    /// boundaries (`Arc<str>` in multi-threaded builds, `Rc<str>` in single).
    string_rust_type: String,
    /// Names of every free (non-method) `throws` function. See `cuda::host`'s
    /// identical field for the full rationale and its documented scope limit
    /// (does not cover `throws` struct methods calling each other).
    fn_throws: std::collections::HashSet<String>,
    /// True while emitting the body of a `throws` function. See `cuda::host`'s
    /// identical field.
    in_throws: bool,
    /// Variant name → owning enum type name. See `cuda::host`'s identical field.
    variant_to_enum: std::collections::HashMap<String, String>,
    /// Free function name → per-parameter "does this position need `&`?" flags,
    /// per boring's by-ref contract. See `cuda::host`'s identical field for the
    /// full rationale.
    fn_ref_params: std::collections::HashMap<String, Vec<bool>>,
    /// The general pass's own code (signatures of the ordinary functions a loop body may call).
    general_code_text: String,
    /// Loop variables of `for k in screen.key_events:` in scope (they are `String`s here).
    event_vars: Vec<String>,
    /// Declared struct AND enum names. See `cuda::host`'s identical field.
    struct_names: std::collections::HashSet<String>,
    /// Struct name → declared field names. Used to guard the `.length`/`.count`
    /// array-length shortcut (below, in `expr`'s `Field` case) from shadowing a
    /// real user-declared field of the same name on `self` — mirrors the fix
    /// already applied to the general/std transpiler (`emit_expr.rs`'s
    /// `emit_expr_field` / `emit_top.rs`'s `emit_expr_owned`, both of which give
    /// a real declared field priority over this builtin). See `cuda::host`'s
    /// identical field.
    struct_field_names: std::collections::HashMap<String, std::collections::HashSet<String>>,
    /// Struct name → declared method names. Same rationale as
    /// `struct_field_names`, but for the `.length()`/`.count()` method-call
    /// form (below, in `expr`'s `MethodCall` case). See `cuda::host`'s
    /// identical field.
    struct_method_names: std::collections::HashMap<String, std::collections::HashSet<String>>,
    /// The struct type of `self` while emitting the body of one of its
    /// methods (`None` at top level or inside a free function). Used with
    /// `struct_field_names`/`struct_method_names` to resolve `self.count` /
    /// `self.count()` against a real declared member before falling back to
    /// the `.len() as isize` builtin. See `cuda::host`'s identical field.
    self_type: Option<String>,
    /// While emitting a kernel constructor's init body: name → element Rust
    /// type of every local that is a Metal `Buffer` there (buffer-passthrough
    /// params and array fields). `.length`/`.count` on one must read the
    /// buffer's byte length / element size, not `Buffer.len()` (no such method).
    init_buffer_elems: std::collections::HashMap<String, String>,
    /// Receiver-type resolution for the `.count`/`.length` guard (see `host_types`).
    tenv: crate::transpiler::host_types::HostTypeEnv,
    /// Declared types of every named binding in the program (flat by name) and the initializers
    /// of unannotated lets: see `fixed_fmt_of`.
    fixed_var_types: std::collections::HashMap<String, Type>,
    fixed_var_inits: std::collections::HashMap<String, Expr>,
    /// The currently-being-emitted function's own by-ref-typed parameter names.
    /// See `cuda::host`'s identical field.
    ref_params: std::collections::HashSet<String>,
    /// `Some(elem)` while emitting the body of a GPU-resident-returning
    /// function, where `elem` is the general pass's host element type (see
    /// `general_host_elem_type`) -- unlike `cuda::host`'s identical (bool)
    /// field, this backend needs the actual type string at the wrap site to
    /// convert from its own native `f32` buffer element to the `f64` every
    /// general-spliced caller expects.
    in_resident_return: Option<String>,
    /// Free function name → its `Type` when GPU-resident-returning. See
    /// `cuda::host`'s identical field.
    fn_returns_resident: std::collections::HashMap<String, Type>,
    /// Free function name -> resident positions in a tuple return type.
    fn_returns_resident_tuple: std::collections::HashMap<String, Vec<bool>>,
    /// Resident tuple positions for the function currently being emitted.
    in_resident_tuple_return: Option<Vec<bool>>,
    /// Free function name → per-parameter "is this a `[float]` array?" flags.
    /// See `is_float_array_param`'s doc for why this backend, uniquely among
    /// the three GPU targets, needs this (Metal's native buffer width is f32,
    /// but the general pass's host convention is fixed at f64).
    fn_float_array_params: std::collections::HashMap<String, Vec<bool>>,
    /// Free function name -> per-parameter `Some(host element type)` for each
    /// `'kernel'global`/`'kernel'unified` array parameter (`None` for any other
    /// parameter). The element type is `general_host_elem_type` of the param,
    /// i.e. the `T` in the callee's own `BoringKernelArg<T>` signature, so a
    /// host value wrapped at a call site converts to exactly that width
    /// (`f32` for `[float32]`, `f64` for `[float]`) instead of a fixed `f64`.
    fn_gpu_array_params: std::collections::HashMap<String, Vec<Option<String>>>,
    /// Free function name -> per-parameter "is a `mut` `'kernel'global`/`'kernel'unified`
    /// array parameter" flags. Such a parameter is declared `&mut BoringKernelArg<T>`
    /// so the callee's writes (`c = k.c`) reach the caller; the call site passes
    /// `&mut` (writing a host-array argument back after the call).
    fn_gpu_array_mut_params: std::collections::HashMap<String, Vec<Option<String>>>,
    /// `mut` GPU array parameters of the function being emitted (assignment targets
    /// need a `*` deref).
    mut_gpu_params: std::collections::HashSet<String>,
    /// Local variable names (current function only, reset per `emit_fn` call,
    /// mirrors `ref_params`' scoping) bound directly to a materializing call
    /// (`let k_t = transpose_gpu(...)`) -- these are `Vec<f64>` (the general
    /// pass's convention, see `general_host_elem_type`'s doc), NOT this
    /// backend's native `Vec<f32>`. A kernel constructor's own (untouched)
    /// field types are always native `f32`, so passing one of these needs an
    /// explicit `f64`→`f32` cast at that specific call site (see the kernel-
    /// constructor branch of `expr()`'s `Call` case).
    f64_array_locals: std::collections::HashSet<String>,
    /// Local variable names (current function only, reset per `emit_fn` call,
    /// same scoping as `f64_array_locals`) bound to a call into a
    /// `fn_returns_resident` function WHOSE OWN `let` type is itself
    /// `'kernel'unified` (`s.ty.gpu_resident_qual().is_some()`) -- these stay
    /// `BoringKernelArg<f64>`-typed (never unwrapped to a plain `Vec` at the
    /// binding), so a later kernel-constructor call passing one of these as
    /// an argument can hand the underlying `Buffer` straight through instead
    /// of reading it back to host and re-uploading. See the kernel-
    /// constructor branch of `expr()`'s `Call` case, and `Stmt::Let`'s own
    /// handling for where this set is populated.
    resident_locals: std::collections::HashSet<String>,
    /// Free function name -> `&BoringKernelArg<T>` parameter flags (`transpiler::compute_gpu_borrow_params`).
    fn_gpu_borrow_params: std::collections::HashMap<String, Vec<bool>>,
    /// The function being emitted's own borrowed GPU array parameters (already references).
    borrowed_gpu_params: std::collections::HashSet<String>,
    /// One-shot flag: `Stmt::Let` sets this to `true` immediately before
    /// calling `self.expr(val)` for a call it has determined should stay
    /// `BoringKernelArg`-typed (see `resident_locals`'s doc). The `Call` arm of
    /// `expr()` takes (consumes) this flag for ITS OWN top-level call only,
    /// before recursing into argument sub-expressions, so a resident-
    /// preserving call passed as an argument to this outer call is not
    /// incorrectly also suppressed.
    suppress_resident_materialize: bool,
    /// Last by-value use sites in the current function.  Besides ordinary Rust
    /// move elision, this lets a read-only kernel input retain a predecessor's
    /// Metal buffer only when that predecessor cannot be observed again.
    last_use_sites: crate::transpiler::last_use::LastUseSites,
}

/// See `cuda::host`'s identical function.
fn is_ref_worthy_type(ty: &Type, struct_names: &std::collections::HashSet<String>) -> bool {
    match ty {
        Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) | Type::Dict(_, _) | Type::Set(_) => true,
        Type::Named(n) => struct_names.contains(n),
        Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut) => true,
        _ => false,
    }
}

/// True for a bare `[float]`/`[float64]` array param -- this backend's own
/// kernel-touching-function signatures render these as `Vec<f32>` (`rust_type`'s
/// Metal-native convention), but every general-spliced caller's own local is
/// `Vec<f64>` (the general pass's fixed host convention for `float`/`float64`,
/// see `general_host_elem_type`'s doc) -- a real E0308 confirmed via a real
/// cross-compile `cargo check` (`&Vec<f32>` vs `&Vec<f64>`). Such a param is
/// instead DECLARED as `&Vec<f64>` and immediately shadow-rebound to an owned
/// `Vec<f32>` local (see `emit_fn`).
///
/// Deliberately EXCLUDES `float32` -- the general pass's own convention for
/// `float32` is already `f32` (see `general_host_elem_type`'s `Float32` arm),
/// so there is no f64/f32 mismatch to bridge for it. Previously this matched
/// `float32` too, which forced a `[float32]` param passed directly to a kernel
/// constructor to be wrongly DECLARED `&Vec<f64>` in the emitted signature --
/// a real E0308 at every call site passing a genuine `Vec<f32>` (confirmed via
/// a real cross-compile `cargo check`, `expected &Vec<f64>, found &Vec<f32>`).
fn is_float_array_param(ty: &Type) -> bool {
    fn is_float(ty: &Type) -> bool {
        matches!(ty, Type::Float64)
            || matches!(ty, Type::Named(n) if matches!(n.as_str(), "float" | "float64" | "f64"))
    }
    match ty {
        Type::Array(inner) | Type::ArrayN(inner, _) | Type::ArrayNExpr(inner, _) => is_float(inner),
        _ => false,
    }
}

fn is_string_type(ty: &Type) -> bool {
    matches!(ty.without_mut(), Type::Str)
        || matches!(ty.without_mut(), Type::Named(n) if n == "string" || n == "str")
}

impl HostEmitter {
    fn new(kernel_names: &[String]) -> Self {
        Self {
            out: String::new(),
            indent: 0,
            kernel_names: kernel_names.iter().cloned().collect(),
            kernel_decls: std::collections::HashMap::new(),
            var_kernel_type: std::collections::HashMap::new(),
            top_level_scalars: std::collections::HashMap::new(),
            global_statics: std::collections::HashMap::new(),
            fn_locals: std::collections::HashSet::new(),
            screen_var: None,
            screen_width_expr: String::new(),
            screen_height_expr: String::new(),
            screen_title: String::new(),
            screen_on_demand: false,
            setup_fields: Vec::new(),
            in_render_loop: false,
            dict_vars: std::collections::HashSet::new(),
            actor_coll_vars: std::collections::HashSet::new(),
            actor_vars: std::collections::HashSet::new(),
            dict_fields: std::collections::HashSet::new(),
            string_vars: std::collections::HashSet::new(),
            string_fields: std::collections::HashSet::new(),
            gpu_fields: std::collections::HashSet::new(),
            string_rust_type: "std::sync::Arc<str>".into(),
            fn_throws: std::collections::HashSet::new(),
            in_throws: false,
            variant_to_enum: std::collections::HashMap::new(),
            fn_ref_params: std::collections::HashMap::new(),
            general_code_text: String::new(),
            event_vars: Vec::new(),
            struct_names: std::collections::HashSet::new(),
            init_buffer_elems: std::collections::HashMap::new(),
            struct_field_names: std::collections::HashMap::new(),
            struct_method_names: std::collections::HashMap::new(),
            self_type: None,
            tenv: Default::default(),
            fixed_var_types: Default::default(),
            fixed_var_inits: Default::default(),
            ref_params: std::collections::HashSet::new(),
            in_resident_return: None,
            fn_returns_resident: std::collections::HashMap::new(),
            fn_returns_resident_tuple: std::collections::HashMap::new(),
            in_resident_tuple_return: None,
            fn_float_array_params: std::collections::HashMap::new(),
            fn_gpu_array_params: std::collections::HashMap::new(),
            fn_gpu_array_mut_params: std::collections::HashMap::new(),
            mut_gpu_params: std::collections::HashSet::new(),
            f64_array_locals: std::collections::HashSet::new(),
            resident_locals: std::collections::HashSet::new(),
            fn_gpu_borrow_params: std::collections::HashMap::new(),
            borrowed_gpu_params: std::collections::HashSet::new(),
            suppress_resident_materialize: false,
            last_use_sites: std::collections::HashSet::new(),
        }
    }

    /// See `cuda::host`'s identical function.
    fn coerce_call_arg(&mut self, arg: &Expr, callee_expects_ref: bool) -> String {
        let is_ref_var = matches!(&arg.kind, ExprKind::Var(v) if self.ref_params.contains(v.as_str()));
        let s = self.expr(arg);
        match (callee_expects_ref, is_ref_var) {
            (true, true) => s,
            (true, false) => format!("&({})", s),
            (false, true) => format!("({}).clone()", s),
            (false, false) => s,
        }
    }

    /// True when `obj` (an `Index`/`Assign` target's receiver) is known to be a
    /// dict. See `cuda::host`'s identical helper for the full rationale.
    fn is_dict_obj(&self, obj: &Expr) -> bool {
        match &obj.kind {
            ExprKind::Var(v) => self.dict_vars.contains(v.as_str()),
            ExprKind::Field(_, f) => self.dict_fields.contains(f.as_str()),
            _ => false,
        }
    }

    /// Record `name` in `dict_vars` when its declared type or initializer marks it
    /// as a dict. See `cuda::host`'s identical helper.
    fn track_dict_var(&mut self, name: &str, ty: Option<&Type>, val: Option<&Expr>) {
        fn ty_is_dict(ty: &Type) -> bool {
            match ty {
                Type::Dict(..) => true,
                Type::Qualified(inner, _) => ty_is_dict(inner),
                _ => false,
            }
        }
        let is_dict = ty.is_some_and(ty_is_dict)
            || matches!(val.map(|v| &v.kind), Some(ExprKind::Dict(_)));
        if is_dict {
            self.dict_vars.insert(name.to_string());
        }
    }

    /// True when `obj` (an `Index` expression's receiver) is known to be a
    /// `string` -- a literal, a tracked `string_vars` local, or a
    /// `string_fields` struct field. See `is_dict_obj`'s identical shape.
    fn is_str_obj(&self, obj: &Expr) -> bool {
        match &obj.kind {
            ExprKind::Str(_) => true,
            ExprKind::Var(v) => self.string_vars.contains(v.as_str()),
            ExprKind::Field(_, f) => self.string_fields.contains(f.as_str()),
            _ => false,
        }
    }

    /// Record `name` in `string_vars` when its declared type or initializer
    /// marks it as a `string`. See `track_dict_var`'s identical shape.
    fn track_string_var(&mut self, name: &str, ty: Option<&Type>, val: Option<&Expr>) {
        fn ty_is_str(ty: &Type) -> bool {
            match ty {
                Type::Str => true,
                Type::Named(n) => n == "string" || n == "str",
                Type::Qualified(inner, _) => ty_is_str(inner),
                _ => false,
            }
        }
        let is_str = ty.is_some_and(ty_is_str)
            || matches!(val.map(|v| &v.kind), Some(ExprKind::Str(_)));
        if is_str {
            self.string_vars.insert(name.to_string());
        }
    }

    /// Record `name` as an `'actor` collection (`[mut T'actor]` / `{K = mut V'actor}`) or an
    /// `'actor` handle (a declared `T'actor`, or `let q = coll[i]` over such a collection).
    fn track_actor_var(&mut self, name: &str, ty: Option<&Type>, val: Option<&Expr>) {
        fn is_actor(t: &Type) -> bool { matches!(t.without_mut(), Type::Qualified(_, OwnerQual::Actor)) }
        // A rebinding of the same name (another function's local) starts from scratch.
        self.actor_coll_vars.remove(name);
        self.actor_vars.remove(name);
        if let Some(ty) = ty {
            if actor_elem_coll(ty) {
                self.actor_coll_vars.insert(name.to_string());
            } else if is_actor(ty) {
                self.actor_vars.insert(name.to_string());
            }
        }
        if let Some(ExprKind::Index(c, _)) = val.map(|v| &v.kind) {
            if self.is_actor_coll(c) { self.actor_vars.insert(name.to_string()); }
        }
    }

    /// `c` names an `'actor` collection: a tracked local, or a struct field declared as one.
    fn is_actor_coll(&self, c: &Expr) -> bool {
        match &c.kind {
            ExprKind::Var(v) => self.actor_coll_vars.contains(v.as_str()),
            ExprKind::Field(o, f) => self.tenv.field_is_actor_coll(o, f, self.self_type.as_deref()),
            _ => false,
        }
    }

    /// The `Arc<Mutex<T>>` handle `e` names: an `'actor` local, or an element of an `'actor`
    /// collection (`arr[i]`, `d[k]`), emitted without the `.clone()` a plain index read adds.
    fn actor_place(&mut self, e: &Expr) -> Option<String> {
        match &e.kind {
            ExprKind::Var(v) if self.actor_vars.contains(v.as_str()) => Some(crate::transpiler::helpers::escape_rust_keyword(v)),
            ExprKind::Index(c, idx) => {
                if !self.is_actor_coll(c) || matches!(idx.kind, ExprKind::SliceRange { .. }) { return None; }
                let cs = match &c.kind {
                    ExprKind::Var(cv) => crate::transpiler::helpers::escape_rust_keyword(cv),
                    ExprKind::Field(o, f) if matches!(&o.kind, ExprKind::Var(_)) => format!("{}.{}", self.expr(o), f),
                    _ => return None,
                };
                let i = self.expr(idx);
                Some(if self.is_dict_obj(c) {
                    if matches!(idx.kind, ExprKind::Str(_)) { format!("{cs}[{i}]") } else { format!("{cs}[&({i})]") }
                } else { format!("{cs}[({i}) as usize]") })
            }
            _ => None,
        }
    }

    /// `T(..)` of a program struct: a fresh value that still needs its actor wrapper.
    fn is_fresh_struct_ctor(&self, e: &Expr) -> bool {
        matches!(&e.kind, ExprKind::Call(c, _) if matches!(&c.kind, ExprKind::Var(n) if self.struct_names.contains(n.as_str())))
    }

    /// `let [mut T'actor] a = [T(..)]` / `{K = mut V'actor}`: wraps each fresh constructor element.
    fn actor_literal(&mut self, ty: Option<&Type>, val: &Expr) -> Option<String> {
        // `let q = coll[i]` over an `'actor` collection: a clone of the element's handle.
        if matches!(val.kind, ExprKind::Index(..)) {
            if let Some(p) = self.actor_place(val) { return Some(format!("{p}.clone()")); }
        }
        let mut t = ty?.without_mut();
        while let Type::Qualified(inner, _) = t { t = inner.without_mut(); }
        let elem = match (t, &val.kind) {
            (Type::Array(e), ExprKind::Array(_)) | (Type::Dict(_, e), ExprKind::Dict(_)) => e,
            _ => return None,
        };
        if !matches!(elem.without_mut(), Type::Qualified(_, OwnerQual::Actor)) { return None; }
        let wrap = |s: &mut Self, e: &Expr| {
            let v = s.expr(e);
            if s.is_fresh_struct_ctor(e) { format!("std::sync::Arc::new(std::sync::Mutex::new({v}))") } else { v }
        };
        match &val.kind {
            ExprKind::Array(es) if !es.is_empty() => {
                let parts: Vec<String> = es.iter().map(|e| wrap(self, e)).collect();
                Some(format!("vec![{}]", parts.join(", ")))
            }
            ExprKind::Dict(ps) if !ps.is_empty() => {
                let parts: Vec<String> = ps.iter().map(|(k, e)| { let ks = self.expr(k); let ks = if matches!(k.kind, ExprKind::Str(_)) { format!("{ks}.to_string()") } else { ks }; format!("({ks}, {})", wrap(self, e)) }).collect();
                Some(format!("std::collections::HashMap::from([{}])", parts.join(", ")))
            }
            _ => None,
        }
    }

    /// RHS of `coll[i] = v` / `coll[k] = v`: a fresh struct value stored into an `'actor`
    /// collection gets its actor wrapper.
    fn actor_store_rhs(&mut self, obj: &Expr, rhs: &Expr) -> String {
        let v = self.expr(rhs);
        let into_actor = self.is_actor_coll(obj);
        if into_actor && self.is_fresh_struct_ctor(rhs) { format!("std::sync::Arc::new(std::sync::Mutex::new({v}))") } else { v }
    }

    fn line(&mut self, s: &str) {
        let ind = "    ".repeat(self.indent);
        self.out.push_str(&ind);
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn blank(&mut self) { self.out.push('\n'); }

    #[allow(clippy::too_many_arguments)]
    fn emit_program(
        &mut self,
        program: &Program,
        kernel_names: &[String],
        kernel_touching: &std::collections::HashSet<String>,
        struct_methods: &std::collections::HashMap<String, std::collections::HashSet<String>>,
        general_code: &str,
        has_boring_main: bool,
        boring_main_throws: bool,
        top_level_kernel_touching: bool,
        needs_async_runtime: bool,
        threading: crate::transpiler::ThreadingMode,
    ) {
        self.string_rust_type = if general_code.contains("Rc<str>") {
            "std::rc::Rc<str>".into()
        } else {
            "std::sync::Arc<str>".into()
        };
        // Kernel-touching functions are emitted before `general_code` is spliced
        // into the output below, but calls in those functions may target ordinary
        // functions declared in an imported file. Make their generated signatures
        // available to `general_fn_param_types` before emitting the custom bodies,
        // so `&T` and `&mut T` arguments keep their borrow convention.
        self.general_code_text = general_code.to_string();
        self.tenv = crate::transpiler::host_types::HostTypeEnv::from_program(program);
        for item in &program.items {
            match item {
                Item::Let(s) => self.collect_fixed_binding(s),
                Item::Stmt(st) => self.collect_fixed_stmt(st),
                Item::Fn(f) => {
                    for p in &f.params { if let Some(t) = &p.ty { self.fixed_var_types.insert(p.name.clone(), t.clone()); } }
                    for st in &f.body { self.collect_fixed_stmt(st); }
                }
                _ => {}
            }
        }
        {
            let mut fn_used: Vec<String> = Vec::new();
            for item in &program.items {
                if let Item::Fn(f) = item {
                    for stmt in &f.body { crate::transpiler::helpers::collect_vars_in_stmt(stmt, &mut fn_used); }
                }
            }
            // When the host emitter owns the top level, the general pass emits no module
            // statics (top-level lets stay `main` locals), so nothing is rewritten.
            for item in program.items.iter().filter(|_| !top_level_kernel_touching) {
                if let Item::Let(l) = item {
                    if crate::transpiler::helpers::top_level_typed_array_let(l) {
                        self.global_statics.insert(l.name.clone(), false);
                    } else if l.binding.is_mutable() && fn_used.contains(&l.name)
                        && matches!(l.ty.as_ref().map(|t| t.without_mut()), Some(Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) | Type::LabeledArray(_, _) | Type::Qualified(_, _)))
                    {
                        self.global_statics.insert(l.name.clone(), true);
                    }
                }
            }
        }
        // Pass 1: struct/enum names, needed below to resolve whether a
        // `Type::Named(n)` function parameter is by-ref-worthy.
        for item in &program.items {
            match item {
                Item::Struct(s) => { self.struct_names.insert(s.name.clone()); }
                Item::Enum(e) => { self.struct_names.insert(e.name.clone()); }
                _ => {}
            }
        }
        for item in &program.items {
            if let Item::Kernel(decl) = item {
                self.kernel_decls.insert(decl.name.clone(), decl.clone());
            }
            if let Item::Struct(s) = item {
                for f in &s.fields {
                    if is_gpu_array_param(&f.ty) {
                        self.gpu_fields.insert(f.name.clone());
                    }
                    if matches!(f.ty, Type::Dict(..)) {
                        self.dict_fields.insert(f.name.clone());
                    }
                    if matches!(f.ty, Type::Str) || matches!(&f.ty, Type::Named(n) if n == "string" || n == "str") {
                        self.string_fields.insert(f.name.clone());
                    }
                }
                self.struct_field_names.insert(
                    s.name.clone(),
                    s.fields.iter().map(|f| f.name.clone()).collect(),
                );
                self.struct_method_names.insert(
                    s.name.clone(),
                    s.methods.iter().map(|m| m.name.clone()).collect(),
                );
            }
            if let Item::Fn(f) = item {
                if f.throws {
                    self.fn_throws.insert(f.name.clone());
                }
                let ref_flags: Vec<bool> = f.params.iter()
                    .map(|p| p.ty.as_ref().is_some_and(|ty| is_ref_worthy_type(ty, &self.struct_names)))
                    .collect();
                self.fn_ref_params.insert(f.name.clone(), ref_flags);
                let float_array_flags: Vec<bool> = f.params.iter()
                    .map(|p| p.ty.as_ref().is_some_and(is_float_array_param))
                    .collect();
                self.fn_float_array_params.insert(f.name.clone(), float_array_flags);
                self.fn_gpu_array_mut_params.insert(
                    f.name.clone(),
                    f.params.iter()
                        .map(|p| p.ty.as_ref().filter(|t| p.mutable && is_gpu_array_param(t)).map(elem_rust_type))
                        .collect(),
                );
                self.fn_gpu_array_params.insert(
                    f.name.clone(),
                    f.params.iter()
                        .map(|p| p.ty.as_ref().filter(|t| is_gpu_array_param(t)).map(general_host_elem_type))
                        .collect(),
                );
                if let Some(rt) = &f.return_ty {
                    if rt.gpu_resident_qual().is_some() {
                        self.fn_returns_resident.insert(f.name.clone(), rt.clone());
                    } else if let Type::Tuple(elems) = rt {
                        let flags: Vec<bool> = elems.iter()
                            .map(|t| t.gpu_resident_qual().is_some())
                            .collect();
                        if flags.iter().any(|&resident| resident) {
                            self.fn_returns_resident_tuple.insert(f.name.clone(), flags);
                        }
                    }
                }
            }
            if let Item::Enum(e) = item {
                for v in &e.variants {
                    self.variant_to_enum.insert(v.name.clone(), e.name.clone());
                }
            }
        }

        self.fn_gpu_borrow_params = crate::transpiler::compute_gpu_borrow_params(program, &self.kernel_decls);

        // Pre-pass: collect top-level scalar lets so they can be inlined inside
        // kernel new() functions (emitted before main(), where these vars live).
        for item in &program.items {
            if let Item::Let(s) = item {
                if let Some(val) = &s.value {
                    let is_scalar = crate::transpiler::helpers::is_scalar_let_value(val, s.ty.as_ref());
                    if is_scalar && !self.setup_fields.iter().any(|(n, _)| n == &s.name) {
                        let rhs = self.expr(val);
                        self.top_level_scalars.insert(s.name.clone(), rhs);
                    }
                }
            }
        }

        // Pre-pass: detect Screen before prelude so emit_prelude can add screen helpers.
        self.detect_screen(program);

        self.line("// Generated by boring build --target metal.");
        self.line(crate::transpiler::helpers::GENERATED_HOST_LINT_ALLOW);
        self.blank();
        self.emit_prelude();

        // Kernel structs (unchanged, own emission) + kernel-touching function
        // bodies (this backend's own real Metal API) -- see `metal::mod`'s doc
        // comment (mirrors `cuda::mod`'s identical architecture). A `Screen`-
        // using program keeps its ENTIRE top-level/main-building on this
        // backend's own existing (working) Screen-aware driver below, same as
        // wgpu's own `has_screen` carve-out -- the general splice only covers
        // ordinary fn/struct/enum either way. Every other item (plain
        // fn/struct/enum, non-Screen top-level stmt/let folded into
        // `boring_main`) is already rendered correctly in `general_code`.
        for item in &program.items {
            match item {
                Item::Kernel(decl) => {
                    self.blank();
                    self.emit_kernel_struct(decl);
                }
                Item::Fn(f) if kernel_touching.contains(&f.name) => {
                    self.blank();
                    if f.name == "main" {
                        let mut renamed = f.clone();
                        renamed.name = "boring_main".to_string();
                        self.emit_fn(&renamed, None);
                    } else {
                        self.emit_fn(f, None);
                    }
                }
                Item::Struct(s) => {
                    if let Some(methods) = struct_methods.get(&s.name) {
                        self.blank();
                        self.line(&format!("impl {} {{", s.name));
                        self.indent += 1;
                        for m in &s.methods {
                            if methods.contains(&m.name) {
                                self.emit_fn(m, Some(&s.name));
                            }
                        }
                        self.indent -= 1;
                        self.line("}");
                    }
                }
                _ => {}
            }
        }

        // The general pass renders every plain fn/struct/enum (a Screen program's own
        // top level stays with this driver, see `metal::mod`), so a per-frame host helper
        // called from the render loop gets the same codegen as in any other program.
        self.blank();
        self.out.push_str(general_code);
        self.blank();

        if self.screen_var.is_some() || top_level_kernel_touching || !kernel_names.is_empty() || has_boring_main || program.items.iter().any(|i| matches!(i, Item::Stmt(_) | Item::Let(_))) {
            // See `rocm::host`'s identical `needs_async_runtime` doc comment for why.
            if needs_async_runtime {
                match threading {
                    crate::transpiler::ThreadingMode::Single => self.line("#[tokio::main(flavor = \"current_thread\")]"),
                    crate::transpiler::ThreadingMode::Multi => self.line("#[tokio::main]"),
                }
                self.line("async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {");
            } else {
                self.line("fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {");
            }
            self.fn_locals.clear();
            self.indent += 1;
            if self.screen_var.is_some() || top_level_kernel_touching {
                // Bare top-level kernel construction/dispatch or a `Screen`
                // program -- this backend's own pre-splice top-level handling,
                // reinstated only for these cases (see `top_level_touches_kernel`'s
                // doc, and wgpu's own identical `has_screen` carve-out).
                let mut screen_setup_emitted = false;
                let mut setup_bound = false;
                for item in &program.items {
                    match item {
                        Item::Let(s) => {
                            if self.screen_var.as_deref() == Some(s.name.as_str()) {
                                if !screen_setup_emitted {
                                    self.emit_screen_setup();
                                    screen_setup_emitted = true;
                                }
                                continue;
                            }
                            // Built by the general pass's `__boring_screen_setup`, bound once, in order.
                            if self.setup_fields.iter().any(|(n, _)| n == &s.name) {
                                if !setup_bound {
                                    setup_bound = true;
                                    let pats: Vec<String> = self.setup_fields.iter().map(|(n, _)| {
                                        let m = program.items.iter().any(|i| matches!(i, Item::Let(l) if &l.name == n && l.binding.is_mutable()));
                                        format!("{}{n}", if m { "mut " } else { "" })
                                    }).collect();
                                    let comma = if pats.len() == 1 { "," } else { "" };
                                    self.line(&format!("let ({}{comma}) = __boring_screen_setup()?;", pats.join(", ")));
                                }
                                continue;
                            }
                            let binding = if s.binding.is_mutable() { "let mut" } else { "let" };
                            let ty_ann = s.ty.as_ref().map(|t| format!(": {}", rust_type(t))).unwrap_or_default();
                            if let Some(val) = &s.value {
                                self.track_kernel_var(&s.name, val);
                                self.track_dict_var(&s.name, s.ty.as_ref(), Some(val));
                    self.track_actor_var(&s.name, s.ty.as_ref(), Some(val));
                                self.track_string_var(&s.name, s.ty.as_ref(), Some(val));
                                let rhs = self.expr_for_type(s.ty.as_ref(), val);
                                let is_scalar = crate::transpiler::helpers::is_scalar_let_value(val, s.ty.as_ref());
                                // A mutable scalar a helper function also reads is a module `static` emitted by the
                                // general pass: `main` must go through it too, not shadow it with a local.
                                let shares_static = is_scalar && s.binding.is_mutable()
                                    && self.general_code_text.contains(&format!("static {}: std::sync::LazyLock<std::sync::Mutex<", s.name.to_uppercase()));
                                if shares_static {
                                    self.global_statics.insert(s.name.clone(), true);
                                    self.top_level_scalars.remove(&s.name);
                                    continue;
                                }
                                if is_scalar && s.binding.is_mutable() {
                                    // A rebindable scalar is a real local of `main` from here on: inlining its
                                    // initial value would hide every later write.
                                    self.top_level_scalars.remove(&s.name);
                                } else if is_scalar {
                                    self.top_level_scalars.insert(s.name.clone(), rhs.clone());
                                }
                                if !(is_scalar && crate::transpiler::helpers::is_scalar_let_value(val, None) && s.name == s.name.to_uppercase()) { self.line(&format!("{} {}{} = {};", binding, crate::transpiler::helpers::escape_rust_keyword(&s.name), ty_ann, rhs)); }
                            }
                        }
                        Item::Stmt(stmt) => self.emit_stmt(stmt),
                        _ => {}
                    }
                }
            } else if has_boring_main {
                let await_suffix = if needs_async_runtime { ".await" } else { "" };
                if boring_main_throws {
                    self.line(&format!("boring_main(){}?;", await_suffix));
                } else {
                    self.line(&format!("boring_main(){};", await_suffix));
                }
            }
            self.line("Ok(())");
            self.indent -= 1;
            self.line("}");
        }
    }

    // ── Metal prelude ──────────────────────────────────────────────────────────

    fn emit_prelude(&mut self) {
        // Needed unconditionally (not just for `Screen`/display programs):
        // `__boring_metal_flush`, below, uses `objc::msg_send!` to read the
        // real `NSError` off a failed command buffer.
        self.line("#[macro_use] extern crate objc;");
        self.line("use metal::*;");
        self.line("use std::mem;");
        self.blank();
        self.line("const BORING_MSL: &str = include_str!(\"../kernels/main.metal\");");
        self.blank();
        // Cache the compiled MSL library and each kernel's compute pipeline
        // state thread-locally. Every kernel dispatch used to construct a
        // fresh kernel struct, which used to recompile BORING_MSL from source
        // AND rebuild the pipeline state on every single call -- for a model
        // with any nontrivial number of GPU calls (e.g. once per matmul per
        // layer per token) this made shader (re)compilation the dominant
        // cost, swamping the actual GPU compute it was meant to measure.
        // Metal's own types aren't Send/Sync (ObjC-backed), so this is a
        // thread_local rather than a `static`/`OnceLock` -- fine since kernel
        // dispatch here is single-threaded.
        self.line("thread_local! {");
        self.indent += 1;
        self.line("static __BORING_METAL_DEVICE: std::cell::RefCell<Option<Device>> = std::cell::RefCell::new(None);");
        self.line("static __BORING_METAL_LIBRARY: std::cell::RefCell<Option<Library>> = std::cell::RefCell::new(None);");
        self.line("static __BORING_METAL_PIPELINES: std::cell::RefCell<std::collections::HashMap<&'static str, ComputePipelineState>> = std::cell::RefCell::new(std::collections::HashMap::new());");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("fn __boring_metal_pipeline(__device: &Device, __kernel_fn_name: &'static str) -> Result<ComputePipelineState, Box<dyn std::error::Error + Send + Sync>> {");
        self.indent += 1;
        self.line("if let Some(__p) = __BORING_METAL_PIPELINES.with(|c| c.borrow().get(__kernel_fn_name).cloned()) {");
        self.indent += 1;
        self.line("return Ok(__p);");
        self.indent -= 1;
        self.line("}");
        // A first-use pipeline compile (and the MSL library compile before it)
        // stalls the CPU for milliseconds: submit the open launch batch first
        // so the GPU keeps working through the stall instead of idling on
        // launches that are encoded but not yet committed.
        self.line("__boring_metal_commit();");
        self.line("let __library = __BORING_METAL_LIBRARY.with(|c| c.borrow().clone());");
        self.line("let __library = match __library {");
        self.indent += 1;
        self.line("Some(__l) => __l,");
        self.line("None => {");
        self.indent += 1;
        self.line("let __options = CompileOptions::new();");
        // Metal's compile options default `fastMathEnabled` to `true` (Apple's
        // own default), which permits the compiler to assume no NaN/Inf and
        // reorder/approximate transcendental functions (exp, tanh, ...) --
        // this silently produced actual NaN output from a provably finite,
        // in-range input (confirmed: GeluKernel's `tanh(58.68)` produced NaN
        // under the default with real model weights, where plain IEEE-754
        // tanh cannot). Boring's language semantics are standard predictable
        // float arithmetic, not opt-in fast-math, so turn it off.
        self.line("__options.set_fast_math_enabled(false);");
        self.line("let __l = __device.new_library_with_source(BORING_MSL, &__options)");
        self.indent += 1;
        self.line(".map_err(|e| format!(\"MSL compile error: {}\", e))?;");
        self.indent -= 1;
        self.line("__BORING_METAL_LIBRARY.with(|c| *c.borrow_mut() = Some(__l.clone()));");
        self.line("__l");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("};");
        self.line("let __func = __library.get_function(__kernel_fn_name, None)");
        self.indent += 1;
        self.line(".map_err(|e| format!(\"kernel function not found: {}\", e))?;");
        self.indent -= 1;
        self.line("let __pipeline = __device.new_compute_pipeline_state_with_function(&__func)?;");
        self.line("__BORING_METAL_PIPELINES.with(|c| c.borrow_mut().insert(__kernel_fn_name, __pipeline.clone()));");
        self.line("Ok(__pipeline)");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Cache Metal device discovery. `Device::system_default()` reaches
        // through CoreGraphics/SkyLight to WindowServer on every invocation;
        // kernel constructors and the general-pipeline compatibility helpers
        // call this on every dispatch/readback/upload. Metal handles are cheap
        // to clone (ObjC retain), but device discovery is not. Keep these
        // thread-local for the same reason as the library/pipeline caches above:
        // metal-rs's ObjC wrapper types are not Send/Sync in metal 0.29.
        self.line("fn boring_metal_device() -> Device {");
        self.indent += 1;
        self.line("__BORING_METAL_DEVICE.with(|c| {");
        self.indent += 1;
        self.line("if let Some(device) = &*c.borrow() { return device.clone(); }");
        self.line("let device = Device::system_default().expect(\"no Metal device found — macOS 10.14+ required\");");
        self.line("*c.borrow_mut() = Some(device.clone());");
        self.line("device");
        self.indent -= 1;
        self.line("})");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // GPU family tier helper (computeCapability equivalent).
        self.line("fn boring_gpu_family(device: &Device) -> Vec<isize> {");
        self.indent += 1;
        self.line("let families: &[(MTLGPUFamily, [isize; 2])] = &[");
        self.indent += 1;
        self.line("(MTLGPUFamily::Apple9, [9, 0]),");
        self.line("(MTLGPUFamily::Apple8, [8, 0]),");
        self.line("(MTLGPUFamily::Apple7, [7, 0]),");
        self.line("(MTLGPUFamily::Apple6, [6, 0]),");
        self.line("(MTLGPUFamily::Apple5, [5, 0]),");
        self.line("(MTLGPUFamily::Apple4, [4, 0]),");
        self.line("(MTLGPUFamily::Apple3, [3, 0]),");
        self.line("(MTLGPUFamily::Apple2, [2, 0]),");
        self.line("(MTLGPUFamily::Apple1, [1, 0]),");
        self.indent -= 1;
        self.line("];");
        self.line("for (family, ver) in families {");
        self.indent += 1;
        self.line("if device.supports_family(*family) { return ver.to_vec(); }");
        self.indent -= 1;
        self.line("}");
        self.line("vec![0, 0]");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Every kernel dispatch used to `commit()` + `wait_until_completed()`
        // synchronously inside its own `__boring_launch` -- for a model doing
        // many small GPU calls (once per matmul per layer per token), that
        // per-dispatch CPU-blocking wait was the dominant cost, dwarfing the
        // actual GPU compute it was meant to measure (confirmed: real wall
        // time was ~5x the combined user+sys CPU time on a real whisper-
        // boring run -- the CPU was mostly just blocked waiting). All kernel
        // structs now share ONE persistent command queue (`__boring_metal_queue`)
        // instead of each opening its own, and `__boring_launch` only commits
        // (no wait) -- Metal's default per-queue FIFO ordering plus automatic
        // buffer hazard tracking (on by default; not disabled by
        // `StorageModeShared`, an orthogonal storage-mode bit) means a LATER
        // dispatch on the same queue correctly sees an EARLIER one's writes
        // without any CPU-side wait between them. The wait is deferred to the
        // one place it's actually needed: reading a buffer's contents back to
        // the CPU (`read_<field>()`, `__boring_gpu_copy_d2h`) -- and even
        // then, waiting on only the LATEST committed buffer suffices, since
        // it cannot complete before everything queued ahead of it already has.
        self.line("thread_local! {");
        self.indent += 1;
        self.line("static __BORING_METAL_QUEUE: std::cell::RefCell<Option<CommandQueue>> = std::cell::RefCell::new(None);");
        self.line("static __BORING_METAL_PENDING: std::cell::RefCell<Option<CommandBuffer>> = std::cell::RefCell::new(None);");
        self.line("static __BORING_METAL_BATCH: std::cell::RefCell<Option<__BoringBatch>> = std::cell::RefCell::new(None);");
        self.line("static __BORING_METAL_BATCH_LIMIT: std::cell::Cell<usize> = std::cell::Cell::new(std::env::var(\"BORING_METAL_BATCH\").ok().and_then(|v| v.parse().ok()).unwrap_or(1));");
        self.line("static __BORING_METAL_INFLIGHT_LIMIT: usize = std::env::var(\"BORING_METAL_INFLIGHT\").ok().and_then(|v| v.parse().ok()).unwrap_or(64);");
        self.line("static __BORING_METAL_INFLIGHT: std::cell::RefCell<std::collections::VecDeque<(CommandBuffer, usize)>> = std::cell::RefCell::new(std::collections::VecDeque::new());");
        self.indent -= 1;
        self.line("}");
        self.blank();

        // Launch batching. Committing one command buffer per kernel launch
        // costs ~22 us of CPU time each (command buffer + encoder creation
        // and the commit itself); encoding consecutive launches into one
        // command buffer costs ~1.5 us each. So `__boring_launch` encodes
        // into the thread's open batch (one command buffer) instead, and the
        // batch is committed only when
        //   * something needs the results (`__boring_metal_flush`: host
        //     reads), or another queue consumes them (screen present), or
        //     the next launch needs a first-use pipeline compile, or
        //   * it holds `BORING_METAL_BATCH` dispatches. The default is 1 (the
        //     old one-command-buffer-per-launch behaviour): batching is
        //     opt-in because it only pays off for CPU-bound launch chains.
        //     On GPU-bound workloads (boring-llm decode) the launch cost is
        //     hidden behind kernel time, and on an idle machine the main
        //     thread's longer GPU waits let the CPU down-clock, which slowed
        //     the CPU phases between forward passes (first token ~8% later).
        // Committed batches are throttled to `BORING_METAL_INFLIGHT` launches
        // (default 64) in flight: past that, `__boring_metal_commit` waits for
        // the oldest. The old path was throttled implicitly by Metal's cap on
        // uncompleted command buffers; without a bound the CPU encodes a whole
        // forward pass ahead of the GPU and every intermediate buffer stays
        // alive at once (boring-llm's prefill peaked at 2.4 GB instead of
        // 1.7 GB).
        // The command buffer retains every buffer its encoders use until it
        // completes (Metal's default retained references), so a buffer
        // dropped on the host while its launch is still queued stays alive.
        // Per-launch scalar arguments go through `set_bytes`, copied at
        // encode time.
        self.line("struct __BoringBatch { cmd: CommandBuffer, n: usize }");
        self.blank();
        self.line("fn __boring_metal_batch_cmd<'a>(b: &'a mut Option<__BoringBatch>, queue: &CommandQueue) -> &'a mut __BoringBatch {");
        self.indent += 1;
        self.line("b.get_or_insert_with(|| __BoringBatch { cmd: queue.new_command_buffer().to_owned(), n: 0 })");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Each launch gets its own compute encoder on the batch's command
        // buffer (~1.5 us, the same as encoding every launch into one shared
        // encoder, measured in plain Metal). Not a shared encoder: a serial
        // one runs every dispatch to completion before the next starts, and a
        // concurrent one does not order dependent dispatches at all, even on
        // hazard-tracked buffers (measured on boring-llm: wrong logits, top-1
        // 92/613 instead of 594). Separate encoders keep Metal's own tracking
        // of hazards between encoders, which orders exactly the launches that
        // conflict.
        self.line("fn __boring_metal_encoder(queue: &CommandQueue) -> ComputeCommandEncoder {");
        self.indent += 1;
        self.line("__BORING_METAL_BATCH.with(|c| {");
        self.indent += 1;
        self.line("let mut g = c.borrow_mut();");
        self.line("__boring_metal_batch_cmd(&mut g, queue).cmd.new_compute_command_encoder().to_owned()");
        self.indent -= 1;
        self.line("})");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Called after each dispatch is encoded.
        self.line("fn __boring_metal_launched() {");
        self.indent += 1;
        self.line("let full = __BORING_METAL_BATCH.with(|c| {");
        self.indent += 1;
        self.line("let mut g = c.borrow_mut();");
        self.line("match g.as_mut() { Some(b) => { b.n += 1; b.n >= __BORING_METAL_BATCH_LIMIT.with(|l| l.get()) } None => false }");
        self.indent -= 1;
        self.line("});");
        self.line("if full { __boring_metal_commit(); }");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Runtime-selectable batching lets an application batch a launch-heavy
        // decode section without imposing the same policy on GPU-bound prefill.
        // Commit the current partial batch before changing its threshold so one
        // command buffer never straddles two policies.
        self.line("fn set_gpu_batch_limit(limit: isize) {");
        self.indent += 1;
        self.line("__boring_metal_commit();");
        self.line("__BORING_METAL_BATCH_LIMIT.with(|l| l.set(limit.max(1) as usize));");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Close the open batch (if any) and submit it; the result is now the
        // latest pending command buffer. Does not wait.
        self.line("fn __boring_metal_commit() {");
        self.indent += 1;
        self.line("let batch = __BORING_METAL_BATCH.with(|c| c.borrow_mut().take());");
        self.line("if let Some(b) = batch {");
        self.indent += 1;
        self.line("b.cmd.commit();");
        self.line("let limit = __BORING_METAL_INFLIGHT_LIMIT.with(|l| *l);");
        self.line("__BORING_METAL_INFLIGHT.with(|q| {");
        self.indent += 1;
        self.line("let mut q = q.borrow_mut();");
        self.line("q.push_back((b.cmd.clone(), b.n));");
        self.line("while q.front().map_or(false, |(c, _)| matches!(c.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)) { q.pop_front(); }");
        self.line("while q.len() > 1 && q.iter().map(|(_, n)| *n).sum::<usize>() > limit { if let Some((c, _)) = q.pop_front() { c.wait_until_completed(); } }");
        self.indent -= 1;
        self.line("});");
        self.line("__BORING_METAL_PENDING.with(|c| *c.borrow_mut() = Some(b.cmd));");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("fn __boring_metal_queue(__device: &Device) -> CommandQueue {");
        self.indent += 1;
        self.line("__BORING_METAL_QUEUE.with(|c| {");
        self.indent += 1;
        self.line("if let Some(q) = &*c.borrow() { return q.clone(); }");
        self.line("let q = __device.new_command_queue();");
        self.line("*c.borrow_mut() = Some(q.clone());");
        self.line("q");
        self.indent -= 1;
        self.line("})");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // `wait_until_completed` alone never surfaced a GPU-side failure
        // (invalid threadgroup size rejected asynchronously, an out-of-bounds
        // buffer access, device removal, ...) -- the command buffer just
        // finished with `status() == Error` and nobody looked. Checking status
        // here (the one place every deferred dispatch's completion is
        // actually observed) is what turns that into a real, catchable error
        // instead of silent wrong behavior.
        self.line("fn __boring_metal_flush() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {");
        self.indent += 1;
        self.line("__boring_metal_commit();");
        self.line("__BORING_METAL_PENDING.with(|c| {");
        self.indent += 1;
        self.line("if let Some(buf) = c.borrow_mut().take() {");
        self.indent += 1;
        self.line("buf.wait_until_completed();");
        self.line("__BORING_METAL_INFLIGHT.with(|q| q.borrow_mut().clear());");
        self.line("if buf.status() == MTLCommandBufferStatus::Error {");
        self.indent += 1;
        // `CommandBufferRef` doesn't expose a safe `.error()` getter (checked
        // against the real `metal` 0.29 crate source -- no such method
        // exists anywhere in it), so `status() == Error` used to be all we
        // could report: `{:?}` on the status enum just prints the literal
        // word "Error", with no indication of *why*. `CommandBufferRef`
        // already implements `objc::Message` (the crate's own generated
        // `Debug` impl relies on this same fact to call `debugDescription`),
        // so the real `NSError` and its `code` are one `msg_send![...,
        // error]` away -- matching Apple's own `MTLCommandBufferError` codes.
        self.line("let __err_code: i64 = unsafe {");
        self.indent += 1;
        self.line("let buf_ref: &CommandBufferRef = &buf;");
        self.line("let err_obj: *mut objc::runtime::Object = objc::msg_send![buf_ref, error];");
        self.line("if err_obj.is_null() { -1 } else { objc::msg_send![err_obj, code] }");
        self.indent -= 1;
        self.line("};");
        self.line("let __err_desc = match __err_code {");
        self.indent += 1;
        self.line("1  => \"internal error\",");
        self.line("2  => \"timed out\",");
        self.line("3  => \"page fault (illegal memory access)\",");
        self.line("4  => \"blacklisted\",");
        self.line("7  => \"not permitted\",");
        self.line("8  => \"out of memory\",");
        self.line("9  => \"invalid resource\",");
        self.line("10 => \"memoryless resource\",");
        self.line("11 => \"device removed\",");
        self.line("_  => \"unknown Metal command buffer error\",");
        self.indent -= 1;
        self.line("};");
        self.line("return Err(format!(\"Metal command buffer failed: {} (MTLCommandBufferError code {})\", __err_desc, __err_code).into());");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("Ok(())");
        self.indent -= 1;
        self.line("})");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // KernelHandle — `.wait()`/`.done()` don't themselves force a GPU
        // sync; any real data read goes through `read_<field>()`/
        // `__boring_gpu_copy_d2h`, which already flush (see above).
        self.line("#[must_use = \"a KernelHandle must be waited on (.wait/.inner) or the launch may not be synchronized\"]");
        self.line("struct KernelHandle<T> { inner: T }");
        self.line("impl<T> KernelHandle<T> {");
        self.indent += 1;
        self.line("fn wait(self) -> T { self.inner }");
        self.line("fn done(&self) -> bool { true }");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Boring built-in Dimension type used by 2-D kernels.
        self.line(crate::transpiler::helpers::DIMENSION_STRUCT_RUST);
        self.blank();
        // The general (std/wgpu-shared) transpiler pipeline's own pre-pass marks any
        // function whose declared return type is `'kernel'unified`/`'kernel'global`-qualified
        // as "GPU-resident-returning" and renders every CALLER of it (in the general-
        // pipeline-spliced "plain" code this backend embeds -- see `metal::mod`'s doc
        // comment) to expect a `BoringKernelArg<T>` value back, unconditionally.
        // Unlike CUDA (where a genuine device-to-device buffer handoff is the only way
        // to avoid a real `cudaMemcpy`), Metal's buffers use `StorageModeShared` --
        // real, unified CPU/GPU memory -- so `Resident` here holds a real `metal::Buffer`
        // handle (cheaply `Clone`-able: an ObjC retain, not a data copy -- see
        // `foreign_obj_type!` in the `metal` crate) instead of `wgpu::host`'s
        // `Arc<wgpu::Buffer>` convention. `emit_fn`'s tail-expression codegen
        // constructs this variant directly from a kernel struct's own output buffer
        // when the tail expression is a bare `k.field` read, skipping the
        // read-to-Vec-then-reupload round trip a chained GPU call used to always pay.
        self.line("#[allow(dead_code)]");
        self.line("pub enum BoringKernelArg<T> {");
        self.indent += 1;
        self.line("Resident(Buffer, usize),");
        self.line("Host(Vec<T>),");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("impl<T: std::fmt::Debug> std::fmt::Debug for BoringKernelArg<T> {");
        self.indent += 1;
        self.line("fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { match self { BoringKernelArg::Resident(_, n) => f.debug_tuple(\"Resident\").field(n).finish(), BoringKernelArg::Host(v) => f.debug_tuple(\"Host\").field(v).finish() } }");
        self.indent -= 1;
        self.line("}");
        self.line("impl<T: PartialEq> PartialEq for BoringKernelArg<T> {");
        self.indent += 1;
        self.line("fn eq(&self, other: &Self) -> bool { match (self, other) { (BoringKernelArg::Resident(a, an), BoringKernelArg::Resident(b, bn)) => std::ptr::eq(&**a, &**b) && an == bn, (BoringKernelArg::Host(a), BoringKernelArg::Host(b)) => a == b, _ => false } }");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("#[allow(dead_code)]");
        self.line("impl<T: Clone> Clone for BoringKernelArg<T> {");
        self.indent += 1;
        self.line("fn clone(&self) -> Self {");
        self.indent += 1;
        self.line("match self {");
        self.indent += 1;
        self.line("BoringKernelArg::Resident(b, n) => BoringKernelArg::Resident(b.clone(), *n),");
        self.line("BoringKernelArg::Host(v) => BoringKernelArg::Host(v.clone()),");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("#[allow(dead_code)]");
        self.line("impl<T> BoringKernelArg<T> {");
        self.indent += 1;
        self.line("fn len(&self) -> usize {");
        self.indent += 1;
        self.line("match self { BoringKernelArg::Resident(_, len) => *len, BoringKernelArg::Host(v) => v.len() }");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // Element access for a local that stays in the `Host` variant for its whole
        // lifetime in host code (e.g. element-by-element initialisation of a `'kernel'unified`
        // local before its first kernel dispatch) — a plain `a[i]`/`a[i] = v` on the variable
        // itself, not through a `with` block. A `Resident` buffer has no host-side slice to
        // borrow from, so indexing it directly panics -- `with` is the only sanctioned way to
        // read/write a buffer that may already be GPU-resident.
        self.line("#[allow(dead_code)]");
        self.line("impl<T> std::ops::Index<usize> for BoringKernelArg<T> {");
        self.indent += 1;
        self.line("type Output = T;");
        self.line("fn index(&self, i: usize) -> &T {");
        self.indent += 1;
        self.line("match self { BoringKernelArg::Resident(..) => panic!(\"BoringKernelArg: cannot index a GPU-resident buffer directly; use `with` instead\"), BoringKernelArg::Host(v) => &v[i] }");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("#[allow(dead_code)]");
        self.line("impl<T> std::ops::IndexMut<usize> for BoringKernelArg<T> {");
        self.indent += 1;
        self.line("fn index_mut(&mut self, i: usize) -> &mut T {");
        self.indent += 1;
        self.line("match self { BoringKernelArg::Resident(..) => panic!(\"BoringKernelArg: cannot index a GPU-resident buffer directly; use `with` instead\"), BoringKernelArg::Host(v) => &mut v[i] }");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("#[allow(dead_code)] fn __boring_gpu_device() -> Device { boring_metal_device() }");
        self.line("#[allow(dead_code)] fn __boring_gpu_queue() -> Device { boring_metal_device() }");
        self.line("#[allow(dead_code)] fn __boring_last_choice(_kernel: &str) -> std::sync::Arc<str> { \"metal\".into() }");
        self.out.push_str(&crate::transpiler::unified::single_backends_fn_with(
            "metal", "gpu",
            "if __d.has_unified_memory() { \"integrated\" } else { \"discrete\" }",
            "let __d = boring_metal_device(); let __low = __d.name().to_lowercase(); let __vendor = if __low.contains(\"amd\") || __low.contains(\"radeon\") { \"amd\" } else if __low.contains(\"intel\") { \"intel\" } else { \"apple\" }; ",
            crate::transpiler::unified::SingleBackendCaps {
                device: "__d.name()",
                vendor: "__vendor",
                total_mem: "__d.recommended_max_working_set_size() as isize",
                warp_size: "32",
                simd_lanes: "0",
                simd_isa: "\"\"",
                cpu_threads: "0",
                max_threads: "__d.max_threads_per_threadgroup().width as isize",
                max_shared_mem: "__d.max_threadgroup_memory_length() as isize",
                compute_units: "0",
                compute_capability_major: "0",
                compute_capability_minor: "0",
                has_f16: "true",
                has_f64: "false",
                has_i64: "true",
                has_subgroups: "true",
                has_unified_memory: "__d.has_unified_memory()",
            },
        ));
        self.line("#[allow(dead_code)]");
        self.line("fn __boring_gpu_copy_d2h<T: Copy>(_device: &Device, _queue: &Device, buf: &Buffer) -> Vec<T> {");
        self.indent += 1;
        // `__boring_launch` no longer waits synchronously (see the prelude's
        // `__boring_metal_flush` doc) -- flush here before reading, exactly
        // like `read_<field>()`. `.expect()`, not `?`, matching `cuda::host`'s
        // own identical (non-`Result`) signature for this same interprocedural-
        // materialization helper -- unlike `read_<field>()`, propagating a real
        // error here would require threading `Result` through every kernel-
        // touching function that calls another one returning a GPU-resident
        // value, not just this file's own always-`Result` `main()`.
        self.line("__boring_metal_flush().expect(\"metal: GPU dispatch failed before D2H copy\");");
        self.line("let n = buf.length() as usize / mem::size_of::<T>();");
        self.line("let ptr = buf.contents() as *const T;");
        self.line("unsafe { std::slice::from_raw_parts(ptr, n).to_vec() }");
        self.indent -= 1;
        self.line("}");
        self.line("#[allow(dead_code)]");
        self.line("fn __boring_gpu_copy_h2d<T>(_device: &Device, _queue: &Device, _src: &[u8], _dst: &Buffer) {");
        self.indent += 1;
        self.line("unreachable!(\"metal backend never constructs a host-to-device upload through this path -- kernel-constructor call sites upload directly\")");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // A real device-to-device copy: allocate a fresh buffer and enqueue a
        // Metal blit, NOT `Buffer::clone()` -- confirmed against the real `metal` crate
        // source that `Clone` on an ObjC wrapper type (`foreign_type!`'s
        // generated impl) is just an ObjC `retain` (reference-count bump), not a
        // content copy. Using `.clone()` here meant two kernel structs silently
        // shared the exact same underlying `MTLBuffer` -- if the source kernel
        // was ever dispatched again afterward, the "copy"'s contents changed
        // too, with no compile error and no warning (unlike cuda::host's
        // equivalent bug, a real E0382 the compiler catches). The blit is
        // submitted on the backend's shared queue, so FIFO command-
        // buffer ordering makes it wait for preceding kernel writes without a
        // CPU-side flush or host memcpy.  It is encoded into the open batch, so
        // a later readback (which commits the batch) also waits for the copy.
        self.line("fn __boring_metal_buffer_copy(dev: &Device, buf: &Buffer) -> Result<Buffer, Box<dyn std::error::Error + Send + Sync>> {");
        self.indent += 1;
        self.line("let len = buf.length();");
        self.line("let new_buf = dev.new_buffer(len, MTLResourceOptions::StorageModeShared);");
        self.line("let queue = __boring_metal_queue(dev);");
        // The blit joins the open batch's command buffer, so it stays ordered
        // after the launches encoded before it (Metal tracks the hazard
        // between encoders).
        self.line("__BORING_METAL_BATCH.with(|c| {");
        self.indent += 1;
        self.line("let mut g = c.borrow_mut();");
        self.line("let b = __boring_metal_batch_cmd(&mut g, &queue);");
        self.line("let blit = b.cmd.new_blit_command_encoder();");
        self.line("blit.copy_from_buffer(buf, 0, &new_buf, 0, len);");
        self.line("blit.end_encoding();");
        self.indent -= 1;
        self.line("});");
        self.line("__boring_metal_launched();");
        self.line("Ok(new_buf)");
        self.indent -= 1;
        self.line("}");
        self.blank();
        if self.screen_var.is_some() {
            self.emit_screen_prelude();
        }
    }

    // ── Screen / display support ───────────────────────────────────────────────

    fn detect_screen(&mut self, program: &Program) {
        for item in &program.items {
            if let Item::Let(s) = item {
                if let Some(val) = &s.value {
                    if let ExprKind::Call(callee, args) = &val.kind {
                        if let ExprKind::Var(name) = &callee.kind {
                            if name == "Screen" {
                                let (w, h) = args.first()
                                    .map(|a| {
                                        if let ExprKind::Call(c2, a2) = &a.value.kind {
                                            if let ExprKind::Var(n) = &c2.kind {
                                                if n == "Dimension" {
                                                    let w = a2.first().map(|x| self.expr(&x.value)).unwrap_or_else(|| "800".into());
                                                    let h = a2.get(1).map(|x| self.expr(&x.value)).unwrap_or_else(|| "600".into());
                                                    return (w, h);
                                                }
                                            }
                                        }
                                        ("800".into(), "600".into())
                                    })
                                    .unwrap_or_else(|| ("800".into(), "600".into()));
                                let title_expr = args.iter()
                                    .find(|a| a.label.as_deref() == Some("title"))
                                    .or_else(|| args.get(1))
                                    .map(|a| self.expr(&a.value))
                                    .unwrap_or_else(|| "\"Boring\"".into());
                                let title_str = if title_expr.starts_with('"') && title_expr.ends_with('"') {
                                    title_expr[1..title_expr.len()-1].to_string()
                                } else {
                                    "Boring".to_string()
                                };
                                self.screen_var = Some(s.name.clone());
                                self.screen_width_expr = w;
                                self.screen_height_expr = h;
                                self.screen_title = title_str;
                                self.screen_on_demand = args.iter().any(|a| a.label.as_deref() == Some("redraw")
                                    && matches!(&a.value.kind, ExprKind::Str(v) if v == "demand"));
                                return;
                            }
                        }
                    }
                }
            }
        }
    }

    fn emit_screen_prelude(&mut self) {
        // `#[macro_use] extern crate objc;` now lives in `emit_prelude` (always
        // emitted, not just here) -- see its own comment.
        self.blank();
        // Whole-array upload used by `k.field = <host array>` in the render loop.
        self.line("fn boring_screen_upload<T: Copy>(dev: &Device, data: &[T]) -> Buffer {");
        self.indent += 1;
        self.line("let bytes = (data.len() * std::mem::size_of::<T>()) as u64;");
        self.line("if bytes == 0 { return dev.new_buffer(4, MTLResourceOptions::StorageModeShared); }");
        self.line("dev.new_buffer_with_data(data.as_ptr() as *const _, bytes, MTLResourceOptions::StorageModeShared)");
        self.indent -= 1;
        self.line("}");
        self.blank();
        self.line("fn boring_screen_present(");
        self.indent += 1;
        self.line("layer: &metal::MetalLayer,");
        self.line("queue: &metal::CommandQueue,");
        self.line("src: &metal::Buffer,");
        self.line("width: u64,");
        self.line("height: u64,");
        self.indent -= 1;
        self.line(") {");
        self.indent += 1;
        // The pixels may be written by launches still sitting in the open
        // batch; submit them before this (separate-queue) present.
        self.line("__boring_metal_commit();");
        // The drawable always matches the presented buffer (it changes when the program reallocates
        // its kernel after a window resize).
        self.line("let cur = layer.drawable_size();");
        self.line("if cur.width as u64 != width || cur.height as u64 != height {");
        self.line("    layer.set_drawable_size(core_graphics::geometry::CGSize::new(width as f64, height as f64));");
        self.line("}");
        self.line("let drawable = match layer.next_drawable() { Some(d) => d, None => return };");
        self.line("let cmd_buf = queue.new_command_buffer();");
        self.line("let blit = cmd_buf.new_blit_command_encoder();");
        self.line("blit.copy_from_buffer_to_texture(");
        self.indent += 1;
        self.line("src, 0, width * 4, width * height * 4,");
        self.line("metal::MTLSize { width, height, depth: 1 },");
        self.line("drawable.texture(), 0, 0,");
        self.line("metal::MTLOrigin { x: 0, y: 0, z: 0 },");
        self.line("metal::MTLBlitOption::empty(),");
        self.indent -= 1;
        self.line(");");
        self.line("blit.end_encoding();");
        self.line("cmd_buf.present_drawable(&drawable);");
        self.line("cmd_buf.commit();");
        self.line("cmd_buf.wait_until_completed();");
        self.indent -= 1;
        self.line("}");
        self.blank();
        for chunk in [crate::transpiler::screen_input::INPUT_RUNTIME, crate::transpiler::screen_input::KEY_NAMES_WINIT_028] {
            for l in chunk.lines() { self.line(l); }
        }
        self.line("fn boring_key_str(key: winit::event::VirtualKeyCode) -> String { __boring_vk_name(key) }");
    }

    fn emit_screen_setup(&mut self) {
        let w = self.screen_width_expr.clone();
        let h = self.screen_height_expr.clone();
        let title = self.screen_title.clone();
        self.line("use winit::platform::run_return::EventLoopExtRunReturn;");
        self.line("let mut boring_event_loop = winit::event_loop::EventLoop::new();");
        self.line("let boring_window = winit::window::WindowBuilder::new()");
        self.indent += 1;
        self.line(&format!(".with_title(\"{}\")", title));
        self.line(&format!(".with_inner_size(winit::dpi::LogicalSize::new({w} as u32, {h} as u32))"));
        self.line(".build(&boring_event_loop)?;");
        self.indent -= 1;
        self.line("let boring_device = boring_metal_device();");
        self.line("let boring_layer = metal::MetalLayer::new();");
        self.line("boring_layer.set_device(&boring_device);");
        self.line("boring_layer.set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);");
        self.line("boring_layer.set_framebuffer_only(false);");
        self.line(&format!("boring_layer.set_drawable_size(core_graphics::geometry::CGSize::new({w} as f64, {h} as f64));"));
        self.line("unsafe {");
        self.indent += 1;
        self.line("use winit::platform::macos::WindowExtMacOS;");
        self.line("use objc::runtime::*;");
        self.line("let ns_view = boring_window.ns_view() as *mut Object;");
        self.line("let () = objc::msg_send![ns_view, setLayer: boring_layer.as_ref()];");
        self.line("let () = objc::msg_send![ns_view, setWantsLayer: YES];");
        self.indent -= 1;
        self.line("}");
        self.line("let boring_queue = boring_device.new_command_queue();");
        self.line("let mut boring_frame: isize = 0;");
        // On-demand redraw (`Screen(..., redraw = \"demand\")`): the loop body runs only while
        // this is set -- initially, on input/resize events, and after `screen.requestRedraw()`.
        self.line("let mut boring_dirty = true;");
        self.line("let boring_start = std::time::Instant::now();");
        self.line("let mut boring_keys: std::collections::HashSet<String> = Default::default();");
        self.line(&format!("let mut boring_screen_width: isize = {w};"));
        self.line(&format!("let mut boring_screen_height: isize = {h};"));
        self.line("let mut boring_screen_resized = false;");
        self.line("let mut boring_screen_closed = false;");
        // Edge-triggered `screen.key_pressed()` set (cleared after each frame body) and
        // `screen.mouse` state, in pixel-buffer coordinates.
        self.line("let mut boring_keys_pressed: std::collections::HashSet<String> = Default::default();");
        self.line("let mut boring_mouse_x: isize = 0;");
        self.line("let mut boring_mouse_y: isize = 0;");
        self.line("let mut boring_mouse_left = false;");
        self.line("let mut boring_mouse_right = false;");
        self.line("let mut boring_mouse_middle = false;");
        self.line(&format!("let mut boring_buf_w: f64 = {w} as f64;"));
        self.line(&format!("let mut boring_buf_h: f64 = {h} as f64;"));
        // Shared input state (typed text, IME, modifiers, wheel, focus, key/button edges).
        self.line("let mut boring_input = __BoringInput::new();");
        self.line("boring_window.set_ime_allowed(true);");
    }

    fn emit_render_loop(&mut self, loop_body: &[Stmt]) {
        self.line("boring_event_loop.run_return(|__boring_event, _, __boring_cf| {");
        self.indent += 1;
        let on_demand = self.screen_on_demand;
        self.line(if on_demand {
            "*__boring_cf = winit::event_loop::ControlFlow::Wait;"
        } else {
            "*__boring_cf = winit::event_loop::ControlFlow::Poll;"
        });
        self.line("boring_screen_resized = false;");
        if on_demand {
            self.line(&format!("if matches!(__boring_event, winit::event::Event::WindowEvent {{ event: winit::event::WindowEvent::KeyboardInput {{ .. }} | winit::event::WindowEvent::CursorMoved {{ .. }} | winit::event::WindowEvent::MouseInput {{ .. }} | winit::event::WindowEvent::Resized(_) | {}, .. }}) {{ boring_dirty = true; }}", crate::transpiler::screen_input::WINIT028_INVALIDATING));
        }
        self.line("match __boring_event {");
        self.indent += 1;
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::CloseRequested, .. } => {");
        self.indent += 1;
        self.line("boring_screen_closed = true;");
        self.line("*__boring_cf = winit::event_loop::ControlFlow::Exit;");
        self.indent -= 1;
        self.line("}");
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::Resized(__boring_size), .. } => {");
        self.indent += 1;
        self.line("boring_screen_width = __boring_size.width as isize;");
        self.line("boring_screen_height = __boring_size.height as isize;");
        self.line("boring_screen_resized = true;");
        // Don't resize the drawable — it stays fixed at the surface buffer dimensions.
        self.indent -= 1;
        self.line("}");
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::KeyboardInput { input: __boring_ki, .. }, .. } => {");
        self.indent += 1;
        self.line("if let Some(__boring_key) = __boring_ki.virtual_keycode {");
        self.indent += 1;
        self.line("let __boring_ks = boring_key_str(__boring_key);");
        self.line("match __boring_ki.state {");
        self.indent += 1;
        self.line("winit::event::ElementState::Pressed  => { boring_input.key_down(&__boring_ks); if boring_keys.insert(__boring_ks.clone()) { boring_keys_pressed.insert(__boring_ks); } }");
        self.line("winit::event::ElementState::Released => { boring_input.key_up(&__boring_ks); boring_keys.remove(&__boring_ks); }");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::CursorMoved { position: __boring_pos, .. }, .. } => {");
        self.indent += 1;
        // Physical window pixels -> pixel-buffer coordinates (the window may be HiDPI-scaled or resized).
        self.line("let __boring_ws = boring_window.inner_size();");
        self.line("boring_mouse_x = (__boring_pos.x * boring_buf_w / (__boring_ws.width.max(1) as f64)).floor() as isize;");
        self.line("boring_mouse_y = (__boring_pos.y * boring_buf_h / (__boring_ws.height.max(1) as f64)).floor() as isize;");
        self.indent -= 1;
        self.line("}");
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::MouseInput { state: __boring_ms, button: __boring_mb, .. }, .. } => {");
        self.indent += 1;
        self.line("let __boring_down = __boring_ms == winit::event::ElementState::Pressed;");
        self.line(&crate::transpiler::screen_input::mouse_button_feed("boring_input", "__boring_mb", "__boring_down"));
        self.line("match __boring_mb {");
        self.indent += 1;
        self.line("winit::event::MouseButton::Left => boring_mouse_left = __boring_down,");
        self.line("winit::event::MouseButton::Right => boring_mouse_right = __boring_down,");
        self.line("winit::event::MouseButton::Middle => boring_mouse_middle = __boring_down,");
        self.line("_ => {}");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        // Touch: window pixels -> pixel-buffer coordinates, same scaling as the cursor.
        self.line("winit::event::Event::WindowEvent { event: winit::event::WindowEvent::Touch(__boring_t), .. } => {");
        self.indent += 1;
        self.line("let __boring_ws = boring_window.inner_size();");
        for l in crate::transpiler::screen_input::touch_arm_body("boring_input",
            "__boring_t.location.x * boring_buf_w / (__boring_ws.width.max(1) as f64)",
            "__boring_t.location.y * boring_buf_h / (__boring_ws.height.max(1) as f64)") { self.line(&l); }
        self.indent -= 1;
        self.line("}");
        for (__pat, __body) in crate::transpiler::screen_input::winit028_arms("boring_input") {
            self.line(&format!("winit::event::Event::WindowEvent {{ event: {__pat}, .. }} => {{"));
            self.indent += 1;
            for l in &__body { self.line(l); }
            self.indent -= 1;
            self.line("}");
        }
        self.line("winit::event::Event::MainEventsCleared => {");
        self.indent += 1;
        if on_demand {
            self.line("if !boring_dirty { return; }");
            self.line("boring_dirty = false;");
        }
        self.in_render_loop = true;
        let stmts: Vec<Stmt> = loop_body.to_vec();
        for stmt in &stmts {
            self.emit_render_loop_stmt(stmt);
        }
        self.in_render_loop = false;
        self.line("boring_keys_pressed.clear();");
        self.line("boring_input.end_frame();");
        self.line("boring_frame += 1;");
        if on_demand {
            // `screen.requestRedraw()` in the body: spin one more iteration without an event.
            self.line("if boring_dirty { *__boring_cf = winit::event_loop::ControlFlow::Poll; }");
        }
        self.indent -= 1;
        self.line("}");
        self.line("_ => {}");
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("});");
    }

    fn emit_render_loop_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Break(_, _) => {
                self.line("*__boring_cf = winit::event_loop::ControlFlow::Exit;");
                self.line("return;");
            }
            Stmt::Expr(e) => {
                // screen.present(pixels) special case
                if let ExprKind::MethodCall(obj, method, args) = &e.kind {
                    let screen_var = self.screen_var.clone();
                    if let ExprKind::Var(v) = &obj.kind {
                        if Some(v.as_str()) == screen_var.as_deref() && method == "present" {
                            if let Some(pixels_arg) = args.first() {
                                let pixels_ref = self.emit_pixels_ref(&pixels_arg.value);
                                // Use surface's own Dimension for blit, not window size.
                                let (w_expr, h_expr) = if let ExprKind::Field(pobj, pfield) = &pixels_arg.value.kind {
                                    if let ExprKind::Var(kvar) = &pobj.kind {
                                        let dim_field = self.kernel_decls.values()
                                            .find(|kd| kd.fields.iter().any(|f| &f.name == pfield && matches!(f.qual, GpuQual::Surface)))
                                            .and_then(|kd| kd.fields.iter().find(|f| matches!(&f.ty, Type::Named(n) if n == "Dimension")))
                                            .map(|f| f.name.clone());
                                        if let Some(df) = dim_field {
                                            (format!("{}.{}.width as u64", kvar, df),
                                             format!("{}.{}.height as u64", kvar, df))
                                        } else {
                                            ("boring_screen_width as u64".into(), "boring_screen_height as u64".into())
                                        }
                                    } else {
                                        ("boring_screen_width as u64".into(), "boring_screen_height as u64".into())
                                    }
                                } else {
                                    ("boring_screen_width as u64".into(), "boring_screen_height as u64".into())
                                };
                                self.line(&format!(
                                    "boring_screen_present(&boring_layer, &boring_queue, {pixels_ref}, {w_expr}, {h_expr});"
                                ));
                                // Mouse coordinates are pixel-buffer coordinates: follow a reallocated buffer.
                                self.line(&format!("boring_buf_w = ({w_expr}) as f64;"));
                                self.line(&format!("boring_buf_h = ({h_expr}) as f64;"));
                                return;
                            }
                        }
                    }
                }
                if let ExprKind::MethodCall(obj, method, margs) = &e.kind {
                    // `screen.setImeArea(x, y, w, h)`: where the input method may put its candidate
                    // window (buffer coordinates, scaled like the mouse; winit 0.28 only takes a point: just below the area).
                    if method == "setImeArea" && margs.len() == 4
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        let x = self.expr(&margs[0].value);
                        let y = format!("({}) + ({})", self.expr(&margs[1].value), self.expr(&margs[3].value));
                        self.line("let __boring_ws = boring_window.inner_size();");
                        self.line(&format!("boring_window.set_ime_position(winit::dpi::PhysicalPosition::new(({x}) as f64 * (__boring_ws.width.max(1) as f64) / boring_buf_w, ({y}) as f64 * (__boring_ws.height.max(1) as f64) / boring_buf_h));"));
                        return;
                    }
                    if method == "setClipboard"
                        && margs.len() == 1
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        let s = self.expr(&margs[0].value);
                        self.line(&crate::transpiler::screen_input::set_clipboard_stmt(&s));
                        return;
                    }
                    // `screen.setImeAllowed(on)`: whether the window takes input-method events. This host's window is a desktop one whose
                    // input method is always on (the soft keyboard of a phone belongs to the wgpu host), so the call is accepted and ignored.
                    if method == "setImeAllowed"
                        && margs.len() == 1
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        let on = self.expr(&margs[0].value);
                        self.line(&format!("let _ = {on};"));
                        return;
                    }
                    // `screen.requestRedrawAfter(ms)`: this host spins one frame per iteration while dirty, so a delayed
                    // redraw is simply "redraw soon" (earlier than asked is allowed, never later). `screen.wake()` (another thread
                    // waking the loop) is accepted and ignored: this loop never sleeps.
                    if method == "requestRedrawAfter"
                        && margs.len() == 1
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        let ms = self.expr(&margs[0].value);
                        self.line(&format!("let _ = {ms};"));
                        self.line("boring_dirty = true;");
                        return;
                    }
                    if method == "wake"
                        && margs.is_empty()
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        return;
                    }
                    if method == "requestRedraw"
                        && margs.is_empty()
                        && matches!(&obj.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    {
                        self.line("boring_dirty = true;");
                        return;
                    }
                }
                if let ExprKind::Assign(lhs, rhs) = &e.kind {
                    if let Some(upload) = self.try_emit_array_field_upload(lhs, rhs) {
                        self.line(&upload);
                        return;
                    }
                    let l = self.emit_assign_target(lhs);
                    let r = self.emit_assign_rhs(lhs, rhs);
                    self.line(&format!("{l} = {r};"));
                } else if let Some(launch) = self.try_emit_kernel_launch_call(e) {
                    self.line(&format!("{launch};"));
                } else {
                    let s = self.expr(e);
                    self.line(&format!("{s};"));
                }
            }
            // `for k in screen.key_events:` / `key_up_events`: the frame's key events in order.
            Stmt::For(fs) if fs.vars.len() == 1 && matches!(&fs.iterable.kind, ExprKind::Field(o, m)
                if matches!(&o.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref())
                    && crate::transpiler::screen_input::event_list_field(m).is_some()) =>
            {
                let ExprKind::Field(_, m) = &fs.iterable.kind else { unreachable!() };
                let field = crate::transpiler::screen_input::event_list_field(m).unwrap();
                self.line(&format!("for {} in boring_input.{field}.clone() {{", fs.vars[0]));
                self.indent += 1;
                self.event_vars.push(fs.vars[0].clone());
                let body_clone: Vec<Stmt> = fs.body.to_vec();
                for s in &body_clone { self.emit_render_loop_stmt(s); }
                self.event_vars.pop();
                self.indent -= 1;
                self.line("}");
            }
            Stmt::If(i) => {
                for (idx, (cond, body)) in i.branches.iter().enumerate() {
                    let c = self.expr(cond);
                    if idx == 0 { self.line(&format!("if {c} {{")); }
                    else { self.line(&format!("}} else if {c} {{")); }
                    self.indent += 1;
                    let body_clone: Vec<Stmt> = body.to_vec();
                    for s in &body_clone { self.emit_render_loop_stmt(s); }
                    self.indent -= 1;
                }
                if let Some(else_body) = &i.else_body {
                    self.line("} else {");
                    self.indent += 1;
                    let else_clone: Vec<Stmt> = else_body.to_vec();
                    for s in &else_clone { self.emit_render_loop_stmt(s); }
                    self.indent -= 1;
                }
                self.line("}");
            }
            other => self.emit_stmt(other),
        }
    }

    /// `k.colors = <host array>` inside the render loop: upload the whole array into a
    /// fresh `MTLBuffer` of exactly its length and swap it in (the kernel struct binds
    /// buffers per launch, so a different size needs no further bookkeeping). A kernel
    /// field on the right (`a.x = b.y`, the zero-copy buffer handoff) is not an upload.
    fn try_emit_array_field_upload(&mut self, lhs: &Expr, rhs: &Expr) -> Option<String> {
        let ExprKind::Field(obj, field) = &lhs.kind else { return None };
        let ExprKind::Var(var) = &obj.kind else { return None };
        if self.is_kernel_field_ref(rhs) { return None; }
        let kernel_type = self.var_kernel_type.get(var.as_str())?;
        let decl = self.kernel_decls.get(kernel_type)?;
        let kf = decl.fields.iter().find(|f| f.name == *field)?;
        if !matches!(kf.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified) {
            return None;
        }
        if !matches!(&kf.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) {
            return None;
        }
        let device_ty = elem_rust_type(&kf.ty);
        let value = self.expr(rhs);
        Some(format!(
            "{var}.{field} = {{ let __v = &({value}); boring_screen_upload(&{var}.__device, &__v.iter().map(|&x| x as {device_ty}).collect::<Vec<{device_ty}>>()) }};"
        ))
    }

    /// Renders an assignment *target* (LHS) as a plain Rust place expression —
    /// `obj.field`, recursing into `(a, b) = (b, a)`-style tuple targets — rather
    /// than going through `self.expr()`, which for a kernel-struct field access
    /// (`step.cells_in`) instead emits the *read* path (`step.read_cells_in()?`,
    /// via `try_gpu_field_read`) unconditionally, with no awareness of whether
    /// the caller wants to read or write it. That miscompiled every direct
    /// assignment to (or tuple-swap of) a kernel field — `render.cells =
    /// step.cells_in` became `render.read_cells()? = step.read_cells_in()?;`
    /// (E0070, can't assign to a call result; E0277, `?` outside a
    /// Result/Option-returning fn) — confirmed via examples/game_of_life.br's
    /// ping-pong buffer swap (`step.cells_in, step.cells_out = step.cells_out,
    /// step.cells_in`) and its `render.cells = step.cells_in` handoff, both
    /// inside the `boring_event_loop.run_return` render-loop closure. Once each
    /// element resolves to a plain place expression this way, Rust's own
    /// destructuring-assignment support (`(a, b) = (b, a);`, stable since
    /// 1.59) handles the tuple case natively — no manual temporary-swap
    /// codegen needed.
    /// Wraps a call that passes host-array locals as `mut` `'kernel'global`/`'kernel'unified`
    /// arguments (`&mut __boring_marg_<name>`): uploads each into a temporary
    /// `BoringKernelArg::Host` before the call and copies the callee's result back
    /// into the local afterwards, so the write is visible to the caller.
    fn wrap_mut_write_backs(&self, write_backs: &[(String, String, String)], gpu_flags: Option<&[Option<String>]>, args: &[Arg], call: String) -> String {
        if write_backs.is_empty() { return call; }
        let mut out = String::from("{ ");
        for (tmp, name, _) in write_backs {
            let pos = args.iter().position(|a| matches!(&a.value.kind, ExprKind::Var(n) if n == name)).unwrap_or(0);
            let elem = gpu_flags.and_then(|f| f.get(pos)).and_then(|e| e.clone()).unwrap_or_else(|| "f64".into());
            out.push_str(&format!(
                "let mut {tmp} = BoringKernelArg::Host(({name}).iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>()); "
            ));
        }
        out.push_str(&format!("let __boring_call_result = {call}; "));
        for (tmp, name, dev) in write_backs {
            out.push_str(&format!(
                "{name} = match {tmp} {{ BoringKernelArg::Resident(buf, _) => __boring_gpu_copy_d2h::<{dev}>(&__boring_gpu_device(), &__boring_gpu_queue(), &buf).iter().map(|&x| x as _).collect(), BoringKernelArg::Host(v) => v.iter().map(|&x| x as _).collect() }}; "
            ));
        }
        out.push_str("__boring_call_result }");
        out
    }

    fn emit_assign_target(&mut self, target: &Expr) -> String {
        match &target.kind {
            ExprKind::Var(name) if self.mut_gpu_params.contains(name.as_str()) => format!("*{}", crate::transpiler::helpers::escape_rust_keyword(name)),
            ExprKind::Var(name) if self.global_statics.get(name) == Some(&true) && !self.fn_locals.contains(name) =>
                format!("*{}.lock().unwrap_or_else(|e| e.into_inner())", name.to_uppercase()),
            ExprKind::Var(name) => crate::transpiler::helpers::escape_rust_keyword(name),
            ExprKind::Field(obj, field) if self.actor_place(obj).is_some() => {
                format!("{}.lock().unwrap().{}", self.actor_place(obj).unwrap(), field)
            }
            ExprKind::Field(obj, field) => format!("{}.{}", self.emit_assign_target(obj), field),
            // `arr[i].x = v` writes the element in place: the read form's `.clone()` would
            // assign to a temporary.
            ExprKind::Index(arr, idx) if !matches!(idx.kind, ExprKind::SliceRange { .. })
                && !self.is_dict_obj(arr) && !self.is_str_obj(arr) =>
            {
                let base = self.emit_assign_target(arr);
                let base = if base.starts_with('*') { format!("({base})") } else { base };
                format!("{}[({}) as usize]", base, self.expr(idx))
            }
            ExprKind::Tuple(elems) => {
                let parts: Vec<String> = elems.iter().map(|e| self.emit_assign_target(e)).collect();
                format!("({})", parts.join(", "))
            }
            _ => self.expr(target),
        }
    }

    /// Whether `e` is a Field access on a tracked kernel var, or a Tuple purely of
    /// such (recursively) — the shape a GPU-buffer handoff/ping-pong-swap RHS must
    /// have (mirroring `emit_assign_target`'s LHS) to skip host materialization
    /// entirely and stay a plain `Buffer` value on both sides.
    fn is_kernel_field_ref(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Field(obj, _) => matches!(&obj.kind, ExprKind::Var(v) if self.var_kernel_type.contains_key(v.as_str())),
            ExprKind::Tuple(elems) => !elems.is_empty() && elems.iter().all(|el| self.is_kernel_field_ref(el)),
            _ => false,
        }
    }

    /// Emits `e` (already confirmed by `is_kernel_field_ref`) as a plain `Buffer`
    /// value — `obj.field.clone()` for a leaf, recursing for a tuple. `.clone()`
    /// on `metal::Buffer` is a cheap retain-count bump that ALIASES the same
    /// underlying `MTLBuffer` — exactly the desired zero-copy semantics for a GPU
    /// buffer handoff between kernel fields (`render.cells = step.cells_in`) or a
    /// ping-pong swap (`step.cells_in, step.cells_out = step.cells_out,
    /// step.cells_in`), confirmed via examples/game_of_life.br. This is the
    /// opposite of a fresh kernel *constructor's* own arguments, which need an
    /// independent copy instead — see `__boring_metal_buffer_copy`'s doc for why
    /// aliasing there would be wrong. Without this, the RHS fell through to
    /// `try_gpu_field_read`'s materializing `.read_field()?` (a full GPU→host
    /// readback producing `Vec<T>`, not `Buffer`) even though the target is a
    /// `Buffer`-typed field expecting a `Buffer` value straight back — E0308 and
    /// a stray `?` outside any Result/Option-returning function.
    fn emit_kernel_field_value(&mut self, e: &Expr) -> String {
        match &e.kind {
            ExprKind::Field(obj, field) => {
                if let ExprKind::Var(name) = &obj.kind {
                    format!("{}.{}.clone()", name, field)
                } else {
                    format!("{}.clone()", self.expr(e))
                }
            }
            ExprKind::Tuple(elems) => {
                let parts: Vec<String> = elems.iter().map(|el| self.emit_kernel_field_value(el)).collect();
                format!("({})", parts.join(", "))
            }
            _ => self.expr(e),
        }
    }

    /// Shared RHS-emission decision for an assignment whose LHS is a kernel
    /// field/tuple-of-fields (`emit_assign_target`'s domain) — see
    /// `emit_kernel_field_value`'s doc for why a mirroring kernel-field RHS needs
    /// its own, non-materializing emission instead of the ordinary `self.expr()`.
    fn emit_assign_rhs(&mut self, lhs: &Expr, rhs: &Expr) -> String {
        if let Some(f) = self.fixed_fmt_of(lhs) {
            return self.fixed_operand(rhs, &f);
        }
        let lhs_is_float16 = match &lhs.kind {
            ExprKind::Field(obj, field) => match &obj.kind {
                ExprKind::Var(obj_name) => self.var_kernel_type.get(obj_name.as_str())
                    .and_then(|kernel| self.kernel_decls.get(kernel))
                    .and_then(|decl| decl.fields.iter().find(|f| f.name == *field))
                    .is_some_and(|f| matches!(f.ty.without_mut(), Type::Float16)
                        || matches!(f.ty.without_mut(), Type::Named(name) if matches!(name.as_str(), "float16" | "f16"))),
                _ => false,
            },
            _ => false,
        };
        if lhs_is_float16 {
            let value = self.expr(rhs);
            return if crate::transpiler::host_types::gpu_host_expr_is_float16(rhs) {
                value
            } else {
                format!("half::f16::from_f32(({value}) as f32)")
            };
        }
        if matches!(&lhs.kind, ExprKind::Var(name) if self.resident_locals.contains(name.as_str())) {
            if let Some(value) = self.try_resident_field_expr(rhs) { return value; }
            if let ExprKind::Field(obj, field) = &rhs.kind {
                if let ExprKind::Var(obj) = &obj.kind {
                    if let Some(kernel_type) = self.var_kernel_type.get(obj.as_str()) {
                        if let Some(decl) = self.kernel_decls.get(kernel_type) {
                            if let Some(kf) = decl.fields.iter().find(|f| f.name == *field) {
                                let device_ty = elem_rust_type(&kf.ty);
                                return format!("BoringKernelArg::Resident({obj}.{field}.clone(), ({obj}.{field}.length() as usize) / std::mem::size_of::<{device_ty}>())");
                            }
                        }
                    }
                }
            }
        }
        if self.is_kernel_field_ref(lhs) && self.is_kernel_field_ref(rhs) {
            self.emit_kernel_field_value(rhs)
        } else {
            self.expr(rhs)
        }
    }

    fn emit_pixels_ref(&mut self, e: &Expr) -> String {
        if let ExprKind::Field(obj, field) = &e.kind {
            if let ExprKind::Var(obj_name) = &obj.kind {
                return format!("&{}.{}", obj_name, field);
            }
        }
        format!("&{}", self.expr(e))
    }

    // ── Kernel struct → Rust host wrapper ─────────────────────────────────────

    fn emit_kernel_struct(&mut self, decl: &KernelDecl) {
        let name = &decl.name;

        self.line(&format!("struct {} {{", name));
        self.indent += 1;
        self.line("__device: Device,");
        self.line("__queue: CommandQueue,");
        self.line("__pipeline: ComputePipelineState,");
        for field in &decl.fields {
            match field.qual {
                GpuQual::Actor | GpuQual::Local => {}
                GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Const | GpuQual::Surface => {
                    match &field.ty {
                        Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => {
                            self.line(&format!("{}: Buffer,", field.name));
                        }
                        ty if ty.as_labeled_array().is_some() => {
                            self.line(&format!("{}: Buffer,", field.name));
                        }
                        _ => {
                            let ty = rust_type(&field.ty);
                            self.line(&format!("{}: {},", field.name, ty));
                        }
                    }
                }
            }
        }
        for field in &decl.fields {
            if matches!(field.qual, GpuQual::Local) {
                match &field.ty {
                    Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => {}
                    ty if ty.as_labeled_array().is_some() => {}
                    _ => {
                        let ty = rust_type(&field.ty);
                        self.line(&format!("{}: {},", field.name, ty));
                    }
                }
            }
        }
        self.indent -= 1;
        self.line("}");
        self.blank();

        self.line(&format!("impl {} {{", name));
        self.indent += 1;

        for init in &decl.inits {
            self.emit_kernel_new(name, &decl.fields, init);
            self.blank();
        }
        if decl.inits.is_empty() {
            self.emit_kernel_new_default(name, &decl.fields);
            self.blank();
        }

        // Read accessors for 'unified/'global array fields (D2H).
        for field in &decl.fields {
            match field.qual {
                GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface
                    if matches!(field.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || field.ty.as_labeled_array().is_some() =>
                {
                    // A surface pixel buffer is 32-bit whatever the declared element type.
                    let elem = if matches!(field.qual, GpuQual::Surface) { "u32".to_string() } else { elem_rust_type(&field.ty) };
                    self.line(&format!(
                        "fn read_{}(&self) -> Result<Vec<{}>, Box<dyn std::error::Error + Send + Sync>> {{",
                        field.name, elem
                    ));
                    self.indent += 1;
                    // Ensure every dispatch committed so far (possibly
                    // including the one that wrote this very field) has
                    // actually finished before reading its contents -- and
                    // surface a real error if that dispatch's command
                    // buffer completed with an error status (see
                    // `__boring_metal_flush`'s doc), instead of silently
                    // reading back whatever garbage/zeroed memory a failed
                    // GPU write left behind.
                    self.line("__boring_metal_flush()?;");
                    self.line(&format!(
                        "let n = self.{}.length() as usize / mem::size_of::<{}>();",
                        field.name, elem
                    ));
                    self.line(&format!(
                        "let ptr = self.{}.contents() as *const {};",
                        field.name, elem
                    ));
                    self.line("Ok(unsafe { std::slice::from_raw_parts(ptr, n).to_vec() })");
                    self.indent -= 1;
                    self.line("}");
                    self.blank();
                }
                _ => {}
            }
        }

        self.emit_boring_launch(name, decl);

        self.indent -= 1;
        self.line("}");
    }

    /// An `init` parameter shadows a same-named top-level scalar (`init(..., int width)` next to
    /// `let width = 8`): the constructor must read its argument, not the inlined constant.
    fn emit_kernel_new(&mut self, name: &str, fields: &[KernelFieldDecl], init: &InitDecl) {
        let shadowed: Vec<(String, String)> = init.params.iter()
            .filter_map(|p| self.top_level_scalars.remove(&p.name).map(|v| (p.name.clone(), v)))
            .collect();
        self.emit_kernel_new_inner(name, fields, init);
        self.top_level_scalars.extend(shadowed);
    }

    fn emit_kernel_new_inner(&mut self, name: &str, fields: &[KernelFieldDecl], init: &InitDecl) {
        let buffer_flags = self.kernel_ctor_buffer_flags(name).unwrap_or_default();
        let params: Vec<String> = init.params.iter().enumerate().map(|(i, p)| {
            // A buffer-passthrough param (see `kernel_ctor_buffer_flags`) takes
            // an already-built `Buffer` directly -- the call site is
            // responsible for either reusing a resident one or uploading a
            // fresh one from host data, instead of this constructor doing the
            // upload itself (see `emit_init_stmt`'s matching change).
            let ty = if buffer_flags.get(i).copied().unwrap_or(false) {
                "Buffer".to_string()
            } else {
                p.ty.as_ref().map(host_param_type).unwrap_or_else(|| "()".into())
            };
            format!("{}: {}", p.name, ty)
        }).collect();

        let all_params = if params.is_empty() {
            "__device: Device".into()
        } else {
            format!("__device: Device, {}", params.join(", "))
        };

        self.line(&format!(
            "fn new({}) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {{",
            all_params
        ));
        self.indent += 1;

        self.emit_pipeline_init(name);

        let assigned: std::collections::HashSet<String> = init.body.iter()
            .filter_map(|s| match s {
                Stmt::Expr(e) => {
                    if let ExprKind::Assign(lhs, _) = &e.kind {
                        if let ExprKind::Var(n) = &lhs.kind { Some(n.clone()) }
                        else { None }
                    } else { None }
                }
                _ => None,
            }).collect();

        let prev_init_buffers = std::mem::take(&mut self.init_buffer_elems);
        for field in fields {
            if matches!(field.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Const | GpuQual::Surface)
                && matches!(unqualified_ty(&field.ty), Type::Array(_) | Type::ArrayN(..) | Type::ArrayNExpr(..))
            {
                let elem = if field.qual == GpuQual::Surface { "u32".to_string() } else { elem_rust_type(&field.ty) };
                self.init_buffer_elems.insert(field.name.clone(), elem);
            }
        }
        for (i, p) in init.params.iter().enumerate() {
            if buffer_flags.get(i).copied().unwrap_or(false) {
                if let Some(ty) = &p.ty {
                    self.init_buffer_elems.insert(p.name.clone(), elem_rust_type(ty));
                }
            }
        }
        for stmt in &init.body {
            self.emit_init_stmt(stmt, fields);
        }
        self.init_buffer_elems = prev_init_buffers;

        for field in fields {
            if !assigned.contains(&field.name) {
                self.emit_field_default(field);
            }
        }

        self.emit_struct_literal(name, fields);
        self.indent -= 1;
        self.line("}");
    }

    fn emit_kernel_new_default(&mut self, name: &str, fields: &[KernelFieldDecl]) {
        self.line("fn new(__device: Device) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {");
        self.indent += 1;
        self.emit_pipeline_init(name);
        for field in fields {
            self.emit_field_default(field);
        }
        self.emit_struct_literal(name, fields);
        self.indent -= 1;
        self.line("}");
    }

    fn emit_pipeline_init(&mut self, kernel_name: &str) {
        self.line("let __queue = __boring_metal_queue(&__device);");
        self.line(&format!(
            "let __pipeline = __boring_metal_pipeline(&__device, \"{}_kernel\")?;",
            kernel_name
        ));
    }

    fn emit_field_default(&mut self, field: &KernelFieldDecl) {
        match field.qual {
            GpuQual::Surface => {
                // Surface pixel buffer defaults to single-pixel placeholder (32-bit)
                match &field.ty {
                    Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => {
                        self.line(&format!(
                            "let {}: Buffer = __device.new_buffer(mem::size_of::<u32>() as u64, MTLResourceOptions::StorageModeShared);",
                            field.name
                        ));
                    }
                    _ => {
                        let ty = rust_type(&field.ty);
                        let val = field.default.as_ref()
                            .map(emit_scalar_default)
                            .unwrap_or_else(|| "Default::default()".into());
                        self.line(&format!("let {}: {} = {};", field.name, ty, val));
                    }
                }
            }
            GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Const => {
                match &field.ty {
                    Type::Array(inner) | Type::ArrayN(inner, _) | Type::ArrayNExpr(inner, _) => {
                        let elem = rust_type(inner);
                        self.line(&format!(
                            "let {}: Buffer = __device.new_buffer(mem::size_of::<{}>() as u64, MTLResourceOptions::StorageModeShared);",
                            field.name, elem
                        ));
                    }
                    // Fixed-shape labeled array (`[T, width = W, height = H]`) with no
                    // explicit init-body assignment — per docs/array-multidim-types.md,
                    // this is auto zero-initialized to its full `W*H`(*D) element count,
                    // exactly like a fixed-size `[T, N]` field already is (the flat-array
                    // arm just above, minus the size — that one always allocates a
                    // *single*-element placeholder buffer, apparently expecting a real
                    // size to be assigned later; a fixed-shape labeled array has no such
                    // later assignment to rely on, so it must get its real full size
                    // right here). This arm was entirely missing (fell through to the `_`
                    // scalar-default case below, producing a bare `Vec<f32>` — wrong
                    // *shape* of value, not just wrong size) — confirmed via
                    // examples/matrix_mul_gpu.br's `c` field.
                    ty if ty.as_labeled_array().is_some() => {
                        let elem = elem_rust_type(ty);
                        let n = ty.labeled_array_len().unwrap_or(1);
                        self.line(&format!(
                            "let {}: Buffer = __device.new_buffer(({n}usize * mem::size_of::<{}>()) as u64, MTLResourceOptions::StorageModeShared);",
                            field.name, elem
                        ));
                    }
                    _ => {
                        let ty = rust_type(&field.ty);
                        let val = field.default.as_ref()
                            .map(emit_scalar_default)
                            .unwrap_or_else(|| "Default::default()".into());
                        self.line(&format!("let {}: {} = {};", field.name, ty, val));
                    }
                }
            }
            GpuQual::Actor => {}
            GpuQual::Local => {
                match &field.ty {
                    Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => {}
                    _ => {
                        let ty = rust_type(&field.ty);
                        let val = field.default.as_ref()
                            .map(emit_scalar_default)
                            .unwrap_or_else(|| "Default::default()".into());
                        self.line(&format!("let {}: {} = {};", field.name, ty, val));
                    }
                }
            }
        }
    }

    fn emit_struct_literal(&mut self, name: &str, fields: &[KernelFieldDecl]) {
        self.line(&format!("Ok({} {{", name));
        self.indent += 1;
        self.line("__device,");
        self.line("__queue,");
        self.line("__pipeline,");
        for field in fields {
            match field.qual {
                GpuQual::Actor => {}
                GpuQual::Local => match &field.ty {
                    Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => {}
                    _ => self.line(&format!("{},", field.name)),
                },
                _ => match &field.ty {
                    Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => self.line(&format!("{},", field.name)),
                    _ => self.line(&format!("{},", field.name)),
                }
            }
        }
        self.indent -= 1;
        self.line("})");
    }

    fn emit_init_stmt(&mut self, stmt: &Stmt, fields: &[KernelFieldDecl]) {
        match stmt {
            Stmt::Expr(e) => {
                if let ExprKind::Assign(lhs, rhs) = &e.kind {
                    if let ExprKind::Var(fname) = &lhs.kind {
                        if let Some(field) = fields.iter().find(|f| &f.name == fname) {
                            match field.qual {
                                GpuQual::Surface => {
                                    // Surface pixel buffer: always 32-bit (BGRA8Unorm = 4 bytes/pixel)
                                    match &rhs.kind {
                                        ExprKind::ArrayFill { value: _, count } | ExprKind::ArrayAlloc { count } => {
                                            let n = self.expr(count);
                                            self.line(&format!(
                                                "let {fname}: Buffer = __device.new_buffer(({n} as usize * mem::size_of::<u32>()) as u64, MTLResourceOptions::StorageModeShared);"
                                            ));
                                            return;
                                        }
                                        ExprKind::Array(elems) => {
                                            let lit: Vec<String> = elems.iter().map(|e| self.expr(e)).collect();
                                            self.line(&format!(
                                                "let __data_{fname}: Vec<u32> = vec![{}];", lit.join(", ")
                                            ));
                                            self.line(&format!(
                                                "let {fname}: Buffer = __device.new_buffer_with_data(__data_{fname}.as_ptr() as *const _, (__data_{fname}.len() * mem::size_of::<u32>()) as u64, MTLResourceOptions::StorageModeShared);"
                                            ));
                                            return;
                                        }
                                        _ => {
                                            let rhs_s = self.expr(rhs);
                                            self.line(&format!(
                                                "let {fname}: Buffer = __device.new_buffer_with_data({rhs_s}.as_ptr() as *const _, ({rhs_s}.len() * mem::size_of::<u32>()) as u64, MTLResourceOptions::StorageModeShared);"
                                            ));
                                            return;
                                        }
                                    }
                                }
                                GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Const => {
                                    match &rhs.kind {
                                        ExprKind::ArrayFill { value: _, count } | ExprKind::ArrayAlloc { count } => {
                                            let n = self.expr(count);
                                            let elem = elem_rust_type(&field.ty);
                                            self.line(&format!(
                                                "let {fname}: Buffer = __device.new_buffer(({n} as usize * mem::size_of::<{elem}>()) as u64, MTLResourceOptions::StorageModeShared);"
                                            ));
                                            return;
                                        }
                                        ExprKind::Array(elems) => {
                                            let elem = elem_rust_type(&field.ty);
                                            let lit: Vec<String> = elems.iter().map(|e| self.expr(e)).collect();
                                            self.line(&format!(
                                                "let __data_{fname}: Vec<{elem}> = vec![{}];", lit.join(", ")
                                            ));
                                            self.line(&format!(
                                                "let {fname}: Buffer = __device.new_buffer_with_data(__data_{fname}.as_ptr() as *const _, (__data_{fname}.len() * mem::size_of::<{elem}>()) as u64, MTLResourceOptions::StorageModeShared);"
                                            ));
                                            return;
                                        }
                                        _ => {
                                            let rhs_s = self.expr(rhs);
                                            let is_array_like = matches!(&field.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _))
                                                || field.ty.as_labeled_array().is_some();
                                            match () {
                                                () if is_array_like => {
                                                    // A bare `field = param` assignment (this codebase's
                                                    // only real pattern here) means the constructor's
                                                    // OWN param type is already `Buffer` -- see
                                                    // `kernel_ctor_buffer_flags`, which the call site
                                                    // consults to decide the SAME thing when building
                                                    // the argument. Anything else (a computed
                                                    // expression) falls back to the old upload-from-
                                                    // Vec behavior, matching what `kernel_ctor_buffer_flags`
                                                    // would ALSO decide (false) for a non-bare-Var RHS.
                                                    if matches!(&rhs.kind, ExprKind::Var(_)) {
                                                        self.line(&format!("let {fname}: Buffer = {rhs_s};"));
                                                    } else {
                                                        let elem = elem_rust_type(&field.ty);
                                                        self.line(&format!(
                                                            "let {fname}: Buffer = __device.new_buffer_with_data({rhs_s}.as_ptr() as *const _, ({rhs_s}.len() * mem::size_of::<{elem}>()) as u64, MTLResourceOptions::StorageModeShared);"
                                                        ));
                                                    }
                                                }
                                                _ => {
                                                    // Scalar 'const field: store the value directly.
                                                    let ty = rust_type(&field.ty);
                                                    self.line(&format!("let {fname}: {ty} = {rhs_s};"));
                                                }
                                            }
                                            return;
                                        }
                                    }
                                }
                                GpuQual::Local | GpuQual::Actor => {
                                    // Scalar/struct field — emit as local variable declaration
                                    let rhs_s = self.expr(rhs);
                                    let ty = rust_type(&field.ty);
                                    self.line(&format!("let {fname}: {ty} = {rhs_s};"));
                                    return;
                                }
                            }
                        }
                    }
                }
                let s = self.expr(e);
                self.line(&format!("{};", s));
            }
            Stmt::Let(s) => {
                self.tenv.track_local(&s.name, s.ty.as_ref(), s.value.as_ref(), self.self_type.as_deref());
                let binding = if s.binding.is_mutable() { "let mut" } else { "let" };
                if let Some(val) = &s.value {
                    let rhs = self.expr_for_type(s.ty.as_ref(), val);
                    self.line(&format!("{} {} = {};", binding, crate::transpiler::helpers::escape_rust_keyword(&s.name), rhs));
                }
            }
            _ => self.emit_stmt(stmt),
        }
    }

    fn emit_boring_launch(&mut self, _name: &str, decl: &KernelDecl) {
        let fields = &decl.fields;
        // Auto-grid when there is at least one device array (or LabeledArray) field.
        let auto_grid_field: Option<String> = fields.iter().find_map(|f| {
            match f.qual {
                GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface => {
                    match &f.ty {
                        Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) => Some(f.name.clone()),
                        ty if ty.as_labeled_array().is_some() => Some(f.name.clone()),
                        _ => None,
                    }
                }
                _ => None,
            }
        });

        if auto_grid_field.is_some() {
            self.line(
                "fn __boring_launch(&mut self, block_dim: (u32,u32,u32), grid_dim: Option<(u32,u32,u32)>, _after: &[()]) \
                 -> Result<(), Box<dyn std::error::Error + Send + Sync>> {"
            );
        } else {
            self.line(
                "fn __boring_launch(&mut self, block_dim: (u32,u32,u32), grid_dim: (u32,u32,u32), _after: &[()]) \
                 -> Result<(), Box<dyn std::error::Error + Send + Sync>> {"
            );
        }
        self.indent += 1;

        // Grid sizing.
        if let Some(field) = &auto_grid_field {
            let field_decl = fields.iter().find(|f| &f.name == field).unwrap();
            let field_qual = Some(&field_decl.qual);
            let is_surface = matches!(field_qual, Some(GpuQual::Surface));
            let dim_field = if is_surface {
                fields.iter().find(|f| matches!(&f.ty, Type::Named(n) if n == "Dimension"))
                    .map(|f| f.name.clone())
            } else {
                None
            };
            self.line("let grid_dim = grid_dim.unwrap_or_else(|| {");
            self.indent += 1;
            if let Some((_, axes)) = field_decl.ty.as_labeled_array() {
                // Fixed-shape LabeledArray: axis sizes are compile-time
                // constants, baked directly into the ceil-div grid expression.
                self.line(&labeled_array_grid_dim_expr(axes));
            } else if let Some(shadows) = desugared_labeled_array_shadow_fields(&field_decl.name, fields) {
                // Desugared dynamic-shape LabeledArray: shadow fields carry
                // each axis's size at runtime — see docs/array-multidim-types.md.
                let (gx, gy, gz) = shadow_grid_axes("self", &shadows, ["block_dim.0", "block_dim.1", "block_dim.2"]);
                self.line(&format!("({gx}, {gy}, {gz})"));
            } else if let Some(df) = dim_field {
                // 2D grid from surface Dimension field
                self.line(&format!("let __w = self.{}.width; let __h = self.{}.height;", df, df));
                self.line("((__w + block_dim.0 - 1) / block_dim.0, (__h + block_dim.1 - 1) / block_dim.1, 1)");
            } else if is_surface {
                // 1D fallback for surface without Dimension — use u32 element size
                self.line(&format!(
                    "let n = (self.{}.length() as usize / mem::size_of::<u32>()) as u32;",
                    field
                ));
                self.line("((n + block_dim.0 - 1) / block_dim.0, 1, 1)");
            } else {
                let elem = elem_rust_type(&fields.iter().find(|f| &f.name == field).unwrap().ty);
                self.line(&format!(
                    "let n = (self.{}.length() as usize / mem::size_of::<{}>()) as u32;",
                    field, elem
                ));
                self.line("((n + block_dim.0 - 1) / block_dim.0, 1, 1)");
            }
            self.indent -= 1;
            self.line("});");
        }

        // Dynamic shared memory size (per-block).
        let _dyn_shared_terms: Vec<String> = fields.iter()
            .filter(|f| matches!(f.qual, GpuQual::Actor))
            .filter_map(|f| {
                if let Type::Array(inner) = &f.ty {
                    let sz = elem_size_bytes(inner);
                    Some(format!("block_dim.0 as usize * {}", sz))
                } else {
                    None
                }
            })
            .collect();

        // Dispatch.
        self.line("let __encoder = __boring_metal_encoder(&self.__queue);");
        self.line("__encoder.set_compute_pipeline_state(&self.__pipeline);");

        // Set buffers in the same order as MSL parameters.
        let mut buf_idx: u64 = 0;
        let mut tg_idx: u64 = 0;

        for f in fields {
            match f.qual {
                GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface
                    if matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || f.ty.as_labeled_array().is_some() =>
                {
                    self.line(&format!("__encoder.set_buffer({}, Some(&self.{}), 0);", buf_idx, f.name));
                    buf_idx += 1;
                }
                _ => {}
            }
        }
        for f in fields {
            if matches!(f.qual, GpuQual::Const) {
                if matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || f.ty.as_labeled_array().is_some() {
                    self.line(&format!("__encoder.set_buffer({}, Some(&self.{}), 0);", buf_idx, f.name));
                } else {
                    let elem = elem_rust_type(&f.ty);
                    self.line(&format!(
                        "__encoder.set_bytes({}, mem::size_of::<{}>() as u64, &self.{} as *const _ as *const _);",
                        buf_idx, elem, f.name
                    ));
                }
                buf_idx += 1;
            }
        }
        for f in fields {
            if matches!(f.qual, GpuQual::Local) && !matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) && f.ty.as_labeled_array().is_none() {
                let elem = rust_type(&f.ty);
                self.line(&format!(
                    "__encoder.set_bytes({}, mem::size_of::<{}>() as u64, &self.{} as *const _ as *const _);",
                    buf_idx, elem, f.name
                ));
                buf_idx += 1;
            }
        }
        for f in super::device::kernel_buffer_length_fields(decl) {
            let elem = if matches!(f.qual, GpuQual::Surface) {
                "u32".to_string()
            } else {
                elem_rust_type(&f.ty)
            };
            self.line(&format!(
                "let __boring_len_{}: i64 = (self.{}.length() as usize / mem::size_of::<{}>()) as i64;",
                f.name, f.name, elem
            ));
            self.line(&format!(
                "__encoder.set_bytes({}, mem::size_of::<i64>() as u64, &__boring_len_{} as *const _ as *const _);",
                buf_idx, f.name
            ));
            buf_idx += 1;
        }
        for f in fields {
            if matches!(f.qual, GpuQual::Actor) && matches!(f.ty, Type::Array(_)) {
                if let Type::Array(inner) = &f.ty {
                    let sz = elem_size_bytes(inner);
                    self.line(&format!(
                        "__encoder.set_threadgroup_memory_length({}, (block_dim.0 as usize * {}) as u64);",
                        tg_idx, sz
                    ));
                    tg_idx += 1;
                }
            }
        }

        // Static shared memory doesn't need set_threadgroup_memory_length — declared in MSL.
        let _ = tg_idx;

        self.line("__encoder.dispatch_thread_groups(");
        self.indent += 1;
        self.line("MTLSize { width: grid_dim.0 as u64, height: grid_dim.1 as u64, depth: grid_dim.2 as u64 },");
        self.line("MTLSize { width: block_dim.0 as u64, height: block_dim.1 as u64, depth: block_dim.2 as u64 },");
        self.indent -= 1;
        self.line(");");
        self.line("__encoder.end_encoding();");
        self.line("__boring_metal_launched();");
        self.line("Ok(())");
        self.indent -= 1;
        self.line("}");
    }

    // ── Regular items ──────────────────────────────────────────────────────────

    fn emit_fn(&mut self, f: &FnDecl, self_ty: Option<&str>) {
        if f.is_native { return; }
        self.fn_locals = f.params.iter().map(|p| p.name.clone()).collect();
        crate::transpiler::helpers::collect_local_decl_names(&f.body, &mut self.fn_locals);
        let vis = if f.is_pub { "pub " } else { "" };
        let borrow_flags = if self_ty.is_none() { self.fn_gpu_borrow_params.get(&f.name).cloned().unwrap_or_default() } else { Vec::new() };
        let params: Vec<String> = f
            .params
            .iter()
            .enumerate()
            .map(|(pi, p)| {
                let mut_gpu =
                    p.mutable && p.ty.as_ref().is_some_and(is_gpu_array_param) && self_ty.is_none();
                let name = if p.mutable && !mut_gpu {
                    format!("mut {}", crate::transpiler::helpers::escape_rust_keyword(&p.name))
                } else {
                    crate::transpiler::helpers::escape_rust_keyword(&p.name)
                };
                match &p.ty {
                    Some(ty) if mut_gpu => format!(
                        "{}: &mut BoringKernelArg<{}>",
                        name,
                        general_host_elem_type(ty)
                    ),
                    Some(ty) => {
                        // boring's by-ref contract for array/dict/set/struct/enum
                        // params -- see `cuda::host`'s identical fix for the full
                        // rationale (confirmed necessary for cross-calls between
                        // this emitter and the general-pipeline splice to type-check).
                        let base = if is_gpu_array_param(ty) {
                            format!("{}BoringKernelArg<{}>", if borrow_flags.get(pi).copied().unwrap_or(false) { "&" } else { "" }, general_host_elem_type(ty))
                        } else if is_float_array_param(ty) {
                            "Vec<f64>".to_string()
                        } else {
                            if is_string_type(ty) {
                                self.string_rust_type.clone()
                            } else {
                                rust_type(ty)
                            }
                        };
                        let rendered = if is_ref_worthy_type(ty, &self.struct_names) {
                            format!("&{}", base)
                        } else {
                            base
                        };
                        format!("{}: {}", name, rendered)
                    }
                    None => name,
                }
            })
            .collect();
        let all_params = match self_ty {
            Some(_) => {
                let s = if f.mutating { "&mut self" } else { "&self" };
                if params.is_empty() { s.to_string() } else { format!("{}, {}", s, params.join(", ")) }
            }
            None => params.join(", "),
        };
        // GPU-resident return type -- see `cuda::host`'s identical `resident_elem`
        // for the full rationale. Uses `general_host_elem_type` (always `f64` for
        // float), NOT this backend's own `elem_rust_type` (`f32`) -- see that
        // function's doc for why the two diverge here specifically (Metal's
        // native device-buffer width vs the general pass's fixed host convention).
        let resident_elem = f.return_ty.as_ref().and_then(|t| t.gpu_resident_qual().map(|_| general_host_elem_type(t)));
        let resident_tuple = self.fn_returns_resident_tuple.get(&f.name).cloned();
        let plain_ret = match &resident_elem {
            Some(elem) => format!("BoringKernelArg<{}>", elem),
            None => match (&f.return_ty, &resident_tuple) {
                (Some(Type::Tuple(elems)), Some(flags)) => {
                    let parts: Vec<String> = elems.iter().enumerate().map(|(i, ty)| {
                        if flags.get(i).copied().unwrap_or(false) {
                            format!("BoringKernelArg<{}>", general_host_elem_type(ty))
                        } else {
                            rust_type(ty)
                        }
                    }).collect();
                    format!("({})", parts.join(", "))
                }
                _ => f
                    .return_ty
                    .as_ref()
                    .map(|ty| {
                        if is_string_type(ty) {
                            self.string_rust_type.clone()
                        } else {
                            rust_type(ty)
                        }
                    })
                    .unwrap_or_else(|| "()".into()),
            },
        };
        // `throws` → `Result<T, Box<dyn std::error::Error + Send + Sync>>`. See
        // `cuda::host`'s identical change for the full rationale — previously
        // ignored entirely, leaving `throw`/`guard ... else throw` with nothing
        // but the plain (non-Result) return type to `return Err(...)` into.
        let plain_ret_is_unit = plain_ret == "()";
        let ret = if f.throws {
            format!("Result<{}, Box<dyn std::error::Error + Send + Sync>>", plain_ret)
        } else {
            plain_ret
        };
        let ret_is_unit = plain_ret_is_unit;
        let sig = format!("{}fn {}({}) -> {}", vis, crate::transpiler::helpers::escape_rust_keyword(&f.name), all_params, ret);
        if f.body.is_empty() {
            self.line(&format!("{} {{}}", sig));
            return;
        }
        self.line(&format!("{} {{", sig));
        self.indent += 1;
        let outer_self_type = self.self_type.take();
        self.self_type = self_ty.map(|s| s.to_string());
        let outer_tenv_locals = self.tenv.take_locals();
        for p in &f.params { self.tenv.track_param(p); }
        let outer_in_throws = self.in_throws;
        self.in_throws = f.throws;
        let outer_in_resident_return = self.in_resident_return.take();
        self.in_resident_return = resident_elem.clone();
        let outer_in_resident_tuple_return = self.in_resident_tuple_return.take();
        self.in_resident_tuple_return = resident_tuple;
        let outer_ref_params = std::mem::take(&mut self.ref_params);
        let outer_f64_array_locals = std::mem::take(&mut self.f64_array_locals);
        let outer_resident_locals = std::mem::take(&mut self.resident_locals);
        let outer_last_use_sites = std::mem::replace(
            &mut self.last_use_sites,
            crate::transpiler::last_use::last_use_sites(&f.params, &f.body),
        );
        let outer_mut_gpu_params = std::mem::take(&mut self.mut_gpu_params);
        let outer_borrowed_gpu_params = std::mem::take(&mut self.borrowed_gpu_params);
        for (pi, p) in f.params.iter().enumerate() {
            if let Some(ty) = &p.ty {
                if is_gpu_array_param(ty) {
                    self.resident_locals.insert(p.name.clone());
                    if borrow_flags.get(pi).copied().unwrap_or(false) { self.borrowed_gpu_params.insert(p.name.clone()); }
                    if p.mutable && self_ty.is_none() { self.mut_gpu_params.insert(p.name.clone()); }
                    continue;
                }
                // A `[float]` param is declared `&Vec<f64>` (see the param-
                // rendering fix above) but immediately shadow-rebound to an
                // OWNED `Vec<f32>` local below -- it must NOT be tracked as a
                // by-ref var (`ref_params`), or later code would wrongly try to
                // `.clone()`/re-borrow a value that's already a plain owned Vec.
                if is_ref_worthy_type(ty, &self.struct_names) && !is_float_array_param(ty) {
                    self.ref_params.insert(p.name.clone());
                }
            }
        }
        // Shadow-rebind `[float]` params from the general pass's `&Vec<f64>`
        // convention to this backend's own native `Vec<f32>` (owned) -- see
        // `is_float_array_param`'s doc for the full rationale.
        for p in &f.params {
            if let Some(ty) = &p.ty {
                if is_float_array_param(ty) && !is_gpu_array_param(ty) {
                    self.line(&format!(
                        "let {name} = {name}.iter().map(|&x| x as f32).collect::<Vec<f32>>();",
                        name = p.name
                    ));
                }
            }
        }
        self.emit_fn_tail_block(&f.body, ret_is_unit);
        self.self_type = outer_self_type;
        self.tenv.restore_locals(outer_tenv_locals);
        self.in_throws = outer_in_throws;
        self.in_resident_return = outer_in_resident_return;
        self.in_resident_tuple_return = outer_in_resident_tuple_return;
        self.ref_params = outer_ref_params;
        self.f64_array_locals = outer_f64_array_locals;
        self.resident_locals = outer_resident_locals;
        self.mut_gpu_params = outer_mut_gpu_params;
        self.borrowed_gpu_params = outer_borrowed_gpu_params;
        self.last_use_sites = outer_last_use_sites;
        self.indent -= 1;
        self.line("}");
    }

    // ── Fixed-point host values (docs/fixed-point-types.md) ───────────────────────────
    // The host side of a fixed-point kernel program: arrays/scalars are the generated
    // `FixedN_M` newtype, and an untyped literal next to one folds to its raw integer
    // (the same rule as `transpiler::fixed_emit`, which the general pass uses).

    /// Fixed-point format of an expression, from declared types (any scope, by name) and
    /// the initializers of unannotated lets.
    fn collect_fixed_binding(&mut self, s: &LetStmt) {
        match (&s.ty, &s.value) {
            (Some(t), _) => { self.fixed_var_types.insert(s.name.clone(), t.clone()); }
            (None, Some(v)) => { self.fixed_var_inits.insert(s.name.clone(), v.clone()); }
            _ => {}
        }
    }

    fn collect_fixed_stmt(&mut self, st: &Stmt) {
        match st {
            Stmt::Let(s) => self.collect_fixed_binding(s),
            Stmt::If(i) => {
                for (_, b) in &i.branches { for x in b { self.collect_fixed_stmt(x); } }
                if let Some(b) = &i.else_body { for x in b { self.collect_fixed_stmt(x); } }
            }
            Stmt::While(w) => for x in &w.body { self.collect_fixed_stmt(x); },
            Stmt::For(f) => for x in &f.body { self.collect_fixed_stmt(x); },
            _ => {}
        }
    }

    fn fixed_fmt_of(&self, e: &Expr) -> Option<FixedFmt> {
        self.fixed_ty_of(e, 0).as_ref().and_then(fixed_fmt_of_type)
    }

    fn fixed_ty_of(&self, e: &Expr, depth: usize) -> Option<Type> {
        if depth > 8 { return None; }
        match &e.kind {
            ExprKind::Var(n) => self.fixed_var_types.get(n).cloned()
                .or_else(|| self.fixed_var_inits.get(n).and_then(|i| self.fixed_ty_of(i, depth + 1))),
            ExprKind::Index(arr, _) => self.fixed_ty_of(arr, depth + 1).and_then(|t| match t.without_mut() {
                Type::Array(t) | Type::ArrayN(t, _) | Type::ArrayNExpr(t, _) | Type::LabeledArray(t, _) => Some((**t).clone()),
                Type::Qualified(inner, _) => match inner.without_mut() {
                    Type::Array(t) | Type::ArrayN(t, _) | Type::ArrayNExpr(t, _) | Type::LabeledArray(t, _) => Some((**t).clone()),
                    _ => None,
                },
                _ => None,
            }),
            ExprKind::Field(obj, field) => {
                let ExprKind::Var(v) = &obj.kind else { return None };
                let kernel = self.var_kernel_type.get(v.as_str())?;
                let decl = self.kernel_decls.get(kernel)?;
                decl.fields.iter().find(|f| f.name == *field).map(|f| f.ty.clone())
            }
            ExprKind::Cast(_, ty) => Some(ty.clone()),
            ExprKind::BinOp(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem, l, r) =>
                self.fixed_ty_of(l, depth + 1).filter(|t| fixed_fmt_of_type(t).is_some())
                    .or_else(|| self.fixed_ty_of(r, depth + 1).filter(|t| fixed_fmt_of_type(t).is_some())),
            ExprKind::UnaryOp(UnaryOp::Neg, inner) => self.fixed_ty_of(inner, depth + 1),
            _ => None,
        }
    }

    fn fixed_binop_fmt(&self, op: &BinOp, l: &Expr, r: &Expr) -> Option<FixedFmt> {
        if !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem
            | BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq) {
            return None;
        }
        if matches!(l.kind, ExprKind::Nil) || matches!(r.kind, ExprKind::Nil) { return None; }
        self.fixed_fmt_of(l).or_else(|| self.fixed_fmt_of(r))
    }

    /// `Some(raw)` for an untyped numeric literal (optionally negated); the inner option is "fits".
    fn fixed_literal_expr(&self, e: &Expr, f: &FixedFmt) -> Option<String> {
        let raw = match &e.kind {
            ExprKind::Int(n) => f.from_int(*n as i128),
            ExprKind::Float(x) => f.from_f64_literal(*x),
            ExprKind::UnaryOp(UnaryOp::Neg, inner) => match &inner.kind {
                ExprKind::Int(n) => f.from_int(-(*n as i128)),
                ExprKind::Float(x) => f.from_f64_literal(-*x),
                _ => return None,
            },
            _ => return None,
        };
        Some(match raw {
            Some(r) => format!("{}::from_raw({})", f.rust_name(), r),
            None => {
                crate::transpiler::helpers::report_unsupported(e.line, e.col, format!(
                    "literal out of range for {} (range [{}, {}])",
                    f.name(), f.format_exact(f.min_raw()), f.format_exact(f.max_raw())));
                format!("{}::default()", f.rust_name())
            }
        })
    }

    fn fixed_operand(&mut self, e: &Expr, f: &FixedFmt) -> String {
        self.fixed_literal_expr(e, f).unwrap_or_else(|| self.expr(e))
    }

    /// Value of a `let` declared as `ty`: a literal folds when `ty` is fixed-point.
    fn expr_for_type(&mut self, ty: Option<&Type>, val: &Expr) -> String {
        match ty.and_then(fixed_fmt_of_type) {
            Some(f) => self.fixed_operand(val, &f),
            None => self.expr(val),
        }
    }

    fn fixed_cast(&mut self, inner: &Expr, ty: &Type) -> String {
        let src = self.fixed_fmt_of(inner);
        if let Some(to) = fixed_fmt_of_type(ty) {
            if let Some(lit) = self.fixed_literal_expr(inner, &to) { return lit; }
            return format!("__FixedCast::__to_fixed::<{}>({}).expect(\"fixed-point cast out of range\")",
                to.rust_name(), self.expr(inner));
        }
        let v = self.expr(inner);
        let dst = rust_type(ty);
        let _ = src;
        if dst.starts_with('f') { format!("(__FixedFormat::__to_f64({}) as {})", v, dst) }
        else { format!("(__FixedFormat::__to_i128({}) as {})", v, dst) }
    }

    // ── Statements ─────────────────────────────────────────────────────────────

    fn emit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let(s) => {
                self.tenv.track_local(&s.name, s.ty.as_ref(), s.value.as_ref(), self.self_type.as_deref());
                let binding = if s.binding.is_mutable() { "let mut" } else { "let" };
                // A `let k_t = transpose_gpu(...)` (or any other call to a
                // `fn_returns_resident` function) is materialized to
                // `general_host_elem_type`'s convention (`f64`), NOT this
                // backend's own native `rust_type` (`f32`) -- otherwise the
                // annotation here disagrees with what the materializing `match`
                // expression this function's own `Call` handling builds actually
                // produces, a real E0308 confirmed via a real cross-compile
                // `cargo check`.
                let is_materializing_call = matches!(&s.value.as_ref().map(|v| &v.kind), Some(ExprKind::Call(callee, _))
                    if matches!(&callee.kind, ExprKind::Var(n) if self.fn_returns_resident.contains_key(n.as_str())));
                // A materializing call whose OWN `let` is itself explicitly
                // `'kernel'unified` (e.g. `let [float]'kernel'unified k_t =
                // transpose_gpu(...)`) means the programmer wants this value
                // to stay resident for a later chained kernel-touching call --
                // see `resident_locals`'s doc. Keep it `BoringKernelArg<f64>`-
                // typed and suppress the eager materializing wrap this
                // specific call would otherwise get.
                let explicit_resident = s.ty.as_ref().is_some_and(|t| t.without_mut().gpu_resident_qual().is_some());
                let is_resident_preserving = explicit_resident
                    && (is_materializing_call || self.in_resident_return.is_some());
                let ty_ann = if is_resident_preserving {
                    self.resident_locals.insert(s.name.clone());
                    s.ty.as_ref().map(|t| format!(": BoringKernelArg<{}>", general_host_elem_type(t.without_mut()))).unwrap_or_default()
                } else if is_materializing_call {
                    self.f64_array_locals.insert(s.name.clone());
                    s.ty.as_ref().map(|t| format!(": Vec<{}>", general_host_elem_type(t))).unwrap_or_default()
                } else {
                    s.ty.as_ref().map(|t| format!(": {}", rust_type(t))).unwrap_or_default()
                };
                if let Some(val) = &s.value {
                    self.track_kernel_var(&s.name, val);
                    self.track_dict_var(&s.name, s.ty.as_ref(), Some(val));
                    self.track_actor_var(&s.name, s.ty.as_ref(), Some(val));
                    self.track_string_var(&s.name, s.ty.as_ref(), Some(val));
                    if is_resident_preserving { self.suppress_resident_materialize = true; }
                    let actor_rhs = self.actor_literal(s.ty.as_ref(), val);
                    let rhs_is_resident_var = matches!(&val.kind, ExprKind::Var(v) if self.resident_locals.contains(v.as_str()));
                    let rhs = if let Some(r) = actor_rhs {
                        r
                    } else if is_resident_preserving && !is_materializing_call {
                        if rhs_is_resident_var { format!("{}.clone()", self.expr(val)) } else { format!("BoringKernelArg::Host({})", self.expr(val)) }
                    } else {
                        self.expr_for_type(s.ty.as_ref(), val)
                    };
                    self.line(&format!("{} {}{} = {};", binding, crate::transpiler::helpers::escape_rust_keyword(&s.name), ty_ann, rhs));
                } else {
                    self.track_dict_var(&s.name, s.ty.as_ref(), None);
                    self.track_actor_var(&s.name, s.ty.as_ref(), None);
                    self.track_string_var(&s.name, s.ty.as_ref(), None);
                    self.line(&format!("{} {}{};", binding, crate::transpiler::helpers::escape_rust_keyword(&s.name), ty_ann));
                }
            }
            // `let (a, b, c) = expr` — see `cuda::host`'s identical case for the
            // full rationale and scope limit.
            Stmt::LetDestructure(s) => {
                let binding = if s.binding.is_mutable() { "let mut" } else { "let" };
                let names: Vec<String> = s.bindings.iter().map(|b| crate::transpiler::helpers::escape_rust_keyword(&b.name)).collect();
                let rhs = self.expr(&s.value);
                self.line(&format!("{} ({}) = {};", binding, names.join(", "), rhs));
                if let ExprKind::Call(callee, _) = &s.value.kind {
                    if let ExprKind::Var(fn_name) = &callee.kind {
                        if let Some(flags) = self.fn_returns_resident_tuple.get(fn_name).cloned() {
                            for (i, b) in s.bindings.iter().enumerate() {
                                if flags.get(i).copied().unwrap_or(false)
                                    && b.ty.as_ref().is_some_and(|t| t.gpu_resident_qual().is_some())
                                    && b.name != "_"
                                {
                                    self.resident_locals.insert(b.name.clone());
                                }
                            }
                        }
                    }
                }
            }
            // Non-tail-position `match` — see `cuda::host`'s identical case.
            Stmt::Match(m) => {
                let s = self.emit_match_expr(m);
                self.line(&format!("{};", s));
            }
            Stmt::Expr(e) => {
                match &e.kind {
                    ExprKind::Assign(lhs, rhs) => {
                        if let ExprKind::Index(obj, idx) = &lhs.kind {
                            // `dict[key] = v` / `self.field[key] = v` → HashMap::insert.
                            // See `cuda::host`'s identical case for the full rationale.
                            if self.is_dict_obj(obj) {
                                let obj_s = self.expr(obj);
                                let idx_s = self.expr(idx);
                                let idx_s = if matches!(idx.kind, ExprKind::Str(_)) && self.is_actor_coll(obj) { if matches!(obj.kind, ExprKind::Field(..)) { format!("std::sync::Arc::<str>::from({idx_s})") } else { format!("{idx_s}.to_string()") } } else { idx_s };
                                let rhs_s = self.actor_store_rhs(obj, rhs);
                                self.line(&format!("{}.insert(({}).clone(), ({}).clone());", obj_s, idx_s, rhs_s));
                                return;
                            }
                            // Plain array index assignment -- built directly rather
                            // than via `self.expr(lhs)`, which routes through the
                            // `Index` READ case (now appending `.clone()` for by-ref-
                            // safe reads). See `cuda::host`'s identical case.
                            let obj_s = self.expr(obj);
                            let idx_s = self.expr(idx);
                            let rhs_s = self.actor_store_rhs(obj, rhs);
                            self.line(&format!("{}[({}) as usize] = {};", obj_s, idx_s, rhs_s));
                            return;
                        }
                        let l = self.emit_assign_target(lhs);
                        let r = self.emit_assign_rhs(lhs, rhs);
                        self.line(&format!("{} = {};", l, r));
                    }
                    _ => {
                        let s = self.expr(e);
                        self.line(&format!("{};", s));
                    }
                }
            }
            Stmt::Return(r) => {
                if let Some(val) = &r.value {
                    let s = match self.in_resident_return.clone() {
                        Some(_) if self.try_resident_field_expr(val).is_some() => {
                            self.try_resident_field_expr(val).unwrap()
                        }
                        Some(elem) => {
                            let s = self.expr(val);
                            format!("BoringKernelArg::Host(({}).iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>())", s)
                        }
                        None => self.expr(val),
                    };
                    if self.in_throws { self.line(&format!("return Ok({});", s)); }
                    else { self.line(&format!("return {};", s)); }
                } else if self.in_throws {
                    self.line("return Ok(());");
                } else {
                    self.line("return;");
                }
            }
            // `guard <cond> else throw "..."` — see `cuda::host`'s identical case for
            // the full rationale and scope limit (only `GuardCond::Expr` is handled).
            Stmt::Guard(g) => match &g.cond {
                GuardCond::Expr(cond) => {
                    let c = self.expr(cond);
                    self.line(&format!("if !({}) {{", c));
                    self.indent += 1;
                    for s in &g.else_body { self.emit_stmt(s); }
                    self.indent -= 1;
                    self.line("}");
                }
                GuardCond::Clauses(clauses) => {
                    for clause in clauses {
                        match clause {
                            CondClause::Let(name, value) => {
                                let value = self.expr(value);
                                self.line(&format!("let Some({name}) = {value} else {{"));
                                self.indent += 1;
                                for s in &g.else_body {
                                    self.emit_stmt(s);
                                }
                                self.indent -= 1;
                                self.line("};");
                            }
                            CondClause::Expr(cond) => {
                                let c = self.expr(cond);
                                self.line(&format!("if !({c}) {{"));
                                self.indent += 1;
                                for s in &g.else_body {
                                    self.emit_stmt(s);
                                }
                                self.indent -= 1;
                                self.line("}");
                            }
                            CondClause::LetPat(_, _) => {
                                {
                                    let (line, col) = stmt.line_col();
                                    crate::transpiler::helpers::report_unsupported(line, col,
                                        "`guard let` is not supported in Metal host code — use `guard <cond> else:` with an explicit check");
                                }
                            }
                        }
                    }
                }
            },
            // `throw "msg"` — see `cuda::host`'s identical case.
            Stmt::Throw(t) => {
                if self.in_throws {
                    let msg = t.value.as_ref().map(|v| self.expr(v)).unwrap_or_else(|| "\"error\"".into());
                    self.line(&format!("return Err(({}).into());", msg));
                } else {
                    let msg = t.value.as_ref().map(|v| self.expr(v)).unwrap_or_else(|| "\"error\"".into());
                    self.line(&format!("panic!(\"{{}}\", {});", msg));
                }
            }
            Stmt::If(i) => {
                for (idx, (cond, body)) in i.branches.iter().enumerate() {
                    let c = self.expr(cond);
                    if idx == 0 { self.line(&format!("if {} {{", c)); }
                    else        { self.line(&format!("}} else if {} {{", c)); }
                    self.indent += 1;
                    for s in body { self.emit_stmt(s); }
                    self.indent -= 1;
                }
                if let Some(else_body) = &i.else_body {
                    self.line("} else {");
                    self.indent += 1;
                    for s in else_body { self.emit_stmt(s); }
                    self.indent -= 1;
                }
                self.line("}");
            }
            Stmt::While(w) => {
                let cond = self.expr(&w.condition);
                self.line(&format!("while {} {{", cond));
                self.indent += 1;
                for s in &w.body { self.emit_stmt(s); }
                self.indent -= 1;
                self.line("}");
            }
            Stmt::For(f) => {
                let is_enumerate = f.vars.len() >= 2;
                let var = if is_enumerate {
                    format!("({}, {})", crate::transpiler::helpers::escape_rust_keyword(&f.vars[0]), crate::transpiler::helpers::escape_rust_keyword(&f.vars[1]))
                } else {
                    f.vars.first().map(|v| crate::transpiler::helpers::escape_rust_keyword(v)).unwrap_or_else(|| "_i".into())
                };
                match &f.iterable.kind {
                    ExprKind::Range { start, end, inclusive } => {
                        let lo = self.expr(start);
                        let hi = self.expr(end);
                        let range = if *inclusive { format!("{}..={}", lo, hi) } else { format!("{}..{}", lo, hi) };
                        self.line(&format!("for {} in {} {{", var, range));
                    }
                    _ => {
                        let iter = self.expr(&f.iterable);
                        // `.iter().cloned()` regardless of owned/by-ref -- see
                        // `cuda::host`'s identical fix for the full rationale.
                        if is_enumerate {
                            self.line(&format!("for {} in {}.iter().cloned().enumerate() {{", var, iter));
                        } else {
                            self.line(&format!("for {} in {}.iter().cloned() {{", var, iter));
                        }
                    }
                }
                self.indent += 1;
                for s in &f.body { self.emit_stmt(s); }
                self.indent -= 1;
                self.line("}");
            }
            Stmt::Break(_label, _val) => self.line("break;"),
            Stmt::Continue(_label)    => self.line("continue;"),
            Stmt::Comment(_)          => {}
            Stmt::KernelBlock(kb) => self.emit_kernel_block(&kb.body),
            // `with <name>: <body>` — the general/std transpiler's emit_stmt.rs has a
            // full implementation (mutex/rwlock guard acquisition, direct-kernel-field
            // GPU materialization via `gpu_resident_vars`) that this Metal-specific
            // emitter has never had any equivalent of at all: every name Metal's own
            // scan tracks that machinery for (`var_mutex_types`/`var_rwlock_types`/
            // `gpu_resident_vars`) is simply empty here, so every `with` block silently
            // fell through to the catch-all `/* unsupported stmt */` below — dropping
            // its entire body, including any `print`/host-side use of the values it
            // opens. Confirmed via examples/mandelbrot_gpu.br and matrix_mul_gpu.br,
            // whose `with flat_image:` / `with c:` post-processing loops (the only
            // place either program ever prints/encodes its GPU result) vanished
            // entirely from `main()`, which is why the exact same kernel produced a
            // real Mandelbrot render under `boring run` but an all-black PPM once
            // actually compiled and run on real Metal hardware: the readback
            // (`k.read_image()`, emitted by the *separate* `.flatten()` call one
            // statement earlier) still ran and was correct, but the loop that would
            // have copied it into `pixels` never existed in the generated binary.
            // Every name this backend can appear in a `with` header today is already a
            // plain materialized local by construction (Metal has no lazy/resident
            // value that only becomes real inside a `with` block, unlike the general
            // backend) — `k.image` is only ever read via an explicit `.flatten()`/
            // direct index first (this is the documented, and only, Metal-target
            // pattern; see docs/array-multidim-types.md and examples/*_gpu.br), which
            // already performs the real GPU readback eagerly at that point. So unlike
            // the general backend, Metal's `with` needs no acquire/materialize/write-
            // back step of its own here — it can simply lower to a bare scope around
            // its body.
            Stmt::With(w) => {
                self.line("{");
                self.indent += 1;
                for s in &w.body { self.emit_stmt(s); }
                self.indent -= 1;
                self.line("}");
            }
            _ => { {
                    let (line, col) = stmt.line_col();
                    crate::transpiler::helpers::report_unsupported(line, col,
                        "this statement is not supported in Metal host code — use `let`/assignment/`if`/`for`/`while`/`return`/`throw`, \
                         and `guard <cond> else:` (not `guard let`)");
                } }
        }
    }

    fn emit_kernel_block(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            match stmt {
                Stmt::Expr(e) => {
                    if let Some(launch) = self.try_emit_kernel_launch_call(e) {
                        self.line(&format!("{launch};"));
                    } else {
                        let s = self.expr(e);
                        self.line(&format!("{s};"));
                    }
                }
                Stmt::Loop(l) => {
                    if self.screen_var.is_some() {
                        let body = l.body.clone();
                        self.emit_render_loop(&body);
                    } else {
                        self.line("loop {");
                        self.indent += 1;
                        for s in &l.body { self.emit_stmt(s); }
                        self.indent -= 1;
                        self.line("}");
                    }
                }
                other => self.emit_stmt(other),
            }
        }
    }

    fn try_emit_kernel_launch_call(&mut self, expr: &Expr) -> Option<String> {
        let ExprKind::Call(callee, args) = &expr.kind else { return None; };
        let ExprKind::Var(var_name) = &callee.kind else { return None; };
        let has_block = args.iter().any(|a| a.label.as_deref() == Some("block"));
        if !has_block { return None; }
        let is_kernel = self.var_kernel_type.contains_key(var_name.as_str())
            || self.kernel_names.contains(var_name.as_str());
        if !is_kernel { return None; }
        let kernel_type = self.var_kernel_type.get(var_name.as_str()).cloned()
            .or_else(|| Some(var_name.clone()));
        // Same array-or-labeled-array check as `emit_boring_launch`'s
        // `auto_grid_field` — this is an independent, duplicated copy of it (this
        // one decides whether to wrap the *call site's* grid arg in `Some(...)`,
        // that one decides the *callee signature's* `Option<...>` vs bare tuple)
        // and used to only check `Type::Array`/`Type::ArrayN`, never a labeled
        // array — so a kernel with only labeled-array fields got the `Option<...>`
        // signature from `emit_boring_launch` but a bare, un-`Some`-wrapped tuple
        // argument here, a guaranteed E0308 at every call site (confirmed via
        // examples/matrix_mul_gpu.br's explicit `k(block = ..., grid = (2, 2))`).
        let auto_grid = kernel_type
            .as_ref()
            .and_then(|t| self.kernel_decls.get(t))
            .map(|decl| decl.fields.iter().any(|f|
                matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface)
                && (matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || f.ty.as_labeled_array().is_some())))
            .unwrap_or(false);
        let block = args.iter().find(|a| a.label.as_deref() == Some("block"))
            .map(|a| self.dim3_expr(&a.value))
            .unwrap_or_else(|| "(1, 1, 1)".into());
        let grid: String = if let Some(g) = args.iter().find(|a| a.label.as_deref() == Some("grid")) {
            if auto_grid { format!("Some({})", self.dim3_expr(&g.value)) }
            else { self.dim3_expr(&g.value) }
        } else if auto_grid { "None".into() } else { "(1, 1, 1)".into() };
        // Metal is synchronous (&mut self, no move needed — wait_until_completed inside).
        // In render loop closures, ? is unavailable — use expect() instead.
        let launch = if self.in_render_loop {
            format!("{var_name}.__boring_launch({block}, {grid}, &[]).expect(\"kernel launch failed\")")
        } else {
            format!("{var_name}.__boring_launch({block}, {grid}, &[])?")
        };
        Some(launch)
    }

    fn emit_fn_tail_block(&mut self, stmts: &[Stmt], ret_is_unit: bool) {
        let len = stmts.iter().rposition(|s| !matches!(s, Stmt::Comment(_))).map_or(0, |i| i + 1);
        if len == 0 {
            if self.in_throws && ret_is_unit {
                self.line("Ok(())");
            }
            return;
        }
        for (idx, s) in stmts.iter().enumerate().take(len) {
            if idx + 1 == len {
                self.emit_fn_tail_stmt(s, ret_is_unit);
            } else {
                self.emit_stmt(s);
            }
        }
    }

    fn emit_fn_tail_stmt(&mut self, stmt: &Stmt, ret_is_unit: bool) {
        if self.in_throws {
            if let Stmt::Expr(e) = stmt {
                let wrapped = if let Some(tuple) = self.try_resident_tuple_expr(e) {
                    tuple
                } else if self.in_resident_return.is_some() {
                    if let Some(resident) = match &e.kind { ExprKind::Var(name) if self.resident_locals.contains(name.as_str()) => Some(format!("{}.clone()", name)), _ => None }.or_else(|| self.try_resident_field_expr(e)) {
                        resident
                    } else {
                        let s = self.expr(e);
                        let elem = self.in_resident_return.clone().unwrap();
                        format!("BoringKernelArg::Host(({}).iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>())", s)
                    }
                } else {
                    self.expr(e)
                };
                self.line(&format!("Ok({})", wrapped));
                return;
            }
        } else if let Some(elem) = self.in_resident_return.clone() {
            if let Stmt::Expr(e) = stmt {
                let wrapped = if let Some(resident) = match &e.kind { ExprKind::Var(name) if self.resident_locals.contains(name.as_str()) => Some(format!("{}.clone()", name)), _ => None }.or_else(|| self.try_resident_field_expr(e)) {
                    resident
                } else {
                    let s = self.expr(e);
                    format!("BoringKernelArg::Host(({}).iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>())", s)
                };
                self.line(&wrapped);
                return;
            }
        }
        if let Stmt::If(i) = stmt {
            if let Some(else_body) = &i.else_body {
                for (idx, (cond, body)) in i.branches.iter().enumerate() {
                    let c = self.expr(cond);
                    if idx == 0 { self.line(&format!("if {} {{", c)); }
                    else        { self.line(&format!("}} else if {} {{", c)); }
                    self.indent += 1;
                    self.emit_fn_tail_block(body, ret_is_unit);
                    self.indent -= 1;
                }
                self.line("} else {");
                self.indent += 1;
                self.emit_fn_tail_block(else_body, ret_is_unit);
                self.indent -= 1;
                self.line("}");
                return;
            }
        }
        self.emit_stmt_last(stmt);
        if self.in_throws && ret_is_unit
            && !matches!(stmt, Stmt::Expr(_) | Stmt::Return(_) | Stmt::Throw(_) | Stmt::Match(_))
        {
            self.line("Ok(())");
        }
    }

    fn emit_stmt_last(&mut self, stmt: &Stmt) {
        if let Stmt::Expr(e) = stmt {
            let s = self.expr(e);
            self.line(&s);
        } else if let Stmt::Match(m) = stmt {
            // No trailing `;` — see `cuda::host`'s identical case.
            let s = self.emit_match_expr(m);
            self.line(&s);
        } else {
            self.emit_stmt(stmt);
        }
    }

    /// `match <subject>: <arm> ...`. See `cuda::host`'s identical function for
    /// the full rationale and scope this covers.
    fn emit_match_expr(&mut self, m: &MatchStmt) -> String {
        let needs_as_str = m.arms.iter().any(|a| a.patterns.iter().any(|p| matches!(p, Pattern::Lit(LitPattern::Str(_)))));
        let subj = self.expr(&m.subject);
        let subj = if needs_as_str { format!("{}.as_str()", subj) } else { subj };
        let mut out = format!("match {} {{\n", subj);
        for arm in &m.arms {
            let pats: Vec<String> = arm.patterns.iter().map(|p| self.emit_pattern(p)).collect();
            let guard_s = arm.guard.as_ref().map(|g| format!(" if {}", self.expr(g))).unwrap_or_default();
            let body_s = match &arm.body {
                MatchBody::Expr(e) => self.expr(e),
                MatchBody::Block(stmts) => self.emit_sub_block(stmts),
            };
            out.push_str(&format!("    {}{} => {{ {} }}\n", pats.join(" | "), guard_s, body_s));
        }
        out.push('}');
        out
    }

    /// See `cuda::host`'s identical function.
    fn emit_pattern(&mut self, p: &Pattern) -> String {
        match p {
            Pattern::Wildcard => "_".into(),
            Pattern::Bind(name) => crate::transpiler::helpers::escape_rust_keyword(name),
            Pattern::Lit(lit) => match lit {
                LitPattern::Int(n) => n.to_string(),
                LitPattern::Float(f) => format!("{}", f),
                LitPattern::Str(s) => format!("\"{}\"", s),
                LitPattern::Bool(b) => b.to_string(),
                LitPattern::Nil => "None".into(),
            },
            Pattern::None => "None".into(),
            Pattern::Some(inner) => format!("Some({})", self.emit_pattern(inner)),
            Pattern::Tuple(elems) => {
                let s: Vec<String> = elems.iter().map(|e| self.emit_pattern(e)).collect();
                format!("({})", s.join(", "))
            }
            Pattern::Variant(name, subs) => {
                let qualified = self.variant_to_enum.get(name.as_str())
                    .map(|e| format!("{}::{}", e, name))
                    .unwrap_or_else(|| name.clone());
                if subs.is_empty() {
                    qualified
                } else {
                    let s: Vec<String> = subs.iter().map(|sp| self.emit_pattern(sp)).collect();
                    format!("{}({})", qualified, s.join(", "))
                }
            }
        }
    }

    /// The declared Rust parameter types of the general pass's `fn name(...)`; empty when unknown.
    fn general_fn_param_types(&self, name: &str) -> Vec<String> {
        general_fn_param_types(&self.general_code_text, name)
    }

    /// The parameter modes of method `method` of the struct value `recv` (a setup value of a
    /// struct type), read back from the generated `impl`; `None` when it is not such a call.
    fn setup_method_modes(&self, recv: &Expr, method: &str) -> Option<Vec<&'static str>> {
        let ExprKind::Var(n) = &recv.kind else { return None };
        let (_, ty) = self.setup_fields.iter().find(|(f, _)| f == n)?;
        general_impl_method_sig(&self.general_code_text, ty.trim_start_matches('&'), method).map(|(modes, _)| modes)
    }

    /// A method call on a value of a user struct whose `impl` the general pass emitted
    /// (`m.step(x)`, `m` a `Model` local): each argument passed the way the generated
    /// signature takes it, and a `throws` method `?`-propagated from a `throws` caller.
    /// `None` when the receiver's struct or the method isn't known.
    fn general_struct_method_call(&mut self, obj: &Expr, method: &str, args: &[Arg]) -> Option<String> {
        let ty = self.tenv.expr_struct_name(obj, self.self_type.as_deref())?;
        let (modes, returns_result) = general_impl_method_sig(&self.general_code_text, &ty, method)?;
        if modes.len() != args.len() { return None; }
        let args_s: Vec<String> = args.iter().zip(&modes).map(|(a, mode)| {
            let v = self.expr(&a.value);
            match *mode {
                "&mut" => format!("&mut {v}"),
                "&" => format!("&{v}"),
                "box" => format!("Box::new({v})"),
                "f64" => format!("(({v}) as f64)"),
                "f32" => format!("(({v}) as f32)"),
                _ if matches!(&a.value.kind, ExprKind::Var(_)) => format!("{v}.clone()"),
                _ => v,
            }
        }).collect();
        let call = format!("{}.{method}({})", self.expr(obj), args_s.join(", "));
        Some(if returns_result && self.in_throws { format!("{call}?") } else { call })
    }

    /// Emit `stmts` through a fresh sub-emitter sharing this one's tracking
    /// state, returning the rendered body as a Rust block-expression string.
    /// See `cuda::host`'s identical function.
    fn emit_sub_block(&mut self, stmts: &[Stmt]) -> String {
        let mut sub = HostEmitter {
            out: String::new(),
            indent: 0,
            kernel_names: self.kernel_names.clone(),
            kernel_decls: self.kernel_decls.clone(),
            var_kernel_type: self.var_kernel_type.clone(),
            top_level_scalars: self.top_level_scalars.clone(),
            global_statics: self.global_statics.clone(),
            fn_locals: self.fn_locals.clone(),
            screen_var: self.screen_var.clone(),
            screen_width_expr: self.screen_width_expr.clone(),
            screen_height_expr: self.screen_height_expr.clone(),
            screen_title: self.screen_title.clone(),
            screen_on_demand: self.screen_on_demand,
            setup_fields: self.setup_fields.clone(),
            in_render_loop: self.in_render_loop,
            dict_vars: self.dict_vars.clone(),
            actor_coll_vars: self.actor_coll_vars.clone(),
            actor_vars: self.actor_vars.clone(),
            dict_fields: self.dict_fields.clone(),
            string_vars: self.string_vars.clone(),
            string_fields: self.string_fields.clone(),
            gpu_fields: self.gpu_fields.clone(),
            string_rust_type: self.string_rust_type.clone(),
            fn_throws: self.fn_throws.clone(),
            in_throws: self.in_throws,
            variant_to_enum: self.variant_to_enum.clone(),
            fn_ref_params: self.fn_ref_params.clone(),
            general_code_text: self.general_code_text.clone(),
            event_vars: self.event_vars.clone(),
            struct_names: self.struct_names.clone(),
            init_buffer_elems: self.init_buffer_elems.clone(),
            struct_field_names: self.struct_field_names.clone(),
            struct_method_names: self.struct_method_names.clone(),
            self_type: self.self_type.clone(),
            tenv: self.tenv.clone(),
            fixed_var_types: self.fixed_var_types.clone(),
            fixed_var_inits: self.fixed_var_inits.clone(),
            ref_params: self.ref_params.clone(),
            in_resident_return: self.in_resident_return.clone(),
            fn_returns_resident: self.fn_returns_resident.clone(),
            fn_returns_resident_tuple: self.fn_returns_resident_tuple.clone(),
            in_resident_tuple_return: self.in_resident_tuple_return.clone(),
            fn_float_array_params: self.fn_float_array_params.clone(),
            fn_gpu_array_params: self.fn_gpu_array_params.clone(),
            fn_gpu_array_mut_params: self.fn_gpu_array_mut_params.clone(),
            mut_gpu_params: self.mut_gpu_params.clone(),
            f64_array_locals: self.f64_array_locals.clone(),
            resident_locals: self.resident_locals.clone(),
            fn_gpu_borrow_params: self.fn_gpu_borrow_params.clone(),
            borrowed_gpu_params: self.borrowed_gpu_params.clone(),
            suppress_resident_materialize: self.suppress_resident_materialize,
            last_use_sites: self.last_use_sites.clone(),
        };
        let last = stmts.len().saturating_sub(1);
        for (i, st) in stmts.iter().enumerate() {
            if i == last { sub.emit_stmt_last(st); } else { sub.emit_stmt(st); }
        }
        format!("{{ {} }}", sub.out.trim())
    }

    /// True when `obj.member` (`obj` being `self`) resolves to a real declared
    /// field or method of `self`'s own struct type, i.e. `member` must NOT be
    /// shadowed by a builtin (`.length`/`.count` → `.len() as isize`). Only
    /// guards the `self.*` case — mirrors the general/std transpiler's
    /// identical, equally `self`-scoped guard (`emit_expr_field`/
    /// `emit_expr_owned`). See `struct_field_names`'s doc for the full
    /// rationale.
    fn is_real_self_member(&self, obj: &Expr, member: &str) -> bool {
        (matches!(&obj.kind, ExprKind::Var(v) if v == "self")
            && self.self_type.as_deref().is_some_and(|t| {
                self.struct_field_names.get(t).is_some_and(|f| f.contains(member))
                    || self.struct_method_names.get(t).is_some_and(|m| m.contains(member))
            }))
            || self.tenv.is_real_member(obj, member, self.self_type.as_deref())
    }

    // ── Expressions ────────────────────────────────────────────────────────────

    fn expr(&mut self, e: &Expr) -> String {
        match &e.kind {
            ExprKind::Int(n)    => n.to_string(),
            ExprKind::Float(f)  => {
                let s = format!("{}", f);
                if s.contains('.') || s.contains('e') { s } else { format!("{}.0", s) }
            }
            ExprKind::Bool(b)   => if *b { "true".into() } else { "false".into() },
            // A bare CR is not allowed inside a Rust string literal (`"\r"` arrives decoded).
            ExprKind::Str(s)    => format!("\"{}\"", s.replace('\r', "\\r")),
            ExprKind::Nil       => "None".into(),
            ExprKind::Void      => "()".into(),
            ExprKind::Var(name) => {
                // Inline top-level scalars when referenced inside kernel new()
                // where they are not in scope as Rust local variables.
                if let (Some(is_mut), false) = (self.global_statics.get(name), self.fn_locals.contains(name)) {
                    let st = name.to_uppercase();
                    return if *is_mut {
                        format!("{{ let __a = {st}.lock().unwrap_or_else(|e| e.into_inner()).clone(); __a }}")
                    } else {
                        st
                    };
                }
                self.top_level_scalars.get(name).cloned().unwrap_or_else(|| crate::transpiler::helpers::escape_rust_keyword(name))
            }

            ExprKind::BinOp(op, lhs, rhs) if self.fixed_binop_fmt(op, lhs, rhs).is_some() => {
                // An untyped literal next to a fixed-point operand folds to the raw integer.
                let f = self.fixed_binop_fmt(op, lhs, rhs).unwrap();
                format!("({} {} {})", self.fixed_operand(lhs, &f), binop_rust(op), self.fixed_operand(rhs, &f))
            }
            ExprKind::BinOp(op, lhs, rhs) => {
                let mut l = self.expr(lhs);
                let mut r = self.expr(rhs);
                if let Some((left, right)) = crate::transpiler::host_types::gpu_host_float16_binop_operands(lhs, l.clone(), rhs, r.clone()) {
                    l = left;
                    r = right;
                }
                {
                    if matches!(op, BinOp::Is | BinOp::IsNot) {
                        crate::transpiler::helpers::report_unsupported(e.line, e.col,
                            "`is` / `is not` is not supported in Metal host code — compare with `==` / `!=`");
                    }
                    format!("({} {} {})", l, binop_rust(op), r)
                }
            }
            ExprKind::UnaryOp(op, operand) => {
                let v = self.expr(operand);
                format!("({}{})", unaryop_rust(op), v)
            }
            ExprKind::Assign(lhs, rhs) => {
                let l = self.emit_assign_target(lhs);
                let r = self.emit_assign_rhs(lhs, rhs);
                format!("({} = {})", l, r)
            }
            ExprKind::Index(arr, idx) => {
                if let ExprKind::Field(obj, field) = &arr.kind {
                    if let ExprKind::Var(obj_name) = &obj.kind {
                        if let Some(read_call) = self.try_gpu_field_read(obj_name, field) {
                            let i = self.expr(idx);
                            return format!("{}[{} as usize]", read_call, i);
                        }
                    }
                }
                // Dict-typed receiver (`vocab[key]`, `self.vocab[key]`) → HashMap::get,
                // not Vec-style index. See `cuda::host`'s identical case for the full
                // rationale (this is the "Metal only, worse" dict bug this fixes).
                if self.is_dict_obj(arr) {
                    let obj_s = self.expr(arr);
                    let key_s = self.expr(idx);
                    return format!("{}.get(&({})).cloned()", obj_s, key_s);
                }
                // String-typed receiver (`s[i]`, `s[a..<b]`) -- Rust's `str`/`String`
                // has no `Index<usize>` (UTF-8 isn't O(1) per-byte) and no `.to_vec()`,
                // so the generic Vec-style codegen below doesn't compile at all against
                // it (`the type str cannot be indexed by usize`) -- char-safe access via
                // `.chars()` instead. See `cuda::host`'s identical case for the full
                // rationale, and `emit_expr.rs`'s `emit_expr_index` for the general/std
                // backend's version of this (which this backend's own custom emitter,
                // used for kernel-touching functions only, doesn't share code with).
                if self.is_str_obj(arr) {
                    let obj_s = self.expr(arr);
                    if let ExprKind::SliceRange { start, end, inclusive } = &idx.kind {
                        let lo_s = start.as_deref().map(|e| format!("({}) as usize", self.expr(e)));
                        let hi_s = end.as_deref().map(|e| format!("({}) as usize", self.expr(e)));
                        return match (lo_s, hi_s) {
                            (Some(lo), Some(hi)) if *inclusive =>
                                format!("{obj_s}.chars().skip({lo}).take({hi}+1-{lo}).collect::<String>()"),
                            (Some(lo), Some(hi)) =>
                                format!("{obj_s}.chars().skip({lo}).take({hi}-{lo}).collect::<String>()"),
                            (Some(lo), None) => format!("{obj_s}.chars().skip({lo}).collect::<String>()"),
                            (None, Some(hi)) if *inclusive =>
                                format!("{obj_s}.chars().take({hi}+1).collect::<String>()"),
                            (None, Some(hi)) => format!("{obj_s}.chars().take({hi}).collect::<String>()"),
                            (None, None) => format!("{obj_s}.chars().collect::<String>()"),
                        };
                    }
                    let idx_s = format!("({}) as usize", self.expr(idx));
                    return format!(
                        "{obj_s}.chars().nth({idx_s}).expect(\"string index out of bounds\").to_string()"
                    );
                }
                // Slice: a[M..<N] / a[..<N] / a[M..] / a[..] -- a proper Rust range index
                // returning an owned Vec. See `cuda::host`'s identical case for the full
                // rationale (this is the `layer_norm_seq` slice-indexing bug this fixes).
                if let ExprKind::SliceRange { start, end, inclusive } = &idx.kind {
                    let obj_s = self.expr(arr);
                    let start_s = start.as_deref().map(|e| format!("({}) as usize", self.expr(e)));
                    let end_s   = end.as_deref().map(|e| format!("({}) as usize", self.expr(e)));
                    let dots = if *inclusive { "..=" } else { ".." };
                    let range_s = match (start_s, end_s) {
                        (Some(s), Some(e)) => format!("{s}{dots}{e}"),
                        (Some(s), None)    => format!("{s}.."),
                        (None, Some(e))    => format!("{dots}{e}"),
                        (None, None)       => "..".to_string(),
                    };
                    return format!("{}[{}].to_vec()", obj_s, range_s);
                }
                // Plain read: `.clone()` unconditionally after indexing -- see
                // `cuda::host`'s identical case for the full rationale.
                // `Stmt::Expr(Assign(..))` bypasses this case entirely for an
                // assignment TARGET.
                format!("{}[{} as usize].clone()", self.expr(arr), self.expr(idx))
            }
            ExprKind::Field(obj, field) if self.actor_place(obj).is_some() => {
                let p = self.actor_place(obj).unwrap();
                format!("{{ let __a = {}.lock().unwrap().{}.clone(); __a }}", p, field)
            }
            ExprKind::Field(obj, field) => {
                // Input members of the shared runtime (`screen.text`, `.shift`, `.focused`, `screen.mouse.scroll_y`, ...).
                // `screen.touch.x` / `.y` and `screen.touchAt(i).x` / `.y`.
                match &obj.kind {
                    ExprKind::Field(inner, t) if t == "touch"
                        && matches!(&inner.kind, ExprKind::Var(sv) if self.screen_var.as_deref() == Some(sv.as_str())) =>
                    {
                        if let Some(e) = crate::transpiler::screen_input::touch_property(field, "boring_input") { return e; }
                    }
                    ExprKind::MethodCall(inner, m, margs) if m == "touchAt" && margs.len() == 1
                        && matches!(&inner.kind, ExprKind::Var(sv) if self.screen_var.as_deref() == Some(sv.as_str())) =>
                    {
                        let i = self.expr(&margs[0].value);
                        if let Some(e) = crate::transpiler::screen_input::touch_at_property(field, &i, "boring_input") { return e; }
                    }
                    _ => {}
                }
                if let ExprKind::Field(inner, mouse) = &obj.kind {
                    if let ExprKind::Var(sv) = &inner.kind {
                        if self.screen_var.as_deref() == Some(sv.as_str()) && mouse == "mouse" {
                            if let Some((e, _)) = crate::transpiler::screen_input::mouse_property(field, "boring_input") { return e; }
                        }
                    }
                }
                if let ExprKind::Var(sv) = &obj.kind {
                    if self.screen_var.as_deref() == Some(sv.as_str()) {
                        // String-valued members are plain `String`s here: this host's own string
                        // literals are `&str`, so `screen.text == "x"` compares like for like.
                        if let Some((e, _)) = crate::transpiler::screen_input::property(field, "boring_input") {
                            return e;
                        }
                        // `screen.key_events` as a value (`.length`, ...): this frame's key names.
                        if let Some(list) = crate::transpiler::screen_input::event_list_field(field) {
                            return format!("boring_input.{list}.clone()");
                        }
                    }
                }
                // `screen.mouse.x` / `.y` / `.left` / `.right` / `.middle` (Screen program only).
                if let ExprKind::Field(inner, mouse) = &obj.kind {
                    if let ExprKind::Var(sv) = &inner.kind {
                        if self.screen_var.as_deref() == Some(sv.as_str())
                            && mouse == "mouse"
                            && matches!(field.as_str(), "x" | "y" | "left" | "right" | "middle")
                        {
                            return format!("boring_mouse_{}", field);
                        }
                    }
                }
                if let ExprKind::Var(obj_name) = &obj.kind {
                    // screen.X → boring_screen_* variables
                    if self.screen_var.as_deref() == Some(obj_name.as_str()) {
                        return match field.as_str() {
                            "frame"     => "boring_frame".into(),
                            "time"      => "boring_start.elapsed().as_secs_f64()".into(),
                            "closed"    => "boring_screen_closed".into(),
                            "resized"   => "boring_screen_resized".into(),
                            "scale"     => "1.0f32".into(),
                            // no safe area on a desktop window (the wgpu host reads it on iOS)
                            "safeTop" | "safeLeft" | "safeBottom" | "safeRight" => "0isize".into(),
                            "width"     => "boring_screen_width".into(),
                            "height"    => "boring_screen_height".into(),
                            "dimension" => "Dimension(boring_screen_width as u32, boring_screen_height as u32)".into(),
                            other       => format!("boring_screen_{}", other),
                        };
                    }
                    if let Some(read_call) = self.try_gpu_field_read(obj_name, field) {
                        return read_call;
                    }
                    // `EnumName.Variant` → Rust's path-qualified `EnumName::Variant`.
                    // See `cuda::host`'s identical case for the full rationale.
                    if self.variant_to_enum.get(field.as_str()) == Some(obj_name) {
                        return format!("{}::{}", obj_name, field);
                    }
                }
                let o = self.expr(obj);
                if field == "length" || field == "count" {
                    if let ExprKind::Var(v) = &obj.kind {
                        if let Some(elem) = self.init_buffer_elems.get(v) {
                            return format!("({o}.length() as usize / mem::size_of::<{elem}>()) as isize");
                        }
                    }
                }
                // `.length` as a field (Boring style) → Rust `.len() as isize`,
                // unless `self` declares a real field by that name (see
                // `struct_field_names`'s doc — mirrors the general/std
                // transpiler's identical guard).
                if (field == "length" || field == "count") && !self.is_real_self_member(obj, field) {
                    return format!("{}.len() as isize", o);
                }
                format!("{}.{}", o, field)
            }
            ExprKind::Call(callee, args) => {
                // Consumed for THIS call only -- taken immediately, before any
                // nested `self.expr()` recursion into `args`, so a resident-
                // preserving call passed as an argument to this outer call
                // isn't incorrectly suppressed too. See its field doc.
                let __suppress_materialize = std::mem::take(&mut self.suppress_resident_materialize);
                // `abs(x)`/`sqrt(x)`/… → `(x).abs()`/`(x).sqrt()`/…
                if let ExprKind::Var(name) = &callee.kind {
                    if let Some(arg) = args.first() {
                        let inner = self.expr(&arg.value);
                        if let Some(call) = crate::transpiler::host_types::gpu_host_math_builtin(name, &arg.value, &inner) {
                            return call;
                        }
                    }
                }
                // `float(expr)`/`float64(expr)` → `expr as f32` (Metal is f32-only —
                // see `msl_unsupported_f64` in device.rs for the device-side rejection
                // of a real `float64` field; this host-side helper narrows the same
                // way it always has, unaffected by that new device-side error).
                // `float32(expr)` → `expr as f32` too, natively (no narrowing at all).
                if let ExprKind::Var(name) = &callee.kind {
                    if name == "float16" || name == "f16" {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            return if crate::transpiler::host_types::gpu_host_expr_is_float16(&arg.value) {
                                inner
                            } else {
                                format!("half::f16::from_f32(({}) as f32)", inner)
                            };
                        }
                    }
                    if name == "float" || name == "float64" || name == "float32" {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            return if crate::transpiler::host_types::gpu_host_expr_is_float16(&arg.value) {
                                format!("f32::from({inner})")
                            } else {
                                format!("({inner} as f32)")
                            };
                        }
                    }
                }
                // `int(expr)` → `expr as isize`
                if let ExprKind::Var(name) = &callee.kind {
                    if name == "int" {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            return if crate::transpiler::host_types::gpu_host_expr_is_float16(&arg.value) {
                                format!("(f32::from({inner}) as isize)")
                            } else {
                                format!("({inner} as isize)")
                            };
                        }
                    }
                }
                // `uint(expr)` → `expr as usize`
                if let ExprKind::Var(name) = &callee.kind {
                    if name == "uint" {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            return if crate::transpiler::host_types::gpu_host_expr_is_float16(&arg.value) {
                                format!("(f32::from({inner}) as usize)")
                            } else {
                                format!("({inner} as usize)")
                            };
                        }
                    }
                }
                // Fixed-width numeric cast-calls (`uint8(x)`, `int16(x)`, ...) — this host
                // codegen only hand-duplicated `float`/`float64`/`float32`/`int`/`uint`
                // above, missing every other width the general/std transpiler supports
                // (emit_expr.rs's identical `"int" | "uint" | "uint8" | ...` match arm) —
                // `uint8(b)` fell through to a plain, unrecognized function call
                // (`uint8(b)`, undefined in Rust — E0425) instead of `(b as u8)`,
                // confirmed via examples/mandelbrot_gpu.br's PPM byte-encoding step.
                if let ExprKind::Var(name) = &callee.kind {
                    if matches!(name.as_str(),
                        "uint8" | "int8" | "int16" | "int32" | "int64" | "int128"
                        | "uint16" | "uint32" | "uint64" | "uint128")
                    {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            let rust_ty = crate::transpiler::helpers::normalize_type_name(name, false);
                            return if crate::transpiler::host_types::gpu_host_expr_is_float16(&arg.value) {
                                format!("(f32::from({inner}) as {rust_ty})")
                            } else {
                                format!("({inner} as {rust_ty})")
                            };
                        }
                    }
                }
                // `ord(c)` — char/string → isize (Boring built-in)
                if let ExprKind::Var(name) = &callee.kind {
                    if name == "ord" {
                        if let Some(arg) = args.first() {
                            let inner = self.expr(&arg.value);
                            return format!("({} as isize)", inner);
                        }
                    }
                }
                // `Scale(data)` → `Scale::new(boring_metal_device(), data)?`. Kernel
                // constructors always need OWNED args -- if an argument is one of
                // THIS function's own by-ref params, clone it back to owned first
                // (see `cuda::host`'s identical case).
                // `Dimension(screen.width, screen.height)` in the render loop: host ints are `isize`.
                if self.in_render_loop {
                    if let ExprKind::Var(name) = &callee.kind {
                        if name == "Dimension" && args.len() == 2 {
                            return format!("Dimension(({}) as u32, ({}) as u32)", self.expr(&args[0].value), self.expr(&args[1].value));
                        }
                    }
                }
                if let ExprKind::Var(name) = &callee.kind {
                    if self.kernel_names.contains(name.as_str()) {
                        let dev = if self.screen_var.is_some() {
                            "boring_device.clone()".to_string()
                        } else {
                            "boring_metal_device()".to_string()
                        };
                        let args_s = self.emit_kernel_ctor_args(name, &dev, args);
                        let all = std::iter::once(dev).chain(args_s).collect::<Vec<_>>();
                        return if self.in_render_loop {
                            format!("{}::new({}).expect(\"kernel construction failed\")", name, all.join(", "))
                        } else {
                            format!("{}::new({})?", name, all.join(", "))
                        };
                    }
                }
                // `print(expr)` → `println!(...)`, `warn(expr)` (and the other log levels) → `eprintln!("[WARN] ...")`
                if let ExprKind::Var(name) = &callee.kind {
                    if matches!(name.as_str(), "print" | "error" | "warn" | "info" | "debug" | "trace") {
                        let inner = args.first().map(|arg| self.expr(&arg.value));
                        if let Some(call) = host_display_builtin(name, inner) {
                            return call;
                        }
                    }
                }
                // `Layer(w, out)` -- a user struct: a literal, never a call of the struct name
                // (E0423). A resident-array field (`'kernel'global`/`'kernel'unified`) holds a
                // `BoringKernelArg`, so a host array wraps in `Host(..)`.
                if let ExprKind::Var(name) = &callee.kind {
                    if !self.kernel_names.contains(name.as_str()) {
                        let tenv = self.tenv.clone();
                        let mut render = |fty: &Type, v: &Expr| -> String {
                            if is_gpu_array_param(fty) {
                                if let ExprKind::Var(n) = &v.kind {
                                    if self.resident_locals.contains(n.as_str()) {
                                        return format!("{}.clone()", n);
                                    }
                                }
                                let elem = general_host_elem_type(fty.without_mut());
                            format!("BoringKernelArg::Host(({}).iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>())", self.expr(v))
                            } else {
                                self.coerce_call_arg(v, false)
                            }
                        };
                        if let Some(lit) = tenv.struct_ctor_call(name, args, &mut render) {
                            return lit;
                        }
                    }
                }
                // Ordinary function call -- coerce each argument to match the
                // callee's own by-ref/owned parameter convention. See
                // `cuda::host`'s identical case for the full rationale.
                // A wildcard-imported free function can retain its source module
                // as a `Field` here even though `self.expr(callee)` emits the
                // flattened function name. Its final field is still the signature
                // key used by the general pass.
                let callee_name = match &callee.kind {
                    ExprKind::Var(name) | ExprKind::Field(_, name) => Some(name.as_str()),
                    _ => None,
                };
                let ref_flags = callee_name.and_then(|n| self.fn_ref_params.get(n)).cloned();
                let general_param_types = callee_name
                    .map(|n| self.general_fn_param_types(n))
                    .unwrap_or_default();
                let float_flags = callee_name
                    .and_then(|n| self.fn_float_array_params.get(n))
                    .cloned();
                let gpu_flags = callee_name
                    .and_then(|n| self.fn_gpu_array_params.get(n))
                    .cloned();
                let mut_gpu_flags = callee_name
                    .and_then(|n| self.fn_gpu_array_mut_params.get(n))
                    .cloned();
                let borrow_gpu_flags = callee_name.and_then(|n| self.fn_gpu_borrow_params.get(n)).cloned();
                // `mut` GPU array arguments passed by `&mut`, with the callee's write
                // back into a host-array local copied back after the call:
                // (temp name, local name, device buffer element type).
                let mut write_backs: Vec<(String, String, String)> = Vec::new();
                let plain_params = callee_name.map(|n| general_plain_params(&self.general_code_text, n)).unwrap_or_default();
                let args_s: Vec<String> = args.iter().enumerate().map(|(i, a)| {
                    // A parameter the general pass emitted as plain host data (see `general_plain_params`).
                    if gpu_flags.as_ref().and_then(|f| f.get(i)).is_some_and(|e| e.is_some()) {
                        if let Some(takes_ref) = plain_params.get(i).copied().flatten() {
                            return self.coerce_call_arg(&a.value, takes_ref);
                        }
                    }
                    if let Some(elem) = gpu_flags.as_ref().and_then(|f| f.get(i)).and_then(|e| e.as_deref()) {
                        let mut_dev_elem = mut_gpu_flags.as_ref().and_then(|f| f.get(i)).and_then(|e| e.clone());
                        let is_mut_pos = mut_dev_elem.is_some();
                        let lend = !is_mut_pos && borrow_gpu_flags.as_ref().and_then(|f| f.get(i).copied()).unwrap_or(false);
                        if let ExprKind::Var(name) = &a.value.kind {
                            if self.resident_locals.contains(name.as_str()) {
                                if is_mut_pos { return if self.mut_gpu_params.contains(name.as_str()) { name.clone() } else { format!("&mut {}", name) }; }
                                if lend { return if self.borrowed_gpu_params.contains(name.as_str()) { name.clone() } else { format!("&{}", name) }; }
                                return format!("{}.clone()", name);
                            }
                            if is_mut_pos {
                                let tmp = format!("__boring_marg_{}", name);
                                write_backs.push((tmp.clone(), name.clone(), mut_dev_elem.clone().unwrap_or_default()));
                                return format!("&mut {}", tmp);
                            }
                        }
                        if matches!(&a.value.kind, ExprKind::Field(_, field) if self.gpu_fields.contains(field.as_str())) {
                            let value = self.expr(&a.value);
                            return if lend { format!("&{}", value) } else { value };
                        }
                        if is_mut_pos {
                            let value = self.expr(&a.value);
                            return format!("&mut BoringKernelArg::Host(({}).iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>())", value);
                        }
                        // Convert to the callee's own `BoringKernelArg<elem>` width
                        // (not a fixed `f64`): a `[float32]` param is
                        // `BoringKernelArg<f32>`.
                        let value = self.expr(&a.value);
                        if lend { return format!("&BoringKernelArg::Host(({}).iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>())", value); }
                        return format!("BoringKernelArg::Host(({}).iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>())", value);
                    }
                    // A `[float]` position on the callee expects `&Vec<f64>` (see
                    // `is_float_array_param`'s doc), but every value flowing
                    // through this backend's own kernel-touching functions is
                    // this backend's native OWNED `Vec<f32>` (params were
                    // shadow-rebound to it, see `emit_fn`) -- cast up and wrap
                    // in `&(...)` directly, bypassing `coerce_call_arg`'s
                    // ref/owned logic (which doesn't know about this width
                    // conversion).
                    if float_flags.as_ref().and_then(|f| f.get(i).copied()).unwrap_or(false) {
                        let s = self.expr(&a.value);
                        return format!("&(({}).iter().map(|&x| x as f64).collect::<Vec<f64>>())", s);
                    }
                    let param_ty = general_param_types.get(i).map(String::as_str).unwrap_or("");
                    if param_ty.starts_with("&mut ") {
                        return format!("&mut ({})", self.expr(&a.value));
                    }
                    let expects_ref = ref_flags.as_ref().and_then(|f| f.get(i).copied())
                        .unwrap_or_else(|| param_ty.starts_with('&'));
                    // `screen.key_events` / `key_up_events` (`Vec<String>` here) to a `[string]` parameter,
                    // and a float host value (`screen.time`, an `f64`) to a `float32` one.
                    if callee_name.is_some() {
                        let pty = general_param_types.get(i).cloned().unwrap_or_default();
                        if let ExprKind::Field(o, m) = &a.value.kind {
                            if matches!(&o.kind, ExprKind::Var(v) if Some(v.as_str()) == self.screen_var.as_deref()) {
                                if let Some(list) = crate::transpiler::screen_input::event_list_field(m) {
                                    let st = if pty.contains("Rc<str>") { "std::rc::Rc" } else { "std::sync::Arc" };
                                    let v = format!("boring_input.{list}.iter().map(|__k| {st}::<str>::from(__k.as_str())).collect::<Vec<_>>()");
                                    return if expects_ref { format!("&({v})") } else { v };
                                }
                                if m == "time" && pty.trim_start_matches('&') == "f32" {
                                    return format!("(({}) as f32)", self.expr(&a.value));
                                }
                            }
                        }
                    }
                    // A `string` parameter takes the generated crate's own string type; this host's
                    // literals and `screen.text` are `&str`/`String`.
                    let str_ty = callee_name
                        .and_then(|n| crate::transpiler::screen_input::string_params(&self.general_code_text, n).get(i).copied().flatten());
                    if let Some(ty) = str_ty {
                        if crate::transpiler::screen_input::is_host_str(&a.value, self.screen_var.as_deref(), &self.event_vars) {
                            let v = self.expr(&a.value);
                            let v = if matches!(&a.value.kind, ExprKind::Str(_)) { v } else { format!("{v}.as_str()") };
                            return crate::transpiler::screen_input::to_string_type(ty, &v);
                        }
                    }
                    self.coerce_call_arg(&a.value, expects_ref)
                }).collect();
                let fn_s = self.expr(callee);
                let call = format!("{}({})", fn_s, args_s.join(", "));
                // `?`-propagate a call to another free `throws` function. See
                // `cuda::host`'s identical case for the scope limit (does not cover
                // `throws` struct methods calling each other).
                let call = if self.in_throws && callee_name.is_some_and(|n| self.fn_throws.contains(n)) {
                    format!("{}?", call)
                } else {
                    call
                };
                // Interprocedural GPU residency: a call from one kernel-touching
                // function to another that returns `BoringKernelArg<T>` must
                // materialize the result -- UNLESS the caller explicitly asked
                // to keep it resident (`__suppress_materialize`, set by
                // `Stmt::Let` for a `'kernel'unified`-typed binding; see
                // `resident_locals`'s doc), in which case the plain `call`
                // (already typed `BoringKernelArg<T>` by `emit_fn`) is returned
                // as-is. See `cuda::host`'s identical case for the unconditional
                // (non-suppressible) version of this same rule.
                let call = self.wrap_mut_write_backs(&write_backs, gpu_flags.as_deref(), args, call);
                if __suppress_materialize {
                    return call;
                }
                if let Some(ret_ty) = callee_name.and_then(|n| self.fn_returns_resident.get(n)).cloned() {
                    // `general_host_elem_type` (not this backend's own
                    // `elem_rust_type`) -- must match `BoringKernelArg<T>`'s actual
                    // `T` (see `emit_fn`'s `resident_elem`), which is always the
                    // general pass's `f64` convention, not this backend's native
                    // `f32`.
                    let elem = general_host_elem_type(&ret_ty);
                    let device_elem = elem_rust_type(&ret_ty);
                    return format!(
                        "match {call} {{ BoringKernelArg::Resident(buf, _) => __boring_gpu_copy_d2h::<{device_elem}>(&__boring_gpu_device(), &__boring_gpu_queue(), &buf).iter().map(|&x| x as {elem}).collect::<Vec<{elem}>>(), BoringKernelArg::Host(v) => v }}"
                    );
                }
                call
            }
            ExprKind::GenericCall(callee, _type_args, args) => {
                // Turbofish type args are erased for this backend's host codegen,
                // same philosophy as the interpreter (`eval_expr_generic_call`'s
                // doc): a kernel struct's Rust field types don't depend on the
                // concrete const-generic values here (buffers are runtime-sized —
                // see `rust_type`'s `Type::ArrayNExpr` arm), so
                // `Blur<3, 1>(w, pixels, result)` should emit identically to a
                // plain `Blur(w, pixels, result)` call. Reuse the `Call` arm's
                // full logic (kernel-constructor detection, builtins, ordinary
                // calls) by re-dispatching as one, instead of duplicating it —
                // this case used to fall through to this function's `/* expr */`
                // catch-all default, a guaranteed syntax error (confirmed via
                // `linguist/samples/gpu.br`'s `Blur<3, 1>(...)` construction).
                self.expr(&Expr {
                    kind: ExprKind::Call(callee.clone(), args.clone()),
                    line: e.line, col: e.col, len: e.len,
                })
            }
            ExprKind::MethodCall(obj, method, args) if self.is_actor_coll(obj)
                && matches!(method.as_str(), "push" | "insert" | "append") && args.iter().any(|a| self.is_fresh_struct_ctor(&a.value)) =>
            {
                let recv = self.expr(obj);
                let args_s: Vec<String> = args.iter().map(|a| {
                    let v = self.expr(&a.value);
                    if self.is_fresh_struct_ctor(&a.value) { format!("std::sync::Arc::new(std::sync::Mutex::new({v}))") } else { v }
                }).collect();
                format!("{}.{}({})", recv, method, args_s.join(", "))
            }
            ExprKind::MethodCall(obj, method, args) if self.actor_place(obj).is_some() && !matches!(method.as_str(), "clone" | "lock") => {
                let p = self.actor_place(obj).unwrap();
                let args_s: Vec<String> = args.iter().map(|a| self.expr(&a.value)).collect();
                format!("{{ let __a = {}.lock().unwrap().{}({}); __a }}", p, method, args_s.join(", "))
            }
            ExprKind::MethodCall(obj, method, args) => {
                // Associated function on an external Rust type. The general emitter
                // lowers `File.create(path)` to `File::create(&*path)`; functions that
                // touch a GPU kernel are re-emitted here and must preserve that lowering.
                if let ExprKind::Var(type_name) = &obj.kind {
                    if type_name.chars().next().is_some_and(char::is_uppercase)
                        && !self.struct_names.contains(type_name.as_str())
                    {
                        let rust_method = camel_to_snake(method);
                        let args_s: Vec<String> = args
                            .iter()
                            .map(|a| {
                                let value = self.expr(&a.value);
                                if type_name == "File"
                                    && matches!(rust_method.as_str(), "open" | "create")
                                {
                                    format!("(&*{})", value)
                                } else {
                                    value
                                }
                            })
                            .collect();
                        return format!("{}::{}({})", type_name, rust_method, args_s.join(", "));
                    }
                }
                // A method of a struct value the setup code built (`pace.frame(rt, host, ..)`): each
                // argument is passed the way the method's generated signature takes it.
                if let Some(modes) = self.setup_method_modes(obj, method).filter(|m| m.len() == args.len()) {
                    let args_s: Vec<String> = args.iter().zip(&modes).map(|(a, mode)| {
                        let v = self.expr(&a.value);
                        match *mode {
                            "&mut" => format!("&mut {v}"),
                            "&" => format!("&{v}"),
                            "box" => format!("Box::new({v})"),
                            "f64" => format!("(({v}) as f64)"),
                            "f32" => format!("(({v}) as f32)"),
                            _ if matches!(&a.value.kind, ExprKind::Var(n) if self.setup_fields.iter().any(|(f, _)| f == n)) => format!("{v}.clone()"),
                            _ => v,
                        }
                    }).collect();
                    return format!("{}.{method}({})", self.expr(obj), args_s.join(", "));
                }
                if let Some(call) = self.general_struct_method_call(obj, method, args) {
                    return call;
                }
                if let ExprKind::Var(name) = &obj.kind {
                    if self.screen_var.as_deref() == Some(name.as_str()) && args.len() == 1 {
                        if let Some(q) = crate::transpiler::screen_input::method(method, &self.expr(&args[0].value), "boring_input") { return q; }
                    }
                }
                // screen.key("q") → boring_keys.contains("q")
                if let ExprKind::Var(name) = &obj.kind {
                    if self.screen_var.as_deref() == Some(name.as_str()) {
                        match method.as_str() {
                            "key" => {
                                let k = args.first().map(|a| self.expr(&a.value)).unwrap_or_else(|| "\"\"".into());
                                return format!("boring_keys.contains(&__boring_key_name(&*({})))", k);
                            }
                            "key_pressed" => {
                                let k = args.first().map(|a| self.expr(&a.value)).unwrap_or_else(|| "\"\"".into());
                                return format!("boring_keys_pressed.contains(&__boring_key_name(&*({})))", k);
                            }
                            _ => {}
                        }
                    }
                }
                if let ExprKind::Var(name) = &obj.kind {
                    // `kernel.lastChoice(k)`: the backend `k`'s most recent launch ran on.
                    if name == "kernel" && method == "backends" {
                        return "__boring_backends()".to_string();
                    }
                    if name == "kernel" && method == "lastChoice" {
                        let kernel = args.first().and_then(|a| match &a.value.kind {
                            ExprKind::Var(v) => self.var_kernel_type.get(v.as_str()),
                            _ => None,
                        });
                        return match kernel {
                            Some(kernel) => format!("__boring_last_choice(\"{kernel}\")"),
                            None => "compile_error!(\"kernel.lastChoice takes a kernel variable\")".to_string(),
                        };
                    }
                    // `fs.writeBytes(path, bytes)` — write Vec<isize> as binary file
                    if name == "fs" && method == "writeBytes" {
                        let path  = args.first().map(|a| self.expr(&a.value)).unwrap_or_default();
                        let bytes = args.get(1).map(|a| self.expr(&a.value)).unwrap_or_default();
                        return format!("std::fs::write({}, {}.iter().map(|&b| b as u8).collect::<Vec<u8>>())?", path, bytes);
                    }
                    // `fs.write(path, text)` — write string as text file
                    if name == "fs" && (method == "write" || method == "writeText") {
                        let path = args.first().map(|a| self.expr(&a.value)).unwrap_or_default();
                        let text = args.get(1).map(|a| self.expr(&a.value)).unwrap_or_default();
                        return format!("std::fs::write({}, {}.as_bytes())?", path, text);
                    }
                }
                let o = self.expr(obj);
                let args_s: Vec<String> = args.iter().map(|a| self.expr(&a.value)).collect();
                if let Some(call) = crate::transpiler::host_types::gpu_host_float16_math_method(method, obj, &o, args, &args_s) {
                    return call;
                }
                match method.as_str() {
                    "wait" => format!("{}.wait()", o),
                    "done" => format!("{}.done()", o),
                    // `.chars()` — collect to Vec<char> so indexing and .len() work
                    "chars" if args.is_empty() => format!("{}.chars().collect::<Vec<char>>()", o),
                    // `.length()` / `.count()` — map to .len() as isize, unless `self`
                    // declares a real method (or field) by that name (see
                    // `struct_field_names`'s doc — mirrors the `Field` case above).
                    "length" | "count" if args.is_empty() && !self.is_real_self_member(obj, method) =>
                        format!("{}.len() as isize", o),
                    // `.add(x)` / `.insert(x)` — Vec push
                    "add" | "insert" if args.len() == 1 => format!("{}.push({})", o, args_s[0]),
                    // `.map(closure)` on an array isn't a real `Vec` method — go through
                    // iter/cloned/collect, matching the general (std/wgpu) transpiler's
                    // array-method fallback. `args_s[0]` is already a rendered `|v| ...`
                    // closure (see the `ExprKind::Closure` case below).
                    "map" if args_s.len() == 1 && matches!(&args[0].value.kind, ExprKind::Closure(..)) =>
                        format!("{}.iter().cloned().map({}).collect::<Vec<_>>()", o, args_s[0]),
                    // `.reduce(seed, closure)` / `.fold(seed, closure)` — same
                    // `iter().cloned().fold(...)` shape as the general (std/wgpu)
                    // transpiler's `map_method` (helpers.rs), which this backend's
                    // own kernel-touching-code emitter doesn't consult. Found via
                    // `linguist/samples/gpu.br`'s `partial.reduce(0.0, (acc, v): ...)`
                    // falling to this match's bare passthrough default below
                    // (`Vec<f32>` has no `.reduce()` — E0599).
                    "reduce" | "fold" if args_s.len() == 2 && matches!(&args[1].value.kind, ExprKind::Closure(..)) =>
                        format!("{}.iter().cloned().fold({}, {})", o, args_s[0], args_s[1]),
                    // `.sum()` — Metal floats are always f32 (see `rust_type`'s `Float`
                    // case), unlike CUDA/the general pipeline's f64 default.
                    "sum" if args.is_empty() => {
                        let sum_ty = if literal_array_uses_float16(obj) {
                            "half::f16"
                        } else {
                            "f32"
                        };
                        format!("{}.iter().cloned().sum::<{sum_ty}>()", o)
                    },
                    _ => format!("{}.{}({})", o, method, args_s.join(", ")),
                }
            }
            ExprKind::Pipe(lhs, method, args) => {
                let l = self.expr(lhs);
                // `args_s` was previously computed from `_args` and then unconditionally
                // dropped by every arm below (the "worse" Metal bug this fixes: a piped
                // `.map(closure)` emitted as bare `x.map()`, silently discarding the
                // lambda argument entirely).
                let args_s: Vec<String> = args.iter().map(|a| self.expr(&a.value)).collect();
                match method.as_str() {
                    // Metal __boring_launch now returns Result<(), _> — no .wait() needed
                    "wait" => l,
                    "done" => "true".into(),
                    // `x |> map((v): ...)` — see the identical `MethodCall` case above.
                    "map" if args_s.len() == 1 && matches!(&args[0].value.kind, ExprKind::Closure(..)) =>
                        format!("{}.iter().cloned().map({}).collect::<Vec<_>>()", l, args_s[0]),
                    // `x |> sum()` — see the identical `MethodCall` case above.
                    "sum" if args.is_empty() => {
                        let sum_ty = if literal_array_uses_float16(lhs) {
                            "half::f16"
                        } else {
                            "f32"
                        };
                        format!("{}.iter().cloned().sum::<{sum_ty}>()", l)
                    },
                    _ => format!("{}.{}({})", l, method, args_s.join(", ")),
                }
            }
            ExprKind::KernelLaunch { config, kernel } => {
                // Third copy of the same array-or-labeled-array check — see
                // `try_emit_kernel_launch_call`'s identical fix's doc comment for the
                // full rationale (this is the `ExprKind::KernelLaunch` AST shape rather
                // than a plain `ExprKind::Call`, but the same E0308 applies).
                let auto_grid = self.resolve_kernel_type(kernel)
                    .and_then(|t| self.kernel_decls.get(&t))
                    .map(|decl| decl.fields.iter().any(|f|
                        matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface)
                        && (matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || f.ty.as_labeled_array().is_some())))
                    .unwrap_or(false);
                let k = self.expr(kernel);
                let block = config.block.as_ref()
                    .map(|e| self.dim3_expr(e))
                    .unwrap_or_else(|| "(1, 1, 1)".into());
                let grid = if auto_grid {
                    match &config.grid {
                        None => "None".into(),
                        Some(e) => format!("Some({})", self.dim3_expr(e)),
                    }
                } else {
                    config.grid.as_ref()
                        .map(|e| self.dim3_expr(e))
                        .unwrap_or_else(|| "(1, 1, 1)".into())
                };
                // `after =` — Metal is synchronous (&mut self, wait_until_completed inside).
                if self.in_render_loop {
                    format!("{k}.__boring_launch({block}, {grid}, &[]).expect(\"kernel launch failed\")")
                } else {
                    format!("{k}.__boring_launch({block}, {grid}, &[])?")
                }
            }
            ExprKind::Array(elems) => {
                let has_half = elems.iter().any(crate::transpiler::host_types::gpu_host_expr_is_float16);
                let s: Vec<String> = elems.iter().map(|e| {
                    let value = self.expr(e);
                    if has_half && matches!(e.kind, ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_)) {
                        format!("half::f16::from_f32(({value}) as f32)")
                    } else {
                        value
                    }
                }).collect();
                format!("vec![{}]", s.join(", "))
            }
            ExprKind::ArrayFill { value, count } => {
                let v = self.expr(value);
                let n = self.expr(count);
                format!("vec![{}; {} as usize]", v, n)
            }
            ExprKind::ArrayAlloc { count } => {
                let n = self.expr(count);
                format!("vec![Default::default(); {} as usize]", n)
            }
            ExprKind::Tuple(elems) => {
                let s: Vec<String> = elems.iter().map(|e| self.expr(e)).collect();
                format!("({})", s.join(", "))
            }
            // `{=}` / `{"k" = v, ...}` — was entirely unhandled here (unlike
            // `cuda::host`, which already has this case), falling to this
            // function's catch-all `/* expr */` default. Part of the "Metal only,
            // worse" dict bug this fixes (tokenizer.br's `var {string=int} vocab = {=}`).
            ExprKind::Dict(pairs) => {
                let s: Vec<String> = pairs.iter().map(|(k, v)| {
                    format!("({}, {})", self.expr(k), self.expr(v))
                }).collect();
                format!("[{}].into_iter().collect::<std::collections::HashMap<_,_>>()", s.join(", "))
            }
            // A boring lambda, e.g. `(v): gelu_f(v)` — used as a `.map()`/pipe argument
            // (see the `map`/`sum` cases above). Was previously unhandled, falling to
            // this function's catch-all `/* expr */` default.
            ExprKind::Closure(params, _ret_ty, body, _throws, _task) => {
                let ps: Vec<String> = params.iter().map(|p| crate::transpiler::helpers::escape_rust_keyword(&p.name)).collect();
                let body_s = match body {
                    ClosureBody::Expr(be) => self.expr(be),
                    ClosureBody::Block(stmts) => self.emit_sub_block(stmts),
                };
                format!("|{}| {}", ps.join(", "), body_s)
            }
            ExprKind::Range { start, end, inclusive } => {
                let lo = self.expr(start);
                let hi = self.expr(end);
                if *inclusive { format!("({}..={})", lo, hi) } else { format!("({}..{})", lo, hi) }
            }
            ExprKind::Cast(inner, ty) if fixed_fmt_of_type(ty).is_some() || self.fixed_fmt_of(inner).is_some() => {
                self.fixed_cast(inner, ty)
            }
            ExprKind::Cast(inner, ty) => {
                // Host floats in the render loop are `f64` (`screen.time`); `float` means `f64` there.
                if self.in_render_loop && matches!(ty, Type::Named(n) if n == "float" || n == "float64") {
                    return format!("({} as f64)", self.expr(inner));
                }
                format!("({} as {})", self.expr(inner), rust_type(ty))
            }
            ExprKind::Else(val, default) => {
                format!("{}.unwrap_or({})", self.expr(val), self.expr(default))
            }
            ExprKind::TryElse(inner, default) => {
                // `try? expr` is represented as `TryElse(expr, Nil)`. Do not let
                // the ambient throws context append `?`: this expression consumes
                // the Result locally and turns it into an Option.
                let outer_in_throws = self.in_throws;
                self.in_throws = false;
                let inner_s = self.expr(inner);
                self.in_throws = outer_in_throws;
                if matches!(default.kind, ExprKind::Nil) {
                    format!("{}.ok()", inner_s)
                } else {
                    format!("{}.unwrap_or_else(|_| {})", inner_s, self.expr(default))
                }
            }
            ExprKind::If(i) => {
                let mut out = String::new();
                for (idx, (cond, body)) in i.branches.iter().enumerate() {
                    let c = self.expr(cond);
                    let t = body.last().and_then(|s| {
                        if let Stmt::Expr(e) = s { Some(self.expr(e)) } else { None }
                    }).unwrap_or_else(|| "()".into());
                    if idx == 0 { out.push_str(&format!("if {} {{ {} }}", c, t)); }
                    else        { out.push_str(&format!(" else if {} {{ {} }}", c, t)); }
                }
                if let Some(else_body) = &i.else_body {
                    let e = else_body.last().and_then(|s| {
                        if let Stmt::Expr(e) = s { Some(self.expr(e)) } else { None }
                    }).unwrap_or_else(|| "()".into());
                    out.push_str(&format!(" else {{ {} }}", e));
                }
                out
            }
            ExprKind::StringInterp(segs) => {
                let mut parts = Vec::new();
                let mut fmt_str = String::from("\"");
                let mut fargs = Vec::new();
                for seg in segs {
                    match seg {
                        StringSegment::Lit(s) => fmt_str.push_str(s),
                        StringSegment::Expr(e) => {
                            fmt_str.push_str("{}");
                            fargs.push(self.expr(e));
                        }
                        StringSegment::FormattedExpr(e, fmt) => {
                            let rust_fmt = fmt.trim_end_matches(['f', 'd', 's', 'g', 'G']);
                            fmt_str.push_str(&format!("{{:{}}}", rust_fmt));
                            fargs.push(self.expr(e));
                        }
                    }
                }
                fmt_str.push('"');
                parts.push(fmt_str);
                parts.extend(fargs);
                format!("format!({})", parts.join(", "))
            }
            ExprKind::ArrayComp { expr, var, count } => {
                let n = self.expr(count);
                let body = self.expr(expr);
                format!(
                    "(0..({} as usize)).map(|__boring_i| {{ let {} = __boring_i as isize; {} }}).collect::<Vec<_>>()",
                    n, var, body
                )
            }
            ExprKind::ArrayCompIter { expr, var, iter } => {
                let it = self.expr(iter);
                let body = self.expr(expr);
                format!("{}.iter().map(|{}| {{ {} }}).collect::<Vec<_>>()", it, var, body)
            }
            _ => {
                crate::transpiler::helpers::report_unsupported(e.line, e.col,
                    "this expression is not supported in Metal host code — bind sub-expressions to `let` bindings or simplify it");
                "()".into()
            }
        }
    }

    fn dim3_expr(&mut self, e: &Expr) -> String {
        if let ExprKind::Tuple(elems) = &e.kind {
            let x = elems.first().map(|e| format!("{} as u32", self.expr(e))).unwrap_or_else(|| "1".into());
            let y = elems.get(1).map(|e| format!("{} as u32", self.expr(e))).unwrap_or_else(|| "1".into());
            let z = elems.get(2).map(|e| format!("{} as u32", self.expr(e))).unwrap_or_else(|| "1".into());
            format!("({x}, {y}, {z})")
        } else {
            let v = self.expr(e);
            format!("({v} as u32, 1, 1)")
        }
    }

    fn track_kernel_var(&mut self, name: &str, val: &Expr) {
        if let Some(t) = self.resolve_kernel_type(val) {
            self.var_kernel_type.insert(name.to_string(), t);
        }
    }



    fn resolve_kernel_type(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Call(callee, _) => {
                if let ExprKind::Var(n) = &callee.kind {
                    if self.kernel_names.contains(n.as_str()) { return Some(n.clone()); }
                }
                None
            }
            // `mut blur = Blur<3, 1>(...)` — a turbofish kernel construction. Same
            // detection as the plain `Call` case above (type args are erased for
            // this backend's host codegen — see the `expr()` `GenericCall` arm's
            // doc); without this arm, `blur` never gets registered in
            // `var_kernel_type`, so a later `blur(block = 256)` dispatch wasn't
            // recognized as a kernel launch and degraded to a bogus ordinary call
            // (`blur(256)`, `E0618`) instead of `blur.__boring_launch(...)`.
            ExprKind::GenericCall(callee, _, _) => {
                if let ExprKind::Var(n) = &callee.kind {
                    if self.kernel_names.contains(n.as_str()) { return Some(n.clone()); }
                }
                None
            }
            ExprKind::KernelLaunch { kernel, .. } => self.resolve_kernel_type(kernel),
            ExprKind::Pipe(lhs, method, _) if method == "wait" => self.resolve_kernel_type(lhs),
            ExprKind::Var(n) => self.var_kernel_type.get(n.as_str()).cloned(),
            _ => None,
        }
    }

    /// For `kernel_name`'s `init(...)` parameter list (in order), whether each
    /// positional param is a bare passthrough for an array-typed
    /// `'unified`/`'global`/`'const`/`'actor'global` field (`field = param`
    /// in the init body, this codebase's only real pattern for such fields --
    /// see `emit_init_stmt`'s identical check) -- these params render as
    /// `Buffer` (see `emit_kernel_new`) instead of a host `Vec`, and the
    /// kernel-constructor call site (this file's `expr()`'s `Call` case) must
    /// produce a `Buffer` for that argument position instead of a `Vec`.
    /// `None` if the kernel/init can't be found -- callers treat that as "no
    /// buffer params known" (preserves the pre-existing behavior).
    fn kernel_ctor_buffer_flags(&self, kernel_name: &str) -> Option<Vec<bool>> {
        let decl = self.kernel_decls.get(kernel_name)?;
        let init = decl.inits.first()?;
        Some(init.params.iter().map(|p| {
            init.body.iter().find_map(|stmt| {
                let Stmt::Expr(e) = stmt else { return None; };
                let ExprKind::Assign(lhs, rhs) = &e.kind else { return None; };
                let ExprKind::Var(fname) = &lhs.kind else { return None; };
                let ExprKind::Var(pname) = &rhs.kind else { return None; };
                if pname != &p.name { return None; }
                decl.fields.iter().find(|f| &f.name == fname)
            }).map(|f| {
                matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Const)
                    // Fixed-shape labeled arrays (`[T, width = W, height = H]`) are a
                    // buffer-passthrough field exactly like `Type::Array`/`Type::ArrayN` —
                    // this check used to miss them entirely (only flat arrays), so a
                    // labeled-array constructor param stayed a plain host `Vec` all the
                    // way through, producing `field: Buffer = param` with `param: Vec<f32>`
                    // (E0308) — confirmed via examples/matrix_mul_gpu.br's `a`/`b`/`c`
                    // fields, all `[float32, width = 32, height = 32]'global`/`'unified`.
                    && (matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || f.ty.as_labeled_array().is_some())
            }).unwrap_or(false)
        }).collect())
    }

    /// For `kernel_name`'s `init(...)` parameter at position `idx`, the Rust
    /// element type of the buffer field it's assigned to (see
    /// `kernel_ctor_buffer_flags`'s identical field lookup) -- e.g. `"i64"` for
    /// a `[int]'global` field, `"f32"` for `[float32]`/a labeled float32 array.
    /// `None` if the field/type can't be resolved -- callers fall back to the
    /// pre-existing hardcoded `f32` assumption in that case (unchanged
    /// behavior for whatever this can't determine).
    fn kernel_ctor_buffer_elem_type(&self, kernel_name: &str, idx: usize) -> Option<String> {
        let decl = self.kernel_decls.get(kernel_name)?;
        let init = decl.inits.first()?;
        let p = init.params.get(idx)?;
        let field = init.body.iter().find_map(|stmt| {
            let Stmt::Expr(e) = stmt else { return None; };
            let ExprKind::Assign(lhs, rhs) = &e.kind else { return None; };
            let ExprKind::Var(fname) = &lhs.kind else { return None; };
            let ExprKind::Var(pname) = &rhs.kind else { return None; };
            if pname != &p.name { return None; }
            decl.fields.iter().find(|f| &f.name == fname)
        })?;
        Some(elem_rust_type(&field.ty))
    }

    /// True when this constructor position initializes a read-only GPU buffer
    /// field. Such a field can retain an already-resident Metal buffer directly:
    /// `Buffer::clone()` is an Objective-C retain and performs no data copy.
    fn kernel_ctor_buffer_is_read_only(&self, kernel_name: &str, idx: usize) -> bool {
        let Some(decl) = self.kernel_decls.get(kernel_name) else { return false };
        let Some(init) = decl.inits.first() else { return false };
        let Some(param) = init.params.get(idx) else { return false };
        init.body.iter().find_map(|stmt| {
            let Stmt::Expr(expr) = stmt else { return None };
            let ExprKind::Assign(lhs, rhs) = &expr.kind else { return None };
            let (ExprKind::Var(field_name), ExprKind::Var(param_name)) = (&lhs.kind, &rhs.kind) else { return None };
            if param_name != &param.name { return None; }
            decl.fields.iter().find(|field| field.name == *field_name)
        }).is_some_and(|field| field.binding == FieldBinding::Let)
    }

    /// Renders `args` for a call to kernel `name`'s constructor targeting
    /// device `dev`, uploading each buffer-passthrough argument (see
    /// `kernel_ctor_buffer_flags`) via `new_buffer_with_data` -- or reusing
    /// it directly if already GPU-resident -- exactly the way a plain
    /// `Scale(data)` constructor call has always worked.
    fn emit_kernel_ctor_args(&mut self, name: &str, dev: &str, args: &[Arg]) -> Vec<String> {
        let buffer_flags = self.kernel_ctor_buffer_flags(name);
        args.iter().enumerate().map(|(i, a)| {
            let is_buffer_pos = buffer_flags.as_ref().and_then(|f| f.get(i).copied()).unwrap_or(false);
            let is_read_only_buffer = self.kernel_ctor_buffer_is_read_only(name, i);
            // The actual element type of the field this argument uploads into --
            // every upload path below used to hardcode `f32` unconditionally,
            // silently corrupting any non-float buffer (`[int]'global`, `int64_t`
            // on the device side): the host upload wrote 4-byte floats into a
            // buffer the kernel reads as 8-byte integers, a byte-for-byte layout
            // mismatch that produces garbage/zeroed results with no compile-time
            // or runtime error at all -- confirmed via examples/vector_add_gpu.br,
            // whose real Metal run produced all-zero output despite `cargo build`
            // and `cargo run` both succeeding cleanly.
            let elem = self.kernel_ctor_buffer_elem_type(name, i).unwrap_or_else(|| "f32".to_string());
            let convert = if elem == "half::f16" { "half::f16::from_f32(x as f32)".to_string() } else { format!("x as {elem}") };
            if is_buffer_pos {
                // `k_prev.field` passed directly as an argument (this
                // codebase's common inline-chaining shape, e.g.
                // `SoftmaxRowsKernel(k_scores.c, ...)`) -- `k_prev.field` is
                // ALREADY a `Buffer` (another kernel struct's own output
                // field), so give the new kernel its OWN independent copy via
                // `__boring_metal_buffer_copy` instead of routing through
                // `try_gpu_field_read`'s materializing `k_prev.read_field()`.
                // NOT `.clone()` -- see that helper's doc for why a bare
                // `.clone()` here used to silently alias the same `MTLBuffer`
                // between both kernel structs instead of copying it.
                if let ExprKind::Field(obj, field) = &a.value.kind {
                    if let ExprKind::Var(obj_name) = &obj.kind {
                        if self.var_kernel_type.contains_key(obj_name.as_str()) {
                            // A read-only destination may retain the exact same
                            // MTLBuffer when this is the source kernel's final
                            // use.  The next dispatch stays ordered on the same
                            // Metal queue, and no later observation of the source
                            // can distinguish the alias.  If the source is used
                            // again, or the destination field is mutable, keep
                            // independent-value semantics with an async GPU blit.
                            if is_read_only_buffer
                                && self.last_use_sites.contains(&(obj_name.clone(), obj.line, obj.col))
                            {
                                return format!("{obj}.{field}.clone()", obj = obj_name, field = field);
                            }
                            return format!("__boring_metal_buffer_copy(&{dev}, &{obj}.{field})?", dev = dev, obj = obj_name, field = field);
                        }
                    }
                }
                if let ExprKind::Var(vname) = &a.value.kind {
                    if self.resident_locals.contains(vname.as_str()) {
                        return format!(
                            "(match &{v} {{ BoringKernelArg::Resident(buf, _) => {resident}, BoringKernelArg::Host(v) => {dev}.new_buffer_with_data((v.iter().map(|&x| {host_convert}).collect::<Vec<{elem}>>()).as_ptr() as *const _, (v.len() * mem::size_of::<{elem}>()) as u64, MTLResourceOptions::StorageModeShared) }})",
                            host_convert = if elem == "half::f16" { "x".to_string() } else { convert.clone() },
                            resident = if is_read_only_buffer { "buf.clone()".to_string() } else { format!("__boring_metal_buffer_copy(&{dev}, &buf)?") },
                            v = vname, dev = dev, elem = elem
                        );
                    }
                    if self.f64_array_locals.contains(vname.as_str()) {
                        return format!(
                            "{dev}.new_buffer_with_data(({v}.iter().map(|&x| {convert}).collect::<Vec<{elem}>>()).as_ptr() as *const _, ({v}.len() * mem::size_of::<{elem}>()) as u64, MTLResourceOptions::StorageModeShared)",
                            v = vname, dev = dev, elem = elem, convert = convert
                        );
                    }
                }
                // Any other host-side arg (a fresh array literal, or a plain
                // `let`-bound Vec<f64> that isn't already tracked as
                // `resident_locals`/`f64_array_locals` above -- e.g. a
                // top-level `let data = [1.0, 2.0]`) is a `Vec<f64>` by the
                // general pipeline's own convention, NOT the target buffer's
                // native element type `new_buffer_with_data` needs -- narrow it
                // explicitly first. Missing this cast silently copied the wrong
                // number of bytes (e.g. `mem::size_of::<f32>()` against actual
                // `int`/`int64_t` data) instead of failing to compile — confirmed
                // by inspecting the generated Rust directly, and independently by
                // a real Metal run of examples/vector_add_gpu.br producing
                // all-zero output despite a clean `cargo build`.
                let s = self.coerce_call_arg(&a.value, false);
                return format!(
                    "{{ let __boring_buf: Vec<{elem}> = ({s}).iter().map(|&x| {convert}).collect(); {dev}.new_buffer_with_data(__boring_buf.as_ptr() as *const _, (__boring_buf.len() * mem::size_of::<{elem}>()) as u64, MTLResourceOptions::StorageModeShared) }}",
                    dev = dev, s = s, elem = elem, convert = convert
                );
            }
            // Scalar position -- unchanged. A `Vec<f64>` local bound
            // to a materializing call (see `f64_array_locals`'s doc)
            // needs an explicit cast back to this backend's own
            // native `Vec<f32>` convention.
            if let ExprKind::Var(vname) = &a.value.kind {
                if self.f64_array_locals.contains(vname.as_str()) {
                    return format!("{}.iter().map(|&x| x as f32).collect::<Vec<f32>>()", vname);
                }
            }
            self.coerce_call_arg(&a.value, false)
        }).collect()
    }

    fn try_gpu_field_read(&self, obj: &str, field: &str) -> Option<String> {
        let kernel_type = self.var_kernel_type.get(obj)?;
        let decl = self.kernel_decls.get(kernel_type)?;
        let kf = decl.fields.iter().find(|f| f.name == field)?;
        match kf.qual {
            GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface => {
                // Fourth copy of the same array-or-labeled-array check — see
                // `try_emit_kernel_launch_call`'s fix for the full rationale. A bare
                // `k.field` read (no `.flatten()`) of a labeled-array field used to fall
                // through to `None` here, silently missing the `.read_{field}()` buffer
                // readback this same shape already gets for a flat array field.
                if matches!(&kf.ty, Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _)) || kf.ty.as_labeled_array().is_some() {
                    Some(format!("{}.read_{}()?", obj, field))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Recognizes the exact shape every kernel-touching free function's tail
    /// expression uses in practice: a bare `k.field` read of a local kernel-
    /// struct variable's own output array field. When matched (only ever
    /// called where `in_resident_return` is `Some`, i.e. this function's
    /// return type is itself `'kernel'unified`), skips `try_gpu_field_read`'s
    /// materializing `k.read_field()` entirely and instead hands back the
    /// kernel's own output `Buffer` wrapped as `BoringKernelArg::Resident` --
    /// letting a chained GPU caller consume it without a host round trip.
    /// Returns `None` for anything else (a more complex tail expression, or a
    /// var this pass doesn't know is a kernel-struct instance), which keeps
    /// the existing, always-correct materializing behavior as the fallback.
    fn try_resident_field_expr(&self, e: &Expr) -> Option<String> {
        let ExprKind::Field(obj, field) = &e.kind else { return None; };
        let ExprKind::Var(obj_name) = &obj.kind else { return None; };
        let kernel_type = self.var_kernel_type.get(obj_name)?;
        let decl = self.kernel_decls.get(kernel_type)?;
        let kf = decl.fields.iter().find(|f| &f.name == field)?;
        match kf.qual {
            GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface => {
                match &kf.ty {
                    Type::Array(_) | Type::ArrayN(_, _) | Type::ArrayNExpr(_, _) | Type::LabeledArray(_, _) => {
                        let device_ty = elem_rust_type(&kf.ty);
                        Some(format!(
                            "BoringKernelArg::Resident({obj}.{field}.clone(), ({obj}.{field}.length() as usize) / std::mem::size_of::<{device_ty}>())",
                            obj = obj_name, field = field
                        ))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Render a tuple tail according to the declared per-position residency.
    /// Resident kernel fields and already-resident locals pass through without
    /// invoking the normal field-read/D2H expression path.
    fn try_resident_tuple_expr(&mut self, e: &Expr) -> Option<String> {
        let flags = self.in_resident_tuple_return.clone()?;
        let ExprKind::Tuple(elems) = &e.kind else { return None; };
        if elems.len() != flags.len() { return None; }
        let parts = elems.iter().enumerate().map(|(i, elem)| {
            if !flags[i] {
                return self.expr(elem);
            }
            if let ExprKind::Var(name) = &elem.kind {
                if self.resident_locals.contains(name.as_str()) {
                    return format!("{}.clone()", name);
                }
            }
            self.try_resident_field_expr(elem).unwrap_or_else(|| {
                let value = self.expr(elem);
                format!("BoringKernelArg::Host({value})")
            })
        }).collect::<Vec<_>>();
        Some(format!("({})", parts.join(", ")))
    }
}

// ── Free helpers ──────────────────────────────────────────────────────────────

fn host_param_type(ty: &Type) -> String {
    match ty {
        Type::Qualified(inner, OwnerQual::GpuUnified)
        | Type::Qualified(inner, OwnerQual::GpuGlobal) => {
            format!("Vec<{}>", elem_rust_type(inner))
        }
        Type::Array(inner) => format!("Vec<{}>", rust_type(inner)),
        _ => rust_type(ty),
    }
}

fn unqualified_ty(ty: &Type) -> &Type {
    match ty {
        Type::Qualified(inner, _) => unqualified_ty(inner),
        _ => ty,
    }
}

pub(super) fn elem_rust_type(ty: &Type) -> String {
    match ty {
        Type::Array(inner)        => rust_type(inner),
        Type::ArrayN(inner, _)    => rust_type(inner),
        // A fixed-size array whose length is a const-generic expression
        // (`[float, W * H]'const`) rather than a literal (`Type::ArrayN`) — same
        // element type either way, just unwrap to `inner` like `ArrayN` above.
        Type::ArrayNExpr(inner, _) => rust_type(inner),
        Type::Qualified(inner, _) => elem_rust_type(inner),
        Type::LabeledArray(inner, _) => rust_type(inner),
        _                         => rust_type(ty),
    }
}

/// The general (backend-agnostic) transpiler pipeline's own host-side element
/// type convention for a `'kernel'unified` array (mirrors `emit_kernel.rs`'s
/// `kernel_host_element_type`) — always `f64` for a float array, UNLIKE this
/// backend's own `elem_rust_type`/`rust_type` (`f32`, Metal's device-native
/// float width, used for the kernel struct's own buffer/field types). Every
/// general-spliced caller of a `BoringKernelArg<T>`-returning function expects
/// `T` to follow the GENERAL pass's convention, not this backend's internal
/// one — confirmed via a real cross-compile `cargo check` (a genuine E0308,
/// `Vec<f32>` vs `Vec<f64>`, not hypothetical). See `emit_fn`'s `resident_elem`
/// and its wrap/unwrap call sites, which convert between the two explicitly.
fn general_host_elem_type(ty: &Type) -> String {
    match ty {
        Type::Array(inner) | Type::ArrayN(inner, _) | Type::ArrayNExpr(inner, _) => general_host_elem_type(inner),
        Type::LabeledArray(inner, _) => general_host_elem_type(inner),
        Type::Qualified(inner, _) => general_host_elem_type(inner),
        // `float32` keeps its own real width here — only the bare `float`/`float64`
        // spelling follows this function's "general pass" f64 convention.
        Type::Float16 => "half::f16".into(),
        Type::Float32 => "f32".into(),
        Type::Float64 => "f64".into(),
        Type::Named(n) if n == "float16" || n == "f16" => "half::f16".into(),
        Type::Named(n) if n == "float32" || n == "f32" => "f32".into(),
        Type::Named(n) if n == "float" || n == "float64" || n == "f64" => "f64".into(),
        other => rust_type(other),
    }
}

pub(super) fn rust_type(ty: &Type) -> String {
    if let Some(f) = fixed_fmt_of_type(ty) {
        // The generated newtype (`Fixed16_16(pub i32)`, `repr(transparent)`), so a `Vec` of
        // it is bit-identical to the device buffer of raw integers.
        return f.rust_name();
    }
    match ty {
        Type::Int            => "isize".into(),
        Type::Uint           => "usize".into(),
        Type::Uint8          => "u8".into(),
        Type::Int8            => "i8".into(),
        Type::Int16           => "i16".into(),
        Type::Int32           => "i32".into(),
        Type::Int64           => "i64".into(),
        Type::Int128          => "i128".into(),
        Type::Uint16          => "u16".into(),
        Type::Uint32          => "u32".into(),
        Type::Uint64          => "u64".into(),
        Type::Uint128         => "u128".into(),
        // Both widths narrow to `f32` on the host side here — Metal device code is
        // 32-bit-float-only in practice (MSL has no native `double`, see
        // `msl_unsupported_width` in metal/device.rs), so this file's own convention
        // keeps a single host representation for both, unchanged from before for
        // Float64 and now extended to cover the new Float32 type too.
        Type::Float16          => "half::f16".into(),
        Type::Float32          => "f32".into(),
        Type::Float64          => "f32".into(),
        Type::Bool           => "bool".into(),
        Type::Str            => "String".into(),
        Type::Nil            => "()".into(),
        Type::Void           => "()".into(),
        Type::Never          => "!".into(),
        Type::Array(inner)   => format!("Vec<{}>", rust_type(inner)),
        Type::ArrayN(inner, n) => format!("[{}; {}]", rust_type(inner), n),
        // Const-generic-sized fixed array (`[float, W * H]'const`) — the length
        // is an unevaluated expression here (no monomorphization pass resolves
        // kernel const generics for this backend yet, unlike wgpu's), so this
        // can't produce a literal-length `[T; N]` the way `ArrayN` above does.
        // Every real call site reaches this field via a plain `field = param`
        // init assignment (the field's Rust type is never actually constructed
        // from this string — see `emit_kernel_struct`'s `Buffer` special-case
        // for 'const/'unified/'global-qualified array-shaped fields, which this
        // arm is a fallback for, not the path real kernels take) — `Vec<T>`
        // is honest about that, matching plain `Array`'s convention above.
        Type::ArrayNExpr(inner, _) => format!("Vec<{}>", rust_type(inner)),
        Type::LabeledArray(inner, _) => format!("Vec<{}>", rust_type(inner)),
        // `{K=V}` dict type — was previously falling to this function's `_ => "()"`
        // default (the exact bug this fixes: tokenizer.br's `{string=int} vocab`
        // struct field / `var {string=int} vocab = {=}` local emitted as `()`).
        Type::Dict(k, v)     => format!(
            "std::collections::HashMap<{}, {}>", rust_type(k), rust_type(v)
        ),
        Type::Set(inner)     => format!("std::collections::HashSet<{}>", rust_type(inner)),
        Type::Optional(inner)  => format!("Option<{}>", rust_type(inner)),
        Type::Named(n) => match n.as_str() {
            "float" | "float64" | "f64" => "f32",
            "float16" | "f16"           => "half::f16",
            "float32" | "f32"           => "f32",
            "int"           => "isize",
            "uint"          => "usize",
            "i64"           => "i64",
            "u64"           => "u64",
            "uint8"         => "u8",
            "int8"          => "i8",
            "int16"         => "i16",
            "int32"         => "i32",
            "int64"         => "i64",
            "int128"        => "i128",
            "uint16"        => "u16",
            "uint32"        => "u32",
            "uint64"        => "u64",
            "uint128"       => "u128",
            "bool"          => "bool",
            "string"        => "String",
            other           => return other.to_string(),
        }.into(),
        Type::TypeParam(p)     => p.clone(),
        Type::Mut(inner)       => rust_type(inner),
        Type::Qualified(inner, OwnerQual::Actor) => format!("std::sync::Arc<std::sync::Mutex<{}>>", rust_type(inner)),
        Type::Qualified(inner, _) => rust_type(inner),
        Type::Generic(n, args) => {
            let s: Vec<String> = args.iter().map(rust_type).collect();
            format!("{}<{}>", n, s.join(", "))
        }
        Type::Tuple(elems) => {
            let s: Vec<String> = elems.iter().map(rust_type).collect();
            format!("({})", s.join(", "))
        }
        _ => "()".into(),
    }
}

fn elem_size_bytes(ty: &Type) -> usize {
    match ty {
        Type::Float16                                => 2,
        Type::Float32 | Type::Float64                => 4,
        Type::Int | Type::Uint                    => 8,
        Type::Uint8 | Type::Int8                   => 1,
        Type::Int16 | Type::Uint16                 => 2,
        Type::Int32 | Type::Uint32                 => 4,
        Type::Int64 | Type::Uint64                 => 8,
        Type::Int128 | Type::Uint128               => 16,
        Type::Bool                                => 1,
        Type::Named(n) => match n.as_str() {
            "float" | "float64" | "f64" => 4,
            "float16" | "f16"           => 2,
            "float32" | "f32"           => 4,
            "int"   | "i64" => 8,
            "uint"  | "u64" => 8,
            "uint8" | "int8" => 1,
            "int16" | "uint16" => 2,
            "int32" | "uint32" => 4,
            "int64" | "uint64" => 8,
            "int128" | "uint128" => 16,
            "i32"           => 4,
            "u32"           => 4,
            _               => 8,
        },
        Type::Qualified(inner, _)                 => elem_size_bytes(inner),
        Type::Array(inner) | Type::ArrayN(inner, _) | Type::ArrayNExpr(inner, _) => elem_size_bytes(inner),
        _                                         => 8,
    }
}

fn emit_scalar_default(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Int(n)   => n.to_string(),
        ExprKind::Float(f) => {
            let s = format!("{}", f);
            if s.contains('.') { s } else { format!("{}.0", s) }
        }
        ExprKind::Bool(b)  => b.to_string(),
        ExprKind::UnaryOp(UnaryOp::Neg, inner) => match &inner.kind {
            ExprKind::Int(n)   => format!("-{}", n),
            ExprKind::Float(f) => format!("-{}", f),
            _ => "Default::default()".into(),
        },
        _ => "Default::default()".into(),
    }
}

fn fixed_fmt_of_type(ty: &Type) -> Option<FixedFmt> {
    match ty {
        Type::Fixed(f) => Some(*f),
        Type::Named(n) => FixedFmt::from_name(n),
        Type::Mut(t) | Type::Qualified(t, _) => fixed_fmt_of_type(t),
        _ => None,
    }
}
