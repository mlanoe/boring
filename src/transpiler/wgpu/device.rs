// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// WGSL device code emitter for the wgpu backend.

mod fixed;

use crate::ast::*;
use crate::transpiler::TranspileError;
use crate::transpiler::helpers::{
    labeled_array_at_index, labeled_array_dim_literal,
    first_loop_index,
};

/// Emits the WGSL device module(s) for this program. Returns `(real, emulated)`:
/// `real` always uses `.warp.*`'s real-subgroup mapping (`subgroupShuffle*`,
/// gated by `enable subgroups;`) — identical to today's single-module output for
/// any program that doesn't use `.warp.*` at all. `emulated` is `Some(..)`
/// only when some kernel uses `.warp.*`: a second module using the
/// shared-memory-emulated mapping, for adapters lacking `wgpu::Features::SUBGROUP`
/// (see `WarpMode`). The host (`host::emit_host_rs`) chooses between them at
/// runtime by querying that feature.
#[cfg(test)]
pub(super) fn emit_device_wgsl(
    program: &Program,
    effective_kernels: &[crate::ast::KernelDecl],
    kernel_consts: &super::KernelConstsMap,
) -> (String, Option<String>, Vec<TranspileError>) {
    emit_device_wgsl_with_override(program, effective_kernels, kernel_consts, false)
}

pub(super) fn emit_device_wgsl_with_override(
    program: &Program,
    effective_kernels: &[crate::ast::KernelDecl],
    kernel_consts: &super::KernelConstsMap,
    use_override: bool,
) -> (String, Option<String>, Vec<TranspileError>) {
    let uses_warp = effective_kernels.iter().any(super::kernel_uses_gpu_warp);

    let (specialised_program, specialised_kernels, presets) = specialise_gpu_array_fns(program, effective_kernels);
    let program = &specialised_program;
    let effective_kernels = &specialised_kernels[..];

    let mut real = DeviceEmitter::new(WarpMode::Real);
    real.use_override = use_override;
    real.program_uses_warp = uses_warp;
    real.gpu_array_presets = presets.clone();
    real.emit_program(program, effective_kernels, kernel_consts);

    let mut real_out = real.out;
    let uses_f16 = wgsl_uses_f16(&real_out);
    if uses_f16 {
        real_out.insert_str(0, "enable f16;\n");
    }
    let mut errors = real.errors;

    let emulated = if uses_warp {
        let mut e = DeviceEmitter::new(WarpMode::Emulated);
        e.program_uses_warp = true;
        e.gpu_array_presets = presets;
        e.emit_program(program, effective_kernels, kernel_consts);
        // Both passes emit from the same kernel decls/bodies, so the same underlying
        // issue (a bad field qualifier, an out-of-range literal, ...) is normally
        // diagnosed identically by both — only append errors the emulated pass found
        // that the real pass didn't, so a program with one real bug doesn't get the
        // same diagnostic reported twice.
        for err in e.errors {
            let dup = errors.iter().any(|existing: &TranspileError| {
                existing.message == err.message && existing.line == err.line && existing.col == err.col
            });
            if !dup {
                errors.push(err);
            }
        }
        let mut out = e.out;
        if uses_f16 {
            out.insert_str(0, "enable f16;\n");
        }
        Some(out)
    } else {
        None
    };

    (real_out, emulated, errors)
}

/// WGSL cannot pass a storage buffer to a function, so a free function with a GPU-array
/// parameter is emitted with that parameter dropped and bound to one module-scope global
/// (see `is_gpu_array_qualified_type`). A function shared by several kernels — the usual
/// case once a generic kernel is instantiated twice (`Tiled_0_w`, `Tiled_1_w`) — or called
/// through a forwarding chain (`dec` → `dec_a(w, ..)`) has no single binding. This pass
/// clones such a function once per distinct tuple of buffers it is called with, named
/// `f__{global}[__{global}...]`, rewrites the call sites to the clone, and reports each
/// clone's fixed binding (`GpuBinding::Preset`). Calls it cannot resolve are left untouched
/// and keep producing the existing diagnostic.
fn specialise_gpu_array_fns(
    program: &Program,
    kernels: &[KernelDecl],
) -> (Program, Vec<KernelDecl>, std::collections::HashMap<String, Vec<Option<String>>>) {
    use std::collections::{HashMap, HashSet};
    let fns: HashMap<String, FnDecl> = program.items.iter().filter_map(|i| match i {
        Item::Fn(d) if d.qualifier.is_none() && !d.task
            && d.params.iter().any(|p| p.ty.as_ref().is_some_and(is_gpu_array_qualified_type)) =>
            Some((d.name.clone(), d.clone())),
        _ => None,
    }).collect();
    if fns.is_empty() {
        return (program.clone(), kernels.to_vec(), HashMap::new());
    }

    // Rewrites every resolvable call in `body`; returns the (fn, globals) clones it needs.
    fn rewrite(
        body: &mut [Stmt],
        kernel: Option<&KernelDecl>,
        pmap: &HashMap<String, String>,
        fns: &HashMap<String, FnDecl>,
    ) -> Vec<(String, Vec<Option<String>>)> {
        let mut wanted = Vec::new();
        let mut on_expr = |e: &mut Expr| {
            let ExprKind::Call(callee, args) = &mut e.kind else { return };
            let ExprKind::Var(name) = callee.kind.clone() else { return };
            let Some(decl) = fns.get(&name) else { return };
            let mut globals: Vec<Option<String>> = Vec::new();
            for (i, p) in decl.params.iter().enumerate() {
                if !p.ty.as_ref().is_some_and(is_gpu_array_qualified_type) { globals.push(None); continue; }
                let g = args.get(i).and_then(|a| match &a.value.kind {
                    ExprKind::Var(v) => pmap.get(v).cloned().or_else(|| {
                        let k = kernel?;
                        let f = k.fields.iter().find(|f| &f.name == v)?;
                        is_buffer_field(f).then(|| format!("{}_{}", k.name.to_lowercase(), v))
                    }),
                    _ => None,
                });
                if g.is_none() { return; }
                globals.push(g);
            }
            let clone = clone_name(&name, &globals);
            callee.kind = ExprKind::Var(clone);
            wanted.push((name, globals));
        };
        let mut on_stmt = |_: &mut Stmt| {};
        let mut w = crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt };
        w.stmts(body);
        wanted
    }
    fn clone_name(f: &str, globals: &[Option<String>]) -> String {
        let parts: Vec<&str> = globals.iter().flatten().map(|g| g.as_str()).collect();
        format!("{}__{}", f, parts.join("__"))
    }

    let mut out_kernels = kernels.to_vec();
    let mut work: Vec<(String, Vec<Option<String>>)> = Vec::new();
    for k in &mut out_kernels {
        let snapshot = k.clone();
        for m in &mut k.methods {
            work.extend(rewrite(&mut m.body, Some(&snapshot), &HashMap::new(), &fns));
        }
    }
    let mut presets: HashMap<String, Vec<Option<String>>> = HashMap::new();
    let mut new_items: Vec<Item> = Vec::new();
    let mut done: HashSet<String> = HashSet::new();
    while let Some((name, globals)) = work.pop() {
        let cname = clone_name(&name, &globals);
        if !done.insert(cname.clone()) { continue; }
        let mut decl = fns[&name].clone();
        decl.name = cname.clone();
        let pmap: HashMap<String, String> = decl.params.iter().zip(&globals)
            .filter_map(|(p, g)| g.clone().map(|g| (p.name.clone(), g))).collect();
        work.extend(rewrite(&mut decl.body, None, &pmap, &fns));
        presets.insert(cname, globals);
        new_items.push(Item::Fn(decl));
    }
    let mut out = program.clone();
    out.items.extend(new_items);
    (out, out_kernels, presets)
}

fn wgsl_uses_f16(source: &str) -> bool {
    source.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).any(|word| word == "f16")
}

/// Which `.warp.*` codegen path this emitter pass produces. wgpu is the
/// only backend that needs this distinction — WGSL subgroup builtins require
/// an `enable subgroups;` directive and are only valid when the adapter has
/// `wgpu::Features::SUBGROUP`, so `emit_device_wgsl` always emits both a
/// `Real` module (used when the feature is present at runtime) and, only for
/// programs that use `.warp.*`, an `Emulated` module (used when it isn't)
/// — see that function's doc comment.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WarpMode { Real, Emulated }

/// Fixed simulated warp size for the `Emulated` path — there's no real
/// subgroup to query a size from, so this is a documented constant rather
/// than a hardware value (matches the interpreter's `eval_gpu::WARP_SIZE` and
/// the existing host-side `__boring_gpu_warp_size` mock).
const EMULATED_WARP_SIZE: u32 = 32;

/// WGSL reserves every identifier starting with `__` (confirmed via a real
/// naga parse: "Identifier starts with a reserved prefix"). Buffer-qualified
/// fields are already routed through `current_buffer_renames`'s
/// `{kernel}_{field}` scheme, which never collides with this, but a bare
/// field name emitted verbatim — a params-uniform struct member/local unpack,
/// or a `'sync` fixed-array workgroup declaration — can still be one of a
/// few internally `__`-prefixed names: a labeled dynamic-shape array's
/// desugared shadow axes (`desugar_labeled_array.rs`'s `__name_axisN`) being
/// the one that actually reaches this backend. Reuses the existing `bp_`
/// (single underscore) convention this file already applies elsewhere (see
/// `try_emit_plain_index_method_stmt`'s discard-target rename) rather than
/// introducing a second one.
///
/// Separately, a *bare* Boring identifier (a kernel field, a `def()`-body
/// local, a function/method parameter, or a `for`-loop variable) can collide
/// with a real WGSL reserved keyword — same bug class as the Metal backend's
/// `msl_safe_ident` (`metal/device.rs`), except WGSL has no builtin *scalar*
/// type names in the same namespace as MSL's (`half`, `float`, ... — Boring
/// has no primitive spelled that way, so that specific risk doesn't reach this
/// backend at all), only real bare-word keywords. See `WGSL_RESERVED`'s own
/// doc comment for where that table comes from and `docs/wgpu-backend.md`'s
/// "Naming restrictions" section.
fn wgsl_safe_ident(name: &str) -> String {
    let base = match name.strip_prefix("__") {
        Some(rest) => format!("bp_{rest}"),
        None => name.to_string(),
    };
    if WGSL_RESERVED.contains(&base.as_str()) {
        format!("{base}_")
    } else {
        base
    }
}

/// A `'sync` fixed-size array workgroup field is always declared as
/// `var<workgroup> {name}: array<{elem}, {n}>;` (see `emit_kernel_decl`'s
/// "3. Workgroup" section) — module scope, and always typed with the literal
/// `array` type constructor. If the field's own (already `wgsl_safe_ident`-
/// sanitized) name is itself `array`, the declaration's *name* textually
/// equals the *type constructor keyword* used to spell its own type, and naga
/// rejects the whole declaration outright with `"declaration of `array` is
/// recursive"` — a distinct diagnostic from the reserved-keyword rejection
/// `wgsl_safe_ident` already guards against, and one that a same-named
/// *differently*-typed declaration (`var<workgroup> array: i32;`) does NOT
/// trigger, nor does a same-named *struct field* of any type (a struct
/// member is not itself a naga "declaration" in the sense this error checks).
/// Confirmed via a real naga parse (naga 30.0.1,
/// `naga::front::wgsl::parse_str`) — see CHANGELOG.md and
/// docs/wgpu-backend.md's "Naming restrictions" section.
///
/// This workgroup-array declaration is the *only* place this backend can
/// actually reach the bug from valid Boring source: a storage-buffer field's
/// WGSL name always goes through `current_buffer_renames`'s `{kernel}_{field}`
/// prefixing first (`emit_kernel_decl`'s "1. Array buffer fields" —
/// never bare `array`/`atomic`, so an atomic buffer field can't collide
/// either, even though its own type nests the `atomic<...>` keyword), and
/// every other bare-name declaration this backend emits (a params-uniform
/// scalar/array field, a `def()`-body local, a function/method parameter, a
/// `for`-loop variable) is either a struct field (verified harmless above) or
/// never itself spelled with the `array`/`atomic` type constructor as its own
/// declared type. Reuses `wgsl_safe_ident`'s existing trailing-`_` convention
/// rather than introducing a second one.
///
/// Kernel-prefixed (`{kernel}_{field}`, lowercased kernel name — matching
/// `current_buffer_renames`'s own scheme) for the same reason buffer fields
/// are: a `'sync`/`'actor` fixed-array field is *also* a module-scope WGSL
/// declaration (`var<workgroup> {name}: array<...>;`), so two unrelated
/// kernels that both happen to name their tile field the same thing (e.g.
/// `tile_x` in two independently-written tiled-matmul kernels) previously
/// collided at module scope — WGSL rejects the redefinition, but only at
/// real shader-module compile time (`Device::create_shader_module`), which
/// neither `boring build` nor `cargo build` reach. See CHANGELOG.md.
fn wgsl_workgroup_array_ident(kernel: &str, name: &str) -> String {
    let safe = format!("{}_{}", kernel.to_lowercase(), wgsl_safe_ident(name));
    if safe == "array" { format!("{safe}_") } else { safe }
}

/// WGSL reserved words, mirroring naga's own `RESERVED` table
/// (`naga::keywords::wgsl::RESERVED` — the actual parser/validator `wgpu`
/// uses at runtime to compile the WGSL text this backend emits, exactly the
/// tool the Metal backend's `MSL_KEYWORDS` table was verified against for the
/// analogous bug there) rather than the current WGSL spec's own "keyword
/// summary" table (https://www.w3.org/TR/WGSL/#keyword-summary): naga reserves
/// a considerably larger set than the spec's current grammar keywords, for
/// the language's own future growth (e.g. `class`, `import`, `std`, `crate`,
/// `Self`, `NULL` are all rejected as plain identifiers today despite naming
/// no current WGSL construct). Verified empirically against a real `naga`
/// parse (naga 30.0.1, `naga::front::wgsl::parse_str`) for a representative
/// sample of these, including every entry this fix's own regression tests
/// exercise — see CHANGELOG.md.
///
/// Deliberately does **not** include naga's separate `BUILTIN_IDENTIFIERS`
/// table (`array`, `atomic`, `ptr`, `bitcast`, `f32`, `vec2`, ...) — confirmed
/// via the same real `naga` parse that none of these are actually rejected as
/// a plain identifier (`word_as_ident` only consults `RESERVED`); they're
/// ordinary, shadowable identifiers outside of an actual type/builtin-call
/// position. (One real but narrower bug surfaced by that same probing — a
/// `'sync` fixed-array workgroup field named `array` hits a distinct naga
/// "declaration is recursive" parse error, since its own declared type also
/// spells `array` — is fixed separately by `wgsl_workgroup_array_ident`
/// rather than folded into this keyword fix; see that function's doc comment
/// for why an atomic-typed field can't reach the analogous case.)
///
/// Many entries below can never actually reach this backend as a Boring
/// identifier at all — Boring's own keyword list (`src/lexer/mod.rs`) already
/// reserves `let`/`var`/`struct`/`for`/`if`/`while`/`return`/etc. at the
/// Boring-source level — but are kept here anyway for exact parity with
/// naga's own source rather than hand-filtered, matching this file's
/// `MSL_KEYWORDS` precedent (`metal/device.rs`), which does the same.
const WGSL_RESERVED: &[&str] = &[
    "alias", "break", "case", "const", "const_assert", "continue", "continuing",
    "default", "diagnostic", "discard", "else", "enable", "false", "fn", "for",
    "if", "let", "loop", "override", "requires", "return", "struct", "switch",
    "true", "var", "while",
    "NULL", "Self",
    "abstract", "active", "alignas", "alignof", "as", "asm", "asm_fragment",
    "async", "attribute", "auto", "await", "become", "cast", "catch", "class",
    "co_await", "co_return", "co_yield", "coherent", "column_major", "common",
    "compile", "compile_fragment", "concept", "const_cast", "consteval",
    "constexpr", "constinit", "crate", "debugger", "decltype", "delete",
    "demote", "demote_to_helper", "do", "dynamic_cast", "enum", "explicit",
    "export", "extends", "extern", "external", "fallthrough", "filter",
    "final", "finally", "friend", "from", "fxgroup", "get", "goto",
    "groupshared", "highp", "impl", "implements", "import", "inline",
    "instanceof", "interface", "layout", "lowp", "macro", "macro_rules",
    "match", "mediump", "meta", "mod", "module", "move", "mut", "mutable",
    "namespace", "new", "nil", "noexcept", "noinline", "nointerpolation",
    "non_coherent", "noncoherent", "noperspective", "null", "nullptr", "of",
    "operator", "package", "packoffset", "partition", "pass", "patch",
    "pixelfragment", "precise", "precision", "premerge", "priv", "protected",
    "pub", "public", "readonly", "ref", "regardless", "register",
    "reinterpret_cast", "require", "resource", "restrict", "self", "set",
    "shared", "sizeof", "smooth", "snorm", "static", "static_assert",
    "static_cast", "std", "subroutine", "super", "target", "template", "this",
    "thread_local", "throw", "trait", "try", "type", "typedef", "typeid",
    "typename", "typeof", "union", "unless", "unorm", "unsafe", "unsized",
    "use", "using", "varying", "virtual", "volatile", "wgsl", "where", "with",
    "writeonly", "yield",
];

/// True when `ty` is a GPU-qualified array type (`[T]'global`, `'unified`, `'const`,
/// `'actor'global`, `'actor'unified`, `'surface`) — i.e. `Type::Qualified(Array-like,
/// OwnerQual::Gpu*)`, the shape a `[T]'global`/etc. *parameter* (not a kernel struct field
/// — those are `KernelFieldDecl`, handled entirely differently by `wgsl_buffer_type`)
/// parses to. `wgsl_type`/`wgsl_scalar` have no arm at all for this shape — `wgsl_scalar`'s
/// final catch-all silently produces `i32`, the original bug this module fixes.
///
/// The naive-looking follow-up fix — give such a parameter a WGSL `ptr<storage,
/// array<T>, access>` type and an explicit `&` at each call site, mirroring the Metal
/// backend's analogous `msl_free_fn_param_type` fix for a `device T*` parameter — does
/// **not** work on this backend: confirmed against real naga source (`naga-22.1.0` and
/// `naga-29.0.4`, both), `valid::function::validate_function` unconditionally rejects any
/// pointer function parameter whose address space isn't `Function`/`Private` — `Storage`
/// is hard-rejected with "is a pointer of space Storage {..}, which can't be passed into
/// functions". This isn't a naga gap that's since been closed either: WGSL's own spec
/// names this exact capability `unrestricted_pointer_parameters`, and naga still lists it
/// as `UnimplementedLanguageExtension` in its latest release (tracking issue
/// gfx-rs/naga#5158, open). So a storage-buffer pointer can never be a function parameter
/// on this backend, full stop — there is no `enable`/`requires` directive that lifts it.
///
/// The actual fix: a kernel's buffer-qualified field is *already* a module-scope WGSL
/// global (`@group(0) @binding(N) var<storage, ...> name: array<T>;`, see
/// `wgsl_buffer_type`) — visible to every function in the module without needing to be
/// passed as a parameter at all. So a GPU-array-qualified parameter is dropped from the
/// emitted signature and from every call site's argument list entirely, and every
/// reference to it inside the function's own body is substituted with the resolved
/// global's name instead (see `current_gpu_array_subst`). The one thing this needs that
/// an ordinary parameter doesn't: knowing, for every such parameter, which single global
/// it always resolves to — computed by `resolve_gpu_array_params` from a whole-program
/// scan of every call site (see `ParamSlot`/`GpuBinding`'s own doc comments for the
/// resolution rule and its deliberate scope limit).
///
/// `'local` (`OwnerQual::GpuLocal`) is deliberately excluded: it has no storage-buffer
/// backing at all (a per-thread/private array), a materially different shape this fix
/// doesn't attempt.
fn is_gpu_array_qualified_type(ty: &Type) -> bool {
    let Type::Qualified(inner, oq) = ty else { return false };
    let is_array = matches!(inner.as_ref(), Type::Array(_) | Type::ArrayN(_, _))
        || inner.as_labeled_array().is_some();
    is_array && matches!(oq,
        OwnerQual::GpuUnified | OwnerQual::GpuGlobal | OwnerQual::GpuConst
        | OwnerQual::GpuActorGlobal | OwnerQual::GpuActorUnified | OwnerQual::GpuSurface)
}

/// How a device function/method parameter is emitted — see `is_gpu_array_qualified_type`'s
/// doc comment for why a GPU-array-qualified parameter needs this at all.
#[derive(Clone, PartialEq, Eq)]
enum ParamSlot {
    /// An ordinary parameter — kept in the emitted signature and every call site's
    /// argument list unchanged, exactly as before this fix.
    Plain,
    /// A GPU-array-qualified parameter, along with what's known so far about which single
    /// buffer it's always called with (see `GpuBinding`).
    Gpu(GpuBinding),
}

/// Resolution state for one `ParamSlot::Gpu` parameter, accumulated by
/// `resolve_gpu_array_params` scanning every call site of the owning function across the
/// whole program. Deliberately scoped to the direct case only — a GPU-array-qualified
/// parameter resolves *only* when every call site passes a literal kernel buffer field
/// name (`Var(name)` where `name` is one of that call site's enclosing kernel's own
/// buffer-qualified fields); anything else (a free function forwarding one of its own such
/// parameters to another free function, a computed expression, or two call sites
/// disagreeing on which buffer) is `Poisoned`. Forwarding chains are a real, valid Boring
/// pattern this doesn't attempt to resolve — WGSL's own hard constraint (see
/// `is_gpu_array_qualified_type`) means there is no way to represent an *unresolved*
/// buffer-qualified parameter on this backend at all (unlike Metal/CUDA, where it's just
/// another pointer), so "not directly bound to one field everywhere" and "genuinely
/// unsupported here" are the same outcome for this backend, and get the same clear
/// `/* ERROR: ... */` placeholder rather than silently wrong codegen.
#[derive(Clone, PartialEq, Eq)]
enum GpuBinding {
    /// No call site has been examined yet.
    Unbound,
    /// Every call site examined so far passed this same kernel buffer field, whose
    /// resolved WGSL global name (`{kernel}_{field}`, matching `current_buffer_renames`'s
    /// own scheme) is this string.
    Bound(String),
    /// Fixed by `specialise_gpu_array_fns`: this is a per-buffer clone of a free function
    /// created for exactly this global, so call sites (including forwarding ones) never
    /// change it.
    Preset(String),
    /// Two call sites disagreed, or some call site passed something this fix can't
    /// resolve to a single buffer (a computed expression, a forwarded parameter, ...).
    Poisoned,
}

impl GpuBinding {
    fn resolved(&self) -> Option<&str> {
        match self { GpuBinding::Bound(g) | GpuBinding::Preset(g) => Some(g.as_str()), _ => None }
    }

    /// Folds in one more call site's evidence for this parameter — `None` means
    /// "unresolvable" (see `GpuBinding`'s doc comment), `Some(global)` a literal kernel
    /// buffer field's resolved WGSL name.
    fn merge(&mut self, evidence: Option<String>) {
        *self = match (&*self, evidence) {
            (GpuBinding::Preset(g), _) => GpuBinding::Preset(g.clone()),
            (GpuBinding::Poisoned, _) => GpuBinding::Poisoned,
            (_, None) => GpuBinding::Poisoned,
            (GpuBinding::Unbound, Some(g)) => GpuBinding::Bound(g),
            (GpuBinding::Bound(existing), Some(g)) => {
                if *existing == g { GpuBinding::Bound(existing.clone()) } else { GpuBinding::Poisoned }
            }
        };
    }
}

/// One call site's evidence for a GPU-array-qualified argument: `Some(global)` only when
/// `arg` is a bare `Var(name)` naming a buffer-qualified field of the kernel whose method
/// body this call site appears in (`kernel_ctx`) — resolved to that field's WGSL global
/// name, matching `current_buffer_renames`'s `{kernel}_{field}` scheme. `None` (meaning
/// "unresolvable", per `GpuBinding::merge`) for everything else, including a free-function
/// caller (`kernel_ctx: None` — a free function has no fields of its own to pass, only its
/// own already-GPU-array-qualified parameters, and forwarding those is out of scope, see
/// `GpuBinding`'s doc comment) and any non-`Var` argument expression.
fn gpu_array_call_evidence(arg: &Expr, kernel_ctx: Option<&KernelDecl>) -> Option<String> {
    let ExprKind::Var(name) = &arg.kind else { return None };
    let kernel = kernel_ctx?;
    let field = kernel.fields.iter().find(|f| &f.name == name)?;
    if !is_buffer_field(field) { return None; }
    Some(format!("{}_{}", kernel.name.to_lowercase(), name))
}

/// Scans every call site in `stmts` — recursing into every expression/statement shape
/// `DeviceEmitter::expr`/`emit_stmt` actually support in device code (this backend already
/// falls back to a `/* unsupported */` placeholder for anything else, so a call hidden
/// inside an unsupported shape can never reach real codegen anyway) — folding each GPU-
/// array-qualified argument's evidence into `bindings`. `kernel_ctx` is `Some(k)` while
/// scanning one of kernel `k`'s own methods (including its entry point), `None` while
/// scanning a free function's body (see `gpu_array_call_evidence`'s doc comment for why
/// that distinction matters).
fn resolve_calls_in_stmts(
    stmts: &[Stmt],
    kernel_ctx: Option<&KernelDecl>,
    bindings: &mut std::collections::HashMap<String, Vec<ParamSlot>>,
) {
    for s in stmts { resolve_calls_in_stmt(s, kernel_ctx, bindings); }
}

fn resolve_calls_in_stmt(
    stmt: &Stmt,
    kernel_ctx: Option<&KernelDecl>,
    bindings: &mut std::collections::HashMap<String, Vec<ParamSlot>>,
) {
    match stmt {
        Stmt::Let(l) => { if let Some(v) = &l.value { resolve_calls_in_expr(v, kernel_ctx, bindings); } }
        Stmt::Expr(e) => resolve_calls_in_expr(e, kernel_ctx, bindings),
        Stmt::Return(r) => { if let Some(v) = &r.value { resolve_calls_in_expr(v, kernel_ctx, bindings); } }
        Stmt::If(i) => {
            for (cond, body) in &i.branches {
                resolve_calls_in_expr(cond, kernel_ctx, bindings);
                resolve_calls_in_stmts(body, kernel_ctx, bindings);
            }
            if let Some(b) = &i.else_body { resolve_calls_in_stmts(b, kernel_ctx, bindings); }
        }
        Stmt::For(f) => {
            resolve_calls_in_expr(&f.iterable, kernel_ctx, bindings);
            resolve_calls_in_stmts(&f.body, kernel_ctx, bindings);
        }
        Stmt::While(w) => {
            resolve_calls_in_expr(&w.condition, kernel_ctx, bindings);
            resolve_calls_in_stmts(&w.body, kernel_ctx, bindings);
        }
        _ => {}
    }
}

fn resolve_calls_in_expr(
    expr: &Expr,
    kernel_ctx: Option<&KernelDecl>,
    bindings: &mut std::collections::HashMap<String, Vec<ParamSlot>>,
) {
    /// Folds each arg's evidence into `key`'s tracked `ParamSlot::Gpu` positions, if `key`
    /// is a tracked function at all (untracked names — builtins, non-reachable free
    /// functions — are silently ignored, same as elsewhere in this file).
    fn fold_call(
        key: &str,
        args: &[Arg],
        kernel_ctx: Option<&KernelDecl>,
        bindings: &mut std::collections::HashMap<String, Vec<ParamSlot>>,
    ) {
        let Some(slots) = bindings.get_mut(key) else { return };
        for (i, slot) in slots.iter_mut().enumerate() {
            if let ParamSlot::Gpu(state) = slot {
                let evidence = args.get(i).and_then(|a| gpu_array_call_evidence(&a.value, kernel_ctx));
                state.merge(evidence);
            }
        }
    }

    match &expr.kind {
        ExprKind::BinOp(_, l, r) => {
            resolve_calls_in_expr(l, kernel_ctx, bindings);
            resolve_calls_in_expr(r, kernel_ctx, bindings);
        }
        ExprKind::UnaryOp(_, v) => resolve_calls_in_expr(v, kernel_ctx, bindings),
        ExprKind::Assign(l, r) => {
            resolve_calls_in_expr(l, kernel_ctx, bindings);
            resolve_calls_in_expr(r, kernel_ctx, bindings);
        }
        ExprKind::Index(a, i) => {
            resolve_calls_in_expr(a, kernel_ctx, bindings);
            resolve_calls_in_expr(i, kernel_ctx, bindings);
        }
        ExprKind::Field(o, _) => resolve_calls_in_expr(o, kernel_ctx, bindings),
        ExprKind::Cast(inner, _) => resolve_calls_in_expr(inner, kernel_ctx, bindings),
        ExprKind::Call(callee, args) => {
            if let ExprKind::Var(name) = &callee.kind {
                fold_call(name, args, kernel_ctx, bindings);
            }
            resolve_calls_in_expr(callee, kernel_ctx, bindings);
            for a in args { resolve_calls_in_expr(&a.value, kernel_ctx, bindings); }
        }
        ExprKind::MethodCall(obj, method, args) => {
            if matches!(&obj.kind, ExprKind::Var(n) if n == "self") {
                if let Some(kernel) = kernel_ctx {
                    let key = format!("{}_{}", kernel.name, method);
                    fold_call(&key, args, kernel_ctx, bindings);
                }
            }
            resolve_calls_in_expr(obj, kernel_ctx, bindings);
            for a in args { resolve_calls_in_expr(&a.value, kernel_ctx, bindings); }
        }
        ExprKind::If(i) => {
            for (cond, body) in &i.branches {
                resolve_calls_in_expr(cond, kernel_ctx, bindings);
                resolve_calls_in_stmts(body, kernel_ctx, bindings);
            }
            if let Some(b) = &i.else_body { resolve_calls_in_stmts(b, kernel_ctx, bindings); }
        }
        _ => {}
    }
}

struct DeviceEmitter {
    out: String,
    indent: usize,
    current_fields: Vec<KernelFieldDecl>,
    current_kernel: String,
    auto_sync: bool,
    // Stores the unevaluated RHS `Expr`, not a pre-rendered string: rendering happens lazily at
    // the actual reference site (see its lookup below). A top-level scalar's value is rendered
    // eagerly here would call `expr()` on EVERY top-level scalar constant in the whole program,
    // including ones no kernel ever references — a `let int X = 1099511627776` (2^40, a GGUF
    // bounds-check constant with nothing to do with the GPU) hit this exact case: `expr()`'s
    // `ExprKind::Int` arm pushes a hard "out of u32 range" error unconditionally, failing the
    // whole wgpu build over a constant no kernel body ever touches. Deferring the render to the
    // lookup site means the error (still correct WGSL cannot represent it) only fires if a
    // kernel genuinely tries to use the value.
    top_level_scalars: std::collections::HashMap<String, Expr>,
    /// Buffer/uniform field name → kernel-prefixed WGSL variable name for the kernel
    /// currently being emitted. All kernels share one WGSL module, so their storage/uniform
    /// bindings live in one flat global namespace — two kernels both declaring a field
    /// named `a` would otherwise emit two conflicting `var<storage,...> a: ...` at module
    /// scope. Declarations get the prefixed name; body references are rewritten to match.
    current_buffer_renames: std::collections::HashMap<String, String>,
    /// Block sizes per kernel, extracted from call sites: kernel_name → (bx, by, bz).
    block_sizes: std::collections::HashMap<String, (u32, u32, u32)>,
    /// Errors accumulated during emission (e.g. unsupported qualifiers). Propagated up
    /// through `emit_device_wgsl`'s return value and from there into `WgpuOutput::errors`
    /// (see `transpile_wgpu`) — this used to be silently dropped at the `emit_device_wgsl`
    /// boundary, so a program that tripped one of these pushes still built "successfully"
    /// with silently broken generated WGSL instead of failing with the diagnostic already
    /// computed here.
    pub errors: Vec<TranspileError>,
    /// Real-subgroup vs. shared-memory-emulated `.warp.*` codegen (see `WarpMode`).
    mode: WarpMode,
    use_override: bool,
    /// Set once per program by `emit_device_wgsl`: does any kernel in this
    /// program use `.warp.*`? Gates the `enable subgroups;` directive (`Real`
    /// mode) and whether any per-kernel warp scaffolding is emitted at all.
    program_uses_warp: bool,
    /// Uniqueness counter for the temporary variable names the `Emulated` shuffle
    /// expansion introduces (`Stmt::Let` handling) — WGSL has no shadowing, so two
    /// shuffle call sites in the same kernel can't reuse the same temp names.
    warp_tmp_counter: u32,
    /// `name -> concrete_value` const-generic substitution for the kernel currently
    /// being emitted (e.g. `{"W": 3, "H": 1}` for a monomorphised `Blur_3_1`), from
    /// `super::resolve_effective_kernels`'s `kernel_consts` map — see that map's doc
    /// comment for why the body needs this even though `fields` are already
    /// substituted by `monomorphise_type`. Empty for a non-generic kernel.
    current_kernel_consts: std::collections::HashMap<String, i64>,
    /// True while emitting the body of a `void`-returning device function/method --
    /// see `metal::device`'s identical field.
    current_fn_is_void: bool,
    /// Declared Boring type of every local binding/parameter seen so far in the
    /// device function/method *currently being emitted* (explicit, or a best-effort
    /// guess from a literal/cast initializer) -- mirrors `metal::device::DeviceEmitter`'s
    /// identical `locals` field. Lets `infer_shuffle_elem_type` resolve a shuffled
    /// *local variable*'s real WGSL scalar type under `Emulated` mode instead of
    /// silently falling back to `f32` for anything not a kernel field (the bug this
    /// field exists to fix). Reset at the top of each `emit_free_device_fn`/
    /// `emit_device_fn`/`emit_entry_point`, same as `current_fields`.
    locals: std::collections::HashMap<String, Type>,
    /// Emitted device-function name (`decl.name` for a free function, `"{kernel}_{method}"`
    /// for a kernel struct's own device helper method) → per-position resolution of its
    /// GPU-array-qualified parameters (`[T]'global`/`'unified`/`'const`/`'actor'global`/
    /// `'actor'unified`/`'surface`). Built once, up front, in `emit_program` by two
    /// whole-program passes (`ParamSlot`'s doc comment explains why this can't be answered
    /// per-function the way an ordinary parameter type can).
    gpu_array_params: std::collections::HashMap<String, Vec<ParamSlot>>,
    /// Per-buffer free-function clones from `specialise_gpu_array_fns`: clone name → the
    /// global each GPU-array parameter position is fixed to (`None` for an ordinary one).
    gpu_array_presets: std::collections::HashMap<String, Vec<Option<String>>>,
    /// WGSL global name (`{kernel}_{field}`) → the kernel buffer field it backs, so a free
    /// function's GPU-array parameter bound to it can be treated as that field (packed
    /// `uint8`/`uint16` element access, atomics).
    buffer_globals: std::collections::HashMap<String, KernelFieldDecl>,
    /// Parameter name → WGSL substitution text, for the device function/method *currently
    /// being emitted*'s own GPU-array-qualified parameters (see `ParamSlot`). Every
    /// occurrence of such a parameter name inside this body (`expr()`'s `ExprKind::Var` arm)
    /// is replaced by this text instead of being treated as an ordinary local — either the
    /// resolved WGSL global variable name (used exactly like a kernel buffer field
    /// reference, since that's genuinely what it is at that point) or an inline
    /// `/* ERROR: ... */` placeholder. Reset (overwritten wholesale) at the top of
    /// `emit_free_device_fn`/`emit_device_fn`/`emit_entry_point` — exactly one of those
    /// three is ever "current" during body emission.
    current_gpu_array_subst: std::collections::HashMap<String, String>,
    /// Fixed-point format of the device function being emitted's return type, so an untyped
    /// literal in a `return`/tail position folds to the raw integer (see `fixed.rs`).
    current_ret_fmt: Option<crate::fixed::FixedFmt>,
    /// Fixed-point formats of each device function's parameters (free functions by name, kernel
    /// methods as `self::name`), so an untyped literal argument folds to the raw integer.
    fn_param_fmts: std::collections::HashMap<String, Vec<Option<crate::fixed::FixedFmt>>>,
    /// Same keys: the fixed-point format of each device function's return type.
    fn_ret_fmts: std::collections::HashMap<String, Option<crate::fixed::FixedFmt>>,
    /// `bp_fx_*` helper functions the emitted code calls (spliced into the module at the end).
    fixed_helpers: std::collections::BTreeSet<&'static str>,
}

impl DeviceEmitter {
    fn new(mode: WarpMode) -> Self {
        Self {
            out: String::new(),
            indent: 0,
            current_fields: vec![],
            current_kernel: String::new(),
            auto_sync: false,
            top_level_scalars: std::collections::HashMap::new(),
            current_buffer_renames: std::collections::HashMap::new(),
            block_sizes: std::collections::HashMap::new(),
            errors: vec![],
            mode,
            use_override: false,
            program_uses_warp: false,
            warp_tmp_counter: 0,
            current_kernel_consts: std::collections::HashMap::new(),
            current_fn_is_void: true,
            locals: std::collections::HashMap::new(),
            gpu_array_params: std::collections::HashMap::new(),
            gpu_array_presets: std::collections::HashMap::new(),
            buffer_globals: std::collections::HashMap::new(),
            current_gpu_array_subst: std::collections::HashMap::new(),
            current_ret_fmt: None,
            fn_param_fmts: std::collections::HashMap::new(),
            fn_ret_fmts: std::collections::HashMap::new(),
            fixed_helpers: std::collections::BTreeSet::new(),
        }
    }

    fn line(&mut self, s: &str) {
        let ind = "    ".repeat(self.indent);
        self.out.push_str(&ind);
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn blank(&mut self) { self.out.push('\n'); }

    fn emit_program(
        &mut self,
        program: &Program,
        effective_kernels: &[crate::ast::KernelDecl],
        kernel_consts: &super::KernelConstsMap,
    ) {
        for item in &program.items {
            match item {
                Item::Fn(decl) => {
                    self.fn_param_fmts.insert(decl.name.clone(),
                        decl.params.iter().map(|p| p.ty.as_ref().and_then(fixed::fixed_fmt_of_type)).collect());
                    self.fn_ret_fmts.insert(decl.name.clone(), decl.return_ty.as_ref().and_then(fixed::fixed_fmt_of_type));
                }
                Item::Kernel(k) => for m in &k.methods {
                    self.fn_param_fmts.insert(format!("self::{}", m.name),
                        m.params.iter().map(|p| p.ty.as_ref().and_then(fixed::fixed_fmt_of_type)).collect());
                    self.fn_ret_fmts.insert(format!("self::{}", m.name), m.return_ty.as_ref().and_then(fixed::fixed_fmt_of_type));
                },
                _ => {}
            }
        }
        // Pre-pass: collect top-level scalar lets for inlining.
        for item in &program.items {
            if let Item::Let(s) = item {
                if let Some(val) = &s.value {
                    let is_scalar = crate::transpiler::helpers::is_scalar_let_value(val, s.ty.as_ref());
                    if is_scalar {
                        self.top_level_scalars.insert(s.name.clone(), val.clone());
                    }
                }
            }
        }

        self.line("// Generated by boring build --target wgpu.");
        // `enable` directives must precede every other module-scope declaration —
        // only emitted in the `Real` module, and only when some kernel actually
        // uses `.warp.*` (see `WarpMode`'s doc comment).
        if self.mode == WarpMode::Real && self.program_uses_warp {
            self.line("enable subgroups;");
        }
        self.blank();

        // Emit user-defined structs used in kernel fields.
        self.emit_user_structs(program);

        // Built-in Dimension type (i32 fields for easy arithmetic with thread indices).
        self.line("struct Dimension {");
        self.indent += 1;
        self.line("width: i32,");
        self.line("height: i32,");
        self.indent -= 1;
        self.line("}");
        self.blank();
        // `bp_fx_*` fixed-point helpers (only when used) are spliced in here at the end.
        let fixed_prelude_pos = self.out.len();

        // Pre-pass: extract block sizes from kernel call sites.
        self.block_sizes = collect_block_sizes(program);

        // Emit free functions as WGSL helpers, but only those actually reachable from a
        // kernel's device code (`def ()` entry point or device helper methods). A `use`d
        // file merged into the same program for its GPU kernels may pull in ordinary
        // host-only helpers (e.g. a CPU array-building `zeros()`/`vec_add()`) that a kernel
        // never calls and that don't even have a valid WGSL translation (dynamic `.push()`
        // growth, `HashMap`, `String`, ...) -- emitting those unconditionally produced
        // invalid WGSL (`/* unsupported: ... */` placeholders) that failed shader
        // compilation at runtime even though nothing in the actual kernel graph needed them.
        let free_fns: std::collections::HashMap<&str, &FnDecl> = program.items.iter()
            .filter_map(|item| match item {
                Item::Fn(decl) if decl.qualifier.is_none() && !decl.task => Some((decl.name.as_str(), decl)),
                _ => None,
            })
            .collect();
        let mut reachable: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut frontier: Vec<String> = Vec::new();
        for decl in effective_kernels {
            for method in &decl.methods {
                collect_called_fn_names(&method.body, &mut frontier);
            }
        }
        while let Some(name) = frontier.pop() {
            if !free_fns.contains_key(name.as_str()) { continue; }
            if !reachable.insert(name.clone()) { continue; } // already visited
            collect_called_fn_names(&free_fns[name.as_str()].body, &mut frontier);
        }

        // Pre-pass: resolve every GPU-array-qualified parameter's binding (see
        // `is_gpu_array_qualified_type`'s doc comment for why this exists at all) — a
        // single whole-program pass, up front, so it's ready before any function body
        // (whose own emission needs it, via `current_gpu_array_subst`) is emitted.
        let mut gpu_array_params: std::collections::HashMap<String, Vec<ParamSlot>> = std::collections::HashMap::new();
        for name in &reachable {
            let decl = free_fns[name.as_str()];
            let preset = self.gpu_array_presets.get(&decl.name);
            let slots = decl.params.iter().enumerate()
                .map(|(i, p)| if p.ty.as_ref().is_some_and(is_gpu_array_qualified_type) {
                    match preset.and_then(|v| v.get(i)).cloned().flatten() {
                        Some(g) => ParamSlot::Gpu(GpuBinding::Preset(g)),
                        None => ParamSlot::Gpu(GpuBinding::Unbound),
                    }
                } else {
                    ParamSlot::Plain
                })
                .collect();
            gpu_array_params.insert(decl.name.clone(), slots);
        }
        for decl in effective_kernels {
            for method in &decl.methods {
                if method.name.is_empty() { continue; }
                let key = format!("{}_{}", decl.name, method.name);
                let slots = method.params.iter()
                    .map(|p| if p.ty.as_ref().is_some_and(is_gpu_array_qualified_type) {
                        ParamSlot::Gpu(GpuBinding::Unbound)
                    } else {
                        ParamSlot::Plain
                    })
                    .collect();
                gpu_array_params.insert(key, slots);
            }
        }
        for name in &reachable {
            resolve_calls_in_stmts(&free_fns[name.as_str()].body, None, &mut gpu_array_params);
        }
        for decl in effective_kernels {
            for method in &decl.methods {
                resolve_calls_in_stmts(&method.body, Some(decl), &mut gpu_array_params);
            }
        }
        self.gpu_array_params = gpu_array_params;
        for decl in effective_kernels {
            for f in decl.fields.iter().filter(|f| is_buffer_field(f)) {
                self.buffer_globals.insert(format!("{}_{}", decl.name.to_lowercase(), f.name), f.clone());
            }
        }

        for item in &program.items {
            if let Item::Fn(decl) = item {
                if decl.qualifier.is_none() && !decl.task && reachable.contains(decl.name.as_str()) {
                    self.emit_free_device_fn(decl);
                    self.blank();
                }
            }
        }

        for decl in effective_kernels {
            self.current_kernel_consts = kernel_consts.get(&decl.name).cloned().unwrap_or_default();
            self.emit_kernel_decl(decl);
        }
        let helpers = self.fixed_helpers_wgsl();
        if !helpers.is_empty() {
            self.out.insert_str(fixed_prelude_pos, &format!("{helpers}\n"));
        }
    }

    /// Builds `current_gpu_array_subst` for the device function/method named `key`
    /// (`decl.name` for a free function, `"{kernel}_{method}"` for a kernel device
    /// method) from its resolved `gpu_array_params` entry — see `current_gpu_array_subst`'s
    /// doc comment for what the substitution text means in each case.
    ///
    /// An unresolved (`Poisoned`/`Unbound`) parameter still gets an inline `/* ERROR: ... */`
    /// WGSL comment at its every reference (readable if someone inspects the generated
    /// shader directly), but that alone doesn't fail the build — naga happily compiles the
    /// comment plus whatever's emitted after it. So this also pushes a real error onto
    /// `self.errors`, which `emit_device_wgsl`/`transpile_wgpu` surface as an actual build
    /// failure with a clear diagnostic instead.
    fn build_gpu_array_subst(&mut self, key: &str, params: &[Param]) -> std::collections::HashMap<String, String> {
        let mut subst = std::collections::HashMap::new();
        let slots = match self.gpu_array_params.get(key) {
            Some(slots) => slots.clone(),
            None => return subst,
        };
        for (p, slot) in params.iter().zip(slots.iter()) {
            if let ParamSlot::Gpu(state) = slot {
                let text = match state.resolved() {
                    Some(global) => global.to_string(),
                    None => {
                        self.errors.push(TranspileError::at(format!(
                            "`{}`'s GPU-array-qualified parameter `{}` is not supported on \
                             --target wgpu here — WGSL forbids passing a storage buffer as a function \
                             parameter at all (the `unrestricted_pointer_parameters` WGSL extension isn't \
                             implemented by naga/wgpu — see gfx-rs/naga#5158); this parameter must be bound \
                             to the exact same kernel buffer field at every call site in the program",
                            key, p.name
                        ), p.line, p.col));
                        format!(
                            "/* ERROR: `{}`'s GPU-array-qualified parameter `{}` is not supported on \
                             --target wgpu here — see the reported diagnostic for details */ i32",
                            key, p.name
                        )
                    }
                };
                subst.insert(p.name.clone(), text);
            }
        }
        subst
    }

    /// Parameters of `key` that are GPU-array-qualified — such a parameter is dropped
    /// entirely from the emitted signature (see `is_gpu_array_qualified_type`'s doc
    /// comment): every reference to it inside the body is substituted via
    /// `current_gpu_array_subst` instead, so it needs no parameter slot of its own.
    fn plain_params_wgsl(&self, key: &str, params: &[Param]) -> Vec<String> {
        let empty = Vec::new();
        let slots = self.gpu_array_params.get(key).unwrap_or(&empty);
        params.iter().enumerate().filter_map(|(i, p)| {
            if matches!(slots.get(i), Some(ParamSlot::Gpu(_))) {
                None
            } else {
                let ty = p.ty.as_ref().map(wgsl_type).unwrap_or_else(|| "i32".into());
                Some(format!("{}: {}", wgsl_safe_ident(&p.name), ty))
            }
        }).collect()
    }

    fn emit_free_device_fn(&mut self, decl: &crate::ast::FnDecl) {
        let ret = decl.return_ty.as_ref().map(wgsl_type).unwrap_or_else(|| "void".into());
        self.current_gpu_array_subst = self.build_gpu_array_subst(&decl.name, &decl.params);
        // A bound GPU-array parameter behaves as the kernel buffer field it is bound to.
        self.current_fields.clear();
        self.current_buffer_renames.clear();
        for (name, global) in self.current_gpu_array_subst.clone() {
            if let Some(field) = self.buffer_globals.get(&global) {
                let mut f = field.clone();
                f.name = name.clone();
                self.current_fields.push(f);
                self.current_buffer_renames.insert(name, global);
            }
        }
        self.current_ret_fmt = decl.return_ty.as_ref().and_then(fixed::fixed_fmt_of_type);
        self.check_fixed_signature(&decl.params, decl.return_ty.as_ref(), decl.line, decl.col);
        self.locals.clear();
        for p in &decl.params {
            if let Some(ty) = &p.ty { self.locals.insert(p.name.clone(), ty.clone()); }
        }
        let params: Vec<String> = self.plain_params_wgsl(&decl.name, &decl.params);
        self.line(&format!("fn {}({}) -> {} {{", decl.name, params.join(", "), ret));
        self.indent += 1;
        self.current_fn_is_void = ret == "void";
        let last_idx = decl.body.len().saturating_sub(1);
        for (i, stmt) in decl.body.iter().enumerate() { self.emit_stmt(stmt, i == last_idx); }
        self.indent -= 1;
        self.line("}");
    }

    /// Emit WGSL struct declarations for Boring structs referenced in kernel fields.
    fn emit_user_structs(&mut self, program: &Program) {
        // Collect struct names used in kernel fields.
        let mut used: std::collections::HashSet<String> = std::collections::HashSet::new();
        for item in &program.items {
            if let Item::Kernel(decl) = item {
                for f in &decl.fields {
                    if let Some(n) = inner_named_type(&f.ty) {
                        used.insert(n.to_string());
                    }
                }
            }
        }
        for item in &program.items {
            if let Item::Struct(s) = item {
                if used.contains(&s.name) {
                    self.line(&format!("struct {} {{", s.name));
                    self.indent += 1;
                    for f in &s.fields {
                        self.line(&format!("{}: {},", f.name, wgsl_type(&f.ty)));
                    }
                    self.indent -= 1;
                    self.line("}");
                    self.blank();
                }
            }
        }
    }

    fn emit_kernel_decl(&mut self, decl: &KernelDecl) {
        self.current_fields = decl.fields.clone();
        self.current_kernel = decl.name.clone();
        self.current_buffer_renames = decl.fields.iter()
            .filter(|f| is_buffer_field(f))
            .map(|f| (f.name.clone(), format!("{}_{}", decl.name.to_lowercase(), f.name)))
            .collect();

        self.check_fixed_fields(decl);

        // Validate: reject dynamic 'sync fields ([T]'sync without size).
        for f in &decl.fields {
            if matches!(f.qual, GpuQual::Actor)
                && matches!(f.ty, Type::Array(_)) {
                    self.errors.push(TranspileError::at(format!(
                        "kernel {}: dynamic '[T]'sync field '{}' is not supported on --target wgpu — \
                         WGSL requires a compile-time workgroup size; use '[T, N]'sync' instead",
                        decl.name, f.name
                    ), f.line, f.col));
                }
        }

        // Validate: reject storage-buffer fields whose element type WGSL can't represent
        // at its native byte width (see `buffer_elem_unsupported_width_name`'s doc comment
        // for why this is a hard error for buffers, unlike the same types on a scalar
        // param — a `/* ERROR */`-commented type alone doesn't fail the naga build, so
        // this must go through `self.errors` the same way the check above does.
        for f in &decl.fields {
            if is_buffer_field(f) {
                if let Some(inner) = buffer_field_elem_ty(f) {
                    if let Some(name) = buffer_elem_unsupported_width_name(inner) {
                        let message = format!(
                                "kernel {}: buffer field '{}' has element type `{}`, which is not \
                                 supported as a storage-buffer element on --target wgpu — WGSL has no \
                                 matching integer width, so this field would be declared as a 4-byte \
                                 `array<{}>` while the host uploads/sizes it at `{}`'s real (different) \
                                 byte width; every WGSL-side index beyond the first element would then \
                                 address the wrong bytes. Use `int32`/`uint32` (or `float32`) instead",
                                decl.name, f.name, name,
                                if name.starts_with('u') { "u32" } else { "i32" }, name
                            );
                        self.errors.push(TranspileError::at(message, f.line, f.col));
                    }
                }
            }
        }

        self.line(&format!("// ─── kernel {} ───", decl.name));
        self.blank();

        // Collect all fields that need bindings: unified, global, actor, surface, const.
        // Scalar local/const fields go into a params uniform struct.
        let has_params = decl.fields.iter().any(is_params_field);
        let mut binding: u32 = 0;

        // 1. Array buffer fields.
        for f in &decl.fields {
            if is_buffer_field(f) {
                let (access, ty) = wgsl_buffer_type(f);
                let var_name = self.current_buffer_renames[&f.name].clone();
                self.line(&format!("@group(0) @binding({}) var<storage, {}> {}: {};",
                    binding, access, var_name, ty));
                binding += 1;
                if matches!(f.qual, GpuQual::ActorGlobal | GpuQual::ActorUnified) && packed_buffer_is_atomic(f) {
                    for l in PACKED_RMW_WGSL.replace("{BUF}", &var_name).lines() { self.line(l); }
                }
            }
        }

        // 2. Uniform params struct (scalars + fixed arrays + Dimension fields).
        if has_params {
            self.emit_params_struct(decl, binding);
            binding += 1;
        }
        let _ = binding;

        // 3. Workgroup ('sync fixed arrays) — must be module-scope `var<workgroup>`
        // declarations in WGSL, not statements inside the function body.
        for f in &decl.fields {
            if matches!(f.qual, GpuQual::Actor) {
                if let Type::ArrayN(inner, n) = &f.ty {
                    self.line(&format!("var<workgroup> {}: array<{}, {}>;",
                        wgsl_workgroup_array_ident(&decl.name, &f.name), wgsl_scalar(inner), n));
                } else if let Some((elem, _)) = f.ty.as_labeled_array() {
                    // See cuda::device's identical `labeled_array_len()` note:
                    // `None` (a const-generic axis) isn't handled here yet.
                    if let Some(len) = f.ty.labeled_array_len() {
                        self.line(&format!("var<workgroup> {}: array<{}, {}>;",
                            wgsl_workgroup_array_ident(&decl.name, &f.name), wgsl_scalar(elem), len));
                    }
                }
            }
        }

        // 3.5. `Emulated`-mode `.warp.shuffle_*` scratch buffers — one per
        // distinct WGSL scalar type actually shuffled in this kernel, sized to
        // its workgroup thread count (see `WarpMode`'s doc comment).
        if self.mode == WarpMode::Emulated && self.program_uses_warp {
            let mut elem_types = std::collections::BTreeSet::new();
            for m in &decl.methods {
                // Best-effort up-front map of this method's own locals/params, so
                // a shuffled *local variable* (not just a kernel field) resolves to
                // its real declared type here too -- must mirror `emit_stmt`'s live
                // `self.locals` tracking, since this collector runs as a static
                // pre-pass before any statement is actually emitted.
                let mut locals = std::collections::HashMap::new();
                for p in &m.params {
                    if let Some(ty) = &p.ty { locals.insert(p.name.clone(), ty.clone()); }
                }
                collect_locals_stmts(&m.body, &mut locals);
                collect_shuffle_elem_types_stmts(&m.body, &decl.fields, &locals, &mut elem_types);
            }
            if !elem_types.is_empty() {
                let (bx, by, bz) = self.block_sizes.get(&decl.name)
                    .or_else(|| self.block_sizes.get(&decl.name.to_lowercase()))
                    .copied().unwrap_or((1, 1, 1));
                let wg_len = bx * by * bz;
                for ty in &elem_types {
                    self.line(&format!("var<workgroup> {}: array<{}, {}>;",
                        warp_scratch_var_name(&decl.name, ty), ty, wg_len));
                }
            }
        }

        self.blank();

        self.blank();

        // Device helper functions (named def methods).
        for method in &decl.methods {
            if !method.name.is_empty() {
                self.emit_device_fn(&decl.name, method);
                self.blank();
            }
        }

        // Entry point: `def ()`.
        if let Some(entry) = decl.methods.iter().find(|m| m.name.is_empty()) {
            self.emit_entry_point(decl, entry);
            self.blank();
        }
    }

    fn emit_params_struct(&mut self, decl: &KernelDecl, binding: u32) {
        let struct_name = format!("{}Params", decl.name);
        self.line(&format!("struct {} {{", struct_name));
        self.indent += 1;
        for f in &decl.fields {
            if is_params_field(f) {
                let name = wgsl_safe_ident(&f.name);
                match &f.ty {
                    Type::Named(n) if n == "Dimension" => {
                        self.line(&format!("{name}_w: i32,"));
                        self.line(&format!("{name}_h: i32,"));
                    }
                    Type::ArrayN(inner, n) if fixed::fixed_fmt_of_type(inner).is_some_and(|x| x.width() > 32) => {
                        // 64-bit raws: two u32 words per element (a `vec2<u32>` array would be 8-aligned).
                        self.line(&format!("{}: array<u32, {}>,", name, 2 * n));
                    }
                    Type::ArrayN(inner, n) => {
                        self.line(&format!("{}: array<{}, {}>,", name, wgsl_param_scalar(inner), n));
                    }
                    ty if ty.as_labeled_array().is_some() && ty.labeled_array_len().is_some() => {
                        let (elem, _) = ty.as_labeled_array().unwrap();
                        let len = ty.labeled_array_len().unwrap();
                        if fixed::fixed_fmt_of_type(elem).is_some_and(|x| x.width() > 32) {
                            self.line(&format!("{}: array<u32, {}>,", name, 2 * len));
                        } else {
                            self.line(&format!("{}: array<{}, {}>,", name, wgsl_param_scalar(elem), len));
                        }
                    }
                    ty if fixed::fixed_fmt_of_type(ty).is_some_and(|x| x.width() > 32) => {
                        // A 64-bit raw crosses as two u32 slots (a `vec2<u32>` member would be 8-aligned).
                        self.line(&format!("{name}_lo: u32,"));
                        self.line(&format!("{name}_hi: u32,"));
                    }
                    _ => {
                        self.line(&format!("{}: {},", name, wgsl_param_scalar(&f.ty)));
                    }
                }
            }
        }
        self.indent -= 1;
        self.line("}");
        let var_name = format!("{}_params", decl.name.to_lowercase());
        // See `super::kernel_params_use_storage`'s doc comment: a fixed-size
        // scalar array field can't live in `var<uniform>` (std140 requires a
        // 16-byte array stride there) — fall back to `var<storage, read>`
        // (std430, 4-byte stride) whenever one is present.
        let addr_space = if super::kernel_params_use_storage(decl) { "storage, read" } else { "uniform" };
        self.line(&format!(
            "@group(0) @binding({}) var<{}> {}: {};",
            binding, addr_space, var_name, struct_name
        ));
        self.blank();
    }

    fn emit_device_fn(&mut self, kernel: &str, method: &FnDecl) {
        let ret = method.return_ty.as_ref()
            .map(wgsl_type)
            .unwrap_or_else(|| "void".into());
        let fn_name = format!("{}_{}", kernel, method.name);
        self.current_gpu_array_subst = self.build_gpu_array_subst(&fn_name, &method.params);
        self.current_ret_fmt = method.return_ty.as_ref().and_then(fixed::fixed_fmt_of_type);
        self.check_fixed_signature(&method.params, method.return_ty.as_ref(), method.line, method.col);
        self.locals.clear();
        for p in &method.params {
            if let Some(ty) = &p.ty { self.locals.insert(p.name.clone(), ty.clone()); }
        }
        let params: Vec<String> = self.plain_params_wgsl(&fn_name, &method.params);
        if ret == "void" {
            self.line(&format!("fn {}({}) {{", fn_name, params.join(", ")));
        } else {
            self.line(&format!("fn {}({}) -> {} {{", fn_name, params.join(", "), ret));
        }
        self.indent += 1;
        self.current_fn_is_void = ret == "void";
        let last_idx = method.body.len().saturating_sub(1);
        for (i, stmt) in method.body.iter().enumerate() { self.emit_stmt(stmt, i == last_idx); }
        self.indent -= 1;
        self.line("}");
    }

    fn emit_entry_point(&mut self, decl: &KernelDecl, entry: &FnDecl) {
        // The entry point is always `void` (a GPU kernel entry has no return value).
        self.current_fn_is_void = true;
        self.current_ret_fmt = None;
        // The entry point never has its own GPU-array-qualified extra parameters (only
        // kernel fields, already plain module-scope `var<storage, ...>` names) — clear
        // whatever the last-emitted device helper method left behind.
        self.current_gpu_array_subst.clear();
        self.locals.clear();
        let fn_name = format!("{}_main", decl.name);
        let uses_warp = self.program_uses_warp && super::kernel_uses_gpu_warp(decl);

        let (bx, by, bz) = self.block_sizes.get(&decl.name)
            .or_else(|| self.block_sizes.get(&decl.name.to_lowercase()))
            .copied().unwrap_or((1, 1, 1));
        let k_ov = decl.name.to_lowercase();
        let emit_override = self.use_override && self.mode == WarpMode::Real;
        if emit_override {
            self.line(&format!("override bp_bx_{k_ov}: u32 = {bx}u;"));
            self.line(&format!("override bp_by_{k_ov}: u32 = {by}u;"));
            self.line(&format!("override bp_bz_{k_ov}: u32 = {bz}u;"));
            self.line(&format!("@compute @workgroup_size(bp_bx_{k_ov}, bp_by_{k_ov}, bp_bz_{k_ov})"));
        } else {
            self.line(&format!("@compute @workgroup_size({bx}, {by}, {bz})"));
        }
        self.line(&format!("fn {}(", fn_name));
        self.indent += 1;
        self.line("@builtin(local_invocation_id) bp_tid:  vec3<u32>,");
        self.line("@builtin(workgroup_id)         bp_bid:  vec3<u32>,");
        self.line("@builtin(num_workgroups)       bp_gdim: vec3<u32>,");
        if uses_warp {
            match self.mode {
                // Real subgroup builtins directly give the lane/size values.
                WarpMode::Real => {
                    self.line("@builtin(subgroup_size)           bp_wsize: u32,");
                    self.line("@builtin(subgroup_invocation_id)  bp_lane:  u32,");
                }
                // No subgroup builtins on this path — derive lane/size from the
                // flattened in-workgroup index instead (synthesized below).
                WarpMode::Emulated => {
                    self.line("@builtin(local_invocation_index) bp_lidx: u32,");
                }
            }
        }
        self.indent -= 1;
        self.line(") {");
        self.indent += 1;
        if emit_override {
            self.line(&format!("let bp_bdim = vec3<u32>(bp_bx_{k_ov}, bp_by_{k_ov}, bp_bz_{k_ov});"));
        } else {
            self.line(&format!("let bp_bdim = vec3<u32>({bx}u, {by}u, {bz}u);"));
        }
        if uses_warp && self.mode == WarpMode::Emulated {
            self.line(&format!("let bp_wsize: u32 = {}u;", EMULATED_WARP_SIZE));
            self.line(&format!("let bp_lane: u32 = bp_lidx % {}u;", EMULATED_WARP_SIZE));
        }

        // Unpack 'const scalars and Dimension fields from params struct.
        let has_params = decl.fields.iter().any(is_params_field);
        if has_params {
            let pvar = format!("{}_params", decl.name.to_lowercase());
            for f in &decl.fields {
                if is_params_field(f) {
                    let name = wgsl_safe_ident(&f.name);
                    match &f.ty {
                        Type::Named(n) if n == "Dimension" => {
                            self.line(&format!("let {name}: Dimension = Dimension({pvar}.{name}_w, {pvar}.{name}_h);"));
                        }
                        Type::ArrayN(_, _) => {
                            // Fixed arrays are accessed as {pvar}.field[i] directly.
                        }
                        ty if ty.as_labeled_array().is_some_and(|(e, _)| fixed::fixed_fmt_of_type(e).is_some_and(|x| x.width() > 32)) => {
                            // 64-bit raws stay as u32 word pairs in the params block (read per element).
                        }
                        ty if fixed::fixed_fmt_of_type(ty).is_some_and(|x| x.width() > 32) => {
                            self.line(&format!("let {name}: vec2<u32> = vec2<u32>({pvar}.{name}_lo, {pvar}.{name}_hi);"));
                        }
                        _ => {
                            if is_bool_type(&f.ty) {
                                // Stored as `u32` in the uniform block; unpacked as a native
                                // WGSL `bool` so conditions / `and` / `not` type-check.
                                self.line(&format!("let {name}: bool = ({pvar}.{name} != 0u);"));
                            } else if is_float16_type(&f.ty) {
                                self.line(&format!("let {name}: f16 = f16({pvar}.{name});"));
                            } else {
                                self.line(&format!("let {name}: {} = {pvar}.{name};", wgsl_scalar(&f.ty)));
                            }
                        }
                    }
                }
            }
        }

        // Declare thread-private 'local fields as function vars.  Fixed arrays are
        // kernel fields too, but unlike scalar locals they have no host-side params
        // binding to unpack and must be materialized explicitly in the entry point.
        // A function-scope WGSL `var` is private to each shader invocation, matching
        // CUDA/HIP's stack array and Metal's thread-local array semantics.
        // Skip scalars already unpacked from the params uniform (is_params_field covers those).
        for f in &decl.fields {
            if matches!(f.qual, GpuQual::Local) && !is_params_field(f) {
                match &f.ty {
                    Type::ArrayN(inner, n) => {
                        self.line(&format!("var {}: array<{}, {}>;",
                            wgsl_safe_ident(&f.name), wgsl_scalar(inner), n));
                    }
                    Type::Array(_) => {}
                    ty if ty.as_labeled_array().is_some() && ty.labeled_array_len().is_some() => {
                        let (elem, _) = ty.as_labeled_array().unwrap();
                        let len = ty.labeled_array_len().unwrap();
                        self.line(&format!("var {}: array<{}, {}>;",
                            wgsl_safe_ident(&f.name), wgsl_scalar(elem), len));
                    }
                    ty if ty.as_labeled_array().is_some() => {}
                    _ => {
                        self.line(&format!("var {}: {} = {};",
                            wgsl_safe_ident(&f.name), wgsl_scalar(&f.ty), wgsl_zero(&f.ty)));
                    }
                }
            }
        }

        let has_sync_fields = decl.fields.iter().any(|f| matches!(f.qual, GpuQual::Actor));
        self.auto_sync = has_sync_fields && !body_has_explicit_sync(&entry.body);

        if self.auto_sync {
            let split = first_loop_index(&entry.body);
            for stmt in &entry.body[..split] { self.emit_stmt(stmt, false); }
            if split < entry.body.len() {
                self.line("workgroupBarrier();");
            }
            for stmt in &entry.body[split..] { self.emit_stmt(stmt, false); }
        } else {
            for stmt in &entry.body { self.emit_stmt(stmt, false); }
        }

        self.indent -= 1;
        self.line("}");
    }

    // ── Statements ────────────────────────────────────────────────────────────

    /// Expands `let <name> = .warp.shuffle_down/up/xor/shuffle(v, n)` into the
    /// shared-memory emulation: write this thread's value into a workgroup-scoped
    /// scratch slot, barrier, read the target lane's slot (falling back to the
    /// caller's own value if the target lane isn't a real participant — matches
    /// real hardware `_sync` shuffle intrinsics at a warp boundary), barrier again.
    /// Every temp name is suffixed with a per-emitter counter — WGSL has no
    /// shadowing, so two call sites in the same kernel can't reuse one name.
    fn emit_emulated_shuffle_let(&mut self, kw: &str, name: &str, ty: Option<&Type>, method: &str, args: &[Arg]) {
        let v = self.expr(&args[0].value);
        let operand = self.expr(&args[1].value);
        let elem_ty = infer_shuffle_elem_type(&args[0].value, &self.current_fields, &self.locals);
        let scratch = warp_scratch_var_name(&self.current_kernel, &elem_ty);
        let n = self.warp_tmp_counter;
        self.warp_tmp_counter += 1;

        self.line(&format!("{}[bp_lidx] = {};", scratch, v));
        self.line("workgroupBarrier();");
        let target_expr = match method {
            "shuffle_down" | "shuffleDown" => format!("i32(bp_lane) + i32({})", operand),
            "shuffle_up" | "shuffleUp"     => format!("i32(bp_lane) - i32({})", operand),
            "shuffle_xor" | "shuffleXor"   => format!("i32(bp_lane) ^ i32({})", operand),
            "shuffle"      => format!("i32({})", operand),
            _ => unreachable!("is_gpu_warp_shuffle already restricts `method`"),
        };
        self.line(&format!("let bp_warp_target_{n}: i32 = {target_expr};"));
        self.line(&format!(
            "let bp_warp_valid_{n}: bool = (bp_warp_target_{n} >= 0) && (bp_warp_target_{n} < i32({}u));",
            EMULATED_WARP_SIZE,
        ));
        // `bp_lidx - bp_lane` is this thread's simulated warp's starting index
        // within the workgroup — `workgroupBarrier()` is workgroup-wide (WGSL has
        // no sub-workgroup barrier), but the scratch read must still stay scoped
        // to the calling thread's own simulated warp, exactly like a real
        // subgroup shuffle only exchanges data within one hardware subgroup.
        self.line(&format!(
            "let bp_warp_base_{n}: u32 = bp_lidx - bp_lane;"
        ));
        self.line(&format!(
            "let bp_warp_idx_{n}: u32 = bp_warp_base_{n} + u32(clamp(bp_warp_target_{n}, 0, i32({}u) - 1));",
            EMULATED_WARP_SIZE,
        ));
        let decl_ty = ty.map(wgsl_type).unwrap_or_else(|| elem_ty.clone());
        self.line(&format!(
            "{kw} {name}: {decl_ty} = select({scratch}[bp_lidx], {scratch}[bp_warp_idx_{n}], bp_warp_valid_{n});"
        ));
        self.line("workgroupBarrier();");
    }

    /// Rewrites `e`, replacing every `.warp.shuffle_down/up/xor/shuffle(...)`
    /// call reachable through arithmetic/index/cast/call nesting with a fresh
    /// temp variable, emitting that shuffle's write/barrier/read/barrier
    /// expansion (`emit_emulated_shuffle_let`) as a side effect before the
    /// statement using the rewritten expression. This is what lets the
    /// realistic reduction idiom `v = v + .warp.shuffle_xor(v, mask)` work
    /// under the emulated fallback, not just `let x = .warp.shuffle_down(...)`
    /// alone — WGSL has no side-effecting expressions, so a shuffle used
    /// anywhere but the entire RHS of a `let`/assignment must be hoisted out
    /// into its own preceding statement first. Only `Emulated` mode calls this;
    /// mirrors exactly the shapes `collect_shuffle_types_expr` scans for.
    /// Best-effort: true when `e` is statically an `i32` (a thread/block/dim builtin,
    /// an integer-typed tracked local, or arithmetic over those).
    fn wgsl_is_int_expr(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Field(obj, f) => {
                matches!(&obj.kind, ExprKind::Field(o2, n) if matches!(&o2.kind, ExprKind::Var(g) if g == "gpu")
                    && matches!(n.as_str(), "thread" | "block" | "block_dim" | "blockDim" | "grid_dim" | "gridDim"))
                    && matches!(f.as_str(), "x" | "y" | "z")
            }
            ExprKind::Var(n) => self.locals.get(n).is_some_and(|t| wgsl_scalar(t) == "i32"),
            ExprKind::BinOp(op, l, r) => matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                && self.wgsl_is_int_expr(l) && self.wgsl_is_int_expr(r),
            ExprKind::Cast(_, ty) => wgsl_scalar(ty) == "i32",
            _ => false,
        }
    }

    /// Best-effort: true when `e` is statically an `f32` (a float literal/cast/local, an
    /// element of a float array field, or arithmetic over those).
    fn wgsl_is_float_expr(&self, e: &Expr) -> bool {
        let is_f = |t: &Type| wgsl_scalar(t) == "f32";
        match &e.kind {
            ExprKind::Float(_) => true,
            ExprKind::Cast(_, ty) => is_f(ty),
            ExprKind::Var(n) => self.locals.get(n).is_some_and(|t| is_f(t) || matches!(t, Type::Float64)),
            ExprKind::Index(arr, _) => match &arr.kind {
                ExprKind::Var(n) => self.current_fields.iter().find(|f| f.name == *n).is_some_and(|f| match &f.ty {
                    Type::Array(inner) | Type::ArrayN(inner, _) => is_f(inner),
                    ty => ty.as_labeled_array().is_some_and(|(inner, _)| is_f(inner)),
                }),
                _ => false,
            },
            ExprKind::BinOp(op, l, r) => matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                && (self.wgsl_is_float_expr(l) || self.wgsl_is_float_expr(r)),
            _ => false,
        }
    }

    /// Hoists any non-atomic `arr[idx].min/max/swap/cas(...)` nested inside `e`
    /// into a preceding `let bp_rmw_hoist_N = ...;` + update statement, replacing
    /// the call with `bp_rmw_hoist_N` so it works in any expression position.
    fn hoist_plain_rmw(&mut self, e: &Expr) -> Expr {
        if let ExprKind::MethodCall(obj, method, args) = &e.kind {
            if matches!(method.as_str(), "min" | "max" | "swap" | "cas") {
                if let ExprKind::Index(arr, idx) = &obj.kind {
                    if let ExprKind::Var(arr_name) = &arr.kind {
                        let is_mutable_field = self.current_fields.iter()
                            .any(|f| f.name == *arr_name && !matches!(f.binding, FieldBinding::Let));
                        let is_fixed_min_max = matches!(method.as_str(), "min" | "max")
                            && self.fixed_fmt_of(obj).is_some();
                        if is_mutable_field && !is_fixed_min_max && !self.is_atomic_field(arr_name) {
                            let hoisted_idx = Box::new(self.hoist_plain_rmw(idx));
                            let hoisted_obj = Expr {
                                kind: ExprKind::Index(arr.clone(), hoisted_idx),
                                line: obj.line, col: obj.col, len: obj.len,
                            };
                            let hoisted_args: Vec<Arg> = args.iter()
                                .map(|a| Arg { value: self.hoist_plain_rmw(&a.value), ..a.clone() })
                                .collect();
                            let hoisted_call = Expr {
                                kind: ExprKind::MethodCall(Box::new(hoisted_obj), method.clone(), hoisted_args),
                                line: e.line, col: e.col, len: e.len,
                            };
                            let n = self.warp_tmp_counter;
                            self.warp_tmp_counter += 1;
                            let tmp = format!("bp_rmw_hoist_{n}");
                            self.try_emit_plain_index_method_stmt(Some(("let", "")), &tmp, &hoisted_call);
                            return Expr { kind: ExprKind::Var(tmp), line: e.line, col: e.col, len: e.len };
                        }
                    }
                }
            }
        }
        let kind = match &e.kind {
            ExprKind::BinOp(op, l, r) =>
                ExprKind::BinOp(op.clone(), Box::new(self.hoist_plain_rmw(l)), Box::new(self.hoist_plain_rmw(r))),
            ExprKind::UnaryOp(op, x) => ExprKind::UnaryOp(op.clone(), Box::new(self.hoist_plain_rmw(x))),
            ExprKind::Cast(x, ty) => ExprKind::Cast(Box::new(self.hoist_plain_rmw(x)), ty.clone()),
            ExprKind::Index(a, i) =>
                ExprKind::Index(Box::new(self.hoist_plain_rmw(a)), Box::new(self.hoist_plain_rmw(i))),
            ExprKind::Call(callee, args) => ExprKind::Call(
                callee.clone(),
                args.iter().map(|a| Arg { value: self.hoist_plain_rmw(&a.value), ..a.clone() }).collect(),
            ),
            ExprKind::MethodCall(obj, method, args) => ExprKind::MethodCall(
                Box::new(self.hoist_plain_rmw(obj)),
                method.clone(),
                args.iter().map(|a| Arg { value: self.hoist_plain_rmw(&a.value), ..a.clone() }).collect(),
            ),
            other => other.clone(),
        };
        Expr { kind, line: e.line, col: e.col, len: e.len }
    }

    fn hoist_shuffles(&mut self, e: &Expr) -> Expr {
        if let ExprKind::MethodCall(obj, method, args) = &e.kind {
            if is_gpu_warp_receiver(obj) && is_gpu_warp_shuffle(method) && !args.is_empty() {
                let tmp = format!("bp_warp_hoist_{}", self.warp_tmp_counter);
                self.emit_emulated_shuffle_let("let", &tmp, None, method, args);
                return Expr { kind: ExprKind::Var(tmp), line: e.line, col: e.col, len: e.len };
            }
        }
        let kind = match &e.kind {
            ExprKind::BinOp(op, l, r) =>
                ExprKind::BinOp(op.clone(), Box::new(self.hoist_shuffles(l)), Box::new(self.hoist_shuffles(r))),
            ExprKind::UnaryOp(op, x) => ExprKind::UnaryOp(op.clone(), Box::new(self.hoist_shuffles(x))),
            ExprKind::Cast(x, ty) => ExprKind::Cast(Box::new(self.hoist_shuffles(x)), ty.clone()),
            ExprKind::Index(a, i) =>
                ExprKind::Index(Box::new(self.hoist_shuffles(a)), Box::new(self.hoist_shuffles(i))),
            ExprKind::Call(callee, args) => ExprKind::Call(
                callee.clone(),
                args.iter().map(|a| Arg { value: self.hoist_shuffles(&a.value), ..a.clone() }).collect(),
            ),
            ExprKind::MethodCall(obj, method, args) => ExprKind::MethodCall(
                Box::new(self.hoist_shuffles(obj)),
                method.clone(),
                args.iter().map(|a| Arg { value: self.hoist_shuffles(&a.value), ..a.clone() }).collect(),
            ),
            other => other.clone(),
        };
        Expr { kind, line: e.line, col: e.col, len: e.len }
    }

    fn emit_stmt(&mut self, stmt: &Stmt, is_last: bool) {
        match stmt {
            Stmt::Let(s) => {
                let mutable = matches!(s.binding, BindingKind::Mut | BindingKind::Var | BindingKind::Lazy);
                let kw = if mutable { "var" } else { "let" };
                // Track this binding's Boring type (explicit, or a best-effort guess from
                // its initializer) so `infer_shuffle_elem_type` can later tell a shuffled
                // *local*'s real element type instead of guessing `f32` -- mirrors
                // `metal::device`'s identical `locals` tracking for its own (separate)
                // shuffle-type inference.
                let inferred_ty = s.ty.clone().or_else(|| match s.value.as_ref().map(|v| &v.kind) {
                    Some(ExprKind::Int(_)) => Some(Type::Int),
                    Some(ExprKind::Float(_)) => Some(Type::Float64),
                    Some(ExprKind::Cast(_, ty)) => Some(ty.clone()),
                    Some(_) if s.value.as_ref().is_some_and(|v| self.wgsl_is_int_expr(v)) => Some(Type::Int32),
                    Some(_) => s.value.as_ref().and_then(|v| self.ty_of(v)).filter(|t| fixed::fixed_fmt_of_type(t).is_some()),
                    _ => None,
                });
                if let Some(ty) = inferred_ty { self.locals.insert(s.name.clone(), ty); }
                if let Some(Type::ArrayN(inner, n)) = &s.ty {
                    let name = wgsl_safe_ident(&s.name);
                    let Some(val) = &s.value else {
                        self.line(&format!("var {}: array<{}, {}>;", name, wgsl_type(inner), n));
                        return;
                    };
                    if let Some(rhs) = self.fixed_array_initializer(inner, *n, val) {
                        self.line(&format!("{} {}: array<{}, {}> = {};", kw, name, wgsl_type(inner), n, rhs));
                    }
                    return;
                }
                if let Some(val) = &s.value {
                    let rewritten;
                    let val = if self.mode == WarpMode::Emulated {
                        rewritten = self.hoist_shuffles(val);
                        &rewritten
                    } else {
                        val
                    };
                    // Non-atomic `arr[idx].min/max/swap/cas(...)` needs two
                    // real WGSL statements (no statement-expression in WGSL)
                    // — see `try_emit_plain_index_method_stmt`'s own doc.
                    let ty_suffix = s.ty.as_ref().map(|t| format!(": {}", wgsl_local_type(t))).unwrap_or_default();
                    let name = wgsl_safe_ident(&s.name);
                    if self.try_emit_plain_index_method_stmt(Some((kw, &ty_suffix)), &name, val) {
                        return;
                    }
                    let hoisted_rmw = self.hoist_plain_rmw(val);
                    let rhs = match s.ty.as_ref().and_then(fixed::fixed_fmt_of_type) {
                        Some(f) => self.fixed_operand(&hoisted_rmw, &f),
                        None => self.expr(&hoisted_rmw),
                    };
                    if let Some(ty) = &s.ty {
                        self.line(&format!("{} {}: {} = {};", kw, name, wgsl_local_type(ty), rhs));
                    } else {
                        self.line(&format!("{} {} = {};", kw, name, rhs));
                    }
                }
            }
            Stmt::Expr(e) => {
                if crate::checker::tensor::is_tensor_call(e) {
                    let fields = self.current_fields.clone();
                    let source = crate::transpiler::tensor::emit(
                        e, &fields, crate::transpiler::tensor::Dialect::Wgsl,
                        |expr| self.expr(expr),
                    );
                    for line in source.lines() { self.line(line); }
                    return;
                }
                match &e.kind {
                    // `print` → silent no-op (no device-side print in WGSL).
                    ExprKind::Call(callee, _)
                        if matches!(&callee.kind, ExprKind::Var(n) if n == "print") => {}
                    ExprKind::Assign(lhs, rhs) => {
                        let plain_handled = if let ExprKind::Var(lhs_name) = &lhs.kind {
                            // `_` is WGSL's phony *write-only* discard target — it
                            // can never be read back (confirmed via a real naga
                            // parse: "no definition in scope for identifier: '_'"
                            // on `min(_, 9)`), but the plain (non-atomic) min/max/cas
                            // codegen needs to *read* the captured old value to
                            // compute the update. For `_ = buf[i].min(v)`, declare a
                            // fresh synthetic `let` instead of assigning to `_`
                            // directly — the real `_` target is never referenced
                            // again either way, so an unused real binding is
                            // harmless; for an ordinary already-declared variable
                            // being reassigned, emit a plain assignment as usual.
                            if lhs_name == "_" {
                                let n = self.warp_tmp_counter;
                                self.warp_tmp_counter += 1;
                                // WGSL reserves identifiers starting with `__`
                                // (confirmed via a real naga parse: "Identifier
                                // starts with a reserved prefix: '__boring_discard_0'"
                                // — same reserved-prefix constraint already noted
                                // elsewhere in this codebase for `__params`) — use
                                // the same `bp_` (single underscore) convention the
                                // existing shuffle-hoist temp names already do.
                                let tmp = format!("bp_discard_{}", n);
                                self.try_emit_plain_index_method_stmt(Some(("let", "")), &tmp, rhs)
                            } else {
                                let name = wgsl_safe_ident(lhs_name);
                                self.try_emit_plain_index_method_stmt(None, &name, rhs)
                            }
                        } else {
                            false
                        };
                        if let Some(line) = self.try_atomic_assign(lhs, rhs) {
                            self.line(&line);
                        } else if let Some(line) = self.try_packed_byte_assign(lhs, rhs) {
                            self.line(&line);
                        } else if plain_handled {
                            // Already emitted by `try_emit_plain_index_method_stmt`
                            // above: `{lhs} = {target}; {target} = ...;` in place
                            // of the ordinary single-expression assignment below.
                        } else {
                            let l = self.expr(lhs);
                            let rewritten;
                            let rhs = if self.mode == WarpMode::Emulated {
                                rewritten = self.hoist_shuffles(rhs);
                                &rewritten
                            } else {
                                rhs
                            };
                            let hoisted_rmw = self.hoist_plain_rmw(rhs);
                            let r = match self.fixed_fmt_of(lhs) {
                                Some(f) => self.fixed_operand(&hoisted_rmw, &f),
                                None => self.expr(&hoisted_rmw),
                            };
                            self.line(&format!("{} = {};", l, r));
                        }
                    }
                    _ => {
                        let hoisted_rmw = self.hoist_plain_rmw(e);
                        let s = match self.current_ret_fmt {
                            Some(f) if is_last && !self.current_fn_is_void => self.fixed_operand(&hoisted_rmw, &f),
                            _ => self.expr(&hoisted_rmw),
                        };
                        if is_last && !self.current_fn_is_void {
                            self.line(&format!("return {};", s));
                        } else {
                            self.line(&format!("{};", s));
                        }
                    }
                }
            }
            Stmt::Return(r) => {
                if let Some(val) = &r.value {
                    let s = match self.current_ret_fmt {
                        Some(f) => self.fixed_operand(val, &f),
                        None => self.expr(val),
                    };
                    self.line(&format!("return {};", s));
                } else {
                    self.line("return;");
                }
            }
            Stmt::If(i) => {
                for (idx, (cond, body)) in i.branches.iter().enumerate() {
                    let c = self.expr(cond);
                    if idx == 0 { self.line(&format!("if ({}) {{", c)); }
                    else        { self.line(&format!("}} else if ({}) {{", c)); }
                    self.indent += 1;
                    let last_idx = body.len().saturating_sub(1);
                    for (j, s) in body.iter().enumerate() { self.emit_stmt(s, is_last && j == last_idx); }
                    self.indent -= 1;
                }
                if let Some(else_body) = &i.else_body {
                    self.line("} else {");
                    self.indent += 1;
                    let last_idx = else_body.len().saturating_sub(1);
                    for (j, s) in else_body.iter().enumerate() { self.emit_stmt(s, is_last && j == last_idx); }
                    self.indent -= 1;
                }
                self.line("}");
            }
            Stmt::While(w) => {
                let cond = self.expr(&w.condition);
                self.line("loop {");
                self.indent += 1;
                self.line(&format!("if !({})", cond));
                self.indent += 1;
                self.line("{ break; }");
                self.indent -= 1;
                if self.auto_sync && body_accesses_sync_field(&w.body, &self.current_fields) {
                    self.line("workgroupBarrier();");
                }
                for s in &w.body { self.emit_stmt(s, false); }
                self.indent -= 1;
                self.line("}");
            }
            Stmt::For(f) => {
                let var = wgsl_safe_ident(&f.vars.first().cloned().unwrap_or_else(|| "_i".into()));
                // Check for negated range: UnaryOp(Neg, Range{...}) — e.g. `for dy in -1..<2`
                let neg_range = if let ExprKind::UnaryOp(UnaryOp::Neg, ref inner) = f.iterable.kind {
                    if let ExprKind::Range { start, end, inclusive } = &inner.kind {
                        Some((format!("-{}", self.expr(start)), self.expr(end), *inclusive))
                    } else { None }
                } else { None };
                if let Some((lo, hi, inclusive)) = neg_range {
                    let op = if inclusive { "<=" } else { "<" };
                    // Wrapped in its own block: WGSL has no shadowing, so sibling for-loops
                    // reusing the same loop-variable name (e.g. two `for j in ..<n` in the
                    // same enclosing scope) would otherwise emit two `var j` in one block,
                    // which naga rejects as a redefinition.
                    self.line("{");
                    self.indent += 1;
                    self.line(&format!("var {var}: i32 = {lo};"));
                    self.line("loop {");
                    self.indent += 1;
                    self.line(&format!("if !({var} {op} {hi}) {{ break; }}"));
                    if self.auto_sync && body_accesses_sync_field(&f.body, &self.current_fields) {
                        self.line("workgroupBarrier();");
                    }
                    for s in &f.body { self.emit_stmt(s, false); }
                    // `continuing` so a `continue` in the body still runs the increment.
                    self.line("continuing {");
                    self.line(&format!("    {var} = {var} + 1;"));
                    self.line("}");
                    self.indent -= 1;
                    self.line("}");
                    self.indent -= 1;
                    self.line("}");
                } else { match &f.iterable.kind {
                    ExprKind::Range { start, end, inclusive } => {
                        let lo = self.expr(start);
                        let hi = self.expr(end);
                        let op = if *inclusive { "<=" } else { "<" };
                        // See comment above: own block to scope the loop variable.
                        self.line("{");
                        self.indent += 1;
                        self.line(&format!("var {var}: i32 = {lo};"));
                        self.line("loop {");
                        self.indent += 1;
                        self.line(&format!("if !({var} {op} {hi}) {{ break; }}"));
                        if self.auto_sync && body_accesses_sync_field(&f.body, &self.current_fields) {
                            self.line("workgroupBarrier();");
                        }
                        for s in &f.body { self.emit_stmt(s, false); }
                        // `continuing` so a `continue` in the body still runs the increment.
                        self.line("continuing {");
                        self.line(&format!("    {var} = {var} + 1;"));
                        self.line("}");
                        self.indent -= 1;
                        self.line("}");
                        self.indent -= 1;
                        self.line("}");
                    }
                    _ => {
                        let iter = self.expr(&f.iterable);
                        self.line(&format!("/* for {var} in {iter} -- unsupported in WGSL */"));
                    }
                } } // end else { match
            }
            Stmt::Break(_label, _val) => self.line("break;"),
            Stmt::Continue(_label)    => self.line("continue;"),
            // `sync` statement → explicit workgroup barrier.
            Stmt::Comment(c) if c == "sync" => {
                self.line("workgroupBarrier();");
            }
            Stmt::Comment(_) => {}
            _ => { self.line("/* unsupported stmt in wgsl kernel */"); }
        }
    }

    /// `'actor'global` or `'actor'unified` — both are `atomic<T>` storage buffers in
    /// WGSL (see `wgsl_buffer_type`); only the buffer-usage flags differ (host.rs).
    fn is_atomic_field(&self, name: &str) -> bool {
        self.current_fields.iter().any(|f|
            f.name == name && matches!(f.qual, GpuQual::ActorGlobal | GpuQual::ActorUnified))
    }

    /// Detect `arr[i] OP= v` on an `'actor'global`/`'actor'unified` field → WGSL atomic
    /// intrinsic.
    fn try_atomic_assign(&mut self, lhs: &Expr, rhs: &Expr) -> Option<String> {
        let ExprKind::Index(arr, idx) = &lhs.kind else { return None; };
        let arr_name = match &arr.kind {
            ExprKind::Var(n) => n.clone(),
            _ => return None,
        };
        if !self.is_atomic_field(&arr_name) { return None; }
        let ExprKind::BinOp(op, _lhs_copy, value) = &rhs.kind else { return None; };

        let i = self.expr(idx);
        let v = self.expr(value);
        if let Some(kind) = self.packed_field_kind(&arr_name) {
            let code = match op {
                BinOp::Add => 0, BinOp::Sub => 1, BinOp::BitOr => 2, BinOp::BitAnd => 3, BinOp::BitXor => 4,
                _ => return None,
            };
            let renamed = self.current_buffer_renames.get(&arr_name).cloned().unwrap_or(arr_name);
            return Some(format!("_ = {};", Self::packed_rmw_call(&renamed, &i, kind, code, &v, "0")));
        }
        // Same cross-kernel namespacing as the general Var case (see its comment) —
        // this bypasses self.expr() entirely so it needs its own rename lookup.
        let arr_name = self.current_buffer_renames.get(&arr_name).cloned().unwrap_or(arr_name);
        // WGSL atomics require a pointer to the element. `u32(...)` (function-call
        // cast), not `... as u32` (invalid WGSL -- confirmed via a real naga parse:
        // "expected ']', found 'as'"; the general Index case just below already
        // gets this right). This was a real, pre-existing bug: every atomic op
        // emitted through this path -- `+= -= &= |= ^=` -- was unparseable WGSL,
        // undetected because `cargo check` only validates the Rust host side, not
        // the shader naga compiles at runtime.
        let ptr = format!("&{}[u32({})]", arr_name, i);

        let call = match op {
            BinOp::Add    => format!("atomicAdd({}, {})", ptr, v),
            BinOp::Sub    => format!("atomicSub({}, {})", ptr, v),
            BinOp::BitOr  => format!("atomicOr({}, {})", ptr, v),
            BinOp::BitAnd => format!("atomicAnd({}, {})", ptr, v),
            BinOp::BitXor => format!("atomicXor({}, {})", ptr, v),
            _ => return None,
        };
        Some(format!("{};", call))
    }

    /// Looks up `name` among the current kernel's fields and returns its
    /// `PackedByteKind` when it's a buffer field with a `uint8`/`int8`/`uint16`/`int16`
    /// element type (see that type's doc comment) — `None` for every other field
    /// (including a packed-kind field that isn't itself a storage buffer, which can't
    /// happen today since those widths are only ever accepted on buffer fields, but
    /// there's no ordinary-index-expression path that would reach a non-buffer one
    /// anyway).
    fn packed_field_kind(&self, name: &str) -> Option<PackedByteKind> {
        let field = self.current_fields.iter().find(|f| f.name == *name)?;
        if !is_buffer_field(field) { return None; }
        buffer_field_elem_ty(field).and_then(packed_byte_kind_of_ty)
    }

    /// Read a single logical element out of a `PackedByteKind`-packed `array<u32>`
    /// storage buffer at `idx_s` (already-stringified WGSL, evaluated once by the
    /// caller). Uses WGSL's `extractBits` builtin (`extractBits(e, offset, count)`,
    /// valid on `i32`/`u32`) rather than hand-rolled shift/mask arithmetic — it's the
    /// one WGSL builtin that already does the right thing for *both* the unsigned
    /// case (zero-extends) and the signed one (sign-extends, once the packed word is
    /// reinterpreted as `i32` via `bitcast`) in a single call. Returns a `u32`
    /// expression for `U8`/`U16`, an `i32` one for `I8`/`I16` — matching the type this
    /// backend's own `wgsl_scalar` narrows the corresponding *scalar* field to
    /// elsewhere in this file, so arithmetic mixing a packed-buffer read with an
    /// ordinary scalar of the same declared Boring type stays well-typed in WGSL.
    fn packed_byte_read(arr_name: &str, idx_s: &str, kind: PackedByteKind, atomic: bool) -> String {
        let bits = kind.bits();
        let (word_shift, elem_mask, bit_shift) = if kind.elems_per_word() == 4 {
            (2u32, 3u32, 3u32)
        } else {
            (1u32, 1u32, 4u32)
        };
        let word = format!("{}[u32({}) >> {}u]", arr_name, idx_s, word_shift);
        let word = if atomic { format!("atomicLoad(&{})", word) } else { word };
        let offset = format!("((u32({}) & {}u) << {}u)", idx_s, elem_mask, bit_shift);
        if kind.signed() {
            format!("extractBits(bitcast<i32>({}), {}, {}u)", word, offset, bits)
        } else {
            format!("extractBits({}, {}, {}u)", word, offset, bits)
        }
    }

    /// Store a single logical element into a `PackedByteKind`-packed `array<u32>`
    /// storage buffer — the write-side counterpart of `packed_byte_read`. WGSL has no
    /// masked-store builtin (unlike the `extractBits` read side), so this emits a
    /// single assignment statement whose RHS reads the current word, clears the
    /// target element's bits, and ORs in the new value's bits at the right offset —
    /// `buf[w] = (buf[w] & ~(mask << off)) | ((u32(v) & mask) << off);`. `u32(v)` is a
    /// bit-preserving reinterpretation per the WGSL spec (not a saturating/wrapping
    /// numeric conversion), so a negative `i32` input (the `I8`/`I16` case) still
    /// masks down to the correct unsigned bit pattern.
    ///
    /// A writable packed buffer is declared `array<atomic<u32>>` (see
    /// `packed_field_is_atomic`) and the store becomes an `atomicAnd` (clear the
    /// element's bits) + `atomicOr` (set the new bits) pair: threads writing
    /// *neighbouring* elements of one word touch disjoint bits, so a plain
    /// read-modify-write of the whole word would lose updates but the two atomics
    /// cannot. The pair is not atomic as a whole, which is fine because only the
    /// element's owner thread writes those bits.
    fn packed_byte_store_stmt(arr_name: &str, idx_s: &str, val_s: &str, kind: PackedByteKind, atomic: bool) -> String {
        let per_word = kind.elems_per_word();
        let bits = kind.bits();
        let mask: u32 = if bits == 8 { 0xFF } else { 0xFFFF };
        let word_ref = format!("{}[u32({}) / {}u]", arr_name, idx_s, per_word);
        let offset = format!("((u32({}) % {}u) * {}u)", idx_s, per_word, bits);
        if atomic {
            // Index and value are bound first: the RHS usually re-reads this very word
            // (`a[i] = a[i] + 1`), which must happen before `atomicAnd` clears the bits.
            let word = format!("{}[bp_pi / {}u]", arr_name, per_word);
            let offset = format!("((bp_pi % {}u) * {}u)", per_word, bits);
            return format!(
                "{{ let bp_pi = u32({idx}); let bp_pv = u32({val}) & {mask:#x}u; atomicAnd(&{word}, ~({mask:#x}u << {offset})); atomicOr(&{word}, (bp_pv << {offset})); }}",
                idx = idx_s, val = val_s, word = word, offset = offset, mask = mask
            );
        }
        format!(
            "{word} = (({word} & ~({mask:#x}u << {offset})) | ((u32({val}) & {mask:#x}u) << {offset}));",
            word = word_ref, offset = offset, val = val_s, mask = mask
        )
    }

    /// Call of the `bp_rmw_<buf>`/`bp_rmw_s_<buf>` helper (`PACKED_RMW_WGSL`) returning the element's
    /// previous value as a `u32` (`U8`/`U16`) or sign-extended `i32` (`I8`/`I16`).
    fn packed_rmw_call(arr_name: &str, idx_s: &str, kind: PackedByteKind, op: u32, a: &str, b: &str) -> String {
        let bits = kind.bits();
        format!(
            "{}_{}(u32({}), {}u, {}u, {}, {}u, u32({}), u32({}))",
            if kind.signed() { "bp_rmw_s" } else { "bp_rmw" },
            arr_name, idx_s, kind.elems_per_word(), bits, kind.signed(), op, a, b
        )
    }

    /// Is the packed buffer field `name` declared `array<atomic<u32>>`? True for every
    /// packed field the kernel may write (anything but a `let` binding), matching
    /// `wgsl_buffer_type`; read-only (`let`) ones stay a plain `array<u32>`.
    fn packed_field_is_atomic(&self, name: &str) -> bool {
        self.current_fields.iter().find(|f| f.name == *name).is_some_and(packed_buffer_is_atomic)
    }

    /// `arr[i] = v` (or the RHS of a desugared `arr[i] OP= v`, which reaches here as an
    /// ordinary `Assign` whose RHS happens to re-read `arr[i]` — that read goes through
    /// the `packed_byte_read` path installed in `expr()`'s `Index` arm, so compound
    /// assignment "just works" through composition with no extra codegen needed here)
    /// where `arr` is a packed-byte-kind buffer field. Checked before the generic
    /// `Assign` fallback in `emit_stmt`'s `Stmt::Expr` case, the same way
    /// `try_atomic_assign` is — mutually exclusive with it, since a packed-byte field
    /// is never `'actor'global`/`'actor'unified` (atomic ops need a real 32-bit
    /// element).
    fn try_packed_byte_assign(&mut self, lhs: &Expr, rhs: &Expr) -> Option<String> {
        let ExprKind::Index(arr, idx) = &lhs.kind else { return None; };
        let ExprKind::Var(name) = &arr.kind else { return None; };
        let kind = self.packed_field_kind(name)?;
        let idx_s = self.expr(idx);
        let val_s = match self.fixed_fmt_of(lhs) {
            Some(f) => self.fixed_operand(rhs, &f),
            None => self.expr(rhs),
        };
        let arr_name = self.current_buffer_renames.get(name).cloned().unwrap_or_else(|| name.clone());
        let atomic = self.packed_field_is_atomic(name);
        Some(Self::packed_byte_store_stmt(&arr_name, &idx_s, &val_s, kind, atomic))
    }

    /// Detect `arr[i].min/max/swap/cas(...)` where `arr` is an
    /// `'actor'global`/`'actor'unified` field and emit the corresponding
    /// WGSL atomic builtin. Handled in expression position — unlike
    /// `try_atomic_assign`'s statement-only compound-assign desugar, these
    /// return the previous value.
    ///
    /// `min`/`max`/`swap` map directly onto WGSL's
    /// `atomicMin`/`atomicMax`/`atomicExchange`, which already return the
    /// previous value. `cas` doesn't: WGSL's
    /// `atomicCompareExchangeWeak(ptr, cmp, val)` returns a struct
    /// (`{old_value, exchanged}`), not a bare value — `.old_value` field
    /// access on the call result gives exactly the previous value, matching
    /// this method's return-value contract on every other backend.
    fn try_atomic_method_call(&mut self, obj: &Expr, method: &str, args_s: &[String]) -> Option<String> {
        let ExprKind::Index(arr, idx) = &obj.kind else { return None; };
        let arr_name = match &arr.kind {
            ExprKind::Var(n) => n.clone(),
            _ => return None,
        };
        if !matches!(method, "min" | "max" | "swap" | "cas") { return None; }
        if !self.is_atomic_field(&arr_name) {
            // Non-atomic case is handled entirely at the statement level
            // (`try_emit_plain_index_method_stmt`, called from `Stmt::Let`/
            // `Stmt::Expr`'s `Assign` case) -- WGSL has no statement-expression
            // (unlike CUDA/HIP/Metal's `({ ... })`), so "read old, mutate,
            // yield old" can't be a single expression here; it needs two
            // WGSL statements. Reaching this function means the call appeared
            // somewhere that pre-check doesn't cover (nested in a larger
            // expression) -- flag it visibly rather than emit silently wrong
            // WGSL (this used to silently fall through to the *unrelated*
            // pre-existing scalar `.min`/`.max` builtin-method mapping, or to
            // genuinely invalid WGSL for `.swap`/`.cas` -- confirmed via a
            // real naga parse: "no definition in scope for identifier: 'swap'").
            return Some(format!(
                "/* unsupported here: {}.{}(...) needs 'actor'global/'actor'unified, or must be the entire RHS of a let/assignment on this backend */",
                self.expr(obj), method
            ));
        }
        let i = self.expr(idx);
        if let Some(kind) = self.packed_field_kind(&arr_name) {
            let renamed = self.current_buffer_renames.get(&arr_name).cloned().unwrap_or(arr_name);
            let call = |code: u32, a: &str, b: &str| Self::packed_rmw_call(&renamed, &i, kind, code, a, b);
            return match (method, args_s) {
                ("min", [v]) => Some(call(5, v, "0")),
                ("max", [v]) => Some(call(6, v, "0")),
                ("swap", [v]) => Some(call(7, v, "0")),
                ("cas", [expected, new]) => Some(call(8, expected, new)),
                _ => None,
            };
        }
        let arr_name = self.current_buffer_renames.get(&arr_name).cloned().unwrap_or(arr_name);
        // `u32(...)`, not `... as u32` — see `try_atomic_assign`'s identical fix.
        let ptr = format!("&{}[u32({})]", arr_name, i);
        match (method, args_s) {
            ("min", [v]) => Some(format!("atomicMin({}, {})", ptr, v)),
            ("max", [v]) => Some(format!("atomicMax({}, {})", ptr, v)),
            ("swap", [v]) => Some(format!("atomicExchange({}, {})", ptr, v)),
            ("cas", [expected, new]) => Some(format!("atomicCompareExchangeWeak({}, {}, {}).old_value", ptr, expected, new)),
            _ => None,
        }
    }

    /// `a.axis` — read-only shape-query property on a fixed-shape
    /// `LabeledArray` field (dynamic-shape ones are already desugared to a
    /// shadow field before codegen — see `desugar_labeled_array`). `a[width =
    /// w, height = h]`-style indexing is a distinct `ExprKind::LabeledIndex`
    /// node, handled directly in `expr()`'s main match instead of here.
    fn try_labeled_array_field_access(&mut self, obj: &Expr, field_name: &str) -> Option<String> {
        let ExprKind::Var(name) = &obj.kind else { return None; };
        let field = self.current_fields.iter().find(|f| &f.name == name)?;
        let (_, axes) = field.ty.as_labeled_array()?;
        labeled_array_dim_literal(axes, field_name)
    }

    /// `let name = arr[idx].min/max/swap/cas(...)` (or `name = ...` via
    /// `Assign`, when `decl` is `None`) where `arr` is *not* atomic-qualified:
    /// WGSL has no statement-expression, so unlike the atomic case (a single
    /// `atomicMin`/etc. call already returns the previous value) or CUDA/
    /// HIP/Metal's non-atomic fallback (bridged via `({ ... })`), this needs
    /// two real WGSL statements — bind/assign `name` to the current value
    /// first, then perform the plain update. Returns `true` only for exactly
    /// this shape; the caller falls through to ordinary expression emission
    /// otherwise (including the real atomic case, unaffected by this at all).
    fn try_emit_plain_index_method_stmt(&mut self, decl: Option<(&str, &str)>, name: &str, val: &Expr) -> bool {
        let ExprKind::MethodCall(obj, method, args) = &val.kind else { return false; };
        let ExprKind::Index(arr, _idx) = &obj.kind else { return false; };
        let ExprKind::Var(arr_name) = &arr.kind else { return false; };
        if !matches!(method.as_str(), "min" | "max" | "swap" | "cas") { return false; }
        let is_mutable_field = self.current_fields.iter()
            .any(|f| f.name == *arr_name && !matches!(f.binding, FieldBinding::Let));
        let is_fixed_min_max = matches!(method.as_str(), "min" | "max")
            && self.fixed_fmt_of(obj).is_some();
        if !is_mutable_field || is_fixed_min_max || self.is_atomic_field(arr_name) { return false; }
        let args_s: Vec<String> = args.iter().map(|a| self.expr(&a.value)).collect();
        let target = self.expr(obj);
        match decl {
            Some((kw, ty_suffix)) => self.line(&format!("{} {}{} = {};", kw, name, ty_suffix, target)),
            None => self.line(&format!("{} = {};", name, target)),
        }
        match (method.as_str(), args_s.as_slice()) {
            ("min", [v]) => self.line(&format!("{} = min({}, {});", target, name, v)),
            ("max", [v]) => self.line(&format!("{} = max({}, {});", target, name, v)),
            ("swap", [v]) => self.line(&format!("{} = {};", target, v)),
            ("cas", [expected, new]) => {
                self.line(&format!("if ({} == {}) {{", name, expected));
                self.indent += 1;
                self.line(&format!("{} = {};", target, new));
                self.indent -= 1;
                self.line("}");
            }
            _ => {}
        }
        true
    }

    // ── Expressions ───────────────────────────────────────────────────────────

    /// Value of an if/elif/else branch body: the trailing expression statement,
    /// or `"0"` if the branch has none.
    fn if_branch_value(&mut self, body: &[Stmt]) -> String {
        body.last().and_then(|s| {
            if let Stmt::Expr(e) = s { Some(self.expr(e)) } else { None }
        }).unwrap_or_else(|| "0".into())
    }

    fn fixed_array_initializer(&mut self, inner: &Type, n: usize, value: &Expr) -> Option<String> {
        let values = match &value.kind {
            ExprKind::Array(values) if values.len() == n => values.iter().map(|v| self.fixed_array_elem(inner, v)).collect::<Vec<_>>(),
            ExprKind::ArrayFill { value, count } if const_array_count(count) == Some(n) => {
                let value = self.fixed_array_elem(inner, value);
                vec![value; n]
            }
            _ => {
                self.errors.push(TranspileError::at(
                    "fixed-array kernel locals require an N-element array literal or `[value for ..<N]` initializer",
                    value.line, value.col,
                ));
                return None;
            }
        };
        Some(format!("array<{}, {}>({})", wgsl_type(inner), n, values.join(", ")))
    }

    fn expr(&mut self, e: &Expr) -> String {
        match &e.kind {
            ExprKind::Int(n)   => {
                // Values that fit in i32: plain literal (default concrete type).
                // Values in (i32::MAX, u32::MAX]: suffix 'u' to force u32.
                if *n > i32::MAX as i64 && *n <= u32::MAX as i64 {
                    format!("{}u", n)
                } else if *n < i32::MIN as i64 || *n > u32::MAX as i64 {
                    self.errors.push(TranspileError::at(format!(
                        "integer literal {} out of u32 range on --target wgpu",
                        n
                    ), e.line, e.col));
                    n.to_string()
                } else {
                    n.to_string()
                }
            }
            ExprKind::Float(f) => {
                let s = format!("{}", f);
                if s.contains('.') || s.contains('e') { s } else { format!("{}.0", s) }
            }
            ExprKind::Bool(b)  => if *b { "true".into() } else { "false".into() },
            ExprKind::Str(s)   => format!("\"{}\"", s),
            ExprKind::Nil      => "0".into(),
            ExprKind::Void     => "".into(),
            ExprKind::Var(name) => {
                // Const-generic kernel type params (e.g. `W`/`H` on `kernel Blur<int W, int H>`)
                // are substituted down to a concrete literal here — `monomorphise`/`monomorphise_type`
                // only rewrites `type_params` references inside a kernel's `fields`, never inside
                // `methods`/`inits` bodies (see `resolve_effective_kernels`'s doc comment), so a body
                // expression like `0..<W * H` still contains a bare `Var("W")`/`Var("H")` after
                // monomorphisation — checked first since a type-param name is never also a real
                // buffer/field/top-level name in practice, and this is the single choke point every
                // expression emission passes through, so no occurrence (however nested) is missed.
                if let Some(v) = self.current_kernel_consts.get(name) {
                    return v.to_string();
                }
                // A GPU-array-qualified parameter of the function/method currently being
                // emitted was dropped from the signature entirely (see
                // `is_gpu_array_qualified_type`'s doc comment) — every occurrence of its
                // name is substituted here instead, exactly like a kernel buffer field
                // reference (which is genuinely what a resolved one is), before any of the
                // ordinary lookups below get a chance to treat it as an unresolved local.
                if let Some(sub) = self.current_gpu_array_subst.get(name) {
                    return sub.clone();
                }
                // Buffer-qualified fields (`'unified`/`'global`/`'actor'global`) become WGSL
                // module-level globals shared across every kernel in the same shader file —
                // a bare field name like `a` collides the moment two kernels both happen to
                // name a buffer field `a` (e.g. two matmul-shaped kernels). Prefix with the
                // owning kernel's name to keep each kernel's globals in its own namespace,
                // matching the params-uniform variable's existing `{kernel}_params` naming.
                if let Some(prefixed) = self.current_buffer_renames.get(name) {
                    prefixed.clone()
                } else if let Some(field) = self.current_fields.iter().find(|f| f.name == *name) {
                    // A kernel field of the same name shadows the top-level scalar
                    // (e.g. `kernel Saxpy: let float alpha` vs. top-level `let alpha
                    // = 2.0` in examples/saxpy.br) -- the field is unpacked into a
                    // real local (`let alpha: f32 = params.alpha;`) above, so it must
                    // win, not the outer literal. Previously unguarded: silently
                    // miscompiled `alpha * x[i] + y[i]` to always use the top-level
                    // literal instead of the runtime parameter -- no compile error,
                    // just a wrong-value bug (confirmed via `boring build --target
                    // wgpu examples/saxpy.br`). The unpacked local's own name is
                    // WGSL-sanitized (see `wgsl_safe_ident`) for fields whose Boring
                    // name is `__`-prefixed (e.g. a desugared labeled-array shadow
                    // axis) -- reference it under the same sanitized spelling.
                    //
                    // A `'sync` fixed-array workgroup field needs the stricter
                    // `wgsl_workgroup_array_ident` instead — it's declared as a
                    // module-scope `var<workgroup>` (see `emit_kernel_decl`'s
                    // "3. Workgroup" section), so a reference here must agree with
                    // that declaration's own kernel-prefixed renaming or the two
                    // would name-mismatch.
                    let is_sync_array = matches!(field.qual, GpuQual::Actor)
                        && (matches!(field.ty, Type::ArrayN(_, _)) || field.ty.as_labeled_array().is_some());
                    if is_sync_array {
                        wgsl_workgroup_array_ident(&self.current_kernel, name)
                    } else {
                        wgsl_safe_ident(name)
                    }
                } else {
                    // Not a kernel field or a top-level scalar: an ordinary `def()`-body
                    // local, function/method parameter, or `for`-loop variable — same
                    // reserved-keyword sanitization as the field-shadow case above, so a
                    // reference always agrees with how `Stmt::Let`/`plain_params_wgsl`/
                    // `Stmt::For` spelled its declaration.
                    match self.top_level_scalars.get(name).cloned() {
                        Some(val) => self.expr(&val),
                        None => wgsl_safe_ident(name),
                    }
                }
            }

            ExprKind::BinOp(op, lhs, rhs) if self.fixed_binop_fmt(op, lhs, rhs).is_some() => {
                let f = self.fixed_binop_fmt(op, lhs, rhs).unwrap();
                self.fixed_binop(op, lhs, rhs, &f, e)
            }
            ExprKind::UnaryOp(UnaryOp::Neg, operand) if self.fixed_fmt_of(operand).is_some() => {
                let f = self.fixed_fmt_of(operand).unwrap();
                self.fixed_neg(operand, &f, e)
            }
            ExprKind::Field(obj, field) if self.fixed_field(obj, field, e).is_some() => {
                self.fixed_field(obj, field, e).unwrap()
            }
            ExprKind::Cast(inner, ty) if fixed::fixed_fmt_of_type(ty).is_some() || self.fixed_fmt_of(inner).is_some() => {
                self.fixed_cast(inner, ty, e)
            }
            ExprKind::MethodCall(obj, method, args) if self.fixed_method_applies(obj) => {
                self.fixed_method(obj, method, args, e)
            }
            ExprKind::BinOp(op, lhs, rhs) => {
                // A literal/literal division whose result is NaN or +/-Inf (the ordinary
                // way to construct an IEEE-754 sentinel value, e.g. in an f16-to-f32
                // decoder) const-folds in WGSL, and WGSL treats a const-expression that
                // evaluates to NaN/Inf as a shader-creation error (naga enforces this at
                // runtime, unlike Metal/CUDA/ROCm's C-family compilers, which treat float
                // div-by-zero as ordinary runtime arithmetic). Detect that specific literal
                // pattern and emit the value via `bitcast<f32>` instead of a real division —
                // a bit-preserving reinterpretation of an already-concrete integer literal,
                // which WGSL does not const-fold the same way, so naga accepts it.
                if matches!(op, BinOp::Div) {
                    if let (Some(lv), Some(rv)) = (const_float_value(lhs), const_float_value(rhs)) {
                        let result = lv / rv;
                        if result.is_nan() {
                            return "bitcast<f32>(0x7fc00000u)".to_string();
                        } else if result.is_infinite() {
                            return if result > 0.0 {
                                "bitcast<f32>(0x7f800000u)".to_string()
                            } else {
                                "bitcast<f32>(0xff800000u)".to_string()
                            };
                        }
                    }
                }
                let mut l = self.expr(lhs);
                let mut r = self.expr(rhs);
                // WGSL has no implicit i32 -> f32 conversion (Metal/CUDA/simd do): an
                // arithmetic/comparison op mixing a known-`i32` operand (a thread/block
                // builtin, or a local bound from one) with a known-`f32` one is rejected
                // by naga, so convert the integer side.
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq | BinOp::Eq | BinOp::NotEq) {
                    if self.wgsl_is_int_expr(lhs) && self.wgsl_is_float_expr(rhs) {
                        l = format!("f32({l})");
                    } else if self.wgsl_is_float_expr(lhs) && self.wgsl_is_int_expr(rhs) {
                        r = format!("f32({r})");
                    }
                }
                // WGSL's `<<`/`>>` require the shift-amount (RHS) operand to be `u32`
                // specifically, with no implicit i32->u32 conversion. Boring's `int`
                // (and every other signed integer type) transpiles to `i32` on this
                // backend, so a bare variable/computed RHS (e.g. `x >> some_var`) is
                // rejected by naga's shader validator at `create_shader_module` time
                // ("automatic conversions cannot convert elements of `i32` to `u32`"),
                // even though `cargo build` itself succeeds — WGSL validation happens
                // at shader-creation runtime, not Rust compile time. A literal RHS
                // (e.g. `x >> 4`) happens to already work because `ExprKind::Int`
                // emits an untyped/abstract-int literal that WGSL's own literal
                // inference coerces to `u32` on its own. Wrapping every shift-amount
                // in `u32(...)` closes the variable/expression case the same way, and
                // is a no-op for a RHS that's already `u32` or an abstract-int literal.
                if matches!(op, BinOp::Shl | BinOp::Shr) {
                    format!("({} {} u32({}))", l, binop_wgsl(op), r)
                } else {
                    format!("({} {} {})", l, binop_wgsl(op), r)
                }
            }
            ExprKind::UnaryOp(op, operand) => {
                let v = self.expr(operand);
                format!("({}{})", unaryop_wgsl(op), v)
            }
            ExprKind::Assign(lhs, rhs) => {
                format!("({} = {})", self.expr(lhs), self.expr(rhs))
            }
            ExprKind::Index(arr, idx) => {
                // A fixed-size (`'const`) array field lives inside the params uniform
                // struct, not as a bare module-scope var (`emit_params_struct`'s
                // `Type::ArrayN`/labeled-array branches) — unlike a scalar params field,
                // which DOES get unpacked into a same-named local by `emit_entry_point`
                // ("Unpack 'const scalars ... from params struct"), a fixed array is
                // deliberately left un-unpacked ("Fixed arrays are accessed as
                // {pvar}.field[i] directly" — see that comment) since copying a whole
                // array into a local WGSL `var` on every kernel invocation is wasteful.
                // But nothing else ever emitted that `{pvar}.field[i]` rewrite the
                // comment promises: a bare index like `weights[k]` (declared as
                // `let [float, W*H]'const weights`) fell through the generic `Var` case
                // as an un-prefixed `weights[...]`, an undefined WGSL identifier at
                // shader-validation time. Rewrite it here instead.
                if let ExprKind::Var(name) = &arr.kind {
                    if let Some(field) = self.current_fields.iter().find(|f| f.name == *name) {
                        let is_fixed_array = matches!(field.ty, Type::ArrayN(_, _)) || field.ty.as_labeled_array().is_some();
                        if is_params_field(field) && is_fixed_array {
                            let elem_is_f16 = match &field.ty {
                                Type::ArrayN(inner, _) => is_float16_type(inner),
                                ty => ty.as_labeled_array().is_some_and(|(inner, _)| is_float16_type(inner)),
                            };
                            let pvar = format!("{}_params", self.current_kernel.to_lowercase());
                            let wide64 = match &field.ty {
                                Type::ArrayN(inner, _) => fixed::fixed_fmt_of_type(inner).is_some_and(|x| x.width() > 32),
                                ty => ty.as_labeled_array().is_some_and(|(e, _)| fixed::fixed_fmt_of_type(e).is_some_and(|x| x.width() > 32)),
                            };
                            let idx_s = self.expr(idx);
                            if wide64 {
                                let w = wgsl_safe_ident(name);
                                return format!("vec2<u32>({pvar}.{w}[2u * u32({idx_s})], {pvar}.{w}[2u * u32({idx_s}) + 1u])");
                            }
                            let indexed = format!("{}.{}[u32({})]", pvar, wgsl_safe_ident(name), idx_s);
                            return if elem_is_f16 {
                                format!("f16({indexed})")
                            } else {
                                indexed
                            };
                        }
                    }
                    // A `uint8`/`int8`/`uint16`/`int16` buffer field — its backing
                    // storage is a plain `array<u32>` (`wgsl_buffer_type`), so a bare
                    // `{}[u32(...)]` index here would read/write a whole 4-byte word
                    // instead of one logical byte/half-word. Route through the
                    // `extractBits`-based bit-extraction read instead — see
                    // `packed_byte_read`'s doc comment (the write side is
                    // `try_packed_byte_assign`, checked separately at the statement
                    // level since WGSL has no masked-store expression).
                    if let Some(kind) = self.packed_field_kind(name) {
                        let arr_name = self.current_buffer_renames.get(name).cloned().unwrap_or_else(|| name.clone());
                        let idx_s = self.expr(idx);
                        let atomic = self.packed_field_is_atomic(name);
                        return Self::packed_byte_read(&arr_name, &idx_s, kind, atomic);
                    }
                }
                format!("{}[u32({})]", self.expr(arr), self.expr(idx))
            }
            ExprKind::LabeledIndex(obj, args) => {
                // Stringify every arg's value first (needs `&mut self`) —
                // only then borrow `self.current_fields` immutably, so the
                // two borrows never overlap. Cloning `axes` to owned releases
                // that borrow before the later `self.expr(obj)` call, which
                // also needs `&mut self` — `obj` must go through
                // `self.expr(...)`, not the raw AST `Var` name, since this
                // backend renames storage-buffer variables (e.g. field `img`
                // becomes WGSL global `img_img`).
                let pairs: Vec<(String, String)> = args.iter()
                    .filter_map(|a| a.label.clone().map(|l| (l, self.expr(&a.value))))
                    .collect();
                let axes: Option<Vec<crate::ast::LabeledAxis>> = if let ExprKind::Var(name) = &obj.kind {
                    self.current_fields.iter().find(|f| &f.name == name)
                        .and_then(|field| field.ty.as_labeled_array())
                        .map(|(_, axes)| axes.to_vec())
                } else {
                    None
                };
                match axes.and_then(|axes| labeled_array_at_index(&axes, &pairs)) {
                    Some(offset) => {
                        let target = self.expr(obj);
                        format!("{}[u32({})]", target, offset)
                    }
                    None => "/* unsupported labeled index */".to_string(),
                }
            }
            ExprKind::Field(obj, field) => {
                if let Some(wgsl) = self.try_labeled_array_field_access(obj, field) {
                    wgsl
                } else {
                    let obj_s = self.expr(obj);
                    map_gpu_field(&obj_s, field)
                }
            }
            ExprKind::Call(callee, args) => {
                // A GPU-array-qualified argument position is dropped entirely — the
                // callee's own signature no longer has a parameter there either (see
                // `is_gpu_array_qualified_type`'s doc comment), the callee body
                // substitutes the resolved global directly instead.
                let gpu_slots: Vec<ParamSlot> = if let ExprKind::Var(n) = &callee.kind {
                    self.gpu_array_params.get(n).cloned().unwrap_or_default()
                } else {
                    Vec::new()
                };
                let fmts = match &callee.kind {
                    ExprKind::Var(n) => self.fn_param_fmts.get(n).cloned(),
                    _ => None,
                };
                let args_s: Vec<String> = args.iter().enumerate().filter_map(|(i, a)| {
                    if matches!(gpu_slots.get(i), Some(ParamSlot::Gpu(_))) {
                        None
                    } else {
                        Some(match fmts.as_ref().and_then(|v| v.get(i).copied().flatten()) {
                            Some(f) => self.fixed_operand(&a.value, &f),
                            None => self.expr(&a.value),
                        })
                    }
                }).collect();
                let fn_s = match &callee.kind {
                    ExprKind::Var(n) => map_builtin_fn(n),
                    _ => self.expr(callee),
                };
                format!("{}({})", fn_s, args_s.join(", "))
            }
            ExprKind::MethodCall(obj, method, args) => {
                let args_s: Vec<String> = args.iter().map(|a| self.expr(&a.value)).collect();
                if is_gpu_warp_receiver(obj) {
                    if let Some(wgsl) = gpu_warp_method_call(method, &args_s, self.mode) {
                        return wgsl;
                    }
                    if is_gpu_warp_shuffle(method) {
                        // `Emulated` mode only supports `.warp.shuffle_*` directly as a
                        // `let x = ...` statement's RHS (see `emit_stmt`'s `Stmt::Let` case),
                        // since the emulation needs statements (write, barrier, read, barrier)
                        // around the point of use, not a single expression. Reaching here means
                        // a shuffle call appeared somewhere else (nested in a larger expression,
                        // a bare statement, ...) — flag it visibly rather than emit silently
                        // wrong WGSL.
                        return format!(
                            "/* unsupported on the emulated-subgroup fallback: .warp.{}(...) must be the entire RHS of a `let` */",
                            method
                        );
                    }
                }
                if let Some(wgsl) = self.try_atomic_method_call(obj, method, &args_s) {
                    return wgsl;
                }
                // `.len()` on a kernel array field — WGSL has no `len(x)` free function
                // (unlike CUDA/Metal's plain array-length arithmetic); a runtime-sized
                // storage-buffer field (`'global`/`'unified`/... ) needs the WGSL builtin
                // `arrayLength(&buf)`, while a compile-time-fixed-size field (`'const`
                // array, `[T, N]`) already has its length known at transpile time, so it's
                // emitted as a plain integer literal instead of a call. Checked before the
                // generic numeric-method fallback below, which would otherwise emit the
                // invalid `len(...)` call (`map_builtin_fn`'s catch-all passes unknown
                // method names through unchanged).
                if method == "len" && args.is_empty() {
                    if let ExprKind::Var(name) = &obj.kind {
                        if let Some(field) = self.current_fields.iter().find(|f| f.name == *name) {
                            if is_buffer_field(field) {
                                let obj_s = self.expr(obj);
                                // `arrayLength` returns `u32`, but every kernel-body index/
                                // loop-variable expression is emitted as `i32` (see the
                                // `.thread.x`/`.block.x` builtins and the `for`-loop
                                // variable further down in this file) -- WGSL's comparison
                                // and arithmetic operators require identical operand types,
                                // with no implicit signed/unsigned promotion like C/Rust.
                                // Comparing (or otherwise combining) the bare `u32` result
                                // against an `i32` index (`idx < input.len()`) is invalid
                                // WGSL and fails real shader validation at pipeline-creation
                                // time ("Operation Less can't work with ..."), even though it
                                // passes a plain `cargo build` (which never parses the
                                // embedded WGSL string) and this file's text-only codegen
                                // tests. Cast to `i32` here, once, at the single choke point
                                // that ever emits `arrayLength`, rather than at every call
                                // site that happens to compare/combine a `.len()` against an
                                // index.
                                //
                                // A packed-byte field's `array<u32>` backing buffer holds
                                // `elems_per_word` logical elements per word, so its own
                                // `.len()` must be the *word* count times that factor, not
                                // the raw word count — otherwise a packed `uint8`/`int8`/
                                // `uint16`/`int16` field's `.len()` would silently under-report
                                // by up to 4x. This is still only exact when the field's real
                                // element count is itself a whole number of words (the common
                                // case, and always true for a field grown through
                                // `copy_{field}_to_device`, which rounds up to a whole word
                                // and tracks the real length separately on the host side — see
                                // `host::round_up_to_word_bytes`) — a field whose *device-side*
                                // `.len()` needs to be exact for a non-word-aligned length
                                // would need that length threaded through as an extra param
                                // instead, which no caller of this backend has needed yet.
                                if let Some(kind) = self.packed_field_kind(name) {
                                    return format!("(i32(arrayLength(&{})) * {})", obj_s, kind.elems_per_word());
                                }
                                return format!("i32(arrayLength(&{}))", obj_s);
                            }
                            if let Type::ArrayN(_, n) = &field.ty {
                                return n.to_string();
                            }
                            if let Some(len) = field.ty.labeled_array_len() {
                                return len.to_string();
                            }
                        }
                    }
                }
                if matches!(&obj.kind, ExprKind::Var(n) if n == "self") {
                    let fn_name = format!("{}_{}", self.current_kernel, method);
                    // See the free-function `ExprKind::Call` arm's identical comment — a
                    // kernel struct's own helper method can have GPU-array-qualified
                    // *extra* (non-field) parameters too, dropped the same way.
                    let gpu_slots: Vec<ParamSlot> = self.gpu_array_params.get(&fn_name).cloned().unwrap_or_default();
                    let self_fmts = self.fn_param_fmts.get(&format!("self::{}", method)).cloned();
                    let call_args: Vec<String> = args.iter().enumerate().filter_map(|(i, a)| {
                        if matches!(gpu_slots.get(i), Some(ParamSlot::Gpu(_))) {
                            None
                        } else {
                            Some(match self_fmts.as_ref().and_then(|v| v.get(i).copied().flatten()) {
                                Some(f) => self.fixed_operand(&a.value, &f),
                                None => self.expr(&a.value),
                            })
                        }
                    }).collect();
                    format!("{}({})", fn_name, call_args.join(", "))
                } else if method == "cbrt" && args.is_empty() {
                    // Unlike `ln`/`signum` above, WGSL has no `cbrt` builtin at all (not
                    // even under a different name) — naga rejects any spelling of it, so
                    // a `map_builtin_fn` rename can't fix this one. Expand to the standard
                    // sign-preserving cube-root identity instead: `pow(abs(x), 1/3)` alone
                    // would return NaN for negative `x` (a real cube root of a negative
                    // number is negative, but `pow` requires a non-negative base in WGSL/
                    // IEEE semantics), so the sign is split off and reapplied afterward.
                    let obj_s = self.expr(obj);
                    format!("(sign({obj}) * pow(abs({obj}), (1.0 / 3.0)))", obj = obj_s)
                } else if method == "log10" && args.is_empty() {
                    // Same story as `cbrt`: WGSL has no `log10` builtin. Rewritten via the
                    // change-of-base identity (log10(x) = ln(x) / ln(10)) using WGSL's own
                    // natural-log builtin, which — after the `ln` fix above — is `log`.
                    let obj_s = self.expr(obj);
                    format!("(log({obj}) / log(10.0))", obj = obj_s)
                } else {
                    // Numeric builtin method call (`.sqrt()`, `.exp()`, `.tanh()`, `.pow(y)`,
                    // etc.) on a scalar expression — WGSL has no methods, only free
                    // functions, so `v.exp()` becomes `exp(v)`. Kernels are numeric-only
                    // (WGSL has no strings/dynamic collections), so any non-`self` method
                    // call reaching device code is expected to be one of these.
                    let obj_s = self.expr(obj);
                    let fn_s = map_builtin_fn(method);
                    let mut call_args = vec![obj_s];
                    call_args.extend(args_s);
                    format!("{}({})", fn_s, call_args.join(", "))
                }
            }
            ExprKind::Cast(inner, ty) => {
                format!("{}({})", wgsl_type(ty), self.expr(inner))
            }
            ExprKind::If(i) => {
                let tail = match &i.else_body {
                    Some(b) => self.if_branch_value(b),
                    None => "0".into(),
                };
                // Nest every branch (not just the first) so an elif chain lowers to
                // `select(select(select(else, t2, c2), t1, c1), t0, c0)` instead of
                // collapsing to just the first condition with the else value as fallback.
                let mut arms: Vec<(String, String)> = Vec::new();
                for (cond, then_body) in i.branches.iter() {
                    let c = self.expr(cond);
                    let t = self.if_branch_value(then_body);
                    arms.push((c, t));
                }
                let mut tail = tail;
                // `select` needs both values to share one type. An int literal above
                // `i32::MAX` is spelled `Nu` (a `u32`), so when sibling branches are plain
                // `i32` literals, reinterpret it as `i32` (bit-preserving) instead of
                // emitting a mixed `u32`/`i32` `select` the WGSL validator rejects.
                let is_big = |v: &str| v.len() > 1 && v.ends_with('u') && v[..v.len() - 1].bytes().all(|b| b.is_ascii_digit());
                let is_plain = |v: &str| v.trim_start_matches('-').bytes().all(|b| b.is_ascii_digit()) && !v.is_empty();
                let all: Vec<&String> = arms.iter().map(|(_, t)| t).chain(std::iter::once(&tail)).collect();
                if all.iter().any(|v| is_big(v)) && all.iter().any(|v| is_plain(v)) {
                    let fix = |v: &mut String| if is_big(v) { *v = format!("bitcast<i32>({v})"); };
                    for (_, t) in arms.iter_mut() { fix(t); }
                    fix(&mut tail);
                }
                let mut acc = tail;
                for (c, t) in arms.into_iter().rev() {
                    acc = format!("select({}, {}, {})", acc, t, c);
                }
                acc
            }
            _ => {
                self.errors.push(TranspileError::at(
                    "expression is not supported in wgpu kernel device code", e.line, e.col,
                ));
                "0".into()
            }
        }
    }
}

fn const_array_count(e: &Expr) -> Option<usize> {
    match e.kind { ExprKind::Int(n) if n >= 0 => Some(n as usize), _ => None }
}

// ── Free helpers ──────────────────────────────────────────────────────────────

/// Collect the callee name of every plain call (`name(...)`) anywhere in `body` into `out`. Used
/// to find which free functions a kernel's device code actually calls, so WGSL emission for
/// merged-in host-only helpers (unreachable from any kernel) can be skipped. Only call
/// callees count, never bare variable reads: a kernel-local that merely shares a host
/// function's name (`var [float32, 5] fade` next to a host `fade(...)`) must not drag the
/// host function into the shader.
fn collect_called_fn_names(body: &[Stmt], out: &mut Vec<String>) {
    let mut body = body.to_vec();
    let mut on_expr = |e: &mut Expr| {
        if let ExprKind::Call(callee, _) = &e.kind {
            if let ExprKind::Var(name) = &callee.kind {
                out.push(name.clone());
            }
        }
    };
    let mut on_stmt = |_: &mut Stmt| {};
    crate::ast_walk::Walker { expr: &mut on_expr, stmt: &mut on_stmt }.stmts(&mut body);
}

/// Returns true if the field goes into a storage buffer binding.
fn is_buffer_field(f: &KernelFieldDecl) -> bool {
    match f.qual {
        GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface => {
            matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _)) || f.ty.as_labeled_array().is_some()
        }
        _ => false,
    }
}

/// Returns true if the field goes into the params uniform struct.
fn is_params_field(f: &KernelFieldDecl) -> bool {
    match f.qual {
        GpuQual::Const => true,
        GpuQual::Local => !matches!(f.ty, Type::Array(_) | Type::ArrayN(_, _))
            && f.ty.as_labeled_array().is_none(),
        _ => {
            // Named struct types (e.g. Dimension) in non-buffer fields go into params.
            matches!(&f.ty, Type::Named(_))
                && !matches!(f.qual, GpuQual::Unified | GpuQual::Global | GpuQual::ActorGlobal | GpuQual::ActorUnified | GpuQual::Surface)
        }
    }
}

/// The element type of a buffer field's array — factored out of `wgsl_buffer_type` so the
/// unsupported-width validation in `emit_kernel_decl` can inspect the same element type
/// without duplicating this match.
fn buffer_field_elem_ty(f: &KernelFieldDecl) -> Option<&Type> {
    match &f.ty {
        Type::Array(inner) | Type::ArrayN(inner, _) => Some(inner.as_ref()),
        ty if ty.as_labeled_array().is_some() => Some(ty.as_labeled_array().unwrap().0),
        _ => None,
    }
}

/// Names the element type when it's one `wgsl_scalar` can't represent at its native byte
/// width (see `wgsl_unsupported_width`) — fine as a *scalar* kernel param (just a
/// precision-narrowed 4-byte stand-in), but corrupting for a storage-*buffer* field: the
/// WGSL side always declares `array<i32>`/`array<u32>` (4-byte stride) and indexes by
/// 4-byte word, while the host side (`bytemuck::cast_slice`/`size_of::<T>()` in the
/// generated Rust) uploads/sizes the buffer at the type's real, different byte width. Any
/// element read/written beyond the first ends up at the wrong offset — not a narrowing,
/// an outright stride mismatch. Returns `None` for types WGSL represents natively
/// (`int32`/`uint32`/`float16`/`float32`), narrows self-consistently (`int`/`uint`/`float64`,
/// handled by `wgsl_narrowed_width`/`wgsl_unsupported_f64` instead), or is transparently
/// packed into `array<u32>` words (`uint8`/`int8`/`uint16`/`int16`, see
/// `packed_byte_kind_of_ty` and `wgsl_buffer_type`) — still genuinely unrepresentable:
/// `int64`/`uint64`/`int128`/`uint128` (64/128-bit ints have no packing story here).
fn buffer_elem_unsupported_width_name(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::Int64 => Some("int64"),
        Type::Uint64 => Some("uint64"),
        Type::Int128 => Some("int128"),
        Type::Uint128 => Some("uint128"),
        Type::Named(n) => match n.as_str() {
            "int64" | "i64" | "int128" | "i128" => Some("int64/int128"),
            "uint64" | "u64" | "uint128" | "u128" => Some("uint64/uint128"),
            _ => None,
        },
        Type::Qualified(inner, _) => buffer_elem_unsupported_width_name(inner),
        _ => None,
    }
}

/// A storage-buffer element type WGSL can't represent natively (no 8/16-bit integer
/// scalars) but that this backend supports anyway by transparently packing several
/// logical elements into one 4-byte `u32` storage word — the standard technique for
/// byte-level data on WGSL-only GPU APIs. `U8`/`I8` pack 4 elements/word (8 bits each),
/// `U16`/`I16` pack 2 elements/word (16 bits each). See `wgsl_buffer_type` (declares the
/// backing `array<u32>`), `DeviceEmitter::packed_byte_read`/`packed_byte_store_stmt`
/// (the per-element bit-extraction/masked-store codegen), and `host::host_scalar_type`'s
/// counterpart on the Rust side (the host-facing `Vec<u8>`/`Vec<i8>`/... type is
/// unchanged — only the wgpu buffer's own byte layout is affected, and that layout is
/// bit-for-bit identical to the plain byte array on every little-endian host, so no
/// host-side repacking arithmetic is needed, only buffer-size rounding — see
/// `host::round_up_to_word_bytes`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum PackedByteKind { U8, I8, U16, I16 }

impl PackedByteKind {
    pub(super) fn elems_per_word(self) -> u32 {
        match self { PackedByteKind::U8 | PackedByteKind::I8 => 4, PackedByteKind::U16 | PackedByteKind::I16 => 2 }
    }
    fn bits(self) -> u32 {
        match self { PackedByteKind::U8 | PackedByteKind::I8 => 8, PackedByteKind::U16 | PackedByteKind::I16 => 16 }
    }
    fn signed(self) -> bool {
        matches!(self, PackedByteKind::I8 | PackedByteKind::I16)
    }
}

/// Does `ty` need the `array<u32>`-packed representation on `--target wgpu`? See
/// `PackedByteKind`'s doc comment.
pub(super) fn packed_byte_kind_of_ty(ty: &Type) -> Option<PackedByteKind> {
    // A fixed-point buffer of 8/16-bit raws is packed like the matching integer buffer.
    if let Some(f) = fixed::fixed_fmt_of_type(ty) {
        return match (f.signed, f.width()) {
            (true, 8) => Some(PackedByteKind::I8),
            (false, 8) => Some(PackedByteKind::U8),
            (true, 16) => Some(PackedByteKind::I16),
            (false, 16) => Some(PackedByteKind::U16),
            _ => None,
        };
    }
    match ty {
        Type::Uint8 => Some(PackedByteKind::U8),
        Type::Int8 => Some(PackedByteKind::I8),
        Type::Uint16 => Some(PackedByteKind::U16),
        Type::Int16 => Some(PackedByteKind::I16),
        Type::Named(n) => match n.as_str() {
            "uint8" => Some(PackedByteKind::U8),
            "int8" => Some(PackedByteKind::I8),
            "uint16" => Some(PackedByteKind::U16),
            "int16" => Some(PackedByteKind::I16),
            _ => None,
        },
        Type::Qualified(inner, _) => packed_byte_kind_of_ty(inner),
        _ => None,
    }
}

/// Every spelling of a 32-bit (or narrowed-to-32-bit) integer element: `int`/`uint`
/// (narrowed), `int32`/`uint32`, and the `i32`/`u32` aliases. Only these get an
/// `atomic<..>` declaration for `'actor'global`/`'actor'unified` buffers.
fn is_32bit_int_spelling(ty: &Type) -> bool {
    match ty {
        Type::Int | Type::Uint | Type::Int32 | Type::Uint32 => true,
        Type::Named(n) => matches!(n.as_str(), "int" | "uint" | "i32" | "u32" | "int32" | "uint32"),
        Type::Qualified(inner, _) => is_32bit_int_spelling(inner),
        _ => false,
    }
}

/// Sub-word atomic read-modify-write for an `'actor` packed buffer: a compare-exchange
/// loop on the containing word. `{BUF}` is the buffer's WGSL variable name (one pair of
/// helpers per buffer, since naga rejects storage pointers as function arguments). Ops: 0 add, 1 sub, 2 or, 3 and, 4 xor, 5 min, 6 max,
/// 7 swap, 8 cas (`a` expected, `b` new). Returns the element's previous (masked) value.
const PACKED_RMW_WGSL: &str = "fn bp_rmw_{BUF}(idx: u32, per_word: u32, bits: u32, is_signed: bool, op: u32, a: u32, b: u32) -> u32 {
    let mask = select(0xffffu, 0xffu, bits == 8u);
    let sh = 32u - bits;
    let w = idx / per_word;
    let off = (idx % per_word) * bits;
    var old = atomicLoad(&{BUF}[w]);
    loop {
        let cur = (old >> off) & mask;
        var nv = cur;
        let cs = bitcast<i32>(cur << sh) >> sh;
        let av = bitcast<i32>(a << sh) >> sh;
        switch op {
            case 0u: { nv = cur + a; }
            case 1u: { nv = cur - a; }
            case 2u: { nv = cur | a; }
            case 3u: { nv = cur & a; }
            case 4u: { nv = cur ^ a; }
            case 5u: { if (is_signed) { if (av < cs) { nv = a; } } else { if ((a & mask) < cur) { nv = a; } } }
            case 6u: { if (is_signed) { if (av > cs) { nv = a; } } else { if ((a & mask) > cur) { nv = a; } } }
            case 7u: { nv = a; }
            case 8u: { if (cur != (a & mask)) { return cur; } nv = b; }
            default: {}
        }
        let neww = (old & ~(mask << off)) | ((nv & mask) << off);
        let r = atomicCompareExchangeWeak(&{BUF}[w], old, neww);
        if (r.exchanged) { return cur; }
        old = r.old_value;
    }
    return 0u;
}

fn bp_rmw_s_{BUF}(idx: u32, per_word: u32, bits: u32, is_signed: bool, op: u32, a: u32, b: u32) -> i32 {
    let sh = 32u - bits;
    return bitcast<i32>(bp_rmw_{BUF}(idx, per_word, bits, is_signed, op, a, b) << sh) >> sh;
}";

/// A packed `uint8`/`int8`/`uint16`/`int16` buffer the kernel may write (not a `let`
/// binding). `'actor` ones are included: their `+=`/`min`/`cas`/... go through the
/// `bp_rmw_<buf>` compare-exchange helper.
fn packed_buffer_is_atomic(f: &KernelFieldDecl) -> bool {
    !matches!(f.binding, FieldBinding::Let)
        && is_buffer_field(f)
        && buffer_field_elem_ty(f).and_then(packed_byte_kind_of_ty).is_some()
}

/// Returns the WGSL storage access modifier and array type for a buffer field.
pub(super) fn wgsl_buffer_type(f: &KernelFieldDecl) -> (&'static str, String) {
    let access = match f.qual {
        GpuQual::ActorGlobal | GpuQual::ActorUnified => "read_write", // atomics need read_write
        _ => if matches!(f.binding, FieldBinding::Let) { "read" } else { "read_write" },
    };
    let inner_ty: Option<&Type> = buffer_field_elem_ty(f);
    let elem = match inner_ty {
        Some(inner) => {
            if matches!(f.qual, GpuQual::ActorGlobal | GpuQual::ActorUnified) && packed_byte_kind_of_ty(inner).is_none() {
                // atomic<i32> for int, atomic<u32> for uint
                match wgsl_scalar_bare(inner).as_str() {
                    "i32" if is_32bit_int_spelling(inner) => "atomic<i32>".into(),
                    "u32" if is_32bit_int_spelling(inner) => "atomic<u32>".into(),
                    _ => wgsl_scalar(inner),
                }
            } else if packed_byte_kind_of_ty(inner).is_some() {
                // Backing storage is `array<u32>` regardless of the logical element
                // width (8 or 16 bits) — see `PackedByteKind`'s doc comment. Every
                // read/write of an individual element goes through
                // `packed_byte_read`/`try_packed_byte_assign` instead of a plain
                // WGSL index, so the declared type here never needs to (and cannot)
                // reflect the narrower logical width.
                // A writable one is `atomic<u32>` so neighbouring elements of one word
                // can be written by different threads (`packed_byte_store_stmt`).
                if packed_buffer_is_atomic(f) { "atomic<u32>".to_string() } else { "u32".to_string() }
            } else {
                wgsl_scalar(inner)
            }
        }
        None => wgsl_scalar(&f.ty),
    };
    let ty = format!("array<{}>", elem);
    (access, ty)
}

fn is_bool_type(ty: &Type) -> bool {
    matches!(ty, Type::Bool) || matches!(ty, Type::Named(n) if n == "bool")
}

/// WGSL type of a kernel-body *local* binding: `bool` stays a native WGSL `bool`
/// (only buffer/uniform storage is `u32`), so the literal initialiser, assignments
/// and `not`/`and`/`if` conditions all agree.
fn wgsl_local_type(ty: &Type) -> String {
    if is_bool_type(ty) { "bool".into() } else { wgsl_type(ty) }
}

/// WGSL scalar type for kernel use (i32, u32, f32, bool→u32).
/// WGSL only has 32-bit `i32`/`u32`/`f32` scalars natively — no 8/16/64/128-bit integer
/// types. A kernel field declared with one of those widths can't be represented on this
/// target; rather than silently mis-narrowing it (the previous behavior for `Uint8`,
/// which fell through to `i32`), emit a WGSL comment naming the problem inline so the
/// generated shader fails to compile with a clear reason instead of running with wrong
/// data layout. Mirrors the same "emit a comment as a fallback" convention already used
/// for `float` on the `kernel` (no_std) target.
fn wgsl_unsupported_width(name: &str, fallback: &str) -> String {
    format!("/* ERROR: `{}` is not supported on --target wgpu (WGSL has no 8/16/64/128-bit integers) */ {}", name, fallback)
}

/// WGSL has no 64-bit float type at all — unlike the integer widths above, there is no
/// narrowing fallback to reach for (Metal at least has a 32-bit `float` to narrow into;
/// WGSL's widest float is `f32`, so a `float64`/`float` kernel field genuinely has no
/// representation here). docs/float-width-types.md §6.
fn wgsl_unsupported_f64(fallback: &str) -> String {
    format!("/* ERROR: `float64` is not supported on --target wgpu (WGSL has no 64-bit float type — use float32) */ {}", fallback)
}

/// `int`/`uint` are Boring's default-width integer types — 64-bit (`isize`/`usize`) on
/// every native GPU backend (metal/cuda/rocm, which have real 64-bit integer types).
/// WGSL has no 64-bit integer type at all, so unlike those backends this target can only
/// represent `int`/`uint` as 32-bit `i32`/`u32` — any value outside [-2^31, 2^31) (`int`)
/// or [0, 2^32) (`uint`) wraps silently on this target only. Emit a comment naming this
/// narrowing explicitly (mirrors `wgsl_unsupported_width`'s convention for the genuinely
/// unrepresentable widths) instead of narrowing in total silence.
fn wgsl_narrowed_width(name: &str, fallback: &str) -> String {
    format!("/* WARNING: `{}` is narrowed to 32-bit on --target wgpu (WGSL has no 64-bit integers) — values outside {} range wrap silently */ {}", name, fallback, fallback)
}

fn is_float16_type(ty: &Type) -> bool {
    match ty {
        Type::Float16 => true,
        Type::Named(n) => matches!(n.as_str(), "float16" | "f16"),
        Type::Qualified(inner, _) => is_float16_type(inner),
        _ => false,
    }
}

fn wgsl_param_scalar(ty: &Type) -> String {
    if is_float16_type(ty) { "f32".into() } else { wgsl_scalar(ty) }
}

fn wgsl_scalar(ty: &Type) -> String {
    // Fixed-point: the raw integer (`i32` signed / `u32` unsigned; 8/16-bit raws live in a
    // 32-bit register and are re-narrowed by every operation, see `fixed.rs`).
    if let Some(f) = fixed::fixed_fmt_of_type(ty) {
        return fixed::raw_t(&f).to_string();
    }
    match ty {
        Type::Int              => wgsl_narrowed_width("int", "i32"),
        Type::Uint             => wgsl_narrowed_width("uint", "u32"),
        Type::Int32             => "i32".into(),
        Type::Uint32            => "u32".into(),
        Type::Uint8             => wgsl_unsupported_width("uint8", "u32"),
        Type::Int8               => wgsl_unsupported_width("int8", "i32"),
        Type::Int16              => wgsl_unsupported_width("int16", "i32"),
        Type::Uint16             => wgsl_unsupported_width("uint16", "u32"),
        Type::Int64               => wgsl_unsupported_width("int64", "i32"),
        Type::Uint64              => wgsl_unsupported_width("uint64", "u32"),
        Type::Int128              => wgsl_unsupported_width("int128", "i32"),
        Type::Uint128              => wgsl_unsupported_width("uint128", "u32"),
        Type::Float16            => "f16".into(),
        Type::Float32            => "f32".into(),
        Type::Float64            => wgsl_unsupported_f64("f32"),
        // bool is not allowed in storage/uniform buffers in WGSL — use u32.
        Type::Bool             => "u32".into(),
        Type::Named(n) => match n.as_str() {
            "int"   => wgsl_narrowed_width("int", "i32"),
            "uint"  => wgsl_narrowed_width("uint", "u32"),
            "i32" => "i32".to_string(),
            "u32" => "u32".to_string(),
            "float16" | "f16" => "f16".to_string(),
            "float32" | "f32" => "f32".to_string(),
            "float" | "float64" | "f64" => wgsl_unsupported_f64("f32"),
            "bool"                  => "u32".to_string(),
            "uint8"                 => wgsl_unsupported_width("uint8", "u32"),
            "int8"                  => wgsl_unsupported_width("int8", "i32"),
            "int16"                 => wgsl_unsupported_width("int16", "i32"),
            "uint16"                => wgsl_unsupported_width("uint16", "u32"),
            "int32"                 => "i32".to_string(),
            "uint32"                => "u32".to_string(),
            "int64" | "i64" | "int128" | "i128" => wgsl_unsupported_width("int64/int128", "i32"),
            "uint64" | "u64" | "uint128" | "u128" => wgsl_unsupported_width("uint64/uint128", "u32"),
            other                   => other.to_string(),
        },
        Type::Qualified(inner, _) => wgsl_scalar(inner),
        _ => "i32".into(),
    }
}

/// Bare (comment-free) WGSL scalar type name — exactly `wgsl_scalar`'s result
/// with its narrowing/unsupported-width `/* ... */` comment prefix stripped.
/// `wgsl_scalar`'s comment is only lexically harmless in a genuine
/// type-annotation position (`var v: /* WARNING */ i32 = ...` — a comment there
/// is just skipped whitespace); splicing it into something that *isn't* a type
/// position, such as part of a synthesized identifier, corrupts it into invalid
/// WGSL instead (e.g. `warp_scratch_var_name`'s scratch-buffer name — see
/// `infer_shuffle_elem_type`'s doc comment, which is this function's reason to
/// exist). Every `wgsl_scalar` arm's comment ends in `*/ <fallback>` with the
/// bare fallback name as the trailing whitespace-separated token, including the
/// plain (comment-free) arms, which are already just that one token — so taking
/// the last token recovers the bare name uniformly from any `wgsl_scalar` result.
fn wgsl_scalar_bare(ty: &Type) -> String {
    let s = wgsl_scalar(ty);
    s.rsplit(' ').next().unwrap_or(&s).to_string()
}

/// Full WGSL type including arrays and structs.
fn wgsl_type(ty: &Type) -> String {
    match ty {
        Type::Array(inner)        => format!("array<{}>", wgsl_scalar(inner)),
        Type::ArrayN(inner, n)    => format!("array<{}, {}>", wgsl_scalar(inner), n),
        Type::Named(n) if n == "Dimension" => "Dimension".into(),
        ty if ty.as_labeled_array().is_some() && ty.labeled_array_len().is_some() => {
            let (elem, _) = ty.as_labeled_array().unwrap();
            let len = ty.labeled_array_len().unwrap();
            format!("array<{}, {}>", wgsl_scalar(elem), len)
        }
        other                     => wgsl_scalar(other),
    }
}

/// Zero-value literal for a WGSL scalar type.
fn wgsl_zero(ty: &Type) -> &'static str {
    if let Some(f) = fixed::fixed_fmt_of_type(ty) {
        return if f.width() > 32 { "vec2<u32>(0u, 0u)" } else if f.signed { "0" } else { "0u" };
    }
    match ty {
        Type::Float16 | Type::Float32 | Type::Float64 | Type::Named(_) => "0.0",
        Type::Bool  => "0u",
        _           => "0",
    }
}

/// The compile-time value of a literal-only floating-point sub-expression (a bare
/// int/float literal, or a negation of one), if it is one — mirrors WGSL's own
/// const-expression folding closely enough to predict when naga would reject a
/// compile-time NaN/Inf division result (see `expr`'s `ExprKind::BinOp` `Div` case).
/// Deliberately narrow: only the literal shapes that actually show up constructing an
/// Inf/NaN sentinel (`1.0 / 0.0`, `-1.0 / 0.0`, `0.0 / 0.0`), not general constant folding.
/// A literal cast to `float32` (`(0.0 as float32) / (0.0 as float32)`, the form the
/// GGUF f16-scale decoders in `tensor_host.rs` use) is emitted as `f32(0.0)` and folds
/// just the same, so it counts too.
fn const_float_value(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Float(f) => Some(*f),
        ExprKind::Int(n) => Some(*n as f64),
        ExprKind::UnaryOp(UnaryOp::Neg, inner) => const_float_value(inner).map(|v| -v),
        ExprKind::Cast(inner, ty) if matches!(ty, Type::Float32)
            || matches!(ty, Type::Named(n) if n == "float32") => const_float_value(inner),
        _ => None,
    }
}

fn binop_wgsl(op: &BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",    BinOp::Sub => "-",  BinOp::Mul => "*",
        BinOp::Div => "/",    BinOp::Rem => "%",
        BinOp::Eq  => "==",   BinOp::NotEq => "!=",
        BinOp::Lt  => "<",    BinOp::Gt => ">",
        BinOp::LtEq => "<=",  BinOp::GtEq => ">=",
        BinOp::And => "&&",   BinOp::Or => "||",
        BinOp::BitAnd => "&",  BinOp::BitOr => "|", BinOp::BitXor => "^",
        BinOp::Shl => "<<",   BinOp::Shr => ">>",
        _ => "/*op*/",
    }
}

fn unaryop_wgsl(op: &UnaryOp) -> &'static str {
    match op {
        UnaryOp::Neg    => "-",
        UnaryOp::Not    => "!",
        UnaryOp::BitNot => "~",
    }
}

fn map_gpu_field(obj: &str, field: &str) -> String {
    match (obj, field) {
        ("gpu", "thread")    => "bp_tid".into(),
        ("gpu", "block")     => "bp_bid".into(),
        ("gpu", "block_dim" | "blockDim") => "bp_bdim".into(),
        ("gpu", "grid_dim" | "gridDim")  => "bp_gdim".into(),
        // Dimension accessors — cast to i32 for arithmetic (matches Boring int → i32).
        ("bp_tid",  "x") => "i32(bp_tid.x)".into(),
        ("bp_tid",  "y") => "i32(bp_tid.y)".into(),
        ("bp_tid",  "z") => "i32(bp_tid.z)".into(),
        ("bp_bid",  "x") => "i32(bp_bid.x)".into(),
        ("bp_bid",  "y") => "i32(bp_bid.y)".into(),
        ("bp_bid",  "z") => "i32(bp_bid.z)".into(),
        ("bp_bdim", "x") => "i32(bp_bdim.x)".into(),
        ("bp_bdim", "y") => "i32(bp_bdim.y)".into(),
        ("bp_bdim", "z") => "i32(bp_bdim.z)".into(),
        ("bp_gdim", "x") => "i32(bp_gdim.x)".into(),
        ("bp_gdim", "y") => "i32(bp_gdim.y)".into(),
        ("bp_gdim", "z") => "i32(bp_gdim.z)".into(),
        ("gpu", "warp")  => "__warp".into(),
        // Same identifiers on both `WarpMode::Real` (real subgroup builtin
        // params) and `WarpMode::Emulated` (synthesized `let`s) — see
        // `emit_entry_point`.
        ("__warp", "size") => "i32(bp_wsize)".into(),
        ("__warp", "lane") => "i32(bp_lane)".into(),
        _ => format!("{}.{}", obj, field),
    }
}

/// `.warp.sync()` (both modes) and the real-subgroup `.warp.shuffle_*`
/// mapping — valid as a plain expression anywhere, unlike the `Emulated`
/// shuffle mapping (needs statements around the point of use; handled
/// separately in `emit_stmt`'s `Stmt::Let` case).
fn gpu_warp_method_call(method: &str, args: &[String], mode: WarpMode) -> Option<String> {
    match (method, mode) {
        ("sync", WarpMode::Real)     => Some("subgroupBarrier()".into()),
        ("sync", WarpMode::Emulated) => Some("workgroupBarrier()".into()),
        ("shuffle_down" | "shuffleDown", WarpMode::Real) => Some(format!("subgroupShuffleDown({}, u32({}))", args[0], args[1])),
        ("shuffle_up" | "shuffleUp", WarpMode::Real)     => Some(format!("subgroupShuffleUp({}, u32({}))", args[0], args[1])),
        ("shuffle_xor" | "shuffleXor", WarpMode::Real)   => Some(format!("subgroupShuffleXor({}, u32({}))", args[0], args[1])),
        ("shuffle", WarpMode::Real)      => Some(format!("subgroupShuffle({}, u32({}))", args[0], args[1])),
        _ => None,
    }
}

fn is_gpu_warp_receiver(obj: &Expr) -> bool {
    matches!(&obj.kind, ExprKind::Field(inner, name) if name == "warp"
        && matches!(&inner.kind, ExprKind::Var(v) if v == "gpu"))
}

fn is_gpu_warp_shuffle(method: &str) -> bool {
    matches!(method, "shuffle_down" | "shuffleDown" | "shuffle_up" | "shuffleUp" | "shuffle_xor" | "shuffleXor" | "shuffle")
}

/// Kernel-prefixed (lowercased kernel name, matching `wgsl_workgroup_array_ident`'s
/// and `current_buffer_renames`'s own scheme) — this is also a module-scope
/// `var<workgroup>` declaration, so two unrelated kernels that both shuffle
/// the same element type (e.g. two kernels both `.warp.shuffle_down`-ing an
/// `f32` accumulator) previously collided at module scope exactly like the
/// `'sync` fixed-array field bug above. See CHANGELOG.md.
fn warp_scratch_var_name(kernel: &str, elem_ty: &str) -> String {
    format!("bp_warp_scratch_{}_{}", kernel.to_lowercase(), elem_ty)
}

/// Best-effort WGSL scalar element type for a `.warp.shuffle_*` value
/// argument — resolves a local binding/parameter via `locals` (see
/// `DeviceEmitter::locals`'s doc comment), falling back to a kernel field
/// lookup in `fields`, both via their declared types (unwrapping one level of
/// array); literals resolve directly, and anything else falls back to `f32`
/// (kernels are numeric-only, and `f32` matches the most common shuffled-value
/// shape — an accumulator in a tiled reduction). `locals` is checked first so
/// a local that happens to share a name with a kernel field resolves to its
/// own (shadowing) type, matching ordinary lexical scoping.
fn infer_shuffle_elem_type(
    expr: &Expr,
    fields: &[KernelFieldDecl],
    locals: &std::collections::HashMap<String, Type>,
) -> String {
    fn scalar_elem_ty(ty: &Type) -> String {
        match ty {
            Type::Array(inner) | Type::ArrayN(inner, _) => wgsl_scalar_bare(inner),
            other => wgsl_scalar_bare(other),
        }
    }
    fn field_elem_ty(fields: &[KernelFieldDecl], name: &str) -> Option<String> {
        fields.iter().find(|f| f.name == name).map(|f| scalar_elem_ty(&f.ty))
    }
    fn var_elem_ty(
        fields: &[KernelFieldDecl],
        locals: &std::collections::HashMap<String, Type>,
        name: &str,
    ) -> Option<String> {
        locals.get(name).map(scalar_elem_ty).or_else(|| field_elem_ty(fields, name))
    }
    match &expr.kind {
        ExprKind::Var(name) => var_elem_ty(fields, locals, name).unwrap_or_else(|| "f32".into()),
        ExprKind::Field(_, name) => field_elem_ty(fields, name).unwrap_or_else(|| "f32".into()),
        ExprKind::Index(arr, _) => infer_shuffle_elem_type(arr, fields, locals),
        ExprKind::Cast(_, ty) => wgsl_scalar_bare(ty),
        ExprKind::Int(_) => "i32".into(),
        ExprKind::Float(_) => "f32".into(),
        _ => "f32".into(),
    }
}

/// Best-effort up-front companion to `collect_shuffle_elem_types_stmts`: walks
/// `stmts` the same way, recording each `Stmt::Let` binding's declared (or
/// literal/cast-inferred) Boring type into `out`. Exists because
/// `collect_shuffle_elem_types_stmts` runs as a static pre-pass over a whole
/// method body *before* any statement is emitted, so it has no access to the
/// live `self.locals` map `emit_stmt` builds incrementally during real codegen
/// (see that field's doc comment) — this reproduces the same best-effort
/// inference (`Stmt::Let`'s own logic) as a flat, whole-body scan instead.
fn collect_locals_stmts(stmts: &[Stmt], out: &mut std::collections::HashMap<String, Type>) {
    for stmt in stmts {
        match stmt {
            Stmt::Let(s) => {
                let inferred_ty = s.ty.clone().or_else(|| match s.value.as_ref().map(|v| &v.kind) {
                    Some(ExprKind::Int(_)) => Some(Type::Int),
                    Some(ExprKind::Float(_)) => Some(Type::Float64),
                    Some(ExprKind::Cast(_, ty)) => Some(ty.clone()),
                    _ => None,
                });
                if let Some(ty) = inferred_ty { out.insert(s.name.clone(), ty); }
            }
            Stmt::If(i) => {
                for (_, b) in &i.branches { collect_locals_stmts(b, out); }
                if let Some(eb) = &i.else_body { collect_locals_stmts(eb, out); }
            }
            Stmt::While(w) => collect_locals_stmts(&w.body, out),
            Stmt::For(f) => collect_locals_stmts(&f.body, out),
            Stmt::Loop(l) => collect_locals_stmts(&l.body, out),
            _ => {}
        }
    }
}

/// Collects the distinct WGSL scalar types `.warp.shuffle_*` shuffles in
/// `stmts`, restricted to the `let x = .warp.shuffle_*(...)` statement
/// shape `Emulated` mode actually supports (see `emit_stmt`'s `Stmt::Let`
/// case) — recurses into the control-flow bodies kernel reduction loops
/// realistically use (`if`/`while`/`for`/`loop`).
/// Collects the distinct WGSL scalar types shuffled anywhere in `stmts` —
/// mirrors exactly the expression shapes `DeviceEmitter::hoist_shuffles` knows
/// how to hoist (`BinOp`/`UnaryOp`/`Index`/`Cast`/`Call` args/`MethodCall` args),
/// so the module-scope scratch buffers declared from this always match what
/// hoisting will actually reference. Recurses into the control-flow bodies
/// kernel reduction loops realistically use (`if`/`while`/`for`/`loop`).
fn collect_shuffle_elem_types_stmts(
    stmts: &[Stmt],
    fields: &[KernelFieldDecl],
    locals: &std::collections::HashMap<String, Type>,
    out: &mut std::collections::BTreeSet<String>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::Let(s) => {
                if let Some(val) = &s.value { collect_shuffle_types_expr(val, fields, locals, out); }
            }
            Stmt::Expr(e) => {
                if let ExprKind::Assign(_, rhs) = &e.kind {
                    collect_shuffle_types_expr(rhs, fields, locals, out);
                }
            }
            Stmt::If(i) => {
                for (_, b) in &i.branches { collect_shuffle_elem_types_stmts(b, fields, locals, out); }
                if let Some(eb) = &i.else_body { collect_shuffle_elem_types_stmts(eb, fields, locals, out); }
            }
            Stmt::While(w) => collect_shuffle_elem_types_stmts(&w.body, fields, locals, out),
            Stmt::For(f) => collect_shuffle_elem_types_stmts(&f.body, fields, locals, out),
            Stmt::Loop(l) => collect_shuffle_elem_types_stmts(&l.body, fields, locals, out),
            _ => {}
        }
    }
}

/// Expression-level counterpart of `collect_shuffle_elem_types_stmts` — walks
/// exactly the subset of `ExprKind` `hoist_shuffles` rewrites.
fn collect_shuffle_types_expr(
    e: &Expr,
    fields: &[KernelFieldDecl],
    locals: &std::collections::HashMap<String, Type>,
    out: &mut std::collections::BTreeSet<String>,
) {
    if let ExprKind::MethodCall(obj, method, args) = &e.kind {
        if is_gpu_warp_receiver(obj) && is_gpu_warp_shuffle(method) && !args.is_empty() {
            out.insert(infer_shuffle_elem_type(&args[0].value, fields, locals));
            for a in args { collect_shuffle_types_expr(&a.value, fields, locals, out); }
            return;
        }
    }
    match &e.kind {
        ExprKind::BinOp(_, l, r) => {
            collect_shuffle_types_expr(l, fields, locals, out);
            collect_shuffle_types_expr(r, fields, locals, out);
        }
        ExprKind::UnaryOp(_, x) | ExprKind::Cast(x, _) => collect_shuffle_types_expr(x, fields, locals, out),
        ExprKind::Index(a, i) => {
            collect_shuffle_types_expr(a, fields, locals, out);
            collect_shuffle_types_expr(i, fields, locals, out);
        }
        ExprKind::Call(callee, args) => {
            collect_shuffle_types_expr(callee, fields, locals, out);
            for a in args { collect_shuffle_types_expr(&a.value, fields, locals, out); }
        }
        ExprKind::MethodCall(obj, _, args) => {
            collect_shuffle_types_expr(obj, fields, locals, out);
            for a in args { collect_shuffle_types_expr(&a.value, fields, locals, out); }
        }
        _ => {}
    }
}

fn map_builtin_fn(name: &str) -> String {
    match name {
        "int" | "int32" | "i32"   => "i32".into(),
        "uint" | "uint32" | "u32" => "u32".into(),
        "float"   => "f32".into(),
        // `float32(...)` casts: same f32 target as the bare `float` cast above —
        // WGSL has only one float width. `float64(...)` has no representation at
        // all here (see `wgsl_unsupported_f64`'s doc comment) — emit the same
        // clean compile-error comment the type-level check already produces,
        // instead of passing the call through verbatim as invalid WGSL.
        "float16" | "f16" => "f16".into(),
        "float32" | "f32" => "f32".into(),
        "float64" => wgsl_unsupported_f64("f32"),
        "abs"   => "abs".into(),
        "min"   => "min".into(),
        "max"   => "max".into(),
        "sqrt"  => "sqrt".into(),
        "sin"   => "sin".into(),
        "cos"   => "cos".into(),
        "tan"   => "tan".into(),
        "tanh"  => "tanh".into(),
        "exp"   => "exp".into(),
        "log"   => "log".into(),
        "log2"  => "log2".into(),
        // `.ln()` is Boring/Rust's name for natural log; WGSL's builtin for the
        // same operation is spelled `log` (base-e), not `ln` — WGSL has no `ln`
        // identifier at all, so leaving this unmapped (the `other` catch-all
        // below) emits a bare `ln(x)` call that passes `cargo build` (this is
        // just a string) but fails at GPU-pipeline-creation time with "no
        // definition in scope for identifier: 'ln'". Same bug class as the
        // `pow`/`powf` mapping just below.
        "ln"    => "log".into(),
        "pow" | "powf" => "pow".into(),
        "floor" => "floor".into(),
        "ceil"  => "ceil".into(),
        "round" => "round".into(),
        // WGSL's sign builtin is spelled `sign`, not `signum` — same
        // name-mismatch bug as `ln`/`pow` above (`methods.rs`'s interpreter
        // accepts both `"sign"` and `"signum"` as aliases for the same op).
        "sign" | "signum" => "sign".into(),
        other   => other.into(),
    }
}

/// Extract the inner Named type from an array/qualified type, if any.
fn inner_named_type(ty: &Type) -> Option<&str> {
    match ty {
        Type::Array(inner) | Type::ArrayN(inner, _) => inner_named_type(inner),
        Type::Qualified(inner, _) => inner_named_type(inner),
        Type::Named(n) => Some(n.as_str()),
        _ => None,
    }
}

// ── Auto-sync helpers (identical logic to Metal backend) ──────────────────────

fn body_has_explicit_sync(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Comment(c) if c == "sync" => true,
        Stmt::While(w)   => body_has_explicit_sync(&w.body),
        Stmt::For(f)     => body_has_explicit_sync(&f.body),
        Stmt::If(i)      => i.branches.iter().any(|(_, b)| body_has_explicit_sync(b))
                         || i.else_body.as_ref().is_some_and(|b| body_has_explicit_sync(b)),
        _ => false,
    })
}

fn body_accesses_sync_field(stmts: &[Stmt], fields: &[KernelFieldDecl]) -> bool {
    let sync_names: Vec<&str> = fields.iter()
        .filter(|f| matches!(f.qual, GpuQual::Actor))
        .map(|f| f.name.as_str())
        .collect();
    if sync_names.is_empty() { return false; }
    stmts_reference_any(stmts, &sync_names)
}

fn stmts_reference_any(stmts: &[Stmt], names: &[&str]) -> bool {
    stmts.iter().any(|s| stmt_references_any(s, names))
}

fn stmt_references_any(stmt: &Stmt, names: &[&str]) -> bool {
    match stmt {
        Stmt::Expr(e)      => expr_references_any(e, names),
        Stmt::Return(r)    => r.value.as_ref().is_some_and(|v| expr_references_any(v, names)),
        Stmt::Let(s)       => s.value.as_ref().is_some_and(|v| expr_references_any(v, names)),
        Stmt::While(w)     => stmts_reference_any(&w.body, names),
        Stmt::For(f)       => stmts_reference_any(&f.body, names),
        Stmt::If(i)        => i.branches.iter().any(|(_, b)| stmts_reference_any(b, names))
                           || i.else_body.as_ref().is_some_and(|b| stmts_reference_any(b, names)),
        _ => false,
    }
}

fn expr_references_any(expr: &Expr, names: &[&str]) -> bool {
    match &expr.kind {
        ExprKind::Var(n)           => names.contains(&n.as_str()),
        ExprKind::Index(a, i)      => expr_references_any(a, names) || expr_references_any(i, names),
        ExprKind::Field(e, _)      => expr_references_any(e, names),
        ExprKind::BinOp(_, l, r)   => expr_references_any(l, names) || expr_references_any(r, names),
        ExprKind::UnaryOp(_, e)    => expr_references_any(e, names),
        ExprKind::Assign(l, r)     => expr_references_any(l, names) || expr_references_any(r, names),
        ExprKind::Call(f, args)    => expr_references_any(f, names)
                                   || args.iter().any(|a| expr_references_any(&a.value, names)),
        _ => false,
    }
}

#[test]
fn tensor_scalar_fallback_preserves_wgsl_buffer_names() {
    let program = crate::transpiler::tensor::test_program();
    let kernels: Vec<_> = program.items.iter().filter_map(|item| {
        if let Item::Kernel(kernel) = item { Some(kernel.clone()) } else { None }
    }).collect();
    let (source, _, errors) = emit_device_wgsl(&program, &kernels, &Default::default());
    assert!(errors.is_empty(), "{errors:?}");
    assert!(source.contains("storageBarrier();"), "{source}");
    assert!(source.contains("bp_tensor_sum += matrix_a["), "{source}");
    assert!(source.contains("matrix_c["), "{source}");
    assert!(!source.contains("matmulTile("), "{source}");
}

/// Scan `kernel:` blocks for `kname(block = ...)` calls and return per-kernel block sizes.
/// `kernel:` blocks live anywhere a statement can — most commonly inside a free
/// function's body (e.g. `math_gpu.br`'s `linear_gpu`/`attention_gpu` helpers wrap
/// every kernel construction+dispatch in its own function), not just as bare
/// top-level statements — so every function body (and every nested statement
/// container within it) must be walked, not only `program.items` directly.
pub(super) fn collect_block_sizes(program: &Program) -> std::collections::HashMap<String, (u32, u32, u32)> {
    let mut var_to_type: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut map = std::collections::HashMap::new();
    // A `k(block = N)` dispatch site commonly references a scalar `let`
    // (e.g. `let N = 16`, either top-level or local to the enclosing
    // function/method) rather than an int literal — WGSL's
    // `@workgroup_size` must still be a compile-time constant, so that
    // reference needs resolving here before the shader is emitted.
    // Top-level int `let`s are collected up front and seed every function's
    // own local scope (cloned per item below); a local `let NAME = <int
    // literal>` is then folded in as `scan_call_block_size` walks that
    // function's body, so a dispatch site can reference either. Anything
    // that isn't a literal int at its binding site (a computed expression,
    // a function parameter, ...) still falls back to the same conservative
    // default as before.
    let const_ints = collect_top_level_int_consts(program);
    for item in &program.items {
        match item {
            Item::Let(s) => resolve_let_kernel_type(s, &mut var_to_type),
            Item::Stmt(s) => {
                let mut local_ints = const_ints.clone();
                scan_call_block_size(s, &mut map, &mut var_to_type, &mut local_ints);
            }
            Item::Fn(f) => {
                let mut local_ints = const_ints.clone();
                for s in &f.body { scan_call_block_size(s, &mut map, &mut var_to_type, &mut local_ints); }
            }
            Item::Struct(s) => {
                for m in &s.methods {
                    let mut local_ints = const_ints.clone();
                    for st in &m.body { scan_call_block_size(st, &mut map, &mut var_to_type, &mut local_ints); }
                }
            }
            _ => {}
        }
    }
    map
}

/// Top-level `let NAME = <int literal>` bindings, by name — the only shape a
/// `block = NAME` dispatch-site argument can be resolved against at
/// transpile time (see `collect_block_sizes`'s doc comment above).
fn collect_top_level_int_consts(program: &Program) -> std::collections::HashMap<String, i64> {
    let mut consts = std::collections::HashMap::new();
    for item in &program.items {
        if let Item::Let(s) = item {
            if let Some(val) = &s.value {
                if let ExprKind::Int(n) = &val.kind {
                    consts.insert(s.name.clone(), *n);
                }
            }
        }
    }
    consts
}

fn resolve_let_kernel_type(s: &LetStmt, map: &mut std::collections::HashMap<String, String>) {
    if let Some(val) = &s.value {
        match &val.kind {
            ExprKind::Call(callee, _) => {
                if let ExprKind::Var(type_name) = &callee.kind {
                    map.insert(s.name.clone(), type_name.clone());
                }
            }
            // A turbofish const-generic construction (`Blur<3, 1>(...)`) parses as
            // `GenericCall`, a distinct AST variant from a plain `Call` — must be
            // handled separately or `var_to_type` never gets an entry for the
            // binding, and a later `blur(block = N)` dispatch-site lookup can never
            // resolve `blur` back to a kernel type name (see `collect_block_sizes`'s
            // doc comment). The recorded name must match the *monomorphised* decl
            // name (e.g. `"Blur_3_1"`) that `resolve_effective_kernels` in
            // `wgpu/mod.rs` produces and that `emit_kernel_decl`/`emit_entry_point`
            // key `block_sizes` by — so mangle it here the same way
            // `monomorphised_name` does: original name + concrete type args joined
            // with `_`, non-integer type args treated as `0` (matching
            // `collect_instantiations`/`build_subst` in `wgpu/mod.rs`).
            ExprKind::GenericCall(callee, type_args, _) => {
                if let ExprKind::Var(type_name) = &callee.kind {
                    let suffix: Vec<String> = type_args.iter().map(|t| match t {
                        Type::ConstInt(n) => n.to_string(),
                        _ => "0".to_string(),
                    }).collect();
                    let mangled = if suffix.is_empty() {
                        type_name.clone()
                    } else {
                        format!("{}_{}", type_name, suffix.join("_"))
                    };
                    map.insert(s.name.clone(), mangled);
                }
            }
            _ => {}
        }
    }
}

fn scan_call_block_size(
    s: &Stmt,
    map: &mut std::collections::HashMap<String, (u32, u32, u32)>,
    var_to_type: &mut std::collections::HashMap<String, String>,
    const_ints: &mut std::collections::HashMap<String, i64>,
) {
    match s {
        Stmt::Let(ls) => {
            resolve_let_kernel_type(ls, var_to_type);
            // Fold a local `let NAME = <int literal>` into the same
            // resolvable-constant set a top-level `let` already gets — see
            // `collect_block_sizes`'s doc comment.
            if let Some(val) = &ls.value {
                if let ExprKind::Int(n) = &val.kind {
                    const_ints.insert(ls.name.clone(), *n);
                }
            }
        }
        Stmt::Loop(ls) => { for inner in &ls.body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        Stmt::While(ws) => { for inner in &ws.body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        Stmt::WhileLet(ws) => { for inner in &ws.body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        Stmt::DoWhile(ds) => { for inner in &ds.body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        Stmt::For(fs) => { for inner in &fs.body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        Stmt::Guard(gs) => { for inner in &gs.else_body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        Stmt::Try(ts) => {
            for inner in &ts.body { scan_call_block_size(inner, map, var_to_type, const_ints); }
            for c in &ts.catch_clauses { for inner in &c.body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        }
        Stmt::Defer(body) => { for inner in body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        Stmt::If(is) => {
            for (_, body) in &is.branches { for inner in body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
            if let Some(body) = &is.else_body { for inner in body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        }
        Stmt::IfLet(is) => {
            for inner in &is.then_body { scan_call_block_size(inner, map, var_to_type, const_ints); }
            for branch in &is.elif_branches { for inner in &branch.body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
            if let Some(body) = &is.else_body { for inner in body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        }
        Stmt::Match(ms) => {
            for arm in &ms.arms {
                match &arm.body {
                    MatchBody::Block(body) => { for inner in body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
                    MatchBody::Expr(_) => {}
                }
            }
        }
        Stmt::KernelBlock(block) => { for inner in &block.body { scan_call_block_size(inner, map, var_to_type, const_ints); } }
        Stmt::Expr(e) => {
            if let ExprKind::Call(callee, args) = &e.kind {
                if let ExprKind::Var(kname) = &callee.kind {
                    if let Some(ba) = args.iter().find(|a| a.label.as_deref() == Some("block")) {
                        let parse_u32 = |e: &Expr| -> u32 {
                            match &e.kind {
                                ExprKind::Int(n) => *n as u32,
                                // A scalar `let` referenced by name (e.g. `let N
                                // = 16` then `k(block = N)`), top-level or local
                                // to the enclosing function — WGSL's
                                // `@workgroup_size` has to be a compile-time
                                // constant, so this is the variable shape that's
                                // actually resolvable here. Anything else (a
                                // function parameter, or a computed expression)
                                // still falls back to the same conservative
                                // default as before.
                                ExprKind::Var(name) => const_ints.get(name.as_str())
                                    .map(|n| *n as u32)
                                    .unwrap_or(1),
                                _ => 1,
                            }
                        };
                        let (bx, by, bz) = match &ba.value.kind {
                            ExprKind::Tuple(elems) => {
                                let g = |i: usize| elems.get(i).map(&parse_u32).unwrap_or(1);
                                (g(0), g(1), g(2))
                            }
                            _ => (parse_u32(&ba.value), 1, 1),
                        };
                        // Index by kernel type name (resolved from variable name if possible).
                        let key = var_to_type.get(kname).cloned().unwrap_or_else(|| kname.clone());
                        map.insert(key, (bx, by, bz));
                    }
                }
            }
        }
        _ => {}
    }
}

/// True when any `kernel:` launch in `program` uses a non-constant `block = ...`
/// expression or launches the same kernel with multiple different block sizes.
pub(super) fn has_dynamic_block_sizes(program: &Program) -> bool {
    let mut const_ints = std::collections::HashMap::new();
    for item in &program.items {
        if let Item::Let(s) = item {
            if !s.binding.is_mutable() {
                if let Some(val) = &s.value {
                    if let ExprKind::Int(n) = &val.kind {
                        const_ints.insert(s.name.clone(), *n);
                    }
                }
            }
        }
    }
    let mut var_to_type = std::collections::HashMap::new();
    let mut seen: std::collections::HashMap<String, (u32, u32, u32)> = std::collections::HashMap::new();
    let mut dynamic = false;

    fn walk_stmt(
        s: &Stmt,
        var_to_type: &mut std::collections::HashMap<String, String>,
        local_ints: &mut std::collections::HashMap<String, i64>,
        seen: &mut std::collections::HashMap<String, (u32, u32, u32)>,
        dynamic: &mut bool,
    ) {
        if *dynamic { return; }
        match s {
            Stmt::Let(ls) => {
                resolve_let_kernel_type(ls, var_to_type);
                if !ls.binding.is_mutable() {
                    if let Some(val) = &ls.value {
                        if let ExprKind::Int(n) = &val.kind {
                            local_ints.insert(ls.name.clone(), *n);
                        }
                    }
                }
            }
            Stmt::Loop(ls) => for inner in &ls.body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); },
            Stmt::While(ws) => for inner in &ws.body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); },
            Stmt::WhileLet(ws) => for inner in &ws.body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); },
            Stmt::DoWhile(ds) => for inner in &ds.body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); },
            Stmt::For(fs) => for inner in &fs.body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); },
            Stmt::Guard(gs) => for inner in &gs.else_body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); },
            Stmt::Try(ts) => {
                for inner in &ts.body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); }
                for c in &ts.catch_clauses { for inner in &c.body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); } }
            }
            Stmt::Defer(body) => for inner in body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); },
            Stmt::If(is) => {
                for (_, body) in &is.branches { for inner in body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); } }
                if let Some(body) = &is.else_body { for inner in body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); } }
            }
            Stmt::IfLet(is) => {
                for inner in &is.then_body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); }
                for b in &is.elif_branches { for inner in &b.body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); } }
                if let Some(body) = &is.else_body { for inner in body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); } }
            }
            Stmt::Match(ms) => for arm in &ms.arms {
                if let MatchBody::Block(body) = &arm.body { for inner in body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); } }
            },
            Stmt::KernelBlock(kb) => for inner in &kb.body { walk_stmt(inner, var_to_type, local_ints, seen, dynamic); },
            Stmt::Expr(e) => {
                if let ExprKind::Call(callee, args) = &e.kind {
                    if let ExprKind::Var(kname) = &callee.kind {
                        if let Some(ba) = args.iter().find(|a| a.label.as_deref() == Some("block")) {
                            let eval = |ex: &Expr| -> Option<u32> {
                                match &ex.kind {
                                    ExprKind::Int(n) => Some(*n as u32),
                                    ExprKind::Var(name) => local_ints.get(name.as_str()).map(|n| *n as u32),
                                    _ => None,
                                }
                            };
                            let resolved = match &ba.value.kind {
                                ExprKind::Tuple(elems) => {
                                    let x = elems.first().and_then(&eval);
                                    let y = if elems.len() > 1 { eval(&elems[1]) } else { Some(1) };
                                    let z = if elems.len() > 2 { eval(&elems[2]) } else { Some(1) };
                                    x.zip(y).zip(z).map(|((a, b), c)| (a, b, c))
                                }
                                _ => eval(&ba.value).map(|x| (x, 1, 1)),
                            };
                            match resolved {
                                None => { *dynamic = true; }
                                Some(dims) => {
                                    let key = var_to_type.get(kname).cloned().unwrap_or_else(|| kname.clone());
                                    if let Some(prev) = seen.insert(key, dims) {
                                        if prev != dims { *dynamic = true; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for item in &program.items {
        match item {
            Item::Let(s) => resolve_let_kernel_type(s, &mut var_to_type),
            Item::Stmt(s) => walk_stmt(s, &mut var_to_type, &mut const_ints.clone(), &mut seen, &mut dynamic),
            Item::Fn(f) => {
                let mut locals = const_ints.clone();
                for s in &f.body { walk_stmt(s, &mut var_to_type, &mut locals, &mut seen, &mut dynamic); }
            }
            Item::Struct(s) => for m in &s.methods {
                let mut locals = const_ints.clone();
                for st in &m.body { walk_stmt(st, &mut var_to_type, &mut locals, &mut seen, &mut dynamic); }
            },
            _ => {}
        }
        if dynamic { break; }
    }
    dynamic
}
