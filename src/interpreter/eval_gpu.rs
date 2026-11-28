// GPU kernel interpreter — simulation mode.
//
// In simulation mode (`boring run` or default), GPU kernels execute on the CPU.
// Each kernel thread runs independently with its own interpreter instance,
// allowing rayon to parallelize across threads while the main interpreter
// stays single-threaded (Rc-based).
//
// Parallelism strategy:
//   1. Snapshot kernel field values and the captured env into `ThreadValue`
//      (a Send+Sync mirror of `Value` that contains no Rc).
//   2. Use rayon to run each thread's entry-point body concurrently,
//      each with a fresh `Interpreter::new_for_kernel`.
//   3. Merge per-thread results back: scalars take the last write;
//      arrays do element-wise merge (GPU contract: non-overlapping writes).
//   4. Wrap the merged kernel object in a `KernelHandle`.

use super::*;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Barrier, Mutex, OnceLock};
use rayon::prelude::*;
use crate::ast::{GpuQual, TraitDecl, EnumDecl, FnDecl, Stmt, Type};

// Per-thread view of `'sync` kernel fields plus the barrier used to coordinate
// reads/writes across threads within a block (see `run_one_kernel_thread`'s doc
// comment for why `'sync` fields need this instead of the usual snapshot/merge).
pub(crate) type SyncFieldsMap = HashMap<String, Arc<Mutex<Vec<ThreadValue>>>>;
type SyncCtx<'a> = (&'a SyncFieldsMap, &'a Arc<Barrier>);
// Per-thread warp coordination context: this thread's count of active lanes,
// plus the barrier/scratch shared across the warp for `.warp.*` primitives.
type WarpCtx<'a> = (usize, &'a Arc<Barrier>, &'a Arc<Mutex<Vec<ThreadValue>>>);

// Fixed warp/wavefront/SIMD-group/subgroup size for the CPU simulation. Real
// hardware varies (32 on NVIDIA and RDNA AMD, 64 on CDNA AMD, adapter-reported
// on wgpu) — 32 is the common case and matches the same fallback constant
// already used for the unrelated host-side `Device().warpSize()` introspection
// mock (`src/transpiler/wgpu/host.rs`'s `__boring_gpu_warp_size`).
pub(crate) const WARP_SIZE: usize = 32;

// One warp-group's coordination state within a block: the barrier every
// participating lane waits on, and the shared scratch slots `.warp.shuffle_*`
// reads/writes through (always `WARP_SIZE` slots regardless of how many lanes
// actually participate — a block smaller than `WARP_SIZE` just leaves the
// unused tail unused, same as real hardware's inactive lanes in a partial warp).
pub(crate) type WarpGroup = (Arc<Barrier>, Arc<Mutex<Vec<ThreadValue>>>);

/// Does this expression contain a `.warp.*` field access or method call
/// anywhere in its tree? Used to decide whether a kernel dispatch needs the
/// real-OS-thread, barrier-synchronized execution path (see
/// `run_kernel_parallel`) even when the kernel declares no `'actor` field —
/// `.warp.sync()`/`shuffle_*()` need genuine cross-thread coordination
/// just like a `'actor` field's barrier does, so a kernel that only uses
/// `.warp.*` (no `'actor` fields at all) must still take that path rather
/// than the independent-threads fast path.
fn is_gpu_warp_receiver(e: &Expr) -> bool {
    matches!(&e.kind, ExprKind::Field(inner, name) if name == "warp"
        && matches!(&inner.kind, ExprKind::Var(v) if v == "gpu"))
}

fn expr_uses_gpu_warp(e: &Expr) -> bool {
    if is_gpu_warp_receiver(e) {
        return true;
    }
    match &e.kind {
        ExprKind::Int(_) | ExprKind::UInt64(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Bool(_)
        | ExprKind::Nil | ExprKind::Void | ExprKind::Var(_) | ExprKind::DotIdent(_) | ExprKind::EcsFetch(_) | ExprKind::Query(_) => false,
        ExprKind::StringInterp(segs) => segs.iter().any(|s| match s {
            StringSegment::Lit(_) => false,
            StringSegment::Expr(e) => expr_uses_gpu_warp(e),
            StringSegment::FormattedExpr(e, _) => expr_uses_gpu_warp(e),
        }),
        ExprKind::BinOp(_, l, r) => expr_uses_gpu_warp(l) || expr_uses_gpu_warp(r),
        ExprKind::UnaryOp(_, x) => expr_uses_gpu_warp(x),
        ExprKind::Assign(l, r) | ExprKind::QuestionAssign(l, r) =>
            expr_uses_gpu_warp(l) || expr_uses_gpu_warp(r),
        ExprKind::Field(obj, _) | ExprKind::OptionalField(obj, _) => expr_uses_gpu_warp(obj),
        ExprKind::Index(a, i) => expr_uses_gpu_warp(a) || expr_uses_gpu_warp(i),
        ExprKind::LabeledIndex(a, args) =>
            expr_uses_gpu_warp(a) || args.iter().any(|arg| expr_uses_gpu_warp(&arg.value)),
        ExprKind::Call(callee, args) =>
            expr_uses_gpu_warp(callee) || args.iter().any(|a| expr_uses_gpu_warp(&a.value)),
        ExprKind::MethodCall(obj, _, args) | ExprKind::OptionalMethodCall(obj, _, args) =>
            expr_uses_gpu_warp(obj) || args.iter().any(|a| expr_uses_gpu_warp(&a.value)),
        ExprKind::GenericCall(callee, _, args) =>
            expr_uses_gpu_warp(callee) || args.iter().any(|a| expr_uses_gpu_warp(&a.value)),
        ExprKind::Pipe(lhs, _, args) =>
            expr_uses_gpu_warp(lhs) || args.iter().any(|a| expr_uses_gpu_warp(&a.value)),
        ExprKind::KernelLaunch { config, kernel } =>
            expr_uses_gpu_warp(kernel)
                || config.block.as_ref().map(expr_uses_gpu_warp).unwrap_or(false)
                || config.grid.as_ref().map(expr_uses_gpu_warp).unwrap_or(false)
                || config.after.as_ref().map(expr_uses_gpu_warp).unwrap_or(false),
        ExprKind::TryElse(a, b) => expr_uses_gpu_warp(a) || expr_uses_gpu_warp(b),
        ExprKind::TryElseBlock(body, else_body) =>
            stmts_use_gpu_warp(body) || stmts_use_gpu_warp(else_body),
        ExprKind::Array(items) | ExprKind::Tuple(items) | ExprKind::Set(items) =>
            items.iter().any(expr_uses_gpu_warp),
        ExprKind::ArrayFill { value, count } =>
            expr_uses_gpu_warp(value) || expr_uses_gpu_warp(count),
        ExprKind::ArrayAlloc { count } => expr_uses_gpu_warp(count),
        ExprKind::ArrayComp { expr, count, .. } =>
            expr_uses_gpu_warp(expr) || expr_uses_gpu_warp(count),
        ExprKind::ArrayCompIter { expr, iter, .. } =>
            expr_uses_gpu_warp(expr) || expr_uses_gpu_warp(iter),
        ExprKind::LabeledArrayComp { expr, clauses } =>
            expr_uses_gpu_warp(expr) || clauses.iter().any(|(_, count)| expr_uses_gpu_warp(count)),
        ExprKind::RelabelCast(x, _) => expr_uses_gpu_warp(x),
        // GPU kernels never construct trait-object arrays (`dyn Trait` isn't
        // meaningful in `no_std`/device code), so this is unreachable in
        // practice — recursing defensively costs nothing. See
        // `ExprKind::TrailingArrayBlock`'s own doc comment: `desugar_array_block`
        // eliminates this node right after parsing, before any GPU analysis runs.
        // `body` is a plain `Vec<Stmt>` (same shape as `Block`/`Do`), so it
        // reuses `stmts_use_gpu_warp`.
        ExprKind::TrailingArrayBlock { callee, args, body, .. } =>
            expr_uses_gpu_warp(callee)
                || args.iter().any(|a| expr_uses_gpu_warp(&a.value))
                || stmts_use_gpu_warp(body),
        ExprKind::Dict(pairs) =>
            pairs.iter().any(|(k, v)| expr_uses_gpu_warp(k) || expr_uses_gpu_warp(v)),
        ExprKind::Range { start, end, .. } => expr_uses_gpu_warp(start) || expr_uses_gpu_warp(end),
        ExprKind::SliceRange { start, end, .. } =>
            start.as_ref().map(|s| expr_uses_gpu_warp(s)).unwrap_or(false)
                || end.as_ref().map(|e| expr_uses_gpu_warp(e)).unwrap_or(false),
        ExprKind::Cast(x, _) => expr_uses_gpu_warp(x),
        ExprKind::Else(a, b) => expr_uses_gpu_warp(a) || expr_uses_gpu_warp(b),
        ExprKind::Closure(_, _, body, _, _) => match body {
            ClosureBody::Expr(e) => expr_uses_gpu_warp(e),
            ClosureBody::Block(stmts) => stmts_use_gpu_warp(stmts),
        },
        ExprKind::If(s) => if_stmt_uses_gpu_warp(s),
        ExprKind::Match(s) => match_stmt_uses_gpu_warp(s),
        ExprKind::Block(stmts) | ExprKind::Do(stmts) => stmts_use_gpu_warp(stmts),
        ExprKind::Loop(s) => stmts_use_gpu_warp(&s.body),
        ExprKind::Task(x) => expr_uses_gpu_warp(x),
        ExprKind::TaskWithTimeout(a, b) => expr_uses_gpu_warp(a) || expr_uses_gpu_warp(b),
        ExprKind::JoinAll(items) => items.iter().any(expr_uses_gpu_warp),
        ExprKind::MacroCall { args, .. } => args.iter().any(expr_uses_gpu_warp),
    }
}

fn if_stmt_uses_gpu_warp(s: &crate::ast::IfStmt) -> bool {
    s.branches.iter().any(|(c, b)| expr_uses_gpu_warp(c) || stmts_use_gpu_warp(b))
        || s.else_body.as_ref().map(|b| stmts_use_gpu_warp(b)).unwrap_or(false)
}

fn match_stmt_uses_gpu_warp(s: &crate::ast::MatchStmt) -> bool {
    expr_uses_gpu_warp(&s.subject) || s.arms.iter().any(|a| {
        a.guard.as_ref().map(expr_uses_gpu_warp).unwrap_or(false) || match &a.body {
            MatchBody::Expr(e) => expr_uses_gpu_warp(e),
            MatchBody::Block(b) => stmts_use_gpu_warp(b),
        }
    })
}

fn cond_clauses_use_gpu_warp(clauses: &[CondClause]) -> bool {
    clauses.iter().any(|c| match c {
        CondClause::Let(_, e) => expr_uses_gpu_warp(e),
        CondClause::LetPat(_, e) => expr_uses_gpu_warp(e),
        CondClause::Expr(e) => expr_uses_gpu_warp(e),
    })
}

/// Does any statement in `stmts` contain a `.warp.*` field access or method
/// call anywhere in its tree? Shared with the wgpu transpiler backend (see
/// `crate::transpiler::wgpu::kernel_uses_gpu_warp`), which needs the same
/// detection to decide whether to emit the `enable subgroups;` WGSL directive
/// and the SIMD-group builtin kernel parameters for a given kernel.
pub(crate) fn stmts_use_gpu_warp(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_uses_gpu_warp)
}

/// Does any statement in `stmts` reference a GPU-device-only builtin namespace
/// (`.warp`, `.thread`, `.block`, `.grid`, `.blockDim`, `.gridDim`)?
/// Used by the Rust host transpiler on GPU targets to avoid emitting host-side
/// copies of device-only helper functions.
pub(crate) fn stmts_use_gpu_device_builtins(stmts: &[Stmt]) -> bool {
    let mut found = false;
    crate::ast::walk_stmts(stmts, &mut |node| {
        if found { return; }
        if let crate::ast::WalkNode::Expr(Expr { kind: ExprKind::Field(inner, name), .. }) = node {
            if matches!(&inner.kind, ExprKind::Var(v) if v == "gpu")
                && matches!(name.as_str(), "warp" | "thread" | "block" | "grid" | "blockDim" | "gridDim" | "block_dim" | "grid_dim")
            {
                found = true;
            }
        }
    });
    found
}

fn stmt_uses_gpu_warp(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let(s) => s.value.as_ref().map(expr_uses_gpu_warp).unwrap_or(false),
        Stmt::LetDestructure(s) => expr_uses_gpu_warp(&s.value),
        Stmt::Return(s) => s.value.as_ref().map(expr_uses_gpu_warp).unwrap_or(false),
        Stmt::Break(_, v) => v.as_ref().map(expr_uses_gpu_warp).unwrap_or(false),
        Stmt::Continue(_) => false,
        Stmt::Throw(s) => s.value.as_ref().map(expr_uses_gpu_warp).unwrap_or(false),
        Stmt::If(s) => if_stmt_uses_gpu_warp(s),
        Stmt::IfLet(s) =>
            cond_clauses_use_gpu_warp(&s.clauses) || stmts_use_gpu_warp(&s.then_body)
                || s.elif_branches.iter().any(|b| cond_clauses_use_gpu_warp(&b.clauses) || stmts_use_gpu_warp(&b.body))
                || s.else_body.as_ref().map(|b| stmts_use_gpu_warp(b)).unwrap_or(false),
        Stmt::Match(s) => match_stmt_uses_gpu_warp(s),
        Stmt::While(s) => expr_uses_gpu_warp(&s.condition) || stmts_use_gpu_warp(&s.body),
        Stmt::WhileLet(s) => expr_uses_gpu_warp(&s.value) || stmts_use_gpu_warp(&s.body),
        Stmt::DoWhile(s) => stmts_use_gpu_warp(&s.body) || expr_uses_gpu_warp(&s.condition),
        Stmt::Loop(s) => stmts_use_gpu_warp(&s.body),
        Stmt::Wait(e, _) => expr_uses_gpu_warp(e),
        Stmt::For(s) => expr_uses_gpu_warp(&s.iterable) || stmts_use_gpu_warp(&s.body),
        Stmt::Guard(s) => {
            let cond_uses = match &s.cond {
                GuardCond::Expr(e) => expr_uses_gpu_warp(e),
                GuardCond::Clauses(cs) => cond_clauses_use_gpu_warp(cs),
            };
            cond_uses || stmts_use_gpu_warp(&s.else_body)
        }
        Stmt::Try(s) => stmts_use_gpu_warp(&s.body) || s.catch_clauses.iter().any(|c| stmts_use_gpu_warp(&c.body)),
        Stmt::Defer(body) => stmts_use_gpu_warp(body),
        Stmt::Expr(e) => expr_uses_gpu_warp(e),
        Stmt::Fn(f) => stmts_use_gpu_warp(&f.body),
        Stmt::Struct(_) | Stmt::Enum(_) | Stmt::Mod(_) | Stmt::Alias(_) => false,
        Stmt::Yield(e, _) => expr_uses_gpu_warp(e),
        Stmt::Comment(_) => false,
        Stmt::KernelBlock(s) => stmts_use_gpu_warp(&s.body),
        Stmt::With(s) => stmts_use_gpu_warp(&s.body),
    }
}

// ─── Auto-barrier (bare `'actor` fields with no explicit `sync`) ──────────────
//
// The 4 GPU transpiler backends (metal/cuda/rocm/wgpu `device.rs`) each carry an
// identical "auto-sync" pass: a kernel `def` with at least one `'actor`-qualified
// field and no explicit `sync` statement gets real thread-group barriers inserted
// for it automatically (see docs/gpu-module.md's "Auto-barrier rules") — (1) once,
// right before the first top-level statement that is or contains a loop, and (2) at
// the top of every `while`/`for` loop body (any nesting depth) that references an
// `'actor` field. This mirrors that pass for the interpreter's own block-scoped
// real-OS-thread simulation (`run_kernel_parallel`'s "else" branch): it rewrites the
// kernel body, splicing in the same `Stmt::Comment("sync")` node a literal `sync`
// statement parses to (see `exec.rs`'s `Stmt::Comment(c) if c == "sync"` handling,
// which is what actually calls `Barrier::wait()`), at the same two points. Without
// this, a kernel like `linguist/samples/gpu.br`'s "Shared-memory tile reduction"
// example — which relies entirely on auto-inserted barriers, no `sync` in the source
// — ran every thread to completion with no barrier ever firing at all: each thread
// read its shared tile slots long before its block-mates had written them, so the
// reduction silently produced all-zero results under `boring run` despite compiling
// and running correctly once transpiled (where the auto-sync pass above does fire).
//
// Kept independent from (not sharing code with) the 4 backends' own copies of this
// logic — those already duplicate it 4 ways (only `first_loop_index`, reused below,
// was ever factored out into `transpiler::helpers`); wiring a 5th caller through
// that duplication isn't this fix's job.

/// Returns true if `stmts` contains an explicit `sync` statement at any depth
/// (inside `while`/`for`/`if`) — mirrors `body_has_explicit_sync` in each GPU
/// backend's `device.rs`. When true, the kernel is in "manual mode": the developer
/// owns every barrier and no auto-insertion happens at all.
fn body_has_explicit_sync(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Comment(c) if c == "sync" => true,
        Stmt::While(w) => body_has_explicit_sync(&w.body),
        Stmt::For(f)   => body_has_explicit_sync(&f.body),
        Stmt::If(i)    => i.branches.iter().any(|(_, b)| body_has_explicit_sync(b))
                        || i.else_body.as_ref().is_some_and(|b| body_has_explicit_sync(b)),
        _ => false,
    })
}

/// Returns true if `stmts` references any name in `sync_names` — mirrors
/// `body_accesses_sync_field`/`stmts_reference_any`/`stmt_references_any` in each
/// GPU backend's `device.rs` (same reduced expression-pattern coverage: enough for
/// the assignment/index/field-access shapes real kernel bodies use).
fn body_accesses_sync_field(stmts: &[Stmt], sync_names: &[String]) -> bool {
    if sync_names.is_empty() { return false; }
    stmts.iter().any(|s| stmt_references_any(s, sync_names))
}

fn stmt_references_any(stmt: &Stmt, names: &[String]) -> bool {
    match stmt {
        Stmt::Expr(e)   => expr_references_any(e, names),
        Stmt::Return(r) => r.value.as_ref().is_some_and(|v| expr_references_any(v, names)),
        Stmt::Let(s)    => s.value.as_ref().is_some_and(|v| expr_references_any(v, names)),
        Stmt::While(w)  => w.body.iter().any(|s| stmt_references_any(s, names)),
        Stmt::For(f)    => f.body.iter().any(|s| stmt_references_any(s, names)),
        Stmt::If(i)     => i.branches.iter().any(|(_, b)| b.iter().any(|s| stmt_references_any(s, names)))
                         || i.else_body.as_ref().is_some_and(|b| b.iter().any(|s| stmt_references_any(s, names))),
        _ => false,
    }
}

fn expr_references_any(expr: &Expr, names: &[String]) -> bool {
    match &expr.kind {
        ExprKind::Var(n)         => names.iter().any(|nm| nm == n),
        ExprKind::Index(a, i)    => expr_references_any(a, names) || expr_references_any(i, names),
        ExprKind::Field(e, _)    => expr_references_any(e, names),
        ExprKind::BinOp(_, l, r) => expr_references_any(l, names) || expr_references_any(r, names),
        ExprKind::UnaryOp(_, e)  => expr_references_any(e, names),
        ExprKind::Assign(l, r)   => expr_references_any(l, names) || expr_references_any(r, names),
        ExprKind::Call(f, args)  => expr_references_any(f, names) || args.iter().any(|a| expr_references_any(&a.value, names)),
        _ => false,
    }
}

/// Rewrites `stmts` (a kernel `def`'s body, already confirmed auto-sync-eligible by
/// the caller — see this section's header comment) to splice in explicit
/// `Stmt::Comment("sync")` barrier nodes at the same two points the GPU transpiler
/// backends emit a real barrier at compile time.
fn insert_auto_sync_barriers(stmts: &[Stmt], sync_names: &[String]) -> Vec<Stmt> {
    let split = crate::transpiler::helpers::first_loop_index(stmts);
    let mut out: Vec<Stmt> = stmts[..split].iter().map(|s| rewrite_stmt_auto_sync(s, sync_names)).collect();
    if split < stmts.len() {
        out.push(Stmt::Comment("sync".to_string()));
    }
    out.extend(stmts[split..].iter().map(|s| rewrite_stmt_auto_sync(s, sync_names)));
    out
}

/// Recursively rewrites one statement: `while`/`for` loop bodies get a barrier
/// spliced onto their front when they reference an `'actor` field (rule 2 — see
/// this section's header comment), and `if` branches get recursed into so a loop
/// nested inside one still gets the same treatment. Every other statement kind is
/// cloned unchanged.
fn rewrite_stmt_auto_sync(stmt: &Stmt, sync_names: &[String]) -> Stmt {
    match stmt {
        Stmt::While(w) => {
            let needs_barrier = body_accesses_sync_field(&w.body, sync_names);
            let mut body: Vec<Stmt> = w.body.iter().map(|s| rewrite_stmt_auto_sync(s, sync_names)).collect();
            if needs_barrier {
                body.insert(0, Stmt::Comment("sync".to_string()));
            }
            let mut w2 = w.clone();
            w2.body = body;
            Stmt::While(w2)
        }
        Stmt::For(f) => {
            let needs_barrier = body_accesses_sync_field(&f.body, sync_names);
            let mut body: Vec<Stmt> = f.body.iter().map(|s| rewrite_stmt_auto_sync(s, sync_names)).collect();
            if needs_barrier {
                body.insert(0, Stmt::Comment("sync".to_string()));
            }
            let mut f2 = f.clone();
            f2.body = body;
            Stmt::For(f2)
        }
        Stmt::If(i) => {
            let mut i2 = i.clone();
            i2.branches = i.branches.iter()
                .map(|(c, b)| (c.clone(), b.iter().map(|s| rewrite_stmt_auto_sync(s, sync_names)).collect()))
                .collect();
            i2.else_body = i.else_body.as_ref()
                .map(|b| b.iter().map(|s| rewrite_stmt_auto_sync(s, sync_names)).collect());
            Stmt::If(i2)
        }
        other => other.clone(),
    }
}

// Thread pool with an enlarged stack (64 MB) for the recursive tree-walk interpreter.
static KERNEL_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

fn kernel_pool() -> &'static rayon::ThreadPool {
    KERNEL_POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .stack_size(64 * 1024 * 1024)
            .build()
            .expect("failed to build kernel thread pool")
    })
}

// ─── ThreadValue ─────────────────────────────────────────────────────────────
// A Send+Sync version of Value for passing data across kernel threads.
// Covers every type that can appear as a kernel field or env binding.
// Closures and channels are omitted (not valid kernel data).

#[derive(Clone)]
pub(crate) enum ThreadValue {
    Nil,
    Void,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Uint8(u8),
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    Int128(i128),
    Uint16(u16),
    Uint32(u32),
    Uint64(u64),
    Uint128(u128),
    Float16(half::f16),
    Float32(f32),
    Float64(f64),
    Fixed(i128, crate::fixed::FixedFmt),
    Str(String),
    Array(Vec<ThreadValue>),
    Object { type_name: String, fields: Vec<(String, ThreadValue)> },
    EnumVariant { type_name: String, variant: String, fields: Vec<ThreadValue> },
    Fn(Box<crate::ast::FnDecl>),
}

impl PartialEq for ThreadValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (ThreadValue::Nil,    ThreadValue::Nil)    => true,
            (ThreadValue::Void,   ThreadValue::Void)   => true,
            (ThreadValue::Bool(a),  ThreadValue::Bool(b))  => a == b,
            (ThreadValue::Int(a),   ThreadValue::Int(b))   => a == b,
            (ThreadValue::Uint(a),  ThreadValue::Uint(b))  => a == b,
            (ThreadValue::Uint8(a), ThreadValue::Uint8(b)) => a == b,
            (ThreadValue::Int8(a), ThreadValue::Int8(b)) => a == b,
            (ThreadValue::Int16(a), ThreadValue::Int16(b)) => a == b,
            (ThreadValue::Int32(a), ThreadValue::Int32(b)) => a == b,
            (ThreadValue::Int64(a), ThreadValue::Int64(b)) => a == b,
            (ThreadValue::Int128(a), ThreadValue::Int128(b)) => a == b,
            (ThreadValue::Uint16(a), ThreadValue::Uint16(b)) => a == b,
            (ThreadValue::Uint32(a), ThreadValue::Uint32(b)) => a == b,
            (ThreadValue::Uint64(a), ThreadValue::Uint64(b)) => a == b,
            (ThreadValue::Uint128(a), ThreadValue::Uint128(b)) => a == b,
            (ThreadValue::Float16(a), ThreadValue::Float16(b)) => a == b,
            (ThreadValue::Float32(a), ThreadValue::Float32(b)) => a == b,
            (ThreadValue::Float64(a), ThreadValue::Float64(b)) => a == b,
            (ThreadValue::Fixed(a, fa), ThreadValue::Fixed(b, fb)) => a == b && fa == fb,
            (ThreadValue::Str(a),   ThreadValue::Str(b))   => a == b,
            (ThreadValue::Array(a), ThreadValue::Array(b)) => a == b,
            (ThreadValue::Object { type_name: tn1, fields: f1 },
             ThreadValue::Object { type_name: tn2, fields: f2 }) => tn1 == tn2 && f1 == f2,
            (ThreadValue::EnumVariant { type_name: t1, variant: v1, fields: f1 },
             ThreadValue::EnumVariant { type_name: t2, variant: v2, fields: f2 }) =>
                t1 == t2 && v1 == v2 && f1 == f2,
            // Fn values are never kernel field data — treat as unequal so writes are detected.
            (ThreadValue::Fn(_), ThreadValue::Fn(_)) => false,
            _ => false,
        }
    }
}

pub(crate) fn to_thread_value(v: &Value) -> Option<ThreadValue> {
    match v {
        Value::Nil                => Some(ThreadValue::Nil),
        Value::Void               => Some(ThreadValue::Void),
        Value::Bool(b)            => Some(ThreadValue::Bool(*b)),
        Value::Int(n)             => Some(ThreadValue::Int(*n)),
        Value::Uint(n)            => Some(ThreadValue::Uint(*n)),
        Value::Uint8(n)           => Some(ThreadValue::Uint8(*n)),
        Value::Int8(n)            => Some(ThreadValue::Int8(*n)),
        Value::Int16(n)           => Some(ThreadValue::Int16(*n)),
        Value::Int32(n)           => Some(ThreadValue::Int32(*n)),
        Value::Int64(n)           => Some(ThreadValue::Int64(*n)),
        Value::Int128(n)          => Some(ThreadValue::Int128(*n)),
        Value::Uint16(n)          => Some(ThreadValue::Uint16(*n)),
        Value::Uint32(n)          => Some(ThreadValue::Uint32(*n)),
        Value::Uint64(n)          => Some(ThreadValue::Uint64(*n)),
        Value::Uint128(n)         => Some(ThreadValue::Uint128(*n)),
        Value::Float16(f)         => Some(ThreadValue::Float16(*f)),
        Value::Float32(f)           => Some(ThreadValue::Float32(*f)),
        Value::Float64(f)           => Some(ThreadValue::Float64(*f)),
        Value::Fixed(raw, fmt)    => Some(ThreadValue::Fixed(*raw, *fmt)),
        Value::Str(s)             => Some(ThreadValue::Str(s.clone())),
        Value::Fn { decl, .. }    => Some(ThreadValue::Fn(decl.clone())),
        Value::Array(arr)         => {
            let tvs: Option<Vec<_>> = arr.iter().map(to_thread_value).collect();
            tvs.map(ThreadValue::Array)
        }
        Value::ByteArray(bytes)   => {
            Some(ThreadValue::Array(bytes.iter().map(|&b| ThreadValue::Uint8(b)).collect()))
        }
        Value::IntArray(ints)     => {
            Some(ThreadValue::Array(ints.iter().map(|&n| ThreadValue::Int(n)).collect()))
        }
        Value::FloatArray(floats) => {
            Some(ThreadValue::Array(floats.iter().map(|&f| ThreadValue::Float64(f)).collect()))
        }
        Value::Object(inner)      => {
            let inner = inner.borrow();
            let fields: Option<Vec<_>> = inner.fields.iter()
                .map(|(k, v)| to_thread_value(v).map(|tv| (k.clone(), tv)))
                .collect();
            fields.map(|f| ThreadValue::Object { type_name: inner.type_name.clone(), fields: f })
        }
        Value::EnumVariant { type_name, variant, fields } => {
            let tvs: Option<Vec<_>> = fields.iter().map(to_thread_value).collect();
            tvs.map(|f| ThreadValue::EnumVariant {
                type_name: type_name.clone(),
                variant: variant.clone(),
                fields: f,
            })
        }
        _ => None,
    }
}

pub(crate) fn from_thread_value(v: ThreadValue, captured: &EnvRef) -> Value {
    match v {
        ThreadValue::Nil              => Value::Nil,
        ThreadValue::Void             => Value::Void,
        ThreadValue::Bool(b)          => Value::Bool(b),
        ThreadValue::Int(n)           => Value::Int(n),
        ThreadValue::Uint(n)          => Value::Uint(n),
        ThreadValue::Uint8(n)         => Value::Uint8(n),
        ThreadValue::Int8(n)          => Value::Int8(n),
        ThreadValue::Int16(n)         => Value::Int16(n),
        ThreadValue::Int32(n)         => Value::Int32(n),
        ThreadValue::Int64(n)         => Value::Int64(n),
        ThreadValue::Int128(n)        => Value::Int128(n),
        ThreadValue::Uint16(n)        => Value::Uint16(n),
        ThreadValue::Uint32(n)        => Value::Uint32(n),
        ThreadValue::Uint64(n)        => Value::Uint64(n),
        ThreadValue::Uint128(n)       => Value::Uint128(n),
        ThreadValue::Float16(f)       => Value::Float16(f),
        ThreadValue::Float32(f)         => Value::Float32(f),
        ThreadValue::Float64(f)         => Value::Float64(f),
        ThreadValue::Fixed(raw, fmt)  => Value::Fixed(raw, fmt),
        ThreadValue::Str(s)           => Value::Str(s),
        ThreadValue::Fn(decl)         => Value::Fn { decl: Box::new(*decl), captured: Rc::clone(captured) },
        ThreadValue::Array(arr)       => Value::Array(
            arr.into_iter().map(|tv| from_thread_value(tv, captured)).collect::<Vec<_>>().into()
        ),
        ThreadValue::Object { type_name, fields } => {
            let fields = fields.into_iter()
                .map(|(k, tv)| (k, from_thread_value(tv, captured)))
                .collect();
            Value::Object(Rc::new(RefCell::new(ObjectInner { type_name, fields })))
        }
        ThreadValue::EnumVariant { type_name, variant, fields } => Value::EnumVariant {
            type_name,
            variant,
            fields: fields.into_iter().map(|tv| from_thread_value(tv, captured)).collect(),
        },
    }
}

/// Recover a kernel object's `$`-prefixed const-generic fields (stashed there by
/// `instantiate_kernel_struct` — see its doc comment) and bind them under their
/// real names (`"$W"` → `W`) into a fresh child of `captured`. Returns `captured`
/// itself, unwrapped, when the object carries none (the common non-generic-kernel
/// case) — avoids an env allocation on every launch of an ordinary kernel.
///
/// This is what lets a kernel body do `for k in 0..<W * H` and have `W`/`H`
/// actually resolve: they're real per-instance values (from `Blur<3, 1>(...)`),
/// not just type-level info the interpreter can erase like a regular `<T>`.
fn bind_const_generic_fields(fields: &[(String, Value)], captured: &EnvRef) -> EnvRef {
    let consts: Vec<(&str, &Value)> = fields.iter()
        .filter_map(|(name, val)| name.strip_prefix('$').map(|n| (n, val)))
        .collect();
    if consts.is_empty() {
        return Rc::clone(captured);
    }
    let env = Env::child(Rc::clone(captured));
    for (name, val) in consts {
        env.borrow_mut().define(name, val.clone());
    }
    env
}

// ─── Snapshot helpers ─────────────────────────────────────────────────────────

/// Walk the env chain and snapshot every binding that converts to ThreadValue.
/// Stdlib functions are skipped (NativeFn is not convertible; the fresh interpreter
/// already provides them).
fn snapshot_env(env: &EnvRef) -> Vec<(String, ThreadValue)> {
    let mut out = Vec::new();
    let borrowed = env.borrow();
    for (name, val) in &borrowed.vars {
        if let Some(tv) = to_thread_value(val) {
            out.push((name.clone(), tv));
        }
    }
    if let Some(parent) = &borrowed.parent {
        // Walk parent chain but don't re-export stdlib (parent of global is None).
        out.extend(snapshot_env(parent));
    }
    out
}

/// Counting semaphore bounding how many blocks of a barrier-synchronised kernel are simulated at once.
struct BlockPermits {
    free: Mutex<usize>,
    cv:   std::sync::Condvar,
}

impl BlockPermits {
    fn new(n: usize) -> Self { BlockPermits { free: Mutex::new(n.max(1)), cv: std::sync::Condvar::new() } }
    fn acquire(&self) {
        let mut free = self.free.lock().unwrap();
        while *free == 0 { free = self.cv.wait(free).unwrap(); }
        *free -= 1;
    }
    fn release(&self) {
        *self.free.lock().unwrap() += 1;
        self.cv.notify_one();
    }
}

/// Number of `Value`s a thread-safe snapshot expands to once rebuilt as an interpreter value.
fn thread_value_leaves(v: &ThreadValue) -> usize {
    match v {
        ThreadValue::Array(a) => 1 + a.iter().map(thread_value_leaves).sum::<usize>(),
        ThreadValue::Object { fields, .. } => 1 + fields.iter().map(|(_, f)| thread_value_leaves(f)).sum::<usize>(),
        ThreadValue::EnumVariant { fields, .. } => 1 + fields.iter().map(thread_value_leaves).sum::<usize>(),
        _ => 1,
    }
}

/// Memory budget (bytes) for the blocks of one barrier-synchronised kernel simulated concurrently.
/// Override with `BORING_KERNEL_SIM_MEM_MB`.
fn kernel_sim_budget_bytes() -> usize {
    std::env::var("BORING_KERNEL_SIM_MEM_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024) * 1024 * 1024
}

/// Fixed interpreter cost of one simulated thread besides its fields (fresh global env with the stdlib,
/// kernel AST clones, stack pages touched), measured at ~2 MB with a kernel that has no field data.
const SIM_THREAD_BASE_BYTES: usize = 2 * 1024 * 1024;

/// Empties the given environments on drop so closures stored in them stop keeping them alive.
struct EnvCycleBreaker(Vec<EnvRef>);

impl Drop for EnvCycleBreaker {
    fn drop(&mut self) {
        for env in &self.0 {
            // Take the map out first: dropping values may re-enter these envs through other Rcs.
            let vars = std::mem::take(&mut env.borrow_mut().vars);
            drop(vars);
        }
    }
}

// ─── Per-thread result ────────────────────────────────────────────────────────

struct ThreadResult {
    /// Changed mutable fields. Stored as ThreadValue so it's Send.
    fields: Vec<(String, FieldDelta)>,
}

/// What one thread changed in a mutable field. An array field keeps only the elements that differ from
/// the launch-time value (not a full copy of the array): every thread's result is retained until the
/// merge, so full before/after copies cost threads x array length x element size.
enum FieldDelta {
    Elems(Vec<(usize, ThreadValue)>),
    Whole(ThreadValue),
}

// ─── Core kernel simulation ───────────────────────────────────────────────────

/// Thread/block/grid dimensions for a single kernel launch (`run_kernel_parallel`).
pub(crate) struct LaunchDims {
    pub total_threads: usize,
    pub block_x:       usize,
    pub block_y:       usize,
    pub block_z:       usize,
    pub grid_x:        usize,
    pub grid_y:        usize,
    pub grid_z:        usize,
}

/// Upper bound on a single kernel launch's total thread count. `run_kernel_parallel`
/// allocates a `Vec` sized to hold one result snapshot per thread (`Vec::with_capacity`
/// below), so an unchecked `block * grid` product — user-controlled via `k(block=.., grid=..)`
/// — must be capped before it ever reaches that allocation. Comfortably above any real
/// kernel launch in this codebase's tests while staying far short of exhausting memory.
const MAX_KERNEL_LAUNCH_THREADS: usize = 64 * 1024 * 1024;

/// Multiplies the six block/grid dimensions into a total thread count, checking for
/// `usize` overflow and capping the result at `MAX_KERNEL_LAUNCH_THREADS`. Returns
/// `Err` (not a panic, not a silent wraparound) for either failure — see this
/// module's `MAX_KERNEL_LAUNCH_THREADS` doc comment for why the cap exists.
fn checked_total_threads(
    block_x: usize, block_y: usize, block_z: usize,
    grid_x: usize, grid_y: usize, grid_z: usize,
    line: usize,
) -> Result<usize, Signal> {
    [block_x, block_y, block_z, grid_x, grid_y, grid_z]
        .into_iter()
        .try_fold(1usize, |acc, d| acc.checked_mul(d))
        .filter(|&total| total <= MAX_KERNEL_LAUNCH_THREADS)
        .ok_or_else(|| err(
            format!(
                "kernel launch requests too many threads (block {}x{}x{}, grid {}x{}x{}) — max {} total",
                block_x, block_y, block_z, grid_x, grid_y, grid_z, MAX_KERNEL_LAUNCH_THREADS,
            ),
            line,
        ))
}

fn eval_const_i64(expr: &crate::ast::Expr, consts: &HashMap<String, i64>) -> Option<i64> {
    use crate::ast::{BinOp, ExprKind, UnaryOp};
    match &expr.kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Var(name) => consts.get(name.strip_prefix('$').unwrap_or(name)).copied(),
        ExprKind::UnaryOp(UnaryOp::Neg, inner) => eval_const_i64(inner, consts)?.checked_neg(),
        ExprKind::BinOp(op, l, r) => {
            let lv = eval_const_i64(l, consts)?;
            let rv = eval_const_i64(r, consts)?;
            match op {
                BinOp::Add => lv.checked_add(rv),
                BinOp::Sub => lv.checked_sub(rv),
                BinOp::Mul => lv.checked_mul(rv),
                BinOp::Div if rv != 0 => lv.checked_div(rv),
                BinOp::Rem if rv != 0 => lv.checked_rem(rv),
                _ => None,
            }
        }
        _ => None,
    }
}

fn eval_fixed_array_len_with_consts(ty: &crate::ast::Type, consts: &HashMap<String, i64>) -> Option<usize> {
    match ty.without_mut() {
        crate::ast::Type::ArrayN(_, n) => Some(*n),
        crate::ast::Type::ArrayNExpr(_, expr) => {
            let n = eval_const_i64(&expr.0, consts)?;
            usize::try_from(n).ok()
        }
        other if other.as_labeled_array().is_some() => {
            if let Some(n) = other.labeled_array_len() {
                return usize::try_from(n).ok();
            }
            let (_, axes) = other.as_labeled_array()?;
            let mut product: i64 = 1;
            for axis in axes {
                let expr = &axis.size.as_ref()?.0;
                let n = eval_const_i64(expr, consts)?;
                if n <= 0 { return None; }
                product = product.checked_mul(n)?;
            }
            usize::try_from(product).ok()
        }
        _ => None,
    }
}

/// Run the kernel's anonymous entry point for `dims.total_threads` threads in parallel.
///
/// Returns the final kernel object with all thread writes merged.
fn run_kernel_parallel(
    interp:     &Interpreter,
    decl:       &crate::ast::KernelDecl,
    captured:   &EnvRef,
    kernel_obj: Value,
    entry:      &crate::ast::FnDecl,
    dims:       LaunchDims,
) -> Result<Value, Signal> {
    let LaunchDims { total_threads, block_x, block_y, block_z, grid_x, grid_y, grid_z } = dims;
    // Snapshot the initial field values and the captured env once (before threads).
    let initial_fields: Vec<(String, ThreadValue)> = if let Value::Object(ref obj) = kernel_obj {
        obj.borrow().fields.iter()
            .map(|(name, val)| (name.clone(), to_thread_value(val).unwrap_or(ThreadValue::Nil)))
            .collect()
    } else {
        vec![]
    };

    let mutable_names: Vec<String> = decl.fields.iter()
        .filter(|f| matches!(f.binding, FieldBinding::Mut | FieldBinding::Var))
        .map(|f| f.name.clone())
        .collect();
    let initial_fields = Arc::new(initial_fields);
    let mutable_names   = Arc::new(mutable_names);

    // Arc-wrapped so the `'sync` path's job closures (run on pooled worker
    // threads that outlive this call) can hold cheap, owned, `'static` clones
    // instead of borrowing from this stack frame. The fast path below just
    // derefs through these the same as it would a plain `&T` — no behavior
    // change there.
    let captured_snapshot = Arc::new(snapshot_env(captured));
    let decl_name         = Arc::new(decl.name.clone());
    let decl_fields       = Arc::new(decl.fields.clone());
    let decl_methods      = Arc::new(decl.methods.clone());
    let traits            = Arc::new(interp.traits.clone());
    let enums_map         = Arc::new(interp.enums.clone());
    let aliases           = Arc::new(interp.aliases.clone());
    let gpu_profile       = Arc::new(interp.gpu_profile.clone());

    // `'sync` fields need real cross-thread visibility within a block (one thread
    // reading another's write after a barrier) — see `run_one_kernel_thread`'s doc
    // comment for why that needs a genuinely different execution strategy than the
    // rest of this function's "run every thread independently, merge afterward" model.
    let const_map: HashMap<String, i64> = initial_fields.iter()
        .filter_map(|(k, v)| {
            let name = k.strip_prefix('$')?;
            if let ThreadValue::Int(n) = v { Some((name.to_string(), *n)) } else { None }
        })
        .collect();
    let sync_field_specs: Vec<(String, crate::ast::Type, usize)> = decl_fields.iter()
        .filter_map(|f| match (&f.qual, &f.ty) {
            (GpuQual::Actor, Type::ArrayN(inner, n)) => Some((f.name.clone(), inner.as_ref().clone(), *n)),
            (GpuQual::Actor, Type::ArrayNExpr(inner, _)) => {
                let len = eval_fixed_array_len_with_consts(&f.ty, &const_map)?;
                Some((f.name.clone(), inner.as_ref().clone(), len))
            }
            // An 'actor-qualified `[T, width=16, height=16]` tile field
            // (LinearKernel/MatMulBTHeadsKernel's shared-memory tiles) needs
            // real cross-thread barrier visibility, or each thread silently
            // gets its own independent copy of the tile instead of seeing
            // what its block-mates cooperatively wrote — found via
            // whisper-boring's math_gpu.br migration producing wrong (but not
            // crashing) GEMM results.
            (GpuQual::Actor, ty) if ty.as_labeled_array().is_some() => {
                let (elem, _) = ty.as_labeled_array().unwrap();
                let len = eval_fixed_array_len_with_consts(ty, &const_map)
                    .expect("checker guarantees fixed-shape axes on an 'actor field");
                Some((f.name.clone(), elem.clone(), len))
            }
            _ => None,
        })
        .collect();

    // Auto-barrier mode (see `insert_auto_sync_barriers`'s doc comment): a kernel
    // with at least one `'actor` field and no explicit `sync` statement gets real
    // barriers spliced into its body here, at the same points the 4 GPU transpiler
    // backends (metal/cuda/rocm/wgpu `device.rs`) insert them at compile time — the
    // simulator must place them identically or a kernel correct under `boring run`
    // (which silently ran every thread to completion with no cross-thread ordering
    // at all, prior to this) could still be wrong once actually compiled, and vice
    // versa.
    let sync_field_names: Vec<String> = sync_field_specs.iter().map(|(name, _, _)| name.clone()).collect();
    let entry_body = if !sync_field_names.is_empty() && !body_has_explicit_sync(&entry.body) {
        Arc::new(insert_auto_sync_barriers(&entry.body, &sync_field_names))
    } else {
        Arc::new(entry.body.clone())
    };

    // `.warp.sync()`/`.warp.shuffle_*()` need genuine cross-thread
    // coordination within a block, exactly like a `'actor` field's barrier —
    // so a kernel using them must take the real-OS-thread path below even
    // when it declares no `'actor` field at all.
    let uses_gpu_warp = stmts_use_gpu_warp(&entry.body);

    #[allow(clippy::too_many_arguments)]
    fn run_one_kernel_thread(
        traits: &HashMap<String, TraitDecl>,
        enums_map: &HashMap<String, EnumDecl>,
        aliases: &HashMap<String, Type>,
        gpu_profile: &gpu_profile::GpuProfile,
        captured_snapshot: &[(String, ThreadValue)],
        entry_body: &[Stmt],
        decl_name: &str,
        decl_fields: &[crate::ast::KernelFieldDecl],
        decl_methods: &[FnDecl],
        initial_fields: &[(String, ThreadValue)],
        mutable_names: &[String],
        block_x: usize, block_y: usize, block_z: usize,
        grid_x: usize, grid_y: usize, grid_z: usize,
        block_idx_x: usize, block_idx_y: usize, block_idx_z: usize,
        thread_in_x: usize, thread_in_y: usize, thread_in_z: usize,
        sync_ctx: Option<SyncCtx>,
        warp_ctx: Option<WarpCtx>,
    ) -> Result<ThreadResult, String> {
        // Build a fresh interpreter for this thread.
        let mut ti = Interpreter::new_for_kernel(
            traits.clone(),
            enums_map.clone(),
            aliases.clone(),
            gpu_profile.clone(),
        );
        ti.current_kernel_fields = decl_fields.to_vec();
        ti.kernel_thread = true;
        if let Some((sync_fields, barrier)) = sync_ctx {
            ti.sync_fields = sync_fields.clone();
            ti.kernel_barrier = Some(Arc::clone(barrier));
        }
        // This thread's lane within its warp — always computed (cheap, pure
        // arithmetic), regardless of whether the kernel actually uses
        // `.warp.*` (see `WARP_SIZE`'s doc comment for the linearization
        // formula, matching the one CUDA/ROCm codegen emits device-side).
        let flat_thread_for_lane = thread_in_x + thread_in_y * block_x + thread_in_z * block_x * block_y;
        ti.kernel_thread_flat = flat_thread_for_lane;
        ti.warp_lane = flat_thread_for_lane % WARP_SIZE;
        if let Some((active_lanes, barrier, scratch)) = warp_ctx {
            ti.warp_active_lanes = active_lanes;
            ti.warp_barrier = Some(Arc::clone(barrier));
            ti.warp_scratch = Some(Arc::clone(scratch));
        }

        // Reconstruct the captured env as a child of the fresh global.
        let cap_env = Env::child(Rc::clone(&ti.global));
        for (name, tv) in captured_snapshot {
            let val = from_thread_value(tv.clone(), &cap_env);
            cap_env.borrow_mut().define(name, val);
        }

        // Build the thread env.
        let thread_env = Env::child(Rc::clone(&cap_env));

        // Inject field values (mutable fields are define_mut so the body can write them).
        // `'sync` fields are still bound here too (harmless placeholder — reads/writes
        // to their name are intercepted before ever consulting this binding, see
        // `Interpreter::sync_fields`'s doc comment), so non-kernel code paths that
        // check "is this name bound" keep working unchanged.
        // Each field is materialised ONCE per simulated thread and the resulting `Value` is shared
        // (an `Rc` clone for arrays) between the thread env binding and the `self` object below.
        // Reconstructing it twice doubled the per-thread footprint: a block of 256 live threads
        // each owned two private copies of every field (atlas, texel pool, ...), which is what
        // exhausted memory on the tiled rasteriser test. The copy per thread itself is inherent:
        // `Value` is `Rc`-based, so a field cannot be shared across the OS threads of a block.
        let mut self_fields: Vec<(String, Value)> = Vec::with_capacity(initial_fields.len());
        for (field_decl, (name, tv)) in decl_fields.iter().zip(initial_fields.iter()) {
            let val = from_thread_value(tv.clone(), &thread_env);
            self_fields.push((name.clone(), val.clone()));
            match field_decl.binding {
                FieldBinding::Mut | FieldBinding::Var => {
                    thread_env.borrow_mut().define_mut(name, val);
                    thread_env.borrow_mut().mark_content_mutable(name);
                }
                FieldBinding::Let =>
                    thread_env.borrow_mut().define(name, val),
            }
        }

        // Register a synthetic struct decl for the kernel type under its own name, so
        // `self.helper(...)` (a kernel's own additional `def <method>`) dispatches the
        // same way an ordinary struct's `self.method()` call does (`call_method` in
        // `methods.rs` looks up `self`'s type name in `ti.global` and expects a
        // `Value::Struct`). `ti.global` here is a brand-new per-thread env with no user
        // types registered at all (see `Interpreter::new_for_kernel`) — only the fields
        // `call_method`'s struct-dispatch path actually reads (`methods`, `type_params`,
        // `assoc_type_defs`) need real values; everything else is a harmless default,
        // since a `KernelDecl` has no equivalent for most of `StructDecl`'s other fields.
        let synthetic_decl = crate::ast::StructDecl {
            name: decl_name.to_string(),
            is_pub: false,
            is_view: false,
            is_data: false,
            is_component: false,
            is_resource: false,
            is_game: false,
            is_native: false,
            protocols: vec![],
            fields: vec![],
            inits: vec![],
            methods: decl_methods.to_vec(),
            conversions: vec![],
            type_params: vec![],
            where_clause: vec![],
            setters: vec![],
            type_methods: vec![],
            type_vars: vec![],
            assoc_type_defs: vec![],
            attrs: vec![],
            line: 0,
            col: 0,
        };
        ti.global.borrow_mut().define(decl_name, Value::Struct {
            decl: Box::new(synthetic_decl),
            captured: Rc::clone(&ti.global),
        });

        // Reconstruct the kernel object as `self`.
        let self_obj = Value::Object(Rc::new(RefCell::new(ObjectInner {
            type_name: decl_name.to_string(),
            fields: self_fields,
        })));
        thread_env.borrow_mut().define("self", self_obj);

        // Inject gpu.* builtins.
        let gpu_thread = make_object("GpuThread".into(), vec![
            ("x".into(), Value::Int(thread_in_x as i64)),
            ("y".into(), Value::Int(thread_in_y as i64)),
            ("z".into(), Value::Int(thread_in_z as i64)),
        ]);
        let gpu_block = make_object("GpuBlock".into(), vec![
            ("x".into(), Value::Int(block_idx_x as i64)),
            ("y".into(), Value::Int(block_idx_y as i64)),
            ("z".into(), Value::Int(block_idx_z as i64)),
        ]);
        let gpu_block_dim = make_object("GpuBlockDim".into(), vec![
            ("x".into(), Value::Int(block_x as i64)),
            ("y".into(), Value::Int(block_y as i64)),
            ("z".into(), Value::Int(block_z as i64)),
        ]);
        let gpu_grid_dim = make_object("GpuGridDim".into(), vec![
            ("x".into(), Value::Int(grid_x as i64)),
            ("y".into(), Value::Int(grid_y as i64)),
            ("z".into(), Value::Int(grid_z as i64)),
        ]);
        let gpu_warp = make_object("GpuWarp".into(), vec![
            ("size".into(), Value::Int(WARP_SIZE as i64)),
            ("lane".into(), Value::Int(ti.warp_lane as i64)),
        ]);
        thread_env.borrow_mut().define("gpu", make_object("Gpu".into(), vec![
            ("thread".into(),    gpu_thread),
            ("block".into(),     gpu_block),
            ("blockDim".into(),   gpu_block_dim.clone()),
            ("block_dim".into(),  gpu_block_dim),
            ("gridDim".into(),    gpu_grid_dim.clone()),
            ("grid_dim".into(),   gpu_grid_dim),
            ("warp".into(),      gpu_warp),
        ]));

        // Inject kernel methods.
        for method in decl_methods {
            if !method.name.is_empty() {
                let fn_val = Value::Fn { decl: Box::new(method.clone()), captured: Rc::clone(&thread_env) };
                thread_env.borrow_mut().define(&method.name, fn_val);
            }
        }

        // Break the Rc cycles this thread built (a kernel method `Value::Fn` captures `thread_env` and
        // is itself stored in it; the synthetic struct decl captures `ti.global` the same way). Without
        // this the env, with its private copy of every field, is never freed: every simulated thread
        // leaked its whole footprint, which is what ran `boring run` out of memory on the tiled
        // rasteriser test (thousands of threads x tens of thousands of boxed elements).
        let _cycle_breaker = EnvCycleBreaker(vec![Rc::clone(&ti.global), Rc::clone(&cap_env), Rc::clone(&thread_env)]);

        // Run the entry point.
        let result = ti.exec_block(entry_body, Rc::clone(&thread_env));
        match result {
            Ok(_) | Err(Signal::Return(_)) => {}
            Err(Signal::Error(e)) => return Err(e.message),
            Err(e) => return Err(format!("{:?}", e)),
        }

        // Collect changed mutable fields (never includes `'sync` fields — those
        // aren't in `mutable_names`'s source list in the caller for kernels with
        // sync_ctx... actually they are FieldBinding::Mut too, so this DOES walk
        // them, but their `thread_env` binding was never updated by the body (all
        // real reads/writes went through `sync_ctx` instead), so it never differs
        // from its initial snapshot and never shows up as "changed" here — matching
        // `'sync` fields never escaping the kernel body, same as real hardware.
        let mut changed = Vec::new();
        for name in mutable_names {
            let Some(initial) = initial_fields.iter().find(|(n, _)| n == name).map(|(_, tv)| tv) else { continue };
            if let Some(new_val) = thread_env.borrow().vars.get(name).and_then(to_thread_value) {
                if &new_val == initial { continue; }
                match (initial, new_val) {
                    (ThreadValue::Array(init_arr), ThreadValue::Array(new_arr)) => {
                        let elems: Vec<(usize, ThreadValue)> = init_arr.iter().zip(new_arr)
                            .enumerate()
                            .filter(|(_, (a, b))| a != &b)
                            .map(|(i, (_, b))| (i, b))
                            .collect();
                        changed.push((name.clone(), FieldDelta::Elems(elems)));
                    }
                    (_, new_val) => changed.push((name.clone(), FieldDelta::Whole(new_val))),
                }
            }
        }
        Ok(ThreadResult { fields: changed })
    }

    let thread_results: Vec<Result<ThreadResult, String>> = if sync_field_specs.is_empty() && !uses_gpu_warp {
        // Fast path — no `'sync` fields, every thread is independent. Unchanged
        // from before except block/thread z-indices are now real (previously
        // hardcoded to 0/1); existing kernels never dispatch with block_z/grid_z
        // > 1, so block_idx_z/thread_in_z are still always 0 for them — identical
        // behavior, this only newly matters for kernels that use grid.z/block.z.
        kernel_pool().install(|| {
            (0..total_threads).into_par_iter().map(|thread_idx| {
                let threads_per_block = block_x * block_y * block_z;
                let blocks_per_layer   = grid_x * grid_y;
                let flat_block         = thread_idx / threads_per_block;
                let flat_thread        = thread_idx % threads_per_block;
                let block_idx_x        = flat_block % grid_x;
                let block_idx_y        = (flat_block / grid_x) % grid_y;
                let block_idx_z        = flat_block / blocks_per_layer;
                let thread_in_x        = flat_thread % block_x;
                let thread_in_y        = (flat_thread / block_x) % block_y;
                let thread_in_z        = flat_thread / (block_x * block_y);

                run_one_kernel_thread(
                    &traits, &enums_map, &aliases, &gpu_profile,
                    &captured_snapshot, &entry_body, &decl_name, &decl_fields, &decl_methods,
                    &initial_fields, &mutable_names,
                    block_x, block_y, block_z, grid_x, grid_y, grid_z,
                    block_idx_x, block_idx_y, block_idx_z,
                    thread_in_x, thread_in_y, thread_in_z,
                    None,
                    None,
                )
            })
            .collect::<Vec<_>>()
        })
    } else {
        // `'sync` fields are block-scoped shared memory on real hardware: every
        // thread in the same block must observe writes another thread in that
        // block made before the last barrier. That's incompatible with the fast
        // path's model (every thread runs independently to completion, merged
        // afterward) — no thread would ever see another's write. Rayon's
        // work-stealing pool is also unsafe to block threads-within-a-block on a
        // real `Barrier` over: the pool has a fixed worker count, and if a block
        // has more threads than there are free workers, the workers that did get
        // scheduled can deadlock waiting at the barrier for sibling threads that
        // the pool has no free worker left to even start.
        //
        // So: parallelize across BLOCKS with rayon (blocks are always
        // independent, real hardware never synchronizes across them either), and
        // within each block spawn genuine OS threads via `std::thread::scope` —
        // sized exactly to that block's thread count, so every one of them is
        // actually running concurrently and a shared `Barrier` can't deadlock.
        // Real OS threads also sidestep needing to rearchitect this tree-walking
        // interpreter into a suspend/resume (coroutine) model to support a
        // `sync` statement arbitrarily deep inside nested control flow (e.g.
        // inside a `while` loop, as gpu-module.md's manual-mode example does) —
        // blocking a real thread on `Barrier::wait()` just naturally pauses its
        // Rust call stack wherever it happens to be.
        //
        // A prior version of this path tried a persistent, checked-out/in
        // worker-thread pool (parked on a channel between jobs) specifically to
        // avoid the spawn/destroy cost below. Measured, not assumed: it was
        // SLOWER in every variant tried (~65s and ~52s on a test file this
        // version runs in ~32s) — the channel round-trip to wake a parked
        // worker and collect its result apparently costs more than the thread
        // spawn it was meant to save, at this workload's scale (~100 dispatches
        // of up to a few hundred threads each). Spawn-and-destroy per block, as
        // below, measured faster — don't reintroduce a pool here without a new
        // measurement showing it actually wins.
        let threads_per_block = block_x * block_y * block_z;
        let n_blocks = grid_x * grid_y * grid_z;
        let blocks_per_layer = grid_x * grid_y;

        // Plain `&T` references (Copy) to the shared, per-dispatch-constant data —
        // so the innermost `move` closure (spawned once per thread, many times per
        // block, many blocks) copies a reference each time instead of trying to
        // move the same owned `HashMap`/`Vec` out of its enclosing scope repeatedly.
        let traits_r            = traits.as_ref();
        let enums_map_r         = enums_map.as_ref();
        let aliases_r           = aliases.as_ref();
        let gpu_profile_r       = gpu_profile.as_ref();
        let captured_snapshot_r = captured_snapshot.as_ref();
        let entry_body_r        = entry_body.as_ref();
        let decl_name_r         = decl_name.as_ref();
        let decl_fields_r       = decl_fields.as_ref();
        let decl_methods_r      = decl_methods.as_ref();
        let initial_fields_r    = initial_fields.as_ref();
        let mutable_names_r     = mutable_names.as_ref();

        // Memory bound. Every simulated thread owns a private `Value` copy of every kernel field and of
        // the captured env (`Value` is `Rc`-based so a field can't be shared between OS threads), and a
        // `Value` is ~350 bytes, so a `[uint]` element costs ~350 bytes PER THREAD. All threads of a block
        // are live at once (barriers), and rayon used to run one block per core: the tiled rasteriser test
        // peaked at 5-7 GB. Cap the blocks in flight so that live threads x per-thread footprint stays
        // within `kernel_sim_budget_bytes()`; the copy per live thread itself is inherent.
        let leaves: usize = initial_fields.iter().map(|(_, v)| thread_value_leaves(v)).sum::<usize>()
            + captured_snapshot.iter().map(|(_, v)| thread_value_leaves(v)).sum::<usize>();
        let per_thread = SIM_THREAD_BASE_BYTES + leaves * (std::mem::size_of::<Value>() + std::mem::size_of::<ThreadValue>());
        let permits = BlockPermits::new(kernel_sim_budget_bytes() / (per_thread * threads_per_block.max(1)));
        let permits = &permits;

        kernel_pool().install(|| {
            (0..n_blocks).into_par_iter().map(|block_idx| {
                permits.acquire();
                struct Release<'a>(&'a BlockPermits);
                impl Drop for Release<'_> { fn drop(&mut self) { self.0.release(); } }
                let _release = Release(permits);
                let block_idx_x = block_idx % grid_x;
                let block_idx_y = (block_idx / grid_x) % grid_y;
                let block_idx_z = block_idx / blocks_per_layer;

                let sync_fields: SyncFieldsMap = sync_field_specs.iter()
                    .map(|(name, elem_ty, n)| {
                        let zero = to_thread_value(&zero_value(elem_ty)).unwrap_or(ThreadValue::Nil);
                        (name.clone(), Arc::new(Mutex::new(vec![zero; *n])))
                    })
                    .collect();
                let barrier = Arc::new(Barrier::new(threads_per_block.max(1)));

                // One warp-group per `WARP_SIZE`-sized (or smaller, for the
                // block's last partial warp) slice of this block's threads —
                // built unconditionally whenever this (real-OS-thread) path
                // runs, even for kernels that only need it for `'actor`
                // fields, since it's cheap relative to the thread spawns below.
                let n_warp_groups = threads_per_block.div_ceil(WARP_SIZE).max(1);
                let warp_groups: Vec<WarpGroup> = (0..n_warp_groups).map(|w| {
                    let active = threads_per_block.saturating_sub(w * WARP_SIZE).min(WARP_SIZE);
                    (
                        Arc::new(Barrier::new(active.max(1))),
                        Arc::new(Mutex::new(vec![ThreadValue::Nil; WARP_SIZE])),
                    )
                }).collect();

                std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..threads_per_block).map(|flat_thread| {
                        let thread_in_x = flat_thread % block_x;
                        let thread_in_y = (flat_thread / block_x) % block_y;
                        let thread_in_z = flat_thread / (block_x * block_y);
                        let sync_fields = &sync_fields;
                        let barrier = &barrier;
                        let warp_id = flat_thread / WARP_SIZE;
                        let (warp_barrier, warp_scratch) = &warp_groups[warp_id];
                        let warp_active = threads_per_block.saturating_sub(warp_id * WARP_SIZE).min(WARP_SIZE);
                        // Enlarged (but not `kernel_pool()`-sized) stack — this
                        // tree-walking interpreter's recursion can blow the
                        // OS-default stack size (see that pool's own doc
                        // comment), and a stack overflow deep inside a thread
                        // that's mid-recursion while holding a `'sync` field's
                        // Mutex (or waiting at the Barrier) hangs every other
                        // thread in the block rather than failing loudly. 64 MB
                        // — shrinking to 8 MB was tried on the theory that a
                        // smaller reservation would speed up repeated
                        // spawn/destroy cycles, but a controlled back-to-back
                        // comparison (3 runs each) showed no measurable
                        // difference (64 MB: 40.0/46.4/45.4s; 8 MB:
                        // 41.9/45.7/44.4s — ranges overlap entirely), so it
                        // was reverted to 64 MB.
                        std::thread::Builder::new()
                            .stack_size(64 * 1024 * 1024)
                            .spawn_scoped(scope, move || {
                                run_one_kernel_thread(
                                    traits_r, enums_map_r, aliases_r, gpu_profile_r,
                                    captured_snapshot_r, entry_body_r, decl_name_r, decl_fields_r, decl_methods_r,
                                    initial_fields_r, mutable_names_r,
                                    block_x, block_y, block_z, grid_x, grid_y, grid_z,
                                    block_idx_x, block_idx_y, block_idx_z,
                                    thread_in_x, thread_in_y, thread_in_z,
                                    Some((sync_fields, barrier)),
                                    Some((warp_active, warp_barrier, warp_scratch)),
                                )
                            })
                            .expect("failed to spawn kernel simulation thread")
                    }).collect();
                    handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("kernel thread panicked".to_string()))).collect::<Vec<_>>()
                })
            })
            .flatten()
            .collect::<Vec<_>>()
        })
    }; // thread_results

    // Check for any thread errors.
    let mut all_results = Vec::with_capacity(total_threads);
    for r in thread_results {
        match r {
            Ok(tr) => all_results.push(tr),
            Err(msg) => return Err(err(msg, 0)),
        }
    }

    // Merge results back into kernel_obj using element-wise merge for arrays.
    if let Value::Object(ref obj) = kernel_obj {
        for name in mutable_names.iter() {
            let base_tv = initial_fields.iter()
                .find(|(n, _)| n == name)
                .map(|(_, tv)| tv.clone())
                .unwrap_or(ThreadValue::Nil);

            let merged_tv = match &base_tv {
                ThreadValue::Array(base_arr) => {
                    // Element-wise merge: for each element, take the first thread write that
                    // differs from the base value. GPU contract guarantees non-overlapping
                    // writes, so at most one thread changes each index.
                    let mut merged = base_arr.clone();
                    for tr in &all_results {
                        for (f_name, delta) in &tr.fields {
                            if f_name != name { continue; }
                            if let FieldDelta::Elems(elems) = delta {
                                for (i, new_elem) in elems {
                                    if let Some(slot) = merged.get_mut(*i) {
                                        *slot = new_elem.clone();
                                    }
                                }
                            }
                        }
                    }
                    ThreadValue::Array(merged)
                }
                _ => {
                    // Scalar: last write wins (matches sequential semantics).
                    let mut last = base_tv;
                    for tr in &all_results {
                        for (f_name, delta) in &tr.fields {
                            if f_name == name {
                                if let FieldDelta::Whole(f_new) = delta { last = f_new.clone(); }
                            }
                        }
                    }
                    last
                }
            };

            // Write merged value back into the shared kernel object.
            let val = from_thread_value(merged_tv, &Rc::new(RefCell::new(Env {
                parent: None,
                vars: Default::default(),
                mutable: Default::default(),
                owned_collections: Default::default(),
                task_safe_vars: Default::default(),
                owned_vars: Default::default(),
                shared_bindings: Default::default(),
                actor_bindings: Default::default(),
                lazy_vars: Default::default(),
                content_mutable: Default::default(),
                declared_types: Default::default(),
            })));
            let mut o = obj.borrow_mut();
            if let Some(entry) = o.fields.iter_mut().find(|(n, _)| n == name) {
                entry.1 = val;
            }
        }
    }

    Ok(kernel_obj)
}

// ─── Interpreter impl ─────────────────────────────────────────────────────────

fn tensor_value_as_f32(value: &Value, element: crate::checker::tensor::TensorElement, role: &str, line: usize) -> Result<f32, Signal> {
    match (element, value) {
        (crate::checker::tensor::TensorElement::Float16, Value::Float16(value)) => Ok(value.to_f32()),
        (crate::checker::tensor::TensorElement::Float32, Value::Float32(value)) => Ok(*value),
        _ => Err(err(format!("tensor {role} contains a value with the wrong floating-point type"), line)),
    }
}

fn tensor_value_from_f32(value: f32, element: crate::checker::tensor::TensorElement) -> Value {
    match element {
        crate::checker::tensor::TensorElement::Float16 => Value::Float16(half::f16::from_f32(value)),
        crate::checker::tensor::TensorElement::Float32 => Value::Float32(value),
    }
}

fn tensor_element_from_type(ty: &Type) -> Option<crate::checker::tensor::TensorElement> {
    match ty.without_mut() {
        Type::Qualified(inner, _) | Type::Array(inner) | Type::LabeledArray(inner, _) => {
            tensor_element_from_type(inner)
        }
        ty => crate::checker::tensor::TensorElement::from_type(ty),
    }
}


fn eval_quantized_weight_f32(
    bytes: &[u8],
    quantized_format: &str,
    geometry: crate::tensor_formats::QuantizedLinearGeometry,
    base_byte_offset: usize,
    flat: usize,
) -> f32 {
    let f16_to_f32 = |bits: u16| half::f16::from_bits(bits).to_f32();
    let block = flat / geometry.block_elements;
    let offset = base_byte_offset + if matches!(quantized_format, "f16" | "bf16") {
        flat * 2
    } else {
        block * geometry.block_bytes
    };
    let scale_offset = offset + geometry.scale_offset;
    let bits = u16::from_le_bytes([bytes[scale_offset], bytes[scale_offset + 1]]);
    let mut scale = f16_to_f32(bits);
    let mut minimum = 0.0f32;
    let quantized = match quantized_format {
        "f16" => 1.0f32,
        "bf16" => {
            scale = f32::from_bits((bits as u32) << 16);
            1.0f32
        }
        "q4_1" | "q5_1" => {
            let five = quantized_format == "q5_1";
            let position = flat % 32;
            let qs_offset = if five { 8 } else { 4 };
            let byte = bytes[offset + qs_offset + position % 16];
            let nibble = if position < 16 { byte & 0x0f } else { byte >> 4 } as u32;
            let high = if five {
                let high_bits = u32::from_le_bytes([bytes[offset + 4], bytes[offset + 5], bytes[offset + 6], bytes[offset + 7]]);
                (high_bits >> position) & 1
            } else { 0 };
            minimum = -f16_to_f32(u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]));
            (nibble | high << 4) as f32
        }
        "q8_0" => (bytes[offset + 2 + flat % 32] as i8) as f32,
        "q5_0" => {
            let position = flat % 32;
            let low = bytes[offset + 6 + position % 16];
            let nibble = if position < 16 { low & 0x0f } else { low >> 4 };
            let high_bits = u32::from_le_bytes([bytes[offset + 2], bytes[offset + 3], bytes[offset + 4], bytes[offset + 5]]);
            let high = (high_bits >> position) & 1;
            ((nibble as u32 | high << 4) as i32 - 16) as f32
        }
        "q4_0" => {
            let position = flat % 32;
            let byte = bytes[offset + 2 + position % 16];
            let nibble = if position < 16 { byte & 0x0f } else { byte >> 4 };
            (nibble as i32 - 8) as f32
        }
        "iq4_nl" => {
            const CODEBOOK: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
            let position = flat % 32;
            let byte = bytes[offset + 2 + position % 16];
            let nibble = if position < 16 { byte & 0x0f } else { byte >> 4 };
            CODEBOOK[nibble as usize] as f32
        }
        "q6_k" => {
            let position = flat % 256;
            let iteration = position / 128;
            let within = position % 128;
            let group = within / 32;
            let lane = within % 32;
            let half = lane / 16;
            let ql_base = offset + iteration * 64;
            let qh_base = offset + 128 + iteration * 32;
            let scale_base = offset + 192 + iteration * 8;
            let low0 = bytes[ql_base + lane];
            let low32 = bytes[ql_base + lane + 32];
            let nibble = match group { 0 => low0 & 0x0f, 1 => low32 & 0x0f, 2 => low0 >> 4, _ => low32 >> 4 };
            let high_byte = bytes[qh_base + lane];
            let high = (high_byte >> (group * 2)) & 3;
            let scale_byte = bytes[scale_base + half + group * 2] as i8;
            let q = (nibble | high << 4) as i32 - 32;
            scale_byte as f32 * q as f32
        }
        "q3_k" => {
            let position = flat % 256;
            let outer = position / 128;
            let remainder = position % 128;
            let group = remainder / 32;
            let within32 = remainder % 32;
            let sub = within32 / 16;
            let lane = within32 % 16;
            let scale_index = outer * 8 + group * 2 + sub;
            let scale_word = scale_index / 4;
            let scale_lane = scale_index % 4;
            let base = bytes[offset + 96 + (scale_word % 2) * 4 + scale_lane];
            let low = if scale_word < 2 { base & 15 } else { base >> 4 };
            let high = (bytes[offset + 104 + scale_lane] >> (scale_word * 2)) & 3;
            let sub_scale = (low | high << 4) as i32 - 32;
            let packed = bytes[offset + 32 + outer * 32 + sub * 16 + lane];
            let q = (packed >> (group * 2)) & 3;
            let high_mask = bytes[offset + sub * 16 + lane] & (1 << (outer * 4 + group));
            let high_offset = if high_mask == 0 { 4 } else { 0 };
            (sub_scale * (q as i32 - high_offset)) as f32
        }
        "q2_k" => {
            let position = flat % 256;
            let outer = position / 128;
            let remainder = position % 128;
            let group = remainder / 32;
            let within32 = remainder % 32;
            let sub = within32 / 16;
            let lane = within32 % 16;
            let scale_byte = bytes[offset + outer * 8 + group * 2 + sub];
            let packed = bytes[offset + 16 + outer * 32 + sub * 16 + lane];
            let q = (packed >> (group * 2)) & 3;
            let min_bits = u16::from_le_bytes([bytes[offset + 82], bytes[offset + 83]]);
            minimum = f16_to_f32(min_bits) * (scale_byte >> 4) as f32;
            (scale_byte & 15) as f32 * q as f32
        }
        _ => {
            let position = flat % 256;
            let chunk = position / 64;
            let within = position % 64;
            let half = within / 32;
            let lane = within % 32;
            let subblock = chunk * 2 + half;
            let scales = offset + 4;
            let scale6 = if subblock < 4 {
                bytes[scales + subblock] & 63
            } else {
                (bytes[scales + subblock + 4] & 15) | ((bytes[scales + subblock - 4] >> 6) << 4)
            };
            let min6 = if subblock < 4 {
                bytes[scales + subblock + 4] & 63
            } else {
                (bytes[scales + subblock + 4] >> 4) | ((bytes[scales + subblock] >> 6) << 4)
            };
            let nibble = if quantized_format == "q5_k" {
                let packed = bytes[offset + 48 + chunk * 32 + lane];
                let low = if half == 0 { packed & 15 } else { packed >> 4 };
                let high = (bytes[offset + 16 + lane] >> (chunk * 2 + half)) & 1;
                low | high << 4
            } else {
                let packed = bytes[offset + 16 + chunk * 32 + lane];
                if half == 0 { packed & 15 } else { packed >> 4 }
            };
            let min_bits = u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]);
            minimum = f16_to_f32(min_bits) * min6 as f32;
            scale6 as f32 * nibble as f32
        }
    };
    quantized * scale - minimum
}

impl Interpreter {
    pub(crate) fn eval_gpu_tensor_method(&mut self, method: &str, args: &[Arg], env: EnvRef, line: usize) -> Eval {
        if self.current_kernel_fields.is_empty() {
            return self.eval_gpu_tensor_host_method(method, args, env, line);
        }
        let call = Expr {
            kind: ExprKind::MethodCall(
                Box::new(Expr {
                    kind: ExprKind::Field(
                        Box::new(Expr { kind: ExprKind::Var("gpu".into()), line, col: 0, len: 3 }),
                        "tensor".into(),
                    ),
                    line, col: 0, len: 10,
                }),
                method.into(), args.to_vec(),
            ),
            line, col: 0, len: 1,
        };
        let operation = crate::checker::tensor::resolve_fields(&call, &self.current_kernel_fields)
            .map_err(|e| err(e.message, line))?;
        let values = self.eval_args(args, Rc::clone(&env))?;
        if self.kernel_thread_flat != 0 { return Ok(Value::Void); }
        let array = |index: usize| match &values[index] {
            Value::Array(values) => Ok(values.clone()),
            // A packed `[float]` tensor operand (`Value::FloatArray`, see its doc
            // comment) must inflate here rather than error: this is the central
            // "correctness reference" tensor math path, and large float arrays
            // are exactly what gets packed.
            Value::FloatArray(floats) => match Value::inflate_float_array(floats) {
                Value::Array(v) => Ok(v),
                _ => unreachable!(),
            },
            other => Err(err(format!("tensor operand must be an array, got {}", other.type_name()), line)),
        };
        let a = array(0)?;
        let b = array(1)?;
        let mut c = Value::rc_vec_into_owned(array(2)?);
        let named_int = |label: &str| -> Result<usize, Signal> {
            let index = args.iter().position(|arg| arg.label.as_deref() == Some(label))
                .ok_or_else(|| err(format!("missing tensor argument `{label}`"), line))?;
            let value = match &values[index] {
                Value::Labeled { value, .. } => value.as_ref(),
                value => value,
            };
            match value {
                Value::Int(value) if *value >= 0 => Ok(*value as usize),
                Value::Uint(value) => usize::try_from(*value).map_err(|_| err("tensor origin is too large", line)),
                _ => Err(err(format!("tensor argument `{label}` must be a non-negative integer"), line)),
            }
        };
        let row_origin = named_int("row")?;
        let col_origin = named_int("col")?;
        for row in row_origin..row_origin.saturating_add(operation.rows).min(operation.m) {
            for col in col_origin..col_origin.saturating_add(operation.cols).min(operation.n) {
                let mut sum = if operation.accumulate {
                    tensor_value_as_f32(c.get(row * operation.n + col)
                        .ok_or_else(|| err("tensor destination is too short", line))?, operation.element, "destination", line)?
                } else { 0.0 };
                for k in 0..operation.k {
                    let left = tensor_value_as_f32(a.get(row * operation.k + k)
                        .ok_or_else(|| err("tensor left operand is too short", line))?, operation.element, "left operand", line)?;
                    let right_index = if operation.transpose_b {
                        col * operation.k + k
                    } else {
                        k * operation.n + col
                    };
                    let right = tensor_value_as_f32(b.get(right_index)
                        .ok_or_else(|| err("tensor right operand is too short", line))?, operation.element, "right operand", line)?;
                    sum = left.mul_add(right, sum);
                }
                c[row * operation.n + col] = tensor_value_from_f32(sum, operation.element);
            }
        }
        env.borrow_mut().force_set(&operation.operands[2], Value::Array(c.into()));
        Ok(Value::Void)
    }

    fn eval_gpu_tensor_host_method(&mut self, method: &str, args: &[Arg], env: EnvRef, line: usize) -> Eval {
        let operand_count = args.iter().position(|arg| arg.label.is_some()).unwrap_or(args.len());
        let has_mnk = ["m", "n", "k"].iter().all(|label| {
            args[operand_count..].iter().any(|arg| arg.label.as_deref() == Some(*label))
        });
        let dynamic_moe = method == "moe_linear"
            && operand_count == 4
            && has_mnk
            && args[operand_count..].iter().any(|arg| arg.label.as_deref() == Some("count"));
        let dynamic_tensor = has_mnk && match method {
            "linear" => matches!(operand_count, 3 | 4),
            "matmul" | "mma" => operand_count == 3,
            "moe_linear" => operand_count == 4 && dynamic_moe,
            _ => false,
        };
        if dynamic_tensor {
            let output_index = operand_count - 1;
            let bias_index = (method == "linear" && operand_count == 4).then_some(2usize);
            let ExprKind::Var(left_name) = &args[0].value.kind else {
                return Err(err("tensor left operand must be a direct variable", line));
            };
            let left_type = env.borrow().get_declared_type(left_name)
                .ok_or_else(|| err("dynamic tensor operands require explicit array types", line))?;
            let element = tensor_element_from_type(&left_type)
                .ok_or_else(|| err("dynamic tensor operands require floating-point arrays", line))?;
            let values = self.eval_args(args, Rc::clone(&env))?;
            let array = |index: usize| match &values[index] {
                Value::Array(values) => Ok(values.clone()),
                Value::FloatArray(floats) => match Value::inflate_float_array(floats) {
                    Value::Array(v) => Ok(v),
                    _ => unreachable!(),
                },
                other => Err(err(format!("tensor operand must be an array, got {}", other.type_name()), line)),
            };
            let labeled_int = |label: &str, require_positive: bool| -> Result<Option<usize>, Signal> {
                let Some(index) = args[operand_count..].iter().position(|arg| arg.label.as_deref() == Some(label))
                    .map(|index| index + operand_count) else {
                        return Ok(None);
                    };
                let value = match &values[index] {
                    Value::Labeled { value, .. } => value.as_ref(),
                    value => value,
                };
                match value {
                    Value::Int(v) if *v > 0 || (!require_positive && *v >= 0) => Ok(Some(usize::try_from(*v)
                        .map_err(|_| err(format!("tensor argument `{label}` is too large"), line))?)),
                    Value::Uint(v) if *v > 0 || !require_positive => Ok(Some(usize::try_from(*v)
                        .map_err(|_| err(format!("tensor argument `{label}` is too large"), line))?)),
                    _ => Err(err(format!(
                        "tensor {} `{label}` must be a {} integer",
                        if require_positive { "dimension" } else { "argument" },
                        if require_positive { "positive" } else { "non-negative" },
                    ), line)),
                }
            };
            let dimension = |label: &str| -> Result<usize, Signal> {
                labeled_int(label, true)?.ok_or_else(|| err(format!("missing tensor argument `{label}`"), line))
            };
            let (m, n, k) = (dimension("m")?, dimension("n")?, dimension("k")?);
            let count = if dynamic_moe { Some(dimension("count")?) } else { None };
            let has_byte_offset = args[operand_count..].iter().any(|arg| arg.label.as_deref() == Some("byte_offset"));
            let byte_offset = labeled_int("byte_offset", false)?.unwrap_or(0);
            let format = args[operand_count..].iter().position(|arg| arg.label.as_deref() == Some("format"))
                .map(|index| match &values[index + operand_count] {
                    Value::Labeled { value, .. } => value.as_ref(),
                    value => value,
                });
            let quantized_format = match format {
                None => None,
                Some(Value::Str(value)) if crate::tensor_formats::quantized_linear_geometry(value).is_some() => Some(value.as_str()),
                Some(_) => return Err(err(
                    format!("unsupported quantized tensor linear format; expected one of: {}", crate::tensor_formats::SUPPORTED_QUANTIZED_LINEAR_FORMATS),
                    line,
                )),
            };
            let left_len = m.checked_mul(k).ok_or_else(|| err("tensor dimensions overflow", line))?;
            let weight_elements = n.checked_mul(k).ok_or_else(|| err("tensor dimensions overflow", line))?;
            let quantized_geometry = quantized_format.and_then(crate::tensor_formats::quantized_linear_geometry);
            let block_elements = quantized_geometry.map_or(32, |geometry| geometry.block_elements);
            if quantized_format.is_some() && k % block_elements != 0 {
                return Err(err(format!("quantized tensor dimension k must be a multiple of {block_elements}"), line));
            }
            let block_bytes = quantized_geometry.map_or(0, |geometry| geometry.block_bytes);
            let a = array(0)?;
            let weight_is_f16 = quantized_format == Some("f16") && matches!(&values[1], Value::Array(_));
            let b_elem = if weight_is_f16 { crate::checker::tensor::TensorElement::Float16 } else { element };
            let elem_bytes = if weight_is_f16 || element == crate::checker::tensor::TensorElement::Float16 { 2 } else { 4 };
            let (b, packed) = if quantized_format.is_some() && !weight_is_f16 {
                match &values[1] {
                    Value::ByteArray(bytes) => (None, Some(bytes.clone())),
                    _ => return Err(err("quantized tensor weights must be a uint8 array", line)),
                }
            } else {
                (Some(array(1)?), None)
            };
            if (quantized_format.is_none() || weight_is_f16) && byte_offset % elem_bytes != 0 {
                return Err(err(format!("tensor byte_offset must be a multiple of {elem_bytes}"), line));
            }
            let weight_len = if quantized_format.is_some() && !weight_is_f16 {
                (weight_elements / block_elements).checked_mul(block_bytes)
                    .ok_or_else(|| err("quantized tensor weight length overflows", line))?
            } else {
                weight_elements
            };
            let offset_units = if quantized_format.is_some() && !weight_is_f16 { byte_offset } else { byte_offset / elem_bytes };
            let output_len = count.unwrap_or(m).checked_mul(n).ok_or_else(|| err("tensor dimensions overflow", line))?;
            let bias = bias_index.map(array).transpose()?;
            let mut c = Value::rc_vec_into_owned(array(output_index)?);
            let actual_weight_len = packed.as_ref().map_or_else(|| b.as_ref().unwrap().len(), |bytes| bytes.len());
            if a.len() != left_len {
                return Err(err("tensor left operand length mismatch", line));
            }
            let weight_ok = if has_byte_offset || dynamic_moe {
                offset_units.checked_add(weight_len).is_some_and(|needed| needed <= actual_weight_len)
            } else {
                actual_weight_len == weight_len
            };
            if !weight_ok {
                return Err(err(if quantized_format.is_some() && !weight_is_f16 {
                    "quantized tensor weight length mismatch"
                } else {
                    "tensor weight length mismatch"
                }, line));
            }
            if bias.as_ref().is_some_and(|bias| bias.len() != n) {
                return Err(err("tensor bias length mismatch", line));
            }
            if c.len() != output_len {
                return Err(err("tensor destination length mismatch", line));
            }
            if let Some(count) = count {
                if count % m != 0 {
                    return Err(err("moe_linear count must be a multiple of m", line));
                }
                let ids = array(2)?;
                if ids.len() != count {
                    return Err(err("moe_linear expert ids length mismatch", line));
                }
                let group_size = count / m;
                let expert_bytes = weight_len * if packed.is_some() { 1 } else { elem_bytes };
                for slot in 0..count {
                    let expert = match &ids[slot] {
                        Value::Int(v) => *v,
                        Value::Int32(v) => *v as i64,
                        Value::Int64(v) => *v,
                        other => return Err(err(format!("moe_linear expert id must be an integer, got {}", other.type_name()), line)),
                    };
                    if expert < 0 {
                        for col in 0..n {
                            c[slot * n + col] = tensor_value_from_f32(0.0, element);
                        }
                        continue;
                    }
                    let row = slot / group_size;
                    let expert_byte_base = byte_offset + (expert as usize) * expert_bytes;
                    let expert_elem_base = offset_units + (expert as usize) * weight_elements;
                    for col in 0..n {
                        let mut sum = 0.0f32;
                        for inner in 0..k {
                            let left = tensor_value_as_f32(&a[row * k + inner], element, "left operand", line)?;
                            let right = if let Some(bytes) = packed.as_ref() {
                                eval_quantized_weight_f32(bytes, quantized_format.unwrap(), quantized_geometry.unwrap(), expert_byte_base, col * k + inner)
                            } else {
                                tensor_value_as_f32(b.as_ref().unwrap().get(expert_elem_base + col * k + inner)
                                    .ok_or_else(|| err("moe_linear expert weight out of bounds", line))?, b_elem, "weight", line)?
                            };
                            sum = left.mul_add(right, sum);
                        }
                        c[slot * n + col] = tensor_value_from_f32(sum, element);
                    }
                }
            } else {
                for row in 0..m {
                    for col in 0..n {
                        let mut sum = if let Some(bias) = bias.as_ref() {
                            tensor_value_as_f32(&bias[col], element, "bias", line)?
                        } else if method == "mma" {
                            tensor_value_as_f32(&c[row * n + col], element, "destination", line)?
                        } else {
                            0.0f32
                        };
                        for inner in 0..k {
                            let left = tensor_value_as_f32(&a[row * k + inner], element, "left operand", line)?;
                            let right = if let Some(bytes) = packed.as_ref() {
                                eval_quantized_weight_f32(bytes, quantized_format.unwrap(), quantized_geometry.unwrap(), byte_offset, col * k + inner)
                            } else {
                                let right_index = offset_units + if method == "linear" {
                                    col * k + inner
                                } else {
                                    inner * n + col
                                };
                                tensor_value_as_f32(&b.as_ref().unwrap()[right_index], b_elem, "weight", line)?
                            };
                            sum = left.mul_add(right, sum);
                        }
                        c[row * n + col] = tensor_value_from_f32(sum, element);
                    }
                }
            }
            let ExprKind::Var(output) = &args[output_index].value.kind else {
                return Err(err("tensor destination must be a direct variable", line));
            };
            env.borrow_mut().force_set(output, Value::Array(c.into()));
            return Ok(Value::Void);
        }
        if args.len() != 3 {
            return Err(err("kernel.tensors.matmul, mma, and linear expect three operands", line));
        }
        let mut names = Vec::with_capacity(3);
        let mut types = Vec::with_capacity(3);
        for arg in args {
            let ExprKind::Var(name) = &arg.value.kind else {
                return Err(err("host tensor operands must be direct variables", line));
            };
            let ty = env.borrow().get_declared_type(name)
                .ok_or_else(|| err("host tensor operands require explicit labeled-array types", line))?;
            names.push(name.clone());
            types.push(ty);
        }
        let call = Expr {
            kind: ExprKind::MethodCall(
                Box::new(Expr {
                    kind: ExprKind::Field(
                        Box::new(Expr { kind: ExprKind::Var("gpu".into()), line, col: 0, len: 3 }),
                        "tensor".into(),
                    ),
                    line, col: 0, len: 10,
                }),
                method.into(), args.to_vec(),
            ),
            line, col: 0, len: 1,
        };
        let refs = std::array::from_fn(|i| (names[i].as_str(), &types[i], i == 2));
        let operation = crate::checker::tensor::resolve_host_types(method, refs, &call)
            .map_err(|e| err(e.message, line))?;
        let values = self.eval_args(args, Rc::clone(&env))?;
        let array = |index: usize| match &values[index] {
            Value::Array(values) => Ok(values.clone()),
            Value::FloatArray(floats) => match Value::inflate_float_array(floats) {
                Value::Array(v) => Ok(v),
                _ => unreachable!(),
            },
            other => Err(err(format!("tensor operand must be an array, got {}", other.type_name()), line)),
        };
        let a = array(0)?;
        let b = array(1)?;
        let mut c = Value::rc_vec_into_owned(array(2)?);
        if a.len() != operation.m * operation.k
            || b.len() != operation.k * operation.n
            || c.len() != operation.m * operation.n
        {
            return Err(err("tensor operand storage length does not match its declared shape", line));
        }
        for row in 0..operation.m {
            for col in 0..operation.n {
                let mut sum = if operation.accumulate {
                    tensor_value_as_f32(&c[row * operation.n + col], operation.element, "destination", line)?
                } else { 0.0 };
                for k in 0..operation.k {
                    let left = tensor_value_as_f32(&a[row * operation.k + k], operation.element, "left operand", line)?;
                    let right_index = if operation.transpose_b {
                        col * operation.k + k
                    } else {
                        k * operation.n + col
                    };
                    let right = tensor_value_as_f32(&b[right_index], operation.element, "right operand", line)?;
                    sum = left.mul_add(right, sum);
                }
                c[row * operation.n + col] = tensor_value_from_f32(sum, operation.element);
            }
        }
        env.borrow_mut().force_set(&operation.operands[2], Value::Array(c.into()));
        Ok(Value::Void)
    }

    /// `.warp.sync()` / `.warp.shuffle_down/up/xor/shuffle(...)` — intercepted
    /// syntactically in `eval_expr_method_call` before generic method dispatch (the
    /// receiver `.warp` is never a real bound value, only `.warp.size`/`.lane`
    /// are, via the `GpuWarp` object `run_one_kernel_thread` injects).
    pub(crate) fn eval_gpu_warp_method(&mut self, method: &str, args: &[Arg], env: EnvRef, line: usize) -> Eval {
        match method {
            "sync" => {
                if let Some(barrier) = &self.warp_barrier {
                    barrier.wait();
                }
                Ok(Value::Void)
            }
            "shuffle_down" | "shuffleDown" | "shuffle_up" | "shuffleUp" | "shuffle_xor" | "shuffleXor" | "shuffle" => {
                if args.len() != 2 {
                    return Err(err(format!(".warp.{} expects 2 arguments", method), line));
                }
                let v = self.eval_expr(&args[0].value, Rc::clone(&env))?;
                let other = self.eval_expr(&args[1].value, Rc::clone(&env))?;
                let operand = match other {
                    Value::Int(n) => n,
                    Value::Uint(n) => n as i64,
                    _ => return Err(err(
                        format!(".warp.{}'s second argument must be an integer", method), line,
                    )),
                };
                let lane = self.warp_lane as i64;
                let target_lane: i64 = match method {
                    "shuffle_down" | "shuffleDown" => lane + operand,
                    "shuffle_up" | "shuffleUp"     => lane - operand,
                    "shuffle_xor" | "shuffleXor"   => lane ^ operand,
                    "shuffle"      => operand,
                    _ => unreachable!(),
                };
                let (barrier, scratch) = match (&self.warp_barrier, &self.warp_scratch) {
                    (Some(b), Some(s)) => (Arc::clone(b), Arc::clone(s)),
                    // Not running under a warp-synchronized kernel dispatch — shouldn't
                    // happen (`stmts_use_gpu_warp` forces that path for any kernel that
                    // reaches this call), but degrade to "read your own value" rather
                    // than panicking if it ever does.
                    _ => return Ok(v),
                };
                let tv = to_thread_value(&v).ok_or_else(|| err(
                    format!(".warp.{}'s value argument isn't a shareable kernel type", method), line,
                ))?;
                {
                    let mut slots = scratch.lock().unwrap();
                    slots[self.warp_lane] = tv;
                }
                barrier.wait();
                let result_tv = {
                    let slots = scratch.lock().unwrap();
                    if target_lane >= 0 && (target_lane as usize) < self.warp_active_lanes {
                        slots[target_lane as usize].clone()
                    } else {
                        // Out-of-range lane: matches real hardware's `_sync` shuffle
                        // intrinsics returning the caller's own value at the warp's
                        // boundary rather than reading a nonexistent/inactive lane.
                        slots[self.warp_lane].clone()
                    }
                };
                barrier.wait();
                Ok(from_thread_value(result_tv, &env))
            }
            other => Err(err(format!(".warp has no method '{}'", other), line)),
        }
    }

    /// Register a `kernel Name:` declaration in the environment.
    pub(crate) fn exec_kernel_decl(&mut self, decl: &crate::ast::KernelDecl, env: EnvRef) -> Result<(), Signal> {
        let decl = lower_labeled_array_methods(decl);
        let decl = &decl;
        let val = Value::KernelStruct { decl: Box::new(decl.clone()), captured: Rc::clone(&env) };
        env.borrow_mut().define(&decl.name, val.clone());
        if !Rc::ptr_eq(&env, &self.global) {
            self.global.borrow_mut().define(&decl.name, val);
        }
        Ok(())
    }

    /// Evaluate a `kernel(block = N, ...) expr` expression.
    pub(crate) fn eval_kernel_launch(
        &mut self,
        config: &crate::ast::KernelConfig,
        kernel_expr: &Expr,
        env: EnvRef,
    ) -> Eval {
        let kernel_val = self.eval_expr(kernel_expr, Rc::clone(&env))?;

        let (type_name, fields, decl, captured) = match &kernel_val {
            Value::Object(inner) => {
                let type_name = inner.borrow().type_name.clone();
                let fields    = inner.borrow().fields.clone();
                let kval      = env.borrow().get(&type_name);
                match kval {
                    Some(Value::KernelStruct { decl, captured }) => (type_name, fields, decl, captured),
                    _ => return Ok(Value::KernelHandle { result: Box::new(kernel_val) }),
                }
            }
            _ => return Ok(Value::KernelHandle { result: Box::new(kernel_val) }),
        };

        let (block_x, block_y, block_z) = if let Some(block_expr) = &config.block {
            match self.eval_expr(block_expr, Rc::clone(&env))? {
                Value::Int(n) => (n.max(1) as usize, 1, 1),
                Value::Tuple(t) => {
                    let x = match t.first() { Some(Value::Int(n)) => (*n).max(1) as usize, _ => 1 };
                    let y = match t.get(1)  { Some(Value::Int(n)) => (*n).max(1) as usize, _ => 1 };
                    let z = match t.get(2)  { Some(Value::Int(n)) => (*n).max(1) as usize, _ => 1 };
                    (x, y, z)
                }
                _ => (1, 1, 1),
            }
        } else {
            (1, 1, 1)
        };

        let (grid_x, grid_y, grid_z) = if let Some(grid_expr) = &config.grid {
            match self.eval_expr(grid_expr, Rc::clone(&env))? {
                Value::Int(n) => (n.max(1) as usize, 1, 1),
                Value::Tuple(t) => {
                    let x = match t.first() { Some(Value::Int(n)) => (*n).max(1) as usize, _ => 1 };
                    let y = match t.get(1)  { Some(Value::Int(n)) => (*n).max(1) as usize, _ => 1 };
                    let z = match t.get(2)  { Some(Value::Int(n)) => (*n).max(1) as usize, _ => 1 };
                    (x, y, z)
                }
                _ => (1, 1, 1),
            }
        } else {
            let max_len = fields.iter()
                .filter_map(|(_, v)| Value::array_like_len(v))
                .max()
                .unwrap_or(0);
            let inferred_x = if max_len > 0 { max_len.div_ceil(block_x * block_y * block_z) } else { 1 };
            (inferred_x, 1, 1)
        };

        let total_threads = checked_total_threads(block_x, block_y, block_z, grid_x, grid_y, grid_z, kernel_expr.line)?;

        let entry = decl.methods.iter().find(|m| m.name.is_empty() && m.params.is_empty());
        if let Some(entry) = entry {
            let launch_captured = bind_const_generic_fields(&fields, &captured);
            let kernel_obj = make_object(type_name, fields);
            let kernel_obj = run_kernel_parallel(
                self, &decl, &launch_captured, kernel_obj, entry,
                LaunchDims { total_threads, block_x, block_y, block_z, grid_x, grid_y, grid_z },
            )?;
            Ok(Value::KernelHandle { result: Box::new(kernel_obj) })
        } else {
            Ok(Value::KernelHandle { result: Box::new(make_object(type_name, fields)) })
        }
    }

    /// `k(block = N)` short-hand dispatch.
    pub(crate) fn eval_kernel_launch_with_val(
        &mut self,
        _config: crate::ast::KernelConfig,
        kernel_val: Value,
        block_val: Value,
        line: usize,
        env: &EnvRef,
    ) -> Eval {
        let (type_name, fields, decl, captured) = match &kernel_val {
            Value::Object(inner) => {
                let type_name = inner.borrow().type_name.clone();
                let fields    = inner.borrow().fields.clone();
                let kval      = env.borrow().get(&type_name);
                match kval {
                    Some(Value::KernelStruct { decl, captured }) => (type_name, fields, decl, captured),
                    _ => return Ok(Value::KernelHandle { result: Box::new(kernel_val) }),
                }
            }
            _ => return Ok(Value::KernelHandle { result: Box::new(kernel_val) }),
        };

        let (block_x, block_y, block_z) = match block_val {
            Value::Int(n)   => (n.max(1) as usize, 1, 1),
            Value::Uint(n)  => (n.max(1) as usize, 1, 1),
            Value::Tuple(ref t) => {
                let x = match t.first() {
                    Some(Value::Int(n))  => (*n).max(1) as usize,
                    Some(Value::Uint(n)) => (*n).max(1) as usize,
                    _ => 1,
                };
                let y = match t.get(1) {
                    Some(Value::Int(n))  => (*n).max(1) as usize,
                    Some(Value::Uint(n)) => (*n).max(1) as usize,
                    _ => 1,
                };
                let z = match t.get(2) {
                    Some(Value::Int(n))  => (*n).max(1) as usize,
                    Some(Value::Uint(n)) => (*n).max(1) as usize,
                    _ => 1,
                };
                (x, y, z)
            }
            _ => (1, 1, 1),
        };

        let max_len = fields.iter()
            .filter_map(|(_, v)| Value::array_like_len(v))
            .max()
            .unwrap_or(0);

        let (grid_x, grid_y) = if max_len > 0 {
            let bxy = block_x * block_y * block_z;
            let dim_w = fields.iter().find(|(n, _)| n == "dim")
                .and_then(|(_, v)| if let Value::Object(o) = v {
                    o.borrow().fields.iter().find(|(k, _)| k == "width")
                        .and_then(|(_, w)| if let Value::Uint(n) = w { Some(*n as usize) } else { None })
                } else { None });
            let dim_h = fields.iter().find(|(n, _)| n == "dim")
                .and_then(|(_, v)| if let Value::Object(o) = v {
                    o.borrow().fields.iter().find(|(k, _)| k == "height")
                        .and_then(|(_, h)| if let Value::Uint(n) = h { Some(*n as usize) } else { None })
                } else { None });
            if let (Some(w), Some(h)) = (dim_w, dim_h) {
                (w.div_ceil(block_x), h.div_ceil(block_y))
            } else {
                (max_len.div_ceil(bxy), 1)
            }
        } else {
            (1, 1)
        };
        let grid_z = 1;

        let total_threads = checked_total_threads(block_x, block_y, block_z, grid_x, grid_y, grid_z, line)?;

        let entry = decl.methods.iter().find(|m| m.name.is_empty() && m.params.is_empty());
        if let Some(entry) = entry {
            let launch_captured = bind_const_generic_fields(&fields, &captured);
            let kernel_obj = make_object(type_name, fields);
            let kernel_obj = run_kernel_parallel(
                self, &decl, &launch_captured, kernel_obj, entry,
                LaunchDims { total_threads, block_x, block_y, block_z, grid_x, grid_y, grid_z },
            )?;
            Ok(Value::KernelHandle { result: Box::new(kernel_obj) })
        } else {
            Ok(Value::KernelHandle { result: Box::new(make_object(type_name, fields)) })
        }
    }

    /// Instantiate a kernel struct: call its `init` declaration (if any).
    ///
    /// `const_generics` are the resolved `<int W, int H>`-style const-generic
    /// bindings from a turbofish construction (`Blur<3, 1>(...)`) — see
    /// `resolve_const_generics`'s doc comment for why the interpreter (unlike
    /// regular type-param generics) can't erase these: `W`/`H` are read as
    /// real values inside the kernel body (`for k in 0..<W * H`), not just used
    /// for compile-time dispatch. Empty for a non-generic kernel struct.
    /// Stashed as hidden `$`-prefixed fields on the returned object (see below)
    /// so a later `blur(block=...)` launch can recover them — an object is the
    /// only place per-instance data survives between construction and launch.
    pub(crate) fn instantiate_kernel_struct(
        &mut self,
        decl: &crate::ast::KernelDecl,
        captured: &EnvRef,
        args: Vec<Value>,
        _line: usize,
        const_generics: &[(String, Value)],
    ) -> Eval {
        let mut fields: Vec<(String, Value)> = decl.fields
            .iter()
            .map(|f| (f.name.clone(), Value::Nil))
            .collect();

        let init_decl = decl.inits.iter()
            .find(|i| {
                if i.params.len() != args.len() { return false; }
                if let (Some(first_param), Some(first_arg)) = (i.params.first(), args.first()) {
                    let expected = first_param.ty.as_ref().map(|t| match t {
                        crate::ast::Type::Named(n) => n.as_str(),
                        _ => "",
                    });
                    let actual = first_arg.type_name();
                    if let Some(exp) = expected {
                        if !exp.is_empty() && exp != actual.as_str() { return false; }
                    }
                }
                true
            })
            .or_else(|| decl.inits.first());

        if let Some(init_decl) = init_decl {
            let env = Env::child(Rc::clone(captured));
            for (name, val) in const_generics {
                env.borrow_mut().define(name, val.clone());
            }
            let mut positional: std::collections::VecDeque<Value> = args.into_iter().collect();
            let param_names: std::collections::HashSet<String> =
                init_decl.params.iter().map(|p| p.name.clone()).collect();
            for param in &init_decl.params {
                let val = positional.pop_front().unwrap_or(Value::Nil);
                // Coerce to the declared param type the same way an ordinary
                // function call does (`call.rs`'s param-coercion pass) — this
                // constructor path calls `exec_block` directly rather than
                // going through `call_function`, so it would otherwise skip
                // that coercion entirely (see the field-coercion pass below).
                let val = match &param.ty {
                    Some(ty) => {
                        let resolved_ty = self.resolve_type(ty);
                        Self::coerce_to_type(val, &resolved_ty)
                    }
                    None => val,
                };
                env.borrow_mut().define_mut(&param.name, val);
                env.borrow_mut().mark_content_mutable(&param.name);
            }
            for (_, (name, val)) in decl.fields.iter().zip(fields.iter()) {
                if !param_names.contains(name) {
                    env.borrow_mut().define_mut(name, val.clone());
                    env.borrow_mut().mark_content_mutable(name);
                }
            }
            match self.exec_block(&init_decl.body, Rc::clone(&env)) {
                Ok(_) | Err(Signal::Return(_)) => {}
                Err(e) => return Err(e),
            }
            // Coerce each field to its *declared* kernel-field type (e.g. an
            // untyped `1.0` literal threaded through as `Float64` narrows to
            // `Float32` for a `[float32]` field). Unlike an ordinary struct's
            // `init`, this constructor path binds params directly (below)
            // rather than through `call_function`'s param coercion — without
            // this pass, kernel field data silently carries the wrong numeric
            // width under `boring run`'s simulation, diverging from the real
            // (statically-typed) compiled build. See CHANGELOG.md.
            for (field_decl, (_, val)) in decl.fields.iter().zip(fields.iter_mut()) {
                if let Some(new_val) = env.borrow().get(&field_decl.name) {
                    let resolved_ty = self.resolve_type(&field_decl.ty);
                    *val = Self::coerce_to_type(new_val, &resolved_ty);
                }
            }
        } else if !args.is_empty() {
            for (i, arg) in args.into_iter().enumerate() {
                let coerced = match decl.fields.get(i) {
                    Some(field_decl) => {
                        let resolved_ty = self.resolve_type(&field_decl.ty);
                        Self::coerce_to_type(arg, &resolved_ty)
                    }
                    None => arg,
                };
                if let Some((_, v)) = fields.get_mut(i) {
                    *v = coerced;
                }
            }
        }

        // Fixed-size array fields (`[T, N]'sync` / `[T, N]'local`) don't need an
        // init() assignment — real GPU targets declare them unconditionally
        // (WGSL `var<workgroup>`/CUDA `__shared__` are zero-initialized by the
        // hardware) — see gpu-module.md's "no init() assignment needed". Mirror
        // that here instead of leaving the field `Nil`, which would hard-error
        // on the first `tile[i] = ...` inside the kernel body.
        let const_map: HashMap<String, i64> = const_generics.iter()
            .filter_map(|(k, v)| if let Value::Int(n) = v { Some((k.clone(), *n)) } else { None })
            .collect();
        for (field_decl, (_, val)) in decl.fields.iter().zip(fields.iter_mut()) {
            if matches!(val, Value::Nil) {
                if let crate::ast::Type::ArrayN(inner, n) = &field_decl.ty {
                    *val = Value::Array(vec![zero_value(inner); *n].into());
                } else if let crate::ast::Type::ArrayNExpr(inner, _) = &field_decl.ty {
                    if let Some(len) = eval_fixed_array_len_with_consts(&field_decl.ty, &const_map) {
                        *val = Value::Array(vec![zero_value(inner); len].into());
                    }
                } else if let Some((elem, _)) = field_decl.ty.as_labeled_array() {
                    if let Some(len) = eval_fixed_array_len_with_consts(&field_decl.ty, &const_map) {
                        *val = Value::Array(vec![zero_value(elem); len].into());
                    }
                }
            }
        }

        for (name, val) in const_generics {
            fields.push((format!("${}", name), val.clone()));
        }

        Ok(make_object(decl.name.clone(), fields))
    }

    /// Execute a `kernel:` block body.
    pub(crate) fn exec_kernel_block(&mut self, stmts: &[crate::ast::Stmt], env: EnvRef) -> Result<(), Signal> {
        let prev = self.kernel_context;
        self.kernel_context = true;
        let result = self.exec_kernel_block_inner(stmts, env);
        self.kernel_context = prev;
        result
    }

    fn exec_kernel_block_inner(&mut self, stmts: &[crate::ast::Stmt], env: EnvRef) -> Result<(), Signal> {
        use crate::ast::Stmt;
        use crate::ast::ExprKind;

        for stmt in stmts {
            match stmt {
                Stmt::Expr(e) => {
                    let val = self.eval_expr(e, Rc::clone(&env))?;
                    if let Value::KernelHandle { result } = val {
                        let var_name = match &e.kind {
                            ExprKind::Call(callee, _) => {
                                if let ExprKind::Var(name) = &callee.kind { Some(name.clone()) } else { None }
                            }
                            _ => None,
                        };
                        if let Some(name) = var_name {
                            env.borrow_mut().force_set(&name, *result);
                        }
                    }
                }
                Stmt::Loop(l) => {
                    match self.exec_loop(l, Rc::clone(&env)) {
                        Ok(_) | Err(Signal::Break(_)) => {}
                        Err(e) => return Err(e),
                    }
                }
                other => {
                    self.exec_stmt(other, Rc::clone(&env))?;
                }
            }
        }
        Ok(())
    }
}

// ─── Labeled multi-dim array lowering (fixed-shape kernel fields only) ─────
//
// Lowers `.at`-equivalent `LabeledIndex`/axis-property (`a.width`) reads on
// `Type::LabeledArray` kernel fields (docs/array-multidim-types.md). By the
// time this runs, any *dynamic*-shape LabeledArray field has already been
// rewritten away by `desugar_labeled_array` (a whole-program pre-pass, run
// once before the program is ever interpreted) into a plain buffer field +
// shadow `uint` fields — so `as_labeled_array()` here only ever sees a fixed
// shape (every axis a compile-time size). TryElseBlock/Match/Block/Do/
// Closure/New/KernelLaunch/Dict/Set/StringInterp/SliceRange/DotIdent aren't
// realistic inside a kernel body's numeric hot path, so they're left
// unrewritten (falls through to `other => other.clone()`).

pub(crate) fn lower_labeled_array_methods(decl: &crate::ast::KernelDecl) -> crate::ast::KernelDecl {
    let labeled_fields: LabeledArrayFieldAxes = decl.fields.iter()
        .filter_map(|f| f.ty.as_labeled_array().map(|(_, axes)| (f.name.clone(), axes.to_vec())))
        .collect();
    if labeled_fields.is_empty() {
        return decl.clone();
    }
    let mut lowered = decl.clone();
    for method in lowered.methods.iter_mut() {
        method.body = lower_labeled_stmts(&method.body, &labeled_fields);
    }
    for init in lowered.inits.iter_mut() {
        init.body = lower_labeled_stmts(&init.body, &labeled_fields);
    }
    lowered
}

type LabeledArrayFieldAxes = HashMap<String, Vec<crate::ast::LabeledAxis>>;

fn lower_labeled_stmts(stmts: &[Stmt], fields: &LabeledArrayFieldAxes) -> Vec<Stmt> {
    stmts.iter().map(|s| lower_labeled_stmt(s, fields)).collect()
}

fn lower_labeled_stmt(stmt: &Stmt, fields: &LabeledArrayFieldAxes) -> Stmt {
    use crate::ast::MatchBody;
    match stmt {
        Stmt::Let(s) => {
            let mut s = s.clone();
            s.value = s.value.as_ref().map(|v| lower_labeled_expr(v, fields));
            Stmt::Let(s)
        }
        Stmt::LetDestructure(s) => {
            let mut s = s.clone();
            s.value = lower_labeled_expr(&s.value, fields);
            Stmt::LetDestructure(s)
        }
        Stmt::Return(r) => {
            let mut r = r.clone();
            r.value = r.value.as_ref().map(|v| lower_labeled_expr(v, fields));
            Stmt::Return(r)
        }
        Stmt::Break(line, val) => Stmt::Break(*line, val.as_ref().map(|v| lower_labeled_expr(v, fields))),
        Stmt::Throw(t) => {
            let mut t = t.clone();
            t.value = t.value.as_ref().map(|v| lower_labeled_expr(v, fields));
            Stmt::Throw(t)
        }
        Stmt::If(i) => {
            let mut i = i.clone();
            i.branches = i.branches.iter().map(|(c, b)| (lower_labeled_expr(c, fields), lower_labeled_stmts(b, fields))).collect();
            i.else_body = i.else_body.as_ref().map(|b| lower_labeled_stmts(b, fields));
            Stmt::If(i)
        }
        Stmt::IfLet(i) => {
            let mut i = i.clone();
            i.clauses = i.clauses.iter().map(|c| lower_labeled_cond_clause(c, fields)).collect();
            i.then_body = lower_labeled_stmts(&i.then_body, fields);
            i.elif_branches = i.elif_branches.iter().map(|b| {
                let mut b = b.clone();
                b.clauses = b.clauses.iter().map(|c| lower_labeled_cond_clause(c, fields)).collect();
                b.body = lower_labeled_stmts(&b.body, fields);
                b
            }).collect();
            i.else_body = i.else_body.as_ref().map(|b| lower_labeled_stmts(b, fields));
            Stmt::IfLet(i)
        }
        Stmt::Match(m) => {
            let mut m = m.clone();
            m.subject = lower_labeled_expr(&m.subject, fields);
            m.arms = m.arms.iter().map(|arm| {
                let mut arm = arm.clone();
                arm.guard = arm.guard.as_ref().map(|g| lower_labeled_expr(g, fields));
                arm.body = match &arm.body {
                    MatchBody::Expr(e) => MatchBody::Expr(lower_labeled_expr(e, fields)),
                    MatchBody::Block(b) => MatchBody::Block(lower_labeled_stmts(b, fields)),
                };
                arm
            }).collect();
            Stmt::Match(m)
        }
        Stmt::While(w) => {
            let mut w = w.clone();
            w.condition = lower_labeled_expr(&w.condition, fields);
            w.body = lower_labeled_stmts(&w.body, fields);
            Stmt::While(w)
        }
        Stmt::WhileLet(w) => {
            let mut w = w.clone();
            w.body = lower_labeled_stmts(&w.body, fields);
            Stmt::WhileLet(w)
        }
        Stmt::DoWhile(d) => {
            let mut d = d.clone();
            d.body = lower_labeled_stmts(&d.body, fields);
            d.condition = lower_labeled_expr(&d.condition, fields);
            Stmt::DoWhile(d)
        }
        Stmt::Loop(l) => {
            let mut l = l.clone();
            l.body = lower_labeled_stmts(&l.body, fields);
            Stmt::Loop(l)
        }
        Stmt::Wait(e, line) => Stmt::Wait(lower_labeled_expr(e, fields), *line),
        Stmt::For(f) => {
            let mut f = f.clone();
            f.iterable = lower_labeled_expr(&f.iterable, fields);
            f.body = lower_labeled_stmts(&f.body, fields);
            Stmt::For(f)
        }
        Stmt::Guard(g) => {
            let mut g = g.clone();
            g.else_body = lower_labeled_stmts(&g.else_body, fields);
            Stmt::Guard(g)
        }
        Stmt::Try(t) => {
            let mut t = t.clone();
            t.body = lower_labeled_stmts(&t.body, fields);
            t.catch_clauses = t.catch_clauses.iter().map(|c| {
                let mut c = c.clone();
                c.body = lower_labeled_stmts(&c.body, fields);
                c
            }).collect();
            Stmt::Try(t)
        }
        Stmt::Defer(body) => Stmt::Defer(lower_labeled_stmts(body, fields)),
        Stmt::Expr(e) => Stmt::Expr(lower_labeled_expr(e, fields)),
        Stmt::Yield(e, line) => Stmt::Yield(lower_labeled_expr(e, fields), *line),
        other => other.clone(),
    }
}

fn lower_labeled_cond_clause(c: &crate::ast::CondClause, fields: &LabeledArrayFieldAxes) -> crate::ast::CondClause {
    use crate::ast::CondClause;
    match c {
        CondClause::Let(name, e) => CondClause::Let(name.clone(), lower_labeled_expr(e, fields)),
        CondClause::LetPat(p, e) => CondClause::LetPat(p.clone(), lower_labeled_expr(e, fields)),
        CondClause::Expr(e) => CondClause::Expr(lower_labeled_expr(e, fields)),
    }
}

fn lower_labeled_arg(a: &Arg, fields: &LabeledArrayFieldAxes) -> Arg {
    let mut a = a.clone();
    a.value = lower_labeled_expr(&a.value, fields);
    a
}

fn lower_labeled_expr(e: &Expr, fields: &LabeledArrayFieldAxes) -> Expr {
    use crate::ast::ExprKind;
    let kind = match &e.kind {
        ExprKind::LabeledIndex(obj, args) => {
            if let ExprKind::Var(name) = &obj.kind {
                if let Some(axes) = fields.get(name) {
                    if let Some(offset) = labeled_index_offset(args, axes, fields, e.line, e.col) {
                        return Expr {
                            kind: ExprKind::Index(Box::new(lower_labeled_expr(obj, fields)), Box::new(offset)),
                            line: e.line, col: e.col, len: e.len,
                        };
                    }
                }
            }
            ExprKind::LabeledIndex(
                Box::new(lower_labeled_expr(obj, fields)),
                args.iter().map(|a| lower_labeled_arg(a, fields)).collect(),
            )
        }
        ExprKind::MethodCall(obj, method, args) => {
            ExprKind::MethodCall(Box::new(lower_labeled_expr(obj, fields)), method.clone(),
                args.iter().map(|a| lower_labeled_arg(a, fields)).collect())
        }
        ExprKind::BinOp(op, l, r) => ExprKind::BinOp(op.clone(), Box::new(lower_labeled_expr(l, fields)), Box::new(lower_labeled_expr(r, fields))),
        ExprKind::UnaryOp(op, v) => ExprKind::UnaryOp(op.clone(), Box::new(lower_labeled_expr(v, fields))),
        ExprKind::Assign(l, r) => ExprKind::Assign(Box::new(lower_labeled_expr(l, fields)), Box::new(lower_labeled_expr(r, fields))),
        ExprKind::QuestionAssign(l, r) => ExprKind::QuestionAssign(Box::new(lower_labeled_expr(l, fields)), Box::new(lower_labeled_expr(r, fields))),
        // `a.width`/`a.height` — read-only shape-query property for a
        // fixed-shape kernel field (dynamic-shape ones are already desugared
        // to a shadow `Var` before this pass runs — see this section's top
        // comment).
        ExprKind::Field(o, name) => {
            if let ExprKind::Var(var_name) = &o.kind {
                if let Some(axes) = fields.get(var_name) {
                    if let Some(resolved) = resolve_labeled_axis_property(axes, name) {
                        return resolved;
                    }
                }
            }
            ExprKind::Field(Box::new(lower_labeled_expr(o, fields)), name.clone())
        }
        ExprKind::Index(a, i) => ExprKind::Index(Box::new(lower_labeled_expr(a, fields)), Box::new(lower_labeled_expr(i, fields))),
        ExprKind::Call(callee, args) => ExprKind::Call(Box::new(lower_labeled_expr(callee, fields)), args.iter().map(|a| lower_labeled_arg(a, fields)).collect()),
        ExprKind::GenericCall(callee, tys, args) => ExprKind::GenericCall(Box::new(lower_labeled_expr(callee, fields)), tys.clone(), args.iter().map(|a| lower_labeled_arg(a, fields)).collect()),
        ExprKind::Pipe(l, name, args) => ExprKind::Pipe(Box::new(lower_labeled_expr(l, fields)), name.clone(), args.iter().map(|a| lower_labeled_arg(a, fields)).collect()),
        ExprKind::TryElse(a, b) => ExprKind::TryElse(Box::new(lower_labeled_expr(a, fields)), Box::new(lower_labeled_expr(b, fields))),
        ExprKind::Array(elems) => ExprKind::Array(elems.iter().map(|x| lower_labeled_expr(x, fields)).collect()),
        ExprKind::ArrayFill { value, count } => ExprKind::ArrayFill { value: Box::new(lower_labeled_expr(value, fields)), count: Box::new(lower_labeled_expr(count, fields)) },
        ExprKind::ArrayAlloc { count } => ExprKind::ArrayAlloc { count: Box::new(lower_labeled_expr(count, fields)) },
        ExprKind::ArrayComp { expr, var, count } => ExprKind::ArrayComp { expr: Box::new(lower_labeled_expr(expr, fields)), var: var.clone(), count: Box::new(lower_labeled_expr(count, fields)) },
        ExprKind::ArrayCompIter { expr, var, iter } => ExprKind::ArrayCompIter { expr: Box::new(lower_labeled_expr(expr, fields)), var: var.clone(), iter: Box::new(lower_labeled_expr(iter, fields)) },
        ExprKind::Tuple(xs) => ExprKind::Tuple(xs.iter().map(|x| lower_labeled_expr(x, fields)).collect()),
        ExprKind::Range { start, end, inclusive } => ExprKind::Range { start: Box::new(lower_labeled_expr(start, fields)), end: Box::new(lower_labeled_expr(end, fields)), inclusive: *inclusive },
        ExprKind::Cast(inner, ty) => ExprKind::Cast(Box::new(lower_labeled_expr(inner, fields)), ty.clone()),
        ExprKind::Else(a, b) => ExprKind::Else(Box::new(lower_labeled_expr(a, fields)), Box::new(lower_labeled_expr(b, fields))),
        ExprKind::OptionalField(o, name) => ExprKind::OptionalField(Box::new(lower_labeled_expr(o, fields)), name.clone()),
        ExprKind::OptionalMethodCall(o, name, args) => ExprKind::OptionalMethodCall(Box::new(lower_labeled_expr(o, fields)), name.clone(), args.iter().map(|a| lower_labeled_arg(a, fields)).collect()),
        ExprKind::If(i) => {
            let mut i = i.clone();
            i.branches = i.branches.iter().map(|(c, b)| (lower_labeled_expr(c, fields), lower_labeled_stmts(b, fields))).collect();
            i.else_body = i.else_body.as_ref().map(|b| lower_labeled_stmts(b, fields));
            ExprKind::If(i)
        }
        // TryElseBlock/Match/Block/Do/Closure/New/KernelLaunch/Dict/Set/
        // StringInterp/SliceRange/DotIdent — not realistic inside a kernel
        // body's numeric hot path (see this section's top comment).
        other => other.clone(),
    };
    Expr { kind, line: e.line, col: e.col, len: e.len }
}

/// Row-major flat offset for `args` (a `LabeledIndex`'s labeled arguments)
/// into `axes` — every axis's size is a compile-time `ConstExpr` here (only
/// fixed-shape LabeledArray fields reach this function; see this section's
/// top comment), spliced into the offset expression as-is rather than
/// folded to a literal, since it may reference a kernel const-generic param
/// (`width = W`) resolved normally when the offset is later evaluated, not
/// by this lowering pass. `None` if any label in `args` doesn't match one of
/// `axes` — left unresolved rather than guessed.
fn labeled_index_offset(args: &[Arg], axes: &[crate::ast::LabeledAxis], fields: &LabeledArrayFieldAxes, line: usize, col: usize) -> Option<Expr> {
    use crate::ast::{ExprKind, BinOp, ConstExpr};
    let axis_size_expr = |i: usize| -> Expr {
        let ConstExpr(boxed) = axes[i].size.as_ref()
            .expect("fixed-shape kernel field: every axis has Some(size) by construction");
        (**boxed).clone()
    };
    let mut flat: Option<Expr> = None;
    for (i, axis) in axes.iter().enumerate() {
        let arg = args.iter().find(|a| a.label.as_deref() == Some(axis.label.as_str()))?;
        let idx_expr = lower_labeled_expr(&arg.value, fields);
        let term = if i == 0 {
            idx_expr
        } else {
            let stride = (0..i).map(axis_size_expr)
                .reduce(|acc, v| Expr { kind: ExprKind::BinOp(BinOp::Mul, Box::new(acc), Box::new(v)), line, col, len: 0 })
                .expect("i >= 1 implies a non-empty stride range");
            Expr { kind: ExprKind::BinOp(BinOp::Mul, Box::new(idx_expr), Box::new(stride)), line, col, len: 0 }
        };
        flat = Some(match flat {
            None => term,
            Some(prev) => Expr { kind: ExprKind::BinOp(BinOp::Add, Box::new(prev), Box::new(term)), line, col, len: 0 },
        });
    }
    flat
}

/// `a.axis`'s resolved value for a fixed-shape field — its axis's
/// literal/const-generic-expression size, cloned as-is. `None` if
/// `axis_label` doesn't match any of `axes`.
fn resolve_labeled_axis_property(axes: &[crate::ast::LabeledAxis], axis_label: &str) -> Option<Expr> {
    use crate::ast::ConstExpr;
    let axis = axes.iter().find(|a| a.label == axis_label)?;
    let ConstExpr(boxed) = axis.size.as_ref()?;
    Some((**boxed).clone())
}

/// Zero value for a kernel field's scalar element type — used to default
/// `[T, N]'sync`/`[T, N]'local` fields the kernel's `init()` never assigns
/// (see `instantiate_kernel_struct`).
fn zero_value(ty: &crate::ast::Type) -> Value {
    use crate::ast::Type;
    match ty {
        Type::Float16 => Value::Float16(half::f16::ZERO),
        Type::Float32 => Value::Float32(0.0),
        Type::Float64 => Value::Float64(0.0),
        Type::Named(name) if matches!(name.as_str(), "float16" | "f16" | "Float16") =>
            Value::Float16(half::f16::ZERO),
        Type::Named(name) if matches!(name.as_str(), "float32" | "f32" | "Float32") =>
            Value::Float32(0.0),
        Type::Named(name) if matches!(name.as_str(), "float" | "float64" | "f64" | "Float" | "Float64") =>
            Value::Float64(0.0),
        Type::Qualified(inner, _) => zero_value(inner),
        Type::Fixed(fmt) => Value::Fixed(0, *fmt),
        Type::Bool => Value::Bool(false),
        Type::Uint => Value::Uint(0),
        Type::Uint8 => Value::Uint8(0),
        Type::Uint16 => Value::Uint16(0),
        Type::Uint32 => Value::Uint32(0),
        Type::Uint64 => Value::Uint64(0),
        Type::Uint128 => Value::Uint128(0),
        Type::Int8 => Value::Int8(0),
        Type::Int16 => Value::Int16(0),
        Type::Int32 => Value::Int32(0),
        Type::Int64 => Value::Int64(0),
        Type::Int128 => Value::Int128(0),
        _ => Value::Int(0),
    }
}

use crate::ast::{FieldBinding, Expr};
