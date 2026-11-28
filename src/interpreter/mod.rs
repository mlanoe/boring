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

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::path::PathBuf;
use std::rc::Rc;

use crate::ast::*;

pub(crate) mod ecs;
pub(crate) mod exec;
pub(crate) mod eval_expr;
pub(crate) mod fixed_ops;
pub(crate) mod call;
pub(crate) mod methods;
pub(crate) mod json;
pub mod gpu_profile;


// ─── Errors ──────────────────────────────────────────────────────────────────

/// The interpreter's runtime-error payload -- shares its definition with the
/// checker's/transpiler's error (and the checker's warning) types; see
/// `crate::errors::SourceError`'s doc comment.
pub use crate::errors::SourceError as RuntimeError;

fn err(msg: impl Into<String>, line: usize) -> Signal {
    Signal::Error(RuntimeError::at_line(msg, line))
}

fn err_at(msg: impl Into<String>, line: usize, col: usize) -> Signal {
    Signal::Error(RuntimeError::at(msg, line, col))
}

fn err_span(msg: impl Into<String>, line: usize, col: usize, len: usize) -> Signal {
    Signal::Error(RuntimeError::new(msg, line, col, len))
}

/// Upper bound on a single CPU-side allocation driven by a user-controlled element
/// count: array fill/alloc/comprehension (`eval_expr.rs`) and `string.repeat(n)`
/// (`methods.rs`). Without this, a count like `999999999999999` reaches a raw
/// `vec![_; n]`/`String::repeat` allocation directly and can OOM the process —
/// mirrors `eval_gpu.rs`'s `MAX_KERNEL_LAUNCH_THREADS`/`checked_total_threads` guard
/// for the same class of problem on the GPU-kernel-launch path.
pub(crate) const MAX_ALLOC_COUNT: usize = 64 * 1024 * 1024;

/// Checks a user-controlled element count against `MAX_ALLOC_COUNT` before it
/// reaches an allocation. Returns a clean runtime error (not a panic, not an OOM
/// attempt) when the count is too large.
pub(crate) fn check_alloc_count(n: usize, line: usize) -> Result<(), Signal> {
    if n > MAX_ALLOC_COUNT {
        Err(err(format!("allocation of {} elements exceeds the maximum of {}", n, MAX_ALLOC_COUNT), line))
    } else {
        Ok(())
    }
}

/// Check whether two overload FnDecls conflict and exit with an error if they do.
/// A conflict exists when there is a call-arity N at which both can be invoked and
/// all N parameter types are compatible — most commonly triggered by default params:
///   def fn(int n, string s = "x"):   # also callable as fn(int)
///   def fn(int n):                    # CONFLICT at arity 1
fn check_overload_conflict_or_exit(a: &FnDecl, b: &FnDecl, _line: usize) {
    // The very same signature twice (e.g. a helper duplicated in two files) is a redefinition,
    // not an overload: it is not an error here, as in the checker.
    let same_sig = a.params.len() == b.params.len()
        && a.params.iter().zip(b.params.iter()).all(|(pa, pb)| {
            pa.default.is_some() == pb.default.is_some()
                && match (&pa.ty, &pb.ty) {
                    (Some(ta), Some(tb)) => fmt_type(ta) == fmt_type(tb),
                    (None, None) => true,
                    _ => false,
                }
        });
    if same_sig { return; }
    let a_min = a.params.iter().filter(|p| p.default.is_none()).count();
    let b_min = b.params.iter().filter(|p| p.default.is_none()).count();
    let a_max = a.params.len();
    let b_max = b.params.len();
    let lo = a_min.max(b_min);
    let hi = a_max.min(b_max);
    for n in lo..=hi {
        let conflict = a.params[..n].iter()
            .zip(b.params[..n].iter())
            .all(|(pa, pb)| match (&pa.ty, &pb.ty) {
                (Some(ta), Some(tb)) => types_match_for_overload(ta, tb),
                _ => true,
            });
        if conflict {
            let fmt_params = |params: &[crate::ast::Param]| {
                params.iter().map(|p| {
                    let ty = p.ty.as_ref().map(fmt_type).unwrap_or_else(|| "_".into());
                    if p.default.is_some() { format!("{}=default", ty) } else { ty }
                }).collect::<Vec<_>>().join(", ")
            };
            eprintln!(
                "error: ambiguous overload for '{}' — \
                 '{}({})' and '{}({})' both match a call with {} argument(s)",
                a.name, a.name, fmt_params(&a.params),
                b.name, fmt_params(&b.params), n
            );
            std::process::exit(1);
        }
    }
}

fn fmt_type(ty: &Type) -> String {
    match ty {
        Type::Int    => "int".into(),
        Type::Uint   => "uint".into(),
        Type::Uint8  => "uint8".into(),
        Type::Int8   => "int8".into(),
        Type::Int16  => "int16".into(),
        Type::Int32  => "int32".into(),
        Type::Int64  => "int64".into(),
        Type::Int128 => "int128".into(),
        Type::Uint16 => "uint16".into(),
        Type::Uint32 => "uint32".into(),
        Type::Uint64 => "uint64".into(),
        Type::Uint128 => "uint128".into(),
        Type::Float64  => "float".into(),
        Type::Bool   => "bool".into(),
        Type::Str    => "string".into(),
        Type::Void   => "void".into(),
        Type::Named(n) => n.clone(),
        Type::Array(inner) => format!("[{}]", fmt_type(inner)),
        Type::Optional(inner) => format!("{}?", fmt_type(inner)),
        Type::Qualified(inner, _) => fmt_type(inner),
        _ => "?".into(),
    }
}

fn types_match_for_overload(a: &Type, b: &Type) -> bool {
    use Type::*;
    match (a, b) {
        (Int, Int) | (Uint, Uint) | (Uint8, Uint8) | (Bool, Bool) | (Str, Str) => true,
        (Float16, Float16) | (Float32, Float32) | (Float64, Float64) => true,
        (Int8, Int8) | (Int16, Int16) | (Int32, Int32) | (Int64, Int64) | (Int128, Int128) => true,
        (Uint16, Uint16) | (Uint32, Uint32) | (Uint64, Uint64) | (Uint128, Uint128) => true,
        (Named(x), Named(y)) => x == y,
        (Named(n), t) | (t, Named(n)) => match n.as_str() {
            "int"    => matches!(t, Int),
            "uint"   => matches!(t, Uint),
            "uint8"  => matches!(t, Uint8),
            "int8"   => matches!(t, Int8),
            "int16"  => matches!(t, Int16),
            "int32"  => matches!(t, Int32),
            "int64"  => matches!(t, Int64),
            "int128" => matches!(t, Int128),
            "uint16" => matches!(t, Uint16),
            "uint32" => matches!(t, Uint32),
            "uint64" => matches!(t, Uint64),
            "uint128" => matches!(t, Uint128),
            "float16" | "f16" => matches!(t, Float16),
            "float32" | "f32" => matches!(t, Float32),
            "float" | "float64" | "f64" => matches!(t, Float64),
            "bool"   => matches!(t, Bool),
            "string" => matches!(t, Str),
            _ => false,
        },
        (Array(_), Array(_)) | (Dict(..), Dict(..)) | (Set(_), Set(_)) => true,
        _ => false,
    }
}

/// Returns true when two FnDecl have the same parameter signature (same count + same types).
/// Used by ext block merging to distinguish "override same overload" from "add new overload".
fn params_same_signature(a: &FnDecl, b: &FnDecl) -> bool {
    if a.params.len() != b.params.len() { return false; }
    a.params.iter().zip(b.params.iter()).all(|(pa, pb)| {
        match (&pa.ty, &pb.ty) {
            (None, None) => true,
            (Some(ta), Some(tb)) => types_match_for_overload(ta, tb),
            _ => false,
        }
    })
}

// ─── "Did you mean?" helpers ─────────────────────────────────────────────────

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let n = a.len();
    let m = b.len();
    if n == 0 { return m; }
    if m == 0 { return n; }
    let mut row_prev: Vec<usize> = (0..=m).collect();
    let mut row_curr = vec![0usize; m + 1];
    for i in 1..=n {
        row_curr[0] = i;
        for j in 1..=m {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            row_curr[j] = (row_prev[j] + 1)
                .min(row_curr[j - 1] + 1)
                .min(row_prev[j - 1] + cost);
        }
        std::mem::swap(&mut row_prev, &mut row_curr);
    }
    row_prev[m]
}

fn closest_name<'a>(name: &str, candidates: &'a [String]) -> Option<&'a str> {
    let threshold = (name.len() / 3).max(2);
    candidates.iter()
        .filter(|c| c.len() >= 2)
        .map(|c| (levenshtein(name, c), c.as_str()))
        .filter(|(d, _)| *d <= threshold)
        .min_by_key(|(d, _)| *d)
        .map(|(_, s)| s)
}

// ─── Values ──────────────────────────────────────────────────────────────────

pub type EnvRef = Rc<RefCell<Env>>;

#[derive(Debug, Clone)]
pub struct ObjectInner {
    pub type_name: String,
    pub fields: Vec<(String, Value)>,
}

fn make_object(type_name: String, fields: Vec<(String, Value)>) -> Value {
    Value::Object(Rc::new(RefCell::new(ObjectInner { type_name, fields })))
}

/// Reserved object type a `Future` wraps when its (eagerly-run) task body threw: the throw
/// must surface at `.value`/`.wait`/`.join`, not at the spawn site.
pub(crate) enum Socket { Listener(std::net::TcpListener), Stream(std::net::TcpStream) }

const TASK_FAILURE: &str = "__TaskFailure";
/// Reserved object types for `'observed` values: the wrapper (one field, `value`) and a live
/// subscription handle (`id`, `target` = wrapper address).
pub(crate) const OBSERVED: &str = "__Observed";
pub(crate) const SUBSCRIPTION: &str = "__Subscription";

/// Re-raise a failed task's exception, or pass the task's result through.
fn rethrow_task_failure(v: Value) -> Eval {
    if let Value::Object(o) = &v {
        let inner = o.borrow();
        if inner.type_name == TASK_FAILURE {
            if let Some((_, exc)) = inner.fields.first() {
                return Err(Signal::Exception(exc.clone()));
            }
        }
    }
    Ok(v)
}

/// Opaque handle into a collection — the internal representation is hidden from
/// user code.  Only `collection[index]`, `firstIndex()`, `nextIndex()` and
/// `removeAt()` are valid operations on an `Index` value.
///
/// * `Array(pos)`      — zero-based position; supports read **and** write.
/// * `DictKey(key)`    — the entry's key; supports read **and** write of the value.
/// * `Set(pos)`        — zero-based position; supports read and `removeAt` only.
///   Writing through a `Set` index is **forbidden** (it would break the
///   uniqueness invariant).
#[derive(Debug, Clone, PartialEq)]
pub enum IndexValue {
    Array(usize),
    DictKey(Box<Value>),
    Set(usize),
}

impl IndexValue {
    pub fn type_name(&self) -> &'static str {
        match self {
            IndexValue::Array(_)  => "ArrayIndex",
            IndexValue::DictKey(_) => "DictIndex",
            IndexValue::Set(_)    => "SetIndex",
        }
    }
}

/// Sentinel label used to smuggle a bare `_` fill-rest constructor arg
/// (`Arg::default_rest`, see `src/ast/mod.rs`) through the flat `Vec<Value>`
/// that `eval_args_with_hints` produces, the same way `..spread` args are
/// smuggled through as synthetic `Value::Labeled` entries. Contains a `.`,
/// which is never valid inside a Boring field/identifier name, so it can't
/// collide with a real field. Consumed by `instantiate_struct_labeled`.
pub(crate) const DEFAULT_REST_ARG_LABEL: &str = "..default_rest..";

impl fmt::Display for IndexValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexValue::Array(p)   => write!(f, "<ArrayIndex {}>", p),
            IndexValue::DictKey(k) => write!(f, "<DictIndex {}>", k),
            IndexValue::Set(p)     => write!(f, "<SetIndex {}>", p),
        }
    }
}

#[derive(Clone)]
pub enum Value {
    /// Declared but not yet assigned: `let v` / `var v` without `= expr`.
    /// Any read of this value before assignment is a runtime error.
    Uninitialized,
    /// Value was moved out of this binding. Any subsequent read is a runtime error.
    Moved(String),
    Nil,
    /// Unit value returned by void functions — distinct from Nil.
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
    /// IEEE 754 binary16 value with real 16-bit storage and per-operation rounding.
    Float16(half::f16),
    /// Binary fixed-point value: raw storage integer + its format
    /// (`value = raw / 2^fmt.m`). See docs/fixed-point-types.md.
    Fixed(i128, crate::fixed::FixedFmt),
    /// 32-bit float — genuine `f32` storage/precision, not a label over Float64.
    Float32(f32),
    Float64(f64),
    Str(String),
    Array(Rc<Vec<Value>>),
    /// Packed backing store for a `[uint8]` array — one real `u8` per element
    /// instead of one full `Value` (352 bytes on a 64-bit target, dominated by
    /// the largest variants like `Screen`/`EnumNamespace`) wrapping a `u8`.
    /// Produced by `fs.readBytes()` and by `[uint8]`-typed bindings/comprehensions
    /// (see `coerce_to_type`), so a several-hundred-MB file read doesn't need an
    /// equivalent multi-hundred-GB `Vec<Value>` to hold it under `boring run`.
    /// Copy-on-write `Rc<Vec<u8>>`, same value semantics as `Array` — see
    /// `Value::rc_bytes_into_owned`. Methods not explicitly handled on this
    /// variant fall back to `Value::inflate_byte_array` + the normal `Array`
    /// path, so it's always safe to treat one as an `Array` when convenient.
    ByteArray(Rc<Vec<u8>>),
    /// Packed backing store for an `[int]` array — one real `i64` per element
    /// instead of one full `Value` (352 bytes on a 64-bit target). Same
    /// rationale and copy-on-write semantics as `Value::ByteArray` (see its
    /// doc comment) — extended here to `[int]`/`[float]`, the documented
    /// follow-up noted in `Value::ByteArray`'s own introduction, since large
    /// numeric arrays (token ids, tensor indices) hit the same per-`Value`
    /// overhead. Produced by `coerce_to_type` for an `[int]`-typed
    /// `let`/`var`/comprehension/struct-field/function-parameter. Methods not
    /// explicitly handled on this variant fall back to `Value::inflate_int_array`
    /// + the normal `Array` path.
    IntArray(Rc<Vec<i64>>),
    /// `[float]`/`[float64]` counterpart of `IntArray` — packed `Rc<Vec<f64>>`,
    /// one real `f64` per element. Not used for `[float32]`/`[float16]` (those
    /// stay a plain `Array` of `Value::Float32`/`Value::Float16` — narrower,
    /// lower-value cases left for a future follow-up).
    FloatArray(Rc<Vec<f64>>),
    Tuple(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Set(Vec<Value>),
    Object(Rc<RefCell<ObjectInner>>),
    EnumVariant {
        type_name: String,
        variant: String,
        fields: Vec<Value>,
    },
    EnumNamespace {
        name: String,
        variants: Box<HashMap<String, Value>>,
        methods: Box<Vec<FnDecl>>,
        setters: Box<Vec<SetDecl>>,
        conversions: Box<Vec<AsDecl>>,
        protocols: Box<Vec<String>>,
        /// Type-level (`type def`/`type req`/`type set`) factory/static
        /// methods — mirrors `Struct`'s dispatch via `StructDecl::type_methods`.
        type_methods: Box<Vec<TypeMethod>>,
        /// The environment at enum definition time, used as the parent scope
        /// when calling enum methods — mirrors `Struct::captured`.
        captured: EnvRef,
    },
    Struct {
        decl: Box<StructDecl>,
        captured: EnvRef,
    },
    Future(Box<Value>),
    Fn {
        decl: Box<FnDecl>,
        captured: EnvRef,
    },
    OverloadedFn {
        name: String,
        variants: Vec<(FnDecl, EnvRef)>,
    },
    Closure {
        params: Vec<Param>,
        body: ClosureBody,
        captured: EnvRef,
    },
    NativeFn {
        name: String,
        func: fn(&[Value], usize) -> Result<Value, Signal>,
    },
    Range {
        start: i64,
        end: i64,
        inclusive: bool,
    },
    /// Internal-only: a labeled argument value produced by eval_args_labeled.
    /// Never escapes into user-visible values.
    Labeled {
        label: String,
        value: Box<Value>,
    },
    /// A Rust type imported via `use std.*: TypeName`.
    /// Callable as a constructor; maps to the closest boring value equivalent.
    /// Unknown types produce an opaque Object.
    RustType { name: String },
    /// Opaque collection index returned by `firstIndex()` / `nextIndex()`.
    /// Used as a subscript operand: `collection[index]`.
    Index(IndexValue),
    /// Synchronous channel simulation.  Sender and receiver share the same
    /// `buf`; sender pushes, receiver drains via `collect_iterable`.
    Channel {
        buf: Rc<RefCell<VecDeque<Value>>>,
        closed: Rc<RefCell<bool>>,
        is_sender: bool,
    },
    /// GPU kernel handle (simulation mode).
    /// The kernel has already run sequentially; `done()` returns true, `wait()` returns the value.
    KernelHandle {
        result: Box<Value>,
    },
    /// GPU kernel struct registered by `kernel Name:`.
    /// Stores the declaration and the environment at definition time.
    KernelStruct {
        decl: Box<crate::ast::KernelDecl>,
        captured: EnvRef,
    },
    /// `Screen` built-in (simulation mode).
    /// Tracks the current virtual canvas size and key/resize state.
    Screen {
        width:   Rc<RefCell<u64>>,
        height:  Rc<RefCell<u64>>,
        title:   String,
        /// Frame counter — incremented each time `present()` is called.
        frame:   Rc<RefCell<u64>>,
        /// True for exactly one frame when the window was resized.
        resized: Rc<RefCell<bool>>,
        /// Keys "pressed" this frame (set by tests / simulation harness).
        keys:    Rc<RefCell<Vec<String>>>,
        /// Pixel buffer written by the last `present()` call (PPM output).
        pixels:  Rc<RefCell<Vec<u32>>>,
        /// Wall-clock creation time — backs `screen.time` ("seconds elapsed
        /// since loop start", docs/gpu-display.md). Was entirely missing
        /// before (no field to compute it from at all), so `screen.time` hit
        /// `get_field`'s generic "Screen has no field" error — confirmed via
        /// examples/plasma_metal.br, which reads it every frame.
        created_at: Box<std::time::Instant>,
    },
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Value::Nil, Value::Nil) => true,
            (Value::Void, Value::Void) => true,
            (Value::Fixed(a, fa), Value::Fixed(b, fb)) => fa == fb && a == b,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Uint(a), Value::Uint(b)) => a == b,
            (Value::Uint8(a), Value::Uint8(b)) => a == b,
            (Value::Int8(a), Value::Int8(b)) => a == b,
            (Value::Int16(a), Value::Int16(b)) => a == b,
            (Value::Int32(a), Value::Int32(b)) => a == b,
            (Value::Int64(a), Value::Int64(b)) => a == b,
            (Value::Int128(a), Value::Int128(b)) => a == b,
            (Value::Uint16(a), Value::Uint16(b)) => a == b,
            (Value::Uint32(a), Value::Uint32(b)) => a == b,
            (Value::Uint64(a), Value::Uint64(b)) => a == b,
            (Value::Uint128(a), Value::Uint128(b)) => a == b,
            (Value::Float16(a), Value::Float16(b)) => a == b,
            (Value::Float32(a), Value::Float32(b)) => a == b,
            (Value::Float64(a), Value::Float64(b)) => a == b,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Array(a), Value::Array(b)) => a == b,
            (Value::ByteArray(a), Value::ByteArray(b)) => a == b,
            (Value::Array(a), Value::ByteArray(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| matches!(x, Value::Uint8(n) if n == y))
            }
            (Value::ByteArray(a), Value::Array(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| matches!(y, Value::Uint8(n) if n == x))
            }
            (Value::IntArray(a), Value::IntArray(b)) => a == b,
            (Value::Array(a), Value::IntArray(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| matches!(x, Value::Int(n) if n == y))
            }
            (Value::IntArray(a), Value::Array(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| matches!(y, Value::Int(n) if n == x))
            }
            (Value::FloatArray(a), Value::FloatArray(b)) => a == b,
            (Value::Array(a), Value::FloatArray(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| matches!(x, Value::Float64(n) if n == y))
            }
            (Value::FloatArray(a), Value::Array(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| matches!(y, Value::Float64(n) if n == x))
            }
            (Value::Tuple(a), Value::Tuple(b)) => a == b,
            (Value::Future(a), Value::Future(b)) => a == b,
            (Value::Dict(a), Value::Dict(b)) => {
                if a.len() != b.len() { return false; }
                a.iter().all(|(k, v)| b.iter().any(|(k2, v2)| k == k2 && v == v2))
            }
            (Value::Set(a), Value::Set(b)) => {
                if a.len() != b.len() { return false; }
                a.iter().all(|x| b.contains(x))
            }
            // User structs compare by value (same type, fields recursively) like the derived
            // Rust `PartialEq`; `===` (`BinOp::RefEq`) is the identity comparison.
            (Value::Object(a), Value::Object(b)) => {
                Rc::ptr_eq(a, b) || {
                    let (a, b) = (a.borrow(), b.borrow());
                    a.type_name == b.type_name && a.fields == b.fields
                }
            }
            (Value::EnumVariant { type_name: tn1, variant: v1, fields: f1 },
             Value::EnumVariant { type_name: tn2, variant: v2, fields: f2 }) => {
                tn1 == tn2 && v1 == v2 && f1 == f2
            }
            (Value::RustType { name: a }, Value::RustType { name: b }) => a == b,
            (Value::Index(a), Value::Index(b)) => a == b,
            (Value::Channel { buf: a, is_sender: s1, .. }, Value::Channel { buf: b, is_sender: s2, .. }) => {
                Rc::ptr_eq(a, b) && s1 == s2
            }
            (Value::OverloadedFn { name: a, .. }, Value::OverloadedFn { name: b, .. }) => a == b,
            _ => false,
        }
    }
}

impl Value {
    /// Equality for set elements and dict keys: user structs compare by value (the generated Rust
    /// derives `Eq + Hash` on them), everything else as `==`.
    pub(crate) fn key_eq(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Object(x), Value::Object(y)) => {
                if Rc::ptr_eq(x, y) { return true; }
                let (x, y) = (x.borrow(), y.borrow());
                x.type_name == y.type_name && x.fields.len() == y.fields.len()
                    && x.fields.iter().zip(y.fields.iter()).all(|((n1, v1), (n2, v2))| n1 == n2 && Value::key_eq(v1, v2))
            }
            (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| Value::key_eq(p, q)),
            (Value::Tuple(x), Value::Tuple(y)) => x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| Value::key_eq(p, q)),
            (Value::EnumVariant { type_name: t1, variant: v1, fields: f1 }, Value::EnumVariant { type_name: t2, variant: v2, fields: f2 }) =>
                t1 == t2 && v1 == v2 && f1.len() == f2.len() && f1.iter().zip(f2.iter()).all(|(p, q)| Value::key_eq(p, q)),
            _ => a == b,
        }
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Uninitialized => write!(f, "Uninitialized"),
            Value::Moved(name) => write!(f, "Moved({:?})", name),
            Value::Nil => write!(f, "Nil"),
            Value::Fixed(raw, fmt) => write!(f, "Fixed({}, {:?})", fmt.format_exact(*raw), fmt),
            Value::Void => write!(f, "Void"),
            Value::Bool(b) => write!(f, "Bool({:?})", b),
            Value::Int(n) => write!(f, "Int({:?})", n),
            Value::Uint(n) => write!(f, "Uint({:?})", n),
            Value::Uint8(n) => write!(f, "Uint8({:?})", n),
            Value::Int8(n) => write!(f, "Int8({:?})", n),
            Value::Int16(n) => write!(f, "Int16({:?})", n),
            Value::Int32(n) => write!(f, "Int32({:?})", n),
            Value::Int64(n) => write!(f, "Int64({:?})", n),
            Value::Int128(n) => write!(f, "Int128({:?})", n),
            Value::Uint16(n) => write!(f, "Uint16({:?})", n),
            Value::Uint32(n) => write!(f, "Uint32({:?})", n),
            Value::Uint64(n) => write!(f, "Uint64({:?})", n),
            Value::Uint128(n) => write!(f, "Uint128({:?})", n),
            Value::Float16(n) => write!(f, "Float16({:?})", n),
            Value::Float32(n) => write!(f, "Float32({:?})", n),
            Value::Float64(n) => write!(f, "Float64({:?})", n),
            Value::Str(s) => write!(f, "Str({:?})", s),
            Value::Array(v) => write!(f, "Array({:?})", v),
            Value::ByteArray(v) => write!(f, "ByteArray(len={})", v.len()),
            Value::IntArray(v) => write!(f, "IntArray(len={})", v.len()),
            Value::FloatArray(v) => write!(f, "FloatArray(len={})", v.len()),
            Value::Tuple(v) => write!(f, "Tuple({:?})", v),
            Value::Dict(_v) => write!(f, "Dict(...)"),
            Value::Set(v) => write!(f, "Set({:?})", v),
            Value::Future(v) => write!(f, "Future({:?})", v),
            Value::Object(inner) => write!(f, "Object({})", inner.borrow().type_name),
            Value::EnumVariant { type_name, variant, .. } => write!(f, "EnumVariant({}::{})", type_name, variant),
            Value::EnumNamespace { name, .. } => write!(f, "EnumNamespace({})", name),
            Value::Struct { decl, .. } => write!(f, "Struct({})", decl.name),
            Value::Fn { decl, .. } => write!(f, "Fn({})", decl.name),
            Value::Closure { .. } => write!(f, "Closure"),
            Value::NativeFn { name, .. } => write!(f, "NativeFn({})", name),
            Value::Range { start, end, inclusive: _ } => write!(f, "Range({}..{})", start, end),
            Value::Labeled { label, value } => write!(f, "Labeled({}={:?})", label, value),
            Value::RustType { name } => write!(f, "RustType({})", name),
            Value::Index(idx) => write!(f, "Index({:?})", idx),
            Value::Channel { is_sender, .. } => write!(f, "Channel({})", if *is_sender { "sender" } else { "receiver" }),
            Value::OverloadedFn { name, .. } => write!(f, "OverloadedFn({})", name),
            Value::KernelHandle { result } => write!(f, "KernelHandle({:?})", result),
            Value::KernelStruct { decl, .. } => write!(f, "KernelStruct({})", decl.name),
            Value::Screen { title, .. } => write!(f, "Screen({:?})", title),
        }
    }
}

impl Value {
    /// Take ownership of an `Rc`-wrapped array's data, cloning only if another
    /// `Value::Array` still shares the same backing `Vec` (copy-on-write).
    /// In the common single-owner case (e.g. a loop-local array being pushed
    /// to repeatedly) this is O(1) instead of an O(n) deep clone.
    pub(crate) fn rc_vec_into_owned(rc: Rc<Vec<Value>>) -> Vec<Value> {
        Rc::try_unwrap(rc).unwrap_or_else(|rc| (*rc).clone())
    }

    /// Same copy-on-write unwrap as `rc_vec_into_owned`, for `ByteArray`'s packed
    /// `Rc<Vec<u8>>` backing store.
    pub(crate) fn rc_bytes_into_owned(rc: Rc<Vec<u8>>) -> Vec<u8> {
        Rc::try_unwrap(rc).unwrap_or_else(|rc| (*rc).clone())
    }

    /// Expand a packed `ByteArray` into an ordinary `Array` of `Value::Uint8`
    /// elements — the (expensive, ~352-byte-per-element) fallback used for any
    /// array method/site that doesn't have a `ByteArray`-specific fast path.
    pub(crate) fn inflate_byte_array(bytes: &Rc<Vec<u8>>) -> Value {
        Value::Array(Rc::new(bytes.iter().map(|&b| Value::Uint8(b)).collect()))
    }

    /// Same copy-on-write unwrap as `rc_vec_into_owned`, for `IntArray`'s packed
    /// `Rc<Vec<i64>>` backing store.
    pub(crate) fn rc_ints_into_owned(rc: Rc<Vec<i64>>) -> Vec<i64> {
        Rc::try_unwrap(rc).unwrap_or_else(|rc| (*rc).clone())
    }

    /// Same copy-on-write unwrap as `rc_vec_into_owned`, for `FloatArray`'s packed
    /// `Rc<Vec<f64>>` backing store.
    pub(crate) fn rc_floats_into_owned(rc: Rc<Vec<f64>>) -> Vec<f64> {
        Rc::try_unwrap(rc).unwrap_or_else(|rc| (*rc).clone())
    }

    /// Expand a packed `IntArray` into an ordinary `Array` of `Value::Int`
    /// elements — see `Value::ByteArray`'s doc comment for the rationale
    /// (same fallback, mirrored for `[int]`).
    pub(crate) fn inflate_int_array(ints: &Rc<Vec<i64>>) -> Value {
        Value::Array(Rc::new(ints.iter().map(|&n| Value::Int(n)).collect()))
    }

    /// Expand a packed `FloatArray` into an ordinary `Array` of `Value::Float64`
    /// elements — mirrors `inflate_byte_array`/`inflate_int_array` for `[float]`.
    pub(crate) fn inflate_float_array(floats: &Rc<Vec<f64>>) -> Value {
        Value::Array(Rc::new(floats.iter().map(|&f| Value::Float64(f)).collect()))
    }

    /// Flatten any array-shaped value (`Array`, or a packed `ByteArray`/`IntArray`/
    /// `FloatArray`) into a plain `Vec<Value>` — for call sites that accept "any
    /// array-like value" as an argument (`zip`, `extend`, `Set.union`, …) and
    /// would otherwise only recognize a plain `Array`, silently misbehaving on a
    /// packed one. Returns `None` for a non-array value.
    pub(crate) fn as_value_vec(v: &Value) -> Option<Vec<Value>> {
        match v {
            Value::Array(a) => Some((**a).clone()),
            Value::ByteArray(b) => Some(b.iter().map(|&x| Value::Uint8(x)).collect()),
            Value::IntArray(a) => Some(a.iter().map(|&x| Value::Int(x)).collect()),
            Value::FloatArray(a) => Some(a.iter().map(|&x| Value::Float64(x)).collect()),
            _ => None,
        }
    }

    /// Length of any array-shaped value (`Array` or a packed `ByteArray`/
    /// `IntArray`/`FloatArray`), for sites that only need a count (e.g. GPU
    /// kernel grid/block auto-inference from a field's element count) — see
    /// `as_value_vec`'s doc comment for why a strict `Value::Array`-only match
    /// is a regression risk once an `[int]`/`[float]` field can be packed.
    pub(crate) fn array_like_len(v: &Value) -> Option<usize> {
        match v {
            Value::Array(a) => Some(a.len()),
            Value::ByteArray(a) => Some(a.len()),
            Value::IntArray(a) => Some(a.len()),
            Value::FloatArray(a) => Some(a.len()),
            _ => None,
        }
    }

    pub fn type_name(&self) -> String {
        match self {
            Value::Uninitialized => "Uninitialized".into(),
            Value::Moved(_) => "moved".into(),
            Value::Nil => "Nil".into(),
            Value::Fixed(_, fmt) => fmt.name(),
            Value::Void => "Void".into(),
            Value::Bool(_) => "Bool".into(),
            Value::Int(_) => "Int".into(),
            Value::Uint(_) => "Uint".into(),
            Value::Uint8(_) => "Uint8".into(),
            Value::Int8(_) => "Int8".into(),
            Value::Int16(_) => "Int16".into(),
            Value::Int32(_) => "Int32".into(),
            Value::Int64(_) => "Int64".into(),
            Value::Int128(_) => "Int128".into(),
            Value::Uint16(_) => "Uint16".into(),
            Value::Uint32(_) => "Uint32".into(),
            Value::Uint64(_) => "Uint64".into(),
            Value::Uint128(_) => "Uint128".into(),
            Value::Float16(_) => "Float16".into(),
            Value::Float32(_) => "Float32".into(),
            // Kept as "Float" (not "Float64") for backward compatibility with
            // existing `catch Float:` clauses, which `exec_try` matches by this
            // exact string (docs/float-width-types.md — `float`/`Float`/`float64`/
            // `Float64` are all the same type, `Type::Float64`, so the single
            // catch name "Float" is correct for all of them). `Float32` is a
            // distinct type and gets its own catch name below.
            Value::Float64(_) => "Float".into(),
            Value::Str(_) => "String".into(),
            Value::Array(_) => "Array".into(),
            Value::ByteArray(_) => "Array".into(),
            Value::IntArray(_) => "Array".into(),
            Value::FloatArray(_) => "Array".into(),
            Value::Tuple(_) => "Tuple".into(),
            Value::Dict(_) => "Dict".into(),
            Value::Set(_) => "Set".into(),
            Value::Future(_) => "Future".into(),
            Value::Object(inner) => inner.borrow().type_name.clone(),
            Value::EnumVariant { type_name, .. } => type_name.clone(),
            Value::EnumNamespace { name, .. } => name.clone(),
            Value::Struct { decl, .. } => decl.name.clone(),
            Value::Fn { decl, .. } => decl.name.clone(),
            Value::Closure { .. } => "Closure".into(),
            Value::NativeFn { name, .. } => name.clone(),
            Value::Range { .. } => "Range".into(),
            Value::Labeled { .. } => "Labeled".into(),
            Value::RustType { name } => name.clone(),
            Value::Index(idx) => idx.type_name().into(),
            Value::Channel { is_sender, .. } => if *is_sender { "Sender".into() } else { "Receiver".into() },
            Value::OverloadedFn { name, .. } => name.clone(),
            Value::KernelHandle { .. } => "KernelHandle".into(),
            Value::KernelStruct { decl, .. } => decl.name.clone(),
            Value::Screen { .. } => "Screen".into(),
        }
    }
}

/// Format a value the way real Rust's *derived* `Debug` would.
///
/// Boring enums get an auto-generated `Display` impl from the transpiler that delegates
/// straight to `write!(f, "{:?}", self)` (see `src/transpiler/emit_struct.rs`'s
/// `emit_enum`), so the compiled program prints an enum through Rust's derived `Debug` —
/// which differs from Boring's `Display` in three ways that show up constantly in a
/// payload: strings are quoted/escaped, whole-number floats keep their `.0`, and both
/// rules apply recursively through nested collections and variants.
///
/// Used **only** for the payload fields of `Value::EnumVariant` (see the `Display` impl
/// below), so printing a bare `[int]`/`{string=int}` on its own keeps its existing
/// Boring-`Display` spelling. See docs/interpreter-untagged-enum-fromjson-mismatch.md.
pub(crate) fn debug_repr(v: &Value) -> String {
    match v {
        // `{:?}` on a str/f32/f64 is exactly Rust's derived-Debug rendering:
        // `"two"` (quoted, escaped) and `1.0` (trailing `.0` kept).
        Value::Str(s) => format!("{:?}", s),
        Value::Float16(n) => format!("{:?}", n),
        Value::Float32(n) => format!("{:?}", n),
        Value::Float64(n) => format!("{:?}", n),
        Value::Array(elems) => {
            let inner: Vec<String> = elems.iter().map(debug_repr).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::ByteArray(bytes) => {
            let inner: Vec<String> = bytes.iter().map(|b| b.to_string()).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::IntArray(ints) => {
            let inner: Vec<String> = ints.iter().map(|n| n.to_string()).collect();
            format!("[{}]", inner.join(", "))
        }
        // Rust's derived Debug keeps the trailing `.0` on a whole-number float —
        // same rule `debug_repr`'s own Float64 arm above applies, mirrored here
        // since a packed `FloatArray` never reaches that per-element arm.
        Value::FloatArray(floats) => {
            let inner: Vec<String> = floats.iter().map(|f| format!("{:?}", f)).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::Tuple(elems) => {
            let inner: Vec<String> = elems.iter().map(debug_repr).collect();
            format!("({})", inner.join(", "))
        }
        Value::Set(elems) => {
            let inner: Vec<String> = elems.iter().map(debug_repr).collect();
            format!("{{{}}}", inner.join(", "))
        }
        Value::Dict(pairs) => {
            let inner: Vec<String> = pairs.iter()
                .map(|(k, val)| format!("{}: {}", debug_repr(k), debug_repr(val)))
                .collect();
            format!("{{{}}}", inner.join(", "))
        }
        // A struct instance — Rust's derived Debug for a braced struct.
        Value::Object(obj) => {
            let obj = obj.borrow();
            if obj.fields.is_empty() {
                obj.type_name.clone()
            } else {
                let inner: Vec<String> = obj.fields.iter()
                    .map(|(k, val)| format!("{}: {}", k, debug_repr(val)))
                    .collect();
                format!("{} {{ {} }}", obj.type_name, inner.join(", "))
            }
        }
        Value::EnumVariant { type_name, variant, fields } => {
            if let Some(name) = field_value_handle_name(type_name, variant, fields) {
                format!("{}({})", variant, name)
            } else if fields.is_empty() {
                variant.clone()
            } else {
                let inner: Vec<String> = fields.iter().map(debug_repr).collect();
                format!("{}({})", variant, inner.join(", "))
            }
        }
        // Everything else (bools, every integer width, and the non-data values that
        // have no Rust-`Debug` analogue at all) renders identically under both.
        other => other.to_string(),
    }
}

/// `FieldValue.Nested`/`Actor`/`Guard` print the wrapped value's type name only
/// (`Nested(Counter)`), as the hand-written `Debug` of generated Rust does: the payload is a
/// type-erased `Introspect` handle there, with no `Debug` of its own.
fn field_value_handle_name(type_name: &str, variant: &str, fields: &[Value]) -> Option<String> {
    if type_name != "FieldValue" || !matches!(variant, "Nested" | "Actor" | "Guard") { return None; }
    match fields.first()? {
        Value::Object(o) => Some(o.borrow().type_name.clone()),
        Value::EnumVariant { type_name, .. } => Some(type_name.clone()),
        _ => None,
    }
}

/// `Display` text of the built-in `Error` enum's variants (mirrors the prelude's
/// `impl Display for Error` in src/transpiler/mod.rs).
fn builtin_error_message(variant: &str) -> Option<&'static str> {
    match variant {
        "Expired" => Some("timeout expired"),
        "Cancelled" => Some("task cancelled"),
        "NotFound" => Some("not found"),
        "InvalidInput" => Some("invalid input"),
        "OutOfBounds" => Some("index out of bounds"),
        _ => None,
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Uninitialized => write!(f, "<uninitialized>"),
            Value::Moved(name) => write!(f, "<moved:{}>", name),
            Value::Nil => write!(f, "nil"),
            Value::Fixed(raw, fmt) => write!(f, "{}", fmt.format_exact(*raw)),
            Value::Void => write!(f, "void"),
            Value::Bool(b) => write!(f, "{}", b),
            Value::Int(n) => write!(f, "{}", n),
            Value::Uint(n) => write!(f, "{}", n),
            Value::Uint8(n) => write!(f, "{}", n),
            Value::Int8(n) => write!(f, "{}", n),
            Value::Int16(n) => write!(f, "{}", n),
            Value::Int32(n) => write!(f, "{}", n),
            Value::Int64(n) => write!(f, "{}", n),
            Value::Int128(n) => write!(f, "{}", n),
            Value::Uint16(n) => write!(f, "{}", n),
            Value::Uint32(n) => write!(f, "{}", n),
            Value::Uint64(n) => write!(f, "{}", n),
            Value::Uint128(n) => write!(f, "{}", n),
            Value::Float16(n) => write!(f, "{}", n),
            Value::Float32(n) => write!(f, "{}", n),
            Value::Float64(n) => write!(f, "{}", n),
            Value::Str(s) => write!(f, "{}", s),
            Value::Array(elems) => {
                write!(f, "[")?;
                for (i, e) in elems.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "{}", e)?;
                }
                write!(f, "]")
            }
            Value::ByteArray(bytes) => {
                write!(f, "[")?;
                for (i, b) in bytes.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "{}", b)?;
                }
                write!(f, "]")
            }
            Value::IntArray(ints) => {
                write!(f, "[")?;
                for (i, n) in ints.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "{}", n)?;
                }
                write!(f, "]")
            }
            Value::FloatArray(floats) => {
                write!(f, "[")?;
                for (i, n) in floats.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "{}", n)?;
                }
                write!(f, "]")
            }
            Value::Tuple(elems) => {
                write!(f, "(")?;
                for (i, e) in elems.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "{}", e)?;
                }
                write!(f, ")")
            }
            Value::Dict(pairs) => {
                write!(f, "{{")?;
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "{}: {}", k, v)?;
                }
                write!(f, "}}")
            }
            Value::Set(elems) => {
                write!(f, "{{")?;
                for (i, e) in elems.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "{}", e)?;
                }
                write!(f, "}}")
            }
            Value::Object(inner) => {
                let inner = inner.borrow();
                write!(f, "{}{{", inner.type_name)?;
                for (i, (k, v)) in inner.fields.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "{}: {}", k, v)?;
                }
                write!(f, "}}")
            }
            // Payload fields go through `debug_repr`, not `Display`: the transpiled program
            // prints an enum via its auto-generated `Display` -> derived `Debug`, so the
            // interpreter has to match Rust's Debug spelling here (quoted strings,
            // `1.0`-style floats, recursively) or `boring run` and `boring build` disagree.
            Value::EnumVariant { type_name, variant, fields } => {
                // The built-in `Error` enum prints its transpiled `Display` text
                // (`"not found"`), same as `"{error}"` after `boring build`.
                if fields.is_empty() && type_name == "Error" {
                    if let Some(msg) = builtin_error_message(variant) {
                        return write!(f, "{}", msg);
                    }
                }
                if let Some(name) = field_value_handle_name(type_name, variant, fields) {
                    return write!(f, "{}({})", variant, name);
                }
                if fields.is_empty() {
                    write!(f, "{}", variant)
                } else {
                    write!(f, "{}(", variant)?;
                    for (i, v) in fields.iter().enumerate() {
                        if i > 0 { write!(f, ", ")?; }
                        write!(f, "{}", debug_repr(v))?;
                    }
                    write!(f, ")")
                }
            }
            Value::Future(_) => write!(f, "<future>"),
            Value::EnumNamespace { name, .. } => write!(f, "<enum {}>", name),
            Value::Struct { decl, .. } => write!(f, "<struct {}>", decl.name),
            Value::Fn { decl, .. } => write!(f, "<fn {}>", decl.name),
            Value::Closure { .. } => write!(f, "<closure>"),
            Value::NativeFn { name, .. } => write!(f, "<fn {}>", name),
            Value::RustType { name } => write!(f, "<type {}>", name),
            Value::Range { start, end, inclusive } => {
                if *inclusive {
                    write!(f, "{}..{}", start, end)
                } else {
                    write!(f, "{}..<{}", start, end)
                }
            }
            Value::Labeled { label, value } => write!(f, "{}={}", label, value),
            Value::Index(idx) => write!(f, "{}", idx),
            Value::Channel { is_sender, .. } => write!(f, "<{}>", if *is_sender { "sender" } else { "receiver" }),
            Value::OverloadedFn { name, .. } => write!(f, "<overloaded fn {}>", name),
            Value::KernelHandle { result } => write!(f, "<KernelHandle: {}>", result),
            Value::KernelStruct { decl, .. } => write!(f, "<kernel {}>", decl.name),
            Value::Screen { title, width, height, .. } => {
                write!(f, "Screen({}x{}, {:?})", width.borrow(), height.borrow(), title)
            }
        }
    }
}

// ─── Signals ─────────────────────────────────────────────────────────────────

// Signal is used for interpreter control flow; boxing Value variants would add heap allocations in the hot loop
#[allow(clippy::result_large_err)]
#[derive(Debug, Clone)]
pub enum Signal {
    Return(Value),
    Break(Value),   // carries the value from `break expr` (Value::Void for plain `break`)
    Continue,
    Exception(Value),
    Error(RuntimeError),
    /// Produced by `yield expr` inside a stream function; caught by `call_stream_fn`.
    Yield(Value, usize),
}


type Eval = Result<Value, Signal>;

// ─── Environment ─────────────────────────────────────────────────────────────

pub struct Env {
    pub parent: Option<EnvRef>,
    pub vars: HashMap<String, Value>,
    pub mutable: HashSet<String>,
    /// Variables declared with an owned-element collection type ([T'], {T'}, {K:T'}).
    /// Pushing/inserting into these invalidates the source variable of the element.
    pub owned_collections: HashSet<String>,
    /// Variables explicitly declared with a task-safe qualifier ('rc, 'static, 'copy, or ').
    /// These bypass the task-capture safety check even if their runtime value is a collection.
    pub task_safe_vars: HashSet<String>,
    /// Variables whose declared type has the Owned qualifier (T').
    /// When captured by a task, these are moved in (source invalidated).
    pub owned_vars: HashSet<String>,
    /// Variables declared as `var T'shared` — reassignable but NOT method-mutable.
    /// Arc<T> has no interior mutability: def methods are forbidden, req methods are fine.
    pub shared_bindings: HashSet<String>,
    /// Variables with interior mutability: `T'actor`, `T'guard`, `T'task`, `T'actor'task`, `T'guard'task`.
    /// `def` methods are allowed even on `let` bindings because the Mutex/RwLock provides the lock.
    pub actor_bindings: HashSet<String>,
    /// Variables declared with `lazy` — uninitialized until first `?=` assignment.
    /// After the first assignment the name is removed from this set (init-once semantics).
    pub lazy_vars: HashSet<String>,
    /// Variables whose *content* may be mutated — `def` calls, field writes,
    /// structural collection mutation (docs/book.md). Independent
    /// of `mutable` (which gates *reassignment*, `x = newval`, and still
    /// answers `true` for a plain `var` with no `mut` — see `is_mutable`'s
    /// doc): `var Point p` alone no longer implies `p.inc()` is legal, only
    /// `var mut Point p` (or bare/`let mut Point p`) does. Populated from
    /// whether the resolved *type* carries `mut`, not from `BindingKind` alone
    /// — see `Type::grants_mut`.
    pub content_mutable: HashSet<String>,
    /// A binding's explicit type annotation, when it has one (`let_stmt`/
    /// destructure only — params aren't tracked here). Lets a later
    /// `arr[i].method()` (or `dict[k].method()`) check the *element*/*value*
    /// type's own `mut` — `[mut Point] arr` vs plain `[Point] arr` — the same
    /// way `content_mutable` already gates a bare `arr.method()`/`recv.field`.
    pub declared_types: HashMap<String, Type>,
}

impl fmt::Debug for Env {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Env")
            .field("vars", &self.vars.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl Env {
    pub fn new_global() -> EnvRef {
        let env = Rc::new(RefCell::new(Env {
            parent: None,
            vars: HashMap::new(),
            mutable: HashSet::new(),
            owned_collections: HashSet::new(),
            task_safe_vars: HashSet::new(),
            owned_vars: HashSet::new(),
            shared_bindings: HashSet::new(),
            actor_bindings: HashSet::new(),
            lazy_vars: HashSet::new(),
            content_mutable: HashSet::new(),
            declared_types: HashMap::new(),
        }));
        register_stdlib(&env);
        env
    }

    pub fn child(parent: EnvRef) -> EnvRef {
        Rc::new(RefCell::new(Env {
            parent: Some(parent),
            vars: HashMap::new(),
            mutable: HashSet::new(),
            owned_collections: HashSet::new(),
            task_safe_vars: HashSet::new(),
            owned_vars: HashSet::new(),
            shared_bindings: HashSet::new(),
            actor_bindings: HashSet::new(),
            lazy_vars: HashSet::new(),
            content_mutable: HashSet::new(),
            declared_types: HashMap::new(),
        }))
    }

    pub fn all_bindings(&self) -> Vec<(String, Value)> {
        self.vars.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
    }

    /// Move a variable's value out of its slot, leaving `Value::Nil` behind.
    /// Unlike `get`, this does not clone — used to obtain exclusive ownership
    /// of a value (e.g. an array) so a mutating method can rewrite it in
    /// place (copy-on-write) instead of always deep-cloning. The caller must
    /// restore the slot (via `force_set`) before the value is observable again.
    pub fn take(&mut self, name: &str) -> Option<Value> {
        if let Some(slot) = self.vars.get_mut(name) {
            Some(std::mem::replace(slot, Value::Nil))
        } else if let Some(ref parent) = self.parent {
            parent.borrow_mut().take(name)
        } else {
            None
        }
    }

    pub fn get(&self, name: &str) -> Option<Value> {
        if let Some(v) = self.vars.get(name) {
            Some(v.clone())
        } else if let Some(ref parent) = self.parent {
            parent.borrow().get(name)
        } else {
            None
        }
    }

    /// Like `get`, but implements the implicit-`self` rule: walking outward, at each
    /// frame a local/parameter wins, then a field of that frame's `self`, and only
    /// then the enclosing (ultimately global) scope. The bool is `true` when the
    /// value came from a `self` field.
    pub fn get_with_self_fields(&self, name: &str) -> Option<(Value, bool)> {
        if let Some(v) = self.vars.get(name) {
            return Some((v.clone(), false));
        }
        if let Some(Value::Object(rc)) = self.vars.get("self") {
            if let Some((_, fv)) = rc.borrow().fields.iter().find(|(k, _)| k == name) {
                return Some((fv.clone(), true));
            }
        }
        match self.parent {
            Some(ref parent) => parent.borrow().get_with_self_fields(name),
            None => None,
        }
    }

    /// True when `name` resolves (per `get_with_self_fields`) to a `self` field.
    pub fn resolves_to_self_field(&self, name: &str) -> bool {
        matches!(self.get_with_self_fields(name), Some((_, true)))
    }

    /// Coerce assigned float/numeric literal to the variable's existing or declared float width.
    fn coerce_reassigned_float(&self, name: &str, value: Value) -> Value {
        let is_f32 = match self.vars.get(name) {
            Some(Value::Float32(_)) => true,
            _ => match self.declared_types.get(name).map(|t| strip_qualifiers(t.without_mut())) {
                Some(Type::Float32) => true,
                Some(Type::Named(n)) if matches!(n.as_str(), "float32" | "Float32" | "f32") => true,
                _ => false,
            },
        };
        if is_f32 {
            return match value {
                Value::Float64(f) => Value::Float32(f as f32),
                Value::Int(n) => Value::Float32(n as f32),
                other => other,
            };
        }
        let is_f16 = match self.vars.get(name) {
            Some(Value::Float16(_)) => true,
            _ => match self.declared_types.get(name).map(|t| strip_qualifiers(t.without_mut())) {
                Some(Type::Float16) => true,
                Some(Type::Named(n)) if matches!(n.as_str(), "float16" | "Float16" | "f16") => true,
                _ => false,
            },
        };
        if is_f16 {
            return match value {
                Value::Float64(f) => Value::Float16(half::f16::from_f64(f)),
                Value::Int(n) => Value::Float16(half::f16::from_f64(n as f64)),
                other => other,
            };
        }
        let is_f64 = match self.vars.get(name) {
            Some(Value::Float64(_)) => true,
            _ => match self.declared_types.get(name).map(|t| strip_qualifiers(t.without_mut())) {
                Some(Type::Float64) => true,
                Some(Type::Named(n)) if matches!(n.as_str(), "float" | "float64" | "Float" | "Float64" | "f64") => true,
                _ => false,
            },
        };
        if is_f64 {
            return match value {
                Value::Int(n) => Value::Float64(n as f64),
                other => other,
            };
        }
        value
    }

    /// Returns Err if the variable exists but is immutable, Ok(false) if not found, Ok(true) if set.
    #[allow(clippy::result_unit_err)]
    pub fn set(&mut self, name: &str, value: Value) -> Result<bool, ()> {
        if self.vars.contains_key(name) {
            // Lazy vars can be set once (they are in lazy_vars until first assignment).
            if self.lazy_vars.contains(name) {
                let final_value = self.coerce_reassigned_float(name, value);
                self.vars.insert(name.to_string(), final_value);
                self.lazy_vars.remove(name);
                return Ok(true);
            }
            if !self.mutable.contains(name) {
                return Err(());
            }
            let final_value = self.coerce_reassigned_float(name, value);
            self.vars.insert(name.to_string(), final_value);
            Ok(true)
        } else if let Some(ref parent) = self.parent {
            parent.borrow_mut().set(name, value)
        } else {
            Ok(false)
        }
    }

    /// Declare a `lazy` variable: stores Nil and marks it as pending initialization.
    pub fn define_lazy(&mut self, name: &str) {
        self.vars.insert(name.to_string(), Value::Nil);
        self.lazy_vars.insert(name.to_string());
        self.mutable.remove(name);
    }

    /// Returns true if the variable is a lazy binding pending its first `?=` assignment.
    pub fn is_lazy(&self, name: &str) -> bool {
        if self.vars.contains_key(name) {
            self.lazy_vars.contains(name)
        } else if let Some(ref parent) = self.parent {
            parent.borrow().is_lazy(name)
        } else {
            false
        }
    }

    pub fn define(&mut self, name: &str, value: Value) {
        self.vars.insert(name.to_string(), value);
        // Shadowing: if a previous `var`/content-mutable binding exists in this
        // scope, re-declaring with `let` must make it immutable both ways.
        self.mutable.remove(name);
        self.content_mutable.remove(name);
    }

    /// Update an existing variable bypassing the immutability check.
    /// Used to write back a mutated struct after a method call.
    pub fn force_set(&mut self, name: &str, value: Value) -> bool {
        if self.vars.contains_key(name) {
            self.vars.insert(name.to_string(), value);
            true
        } else if let Some(ref parent) = self.parent {
            parent.borrow_mut().force_set(name, value)
        } else {
            false
        }
    }

    pub fn define_mut(&mut self, name: &str, value: Value) {
        self.vars.insert(name.to_string(), value);
        self.mutable.insert(name.to_string());
    }

    /// `var T'shared` — reassignable but NOT method-mutable (Arc<T> has no interior mutability).
    pub fn define_shared_mut(&mut self, name: &str, value: Value) {
        self.vars.insert(name.to_string(), value);
        self.mutable.insert(name.to_string());
        self.shared_bindings.insert(name.to_string());
    }

    /// Collect all variable names visible in this scope and its parents.
    pub fn all_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.vars.keys().cloned().collect();
        if let Some(ref parent) = self.parent {
            names.extend(parent.borrow().all_names());
        }
        names
    }

    /// True if the binding has interior mutability (`T'actor`, `T'guard`, task variants).
    /// `def` methods are allowed even on `let` bindings.
    pub fn is_actor(&self, name: &str) -> bool {
        if self.vars.contains_key(name) {
            self.actor_bindings.contains(name)
        } else if let Some(ref parent) = self.parent {
            parent.borrow().is_actor(name)
        } else {
            false
        }
    }

    pub fn mark_actor(&mut self, name: &str) {
        self.actor_bindings.insert(name.to_string());
    }

    /// True if the binding was declared as `var T'shared` (reassignable, not method-mutable).
    pub fn is_shared(&self, name: &str) -> bool {
        if self.vars.contains_key(name) {
            self.shared_bindings.contains(name)
        } else if let Some(ref parent) = self.parent {
            parent.borrow().is_shared(name)
        } else {
            false
        }
    }

    /// Remove a variable after ownership transfer.
    pub fn invalidate(&mut self, name: &str) {
        if self.vars.remove(name).is_some() {
            self.mutable.remove(name);
            self.owned_collections.remove(name);
            self.task_safe_vars.remove(name);
            self.owned_vars.remove(name);
            self.shared_bindings.remove(name);
            self.actor_bindings.remove(name);
            self.content_mutable.remove(name);
        } else if let Some(ref parent) = self.parent {
            parent.borrow_mut().invalidate(name);
        }
    }

    /// Mark a variable as moved: keep the name in scope so reads produce a "use of moved value"
    /// error instead of the less informative "undefined variable" error.
    ///
    /// Deliberately does NOT touch `mutable` (rebind permission) — moved just
    /// means the old value is gone, not that the binding itself became
    /// permanently immutable. A `var` binding must stay reassignable via a
    /// plain `name = <expr>` even after being moved-from (this mirrors real
    /// Rust: writing a fresh value into an already-moved `mut` binding is
    /// legal). Only `content_mutable` is cleared, since `def` calls / field
    /// writes / structural mutation on the now-gone old value make no sense
    /// until a fresh value is assigned back in.
    pub fn set_moved(&mut self, name: &str) {
        if self.vars.contains_key(name) {
            self.vars.insert(name.to_string(), Value::Moved(name.to_string()));
            self.content_mutable.remove(name);
        } else if let Some(ref parent) = self.parent {
            parent.borrow_mut().set_moved(name);
        }
    }

    /// Returns true if `name` was declared with `var` (mutable), false if `let` (immutable).
    /// Returns true if not found (treat unknown as mutable for bare assignment contexts).
    ///
    /// **Rebindability only** — no longer the gate for `def` calls/field writes/
    /// collection mutation; see `is_content_mutable` for that (they used to be
    /// the same flag, before `mut`/`var` mutability came from the *type*
    /// rather than the binding keyword alone — see docs/book.md's
    /// "Variables and Mutability" chapter).
    pub fn is_mutable(&self, name: &str) -> bool {
        if self.vars.contains_key(name) {
            self.mutable.contains(name)
        } else if let Some(ref parent) = self.parent {
            parent.borrow().is_mutable(name)
        } else {
            true // not found — treat as mutable (bare assignment will define it)
        }
    }

    /// Mark a variable as content-mutable — see `content_mutable`'s doc. Called
    /// alongside `define`/`define_mut` wherever a binding's resolved type grants
    /// `mut` (`Type::grants_mut`), independent of whether the binding itself is
    /// rebindable.
    pub fn mark_content_mutable(&mut self, name: &str) {
        self.content_mutable.insert(name.to_string());
    }

    /// Returns true if `def` calls / field writes / structural collection
    /// mutation are permitted on `name` — see `content_mutable`'s doc. Returns
    /// true if not found, matching `is_mutable`'s "treat unknown as permissive"
    /// convention (bare assignment / dynamically-defined names).
    pub fn is_content_mutable(&self, name: &str) -> bool {
        if self.vars.contains_key(name) {
            self.content_mutable.contains(name)
        } else if let Some(ref parent) = self.parent {
            parent.borrow().is_content_mutable(name)
        } else {
            true
        }
    }

    /// Record a binding's explicit type annotation — see `declared_types`'s doc.
    pub fn mark_declared_type(&mut self, name: &str, ty: Type) {
        self.declared_types.insert(name.to_string(), ty);
    }

    /// Returns the binding's explicit type annotation, if one was recorded —
    /// see `declared_types`'s doc. `None` for an inferred-type binding, a
    /// param, or an unresolved name (never treated as a hard error — callers
    /// fall back to the permissive default, matching `is_content_mutable`).
    pub fn get_declared_type(&self, name: &str) -> Option<Type> {
        if self.vars.contains_key(name) {
            self.declared_types.get(name).cloned()
        } else if let Some(ref parent) = self.parent {
            parent.borrow().get_declared_type(name)
        } else {
            None
        }
    }

    /// Records the statically known collection type of an untyped binding (`mut arr = [T()]`,
    /// `mut arr = make()`), or clears a stale one: the compiled program's element-read copy rule
    /// follows the collection's type, annotated or not. Kept under a key no source name can have.
    pub fn set_inferred_type(&mut self, name: &str, ty: Option<Type>) {
        let key = format!("\u{1}t:{name}");
        match ty {
            Some(t) => { self.declared_types.insert(key, t); }
            None => { self.declared_types.remove(&key); }
        }
    }

    /// Marks an untyped binding whose initializer is statically an optional (`let x = arr.first()`),
    /// or clears a stale mark. Optionals carry no tag at run time (`nil` or the bare value), so
    /// this is what lets `"{x:?}"` render `Some(3)`/`None` like the compiled program. Kept under
    /// a key no source name can have.
    pub fn set_inferred_optional(&mut self, name: &str, optional: bool) {
        let key = format!("\u{1}o:{name}");
        if optional {
            self.declared_types.insert(key, Type::Optional(Box::new(Type::Named("\u{1}any".into()))));
        } else {
            self.declared_types.remove(&key);
        }
    }

    pub fn is_inferred_optional(&self, name: &str) -> bool {
        if self.vars.contains_key(name) {
            self.declared_types.contains_key(&format!("\u{1}o:{name}"))
        } else if let Some(ref parent) = self.parent {
            parent.borrow().is_inferred_optional(name)
        } else {
            false
        }
    }

    pub fn get_inferred_type(&self, name: &str) -> Option<Type> {
        if self.vars.contains_key(name) {
            self.declared_types.get(&format!("\u{1}t:{name}")).cloned()
        } else if let Some(ref parent) = self.parent {
            parent.borrow().get_inferred_type(name)
        } else {
            None
        }
    }

    /// Mark a variable as having an Owned qualifier (T') — move semantics when captured by task.
    pub fn mark_owned_var(&mut self, name: &str) {
        if self.vars.contains_key(name) {
            self.owned_vars.insert(name.to_string());
        } else if let Some(ref parent) = self.parent {
            parent.borrow_mut().mark_owned_var(name);
        }
    }

    /// Check if a variable was declared with the Owned qualifier.
    pub fn is_owned_var(&self, name: &str) -> bool {
        if self.owned_vars.contains(name) {
            true
        } else if let Some(ref parent) = self.parent {
            parent.borrow().is_owned_var(name)
        } else {
            false
        }
    }

    /// Mark a variable as task-safe (declared with 'rc, 'static, or 'copy qualifier).
    pub fn mark_task_safe(&mut self, name: &str) {
        if self.vars.contains_key(name) {
            self.task_safe_vars.insert(name.to_string());
        } else if let Some(ref parent) = self.parent {
            parent.borrow_mut().mark_task_safe(name);
        }
    }

    /// Check if a variable was declared task-safe.
    pub fn is_task_safe_var(&self, name: &str) -> bool {
        if self.task_safe_vars.contains(name) {
            true
        } else if let Some(ref parent) = self.parent {
            parent.borrow().is_task_safe_var(name)
        } else {
            false
        }
    }

    /// Mark a variable as an owned-element collection.
    pub fn mark_owned_collection(&mut self, name: &str) {
        if self.vars.contains_key(name) {
            self.owned_collections.insert(name.to_string());
        } else if let Some(ref parent) = self.parent {
            parent.borrow_mut().mark_owned_collection(name);
        }
    }

    /// Check if a variable is a known owned-element collection.
    pub fn is_owned_collection(&self, name: &str) -> bool {
        if self.owned_collections.contains(name) {
            true
        } else if let Some(ref parent) = self.parent {
            parent.borrow().is_owned_collection(name)
        } else {
            false
        }
    }
}

// ─── Stdlib ──────────────────────────────────────────────────────────────────

/// Defines a global fixed-width integer conversion builtin (`int8()`, `uint16()`, …).
/// Mirrors the hand-written `uint8()` builtin, generalized via `TryFrom` (implemented
/// by std for every pair among the fixed-width integer primitives) so one macro body
/// covers both signed and unsigned target widths.
macro_rules! define_int_conv_builtin {
    ($e:expr, $name:literal, $variant:ident, $ty:ty) => {
        $e.define($name, Value::NativeFn {
            name: $name.into(),
            func: |args, line| {
                if args.len() != 1 {
                    return Err(err(concat!($name, "() takes 1 argument"), line));
                }
                match &args[0] {
                    Value::$variant(n) => Ok(Value::$variant(*n)),
                    Value::Int(n) => <$ty>::try_from(*n)
                        .map(Value::$variant)
                        .map_err(|_| err(format!("cannot convert Int {} to {} (out of range)", n, $name), line)),
                    Value::Uint(n) => <$ty>::try_from(*n)
                        .map(Value::$variant)
                        .map_err(|_| err(format!("cannot convert Uint {} to {} (out of range)", n, $name), line)),
                    Value::Float64(f) => {
                        if *f < <$ty>::MIN as f64 || *f > <$ty>::MAX as f64 {
                            Err(err(format!("cannot convert Float to {} (out of range)", $name), line))
                        } else {
                            Ok(Value::$variant(*f as $ty))
                        }
                    }
                    Value::Float32(f) => {
                        let fw = *f as f64;
                        if fw < (<$ty>::MIN as f64) || fw > (<$ty>::MAX as f64) {
                            Err(err(format!("cannot convert Float32 to {} (out of range)", $name), line))
                        } else {
                            Ok(Value::$variant(*f as $ty))
                        }
                    }
                    Value::Float16(f) => {
                        let fw = f.to_f32() as f64;
                        if fw < (<$ty>::MIN as f64) || fw > (<$ty>::MAX as f64) {
                            Err(err(format!("cannot convert Float16 to {} (out of range)", $name), line))
                        } else {
                            Ok(Value::$variant(f.to_f32() as $ty))
                        }
                    }
                    Value::Str(s) => s.trim().parse::<$ty>()
                        .map(Value::$variant)
                        .map_err(|_| err(format!("cannot convert '{}' to {}", s, $name), line)),
                    Value::Bool(b) => Ok(Value::$variant(if *b { 1 as $ty } else { 0 as $ty })),
                    other => Err(err(format!("cannot convert {} to {}", other.type_name(), $name), line)),
                }
            },
        });
    };
}

/// Defines a global fixed-width float conversion builtin (`float32()`, `float64()`).
/// Same role as `define_int_conv_builtin!` for the integer family, but floats have no
/// `TryFrom`-based range check to reuse (`f32`/`f64` accept every finite input via a
/// plain `as` narrowing, saturating on overflow — Rust's own `as f32` semantics,
/// inherited unchanged per docs/float-width-types.md §4) — hence a separate macro
/// rather than a generic parameter on the integer one above.
macro_rules! define_float_conv_builtin {
    ($e:expr, $name:literal, $variant:ident, $ty:ty) => {
        $e.define($name, Value::NativeFn {
            name: $name.into(),
            func: |args, line| {
                if args.len() != 1 {
                    return Err(err(concat!($name, "() takes 1 argument"), line));
                }
                match &args[0] {
                    // Both Float64 and Float32 are matched here — when `$variant` is
                    // one of them, that arm alone already covers the identity case
                    // (`*f as $ty` is a no-op cast to itself), so no separate
                    // `Value::$variant(f) => Ok(Value::$variant(*f))` arm is needed.
                    Value::Float64(f) => Ok(Value::$variant(*f as $ty)),
                    Value::Float16(f) => Ok(Value::$variant(f.to_f32() as $ty)),
                    Value::Float32(f) => Ok(Value::$variant(*f as $ty)),
                    Value::Int(n)   => Ok(Value::$variant(*n as $ty)),
                    Value::Uint(n)  => Ok(Value::$variant(*n as $ty)),
                    Value::Uint8(n) => Ok(Value::$variant(*n as $ty)),
                    Value::Int8(n)  => Ok(Value::$variant(*n as $ty)),
                    Value::Int16(n) => Ok(Value::$variant(*n as $ty)),
                    Value::Int32(n) => Ok(Value::$variant(*n as $ty)),
                    Value::Int64(n) => Ok(Value::$variant(*n as $ty)),
                    Value::Int128(n) => Ok(Value::$variant(*n as $ty)),
                    Value::Uint16(n) => Ok(Value::$variant(*n as $ty)),
                    Value::Uint32(n) => Ok(Value::$variant(*n as $ty)),
                    Value::Uint64(n) => Ok(Value::$variant(*n as $ty)),
                    Value::Uint128(n) => Ok(Value::$variant(*n as $ty)),
                    Value::Bool(b)  => Ok(Value::$variant(if *b { 1.0 } else { 0.0 })),
                    Value::Str(s) => s.trim().parse::<$ty>()
                        .map(Value::$variant)
                        .map_err(|_| err(format!("cannot convert '{}' to {}", s, $name), line)),
                    other => Err(err(format!("cannot convert {} to {}", other.type_name(), $name), line)),
                }
            },
        });
    };
}

fn register_io_and_diagnostics_builtins(e: &mut Env) {
    e.define("print", Value::NativeFn {
        name: "print".into(),
        func: |args, line| {
            // Positional: `print "{}", expr` — first arg is a format string with `{}`
            if args.len() >= 2
                && matches!(&args[0], Value::Str(_)) {
                    println!("{}", Interpreter::macro_format(args, line)?);
                    return Ok(Value::Nil);
                }
            let parts: Vec<String> = args.iter().map(|v| format!("{}", v)).collect();
            println!("{}", parts.join(" "));
            Ok(Value::Nil)
        },
    });

    e.define("write", Value::NativeFn {
        name: "write".into(),
        func: |args, line| {
            // Positional: `write "{}", expr` — first arg is a format string with `{}`
            if args.len() >= 2
                && matches!(&args[0], Value::Str(_)) {
                    print!("{}", Interpreter::macro_format(args, line)?);
                    return Ok(Value::Nil);
                }
            let parts: Vec<String> = args.iter().map(|v| format!("{}", v)).collect();
            print!("{}", parts.join(" "));
            Ok(Value::Nil)
        },
    });

    // Log-level builtins: print to stderr with a level prefix.
    // In transpiled code these map to `log::error!` / `log::warn!` / etc.
    fn log_format(prefix: &str, args: &[Value], line: usize) -> Result<Value, Signal> {
        let msg = if args.len() >= 2 {
            if matches!(&args[0], Value::Str(_)) {
                Interpreter::macro_format(args, line)?
            } else {
                args.iter().map(|v| format!("{}", v)).collect::<Vec<_>>().join(" ")
            }
        } else {
            args.iter().map(|v| format!("{}", v)).collect::<Vec<_>>().join(" ")
        };
        eprintln!("[{}] {}", prefix, msg);
        Ok(Value::Nil)
    }
    e.define("error", Value::NativeFn {
        name: "error".into(),
        func: |args, line| log_format("ERROR", args, line),
    });
    e.define("warn", Value::NativeFn {
        name: "warn".into(),
        func: |args, line| log_format("WARN", args, line),
    });
    e.define("info", Value::NativeFn {
        name: "info".into(),
        func: |args, line| log_format("INFO", args, line),
    });
    e.define("debug", Value::NativeFn {
        name: "debug".into(),
        func: |args, line| log_format("DEBUG", args, line),
    });
    e.define("trace", Value::NativeFn {
        name: "trace".into(),
        func: |args, line| log_format("TRACE", args, line),
    });

    e.define("len", Value::NativeFn {
        name: "len".into(),
        func: |args, line| {
            if args.len() != 1 {
                return Err(err("len() takes 1 argument", line));
            }
            match &args[0] {
                Value::Str(s) => Ok(Value::Int(s.chars().count() as i64)),
                Value::Array(a) => Ok(Value::Int(a.len() as i64)),
                Value::ByteArray(a) => Ok(Value::Int(a.len() as i64)),
                Value::IntArray(a) => Ok(Value::Int(a.len() as i64)),
                Value::FloatArray(a) => Ok(Value::Int(a.len() as i64)),
                Value::Dict(d) => Ok(Value::Int(d.len() as i64)),
                Value::Set(s) => Ok(Value::Int(s.len() as i64)),
                Value::Tuple(t) => Ok(Value::Int(t.len() as i64)),
                other => Err(err(format!("len() not supported for {}", other.type_name()), line)),
            }
        },
    });

    e.define("assert", Value::NativeFn {
        name: "assert".into(),
        func: |args, line| {
            if args.is_empty() {
                return Err(err("assert() takes at least 1 argument", line));
            }
            match &args[0] {
                Value::Bool(true) => Ok(Value::Nil),
                Value::Bool(false) => {
                    let msg = if args.len() > 1 {
                        format!("{}", args[1])
                    } else {
                        "assertion failed".to_string()
                    };
                    Err(err(msg, line))
                }
                other => Err(err(format!("assert() requires Bool, got {}", other.type_name()), line)),
            }
        },
    });

    e.define("assert_eq", Value::NativeFn {
        name: "assert_eq".into(),
        func: |args, line| {
            if args.len() < 2 {
                return Err(err("assert_eq() takes 2 arguments", line));
            }
            if Interpreter::values_equal(&args[0], &args[1]) {
                Ok(Value::Void)
            } else {
                let msg = if args.len() > 2 {
                    format!("{}: expected {} == {}", args[2], args[0], args[1])
                } else {
                    format!("assertion failed: {} != {}", args[0], args[1])
                };
                Err(err(msg, line))
            }
        },
    });

    e.define("assert_neq", Value::NativeFn {
        name: "assert_neq".into(),
        func: |args, line| {
            if args.len() < 2 {
                return Err(err("assert_neq() takes 2 arguments", line));
            }
            if !Interpreter::values_equal(&args[0], &args[1]) {
                Ok(Value::Void)
            } else {
                let msg = if args.len() > 2 {
                    format!("{}: expected {} != {}", args[2], args[0], args[1])
                } else {
                    format!("assertion failed: both sides equal {}", args[0])
                };
                Err(err(msg, line))
            }
        },
    });

    // `panic(message)` — unconditional fatal error, not catchable by try/catch.
    e.define("panic", Value::NativeFn {
        name: "panic".into(),
        func: |args, line| {
            let msg = if args.is_empty() {
                "explicit panic".to_string()
            } else {
                format!("{}", args[0])
            };
            Err(err(format!("panic: {}", msg), line))
        },
    });
}

fn register_numeric_conversion_builtins(e: &mut Env) {
    e.define("int", Value::NativeFn {
        name: "int".into(),
        func: |args, line| {
            if args.len() != 1 {
                return Err(err("int() takes 1 argument", line));
            }
            match &args[0] {
                Value::Int(n) => Ok(Value::Int(*n)),
                Value::Uint(n) => Ok(Value::Int(*n as i64)),
                Value::Uint8(n) => Ok(Value::Int(*n as i64)),
                Value::Int8(n) => Ok(Value::Int(*n as i64)),
                Value::Int16(n) => Ok(Value::Int(*n as i64)),
                Value::Int32(n) => Ok(Value::Int(*n as i64)),
                Value::Int64(n) => Ok(Value::Int(*n)),
                Value::Int128(n) => Ok(Value::Int(*n as i64)),
                Value::Uint16(n) => Ok(Value::Int(*n as i64)),
                Value::Uint32(n) => Ok(Value::Int(*n as i64)),
                Value::Uint64(n) => Ok(Value::Int(*n as i64)),
                Value::Uint128(n) => Ok(Value::Int(*n as i64)),
                Value::Float64(f) => Ok(Value::Int(*f as i64)),
                Value::Float16(f) => Ok(Value::Int(f.to_f32() as i64)),
                // float32 was missing from every conversion/math builtin below (this one
                // included) — added while fixing examples/mandelbrot_gpu.br, which passes
                // a `float32` (mandatory for a `--target metal` kernel field — MSL has no
                // native `double`) through `int(...)`. The exhaustive per-width match arms
                // above only ever handled `Float64`.
                Value::Float32(f) => Ok(Value::Int(*f as i64)),
                Value::Str(s) => s.trim().parse::<i64>()
                    .map(Value::Int)
                    .map_err(|_| err(format!("cannot convert '{}' to Int", s), line)),
                Value::Bool(b) => Ok(Value::Int(if *b { 1 } else { 0 })),
                other => Err(err(format!("cannot convert {} to Int", other.type_name()), line)),
            }
        },
    });

    e.define("uint", Value::NativeFn {
        name: "uint".into(),
        func: |args, line| {
            if args.len() != 1 {
                return Err(err("uint() takes 1 argument", line));
            }
            match &args[0] {
                Value::Uint(n) => Ok(Value::Uint(*n)),
                Value::Uint8(n) => Ok(Value::Uint(*n as u64)),
                Value::Uint16(n) => Ok(Value::Uint(*n as u64)),
                Value::Uint32(n) => Ok(Value::Uint(*n as u64)),
                Value::Uint64(n) => Ok(Value::Uint(*n)),
                Value::Uint128(n) => Ok(Value::Uint(*n as u64)),
                Value::Int(n) => {
                    if *n < 0 { Err(err(format!("cannot convert negative Int {} to Uint", n), line)) }
                    else { Ok(Value::Uint(*n as u64)) }
                }
                Value::Int8(n) => {
                    if *n < 0 { Err(err(format!("cannot convert negative Int8 {} to Uint", n), line)) }
                    else { Ok(Value::Uint(*n as u64)) }
                }
                Value::Int16(n) => {
                    if *n < 0 { Err(err(format!("cannot convert negative Int16 {} to Uint", n), line)) }
                    else { Ok(Value::Uint(*n as u64)) }
                }
                Value::Int32(n) => {
                    if *n < 0 { Err(err(format!("cannot convert negative Int32 {} to Uint", n), line)) }
                    else { Ok(Value::Uint(*n as u64)) }
                }
                Value::Int64(n) => {
                    if *n < 0 { Err(err(format!("cannot convert negative Int64 {} to Uint", n), line)) }
                    else { Ok(Value::Uint(*n as u64)) }
                }
                Value::Int128(n) => {
                    if *n < 0 { Err(err(format!("cannot convert negative Int128 {} to Uint", n), line)) }
                    else { Ok(Value::Uint(*n as u64)) }
                }
                Value::Float64(f) => {
                    if *f < 0.0 { Err(err("cannot convert negative Float to Uint".to_string(), line)) }
                    else { Ok(Value::Uint(*f as u64)) }
                }
                Value::Float16(f) => {
                    let f = f.to_f32();
                    if f < 0.0 { Err(err("cannot convert negative Float16 to Uint".to_string(), line)) }
                    else { Ok(Value::Uint(f as u64)) }
                }
                Value::Float32(f) => {
                    if *f < 0.0 { Err(err("cannot convert negative Float32 to Uint".to_string(), line)) }
                    else { Ok(Value::Uint(*f as u64)) }
                }
                Value::Str(s) => s.trim().parse::<u64>()
                    .map(Value::Uint)
                    .map_err(|_| err(format!("cannot convert '{}' to Uint", s), line)),
                Value::Bool(b) => Ok(Value::Uint(if *b { 1 } else { 0 })),
                other => Err(err(format!("cannot convert {} to Uint", other.type_name()), line)),
            }
        },
    });

    e.define("uint8", Value::NativeFn {
        name: "uint8".into(),
        func: |args, line| {
            if args.len() != 1 {
                return Err(err("uint8() takes 1 argument", line));
            }
            match &args[0] {
                Value::Uint8(n) => Ok(Value::Uint8(*n)),
                Value::Int(n) => {
                    if *n < 0 || *n > 255 { Err(err(format!("cannot convert Int {} to Uint8 (out of 0..=255 range)", n), line)) }
                    else { Ok(Value::Uint8(*n as u8)) }
                }
                Value::Uint(n) => {
                    if *n > 255 { Err(err(format!("cannot convert Uint {} to Uint8 (out of 0..=255 range)", n), line)) }
                    else { Ok(Value::Uint8(*n as u8)) }
                }
                Value::Float64(f) => {
                    if *f < 0.0 || *f > 255.0 { Err(err("cannot convert Float to Uint8 (out of 0..=255 range)".to_string(), line)) }
                    else { Ok(Value::Uint8(*f as u8)) }
                }
                Value::Float16(f) => {
                    let f = f.to_f32();
                    if !(0.0..=255.0).contains(&f) { Err(err("cannot convert Float16 to Uint8 (out of 0..=255 range)".to_string(), line)) }
                    else { Ok(Value::Uint8(f as u8)) }
                }
                Value::Float32(f) => {
                    if !(0.0..=255.0).contains(f) { Err(err("cannot convert Float32 to Uint8 (out of 0..=255 range)".to_string(), line)) }
                    else { Ok(Value::Uint8(*f as u8)) }
                }
                Value::Str(s) => s.trim().parse::<u8>()
                    .map(Value::Uint8)
                    .map_err(|_| err(format!("cannot convert '{}' to Uint8", s), line)),
                Value::Bool(b) => Ok(Value::Uint8(if *b { 1 } else { 0 })),
                other => Err(err(format!("cannot convert {} to Uint8", other.type_name()), line)),
            }
        },
    });

    define_int_conv_builtin!(e, "int8", Int8, i8);
    define_int_conv_builtin!(e, "int16", Int16, i16);
    define_int_conv_builtin!(e, "int32", Int32, i32);
    define_int_conv_builtin!(e, "int64", Int64, i64);
    define_int_conv_builtin!(e, "int128", Int128, i128);
    define_int_conv_builtin!(e, "uint16", Uint16, u16);
    define_int_conv_builtin!(e, "uint32", Uint32, u32);
    define_int_conv_builtin!(e, "uint64", Uint64, u64);
    define_int_conv_builtin!(e, "uint128", Uint128, u128);

    e.define("float", Value::NativeFn {
        name: "float".into(),
        func: |args, line| {
            if args.len() != 1 {
                return Err(err("float() takes 1 argument", line));
            }
            match &args[0] {
                Value::Float64(f) => Ok(Value::Float64(*f)),
                Value::Float16(f) => Ok(Value::Float64(f.to_f32() as f64)),
                Value::Int(n)   => Ok(Value::Float64(*n as f64)),
                Value::Uint(n)  => Ok(Value::Float64(*n as f64)),
                Value::Uint8(n) => Ok(Value::Float64(*n as f64)),
                Value::Int8(n)  => Ok(Value::Float64(*n as f64)),
                Value::Int16(n) => Ok(Value::Float64(*n as f64)),
                Value::Int32(n) => Ok(Value::Float64(*n as f64)),
                Value::Int64(n) => Ok(Value::Float64(*n as f64)),
                Value::Int128(n) => Ok(Value::Float64(*n as f64)),
                Value::Uint16(n) => Ok(Value::Float64(*n as f64)),
                Value::Uint32(n) => Ok(Value::Float64(*n as f64)),
                Value::Uint64(n) => Ok(Value::Float64(*n as f64)),
                Value::Uint128(n) => Ok(Value::Float64(*n as f64)),
                Value::Bool(b)  => Ok(Value::Float64(if *b { 1.0 } else { 0.0 })),
                Value::Str(s) => s.trim().parse::<f64>()
                    .map(Value::Float64)
                    .map_err(|_| err(format!("cannot convert '{}' to Float", s), line)),
                other => Err(err(format!("cannot convert {} to Float", other.type_name()), line)),
            }
        },
    });

    define_float_conv_builtin!(e, "float32", Float32, f32);
    define_float_conv_builtin!(e, "float64", Float64, f64);
    e.define("float16", Value::NativeFn {
        name: "float16".into(),
        func: |args, line| {
            if args.len() != 1 {
                return Err(err("float16() takes 1 argument", line));
            }
            let value = match &args[0] {
                Value::Float16(n) => return Ok(Value::Float16(*n)),
                Value::Float64(n) => *n as f32,
                Value::Float32(n) => *n,
                Value::Int(n) => *n as f32,
                Value::Uint(n) => *n as f32,
                Value::Uint8(n) => *n as f32,
                Value::Int8(n) => *n as f32,
                Value::Int16(n) => *n as f32,
                Value::Int32(n) => *n as f32,
                Value::Int64(n) => *n as f32,
                Value::Int128(n) => *n as f32,
                Value::Uint16(n) => *n as f32,
                Value::Uint32(n) => *n as f32,
                Value::Uint64(n) => *n as f32,
                Value::Uint128(n) => *n as f32,
                Value::Bool(n) => if *n { 1.0 } else { 0.0 },
                Value::Str(s) => s.trim().parse::<f32>().map_err(|_| {
                    err(format!("cannot convert '{}' to float16", s), line)
                })?,
                other => return Err(err(
                    format!("cannot convert {} to float16", other.type_name()),
                    line,
                )),
            };
            Ok(Value::Float16(half::f16::from_f32(value)))
        },
    });
}

fn register_string_and_math_builtins(e: &mut Env) {
    e.define("str", Value::NativeFn {
        name: "str".into(),
        func: |args, line| {
            if args.is_empty() {
                return Err(err("str() takes at least 1 argument", line));
            }
            // String first arg → formatting (like format())
            if matches!(&args[0], Value::Str(_)) {
                return Ok(Value::Str(Interpreter::macro_format(args, line)?));
            }
            // Single non-string arg → conversion
            if args.len() != 1 {
                return Err(err("str() takes 1 argument for conversion", line));
            }
            Ok(Value::Str(format!("{}", args[0])))
        },
    });

    e.define("min", Value::NativeFn {
        name: "min".into(),
        func: |args, line| {
            if args.len() == 1 {
                // min(array)
                match &args[0] {
                    Value::Array(arr) => Ok(arr.iter().min_by(|a, b| match (a, b) {
                        (Value::Int(x), Value::Int(y)) => x.cmp(y),
                        (Value::Float16(x), Value::Float16(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float64(x), Value::Float64(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float32(x), Value::Float32(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        _ => eval_expr::numeric_order(a, b).unwrap_or(std::cmp::Ordering::Equal),
                    }).cloned().unwrap_or(Value::Nil)),
                    Value::IntArray(arr) => Ok(arr.iter().min().copied().map(Value::Int).unwrap_or(Value::Nil)),
                    Value::FloatArray(arr) => Ok(arr.iter().cloned()
                        .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                        .map(Value::Float64).unwrap_or(Value::Nil)),
                    _ => Err(Signal::Error(RuntimeError { message: "min: expected array or two values".into(), line, col: 0, len: 0, file: None })),
                }
            } else {
                // min(a, b)
                let a = args.first().cloned().unwrap_or(Value::Nil);
                let b = args.get(1).cloned().unwrap_or(Value::Nil);
                match (&a, &b) {
                    (Value::Int(x), Value::Int(y)) => Ok(if x <= y { a } else { b }),
                    (Value::Float16(x), Value::Float16(y)) => Ok(if x <= y { a } else { b }),
                    (Value::Int(x), Value::Float16(y)) => Ok(if half::f16::from_f32(*x as f32) <= *y { a } else { b }),
                    (Value::Float16(x), Value::Int(y)) => Ok(if *x <= half::f16::from_f32(*y as f32) { a } else { b }),
                    (Value::Float64(x), Value::Float64(y)) => Ok(if x <= y { a } else { b }),
                    (Value::Float32(x), Value::Float32(y)) => Ok(if x <= y { a } else { b }),
                    (Value::Int(x), Value::Float64(y)) => Ok(if (*x as f64) <= *y { a } else { b }),
                    (Value::Float64(x), Value::Int(y)) => Ok(if *x <= (*y as f64) { a } else { b }),
                    (Value::Int(x), Value::Float32(y)) => Ok(if (*x as f32) <= *y { a } else { b }),
                    (Value::Float32(x), Value::Int(y)) => Ok(if *x <= (*y as f32) { a } else { b }),
                    // Any other pair of numbers: sized integers, or floats of two widths.
                    _ => match eval_expr::numeric_order(&a, &b) {
                        Some(ord) => Ok(if ord != std::cmp::Ordering::Greater { a } else { b }),
                        None => Err(Signal::Error(RuntimeError { message: "min: expected numbers".into(), line, col: 0, len: 0, file: None })),
                    },
                }
            }
        },
    });
    e.define("max", Value::NativeFn {
        name: "max".into(),
        func: |args, line| {
            if args.len() == 1 {
                match &args[0] {
                    Value::Array(arr) => Ok(arr.iter().max_by(|a, b| match (a, b) {
                        (Value::Int(x), Value::Int(y)) => x.cmp(y),
                        (Value::Float16(x), Value::Float16(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float64(x), Value::Float64(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float32(x), Value::Float32(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        _ => eval_expr::numeric_order(a, b).unwrap_or(std::cmp::Ordering::Equal),
                    }).cloned().unwrap_or(Value::Nil)),
                    Value::IntArray(arr) => Ok(arr.iter().max().copied().map(Value::Int).unwrap_or(Value::Nil)),
                    Value::FloatArray(arr) => Ok(arr.iter().cloned()
                        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                        .map(Value::Float64).unwrap_or(Value::Nil)),
                    _ => Err(Signal::Error(RuntimeError { message: "max: expected array or two values".into(), line, col: 0, len: 0, file: None })),
                }
            } else {
                let a = args.first().cloned().unwrap_or(Value::Nil);
                let b = args.get(1).cloned().unwrap_or(Value::Nil);
                match (&a, &b) {
                    (Value::Int(x), Value::Int(y)) => Ok(if x >= y { a } else { b }),
                    (Value::Float16(x), Value::Float16(y)) => Ok(if x >= y { a } else { b }),
                    (Value::Int(x), Value::Float16(y)) => Ok(if half::f16::from_f32(*x as f32) >= *y { a } else { b }),
                    (Value::Float16(x), Value::Int(y)) => Ok(if *x >= half::f16::from_f32(*y as f32) { a } else { b }),
                    (Value::Float64(x), Value::Float64(y)) => Ok(if x >= y { a } else { b }),
                    (Value::Float32(x), Value::Float32(y)) => Ok(if x >= y { a } else { b }),
                    (Value::Int(x), Value::Float64(y)) => Ok(if (*x as f64) >= *y { a } else { b }),
                    (Value::Float64(x), Value::Int(y)) => Ok(if *x >= (*y as f64) { a } else { b }),
                    (Value::Int(x), Value::Float32(y)) => Ok(if (*x as f32) >= *y { a } else { b }),
                    (Value::Float32(x), Value::Int(y)) => Ok(if *x >= (*y as f32) { a } else { b }),
                    // Any other pair of numbers: sized integers, or floats of two widths.
                    _ => match eval_expr::numeric_order(&a, &b) {
                        Some(ord) => Ok(if ord != std::cmp::Ordering::Less { a } else { b }),
                        None => Err(Signal::Error(RuntimeError { message: "max: expected numbers".into(), line, col: 0, len: 0, file: None })),
                    },
                }
            }
        },
    });
    e.define("abs", Value::NativeFn {
        name: "abs".into(),
        func: |args, line| match args.first() {
            Some(Value::Int(n)) => Ok(Value::Int(n.abs())),
            Some(Value::Float64(f)) => Ok(Value::Float64(f.abs())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().abs()))),
            // float32/float64 are distinct runtime types with the same method surface
            // (docs/float-width-types.md §8) — a `float32`-typed value reaching this
            // free-function form (as opposed to `x.abs()`, handled in methods.rs) must
            // keep its width, not error out as "not a number".
            Some(Value::Float32(f)) => Ok(Value::Float32(f.abs())),
            _ => Err(Signal::Error(RuntimeError { message: "abs: expected number".into(), line, col: 0, len: 0, file: None })),
        },
    });
    e.define("floor", Value::NativeFn {
        name: "floor".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Int(f.floor() as i64)),
            Some(Value::Float16(f)) => Ok(Value::Int(f.to_f32().floor() as i64)),
            Some(Value::Int(n)) => Ok(Value::Int(*n)),
            // Same int-typed no-op family as the Float64/Int arms above (see
            // `validator::kernel`'s doc comment on FLOAT_MATH_FNS) — a float32
            // input truncates to an Int the same way a float64 one does.
            Some(Value::Float32(f)) => Ok(Value::Int(f.floor() as i64)),
            _ => Err(Signal::Error(RuntimeError { message: "floor: expected number".into(), line, col: 0, len: 0, file: None })),
        },
    });
    e.define("ceil", Value::NativeFn {
        name: "ceil".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Int(f.ceil() as i64)),
            Some(Value::Float16(f)) => Ok(Value::Int(f.to_f32().ceil() as i64)),
            Some(Value::Int(n)) => Ok(Value::Int(*n)),
            Some(Value::Float32(f)) => Ok(Value::Int(f.ceil() as i64)),
            _ => Err(Signal::Error(RuntimeError { message: "ceil: expected number".into(), line, col: 0, len: 0, file: None })),
        },
    });
    e.define("round", Value::NativeFn {
        name: "round".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Int(f.round() as i64)),
            Some(Value::Float16(f)) => Ok(Value::Int(f.to_f32().round() as i64)),
            Some(Value::Int(n)) => Ok(Value::Int(*n)),
            Some(Value::Float32(f)) => Ok(Value::Int(f.round() as i64)),
            _ => Err(Signal::Error(RuntimeError { message: "round: expected number".into(), line, col: 0, len: 0, file: None })),
        },
    });
    e.define("sqrt", Value::NativeFn {
        name: "sqrt".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.sqrt())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().sqrt()))),
            Some(Value::Int(n)) => Ok(Value::Float64((*n as f64).sqrt())),
            // See the `abs` free function above — preserve float32 width instead of
            // rejecting it as "not a number".
            Some(Value::Float32(f)) => Ok(Value::Float32(f.sqrt())),
            _ => Err(Signal::Error(RuntimeError { message: "sqrt: expected number".into(), line, col: 0, len: 0, file: None })),
        },
    });
    e.define("readLine", Value::NativeFn {
        name: "readLine".into(),
        func: |_args, _line| {
            let mut buf = String::new();
            let n = std::io::stdin().read_line(&mut buf).unwrap_or(0);
            if n == 0 {
                Ok(Value::Nil)
            } else {
                Ok(Value::Str(buf.trim_end_matches('\n').to_string()))
            }
        },
    });

    // ─── Math functions ───────────────────────────────────────────────────────

    e.define("pow", Value::NativeFn {
        name: "pow".into(),
        func: |args, line| {
            if let Some(Value::Float16(base)) = args.first() {
                let exp = match args.get(1) {
                    Some(Value::Float16(f)) => f.to_f32(),
                    Some(Value::Float32(f)) => *f,
                    Some(Value::Float64(f)) => *f as f32,
                    Some(Value::Int(n)) => *n as f32,
                    _ => return Err(err("pow: expected numeric exponent", line)),
                };
                return Ok(Value::Float16(half::f16::from_f32(base.to_f32().powf(exp))));
            }
            // See the `abs`/`sqrt` free functions above — preserve float32 width
            // instead of rejecting it as "not a number".
            if let Some(Value::Float32(base)) = args.first() {
                let exp = match args.get(1) {
                    Some(Value::Float32(f)) => *f,
                    Some(Value::Float64(f)) => *f as f32,
                    Some(Value::Int(n))   => *n as f32,
                    _ => return Err(err("pow: expected numeric exponent", line)),
                };
                return Ok(Value::Float32(base.powf(exp)));
            }
            // Untyped-literal base with a float32 exponent (`pow(2.0, x32)`): the
            // transpiler takes the width from the typed operand, so match it.
            if let (Some(Value::Float64(base)), Some(Value::Float32(exp))) = (args.first(), args.get(1)) {
                return Ok(Value::Float32((*base as f32).powf(*exp)));
            }
            let base = match args.first() {
                Some(Value::Float64(f)) => *f,
                Some(Value::Int(n))   => *n as f64,
                _ => return Err(err("pow: expected numeric base", line)),
            };
            let exp = match args.get(1) {
                Some(Value::Float64(f)) => *f,
                Some(Value::Int(n))   => *n as f64,
                _ => return Err(err("pow: expected numeric exponent", line)),
            };
            Ok(Value::Float64(base.powf(exp)))
        },
    });
    e.define("log", Value::NativeFn {
        name: "log".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.ln())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().ln()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).ln())),
            // See the `abs`/`sin` free functions above — preserve float32 width
            // instead of rejecting it as "not a number".
            Some(Value::Float32(f)) => Ok(Value::Float32(f.ln())),
            _ => Err(err("log: expected number", line)),
        },
    });
    e.define("log2", Value::NativeFn {
        name: "log2".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.log2())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().log2()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).log2())),
            Some(Value::Float32(f)) => Ok(Value::Float32(f.log2())),
            _ => Err(err("log2: expected number", line)),
        },
    });
    e.define("log10", Value::NativeFn {
        name: "log10".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.log10())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().log10()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).log10())),
            Some(Value::Float32(f)) => Ok(Value::Float32(f.log10())),
            _ => Err(err("log10: expected number", line)),
        },
    });
    e.define("sin", Value::NativeFn {
        name: "sin".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.sin())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().sin()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).sin())),
            // See the `abs` free function above — preserve float32 width instead of
            // rejecting it as "not a number".
            Some(Value::Float32(f)) => Ok(Value::Float32(f.sin())),
            _ => Err(err("sin: expected number", line)),
        },
    });
    e.define("cos", Value::NativeFn {
        name: "cos".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.cos())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().cos()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).cos())),
            Some(Value::Float32(f)) => Ok(Value::Float32(f.cos())),
            _ => Err(err("cos: expected number", line)),
        },
    });
    e.define("tan", Value::NativeFn {
        name: "tan".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.tan())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().tan()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).tan())),
            Some(Value::Float32(f)) => Ok(Value::Float32(f.tan())),
            _ => Err(err("tan: expected number", line)),
        },
    });
    e.define("asin", Value::NativeFn {
        name: "asin".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.asin())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().asin()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).asin())),
            Some(Value::Float32(f)) => Ok(Value::Float32(f.asin())),
            _ => Err(err("asin: expected number", line)),
        },
    });
    e.define("acos", Value::NativeFn {
        name: "acos".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.acos())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().acos()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).acos())),
            Some(Value::Float32(f)) => Ok(Value::Float32(f.acos())),
            _ => Err(err("acos: expected number", line)),
        },
    });
    e.define("atan", Value::NativeFn {
        name: "atan".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.atan())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().atan()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).atan())),
            Some(Value::Float32(f)) => Ok(Value::Float32(f.atan())),
            _ => Err(err("atan: expected number", line)),
        },
    });
    e.define("atan2", Value::NativeFn {
        name: "atan2".into(),
        func: |args, line| {
            let is_f16 = matches!(args.first(), Some(Value::Float16(_))) || matches!(args.get(1), Some(Value::Float16(_)));
            if is_f16 {
                let number = |value: Option<&Value>| match value {
                    Some(Value::Float16(f)) => Some(f.to_f32()),
                    Some(Value::Float32(f)) => Some(*f),
                    Some(Value::Float64(f)) => Some(*f as f32),
                    Some(Value::Int(n)) => Some(*n as f32),
                    _ => None,
                };
                let y = number(args.first()).ok_or_else(|| err("atan2: expected numeric y", line))?;
                let x = number(args.get(1)).ok_or_else(|| err("atan2: expected numeric x", line))?;
                return Ok(Value::Float16(half::f16::from_f32(y.atan2(x))));
            }
            // float32/float64 are distinct runtime types with the same method surface
            // (docs/float-width-types.md §8) — if either argument is a real float32
            // value, keep the whole call at f32 precision instead of always widening
            // to f64 (matches the `x.atan2(y)` method-call form in methods.rs).
            let is_f32 = matches!(args.first(), Some(Value::Float32(_))) || matches!(args.get(1), Some(Value::Float32(_)));
            if is_f32 {
                let y = match args.first() {
                    Some(Value::Float32(f)) => *f,
                    Some(Value::Float64(f)) => *f as f32,
                    Some(Value::Int(n))   => *n as f32,
                    _ => return Err(err("atan2: expected numeric y", line)),
                };
                let x = match args.get(1) {
                    Some(Value::Float32(f)) => *f,
                    Some(Value::Float64(f)) => *f as f32,
                    Some(Value::Int(n))   => *n as f32,
                    _ => return Err(err("atan2: expected numeric x", line)),
                };
                return Ok(Value::Float32(y.atan2(x)));
            }
            let y = match args.first() {
                Some(Value::Float64(f)) => *f,
                Some(Value::Int(n))   => *n as f64,
                _ => return Err(err("atan2: expected numeric y", line)),
            };
            let x = match args.get(1) {
                Some(Value::Float64(f)) => *f,
                Some(Value::Int(n))   => *n as f64,
                _ => return Err(err("atan2: expected numeric x", line)),
            };
            Ok(Value::Float64(y.atan2(x)))
        },
    });
    e.define("exp", Value::NativeFn {
        name: "exp".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.exp())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().exp()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).exp())),
            Some(Value::Float32(f)) => Ok(Value::Float32(f.exp())),
            _ => Err(err("exp: expected number", line)),
        },
    });
    e.define("tanh", Value::NativeFn {
        name: "tanh".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Float64(f.tanh())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().tanh()))),
            Some(Value::Int(n))   => Ok(Value::Float64((*n as f64).tanh())),
            Some(Value::Float32(f)) => Ok(Value::Float32(f.tanh())),
            _ => Err(err("tanh: expected number", line)),
        },
    });
    // `some(x)` is the explicit form of the implicit wrap: optionals are plain values
    // (or nil) here, so it is the identity.
    e.define("some", Value::NativeFn {
        name: "some".into(),
        func: |args, line| match args {
            [value] => Ok(value.clone()),
            _ => Err(err("some() expects 1 argument", line)),
        },
    });
    e.define("sum", Value::NativeFn {
        name: "sum".into(),
        func: |args, line| match args.first() {
            Some(Value::Array(arr)) => {
                let mut int_sum = 0i64;
                let mut float_sum = 0.0f64;
                let mut float32_sum = 0.0f32;
                let mut float16_sum = half::f16::ZERO;
                let mut is_float = false;
                let mut is_float32 = false;
                let mut is_float16 = false;
                for v in arr.iter() {
                    match v {
                        Value::Float16(f) => { float16_sum += *f; is_float16 = true; }
                        Value::Float64(f) => { float_sum += f; is_float = true; }
                        Value::Float32(f) => { float32_sum += f; is_float32 = true; }
                        Value::Int(n)   => { int_sum += n; float_sum += *n as f64; float32_sum += *n as f32; }
                        _ => return Err(err("sum: array must contain numbers", line)),
                    }
                }
                if is_float16 {
                    Ok(Value::Float16(float16_sum + half::f16::from_f32(int_sum as f32)))
                }
                else if is_float32 { Ok(Value::Float32(float32_sum)) }
                else if is_float { Ok(Value::Float64(float_sum)) }
                else { Ok(Value::Int(int_sum)) }
            }
            Some(Value::IntArray(arr)) => {
                let sum: i64 = arr.iter().sum();
                Ok(Value::Int(sum))
            }
            Some(Value::FloatArray(arr)) => {
                let sum: f64 = arr.iter().sum();
                Ok(Value::Float64(sum))
            }
            _ => Err(err("sum: expected array", line)),
        },
    });
    e.define("bitsToFloat", Value::NativeFn {
        name: "bitsToFloat".into(),
        func: |args, line| match args.first() {
            Some(Value::Int(n)) => Ok(Value::Float64(f32::from_bits(*n as u32) as f64)),
            _ => Err(err("bitsToFloat: expected int", line)),
        },
    });
    e.define("floatToBits", Value::NativeFn {
        name: "floatToBits".into(),
        func: |args, line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Int((*f as f32).to_bits() as i64)),
            Some(Value::Float16(f)) => Ok(Value::Int(f.to_f32().to_bits() as i64)),
            Some(Value::Float32(f)) => Ok(Value::Int(f.to_bits() as i64)),
            Some(Value::Int(n))   => Ok(Value::Int((*n as f32).to_bits() as i64)),
            _ => Err(err("floatToBits: expected number", line)),
        },
    });
    // `chr`/`ord` are registered once, below, by
    // `register_result_and_args_builtins` — that registration runs after this
    // one on the same `Env` (see `Interpreter::new`), so a duplicate pair used
    // to live here too, silently shadowed and dead (last `e.define` wins).
    e.define("clamp", Value::NativeFn {
        name: "clamp".into(),
        func: |args, line| {
            match (args.first(), args.get(1), args.get(2)) {
                (Some(Value::Float64(x)), Some(Value::Float64(lo)), Some(Value::Float64(hi))) =>
                    Ok(Value::Float64(x.clamp(*lo, *hi))),
                (Some(Value::Float16(x)), Some(Value::Float16(lo)), Some(Value::Float16(hi))) =>
                    Ok(Value::Float16((*x).max(*lo).min(*hi))),
                (Some(Value::Float16(x)), Some(Value::Int(lo)), Some(Value::Int(hi))) =>
                    Ok(Value::Float16((*x)
                        .max(half::f16::from_f32(*lo as f32))
                        .min(half::f16::from_f32(*hi as f32)))),
                (Some(Value::Int(x)), Some(Value::Float16(lo)), Some(Value::Float16(hi))) =>
                    Ok(Value::Float16(half::f16::from_f32(*x as f32).max(*lo).min(*hi))),
                (Some(Value::Int(x)), Some(Value::Int(lo)), Some(Value::Int(hi))) =>
                    Ok(Value::Int(*x.clamp(lo, hi))),
                (Some(Value::Float64(x)), Some(Value::Int(lo)), Some(Value::Int(hi))) =>
                    Ok(Value::Float64(x.clamp(*lo as f64, *hi as f64))),
                (Some(Value::Int(x)), Some(Value::Float64(lo)), Some(Value::Float64(hi))) =>
                    Ok(Value::Float64((*x as f64).clamp(*lo, *hi))),
                // See the `abs`/`sin` free functions above — preserve float32 width
                // instead of rejecting it as "not a number".
                (Some(Value::Float32(x)), Some(Value::Float32(lo)), Some(Value::Float32(hi))) =>
                    Ok(Value::Float32(x.clamp(*lo, *hi))),
                // A `float32` value keeps its width whatever the bounds are written as
                // (`clamp(w, 0.0, 1.0)`: the literals are `float32` in generated Rust too).
                (Some(Value::Float32(x)), Some(lo), Some(hi)) =>
                    match (eval_expr::numeric_as_f64(lo), eval_expr::numeric_as_f64(hi)) {
                        (Some(lo), Some(hi)) => Ok(Value::Float32(x.clamp(lo as f32, hi as f32))),
                        _ => Err(err("clamp: expected (number, min, max)", line)),
                    },
                _ => Err(err("clamp: expected (number, min, max)", line)),
            }
        },
    });
    e.define("sign", Value::NativeFn {
        name: "sign".into(),
        func: |args, line| match args.first() {
            Some(Value::Int(n))   => Ok(Value::Int(n.signum())),
            Some(Value::Float64(f)) => Ok(Value::Float64(f.signum())),
            Some(Value::Float16(f)) => Ok(Value::Float16(half::f16::from_f32(f.to_f32().signum()))),
            Some(Value::Float32(f)) => Ok(Value::Float32(f.signum())),
            _ => Err(err("sign: expected number", line)),
        },
    });
    e.define("isNaN", Value::NativeFn {
        name: "isNaN".into(),
        func: |args, _line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Bool(f.is_nan())),
            Some(Value::Float16(f)) => Ok(Value::Bool(f.is_nan())),
            // A real float32 NaN must not fall through to the generic `false` arm
            // below — that would be a silent, undetectable false negative (unlike
            // the other math builtins' missing-arm gap, which at least fails loudly).
            Some(Value::Float32(f)) => Ok(Value::Bool(f.is_nan())),
            Some(Value::Int(_))   => Ok(Value::Bool(false)),
            _ => Ok(Value::Bool(false)),
        },
    });
    e.define("isInfinite", Value::NativeFn {
        name: "isInfinite".into(),
        func: |args, _line| match args.first() {
            Some(Value::Float64(f)) => Ok(Value::Bool(f.is_infinite())),
            Some(Value::Float16(f)) => Ok(Value::Bool(f.is_infinite())),
            Some(Value::Float32(f)) => Ok(Value::Bool(f.is_infinite())),
            _                     => Ok(Value::Bool(false)),
        },
    });

}

fn register_concurrency_builtins(e: &mut Env) {
    // ─── Math constants ───────────────────────────────────────────────────────

    e.define("drop", Value::NativeFn {
        name: "drop".into(),
        func: |_args, _line| {
            // In the interpreter, drop is a no-op: values are reference-counted anyway.
            Ok(Value::Nil)
        },
    });

    // wait(Duration) — async pause; no-op in the synchronous interpreter.
    // In transpiled Rust: tokio::time::sleep(dur).await
    // Signature: task wait(Duration duration) throws Error.Cancelled
    e.define("wait", Value::NativeFn {
        name: "wait".into(),
        func: |_args, _line| {
            // Interpreter has no async runtime — treat as instant return.
            Ok(Value::Nil)
        },
    });

    // channel(cap) — type-erased form; returns the same (Sender, Receiver) pair as
    // the generic channel<T>(cap) form handled in GenericCall.
    // NativeFn cannot construct Rc values, so channel is handled as a special-case
    // Call in eval_expr — this placeholder just exists so lookup doesn't fail.
    e.define("channel", Value::NativeFn {
        name: "channel".into(),
        func: |_args, _line| {
            // Should not be reached: special-cased in eval_expr Call handler.
            Ok(Value::Nil)
        },
    });
    // oneshot/broadcast/watch — interpreter treats them like channel (synchronous simulation).
    // Special-cased in eval_expr Call/GenericCall handlers; placeholders here so lookup succeeds.
    e.define("oneshot", Value::NativeFn {
        name: "oneshot".into(),
        func: |_args, _line| Ok(Value::Nil),
    });
    e.define("broadcast", Value::NativeFn {
        name: "broadcast".into(),
        func: |_args, _line| Ok(Value::Nil),
    });
    e.define("watch", Value::NativeFn {
        name: "watch".into(),
        func: |_args, _line| Ok(Value::Nil),
    });

}

fn register_result_and_args_builtins(e: &mut Env) {
    // ─── Result constructors ──────────────────────────────────────────────────
    // `Ok(v)` and `Err(e)` produce EnumVariant values that pattern-matching
    // (`if let Ok(v) = ...` / `while let Ok(v) = ...`) recognises directly.
    e.define("Ok", Value::NativeFn {
        name: "Ok".into(),
        func: |args, line| {
            if args.len() != 1 {
                return Err(err("Ok() takes exactly 1 argument", line));
            }
            Ok(Value::EnumVariant {
                type_name: "Result".to_string(),
                variant: "Ok".to_string(),
                fields: args.to_vec(),
            })
        },
    });
    e.define("Err", Value::NativeFn {
        name: "Err".into(),
        func: |args, line| {
            if args.len() != 1 {
                return Err(err("Err() takes exactly 1 argument", line));
            }
            Ok(Value::EnumVariant {
                type_name: "Result".to_string(),
                variant: "Err".to_string(),
                fields: args.to_vec(),
            })
        },
    });

    // args() — argv-style CLI arguments for the script, C/Python convention:
    // args()[0] is the program name (this script, exactly as passed to
    // `boring run`), args()[1..] are its own arguments. Mirrors `sys.argv` in
    // Python — useful when the program name itself carries information (e.g.
    // it was invoked through an alias/rename). For `boring run file.br --
    // arg1 arg2`, returns [file.br, arg1, arg2].
    //
    // Backed by `PROGRAM_ARGS`, populated from `Interpreter::user_args` at the
    // top of `exec_program` (see that field's doc comment) — NOT read directly
    // from `std::env::args()`, since that would also pick up `boring`'s own
    // `run`/`--gpu` prefix, which the caller has already stripped.
    e.define("args", Value::NativeFn {
        name: "args".into(),
        func: |_args, _line| {
            let argv: Vec<Value> = PROGRAM_ARGS.with(|a| {
                a.borrow().iter().cloned().map(Value::Str).collect()
            });
            Ok(Value::Array(argv.into()))
        },
    });

    // raw_args() — same as args() under `boring run` today: there is no `--`
    // filtering left to differ on, since `Interpreter::user_args` already is
    // "program name + whatever the caller resolved as this script's own
    // trailing arguments". Kept as a distinct builtin for symmetry with
    // compiled binaries (see transpiler/emit_expr.rs), where it's args()'s
    // exact synonym for the same reason (no `boring run` prefix to strip
    // there either).
    e.define("raw_args", Value::NativeFn {
        name: "raw_args".into(),
        func: |_args, _line| {
            let argv: Vec<Value> = PROGRAM_ARGS.with(|a| {
                a.borrow().iter().cloned().map(Value::Str).collect()
            });
            Ok(Value::Array(argv.into()))
        },
    });

    // environment(name) — reads one Unicode process-environment variable.
    // Missing and non-Unicode values are represented as nil, matching the
    // builtin's `string?` surface type and `std::env::var(name).ok()` in
    // transpiled programs.
    e.define("environment", Value::NativeFn {
        name: "environment".into(),
        func: |args, line| {
            if args.len() != 1 {
                return Err(err("environment() takes exactly 1 argument", line));
            }
            let name = match &args[0] {
                Value::Str(name) => name,
                _ => return Err(err("environment: expected a string argument", line)),
            };
            Ok(std::env::var(name.as_str()).ok().map(Value::Str).unwrap_or(Value::Nil))
        },
    });

    // ord(c) — Unicode codepoint of the first character of a string
    e.define("ord", Value::NativeFn {
        name: "ord".into(),
        func: |args, line| {
            let s = match args.iter().next() {
                Some(Value::Str(s)) => s,
                _ => return Err(err("ord: expected a string argument", line)),
            };
            match s.chars().next() {
                Some(c) => Ok(Value::Int(c as i64)),
                None => Err(err("ord: empty string", line)),
            }
        },
    });

    // chr(code) — string containing the single character for a Unicode codepoint
    e.define("chr", Value::NativeFn {
        name: "chr".into(),
        func: |args, line| {
            let n = match args.iter().next() {
                Some(Value::Int(n)) => *n,
                _ => return Err(err("chr: expected an int argument", line)),
            };
            match char::from_u32(n as u32) {
                Some(c) => Ok(Value::Str(c.to_string())),
                None => Err(err(format!("chr: invalid codepoint {}", n), line)),
            }
        },
    });

    // exit(code) — terminate the process with the given exit code
    e.define("exit", Value::NativeFn {
        name: "exit".into(),
        func: |args, _line| {
            let code = match args.iter().next() {
                Some(Value::Int(n)) => *n as i32,
                _ => 0,
            };
            std::process::exit(code);
        },
    });

    // set_gpu_batch_limit(limit) — Metal command-buffer batching hint (no-op in interpreter)
    e.define("set_gpu_batch_limit", Value::NativeFn {
        name: "set_gpu_batch_limit".into(),
        func: |args, line| {
            match args.iter().next() {
                Some(Value::Int(_)) if args.len() == 1 => Ok(Value::Void),
                _ => Err(err("set_gpu_batch_limit: expected 1 int argument", line)),
            }
        },
    });
}

fn register_misc_globals(e: &mut Env) {
    e.define("PI",  Value::Float64(std::f64::consts::PI));
    e.define("E",   Value::Float64(std::f64::consts::E));
    e.define("TAU", Value::Float64(std::f64::consts::TAU));
    e.define("INF", Value::Float64(f64::INFINITY));
    e.define("NAN", Value::Float64(f64::NAN));

    // ─── Native Rust types ────────────────────────────────────────────────────
    // These are pre-registered without any `use` statement.
    // Collection types map to boring's primitive equivalents at runtime;
    // smart-pointer and utility types produce opaque Objects.
    //
    // Collections — map to boring native values:
    //   HashMap / BTreeMap      →  {K=V}  (Dict)
    //   HashSet / BTreeSet      →  {T}    (Set)
    //   Vec / VecDeque          →  [T]    (Array)
    //   String                  →  string
    for name in &["HashMap", "BTreeMap", "HashSet", "BTreeSet",
                  "Vec", "VecDeque", "String"] {
        e.define(name, Value::RustType { name: name.to_string() });
    }
    // Smart pointers and utility types — opaque constructors:
    //   Box, Rc, Arc            →  transparent wrappers (opaque at interp level)
    //   Option                  →  boring uses T? — available for Rust-fluent compat
    //   Result                  →  boring uses throws — available for Rust-fluent compat
    for name in &["Box", "Rc", "Arc", "Option", "Result"] {
        e.define(name, Value::RustType { name: name.to_string() });
    }
    // Time types. Duration/Instant remain opaque for scheduling (there is no
    // real async runtime); SystemTime's wall-clock operations are implemented
    // by the interpreter so timestamp-producing programs retain parity.
    //   Duration.fromSecs(5)    →  RustType (ignored by wait/timeout stubs)
    //   Instant.now()           →  RustType (opaque deadline; ignored by timeout stubs)
    for name in &["Duration", "Instant", "SystemTime", "UNIX_EPOCH"] {
        e.define(name, Value::RustType { name: name.to_string() });
    }
    // Semaphore(n) — opaque in the interpreter (no real concurrency to limit).
    // `.acquire()` is special-cased in call_method (methods.rs) as an immediate
    // no-op permit, matching the `_ = semaphore.acquire()` discard idiom.
    e.define("Semaphore", Value::RustType { name: "Semaphore".to_string() });
}

fn register_stdlib(env: &EnvRef) {
    let mut e = env.borrow_mut();
    register_io_and_diagnostics_builtins(&mut e);
    register_numeric_conversion_builtins(&mut e);
    register_string_and_math_builtins(&mut e);
    register_concurrency_builtins(&mut e);
    register_result_and_args_builtins(&mut e);
    register_misc_globals(&mut e);
}

thread_local! {
    /// Backing store for the `args()`/`raw_args()` builtins — see their doc
    /// comments in `register_result_and_args_builtins`. Mirrored from
    /// `Interpreter::user_args` at the top of `exec_program`.
    ///
    /// `NativeFn`'s `func` is a bare `fn` pointer (no captures — see the
    /// `Value::NativeFn` variant), so the builtins can't read `self.user_args`
    /// directly; this thread-local is the workaround. It's thread-local
    /// rather than a process-global so that running multiple interpreters on
    /// different threads (e.g. the test suite, one `#[test]` per thread)
    /// never cross-contaminates each other's argv — `main.rs` only ever runs
    /// one script per worker thread, so this is always set before any
    /// `args()`/`raw_args()` call can observe it.
    static PROGRAM_ARGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

// ─── Interpreter ─────────────────────────────────────────────────────────────

pub struct Interpreter {
    /// GPU simulation profile — the simulated hardware limits (warp size, shared memory, ...).
    pub gpu_profile: gpu_profile::GpuProfile,
    pub global: EnvRef,
    pub traits: HashMap<String, TraitDecl>,
    /// One-shot flag: the next `eval_args` stores bare struct variables by value (copy).
    pub copy_var_args: bool,
    pub enums: HashMap<String, EnumDecl>,  // enum declarations keyed by name
    pub aliases: HashMap<String, Type>,   // user-defined + built-in type aliases
    pub search_paths: Vec<PathBuf>,
    /// Paths (or synthetic stdlib-module paths) currently being loaded — used only to
    /// break circular `use` cycles. Distinct from `loaded_modules` below: a path sits in
    /// here only for the duration of its own load, then moves out once loaded (or, on a
    /// cycle, is found still present and the recursive `use` is silently skipped, same as
    /// the old single-`HashSet` guard this replaced).
    loaded: HashSet<PathBuf>,
    /// Cache of every module fully loaded so far, keyed by canonical (or synthetic) path:
    /// its parsed+desugared `Program` and the `module_env` its items were executed into.
    /// A `use` of an already-cached module must still re-run `bind_module_items` into the
    /// *current* importing scope (only the parse+exec of the module's own body is skipped)
    /// — otherwise a module reached transitively (e.g. `use model` which itself does
    /// `use audio`) and then imported again directly in the same or a different file never
    /// gets (re-)bound into that second importer's scope, silently hiding its top-level
    /// `let` constants (functions/structs happen to often be visible some other way, but
    /// constants have no such fallback). See `exec_use`/`exec_boring_stdlib_use`/
    /// `exec_named_dep_use`, which all share this cache.
    loaded_modules: HashMap<PathBuf, (Rc<Program>, EnvRef)>,
    /// Scope env of every module loaded from a real `.br` file, so a runtime error can be
    /// attributed to the file whose code raised it (see `tag_error_file`).
    module_files: Vec<(EnvRef, PathBuf)>,
    /// Named dependencies on other Boring projects, declared in the current project's
    /// `boring.toml` `[deps]` section (see `docs/cross-project-code-sharing-gap.md`) and
    /// resolved by `main.rs::run_file` before `exec_program` runs. Maps a dependency name
    /// (the `use <name>.xxx` prefix) to its `src/` directory — unlike `search_paths` (an
    /// ordered list searched for ANY `use`), each dependency has exactly one root and is
    /// looked up by name, so `exec_named_dep_use` indexes this directly rather than
    /// scanning a list.
    pub deps: HashMap<String, PathBuf>,
    pub task_context: bool,  // true at top-level and inside task fns
    /// True while inside a `kernel:` execution block.
    /// Enables implicit `.wait()` on KernelHandle bare expressions.
    pub(crate) kernel_context: bool,
    /// True inside a simulated kernel thread (`run_one_kernel_thread`): a resolved `float`
    /// (Float64, e.g. from `var sum = 0.0` or a literal argument) mixed with a `float32` is
    /// narrowed to `float32`, matching the f32 inference the compiled GPU/SIMD targets do.
    pub(crate) kernel_thread: bool,
    /// Defer stack: one entry per active function call frame.
    /// Each entry is a list of deferred statement blocks (inner Vec = one `defer:` body).
    /// Blocks are pushed in order and executed in reverse (LIFO) on function exit.
    pub(crate) defer_stack: Vec<Vec<Vec<Stmt>>>,
    /// Stack of type-parameter bindings for generic function/method calls.
    /// Each frame maps type param name → concrete resolved Type.
    /// Frames are pushed on entry to a generic scope and popped on exit.
    pub(crate) type_param_stack: Vec<HashMap<String, Type>>,
    /// Stack of the currently executing function/method's resolved declared return type
    /// (one frame per `call_fn` invocation, pushed/popped around body execution). Lets
    /// `Stmt::Return` resolve a `.Variant` return value against the right enum — see
    /// `resolve_dot_ident_hint` — instead of eval_expr's ambiguous-scan fallback. `None`
    /// entries are untyped (`def` with no return annotation) and never provide a hint.
    pub(crate) return_ty_stack: Vec<Option<Type>>,
    /// `'observed` subscribers, keyed by the wrapper object's `Rc` address: `(subscription id, callback)`.
    pub(crate) observed_subs: HashMap<usize, Vec<(u64, Value)>>,
    pub(crate) observed_next_id: u64,
    /// `std.net` sockets, keyed by the `id` field of their `TcpListener`/`TcpStream` object.
    pub(crate) sockets: HashMap<u64, Socket>,
    /// True if the currently executing method was declared as `def` (mutating).
    /// False if declared as `req` (non-mutating). Used to enforce transient-field write rules.
    pub(crate) current_method_mutating: bool,
    /// True while executing an `init` body. Bypasses the field immutability check so that
    /// constructors can assign to `let` fields (which are immutable after construction).
    pub(crate) in_init_body: bool,
    /// Set while `assign_content` writes a mutated collection/object back to its
    /// place: a field write that is really *content* mutation (`s.log.push(x)`,
    /// `s.log[i] = x`), permitted by a `mut`-typed field without `var`.
    pub(crate) in_content_writeback: bool,
    /// Set for the duration of one `target = <expr>` whose right-hand side is a non-literal
    /// numeric expression: a fixed-point field must then refuse a bare `int`/`float` value.
    pub(crate) assign_rhs_nonliteral: bool,
    /// Runtime store for `type var` values: "StructName::var_name" → Value.
    /// `type let` values are stored here too (immutability enforced by the interpreter).
    pub(crate) type_var_store: HashMap<String, Value>,
    /// True while executing a `type set` body — prevents re-invoking the setter
    /// when the body itself assigns to the same type var (e.g. `Counter.count = v`).
    pub(crate) in_type_setter: bool,
    /// `Some(field)` while executing the body of the instance `set field(...)` setter
    /// for `field` — prevents re-dispatching through that exact setter again, same
    /// reason as `in_type_setter` (kept as an `Option<String>` rather than a bare
    /// `bool` so that setter A's body assigning to a *different* field with its own
    /// setter B still correctly dispatches through B's setter; only a write back to
    /// A's own field is redirected to a plain field write). Without this, a setter
    /// whose property name matches the field it writes (the idiomatic
    /// `set balance(balance): self.balance = balance`) has its own body's
    /// `self.balance = ...` re-dispatched through the same setter again by the
    /// `Assign` handler's instance-setter check — infinite recursion, a stack
    /// overflow at runtime, not merely a no-op. Mirrors the transpiler's
    /// `in_instance_setter` field (see its doc comment in `src/transpiler/mod.rs`).
    pub(crate) in_instance_setter: Option<String>,
    /// True while executing a stream function body. `yield` statements push to
    /// `stream_yields` as a side effect instead of emitting a Signal::Yield.
    pub(crate) in_stream: bool,
    /// Accumulated yielded values for the current stream function call.
    pub(crate) stream_yields: Vec<Value>,
    /// Arguments forwarded to the user's script (for `args()` built-in).
    pub user_args: Vec<String>,
    /// `"Struct::field"` of every field that is a shared lock handle (`'actor`/`'guard`), written
    /// or inferred by the transpiler's analysis: a by-value read of such a field keeps sharing
    /// the handle; any other struct-valued field read by value is copied (see `field_read_copy`).
    pub lock_fields: std::collections::HashSet<String>,
    /// Final values of `var` params after the most recent function call.
    /// Keyed by param name. Cleared and repopulated by every call_fn invocation.
    /// Read by the call site to write back mutated values to caller variables.
    pub(crate) last_var_params: HashMap<String, Value>,
    /// Block-shared storage for the currently-executing kernel's `'sync` fields
    /// (field name -> shared, mutex-protected backing array), populated only on
    /// the per-thread `Interpreter` instances `run_kernel_parallel` builds for a
    /// kernel that has at least one `'sync` field. Reads/writes to a name in
    /// this map bypass the normal `Env` lookup entirely (see `eval_expr`'s
    /// `ExprKind::Index` case and `assign`'s), so every real OS thread in the
    /// same block observes the same underlying storage — unlike every other
    /// kernel field, which each thread runs against its own independent copy.
    pub(crate) sync_fields: eval_gpu::SyncFieldsMap,
    /// Barrier shared by every thread in the current kernel block, sized to
    /// the block's thread count. `sync` (parsed as `Stmt::Comment("sync")`)
    /// calls `.wait()` on this when present instead of being a no-op — only
    /// set on kernels with `'sync` fields (see `sync_fields`).
    pub(crate) kernel_barrier: Option<std::sync::Arc<std::sync::Barrier>>,
    /// Linear thread index within the current kernel block. Tensor block
    /// collectives execute once on lane zero in the interpreter.
    pub(crate) kernel_thread_flat: usize,
    /// Fields of the kernel currently being simulated, used to resolve fixed
    /// tensor shapes.
    pub(crate) current_kernel_fields: Vec<KernelFieldDecl>,
    /// This thread's index within its warp (`.warp.lane`) — always set to
    /// a real value inside a kernel thread (see `eval_gpu::run_one_kernel_thread`),
    /// `0` outside kernel execution.
    pub(crate) warp_lane: usize,
    /// Number of lanes actually participating in this thread's warp-group
    /// (`<= eval_gpu::WARP_SIZE`; less than `WARP_SIZE` only for a block whose
    /// thread count isn't a multiple of `WARP_SIZE`). Used to bound
    /// `.warp.shuffle_*`'s target-lane reads to real participants.
    pub(crate) warp_active_lanes: usize,
    /// Barrier shared by every thread in this thread's warp-group.
    /// `.warp.sync()` waits on this; `None` outside a kernel dispatch that
    /// actually uses `.warp.*` (see `eval_gpu::stmts_use_gpu_warp`).
    pub(crate) warp_barrier: Option<std::sync::Arc<std::sync::Barrier>>,
    /// Shared scratch slots (one per lane, `WARP_SIZE` of them) this thread's
    /// warp-group shuffles values through — `.warp.shuffle_*` writes this
    /// thread's value to `scratch[warp_lane]`, waits on `warp_barrier`, then
    /// reads `scratch[target_lane]`. `None` alongside `warp_barrier`.
    pub(crate) warp_scratch: Option<std::sync::Arc<std::sync::Mutex<Vec<eval_gpu::ThreadValue>>>>,
    /// Call-stack recursion-depth counter — incremented on every `call_fn`/
    /// `call_closure`/`call_type_method` entry, decremented on exit. A Boring
    /// function that recurses with no base case (an ordinary user bug) used to
    /// overflow the real Rust call stack with a hard process crash instead of a
    /// clean runtime error; this bounds it the same way the parser already
    /// bounds expression/statement nesting depth.
    pub(crate) call_depth: usize,
    /// `@singleton` (docs/book.md §33) memoization cache —
    /// keyed by function name (an `@singleton` function is always zero-arg and
    /// there's exactly one declaration per name, so the name alone is an
    /// unambiguous cache key). Mirrors the transpiler's own `LazyLock` semantics:
    /// first call, from anywhere (a direct call or an `@inject` site resolving
    /// against it), computes and caches; every later call, from anywhere, gets
    /// the cached `Value` back, cloned. See `call_fn`'s own check.
    pub(crate) singleton_cache: HashMap<String, Value>,
    /// Selected ECS backend (`None` = auto/Boring in interpreter; `Some(Bevy)` = reject ECS in interpreter).
    pub ecs_backend: Option<crate::transpiler::EcsBackend>,
    /// Live in-memory ECS world for Boring ECS execution in the interpreter.
    pub(crate) ecs: ecs::EcsState,
}

/// Maximum user-function call nesting depth before `call_fn`/`call_closure`/
/// `call_type_method` report a clean runtime error instead of recursing further.
///
/// Unlike the parser's recursive-descent (`parser::MAX_EXPR_DEPTH`), one level of
/// interpreter recursion (`call_fn` -> `exec_block` -> `exec_stmt` -> `eval_expr` ->
/// `call_fn`) is comparatively expensive: `main.rs`'s own `STACK_SIZE` comment notes
/// that in an *unoptimized debug build* the eval/exec match arms don't share stack
/// slots, multiplying the real per-call cost roughly 10x. Empirically, a plain
/// tail-recursive function with no base case overflowed the real 256 MB thread
/// stack `main.rs` spawns at ~950 levels deep in a debug build; 500 leaves a
/// healthy margin below that for heavier call frames (more locals/params) and for
/// the smaller default stack `cargo test`'s own worker threads get.
pub(crate) const MAX_CALL_DEPTH: usize = 500;

impl Interpreter {
    pub fn new() -> Self {
        let mut aliases: HashMap<String, Type> = HashMap::new();
        // Built-in lowercase aliases
        aliases.insert("int".into(),    Type::Int);
        aliases.insert("uint".into(),   Type::Uint);
        aliases.insert("uint8".into(),  Type::Uint8);
        aliases.insert("int8".into(),    Type::Int8);
        aliases.insert("int16".into(),   Type::Int16);
        aliases.insert("int32".into(),   Type::Int32);
        aliases.insert("int64".into(),   Type::Int64);
        aliases.insert("int128".into(),  Type::Int128);
        aliases.insert("uint16".into(),  Type::Uint16);
        aliases.insert("uint32".into(),  Type::Uint32);
        aliases.insert("uint64".into(),  Type::Uint64);
        aliases.insert("uint128".into(), Type::Uint128);
        // `float` is a pure alias of `float64` — not an independent type the way
        // `int`/`uint` are independent of `int64`/`uint64` (docs/float-width-types.md
        // §2). Every spelling below converges on the same two real Value variants.
        aliases.insert("float".into(),   Type::Float64);
        aliases.insert("float16".into(), Type::Float16);
        aliases.insert("float32".into(), Type::Float32);
        aliases.insert("float64".into(), Type::Float64);
        aliases.insert("bool".into(),   Type::Bool);
        aliases.insert("string".into(), Type::Qualified(Box::new(Type::Str),   OwnerQual::Shared));
        aliases.insert("str".into(),    Type::Qualified(Box::new(Type::Str),   OwnerQual::Inline));
        // Rust-specific numeric types — distinct real types (each a real Value variant),
        // preserved by name for the transpiler to emit the exact integer width. `isize`/
        // `usize` alias to the bare `int`/`uint` types, which now transpile to isize/usize.
        aliases.insert("i8".into(),    Type::Int8);
        aliases.insert("i16".into(),   Type::Int16);
        aliases.insert("i32".into(),   Type::Int32);
        aliases.insert("i64".into(),   Type::Int64);
        aliases.insert("i128".into(),  Type::Int128);
        aliases.insert("isize".into(), Type::Int);
        aliases.insert("u8".into(),    Type::Uint8);
        aliases.insert("u16".into(),   Type::Uint16);
        aliases.insert("u32".into(),   Type::Uint32);
        aliases.insert("u64".into(),   Type::Uint64);
        aliases.insert("u128".into(),  Type::Uint128);
        aliases.insert("usize".into(), Type::Uint);
        // `f32`/`f64` are real, distinct types now (Type::Float32/Float64), not a
        // label over one shared float — same plain (unqualified) treatment as
        // `i8`/`u32`/etc. above, not the `Qualified(_, Stack)` wrapper this used to
        // carry back when both spellings collapsed onto the same `Type::Float`.
        aliases.insert("f16".into(),   Type::Float16);
        aliases.insert("f32".into(),   Type::Float32);
        aliases.insert("f64".into(),   Type::Float64);
        // Uppercase base-type aliases — resolve Named("String") etc. to the primitive type so
        // that explicit qualifications like `String'shared`, `Int'copy` work correctly.
        aliases.insert("String".into(), Type::Str);
        aliases.insert("Int".into(),    Type::Int);
        aliases.insert("Uint".into(),   Type::Uint);
        aliases.insert("Uint8".into(),  Type::Uint8);
        aliases.insert("Int8".into(),    Type::Int8);
        aliases.insert("Int16".into(),   Type::Int16);
        aliases.insert("Int32".into(),   Type::Int32);
        aliases.insert("Int64".into(),   Type::Int64);
        aliases.insert("Int128".into(),  Type::Int128);
        aliases.insert("Uint16".into(),  Type::Uint16);
        aliases.insert("Uint32".into(),  Type::Uint32);
        aliases.insert("Uint64".into(),  Type::Uint64);
        aliases.insert("Uint128".into(), Type::Uint128);
        aliases.insert("Float".into(),   Type::Float64);
        aliases.insert("Float16".into(), Type::Float16);
        aliases.insert("Float32".into(), Type::Float32);
        aliases.insert("Float64".into(), Type::Float64);
        aliases.insert("Bool".into(),   Type::Bool);
        let global = Env::new_global();
        Self {
            gpu_profile: gpu_profile::GpuProfile::default(),
            global,
            traits: HashMap::new(),
            copy_var_args: false,
            enums: HashMap::new(),
            aliases,
            search_paths: Vec::new(),
            loaded: HashSet::new(),
            loaded_modules: HashMap::new(),
            module_files: Vec::new(),
            deps: HashMap::new(),
            task_context: true,  // top-level is implicitly task context
            kernel_context: false,
            kernel_thread: false,
            defer_stack: Vec::new(),
            type_param_stack: Vec::new(),
            return_ty_stack: Vec::new(),
            observed_subs: HashMap::new(),
            observed_next_id: 0,
            sockets: HashMap::new(),
            current_method_mutating: true,  // default to mutating for top-level code
            in_init_body: false,
            in_content_writeback: false,
            assign_rhs_nonliteral: false,
            type_var_store: HashMap::new(),
            in_type_setter: false,
            in_instance_setter: None,
            in_stream: false,
            stream_yields: Vec::new(),
            user_args: Vec::new(),
            lock_fields: std::collections::HashSet::new(),
            last_var_params: HashMap::new(),
            sync_fields: HashMap::new(),
            kernel_barrier: None,
            kernel_thread_flat: 0,
            current_kernel_fields: Vec::new(),
            warp_lane: 0,
            warp_active_lanes: 0,
            warp_barrier: None,
            warp_scratch: None,
            call_depth: 0,
            singleton_cache: HashMap::new(),
            ecs_backend: None,
            ecs: ecs::EcsState::new(),
        }
    }

    /// Lightweight interpreter for parallel kernel thread execution.
    /// Copies the parent's type/trait/alias tables and gpu profile but creates a fresh env.
    pub(crate) fn new_for_kernel(
        traits: HashMap<String, TraitDecl>,
        enums: HashMap<String, EnumDecl>,
        aliases: HashMap<String, Type>,
        gpu_profile: gpu_profile::GpuProfile,
    ) -> Self {
        let global = Env::new_global();
        Self {
            gpu_profile,
            global,
            traits,
            copy_var_args: false,
            enums,
            aliases,
            search_paths: Vec::new(),
            loaded: HashSet::new(),
            loaded_modules: HashMap::new(),
            module_files: Vec::new(),
            deps: HashMap::new(),
            task_context: false,
            kernel_context: false,
            kernel_thread: false,
            defer_stack: Vec::new(),
            type_param_stack: Vec::new(),
            return_ty_stack: Vec::new(),
            observed_subs: HashMap::new(),
            observed_next_id: 0,
            sockets: HashMap::new(),
            current_method_mutating: true,
            in_init_body: false,
            in_content_writeback: false,
            assign_rhs_nonliteral: false,
            type_var_store: HashMap::new(),
            in_type_setter: false,
            in_instance_setter: None,
            in_stream: false,
            stream_yields: Vec::new(),
            user_args: Vec::new(),
            lock_fields: std::collections::HashSet::new(),
            last_var_params: HashMap::new(),
            sync_fields: HashMap::new(),
            kernel_barrier: None,
            kernel_thread_flat: 0,
            current_kernel_fields: Vec::new(),
            warp_lane: 0,
            warp_active_lanes: 0,
            warp_barrier: None,
            warp_scratch: None,
            call_depth: 0,
            singleton_cache: HashMap::new(),
            ecs_backend: None,
            ecs: ecs::EcsState::new(),
        }
    }

    pub fn add_search_path(&mut self, path: PathBuf) {
        self.search_paths.push(path);
    }

    /// Registers the current project's `[deps]` (see the `deps` field's doc comment),
    /// resolved by `main.rs::run_file` from `boring.toml` before `exec_program` runs.
    pub fn set_deps(&mut self, deps: HashMap<String, PathBuf>) {
        self.deps = deps;
    }

    /// Build the AST for the stdlib `Error` enum (`Error.Expired`, `.Cancelled`,
    /// `.NotFound`, `.InvalidInput`, `.OutOfBounds`) — documented in book.md
    /// ("Standard error enum") as always available without any import. The
    /// transpiler already pre-populates its own equivalent tables for this in
    /// `pre_scan` (src/transpiler/mod.rs); this mirrors it for the interpreter,
    /// which previously had no such registration at all (undefined variable
    /// 'Error' under `boring run`, now fixed by this registration).
    fn builtin_error_enum_decl() -> EnumDecl {
        EnumDecl {
            name: "Error".to_string(),
            is_pub: true,
            is_native: false,
            type_params: vec![],
            protocols: vec![],
            variants: ["Expired", "Cancelled", "NotFound", "InvalidInput", "OutOfBounds"]
                .iter()
                .map(|name| EnumVariant {
                    name: name.to_string(),
                    fields: vec![],
                    attrs: vec![],
                    line: 0,
                    col: 0,
                })
                .collect(),
            methods: vec![],
            setters: vec![],
            conversions: vec![],
            type_methods: vec![],
            attrs: vec![],
            line: 0,
            col: 0,
        }
    }

    /// Build the AST for the synthetic `MethodKind` enum (`Plain`/`Task`/`Stream`, unit
    /// variants only) — `Method.kind`'s type, part of the Introspect "Method visibility
    /// expansion" (see the `boring_introspect_trait_design` memo). Mirrors
    /// `builtin_error_enum_decl` immediately above exactly: a real, programmatically-built
    /// `EnumDecl` registered via `exec_item` the same way any user-declared enum would be,
    /// so `MethodKind.Plain` construction, `==`, and `match` all work under `boring run`
    /// with no special-casing anywhere else in the interpreter.
    fn builtin_method_kind_enum_decl() -> EnumDecl {
        EnumDecl {
            name: "MethodKind".to_string(),
            is_pub: true,
            is_native: false,
            type_params: vec![],
            protocols: vec![],
            variants: ["Plain", "Task", "Stream"]
                .iter()
                .map(|name| EnumVariant {
                    name: name.to_string(),
                    fields: vec![],
                    attrs: vec![],
                    line: 0,
                    col: 0,
                })
                .collect(),
            methods: vec![],
            setters: vec![],
            conversions: vec![],
            type_methods: vec![],
            attrs: vec![],
            line: 0,
            col: 0,
        }
    }

    /// Build the AST for the synthetic `FieldValue` enum, the tagged union reflection
    /// (`Field.get`/`set`, `Method.request`/`modify`/`call`) exchanges values through, same
    /// variants as the `enum FieldValue` of generated Rust (`emit_introspect_prelude`). A
    /// real `EnumDecl`, so `FieldValue.Int(3)` construction, `==` and `match` need nothing
    /// special; only `Nested`/`Actor`/`Guard` print differently (see `field_value_handle_name`).
    fn builtin_field_value_enum_decl() -> EnumDecl {
        let payload = |variant: &str| match variant {
            "Int" => Type::Int,
            "Float" => Type::Float64,
            "Bool" => Type::Bool,
            "Str" | "Other" => Type::Str,
            _ => Type::Named("Introspect".to_string()),
        };
        EnumDecl {
            name: "FieldValue".to_string(),
            is_pub: true,
            is_native: false,
            type_params: vec![],
            protocols: vec![],
            variants: ["Int", "Float", "Bool", "Str", "Other", "Nested", "Actor", "Guard"]
                .iter()
                .map(|name| EnumVariant {
                    name: name.to_string(),
                    fields: vec![VariantField { name: None, ty: payload(name) }],
                    attrs: vec![],
                    line: 0,
                    col: 0,
                })
                .collect(),
            methods: vec![],
            setters: vec![],
            conversions: vec![],
            type_methods: vec![],
            attrs: vec![],
            line: 0,
            col: 0,
        }
    }

    pub fn exec_program(&mut self, program: &Program) -> Result<(), RuntimeError> {
        // Make `user_args` (set by `main.rs::run_file` before calling here) visible
        // to the `args()`/`raw_args()` builtins — see `PROGRAM_ARGS`'s doc comment.
        PROGRAM_ARGS.with(|a| *a.borrow_mut() = self.user_args.clone());

        // Register built-in stdlib types before any user code runs, so `Error.Variant`
        // resolves regardless of where/whether the user declares their own enums.
        let builtin_error = Self::builtin_error_enum_decl();
        if let Err(Signal::Error(e)) = self.exec_item(&Item::Enum(builtin_error), Rc::clone(&self.global)) {
            return Err(e);
        }
        // Same for `MethodKind` (`Method.kind`'s type — see `builtin_method_kind_enum_decl`).
        let builtin_method_kind = Self::builtin_method_kind_enum_decl();
        if let Err(Signal::Error(e)) = self.exec_item(&Item::Enum(builtin_method_kind), Rc::clone(&self.global)) {
            return Err(e);
        }

        // Same for `FieldValue` (see `builtin_field_value_enum_decl`).
        let builtin_field_value = Self::builtin_field_value_enum_decl();
        if let Err(Signal::Error(e)) = self.exec_item(&Item::Enum(builtin_field_value), Rc::clone(&self.global)) {
            return Err(e);
        }

        let uses_ecs = ecs::program_uses_ecs_interp(program);
        if uses_ecs {
            if self.ecs_backend == Some(crate::transpiler::EcsBackend::Bevy) {
                return Err(RuntimeError {
                    message: "--ecs bevy requires compiling with 'boring build'; use '--ecs boring' (or ecs = \"boring\" in boring.toml) to run ECS in the interpreter".to_string(),
                    line: 0, col: 0, len: 0, file: None,
                });
            }
            self.load_boring_ecs_stdlib()?;
        }

        // Function declarations are module-scoped, not executable statements. Register
        // all free functions before evaluating top-level lets/statements so a module can
        // initialize a value by calling a function declared later in the same file. The
        // transpilers already collect these declarations up front during `pre_scan`.
        if let Err(Signal::Error(e)) = self.pre_register_free_functions(&program.items, Rc::clone(&self.global)) {
            return Err(e);
        }

        for item in &program.items {
            if Self::is_pre_registered_free_function(item) {
                continue;
            }
            if let Err(sig) = self.exec_item(item, Rc::clone(&self.global)) {
                match sig {
                    Signal::Error(e) => return Err(e),
                    Signal::Exception(v) => return Err(RuntimeError {
                        message: format!("unhandled exception: {}", v),
                        line: 0, col: 0, len: 0, file: None,
                    }),
                    _ => {}
                }
            }
        }

        if uses_ecs {
            self.init_ecs_resources(program);
        }

        // If a `main` function is defined, call it as the entry point.
        // Supports `def main() task:` and `def main() throws:` (in any combination).
        let main_val = self.global.borrow().get("main");
        if let Some(Value::Fn { decl, captured }) = main_val {
            if decl.name == "main" {
                // main() is always treated as a task context — there is no caller that
                // needs to know, so `def main():` works the same as `task main():`.
                let prev_task = self.task_context;
                self.task_context = true;

                let result = self.call_fn(&decl, captured, vec![], 0, decl.throws);

                self.task_context = prev_task;

                match result {
                    Ok(_) => {}
                    Err(Signal::Error(e)) => return Err(e),
                    Err(Signal::Exception(v)) => {
                        // If main is declared `throws`, an uncaught exception is still fatal
                        // at the program level — just give a clear message.
                        return Err(RuntimeError {
                            message: format!("unhandled exception in main: {}", v),
                            line: 0, col: 0, len: 0, file: None,
                        });
                    }
                    _ => {}
                }
            }
        } else if uses_ecs {
            self.run_ecs_game_loop(program)?;
        }

        Ok(())
    }

    fn is_pre_registered_free_function(item: &Item) -> bool {
        matches!(item, Item::Fn(decl) if !decl.is_native && decl.qualifier.is_none())
            || matches!(item, Item::Use(_))
    }

    fn pre_register_free_functions(&mut self, items: &[Item], env: EnvRef) -> Result<(), Signal> {
        // Imports first: a module's own `def` must overload an imported same-named function
        // (merged by `exec_item`), not be clobbered when the `use` binds afterwards.
        self.pre_register_uses(items, Rc::clone(&env))?;
        self.pre_register_fns(items, env)
    }

    fn pre_register_uses(&mut self, items: &[Item], env: EnvRef) -> Result<(), Signal> {
        for item in items {
            match item {
                Item::Use(_) => self.exec_item(item, Rc::clone(&env))?,
                Item::Mod(decl) => self.pre_register_uses(&decl.items, Rc::clone(&env))?,
                _ => {}
            }
        }
        Ok(())
    }

    fn pre_register_fns(&mut self, items: &[Item], env: EnvRef) -> Result<(), Signal> {
        for item in items {
            match item {
                Item::Fn(_) if Self::is_pre_registered_free_function(item) => {
                    self.exec_item(item, Rc::clone(&env))?;
                }
                // `mod` is flat-scoped in the interpreter, so its free functions belong
                // to the same environment and need the same forward-reference semantics.
                Item::Mod(decl) => {
                    self.pre_register_fns(&decl.items, Rc::clone(&env))?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Whether `ty` can serve as an `IdentityKey` (docs/design-notes/boring-ui-draft.md,
    /// "`IdentityKey` and `Identifiable`"): the native blanket implementation covers owned
    /// `Clone + Eq + Hash` values, which excludes floats (no total equality) and the
    /// unhashable/unowned categories.
    fn is_identity_key_type(ty: &Type) -> bool {
        match ty {
            Type::Float16 | Type::Float32 | Type::Float64 | Type::Dict(..) | Type::Set(_) | Type::Fn(..) | Type::Dyn(_) => false,
            // Lowercase primitives reach here as plain names (normalized later).
            Type::Named(n) if matches!(n.as_str(), "float" | "float16" | "float32" | "float64" | "Float" | "Float16" | "Float32" | "Float64" | "f16" | "f32" | "f64") => false,
            Type::Optional(t) | Type::Array(t) | Type::ArrayN(t, _) | Type::Mut(t) => Self::is_identity_key_type(t),
            Type::Tuple(ts) => ts.iter().all(Self::is_identity_key_type),
            _ => true,
        }
    }

    fn check_conformance(&self, decl: &StructDecl) -> Result<(), Signal> {
        // All method names available in the struct (from all sources)
        let available: std::collections::HashSet<&str> = decl.methods.iter()
            .map(|m| m.name.as_str())
            .collect();

        // All trait names claimed by the struct:
        // 1. struct header: `struct Dog as Animal:`  → protocols
        // 2. qualified methods: `def Animal.speak()` → methods with qualifier
        let mut claimed: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for proto in &decl.protocols { claimed.insert(proto); }
        for m in &decl.methods {
            if let Some(q) = &m.qualifier { claimed.insert(q); }
        }

        for trait_name in claimed {
            let Some(trait_decl) = self.traits.get(trait_name) else { continue };
            // A signature is satisfied if the struct provides it OR the trait has a default for it
            let missing: Vec<&str> = trait_decl.signatures.iter()
                .filter(|sig| !available.contains(sig.name.as_str())
                    && !trait_decl.defaults.iter().any(|d| d.name == sig.name))
                .map(|sig| sig.name.as_str())
                .collect();
            if !missing.is_empty() {
                return Err(err(
                    format!("struct '{}' does not conform to '{}': missing method(s): {}",
                        decl.name, trait_name, missing.join(", ")),
                    decl.line,
                ));
            }
            // Check that all associated types declared in the trait are defined
            for assoc in &trait_decl.assoc_types {
                let def = decl.assoc_type_defs.iter().find(|d| d.name == assoc.name);
                if def.is_none() {
                    return Err(err(
                        format!("struct '{}' does not conform to '{}': missing associated type '{}'",
                            decl.name, trait_name, assoc.name),
                        decl.line,
                    ));
                }
                // If the trait has a constraint (e.g. `type Display as string`), verify the
                // concrete type matches (by comparing the resolved display name).
                if let (Some(constraint), Some(def)) = (&assoc.constraint, def) {
                    let constraint_name = Self::display_type(constraint);
                    let def_name = Self::display_type(&def.ty);
                    // A constraint naming a declared *trait* is a bound, not a type to match
                    // exactly (`type ID as IdentityKey`); only the `IdentityKey` marker is
                    // verified here, other trait bounds are left to the Rust compile.
                    let is_trait_bound = matches!(constraint, Type::Named(n) if self.traits.contains_key(n.as_str()));
                    if is_trait_bound {
                        if constraint_name == "IdentityKey" && !Self::is_identity_key_type(&def.ty) {
                            return Err(err(
                                format!("struct '{}': associated type '{}' is '{}', which cannot be an identity key \
                                         (keys must be Clone + Eq + Hash: no floats, dictionaries, sets, or function values)",
                                    decl.name, assoc.name, def_name),
                                def.line,
                            ));
                        }
                    } else if constraint_name != def_name {
                        return Err(err(
                            format!("struct '{}': associated type '{}' must be '{}' (as required by '{}'), but got '{}'",
                                decl.name, assoc.name, constraint_name, trait_name, def_name),
                            def.line,
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Attribute a runtime error to the file whose code raised it. The innermost frame to see
    /// the error wins: an imported module's file when `scope` descends from that module's env,
    /// else an empty path (= the entry file). Without this, a line number from an imported
    /// module was printed against the entry file.
    pub(crate) fn tag_error_file<T>(&self, scope: &EnvRef, result: Result<T, Signal>) -> Result<T, Signal> {
        match result {
            Err(Signal::Error(mut e)) if e.file.is_none() => {
                e.file = Some(self.file_for_env(scope).unwrap_or_default());
                Err(Signal::Error(e))
            }
            other => other,
        }
    }

    fn file_for_env(&self, scope: &EnvRef) -> Option<PathBuf> {
        let mut cur = Some(Rc::clone(scope));
        while let Some(env) = cur {
            if let Some((_, path)) = self.module_files.iter().find(|(m, _)| Rc::ptr_eq(m, &env)) {
                return Some(path.clone());
            }
            cur = env.borrow().parent.clone();
        }
        None
    }

    fn exec_use(&mut self, decl: &UseDecl, env: EnvRef) -> Result<(), Signal> {
        // Convert `use a.b.c` → relative path `a/b/c.br`
        let rel: PathBuf = decl.path.iter().collect::<PathBuf>().with_extension("br");

        // Search in registered paths
        let mut found: Option<PathBuf> = None;
        for base in &self.search_paths {
            let candidate = base.join(&rel);
            if candidate.exists() {
                found = Some(candidate);
                break;
            }
        }

        let abs = match found {
            Some(p) => p,
            // No .br file found — treat as a native Rust module (pass-through for the
            // transpiler; the interpreter simply ignores it since native symbols are not
            // available at interpretation time).
            None => return Ok(()),
        };

        let canonical = abs.canonicalize().map_err(|e| {
            err(format!("cannot resolve '{}': {}", abs.display(), e), decl.line)
        })?;
        // Already fully loaded (whether reached directly before, or only transitively via
        // another module's own `use`) — reuse the cached program/env rather than re-parsing
        // and re-executing it, but still (re-)bind its items into *this* importer's scope.
        // Skipping that bind step here is exactly the bug this cache exists to avoid: it
        // used to return early with no binding at all, which happened to leave functions/
        // structs visible via other paths but silently hid top-level `let` constants when
        // the same module was imported transitively before being imported directly.
        if let Some((program, module_env)) = self.loaded_modules.get(&canonical) {
            let program = Rc::clone(program);
            let module_env = Rc::clone(module_env);
            return Self::bind_module_items(&program, decl, module_env, env, &decl.path.join("."));
        }
        // Circular import guard — breaks the cycle the same way the old single-`HashSet`
        // guard did: a `use` reached again while its own module is still mid-load is
        // silently skipped (no binding), since that module's items aren't fully executed yet.
        if self.loaded.contains(&canonical) {
            return Ok(());
        }
        self.loaded.insert(canonical.clone());

        // Add the module's directory to search paths for transitive `use`
        if let Some(dir) = canonical.parent() {
            if !self.search_paths.contains(&dir.to_path_buf()) {
                self.search_paths.push(dir.to_path_buf());
            }
        }

        let source = std::fs::read_to_string(&canonical).map_err(|e| {
            err(format!("cannot read '{}': {}", canonical.display(), e), decl.line)
        })?;

        let tokens = crate::lexer::lex(&source).map_err(|e| {
            err(format!("lex error in '{}': {}", canonical.display(), e), decl.line)
        })?;

        let program = crate::parser::parse(tokens).map_err(|e| {
            err(format!("parse error in '{}': {}", canonical.display(), e), decl.line)
        })?;
        // Every other entry point (`run_file`, `parse_and_merge_program`, the
        // transpile/build paths) runs the early AST desugar passes on a program
        // right after parsing, before anything else sees it — this runtime
        // `use` loader is the interpreter's own separate parse path for
        // imported modules and must do the same. Otherwise inline kernels keep
        // their device body in a host expression (where `gpu` is undefined),
        // and a dynamic-shape
        // `[T, width, height]` kernel field defined in a `use`-imported module
        // (as opposed to the entry file itself) reached `exec_item` still
        // holding an un-desugared `Type::LabeledArray`, which then failed at
        // eval time (confirmed via a real crash migrating whisper-boring's
        // audio_gpu.br — see `dynamic_shape_kernel_field_in_a_use_imported_
        // module_works` in `tests_labeled_array.rs`).
        let program = crate::desugar_inline_kernel::desugar_inline_kernels(program);
        let program = crate::desugar_labeled_array::desugar_labeled_array(program);
        // Array-block sugar (`Column:` + indented items) in the imported module, resolved against
        // its own imports and this project's `[deps]` like the entry file's.
        let program = crate::desugar_array_block::desugar_array_block_with_imports(program, canonical.parent(), &self.deps).map_err(|e| err(e.msg(), decl.line))?;
        let program = crate::lower_view::lower_module_with_imports(program, Some(canonical.parent().unwrap_or(std::path::Path::new("."))), &self.deps).map_err(|e| err(e.msg(), decl.line))?;

        let module_env = Env::child(Rc::clone(&env));
        self.module_files.push((Rc::clone(&module_env), canonical.clone()));
        let r = self.pre_register_free_functions(&program.items, Rc::clone(&module_env));
        self.tag_error_file(&module_env, r)?;
        for item in &program.items {
            if Self::is_pre_registered_free_function(item) {
                continue;
            }
            let r = self.exec_item(item, Rc::clone(&module_env));
            self.tag_error_file(&module_env, r)?;
        }
        self.loaded.remove(&canonical);
        let program = Rc::new(program);
        self.loaded_modules.insert(canonical, (Rc::clone(&program), Rc::clone(&module_env)));
        Self::bind_module_items(&program, decl, module_env, env, &decl.path.join("."))
    }

    /// Bind a parsed module's items into the importing scope, per `decl.items`
    /// (empty ⇒ every named item; non-empty ⇒ only the listed, `pub`-required
    /// names). Shared tail of `exec_use` (a real file on disk) and
    /// `exec_boring_stdlib_use` (an embedded stdlib module) — both have
    /// already parsed the module's `Program` and executed its items into
    /// `module_env` by this point; only the export step differs by nothing,
    /// which is why it's factored out here instead of duplicated.
    /// Bind `val` as `name` in `env`. A function bound where another function of that name is
    /// already visible (from a different imported file or the importer itself) becomes an overload
    /// set, exactly like two same-file `def`s; the same function arriving twice (a module reached
    /// both directly and through another module) is kept once. An ambiguous pair exits with the
    /// usual overload error rather than letting one file's version win silently.
    fn bind_imported_value(env: &EnvRef, name: &str, val: Value) {
        let existing = env.borrow().vars.get(name).cloned();
        let variants_of = |v: &Value| -> Option<Vec<(FnDecl, EnvRef)>> {
            match v {
                Value::Fn { decl, captured } => Some(vec![((**decl).clone(), Rc::clone(captured))]),
                Value::OverloadedFn { variants, .. } => Some(variants.clone()),
                _ => None,
            }
        };
        let (Some(old), Some(new)) = (existing.as_ref().and_then(variants_of), variants_of(&val)) else {
            env.borrow_mut().define(name, val);
            return;
        };
        let mut merged = old;
        for (d, cap) in new {
            if merged.iter().any(|(e, c)| Rc::ptr_eq(c, &cap) && e.line == d.line && e.col == d.col && e.name == d.name) { continue; }
            for (e, _) in &merged { check_overload_conflict_or_exit(e, &d, 0); }
            merged.push((d, cap));
        }
        let value = if merged.len() == 1 {
            let (decl, captured) = merged.remove(0);
            Value::Fn { decl: Box::new(decl), captured }
        } else {
            Value::OverloadedFn { name: name.to_string(), variants: merged }
        };
        env.borrow_mut().define(name, value);
    }

    fn bind_module_items(
        program: &Program,
        decl: &UseDecl,
        module_env: EnvRef,
        env: EnvRef,
        module_label: &str,
    ) -> Result<(), Signal> {
        if decl.items.is_empty() {
            // No filter — export every named item (pub or not).
            // Within a project, all symbols from sibling files are accessible;
            // `pub` only controls external-package visibility (like Rust's pub(crate)).
            for item in &program.items {
                if let Some((name, _)) = Self::item_pub_name(item) {
                    if let Some(val) = module_env.borrow().get(name) {
                        // For enum namespaces, also export each variant as a bare name.
                        if let Value::EnumNamespace { ref variants, .. } = val {
                            for (variant_name, variant_val) in variants.iter() {
                                env.borrow_mut().define(variant_name, variant_val.clone());
                            }
                        }
                        Self::bind_imported_value(&env, name, val);
                    }
                }
            }
        } else {
            // Selective import — only export the listed names.
            for item_name in &decl.items {
                // Must be declared pub in the module.
                let is_pub = program.items.iter().any(|item| {
                    matches!(Self::item_pub_name(item), Some((n, true)) if n == item_name)
                });
                if !is_pub {
                    return Err(err(
                        format!("'{}' is not exported by module '{}'", item_name, module_label),
                        decl.line,
                    ));
                }
                if let Some(val) = module_env.borrow().get(item_name) {
                    Self::bind_imported_value(&env, item_name, val);
                }
            }
        }
        Ok(())
    }

    /// `use boring.<module>` — resolve `module` against the embedded
    /// first-party stdlib (`crate::stdlib_embed`) rather than the filesystem.
    /// Unlike `exec_use`'s "not found ⇒ assume native Rust module, no-op"
    /// fallback, an unrecognized `boring.*` name is always a hard error:
    /// `boring` is not a real crate, so there's no legitimate native meaning
    /// to fall back to.
    fn exec_boring_stdlib_use(&mut self, decl: &UseDecl, module: &str, env: EnvRef) -> Result<(), Signal> {
        let Some(source) = crate::stdlib_embed::lookup(module) else {
            return Err(err(format!("unknown boring stdlib module '{module}'"), decl.line));
        };

        // Same cache `exec_use` shares — keyed on a synthetic path since there's no real
        // file to canonicalize. See its comment: an already-loaded module still needs
        // (re-)binding into *this* importer's scope even when its own load is skipped.
        let synthetic = crate::stdlib_embed::synthetic_path(module);
        if let Some((program, module_env)) = self.loaded_modules.get(&synthetic) {
            let program = Rc::clone(program);
            let module_env = Rc::clone(module_env);
            return Self::bind_module_items(&program, decl, module_env, env, &format!("boring.{module}"));
        }
        if self.loaded.contains(&synthetic) {
            return Ok(());
        }
        self.loaded.insert(synthetic.clone());

        let tokens = crate::lexer::lex(source).map_err(|e| {
            err(format!("lex error in boring.{module}: {e}"), decl.line)
        })?;
        let program = crate::parser::parse(tokens).map_err(|e| {
            err(format!("parse error in boring.{module}: {e}"), decl.line)
        })?;
        // See exec_use's comment on the same calls: every other entry point
        // runs the early AST desugar passes right after parsing.
        let program = crate::desugar_inline_kernel::desugar_inline_kernels(program);
        let program = crate::desugar_labeled_array::desugar_labeled_array(program);
        // Array-block sugar (`Column:` + indented items) in the imported module, resolved against
        // its own imports and this project's `[deps]` like the entry file's.
        let program = crate::desugar_array_block::desugar_array_block_with_imports(program, None, &self.deps).map_err(|e| err(e.msg(), decl.line))?;
        let program = crate::lower_view::lower_module_with_imports(program, None, &self.deps).map_err(|e| err(e.msg(), decl.line))?;

        let module_env = Env::child(Rc::clone(&env));
        self.pre_register_free_functions(&program.items, Rc::clone(&module_env))?;
        for item in &program.items {
            if Self::is_pre_registered_free_function(item) {
                continue;
            }
            self.exec_item(item, Rc::clone(&module_env))?;
        }
        self.loaded.remove(&synthetic);
        let program = Rc::new(program);
        self.loaded_modules.insert(synthetic, (Rc::clone(&program), Rc::clone(&module_env)));
        Self::bind_module_items(&program, decl, module_env, env, &format!("boring.{module}"))
    }

    /// `use <name>.xxx` where `name` is a project dependency declared in `boring.toml`
    /// `[deps]` (`self.deps[name]`, resolved to that dependency's own `src/` directory —
    /// see `BoringToml::resolve_deps` and docs/cross-project-code-sharing-gap.md). Unlike
    /// `exec_use`'s multi-root `search_paths` scan, a named dependency has exactly one
    /// root, so this resolves directly against it. Unlike `exec_use`'s "not found ⇒ assume
    /// native Rust module, no-op" fallback, a file genuinely missing under a *declared*
    /// dependency's `src/` is always a hard error — the user named this dependency for
    /// exactly this purpose, so silently doing nothing would be confusing, not helpful.
    fn exec_named_dep_use(&mut self, decl: &UseDecl, dep_name: &str, env: EnvRef) -> Result<(), Signal> {
        let root = self.deps[dep_name].clone();
        let rel: PathBuf = decl.path[1..].iter().collect::<PathBuf>().with_extension("br");
        let abs = root.join(&rel);
        if !abs.exists() {
            return Err(err(
                format!("cannot find '{}' in dependency '{}' (looked in {})", rel.display(), dep_name, root.display()),
                decl.line,
            ));
        }

        let canonical = abs.canonicalize().map_err(|e| {
            err(format!("cannot resolve '{}': {}", abs.display(), e), decl.line)
        })?;
        // Same cache `exec_use` shares — see its comment: an already-loaded module still
        // needs (re-)binding into *this* importer's scope even when its own load is skipped.
        if let Some((program, module_env)) = self.loaded_modules.get(&canonical) {
            let program = Rc::clone(program);
            let module_env = Rc::clone(module_env);
            return Self::bind_module_items(&program, decl, module_env, env, &format!("{}.{}", dep_name, decl.path[1..].join(".")));
        }
        if self.loaded.contains(&canonical) {
            return Ok(());
        }
        self.loaded.insert(canonical.clone());

        let source = std::fs::read_to_string(&canonical).map_err(|e| {
            err(format!("cannot read '{}': {}", canonical.display(), e), decl.line)
        })?;
        let tokens = crate::lexer::lex(&source).map_err(|e| {
            err(format!("lex error in '{}': {}", canonical.display(), e), decl.line)
        })?;
        let program = crate::parser::parse(tokens).map_err(|e| {
            err(format!("parse error in '{}': {}", canonical.display(), e), decl.line)
        })?;
        // See exec_use's comment on the same calls: every other entry point
        // runs the early AST desugar passes right after parsing.
        let program = crate::desugar_inline_kernel::desugar_inline_kernels(program);
        let program = crate::desugar_labeled_array::desugar_labeled_array(program);
        // Array-block sugar (`Column:` + indented items) in the imported module, resolved against
        // its own imports and this project's `[deps]` like the entry file's.
        let program = crate::desugar_array_block::desugar_array_block_with_imports(program, canonical.parent(), &self.deps).map_err(|e| err(e.msg(), decl.line))?;
        let program = crate::lower_view::lower_module_with_imports(program, Some(canonical.parent().unwrap_or(std::path::Path::new("."))), &self.deps).map_err(|e| err(e.msg(), decl.line))?;

        let module_env = Env::child(Rc::clone(&env));
        self.module_files.push((Rc::clone(&module_env), canonical.clone()));
        let r = self.pre_register_free_functions(&program.items, Rc::clone(&module_env));
        self.tag_error_file(&module_env, r)?;
        for item in &program.items {
            if Self::is_pre_registered_free_function(item) {
                continue;
            }
            let r = self.exec_item(item, Rc::clone(&module_env));
            self.tag_error_file(&module_env, r)?;
        }
        self.loaded.remove(&canonical);
        let program = Rc::new(program);
        self.loaded_modules.insert(canonical, (Rc::clone(&program), Rc::clone(&module_env)));
        Self::bind_module_items(&program, decl, module_env, env, &format!("{}.{}", dep_name, decl.path[1..].join(".")))
    }

    fn exec_item(&mut self, item: &Item, env: EnvRef) -> Result<(), Signal> {
        match item {
            Item::Use(decl) => self.exec_use_decl(decl, env),
            Item::Fn(decl) => {
                // Check param and return types for unqualified named types
                if let Some(ret) = &decl.return_ty {
                    self.check_type_has_qualifier(ret, decl.line)?;
                }
                for param in &decl.params {
                    if let Some(ty) = &param.ty {
                        self.check_type_has_qualifier(ty, param.line)?;
                    }
                }
                // `native` functions are implemented by the runtime; don't shadow built-ins.
                if !decl.is_native {
                    if let Some(type_name) = &decl.qualifier {
                        // `def TypeName.method()` at top-level — inject into the struct's
                        // method list, exactly like `ext TypeName:` does.
                        let existing = env.borrow().get(type_name);
                        match existing {
                            Some(Value::Struct { decl: mut struct_decl, captured: struct_cap }) => {
                                struct_decl.methods.retain(|m| m.name != decl.name);
                                struct_decl.methods.push(decl.clone());
                                env.borrow_mut().define(type_name, Value::Struct {
                                    decl: struct_decl,
                                    captured: struct_cap,
                                });
                            }
                            _ => {
                                return Err(err(
                                    format!("def {}.{}: unknown struct '{}'", type_name, decl.name, type_name),
                                    decl.line,
                                ));
                            }
                        }
                    } else {
                        let new_fn = Value::Fn { decl: Box::new(decl.clone()), captured: Rc::clone(&env) };
                        // Check if this name is already defined as a function — if so, upgrade to OverloadedFn.
                        let existing = env.borrow().vars.get(&decl.name).cloned();
                        match existing {
                            Some(Value::Fn { decl: existing_decl, captured: existing_cap }) => {
                                // Conflict check: default params must not create ambiguous overloads.
                                check_overload_conflict_or_exit(&existing_decl, decl, 0);
                                let overloaded = Value::OverloadedFn {
                                    name: decl.name.clone(),
                                    variants: vec![
                                        (*existing_decl, existing_cap),
                                        (decl.clone(), Rc::clone(&env)),
                                    ],
                                };
                                env.borrow_mut().define(&decl.name, overloaded);
                            }
                            Some(Value::OverloadedFn { name, mut variants }) => {
                                // Check the new variant against every existing one.
                                for (existing_decl, _) in &variants {
                                    check_overload_conflict_or_exit(existing_decl, decl, 0);
                                }
                                variants.push((decl.clone(), Rc::clone(&env)));
                                env.borrow_mut().define(&decl.name, Value::OverloadedFn { name, variants });
                            }
                            _ => {
                                env.borrow_mut().define(&decl.name, new_fn);
                            }
                        }
                    }
                }
                Ok(())
            }
            Item::Struct(decl) => {
                self.check_conformance(decl)?;
                // Guard: if the first `as` item is a struct name, reject it —
                // use composition + `as Type:` instead.
                if let Some(first_proto) = decl.protocols.first() {
                    let pval = env.borrow().get(first_proto);
                    if matches!(pval, Some(Value::Struct { .. })) {
                        return Err(err(
                            format!(
                                "struct '{}' cannot inherit from struct '{}' — use composition (add a '{}' field) and define 'as {}:' for explicit conversion",
                                decl.name, first_proto, first_proto, first_proto
                            ),
                            decl.line,
                        ));
                    }
                }
                let mut merged = decl.clone();
                // Inject trait default implementations for methods not overridden by the struct.
                for proto in &decl.protocols {
                    if let Some(trait_decl) = self.traits.get(proto.as_str()).cloned() {
                        for default_fn in &trait_decl.defaults {
                            if !merged.methods.iter().any(|m| m.name == default_fn.name) {
                                merged.methods.push(default_fn.clone());
                            }
                        }
                    }
                }
                // Register the merged struct first so `type let`/`type var` defaults can construct `Self`.
                let val = Value::Struct { decl: Box::new(merged), captured: Rc::clone(&env) };
                env.borrow_mut().define(&decl.name, val.clone());
                // Also register in global so call_method can find it by type_name regardless of nesting depth.
                if !Rc::ptr_eq(&env, &self.global) {
                    self.global.borrow_mut().define(&decl.name, val);
                }
                // Initialise type vars/lets: evaluate default expressions and store them.
                for tv in &decl.type_vars {
                    let key = format!("{}::{}", decl.name, tv.name);
                    let val = self.eval_expr(&tv.default, Rc::clone(&env))?;
                    self.type_var_store.insert(key, val);
                }
                // Check that every field type carries a qualifier for heap types
                for field in &decl.fields {
                    self.check_type_has_qualifier(&field.ty, field.line)?;
                }
                // Check method param and return types
                for method in &decl.methods {
                    if let Some(ret) = &method.return_ty {
                        self.check_type_has_qualifier(ret, method.line)?;
                    }
                    for param in &method.params {
                        if let Some(ty) = &param.ty {
                            self.check_type_has_qualifier(ty, param.line)?;
                        }
                    }
                }
                // Check setter param types
                for setter in &decl.setters {
                    self.check_type_has_qualifier(&setter.param_ty, setter.line)?;
                }
                Ok(())
            }
            Item::Enum(decl) => {
                Self::check_enum_field_qualifiers(decl)?;
                let mut variants = HashMap::new();
                for variant in &decl.variants {
                    if variant.fields.is_empty() {
                        variants.insert(
                            variant.name.clone(),
                            Value::EnumVariant {
                                type_name: decl.name.clone(),
                                variant: variant.name.clone(),
                                fields: vec![],
                            },
                        );
                    } else {
                        // Constructor function
                        let type_name = decl.name.clone();
                        let variant_name = variant.name.clone();
                        let field_count = variant.fields.len();
                        // We'll store it as a constructor value
                        variants.insert(
                            variant.name.clone(),
                            Value::EnumVariant {
                                type_name: type_name.clone(),
                                variant: variant_name.clone(),
                                fields: vec![], // will be populated on call
                            },
                        );
                        let _ = field_count; // suppress warning
                    }
                }
                let ns = Value::EnumNamespace {
                    name: decl.name.clone(),
                    variants: Box::new(variants),
                    methods: Box::new(decl.methods.clone()),
                    setters: Box::new(decl.setters.clone()),
                    conversions: Box::new(decl.conversions.clone()),
                    protocols: Box::new(decl.protocols.clone()),
                    type_methods: Box::new(decl.type_methods.clone()),
                    captured: Rc::clone(&env),
                };
                self.enums.insert(decl.name.clone(), decl.clone());
                // Also define each variant as a bare name so they're accessible from
                // struct methods whose captured env is this module env.
                if let Value::EnumNamespace { ref variants, .. } = ns {
                    for (vname, vval) in variants.iter() {
                        env.borrow_mut().define(vname, vval.clone());
                    }
                }
                env.borrow_mut().define(&decl.name, ns.clone());
                if !Rc::ptr_eq(&env, &self.global) {
                    self.global.borrow_mut().define(&decl.name, ns);
                }
                Ok(())
            }
            Item::Trait(decl) => {
                self.traits.insert(decl.name.clone(), decl.clone());
                Ok(())
            }
            Item::Let(stmt) => {
                if stmt.is_startup_entity() || stmt.is_asset_let() {
                    env.borrow_mut().define(&stmt.name, Value::Nil);
                    return Ok(());
                }
                // Top-level lets are always global; `is_static` here is a no-op
                // (top-level is already global), but we honour `is_pub` as a marker.
                if let Some(ty) = &stmt.ty {
                    self.check_type_has_qualifier(ty, stmt.line)?;
                }
                // Deferred initialisation (`let v` / `var v` without `= expr`).
                // Always mutable so the first branch assignment is allowed.
                let Some(stmt_value) = &stmt.value else {
                    env.borrow_mut().define_mut(&stmt.name, Value::Uninitialized);
                    return Ok(());
                };
                Self::check_no_owned_extract(stmt_value, &env, stmt.line)?;
                let val = self.eval_expr(stmt_value, Rc::clone(&env))?;
                let val = if stmt.ty.as_ref().is_some_and(|t| self.type_is_alias(t)) { val } else { self.field_read_copy(stmt_value, val, &env) };
                // Apply type coercion if annotation is present (e.g. Int literal → Uint).
                // Also try implicit user-defined `as T:` conversion when needed.
                let val = if let Some(ty) = &stmt.ty {
                    let resolved = self.resolve_type(ty);
                    Self::check_fixed_binding(&val, stmt_value, &resolved, &stmt.name, stmt.line)?;
                    let coerced = Self::coerce_to_type(val, &resolved);
                    if !self.value_matches_type(&coerced, &resolved) {
                        match self.cast_value(coerced.clone(), &resolved, stmt.line) {
                            Ok(converted) if self.value_matches_type(&converted, &resolved) => converted,
                            _ => {
                                let is_inferred = Self::is_inferred_type(&resolved);
                                let is_concrete = !is_inferred;
                                if is_concrete {
                                    return Err(err(
                                        format!(
                                            "cannot assign {} to '{}': expected {}",
                                            coerced.type_name(),
                                            stmt.name,
                                            Self::display_type(&resolved),
                                        ),
                                        stmt.line,
                                    ));
                                }
                                coerced
                            }
                        }
                    } else { coerced }
                } else { val };
                let inferred_coll = if stmt.ty.is_none() { self.infer_collection_type(stmt_value, &env) } else { None };
                env.borrow_mut().set_inferred_type(&stmt.name, inferred_coll);
                let inferred_opt = stmt.ty.is_none() && self.expr_is_optional(stmt_value, &env);
                env.borrow_mut().set_inferred_optional(&stmt.name, inferred_opt);
                // Capture copy-ness before `val` is consumed by define()
                let val_is_copy = Self::is_copy_value(&val);
                let is_shared_ty = stmt.ty.as_ref().map(|ty| {
                    matches!(self.resolve_type(ty).without_mut(), Type::Qualified(_, OwnerQual::Shared))
                }).unwrap_or(false);
                let is_actor_ty = stmt.ty.as_ref().map(|ty| {
                    matches!(self.resolve_type(ty).without_mut(), Type::Qualified(_, OwnerQual::Actor | OwnerQual::ActorTask | OwnerQual::Guard | OwnerQual::GuardTask))
                }).unwrap_or(false);
                // Propagate shared/actor status from source when no type annotation.
                let src_var_name = stmt.value.as_ref().and_then(|v| {
                    if let ExprKind::Var(s) = &v.kind { Some(s.clone()) } else { None }
                });
                let src_is_shared = !is_shared_ty && !is_actor_ty && src_var_name.as_ref()
                    .map(|s| env.borrow().is_shared(s.as_str()))
                    .unwrap_or(false);
                let src_is_actor = !is_shared_ty && !is_actor_ty && src_var_name.as_ref()
                    .map(|s| env.borrow().is_actor(s.as_str()))
                    .unwrap_or(false);
                let is_shared_var = stmt.binding.is_mutable() && (is_shared_ty || src_is_shared);
                if is_shared_var {
                    env.borrow_mut().define_shared_mut(&stmt.name, val);
                } else if stmt.binding.is_mutable() {
                    env.borrow_mut().define_mut(&stmt.name, val);
                } else {
                    env.borrow_mut().define(&stmt.name, val);
                }
                // See the matching comment in `exec.rs`'s `Stmt::Let` — content
                // mutation permission is independent of the rebind axis above.
                if crate::ast::binding_grants_mut(&stmt.binding, stmt.var_mut, stmt.ty.as_ref()) {
                    env.borrow_mut().mark_content_mutable(&stmt.name);
                }
                if let Some(ty) = &stmt.ty {
                    env.borrow_mut().mark_declared_type(&stmt.name, ty.clone());
                    let resolved = self.resolve_type(ty);
                    if Self::type_has_owned_elems(&resolved) {
                        env.borrow_mut().mark_owned_collection(&stmt.name);
                        Self::invalidate_owned_collection_sources(&resolved, stmt_value, &env);
                    }
                    if Self::type_annotation_is_task_safe(&resolved) {
                        env.borrow_mut().mark_task_safe(&stmt.name);
                    }
                    if matches!(resolved, Type::Qualified(_, OwnerQual::Owned)) {
                        env.borrow_mut().mark_owned_var(&stmt.name);
                    }
                    // Track interior-mutable qualifiers (still gated by `mut`/`var` for `def`
                    // calls, like every other binding — this flag only exempts `'actor`/`'guard`
                    // from the separate `'shared` "no interior mutability" diagnostic below).
                    if is_actor_ty {
                        env.borrow_mut().mark_actor(&stmt.name);
                    }
                    // let T'shared: add to shared_bindings (def methods forbidden, no move on assign).
                    if is_shared_ty {
                        env.borrow_mut().shared_bindings.insert(stmt.name.clone());
                    }
                }
                // Propagate shared/actor to dest when inferred from source.
                if src_is_shared {
                    env.borrow_mut().shared_bindings.insert(stmt.name.clone());
                }
                if src_is_actor {
                    env.borrow_mut().mark_actor(&stmt.name);
                }
                // Move semantics: `let b = a` moves non-copy values by default.
                // Copy types (int, float, bool, nil, void, string) are copied, not moved.
                // Borrow annotations (`T&`) alias rather than move.
                // 'shared/'actor/'guard bindings are reference-counted — assignment is an alias,
                // not a move. Both source and dest remain valid.
                let is_borrow = stmt.ty.as_ref().map(|ty| {
                    matches!(self.resolve_type(ty).without_mut(), Type::Qualified(_, OwnerQual::Borrow | OwnerQual::BorrowMut | OwnerQual::BorrowShared))
                }).unwrap_or(false);
                let src_is_rc_like = src_var_name.as_ref().map(|s| {
                    env.borrow().is_shared(s.as_str()) || env.borrow().is_actor(s.as_str())
                }).unwrap_or(false);
                if !val_is_copy && !is_borrow && !src_is_rc_like {
                    if let Some(v) = &stmt.value {
                        if let ExprKind::Var(src) = &v.kind {
                            env.borrow_mut().set_moved(src.as_str());
                        }
                    }
                }
                Ok(())
            }
            Item::Ext(decl) => {
                // All-native ext on an unknown or opaque (RustType/primitive) target
                // is a documentation-only declaration.  Skip silently — the runtime
                // already provides the methods.
                let is_doc_only = decl.methods.iter().all(|m| m.is_native)
                    && decl.setters.is_empty()
                    && decl.conversions.is_empty()
                    && decl.assoc_type_defs.is_empty();

                // Retrieve the existing struct/enum value
                let existing = env.borrow().get(&decl.type_name);
                let existing = match existing {
                    Some(Value::RustType { .. }) if is_doc_only => return Ok(()),
                    Some(v) => v,
                    None if is_doc_only => return Ok(()),
                    None => return Err(err(
                        format!("ext: unknown type '{}'", decl.type_name),
                        decl.line,
                    )),
                };

                // An `ext` of the same struct in another imported file already extended the global
                // registration; start from it so the extensions of several files accumulate.
                let existing = match (&existing, self.global.borrow().get(&decl.type_name)) {
                    (Value::Struct { .. }, Some(g @ Value::Struct { .. })) if !Rc::ptr_eq(&env, &self.global) => g,
                    _ => existing,
                };

                // Handle enum ext
                if let Value::EnumNamespace { name, variants, mut methods, setters: mut enum_setters, mut conversions, mut protocols, type_methods: enum_type_methods, captured: enum_captured } = existing {
                    for m in &decl.methods {
                        methods.retain(|existing_m| {
                            existing_m.name != m.name || !params_same_signature(existing_m, m)
                        });
                        methods.push(m.clone());
                    }
                    for s in &decl.setters {
                        enum_setters.retain(|existing_s: &SetDecl| existing_s.name != s.name);
                        enum_setters.push(s.clone());
                    }
                    for conv in &decl.conversions {
                        let conv_ty = format!("{:?}", conv.ty);
                        conversions.retain(|existing| format!("{:?}", existing.ty) != conv_ty);
                        conversions.push(conv.clone());
                    }
                    for trait_name in &decl.traits {
                        if !protocols.contains(trait_name) {
                            protocols.push(trait_name.clone());
                        }
                    }
                    // Verify conformance
                    let all_methods: std::collections::HashSet<&str> = methods.iter().map(|m| m.name.as_str()).collect();
                    for trait_name in &decl.traits {
                        let Some(trait_decl) = self.traits.get(trait_name.as_str()) else { continue };
                        let missing: Vec<&str> = trait_decl.signatures.iter()
                            .filter(|sig| !all_methods.contains(sig.name.as_str()))
                            .map(|sig| sig.name.as_str())
                            .collect();
                        if !missing.is_empty() {
                            return Err(err(
                                format!("ext '{}' as '{}': missing method(s): {}",
                                    decl.type_name, trait_name, missing.join(", ")),
                                decl.line,
                            ));
                        }
                    }
                    let updated = Value::EnumNamespace { name, variants, methods, setters: enum_setters, conversions, protocols, type_methods: enum_type_methods, captured: enum_captured };
                    env.borrow_mut().define(&decl.type_name, updated);
                    return Ok(());
                }

                let Value::Struct { decl: mut struct_decl, captured } = existing else {
                    return Err(err(
                        format!("ext: '{}' is not a struct or enum", decl.type_name),
                        decl.line,
                    ));
                };

                // Merge methods: ext overrides an existing method with the SAME signature
                // (same name + same param types), but preserves methods with the same
                // name but different param types (overloads).
                for m in &decl.methods {
                    struct_decl.methods.retain(|existing_m| {
                        existing_m.name != m.name || !params_same_signature(existing_m, m)
                    });
                    struct_decl.methods.push(m.clone());
                }
                // Merge setters
                for s in &decl.setters {
                    struct_decl.setters.retain(|existing_s| existing_s.name != s.name);
                    struct_decl.setters.push(s.clone());
                }
                // Merge as-conversions (keyed by target type display)
                for conv in &decl.conversions {
                    let conv_ty = format!("{:?}", conv.ty);
                    struct_decl.conversions.retain(|existing| format!("{:?}", existing.ty) != conv_ty);
                    struct_decl.conversions.push(conv.clone());
                }
                // Register traits declared in the `as` clause
                for trait_name in &decl.traits {
                    if !struct_decl.protocols.contains(trait_name) {
                        struct_decl.protocols.push(trait_name.clone());
                    }
                }

                // Verify conformance for all traits claimed by this ext
                let all_methods: std::collections::HashSet<&str> = struct_decl.methods.iter()
                    .map(|m| m.name.as_str())
                    .collect();

                let claimed_traits: Vec<String> = decl.traits.to_vec();

                for trait_name in &claimed_traits {
                    let Some(trait_decl) = self.traits.get(trait_name.as_str()) else { continue };
                    let missing: Vec<&str> = trait_decl.signatures.iter()
                        .filter(|sig| !all_methods.contains(sig.name.as_str()))
                        .map(|sig| sig.name.as_str())
                        .collect();
                    if !missing.is_empty() {
                        return Err(err(
                            format!("ext '{}' as '{}': missing method(s): {}",
                                decl.type_name, trait_name, missing.join(", ")),
                            decl.line,
                        ));
                    }
                }

                // Re-register the updated struct
                let updated = Value::Struct { decl: struct_decl, captured };
                // An `ext` in an imported file extends the type for every file: method dispatch
                // finds the struct through the global registry (see the `Item::Struct` arm).
                if !Rc::ptr_eq(&env, &self.global) && matches!(self.global.borrow().get(&decl.type_name), Some(Value::Struct { .. })) {
                    self.global.borrow_mut().define(&decl.type_name, updated.clone());
                }
                env.borrow_mut().define(&decl.type_name, updated);
                Ok(())
            }
            Item::Alias(decl) => {
                self.aliases.insert(decl.name.clone(), decl.ty.clone());
                if decl.newtype {
                    // Register a pass-through constructor: `UserId(42)` → 42 at runtime.
                    // The type system enforcement only matters at compile/transpile time.
                    let ctor_name = decl.name.clone();
                    env.borrow_mut().define(&ctor_name, Value::NativeFn {
                        name: ctor_name.clone(),
                        func: |args, line| {
                            args.first().cloned().ok_or_else(|| Signal::Error(RuntimeError {
                                line,
                                message: "newtype constructor requires one argument".into(), col: 0, len: 0, file: None,
                            }))
                        },
                    });
                }
                Ok(())
            }
            Item::Stmt(stmt) => {
                self.exec_stmt(stmt, Rc::clone(&env))?;
                Ok(())
            }
            // `mod name:` — flat scoping: items are executed in the current env.
            // Module structure is preserved in the AST for the Rust transpiler.
            Item::Mod(decl) => {
                // The containing program/module pre-pass recursively registered these.
                for item in &decl.items {
                    if Self::is_pre_registered_free_function(item) {
                        continue;
                    }
                    self.exec_item(item, Rc::clone(&env))?;
                }
                Ok(())
            }
            Item::Kernel(decl) => {
                self.exec_kernel_decl(decl, env)
            }
        }
    }

}

fn strip_qualifiers(ty: &Type) -> &Type {
    match ty {
        Type::Qualified(inner, _) => strip_qualifiers(inner),
        other => other,
    }
}

fn type_matches(a: &Type, b: &Type) -> bool {
    match (a, b) {
        // Fn subtyping: a non-throwing/non-task fn satisfies a throws/task parameter.
        // req (pure) is a subtype of def (mutating): a pure fn can be passed where mutating is expected.
        // (ret_a, params_a, throws_a, task_a, req_a) satisfies (ret_b, params_b, throws_b, task_b, req_b)
        // when ret/params match, throws_a <= throws_b, task_a <= task_b, req_a >= req_b.
        (Type::Fn(ra, pa, ta, ka, qa), Type::Fn(rb, pb, tb, kb, qb)) => {
            ra == rb && pa == pb
                && (!ta || *tb)   // if a throws, b must accept throws
                && (!ka || *kb)   // if a is task, b must accept task
                && (!qb || *qa)   // if b requires pure (req), a must also be pure
        }
        _ => a == b,
    }
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::new()
    }
}


#[cfg(test)]
mod tests;
pub(crate) mod eval_gpu;
