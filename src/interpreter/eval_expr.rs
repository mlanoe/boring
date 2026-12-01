use super::*;
use std::collections::{HashMap, VecDeque};
use std::cell::RefCell;
use std::rc::Rc;

// ─── Generic numeric promotion ───────────────────────────────────────────────
//
// Boring has 12 numeric Value kinds (Int/Uint/Uint8 plus the 9 fixed-width types).
// Same-kind arithmetic is still hand-written per operator (native wrapping ops, same
// as the original Int/Uint/Uint8 arms). This section generalizes the OTHER supported
// case — mixing a fixed-width kind with the flexible bare `Int`/`Uint` literal kind
// (e.g. `some_uint32_var + 1`) — instead of hand-writing the full pairwise matrix.
// Mixing two *distinct* explicit fixed-width kinds directly (`uint16_val + int32_val`)
// is intentionally unsupported (falls through to the existing "cannot add X and Y"
// error, requiring an explicit cast) — this mirrors Rust's own refusal to implicitly
// coerce between distinct integer types.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NumKind { Int, Uint, Uint8, Int8, Int16, Int32, Int64, Int128, Uint16, Uint32, Uint64, Uint128 }

impl NumKind {
    fn of(v: &Value) -> Option<NumKind> {
        Some(match v {
            Value::Int(_) => NumKind::Int,
            Value::Uint(_) => NumKind::Uint,
            Value::Uint8(_) => NumKind::Uint8,
            Value::Int8(_) => NumKind::Int8,
            Value::Int16(_) => NumKind::Int16,
            Value::Int32(_) => NumKind::Int32,
            Value::Int64(_) => NumKind::Int64,
            Value::Int128(_) => NumKind::Int128,
            Value::Uint16(_) => NumKind::Uint16,
            Value::Uint32(_) => NumKind::Uint32,
            Value::Uint64(_) => NumKind::Uint64,
            Value::Uint128(_) => NumKind::Uint128,
            _ => return None,
        })
    }

    fn bits(self) -> u32 {
        use NumKind::*;
        match self {
            Int8 | Uint8 => 8,
            Int16 | Uint16 => 16,
            Int32 | Uint32 => 32,
            Int | Uint | Int64 | Uint64 => 64,
            Int128 | Uint128 => 128,
        }
    }

    fn signed(self) -> bool {
        use NumKind::*;
        matches!(self, Int | Int8 | Int16 | Int32 | Int64 | Int128)
    }

    fn is_bare(self) -> bool { matches!(self, NumKind::Int | NumKind::Uint) }

    fn name(self) -> &'static str {
        match self {
            NumKind::Int => "int", NumKind::Uint => "uint", NumKind::Uint8 => "uint8",
            NumKind::Int8 => "int8", NumKind::Int16 => "int16", NumKind::Int32 => "int32",
            NumKind::Int64 => "int64", NumKind::Int128 => "int128",
            NumKind::Uint16 => "uint16", NumKind::Uint32 => "uint32",
            NumKind::Uint64 => "uint64", NumKind::Uint128 => "uint128",
        }
    }

    /// Result kind when mixing two *different* kinds where at least one is the bare
    /// `Int`/`Uint`. Returns `None` when neither is bare (unsupported direct mix).
    ///
    /// Rule: the wider kind wins. On a tied width with mixed signs: for every op
    /// except `Sub`, unsigned wins (matches the original `Int`+`Uint` precedent,
    /// symmetric regardless of operand order). `Sub`'s existing precedent is
    /// order-dependent (`Uint - Int` stays Uint, `Int - Uint` stays Int) — generalized
    /// here as "the LHS's kind wins on a tied-width sign mismatch".
    fn promote(ka: NumKind, kb: NumKind, is_sub: bool) -> Option<NumKind> {
        if ka == kb { return None; }
        if !ka.is_bare() && !kb.is_bare() { return None; }
        if ka.bits() != kb.bits() {
            return Some(if ka.bits() > kb.bits() { ka } else { kb });
        }
        if ka.signed() == kb.signed() {
            // Tied width, same sign, different kind label (bare vs. same-width specific
            // type, e.g. `Int` vs `Int64`) — prefer the more specific, non-bare kind.
            return Some(if ka.is_bare() { kb } else { ka });
        }
        if is_sub {
            Some(ka)
        } else {
            Some(if ka.signed() { kb } else { ka }) // unsigned wins
        }
    }
}

/// Widen any numeric Value's payload into i128 staging space. Returns `None` for
/// non-numeric values and for `Uint128` values above `i128::MAX` — that ultra-wide
/// corner case is intentionally not supported for mixed-kind arithmetic (same-kind
/// `Uint128 op Uint128` still works fully via native `u128` ops elsewhere).
fn value_as_i128(v: &Value) -> Option<i128> {
    Some(match v {
        Value::Int(n) => *n as i128,
        Value::Uint(n) => *n as i128,
        Value::Uint8(n) => *n as i128,
        Value::Int8(n) => *n as i128,
        Value::Int16(n) => *n as i128,
        Value::Int32(n) => *n as i128,
        Value::Int64(n) => *n as i128,
        Value::Int128(n) => *n,
        Value::Uint16(n) => *n as i128,
        Value::Uint32(n) => *n as i128,
        Value::Uint64(n) => *n as i128,
        Value::Uint128(n) => i128::try_from(*n).ok()?,
        _ => return None,
    })
}

/// Ordering of two numbers of any width (sized integers, floats), for the `min`/`max`
/// built-ins: integers compare exactly, anything involving a float compares as `f64`.
pub(crate) fn numeric_order(a: &Value, b: &Value) -> Option<std::cmp::Ordering> {
    if let (Some(x), Some(y)) = (value_as_i128(a), value_as_i128(b)) {
        return Some(x.cmp(&y));
    }
    numeric_as_f64(a)?.partial_cmp(&numeric_as_f64(b)?)
}

/// Any number as an `f64` (`None` for a non-number).
pub(crate) fn numeric_as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Float64(f) => Some(*f),
        Value::Float32(f) => Some(*f as f64),
        Value::Float16(f) => Some(f.to_f64()),
        other => value_as_i128(other).map(|n| n as f64),
    }
}

/// The sum of an array of integers of one width, in that width (`[uint]` sums to a `uint`).
/// `None` when an element is not an integer.
pub(crate) fn sum_integers(items: &[Value]) -> Option<Value> {
    let kind = NumKind::of(items.first()?)?;
    let mut total: i128 = 0;
    for v in items {
        total = total.wrapping_add(value_as_i128(v)?);
    }
    Some(i128_to_kind(kind, total))
}

/// Narrow an i128 staging value back into `kind`'s native Value (wrapping, matching
/// the `wrapping_*` semantics used throughout the same-kind arithmetic arms).
fn i128_to_kind(kind: NumKind, x: i128) -> Value {
    match kind {
        NumKind::Int => Value::Int(x as i64),
        NumKind::Uint => Value::Uint(x as u64),
        NumKind::Uint8 => Value::Uint8(x as u8),
        NumKind::Int8 => Value::Int8(x as i8),
        NumKind::Int16 => Value::Int16(x as i16),
        NumKind::Int32 => Value::Int32(x as i32),
        NumKind::Int64 => Value::Int64(x as i64),
        NumKind::Int128 => Value::Int128(x),
        NumKind::Uint16 => Value::Uint16(x as u16),
        NumKind::Uint32 => Value::Uint32(x as u32),
        NumKind::Uint64 => Value::Uint64(x as u64),
        NumKind::Uint128 => Value::Uint128(x as u128),
    }
}

// ─── float32 / float64 literal mixing ────────────────────────────────────────
//
// Unlike `int`/`uint`, `float` has no independent, pointer-width-style flexible
// type of its own — `float` IS `float64` (docs/float-width-types.md §2), so there
// is no separate "bare" Value variant the way `Value::Int` is separate from
// `Value::Int64`. The design still wants a bare, untyped float *literal* to mix
// freely with either width (§3: `float32 a = 1.0; a + 3.14` must work), while two
// already-resolved `float32`/`float64` values must not mix implicitly. Since a
// literal and a resolved value are otherwise indistinguishable once evaluated to
// a `Value`, the coercion has to look at the *source expression* before it's
// evaluated — done once, in `eval_binop`, ahead of dispatch to any operator.

/// True for `ExprKind::Float`/`ExprKind::Int` (optionally unary-negated) — the
/// untyped-literal shapes eligible to resolve to whichever float width the other
/// operand already has, mirroring how a bare `int`/`uint` *value* (not just a
/// literal) already mixes freely with any fixed-width integer via `NumKind`.
pub(super) fn is_untyped_numeric_literal(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Float(_) | ExprKind::Int(_) => true,
        ExprKind::UnaryOp(UnaryOp::Neg, inner) => is_untyped_numeric_literal(inner),
        _ => false,
    }
}

/// If exactly one side is `Float32` and the other `Float64`, and the `Float64`
/// side's own expression is an untyped literal, narrow that literal to `f32` so
/// same-kind arithmetic proceeds normally. Otherwise returns `(l, r)` unchanged —
/// in particular, two *resolved* `float32`/`float64` values are left mismatched,
/// which every operator's match falls through to its existing "cannot <op> X and
/// Y" error for, exactly as two distinct fixed-width int types already do.
fn coerce_float_literal_pair(l: Value, r: Value, lhs: &Expr, rhs: &Expr) -> (Value, Value) {
    match (&l, &r) {
        (Value::Float16(_), Value::Float64(f)) if is_untyped_numeric_literal(rhs) =>
            (l, Value::Float16(half::f16::from_f32(*f as f32))),
        (Value::Float64(f), Value::Float16(_)) if is_untyped_numeric_literal(lhs) =>
            (Value::Float16(half::f16::from_f32(*f as f32)), r),
        (Value::Float16(_), Value::Int(n)) if is_untyped_numeric_literal(rhs) =>
            (l, Value::Float16(half::f16::from_f32(*n as f32))),
        (Value::Int(n), Value::Float16(_)) if is_untyped_numeric_literal(lhs) =>
            (Value::Float16(half::f16::from_f32(*n as f32)), r),
        (Value::Float32(_), Value::Float64(f)) if is_untyped_numeric_literal(rhs) =>
            (l, Value::Float32(*f as f32)),
        (Value::Float64(f), Value::Float32(_)) if is_untyped_numeric_literal(lhs) =>
            (Value::Float32(*f as f32), r),
        _ => (l, r),
    }
}

/// A fixed-point operand next to an *untyped literal* resolves the literal to
/// the fixed format (`a * 2`, `x + 0.25`, `x < 1.5`); the literal is rounded to
/// nearest and an out-of-range one is a runtime error. Two resolved values of
/// different formats (or fixed and int/float variables) are left mismatched so
/// the operator reports the strict-mixing error.
#[allow(clippy::too_many_arguments)]
fn coerce_fixed_literal_pair(l: Value, r: Value, lhs: &Expr, rhs: &Expr, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Result<(Value, Value), Signal> {
    fn lit(v: &Value, fmt: &crate::fixed::FixedFmt) -> Option<Option<Value>> {
        match v {
            Value::Int(n) => Some(fmt.from_int(*n as i128).map(|r| Value::Fixed(r, *fmt))),
            Value::Float64(f) => Some(super::exec::fixed_from_f64_literal(*f, fmt).map(|r| Value::Fixed(r, *fmt))),
            _ => None,
        }
    }
    let oor = |fmt: &crate::fixed::FixedFmt, col, len| err_span(format!("literal out of range for {}", fmt.name()), line, col, len);
    if let Value::Fixed(_, fmt) = &l {
        if is_untyped_numeric_literal(rhs) {
            if let Some(res) = lit(&r, fmt) {
                return res.map(|v| (l.clone(), v)).ok_or_else(|| oor(fmt, rcol, rlen));
            }
        }
    }
    if let Value::Fixed(_, fmt) = &r {
        if is_untyped_numeric_literal(lhs) {
            if let Some(res) = lit(&l, fmt) {
                return res.map(|v| (v, r.clone())).ok_or_else(|| oor(fmt, lcol, llen));
            }
        }
    }
    Ok((l, r))
}

/// `+ - * / %` where at least one side is fixed-point. `None` when neither is
/// (the ordinary numeric arms handle it).
fn eval_fixed_arith(op: &BinOp, l: &Value, r: &Value, line: usize, rcol: usize, rlen: usize) -> Option<Eval> {
    if !matches!(l, Value::Fixed(..)) && !matches!(r, Value::Fixed(..)) {
        return None;
    }
    let sym = match op {
        BinOp::Add => "+", BinOp::Sub => "-", BinOp::Mul => "*", BinOp::Div => "/", BinOp::Rem => "%",
        _ => return None,
    };
    let (Value::Fixed(a, fa), Value::Fixed(b, fb)) = (l, r) else {
        return Some(Err(err_span(
            format!("cannot apply `{sym}` to {} and {}: fixed-point does not mix with other numeric types; cast with `as`",
                    l.type_name(), r.type_name()), line, rcol, rlen)));
    };
    if fa != fb {
        return Some(Err(err_span(
            format!("cannot mix {} and {}; cast one with `as`", fa.name(), fb.name()), line, rcol, rlen)));
    }
    if matches!(op, BinOp::Div | BinOp::Rem) && *b == 0 {
        return Some(Err(err_span(if matches!(op, BinOp::Div) { "division by zero" } else { "remainder by zero" }, line, rcol, rlen)));
    }
    let res = match op {
        BinOp::Add => fa.add(*a, *b),
        BinOp::Sub => fa.sub(*a, *b),
        BinOp::Mul => fa.mul(*a, *b),
        BinOp::Div => fa.div(*a, *b),
        _ => fa.rem(*a, *b),
    };
    Some(match res {
        Some(raw) => Ok(Value::Fixed(raw, *fa)),
        None => Err(err_span(format!("fixed-point overflow in {} `{sym}`", fa.name()), line, rcol, rlen)),
    })
}

/// Inside a simulated kernel thread only: a `Float64` mixed with a `Float32` becomes `Float32`
/// whatever the `Float64`'s source expression (see `Interpreter::kernel_thread`).
fn narrow_mixed_floats(l: Value, r: Value) -> (Value, Value) {
    match (&l, &r) {
        (Value::Float32(_), Value::Float64(f)) => (l, Value::Float32(*f as f32)),
        (Value::Float64(f), Value::Float32(_)) => (Value::Float32(*f as f32), r),
        _ => (l, r),
    }
}

/// Builds the right `Signal` for a `checked_rem` failure: division-by-zero
/// (`is_zero`) or the one other case `checked_rem` rejects, `MIN % -1`, which
/// mathematically equals `0` but overflows because computing it goes through
/// the same overflowing division as `MIN / -1`.
fn checked_rem_err(is_zero: bool, line: usize, rcol: usize, rlen: usize) -> Signal {
    if is_zero {
        err_span("remainder by zero", line, rcol, rlen)
    } else {
        err_span("integer overflow: remainder result cannot be represented", line, rcol, rlen)
    }
}

/// Generic fallback for a binary numeric op between two *different* numeric kinds,
/// used from the catch-all arm of each arithmetic/bitwise operator's match — after
/// the hand-written same-kind and legacy `Int`/`Uint`/`Uint8` arms have already had
/// first shot. Returns `None` when the pair isn't a supported mixed combination
/// (the caller falls through to the existing "cannot <op> X and Y" error).
fn eval_numeric_mixed(l: &Value, r: &Value, op: &BinOp, line: usize, rcol: usize, rlen: usize) -> Option<Result<Value, Signal>> {
    let ka = NumKind::of(l)?;
    let kb = NumKind::of(r)?;
    let is_sub = matches!(op, BinOp::Sub);
    let result_kind = NumKind::promote(ka, kb, is_sub)?;
    let lv = value_as_i128(l)?;
    let rv = value_as_i128(r)?;

    if !result_kind.signed() {
        // A negative LHS can never land in an unsigned result.
        if ka.signed() && lv < 0 {
            return Some(Err(err_span(format!("cannot combine negative {} with unsigned type", l.type_name()), line, rcol, rlen)));
        }
        // A negative RHS is allowed only for Sub (subtracting a negative == adding),
        // mirroring the original Uint - Int special case.
        if kb.signed() && rv < 0 && !is_sub {
            return Some(Err(err_span(format!("cannot combine negative {} with unsigned type", r.type_name()), line, rcol, rlen)));
        }
    }

    let result = match op {
        BinOp::Add => lv.wrapping_add(rv),
        BinOp::Sub => {
            if !result_kind.signed() && rv >= 0 && rv > lv {
                return Some(Err(err_span(format!("{} subtraction underflow", result_kind.name()), line, rcol, rlen)));
            }
            lv.wrapping_sub(rv)
        }
        BinOp::Mul => lv.wrapping_mul(rv),
        BinOp::Div => {
            if rv == 0 { return Some(Err(err_span("division by zero", line, rcol, rlen))); }
            lv.wrapping_div(rv)
        }
        BinOp::Rem => {
            if rv == 0 { return Some(Err(err_span("remainder by zero", line, rcol, rlen))); }
            lv.wrapping_rem(rv)
        }
        BinOp::BitAnd => lv & rv,
        BinOp::BitOr  => lv | rv,
        BinOp::BitXor => lv ^ rv,
        BinOp::Shl => {
            if rv < 0 { return Some(Err(err_span("shift amount cannot be negative", line, rcol, rlen))); }
            lv.wrapping_shl(rv as u32)
        }
        BinOp::Shr => {
            if rv < 0 { return Some(Err(err_span("shift amount cannot be negative", line, rcol, rlen))); }
            lv.wrapping_shr(rv as u32)
        }
        _ => return None,
    };
    Some(Ok(i128_to_kind(result_kind, result)))
}

/// Parse `Screen(Dimension(w,h), title="...")` or `Screen(w, h, title="...")` arguments.
fn parse_screen_args(args: &[Value]) -> (u64, u64, String) {
    let mut width: u64 = 800;
    let mut height: u64 = 600;
    let mut title = "Boring".to_string();

    let mut positional_idx = 0;
    for arg in args {
        match arg {
            Value::Labeled { label, value } if label == "title" => {
                if let Value::Str(s) = value.as_ref() {
                    title = s.to_string();
                }
            }
            Value::Object(obj) if obj.borrow().type_name == "Dimension" => {
                let obj = obj.borrow();
                for (k, v) in &obj.fields {
                    match (k.as_str(), v) {
                        ("width",  Value::Uint(n)) => width  = *n,
                        ("height", Value::Uint(n)) => height = *n,
                        _ => {}
                    }
                }
            }
            Value::Uint(n) => {
                if positional_idx == 0 { width  = *n; }
                else                   { height = *n; }
                positional_idx += 1;
            }
            Value::Int(n) => {
                if positional_idx == 0 { width  = *n as u64; }
                else                   { height = *n as u64; }
                positional_idx += 1;
            }
            _ => {}
        }
    }
    (width, height, title)
}

impl Interpreter {
    /// Fast path for `var_name.mutatingArrayMethod(args)` on a plain local variable.
    ///
    /// The generic `MethodCall` handling reads the receiver via `eval_expr` (which
    /// clones the `Rc<Vec<Value>>` out of the env slot while the slot's own copy
    /// stays alive too), so by the time the mutation runs, at least two owners of
    /// the same `Vec` are alive and copy-on-write (`Value::rc_vec_into_owned`)
    /// always has to deep-clone — an O(n) cost on every `.push()` in a loop, i.e.
    /// O(n^2) overall. Taking the value out of the slot instead (leaving a `Nil`
    /// placeholder) drops that to one owner in the common unaliased case, making
    /// `push` etc. O(1) amortized instead of O(n) per call.
    ///
    /// Restricted to methods that can never fail after taking ownership — `pop`,
    /// `removeAt`, and `sortBy` can error out (empty array / bad index / a
    /// throwing closure) after ownership is already taken, and unlike the generic
    /// path (which only ever operates on a *clone*, leaving the env's own copy
    /// untouched) there would be no original left to restore. Those stay on the
    /// slower, always-safe generic path below.
    ///
    /// Returns `None` if the fast path doesn't apply (wrong method, or the
    /// variable doesn't currently hold an array) — the caller falls through to
    /// the generic path unchanged. `#[inline(never)]` so this stays its own stack
    /// frame rather than inflating `eval_expr`'s (a big, deeply-recursive match)
    /// on every call.
    #[inline(never)]
    pub(crate) fn try_fast_mutating_array_call(
        &mut self,
        name: &str,
        method: &str,
        args: &[Arg],
        env: &EnvRef,
        line: usize,
    ) -> Option<Eval> {
        const FAST_MUTATING_ARRAY_METHODS: &[&str] =
            &["push", "append", "extend", "insert", "remove", "sort", "reverse", "move", "removeIndices"];
        if !FAST_MUTATING_ARRAY_METHODS.contains(&method)
            || !matches!(env.borrow().get(name), Some(Value::Array(_) | Value::ByteArray(_) | Value::IntArray(_) | Value::FloatArray(_)))
        {
            return None;
        }
        Some((|| {
            self.copy_var_args = matches!(method, "push" | "append" | "extend" | "insert");
            let arg_vals = self.eval_args(args, Rc::clone(env))?;
            let taken = env.borrow_mut().take(name).ok_or_else(|| {
                err(format!("internal error: variable '{}' disappeared", name), line)
            })?;
            let mut modified_self: Option<Value> = None;
            let result = self.call_method(taken, method, arg_vals, line, &mut modified_self)?;
            env.borrow_mut().force_set(name, modified_self.unwrap_or(Value::Nil));
            Ok(result)
        })())
    }

    /// `arr[i].min/max/swap/cas(...)` on an indexed element — see the call
    /// site's own doc comment for the full rationale. Returns `None` (not
    /// this method) for any other method name, so the caller falls through
    /// to ordinary method dispatch.
    fn try_index_atomic_method_call(
        &mut self,
        obj_expr: &Expr,
        method: &str,
        args: &[Arg],
        env: &EnvRef,
        line: usize,
    ) -> Option<Eval> {
        if !matches!(method, "min" | "max" | "swap" | "cas") {
            return None;
        }
        let expected_argc = if method == "cas" { 2 } else { 1 };
        if args.len() != expected_argc {
            return Some(Err(err(
                format!("{}() expects {} argument{}", method, expected_argc, if expected_argc == 1 { "" } else { "s" }),
                line,
            )));
        }
        Some((|| {
            let old = self.eval_expr(obj_expr, Rc::clone(env))?;
            // A fixed-point element has no atomic form (WGSL/MSL/CUDA have none for it either):
            // `buf[i].min(x)` / `.max(x)` is the plain member, returning the extremum and
            // leaving the buffer untouched (docs/fixed-point-types.md, "GPU backends").
            if matches!(old, Value::Fixed(..)) && matches!(method, "min" | "max") {
                let v = self.eval_expr(&args[0].value, Rc::clone(env))?;
                let mut modified_self: Option<Value> = None;
                return self.call_method(old, method, vec![v], line, &mut modified_self);
            }
            let new_val = match method {
                "min" => {
                    let v = self.eval_expr(&args[0].value, Rc::clone(env))?;
                    if self.compare_values(old.clone(), v.clone(), |o| o != std::cmp::Ordering::Greater, line, 0)? == Value::Bool(true) {
                        old.clone()
                    } else {
                        v
                    }
                }
                "max" => {
                    let v = self.eval_expr(&args[0].value, Rc::clone(env))?;
                    if self.compare_values(old.clone(), v.clone(), |o| o != std::cmp::Ordering::Less, line, 0)? == Value::Bool(true) {
                        old.clone()
                    } else {
                        v
                    }
                }
                "swap" => self.eval_expr(&args[0].value, Rc::clone(env))?,
                "cas" => {
                    let expected = self.eval_expr(&args[0].value, Rc::clone(env))?;
                    let new = self.eval_expr(&args[1].value, Rc::clone(env))?;
                    if Self::values_equal(&old, &expected) { new } else { old.clone() }
                }
                _ => unreachable!(),
            };
            self.assign(obj_expr, new_val, Rc::clone(env), line)?;
            Ok(old)
        })())
    }

    /// `callee(args)` — built-in namespace calls (`channel`/`timeout`/`json`/`Dimension`/
    /// `Screen`/`GPU`/print-family), the implicit-`self` fallback (`foo(args)` inside a
    /// method resolves to `self.foo(args)` when `foo` isn't otherwise in scope), the
    /// `k(block = N)` kernel-launch shorthand, and owned/`var`-param bookkeeping around
    /// an ordinary call.
    /// Receiver expressions that are safe to evaluate twice (no side effects).
    fn is_pure_path(e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Var(_) => true,
            ExprKind::Field(inner, _) => Self::is_pure_path(inner),
            _ => false,
        }
    }

    /// A bare struct variable stored into a collection / field / constructor argument is
    /// stored BY VALUE (book.md "Move semantics"; the transpiler clones or moves — either way
    /// the stored instance is distinct from any later use of the source). The interpreter's
    /// structs are `Rc` references, so return a fresh copy instead of the shared instance.
    /// `'shared`/`'actor`/`'guard` bindings are aliases and `self` is left alone.
    pub(crate) fn stored_copy(&self, e: &Expr, v: Value, env: &EnvRef) -> Value {
        if matches!(&e.kind, ExprKind::Field(..)) { return self.field_read_copy(e, v, env); }
        let ExprKind::Var(name) = &e.kind else { return v };
        if name == "self" || !matches!(v, Value::Object(_)) { return v; }
        {
            let b = env.borrow();
            if b.is_shared(name) || b.is_actor(name) { return v; }
            // A bare name that resolves to a field of `self` (implicit self) is that field: an
            // alias-declared one (`'actor` slot, `'shared`, ...) stays shared, same as `self.name`.
            if b.resolves_to_self_field(name) {
                if let Some(Value::Object(me)) = b.get("self") {
                    if self.field_is_alias(&me.borrow().type_name, name) { return v; }
                }
            }
        }
        self.copy_struct_value(&v)
    }

    /// Side-effect-free read of a `a.b.c` path (variables and fields only): the value it
    /// denotes, or `None` when it needs evaluation.
    fn peek_path(&self, e: &Expr, env: &EnvRef) -> Option<Value> {
        match &e.kind {
            ExprKind::Var(n) => env.borrow().get(n),
            ExprKind::Field(b, f) => {
                let Value::Object(o) = self.peek_path(b, env)? else { return None };
                let o = o.borrow();
                o.fields.iter().find(|(k, _)| k == f).map(|(_, v)| v.clone())
            }
            _ => None,
        }
    }

    /// A struct-valued field read by value (`let c = s.stats`, `return s.stats`, `[s.stats]`,
    /// a constructor argument): the compiled program clones it (value semantics), while the
    /// interpreter's structs are `Rc` references, so return an independent copy. A field that
    /// is a shared lock handle (declared `'actor`/`'guard`/`'shared`..., or inferred as one by
    /// the transpiler's analysis, see `lock_fields`) stays shared. Anything the path cannot be
    /// resolved for without evaluation is left as is.
    pub(crate) fn field_read_copy(&self, e: &Expr, v: Value, env: &EnvRef) -> Value {
        // `arr[i]` / `dict[k]`: an element read by value is a copy in the compiled program unless
        // the collection's declared element type is a shared handle (`[mut T'actor]`, written or
        // promoted by `infer_actor_elems`). A collection with no declared type (inferred) is left
        // as is: the transpiler's inference for it is not visible here.
        if let ExprKind::Index(obj, _) = &e.kind {
            if !matches!(&v, Value::Object(_) | Value::Array(_) | Value::Tuple(_) | Value::Dict(_)) { return v; }
            if let Value::Object(o) = &v {
                let ty = o.borrow().type_name.clone();
                if !matches!(self.global.borrow().get(&ty), Some(Value::Struct { .. })) { return v; }
            }
            let Some(cty) = self.declared_container_type(obj, env) else { return v };
            let elem = match self.resolve_type(&cty).without_mut() {
                Type::Array(el) => (**el).clone(),
                Type::Dict(_, val) => (**val).clone(),
                _ => return v,
            };
            return if self.type_is_alias(&elem) { v } else { self.copy_struct_value(&v) };
        }
        // A bare name that resolves to a field of `self` is that field (implicit self).
        let (parent, fname): (Option<Value>, &str) = match &e.kind {
            ExprKind::Field(inner, fname) => (self.peek_path(inner, env), fname.as_str()),
            ExprKind::Var(n) if n != "self" && env.borrow().resolves_to_self_field(n) => (env.borrow().get("self"), n.as_str()),
            _ => return v,
        };
        match &v {
            Value::Object(o) => {
                let ty = o.borrow().type_name.clone();
                if !matches!(self.global.borrow().get(&ty), Some(Value::Struct { .. })) { return v; }
            }
            Value::Array(_) | Value::Tuple(_) | Value::Dict(_) => {}
            _ => return v,
        }
        let Some(Value::Object(parent)) = parent else { return v };
        let pty = parent.borrow().type_name.clone();
        if self.field_is_alias(&pty, fname) || self.lock_fields.contains(&format!("{pty}::{fname}")) { return v; }
        self.copy_struct_value(&v)
    }

    /// Declared type of a collection expression: a local/parameter with a written (or promoted)
    /// type, or a struct field's declared type.
    fn declared_container_type(&self, e: &Expr, env: &EnvRef) -> Option<Type> {
        match &e.kind {
            ExprKind::Var(n) => {
                if let Some(t) = env.borrow().get_declared_type(n) { return Some(t); }
                if let Some(t) = env.borrow().get_inferred_type(n) { return Some(t); }
                if n != "self" && env.borrow().resolves_to_self_field(n) {
                    let Some(Value::Object(o)) = env.borrow().get("self") else { return None };
                    let pty = o.borrow().type_name.clone();
                    return self.struct_field_type(&pty, n);
                }
                None
            }
            ExprKind::Field(inner, f) => {
                let Value::Object(o) = self.peek_path(inner, env)? else { return None };
                let pty = o.borrow().type_name.clone();
                self.struct_field_type(&pty, f)
            }
            _ => None,
        }
    }

    /// The declared type of an interpolation hole's expression, where one is written: a typed
    /// binding or field, or the return type of the function or method it calls. Nothing is
    /// evaluated.
    fn hole_static_type(&self, e: &Expr, env: &EnvRef) -> Option<Type> {
        match &e.kind {
            ExprKind::Var(_) | ExprKind::Field(..) => self.declared_container_type(e, env),
            // `xs[i]` of a typed collection: its element (or dict value) type.
            ExprKind::Index(base, _) => match self.resolve_type(&self.hole_static_type(base, env)?).without_mut() {
                Type::Array(elem) => Some((**elem).clone()),
                Type::Dict(_, value) => Some((**value).clone()),
                _ => None,
            },
            ExprKind::Call(callee, _) => {
                let ExprKind::Var(f) = &callee.kind else { return None };
                match self.global.borrow().get(f.as_str()) {
                    Some(Value::Fn { decl, .. }) => decl.return_ty.clone(),
                    _ => None,
                }
            }
            ExprKind::MethodCall(recv, m, _) => {
                let Value::Object(o) = self.peek_path(recv, env)? else { return None };
                let pty = o.borrow().type_name.clone();
                let global = self.global.borrow();
                let Some(Value::Struct { decl, .. }) = global.get(&pty) else { return None };
                decl.methods.iter().find(|f| f.name == *m).and_then(|f| f.return_ty.clone())
            }
            _ => None,
        }
    }

    /// `debug_repr` driven by a declared type: an optional renders as `Some(v)`/`None` wherever
    /// the type says `T?` -- at the top, as an array/set element, a tuple slot, a dict value or a
    /// struct field (a struct value carries its own field types) -- as Rust's `{:?}` prints the
    /// compiled program's `Option<T>`. Without a type the bare value is printed.
    pub(crate) fn debug_typed(&self, v: &Value, ty: Option<&Type>) -> String {
        let resolved = ty.map(|t| self.resolve_type(t));
        let ty = resolved.as_ref().map(|t| match t.without_mut() {
            Type::Qualified(inner, _) => inner.without_mut(),
            other => other,
        });
        if let Some(Type::Optional(inner)) = ty {
            return match v {
                Value::Nil => "None".to_string(),
                v => format!("Some({})", self.debug_typed(v, Some(inner))),
            };
        }
        match v {
            Value::Array(elems) => {
                let et = match ty { Some(Type::Array(e)) => Some(&**e), _ => None };
                let inner: Vec<String> = elems.iter().map(|x| self.debug_typed(x, et)).collect();
                format!("[{}]", inner.join(", "))
            }
            Value::Set(elems) => {
                let et = match ty { Some(Type::Set(e)) => Some(&**e), _ => None };
                let inner: Vec<String> = elems.iter().map(|x| self.debug_typed(x, et)).collect();
                format!("{{{}}}", inner.join(", "))
            }
            Value::Tuple(elems) => {
                let ts = match ty { Some(Type::Tuple(ts)) => Some(ts), _ => None };
                let inner: Vec<String> = elems.iter().enumerate()
                    .map(|(i, x)| self.debug_typed(x, ts.and_then(|ts| ts.get(i))))
                    .collect();
                format!("({})", inner.join(", "))
            }
            Value::Dict(pairs) => {
                let (kt, vt) = match ty { Some(Type::Dict(k, v)) => (Some(&**k), Some(&**v)), _ => (None, None) };
                let inner: Vec<String> = pairs.iter()
                    .map(|(k, val)| format!("{}: {}", self.debug_typed(k, kt), self.debug_typed(val, vt)))
                    .collect();
                format!("{{{}}}", inner.join(", "))
            }
            Value::Object(obj) => {
                let obj = obj.borrow();
                if obj.fields.is_empty() { return obj.type_name.clone(); }
                let inner: Vec<String> = obj.fields.iter()
                    .map(|(k, val)| {
                        let ft = self.struct_field_type(&obj.type_name, k);
                        format!("{}: {}", k, self.debug_typed(val, ft.as_ref()))
                    })
                    .collect();
                format!("{} {{ {} }}", obj.type_name, inner.join(", "))
            }
            other => debug_repr(other),
        }
    }

    /// Whether `e` is statically a `T?` in the compiled program: a binding, parameter or field
    /// declared optional, an untyped binding initialised from one (`set_inferred_optional`), a
    /// call whose function or method declares a `T?` return, `try? f()`, a string parsed with
    /// `as`, or one of the built-in methods that return an optional (`first`, `last`, `find`,
    /// `indexOf`, a dict's one-argument `get`, `parseInt`/`parseFloat*`). Nothing is evaluated.
    /// Only used to render `{e:?}` as `Some(v)`/`None`; an expression it cannot classify keeps
    /// the bare value.
    pub(crate) fn expr_is_optional(&self, e: &Expr, env: &EnvRef) -> bool {
        let is_opt = |t: &Type| matches!(self.resolve_type(t).without_mut(), Type::Optional(_));
        match &e.kind {
            ExprKind::Var(n) => {
                if let Some(t) = env.borrow().get_declared_type(n) { return is_opt(&t); }
                if env.borrow().is_inferred_optional(n) { return true; }
                if n != "self" && env.borrow().resolves_to_self_field(n) {
                    let Some(Value::Object(o)) = env.borrow().get("self") else { return false };
                    let pty = o.borrow().type_name.clone();
                    return self.struct_field_type(&pty, n).is_some_and(|t| is_opt(&t));
                }
                false
            }
            ExprKind::Field(inner, f) => {
                let Some(Value::Object(o)) = self.peek_path(inner, env) else { return false };
                let pty = o.borrow().type_name.clone();
                self.struct_field_type(&pty, f).is_some_and(|t| is_opt(&t))
            }
            ExprKind::Call(callee, _) => {
                let ExprKind::Var(f) = &callee.kind else { return false };
                match self.global.borrow().get(f.as_str()) {
                    Some(Value::Fn { decl, .. }) => decl.return_ty.as_ref().is_some_and(is_opt),
                    _ => false,
                }
            }
            ExprKind::TryElse(_, default) => matches!(default.kind, ExprKind::Nil),
            ExprKind::Cast(inner, ty) => {
                let numeric = matches!(self.resolve_type(ty).without_mut(),
                    Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Float32 | Type::Float64
                    | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                    | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128);
                let from_text = matches!(&inner.kind, ExprKind::Str(_) | ExprKind::StringInterp(_))
                    || matches!(self.peek_path(inner, env), Some(Value::Str(_)));
                (numeric && from_text) || matches!(self.resolve_type(ty).without_mut(), Type::Optional(_))
            }
            ExprKind::MethodCall(recv, m, args) => {
                // A user type's own method: its declared return type decides.
                if let Some(Value::Object(o)) = self.peek_path(recv, env) {
                    let pty = o.borrow().type_name.clone();
                    let global = self.global.borrow();
                    if let Some(Value::Struct { decl, .. }) = global.get(&pty) {
                        return decl.methods.iter().find(|f| f.name == *m)
                            .and_then(|f| f.return_ty.as_ref())
                            .is_some_and(is_opt);
                    }
                    return false;
                }
                matches!((m.as_str(), args.len()),
                    ("first" | "last" | "parseInt" | "parseFloat" | "parseFloat16" | "parseFloat32", 0)
                    | ("find" | "indexOf", 1))
                    || (m == "get" && args.len() == 1 && matches!(self.peek_path(recv, env), Some(Value::Dict(_))))
            }
            _ => false,
        }
    }

    /// The collection type the compiled program gives an untyped binding, when it is evident:
    /// a collection literal is plain (`Vec<T>`/`HashMap`, element reads copy); a call takes its
    /// function's declared return type; a name or field takes its own declared/inferred type.
    pub(crate) fn infer_collection_type(&self, e: &Expr, env: &EnvRef) -> Option<Type> {
        let plain = || Box::new(Type::Named("\u{1}plain".into()));
        match &e.kind {
            ExprKind::Array(_) => Some(Type::Array(plain())),
            ExprKind::Call(callee, _) => {
                let ExprKind::Var(f) = &callee.kind else { return None };
                match self.global.borrow().get(f.as_str()) {
                    Some(Value::Fn { decl, .. }) => decl.return_ty.clone().filter(|t| matches!(self.resolve_type(t).without_mut(), Type::Array(_) | Type::Dict(..))),
                    _ => None,
                }
            }
            ExprKind::Var(_) | ExprKind::Field(..) => self.declared_container_type(e, env),
            _ => None,
        }
    }

    fn struct_field_type(&self, type_name: &str, field: &str) -> Option<Type> {
        let global = self.global.borrow();
        let Some(Value::Struct { decl, .. }) = global.get(type_name) else { return None };
        decl.fields.iter().find(|f| f.name == field).map(|f| f.ty.clone())
    }

    /// Whether `ty` is an aliasing handle type (`'shared`/`'actor`/`'guard`/`'weak`/borrow, or a trait).
    pub(crate) fn type_is_alias(&self, ty: &Type) -> bool {
        match self.resolve_type(ty).without_mut() {
            Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::ActorTask
                | OwnerQual::Guard | OwnerQual::GuardTask | OwnerQual::Weak
                | OwnerQual::Borrow | OwnerQual::BorrowMut | OwnerQual::BorrowShared) => true,
            other => Self::type_base_name(other).map(|n| self.traits.contains_key(&n)).unwrap_or(false),
        }
    }

    /// `field_read_copy` for the value a function returns, unless its declared return type is an alias.
    pub(crate) fn returned_copy(&self, e: &Expr, v: Value, env: &EnvRef) -> Value {
        if !matches!(&e.kind, ExprKind::Field(..) | ExprKind::Var(..)) { return v; }
        match self.return_ty_stack.last() {
            Some(Some(ty)) if !self.type_is_alias(ty) => self.field_read_copy(e, v, env),
            _ => v,
        }
    }

    /// Whether field `field` of struct `type_name` is declared as an aliased handle
    /// (`'shared`/`'actor`/`'guard`/`'weak`/borrow, or typed by a trait).
    fn field_is_alias(&self, type_name: &str, field: &str) -> bool {
        let global = self.global.borrow();
        let Some(Value::Struct { decl, .. }) = global.get(type_name) else { return false };
        decl.fields.iter().find(|f| f.name == field).map(|f| {
            match self.resolve_type(&f.ty).without_mut() {
                Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::ActorTask
                    | OwnerQual::Guard | OwnerQual::GuardTask | OwnerQual::Weak
                    | OwnerQual::Borrow | OwnerQual::BorrowMut | OwnerQual::BorrowShared) => true,
                other => Self::type_base_name(other).map(|n| self.traits.contains_key(&n)).unwrap_or(false),
            }
        }).unwrap_or(false)
    }

    /// Deep copy of a struct instance. Fields declared `'shared`/`'actor`/`'guard`/`'weak`/borrow
    /// or typed by a trait stay aliased (reference-counted handles in the emitted Rust).
    pub(crate) fn copy_struct_value(&self, v: &Value) -> Value {
        match v {
            Value::Object(rc) => {
                let inner = rc.borrow();
                let decl = match self.global.borrow().get(&inner.type_name) {
                    Some(Value::Struct { decl, .. }) => Some(decl),
                    _ => None,
                };
                let fields = inner.fields.iter().map(|(k, fv)| {
                    let alias = decl.as_ref().and_then(|d| d.fields.iter().find(|f| &f.name == k)).map(|f| {
                        match self.resolve_type(&f.ty).without_mut() {
                            Type::Qualified(_, OwnerQual::Shared | OwnerQual::Actor | OwnerQual::ActorTask
                                | OwnerQual::Guard | OwnerQual::GuardTask | OwnerQual::Weak
                                | OwnerQual::Borrow | OwnerQual::BorrowMut | OwnerQual::BorrowShared) => true,
                            other => Self::type_base_name(other).map(|n| self.traits.contains_key(&n)).unwrap_or(false),
                        }
                    }).unwrap_or(false);
                    (k.clone(), if alias { fv.clone() } else { self.copy_struct_value(fv) })
                }).collect();
                Value::Object(Rc::new(RefCell::new(ObjectInner { type_name: inner.type_name.clone(), fields })))
            }
            Value::Array(a) if a.iter().any(|x| matches!(x, Value::Object(_) | Value::Array(_))) =>
                Value::Array(a.iter().map(|x| self.copy_struct_value(x)).collect::<Vec<_>>().into()),
            Value::Tuple(t) => Value::Tuple(t.iter().map(|x| self.copy_struct_value(x)).collect()),
            Value::Dict(d) => Value::Dict(d.iter().map(|(k, x)| (k.clone(), self.copy_struct_value(x))).collect()),
            other => other.clone(),
        }
    }

    /// True when `name` resolves to a user-defined function/closure rather
    /// than the interpreter's own native builtin — a user `def channel(...)`
    /// must win over the special-cased `channel`/`timeout` handling.
    fn user_shadows_builtin(env: &EnvRef, name: &str) -> bool {
        matches!(env.borrow().get(name), Some(Value::Fn { .. } | Value::Closure { .. }))
    }

    fn eval_expr_call(&mut self, callee_expr: &Expr, args: &[Arg], env: EnvRef, line: usize) -> Eval {
        // channel/oneshot/broadcast/watch without type args: return (Sender, Receiver) pair
        if let ExprKind::Var(name) = &callee_expr.kind {
            if name == "despawn" && self.ecs.active && !Self::user_shadows_builtin(&env, "despawn") && args.is_empty() {
                if let Some((id, _)) = self.ecs.current_entity {
                    self.ecs.queue_despawn(id.max(0) as usize);
                    return Ok(Value::Void);
                }
                return Err(err("despawn() called outside an entity query/system", line));
            }
            if !Self::user_shadows_builtin(&env, name) && matches!(name.as_str(), "channel" | "oneshot" | "broadcast" | "watch") {
                let buf = Rc::new(RefCell::new(VecDeque::new()));
                let closed = Rc::new(RefCell::new(false));
                let sender = Value::Channel { buf: Rc::clone(&buf), closed: Rc::clone(&closed), is_sender: true };
                let receiver = Value::Channel { buf, closed, is_sender: false };
                return Ok(Value::Tuple(vec![sender, receiver]));
            }
            // timeout(dur, fut_or_callable) — interpreter: skip duration, evaluate the future.
            // Two forms:
            //   timeout(dur, task f(args))  — second arg is already a Future expression
            //   timeout(dur, f)             — second arg is a Callable<T>: call it to get Future
            if !Self::user_shadows_builtin(&env, name) && name.as_str() == "timeout" {
                if let Some(fut_arg) = args.get(1) {
                    let val = self.eval_expr(&fut_arg.value, Rc::clone(&env))?;
                    // If the second arg is a Fn/Closure (Callable<T>), call it with no args.
                    return match val {
                        v @ (Value::Fn { .. } | Value::Closure { .. } | Value::NativeFn { .. }) => {
                            let result = self.call_value(v, vec![], fut_arg.value.line, false)?;
                            // Unwrap Future if the callable returned one
                            match result {
                                Value::Future(inner) => Ok(*inner),
                                other => Ok(other),
                            }
                        }
                        Value::Future(inner) => Ok(*inner),
                        other => Ok(other),
                    };
                }
                return Ok(Value::Nil);
            }
            // json(v) — real serializer, symmetric with fromJson<T>: walk the value into
            // a serde_json::Value (src/interpreter/json.rs) and print it compactly.
            if name.as_str() == "json" {
                if let Some(arg) = args.first() {
                    let v = self.eval_expr(&arg.value, Rc::clone(&env))?;
                    return Ok(Value::Str(self.eval_json(&v, &env)));
                }
                return Ok(Value::Str("null".into()));
            }
            // Dimension(w, h) — built-in size descriptor.
            // Stored as an Object with fields `width` and `height`.
            if name.as_str() == "Dimension" {
                let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                let (w, h) = match arg_vals.as_slice() {
                    [Value::Uint(w), Value::Uint(h)] => (*w, *h),
                    [Value::Int(w), Value::Int(h)] => (*w as u64, *h as u64),
                    [Value::Uint(w)] => (*w, *w),
                    _ => (0, 0),
                };
                let obj = crate::interpreter::ObjectInner {
                    type_name: "Dimension".into(),
                    fields: vec![
                        ("width".into(),  Value::Uint(w)),
                        ("height".into(), Value::Uint(h)),
                    ],
                };
                return Ok(Value::Object(Rc::new(RefCell::new(obj))));
            }
            // Screen(Dimension | w, h, title = ...) — built-in window (simulation mode).
            if name.as_str() == "Screen" {
                let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                let (w, h, title) = parse_screen_args(&arg_vals);
                return Ok(Value::Screen {
                    width:   Rc::new(RefCell::new(w)),
                    height:  Rc::new(RefCell::new(h)),
                    title,
                    frame:   Rc::new(RefCell::new(0)),
                    resized: Rc::new(RefCell::new(false)),
                    keys:    Rc::new(RefCell::new(vec![])),
                    pixels:  Rc::new(RefCell::new(vec![])),
                    created_at: Box::new(std::time::Instant::now()),
                });
            }
            // print / write / log-level — use `as string:` conversions for Object args
            if matches!(name.as_str(), "print" | "write" | "error" | "warn" | "info" | "debug" | "trace") {
                let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                return self.call_display_builtin(name, &arg_vals, line);
            }
        }
        // Implicit self method call: `foo(args)` inside a struct method —
        // if `foo` isn't in scope but `self` is, try `self.foo(args)`.
        if let ExprKind::Var(name) = &callee_expr.kind {
            // A function-typed field called bare (`onCommand("x")`): invoke the stored closure.
            let field_callee = match env.borrow().get_with_self_fields(name) {
                Some((v @ (Value::Fn { .. } | Value::Closure { .. } | Value::NativeFn { .. } | Value::OverloadedFn { .. }), true)) => Some(v),
                _ => None,
            };
            if let Some(f) = field_callee {
                let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                return self.call_value(f, arg_vals, line, false);
            }
            let not_in_scope = env.borrow().get(name).is_none();
            if not_in_scope {
                let self_opt = env.borrow().get("self"); // borrow released after this line
                if let Some(self_val) = self_opt {
                    let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                    let mut modified_self: Option<Value> = None;
                    match self.call_method(self_val, name, arg_vals, line, &mut modified_self) {
                        Ok(result) => {
                            if let Some(new_self) = modified_self {
                                env.borrow_mut().force_set("self", new_self);
                            }
                            return Ok(result);
                        }
                        Err(e) => {
                            return Err(e);
                        }
                    }
                }
            }
        }
        // A bare call whose name is a non-callable `self` field while a global function
        // of that name exists calls the function (fields only shadow when callable).
        let callee = match &callee_expr.kind {
            ExprKind::Var(n) if env.borrow().resolves_to_self_field(n) => match env.borrow().get(n) {
                Some(g) if !matches!(g, Value::Uninitialized) => g,
                _ => self.eval_expr(callee_expr, Rc::clone(&env))?,
            },
            _ => self.eval_expr(callee_expr, Rc::clone(&env))?,
        };
        // `k(block = N)` short-hand — if the callee is a kernel Object and the
        // arguments contain a `block =` labeled arg, treat this as a kernel launch
        // and return a KernelHandle. The handle immediately returns `k` on `.wait`.
        if matches!(&callee, Value::Object(_)) {
            let type_name = callee.type_name();
            let is_kernel = self.global.borrow().get(&type_name)
                .map(|v| matches!(v, Value::KernelStruct { .. }))
                .unwrap_or(false);
            let has_block = args.iter().any(|a| a.label.as_deref() == Some("block"));
            let has_grid  = args.iter().any(|a| a.label.as_deref() == Some("grid"));
            if is_kernel && has_block && has_grid {
                // `grid =` is given explicitly alongside `block =` — dispatch
                // through `eval_kernel_launch`, which actually honors `grid`
                // (parses int/tuple, up to 3D). The shorthand path below
                // (`eval_kernel_launch_with_val`) NEVER looks at a `grid=`
                // argument at all, even when one is present — it always
                // infers grid from the longest array-typed field divided by
                // block size. That inference silently produces the wrong
                // grid whenever the largest field's length doesn't happen to
                // correspond to the intended dispatch shape (e.g. a `'global`
                // input array bigger than the output, common in tiled GEMM
                // kernels) — invisible in small single-block test kernels,
                // where both the explicit and the inferred grid are 1 anyway.
                let block_expr = args.iter().find(|a| a.label.as_deref() == Some("block")).map(|a| a.value.clone());
                let grid_expr  = args.iter().find(|a| a.label.as_deref() == Some("grid")).map(|a| a.value.clone());
                let config = crate::ast::KernelConfig {
                    block: block_expr, grid: grid_expr, after: None, priority: None, line, col: 0,
                };
                return self.eval_kernel_launch(&config, callee_expr, env);
            }
            if is_kernel && has_block {
                // Build a synthetic KernelConfig from the labeled args.
                let block_arg = args.iter().find(|a| a.label.as_deref() == Some("block"))
                    .map(|a| self.eval_expr(&a.value, Rc::clone(&env)));
                let block_val = match block_arg {
                    Some(Ok(v)) => v,
                    _ => Value::Int(1),
                };
                let after_arg = args.iter().find(|a| a.label.as_deref() == Some("after"))
                    .map(|a| self.eval_expr(&a.value, Rc::clone(&env)));
                let _after_val = after_arg.and_then(|r| r.ok());
                let config = crate::ast::KernelConfig {
                    block: Some(Expr { kind: crate::ast::ExprKind::Nil, line, col: 0, len: 0 }),
                    grid: None, after: None, priority: None, line, col: 0,
                };
                return self.eval_kernel_launch_with_val(config, callee, block_val, line, &env);
            }
        }
        // NOTE: a plain function call to an `'owned` parameter is deliberately NOT
        // treated as a move here, even when `param.owned` is set — matching the
        // transpiler exactly (see `src/checker/mod.rs`'s "Use-after-move:
        // committed-`'owned` struct-constructor arguments" section header comment,
        // and `tests/cases/owned_call_arg_no_double_box.br`). Confirmed against a
        // clean `main` checkout: `boring build --emit-rust` always clones the box
        // at a plain call site when the parameter isn't `mut`/`var`
        // (`bump(ac.clone())`), and even a `mut`/`var` parameter never moves it —
        // `mut` still clones (`bump(c.clone())`), `var` takes `&mut c` (a borrow,
        // written back after the call, never consumed). So passing the same
        // variable to two `'owned` positions in one call (`combine(ac, ac)`)
        // transpiles fine (`combine(ac.clone(), ac.clone())`) and is not an error;
        // only a struct-constructor call that stores the argument into an `'owned`
        // field is a genuine, exclusive move (that case isn't handled by this
        // call-expression path at all — struct construction never reaches here as
        // a `Value::Fn` callee).
        for arg in args.iter() {
            Self::check_no_owned_extract(&arg.value, &env, line)?;
        }
        // `Value::Fn` (a single, non-overloaded function) has its declared param types
        // available here — pass them so a `.Variant` arg resolves against the right enum
        // instead of eval_args's plain ambiguous-scan fallback. `OverloadedFn` doesn't have
        // one settled FnDecl yet (the actual overload is only picked from the evaluated
        // args below), but merged_overload_param_hints can still give a safe hint wherever
        // every candidate agrees on the same type at that position.
        let arg_vals = match &callee {
            Value::Fn { decl, .. } => self.eval_args_with_hints(args, Rc::clone(&env),
                &decl.params.iter().map(|p| p.ty.clone()).collect::<Vec<_>>())?,
            Value::OverloadedFn { variants, .. } => {
                let candidates: Vec<FnDecl> = variants.iter().map(|(d, _)| d.clone()).collect();
                let hints = self.merged_overload_param_hints(&candidates, args.len());
                self.eval_args_with_hints(args, Rc::clone(&env), &hints)?
            }
            _ => self.eval_args(args, Rc::clone(&env))?,
        };
        match &callee {
            Value::Fn { decl, .. } => {
                let slots: Vec<(String, Option<Type>)> =
                    decl.params.iter().map(|p| (p.name.clone(), p.ty.clone())).collect();
                self.check_fixed_args(args, &arg_vals, &slots, line)?;
            }
            Value::Struct { decl, .. } => {
                let slots: Vec<(String, Option<Type>)> = if let Some(init) = decl.inits.iter()
                    .find(|i| args.len() >= i.params.iter().filter(|p| p.default.is_none()).count()
                        && args.len() <= i.params.len())
                {
                    init.params.iter().map(|p| (p.name.clone(), p.ty.clone())).collect()
                } else {
                    decl.fields.iter().map(|f| (f.name.clone(), Some(f.ty.clone()))).collect()
                };
                self.check_fixed_args(args, &arg_vals, &slots, line)?;
            }
            _ => {}
        }
        let result = self.call_value(callee.clone(), arg_vals, line, false)?;
        // Write back mutated `var` params to their caller variables.
        if let Value::Fn { ref decl, .. } = callee {
            for (idx, arg) in args.iter().enumerate() {
                if let Some(param) = Self::param_for_arg(&decl.params, idx, arg).filter(|p| p.mutable) {
                    self.write_back_mut_arg(&param.name, &arg.value, &env, line);
                }
            }
        }
        // No `'owned`-param invalidation here — see the matching NOTE above
        // `check_no_owned_extract`'s loop: a plain call never moves its argument,
        // regardless of `mut`/`var`, so the caller's variable stays usable.
        Ok(result)
    }

    /// After a call: copy the callee's final value of its `mut`/`var` parameter `param` back into
    /// the caller's place `arg` (a plain variable, or a struct field such as `holder.data`) —
    /// arrays/dicts/sets are values here, so this is how the caller sees the callee's changes.
    fn write_back_mut_arg(&mut self, param: &str, arg: &Expr, env: &EnvRef, line: usize) {
        let Some(new_val) = self.last_var_params.get(param).cloned() else { return };
        match &arg.kind {
            ExprKind::Var(caller_name) => {
                env.borrow_mut().force_set(caller_name, new_val);
            }
            ExprKind::Field(..) | ExprKind::Index(..) => {
                let _ = self.assign_content(arg, new_val, Rc::clone(env), line);
            }
            _ => {}
        }
    }

    /// After a `Type.f(args)` call: write each `mut`/`var` parameter's final value back into the
    /// caller's argument place (see `write_back_mut_arg`).
    fn write_back_type_method_mut_args(&mut self, tm: &crate::ast::TypeMethod, args: &[Arg], env: &EnvRef, line: usize) {
        for (idx, arg) in args.iter().enumerate() {
            if let Some(param) = Self::param_for_arg(&tm.params, idx, arg).filter(|p| p.mutable) {
                self.write_back_mut_arg(&param.name, &arg.value, env, line);
            }
        }
    }

    /// The declared parameter an argument binds to: the one named by its label
    /// (`lab(k = 4, n = z)` may reorder), else the one at its position.
    fn param_for_arg<'a>(params: &'a [crate::ast::Param], idx: usize, arg: &Arg) -> Option<&'a crate::ast::Param> {
        match &arg.label {
            Some(label) => params.iter().find(|p| &p.name == label),
            None => params.get(idx),
        }
    }

    /// `obj.method(args)` — the `fs`/`GPU.all()` builtin namespaces, type-level calls
    /// (`Counter.zero()`), the fast-path mutating-array-method shortcut, GPU-device
    /// property mocks, the immutable-`let`-binding mutating-method diagnostic, and an
    /// ordinary struct method call with its modified-`self`/owned-param write-back.
    /// A method call on an `'observed` wrapper: `subscribe(cb)` registers a callback and returns a
    /// subscription handle; any other method is forwarded to the wrapped value, and a mutating
    /// (`def`) one then notifies every subscriber with the wrapper itself. (`.value.m()` reaches the
    /// wrapped value directly, so it never gets here — the silent escape hatch.)
    fn observed_method_call(&mut self, wrapper: &Value, method: &str, args: &[Arg], env: EnvRef, line: usize) -> Eval {
        let Value::Object(w) = wrapper else { unreachable!() };
        let arg_vals = self.eval_args(args, Rc::clone(&env))?;
        let key = Rc::as_ptr(w) as usize;
        if method == "subscribe" && arg_vals.len() == 1 {
            self.observed_next_id += 1;
            let id = self.observed_next_id;
            self.observed_subs.entry(key).or_default().push((id, arg_vals[0].clone()));
            return Ok(make_object(super::SUBSCRIPTION.to_string(), vec![
                ("id".to_string(), Value::Uint(id)),
                ("target".to_string(), Value::Uint(key as u64)),
            ]));
        }
        let inner = w.borrow().fields.first().map(|(_, v)| v.clone()).unwrap_or(Value::Nil);
        let mutating = match &inner {
            Value::Object(o) => {
                let tn = o.borrow().type_name.clone();
                match self.global.borrow().get(&tn) {
                    Some(Value::Struct { ref decl, .. }) =>
                        decl.methods.iter().find(|m| m.name == *method).map(|m| m.mutating && !m.task).unwrap_or(false),
                    _ => false,
                }
            }
            _ => false,
        };
        let decl = match &inner {
            Value::Object(o) => {
                let tn = o.borrow().type_name.clone();
                match self.global.borrow().get(&tn) {
                    Some(Value::Struct { ref decl, .. }) => decl.methods.iter().find(|m| m.name == *method).cloned(),
                    _ => None,
                }
            }
            _ => None,
        };
        let mut out_self = None;
        self.last_var_params.clear();
        let r = self.call_method(inner, method, arg_vals, line, &mut out_self)?;
        if let Some(new) = out_self {
            if let Some(slot) = w.borrow_mut().fields.first_mut() { slot.1 = new; }
        }
        // Lent `mut` arguments are written back to the caller, as for any other method call.
        if let Some(d) = decl {
            for (idx, arg) in args.iter().enumerate() {
                if let Some(param) = Self::param_for_arg(&d.params, idx, arg).filter(|p| p.mutable) {
                    self.write_back_mut_arg(&param.name, &arg.value, &env, line);
                }
            }
        }
        if mutating {
            let subs: Vec<Value> = self.observed_subs.get(&key).map(|v| v.iter().map(|(_, c)| c.clone()).collect()).unwrap_or_default();
            for cb in subs {
                self.call_value(cb, vec![wrapper.clone()], line, false)?;
            }
        }
        Ok(r)
    }

    /// End-of-scope `Drop` of `'observed` subscription handles bound directly in `env`
    /// (`keep` = address of a handle that is being returned and so outlives the scope).
    pub(crate) fn drop_scope_subscriptions(&mut self, env: &EnvRef, keep: Option<usize>) {
        if self.observed_subs.is_empty() { return; }
        let mut gone: Vec<(usize, u64)> = Vec::new();
        for v in env.borrow().vars.values() {
            if let Value::Object(o) = v {
                if keep == Some(Rc::as_ptr(o) as usize) { continue; }
                let b = o.borrow();
                if b.type_name == super::SUBSCRIPTION {
                    if let (Some((_, Value::Uint(id))), Some((_, Value::Uint(t)))) = (b.fields.first(), b.fields.get(1)) {
                        gone.push((*t as usize, *id));
                    }
                }
            }
        }
        for (t, id) in gone {
            if let Some(list) = self.observed_subs.get_mut(&t) { list.retain(|(i, _)| *i != id); }
        }
    }

    fn eval_expr_method_call(&mut self, obj_expr: &Expr, method: &str, args: &[Arg], env: EnvRef, line: usize) -> Eval {
        if let ExprKind::Field(inner, ns) = &obj_expr.kind {
            if ns == "tensor" && matches!(&inner.kind, ExprKind::Var(g) if g == "gpu") {
                return self.eval_gpu_tensor_method(method, args, env, line);
            }
        }
        // `.warp.sync()` / `.warp.shuffle_down/up/xor/shuffle(...)` — matched
        // purely on the receiver's AST shape (`.warp` is never evaluated as a
        // real value; only `.size`/`.lane` field access goes through the `GpuWarp`
        // object `run_one_kernel_thread` injects), same style as the `fs` namespace
        // check just below.
        if let ExprKind::Field(inner, ns) = &obj_expr.kind {
            if ns == "warp" {
                if let ExprKind::Var(g) = &inner.kind {
                    if g == "gpu" {
                        return self.eval_gpu_warp_method(method, args, env, line);
                    }
                }
            }
        }
        // `arr[i].min/max/swap/cas(...)` — read-modify-write on an indexed
        // element, returning the OLD value. Matches the atomic
        // atomicMin/Max/Exch/CAS intrinsics the transpiler backends emit for
        // the identical call shape on an `'actor'global`/`'actor'unified`
        // kernel field, but the interpreter doesn't check the qualifier
        // here — same precedent as `+=`/`-=`/etc. on any array element,
        // which already works via ordinary compound-assign desugaring
        // (`Assign(target, BinOp(op, target, value))`) with no special-cased
        // atomicity anywhere in this single-logical-thread-per-kernel-instance
        // simulation. `self.assign` is the exact same write-back that
        // desugared compound-assign already relies on.
        if matches!(&obj_expr.kind, ExprKind::Index(..)) {
            if let Some(result) = self.try_index_atomic_method_call(obj_expr, method, args, &env, line) {
                return result;
            }
        }
        // `fixed16_16.fromRaw(n)`: a fixed-point type name is a reserved namespace.
        if let ExprKind::Var(v) = &obj_expr.kind {
            if let Some(fmt) = crate::fixed::FixedFmt::from_name(v) {
                let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                return Self::fixed_static_call(&fmt, method, &arg_vals, line);
            }
        }
        // Built-in `fs` module namespace — intercept before evaluating the receiver
        // so that `fs` does not need to be defined as a variable.
        if let ExprKind::Var(v) = &obj_expr.kind {
            if v == "fs" {
                let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                return self.call_fs_method(method, arg_vals, line);
            }
            // `kernel.lastChoice(k)`: the interpreter has no backends, so everything "ran" on the CPU.
            // `kernel.backends()`: the interpreter has one pretend backend, the CPU.
            if v == "kernel" && method == "backends" {
                let p = &self.gpu_profile;
                let vendor = match p.vendor {
                    crate::interpreter::gpu_profile::Vendor::Nvidia => "nvidia",
                    crate::interpreter::gpu_profile::Vendor::Amd => "amd",
                    crate::interpreter::gpu_profile::Vendor::Apple => "apple",
                    crate::interpreter::gpu_profile::Vendor::Generic => "cpu",
                };
                let cpu_threads = std::thread::available_parallelism().map(|c| c.get() as i64).unwrap_or(1);
                let has_f64 = !matches!(p.vendor, crate::interpreter::gpu_profile::Vendor::Apple);
                let has_unified = matches!(p.vendor, crate::interpreter::gpu_profile::Vendor::Apple | crate::interpreter::gpu_profile::Vendor::Generic);
                return Ok(Value::Array(Rc::new(vec![make_object("Backend".to_string(), vec![
                    ("name".to_string(), Value::Str("cpu".to_string())),
                    ("kind".to_string(), Value::Str("cpu".to_string())),
                    ("class".to_string(), Value::Str("cpu".to_string())),
                    ("score".to_string(), Value::Float64(0.0)),
                    ("load".to_string(), Value::Int(0)),
                    ("device".to_string(), Value::Str(p.name.clone())),
                    ("vendor".to_string(), Value::Str(vendor.to_string())),
                    ("totalMem".to_string(), Value::Int(p.total_mem)),
                    ("warpSize".to_string(), Value::Int(p.warp_size)),
                    ("simdLanes".to_string(), Value::Int(1)),
                    ("simdIsa".to_string(), Value::Str("interpreter".to_string())),
                    ("cpuThreads".to_string(), Value::Int(cpu_threads)),
                    ("maxThreads".to_string(), Value::Int(p.max_threads)),
                    ("maxSharedMem".to_string(), Value::Int(p.max_shared_mem)),
                    ("computeUnits".to_string(), Value::Int(cpu_threads)),
                    ("computeCapabilityMajor".to_string(), Value::Int(p.compute_capability.0)),
                    ("computeCapabilityMinor".to_string(), Value::Int(p.compute_capability.1)),
                    ("hasF16".to_string(), Value::Bool(true)),
                    ("hasF64".to_string(), Value::Bool(has_f64)),
                    ("hasI64".to_string(), Value::Bool(true)),
                    ("hasSubgroups".to_string(), Value::Bool(false)),
                    ("hasUnifiedMemory".to_string(), Value::Bool(has_unified)),
                ])])));
            }
            if v == "kernel" && method == "lastChoice" {
                self.eval_args(args, Rc::clone(&env))?;
                return Ok(Value::Str("cpu".to_string()));
            }
        }

        // Type-level call: `Counter.zero()` or `Counter.set_count(v)`
        if let ExprKind::Var(type_name) = &obj_expr.kind {
            // Task.cancelled() — not supported in the interpreter (no cancellation
            // token), so always return false to keep code that uses it runnable.
            if type_name == "Task" && method == "cancelled" && args.is_empty() {
                return Ok(Value::Bool(false));
            }
            if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                let struct_val = self.global.borrow().get(type_name);
                if let Some(Value::Struct { decl, captured }) = struct_val {
                    let tm = decl.type_methods.iter().find(|m| m.name == *method).cloned();
                    if let Some(type_method) = tm {
                        let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                        let result = self.call_type_method(&decl.name.clone(), &type_method, arg_vals, Rc::clone(&captured), line);
                        self.write_back_type_method_mut_args(&type_method, args, &env, line);
                        return result;
                    }
                    return Err(err(
                        format!("'{}' has no type method '{}'", type_name, method),
                        line,
                    ));
                }
                // `Enum.make()` — a `type def`/`type req`/`type set` factory/static
                // method on an enum. Mirrors the `Value::Struct` branch above.
                // Only checked once the struct branch above and the
                // variant-constructor path elsewhere
                // have had their chance, so this never shadows `Enum.Variant(args)`
                // construction (variants are matched separately, not through this
                // `Value::EnumNamespace` arm at all).
                if let Some(Value::EnumNamespace { name, type_methods, captured, .. }) = struct_val {
                    let tm = type_methods.iter().find(|m| m.name == *method).cloned();
                    if let Some(type_method) = tm {
                        let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                        let result = self.call_type_method(&name.clone(), &type_method, arg_vals, Rc::clone(&captured), line);
                        self.write_back_type_method_mut_args(&type_method, args, &env, line);
                        return result;
                    }
                }
            }
        }
        // Fast path: `var_name.mutatingArrayMethod(args)` on a plain local
        // variable. See `try_fast_mutating_array_call`'s doc comment. Kept in
        // its own #[inline(never)] function so this large `eval_expr` match
        // doesn't gain extra stack-frame size for every call (this recursive
        // function runs close to the debug-build stack limit in some existing
        // call chains — inlining this directly here previously overflowed it).
        if let ExprKind::Var(name) = &obj_expr.kind {
            if let Some(result) = self.try_fast_mutating_array_call(name, method, args, &env, line) {
                return result;
            }
        }
        let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
        if matches!(method, "read" | "read_exact" | "readExact") && args.len() == 1
            && matches!(&obj, Value::Object(o) if o.borrow().type_name == "TcpStream")
        {
            let buf = self.eval_expr(&args[0].value, Rc::clone(&env))?;
            let (filled, n) = self.socket_read(&obj, &buf, method != "read")?;
            self.assign_content(&args[0].value, filled, Rc::clone(&env), line)?;
            return Ok(match n { Some(n) => Value::Uint(n as u64), None => Value::Void });
        }
        if matches!(&obj, Value::Object(o) if o.borrow().type_name == super::OBSERVED) {
            return self.observed_method_call(&obj, method, args, env, line);
        }
        // `.clone()` on a struct instance is a real deep copy (Rust `Clone`), except on a
        // `'shared`/`'actor`/`'guard` binding, where it clones the handle (alias, like `Rc::clone`).
        if method == "clone" && args.is_empty() {
            if let Value::Object(rc) = &obj {
                let user_clone = matches!(self.global.borrow().get(&rc.borrow().type_name),
                    Some(Value::Struct { ref decl, .. }) if decl.methods.iter().any(|m| m.name == "clone"));
                let handle = matches!(&obj_expr.kind, ExprKind::Var(n) if {
                    let b = env.borrow();
                    b.is_shared(n) || b.is_actor(n)
                });
                if !user_clone && !handle {
                    return Ok(self.copy_struct_value(&obj));
                }
            }
        }
        // `recv.field(args)` where `field` is a function-typed struct field (no method of that
        // name): call the stored closure. Not a content mutation of `recv` — the closure
        // mutates what it captured, never the struct — so the mutating-method gate below
        // does not apply (same as the transpiler's `Rc<RefCell<dyn FnMut>>` field call).
        if let Value::Object(inner_rc) = &obj {
            let (type_name, field_val) = {
                let inner = inner_rc.borrow();
                (inner.type_name.clone(), inner.fields.iter().find(|(k, _)| k == method).map(|(_, v)| v.clone()))
            };
            if let Some(callee @ (Value::Closure { .. } | Value::Fn { .. } | Value::NativeFn { .. })) = field_val {
                let has_method = matches!(self.global.borrow().get(&type_name),
                    Some(Value::Struct { ref decl, .. }) if decl.methods.iter().any(|m| m.name == *method));
                if !has_method {
                    let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                    return self.call_value(callee, arg_vals, line, false);
                }
            }
        }
        // Enforce: mutating method cannot be called on an immutable (let) binding
        // Built-in non-mutating methods (e.g. `upgrade`) bypass this check.
        // `introspect` is the v2 `Introspect` trait's one read-only method (see
        // `Interpreter::try_introspect_method` in methods.rs) — like `clone`/`upgrade`,
        // this name is checked unconditionally here regardless of whether the receiver's
        // type actually declares `as Introspect`, matching the same approximation already
        // accepted for `clone`/`upgrade` (a type that happens to declare its own mutating
        // method named exactly `introspect` would be mis-flagged as read-only by this
        // diagnostic only — same accepted tradeoff). The five reflection-handle methods
        // (`get`/`set`/`request`/`modify`/`call`, called on a `Field`/`Method`
        // value, not on the original struct/enum) don't need an entry here at all — see
        // `try_introspect_handle_call`'s doc comment: `Field`/`Method` are never
        // registered as a `Value::Struct` global, so the `else` branch below already
        // treats them as an opaque external-style receiver (`is_mutating = false`)
        // without needing this allowlist.
        const BUILTIN_NON_MUTATING: &[&str] = &["upgrade", "clone", "introspect"];
        if let ExprKind::Var(binding_name) = &obj_expr.kind {
            if !BUILTIN_NON_MUTATING.contains(&method) {
                if let Value::Object(inner_rc) = &obj {
                    let type_name = inner_rc.borrow().type_name.clone();
                    let is_mutating = {
                        let g = self.global.borrow();
                        if let Some(Value::Struct { ref decl, .. }) = g.get(&type_name) {
                            // `task` methods take Arc<Self> — not &mut self — so never count as mutating.
                            decl.methods.iter().find(|m| m.name == *method).map(|m| m.mutating && !m.task)
                                .unwrap_or(true)
                        } else {
                            // Not a Boring-declared struct — an opaque external/RustType
                            // object (Path, Semaphore, AtomicUsize, ...). Boring has no
                            // method-mutability info for these (there's no `def`/`req`
                            // declaration to consult), so don't guess "mutating" by
                            // default: that produced false positives for every external
                            // type whose real Rust methods take `&self` despite having
                            // interior mutability (`Semaphore::acquire(&self)`,
                            // `AtomicUsize::fetch_add(&self, ...)` — confirmed via
                            // examples/todo.br). The transpiler already passes these
                            // calls through unchecked the same way; matching that here
                            // keeps the interpreter from being *stricter* than build for
                            // a case it can't actually verify either way.
                            false
                        }
                    };
                    let is_interior_mutable = env.borrow().is_actor(binding_name);
                    // Content-mutation permission comes from the resolved *type*
                    // now, not from `is_mutable` (rebind axis) alone — a plain
                    // `var Point p` no longer suffices, `'actor`/`'guard`
                    // included with no exception (docs/book.md).
                    //
                    // `self` is excluded — same exemption as the field-mutation
                    // gate right below in this file and in methods.rs's `assign`
                    // (see methods.rs's "self is excluded" comment): `self` is
                    // always bound via `define_mut` regardless of `def`/`req`, so
                    // this flag was never a meaningful signal for it, and real
                    // Rust's `&mut self` always permits calling another `&mut
                    // self` method on the same receiver.
                    if is_mutating && binding_name != "self" && !env.borrow().is_content_mutable(binding_name) {
                        return Err(err(
                            format!("cannot call mutating method '{}' on non-mut binding '{}' — declare it with `mut` or `var mut` to permit content mutation", method, binding_name),
                            line,
                        ));
                    }
                    if is_mutating && !is_interior_mutable && env.borrow().is_shared(binding_name) {
                        return Err(err(
                            format!("cannot call mutating method '{}' on shared binding '{}' — use T'actor for interior mutability", method, binding_name),
                            line,
                        ));
                    }
                }
            }
        }
        // Enforce the same permission one level down: `recv.field.method()`
        // (including `self.field.method()`) needs `field`'s own declared type
        // to grant `mut` — the reassign/content-mutate split
        // docs/book.md gives struct fields, independent of
        // whatever `recv` itself allows (checked separately, above and in
        // `methods.rs`'s `assign`, which already gates `self.field = x`
        // reassignment via `current_method_mutating` — a different, narrower
        // mechanism that doesn't cover `self.field.method()` calls at all).
        // Only a bare `Var` receiver is resolved (a deeper chain,
        // `a.b.field.method()`, is not — matches the scope of the
        // struct-field checks already below in `methods.rs::assign`).
        if let ExprKind::Field(inner_obj, field_name) = &obj_expr.kind {
            if !BUILTIN_NON_MUTATING.contains(&method) {
                if let Value::Object(inner_rc) = &obj {
                    let type_name = inner_rc.borrow().type_name.clone();
                    let is_mutating = {
                        let g = self.global.borrow();
                        if let Some(Value::Struct { ref decl, .. }) = g.get(&type_name) {
                            decl.methods.iter().find(|m| m.name == *method).map(|m| m.mutating && !m.task)
                                .unwrap_or(true)
                        } else {
                            // Not a Boring-declared struct — an opaque external/RustType
                            // object (Path, Semaphore, AtomicUsize, ...). Boring has no
                            // method-mutability info for these (there's no `def`/`req`
                            // declaration to consult), so don't guess "mutating" by
                            // default: that produced false positives for every external
                            // type whose real Rust methods take `&self` despite having
                            // interior mutability (`Semaphore::acquire(&self)`,
                            // `AtomicUsize::fetch_add(&self, ...)` — confirmed via
                            // examples/todo.br). The transpiler already passes these
                            // calls through unchecked the same way; matching that here
                            // keeps the interpreter from being *stricter* than build for
                            // a case it can't actually verify either way.
                            false
                        }
                    };
                    if is_mutating {
                        if let ExprKind::Var(recv_name) = &inner_obj.kind {
                            if let Ok(Value::Object(recv_rc)) = self.eval_expr(inner_obj, Rc::clone(&env)) {
                                let recv_type = recv_rc.borrow().type_name.clone();
                                let field_grants_mut = {
                                    let g = self.global.borrow();
                                    if let Some(Value::Struct { ref decl, .. }) = g.get(&recv_type) {
                                        decl.fields.iter().find(|f| f.name == *field_name)
                                            .map(|f| f.ty.grants_mut() || matches!(
                                                f.ty.without_mut(),
                                                Type::TypeParam(_)
                                                    | Type::Named(_) if matches!(f.ty.without_mut(), Type::TypeParam(_))
                                                        || decl.type_params.iter().any(|p| matches!(f.ty.without_mut(), Type::Named(n) if n == p))))
                                    } else { None }
                                };
                                // A field typed by a bare type parameter (`T item`) takes its
                                // permission from the concrete argument (`Container<mut Point>`),
                                // which the interpreter erases: don't second-guess it here.
                                if field_grants_mut == Some(false) {
                                    return Err(err(
                                        format!("cannot call mutating method '{}' on field '{}' — its declared type doesn't grant content mutation; declare the field `mut {}`/`var mut {}`", method, field_name, field_name, field_name),
                                        line,
                                    ));
                                }
                                // The field's own type may grant `mut`, but that's not
                                // enough on its own — reaching the field at all still
                                // requires the *owning* binding (`recv_name` in
                                // `recv_name.field_name.method()`) to itself be
                                // `mut`/`var mut` (CLAUDE.md's "Structs" section: "a
                                // plain `let`/`var o` blocks every field access above
                                // regardless of the field's own keyword"). This was a
                                // real, undocumented gap: `let o = ...; o.d.bump()`
                                // used to succeed through a `var mut` field `d` even
                                // though `o` itself was never granted `mut`.
                                // `self` is exempt, matching `methods.rs::assign`'s
                                // identical `binding_name != "self"` exemption just above.
                                if recv_name != "self" && !env.borrow().is_content_mutable(recv_name) {
                                    return Err(err(
                                        format!("cannot call mutating method '{}' through field '{}' — the owning binding '{}' is not itself declared `mut`/`var mut`", method, field_name, recv_name),
                                        line,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        // One more level down: `arr[i].method()` (or `dict[k].method()`) needs
        // the collection's own declared *element*/*value* type to grant `mut`
        // — `[mut Point] arr` vs plain `[Point] arr`
        // (docs/book.md). Only resolved for a bare `Var`
        // collection receiver whose declared type is known (`declared_types`
        // — set only for an explicit type annotation; an inferred-type
        // collection isn't checked here, matching this document's inferred-
        // type scope elsewhere).
        if let ExprKind::Index(inner_obj, _idx_expr) = &obj_expr.kind {
            if !BUILTIN_NON_MUTATING.contains(&method) {
                if let Value::Object(inner_rc) = &obj {
                    let type_name = inner_rc.borrow().type_name.clone();
                    let is_mutating = {
                        let g = self.global.borrow();
                        if let Some(Value::Struct { ref decl, .. }) = g.get(&type_name) {
                            decl.methods.iter().find(|m| m.name == *method).map(|m| m.mutating && !m.task)
                                .unwrap_or(true)
                        } else {
                            // Not a Boring-declared struct — an opaque external/RustType
                            // object (Path, Semaphore, AtomicUsize, ...). Boring has no
                            // method-mutability info for these (there's no `def`/`req`
                            // declaration to consult), so don't guess "mutating" by
                            // default: that produced false positives for every external
                            // type whose real Rust methods take `&self` despite having
                            // interior mutability (`Semaphore::acquire(&self)`,
                            // `AtomicUsize::fetch_add(&self, ...)` — confirmed via
                            // examples/todo.br). The transpiler already passes these
                            // calls through unchecked the same way; matching that here
                            // keeps the interpreter from being *stricter* than build for
                            // a case it can't actually verify either way.
                            false
                        }
                    };
                    if is_mutating {
                        if let ExprKind::Var(coll_name) = &inner_obj.kind {
                            if let Some(coll_ty) = env.borrow().get_declared_type(coll_name) {
                                if let Some(elem_ty) = coll_ty.index_element_type() {
                                    if !elem_ty.grants_mut() {
                                        return Err(err(
                                            format!("cannot call mutating method '{}' on an element of '{}' — its declared element type doesn't grant content mutation; declare it `[mut T]`/`{{K = mut V}}`", method, coll_name),
                                            line,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Check for double-use of owned args before evaluating. Also collect every method
        // with this name (there may be several — overloads) so `.Variant` args below can
        // get a hint wherever every arity-compatible candidate agrees on the same param
        // type there (merged_overload_param_hints); the double-use check itself still only
        // looks at the first candidate, same as before this collected the rest too.
        let method_candidates: Vec<FnDecl> = if let Value::Object(inner_rc) = &obj {
            let type_name = inner_rc.borrow().type_name.clone();
            let g = self.global.borrow();
            if let Some(Value::Struct { ref decl, .. }) = g.get(&type_name) {
                decl.methods.iter().filter(|m| m.name == *method).cloned().collect()
            } else { Vec::new() }
        } else { Vec::new() };
        if let Some(fn_decl) = method_candidates.first() {
            let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
            for (param, arg) in fn_decl.params.iter().zip(args.iter()) {
                if param.owned {
                    if let ExprKind::Var(name) = &arg.value.kind {
                        if !seen.insert(name.clone()) {
                            return Err(err(format!("'{}' moved twice in the same call", name), line));
                        }
                    }
                }
            }
        }
        let arg_vals = match method_candidates.as_slice() {
            [] => self.eval_args(args, Rc::clone(&env))?,
            [only] => {
                let vals = self.eval_args_with_hints(args, Rc::clone(&env),
                    &only.params.iter().map(|p| p.ty.clone()).collect::<Vec<_>>())?;
                let slots: Vec<(String, Option<Type>)> =
                    only.params.iter().map(|p| (p.name.clone(), p.ty.clone())).collect();
                self.check_fixed_args(args, &vals, &slots, line)?;
                vals
            }
            many => {
                let hints = self.merged_overload_param_hints(many, args.len());
                self.eval_args_with_hints(args, Rc::clone(&env), &hints)?
            }
        };
        let mut modified_self: Option<Value> = None;
        // Stale entries from an earlier call must not be mistaken for this method's own
        // (`call_fn_inner` repopulates it on exit; a builtin method never does).
        self.last_var_params.clear();
        let result = self.call_method(obj.clone(), method, arg_vals, line, &mut modified_self)?;
        // Write back mutated `mut`/`var` params to their caller variables, as for a plain
        // function call: an array/dict/set is a value here, so without this a `mut [T]`
        // parameter's changes were lost to the caller (docs/book.md: `mut` lends the
        // caller's content). Only for a Boring-declared method (single or arity-matching
        // overload) — the same decl `call_method` ran.
        if let Some(fn_decl) = method_candidates.iter()
            .find(|d| d.params.len() >= args.len() && d.params.iter().skip(args.len()).all(|p| p.default.is_some() || p.variadic))
        {
            for (idx, arg) in args.iter().enumerate() {
                if let Some(param) = Self::param_for_arg(&fn_decl.params, idx, arg).filter(|p| p.mutable) {
                    self.write_back_mut_arg(&param.name, &arg.value, &env, line);
                }
            }
        }
        // Write back modified self to source variable (force: mut method on let binding is OK)
        if let Some(new_obj) = modified_self {
            match &obj_expr.kind {
                ExprKind::Var(name) => {
                    let written = env.borrow_mut().force_set(name, new_obj.clone());
                    // If not found in scope, try to write to self field (implicit self pattern).
                    if !written {
                        if let Some(Value::Object(ref inner_rc)) = env.borrow().get("self").as_ref() {
                            if inner_rc.borrow().fields.iter().any(|(k, _)| k == name.as_str()) {
                                let self_expr = Expr { kind: ExprKind::Var("self".to_string()), line, col: 0, len: 0 };
                                let field_expr = Expr { kind: ExprKind::Field(Box::new(self_expr), name.clone()), line, col: 0, len: 0 };
                                let _ = self.assign_content(&field_expr, new_obj, Rc::clone(&env), line);
                            }
                        }
                    }
                }
                _ => { let _ = self.assign_content(obj_expr, new_obj, Rc::clone(&env), line); }
            }
        }
        // Collect owned-param source names before any borrow of global
        let mut to_invalidate: Vec<String> = Vec::new();
        if let Value::Object(inner_rc) = &obj {
            let type_name = inner_rc.borrow().type_name.clone();
            let names: Option<Vec<String>> = {
                let g = self.global.borrow();
                if let Some(Value::Struct { ref decl, .. }) = g.get(&type_name) {
                    decl.methods.iter().find(|m| m.name == *method).map(|fn_decl| fn_decl.params.iter().zip(args.iter()).filter_map(|(param, arg)| {
                            if param.owned {
                                if let ExprKind::Var(name) = &arg.value.kind {
                                    return Some(name.clone());
                                }
                            }
                            None
                        }).collect())
                } else { None }
            }; // global borrow dropped here
            if let Some(names) = names {
                to_invalidate = names;
            }
        }
        for name in to_invalidate {
            env.borrow_mut().invalidate(&name);
        }
        Ok(result)
    }

    /// `obj[idx]` — slice ranges (`a[M..<N]`/`a[..<N]`/`a[M..]`/`a[..]`, negative-index-aware,
    /// on `Array` or `Str`) and plain single-index access via `get_index`.
    fn eval_expr_index(&mut self, obj_expr: &Expr, idx_expr: &Expr, env: EnvRef, line: usize) -> Eval {
        // Slice: a[M..<N], a[..<N], a[M..], a[..]
        if let ExprKind::SliceRange { start, end, inclusive } = &idx_expr.kind {
            let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
            match obj {
                Value::Array(arr) => {
                    let len = arr.len() as i64;
                    let resolve = |v: i64| -> usize {
                        let i = if v < 0 { (len + v).max(0) } else { v.min(len) };
                        i as usize
                    };
                    let lo = match start.as_deref() {
                        Some(e) => {
                            let Value::Int(v) = self.eval_expr(e, Rc::clone(&env))? else {
                                return Err(err("slice start must be an integer", line));
                            };
                            resolve(v)
                        }
                        None => 0,
                    };
                    let hi = match end.as_deref() {
                        Some(e) => {
                            let Value::Int(v) = self.eval_expr(e, Rc::clone(&env))? else {
                                return Err(err("slice end must be an integer", line));
                            };
                            if *inclusive { (resolve(v) + 1).min(arr.len()) } else { resolve(v) }
                        }
                        None => arr.len(),
                    };
                    let slice = if lo >= arr.len() || lo >= hi {
                        vec![]
                    } else {
                        arr[lo..hi.min(arr.len())].to_vec()
                    };
                    return Ok(Value::Array(slice.into()));
                }
                Value::ByteArray(arr) => {
                    let len = arr.len() as i64;
                    let resolve = |v: i64| -> usize {
                        let i = if v < 0 { (len + v).max(0) } else { v.min(len) };
                        i as usize
                    };
                    let lo = match start.as_deref() {
                        Some(e) => {
                            let Value::Int(v) = self.eval_expr(e, Rc::clone(&env))? else {
                                return Err(err("slice start must be an integer", line));
                            };
                            resolve(v)
                        }
                        None => 0,
                    };
                    let hi = match end.as_deref() {
                        Some(e) => {
                            let Value::Int(v) = self.eval_expr(e, Rc::clone(&env))? else {
                                return Err(err("slice end must be an integer", line));
                            };
                            if *inclusive { (resolve(v) + 1).min(arr.len()) } else { resolve(v) }
                        }
                        None => arr.len(),
                    };
                    let slice = if lo >= arr.len() || lo >= hi {
                        vec![]
                    } else {
                        arr[lo..hi.min(arr.len())].to_vec()
                    };
                    return Ok(Value::ByteArray(slice.into()));
                }
                Value::IntArray(arr) => {
                    let len = arr.len() as i64;
                    let resolve = |v: i64| -> usize {
                        let i = if v < 0 { (len + v).max(0) } else { v.min(len) };
                        i as usize
                    };
                    let lo = match start.as_deref() {
                        Some(e) => {
                            let Value::Int(v) = self.eval_expr(e, Rc::clone(&env))? else {
                                return Err(err("slice start must be an integer", line));
                            };
                            resolve(v)
                        }
                        None => 0,
                    };
                    let hi = match end.as_deref() {
                        Some(e) => {
                            let Value::Int(v) = self.eval_expr(e, Rc::clone(&env))? else {
                                return Err(err("slice end must be an integer", line));
                            };
                            if *inclusive { (resolve(v) + 1).min(arr.len()) } else { resolve(v) }
                        }
                        None => arr.len(),
                    };
                    let slice = if lo >= arr.len() || lo >= hi {
                        vec![]
                    } else {
                        arr[lo..hi.min(arr.len())].to_vec()
                    };
                    return Ok(Value::IntArray(slice.into()));
                }
                Value::FloatArray(arr) => {
                    let len = arr.len() as i64;
                    let resolve = |v: i64| -> usize {
                        let i = if v < 0 { (len + v).max(0) } else { v.min(len) };
                        i as usize
                    };
                    let lo = match start.as_deref() {
                        Some(e) => {
                            let Value::Int(v) = self.eval_expr(e, Rc::clone(&env))? else {
                                return Err(err("slice start must be an integer", line));
                            };
                            resolve(v)
                        }
                        None => 0,
                    };
                    let hi = match end.as_deref() {
                        Some(e) => {
                            let Value::Int(v) = self.eval_expr(e, Rc::clone(&env))? else {
                                return Err(err("slice end must be an integer", line));
                            };
                            if *inclusive { (resolve(v) + 1).min(arr.len()) } else { resolve(v) }
                        }
                        None => arr.len(),
                    };
                    let slice = if lo >= arr.len() || lo >= hi {
                        vec![]
                    } else {
                        arr[lo..hi.min(arr.len())].to_vec()
                    };
                    return Ok(Value::FloatArray(slice.into()));
                }
                Value::Str(s) => {
                    let chars: Vec<char> = s.chars().collect();
                    let len = chars.len() as i64;
                    let resolve = |v: i64| -> usize {
                        let i = if v < 0 { (len + v).max(0) } else { v.min(len) };
                        i as usize
                    };
                    let lo = match start.as_deref() {
                        Some(e) => {
                            let Value::Int(v) = self.eval_expr(e, Rc::clone(&env))? else {
                                return Err(err("slice start must be an integer", line));
                            };
                            resolve(v)
                        }
                        None => 0,
                    };
                    let hi = match end.as_deref() {
                        Some(e) => {
                            let Value::Int(v) = self.eval_expr(e, Rc::clone(&env))? else {
                                return Err(err("slice end must be an integer", line));
                            };
                            if *inclusive { (resolve(v) + 1).min(chars.len()) } else { resolve(v) }
                        }
                        None => chars.len(),
                    };
                    let sliced: String = if lo >= chars.len() || lo >= hi {
                        String::new()
                    } else {
                        chars[lo..hi.min(chars.len())].iter().collect()
                    };
                    return Ok(Value::Str(sliced));
                }
                other => return Err(err(
                    format!("slice index requires an array or string, got {}", other.type_name()),
                    line,
                )),
            }
        }
        let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
        let idx = self.eval_expr(idx_expr, Rc::clone(&env))?;
        self.get_index(obj, idx, line, idx_expr.col, idx_expr.len)
    }

    /// `try stmts... else stmts...` (multi-line try/else block). Runs the try body; on
    /// an `Err(...)` `Result` variant or a thrown `Signal::Exception`, runs the else body
    /// with `error` bound to the **original thrown value** (not its string form), so the
    /// else body can `match error:` on a typed enum. Unwraps a bare `Ok(v)` on success.
    fn eval_expr_try_else_block(&mut self, try_stmts: &[Stmt], else_stmts: &[Stmt], env: EnvRef) -> Eval {
        // `error` keeps its original type so the else body can pattern-match on it:
        //   try risky() else:
        //       match error:
        //           MyError.NotFound: "not found"
        //           _: "other: {error}"
        //
        // String interpolation `{error}` still works because the interpreter's
        // `display_value` falls back to the Value's Display for non-Object types,
        // and `as string:` conversions are honoured for struct/enum values.
        let try_env = Env::child(Rc::clone(&env));
        let result = self.eval_block_as_expr(try_stmts, try_env);

        match result {
            Ok(v) => {
                // If the block returned Err(e) directly, fall through to else body
                // with the inner error value bound to `error`.
                if let Value::EnumVariant { ref type_name, ref variant, ref fields } = v {
                    if type_name == "Result" && variant == "Err" {
                        let err_val = fields.first().cloned().unwrap_or(Value::Nil);
                        let else_env = Env::child(Rc::clone(&env));
                        else_env.borrow_mut().define("error", err_val);
                        return self.eval_block_as_expr(else_stmts, else_env);
                    }
                }
                // Unwrap Ok(v) enum variants produced by `def Result` functions.
                if let Value::EnumVariant { ref type_name, ref variant, ref fields } = v {
                    if type_name == "Result" && variant == "Ok" {
                        return Ok(fields.first().cloned().unwrap_or(Value::Nil));
                    }
                }
                Ok(v)
            }
            Err(Signal::Exception(err_val)) => {
                // Bind `error` to the original thrown value, not its string form.
                // This allows `match error: MyEnum.Variant: …` in the else body.
                let else_env = Env::child(Rc::clone(&env));
                else_env.borrow_mut().define("error", err_val);
                self.eval_block_as_expr(else_stmts, else_env)
            }
            Err(other) => Err(other),
        }
    }

    /// `callee<T>(args)` — type args are erased at runtime, so this is a regular call
    /// plus the handful of builtins that need type info at the *call syntax* level
    /// (`channel<T>`/`oneshot<T>`/etc., `timeout<T>`, `fromJson<T>`), mirroring the
    /// untyped forms `eval_expr_call` already handles.
    /// `obj?.method(args)` — short-circuits to `Nil` if `obj` is `Nil`, otherwise
    /// calls `method` on it (same as `eval_expr_method_call` minus the special-cased
    /// namespaces/fast paths there, since an optional receiver is always a plain value).
    fn eval_expr_optional_method_call(&mut self, obj_expr: &Expr, method: &str, args: &[Arg], env: EnvRef, line: usize) -> Eval {
        let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
        match obj {
            Value::Nil => Ok(Value::Nil),
            other => {
                let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                let mut _out = None;
                self.call_method(other, method, arg_vals, line, &mut _out)
            }
        }
    }

    fn eval_expr_generic_call(&mut self, callee: &Expr, type_args: &[Type], args: &[Arg], env: EnvRef, line: usize) -> Eval {
        // In the interpreter, type args are erased — just evaluate as a regular call.
        // Special built-ins that need type info (like `channel`) return a pair of arrays
        // as a synchronous simulation: (sender_items, receiver_items) backed by a Vec.
        if let ExprKind::Var(name) = &callee.kind {
            if !Self::user_shadows_builtin(&env, name) && matches!(name.as_str(), "channel" | "oneshot" | "broadcast" | "watch") {
                let buf = Rc::new(RefCell::new(VecDeque::new()));
                let closed = Rc::new(RefCell::new(false));
                let sender = Value::Channel { buf: Rc::clone(&buf), closed: Rc::clone(&closed), is_sender: true };
                let receiver = Value::Channel { buf, closed, is_sender: false };
                return Ok(Value::Tuple(vec![sender, receiver]));
            }
            if !Self::user_shadows_builtin(&env, name) && name.as_str() == "timeout" {
                if let Some(fut_arg) = args.get(1) {
                    let val = self.eval_expr(&fut_arg.value, Rc::clone(&env))?;
                    return match val {
                        v @ (Value::Fn { .. } | Value::Closure { .. } | Value::NativeFn { .. }) => {
                            let result = self.call_value(v, vec![], fut_arg.value.line, false)?;
                            match result {
                                Value::Future(inner) => Ok(*inner),
                                other => Ok(other),
                            }
                        }
                        Value::Future(inner) => Ok(*inner),
                        other => Ok(other),
                    };
                }
                return Ok(Value::Nil);
            }
            // fromJson<T>(s) — real, type-directed deserialization (see interpreter/json.rs).
            // The type argument is the whole point here, so unlike every other generic call
            // in the interpreter it is *not* erased. Mirrors the transpiler's
            // `serde_json::from_str::<T>(&s).ok()`: `Value::Nil` (the interpreter's `None`)
            // on a JSON syntax error, an unresolvable `T`, or a shape mismatch.
            if name.as_str() == "fromJson" {
                let (Some(arg), Some(target_ty)) = (args.first(), type_args.first()) else {
                    return Ok(Value::Nil);
                };
                let src = self.eval_expr(&arg.value, Rc::clone(&env))?;
                let Value::Str(src) = src else { return Ok(Value::Nil) };
                let target_ty = target_ty.clone();
                return Ok(self.eval_from_json(&src, &target_ty, &env, line));
            }
        }
        if let ExprKind::Field(recv, method) = &callee.kind {
            // Generic method call `obj.method<T>(args)` — type args are erased in
            // the interpreter, same philosophy as every other generic call here.
            return self.eval_expr_method_call(recv, method, args, env, line);
        }
        if let ExprKind::OptionalField(recv, method) = &callee.kind {
            // Generic optional-chained method call `obj?.method<T>(args)` — type
            // args are erased, same as the plain `.method<T>(args)` case above.
            return self.eval_expr_optional_method_call(recv, method, args, env, line);
        }
        // Generic call with no special handling: evaluate callee and call it.
        let callee_val = self.eval_expr(callee, Rc::clone(&env))?;
        if !matches!(callee_val, Value::KernelStruct { .. }) {
            // Type arguments are erased: take the ordinary call path so labelled
            // arguments, `mut`/`var` parameter write-back, etc. behave identically.
            let plain = Expr {
                kind: ExprKind::Call(Box::new(callee.clone()), args.to_vec()),
                line, col: callee.col, len: callee.len,
            };
            return self.eval_expr(&plain, env);
        }
        let mut evaled_args = Vec::new();
        for a in args {
            evaled_args.push(self.eval_expr(&a.value, Rc::clone(&env))?);
        }
        // A `kernel Foo<int W, int H>:` construction (`Blur<3, 1>(...)`) is the one
        // exception to the type-erasure philosophy above: `W`/`H` are const generics,
        // read as real values inside the kernel body (`for k in 0..<W * H`), not just
        // used for compile-time dispatch — so their concrete turbofish values must
        // survive into the interpreter. See `resolve_const_generics`'s and
        // `instantiate_kernel_struct`'s doc comments for how they're threaded through.
        if let Value::KernelStruct { decl, captured } = &callee_val {
            let const_generics = Self::resolve_const_generics(&decl.type_params, type_args);
            return self.instantiate_kernel_struct(decl, captured, evaled_args, line, &const_generics);
        }
        self.call_value(callee_val, evaled_args, line, false)
    }

    /// Resolve a kernel's `<int W, int H>`-style const-generic parameters against a
    /// turbofish construction's concrete type arguments (`Blur<3, 1>` → `[("W", 3),
    /// ("H", 1)]`). `type_params` uses the `"$NAME:rust_ty"` encoding documented on
    /// `KernelDecl::type_params`; a plain type parameter (no `$` prefix) has no
    /// runtime value and is skipped, as is any type-arg position that isn't a
    /// literal integer (`Type::ConstInt`) — matching what real kernel const
    /// generics accept today (`int`/`uint`; `bool` consts aren't yet exercised by
    /// any turbofish call site, so aren't special-cased here).
    fn resolve_const_generics(type_params: &[String], type_args: &[Type]) -> Vec<(String, Value)> {
        type_params.iter().zip(type_args.iter())
            .filter_map(|(param, ty)| {
                let name = param.strip_prefix('$')?.split_once(':')?.0;
                match ty {
                    Type::ConstInt(n) => Some((name.to_string(), Value::Int(*n))),
                    _ => None,
                }
            })
            .collect()
    }

    pub fn eval_expr(&mut self, expr: &Expr, env: EnvRef) -> Eval {
        let line = expr.line;
        let col = expr.col;
        let len = expr.len;
        match &expr.kind {
            ExprKind::Int(n) => Ok(Value::Int(*n)),
            // A literal that overflows `i64` but fits `u64` evaluates directly
            // to a real `Uint64`, preserving its true magnitude —
            // any subsequent `as <Type>` cast goes through the normal checked `cast_value`
            // path from there (e.g. `18446744073709551615 as uint64` now round-trips exactly;
            // `as uint32` correctly yields `nil`, same as any other out-of-range numeric cast).
            ExprKind::UInt64(n) => Ok(Value::Uint64(*n)),
            ExprKind::Float(f) => Ok(Value::Float64(*f)),
            ExprKind::Str(s) => Ok(Value::Str(s.clone())),
            ExprKind::Bool(b) => Ok(Value::Bool(*b)),
            ExprKind::Nil => Ok(Value::Nil),
            ExprKind::Void => Ok(Value::Void),

            ExprKind::StringInterp(segments) => {
                let mut result = String::new();
                for seg in segments {
                    match seg {
                        StringSegment::Lit(s) => result.push_str(s),
                        StringSegment::Expr(e) => {
                            let v = self.eval_expr(e, Rc::clone(&env))?;
                            let line = e.line;
                            result.push_str(&self.display_value(v, line)?);
                        }
                        StringSegment::FormattedExpr(e, fmt) => {
                            // The debug form (`{e:?}`) follows the hole's static type, read
                            // before the evaluation (which may change what a receiver holds).
                            let debug = fmt.trim().ends_with('?');
                            let static_ty = if debug { self.hole_static_type(e, &env) } else { None };
                            let optional = debug && (self.expr_is_optional(e, &env)
                                || static_ty.as_ref().is_some_and(|t| matches!(self.resolve_type(t).without_mut(), Type::Optional(_))));
                            let v = self.eval_expr(e, Rc::clone(&env))?;
                            let formatted = if !debug {
                                Self::apply_format(v, fmt, line)?
                            } else if optional {
                                // Rust's `Debug` for `Option` hands the width/fill to the payload
                                // (`Some(   4)`) and writes `None` unpadded.
                                let inner_ty = static_ty.as_ref().and_then(|t| match self.resolve_type(t).without_mut() {
                                    Type::Optional(inner) => Some((**inner).clone()),
                                    _ => None,
                                });
                                match v {
                                    Value::Nil => "None".to_string(),
                                    v => {
                                        let body = self.debug_typed(&v, inner_ty.as_ref());
                                        format!("Some({})", Self::apply_format_hole(v, fmt, line, Some(body))?)
                                    }
                                }
                            } else {
                                let body = self.debug_typed(&v, static_ty.as_ref());
                                Self::apply_format_hole(v, fmt, line, Some(body))?
                            };
                            result.push_str(&formatted);
                        }
                    }
                }
                Ok(Value::Str(result))
            }

            ExprKind::Var(name) => {
                // `'sync` fields: materialize a fresh snapshot from block-shared
                // storage on every read (not just indexed reads — `for v in tile:`,
                // whole-array copies, `.length`, etc. all read the bare Var) so any
                // consumer sees writes other threads in the block made before the
                // last barrier. See `Interpreter::sync_fields`'s doc comment.
                if let Some(shared) = self.sync_fields.get(name) {
                    let arr = shared.lock().unwrap();
                    let vals: Vec<Value> = arr.iter()
                        .map(|tv| super::eval_gpu::from_thread_value(tv.clone(), &env))
                        .collect();
                    return Ok(Value::Array(vals.into()));
                }
                if let Some((val, _)) = env.borrow().get_with_self_fields(name) {
                    if matches!(val, Value::Uninitialized) {
                        return Err(err(format!("variable '{}' used before being assigned", name), line));
                    }
                    if let Value::Moved(src) = &val {
                        return Err(err(format!("use of moved value '{}': the value was moved and is no longer accessible — use .clone() to make a copy", src), line));
                    }
                    return Ok(val);
                }
                // If the name is a type alias pointing to a struct or enum, return
                // the underlying constructor so `Dog2("rex")` works when
                // `use Dog2 as Dog'inline` has been declared.
                // The qualifier (stack, auto, task, …) only matters for the Rust
                // transpiler — the interpreter creates the same value regardless.
                if let Some(alias_ty) = self.aliases.get(name).cloned() {
                    let resolved = self.resolve_type(&alias_ty);
                    if let Some(base_name) = Self::type_base_name(&resolved) {
                        if let Some(ctor) = self.global.borrow().get(&base_name) {
                            if matches!(ctor, Value::Struct { .. } | Value::EnumNamespace { .. }) {
                                return Ok(ctor);
                            }
                        }
                    }
                }
                // Implicit self: `fieldname` inside a method resolves to `self.fieldname`
                if let Some(Value::Object(inner_rc)) = env.borrow().get("self").as_ref() {
                    if let Some((_, field_val)) = inner_rc.borrow().fields.iter().find(|(k, _)| k == name) {
                        return Ok(field_val.clone());
                    }
                }
                let candidates = env.borrow().all_names();
                let msg = match closest_name(name, &candidates) {
                    Some(s) => format!("undefined variable '{}' — did you mean '{}'?", name, s),
                    None    => format!("undefined variable '{}'", name),
                };
                Err(err_span(msg, line, col, len))
            }

            ExprKind::BinOp(op, lhs, rhs) => {
                self.eval_binop(op, lhs, rhs, env, line, col)
            }

            ExprKind::UnaryOp(op, expr) => {
                let val = self.eval_expr(expr, Rc::clone(&env))?;
                match op {
                    UnaryOp::Neg => match val {
                        Value::Int(n) => n.checked_neg().map(Value::Int)
                            .ok_or_else(|| err("integer overflow: negation result cannot be represented", line)),
                        // Sized *signed* integers are negatable, same as the
                        // generic `Value::Int` above. Only the
                        // signed family gets a case: negating an unsigned
                        // (`Value::Uint*`) legitimately stays an error, falling
                        // through to the catch-all arm below.
                        Value::Int8(n) => n.checked_neg().map(Value::Int8)
                            .ok_or_else(|| err("integer overflow: negation result cannot be represented", line)),
                        Value::Int16(n) => n.checked_neg().map(Value::Int16)
                            .ok_or_else(|| err("integer overflow: negation result cannot be represented", line)),
                        Value::Int32(n) => n.checked_neg().map(Value::Int32)
                            .ok_or_else(|| err("integer overflow: negation result cannot be represented", line)),
                        Value::Int64(n) => n.checked_neg().map(Value::Int64)
                            .ok_or_else(|| err("integer overflow: negation result cannot be represented", line)),
                        Value::Int128(n) => n.checked_neg().map(Value::Int128)
                            .ok_or_else(|| err("integer overflow: negation result cannot be represented", line)),
                        Value::Float64(f) => Ok(Value::Float64(-f)),
                        Value::Fixed(raw, fmt) if fmt.signed => fmt.neg(raw).map(|r| Value::Fixed(r, fmt))
                            .ok_or_else(|| err(format!("fixed-point overflow: negation in {}", fmt.name()), line)),
                        Value::Fixed(_, fmt) => Err(err(format!("cannot negate unsigned {}", fmt.name()), line)),
                        Value::Float16(f) => Ok(Value::Float16(-f)),
                        Value::Float32(f) => Ok(Value::Float32(-f)),
                        Value::Object(ref inner_rc) => {
                            let type_name = inner_rc.borrow().type_name.clone();
                            if self.has_method(&type_name, "neg") {
                                let mut out_self = None;
                                self.call_method(val.clone(), "neg", vec![], line, &mut out_self)
                            } else {
                                Err(err(format!("cannot negate {}", val.type_name()), line))
                            }
                        }
                        other => Err(err(format!("cannot negate {}", other.type_name()), line)),
                    },
                    UnaryOp::Not => {
                        let b = self.expect_bool(val, line)?;
                        Ok(Value::Bool(!b))
                    }
                    UnaryOp::BitNot => match val {
                        Value::Int(n)  => Ok(Value::Int(!n)),
                        Value::Uint(n) => Ok(Value::Uint(!n)),
                        other => Err(err(format!("cannot bitwise-not {}", other.type_name()), line)),
                    },
                }
            }

            ExprKind::Assign(target, value) => {
                // Simultaneous multi-target: `a, b = b, a` — evaluate all RHS first.
                if let ExprKind::Tuple(targets) = &target.kind {
                    let rhs_vals: Vec<Value> = if let ExprKind::Tuple(rhs_list) = &value.kind {
                        rhs_list.iter().map(|e| self.eval_expr(e, Rc::clone(&env))).collect::<Result<_, _>>()?
                    } else {
                        let v = self.eval_expr(value, Rc::clone(&env))?;
                        match v { Value::Tuple(vs) => vs, single => vec![single] }
                    };
                    for (t, v) in targets.iter().zip(rhs_vals) {
                        self.assign(t, v, Rc::clone(&env), line)?;
                    }
                    return Ok(Value::Nil);
                }
                // Guard: prevent `=` on a lazy binding — use `?=` instead.
                if let ExprKind::Var(name) = &target.kind {
                    if env.borrow().is_lazy(name) {
                        return Err(err(
                            format!("cannot use '=' on lazy binding '{}', use '?=' to initialize it", name),
                            line,
                        ));
                    }
                }
                let mut val = self.eval_expr(value, Rc::clone(&env))?;
                // `g = 1.5` on a fixed-point variable: an untyped literal takes its format.
                if let ExprKind::Var(name) = &target.kind {
                    if matches!(val, Value::Int(_) | Value::Float64(_)) {
                        let dt = env.borrow().get_declared_type(name);
                        if let Some(ty) = dt {
                            let ty = self.resolve_type(&ty);
                            if let Type::Fixed(fmt) = super::strip_qualifiers(ty.without_mut()) {
                                if !is_untyped_numeric_literal(value) {
                                    return Err(err(format!(
                                        "cannot assign {} to '{name}': expected {}; convert explicitly with `as {}`",
                                        val.type_name(), fmt.name(), fmt.name()), line));
                                }
                                val = Self::coerce_to_type(val, &ty);
                            }
                        }
                    }
                }
                // Implicit-self field write (`kept = p` in a method) stores by value like `self.kept = p`.
                let implicit_self_field = matches!(&target.kind, ExprKind::Var(n) if env.borrow().resolves_to_self_field(n));
                if implicit_self_field || matches!(target.kind, ExprKind::Index(..) | ExprKind::Field(..))
                    || matches!(value.kind, ExprKind::Field(..))
                {
                    val = self.stored_copy(value, val, &env);
                }
                // The write-back of a host tensor destination field (`desugar_tensor_fields`)
                // stores the call's result into the field's content, so a `mut` field accepts it.
                if matches!(target.kind, ExprKind::Field(..))
                    && matches!(&value.kind, ExprKind::Var(n) if n.starts_with(crate::desugar_tensor_fields::ALIAS_PREFIX))
                {
                    self.in_content_writeback = true;
                }
                let prev_nonliteral = std::mem::replace(&mut self.assign_rhs_nonliteral, !is_untyped_numeric_literal(value));
                let assigned = self.assign(target, val.clone(), Rc::clone(&env), line);
                self.assign_rhs_nonliteral = prev_nonliteral;
                assigned?;
                Ok(val)
            }

            // `w ?= expr` — write-once / nil-coalescing assign.
            // For lazy vars: initialize if not yet set; subsequent calls are no-ops.
            // For optional vars: assign if currently nil.
            ExprKind::QuestionAssign(target, rhs) => {
                // If target is a lazy var: initialize it once (regardless of current value).
                if let ExprKind::Var(name) = &target.kind {
                    if env.borrow().is_lazy(name) {
                        let val = self.eval_expr(rhs, Rc::clone(&env))?;
                        env.borrow_mut().set(name, val.clone())
                            .map_err(|_| err(format!("lazy binding '{}' has already been initialized", name), line))?;
                        return Ok(val);
                    }
                }
                // For non-lazy: null-coalescing — assign rhs only if current value is Nil.
                let current = self.eval_expr(target, Rc::clone(&env))?;
                if matches!(current, Value::Nil) {
                    let val = self.eval_expr(rhs, Rc::clone(&env))?;
                    self.assign(target, val.clone(), Rc::clone(&env), line)?;
                    Ok(val)
                } else {
                    Ok(current)
                }
            }

            ExprKind::Field(obj_expr, field) => {
                // `fixed16_16.epsilon` / `.min` / `.max`
                if let ExprKind::Var(type_name) = &obj_expr.kind {
                    if let Some(fmt) = crate::fixed::FixedFmt::from_name(type_name) {
                        return Self::fixed_constant(&fmt, field)
                            .ok_or_else(|| err(format!("{} has no member '{}'", fmt.name(), field), line));
                    }
                }
                // Type-level access: `Counter.MAX` or `Counter.count`
                if let ExprKind::Var(type_name) = &obj_expr.kind {
                    if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                        let is_struct = self.global.borrow().get(type_name)
                            .map(|v| matches!(v, Value::Struct { .. }))
                            .unwrap_or(false);
                        if is_struct {
                            let key = format!("{}::{}", type_name, field);
                            if let Some(val) = self.type_var_store.get(&key).cloned() {
                                return Ok(val);
                            }
                            return Err(err(
                                format!("'{}' has no type var or type let '{}'", type_name, field),
                                line,
                            ));
                        }
                    }
                }
                let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
                if let Value::Object(o) = &obj {
                    let ty = o.borrow().type_name.clone();
                    if ty == crate::interpreter::ecs::ECS_NS_TYPE {
                        match field.as_str() {
                            "time" => if let Some(t) = self.ecs.resources.get("Time") { return Ok(t.clone()); }
                            "input" => if let Some(inp) = self.ecs.resources.get("ButtonInput") { return Ok(inp.clone()); }
                            "commands" => return Ok(make_object(crate::interpreter::ecs::ECS_COMMANDS_TYPE.to_string(), Vec::new())),
                            "resource" => return Ok(make_object(crate::interpreter::ecs::ECS_RESOURCE_NS_TYPE.to_string(), Vec::new())),
                            "entity" => {
                                if let Some((id, _)) = self.ecs.current_entity {
                                    return Ok(self.ecs.make_entity_value(id.max(0) as usize));
                                }
                            }
                            _ => {}
                        }
                    } else if ty == crate::interpreter::ecs::ECS_RESOURCE_NS_TYPE {
                        if let Some(res) = self.ecs.resources.get(field) {
                            return Ok(res.clone());
                        }
                    } else if ty == "Transform" && matches!(field.as_str(), "x" | "y" | "z") {
                        let trans = o.borrow().fields.iter().find(|(k, _)| k == "translation").map(|(_, v)| v.clone());
                        if let Some(tval) = trans {
                            return self.get_field(tval, field, line);
                        }
                    }
                }
                self.get_field(obj, field, line)
            }

            ExprKind::Index(obj_expr, idx_expr) => self.eval_expr_index(obj_expr, idx_expr, env, line),

            ExprKind::Call(callee_expr, args) => {
                self.copy_var_args = match &callee_expr.kind {
                    ExprKind::Var(n) => matches!(self.global.borrow().get(n), Some(Value::Struct { .. })),
                    _ => false,
                };
                let res = self.eval_expr_call(callee_expr, args, Rc::clone(&env), line);
                self.copy_var_args = false;
                res
            }

            ExprKind::MethodCall(obj_expr, method, args)
                if matches!(&obj_expr.kind, ExprKind::Var(n) if n == "mem")
                    && matches!(method.as_str(), "swap" | "replace" | "take")
                    && env.borrow().get("mem").is_none() =>
            {
                // Emulated `std::mem::{swap, replace, take}`: arguments are places.
                let want = if method == "swap" || method == "replace" { 2 } else { 1 };
                if args.len() != want {
                    return Err(err(format!("mem.{} expects {} argument(s)", method, want), line));
                }
                let a = self.eval_expr(&args[0].value, Rc::clone(&env))?;
                match method.as_str() {
                    "swap" => {
                        let b = self.eval_expr(&args[1].value, Rc::clone(&env))?;
                        self.assign_content(&args[0].value, b, Rc::clone(&env), line)?;
                        self.assign_content(&args[1].value, a, Rc::clone(&env), line)?;
                        Ok(Value::Void)
                    }
                    "replace" => {
                        let new = self.eval_expr(&args[1].value, Rc::clone(&env))?;
                        self.assign_content(&args[0].value, new, Rc::clone(&env), line)?;
                        Ok(a)
                    }
                    _ => {
                        let d = match &a {
                            Value::Str(_) => Value::Str(String::new()),
                            Value::Array(_) => Value::Array(Vec::new().into()),
                            Value::ByteArray(_) => Value::ByteArray(Vec::new().into()),
                            Value::IntArray(_) => Value::IntArray(Vec::new().into()),
                            Value::FloatArray(_) => Value::FloatArray(Vec::new().into()),
                            Value::Dict(_) => Value::Dict(vec![]),
                            Value::Set(_) => Value::Set(vec![]),
                            Value::Bool(_) => Value::Bool(false),
                            Value::Int(_) => Value::Int(0),
                            Value::Uint(_) => Value::Uint(0),
                            Value::Float64(_) => Value::Float64(0.0),
                            Value::Nil => Value::Nil,
                            _ => return Err(err("mem.take: type has no default value", line)),
                        };
                        self.assign_content(&args[0].value, d, Rc::clone(&env), line)?;
                        Ok(a)
                    }
                }
            }
            ExprKind::MethodCall(obj_expr, method, args) => {
                // Storing a struct into a built-in collection stores a copy (book: "Move semantics").
                self.copy_var_args = matches!(method.as_str(), "push" | "insert" | "append" | "extend" | "add" | "put" | "set")
                    && Self::is_pure_path(obj_expr)
                    && matches!(self.eval_expr(obj_expr, Rc::clone(&env)), Ok(Value::Array(_) | Value::Dict(_) | Value::Set(_)));
                let res = self.eval_expr_method_call(obj_expr, method, args, Rc::clone(&env), line);
                self.copy_var_args = false;
                res
            }


            ExprKind::KernelLaunch { config, kernel } => {
                self.eval_kernel_launch(config, kernel, env)
            }

            ExprKind::TryElse(try_expr, default_expr) => {
                // Evaluate inner; if exception or Err(e), evaluate default.
                // Also handles `def Result` functions that return Ok(v)/Err(e) enum variants:
                //   Ok(v)  → unwrap to the inner value v
                //   Err(_) → evaluate default (nil for `try?`)
                match self.eval_expr(try_expr, Rc::clone(&env)) {
                    Ok(Value::EnumVariant { ref type_name, ref variant, ref fields })
                        if type_name == "Result" && variant == "Ok" =>
                    {
                        Ok(fields.first().cloned().unwrap_or(Value::Nil))
                    }
                    Ok(Value::EnumVariant { ref type_name, ref variant, .. })
                        if type_name == "Result" && variant == "Err" =>
                    {
                        self.eval_expr(default_expr, env)
                    }
                    Ok(v) => Ok(v),
                    Err(Signal::Exception(_)) => self.eval_expr(default_expr, env),
                    Err(other) => Err(other),
                }
            }

            ExprKind::TryElseBlock(try_stmts, else_stmts) => self.eval_expr_try_else_block(try_stmts, else_stmts, env),

            ExprKind::Else(expr, default) => {
                // `throws_call() else d`: an exception from the call also selects the default
                // (matches the transpiler's `.unwrap_or_else(|_| d)` on the call's `Result`).
                let val = match self.eval_expr(expr, Rc::clone(&env)) {
                    Err(Signal::Exception(_)) => return self.eval_expr(default, env),
                    other => other?,
                };
                match val {
                    Value::Nil => self.eval_expr(default, env),
                    other => Ok(other),
                }
            }

            ExprKind::OptionalField(obj_expr, field) => {
                let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
                match obj {
                    Value::Nil => Ok(Value::Nil),
                    other => self.get_field(other, field, line),
                }
            }

            ExprKind::OptionalMethodCall(obj_expr, method, args) =>
                self.eval_expr_optional_method_call(obj_expr, method, args, env, line),


            ExprKind::Array(elems) => {
                // `[TypeName]{}`: the typed-empty-array idiom. The parser splits it into `[T]`
                // + `{}`, so a one-element literal naming a struct/enum type is the empty
                // array, same as the transpiler's `Vec::<T>::new()`.
                if let [only] = elems.as_slice() {
                    if let ExprKind::Var(name) = &only.kind {
                        if matches!(env.borrow().get(name), Some(Value::Struct { .. } | Value::EnumNamespace { .. })) {
                            return Ok(Value::Array(Vec::new().into()));
                        }
                    }
                }
                let mut vals = Vec::new();
                for e in elems {
                    let v = self.eval_expr(e, Rc::clone(&env))?;
                    vals.push(self.field_read_copy(e, v, &env));
                }
                // Untyped numeric literals adopt the width of the array's typed
                // float elements (`[a, 2.0, 0.5]` with `float32 a`), same rule as
                // binary operators (`coerce_float_literal_pair`).
                let typed_width = vals.iter().zip(elems).find_map(|(v, e)| match v {
                    Value::Float16(_) | Value::Float32(_) if !is_untyped_numeric_literal(e) => Some(v.clone()),
                    _ => None,
                });
                if let Some(proto) = typed_width {
                    for (v, e) in vals.iter_mut().zip(elems) {
                        if !is_untyped_numeric_literal(e) { continue; }
                        let f = match v { Value::Float64(f) => *f, Value::Int(n) => *n as f64, _ => continue };
                        *v = match proto {
                            Value::Float16(_) => Value::Float16(half::f16::from_f32(f as f32)),
                            _ => Value::Float32(f as f32),
                        };
                    }
                }
                Ok(Value::Array(vals.into()))
            }

            ExprKind::ArrayFill { value, count } => {
                let cv = self.eval_expr(count, Rc::clone(&env))?;
                let n = match cv { Value::Int(n) => n.max(0) as usize, Value::Uint(n) => n as usize, _ => return Err(Signal::Error(RuntimeError { message: "array count must be int".into(), line: expr.line, col: 0, len: 0, file: None })) };
                check_alloc_count(n, expr.line)?;
                let v = self.eval_expr(value, Rc::clone(&env))?;
                Ok(Value::Array(vec![v; n].into()))
            }

            ExprKind::ArrayAlloc { count } => {
                let cv = self.eval_expr(count, Rc::clone(&env))?;
                let n = match cv { Value::Int(n) => n.max(0) as usize, Value::Uint(n) => n as usize, _ => return Err(Signal::Error(RuntimeError { message: "array count must be int".into(), line: expr.line, col: 0, len: 0, file: None })) };
                check_alloc_count(n, expr.line)?;
                Ok(Value::Array(vec![Value::Int(0); n].into()))
            }

            ExprKind::ArrayComp { expr, var, count } => {
                let cv = self.eval_expr(count, Rc::clone(&env))?;
                let n = match cv { Value::Int(n) => n.max(0) as usize, Value::Uint(n) => n as usize, _ => return Err(Signal::Error(RuntimeError { message: "array count must be int".into(), line: expr.line, col: 0, len: 0, file: None })) };
                check_alloc_count(n, expr.line)?;
                let mut vals = Vec::with_capacity(n);
                for i in 0..n {
                    let inner = Env::child(Rc::clone(&env));
                    inner.borrow_mut().define(var, Value::Int(i as i64));
                    vals.push(self.eval_expr(expr, Rc::clone(&inner))?);
                }
                Ok(Value::Array(vals.into()))
            }

            ExprKind::ArrayCompIter { expr, var, iter } => {
                let col = self.eval_expr(iter, Rc::clone(&env))?;
                let elems: Vec<Value> = match col {
                    Value::Array(v) => Rc::try_unwrap(v).unwrap_or_else(|rc| (*rc).clone()),
                    other => Value::as_value_vec(&other)
                        .ok_or_else(|| Signal::Error(RuntimeError { message: "array comprehension source must be an array".into(), line: expr.line, col: 0, len: 0, file: None }))?,
                };
                let mut vals = Vec::with_capacity(elems.len());
                for item in elems {
                    let inner = Env::child(Rc::clone(&env));
                    inner.borrow_mut().define(var, item);
                    vals.push(self.eval_expr(expr, Rc::clone(&inner))?);
                }
                Ok(Value::Array(vals.into()))
            }

            // Labeled multi-dim array nodes are lowered away before evaluation ever
            // sees them: `desugar_labeled_array` rewrites LabeledIndex/RelabelCast to
            // plain Index/passthrough and LabeledArrayComp to ArrayAlloc + nested for
            // loops for CPU-side code; `lower_labeled_array_methods` (eval_gpu.rs)
            // does the fixed-shape kernel-field equivalent. Reaching one of these here
            // means a desugar/lowering pass was skipped — an internal compiler bug,
            // not a user-facing error. See docs/array-multidim-proposal.md.
            ExprKind::LabeledIndex(obj_expr, args) => {
                let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
                if let Value::Object(ref inner_rc) = obj {
                    let type_name = inner_rc.borrow().type_name.clone();
                    let has_get = {
                        let g = self.global.borrow();
                        if let Some(Value::Struct { ref decl, .. }) = g.get(&type_name) {
                            decl.methods.iter().any(|m| m.name == "get")
                        } else {
                            false
                        }
                    };
                    if has_get {
                        let arg_vals = self.eval_args(args, Rc::clone(&env))?;
                        let mut out_self = None;
                        return self.call_method(obj, "get", arg_vals, expr.line, &mut out_self);
                    }
                    return Err(err_span(format!("cannot index into {}: method 'get' is not defined", type_name), expr.line, expr.col, expr.len));
                }
                Err(err("internal error: labeled multi-dim array expression reached the evaluator without being desugared first", expr.line))
            }
            ExprKind::LabeledArrayComp { .. } | ExprKind::RelabelCast(..) => {
                Err(err("internal error: labeled multi-dim array expression reached the evaluator without being desugared first", expr.line))
            }

            // Trailing array-block sugar (`Column:` / `Column(...):` — see
            // docs/book.md, "Trailing array-block sugar") is resolved and
            // rewritten away by `desugar_array_block` right after parsing,
            // before the evaluator ever runs — see `ExprKind::TrailingArrayBlock`'s
            // own doc comment. Reaching one here means that pass was skipped,
            // an internal compiler bug, not a user-facing error.
            ExprKind::TrailingArrayBlock { .. } => {
                Err(err("internal error: trailing array-block sugar reached the evaluator without being desugared first", expr.line))
            }

            ExprKind::Tuple(elems) => {
                let mut vals = Vec::new();
                for e in elems {
                    let v = self.eval_expr(e, Rc::clone(&env))?;
                    vals.push(self.field_read_copy(e, v, &env));
                }
                Ok(Value::Tuple(vals))
            }

            ExprKind::Dict(pairs) => {
                let mut result = Vec::new();
                for (k, v) in pairs {
                    let kv = self.eval_expr(k, Rc::clone(&env))?;
                    let vv = self.eval_expr(v, Rc::clone(&env))?;
                    let vv = self.field_read_copy(v, vv, &env);
                    result.push((kv, vv));
                }
                // Untyped numeric literal values adopt the width of the dict's typed
                // float values (`{"a" = x, "b" = 2.0}` with `float32 x`), same rule as
                // the array literal above.
                let typed_width = result.iter().zip(pairs).find_map(|((_, v), (_, e))| match v {
                    Value::Float16(_) | Value::Float32(_) if !is_untyped_numeric_literal(e) => Some(v.clone()),
                    _ => None,
                });
                if let Some(proto) = typed_width {
                    for ((_, v), (_, e)) in result.iter_mut().zip(pairs) {
                        if !is_untyped_numeric_literal(e) { continue; }
                        let f = match v { Value::Float64(f) => *f, Value::Int(n) => *n as f64, _ => continue };
                        *v = match proto {
                            Value::Float16(_) => Value::Float16(half::f16::from_f32(f as f32)),
                            _ => Value::Float32(f as f32),
                        };
                    }
                }
                Ok(Value::Dict(result))
            }

            ExprKind::Set(elems) => {
                let mut vals: Vec<Value> = Vec::new();
                for e in elems {
                    let v = self.eval_expr(e, Rc::clone(&env))?;
                    if !vals.iter().any(|x| Value::key_eq(x, &v)) {
                        vals.push(v);
                    }
                }
                Ok(Value::Set(vals))
            }

            ExprKind::DotIdent(name) => {
                // Enum shorthand: .Red — search global scope for an enum with this variant
                let global = self.global.borrow();
                let mut found: Option<Value> = None;
                let mut ambiguous = false;
                for val in global.vars.values() {
                    if let Value::EnumNamespace { variants, .. } = val {
                        if let Some(variant_val) = variants.get(name.as_str()) {
                            if found.is_some() {
                                ambiguous = true;
                                break;
                            }
                            found = Some(variant_val.clone());
                        }
                    }
                }
                drop(global);
                if ambiguous {
                    return Err(err(
                        format!("ambiguous dot-prefix '.{}': multiple enums define this variant; use EnumName.{} instead", name, name),
                        line,
                    ));
                }
                if let Some(v) = found {
                    return Ok(v);
                }
                // Fallback: return as a string marker (old behavior for compatibility)
                Ok(Value::Str(format!(".{}", name)))
            }

            ExprKind::Range { start, end, inclusive } => {
                let s = self.eval_expr(start, Rc::clone(&env))?;
                let e = self.eval_expr(end, Rc::clone(&env))?;
                // Accept any integer-kind bound (Int/Uint/fixed-width), not just a bare
                // `Value::Int` on both sides — `for i in 0..<count:` where `count` is a
                // `uint` parameter (a very ordinary length/count value) used to be
                // rejected outright here even though both sides are plainly integers;
                // `expect_int` already normalizes every integer Value variant to i64
                // and is the same widening every other numeric builtin here uses.
                let s_name = s.type_name();
                let e_name = e.type_name();
                match (self.expect_int(s, line), self.expect_int(e, line)) {
                    (Ok(a), Ok(b)) => Ok(Value::Range { start: a, end: b, inclusive: *inclusive }),
                    _ => Err(err(format!("range requires Int bounds, got {} and {}", s_name, e_name), line)),
                }
            }

            ExprKind::Cast(expr, ty) => {
                let val = self.eval_expr(expr, Rc::clone(&env))?;
                // `0.1 as fixed16_16`: an untyped literal is the decimal the author
                // wrote, so it rounds to nearest like a contextual literal (runtime
                // conversions truncate — docs/fixed-point-types.md, Mixing and casts).
                if is_untyped_numeric_literal(expr) {
                    let resolved = self.resolve_type(ty);
                    if let Type::Fixed(fmt) = super::strip_qualifiers(&resolved) {
                        let raw = match &val {
                            Value::Int(n) => fmt.from_int(*n as i128),
                            Value::Float64(f) => super::exec::fixed_from_f64_literal(*f, fmt),
                            _ => None,
                        };
                        return raw.map(|r| Value::Fixed(r, *fmt))
                            .ok_or_else(|| err_span(format!("literal out of range for {}", fmt.name()), line, expr.col, expr.len));
                    }
                }
                self.cast_value(val, ty, line)
            }

            ExprKind::Closure(params, _ret_ty, body, _throws, _task) => {
                Ok(Value::Closure {
                    params: params.clone(),
                    body: body.clone(),
                    captured: env,
                })
            }

            ExprKind::If(if_stmt) => {
                // If as expression — execute and return last value or Nil
                // We capture the return via the statement executor
                let child = Env::child(Rc::clone(&env));
                // Run if as stmt but capture result
                let val = self.eval_if_expr(if_stmt, child)?;
                Ok(val)
            }

            ExprKind::Match(match_stmt) => {
                self.eval_match_expr(match_stmt, env)
            }

            ExprKind::Block(stmts) => {
                let child = Env::child(Rc::clone(&env));
                self.eval_block_as_expr(stmts, child)
            }

            ExprKind::Do(stmts) => {
                // `do:` — own scope + own defer frame; last expression is the value.
                // `defer` statements within the block run when the block exits (not the function).
                // `return`/`break`/`continue` propagate outward normally.
                let child = Env::child(Rc::clone(&env));
                self.defer_stack.push(Vec::new());
                // Execute all but the last statement first.
                let pre = self.exec_all_but_last(stmts, Rc::clone(&child));
                // Evaluate the tail first (may register more defers).
                let val = match pre {
                    Ok(()) => {
                        if let Some(last) = stmts.last() {
                            self.eval_tail_stmt(last, Rc::clone(&child))
                        } else {
                            Ok(Value::Nil)
                        }
                    }
                    Err(other) => Err(other),
                };
                // Run deferred blocks in LIFO order AFTER the block body has finished.
                if let Some(frame) = self.defer_stack.pop() {
                    for deferred in frame.into_iter().rev() {
                        let _ = self.exec_block(&deferred, Rc::clone(&child));
                    }
                }
                val
            }

            ExprKind::Loop(loop_stmt) => {
                self.eval_loop(loop_stmt, env)
            }

            ExprKind::Task(inner) => {
                // Collect owned vars captured by this task so we can invalidate them after
                let owned_captures = Self::collect_owned_task_captures(inner, &env);
                Self::check_task_captures(inner, &env, line)?;
                let mut val = match self.eval_expr(inner, Rc::clone(&env)) {
                    Ok(v) => v,
                    // A `throws` task body that threw: the Future carries it to `.value`.
                    Err(Signal::Exception(exc)) => make_object(TASK_FAILURE.to_string(), vec![("exc".to_string(), exc)]),
                    Err(e) => return Err(e),
                };
                // Auto-invoke `def ()` when `task obj` and obj is a callable struct with no params.
                if matches!(&val, Value::Object(o) if o.borrow().type_name != TASK_FAILURE) {
                    let mut out_self = None;
                    val = self.call_method(val, "", vec![], line, &mut out_self)?;
                }
                // Invalidate owned captures — the task is now the sole owner
                for name in &owned_captures {
                    env.borrow_mut().invalidate(name);
                }
                Ok(Value::Future(Box::new(val)))
            }

            ExprKind::TaskWithTimeout(_dur, inner) => {
                // In the interpreter there is no real async runtime, so the timeout
                // is silently ignored — same as the existing `timeout()` stub.
                // The body is evaluated eagerly and wrapped in a Future.
                let owned_captures = Self::collect_owned_task_captures(inner, &env);
                Self::check_task_captures(inner, &env, line)?;
                let val = self.eval_expr(inner, Rc::clone(&env))?;
                for name in &owned_captures {
                    env.borrow_mut().invalidate(name);
                }
                Ok(Value::Future(Box::new(val)))
            }

            ExprKind::MacroCall { name, args } => {
                // Evaluate all arguments eagerly
                let mut arg_vals = Vec::new();
                for a in args {
                    arg_vals.push(self.eval_expr(a, Rc::clone(&env))?);
                }
                self.call_macro(name, arg_vals, line)
            }

            ExprKind::Pipe(lhs, method, args) => {
                let is_fn = matches!(
                    env.borrow().get(method),
                    Some(Value::Fn { .. } | Value::OverloadedFn { .. } | Value::Closure { .. } | Value::NativeFn { .. })
                );
                if is_fn {
                    let mut all_args = Vec::with_capacity(args.len() + 1);
                    all_args.push(Arg { label: None, value: (**lhs).clone(), spread: false, default_rest: false });
                    all_args.extend_from_slice(args);
                    let callee_expr = Expr { kind: ExprKind::Var(method.clone()), line, col: 0, len: 0 };
                    self.eval_expr_call(&callee_expr, &all_args, env, line)
                } else {
                    self.eval_expr_method_call(lhs, method, args, env, line)
                }
            }

            ExprKind::JoinAll(exprs) => {
                // In the interpreter, JoinAll evaluates futures sequentially (no real parallelism).
                let mut results = Vec::new();
                for e in exprs {
                    let v = self.eval_expr(e, Rc::clone(&env))?;
                    // Unwrap Future wrappers produced by `task expr`
                    let v = match v {
                        Value::Future(inner) => rethrow_task_failure(*inner)?,
                        other => other,
                    };
                    results.push(v);
                }
                Ok(Value::Tuple(results))
            }

            ExprKind::GenericCall(callee, type_args, args) => self.eval_expr_generic_call(callee, type_args, args, env, line),

            ExprKind::SliceRange { .. } => {
                Err(err("SliceRange cannot appear outside an index expression", line))
            }

            ExprKind::EcsFetch(f) => self.eval_ecs_fetch(f, env, line),

            ExprKind::Query(q) => self.eval_query_expr(q, env, line),
        }
    }

    pub(crate) fn eval_query_expr(&mut self, q: &QueryExpr, env: EnvRef, line: usize) -> Eval {
        let iterable_val = self.eval_expr(&q.iterable, Rc::clone(&env))?;
        let items = self.collect_iterable(iterable_val, line)?;
        let mut filtered_projected = Vec::new();

        for (idx, item) in items.into_iter().enumerate() {
            let child = Env::child(Rc::clone(&env));
            Self::bind_for_item(&q.vars, idx as i64, item, &child);

            if let Some(where_expr) = &q.where_clause {
                let cond_val = self.eval_expr(where_expr, Rc::clone(&child))?;
                if !self.expect_bool(cond_val, where_expr.line)? {
                    continue;
                }
            }

            let result_item = if let Some(proj) = &q.projection {
                self.eval_expr(proj, Rc::clone(&child))?
            } else if q.vars.len() == 1 {
                child.borrow().get(&q.vars[0]).unwrap_or(Value::Nil)
            } else {
                let tuple_items = q.vars.iter().map(|v| child.borrow().get(v).unwrap_or(Value::Nil)).collect();
                Value::Tuple(tuple_items)
            };

            filtered_projected.push(result_item);

            if matches!(q.kind, EcsFetchKind::First | EcsFetchKind::Any) {
                break;
            }
            if matches!(q.kind, EcsFetchKind::Single) && filtered_projected.len() > 1 {
                return Err(err("query single: expected at most one matching element, found multiple", line));
            }
        }

        match q.kind {
            EcsFetchKind::All => Ok(Value::Array(filtered_projected.into())),
            EcsFetchKind::First | EcsFetchKind::Any => {
                if let Some(first) = filtered_projected.into_iter().next() {
                    Ok(first)
                } else if q.is_optional {
                    Ok(Value::Nil)
                } else {
                    let name = match q.kind {
                        EcsFetchKind::First => "query first",
                        _ => "query any",
                    };
                    Err(err(format!("{}: matching element not found", name), line))
                }
            }
            EcsFetchKind::Single => {
                if filtered_projected.len() == 1 {
                    Ok(filtered_projected.swap_remove(0))
                } else if filtered_projected.is_empty() {
                    if q.is_optional {
                        Ok(Value::Nil)
                    } else {
                        Err(err("query single: no matching element found", line))
                    }
                } else {
                    Err(err("query single: expected at most one matching element, found multiple", line))
                }
            }
        }
    }

    pub(crate) fn eval_if_expr(&mut self, s: &IfStmt, env: EnvRef) -> Eval {
        for (cond, body) in &s.branches {
            let val = self.eval_expr(cond, Rc::clone(&env))?;
            let b = self.expect_bool(val, cond.line)?;
            if b {
                let child = Env::child(Rc::clone(&env));
                return self.eval_block_as_expr(body, child);
            }
        }
        if let Some(else_body) = &s.else_body {
            let child = Env::child(Rc::clone(&env));
            return self.eval_block_as_expr(else_body, child);
        }
        Ok(Value::Nil)
    }

    /// `if let x = expr: A else: B` evaluated as a value-producing expression.
    /// Mirrors `exec_if_let` (src/interpreter/exec.rs) but evaluates each
    /// chosen branch's body with `eval_block_as_expr` instead of `exec_block`,
    /// so the branch's tail expression becomes the `if let`'s value — exactly
    /// like `eval_if_expr` already does for a plain `if`/`else`.
    ///
    /// Before this, `if let` had no expression-producing form at all: only
    /// `eval_tail_stmt`/`eval_block_as_expr`'s "is this the tail statement?"
    /// dispatch handled `Stmt::If`/`Stmt::Match` specially, never
    /// `Stmt::IfLet` — which silently fell through to plain `exec_stmt`
    /// (`exec_if_let`, which returns `()`, not a value). That produced two
    /// symptoms: as the literal top-level tail statement of a function, the
    /// `then`/`else`
    /// bodies were run via ordinary `exec_stmt`, so a bare-call tail
    /// expression (e.g. `Foo(v = 2)`) tripped the unrelated "return value
    /// discarded" must-use check; nested one level deeper (inside another
    /// `if`'s body, a `match` arm, etc.), the surrounding
    /// `eval_block_as_expr` block just kept its already-initialized `last =
    /// Value::Nil` regardless of which branch actually ran, silently
    /// discarding the real result.
    pub(crate) fn eval_if_let_expr(&mut self, s: &IfLetStmt, env: EnvRef) -> Eval {
        let child = Env::child(Rc::clone(&env));
        if self.eval_cond_clauses(&s.clauses, &child)? {
            return self.eval_block_as_expr(&s.then_body, child);
        }
        for branch in &s.elif_branches {
            let elif_child = Env::child(Rc::clone(&env));
            if self.eval_cond_clauses(&branch.clauses, &elif_child)? {
                return self.eval_block_as_expr(&branch.body, elif_child);
            }
        }
        if let Some(else_body) = &s.else_body {
            let else_child = Env::child(Rc::clone(&env));
            return self.eval_block_as_expr(else_body, else_child);
        }
        Ok(Value::Nil)
    }

    pub(crate) fn eval_match_expr(&mut self, s: &MatchStmt, env: EnvRef) -> Eval {
        let subject = self.eval_expr(&s.subject, Rc::clone(&env))?;
        'arms: for arm in &s.arms {
            for pattern in &arm.patterns {
                let mut bindings = HashMap::new();
                let mut mut_names = std::collections::HashSet::new();
                if self.match_pattern(pattern, &subject, &mut bindings, &mut mut_names) {
                    let child = Env::child(Rc::clone(&env));
                    for (k, v) in bindings {
                        child.borrow_mut().define(&k, v);
                        if mut_names.contains(&k) {
                            child.borrow_mut().mark_content_mutable(&k);
                        }
                    }
                    // Evaluate optional guard in the child env (bindings already in scope)
                    if let Some(guard_expr) = &arm.guard {
                        let guard_val = self.eval_expr(guard_expr, Rc::clone(&child))?;
                        if !self.expect_bool(guard_val, guard_expr.line)? {
                            continue 'arms;
                        }
                    }
                    return match &arm.body {
                        MatchBody::Expr(e) => self.eval_expr(e, child),
                        MatchBody::Block(stmts) => self.eval_block_as_expr(stmts, child),
                    };
                }
            }
        }
        Ok(Value::Nil)
    }

    pub(crate) fn eval_block_as_expr(&mut self, stmts: &[Stmt], env: EnvRef) -> Eval {
        let mut last = Value::Nil;
        for (i, stmt) in stmts.iter().enumerate() {
            if i == stmts.len() - 1 {
                // For the last statement, extract its value when possible so that
                // `if cond: a else b` and `match … { … }` work as tail expressions.
                match stmt {
                    Stmt::Expr(e) => {
                        let v = self.eval_expr(e, Rc::clone(&env))?;
                        // Assignments are side-effects; they should not become the implicit
                        // return value of a block/function body.
                        if !matches!(e.kind, ExprKind::Assign(..)) {
                            last = v;
                        }
                        continue;
                    }
                    Stmt::If(s) => {
                        return self.eval_if_expr(s, Rc::clone(&env));
                    }
                    Stmt::IfLet(s) => {
                        return self.eval_if_let_expr(s, Rc::clone(&env));
                    }
                    Stmt::Match(s) => {
                        return self.eval_match_expr(s, env);
                    }
                    _ => {}
                }
            }
            match self.exec_stmt(stmt, Rc::clone(&env)) {
                Ok(()) => {}
                Err(other) => return Err(other),
            }
        }
        Ok(last)
    }

    /// Evaluate a function/method/closure body as an expression. Unlike
    /// `eval_block_as_expr` (used for nested `if`/`match`/block values, where
    /// `return` must propagate to the enclosing function), this is a function
    /// boundary and absorbs `Signal::Return` into the body's value.
    pub(crate) fn eval_body_as_expr(&mut self, stmts: &[Stmt], env: EnvRef) -> Eval {
        match self.eval_block_as_expr(stmts, env) {
            Err(Signal::Return(v)) => Ok(v),
            other => other,
        }
    }

    /// Execute every statement in `stmts` except the very last one.
    /// Used when we need to run deferred blocks BEFORE the tail expression so that
    /// defers that mutate local variables are visible to the implicit return value.
    /// Any control-flow signal (Return, Break, Continue, error) propagates immediately.
    pub(crate) fn exec_all_but_last(&mut self, stmts: &[Stmt], env: EnvRef) -> Result<(), Signal> {
        let n = stmts.len().saturating_sub(1);
        for stmt in &stmts[..n] {
            self.exec_stmt(stmt, Rc::clone(&env))?;
        }
        Ok(())
    }

    /// Evaluate the last statement of a function / block body as a tail expression.
    /// Mirrors the special-case logic inside `eval_block_as_expr` for the final stmt.
    pub(crate) fn eval_tail_stmt(&mut self, stmt: &Stmt, env: EnvRef) -> Eval {
        match stmt {
            Stmt::Expr(e) => {
                let v = self.eval_expr(e, Rc::clone(&env))?;
                if matches!(e.kind, ExprKind::Assign(..)) {
                    Ok(Value::Nil)
                } else {
                    Ok(self.returned_copy(e, v, &env))
                }
            }
            Stmt::If(s)    => self.eval_if_expr(s, env),
            Stmt::IfLet(s) => self.eval_if_let_expr(s, env),
            Stmt::Match(s) => self.eval_match_expr(s, env),
            _ => {
                self.exec_stmt(stmt, Rc::clone(&env))?;
                Ok(Value::Nil)
            }
        }
    }

    /// Like `eval_block_as_expr` but transparent to control-flow signals.
    /// Used for `do:` blocks: `return`/`break`/`continue` propagate to the
    /// enclosing function/loop rather than being captured by the block itself.
    pub(crate) fn eval_binop(&mut self, op: &BinOp, lhs: &Expr, rhs: &Expr, env: EnvRef, line: usize, col: usize) -> Eval {
        let (lcol, llen) = (lhs.col, lhs.len);
        let (rcol, rlen) = (rhs.col, rhs.len);
        // Short-circuit for And/Or
        if *op == BinOp::And {
            let l = self.eval_expr(lhs, Rc::clone(&env))?;
            let b = self.expect_bool(l, line)?;
            if !b { return Ok(Value::Bool(false)); }
            let r = self.eval_expr(rhs, env)?;
            let b2 = self.expect_bool(r, line)?;
            return Ok(Value::Bool(b2));
        }
        if *op == BinOp::Or {
            let l = self.eval_expr(lhs, Rc::clone(&env))?;
            let b = self.expect_bool(l, line)?;
            if b { return Ok(Value::Bool(true)); }
            let r = self.eval_expr(rhs, env)?;
            let b2 = self.expect_bool(r, line)?;
            return Ok(Value::Bool(b2));
        }

        let l = self.eval_expr(lhs, Rc::clone(&env))?;
        let r = self.eval_expr(rhs, env)?;
        let (l, r) = coerce_float_literal_pair(l, r, lhs, rhs);
        let (l, r) = coerce_fixed_literal_pair(l, r, lhs, rhs, line, lcol, llen, rcol, rlen)?;
        if let Some(res) = eval_fixed_arith(op, &l, &r, line, rcol, rlen) {
            return res;
        }
        if matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr)
            && (matches!(l, Value::Fixed(..)) || matches!(r, Value::Fixed(..)))
        {
            return Err(err_span("bitwise operators are not defined on fixed-point; use `.raw`", line, lcol, llen));
        }
        let (l, r) = if self.kernel_thread { narrow_mixed_floats(l, r) } else { (l, r) };

        match op {
            // Each arithmetic/bitwise op is dispatched to its own method rather than inlined
            // here — with 12 numeric kinds, a single function holding all ten ops' match arms
            // inline gave `eval_binop` a huge debug-mode stack frame (every arm's temporaries
            // count toward the frame regardless of which branch runs), which blew the stack on
            // deeply-recursive struct-method call chains. Splitting scopes each op's frame to
            // only when that op actually executes.
            BinOp::Add => self.eval_add(l, r, line, lcol, llen, rcol, rlen),
            BinOp::Sub => self.eval_sub(l, r, line, lcol, llen, rcol, rlen),
            BinOp::Mul => self.eval_mul(l, r, line, lcol, llen, rcol, rlen),
            BinOp::Div => self.eval_div(l, r, line, lcol, llen, rcol, rlen),
            BinOp::Rem => self.eval_rem(l, r, line, lcol, llen, rcol, rlen),
            BinOp::BitAnd => self.eval_bitand(l, r, line, lcol, llen, rcol, rlen),
            BinOp::BitOr => self.eval_bitor(l, r, line, lcol, llen, rcol, rlen),
            BinOp::BitXor => self.eval_bitxor(l, r, line, lcol, llen, rcol, rlen),
            BinOp::Shl => self.eval_shl(l, r, line, lcol, llen, rcol, rlen),
            BinOp::Shr => self.eval_shr(l, r, line, lcol, llen, rcol, rlen),
            BinOp::Eq => {
                if let Some(result) = self.try_operator_method(&l, "eq", r.clone(), line)? {
                    Ok(result)
                } else {
                    Ok(Value::Bool(Self::values_equal(&l, &r)))
                }
            }
            BinOp::RefEq => {
                // Reference equality — bypasses user-defined eq, always compares identity
                let result = match (&l, &r) {
                    (Value::Object(a), Value::Object(b)) => Rc::ptr_eq(a, b),
                    _ => Self::values_equal(&l, &r),   // primitives have value semantics, identity == equality
                };
                Ok(Value::Bool(result))
            }
            BinOp::NotEq => {
                if let Some(result) = self.try_operator_method(&l, "ne", r.clone(), line)? {
                    Ok(result)
                } else if let Some(eq_result) = self.try_operator_method(&l, "eq", r.clone(), line)? {
                    // Fall back to !eq if ne not defined
                    match eq_result {
                        Value::Bool(b) => Ok(Value::Bool(!b)),
                        other => Ok(Value::Bool(other != Value::Bool(true))),
                    }
                } else {
                    Ok(Value::Bool(!Self::values_equal(&l, &r)))
                }
            }
            BinOp::Lt => {
                if let Some(result) = self.try_operator_method(&l, "lt", r.clone(), line)? {
                    Ok(result)
                } else {
                    self.compare_values(l, r, |o| o == std::cmp::Ordering::Less, line, col)
                }
            }
            BinOp::Gt => {
                if let Some(result) = self.try_operator_method(&l, "gt", r.clone(), line)? {
                    Ok(result)
                } else {
                    self.compare_values(l, r, |o| o == std::cmp::Ordering::Greater, line, col)
                }
            }
            BinOp::LtEq => {
                if let Some(result) = self.try_operator_method(&l, "le", r.clone(), line)? {
                    Ok(result)
                } else {
                    self.compare_values(l, r, |o| o != std::cmp::Ordering::Greater, line, col)
                }
            }
            BinOp::GtEq => {
                if let Some(result) = self.try_operator_method(&l, "ge", r.clone(), line)? {
                    Ok(result)
                } else {
                    self.compare_values(l, r, |o| o != std::cmp::Ordering::Less, line, col)
                }
            }
            BinOp::And | BinOp::Or => unreachable!(),
            BinOp::Is => {
                // Case 1: `x is nil` — nil check
                if matches!(r, Value::Nil) {
                    return Ok(Value::Bool(matches!(l, Value::Nil)));
                }
                // Case 2: `x is TypeName` — type conformance check
                if let Value::Struct { ref decl, .. } = r {
                    let type_name = l.type_name();
                    // Direct type match
                    if type_name == decl.name { return Ok(Value::Bool(true)); }
                    // Trait conformance
                    let result = self.object_conforms_to_trait(&l.type_name(), &decl.name);
                    return Ok(Value::Bool(result));
                }
                if let Value::EnumNamespace { ref name, .. } = r {
                    return Ok(Value::Bool(l.type_name() == *name));
                }
                // Case 3: `a is b` — reference identity for Objects, value equality otherwise
                let result = match (&l, &r) {
                    (Value::Object(a), Value::Object(b)) => Rc::ptr_eq(a, b),
                    _ => l == r,
                };
                Ok(Value::Bool(result))
            }
            BinOp::IsNot => {
                // Negate `is` — inline the same logic then negate
                let is_result: bool = if matches!(r, Value::Nil) {
                    matches!(l, Value::Nil)
                } else if let Value::Struct { ref decl, .. } = r {
                    let type_name = l.type_name();
                    if type_name == decl.name {
                        true
                    } else {
                        self.object_conforms_to_trait(&l.type_name(), &decl.name)
                    }
                } else if let Value::EnumNamespace { ref name, .. } = r {
                    l.type_name() == *name
                } else {
                    match (&l, &r) {
                        (Value::Object(a), Value::Object(b)) => Rc::ptr_eq(a, b),
                        _ => l == r,
                    }
                };
                Ok(Value::Bool(!is_result))
            }
        }
    }

    // Each of the following ten methods holds one arithmetic/bitwise operator's full
    // match arms (see the doc comment on the `eval_binop` dispatch above for why these
    // are split into separate functions rather than inlined into one big match).

    #[allow(clippy::too_many_arguments)]
    fn eval_add(&mut self, l: Value, r: Value, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Eval {
        match (l, r) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_add(b))),
            (Value::Uint(a), Value::Uint(b)) => Ok(Value::Uint(a.wrapping_add(b))),
            (Value::Uint8(a), Value::Uint8(b)) => Ok(Value::Uint8(a.wrapping_add(b))),
            (Value::Uint(a), Value::Int(b)) => {
                if b < 0 { Err(err_span("cannot add negative Int to Uint", line, rcol, rlen)) }
                else { Ok(Value::Uint(a.wrapping_add(b as u64))) }
            }
            (Value::Int(a), Value::Uint(b)) => {
                if a < 0 { Err(err_span("cannot add negative Int to Uint", line, rcol, rlen)) }
                else { Ok(Value::Uint((a as u64).wrapping_add(b))) }
            }
            (Value::Uint8(a), Value::Uint(b)) => Ok(Value::Uint((a as u64).wrapping_add(b))),
            (Value::Uint(a), Value::Uint8(b)) => Ok(Value::Uint(a.wrapping_add(b as u64))),
            (Value::Int8(a), Value::Int8(b)) => Ok(Value::Int8(a.wrapping_add(b))),
            (Value::Int16(a), Value::Int16(b)) => Ok(Value::Int16(a.wrapping_add(b))),
            (Value::Int32(a), Value::Int32(b)) => Ok(Value::Int32(a.wrapping_add(b))),
            (Value::Int64(a), Value::Int64(b)) => Ok(Value::Int64(a.wrapping_add(b))),
            (Value::Int128(a), Value::Int128(b)) => Ok(Value::Int128(a.wrapping_add(b))),
            (Value::Uint16(a), Value::Uint16(b)) => Ok(Value::Uint16(a.wrapping_add(b))),
            (Value::Uint32(a), Value::Uint32(b)) => Ok(Value::Uint32(a.wrapping_add(b))),
            (Value::Uint64(a), Value::Uint64(b)) => Ok(Value::Uint64(a.wrapping_add(b))),
            (Value::Uint128(a), Value::Uint128(b)) => Ok(Value::Uint128(a.wrapping_add(b))),
            (Value::Float64(a), Value::Float64(b)) => Ok(Value::Float64(a + b)),
            (Value::Float16(a), Value::Float16(b)) => Ok(Value::Float16(a + b)),
            (Value::Int(a), Value::Float64(b)) => Ok(Value::Float64(a as f64 + b)),
            (Value::Float64(a), Value::Int(b)) => Ok(Value::Float64(a + b as f64)),
            (Value::Float32(a), Value::Float32(b)) => Ok(Value::Float32(a + b)),
            (Value::Int(a), Value::Float32(b)) => Ok(Value::Float32(a as f32 + b)),
            (Value::Float32(a), Value::Int(b)) => Ok(Value::Float32(a + b as f32)),
            (Value::Str(a), Value::Str(b)) => Ok(Value::Str(a + &b)),
            (Value::Array(a), Value::Array(b)) => {
                let mut new_vec = Rc::try_unwrap(a).unwrap_or_else(|rc| (*rc).clone());
                new_vec.extend(b.iter().cloned());
                Ok(Value::Array(new_vec.into()))
            }
            (Value::ByteArray(a), Value::ByteArray(b)) => {
                let mut new_vec = Rc::try_unwrap(a).unwrap_or_else(|rc| (*rc).clone());
                new_vec.extend(b.iter());
                Ok(Value::ByteArray(new_vec.into()))
            }
            (Value::IntArray(a), Value::IntArray(b)) => {
                let mut new_vec = Rc::try_unwrap(a).unwrap_or_else(|rc| (*rc).clone());
                new_vec.extend(b.iter());
                Ok(Value::IntArray(new_vec.into()))
            }
            (Value::FloatArray(a), Value::FloatArray(b)) => {
                let mut new_vec = Rc::try_unwrap(a).unwrap_or_else(|rc| (*rc).clone());
                new_vec.extend(b.iter());
                Ok(Value::FloatArray(new_vec.into()))
            }
            // Mixed packed/plain concatenation — a literal RHS (`args + [x]`) never goes
            // through `coerce_to_type`, so it stays a plain `Value::Array` even when `args`
            // is a packed `IntArray`/`FloatArray`; inflate whichever side is packed rather
            // than erroring on what is, element-type-wise, a perfectly ordinary `[T] + [T]`.
            (a @ (Value::Array(_) | Value::IntArray(_) | Value::FloatArray(_)),
             b @ (Value::Array(_) | Value::IntArray(_) | Value::FloatArray(_))) => {
                fn as_array_rc(v: Value) -> Rc<Vec<Value>> {
                    match v {
                        Value::Array(a) => a,
                        Value::IntArray(i) => match Value::inflate_int_array(&i) { Value::Array(a) => a, _ => unreachable!() },
                        Value::FloatArray(f) => match Value::inflate_float_array(&f) { Value::Array(a) => a, _ => unreachable!() },
                        _ => unreachable!(),
                    }
                }
                let av = as_array_rc(a);
                let bv = as_array_rc(b);
                let mut new_vec = Rc::try_unwrap(av).unwrap_or_else(|rc| (*rc).clone());
                new_vec.extend(bv.iter().cloned());
                Ok(Value::Array(new_vec.into()))
            }
            (a, b) => {
                if let Some(result) = eval_numeric_mixed(&a, &b, &BinOp::Add, line, rcol, rlen) {
                    return result;
                }
                // Try user-defined operator overload first (e.g. `Vec2 + Vec2`)
                if let Some(result) = self.try_operator_method(&a, "add", b.clone(), line)? {
                    return Ok(result);
                }
                // RustType / opaque Object arithmetic: Instant + Duration, etc.
                // These are stubs in the interpreter (no real time); return the left
                // operand so `let deadline = Instant.now() + dur` yields an opaque value
                // that timeout/wait stubs can ignore.
                if matches!(&a, Value::RustType { .. } | Value::Object { .. }) {
                    return Ok(a);
                }
                Err(err_span(format!("cannot add {} and {}", a.type_name(), b.type_name()), line, lcol, llen))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_sub(&mut self, l: Value, r: Value, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Eval {
        match (l, r) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_sub(b))),
            (Value::Uint(a), Value::Uint(b)) => {
                if b > a { Err(err_span("uint subtraction underflow", line, rcol, rlen)) }
                else { Ok(Value::Uint(a - b)) }
            }
            (Value::Uint8(a), Value::Uint8(b)) => {
                if b > a { Err(err_span("uint8 subtraction underflow", line, rcol, rlen)) }
                else { Ok(Value::Uint8(a - b)) }
            }
            (Value::Uint(a), Value::Int(b)) => {
                if b < 0 { Ok(Value::Uint(a.wrapping_add((-b) as u64))) }
                else if (b as u64) > a { Err(err_span("uint subtraction underflow", line, rcol, rlen)) }
                else { Ok(Value::Uint(a - b as u64)) }
            }
            (Value::Int(a), Value::Uint(b)) => Ok(Value::Int(a - b as i64)),
            (Value::Uint8(a), Value::Uint(b)) => {
                let au = a as u64;
                if b > au { Err(err_span("uint subtraction underflow", line, rcol, rlen)) }
                else { Ok(Value::Uint(au - b)) }
            }
            (Value::Uint(a), Value::Uint8(b)) => {
                let bu = b as u64;
                if bu > a { Err(err_span("uint subtraction underflow", line, rcol, rlen)) }
                else { Ok(Value::Uint(a - bu)) }
            }
            (Value::Int8(a), Value::Int8(b)) => Ok(Value::Int8(a.wrapping_sub(b))),
            (Value::Int16(a), Value::Int16(b)) => Ok(Value::Int16(a.wrapping_sub(b))),
            (Value::Int32(a), Value::Int32(b)) => Ok(Value::Int32(a.wrapping_sub(b))),
            (Value::Int64(a), Value::Int64(b)) => Ok(Value::Int64(a.wrapping_sub(b))),
            (Value::Int128(a), Value::Int128(b)) => Ok(Value::Int128(a.wrapping_sub(b))),
            (Value::Uint16(a), Value::Uint16(b)) => {
                if b > a { Err(err_span("uint16 subtraction underflow", line, rcol, rlen)) } else { Ok(Value::Uint16(a - b)) }
            }
            (Value::Uint32(a), Value::Uint32(b)) => {
                if b > a { Err(err_span("uint32 subtraction underflow", line, rcol, rlen)) } else { Ok(Value::Uint32(a - b)) }
            }
            (Value::Uint64(a), Value::Uint64(b)) => {
                if b > a { Err(err_span("uint64 subtraction underflow", line, rcol, rlen)) } else { Ok(Value::Uint64(a - b)) }
            }
            (Value::Uint128(a), Value::Uint128(b)) => {
                if b > a { Err(err_span("uint128 subtraction underflow", line, rcol, rlen)) } else { Ok(Value::Uint128(a - b)) }
            }
            (Value::Float64(a), Value::Float64(b)) => Ok(Value::Float64(a - b)),
            (Value::Float16(a), Value::Float16(b)) => Ok(Value::Float16(a - b)),
            (Value::Int(a), Value::Float64(b)) => Ok(Value::Float64(a as f64 - b)),
            (Value::Float64(a), Value::Int(b)) => Ok(Value::Float64(a - b as f64)),
            (Value::Float32(a), Value::Float32(b)) => Ok(Value::Float32(a - b)),
            (Value::Int(a), Value::Float32(b)) => Ok(Value::Float32(a as f32 - b)),
            (Value::Float32(a), Value::Int(b)) => Ok(Value::Float32(a - b as f32)),
            (a, b) => {
                if let Some(result) = eval_numeric_mixed(&a, &b, &BinOp::Sub, line, rcol, rlen) {
                    return result;
                }
                if let Some(result) = self.try_operator_method(&a, "sub", b.clone(), line)? {
                    Ok(result)
                } else {
                    Err(err_span(format!("cannot subtract {} and {}", a.type_name(), b.type_name()), line, lcol, llen))
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_mul(&mut self, l: Value, r: Value, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Eval {
        match (l, r) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_mul(b))),
            (Value::Uint(a), Value::Uint(b)) => Ok(Value::Uint(a.wrapping_mul(b))),
            (Value::Uint8(a), Value::Uint8(b)) => Ok(Value::Uint8(a.wrapping_mul(b))),
            (Value::Uint(a), Value::Int(b)) => {
                if b < 0 { Err(err_span("cannot multiply Uint by negative Int", line, rcol, rlen)) }
                else { Ok(Value::Uint(a.wrapping_mul(b as u64))) }
            }
            (Value::Int(a), Value::Uint(b)) => {
                if a < 0 { Err(err_span("cannot multiply Uint by negative Int", line, rcol, rlen)) }
                else { Ok(Value::Uint((a as u64).wrapping_mul(b))) }
            }
            (Value::Uint8(a), Value::Uint(b)) => Ok(Value::Uint((a as u64).wrapping_mul(b))),
            (Value::Uint(a), Value::Uint8(b)) => Ok(Value::Uint(a.wrapping_mul(b as u64))),
            (Value::Int8(a), Value::Int8(b)) => Ok(Value::Int8(a.wrapping_mul(b))),
            (Value::Int16(a), Value::Int16(b)) => Ok(Value::Int16(a.wrapping_mul(b))),
            (Value::Int32(a), Value::Int32(b)) => Ok(Value::Int32(a.wrapping_mul(b))),
            (Value::Int64(a), Value::Int64(b)) => Ok(Value::Int64(a.wrapping_mul(b))),
            (Value::Int128(a), Value::Int128(b)) => Ok(Value::Int128(a.wrapping_mul(b))),
            (Value::Uint16(a), Value::Uint16(b)) => Ok(Value::Uint16(a.wrapping_mul(b))),
            (Value::Uint32(a), Value::Uint32(b)) => Ok(Value::Uint32(a.wrapping_mul(b))),
            (Value::Uint64(a), Value::Uint64(b)) => Ok(Value::Uint64(a.wrapping_mul(b))),
            (Value::Uint128(a), Value::Uint128(b)) => Ok(Value::Uint128(a.wrapping_mul(b))),
            (Value::Float64(a), Value::Float64(b)) => Ok(Value::Float64(a * b)),
            (Value::Float16(a), Value::Float16(b)) => Ok(Value::Float16(a * b)),
            (Value::Int(a), Value::Float64(b)) => Ok(Value::Float64(a as f64 * b)),
            (Value::Float64(a), Value::Int(b)) => Ok(Value::Float64(a * b as f64)),
            (Value::Float32(a), Value::Float32(b)) => Ok(Value::Float32(a * b)),
            (Value::Int(a), Value::Float32(b)) => Ok(Value::Float32(a as f32 * b)),
            (Value::Float32(a), Value::Int(b)) => Ok(Value::Float32(a * b as f32)),
            (a, b) => {
                if let Some(result) = eval_numeric_mixed(&a, &b, &BinOp::Mul, line, rcol, rlen) {
                    return result;
                }
                if let Some(result) = self.try_operator_method(&a, "mul", b.clone(), line)? {
                    Ok(result)
                } else {
                    Err(err_span(format!("cannot multiply {} and {}", a.type_name(), b.type_name()), line, lcol, llen))
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_div(&mut self, l: Value, r: Value, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Eval {
        match (l, r) {
            (Value::Int(a), Value::Int(b)) => {
                Ok(Value::Int(a.checked_div(b).ok_or_else(|| {
                    if b == 0 {
                        err_span("division by zero", line, rcol, rlen)
                    } else {
                        err_span("integer overflow: division result cannot be represented", line, rcol, rlen)
                    }
                })?))
            }
            (Value::Uint(a), Value::Uint(b)) => {
                Ok(Value::Uint(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?))
            }
            (Value::Uint8(a), Value::Uint8(b)) => {
                Ok(Value::Uint8(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?))
            }
            (Value::Uint(a), Value::Int(b)) => {
                if b == 0 { Err(err_span("division by zero", line, rcol, rlen)) }
                else if b < 0 { Err(err_span("cannot divide Uint by negative Int", line, rcol, rlen)) }
                else { Ok(Value::Uint(a / b as u64)) }
            }
            (Value::Int(a), Value::Uint(b)) => {
                if b == 0 { Err(err_span("division by zero", line, rcol, rlen)) }
                else { Ok(Value::Int(a / b as i64)) }
            }
            (Value::Uint8(a), Value::Uint(b)) => {
                Ok(Value::Uint((a as u64).checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?))
            }
            (Value::Uint(a), Value::Uint8(b)) => {
                Ok(Value::Uint(a.checked_div(b as u64).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?))
            }
            (Value::Int8(a), Value::Int8(b)) => Ok(Value::Int8(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?)),
            (Value::Int16(a), Value::Int16(b)) => Ok(Value::Int16(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?)),
            (Value::Int32(a), Value::Int32(b)) => Ok(Value::Int32(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?)),
            (Value::Int64(a), Value::Int64(b)) => Ok(Value::Int64(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?)),
            (Value::Int128(a), Value::Int128(b)) => Ok(Value::Int128(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?)),
            (Value::Uint16(a), Value::Uint16(b)) => Ok(Value::Uint16(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?)),
            (Value::Uint32(a), Value::Uint32(b)) => Ok(Value::Uint32(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?)),
            (Value::Uint64(a), Value::Uint64(b)) => Ok(Value::Uint64(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?)),
            (Value::Uint128(a), Value::Uint128(b)) => Ok(Value::Uint128(a.checked_div(b).ok_or_else(|| err_span("division by zero", line, rcol, rlen))?)),
            (Value::Float64(a), Value::Float64(b)) => Ok(Value::Float64(a / b)),
            (Value::Float16(a), Value::Float16(b)) => Ok(Value::Float16(a / b)),
            (Value::Int(a), Value::Float64(b)) => Ok(Value::Float64(a as f64 / b)),
            (Value::Float64(a), Value::Int(b)) => Ok(Value::Float64(a / b as f64)),
            (Value::Float32(a), Value::Float32(b)) => Ok(Value::Float32(a / b)),
            (Value::Int(a), Value::Float32(b)) => Ok(Value::Float32(a as f32 / b)),
            (Value::Float32(a), Value::Int(b)) => Ok(Value::Float32(a / b as f32)),
            (a, b) => {
                if let Some(result) = eval_numeric_mixed(&a, &b, &BinOp::Div, line, rcol, rlen) {
                    return result;
                }
                if let Some(result) = self.try_operator_method(&a, "div", b.clone(), line)? {
                    Ok(result)
                } else {
                    Err(err_span(format!("cannot divide {} and {}", a.type_name(), b.type_name()), line, lcol, llen))
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_rem(&mut self, l: Value, r: Value, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Eval {
        match (l, r) {
            (Value::Int(a), Value::Int(b)) => {
                Ok(Value::Int(a.checked_rem(b).ok_or_else(|| checked_rem_err(b == 0, line, rcol, rlen))?))
            }
            (Value::Uint(a), Value::Uint(b)) => {
                if b == 0 { Err(err_span("remainder by zero", line, rcol, rlen)) } else { Ok(Value::Uint(a % b)) }
            }
            (Value::Uint8(a), Value::Uint8(b)) => {
                if b == 0 { Err(err_span("remainder by zero", line, rcol, rlen)) } else { Ok(Value::Uint8(a % b)) }
            }
            (Value::Uint(a), Value::Int(b)) => {
                if b == 0 { Err(err_span("remainder by zero", line, rcol, rlen)) }
                else if b < 0 { Err(err_span("cannot take remainder of Uint by negative Int", line, rcol, rlen)) }
                else { Ok(Value::Uint(a % b as u64)) }
            }
            (Value::Int(a), Value::Uint(b)) => {
                if b == 0 { Err(err_span("remainder by zero", line, rcol, rlen)) }
                else { Ok(Value::Int(a % b as i64)) }
            }
            (Value::Uint8(a), Value::Uint(b)) => {
                if b == 0 { Err(err_span("remainder by zero", line, rcol, rlen)) } else { Ok(Value::Uint((a as u64) % b)) }
            }
            (Value::Uint(a), Value::Uint8(b)) => {
                if b == 0 { Err(err_span("remainder by zero", line, rcol, rlen)) } else { Ok(Value::Uint(a % (b as u64))) }
            }
            (Value::Int8(a), Value::Int8(b)) => {
                Ok(Value::Int8(a.checked_rem(b).ok_or_else(|| checked_rem_err(b == 0, line, rcol, rlen))?))
            }
            (Value::Int16(a), Value::Int16(b)) => {
                Ok(Value::Int16(a.checked_rem(b).ok_or_else(|| checked_rem_err(b == 0, line, rcol, rlen))?))
            }
            (Value::Int32(a), Value::Int32(b)) => {
                Ok(Value::Int32(a.checked_rem(b).ok_or_else(|| checked_rem_err(b == 0, line, rcol, rlen))?))
            }
            (Value::Int64(a), Value::Int64(b)) => {
                Ok(Value::Int64(a.checked_rem(b).ok_or_else(|| checked_rem_err(b == 0, line, rcol, rlen))?))
            }
            (Value::Int128(a), Value::Int128(b)) => {
                Ok(Value::Int128(a.checked_rem(b).ok_or_else(|| checked_rem_err(b == 0, line, rcol, rlen))?))
            }
            (Value::Uint16(a), Value::Uint16(b)) => {
                if b == 0 { Err(err_span("remainder by zero", line, rcol, rlen)) } else { Ok(Value::Uint16(a % b)) }
            }
            (Value::Uint32(a), Value::Uint32(b)) => {
                if b == 0 { Err(err_span("remainder by zero", line, rcol, rlen)) } else { Ok(Value::Uint32(a % b)) }
            }
            (Value::Uint64(a), Value::Uint64(b)) => {
                if b == 0 { Err(err_span("remainder by zero", line, rcol, rlen)) } else { Ok(Value::Uint64(a % b)) }
            }
            (Value::Uint128(a), Value::Uint128(b)) => {
                if b == 0 { Err(err_span("remainder by zero", line, rcol, rlen)) } else { Ok(Value::Uint128(a % b)) }
            }
            (Value::Float64(a), Value::Float64(b)) => Ok(Value::Float64(a % b)),
            (Value::Float16(a), Value::Float16(b)) => Ok(Value::Float16(a % b)),
            (Value::Int(a),   Value::Float64(b)) => Ok(Value::Float64((a as f64) % b)),
            (Value::Float64(a), Value::Int(b))   => Ok(Value::Float64(a % (b as f64))),
            (Value::Float32(a), Value::Float32(b)) => Ok(Value::Float32(a % b)),
            (Value::Int(a),   Value::Float32(b)) => Ok(Value::Float32((a as f32) % b)),
            (Value::Float32(a), Value::Int(b))   => Ok(Value::Float32(a % (b as f32))),
            (a, b) => {
                if let Some(result) = eval_numeric_mixed(&a, &b, &BinOp::Rem, line, rcol, rlen) {
                    return result;
                }
                if let Some(result) = self.try_operator_method(&a, "rem", b.clone(), line)? {
                    Ok(result)
                } else {
                    Err(err_span(format!("cannot remainder {} and {}", a.type_name(), b.type_name()), line, lcol, llen))
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bitand(&mut self, l: Value, r: Value, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Eval {
        match (l, r) {
            (Value::Int(a),  Value::Int(b))  => Ok(Value::Int(a & b)),
            (Value::Uint(a), Value::Uint(b)) => Ok(Value::Uint(a & b)),
            (Value::Uint8(a), Value::Uint8(b)) => Ok(Value::Uint8(a & b)),
            (Value::Int8(a), Value::Int8(b)) => Ok(Value::Int8(a & b)),
            (Value::Int16(a), Value::Int16(b)) => Ok(Value::Int16(a & b)),
            (Value::Int32(a), Value::Int32(b)) => Ok(Value::Int32(a & b)),
            (Value::Int64(a), Value::Int64(b)) => Ok(Value::Int64(a & b)),
            (Value::Int128(a), Value::Int128(b)) => Ok(Value::Int128(a & b)),
            (Value::Uint16(a), Value::Uint16(b)) => Ok(Value::Uint16(a & b)),
            (Value::Uint32(a), Value::Uint32(b)) => Ok(Value::Uint32(a & b)),
            (Value::Uint64(a), Value::Uint64(b)) => Ok(Value::Uint64(a & b)),
            (Value::Uint128(a), Value::Uint128(b)) => Ok(Value::Uint128(a & b)),
            (Value::Uint(a), Value::Int(b))  => Ok(Value::Uint(a & b as u64)),
            (Value::Int(a),  Value::Uint(b)) => Ok(Value::Int(a & b as i64)),
            (a, b) => {
                if let Some(result) = eval_numeric_mixed(&a, &b, &BinOp::BitAnd, line, rcol, rlen) { return result; }
                Err(err_span(format!("cannot bitwise-and {} and {}", a.type_name(), b.type_name()), line, lcol, llen))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bitor(&mut self, l: Value, r: Value, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Eval {
        match (l, r) {
            (Value::Int(a),  Value::Int(b))  => Ok(Value::Int(a | b)),
            (Value::Uint(a), Value::Uint(b)) => Ok(Value::Uint(a | b)),
            (Value::Uint8(a), Value::Uint8(b)) => Ok(Value::Uint8(a | b)),
            (Value::Int8(a), Value::Int8(b)) => Ok(Value::Int8(a | b)),
            (Value::Int16(a), Value::Int16(b)) => Ok(Value::Int16(a | b)),
            (Value::Int32(a), Value::Int32(b)) => Ok(Value::Int32(a | b)),
            (Value::Int64(a), Value::Int64(b)) => Ok(Value::Int64(a | b)),
            (Value::Int128(a), Value::Int128(b)) => Ok(Value::Int128(a | b)),
            (Value::Uint16(a), Value::Uint16(b)) => Ok(Value::Uint16(a | b)),
            (Value::Uint32(a), Value::Uint32(b)) => Ok(Value::Uint32(a | b)),
            (Value::Uint64(a), Value::Uint64(b)) => Ok(Value::Uint64(a | b)),
            (Value::Uint128(a), Value::Uint128(b)) => Ok(Value::Uint128(a | b)),
            (Value::Uint(a), Value::Int(b))  => Ok(Value::Uint(a | b as u64)),
            (Value::Int(a),  Value::Uint(b)) => Ok(Value::Int(a | b as i64)),
            (a, b) => {
                if let Some(result) = eval_numeric_mixed(&a, &b, &BinOp::BitOr, line, rcol, rlen) { return result; }
                Err(err_span(format!("cannot bitwise-or {} and {}", a.type_name(), b.type_name()), line, lcol, llen))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bitxor(&mut self, l: Value, r: Value, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Eval {
        match (l, r) {
            (Value::Int(a),  Value::Int(b))  => Ok(Value::Int(a ^ b)),
            (Value::Uint(a), Value::Uint(b)) => Ok(Value::Uint(a ^ b)),
            (Value::Uint8(a), Value::Uint8(b)) => Ok(Value::Uint8(a ^ b)),
            (Value::Int8(a), Value::Int8(b)) => Ok(Value::Int8(a ^ b)),
            (Value::Int16(a), Value::Int16(b)) => Ok(Value::Int16(a ^ b)),
            (Value::Int32(a), Value::Int32(b)) => Ok(Value::Int32(a ^ b)),
            (Value::Int64(a), Value::Int64(b)) => Ok(Value::Int64(a ^ b)),
            (Value::Int128(a), Value::Int128(b)) => Ok(Value::Int128(a ^ b)),
            (Value::Uint16(a), Value::Uint16(b)) => Ok(Value::Uint16(a ^ b)),
            (Value::Uint32(a), Value::Uint32(b)) => Ok(Value::Uint32(a ^ b)),
            (Value::Uint64(a), Value::Uint64(b)) => Ok(Value::Uint64(a ^ b)),
            (Value::Uint128(a), Value::Uint128(b)) => Ok(Value::Uint128(a ^ b)),
            (Value::Uint(a), Value::Int(b))  => Ok(Value::Uint(a ^ b as u64)),
            (Value::Int(a),  Value::Uint(b)) => Ok(Value::Int(a ^ b as i64)),
            (a, b) => {
                if let Some(result) = eval_numeric_mixed(&a, &b, &BinOp::BitXor, line, rcol, rlen) { return result; }
                Err(err_span(format!("cannot bitwise-xor {} and {}", a.type_name(), b.type_name()), line, lcol, llen))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_shl(&mut self, l: Value, r: Value, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Eval {
        match (l, r) {
            (Value::Int(a),  Value::Int(b))  if b >= 0 => Ok(Value::Int(a.wrapping_shl(b as u32))),
            (Value::Uint(a), Value::Int(b))  if b >= 0 => Ok(Value::Uint(a.wrapping_shl(b as u32))),
            (Value::Uint(a), Value::Uint(b)) => Ok(Value::Uint(a.wrapping_shl(b as u32))),
            (Value::Uint8(a), Value::Int(b)) if b >= 0 => Ok(Value::Uint8(a.wrapping_shl(b as u32))),
            (Value::Uint8(a), Value::Uint8(b)) => Ok(Value::Uint8(a.wrapping_shl(b as u32))),
            (Value::Int8(a), Value::Int8(b)) => Ok(Value::Int8(a.wrapping_shl(b as u32))),
            (Value::Int16(a), Value::Int16(b)) => Ok(Value::Int16(a.wrapping_shl(b as u32))),
            (Value::Int32(a), Value::Int32(b)) => Ok(Value::Int32(a.wrapping_shl(b as u32))),
            (Value::Int64(a), Value::Int64(b)) => Ok(Value::Int64(a.wrapping_shl(b as u32))),
            (Value::Int128(a), Value::Int128(b)) => Ok(Value::Int128(a.wrapping_shl(b as u32))),
            (Value::Uint16(a), Value::Uint16(b)) => Ok(Value::Uint16(a.wrapping_shl(b as u32))),
            (Value::Uint32(a), Value::Uint32(b)) => Ok(Value::Uint32(a.wrapping_shl(b))),
            (Value::Uint64(a), Value::Uint64(b)) => Ok(Value::Uint64(a.wrapping_shl(b as u32))),
            (Value::Uint128(a), Value::Uint128(b)) => Ok(Value::Uint128(a.wrapping_shl(b as u32))),
            (_, Value::Int(b)) if b < 0 => Err(err_span("shift amount cannot be negative", line, rcol, rlen)),
            (a, b) => {
                if let Some(result) = eval_numeric_mixed(&a, &b, &BinOp::Shl, line, rcol, rlen) { return result; }
                Err(err_span(format!("cannot shift {} by {}", a.type_name(), b.type_name()), line, lcol, llen))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_shr(&mut self, l: Value, r: Value, line: usize, lcol: usize, llen: usize, rcol: usize, rlen: usize) -> Eval {
        match (l, r) {
            (Value::Int(a),  Value::Int(b))  if b >= 0 => Ok(Value::Int(a.wrapping_shr(b as u32))),
            (Value::Uint(a), Value::Int(b))  if b >= 0 => Ok(Value::Uint(a.wrapping_shr(b as u32))),
            (Value::Uint(a), Value::Uint(b)) => Ok(Value::Uint(a.wrapping_shr(b as u32))),
            (Value::Uint8(a), Value::Int(b)) if b >= 0 => Ok(Value::Uint8(a.wrapping_shr(b as u32))),
            (Value::Uint8(a), Value::Uint8(b)) => Ok(Value::Uint8(a.wrapping_shr(b as u32))),
            (Value::Int8(a), Value::Int8(b)) => Ok(Value::Int8(a.wrapping_shr(b as u32))),
            (Value::Int16(a), Value::Int16(b)) => Ok(Value::Int16(a.wrapping_shr(b as u32))),
            (Value::Int32(a), Value::Int32(b)) => Ok(Value::Int32(a.wrapping_shr(b as u32))),
            (Value::Int64(a), Value::Int64(b)) => Ok(Value::Int64(a.wrapping_shr(b as u32))),
            (Value::Int128(a), Value::Int128(b)) => Ok(Value::Int128(a.wrapping_shr(b as u32))),
            (Value::Uint16(a), Value::Uint16(b)) => Ok(Value::Uint16(a.wrapping_shr(b as u32))),
            (Value::Uint32(a), Value::Uint32(b)) => Ok(Value::Uint32(a.wrapping_shr(b))),
            (Value::Uint64(a), Value::Uint64(b)) => Ok(Value::Uint64(a.wrapping_shr(b as u32))),
            (Value::Uint128(a), Value::Uint128(b)) => Ok(Value::Uint128(a.wrapping_shr(b as u32))),
            (_, Value::Int(b)) if b < 0 => Err(err_span("shift amount cannot be negative", line, rcol, rlen)),
            (a, b) => {
                if let Some(result) = eval_numeric_mixed(&a, &b, &BinOp::Shr, line, rcol, rlen) { return result; }
                Err(err_span(format!("cannot shift {} by {}", a.type_name(), b.type_name()), line, lcol, llen))
            }
        }
    }

    // Cross-numeric-type equality (Int/Uint/Uint8/Float), matching the promotions
    // `compare_values` applies for `<`/`>`/etc. — otherwise derived PartialEq treats
    // e.g. Value::Int(5) and Value::Uint(5) as unequal since they're different variants.
    pub(crate) fn values_equal(l: &Value, r: &Value) -> bool {
        // float32/float64 against each other, or against any integer kind — compared
        // as f64. This is deliberately more permissive than arithmetic's strict
        // float32/float64 mixing rule (docs/float-width-types.md §3, `+`/`-`/etc.
        // require an explicit cast): comparisons already had this precedent for
        // distinct-width integers below (Int8 == Int32 compares numerically, not a
        // type error), and floats simply extend the same existing precedent.
        if let (Value::Float16(a), Value::Float32(b)) = (l, r) { return a.to_f64() == *b as f64; }
        if let (Value::Float32(a), Value::Float16(b)) = (l, r) { return *a as f64 == b.to_f64(); }
        if let (Value::Float16(a), Value::Float64(b)) = (l, r) { return a.to_f64() == *b; }
        if let (Value::Float64(a), Value::Float16(b)) = (l, r) { return *a == b.to_f64(); }
        if let Value::Float16(a) = l {
            if let Some(b) = value_as_i128(r) { return a.to_f64() == b as f64; }
        }
        if let Value::Float16(b) = r {
            if let Some(a) = value_as_i128(l) { return a as f64 == b.to_f64(); }
        }
        if let (Value::Float32(a), Value::Float64(b)) = (l, r) { return *a as f64 == *b; }
        if let (Value::Float64(a), Value::Float32(b)) = (l, r) { return *a == *b as f64; }
        if let Value::Float64(a) = l {
            if let Some(b) = value_as_i128(r) { return *a == b as f64; }
        }
        if let Value::Float64(b) = r {
            if let Some(a) = value_as_i128(l) { return a as f64 == *b; }
        }
        if let Value::Float32(a) = l {
            if let Some(b) = value_as_i128(r) { return *a as f64 == b as f64; }
        }
        if let Value::Float32(b) = r {
            if let Some(a) = value_as_i128(l) { return a as f64 == *b as f64; }
        }
        // Two different integer kinds — compare via i128 staging (same-kind pairs fall
        // through to the derived `l == r` below, which handles full-width Uint128/Int128).
        if let (Some(ka), Some(kb)) = (NumKind::of(l), NumKind::of(r)) {
            if ka != kb {
                if let (Some(a), Some(b)) = (value_as_i128(l), value_as_i128(r)) {
                    return a == b;
                }
            }
        }
        l == r
    }

    pub(crate) fn compare_values(&self, l: Value, r: Value, pred: impl Fn(std::cmp::Ordering) -> bool, line: usize, col: usize) -> Eval {
        let ord = if let (Value::Fixed(a, fa), Value::Fixed(b, fb)) = (&l, &r) {
            if fa != fb {
                return Err(err_at(format!("cannot compare {} and {}; cast one with `as`", fa.name(), fb.name()), line, col));
            }
            a.cmp(b)
        } else if matches!(l, Value::Fixed(..)) || matches!(r, Value::Fixed(..)) {
            return Err(err_at(format!("cannot compare {} and {}; fixed-point does not mix with other numeric types", l.type_name(), r.type_name()), line, col));
        } else if let (Value::Float64(a), Value::Float64(b)) = (&l, &r) {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        } else if let (Value::Float16(a), Value::Float16(b)) = (&l, &r) {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        } else if let (Value::Float16(a), Value::Float32(b)) = (&l, &r) {
            a.to_f64().partial_cmp(&(*b as f64)).unwrap_or(std::cmp::Ordering::Equal)
        } else if let (Value::Float32(a), Value::Float16(b)) = (&l, &r) {
            (*a as f64).partial_cmp(&b.to_f64()).unwrap_or(std::cmp::Ordering::Equal)
        } else if let (Value::Float16(a), Value::Float64(b)) = (&l, &r) {
            a.to_f64().partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        } else if let (Value::Float64(a), Value::Float16(b)) = (&l, &r) {
            a.partial_cmp(&b.to_f64()).unwrap_or(std::cmp::Ordering::Equal)
        } else if let Value::Float16(a) = &l {
            match value_as_i128(&r) {
                Some(b) => a.to_f64().partial_cmp(&(b as f64)).unwrap_or(std::cmp::Ordering::Equal),
                None => return Err(err_at(format!("cannot compare {} and {}", l.type_name(), r.type_name()), line, col)),
            }
        } else if let Value::Float16(b) = &r {
            match value_as_i128(&l) {
                Some(a) => (a as f64).partial_cmp(&b.to_f64()).unwrap_or(std::cmp::Ordering::Equal),
                None => return Err(err_at(format!("cannot compare {} and {}", l.type_name(), r.type_name()), line, col)),
            }
        } else if let (Value::Float32(a), Value::Float32(b)) = (&l, &r) {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        } else if let (Value::Float32(a), Value::Float64(b)) = (&l, &r) {
            (*a as f64).partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        } else if let (Value::Float64(a), Value::Float32(b)) = (&l, &r) {
            a.partial_cmp(&(*b as f64)).unwrap_or(std::cmp::Ordering::Equal)
        } else if let Value::Float64(a) = &l {
            match value_as_i128(&r) {
                Some(b) => a.partial_cmp(&(b as f64)).unwrap_or(std::cmp::Ordering::Equal),
                None => return Err(err_at(format!("cannot compare {} and {}", l.type_name(), r.type_name()), line, col)),
            }
        } else if let Value::Float64(b) = &r {
            match value_as_i128(&l) {
                Some(a) => (a as f64).partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
                None => return Err(err_at(format!("cannot compare {} and {}", l.type_name(), r.type_name()), line, col)),
            }
        } else if let Value::Float32(a) = &l {
            match value_as_i128(&r) {
                Some(b) => (*a as f64).partial_cmp(&(b as f64)).unwrap_or(std::cmp::Ordering::Equal),
                None => return Err(err_at(format!("cannot compare {} and {}", l.type_name(), r.type_name()), line, col)),
            }
        } else if let Value::Float32(b) = &r {
            match value_as_i128(&l) {
                Some(a) => (a as f64).partial_cmp(&(*b as f64)).unwrap_or(std::cmp::Ordering::Equal),
                None => return Err(err_at(format!("cannot compare {} and {}", l.type_name(), r.type_name()), line, col)),
            }
        } else if let (Value::Str(a), Value::Str(b)) = (&l, &r) {
            a.cmp(b)
        } else if let (Value::Uint128(a), Value::Uint128(b)) = (&l, &r) {
            a.cmp(b)
        } else if let (Value::Int128(a), Value::Int128(b)) = (&l, &r) {
            a.cmp(b)
        } else if NumKind::of(&l).is_some() && NumKind::of(&r).is_some() {
            match (value_as_i128(&l), value_as_i128(&r)) {
                (Some(a), Some(b)) => a.cmp(&b),
                _ => return Err(err_at(format!("cannot compare {} and {}", l.type_name(), r.type_name()), line, col)),
            }
        } else {
            return Err(err_at(format!("cannot compare {} and {}", l.type_name(), r.type_name()), line, col));
        };
        Ok(Value::Bool(pred(ord)))
    }

    /// Strict-mixing rule for fixed-point parameters and struct fields: an `int`/`float`
    /// *variable* (or any non-literal numeric expression) passed where a `fixedN_M` is
    /// declared needs an explicit `as`; only an untyped numeric literal adopts the format.
    /// `slots` are the callee's `(name, declared type)` pairs, matched by label or position.
    pub(crate) fn check_fixed_args(&self, args: &[Arg], vals: &[Value], slots: &[(String, Option<Type>)], line: usize) -> Result<(), Signal> {
        for (i, arg) in args.iter().enumerate() {
            if arg.spread || arg.default_rest { continue; }
            let slot = match &arg.label {
                Some(l) => slots.iter().find(|(n, _)| n == l),
                None => slots.get(i),
            };
            let Some((name, Some(ty))) = slot else { continue };
            let resolved = self.resolve_type(ty);
            let val = match vals.get(i) {
                Some(Value::Labeled { value, .. }) => &**value,
                Some(v) => v,
                None => continue,
            };
            if let Type::Tuple(_) = super::strip_qualifiers(resolved.without_mut()) {
                Self::check_fixed_tuple_slots(val, &arg.value, &resolved, &format!("pass {{}} to '{name}'"), line)?;
                continue;
            }
            let Type::Fixed(fmt) = super::strip_qualifiers(resolved.without_mut()) else { continue };
            if matches!(val, Value::Int(_) | Value::Float64(_)) && !is_untyped_numeric_literal(&arg.value) {
                return Err(err(format!(
                    "cannot pass {} to '{name}': expected {}; convert explicitly with `as {}`",
                    val.type_name(), fmt.name(), fmt.name()), line));
            }
        }
        Ok(())
    }

    pub(crate) fn eval_args(&mut self, args: &[Arg], env: EnvRef) -> Result<Vec<Value>, Signal> {
        self.eval_args_with_hints(args, env, &[])
    }

    /// Same as `eval_args`, but resolves a `.Variant` argument against a per-position
    /// expected type (matched positionally) instead of falling straight to `eval_expr`'s
    /// ambiguous-scan path — see `resolve_dot_ident_hint`. `hints` shorter than `args` (or
    /// empty, as `eval_args` passes) just means later/all args get no hint and fall back to
    /// the plain path, same as today. Takes resolved `Option<Type>` slots rather than
    /// `&[Param]` directly so callers can pass either a single non-overloaded FnDecl's
    /// param types, or a merged hint built across several overload candidates (see
    /// `merged_overload_param_hints`) — there is no single `FnDecl` in the latter case.
    pub(crate) fn eval_args_with_hints(&mut self, args: &[Arg], env: EnvRef, hints: &[Option<Type>]) -> Result<Vec<Value>, Signal> {
        let copy_vars = std::mem::take(&mut self.copy_var_args);
        let mut vals = Vec::new();
        for (i, arg) in args.iter().enumerate() {
            if arg.default_rest {
                // Bare `_` — carries no value of its own (`arg.value` is an unused
                // placeholder, see `Arg::default_rest`'s doc), so skip evaluating it
                // entirely and pass a sentinel through instead. Picked up by
                // `instantiate_struct_labeled`, which fills every field the call
                // didn't otherwise provide with its declared per-type default —
                // the interpreter's analog of the transpiler's `..Default::default()`.
                vals.push(Value::Labeled {
                    label: DEFAULT_REST_ARG_LABEL.to_string(),
                    value: Box::new(Value::Nil),
                });
                continue;
            }
            let hinted = match (&arg.value.kind, hints.get(i).and_then(|h| h.as_ref())) {
                (ExprKind::DotIdent(name), Some(ty)) => self.resolve_dot_ident_hint(name, ty),
                _ => None,
            };
            let v = match hinted {
                Some(v) => v,
                None => self.eval_expr(&arg.value, Rc::clone(&env))?,
            };
            let v = if copy_vars && !arg.spread { self.stored_copy(&arg.value, v, &env) } else { v };
            if arg.spread {
                // `..expr` — expand all fields of the source struct as labeled args.
                // Explicit labeled args that come after will override these via HashMap::insert.
                match v {
                    Value::Object(ref inner_rc) => {
                        for (k, fv) in inner_rc.borrow().fields.iter() {
                            vals.push(Value::Labeled { label: k.clone(), value: Box::new(fv.clone()) });
                        }
                    }
                    other => vals.push(other), // not a struct — pass through as-is
                }
            } else if let Some(label) = &arg.label {
                vals.push(Value::Labeled { label: label.clone(), value: Box::new(v) });
            } else {
                vals.push(v);
            }
        }
        Ok(vals)
    }

    pub(crate) fn call_value(&mut self, callee: Value, args: Vec<Value>, line: usize, in_throws_context: bool) -> Eval {
        match callee {
            Value::NativeFn { func, .. } => {
                if self.kernel_thread && args.len() == 2 {
                    let mut it = args.into_iter();
                    let (a, b) = narrow_mixed_floats(it.next().unwrap(), it.next().unwrap());
                    return func(&[a, b], line);
                }
                func(&args, line)
            }
            Value::Fn { decl, captured } => {
                self.call_fn(&decl, captured, args, line, in_throws_context)
            }
            Value::OverloadedFn { name, variants } => {
                // Among the variants whose parameter types match the given args, prefer the one
                // with the most exact nominal matches (an object whose own type name is the
                // parameter's type) over a trait-conformance match: a trait with no required
                // method is structurally satisfied by every struct, so `f(View v)` would otherwise
                // shadow a later `f(Command c)` when called with a `Command`.
                let mut best: Option<(usize, &(FnDecl, EnvRef))> = None;
                for variant in variants.iter() {
                    let decl = &variant.0;
                    let has_variadic = decl.params.last().is_some_and(|p| p.variadic);
                    let min_args = decl.params.iter().filter(|p| !p.variadic && p.default.is_none()).count();
                    let max_args = decl.params.len();
                    if args.len() < min_args || (!has_variadic && args.len() > max_args) {
                        continue;
                    }
                    let mut exact = 0usize;
                    let mut ok = true;
                    let mut pos_idx = 0usize;
                    for arg in args.iter() {
                        let (val, param) = match arg {
                            Value::Labeled { label, value } => {
                                match decl.params.iter().find(|p| p.name == *label) {
                                    Some(p) => (value.as_ref(), p),
                                    None => { ok = false; break; }
                                }
                            }
                            other => {
                                while pos_idx < decl.params.len()
                                    && !decl.params[pos_idx].variadic
                                    && args.iter().any(|a| matches!(a, Value::Labeled { label, .. } if *label == decl.params[pos_idx].name))
                                {
                                    pos_idx += 1;
                                }
                                if pos_idx >= decl.params.len() {
                                    ok = false;
                                    break;
                                }
                                let p = &decl.params[pos_idx];
                                if !p.variadic {
                                    pos_idx += 1;
                                }
                                (other, p)
                            }
                        };
                        if let Some(ty) = &param.ty {
                            let resolved = self.resolve_type(ty);
                            if let (Value::Object(o), Type::Named(n)) = (val, strip_qualified(&resolved)) {
                                if o.borrow().type_name == *n { exact += 1; }
                            }
                            if !self.value_matches_type_simple(val, &resolved) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && best.is_none_or(|(b, _)| exact > b) { best = Some((exact, variant)); }
                }
                let chosen = best.map(|(_, v)| v);
                match chosen {
                    Some((decl, captured)) => {
                        let decl = decl.clone();
                        let captured = Rc::clone(captured);
                        self.call_fn(&decl, captured, args, line, in_throws_context)
                    }
                    None => Err(err(format!("no matching overload for '{}'", name), line)),
                }
            }
            Value::Closure { params, body, captured } => {
                self.call_closure(params, body, captured, args, line)
            }
            Value::Struct { decl, captured } => {
                // Struct is callable as constructor
                let obj = self.instantiate_struct_labeled(&decl, &captured, args, line)?;
                Ok(obj)
            }
            Value::KernelStruct { decl, captured } => {
                // Kernel struct callable as constructor: calls its `init` if present.
                self.instantiate_kernel_struct(&decl, &captured, args, line, &[])
            }
            Value::EnumNamespace { name, variants: _, .. } => {
                // Calling enum namespace means accessing a variant constructor
                Err(err(format!("cannot call enum namespace '{}' directly; use .VariantName", name), line))
            }
            Value::EnumVariant { type_name, variant, .. } => {
                // Called as a constructor with args
                Ok(Value::EnumVariant { type_name, variant, fields: args })
            }
            Value::RustType { name } => {
                Self::construct_rust_type(&name, args, line)
            }
            Value::Object(_) => {
                // Callable struct: look for anonymous `def ()` / `req ()` method (name == "")
                let mut out_self = None;
                let result = self.call_method(callee.clone(), "", args, line, &mut out_self)?;
                Ok(result)
            }
            other => Err(err(format!("'{}' is not callable", other.type_name()), line)),
        }
    }

    fn unlabel(v: &Value) -> &Value {
        match v { Value::Labeled { value, .. } => value, other => other }
    }

    /// Construct a value from a Rust type name.
    /// Well-known collection types map to boring's native equivalents;
    /// everything else produces an opaque Object.
    pub(crate) fn construct_rust_type(name: &str, args: Vec<Value>, _line: usize) -> Eval {
        match name {
            // std::collections::HashMap  →  boring Dict
            "HashMap" => Ok(Value::Dict(vec![])),
            // std::collections::HashSet  →  boring Set
            "HashSet" => Ok(Value::Set(vec![])),
            // std::collections::BTreeMap →  boring Dict (ordered semantics at interp level)
            "BTreeMap" => Ok(Value::Dict(vec![])),
            // std::collections::BTreeSet →  boring Set
            "BTreeSet" => Ok(Value::Set(vec![])),
            // Box<T>: an opaque deref cell whose `.pointee` is the boxed value.
            "Box" if args.len() == 1 => Ok(make_object("Box".to_string(), vec![
                ("pointee".to_string(), Self::unlabel(&args[0]).clone()),
            ])),
            // std::ops::Range built with labelled/positional args
            "Range" if args.len() == 2 => match (Self::unlabel(&args[0]), Self::unlabel(&args[1])) {
                (Value::Int(a), Value::Int(b)) => Ok(Value::Range { start: *a, end: *b, inclusive: false }),
                _ => Ok(make_object("Range".to_string(), vec![])),
            },
            // Vec  →  boring Array (optionally pre-filled)
            "Vec" | "VecDeque" => Ok(Value::Array(args.into())),
            // String  →  boring Str
            "String" => {
                match args.into_iter().next() {
                    Some(Value::Str(s)) => Ok(Value::Str(s)),
                    _ => Ok(Value::Str(String::new())),
                }
            }
            // std::sync::atomic::Atomic{Usize,Isize,U8,...,Bool} — interpreter has no
            // real threading, so these are modeled as a single-field Object holding
            // the current value; see `call_atomic_method` (methods.rs) for
            // fetch_add/load/store/etc. dispatch.
            "AtomicUsize" | "AtomicIsize" | "AtomicU8" | "AtomicU16" | "AtomicU32" | "AtomicU64"
            | "AtomicI8" | "AtomicI16" | "AtomicI32" | "AtomicI64" | "AtomicBool" => {
                let initial = args.into_iter().next().unwrap_or(Value::Int(0));
                Ok(make_object(name.to_string(), vec![("value".to_string(), initial)]))
            }
            // Any other Rust type → opaque Object
            _ => Ok(make_object(name.to_string(), vec![])),
        }
    }

    pub(crate) fn item_pub_name(item: &Item) -> Option<(&str, bool)> {
        match item {
            Item::Fn(d)     => Some((&d.name, d.is_pub)),
            Item::Struct(d) => Some((&d.name, d.is_pub)),
            Item::Enum(d)   => Some((&d.name, d.is_pub)),
            Item::Let(d)    => Some((&d.name, d.is_pub)),
            Item::Mod(d)    => Some((&d.name, false)),
            Item::Kernel(d) => Some((&d.name, d.is_pub)),
            Item::Use(_) | Item::Alias(_) | Item::Trait(_) | Item::Ext(_) | Item::Stmt(_) => None,
        }
    }

    pub(crate) fn exec_use_decl(&mut self, decl: &UseDecl, env: EnvRef) -> Result<(), Signal> {
        let path = &decl.path;
        if path.is_empty() {
            return Ok(());
        }
        // Single-component path (e.g. `use token.*`) — go straight to filesystem loader.
        if path.len() < 2 {
            return self.exec_use(decl, env);
        }
        let prefix = path[0].as_str();
        let module = path[1].as_str();

        match (prefix, module) {
            // ── Rust stdlib (std::X) ─────────────────────────────────────────
            // use std.collections.HashMap, HashSet
            // use std.io.Write, BufRead
            // Registers each item as a RustType constructor.
            ("std", _rust_module) => {
                for item_name in &decl.items {
                    env.borrow_mut().define(
                        item_name,
                        Value::RustType { name: item_name.clone() },
                    );
                }
            }

            // ── External crates ──────────────────────────────────────────────
            // use crate.models.User, Post  — treat items as opaque RustTypes
            ("crate", _) => {
                for item_name in &decl.items {
                    env.borrow_mut().define(
                        item_name,
                        Value::RustType { name: item_name.clone() },
                    );
                }
            }

            // ── First-party stdlib (boring.X) ────────────────────────────────
            // use boring.collections.*
            // use boring.collections.Stack, Queue
            // Real, embedded Boring source (src/stdlib_embed.rs) — loaded and
            // executed like any other module, not an opaque RustType stand-in.
            ("boring", module) => {
                self.exec_boring_stdlib_use(decl, module, env)?;
            }

            // ── Named cross-project dependency (<name>.X) ────────────────────
            // use numlib.big_uint.*
            // use numlib.big_uint.BigUint, BigInt
            // `prefix` is a name declared in the current project's boring.toml
            // `[deps]` section (resolved into `self.deps` by main.rs::run_file
            // before exec_program runs) — see docs/cross-project-code-sharing-
            // gap.md. Checked last among the special prefixes (after std/crate/
            // boring, which `[deps]` can never shadow — see
            // BoringToml::resolve_deps) and only when `prefix` is actually a
            // declared dependency name, so an ordinary external crate import
            // (`use rand.Rng`) still falls through to the generic loader below
            // exactly as before.
            (prefix, _) if self.deps.contains_key(prefix) => {
                self.exec_named_dep_use(decl, prefix, env)?;
            }

            _ => {
                // Not a stdlib module or named dependency — fall back to the
                // filesystem-based loader.
                self.exec_use(decl, env)?;
            }
        }
        Ok(())
    }

}

fn strip_qualified(t: &Type) -> &Type {
    match t { Type::Qualified(inner, _) => strip_qualified(inner), other => other }
}
