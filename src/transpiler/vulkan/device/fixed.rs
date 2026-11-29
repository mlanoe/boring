// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
//! Binary fixed-point types (`fixedN_M` / `ufixedN_M`) in WGSL device code
//! (docs/fixed-point-types.md, "GPU backends" / "wgpu").
//!
//! A fixed-point value lowers to its raw integer: `i32` (signed) or `u32` (unsigned). WGSL has
//! no 8/16-bit scalars, so a narrower raw is kept sign-/zero-extended in the 32-bit register and
//! re-narrowed after every operation that can leave its range (`extractBits(x, 0u, W)`).
//! Buffers of 8/16-bit raws reuse the packed `array<u32>` support (`PackedByteKind`).
//!
//! * `W <= 16`: `*` and `/` stay inside 32 bits (`|ra*rb| <= 2^30`, `ra << M < 2^32`), so they are
//!   plain `i32`/`u32` ops with `/` truncating toward zero.
//! * `W = 32`: the 64-bit product / shifted dividend is emulated with `u32` limb helpers
//!   (`bp_fx_*`, emitted once into the WGSL module only when used) on the magnitudes, with the
//!   sign applied afterwards (truncation toward zero, never an arithmetic shift).
//! * `W = 64`: the raw is a `vec2<u32>` (`.x` = low word, `.y` = high word, two's complement for
//!   both signednesses; a `[fixed32_32]` buffer is an `array<vec2<u32>>`, bit-identical to the
//!   host's `Vec<Fixed32_32>`). Add/sub/neg/compare/shift/`*`/`/`/`%` are `bp_fx_*64` helpers
//!   (emitted only when used): `*` builds the 128-bit product of the magnitudes from 32x32
//!   partial products and keeps bits `M..M+64`, `/` is a 64..127-step shift-subtract division of
//!   `|a| << M` by `|b|`, signs are applied last (truncation toward zero, wrapping final raw).
//!   A scalar 64-bit kernel parameter crosses the params struct as two `u32` slots
//!   (`name_lo` / `name_hi`). `.raw` is the low 32 bits (`int` is 32-bit on this target).
//!   A `'const` array of a 64-bit format (`[T, N]` or labeled) is `array<u32, 2N>` in the params block.
//! * `W = 128`: compile error on this target.
//!
//! Overflow wraps and division by zero is undefined, as for any GPU integer op.

use super::*;
use crate::fixed::FixedFmt;

/// The fixed-point format a scalar type names (no array/optional look-through).
pub(super) fn fixed_fmt_of_type(ty: &Type) -> Option<FixedFmt> {
    match ty {
        Type::Fixed(f) => Some(*f),
        Type::Named(n) => FixedFmt::from_name(n),
        Type::Mut(t) | Type::Qualified(t, _) => fixed_fmt_of_type(t),
        _ => None,
    }
}

/// Element type of an array-shaped type.
fn array_elem_type(ty: &Type) -> Option<&Type> {
    match ty {
        Type::Array(t) | Type::ArrayN(t, _) | Type::ArrayNExpr(t, _) | Type::LabeledArray(t, _) => Some(t),
        Type::Mut(t) | Type::Qualified(t, _) => array_elem_type(t),
        _ => ty.as_labeled_array().map(|(t, _)| t),
    }
}

fn is_float_ty(t: &Type) -> bool {
    match t.without_mut() {
        Type::Float16 | Type::Float32 | Type::Float64 => true,
        Type::Named(n) => matches!(n.as_str(), "float" | "float16" | "float32" | "float64" | "f16" | "f32" | "f64"),
        Type::Qualified(inner, _) => is_float_ty(inner),
        _ => false,
    }
}

/// `wrappingAdd/Sub/Mul/Div` as the plain operator (overflow wraps on this target anyway).
fn wrapping_op(method: &str) -> Option<BinOp> {
    match method {
        "wrappingAdd" => Some(BinOp::Add),
        "wrappingSub" => Some(BinOp::Sub),
        "wrappingMul" => Some(BinOp::Mul),
        "wrappingDiv" => Some(BinOp::Div),
        _ => None,
    }
}

/// WGSL storage type of the raw integer.
pub(super) fn raw_t(f: &FixedFmt) -> &'static str {
    if f.width() > 32 { "uvec2" } else if f.signed { "int" } else { "uint" }
}

/// Is the raw a `vec2<u32>` limb pair?
fn is64(f: &FixedFmt) -> bool { f.width() > 32 }

/// A 64-bit raw pattern as a WGSL constant (`i128` truncated to its low 64 bits).
fn lit64(raw: i128) -> String {
    let v = raw as u64;
    format!("uvec2({}u, {}u)", v as u32, (v >> 32) as u32)
}

fn is_unsigned_int_ty(t: &Type) -> bool {
    match t.without_mut() {
        Type::Uint | Type::Uint8 | Type::Uint16 | Type::Uint32 | Type::Uint64 => true,
        Type::Named(n) => matches!(n.as_str(), "uint" | "uint8" | "uint16" | "uint32" | "uint64" | "u8" | "u16" | "u32" | "u64"),
        Type::Qualified(inner, _) => is_unsigned_int_ty(inner),
        _ => false,
    }
}

fn suffix(f: &FixedFmt) -> &'static str { if f.signed { "" } else { "u" } }

/// `2^k` as a typed WGSL literal of `f`'s raw type (`k < 32`, or `k == 32` for unsigned: `None`).
fn pow2_lit(f: &FixedFmt, k: u32) -> Option<String> {
    if k > 31 { return None; }
    Some(format!("{}{}", 1u64 << k, suffix(f)))
}

/// A typed constant of `f`'s raw type holding the 32-bit pattern `bits`.
fn bits_const(f: &FixedFmt, bits: u32) -> String {
    if f.signed { format!("int({})", bits as i32) } else { format!("{bits}u") }
}

/// The raw zero of `f`.
fn zero_const(f: &FixedFmt) -> String {
    if is64(f) { "uvec2(0u, 0u)".to_string() } else { bits_const(f, 0) }
}

/// Re-narrows a raw expression to `f`'s width (sign-/zero-extending); a no-op for 32-bit formats.
fn wrap(f: &FixedFmt, e: String) -> String {
    if f.width() >= 32 { e } else { format!("bitfieldExtract({e}, 0, {})", f.width()) }
}

/// Bit-preserving conversion of a raw expression of format `from` to `to`'s raw type.
fn reinterpret(from: &FixedFmt, to: &FixedFmt, e: String) -> String {
    if from.signed == to.signed { e } else { format!("{}({e})", raw_t(to)) }
}

/// `e << k` on a raw value (all-zero when `k >= 32`).
fn shl(f: &FixedFmt, e: &str, k: u32) -> String {
    if k == 0 { e.to_string() }
    else if k >= 32 { bits_const(f, 0) }
    else { format!("({e} << {k}u)") }
}

const HELPER_UMUL64: &str = "uvec2 bp_fx_umul64(uint a, uint b) {
    let a0 = a & 0xffffu; let a1 = a >> 16u;
    let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return uvec2(lo, hi);
}
uint bp_fx_shr64(uint lo, uint hi, uint m) {
    if (m == 0u) { return lo; }
    if (m >= 32u) { return hi; }
    return (lo >> m) | (hi << (32u - m));
}
";
const HELPER_MUL_U32: &str = "uint bp_fx_mul_u32(uint a, uint b, uint m) {
    let p = bp_fx_umul64(a, b);
    return bp_fx_shr64(p.x, p.y, m);
}
";
const HELPER_MUL_I32: &str = "int bp_fx_mul_i32(int a, int b, uint m) {
    let neg = (a < 0) != (b < 0);
    let r = bp_fx_mul_u32(uint(((a < 0) ? (-a) : (a))), uint(((b < 0) ? (-b) : (b))), m);
    return int(((neg) ? (0u - r) : (r)));
}
";
const HELPER_UDIV64: &str = "uint bp_fx_udiv64(uint nlo, uint nhi, uint d) {
    uint r = 0u;
    uint q = 0u;
    for (uint i = 0u; i < 64u; i = i + 1u) {
        let top = r >> 31u;
        let src = ((i < 32u) ? (nhi) : (nlo));
        r = (r << 1u) | ((src >> (31u - (i & 31u))) & 1u);
        q = q << 1u;
        if (top == 1u || r >= d) { r = r - d; q = q | 1u; }
    }
    return q;
}
";
const HELPER_DIV_U32: &str = "uint bp_fx_div_u32(uint a, uint b, uint m) {
    uint nlo = a;
    uint nhi = 0u;
    if (m >= 32u) { nlo = 0u; nhi = a; }
    else if (m > 0u) { nlo = a << m; nhi = a >> (32u - m); }
    return bp_fx_udiv64(nlo, nhi, b);
}
";
const HELPER_DIV_I32: &str = "int bp_fx_div_i32(int a, int b, uint m) {
    let neg = (a < 0) != (b < 0);
    let q = bp_fx_div_u32(uint(((a < 0) ? (-a) : (a))), uint(((b < 0) ? (-b) : (b))), m);
    return int(((neg) ? (0u - q) : (q)));
}
";
const HELPER_TDIV_I32: &str = "int bp_fx_tdiv_i32(int v, uint k) {
    let u = uint(((v < 0) ? (-v) : (v)));
    let q = ((k >= 32u) ? (0u) : (u >> k));
    return int(((v < 0) ? (0u - q) : (q)));
}
";

const H_ADD64: &str = "uvec2 bp_fx_add64(uvec2 a, uvec2 b) {
    let lo = a.x + b.x;
    return uvec2(lo, a.y + b.y + ((lo < a.x) ? (1u) : (0u)));
}
";
const H_NEG64: &str = "uvec2 bp_fx_neg64(uvec2 a) {
    return uvec2(0u - a.x, ~a.y + ((a.x == 0u) ? (1u) : (0u)));
}
";
const H_SUB64: &str = "uvec2 bp_fx_sub64(uvec2 a, uvec2 b) { return bp_fx_add64(a, bp_fx_neg64(b)); }
";
const H_ABS64: &str = "uvec2 bp_fx_abs64(uvec2 a) { return (((a.y >> 31u) == 1u) ? (bp_fx_neg64(a)) : (a)); }
";
const H_ULT64: &str = "bool bp_fx_ult64(uvec2 a, uvec2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
";
const H_SLT64: &str = "bool bp_fx_slt64(uvec2 a, uvec2 b) {
    let ah = int(a.y);
    let bh = int(b.y);
    return ah < bh || (ah == bh && a.x < b.x);
}
";
const H_UMIN64: &str = "uvec2 bp_fx_umin64(uvec2 a, uvec2 b) { return ((bp_fx_ult64(b, a)) ? (b) : (a)); }
";
const H_UMAX64: &str = "uvec2 bp_fx_umax64(uvec2 a, uvec2 b) { return ((bp_fx_ult64(a, b)) ? (b) : (a)); }
";
const H_SMIN64: &str = "uvec2 bp_fx_smin64(uvec2 a, uvec2 b) { return ((bp_fx_slt64(b, a)) ? (b) : (a)); }
";
const H_SMAX64: &str = "uvec2 bp_fx_smax64(uvec2 a, uvec2 b) { return ((bp_fx_slt64(a, b)) ? (b) : (a)); }
";
const H_SHL64: &str = "uvec2 bp_fx_shl64(uvec2 a, uint k) {
    if (k == 0u) { return a; }
    if (k >= 64u) { return uvec2(0u, 0u); }
    if (k >= 32u) { return uvec2(0u, a.x << (k - 32u)); }
    return uvec2(a.x << k, (a.y << k) | (a.x >> (32u - k)));
}
";
const H_LSHR64: &str = "uvec2 bp_fx_lshr64(uvec2 a, uint k) {
    if (k == 0u) { return a; }
    if (k >= 64u) { return uvec2(0u, 0u); }
    if (k >= 32u) { return uvec2(a.y >> (k - 32u), 0u); }
    return uvec2((a.x >> k) | (a.y << (32u - k)), a.y >> k);
}
";
const H_TDIV64: &str = "uvec2 bp_fx_tdiv64(uvec2 v, uint k) {
    let neg = (v.y >> 31u) == 1u;
    let q = bp_fx_lshr64(((neg) ? (bp_fx_neg64(v)) : (v)), k);
    return ((neg) ? (bp_fx_neg64(q)) : (q));
}
";
const H_UMUL128: &str = "vec4<uint> bp_fx_umul128(uvec2 a, uvec2 b) {
    let p00 = bp_fx_umul64(a.x, b.x);
    let p01 = bp_fx_umul64(a.x, b.y);
    let p10 = bp_fx_umul64(a.y, b.x);
    let p11 = bp_fx_umul64(a.y, b.y);
    let r0 = p00.x;
    var r1 = p00.y;
    var c1 = 0u;
    var s = r1 + p01.x; c1 += ((s < r1) ? (1u) : (0u)); r1 = s;
    s = r1 + p10.x; c1 += ((s < r1) ? (1u) : (0u)); r1 = s;
    var r2 = p11.x;
    var c2 = 0u;
    s = r2 + p01.y; c2 += ((s < r2) ? (1u) : (0u)); r2 = s;
    s = r2 + p10.y; c2 += ((s < r2) ? (1u) : (0u)); r2 = s;
    s = r2 + c1; c2 += ((s < r2) ? (1u) : (0u)); r2 = s;
    return vec4<uint>(r0, r1, r2, p11.y + c2);
}
";
const H_SHR128: &str = "vec4<uint> bp_fx_shr128(vec4<uint> v, uint m) {
    if (m == 0u) { return v; }
    if (m < 32u) { return vec4<uint>((v.x >> m) | (v.y << (32u - m)), (v.y >> m) | (v.z << (32u - m)), (v.z >> m) | (v.w << (32u - m)), v.w >> m); }
    if (m == 32u) { return vec4<uint>(v.y, v.z, v.w, 0u); }
    if (m < 64u) { let t = m - 32u; return vec4<uint>((v.y >> t) | (v.z << (32u - t)), (v.z >> t) | (v.w << (32u - t)), v.w >> t, 0u); }
    return vec4<uint>(v.z, v.w, 0u, 0u);
}
";
const H_UMULSHR64: &str = "uvec2 bp_fx_umulshr64(uvec2 a, uvec2 b, uint m) {
    return bp_fx_shr128(bp_fx_umul128(a, b), m).xy;
}
";
const H_UMULSHRX: &str = "struct BpFxRes { v: uvec2, ovf: bool }
BpFxRes bp_fx_umulshrx(uvec2 a, uvec2 b, uint m, bool rnd) {
    var p = bp_fx_umul128(a, b);
    if (rnd && m > 0u) {
        let h = bp_fx_shl64(uvec2(1u, 0u), m - 1u);
        let x = p.x + h.x;
        let c0 = ((x < p.x) ? (1u) : (0u));
        let t = p.y + h.y;
        let y = t + c0;
        let c1 = ((t < p.y) ? (1u) : (0u)) + ((y < t) ? (1u) : (0u));
        let z = p.z + c1;
        let c2 = ((z < p.z) ? (1u) : (0u));
        p = vec4<uint>(x, y, z, p.w + c2);
    }
    let s = bp_fx_shr128(p, m);
    return BpFxRes(s.xy, (s.z | s.w) != 0u);
}
";
const H_MUL_U64: &str = "uvec2 bp_fx_mul_u64(uvec2 a, uvec2 b, uint m) { return bp_fx_umulshr64(a, b, m); }
";
const H_MUL_I64: &str = "uvec2 bp_fx_mul_i64(uvec2 a, uvec2 b, uint m) {
    let na = (a.y >> 31u) == 1u;
    let nb = (b.y >> 31u) == 1u;
    let r = bp_fx_umulshr64(((na) ? (bp_fx_neg64(a)) : (a)), ((nb) ? (bp_fx_neg64(b)) : (b)), m);
    return ((na != nb) ? (bp_fx_neg64(r)) : (r));
}
";
const H_UDIVREM64: &str = "struct BpFxDiv { q: uvec2, r: uvec2, ovf: bool }
BpFxDiv bp_fx_udivrem64(uvec2 a, uvec2 d, uint m) {
    var r = uvec2(0u, 0u);
    var q = uvec2(0u, 0u);
    var ovf = false;
    let mi = int(m);
    for (int i = 63 + mi; i >= 0; i = i - 1) {
        var bit = 0u;
        if (i >= mi) {
            let k = uint(i - mi);
            bit = (((k >= 32u) ? (a.y) : (a.x)) >> (k & 31u)) & 1u;
        }
        let carry = r.y >> 31u;
        r = uvec2((r.x << 1u) | bit, (r.y << 1u) | (r.x >> 31u));
        if ((q.y >> 31u) != 0u) { ovf = true; }
        q = uvec2(q.x << 1u, (q.y << 1u) | (q.x >> 31u));
        if (carry != 0u || !bp_fx_ult64(r, d)) { r = bp_fx_sub64(r, d); q.x = q.x | 1u; }
    }
    return BpFxDiv(q, r, ovf);
}
";
const H_UDIVSHL64: &str = "uvec2 bp_fx_udivshl64(uvec2 a, uvec2 d, uint m) { return bp_fx_udivrem64(a, d, m).q; }
";
const H_UDIVX: &str = "BpFxRes bp_fx_udivx(uvec2 a, uvec2 d, uint m, bool rnd) {
    let x = bp_fx_udivrem64(a, d, m);
    var q = x.q;
    var ovf = x.ovf;
    if (rnd && !bp_fx_ult64(x.r, bp_fx_sub64(d, x.r))) {
        q = bp_fx_add64(q, uvec2(1u, 0u));
        if (all(q == uvec2(0u, 0u))) { ovf = true; }
    }
    return BpFxRes(q, ovf);
}
";
const H_SATFIN: &str = "uvec2 bp_fx_satfin(uvec2 mag, bool neg, bool ovf, uvec2 lo, uvec2 hi) {
    let limit = ((neg) ? (bp_fx_neg64(lo)) : (hi));
    let over = ovf || bp_fx_ult64(limit, mag);
    return ((over) ? (((neg) ? (lo) : (hi))) : (((neg) ? (bp_fx_neg64(mag)) : (mag))));
}
";
const H_MULSAT: &str = "uvec2 bp_fx_mulsat(uvec2 a, uvec2 b, uint m, bool rnd, uvec2 lo, uvec2 hi, bool sg) {
    let na = sg && (a.y >> 31u) == 1u;
    let nb = sg && (b.y >> 31u) == 1u;
    let r = bp_fx_umulshrx(((na) ? (bp_fx_neg64(a)) : (a)), ((nb) ? (bp_fx_neg64(b)) : (b)), m, rnd);
    return bp_fx_satfin(r.v, na != nb, r.ovf, lo, hi);
}
";
const H_DIVSAT: &str = "uvec2 bp_fx_divsat(uvec2 a, uvec2 b, uint m, bool rnd, uvec2 lo, uvec2 hi, bool sg) {
    let na = sg && (a.y >> 31u) == 1u;
    let nb = sg && (b.y >> 31u) == 1u;
    let r = bp_fx_udivx(((na) ? (bp_fx_neg64(a)) : (a)), ((nb) ? (bp_fx_neg64(b)) : (b)), m, rnd);
    return bp_fx_satfin(r.v, na != nb, r.ovf, lo, hi);
}
";
const H_MULRND: &str = "uvec2 bp_fx_mulrnd(uvec2 a, uvec2 b, uint m, bool sg) {
    let na = sg && (a.y >> 31u) == 1u;
    let nb = sg && (b.y >> 31u) == 1u;
    let r = bp_fx_umulshrx(((na) ? (bp_fx_neg64(a)) : (a)), ((nb) ? (bp_fx_neg64(b)) : (b)), m, true).v;
    return ((na != nb) ? (bp_fx_neg64(r)) : (r));
}
";
const H_DIVRND: &str = "uvec2 bp_fx_divrnd(uvec2 a, uvec2 b, uint m, bool sg) {
    let na = sg && (a.y >> 31u) == 1u;
    let nb = sg && (b.y >> 31u) == 1u;
    let r = bp_fx_udivx(((na) ? (bp_fx_neg64(a)) : (a)), ((nb) ? (bp_fx_neg64(b)) : (b)), m, true).v;
    return ((na != nb) ? (bp_fx_neg64(r)) : (r));
}
";
const H_ADDSAT: &str = "uvec2 bp_fx_addsat(uvec2 a, uvec2 b, uvec2 lo, uvec2 hi, bool sg) {
    let r = bp_fx_add64(a, b);
    if (sg) {
        let ovf = (((a.y ^ r.y) & (b.y ^ r.y)) >> 31u) == 1u;
        let c = bp_fx_smax64(bp_fx_smin64(r, hi), lo);
        return ((ovf) ? ((((a.y >> 31u) == 1u) ? (lo) : (hi))) : (c));
    }
    return ((bp_fx_ult64(r, a)) ? (hi) : (bp_fx_umin64(r, hi)));
}
";
const H_SUBSAT: &str = "uvec2 bp_fx_subsat(uvec2 a, uvec2 b, uvec2 lo, uvec2 hi, bool sg) {
    let r = bp_fx_sub64(a, b);
    if (sg) {
        let ovf = (((a.y ^ b.y) & (a.y ^ r.y)) >> 31u) == 1u;
        let c = bp_fx_smax64(bp_fx_smin64(r, hi), lo);
        return ((ovf) ? ((((a.y >> 31u) == 1u) ? (lo) : (hi))) : (c));
    }
    return ((bp_fx_ult64(a, b)) ? (lo) : (r));
}
";
const H_DIV_U64: &str = "uvec2 bp_fx_div_u64(uvec2 a, uvec2 b, uint m) { return bp_fx_udivshl64(a, b, m); }
";
const H_DIV_I64: &str = "uvec2 bp_fx_div_i64(uvec2 a, uvec2 b, uint m) {
    let na = (a.y >> 31u) == 1u;
    let nb = (b.y >> 31u) == 1u;
    let q = bp_fx_udivshl64(((na) ? (bp_fx_neg64(a)) : (a)), ((nb) ? (bp_fx_neg64(b)) : (b)), m);
    return ((na != nb) ? (bp_fx_neg64(q)) : (q));
}
";
const H_UREM64: &str = "uvec2 bp_fx_urem64(uvec2 a, uvec2 d) {
    var r = uvec2(0u, 0u);
    for (int i = 63; i >= 0; i = i - 1) {
        let k = uint(i);
        let bit = (((k >= 32u) ? (a.y) : (a.x)) >> (k & 31u)) & 1u;
        let carry = r.y >> 31u;
        r = uvec2((r.x << 1u) | bit, (r.y << 1u) | (r.x >> 31u));
        if (carry != 0u || !bp_fx_ult64(r, d)) { r = bp_fx_sub64(r, d); }
    }
    return r;
}
";
const H_REM_I64: &str = "uvec2 bp_fx_rem_i64(uvec2 a, uvec2 b) {
    let na = (a.y >> 31u) == 1u;
    let nb = (b.y >> 31u) == 1u;
    let r = bp_fx_urem64(((na) ? (bp_fx_neg64(a)) : (a)), ((nb) ? (bp_fx_neg64(b)) : (b)));
    return ((na) ? (bp_fx_neg64(r)) : (r));
}
";
const H_I32TO64: &str = "uvec2 bp_fx_i32to64(int x) { return uvec2(uint(x), ((x < 0) ? (0xffffffffu) : (0u))); }
";
const H_F2RAW64: &str = "uvec2 bp_fx_f2raw64(float x) {
    let m = abs(x);
    let hi = uint(floor(m / 4294967296.0));
    let lo = uint(m - float(hi) * 4294967296.0);
    let r = uvec2(lo, hi);
    return ((x < 0.0) ? (bp_fx_neg64(r)) : (r));
}
";
const H_U64TOF32: &str = "float bp_fx_u64tof32(uvec2 a) { return float(a.y) * 4294967296.0 + float(a.x); }
";
const H_I64TOF32: &str = "float bp_fx_i64tof32(uvec2 a) {
    let n = (a.y >> 31u) == 1u;
    let f = bp_fx_u64tof32(((n) ? (bp_fx_neg64(a)) : (a)));
    return ((n) ? (-f) : (f));
}
";

const H_ROUND_I32: &str = "int bp_fx_round_i32(int v, uint m) {
    if (m == 0u) { return v; }
    let neg = v < 0;
    let mag = uint(((neg) ? (-v) : (v)));
    let mask = ((m >= 32u) ? (0xffffffffu) : ((1u << m) - 1u));
    let r = (mag + (1u << ((m - 1u) & 31u))) & ~mask;
    return int(((neg) ? (0u - r) : (r)));
}
";
const H_ROUND_U32: &str = "uint bp_fx_round_u32(uint v, uint m) {
    if (m == 0u) { return v; }
    let mask = ((m >= 32u) ? (0xffffffffu) : ((1u << m) - 1u));
    return (v + (1u << ((m - 1u) & 31u))) & ~mask;
}
";
const H_ROUND_I64: &str = "uvec2 bp_fx_round_i64(uvec2 v, uint m) {
    if (m == 0u) { return v; }
    let neg = (v.y >> 31u) == 1u;
    let mag = ((neg) ? (bp_fx_neg64(v)) : (v));
    let mask = bp_fx_sub64(bp_fx_shl64(uvec2(1u, 0u), m), uvec2(1u, 0u));
    let r = bp_fx_add64(mag, bp_fx_shl64(uvec2(1u, 0u), m - 1u)) & ~mask;
    return ((neg) ? (bp_fx_neg64(r)) : (r));
}
";
const H_ROUND_U64: &str = "uvec2 bp_fx_round_u64(uvec2 v, uint m) {
    if (m == 0u) { return v; }
    let mask = bp_fx_sub64(bp_fx_shl64(uvec2(1u, 0u), m), uvec2(1u, 0u));
    return bp_fx_add64(v, bp_fx_shl64(uvec2(1u, 0u), m - 1u)) & ~mask;
}
";
const H_SIGNUM64: &str = "uvec2 bp_fx_signum64(uvec2 v, uvec2 one) {
    if (all(v == uvec2(0u, 0u))) { return v; }
    return (((v.y >> 31u) == 1u) ? (bp_fx_neg64(one)) : (one));
}
";

const H_SHL128: &str = "vec4<uint> bp_fx_shl128(vec4<uint> v, uint k) {
    if (k >= 128u) { return vec4<uint>(0u, 0u, 0u, 0u); }
    let w = k >> 5u;
    let b = k & 31u;
    var s = v;
    if (w == 1u) { s = vec4<uint>(0u, v.x, v.y, v.z); }
    else if (w == 2u) { s = vec4<uint>(0u, 0u, v.x, v.y); }
    else if (w == 3u) { s = vec4<uint>(0u, 0u, 0u, v.x); }
    if (b == 0u) { return s; }
    return vec4<uint>(s.x << b, (s.y << b) | (s.x >> (32u - b)), (s.z << b) | (s.y >> (32u - b)), (s.w << b) | (s.z >> (32u - b)));
}
";
const H_ULE128: &str = "bool bp_fx_ule128(vec4<uint> a, vec4<uint> b) {
    if (a.w != b.w) { return a.w < b.w; }
    if (a.z != b.z) { return a.z < b.z; }
    if (a.y != b.y) { return a.y < b.y; }
    return a.x <= b.x;
}
";
const H_SQRT: &str = "uvec2 bp_fx_sqrt(uvec2 a, uint m, bool sg) {
    if (sg && (a.y >> 31u) == 1u) { return uvec2(0u, 0u); }
    let n = bp_fx_shl128(vec4<uint>(a.x, a.y, 0u, 0u), m);
    var x = uvec2(0u, 0u);
    for (int i = 63; i >= 0; i = i - 1) {
        let bit = 1u << (uint(i) & 31u);
        let cand = ((i >= 32) ? (uvec2(x.x, x.y | bit)) : (uvec2(x.x | bit, x.y)));
        if (bp_fx_ule128(bp_fx_umul128(cand, cand), n)) { x = cand; }
    }
    return x;
}
";

const H_ADD128: &str = "vec4<uint> bp_fx_add128(vec4<uint> a, vec4<uint> b) {
    let x = a.x + b.x;
    let c0 = ((x < a.x) ? (1u) : (0u));
    let t1 = a.y + b.y;
    let y = t1 + c0;
    let c1 = ((t1 < a.y) ? (1u) : (0u)) + ((y < t1) ? (1u) : (0u));
    let t2 = a.z + b.z;
    let z = t2 + c1;
    let c2 = ((t2 < a.z) ? (1u) : (0u)) + ((z < t2) ? (1u) : (0u));
    return vec4<uint>(x, y, z, a.w + b.w + c2);
}
vec4<uint> bp_fx_neg128(vec4<uint> a) { return bp_fx_add128(~a, vec4<uint>(1u, 0u, 0u, 0u)); }
";
const H_ASR64: &str = "uvec2 bp_fx_asr64(uvec2 v, uint k) {
    if (k == 0u) { return v; }
    let n = (v.y >> 31u) == 1u;
    let r = bp_fx_lshr64(((n) ? (~v) : (v)), k);
    return ((n) ? (~r) : (r));
}
";
const H_DIVREM128: &str = "vec4<uint> bp_fx_divrem128by64(vec4<uint> n, uvec2 d) {
    var r = uvec2(0u, 0u);
    var q = uvec2(0u, 0u);
    for (int i = 127; i >= 0; i = i - 1) {
        let k = uint(i);
        let limb = ((k >= 64u) ? (((k >= 96u) ? (n.w) : (n.z))) : (((k >= 32u) ? (n.y) : (n.x))));
        let bit = (limb >> (k & 31u)) & 1u;
        r = uvec2((r.x << 1u) | bit, (r.y << 1u) | (r.x >> 31u));
        q = uvec2(q.x << 1u, (q.y << 1u) | (q.x >> 31u));
        if (!bp_fx_ult64(r, d)) { r = bp_fx_sub64(r, d); q.x = q.x | 1u; }
    }
    return vec4<uint>(q.x, q.y, r.x, r.y);
}
";
const H_ATAN_TAB: &str = "var<private> bp_fx_atan: array<uvec2, 60> = array<uvec2, 60>(@ATAN@);
";
const H_SINCOS: &str = "struct BpFxSC { s: uvec2, c: uvec2 }
BpFxSC bp_fx_sincos(uvec2 raw, uint m, bool sg) {
    let neg = sg && (raw.y >> 31u) == 1u;
    let ext = ((neg) ? (0xffffffffu) : (0u));
    var a = vec4<uint>(raw.x, raw.y, ext, ext);
    if (m <= 60u) {
        a = bp_fx_shl128(a, 60u - m);
    } else {
        let sh = ((neg) ? (bp_fx_asr64(raw, m - 60u)) : (bp_fx_lshr64(raw, m - 60u)));
        a = vec4<uint>(sh.x, sh.y, ext, ext);
    }
    let hp = @HP@;
    let t = bp_fx_add128(a, vec4<uint>(@HALFHP@, 0u, 0u));
    let tneg = (t.w >> 31u) == 1u;
    let qr = bp_fx_divrem128by64(((tneg) ? (bp_fx_neg128(t)) : (t)), hp);
    var q = qr.xy;
    if (tneg) { q = bp_fx_neg64(((any(qr.zw != uvec2(0u, 0u))) ? (bp_fx_add64(q, uvec2(1u, 0u))) : (q))); }
    var z = bp_fx_sub64(a.xy, bp_fx_umul128(q, hp).xy);
    var x = @K@;
    var y = uvec2(0u, 0u);
    for (uint i = 0u; i < 60u; i = i + 1u) {
        let dx = bp_fx_asr64(y, i);
        let dy = bp_fx_asr64(x, i);
        let at = bp_fx_atan[i];
        if ((z.y >> 31u) == 0u) {
            x = bp_fx_sub64(x, dx); y = bp_fx_add64(y, dy); z = bp_fx_sub64(z, at);
        } else {
            x = bp_fx_add64(x, dx); y = bp_fx_sub64(y, dy); z = bp_fx_add64(z, at);
        }
    }
    let nx = bp_fx_neg64(x);
    let ny = bp_fx_neg64(y);
    let quad = q.x & 3u;
    if (quad == 0u) { return BpFxSC(y, x); }
    if (quad == 1u) { return BpFxSC(x, ny); }
    if (quad == 2u) { return BpFxSC(ny, nx); }
    return BpFxSC(nx, y);
}
uvec2 bp_fx_down(uvec2 v, uint m) {
    if (m >= 60u) { return bp_fx_shl64(v, m - 60u); }
    let s = 60u - m;
    let neg = (v.y >> 31u) == 1u;
    let q = bp_fx_lshr64(bp_fx_add64(((neg) ? (bp_fx_neg64(v)) : (v)), bp_fx_shl64(uvec2(1u, 0u), s - 1u)), s);
    return ((neg) ? (bp_fx_neg64(q)) : (q));
}
uvec2 bp_fx_sin(uvec2 raw, uint m, bool sg) { return bp_fx_down(bp_fx_sincos(raw, m, sg).s, m); }
uvec2 bp_fx_cos(uvec2 raw, uint m, bool sg) { return bp_fx_down(bp_fx_sincos(raw, m, sg).c, m); }
";

const H_UP128: &str = "vec4<uint> bp_fx_up128(uvec2 raw, uint m, bool sg) {
    let neg = sg && (raw.y >> 31u) == 1u;
    let ext = ((neg) ? (0xffffffffu) : (0u));
    var a = vec4<uint>(raw.x, raw.y, ext, ext);
    if (m <= 60u) {
        a = bp_fx_shl128(a, 60u - m);
    } else {
        let sh = ((neg) ? (bp_fx_asr64(raw, m - 60u)) : (bp_fx_lshr64(raw, m - 60u)));
        a = vec4<uint>(sh.x, sh.y, ext, ext);
    }
    return a;
}
";
const H_DOWN128: &str = "uvec2 bp_fx_down128(vec4<uint> mag, bool neg, uint m) {
    var r = vec4<uint>(0u, 0u, 0u, 0u);
    if (m >= 60u) {
        r = bp_fx_shl128(mag, m - 60u);
    } else {
        let s = 60u - m;
        r = bp_fx_shr128(bp_fx_add128(mag, bp_fx_shl128(vec4<uint>(1u, 0u, 0u, 0u), s - 1u)), s);
    }
    return ((neg) ? (bp_fx_neg64(r.xy)) : (r.xy));
}
";
const H_UDIV128: &str = "vec4<uint> bp_fx_udiv128by64(vec4<uint> n, uvec2 d) {
    var r = uvec2(0u, 0u);
    var q = vec4<uint>(0u, 0u, 0u, 0u);
    for (int i = 127; i >= 0; i = i - 1) {
        let k = uint(i);
        let limb = ((k >= 64u) ? (((k >= 96u) ? (n.w) : (n.z))) : (((k >= 32u) ? (n.y) : (n.x))));
        let bit = (limb >> (k & 31u)) & 1u;
        r = uvec2((r.x << 1u) | bit, (r.y << 1u) | (r.x >> 31u));
        q = vec4<uint>(q.x << 1u, (q.y << 1u) | (q.x >> 31u), (q.z << 1u) | (q.y >> 31u), (q.w << 1u) | (q.z >> 31u));
        if (!bp_fx_ult64(r, d)) { r = bp_fx_sub64(r, d); q.x = q.x | 1u; }
    }
    return q;
}
";
const H_SMULFLOOR60: &str = "uvec2 bp_fx_smulfloor60(uvec2 a, uvec2 b) {
    let na = (a.y >> 31u) == 1u;
    let nb = (b.y >> 31u) == 1u;
    var p = bp_fx_umul128(((na) ? (bp_fx_neg64(a)) : (a)), ((nb) ? (bp_fx_neg64(b)) : (b)));
    let neg = na != nb;
    if (neg) { p = bp_fx_add128(p, vec4<uint>(0xffffffffu, 0x0fffffffu, 0u, 0u)); }
    let r = bp_fx_shr128(p, 60u).xy;
    return ((neg) ? (bp_fx_neg64(r)) : (r));
}
";
const H_TAN: &str = "uvec2 bp_fx_tan(uvec2 raw, uint m, bool sg) {
    let sc = bp_fx_sincos(raw, m, sg);
    if (all(sc.c == uvec2(0u, 0u))) { return uvec2(0u, 0u); }
    let sn = (sc.s.y >> 31u) == 1u;
    let cn = (sc.c.y >> 31u) == 1u;
    let sm = ((sn) ? (bp_fx_neg64(sc.s)) : (sc.s));
    let cm = ((cn) ? (bp_fx_neg64(sc.c)) : (sc.c));
    let q = bp_fx_udiv128by64(bp_fx_shl128(vec4<uint>(sm.x, sm.y, 0u, 0u), 60u), cm);
    return bp_fx_down128(q, sn != cn, m);
}
";
const H_EXP: &str = "uvec2 bp_fx_exp(uvec2 raw, uint m, bool sg) {
    let a = bp_fx_up128(raw, m, sg);
    let an = (a.w >> 31u) == 1u;
    let mag = ((an) ? (bp_fx_neg128(a)) : (a));
    let lim = ((an) ? (43u) : (45u));
    if (!bp_fx_ule128(mag, bp_fx_shl128(vec4<uint>(lim, 0u, 0u, 0u), 60u))) {
        return uvec2(0u, 0u);
    }
    let ln2 = @LN2@;
    let t = bp_fx_add128(a, vec4<uint>(@HALFLN2@, 0u, 0u));
    let tneg = (t.w >> 31u) == 1u;
    let qr = bp_fx_divrem128by64(((tneg) ? (bp_fx_neg128(t)) : (t)), ln2);
    var q = qr.xy;
    if (tneg) { q = bp_fx_neg64(((any(qr.zw != uvec2(0u, 0u))) ? (bp_fx_add64(q, uvec2(1u, 0u))) : (q))); }
    let r = bp_fx_sub64(a.xy, bp_fx_umul128(q, ln2).xy);
    var term = uvec2(0u, 268435456u);
    var sum = term;
    for (uint n = 1u; n <= 24u; n = n + 1u) {
        term = bp_fx_smulfloor60(term, r);
        let tn = (term.y >> 31u) == 1u;
        let dq = bp_fx_udivrem64(((tn) ? (bp_fx_neg64(term)) : (term)), uvec2(n, 0u), 0u).q;
        term = ((tn) ? (bp_fx_neg64(dq)) : (dq));
        sum = bp_fx_add64(sum, term);
        if (all(term == uvec2(0u, 0u))) { break; }
    }
    var v = vec4<uint>(sum.x, sum.y, 0u, 0u);
    if ((q.y >> 31u) == 0u) { v = bp_fx_shl128(v, q.x); } else { v = bp_fx_shr128(v, bp_fx_neg64(q).x); }
    return bp_fx_down128(v, false, m);
}
";
const H_LN: &str = "uvec2 bp_fx_ln(uvec2 raw, uint m, bool sg) {
    if (sg && (raw.y >> 31u) == 1u) { return uvec2(0u, 0u); }
    let x = bp_fx_up128(raw, m, sg);
    if (all(x == vec4<uint>(0u, 0u, 0u, 0u))) { return uvec2(0u, 0u); }
    var p = 0u;
    if (x.w != 0u) { p = 127u - countLeadingZeros(x.w); }
    else if (x.z != 0u) { p = 95u - countLeadingZeros(x.z); }
    else if (x.y != 0u) { p = 63u - countLeadingZeros(x.y); }
    else { p = 31u - countLeadingZeros(x.x); }
    var v = uvec2(0u, 0u);
    if (p >= 60u) { v = bp_fx_shr128(x, p - 60u).xy; } else { v = bp_fx_shl128(x, 60u - p).xy; }
    let one = uvec2(0u, 268435456u);
    let z = bp_fx_udivrem64(bp_fx_sub64(v, one), bp_fx_add64(v, one), 60u).q;
    let z2 = bp_fx_umulshr64(z, z, 60u);
    var term = z;
    var sum = z;
    for (uint n = 3u; n <= 61u; n = n + 2u) {
        term = bp_fx_umulshr64(term, z2, 60u);
        sum = bp_fx_add64(sum, bp_fx_udivrem64(term, uvec2(n, 0u), 0u).q);
        if (all(term == uvec2(0u, 0u))) { break; }
    }
    let e = int(p) - 60;
    var tot = bp_fx_umul128(uvec2(uint(abs(e)), 0u), @LN2@);
    if (e < 0) { tot = bp_fx_neg128(tot); }
    tot = bp_fx_add128(tot, vec4<uint>(sum.x << 1u, (sum.y << 1u) | (sum.x >> 31u), sum.y >> 31u, 0u));
    let tn = (tot.w >> 31u) == 1u;
    return bp_fx_down128(((tn) ? (bp_fx_neg128(tot)) : (tot)), tn, m);
}
";

/// Helper sources in dependency order: (name, text, depends on).
const HELPERS: &[(&str, &str, &[&str])] = &[
    ("umul64", HELPER_UMUL64, &[]),
    ("mul_u32", HELPER_MUL_U32, &["umul64"]),
    ("mul_i32", HELPER_MUL_I32, &["mul_u32"]),
    ("udiv64", HELPER_UDIV64, &[]),
    ("div_u32", HELPER_DIV_U32, &["udiv64"]),
    ("div_i32", HELPER_DIV_I32, &["div_u32"]),
    ("tdiv_i32", HELPER_TDIV_I32, &[]),
    ("add64", H_ADD64, &[]),
    ("neg64", H_NEG64, &[]),
    ("sub64", H_SUB64, &["add64", "neg64"]),
    ("abs64", H_ABS64, &["neg64"]),
    ("ult64", H_ULT64, &[]),
    ("slt64", H_SLT64, &[]),
    ("umin64", H_UMIN64, &["ult64"]),
    ("umax64", H_UMAX64, &["ult64"]),
    ("smin64", H_SMIN64, &["slt64"]),
    ("smax64", H_SMAX64, &["slt64"]),
    ("shl64", H_SHL64, &[]),
    ("lshr64", H_LSHR64, &[]),
    ("tdiv64", H_TDIV64, &["lshr64", "neg64"]),
    ("umul128", H_UMUL128, &["umul64"]),
    ("shr128", H_SHR128, &[]),
    ("umulshr64", H_UMULSHR64, &["umul128", "shr128"]),
    ("umulshrx", H_UMULSHRX, &["umul128", "shr128", "shl64"]),
    ("mul_u64", H_MUL_U64, &["umulshr64"]),
    ("mul_i64", H_MUL_I64, &["umulshr64", "neg64"]),
    ("udivrem64", H_UDIVREM64, &["sub64", "ult64"]),
    ("udivshl64", H_UDIVSHL64, &["udivrem64"]),
    ("udivx", H_UDIVX, &["udivrem64", "umulshrx", "add64"]),
    ("satfin", H_SATFIN, &["neg64", "ult64"]),
    ("mulsat", H_MULSAT, &["umulshrx", "satfin", "neg64"]),
    ("divsat", H_DIVSAT, &["udivx", "satfin", "neg64"]),
    ("mulrnd", H_MULRND, &["umulshrx", "neg64"]),
    ("divrnd", H_DIVRND, &["udivx", "neg64"]),
    ("addsat", H_ADDSAT, &["add64", "ult64", "smin64", "smax64", "umin64"]),
    ("subsat", H_SUBSAT, &["sub64", "ult64", "smin64", "smax64"]),
    ("div_u64", H_DIV_U64, &["udivshl64"]),
    ("div_i64", H_DIV_I64, &["udivshl64", "neg64"]),
    ("urem64", H_UREM64, &["sub64", "ult64"]),
    ("rem_i64", H_REM_I64, &["urem64", "neg64"]),
    ("i32to64", H_I32TO64, &[]),
    ("f2raw64", H_F2RAW64, &["neg64"]),
    ("u64tof32", H_U64TOF32, &[]),
    ("i64tof32", H_I64TOF32, &["u64tof32", "neg64"]),
    ("round_i32", H_ROUND_I32, &[]),
    ("round_u32", H_ROUND_U32, &[]),
    ("round_i64", H_ROUND_I64, &["neg64", "add64", "sub64", "shl64"]),
    ("round_u64", H_ROUND_U64, &["add64", "sub64", "shl64"]),
    ("signum64", H_SIGNUM64, &["neg64"]),
    ("shl128", H_SHL128, &[]),
    ("ule128", H_ULE128, &[]),
    ("sqrt", H_SQRT, &["shl128", "ule128", "umul128"]),
    ("add128", H_ADD128, &[]),
    ("asr64", H_ASR64, &["lshr64"]),
    ("divrem128", H_DIVREM128, &["ult64", "sub64"]),
    ("atan_tab", H_ATAN_TAB, &[]),
    ("sincos", H_SINCOS, &["shl128", "add128", "asr64", "lshr64", "divrem128", "umul128", "atan_tab", "add64", "sub64", "neg64", "shl64"]),
    ("up128", H_UP128, &["shl128", "lshr64", "asr64"]),
    ("down128", H_DOWN128, &["shl128", "shr128", "add128", "neg64"]),
    ("udiv128", H_UDIV128, &["ult64", "sub64"]),
    ("smulfloor60", H_SMULFLOOR60, &["umul128", "add128", "shr128", "neg64"]),
    ("tan", H_TAN, &["sincos", "udiv128", "down128", "shl128", "neg64"]),
    ("exp", H_EXP, &["up128", "down128", "add128", "ule128", "shl128", "shr128", "divrem128", "umul128", "smulfloor60", "udivrem64", "add64", "sub64", "neg64"]),
    ("ln", H_LN, &["up128", "down128", "add128", "shl128", "shr128", "umul128", "umulshr64", "udivrem64", "add64", "sub64"]),
];

impl DeviceEmitter {
    /// The WGSL source of every `bp_fx_*` helper used so far (dependency order).
    pub(super) fn fixed_helpers_glsl(&self) -> String {
        let mut used: std::collections::BTreeSet<&str> = self.fixed_helpers.iter().copied().collect();
        loop {
            let before = used.len();
            for (name, _, deps) in HELPERS {
                if used.contains(name) { used.extend(deps.iter().copied()); }
            }
            if used.len() == before { break; }
        }
        let text: String = HELPERS.iter().filter(|(n, _, _)| used.contains(n)).map(|(_, t, _)| *t).collect();
        if !text.contains('@') { return text; }
        // The CORDIC and ln 2 constants come from the interpreter's own tables (src/fixed_math_core.rs).
        use crate::fixed_math_core as c;
        let atan = c::ATAN.iter().map(|&v| lit64(v)).collect::<Vec<_>>().join(", ");
        let inner = |v: i128| { let l = lit64(v); l[l.find('(').unwrap() + 1..l.len() - 1].to_string() };
        text.replace("@ATAN@", &atan)
            .replace("@HP@", &lit64(c::HALF_PI))
            .replace("@HALFHP@", &inner(c::HALF_PI / 2))
            .replace("@K@", &lit64(c::CORDIC_K))
            .replace("@LN2@", &lit64(c::LN2))
            .replace("@HALFLN2@", &inner(c::LN2 / 2))
    }

    fn use_fixed_helper(&mut self, name: &'static str) { self.fixed_helpers.insert(name); }

    // ── type tracking ───────────────────────────────────────────────────────────────

    fn local_or_field_type(&self, name: &str) -> Option<Type> {
        self.locals.get(name).cloned()
            .or_else(|| self.current_fields.iter().find(|f| f.name == name).map(|f| f.ty.clone()))
    }

    /// Best-effort static type of a scalar expression: just enough to find a fixed-point format
    /// (or tell a float from an integer) for the lowering below.
    pub(super) fn ty_of(&self, e: &Expr) -> Option<Type> {
        match &e.kind {
            ExprKind::Var(n) => self.local_or_field_type(n),
            ExprKind::Field(obj, n) if matches!(&obj.kind, ExprKind::Var(v) if v == "self") => self.local_or_field_type(n),
            ExprKind::Field(obj, n) if matches!(n.as_str(), "epsilon" | "min" | "max") => match &obj.kind {
                ExprKind::Var(v) if self.local_or_field_type(v).is_none() => FixedFmt::from_name(v).map(Type::Fixed),
                _ => None,
            },
            ExprKind::Index(arr, _) => self.ty_of(arr).and_then(|t| array_elem_type(&t).cloned()),
            ExprKind::Cast(_, ty) => Some(ty.clone()),
            ExprKind::Int(_) => Some(Type::Int),
            ExprKind::Float(_) => Some(Type::Float64),
            ExprKind::BinOp(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem, l, r) =>
                self.ty_of(l).filter(|t| fixed_fmt_of_type(t).is_some() || is_float_ty(t))
                    .or_else(|| self.ty_of(r).filter(|t| fixed_fmt_of_type(t).is_some() || is_float_ty(t)))
                    .or_else(|| self.ty_of(l)),
            ExprKind::UnaryOp(UnaryOp::Neg, inner) => self.ty_of(inner),
            ExprKind::MethodCall(obj, m, _) if matches!(m.as_str(), "floor" | "ceil" | "trunc" | "fract" | "abs" | "min" | "max" | "round" | "signum" | "clamp" | "sqrt" | "sin" | "cos" | "tan" | "exp" | "ln"
                | "saturatingAdd" | "saturatingSub" | "saturatingMul" | "saturatingDiv" | "mulRound" | "divRound")
                || wrapping_op(m).is_some()
                && self.fixed_fmt_of(obj).is_some() => self.ty_of(obj),
            ExprKind::MethodCall(obj, m, _) if m == "fromRaw" => match &obj.kind {
                ExprKind::Var(v) if self.local_or_field_type(v).is_none() => FixedFmt::from_name(v).map(Type::Fixed),
                _ => None,
            },
            ExprKind::Call(callee, _) => match &callee.kind {
                ExprKind::Var(n) => self.fn_ret_fmts.get(n).copied().flatten().map(Type::Fixed),
                _ => None,
            },
            ExprKind::MethodCall(obj, m, _) if matches!(&obj.kind, ExprKind::Var(v) if v == "self") =>
                self.fn_ret_fmts.get(&format!("self::{m}")).copied().flatten().map(Type::Fixed),
            _ => None,
        }
    }

    pub(super) fn fixed_fmt_of(&self, e: &Expr) -> Option<FixedFmt> {
        self.ty_of(e).as_ref().and_then(fixed_fmt_of_type)
    }

    /// A format this backend can do; anything else is a compile error (never a silent narrowing).
    fn fixed_supported(&mut self, f: &FixedFmt, e: &Expr) {
        self.check_fixed_format(f, e.line, e.col);
    }

    pub(super) fn check_fixed_format(&mut self, f: &FixedFmt, line: usize, col: usize) {
        if f.width() > 64 {
            let msg = format!(
                "`{}` is not supported on --target wgpu: WGSL has no 64-bit integers; fixed-point formats \
                 are emulated up to 64 bits (e.g. `fixed16_16`, `fixed32_32`, `ufixed0_64`)",
                f.name());
            if !self.errors.iter().any(|e| e.message == msg && e.line == line && e.col == col) {
                self.errors.push(TranspileError::at(msg, line, col));
            }
        }
    }

    // ── literals / operands ─────────────────────────────────────────────────────────

    /// An untyped numeric literal (optionally negated) as the raw integer of `f`.
    pub(super) fn fixed_literal(&mut self, e: &Expr, f: &FixedFmt) -> Option<String> {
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
            Some(r) if is64(f) => lit64(r),
            Some(r) => if f.signed { format!("int({r})") } else { format!("{r}u") },
            None => {
                self.errors.push(TranspileError::at(
                    format!("literal out of range for {} (range [{}, {}])",
                        f.name(), f.format_exact(f.min_raw()), f.format_exact(f.max_raw())),
                    e.line, e.col));
                zero_const(f)
            }
        })
    }

    /// Operand of a fixed-point operation: a bare literal folds to the raw integer.
    pub(super) fn fixed_operand(&mut self, e: &Expr, f: &FixedFmt) -> String {
        match self.fixed_literal(e, f) {
            Some(s) => s,
            None => self.expr(e),
        }
    }

    // ── operators ───────────────────────────────────────────────────────────────────

    pub(super) fn fixed_binop_fmt(&self, op: &BinOp, l: &Expr, r: &Expr) -> Option<FixedFmt> {
        if !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem
            | BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq) {
            return None;
        }
        self.fixed_fmt_of(l).or_else(|| self.fixed_fmt_of(r))
    }

    pub(super) fn fixed_binop(&mut self, op: &BinOp, l: &Expr, r: &Expr, f: &FixedFmt, e: &Expr) -> String {
        self.fixed_supported(f, e);
        let a = self.fixed_operand(l, f);
        let b = self.fixed_operand(r, f);
        let m = f.m;
        if is64(f) { return self.fixed_binop64(op, &a, &b, f); }
        match op {
            BinOp::Add => wrap(f, format!("({a} + {b})")),
            BinOp::Sub => wrap(f, format!("({a} - {b})")),
            BinOp::Rem => wrap(f, format!("({a} % {b})")),
            BinOp::Mul if f.width() >= 32 => {
                let h = if f.signed { "mul_i32" } else { "mul_u32" };
                self.use_fixed_helper(h);
                format!("bp_fx_{h}({a}, {b}, {m}u)")
            }
            // `/`, never `>>`: the quotient truncates toward zero, an arithmetic shift would floor.
            BinOp::Mul => match pow2_lit(f, m) {
                Some(p) => wrap(f, format!("(({a} * {b}) / {p})")),
                None => unreachable!("W < 32 implies M < 32"),
            },
            BinOp::Div if f.width() >= 32 => {
                let h = if f.signed { "div_i32" } else { "div_u32" };
                self.use_fixed_helper(h);
                format!("bp_fx_{h}({a}, {b}, {m}u)")
            }
            BinOp::Div => wrap(f, format!("({} / {b})", shl(f, &format!("({a})"), m))),
            cmp => format!("({a} {} {b})", binop_glsl(cmp)),
        }
    }

    fn fixed_binop64(&mut self, op: &BinOp, a: &str, b: &str, f: &FixedFmt) -> String {
        let m = f.m;
        let sg = f.signed;
        let (lt, ltname) = if sg { ("bp_fx_slt64", "slt64") } else { ("bp_fx_ult64", "ult64") };
        let call = |this: &mut Self, name: &'static str, text: String| { this.use_fixed_helper(name); text };
        match op {
            BinOp::Add => call(self, "add64", format!("bp_fx_add64({a}, {b})")),
            BinOp::Sub => call(self, "sub64", format!("bp_fx_sub64({a}, {b})")),
            BinOp::Rem if sg => call(self, "rem_i64", format!("bp_fx_rem_i64({a}, {b})")),
            BinOp::Rem => call(self, "urem64", format!("bp_fx_urem64({a}, {b})")),
            BinOp::Mul if sg => call(self, "mul_i64", format!("bp_fx_mul_i64({a}, {b}, {m}u)")),
            BinOp::Mul => call(self, "mul_u64", format!("bp_fx_mul_u64({a}, {b}, {m}u)")),
            BinOp::Div if sg => call(self, "div_i64", format!("bp_fx_div_i64({a}, {b}, {m}u)")),
            BinOp::Div => call(self, "div_u64", format!("bp_fx_div_u64({a}, {b}, {m}u)")),
            BinOp::Eq => format!("all({a} == {b})"),
            BinOp::NotEq => format!("any({a} != {b})"),
            BinOp::Lt => call(self, ltname, format!("{lt}({a}, {b})")),
            BinOp::Gt => call(self, ltname, format!("{lt}({b}, {a})")),
            BinOp::LtEq => call(self, ltname, format!("!{lt}({b}, {a})")),
            BinOp::GtEq => call(self, ltname, format!("!{lt}({a}, {b})")),
            _ => unreachable!("fixed_binop_fmt filters the operators"),
        }
    }

    /// `l op r` with already-lowered operand text for `l` (a method receiver) and an expression `r`.
    fn fixed_binop_exprs(&mut self, op: &BinOp, l: &Expr, r: &Expr, f: &FixedFmt, e: &Expr) -> String {
        self.fixed_binop(op, l, r, f, e)
    }

    pub(super) fn fixed_neg(&mut self, operand: &Expr, f: &FixedFmt, e: &Expr) -> String {
        self.fixed_supported(f, e);
        let v = self.expr(operand);
        if is64(f) {
            self.use_fixed_helper("neg64");
            return format!("bp_fx_neg64({v})");
        }
        if f.signed { wrap(f, format!("(-{v})")) } else { wrap(f, format!("(0u - {v})")) }
    }

    /// `x.raw`, `fixed16_16.epsilon` / `.min` / `.max`.
    pub(super) fn fixed_field(&mut self, obj: &Expr, field: &str, e: &Expr) -> Option<String> {
        if let ExprKind::Var(v) = &obj.kind {
            if let Some(f) = FixedFmt::from_name(v) {
                if self.local_or_field_type(v).is_some() { return None; }
                self.fixed_supported(&f, e);
                let raw = match field {
                    "epsilon" => 1,
                    "min" => f.min_raw(),
                    "max" => f.max_raw(),
                    _ => return None,
                };
                if is64(&f) { return Some(lit64(raw)); }
                return Some(if f.signed { format!("int({raw})") } else { format!("{raw}u") });
            }
        }
        if field == "raw" {
            if let Some(f) = self.fixed_fmt_of(obj) {
                self.fixed_supported(&f, e);
                // `.raw` is an `int` (32-bit on this target); an unsigned 32-bit raw above 2^31 wraps.
                let o = self.expr(obj);
                if is64(&f) { return Some(format!("int(({o}).x)")); }
                return Some(if f.signed { o } else { format!("int({o})") });
            }
        }
        None
    }

    pub(super) fn fixed_method_applies(&self, obj: &Expr) -> bool {
        if let ExprKind::Var(v) = &obj.kind {
            if FixedFmt::from_name(v).is_some() && self.local_or_field_type(v).is_none() { return true; }
        }
        self.fixed_fmt_of(obj).is_some()
    }

    /// `x` truncated toward zero to an integer multiple of `2^M`'s quotient: `trunc(x / 2^M)` as raw-typed.
    fn fixed_trunc_div(&mut self, f: &FixedFmt, v: &str, k: u32) -> String {
        if k == 0 { return v.to_string(); }
        if is64(f) {
            return if f.signed {
                self.use_fixed_helper("tdiv64");
                format!("bp_fx_tdiv64({v}, {k}u)")
            } else {
                self.use_fixed_helper("lshr64");
                format!("bp_fx_lshr64({v}, {k}u)")
            };
        }
        if f.signed {
            if f.width() >= 32 {
                self.use_fixed_helper("tdiv_i32");
                format!("bp_fx_tdiv_int({v}, {k}u)")
            } else {
                format!("({v} / {})", 1u64 << k)
            }
        } else if k >= 32 {
            "0u".to_string()
        } else {
            format!("({v} >> {k}u)")
        }
    }

    pub(super) fn fixed_method(&mut self, obj: &Expr, method: &str, args: &[Arg], e: &Expr) -> String {
        // `fixed16_16.fromRaw(n)`
        if let ExprKind::Var(v) = &obj.kind {
            if let Some(f) = FixedFmt::from_name(v) {
                if self.local_or_field_type(v).is_none() {
                    self.fixed_supported(&f, e);
                    if let ("fromRaw", [a]) = (method, args) {
                        let n = self.expr(&a.value);
                        if is64(&f) {
                            let unsigned = self.ty_of(&a.value).as_ref().is_some_and(is_unsigned_int_ty);
                            return self.int_to_raw64(&n, unsigned);
                        }
                        return wrap(&f, format!("{}({n})", raw_t(&f)));
                    }
                    return self.fixed_gpu_error(&f, method, e);
                }
            }
        }
        let f = self.fixed_fmt_of(obj).unwrap();
        self.fixed_supported(&f, e);
        let o = self.expr(obj);
        let m = f.m;
        if let ("sqrt", []) = (method, args) {
            let a64 = self.raw_to64(&f, &o);
            self.use_fixed_helper("sqrt");
            let call = format!("bp_fx_sqrt({a64}, {m}u, {})", f.signed);
            return self.narrow64(&f, call);
        }
        if let ("sin" | "cos" | "tan" | "exp" | "ln", []) = (method, args) {
            let a64 = self.raw_to64(&f, &o);
            self.use_fixed_helper(match method { "sin" | "cos" => "sincos", "tan" => "tan", "exp" => "exp", _ => "ln" });
            let call = format!("bp_fx_{method}({a64}, {m}u, {})", f.signed);
            return self.narrow64(&f, call);
        }
        if let ("saturatingAdd" | "saturatingSub" | "saturatingMul" | "saturatingDiv" | "mulRound" | "divRound", [a]) = (method, args) {
            let b = self.fixed_operand(&a.value, &f);
            return self.fixed_policy_op(&f, method, &o, &b);
        }
        if is64(&f) { return self.fixed_method64(&f, &o, method, args, e); }
        let mask: u32 = if m >= 32 { u32::MAX } else { (1u32 << m) - 1 };
        let inv = bits_const(&f, !mask);
        let maskc = bits_const(&f, mask);
        match (method, args) {
            ("floor", []) => format!("({o} & {inv})"),
            ("ceil", []) => wrap(&f, format!("(({o} + {maskc}) & {inv})")),
            ("trunc", []) => {
                let q = self.fixed_trunc_div(&f, &o, m);
                shl(&f, &q, m)
            }
            ("fract", []) => {
                let q = self.fixed_trunc_div(&f, &o, m);
                wrap(&f, format!("({o} - {})", shl(&f, &q, m)))
            }
            ("abs", []) if f.signed => wrap(&f, format!("abs({o})")),
            ("abs", []) => o,
            ("round", []) => {
                let h = if f.signed { "round_i32" } else { "round_u32" };
                self.use_fixed_helper(h);
                wrap(&f, format!("bp_fx_{h}({o}, {m}u)"))
            }
            ("signum", []) if f.signed => wrap(&f, format!("(sign({o}) * {})", bits_const(&f, 1u32.checked_shl(m).unwrap_or(0)))),
            ("signum", []) => format!("/*select*/(0u, {}, {o} != 0u)", bits_const(&f, 1u32.checked_shl(m).unwrap_or(0))),
            ("clamp", [lo, hi]) => {
                let l = self.fixed_operand(&lo.value, &f);
                let h = self.fixed_operand(&hi.value, &f);
                format!("clamp({o}, {l}, {h})")
            }
            (op, [a]) if wrapping_op(op).is_some() => {
                // Overflow already wraps on this target: `wrappingAdd` is `+`, and so on.
                let bin = wrapping_op(op).unwrap();
                self.fixed_binop_exprs(&bin, obj, &a.value, &f, e)
            }
            ("min" | "max", [a]) => {
                let b = self.fixed_operand(&a.value, &f);
                format!("{method}({o}, {b})")
            }
            _ => self.fixed_gpu_error(&f, method, e),
        }
    }

    /// `saturating{Add,Sub,Mul,Div}`, `mulRound`, `divRound` for every width: the operands are
    /// extended to 64-bit limb pairs, the exact result is formed on the magnitudes with an overflow
    /// flag (`bp_fx_*sat`), clamped to the format's range (saturating) or wrapped (the round
    /// variants, where the CPU reports an overflow error), then narrowed back.
    fn fixed_policy_op(&mut self, f: &FixedFmt, method: &str, a: &str, b: &str) -> String {
        let a64 = self.raw_to64(f, a);
        let b64 = self.raw_to64(f, b);
        let (lo, hi) = (lit64(f.min_raw()), lit64(f.max_raw()));
        let (sg, m) = (f.signed, f.m);
        let (helper, call): (&'static str, String) = match method {
            "saturatingAdd" => ("addsat", format!("bp_fx_addsat({a64}, {b64}, {lo}, {hi}, {sg})")),
            "saturatingSub" => ("subsat", format!("bp_fx_subsat({a64}, {b64}, {lo}, {hi}, {sg})")),
            "saturatingMul" => ("mulsat", format!("bp_fx_mulsat({a64}, {b64}, {m}u, false, {lo}, {hi}, {sg})")),
            "saturatingDiv" => ("divsat", format!("bp_fx_divsat({a64}, {b64}, {m}u, false, {lo}, {hi}, {sg})")),
            "mulRound" => ("mulrnd", format!("bp_fx_mulrnd({a64}, {b64}, {m}u, {sg})")),
            _ => ("divrnd", format!("bp_fx_divrnd({a64}, {b64}, {m}u, {sg})")),
        };
        self.use_fixed_helper(helper);
        self.narrow64(f, call)
    }

    /// An `int` expression sign-/zero-extended to a 64-bit raw pattern.
    fn int_to_raw64(&mut self, n: &str, unsigned: bool) -> String {
        if unsigned { format!("uvec2(uint({n}), 0u)") }
        else { self.use_fixed_helper("i32to64"); format!("bp_fx_i32to64(int({n}))") }
    }

    /// A raw of format `from` (any width) as a 64-bit limb pair, sign-/zero-extended.
    fn raw_to64(&mut self, from: &FixedFmt, v: &str) -> String {
        if is64(from) { v.to_string() }
        else if from.signed { self.use_fixed_helper("i32to64"); format!("bp_fx_i32to64({v})") }
        else { format!("uvec2({v}, 0u)") }
    }

    /// The low bits of a 64-bit limb pair as `to`'s raw (re-narrowed below 32 bits).
    fn narrow64(&mut self, to: &FixedFmt, w: String) -> String {
        if is64(to) { return w; }
        let lo = if to.signed { format!("int(({w}).x)") } else { format!("({w}).x") };
        wrap(to, lo)
    }

    fn fixed_method64(&mut self, f: &FixedFmt, o: &str, method: &str, args: &[Arg], e: &Expr) -> String {
        let m = f.m;
        let mask: u64 = if m >= 64 { u64::MAX } else { (1u64 << m) - 1 };
        let inv = lit64((!mask) as i128);
        let maskc = lit64(mask as i128);
        match (method, args) {
            ("floor", []) => format!("({o} & {inv})"),
            ("ceil", []) => { self.use_fixed_helper("add64"); format!("(bp_fx_add64({o}, {maskc}) & {inv})") }
            ("trunc", []) => {
                let q = self.fixed_trunc_div(f, o, m);
                self.use_fixed_helper("shl64");
                format!("bp_fx_shl64({q}, {m}u)")
            }
            ("fract", []) => {
                let q = self.fixed_trunc_div(f, o, m);
                self.use_fixed_helper("shl64");
                self.use_fixed_helper("sub64");
                format!("bp_fx_sub64({o}, bp_fx_shl64({q}, {m}u))")
            }
            ("abs", []) if f.signed => { self.use_fixed_helper("abs64"); format!("bp_fx_abs64({o})") }
            ("abs", []) => o.to_string(),
            ("round", []) => {
                let h: &'static str = if f.signed { "round_i64" } else { "round_u64" };
                self.use_fixed_helper(h);
                format!("bp_fx_{h}({o}, {m}u)")
            }
            ("signum", []) => {
                let one = lit64(1i128.checked_shl(m).unwrap_or(0));
                if f.signed {
                    self.use_fixed_helper("signum64");
                    format!("bp_fx_signum64({o}, {one})")
                } else {
                    format!("/*select*/(uvec2(0u, 0u), {one}, any({o} != uvec2(0u, 0u)))")
                }
            }
            ("clamp", [lo, hi]) => {
                let l = self.fixed_operand(&lo.value, f);
                let h = self.fixed_operand(&hi.value, f);
                let (mn, mx): (&'static str, &'static str) = if f.signed { ("smin64", "smax64") } else { ("umin64", "umax64") };
                self.use_fixed_helper(mn);
                self.use_fixed_helper(mx);
                format!("bp_fx_{mn}(bp_fx_{mx}({o}, {l}), {h})")
            }
            (op, [a]) if wrapping_op(op).is_some() => {
                let bin = wrapping_op(op).unwrap();
                let b = self.fixed_operand(&a.value, f);
                self.fixed_binop64(&bin, o, &b, f)
            }
            ("min" | "max", [a]) => {
                let b = self.fixed_operand(&a.value, f);
                let name: &'static str = match (method, f.signed) {
                    ("min", true) => "smin64", ("max", true) => "smax64",
                    ("min", false) => "umin64", _ => "umax64",
                };
                self.use_fixed_helper(name);
                format!("bp_fx_{name}({o}, {b})")
            }
            _ => self.fixed_gpu_error(f, method, e),
        }
    }

    /// `x as T` between a 64-bit format and another fixed-point format.
    fn fixed_cast64(&mut self, from: &FixedFmt, to: &FixedFmt, v: &str) -> String {
        let w = self.raw_to64(from, v);
        let shifted = if to.m >= from.m {
            if to.m == from.m { w } else { self.use_fixed_helper("shl64"); format!("bp_fx_shl64({w}, {}u)", to.m - from.m) }
        } else {
            // A narrower signed source was sign-extended, so the 64-bit signed truncation is right.
            let ext = FixedFmt { signed: from.signed, n: 64 - from.m, m: from.m };
            self.fixed_trunc_div(&ext, &w, from.m - to.m)
        };
        self.narrow64(to, shifted)
    }

    fn fixed_gpu_error(&mut self, f: &FixedFmt, method: &str, e: &Expr) -> String {
        self.errors.push(TranspileError::at(
            format!("`{}.{}(..)` is not supported on --target wgpu: fixed-point kernels support \
                     `+ - * / %`, comparisons, `as` casts, `.raw`, `fromRaw`, `floor`, `ceil`, `round`, `trunc`, `fract`, \
                     `abs`, `signum`, `min`, `max`, `clamp`, `wrapping{{Add,Sub,Mul,Div}}`, `saturating{{Add,Sub,Mul,Div}}`, \
                     `mulRound`, `divRound`, `sqrt`, `sin`, `cos`, `tan`, `exp` and `ln`; the `checked*` \
                     variants (which return an optional) are CPU-only", f.name(), method),
            e.line, e.col));
        "0".to_string()
    }

    // ── casts ───────────────────────────────────────────────────────────────────────

    /// `x as T` where `x` or `T` is fixed-point.
    pub(super) fn fixed_cast(&mut self, inner: &Expr, ty: &Type, e: &Expr) -> String {
        let src = self.fixed_fmt_of(inner);
        if let Some(to) = fixed_fmt_of_type(ty) {
            self.fixed_supported(&to, e);
            if let Some(lit) = self.fixed_literal(inner, &to) { return lit; }
            let v = self.expr(inner);
            if let Some(from) = src {
                self.fixed_supported(&from, e);
                if is64(&from) || is64(&to) { return self.fixed_cast64(&from, &to, &v); }
                let wide = if to.m >= from.m {
                    // Left shift (exact modulo 2^32, which the re-narrowing below makes exact modulo 2^W).
                    shl(&from, &v, to.m - from.m)
                } else {
                    self.fixed_trunc_div(&from, &v, from.m - to.m)
                };
                return wrap(&to, reinterpret(&from, &to, wide));
            }
            let is_float = self.ty_of(inner).as_ref().map(is_float_ty).unwrap_or(false)
                || self.wgsl_is_float_expr(inner);
            let scale = 2f64.powi(to.m as i32);
            if is64(&to) {
                if is_float {
                    self.use_fixed_helper("f2raw64");
                    return format!("bp_fx_f2raw64(float({v}) * {scale:.1})");
                }
                let unsigned = self.ty_of(inner).as_ref().is_some_and(is_unsigned_int_ty);
                let w = self.int_to_raw64(&v, unsigned);
                return if to.m == 0 { w } else {
                    self.use_fixed_helper("shl64");
                    format!("bp_fx_shl64({w}, {}u)", to.m)
                };
            }
            return if is_float {
                // float -> fixed truncates toward zero (WGSL's float -> int conversion does too).
                wrap(&to, format!("{}(float({v}) * {scale:.1})", raw_t(&to)))
            } else {
                wrap(&to, shl(&to, &format!("{}({v})", raw_t(&to)), to.m))
            };
        }
        // fixed -> int / float
        let from = src.unwrap();
        self.fixed_supported(&from, e);
        let v = self.expr(inner);
        let dst = glsl_type(ty);
        if is_float_ty(ty) {
            let scale = 2f64.powi(from.m as i32);
            if is64(&from) {
                let h = if from.signed { "i64tof32" } else { "u64tof32" };
                self.use_fixed_helper(h);
                return format!("{dst}(bp_fx_{h}({v}) / {scale:.1})");
            }
            format!("{dst}(float({v}) / {scale:.1})")
        } else if is64(&from) {
            let q = self.fixed_trunc_div(&from, &v, from.m);
            format!("{dst}(({q}).x)")
        } else {
            let q = self.fixed_trunc_div(&from, &v, from.m);
            format!("{dst}({q})")
        }
    }

    /// `kernel local array` initializer element: literals fold against the array's fixed element.
    pub(super) fn fixed_array_elem(&mut self, inner: &Type, v: &Expr) -> String {
        match fixed_fmt_of_type(inner) {
            Some(f) => self.fixed_operand(v, &f),
            None => self.expr(v),
        }
    }

    /// Rejects a device function whose parameter / return type is a format this backend cannot lower.
    pub(super) fn check_fixed_signature(&mut self, params: &[Param], ret: Option<&Type>, line: usize, col: usize) {
        for p in params {
            if let Some(f) = p.ty.as_ref().and_then(fixed_fmt_of_type) { self.check_fixed_format(&f, p.line, p.col); }
        }
        if let Some(f) = ret.and_then(fixed_fmt_of_type) { self.check_fixed_format(&f, line, col); }
    }

    /// Reports (once per field) fixed-point kernel fields this backend cannot lower.
    pub(super) fn check_fixed_fields(&mut self, decl: &KernelDecl) {
        for f in &decl.fields {
            let elem = array_elem_type(&f.ty).unwrap_or(&f.ty);
            let Some(fmt) = fixed_fmt_of_type(elem) else { continue };
            self.check_fixed_format(&fmt, f.line, f.col);
            if matches!(f.qual, GpuQual::ActorGlobal | GpuQual::ActorUnified) {
                self.errors.push(TranspileError::at(format!(
                    "kernel {}: `'actor` buffer field '{}' of fixed-point type {} is not supported on --target wgpu \
                     (WGSL atomics exist only for 32-bit `i32`/`u32`; there is no fixed-point atomic)",
                    decl.name, f.name, fmt.name()), f.line, f.col));
            }
        }
    }
}
