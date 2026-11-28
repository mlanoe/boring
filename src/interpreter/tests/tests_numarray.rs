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

// Regression coverage for `Value::IntArray`/`Value::FloatArray` — the packed
// `[int]`/`[float]` representations (one real `i64`/`f64` per element instead of
// one full `Value`, 352 bytes on a 64-bit target) added as the documented
// follow-up to `Value::ByteArray`'s `[uint8]` packing. See their doc comments in
// `interpreter/mod.rs` and `tests_bytearray.rs`'s own header comment for the
// `[uint8]` precedent this mirrors.

use super::{run, get_var};
use super::*;

#[test]
fn intarray_typed_literal_and_comprehension_pack() {
    let src = r#"
let [int] lit = [1, 2, 3]
let [int] comp = [i * 2 for i in 0..<4]
let [float] flit = [1.0, 2.5, 3.0]
let [float] fcomp = [i as float for i in 0..<4]
"#;
    let (interp, res) = run(src);
    res.expect("no runtime error");
    assert!(matches!(get_var(&interp, "lit"), Value::IntArray(_)),
        "a `[int]`-typed array literal should be coerced into a packed IntArray");
    assert!(matches!(get_var(&interp, "comp"), Value::IntArray(_)),
        "a `[int]`-typed comprehension result should be coerced into a packed IntArray");
    assert!(matches!(get_var(&interp, "flit"), Value::FloatArray(_)),
        "a `[float]`-typed array literal should be coerced into a packed FloatArray");
    assert!(matches!(get_var(&interp, "fcomp"), Value::FloatArray(_)),
        "a `[float]`-typed comprehension result should be coerced into a packed FloatArray");
}

#[test]
fn intarray_push_index_assign_and_equality() {
    let src = r#"
var [int] buf = []
buf.push(10)
buf.push(20)
buf.push(30)
buf[1] = 99
let _len = buf.length
let _eq_true = (buf == [10, 99, 30])
let _eq_false = (buf == [1, 2, 3])
"#;
    let (interp, res) = run(src);
    res.expect("no runtime error");
    assert_eq!(get_var(&interp, "_len"), Value::Int(3));
    assert_eq!(get_var(&interp, "_eq_true"), Value::Bool(true));
    assert_eq!(get_var(&interp, "_eq_false"), Value::Bool(false));
    assert!(matches!(get_var(&interp, "buf"), Value::IntArray(_)),
        "push/index-assign on a [int] array should keep it a packed IntArray");
}

#[test]
fn floatarray_push_index_assign_and_equality() {
    let src = r#"
var [float] buf = []
buf.push(1.5)
buf.push(2.5)
buf.push(3.5)
buf[1] = 9.5
let _len = buf.length
let _eq_true = (buf == [1.5, 9.5, 3.5])
let _eq_false = (buf == [1.0, 2.0, 3.0])
"#;
    let (interp, res) = run(src);
    res.expect("no runtime error");
    assert_eq!(get_var(&interp, "_len"), Value::Int(3));
    assert_eq!(get_var(&interp, "_eq_true"), Value::Bool(true));
    assert_eq!(get_var(&interp, "_eq_false"), Value::Bool(false));
    assert!(matches!(get_var(&interp, "buf"), Value::FloatArray(_)),
        "push/index-assign on a [float] array should keep it a packed FloatArray");
}

#[test]
fn intarray_slice_stays_packed() {
    let src = r#"
let [int] xs = [10, 20, 30, 40, 50]
let _slice = xs[1..<4]
"#;
    let (interp, res) = run(src);
    res.expect("no runtime error");
    match get_var(&interp, "_slice") {
        Value::IntArray(s) => assert_eq!(s.as_slice(), &[20, 30, 40]),
        other => panic!("expected a slice of an IntArray to stay an IntArray, got {}", other.type_name()),
    }
}

#[test]
fn intarray_for_loop_sum_min_max() {
    // Exercises `collect_iterable` (for-loop), and the free-function builtins
    // (`sum`/`min`/`max`), which all need an explicit `IntArray`/`FloatArray` arm
    // — without one they'd silently misbehave (`sum`/`min`/`max` erroring, a
    // `for` loop seeing zero elements) instead of a compile error, since a
    // packed array's `type_name()` is still "Array".
    let src = r#"
let [int] xs = [3, 1, 4, 1, 5]
var total = 0
for x in xs:
    total += x
let _loop_sum = total
let _sum = sum(xs)
let _min = min(xs)
let _max = max(xs)
let [float] fs = [3.0, 1.0, 4.0]
let _fsum = sum(fs)
let _fmin = min(fs)
let _fmax = max(fs)
"#;
    let (interp, res) = run(src);
    res.expect("no runtime error");
    assert_eq!(get_var(&interp, "_loop_sum"), Value::Int(14));
    assert_eq!(get_var(&interp, "_sum"), Value::Int(14));
    assert_eq!(get_var(&interp, "_min"), Value::Int(1));
    assert_eq!(get_var(&interp, "_max"), Value::Int(5));
    assert_eq!(get_var(&interp, "_fsum"), Value::Float64(8.0));
    assert_eq!(get_var(&interp, "_fmin"), Value::Float64(1.0));
    assert_eq!(get_var(&interp, "_fmax"), Value::Float64(4.0));
}

#[test]
fn intarray_concat_with_plain_array_literal() {
    // Regression: a literal RHS (`args + [x]`) never goes through `coerce_to_type`,
    // so it stays a plain `Value::Array` even when the LHS is a packed `IntArray` —
    // found via `tests/cases/optional_reuse_and_array_concat.br` while verifying
    // this feature (a `[int]` parameter concatenated with a fresh literal failed
    // with "cannot add Array and Array").
    let src = r#"
def [int] extend([int] args, int x):
    args + [x]

let _result = extend([1, 2], 3)
"#;
    let (interp, res) = run(src);
    res.expect("no runtime error");
    match get_var(&interp, "_result") {
        Value::Array(a) => assert_eq!(a.as_ref(), &[Value::Int(1), Value::Int(2), Value::Int(3)]),
        Value::IntArray(a) => assert_eq!(a.as_slice(), &[1, 2, 3]),
        other => panic!("expected an int array, got {}", other.type_name()),
    }
}

#[test]
fn intarray_flatten_and_zip_see_through_packing() {
    let src = r#"
let [[int]] nested = [[1, 2], [3], [4, 5]]
let _flat = nested.flat()
let [int] a = [1, 2, 3]
let [int] b = [10, 20, 30]
let _zipped = a.zip(b)
"#;
    let (interp, res) = run(src);
    res.expect("no runtime error");
    let flat = get_var(&interp, "_flat");
    let flat = match &flat {
        Value::Array(v) => v.iter().map(|x| match x { Value::Int(n) => *n, other => panic!("{other:?}") }).collect::<Vec<_>>(),
        other => panic!("expected flat() to return an array, got {}", other.type_name()),
    };
    assert_eq!(flat, vec![1, 2, 3, 4, 5]);

    let zipped = get_var(&interp, "_zipped");
    let Value::Array(pairs) = zipped else { panic!("expected zip() to return an array") };
    assert_eq!(pairs.len(), 3);
    assert_eq!(pairs[0], Value::Tuple(vec![Value::Int(1), Value::Int(10)]));
    assert_eq!(pairs[2], Value::Tuple(vec![Value::Int(3), Value::Int(30)]));
}

#[test]
fn intarray_stays_packed_at_scale() {
    // Same rationale as `tests_bytearray.rs`'s own at-scale test: a tiny fixture
    // wouldn't catch a regression back to one `Value` per element, since that's
    // purely a constant-factor-at-scale memory issue, invisible on 3 elements.
    const N: i64 = 2_000_000;
    let src = format!(r#"
let [int] xs = [i for i in 0..<{N}]
let _len = xs.length
let _first = xs[0]
let _last = xs[xs.length - 1]
"#);
    let (interp, res) = run(&src);
    res.expect("no runtime error building/indexing a large [int] array");
    assert_eq!(get_var(&interp, "_len"), Value::Int(N));
    assert_eq!(get_var(&interp, "_first"), Value::Int(0));
    assert_eq!(get_var(&interp, "_last"), Value::Int(N - 1));
    match get_var(&interp, "xs") {
        Value::IntArray(xs) => assert_eq!(xs.len(), N as usize),
        other => panic!("expected a large [int] array to stay a packed IntArray, got {}", other.type_name()),
    }
}
