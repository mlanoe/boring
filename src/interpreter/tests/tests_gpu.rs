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

use super::{run, get_var};
use super::*;

// ─── kernel struct declaration ───────────────────────────────────────────────

#[test]
fn test_kernel_decl_registers_in_env() {
    let src = r#"
kernel Scale:
    mut [float]'unified buf
    let int'unified     n

    init([float]'unified data, int size):
        buf = data
        n   = size
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = interp.global.borrow().get("Scale");
    assert!(matches!(val, Some(Value::KernelStruct { .. })), "Scale should be a KernelStruct");
}

// ─── kernel instantiation ────────────────────────────────────────────────────

#[test]
fn test_kernel_instantiation() {
    let src = r#"
kernel Scale:
    mut [float]'unified buf
    let int'unified     n

    init([float]'unified data, int size):
        buf = data
        n   = size

let data = [1.0, 2.0, 3.0]
let _result = Scale(data, 3)
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    assert!(matches!(val, Value::Object(_)), "Scale() should return an Object");
    if let Value::Object(inner) = val {
        let fields = inner.borrow().fields.clone();
        let n = fields.iter().find(|(k, _)| k == "n").map(|(_, v)| v.clone());
        assert_eq!(n, Some(Value::Int(3)));
    }
}

// ─── kernel: block — basic execution ────────────────────────────────────────

#[test]
fn test_kernel_block_runs_entry_point() {
    let src = r#"
kernel Identity:
    mut [float]'unified buf

    init([float]'unified data):
        buf = data

    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 1.0

let data = [10.0, 20.0]
mut k = Identity(data)
kernel:
    k(block = 2)
let _result = k.buf[0]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_result"), Value::Float64(10.0));
}

// ─── atomic min/max/swap/cas — read-modify-write, returns the OLD value ──────

#[test]
fn test_kernel_atomic_method_calls_min_max_swap_cas() {
    // `arr[i].min/max/swap/cas(...)` mirrors the atomicMin/Max/Exch/CAS
    // intrinsics the transpiler backends emit for the same call shape on an
    // `'actor'global`/`'actor'unified` field — the interpreter doesn't check
    // the qualifier (same precedent as `+=`/`-=`/etc. on any array element,
    // already correct here via ordinary compound-assign desugaring with no
    // special-cased atomicity, ordinary sequential simulation being enough).
    // `self.assign` (the exact write-back `+=` already relies on) does the
    // mutation; the method call itself evaluates to the value *before* it.
    let src = r#"
kernel Ops:
    mut [int]'actor'global counts

    init([int]'actor'global data):
        counts = data

    def ():
        # .min/.max/.swap/.cas all return the previous value -- the checker
        # requires a non-void return value be explicitly bound or discarded.
        _ = counts[0].min(3)
        _ = counts[1].max(3)
        _ = counts[2].swap(99)
        _ = counts[3].cas(5, 42)
        _ = counts[4].cas(0, 42)

let data = [5, 1, 7, 5, 5]
mut k = Ops(data)
kernel:
    k(block = 1)
let _r0 = k.counts[0]
let _r1 = k.counts[1]
let _r2 = k.counts[2]
let _r3 = k.counts[3]
let _r4 = k.counts[4]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_r0"), Value::Int(3),  "min(5, 3) -> 3");
    assert_eq!(get_var(&interp, "_r1"), Value::Int(3),  "max(1, 3) -> 3");
    assert_eq!(get_var(&interp, "_r2"), Value::Int(99), "swap(7, 99) -> 99");
    assert_eq!(get_var(&interp, "_r3"), Value::Int(42), "cas(5, 42) with current==5 -> 42 (succeeds)");
    assert_eq!(get_var(&interp, "_r4"), Value::Int(5),  "cas(0, 42) with current==5 -> unchanged (fails)");
}

#[test]
fn test_kernel_atomic_method_call_returns_old_value() {
    let src = r#"
kernel Ops:
    mut [int]'actor'global counts

    init([int]'actor'global data):
        counts = data

    def ():
        let old = counts[0].swap(99)
        counts[1] = old

let data = [7, 0]
mut k = Ops(data)
kernel:
    k(block = 1)
let _r0 = k.counts[0]
let _r1 = k.counts[1]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_r0"), Value::Int(99), "swapped in");
    assert_eq!(get_var(&interp, "_r1"), Value::Int(7),  "swap() returned the OLD value (7), not the new one");
}

#[test]
fn test_kernel_block_writeback() {
    let src = r#"
kernel Identity:
    mut [float]'unified buf

    init([float]'unified data):
        buf = data

    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] + 1.0

let data = [10.0, 20.0]
mut k = Identity(data)
kernel:
    k(block = 2)
let _r0 = k.buf[0]
let _r1 = k.buf[1]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_r0"), Value::Float64(11.0));
    assert_eq!(get_var(&interp, "_r1"), Value::Float64(21.0));
}

#[test]
fn test_kernel_block_single_element() {
    let src = r#"
kernel Identity:
    mut [float]'unified buf

    init([float]'unified data):
        buf = data

    def ():
        buf[0] = buf[0] * 2.0

mut k = Identity([5.0])
kernel:
    k(block = 1)
let _result = k.buf[0]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_result"), Value::Float64(10.0));
}

// ─── kernel simulation — element-wise operation ──────────────────────────────

#[test]
fn test_kernel_scale_elementwise() {
    let src = r#"
kernel Scale:
    mut [float]'unified buf

    init([float]'unified data):
        buf = data

    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0, 3.0, 4.0]
mut k = Scale(data)
kernel:
    k(block = 4)
let _result = k.buf
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    assert_eq!(
        val,
        Value::Array(vec![
            Value::Float64(2.0),
            Value::Float64(4.0),
            Value::Float64(6.0),
            Value::Float64(8.0),
        ].into()),
        "each element should be doubled"
    );
}

#[test]
fn test_kernel_scale_three_elements() {
    let src = r#"
kernel Scale3:
    mut [float]'unified buf

    init([float]'unified data):
        buf = data

    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 3.0

let data = [2.0, 4.0, 6.0]
mut k = Scale3(data)
kernel:
    k(block = 3)
let _result = k.buf
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    assert_eq!(
        val,
        Value::Array(vec![
            Value::Float64(6.0),
            Value::Float64(12.0),
            Value::Float64(18.0),
        ].into())
    );
}

// ─── .thread.x builtin ────────────────────────────────────────────────────

#[test]
fn test_gpu_thread_x_builtin() {
    let src = r#"
kernel RecordTid:
    mut [int]'unified tids

    init(int n):
        tids = [0, 0, 0]

    def ():
        let tid = .thread.x
        tids[tid] = tid

mut k = RecordTid(3)
kernel:
    k(block = 3)
let _result = k.tids
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    assert_eq!(
        val,
        Value::Array(vec![Value::Int(0), Value::Int(1), Value::Int(2)].into()),
        "tids[i] should equal i (thread index)"
    );
}

// ─── .warp.* builtins ─────────────────────────────────────────────────────

#[test]
fn test_gpu_warp_size_lane() {
    let src = r#"
kernel WarpIds:
    mut [int, 64] sizes
    mut [int, 64] lanes

    def ():
        let i = .thread.x
        sizes[i] = .warp.size
        lanes[i] = .warp.lane

mut k = WarpIds()
kernel:
    k(block = 64)
let _sizes = k.sizes
let _lanes = k.lanes
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let sizes = get_var(&interp, "_sizes");
    let lanes = get_var(&interp, "_lanes");
    if let (Value::Array(sizes), Value::Array(lanes)) = (sizes, lanes) {
        assert_eq!(sizes.len(), 64);
        for s in sizes.iter() {
            assert_eq!(*s, Value::Int(32), ".warp.size should be the fixed 32-lane simulation constant");
        }
        for (i, l) in lanes.iter().enumerate() {
            assert_eq!(*l, Value::Int((i % 32) as i64), ".warp.lane should be thread index mod warp size");
        }
    } else {
        panic!("expected arrays");
    }
}

#[test]
fn test_gpu_warp_sync_barrier() {
    // A kernel using only `.warp.sync()` (no `'actor` field at all) must still
    // take the real-OS-thread barrier path — this would deadlock or panic if the
    // interpreter incorrectly ran it on the independent-threads fast path.
    let src = r#"
kernel WarpSyncOnly:
    mut [int, 32] out

    def ():
        let i = .thread.x
        .warp.sync()
        out[i] = i

mut k = WarpSyncOnly()
kernel:
    k(block = 32)
let _result = k.out
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    let expected: Vec<Value> = (0..32).map(Value::Int).collect();
    assert_eq!(val, Value::Array(expected.into()));
}

#[test]
fn test_gpu_warp_shuffle_down() {
    let src = r#"
kernel ShuffleDown:
    mut [int, 32] out

    def ():
        let i = .thread.x
        let lane = .warp.lane
        out[i] = .warp.shuffle_down(lane, 1)

mut k = ShuffleDown()
kernel:
    k(block = 32)
let _result = k.out
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    // Lane 0..30 reads lane+1 from its neighbor; the last lane (31) has no
    // lane 32 to read from and falls back to its own value, matching real
    // hardware `_sync` shuffle intrinsics at the warp boundary.
    let mut expected: Vec<Value> = (1..32).map(Value::Int).collect();
    expected.push(Value::Int(31));
    assert_eq!(val, Value::Array(expected.into()));
}

#[test]
fn test_gpu_warp_shuffle_xor_butterfly() {
    let src = r#"
kernel ShuffleXor:
    mut [int, 8] out

    def ():
        let i = .thread.x
        let lane = .warp.lane
        out[i] = .warp.shuffle_xor(lane, 1)

mut k = ShuffleXor()
kernel:
    k(block = 8)
let _result = k.out
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    // XOR-1 pairs adjacent lanes (0<->1, 2<->3, ...) — every lane reads its pair
    // partner's lane index.
    let expected: Vec<Value> = (0..8i64).map(|l| Value::Int(l ^ 1)).collect();
    assert_eq!(val, Value::Array(expected.into()));
}

#[test]
fn test_gpu_camel_case_names() {
    let src = r#"
kernel Names:
    mut [int, 4] out
    def ():
        let i = .thread.x + .block.x * .blockDim.x
        out[i] = .gridDim.x + .warp.shuffleXor(.warp.lane, 1)
mut k = Names()
kernel:
    k(block = 2, grid = 2)
let actual = k.out
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let Value::Array(actual) = get_var(&interp, "actual") else { panic!("expected array") };
    assert_eq!(actual.as_ref(), &[Value::Int(3), Value::Int(2), Value::Int(3), Value::Int(2)]);
}

#[test]
fn test_tensor_tiles_rectangular_multiblock_and_mma() {
    let src = r#"
kernel TensorTiles:
    let [float32, k = 5, m = 3]'global a
    let [float32, n = 7, k = 5]'global b
    mut [float32, n = 7, m = 3]'unified c
    init([float32, k = 5, m = 3]'global input_a,
         [float32, n = 7, k = 5]'global input_b):
        a = input_a
        b = input_b
    def ():
        let row = .block.y * 2
        let col = .block.x * 4
        .tensors.matmulTile(a, b, c, row = row, col = col, rows = 2, cols = 4)
        .tensors.mmaTile(a, b, c, row = row, col = col, rows = 2, cols = 4)
let a = [float32(i % 7 - 3) for i in 0..<15]
let b = [float32(i % 5 - 2) for i in 0..<35]
mut kernel_value = TensorTiles(a, b)
kernel:
    kernel_value(block = (3, 2), grid = (2, 2))
let actual = kernel_value.c
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let Value::Array(actual) = get_var(&interp, "actual") else { panic!("expected array") };
    let expected: Vec<Value> = (0..3).flat_map(|row| (0..7).map(move |col| {
        let sum: f32 = (0..5).map(|k| {
            (((row * 5 + k) % 7) as f32 - 3.0) * (((k * 7 + col) % 5) as f32 - 2.0)
        }).sum();
        Value::Float32(sum * 2.0)
    })).collect();
    assert_eq!(actual.as_ref(), expected.as_slice());
}

#[test]
fn test_host_tensor_matmul_and_mma() {
    let src = r#"
let [float32, k = 5, m = 3]'kernel'global a = [float32(i % 7 - 3) for i in 0..<15]
let [float32, n = 7, k = 5]'kernel'unified b = [float32(i % 5 - 2) for i in 0..<35]
mut [float32, n = 7, m = 3]'kernel'unified c = [float32(0) for ..<21]
kernel.tensors.matmul(a, b, c)
kernel.tensors.mma(a, b, c)
let actual = c
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let Value::Array(actual) = get_var(&interp, "actual") else { panic!("expected array") };
    let expected: Vec<Value> = (0..3).flat_map(|row| (0..7).map(move |col| {
        let sum: f32 = (0..5).map(|k| {
            (((row * 5 + k) % 7) as f32 - 3.0) * (((k * 7 + col) % 5) as f32 - 2.0)
        }).sum();
        Value::Float32(sum * 2.0)
    })).collect();
    assert_eq!(actual.as_ref(), expected.as_slice());
}

#[test]
fn test_tensor_linear_uses_row_major_weights() {
    let src = r#"
let [float32, k = 3, m = 2]'kernel'global x = [1.0 as float32, 2.0 as float32, 3.0 as float32, 4.0 as float32, 5.0 as float32, 6.0 as float32]
let [float32, k = 3, n = 2]'kernel'global w = [1.0 as float32, 0.0 as float32, -1.0 as float32, 2.0 as float32, 3.0 as float32, 4.0 as float32]
mut [float32, n = 2, m = 2]'kernel'unified y = [0.0 as float32 for ..<4]
kernel.tensors.linear(x, w, y)
let actual = y
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let Value::Array(actual) = get_var(&interp, "actual") else { panic!("expected array") };
    assert_eq!(actual.as_ref(), &[
        Value::Float32(-2.0), Value::Float32(20.0),
        Value::Float32(-2.0), Value::Float32(47.0),
    ]);
}

#[test]
fn test_dynamic_tensor_linear_uses_runtime_dimensions() {
    let src = r#"
let m = 2
let n = 2
let k = 3
let [float32]'kernel'global x = [1.0 as float32, 2.0 as float32, 3.0 as float32, 4.0 as float32, 5.0 as float32, 6.0 as float32]
let [float32]'kernel'global w = [1.0 as float32, 0.0 as float32, -1.0 as float32, 2.0 as float32, 3.0 as float32, 4.0 as float32]
mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
kernel.tensors.linear(x, w, y, m = m, n = n, k = k)
let actual = y
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let Value::Array(actual) = get_var(&interp, "actual") else { panic!("expected array") };
    assert_eq!(actual.as_ref(), &[
        Value::Float32(-2.0), Value::Float32(20.0),
        Value::Float32(-2.0), Value::Float32(47.0),
    ]);
}

// ─── kernel field access after launch ────────────────────────────────────────

#[test]
fn test_kernel_field_access_after_wait() {
    let src = r#"
kernel AddOne:
    mut [float]'unified arr
    let int'unified n

    init(int size, [float]'unified data):
        n   = size
        arr = data

    def ():
        let tid = .thread.x
        if tid < n:
            arr[tid] = arr[tid] + 1.0

let data = [0.0, 1.0, 2.0]
mut k = AddOne(3, data)
kernel:
    k(block = 3)
let _a0 = k.arr[0]
let _a1 = k.arr[1]
let _a2 = k.arr[2]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_a0"), Value::Float64(1.0));
    assert_eq!(get_var(&interp, "_a1"), Value::Float64(2.0));
    assert_eq!(get_var(&interp, "_a2"), Value::Float64(3.0));
}

// ─── kernel method called from entry point ───────────────────────────────────

#[test]
fn test_kernel_helper_method() {
    let src = r#"
kernel WithHelper:
    mut [float]'unified buf

    init([float]'unified data):
        buf = data

    def apply(int i):
        buf[i] = buf[i] * 10.0

    def ():
        let tid = .thread.x
        apply(tid)

let data = [1.0, 2.0]
mut k = WithHelper(data)
kernel:
    k(block = 2)
let _result = k.buf
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    assert_eq!(
        val,
        Value::Array(vec![Value::Float64(10.0), Value::Float64(20.0)].into())
    );
}

// ─── kernel method called via explicit `self.` from entry point ─────────────

#[test]
fn test_kernel_helper_method_via_self() {
    // Regression test: unlike the bare `apply(tid)` call in
    // `test_kernel_helper_method` above (which resolves via the free-function
    // injection `run_one_kernel_thread` does for every named kernel method),
    // calling a kernel's own helper method via the idiomatic, explicit
    // `self.helper(...)` form (see CLAUDE.md's "implicit self" note: bare
    // calls to another method of the same type are never auto-resolved) used
    // to fail outright with `no method 'helper' on type ''` under `boring
    // run` — `self`'s `ObjectInner.type_name` was hardcoded to `""` and the
    // kernel type was never registered in the per-thread interpreter's own
    // (fresh, empty) global env, so `call_method`'s struct-dispatch lookup
    // could never succeed regardless of the type name. This also blocked
    // using `boring run` as a GPU-free correctness check for kernel helper
    // methods, since only the GPU-codegen paths (Metal/CUDA/ROCm/wgpu) ever
    // exercised `self.helper()`-shaped calls successfully.
    //
    // `helper` is declared `req` (not `def`) deliberately: a `def` (mutating)
    // method called via explicit `self.method()` hits a separate, pre-existing,
    // and unrelated interpreter bug (the mutability gate in
    // `eval_expr.rs::eval_expr_method_call` never marks `self` content-mutable
    // in a method's own `fn_env`, so `self.someDefMethod()` fails with "cannot
    // call mutating method ... on non-mut binding 'self'" even for an ordinary,
    // non-kernel struct — reproduces with a plain `Counter` struct too). That
    // bug is out of scope here; this test isolates the actual fix (dispatch
    // resolution), not that separate mutability-permission bug.
    let src = r#"
kernel AddOneF32:
    mut [float32]'unified data

    init([float32]'unified d):
        data = d

    req float32 helper(float32 x):
        x + 1.0

    def ():
        let i = .thread.x
        data[i] = self.helper(data[i])

let d = [1.0, 2.0, 3.0]
mut k = AddOneF32(d)
kernel:
    k(block = 3)
let _result = k.data
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    assert_eq!(
        val,
        Value::Array(vec![
            Value::Float32(2.0), Value::Float32(3.0), Value::Float32(4.0),
        ].into())
    );
}

// ─── unassigned fixed-size 'actor fields default to zero, not Nil ───────────

#[test]
fn test_unassigned_actor_fixed_array_defaults_to_zero() {
    // Per gpu-module.md's "no init() assignment needed": a `[T, N]'actor` field
    // the kernel's `init()` never touches must still be a real (zero-filled)
    // array inside the kernel body, matching what every real GPU target does
    // (WGSL `var<workgroup>` / CUDA `__shared__` are hardware zero-initialized)
    // — not `Nil`, which would hard-error on the first `tile[i] = ...`.
    let src = r#"
kernel Tile:
    mut [float]'unified   input
    mut [float]'unified   out
    mut [float, 4]'actor  tile

    init([float]'unified data):
        input = data
        out   = [0.0, 0.0, 0.0, 0.0]

    def ():
        let tid = .thread.x
        out[tid] = tile[tid] + input[tid]

let data = [1.0, 2.0, 3.0, 4.0]
mut k = Tile(data)
kernel:
    k(block = 4)
let _result = k.out
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    // tile[tid] defaults to 0.0, so out == input unchanged.
    assert_eq!(
        val,
        Value::Array(vec![Value::Float64(1.0), Value::Float64(2.0), Value::Float64(3.0), Value::Float64(4.0)].into())
    );
}

#[test]
fn test_unassigned_float16_actor_array_defaults_to_half_zero() {
    let src = r#"
kernel HalfTile:
    mut [float16]'unified input
    mut [float16]'unified out
    mut [float16, 3]'actor tile

    init([float16]'unified data):
        input = data
        out = [float16(0.0), float16(0.0), float16(0.0)]

    def ():
        let i = .thread.x
        out[i] = tile[i] + input[i]

let data = [float16(1.0), float16(2.0), float16(3.0)]
mut k = HalfTile(data)
kernel:
    k(block = 3)
let _result = k.out
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(
        get_var(&interp, "_result"),
        Value::Array(vec![
            Value::Float16(half::f16::from_f32(1.0)),
            Value::Float16(half::f16::from_f32(2.0)),
            Value::Float16(half::f16::from_f32(3.0)),
        ].into())
    );
}

// ─── sync is a no-op (for kernels with no `'actor` field) ───────────────────
//
// `sync` is a REAL cross-thread barrier when the kernel has an `'actor` field
// (see `test_sync_barrier_cross_thread_visibility` below) — `kernel_barrier`
// is only populated on kernels that declare one. A kernel with none, like
// this one, never gets a barrier at all, so `sync` really is still a no-op
// here — this test is about that narrower case, not `sync` in general.

#[test]
fn test_sync_is_noop() {
    let src = r#"
kernel WithSync:
    mut [float]'unified buf

    init([float]'unified data):
        buf = data

    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] + 1.0
        sync
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0, 3.0]
mut k = WithSync(data)
kernel:
    k(block = 3)
let _result = k.buf
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    // (1+1)*2=4, (2+1)*2=6, (3+1)*2=8
    assert_eq!(
        val,
        Value::Array(vec![Value::Float64(4.0), Value::Float64(6.0), Value::Float64(8.0)].into())
    );
}

// ─── real cross-thread `'actor` barrier visibility ──────────────────────────

#[test]
fn test_sync_barrier_cross_thread_visibility() {
    // Every thread writes its own tile slot, then (after a real barrier) reads
    // slot 0 — written by a DIFFERENT thread. Only correct if `sync` actually
    // blocks every thread in the block until all writes have landed, and if
    // `tile` reads observe the shared (not per-thread-private) backing array.
    let src = r#"
kernel Broadcast:
    mut [float]'unified    out
    mut [float, 256]'actor tile

    init([float]'unified o):
        out = o

    def ():
        let tid = .thread.x
        tile[tid] = float(tid) + 1.0
        sync
        out[tid] = tile[0]

var [float] data = []
for i in 0..<256:
    data.push(0.0)
mut k = Broadcast(data)
kernel:
    k(block = 256)
let _out0 = k.out[0]
let _out255 = k.out[255]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_out0"), Value::Float64(1.0));
    assert_eq!(get_var(&interp, "_out255"), Value::Float64(1.0));
}

// ─── auto-inserted barrier for a bare `'actor` field with no explicit `sync` ──

#[test]
fn test_actor_tile_reduction_without_explicit_sync() {
    // Same kernel as `linguist/samples/gpu.br`'s "Shared-memory tile reduction"
    // section — see `insert_auto_sync_barriers`'s doc comment in `eval_gpu.rs`.
    // It relies entirely on the transpiler's documented "auto-barrier rules"
    // (docs/gpu-module.md) to make its shared-memory tile reduction safe: no
    // `sync` statement appears anywhere in the source. Before the fix, the
    // interpreter only ever called `Barrier::wait()` for an *explicit* `sync`
    // statement, so a kernel like this one — correct once compiled, where the
    // transpiler's own auto-barrier pass does insert real barriers — ran every
    // thread to completion with no cross-thread ordering at all under `boring
    // run`: each thread's read of a block-mate's `tile[..]` slot raced (and
    // typically lost to) that write, producing `sum = 0` deterministically
    // instead of `523776` (the sum of 0..1023).
    let src = r#"
kernel TileSum:
    let [float]'global  data
    mut [float]'unified result
    mut [float, 256]'actor tile

    init([float] data, [float]'unified result):
        data = data
        result = result

    def ():
        let i    = .thread.x + .block.x * .block_dim.x
        let tid  = .thread.x
        tile[tid] = data[i]

        var stride = .block_dim.x / 2
        while stride > 0:
            if tid < stride:
                tile[tid] = tile[tid] + tile[tid + stride]
            stride = stride / 2

        if tid == 0:
            result[.block.x] = tile[0]

let data    = [i as float for i in ..<1024]
mut partial = [0.0 for ..<4]

mut ts = TileSum(data, partial)
kernel:
    ts(block = 256, grid = 4)

# Read back via `ts.result` — a kernel field's writes don't alias the host
# variable (`partial`) originally passed into the constructor, a separate,
# pre-existing limitation unrelated to the auto-barrier bug this test covers
# (see `linguist/samples/gpu.br`'s matching comment).
let _result = ts.result
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let val = get_var(&interp, "_result");
    let total: f64 = match val {
        Value::Array(arr) => arr.iter().map(|v| match v {
            Value::Float64(f) => *f,
            other => panic!("expected a float element in the reduced 'unified array, got {other:?}"),
        }).sum(),
        other => panic!("expected 'ts.result' to be an array, got {other:?}"),
    };
    assert_eq!(total, 523776.0, "sum of 0..1023 via a 4-block/256-thread shared-memory tile reduction");
}

// ─── explicit `grid =` must be honored, not silently re-inferred ───────────

#[test]
fn test_explicit_grid_not_overridden_by_length_inference() {
    // A dispatch that gives BOTH `block =` and `grid =` explicitly used to be
    // routed through the "`k(block = N)` short-hand" path regardless, which
    // ignores `grid` entirely and infers it from the longest array-typed
    // field instead. Here the `'global` input `big` is deliberately longer
    // than `block * the-grid-that-should-be-used`, so a silently-inferred
    // grid would dispatch MORE threads than intended and corrupt `count`
    // (every extra thread increments it once more than expected).
    let src = r#"
kernel MarkThreads:
    let [float]'global  big
    mut [float]'unified marks

    init([float]'global b, [float]'unified m):
        big = b
        marks = m

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        marks[i] = 1.0

var [float] big = []
for i in 0..<1000:
    big.push(0.0)
var [float] marks = []
for i in 0..<1024:
    marks.push(0.0)
mut k = MarkThreads(big, marks)
kernel:
    k(block = 256, grid = 1)
let _mark_255 = k.marks[255]
let _mark_256 = k.marks[256]
let _mark_1023 = k.marks[1023]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    // block=256, grid=1 (explicit) -> exactly 256 threads (indices 0..255
    // marked). Length-inference from `big` (1000 elements) would instead give
    // ceil(1000/256)=4 blocks — 1024 threads, marking indices up to 1023 too.
    assert_eq!(get_var(&interp, "_mark_255"), Value::Float64(1.0));
    assert_eq!(get_var(&interp, "_mark_256"), Value::Float64(0.0));
    assert_eq!(get_var(&interp, "_mark_1023"), Value::Float64(0.0));
}

// ─── 3D block/grid dispatch: .thread.z / .block.z are real ───────────

#[test]
fn test_3d_block_and_grid_dispatch() {
    let src = r#"
kernel Sum3D:
    mut [float]'unified out

    init([float]'unified o):
        out = o

    def ():
        let idx = .thread.z + .block.z * .block_dim.z
        out[idx] = float(idx) * 10.0

var [float] data = []
for i in 0..<4:
    data.push(0.0)
mut k = Sum3D(data)
kernel:
    k(block = (1, 1, 2), grid = (1, 1, 2))
let _r0 = k.out[0]
let _r1 = k.out[1]
let _r2 = k.out[2]
let _r3 = k.out[3]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_r0"), Value::Float64(0.0));
    assert_eq!(get_var(&interp, "_r1"), Value::Float64(10.0));
    assert_eq!(get_var(&interp, "_r2"), Value::Float64(20.0));
    assert_eq!(get_var(&interp, "_r3"), Value::Float64(30.0));
}

// ─── end-to-end: element-wise multiply ──────────────────────────────────────

#[test]
fn test_elementwise_multiply_full_program() {
    let src = r#"
kernel Multiply:
    mut [float]'unified a
    mut [float]'unified b
    mut [float]'unified out

    init([float]'unified xs, [float]'unified ys):
        a   = xs
        b   = ys
        out = [0.0, 0.0, 0.0, 0.0]

    def ():
        let tid = .thread.x
        out[tid] = a[tid] * b[tid]

let xs = [1.0, 2.0, 3.0, 4.0]
let ys = [4.0, 3.0, 2.0, 1.0]
mut k = Multiply(xs, ys)
kernel:
    k(block = 4)
let _r0 = k.out[0]
let _r1 = k.out[1]
let _r2 = k.out[2]
let _r3 = k.out[3]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    // 1*4=4, 2*3=6, 3*2=6, 4*1=4
    assert_eq!(get_var(&interp, "_r0"), Value::Float64(4.0));
    assert_eq!(get_var(&interp, "_r1"), Value::Float64(6.0));
    assert_eq!(get_var(&interp, "_r2"), Value::Float64(6.0));
    assert_eq!(get_var(&interp, "_r3"), Value::Float64(4.0));
}

// ─── end-to-end: two-kernel pipeline (scale then shift) ─────────────────────

#[test]
fn test_two_kernel_pipeline() {
    let src = r#"
kernel Scale:
    mut [float]'unified buf

    init([float]'unified data):
        buf = data

    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

kernel Shift:
    mut [float]'unified buf

    init([float]'unified data):
        buf = data

    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] + 10.0

let data = [1.0, 2.0, 3.0]
mut k1 = Scale(data)
kernel:
    k1(block = 3)
let scaled = k1.buf

mut k2 = Shift(scaled)
kernel:
    k2(block = 3)
let _r0 = k2.buf[0]
let _r1 = k2.buf[1]
let _r2 = k2.buf[2]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    // scale: [2, 4, 6], shift: [12, 14, 16]
    assert_eq!(get_var(&interp, "_r0"), Value::Float64(12.0));
    assert_eq!(get_var(&interp, "_r1"), Value::Float64(14.0));
    assert_eq!(get_var(&interp, "_r2"), Value::Float64(16.0));
}

// ─── memory qualifiers ───────────────────────────────────────────────────────

#[test]
fn test_gpu_global_qualifier() {
    let src = r#"
kernel GlobalScale:
    mut [float]'global buf

    init([float]'global data):
        buf = data

    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 3.0

let data = [1.0, 2.0, 3.0]
mut k = GlobalScale(data)
kernel:
    k(block = 3)
let _result = k.buf
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(
        get_var(&interp, "_result"),
        Value::Array(vec![Value::Float64(3.0), Value::Float64(6.0), Value::Float64(9.0)].into())
    );
}

#[test]
fn test_gpu_shared_qualifier() {
    let src = r#"
kernel SharedWeight:
    mut [float]'unified  out
    let [float]'actor    weights

    init([float]'unified data, [float]'actor w):
        out     = data
        weights = w

    def ():
        let tid = .thread.x
        out[tid] = out[tid] * weights[0]

let data    = [1.0, 2.0, 4.0]
let weights = [5.0]
mut k = SharedWeight(data, weights)
kernel:
    k(block = 3)
let _result = k.out
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(
        get_var(&interp, "_result"),
        Value::Array(vec![Value::Float64(5.0), Value::Float64(10.0), Value::Float64(20.0)].into())
    );
}

#[test]
fn test_gpu_local_qualifier() {
    let src = r#"
kernel LocalScratch:
    mut [float]'unified out
    mut float'local     scratch

    init(int n):
        out     = [0.0, 0.0, 0.0]
        scratch = 0.0

    def ():
        let tid = .thread.x
        scratch = float(tid) * 10.0
        out[tid] = scratch

mut k = LocalScratch(3)
kernel:
    k(block = 3)
let _result = k.out
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(
        get_var(&interp, "_result"),
        Value::Array(vec![Value::Float64(0.0), Value::Float64(10.0), Value::Float64(20.0)].into())
    );
}

#[test]
fn test_gpu_const_qualifier() {
    let src = r#"
kernel ConstScale:
    mut [float]'unified buf
    let float'const     factor

    init([float]'unified data, float f):
        buf    = data
        factor = f

    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * factor

let data = [2.0, 4.0, 8.0]
mut k = ConstScale(data, 0.5)
kernel:
    k(block = 3)
let _result = k.buf
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(
        get_var(&interp, "_result"),
        Value::Array(vec![Value::Float64(1.0), Value::Float64(2.0), Value::Float64(4.0)].into())
    );
}

// ─── Screen / Dimension built-ins ────────────────────────────────────────────

#[test]
fn test_dimension_constructor() {
    let src = r#"
let d = Dimension(1024, 768)
let _w = d.width
let _h = d.height
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_w"), Value::Uint(1024));
    assert_eq!(get_var(&interp, "_h"), Value::Uint(768));
}

#[test]
fn test_screen_constructor_positional() {
    let src = r#"
let s = Screen(800, 600)
let _w = s.width
let _h = s.height
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_w"), Value::Uint(800));
    assert_eq!(get_var(&interp, "_h"), Value::Uint(600));
}

#[test]
fn test_screen_constructor_with_dimension() {
    let src = r#"
let s = Screen(Dimension(640, 480), title = "test")
let d = s.dimension
let _w = d.width
let _h = d.height
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_w"), Value::Uint(640));
    assert_eq!(get_var(&interp, "_h"), Value::Uint(480));
}

#[test]
fn test_screen_present_increments_frame() {
    let src = r#"
let screen = Screen(4, 4)
let pixels = [0 for ..<16]
screen.present(pixels)
screen.present(pixels)
let _f = screen.frame
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_f"), Value::Uint(2));
}

#[test]
fn test_screen_key_false_by_default() {
    let src = r#"
let screen = Screen(4, 4)
let _pressed = screen.key("q")
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_pressed"), Value::Bool(false));
}

#[test]
fn test_screen_resized_false_initially() {
    let src = r#"
let screen = Screen(4, 4)
let _r = screen.resized
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_r"), Value::Bool(false));
}

// ─── 'surface qualifier + kernel: block ──────────────────────────────────────

#[test]
fn test_surface_qualifier_kernel_field() {
    // The kernel body uses Dimension field access (Object.field) which adds stack frames.
    // Spawn a thread with a larger stack to avoid overflow in test mode (debug build).
    let result = std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            let src = r#"
kernel Fill:
    mut [uint]'surface pixels
    var Dimension dim

    init(Dimension d):
        pixels = [0 for ..<d.width * d.height]
        dim = d

    def ():
        let col = .block.x * .block_dim.x + .thread.x
        let row = .block.y * .block_dim.y + .thread.y
        if col < dim.width and row < dim.height:
            pixels[row * dim.width + col] = 0xFF0000FF

let screen = Screen(Dimension(1, 1))
var k = Fill(screen.dimension)
kernel:
    k(block = (1, 1))
let _p = k.pixels[0]
"#;
            let (interp, result) = run(src);
            result.expect("runtime error");
            // `pixels` is declared `[uint]'surface`, so a literal assigned into it
            // coerces to Value::Uint (its established element type), not Int.
            assert_eq!(get_var(&interp, "_p"), Value::Uint(4278190335));
        })
        .unwrap()
        .join();
    result.expect("thread panicked");
}

#[test]
fn test_kernel_block_executes_body() {
    let src = r#"
kernel Counter:
    mut [uint]'surface pixels
    var Dimension dim

    init(Dimension d):
        pixels = [0 for ..<d.width * d.height]
        dim = d

    def ():
        let col = .block.x * .block_dim.x + .thread.x
        let row = .block.y * .block_dim.y + .thread.y
        if col < dim.width and row < dim.height:
            pixels[row * dim.width + col] = 42

let screen = Screen(Dimension(1, 1))
var k = Counter(screen.dimension)

kernel:
    k(block = (1, 1))
    screen.present(k.pixels)

let _frame = screen.frame
let _px    = k.pixels[0]
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_frame"), Value::Uint(1));
    // `pixels` is declared `[uint]'surface`, so a literal assigned into it
    // coerces to Value::Uint (its established element type), not Int.
    assert_eq!(get_var(&interp, "_px"),    Value::Uint(42));
}

#[test]
fn test_kernel_block_loop_break() {
    let src = r#"
kernel Fill:
    mut [uint]'surface pixels
    var Dimension dim
    var int iters

    init(Dimension d):
        pixels = [0 for ..<d.width * d.height]
        dim = d
        iters = 0

    def ():
        pixels[0] = uint(iters)

let screen = Screen(Dimension(1, 1))
mut k = Fill(screen.dimension)

kernel:
    loop:
        k.iters += 1
        k(block = (1, 1))
        screen.present(k.pixels)
        if k.iters >= 4:
            break

let _frames = screen.frame
let _iters  = k.iters
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_frames"), Value::Uint(4));
    assert_eq!(get_var(&interp, "_iters"),  Value::Int(4));
}

#[test]
fn test_kernel_init_overload_dispatch() {
    let src = r#"
kernel Zoom:
    mut [uint]'surface pixels
    var Dimension dim
    var float zoom

    init(Dimension d, float zoom):
        pixels = [0 for ..<d.width * d.height]
        dim    = d
        zoom   = zoom

    init(Zoom prev, Dimension d):
        pixels = [0 for ..<d.width * d.height]
        dim    = d
        zoom   = prev.zoom

    def ():
        pixels[0] = 0

var k1 = Zoom(Dimension(2, 2), 3.5)
var k2 = Zoom(k1, Dimension(4, 4))
let _z1 = k1.zoom
let _z2 = k2.zoom
let _w2 = k2.dim.width
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    assert_eq!(get_var(&interp, "_z1"), Value::Float64(3.5));
    assert_eq!(get_var(&interp, "_z2"), Value::Float64(3.5));
    assert_eq!(get_var(&interp, "_w2"), Value::Uint(4));
}

// ─── MatMul kernel — Whisper attention building block ────────────────────────
//
// Computes out = a * b where:
//   a is [rows × inner] stored row-major in a flat [float]
//   b is [inner × cols] stored row-major in a flat [float]
//   out is [rows × cols] stored row-major in a flat [float]
//
// Each GPU thread computes one output element: out[row, col].
// In simulation mode threads run sequentially; block = rows * cols.

#[test]
fn test_kernel_matmul_2x2() {
    // a = [[1, 2], [3, 4]]  b = [[5, 6], [7, 8]]
    // expected = [[19, 22], [43, 50]]
    let src_str = r#"
kernel MatMul:
    let [float]'global  a
    let [float]'global  b
    mut [float]'unified out
    let int rows
    let int cols
    let int inner

    init([float]'global a, [float]'global b, [float]'unified out, int rows, int cols, int inner):
        a     = a
        b     = b
        out   = out
        rows  = rows
        cols  = cols
        inner = inner

    def ():
        let tid = .thread.x
        let row = tid / cols
        let col = tid % cols
        if row < rows and col < cols:
            var float acc = 0.0
            for k in 0..<inner:
                acc += a[row * inner + k] * b[k * cols + col]
            out[row * cols + col] = acc

let a   = [1.0, 2.0, 3.0, 4.0]
let b   = [5.0, 6.0, 7.0, 8.0]
var out = [0.0, 0.0, 0.0, 0.0]
mut k = MatMul(a, b, out, 2, 2, 2)
kernel:
    k(block = 4)
let _r00 = k.out[0]
let _r01 = k.out[1]
let _r10 = k.out[2]
let _r11 = k.out[3]
"#;
    let src_str = src_str.to_string();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let (interp, result) = run(&src_str);
            result.expect("runtime error");
            assert_eq!(get_var(&interp, "_r00"), Value::Float64(19.0));
            assert_eq!(get_var(&interp, "_r01"), Value::Float64(22.0));
            assert_eq!(get_var(&interp, "_r10"), Value::Float64(43.0));
            assert_eq!(get_var(&interp, "_r11"), Value::Float64(50.0));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn test_kernel_matmul_2x3() {
    // a = [[1, 2, 3], [4, 5, 6]]  (2×3)
    // b = [[7, 8], [9, 10], [11, 12]]  (3×2)
    // expected = [[58, 64], [139, 154]]
    let src_str = r#"
kernel MatMul:
    let [float]'global  a
    let [float]'global  b
    mut [float]'unified out
    let int rows
    let int cols
    let int inner

    init([float]'global a, [float]'global b, [float]'unified out, int rows, int cols, int inner):
        a     = a
        b     = b
        out   = out
        rows  = rows
        cols  = cols
        inner = inner

    def ():
        let tid = .thread.x
        let row = tid / cols
        let col = tid % cols
        if row < rows and col < cols:
            var float acc = 0.0
            for k in 0..<inner:
                acc += a[row * inner + k] * b[k * cols + col]
            out[row * cols + col] = acc

let a   = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
let b   = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
var out = [0.0, 0.0, 0.0, 0.0]
mut k = MatMul(a, b, out, 2, 2, 3)
kernel:
    k(block = 4)
let _r00 = k.out[0]
let _r01 = k.out[1]
let _r10 = k.out[2]
let _r11 = k.out[3]
"#;
    let src_str = src_str.to_string();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let (interp, result) = run(&src_str);
            result.expect("runtime error");
            assert_eq!(get_var(&interp, "_r00"), Value::Float64(58.0));
            assert_eq!(get_var(&interp, "_r01"), Value::Float64(64.0));
            assert_eq!(get_var(&interp, "_r10"), Value::Float64(139.0));
            assert_eq!(get_var(&interp, "_r11"), Value::Float64(154.0));
        })
        .unwrap()
        .join()
        .unwrap();
}

// ─── Softmax kernel — Whisper attention scores ───────────────────────────────
//
// GPU softmax in two phases:
//   Phase 1 (CPU): compute max_val and sum_exp — reductions over the full vector.
//   Phase 2 (GPU): each thread computes out[i] = exp(x[i] - max_val) / sum_exp.
//
// This matches the pattern used in production (cuDNN, whisper.cpp) for
// short sequences where the reduction cost on CPU is negligible.

#[test]
fn test_kernel_softmax_uniform() {
    // All inputs equal → all outputs equal to 1/n
    let src_str = r#"
kernel Softmax:
    let [float]'global  x
    mut [float]'unified out
    let int n
    let float max_val
    let float sum_exp

    init([float]'global x, [float]'unified out, int n, float max_val, float sum_exp):
        x       = x
        out     = out
        n       = n
        max_val = max_val
        sum_exp = sum_exp

    def ():
        let i = .thread.x
        if i < n:
            out[i] = exp(x[i] - max_val) / sum_exp

let x       = [2.0, 2.0, 2.0, 2.0]
var out     = [0.0, 0.0, 0.0, 0.0]
let max_val = 2.0
let sum_exp = 4.0
mut k = Softmax(x, out, 4, max_val, sum_exp)
kernel:
    k(block = 4)
let _r0 = k.out[0]
let _r1 = k.out[1]
let _r2 = k.out[2]
let _r3 = k.out[3]
"#;
    let src_str = src_str.to_string();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let (interp, result) = run(&src_str);
            result.expect("runtime error");
            let check = |v: Value| {
                if let Value::Float64(f) = v { (f - 0.25).abs() < 1e-9 }
                else { false }
            };
            assert!(check(get_var(&interp, "_r0")), "expected 0.25");
            assert!(check(get_var(&interp, "_r1")), "expected 0.25");
            assert!(check(get_var(&interp, "_r2")), "expected 0.25");
            assert!(check(get_var(&interp, "_r3")), "expected 0.25");
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn test_kernel_softmax_peaked() {
    // x = [0.0, 0.0, 10.0, 0.0] — almost all mass on index 2
    let src_str = r#"
kernel Softmax:
    let [float]'global  x
    mut [float]'unified out
    let int n
    let float max_val
    let float sum_exp

    init([float]'global x, [float]'unified out, int n, float max_val, float sum_exp):
        x       = x
        out     = out
        n       = n
        max_val = max_val
        sum_exp = sum_exp

    def ():
        let i = .thread.x
        if i < n:
            out[i] = exp(x[i] - max_val) / sum_exp

let x       = [0.0, 0.0, 10.0, 0.0]
var out     = [0.0, 0.0, 0.0, 0.0]
let max_val = 10.0
let e10     = exp(-10.0)
let sum_exp = 3.0 * e10 + 1.0
mut k = Softmax(x, out, 4, max_val, sum_exp)
kernel:
    k(block = 4)
let _peak  = k.out[2]
let _other = k.out[0]
"#;
    let src_str = src_str.to_string();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let (interp, result) = run(&src_str);
            result.expect("runtime error");
            if let Value::Float64(peak) = get_var(&interp, "_peak") {
                assert!(peak > 0.999, "peak should be near 1, got {}", peak);
            } else { panic!("expected float"); }
            if let Value::Float64(other) = get_var(&interp, "_other") {
                assert!(other < 0.001, "other should be near 0, got {}", other);
            } else { panic!("expected float"); }
        })
        .unwrap()
        .join()
        .unwrap();
}

// ─── Scaled dot-product attention ────────────────────────────────────────────
//
// attention(Q, K, V) = softmax(Q × Kᵀ / sqrt(d_k)) × V
//
// Three kernels chained with CPU reductions between phases 1 and 2:
//   1. ScaledQKt  — Q × Kᵀ * scale  (GPU)
//   2. RowSoftmax — row-wise softmax (CPU reductions + GPU element-wise)
//   3. MatMul     — weights × V      (GPU)
//
// Test: seq_len=2, d_k=2, d_v=2, scale=1.0
//   Q=[[1,1],[1,1]]  K=[[1,0],[0,1]]  V=[[1,2],[3,4]]
//   scores = [[1,1],[1,1]]  →  weights = [[0.5,0.5],[0.5,0.5]]
//   output = [[2,3],[2,3]]

#[test]
fn test_kernel_scaled_dot_product_attention() {
    let src_str = r#"
kernel ScaledQKt:
    let [float]'global  q
    let [float]'global  k
    mut [float]'unified out
    let int seq_len
    let int d_k
    let float scale

    init([float]'global q, [float]'global k, [float]'unified out, int seq_len, int d_k, float scale):
        q       = q
        k       = k
        out     = out
        seq_len = seq_len
        d_k     = d_k
        scale   = scale

    def ():
        let tid = .thread.x
        let row = tid / seq_len
        let col = tid % seq_len
        if row < seq_len and col < seq_len:
            var float acc = 0.0
            for i in 0..<d_k:
                acc += q[row * d_k + i] * k[col * d_k + i]
            out[row * seq_len + col] = acc * scale

kernel RowSoftmax:
    let [float]'global  scores
    mut [float]'unified weights
    let [float]'global  max_vals
    let [float]'global  sum_exps
    let int seq_len

    init([float]'global scores, [float]'unified weights, [float]'global max_vals, [float]'global sum_exps, int seq_len):
        scores   = scores
        weights  = weights
        max_vals = max_vals
        sum_exps = sum_exps
        seq_len  = seq_len

    def ():
        let tid = .thread.x
        let row = tid / seq_len
        let col = tid % seq_len
        if row < seq_len and col < seq_len:
            weights[row * seq_len + col] = exp(scores[row * seq_len + col] - max_vals[row]) / sum_exps[row]

kernel MatMul:
    let [float]'global  a
    let [float]'global  b
    mut [float]'unified out
    let int rows
    let int cols
    let int inner

    init([float]'global a, [float]'global b, [float]'unified out, int rows, int cols, int inner):
        a     = a
        b     = b
        out   = out
        rows  = rows
        cols  = cols
        inner = inner

    def ():
        let tid = .thread.x
        let row = tid / cols
        let col = tid % cols
        if row < rows and col < cols:
            var float acc = 0.0
            for k in 0..<inner:
                acc += a[row * inner + k] * b[k * cols + col]
            out[row * cols + col] = acc

let seq_len = 2
let d_k     = 2
let d_v     = 2
let scale   = 1.0
let q = [1.0, 1.0, 1.0, 1.0]
let k = [1.0, 0.0, 0.0, 1.0]
let v = [1.0, 2.0, 3.0, 4.0]

var scores = [0.0, 0.0, 0.0, 0.0]
mut qkt = ScaledQKt(q, k, scores, seq_len, d_k, scale)
kernel:
    qkt(block = 4)

let max_vals = [max([qkt.out[r * seq_len + c] for c in 0..<seq_len]) for r in 0..<seq_len]
let sum_exps = [sum([exp(qkt.out[r * seq_len + c] - max_vals[r]) for c in 0..<seq_len]) for r in 0..<seq_len]

var weights = [0.0, 0.0, 0.0, 0.0]
mut sm = RowSoftmax(qkt.out, weights, max_vals, sum_exps, seq_len)
kernel:
    sm(block = 4)

var attn_out = [0.0, 0.0, 0.0, 0.0]
mut mm = MatMul(sm.weights, v, attn_out, seq_len, d_v, seq_len)
kernel:
    mm(block = 4)

let _o00 = mm.out[0]
let _o01 = mm.out[1]
let _o10 = mm.out[2]
let _o11 = mm.out[3]
"#;
    let src_str = src_str.to_string();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let (interp, result) = run(&src_str);
            result.expect("runtime error");
            assert_eq!(get_var(&interp, "_o00"), Value::Float64(2.0));
            assert_eq!(get_var(&interp, "_o01"), Value::Float64(3.0));
            assert_eq!(get_var(&interp, "_o10"), Value::Float64(2.0));
            assert_eq!(get_var(&interp, "_o11"), Value::Float64(3.0));
        })
        .unwrap()
        .join()
        .unwrap();
}

// ─── Layer norm kernel — Whisper residual stream ──────────────────────────────
//
// y[i] = weight[i] * (x[i] - mean) / sqrt(variance + eps) + bias[i]
//
// CPU: compute mean and variance (reductions).
// GPU: normalize and affine-transform element-wise.

#[test]
fn test_kernel_layer_norm_identity_weights() {
    // weight=1 bias=0 → out = (x - mean) / sqrt(variance + eps)
    // x=[1,2,3,4] mean=2.5 variance=1.25
    let src_str = r#"
kernel LayerNorm:
    let [float]'global  x
    let [float]'global  weight
    let [float]'global  bias
    mut [float]'unified out
    let int n
    let float mean
    let float variance
    let float eps

    init([float]'global x, [float]'global weight, [float]'global bias, [float]'unified out, int n, float mean, float variance, float eps):
        x        = x
        weight   = weight
        bias     = bias
        out      = out
        n        = n
        mean     = mean
        variance = variance
        eps      = eps

    def ():
        let i = .thread.x
        if i < n:
            let norm = (x[i] - mean) / sqrt(variance + eps)
            out[i] = weight[i] * norm + bias[i]

let x      = [1.0, 2.0, 3.0, 4.0]
let weight = [1.0, 1.0, 1.0, 1.0]
let bias   = [0.0, 0.0, 0.0, 0.0]
let n      = 4
let mean     = sum(x) / float(n)
let variance = sum([(v - mean) * (v - mean) for v in x]) / float(n)
let eps      = 0.00001
var out = [0.0, 0.0, 0.0, 0.0]
mut k = LayerNorm(x, weight, bias, out, n, mean, variance, eps)
kernel:
    k(block = 4)
let _o0 = k.out[0]
let _o1 = k.out[1]
let _o2 = k.out[2]
let _o3 = k.out[3]
"#;
    let src_str = src_str.to_string();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let (interp, result) = run(&src_str);
            result.expect("runtime error");
            let expected = [-1.3416354199689269_f64, -0.447211806656309,
                             0.447211806656309,   1.3416354199689269];
            for (i, &exp) in expected.iter().enumerate() {
                let name = ["_o0", "_o1", "_o2", "_o3"][i];
                if let Value::Float64(got) = get_var(&interp, name) {
                    assert!((got - exp).abs() < 1e-9, "{}: expected {}, got {}", name, exp, got);
                } else { panic!("{}: expected float", name); }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn test_kernel_layer_norm_with_affine() {
    // weight=[2,2,2,2] bias=[1,1,1,1] → out = 2*norm + 1
    let src_str = r#"
kernel LayerNorm:
    let [float]'global  x
    let [float]'global  weight
    let [float]'global  bias
    mut [float]'unified out
    let int n
    let float mean
    let float variance
    let float eps

    init([float]'global x, [float]'global weight, [float]'global bias, [float]'unified out, int n, float mean, float variance, float eps):
        x        = x
        weight   = weight
        bias     = bias
        out      = out
        n        = n
        mean     = mean
        variance = variance
        eps      = eps

    def ():
        let i = .thread.x
        if i < n:
            let norm = (x[i] - mean) / sqrt(variance + eps)
            out[i] = weight[i] * norm + bias[i]

let x      = [1.0, 2.0, 3.0, 4.0]
let weight = [2.0, 2.0, 2.0, 2.0]
let bias   = [1.0, 1.0, 1.0, 1.0]
let n      = 4
let mean     = sum(x) / float(n)
let variance = sum([(v - mean) * (v - mean) for v in x]) / float(n)
let eps      = 0.00001
var out = [0.0, 0.0, 0.0, 0.0]
mut k = LayerNorm(x, weight, bias, out, n, mean, variance, eps)
kernel:
    k(block = 4)
let _o0 = k.out[0]
let _o3 = k.out[3]
"#;
    let src_str = src_str.to_string();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let (interp, result) = run(&src_str);
            result.expect("runtime error");
            if let Value::Float64(o0) = get_var(&interp, "_o0") {
                assert!((o0 - (-1.6832708399378538)).abs() < 1e-9, "o0={}", o0);
            } else { panic!("expected float"); }
            if let Value::Float64(o3) = get_var(&interp, "_o3") {
                assert!((o3 - 3.6832708399378538).abs() < 1e-9, "o3={}", o3);
            } else { panic!("expected float"); }
        })
        .unwrap()
        .join()
        .unwrap();
}

// ─── GELU kernel — Whisper FFN activation ────────────────────────────────────
//
// GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
//
// gelu() is a free Boring function called from inside the kernel entry point.
// This tests that free functions are accessible from kernel def () bodies.

#[test]
fn test_kernel_gelu() {
    let src_str = r#"
float gelu(float x):
    let c = 0.7978845608028654
    0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)))

kernel GeluKernel:
    let [float]'global  x
    mut [float]'unified out
    let int n

    init([float]'global x, [float]'unified out, int n):
        x   = x
        out = out
        n   = n

    def ():
        let i = .thread.x
        if i < n:
            out[i] = gelu(x[i])

let x = [0.0, 1.0, -1.0, 2.0]
var out = [0.0, 0.0, 0.0, 0.0]
mut k = GeluKernel(x, out, 4)
kernel:
    k(block = 4)
let _o0 = k.out[0]
let _o1 = k.out[1]
let _o2 = k.out[2]
let _o3 = k.out[3]
"#;
    let src_str = src_str.to_string();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let (interp, result) = run(&src_str);
            result.expect("runtime error");
            // gelu(0) = 0
            assert_eq!(get_var(&interp, "_o0"), Value::Float64(0.0));
            // gelu(1) ≈ 0.8412
            if let Value::Float64(v) = get_var(&interp, "_o1") {
                assert!((v - 0.8411919906082768).abs() < 1e-9, "gelu(1)={}", v);
            } else { panic!("expected float"); }
            // gelu(-1) ≈ -0.1588  (antisymmetric around 0)
            if let Value::Float64(v) = get_var(&interp, "_o2") {
                assert!((v - (-0.15880800939172324)).abs() < 1e-9, "gelu(-1)={}", v);
            } else { panic!("expected float"); }
            // gelu(2) ≈ 1.9546
            if let Value::Float64(v) = get_var(&interp, "_o3") {
                assert!((v - 1.954597694087775).abs() < 1e-9, "gelu(2)={}", v);
            } else { panic!("expected float"); }
        })
        .unwrap()
        .join()
        .unwrap();
}

// ─── FFN kernel — Whisper feed-forward network ────────────────────────────────
//
// FFN(x) = W2 · GELU(W1 · x + b1) + b2
//
// Three kernels chained:
//   1. LinearBias      — W1·x + b1
//   2. GeluActivation  — element-wise GELU
//   3. LinearBias      — W2·h + b2
//
// Test: W1=W2=identity, b1=b2=0 → FFN(x) = GELU(x) element-wise.

#[test]
fn test_kernel_ffn() {
    let src_str = r#"
float gelu(float x):
    let c = 0.7978845608028654
    0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)))

kernel LinearBias:
    let [float]'global  x
    let [float]'global  w
    let [float]'global  b
    mut [float]'unified out
    let int rows
    let int cols
    let int inner

    init([float]'global x, [float]'global w, [float]'global b, [float]'unified out, int rows, int cols, int inner):
        x     = x
        w     = w
        b     = b
        out   = out
        rows  = rows
        cols  = cols
        inner = inner

    def ():
        let tid = .thread.x
        let row = tid / cols
        let col = tid % cols
        if row < rows and col < cols:
            var float acc = 0.0
            for k in 0..<inner:
                acc += x[row * inner + k] * w[k * cols + col]
            out[row * cols + col] = acc + b[col]

kernel GeluActivation:
    let [float]'global  x
    mut [float]'unified out
    let int n

    init([float]'global x, [float]'unified out, int n):
        x   = x
        out = out
        n   = n

    def ():
        let i = .thread.x
        if i < n:
            out[i] = gelu(x[i])

let seq_len = 2
let d_model = 2
let d_ff    = 2
let x  = [1.0, 2.0, 3.0, 4.0]
let w1 = [1.0, 0.0, 0.0, 1.0]
let b1 = [0.0, 0.0]
let w2 = [1.0, 0.0, 0.0, 1.0]
let b2 = [0.0, 0.0]

var h = [0.0, 0.0, 0.0, 0.0]
mut lin1 = LinearBias(x, w1, b1, h, seq_len, d_ff, d_model)
kernel:
    lin1(block = 4)

var h2 = [0.0, 0.0, 0.0, 0.0]
mut act = GeluActivation(lin1.out, h2, 4)
kernel:
    act(block = 4)

var ffn_out = [0.0, 0.0, 0.0, 0.0]
mut lin2 = LinearBias(act.out, w2, b2, ffn_out, seq_len, d_model, d_ff)
kernel:
    lin2(block = 4)

let _o0 = lin2.out[0]
let _o1 = lin2.out[1]
let _o2 = lin2.out[2]
let _o3 = lin2.out[3]
"#;
    let src_str = src_str.to_string();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let (interp, result) = run(&src_str);
            result.expect("runtime error");
            let expected = [
                0.8411919906082768_f64,
                1.954597694087775,
                2.996362607918227,
                3.9999297540518075,
            ];
            for (i, &exp) in expected.iter().enumerate() {
                let name = ["_o0", "_o1", "_o2", "_o3"][i];
                if let Value::Float64(got) = get_var(&interp, name) {
                    assert!((got - exp).abs() < 1e-9, "{}: expected {}, got {}", name, exp, got);
                } else { panic!("{}: expected float", name); }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

// ─── const-generic kernel (`kernel Foo<int W, int H>:`) — regression ────────
//
// The interpreter erases turbofish type args for every ordinary generic
// call ("type args are erased" — see `eval_expr_generic_call`'s doc in
// `src/interpreter/eval_expr.rs`), which is correct for a regular `<T>` type
// parameter (no runtime value to erase). A kernel's const-generic params
// (`<int W, int H>`) are the one exception: `W`/`H` are read as real values
// inside the kernel body (`for k in 0..<W * H`), not just used for
// compile-time dispatch — so a `Blur<3, 1>(...)` construction used to fail
// with `error: undefined variable 'W'` the moment the kernel body referenced
// it. See `resolve_const_generics`/`instantiate_kernel_struct`'s doc comments
// for the fix (found while verifying `linguist/samples/gpu.br` for the 0.9.7
// release).

#[test]
fn test_kernel_const_generic_binds_type_params() {
    // A 1D box-blur tap: `weights` has a const-generic size `W * H`, and the
    // kernel body's `for k in 0..<W * H` / `weights[k]` both need `W`/`H` bound
    // to their concrete turbofish values (3, 1) to run at all.
    let src = r#"
kernel Blur<int W, int H>:
    let [float, W * H]'const weights
    let [float]'global        input
    mut [float]'global        output

    init([float] w, [float] inp, [float] out):
        weights = w
        input   = inp
        output  = out

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        var acc = 0.0
        for k in 0..<W * H:
            let idx = i + k
            if idx < input.len():
                acc = acc + weights[k] * input[idx]
        output[i] = acc

let w      = [0.25, 0.5, 0.25]
let pixels = [i as float for i in ..<8]
mut result = [0.0 for ..<8]

mut blur = Blur<3, 1>(w, pixels, result)
kernel:
    blur(block = 4)
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let Value::Object(inner) = get_var(&interp, "blur") else { panic!("expected blur to be an Object") };
    let fields = inner.borrow().fields.clone();
    let output = fields.iter().find(|(k, _)| k == "output").map(|(_, v)| v.clone());
    // p = [0..7]; out[i] = 0.25*p[i] + 0.5*p[i+1] + 0.25*p[i+2], 0 past the edge.
    let expected = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 1.75];
    match output {
        Some(Value::Array(arr)) => {
            assert_eq!(arr.len(), expected.len());
            for (i, (got, &exp)) in arr.iter().zip(expected.iter()).enumerate() {
                if let Value::Float64(got) = got {
                    assert!((got - exp).abs() < 1e-9, "output[{}]: expected {}, got {}", i, exp, got);
                } else { panic!("output[{}]: expected float, got {:?}", i, got); }
            }
        }
        other => panic!("expected output to be an Array, got {:?}", other),
    }
}

#[test]
fn test_kernel_const_generic_survives_relaunch() {
    // The resolved `W`/`H` bindings are stashed as hidden fields on the
    // constructed object (see `instantiate_kernel_struct`'s doc) precisely so
    // a SECOND `kernel: blur(block = ...)` dispatch on the same instance still
    // sees them — not just the first launch a naive "consume once" fix would
    // have covered.
    let src = r#"
kernel Tile<int N>:
    let [float, N]'const  weights
    mut [float]'global    output

    init([float] w, [float] out):
        weights = w
        output  = out

    def ():
        let i = .thread.x
        var acc = 0.0
        for k in 0..<N:
            acc = acc + weights[k]
        output[i] = output[i] + acc

let w = [1.0, 2.0, 3.0]
mut result = [0.0, 0.0]
mut t = Tile<3>(w, result)
kernel:
    t(block = 2)
kernel:
    t(block = 2)
"#;
    let (interp, result) = run(src);
    result.expect("runtime error");
    let Value::Object(inner) = get_var(&interp, "t") else { panic!("expected t to be an Object") };
    let fields = inner.borrow().fields.clone();
    let output = fields.iter().find(|(k, _)| k == "output").map(|(_, v)| v.clone());
    match output {
        Some(Value::Array(arr)) => {
            for (i, got) in arr.iter().enumerate() {
                if let Value::Float64(got) = got {
                    // 1+2+3 per launch, two launches.
                    assert!((got - 12.0).abs() < 1e-9, "output[{}]: expected 12, got {}", i, got);
                } else { panic!("output[{}]: expected float, got {:?}", i, got); }
            }
        }
        other => panic!("expected output to be an Array, got {:?}", other),
    }
}

// ─── `dispatch` — compile-time specialisation ladder ────────────────────────

const DISPATCH_PRELUDE: &str = r#"
kernel Scale<int N>:
    let [float]'global input
    mut [float]'global output

    init([float] inp, [float] out):
        input  = inp
        output = out

    def ():
        let i = .thread.x
        output[i] = input[i] * N

def [float] scaled(int n, [float] inp, [float] out) throws:
    dispatch n in [2, 3]:
        mut k = Scale<n>(inp, out)
        kernel:
            k(block = 2)
        return k.output
    return out

"#;

fn floats(interp: &Interpreter, name: &str) -> Vec<f64> {
    match get_var(interp, name) {
        Value::Array(arr) => arr.iter().map(|v| if let Value::Float64(f) = v { *f } else { panic!("{v:?}") }).collect(),
        Value::FloatArray(arr) => arr.to_vec(),
        other => panic!("{name}: expected array, got {other:?}"),
    }
}

#[test]
fn test_dispatch_selects_specialised_kernel_per_value() {
    let src = format!("{DISPATCH_PRELUDE}let a = scaled(2, [1.0, 2.0], [0.0, 0.0])\nlet b = scaled(3, [1.0, 2.0], [0.0, 0.0])\n");
    let (interp, result) = run(&src);
    result.expect("runtime error");
    assert_eq!(floats(&interp, "a"), [2.0, 4.0]);
    assert_eq!(floats(&interp, "b"), [3.0, 6.0]);
}

#[test]
fn test_dispatch_unlisted_value_throws() {
    let src = format!("{DISPATCH_PRELUDE}let a = scaled(5, [1.0, 2.0], [0.0, 0.0])\n");
    let (_interp, result) = run(&src);
    let err = format!("{:?}", result.expect_err("5 is not a listed value"));
    assert!(err.contains("dispatch: unsupported n = 5"), "{err}");
}
