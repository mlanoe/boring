// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Metal codegen snapshot tests.
//
// These tests verify the text emitted by `boring build --target metal` without
// requiring a real Metal GPU or macOS.  Each test:
//   1. Writes a Boring source snippet to a temp file.
//   2. Invokes `boring build --target metal <file>`.
//   3. Reads the generated kernels/main.metal and src/main.rs.
//   4. Asserts that the generated text contains the expected patterns.
//
// Run with:
//   cargo test --test metal_codegen

mod common;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[test]
fn inline_kernel_lowers_to_anonymous_device_kernel_and_resident_result() {
    let (msl, rs) = metal_codegen("inline_kernel", r#"
pub req [float32]'kernel'unified scale([float32]'kernel'global src, int n) throws:
    kernel(block = 64, grid = (n + 63) / 64):
        mut [float32]'unified dst = [0.0 for ..<n]
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            dst[i] = src[i] * 2.0
        dst
"#);
    assert!(msl.contains("kernel void BoringInlineKernel_3_1_kernel"), "{msl}");
    assert!(rs.contains("BoringInlineKernel_3_1::new"), "{rs}");
    assert!(rs.contains("__inline_kernel_3_1.__boring_launch"), "{rs}");
    assert!(rs.contains("BoringKernelArg::Resident(__inline_kernel_3_1.dst.clone()"), "{rs}");
}

#[test]
fn init_parameter_used_only_in_host_expressions_is_preserved() {
    let (_, rs) = metal_codegen("init_expression_only_param", r#"
kernel SizedOut:
    let [float32]'global a
    mut [float32]'unified out
    let int total
    init([float32]'global ai, int nn, int extra):
        a = ai
        total = nn + extra
        out = [0.0 for ..<(nn + extra)]
    def ():
        out[.thread.x] = a[.thread.x]
pub req [float32]'kernel'unified build([float32]'global x, int n) throws:
    mut k = SizedOut(x, n, 2)
    k.out
"#);
    assert!(rs.contains("let out: Buffer = __device.new_buffer(((nn + extra) as usize"), "{rs}");
    assert!(rs.contains("let total: isize = (nn + extra);"), "{rs}");
}

#[test]
fn resident_tuple_return_and_explicit_destructure_stay_on_gpu() {
    let (_, rs) = metal_codegen("resident_tuple_return", r#"
kernel AddRmsNorm:
    let [float32]'global x
    mut [float32]'unified sum
    mut [float32]'unified normed
    init([float32]'global xi):
        x = xi
        sum = [0.0 for ..<xi.length]
        normed = [0.0 for ..<xi.length]
    def ():
        sum[.thread.x] = x[.thread.x]
        normed[.thread.x] = x[.thread.x]

kernel Consume:
    let [float32]'global sum
    let [float32]'global normed
    mut [float32]'unified out
    init([float32]'global si, [float32]'global ni):
        sum = si
        normed = ni
        out = [0.0 for ..<si.length]
    def ():
        out[.thread.x] = sum[.thread.x] + normed[.thread.x]

req ([float32]'kernel'unified, [float32]'kernel'unified) add_rms_norm_gpu([float32] x) throws:
    mut k = AddRmsNorm(x)
    kernel:
        k(block = x.length)
    (k.sum, k.normed)

def main() throws:
    let [float32] x = [1.0, 2.0]
    let ([float32]'kernel'unified sum, [float32]'kernel'unified normed) = add_rms_norm_gpu(x)
    mut c = Consume(sum, normed)
    kernel:
        c(block = x.length)
"#);

    assert!(rs.contains("fn add_rms_norm_gpu(x: &Vec<f32>) -> Result<(BoringKernelArg<f32>, BoringKernelArg<f32>),"),
        "resident tuple positions should be reflected in the Rust return type:\n{rs}");
    assert!(rs.contains("Ok((BoringKernelArg::Resident(k.sum.clone()")
        && rs.contains("BoringKernelArg::Resident(k.normed.clone()"),
        "both tuple elements should return their resident Metal buffers:\n{rs}");
    assert!(rs.contains("let (sum, normed) = add_rms_norm_gpu("),
        "explicitly resident destructuring should bind the returned buffers directly:\n{rs}");
    assert!(rs.contains("match &sum { BoringKernelArg::Resident(buf, _) => buf.clone()")
        && rs.contains("match &normed { BoringKernelArg::Resident(buf, _) => buf.clone()"),
        "both explicitly resident bindings should be forwarded as resident kernel arguments:\n{rs}");
    assert!(!rs.contains("k.read_sum()") && !rs.contains("k.read_normed()"),
        "resident return positions must not read kernel buffers back to the host:\n{rs}");
    assert!(!rs.contains("__boring_gpu_copy_d2h::<f32>"),
        "explicitly resident tuple bindings must not emit a device-to-host copy:\n{rs}");
}

// A `req` returning a tuple of GPU-resident arrays, called twice with the first
// call's destructured (unannotated) slots as the second call's arguments, plus a
// `req` calling another tuple `req` and building its own tuple tail from resident
// locals. Expected output of `main`: x = 3, y = 1, so s = 4, d = 2, then s2 = 6.
const RESIDENT_TUPLE_CHAIN: &str = r#"
kernel PairKernel:
    let [float32]'global a
    let [float32]'global b
    mut [float32]'unified sum
    mut [float32]'unified diff
    let int n

    init([float32]'global aa, [float32]'global bb, int nn):
        a = aa
        b = bb
        n = nn
        sum = [0.0 as float32 for ..<nn]
        diff = [0.0 as float32 for ..<nn]

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            sum[i] = a[i] + b[i]
            diff[i] = a[i] - b[i]

pub req ([float32]'kernel'unified, [float32]'kernel'unified) pair([float32]'kernel'global a, [float32]'kernel'global b, int n) throws:
    mut k = PairKernel(a, b, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    (k.sum, k.diff)

kernel AddOneKernel:
    let [float32]'global src
    mut [float32]'unified out
    let int n

    init([float32]'global s, int nn):
        src = s
        n = nn
        out = [0.0 as float32 for ..<nn]

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = src[i] + 1.0

pub req [float32]'kernel'unified fill([float32]'global src, int n) throws:
    mut k = AddOneKernel(src, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out

pub req ([float32]'kernel'unified, [float32]'kernel'unified) twice([float32]'kernel'global a, [float32]'kernel'global b, int n) throws:
    let (s, d) = pair(a, b, n)
    let (s2, d2) = pair(s, d, n)
    (s2, d2)

pub req [float32]'kernel'unified pipeline([float32]'kernel'global x, [float32]'kernel'global y, int n) throws:
    let (s, d) = twice(x, y, n)
    let (p, q) = twice(d, s, n)
    fill(q, n)

def main() throws:
    let n = 8
    let x = fill([2.0 as float32 for ..<n], n)
    let y = fill([0.0 as float32 for ..<n], n)
    let (s, d) = pair(x, y, n)
    let (s2, d2) = pair(s, d, n)
    with s2:
        print "{s2[0]}"
"#;

#[test]
fn resident_tuple_call_keeps_args_and_unannotated_slots_resident() {
    let (_, rs) = metal_codegen("resident_tuple_chain", RESIDENT_TUPLE_CHAIN);
    let main_start = rs.find("fn boring_main()").expect("boring_main emitted");
    let main = &rs[main_start..];
    let main = &main[..main.find("\nfn main()").unwrap_or(main.len())];

    assert!(main.contains("let (s, d) = pair(&x, &y, n)?;"),
        "resident arguments must be cloned handles, not downloaded, and unannotated \
         slots used only as resident arguments must bind the returned buffers directly:\n{main}");
    assert!(main.contains("pair(&s, &d, n)?"),
        "the second call must forward the first call's slots resident:\n{main}");
    assert!(!main.contains("BoringKernelArg::Host(s") && !main.contains("BoringKernelArg::Host(d"),
        "destructured slots must not be re-uploaded as host values:\n{main}");
    // `s2` is indexed on the host inside `with`, so it is the one slot that downloads;
    // `d2` is never used and must stay resident (a download would be pure waste).
    assert_eq!(main.matches("__boring_gpu_copy_d2h").count(), 1,
        "only the slot actually read on the host may be downloaded:\n{main}");
    assert!(main.contains("let s2 = match __resid_tmp_0"), "{main}");
    assert!(main.contains(", d2) = pair("), "unused slot must bind the resident value directly:\n{main}");

    // Tuple req called from another req, tail tuple built from resident locals.
    assert!(rs.contains("pub fn twice(a: &BoringKernelArg<f32>, b: &BoringKernelArg<f32>, n: isize) -> Result<(BoringKernelArg<f32>, BoringKernelArg<f32>),"), "{rs}");
    assert!(rs.contains("Ok((s2.clone(), d2.clone()))"),
        "a tuple tail of resident locals must pass them through:\n{rs}");
    assert!(rs.contains("twice(&d, &s, n.clone())?"), "{rs}");
}

#[test]
fn resident_tuple_slot_with_host_use_still_downloads() {
    // Unannotated slots that are indexed right away keep the pre-existing
    // download-at-the-binding behavior (they cannot be indexed as `BoringKernelArg<T>`).
    let (_, rs) = metal_codegen("resident_tuple_host_use", &format!("{}\n{}", &RESIDENT_TUPLE_CHAIN
        [..RESIDENT_TUPLE_CHAIN.find("def main()").unwrap()], r#"
def main() throws:
    let n = 8
    let x = fill([2.0 as float32 for ..<n], n)
    let y = fill([0.0 as float32 for ..<n], n)
    let (s, d) = pair(x, y, n)
    print "{s[0]} {d[0]}"
"#));
    let main = &rs[rs.find("fn boring_main()").unwrap()..];
    assert!(main.contains("let s = match __resid_tmp_0") && main.contains("let d = match __resid_tmp_1"),
        "host-indexed slots must be downloaded once at the binding:\n{main}");
    assert!(main.contains("pair(&x, &y, n)?"),
        "its resident arguments still must not be downloaded:\n{main}");
}

#[test]
fn resident_tuple_chain_runs_on_metal() {
    let test_name = "resident_tuple_chain_run";
    let (_msl, _rs, _toml) = run_metal(test_name, RESIDENT_TUPLE_CHAIN);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "generated Metal resident-tuple chain failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "6");
}

const FLOAT32_HOST_ARG_TO_GPU_REQ: &str = r#"
kernel AddOneKernel:
    let [float32]'global src
    mut [float32]'unified out
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        out = [0.0 as float32 for ..<nn]
    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = src[i] + 1.0

pub req [float32]'kernel'unified fill([float32]'global src, int n) throws:
    mut k = AddOneKernel(src, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out

def main() throws:
    let n = 8
    let x = fill([2.0 as float32 for ..<n], n)
    mut k = AddOneKernel(x, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    print "{k.out[0]}"
"#;

#[test]
fn host_array_passed_to_float32_gpu_param_is_wrapped_as_f32() {
    let (_, rs) = metal_codegen("float32_host_arg_codegen", FLOAT32_HOST_ARG_TO_GPU_REQ);
    assert!(rs.contains("BoringKernelArg::Host((") && rs.contains(".iter().map(|&x| x as f32).collect::<Vec<f32>>())"),
        "a host array at a `[float32]'kernel'global` position must be wrapped as Vec<f32>:\n{rs}");
    assert!(!rs.contains("x as f64).collect::<Vec<f64>>())"),
        "no f64 wrap may remain for a float32 callee parameter:\n{rs}");
}

#[test]
fn host_array_passed_to_float32_gpu_param_runs_on_metal() {
    let test_name = "float32_host_arg_run";
    let (_msl, _rs, _toml) = run_metal(test_name, FLOAT32_HOST_ARG_TO_GPU_REQ);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "generated Metal float32 host-arg program failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "4");
}

// whisper-boring (`audio_gpu.br`, `decoder.br`): a `warn "..."` inside a GPU host function was
// emitted as a bare `warn(...)` call (E0423), and a struct method — emitted by the general pass,
// whose `gpu_kernels` is empty — passing a resident local to a free function whose GPU parameter
// only feeds a kernel constructor (`sum_gpu(d)` → `Summer(x)`) downloaded it to a `Vec<f32>`
// where the callee takes `&BoringKernelArg<f32>` (E0308).
const WARN_AND_METHOD_RESIDENT_ARG: &str = r#"
kernel Doubler:
    let [float32]'global src
    mut [float32]'unified dst
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        dst = [0.0 for ..<nn]
    def ():
        let i = .thread.x
        if i < n:
            dst[i] = src[i] * 2.0

kernel Summer:
    let [float32]'global src
    mut [float32]'unified out
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        out = [0.0 for ..<1]
    def ():
        if .thread.x == 0:
            var float32 acc = 0.0
            for j in 0..<n:
                acc += src[j]
            out[0] = acc

pub req [float32]'kernel'unified double_gpu([float32]'kernel'global x, int n) throws:
    mut k = Doubler(x, n)
    kernel:
        k(block = 64, grid = 1)
    k.dst

pub req float32 sum_gpu([float32]'kernel'global x, int n) throws:
    mut k = Summer(x, n)
    kernel:
        k(block = 1, grid = 1)
    let [float32] o = k.out
    o[0]

def float32 warned([float32] x, int n) throws:
    if n > 2:
        let float32 secs = 1.5
        warn "audio is {secs:.1f}s, truncating"
    let [float32]'kernel'unified d = double_gpu(x, n)
    sum_gpu(d, n)

struct Model:
    let int n = 4
    def float32 step() throws:
        let [float32] x = [1.0 for ..<self.n]
        let [float32]'kernel'unified d = double_gpu(x, self.n)
        sum_gpu(d, self.n)

def float32 run_model() throws:
    mut m = Model()
    m.step()

def main() throws:
    let [float32] x = [1.0, 2.0, 3.0, 4.0]
    let float32 a = warned(x, 4)
    print a
    let float32 b = run_model()
    print b
"#;

#[test]
fn warn_in_gpu_host_fn_and_method_resident_arg_codegen() {
    let (_, rs) = metal_codegen("warn_method_resident_arg", WARN_AND_METHOD_RESIDENT_ARG);
    assert!(rs.contains(r#"eprintln!("[WARN] audio is {:.1}s, truncating", secs);"#),
        "`warn` in a GPU host function must print `[WARN] ...` on stderr:\n{rs}");
    assert!(!rs.contains("warn(format!"), "no bare `warn(...)` call may remain:\n{rs}");
    assert!(rs.contains("Ok(sum_gpu(&d, self.n.clone())?)"),
        "a resident local passed from a struct method must be lent as `&BoringKernelArg`:\n{rs}");
    assert!(!rs.contains("sum_gpu(match &d"), "no download of the resident argument:\n{rs}");
}

#[test]
fn warn_in_gpu_host_fn_and_method_resident_arg_runs_on_metal() {
    let test_name = "warn_method_resident_arg_run";
    run_metal(test_name, WARN_AND_METHOD_RESIDENT_ARG);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "generated Metal program failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "20\n8");
    assert!(stderr.contains("[WARN] audio is 1.5s, truncating"), "{stderr}");
}

// A kernel-touching `main` (emitted by the GPU host emitter) calling into code the general pass
// emitted: a `throws` struct method got no `?` (`let b: f32 = m.step();`, E0308), a host array
// passed to a struct method was moved where the method borrows it, and a host array passed to a
// free function whose parameter residency inference tagged `'kernel'global` (it flows into a GPU
// function through a method) was wrapped in `BoringKernelArg::Host(..)` although the general
// pass emitted that parameter as `&Vec<f32>` (E0308).
const HOST_CALLS_INTO_GENERAL_PASS: &str = r#"
kernel Doubler:
    let [float32]'global src
    mut [float32]'unified dst
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        dst = [0.0 for ..<nn]
    def ():
        let i = .thread.x
        if i < n:
            dst[i] = src[i] * 2.0

kernel Summer:
    let [float32]'global src
    mut [float32]'unified out
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        out = [0.0 for ..<1]
    def ():
        if .thread.x == 0:
            var float32 acc = 0.0
            for j in 0..<n:
                acc += src[j]
            out[0] = acc

pub req [float32]'kernel'unified double_gpu([float32]'kernel'global x, int n) throws:
    mut k = Doubler(x, n)
    kernel:
        k(block = 64, grid = 1)
    k.dst

pub req float32 sum_gpu([float32]'kernel'global x, int n) throws:
    mut k = Summer(x, n)
    kernel:
        k(block = 1, grid = 1)
    let [float32] o = k.out
    o[0]

struct Model:
    let int n = 4
    def float32 step() throws:
        let [float32] x = [1.0 for ..<self.n]
        let [float32]'kernel'unified d = double_gpu(x, self.n)
        sum_gpu(d, self.n)

    def float32 step_on([float32] x) throws:
        let [float32]'kernel'unified d = double_gpu(x, self.n)
        sum_gpu(d, self.n)

def float32 run_model([float32] x) throws:
    mut m = Model()
    m.step_on(x)

def main() throws:
    let [float32] x = [1.0, 2.0, 3.0, 4.0]
    let [float32]'kernel'unified d = double_gpu(x, 4)
    print sum_gpu(d, 4)
    mut m = Model()
    let float32 b = m.step()
    print b
    print m.step()
    print run_model(x)
    print m.step_on(x)
"#;

#[test]
fn host_calls_into_general_pass_methods_and_plain_params_codegen() {
    let (_, rs) = metal_codegen("host_calls_into_general_pass", HOST_CALLS_INTO_GENERAL_PASS);
    assert!(rs.contains("let b: f32 = m.step()?;"), "a `throws` method call must be `?`-propagated:\n{rs}");
    assert!(rs.contains("m.step_on(&x)?"), "a method's borrowed array argument must be lent:\n{rs}");
    assert!(rs.contains("run_model(&(x))?"), "a plain general-pass parameter must not be wrapped:\n{rs}");
    assert!(!rs.contains("run_model(BoringKernelArg::Host("), "{rs}");
}

#[test]
fn host_calls_into_general_pass_methods_and_plain_params_run_on_metal() {
    let stdout = run_metal_stdout("host_calls_into_general_pass_run", HOST_CALLS_INTO_GENERAL_PASS);
    assert_eq!(stdout.trim_end(), "20\n8\n8\n20\n20");
}

// A host array that also feeds a GPU function is tagged `'kernel'global` by residency inference,
// and so are the host-only helper parameters it flows through (`lin`, `rd`): they must still be
// read-only borrows (`&Vec<T>`), like any unqualified array parameter, so a helper called twice
// with the same array, or reading a parameter inside a loop, doesn't move it (E0382).
const HOST_ONLY_ARRAY_PARAMS_FED_BY_GPU_ARRAY: &str = r#"
kernel AddOneKernel:
    let [float32]'global src
    mut [float32]'unified out
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        out = [0.0 as float32 for ..<nn]
    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = src[i] + 1.0

pub req [float32]'kernel'unified fill([float32]'global src, int n) throws:
    mut k = AddOneKernel(src, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out

pub [float32] lin([float32] x, [float32] w, int n):
    mut [float32] r = [0.0 as float32 for i in 0..<n]
    var int i = 0
    while i < n:
        r[i] = x[i] * w[i]
        i += 1
    r

pub [float32] ffn([float32] x, [float32] g, [float32] u, int n):
    let a = lin(x, g, n)
    let b = lin(x, u, n)
    [a[i] + b[i] for i in 0..<n]

pub float32 rd([float32] bytes, int o):
    bytes[o]

pub float32 total([float32] bytes, int n):
    var int cur = 0
    var float32 t = 0.0
    while cur < n:
        t += rd(bytes, cur)
        cur += 1
    t

def main() throws:
    let n = 4
    mut [float32] x = [1.0 as float32 for ..<n]
    let g = [2.0 as float32 for ..<n]
    let u = [3.0 as float32 for ..<n]
    let y = fill(x, n)
    let r = ffn(x, g, u, n)
    with y:
        print "{r[0]} {total(x, n)} {y[0]}"
"#;

#[test]
fn host_only_array_params_fed_by_gpu_array_are_borrowed() {
    let (_, rs) = metal_codegen("host_only_array_params_codegen", HOST_ONLY_ARRAY_PARAMS_FED_BY_GPU_ARRAY);
    for sig in ["pub fn lin(x: &Vec<f32>, w: &Vec<f32>", "pub fn ffn(x: &Vec<f32>", "pub fn rd(bytes: &Vec<f32>", "pub fn total(bytes: &Vec<f32>"] {
        assert!(rs.contains(sig), "host-only array parameter must be a `&Vec`, missing `{sig}`:\n{rs}");
    }
}

#[test]
fn host_only_array_params_fed_by_gpu_array_compile_and_run_on_metal() {
    let test_name = "host_only_array_params_run";
    let (_msl, _rs, _toml) = run_metal(test_name, HOST_ONLY_ARRAY_PARAMS_FED_BY_GPU_ARRAY);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "generated Metal program failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "5 4 2");
}

const TOP_LEVEL_TENSOR_ARRAYS_IN_FN: &str = r#"
let [float32, k = 8, m = 8]'kernel'global a = [1.0 as float32 for ..<64]
let [float32, n = 8, k = 8]'kernel'global b = [1.0 as float32 for ..<64]
mut [float32, n = 8, m = 8]'kernel'unified c = [0.0 as float32 for ..<64]

def run() throws:
    kernel.tensors.matmul(a, b, c)

run()
with c:
    print "{c[0]}"
"#;

#[test]
fn top_level_tensor_arrays_used_as_operands_inside_function_run_on_metal() {
    let test_name = "toplevel_tensor_in_fn_run";
    let (_msl, _rs, _toml) = run_metal(test_name, TOP_LEVEL_TENSOR_ARRAYS_IN_FN);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "program failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "8");
}

const FIXED_ARRAY_LOCAL_KERNEL: &str = r#"
kernel LocalArr:
    mut [float32]'unified out
    init():
        out = [0.0 for ..<1]
    def ():
        var [float32, 8] acc = [0.0 for ..<8]
        acc[3] = 2.0
        out[0] = acc[3]
"#;

#[test]
fn fixed_array_local_is_declared_and_initialized_in_kernel_body() {
    let (msl, _) = metal_codegen("fixed_array_local", FIXED_ARRAY_LOCAL_KERNEL);
    assert!(msl.contains("float acc[8];"), "{msl}");
    assert!(msl.contains("acc[bp_array_i] = 0"), "{msl}");
    assert!(!msl.contains("/* expr */"), "{msl}");
}

#[test]
fn thread_private_fixed_array_kernel_field_is_declared_in_entry_point() {
    let (msl, _) = metal_codegen("local_fixed_array_field", r#"
kernel LocalField:
    mut [float32]'unified out
    mut [float32, 8] acc
    init():
        out = [0.0 for ..<1]
    def ():
        acc[0] = 1.0
        out[0] = acc[0]
"#);
    assert!(msl.contains("float acc[8];"),
        "expected inferred 'local field declaration in entry point;\ngot:\n{msl}");
}

#[test]
fn imported_kernel_touching_fn_preserves_static_fs_call_and_string_abi() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen")
        .join("imported_static_fs_call");

    // GPU targets intentionally only support the thread-safe runtime; `single`
    // is rejected by the CLI. This exercises Metal's one pertinent mode (`multi`).
    {
        let (threading, string_ty) = ("multi", "std::sync::Arc<str>");
        let tmp = root.join(threading);
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(
            tmp.join("storage.br"),
            r#"
use std.fs.File

kernel Touch:
    mut [float32]'unified out
    init():
        out = [0.0 as float32 for ..<1]
    def ():
        out[.thread.x] = 1.0

pub def save(string path) throws:
    let created = try? File.create(path)
    guard let created else throw "create failed"
    mut touch = Touch()
    kernel:
        touch(block = 1)
"#,
        )
        .unwrap();
        fs::write(
            tmp.join("test.br"),
            r#"
use storage.*

def main() throws:
    save("/tmp/boring-imported-static-call")
"#,
        )
        .unwrap();

        let result = Command::new(bin)
            .args(["build", "--target", "metal", "--threading", threading])
            .arg(tmp.join("test.br"))
            .output()
            .unwrap_or_else(|e| panic!("[{threading}] failed to invoke boring: {e}"));
        assert!(
            result.status.success(),
            "[{threading}] build failed:\n{}",
            String::from_utf8_lossy(&result.stderr)
        );

        let rs = fs::read_to_string(tmp.join("test_metal/src/main.rs")).unwrap();
        assert!(
            rs.contains(&format!("pub fn save(path: {string_ty}")),
            "[{threading}] imported specialized function must match the general string ABI:\n{rs}"
        );
        assert!(rs.contains("let created = File::create((&*path)).ok();"),
            "[{threading}] static File.create inside imported specialized function was not lowered:\n{rs}");
        assert!(!rs.contains("/* expr */"),
            "[{threading}] imported specialized function still contains an unsupported expression:\n{rs}");
    }
}

#[test]
fn imported_kernel_touching_fn_borrows_imported_function_arguments() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen")
        .join("imported_function_borrows");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    fs::write(
        root.join("storage.br"),
        r#"
use std.fs.File

def mutate(mut [uint8] bytes):
    bytes[0] = 7

def inspect(File& file, [uint8]& bytes):
    let n = bytes.length

kernel Touch:
    mut [float32]'unified out
    init():
        out = [0.0 as float32 for ..<1]
    def ():
        out[.thread.x] = 1.0

pub def save(string path) throws:
    let created = try? File.create(path)
    guard let created else throw "create failed"
    mut file = created
    mut [uint8] bytes = [0]
    mutate(bytes)
    inspect(file, bytes)
    mut touch = Touch()
    kernel:
        touch(block = 1)
"#,
    )
    .unwrap();
    fs::write(
        root.join("test.br"),
        r#"
use storage.*

def main() throws:
    save("/tmp/boring-imported-function-borrows")
"#,
    )
    .unwrap();

    let result = Command::new(bin)
        .args(["build", "--target", "metal"])
        .arg(root.join("test.br"))
        .output()
        .expect("failed to invoke boring");
    assert!(result.status.success(), "build failed:\n{}", String::from_utf8_lossy(&result.stderr));

    let rs = fs::read_to_string(root.join("test_metal/src/main.rs")).unwrap();
    assert!(rs.contains("mutate(&mut (bytes))"), "mutable imported parameter was not borrowed:\n{rs}");
    assert!(rs.contains("inspect(&(file), &(bytes))"), "shared imported parameters were not borrowed:\n{rs}");
}

/// Invoke `boring build --target metal <file>` and return the generated
/// (kernels/main.metal, src/main.rs) text pair.
///
/// boring names the output directory `<stem>_metal` next to the source file,
/// so we place the source in a dedicated temp dir and read from there.
fn metal_codegen(test_name: &str, src: &str) -> (String, String) {
    let (msl, rs, _toml) = run_metal(test_name, src);
    (msl, rs)
}

fn cargo_toml(test_name: &str, src: &str) -> String {
    let (_, _, toml) = run_metal(test_name, src);
    toml
}

fn run_metal(test_name: &str, src: &str) -> (String, String, String) {
    run_metal_with_config(test_name, src, None)
}

fn run_metal_with_config(test_name: &str, src: &str, config: Option<&str>) -> (String, String, String) {
    let bin = env!("CARGO_BIN_EXE_boring");
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name);
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Source file named "test.br" → boring creates "test_metal/" next to it.
    let br_file   = tmp.join("test.br");
    let metal_dir = tmp.join("test_metal");
    fs::write(&br_file, src).unwrap();
    if let Some(config) = config { fs::write(tmp.join("boring.toml"), config).unwrap(); }

    let result = Command::new(bin)
        .args(["build", "--target", "metal"])
        .arg(&br_file)
        .output()
        .unwrap_or_else(|e| panic!("[{test_name}] failed to invoke boring: {e}"));

    assert!(
        result.status.success(),
        "[{test_name}] boring build --target metal failed:\n{}",
        String::from_utf8_lossy(&result.stderr)
    );

    let read = |rel: &str| fs::read_to_string(metal_dir.join(rel)).unwrap_or_default();
    (
        read("kernels/main.metal"),
        read("src/main.rs"),
        read("Cargo.toml"),
    )
}

// ─── MSL header ──────────────────────────────────────────────────────────────

#[test]
fn msl_header_includes_metal_stdlib() {
    let (msl, _) = metal_codegen("msl_header", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(msl.contains("#include <metal_stdlib>"),
        "expected #include <metal_stdlib>;\ngot:\n{msl}");
    assert!(msl.contains("using namespace metal;"),
        "expected using namespace metal;\ngot:\n{msl}");
}

#[test]
fn mutable_static_used_by_host_function_is_emitted_once() {
    let (_, host) = metal_codegen("mutable_static_once", GPU_STATIC_VAR_REPRO);
    assert_eq!(host.matches("static FLAG:").count(), 1, "{host}");
    assert!(!host.contains("const FLAG:"), "{host}");
}

const GPU_STATIC_VAR_REPRO: &str = r#"
kernel Touch:
    mut [float32]'unified out
    let int n
    init(int nn):
        n = nn
        out = [0.0 for ..<nn]
    def ():
        out[.thread.x] = 1.0

static var bool flag = false

def set_flag(bool v):
    flag = v

pub req [float32]'kernel'unified run(int n) throws:
    mut k = Touch(n)
    kernel:
        k(block = 1, grid = n)
    k.out
"#;

#[test]
fn fixed_tensor_matmul_uses_native_simdgroup_matrices() {
    let (msl, host) = metal_codegen("native_tensor_matmul", r#"
let [float32, k = 64, m = 64]'kernel'unified a = [1.0 as float32 for ..<4096]
let [float32, n = 64, k = 64]'kernel'unified b = [1.0 as float32 for ..<4096]
mut [float32, n = 64, m = 64]'kernel'unified c = [0.0 as float32 for ..<4096]
kernel.tensors.matmul(a, b, c)
"#);
    assert!(msl.contains("#include <metal_simdgroup_matrix>"), "{msl}");
    assert!(msl.contains("simdgroup_float8x8"), "{msl}");
    assert!(msl.contains("simdgroup_multiply_accumulate"), "{msl}");
    assert!(host.contains("__boring_launch((32 as u32, 1, 1), Some((8 as u32, 8 as u32, 1))"), "{host}");
}

#[test]
fn dynamic_float_linear_selects_native_or_scalar_geometry_at_runtime() {
    let (msl, host) = metal_codegen("dynamic_native_tensor_linear", r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [float32]'kernel'global weights, [float32]'kernel'global bias, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, bias, y, m = m, n = n, k = k)
    y
"#);
    assert!(msl.contains("kernel BoringTensorDynamicFloatNative0"), "{msl}");
    assert!(msl.contains("if (m == 1)"), "{msl}");
    assert!(msl.contains("else if ((k % 8) == 0)"), "{msl}");
    assert!(msl.contains("simdgroup_multiply_accumulate"), "{msl}");
    assert!(msl.contains("simd_sum"), "{msl}");
    assert!(host.contains("__boring_launch((32 as u32, 1, 1)"), "{host}");
    assert!(host.contains("__boring_launch((256 as u32, 1, 1)"), "{host}");
}

#[test]
fn dynamic_float_linear_metal_warp_decode_and_unaligned_tiling() {
    let (msl, host) = metal_codegen("metal_unaligned_float_linear", r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [float32]'kernel'global weights, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, y, m = m, n = n, k = k)
    y
"#);
    // m == 1 uses SIMD-group rows decode with float4 loads and simd_sum
    assert!(msl.contains("if (m == 1)"), "{msl}");
    assert!(msl.contains("constexpr uint bp_rows = 4;"), "{msl}");
    assert!(msl.contains("simd_sum("), "{msl}");
    // k % 8 == 0 enables simdgroup_float8x8 even when n % 8 != 0 (e.g. Whisper n = 51865)
    assert!(msl.contains("else if ((k % 8) == 0)"), "{msl}");
    assert!(msl.contains("simdgroup_float8x8 bp_result"), "{msl}");
    assert!(host.contains("__boring_launch((256 as u32, 1, 1)"), "{host}");
    assert!(host.contains("__boring_launch((32 as u32, 1, 1)"), "{host}");
    assert!(host.contains("(n + 31) / 32"), "{host}");
    assert!(host.contains("(n + 7) / 8"), "{host}");
    assert!(host.contains("(m + 7) / 8"), "{host}");
}

#[test]
fn dynamic_q8_linear_uses_warp_decode_and_native_tiled_prefill() {
    let (msl, host) = metal_codegen("dynamic_native_q8_tensor_linear", r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, [float32]'kernel'global bias, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, bias, y, m = m, n = n, k = k, format = "q8_0")
    y
"#);
    assert!(msl.contains("kernel void BoringTensorDynamicQ8Native0Decode_kernel"), "{msl}");
    assert!(msl.contains("kernel void BoringTensorDynamicQ8Native0Prefill_kernel"), "{msl}");
    assert!(!msl.contains("if (m == 1)"), "decode and prefill must be separate MSL entrypoints:\n{msl}");
    assert!(msl.contains("constexpr uint bp_simdgroups = 4"), "{msl}");
    assert!(msl.contains("threadgroup float bp_partial[bp_rows * 32]"), "{msl}");
    assert!(msl.contains("bp_ib += bp_simdgroups * 8"), "{msl}");
    assert!(msl.contains("bp_partial[bp_r * 32 + bp_warp] = bp_sumf[bp_r]"), "{msl}");
    assert!(msl.contains("threadgroup uint bp_scratch[4096]"), "{msl}");
    assert!(msl.contains("const uint bp_sg_m = bp_warp / 4, bp_sg_n = bp_warp % 4"), "{msl}");
    assert!(msl.contains("const packed_char4 bp_q0"), "{msl}");
    assert!(msl.contains("float4(*(device const float4*)bp_src_a)"), "{msl}");
    assert!(msl.contains("ulong2(0, 0), true"), "{msl}");
    assert!(msl.contains("simdgroup_multiply_accumulate"), "{msl}");
    let decode_start = msl.find("kernel void BoringTensorDynamicQ8Native0Decode_kernel").unwrap();
    let prefill_start = msl.find("kernel void BoringTensorDynamicQ8Native0Prefill_kernel").unwrap();
    let decode_msl = &msl[decode_start..prefill_start];
    assert!(!decode_msl.contains("bp_scratch"), "decode must not reserve the prefill tile:\n{decode_msl}");
    let store = msl.find("simdgroup_store(bp_result7, bp_out_tile").unwrap();
    let barrier = msl[store..].find("threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap() + store;
    let bias = msl[barrier..].find("+ bias[bp_output_col]").unwrap() + barrier;
    assert!(store < barrier && barrier < bias, "bias must be added only after the complete output tile is visible:\n{msl}");
    assert!(host.contains("__boring_launch((256 as u32, 1, 1)"), "{host}");
    assert!(host.contains("__boring_launch((128 as u32, 1, 1)"), "{host}");
    assert!(host.contains("+ 1") && host.contains("/ 2"), "{host}");
    assert!(host.contains("+ 63") && host.contains("/ 64"), "{host}");
    let compute_start = host.find("fn compute(").unwrap();
    let compute_end = host[compute_start + 1..].find("\nfn ").map_or(host.len(), |i| compute_start + 1 + i);
    let compute_host = &host[compute_start..compute_end];
    assert!(!compute_host.contains("__boring_gpu_copy_d2h"), "Q8 branch result must stay GPU-resident:\n{compute_host}");
    assert!(compute_host.contains("BoringTensorDynamicQ8Native0Decode::new"), "{compute_host}");
    assert!(compute_host.contains("BoringTensorDynamicQ8Native0Prefill::new"), "{compute_host}");
}

#[test]
fn dynamic_q8_decode_schedule_can_be_forced_for_resident_benchmarks() {
    let source = r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, y, m = m, n = n, k = k, format = "q8_0")
    y
"#;

    for (algorithm, name, launch, forbidden) in [
        ("rows", "BoringTensorDynamicQ8NativeRows0Decode_kernel", "Some((((n + 31) / 32) as u32", "bp_partial"),
        ("split-k", "BoringTensorDynamicQ8NativeSplitK0Decode_kernel", "Some((((n + 1) / 2) as u32", "bp_rowp"),
    ] {
        let config = format!(
            "[tensor.linear.decode]\nq8_0 = \"{algorithm}\"\n\n[tensor.linear.prefill]\nq8_0 = \"native\"\n"
        );
        let (msl, host, _) = run_metal_with_config("dynamic_q8_forced_schedule", source, Some(&config));
        let decode_start = msl.find(name).unwrap_or_else(|| panic!("missing {name}:\n{msl}"));
        let prefill_start = msl[decode_start..].find("Prefill_kernel").unwrap() + decode_start;
        let decode = &msl[decode_start..prefill_start];
        assert!(!decode.contains(forbidden), "{algorithm} emitted the other schedule:\n{decode}");
        assert!(host.contains(launch), "{algorithm} host launch does not match its kernel:\n{host}");
    }
}

#[test]
fn dynamic_q8_native_prefill_bounds_partial_row_and_column_tiles() {
    let (msl, host) = metal_codegen("dynamic_native_q8_partial_tiles", r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, y, m = m, n = n, k = k, format = "q8_0")
    y
"#);
    assert!(msl.contains("bp_row + bp_r < (uint)m"), "{msl}");
    assert!(msl.contains("bp_output_col < (uint)n"), "{msl}");
    assert!(msl.contains("bp_output_row < (uint)m && bp_output_col < (uint)n"), "{msl}");
    assert!(host.contains("+ 63") && host.contains("/ 64"), "{host}");
}

#[test]
fn q8_four_block_partition_math_matches_scalar_for_signed_values_and_scales() {
    // Mirrors the native decode ownership: four eight-lane partitions consume
    // four 32-value blocks concurrently and four output rows reuse each input.
    // Odd row/block counts exercise both masked rows and the final partial set
    // of four blocks. Explicit negative i8 values and negative half-representable
    // scales catch unsigned extension or scale-broadcast mistakes.
    const N: usize = 35;
    const K: usize = 160;
    const ROWS: usize = 4;
    let x: Vec<f32> = (0..K).map(|i| ((i * 13 % 37) as f32 - 18.0) / 32.0).collect();
    let q: Vec<i8> = (0..N * K).map(|i| ((i * 17 + 131) % 256) as u8 as i8).collect();
    let scales = [0.0625f32, -0.03125, 0.5, -0.25, 0.125];

    let scalar: Vec<f32> = (0..N).map(|row| {
        (0..K).map(|i| x[i] * q[row * K + i] as f32 * scales[i / 32]).sum()
    }).collect();
    let mut scheduled = [0.0f32; N];
    for row0 in (0..N).step_by(ROWS) {
        let mut lane_sums = [[0.0f32; 32]; ROWS];
        #[allow(clippy::needless_range_loop)]
        for lane in 0..32 {
            let slot = lane / 8;
            let it = lane % 8;
            for block in (slot..K / 32).step_by(4) {
                #[allow(clippy::needless_range_loop)]
                for r in 0..ROWS {
                    let row = (row0 + r).min(N - 1);
                    for j in 0..4 {
                        let i = block * 32 + it * 4 + j;
                        lane_sums[r][lane] += scales[block] * q[row * K + i] as f32 * x[i];
                    }
                }
            }
        }
        for r in 0..ROWS {
            if row0 + r < N {
                scheduled[row0 + r] = lane_sums[r].iter().sum();
            }
        }
    }
    for (row, (&actual, &expected)) in scheduled.iter().zip(&scalar).enumerate() {
        let error = (actual - expected).abs();
        assert!(error <= 1.0e-4 * (expected.abs() + 1.0),
            "row {row}: scheduled={actual}, scalar={expected}, error={error}");
    }
}

#[test]
fn q8_split_k_partition_math_matches_scalar_for_signed_values_and_scales() {
    // Mirrors the latency schedule: four SIMD groups, eight Q8 blocks per
    // group and iteration, two output rows.  K=1184 gives 37 blocks so the
    // second split-K iteration is deliberately partial.
    const N: usize = 3;
    const K: usize = 1184;
    const ROWS: usize = 2;
    const SIMDGROUPS: usize = 4;
    const BLOCKS_PER_SIMDGROUP: usize = 8;
    let x: Vec<f32> = (0..K)
        .map(|i| ((i * 13 % 37) as f32 - 18.0) / 32.0)
        .collect();
    let q: Vec<i8> = (0..N * K)
        .map(|i| ((i * 17 + 131) % 256) as u8 as i8)
        .collect();
    let scales: Vec<f32> = (0..N * K / 32)
        .map(|i| if i % 2 == 0 { 0.0625 } else { -0.03125 })
        .collect();

    for row0 in (0..N).step_by(ROWS) {
        for row_offset in 0..ROWS {
            let row = (row0 + row_offset).min(N - 1);
            let mut partial = [0.0f32; SIMDGROUPS];
            #[allow(clippy::needless_range_loop)]
            for simdgroup in 0..SIMDGROUPS {
                for ix in 0..BLOCKS_PER_SIMDGROUP {
                    let mut block = simdgroup * BLOCKS_PER_SIMDGROUP + ix;
                    while block < K / 32 {
                        let scale = scales[row * (K / 32) + block];
                        for i in 0..32 {
                            partial[simdgroup] +=
                                scale * q[row * K + block * 32 + i] as f32 * x[block * 32 + i];
                        }
                        block += SIMDGROUPS * BLOCKS_PER_SIMDGROUP;
                    }
                }
            }
            let split_k: f32 = partial.iter().sum();
            let scalar: f32 = (0..K / 32)
                .map(|block| {
                    let scale = scales[row * (K / 32) + block];
                    (0..32)
                        .map(|i| scale * q[row * K + block * 32 + i] as f32 * x[block * 32 + i])
                        .sum::<f32>()
                })
                .sum();
            let tolerance = 1e-4 * scalar.abs().max(1.0);
            assert!(
                (split_k - scalar).abs() <= tolerance,
                "row {row}: split-k {split_k}, scalar {scalar}"
            );
        }
    }
}

#[test]
fn dynamic_quantized_prefill_half_precision_is_explicit_opt_in() {
    let source = r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, y, m = m, n = n, k = k, format = "q8_0")
    y
"#;
    let (msl, host, _) = run_metal_with_config(
        "dynamic_q8_half_prefill", source,
        Some("[tensor.linear.prefill]\nprecision = \"half\"\n"),
    );
    assert!(msl.contains("BoringTensorDynamicQ8NativeHalfPrefill0Decode_kernel"), "{msl}");
    assert!(msl.contains("BoringTensorDynamicQ8NativeHalfPrefill0Prefill_kernel"), "{msl}");
    assert!(msl.contains("threadgroup half* bp_a_tile"), "{msl}");
    assert!(msl.contains("threadgroup uint bp_scratch[6656]"), "tiles + per-SIMD-group edge scratch only:\n{msl}");
    assert!(msl.contains("constexpr uint bp_simdgroups = 4"), "separate decode must permit split-K with half prefill:\n{msl}");
    assert!(msl.contains("bp_a_tile + 8192"), "{msl}");
    assert!(msl.contains("bp_base += 64"), "{msl}");
    assert!(host.contains("+ 127") && host.contains("/ 128"), "{host}");
}

#[test]
fn dynamic_quantized_prefill_mixed_precision_keeps_float_activations() {
    let source = r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, y, m = m, n = n, k = k, format = "q4_k")
    y
"#;
    let (msl, host, _) = run_metal_with_config(
        "dynamic_q4k_mixed_prefill", source,
        Some("[tensor.linear.prefill]\nprecision = \"mixed\"\n"),
    );
    assert!(msl.contains("BoringTensorDynamicQ4KNativeMixedPrefill0"), "{msl}");
    assert!(msl.contains("threadgroup float* bp_a_tile"), "{msl}");
    assert!(msl.contains("threadgroup half* bp_b_tile"), "{msl}");
    assert!(msl.contains("threadgroup uint bp_scratch[5632]"), "{msl}");
    assert!(msl.contains("bp_base += 32"), "{msl}");
    assert!(host.contains("+ 127") && host.contains("/ 128"), "{host}");
}

#[test]
fn dynamic_k_quant_linear_uses_native_tiled_prefill() {
    for (format, kernel, bytes) in [
        ("q4_k", "BoringTensorDynamicQ4KNative0", "* 144"),
        ("q6_k", "BoringTensorDynamicQ6KNative0", "* 210"),
    ] {
        let source = format!(r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, [float32]'kernel'global bias, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, bias, y, m = m, n = n, k = k, format = "{format}")
    y
"#);
        let (msl, host) = metal_codegen(&format!("dynamic_native_{format}_tensor_linear"), &source);
        assert!(msl.contains(&format!("kernel {kernel}")), "{msl}");
        if format == "q6_k" {
            assert!(msl.contains("* 210"), "{msl}");
            assert!(msl.contains("const uint2 bp_low0"), "{msl}");
        } else {
            assert!(msl.contains("const uint2 bp_raw"), "{msl}");
            assert!(msl.contains("bp_lane8 * 8"), "{msl}");
        }
        assert!(msl.contains("threadgroup uint bp_scratch[4096]"), "{msl}");
        assert!(msl.contains("for (uint bp_base = 0; bp_base < (uint)k; bp_base += 32)"), "{msl}");
        assert!(msl.contains("float4(*(device const float4*)bp_src_a)"), "{msl}");
        assert!(msl.contains("ulong2(0, 0), true"), "{msl}");
        assert!(msl.contains("simdgroup_multiply_accumulate"), "{msl}");
        assert!(msl.contains(bytes), "{msl}");
        assert!(msl.contains("bp_row + bp_r < (uint)m"), "{msl}");
        assert!(msl.contains("bp_output_row < (uint)m && bp_output_col < (uint)n"), "{msl}");
        assert!(host.contains("+ 63") && host.contains("/ 64"), "{host}");
    }
}

#[test]
fn dynamic_k_quant_decode_uses_warp_reduction_schedules() {
    for format in ["q4_k", "q6_k", "q3_k", "q2_k"] {
        let source = format!(r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, y, m = m, n = n, k = k, format = "{format}")
    y
"#);
        let (msl, host) = metal_codegen(&format!("dynamic_{format}_warp_decode"), &source);
        assert!(msl.contains("__simd_lane_id"), "{format}: {msl}");
        if format == "q4_k" {
            // Multi-row schedule: eight lanes per super-block, header decoded by
            // every lane from one uint4 load, no lane-0 decode/shuffles.
            assert!(msl.contains("simd_sum(bp_sumf[bp_r])"), "{format}: {msl}");
            assert!(msl.contains("*(device const uint4*)bp_blk"), "{format}: {msl}");
            assert!(!msl.contains("bp_scale = simd_shuffle"), "{format}: {msl}");
            assert!(host.contains("+ 15) / 16"), "{format}: {host}");
            continue;
        }
        if format != "q6_k" {
            // Q3_K/Q2_K: four-row SIMD-group schedule reduced with simd_sum
            // (no butterfly shuffle), like Q4_K.
            assert!(msl.contains("simd_sum(bp_sumf[bp_r])"), "{format}: {msl}");
            assert!(!msl.contains("simd_shuffle_xor"), "{format}: {msl}");
            continue;
        }
        if format == "q6_k" {
            assert!(msl.contains("simd_sum(bp_sumf[bp_r])"), "{format}: {msl}");
            assert!(msl.contains("constexpr uint bp_rows = 2"), "{format}: {msl}");
            assert!(msl.contains("bp_tid = bp_lane / 2, bp_ix = bp_lane % 2"), "{format}: {msl}");
            assert!(msl.contains("float bp_yl[16]"), "{format}: {msl}");
            assert!(host.contains("+ 15) / 16"), "{format}: {host}");
        }
    }
}

#[test]
fn dynamic_quantized_half_bits_are_narrowed_before_metal_bitcast() {
    for format in ["q8_0", "q4_k", "q6_k"] {
        let source = format!(r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, y, m = m, n = n, k = k, format = "{format}")
    y
"#);
        let (msl, _) = metal_codegen(&format!("dynamic_{format}_half_bitcast_width"), &source);
        assert!(
            !msl.contains("as_type<half>(ushort(b["),
            "{format}: a byte-pair expression reaches as_type<half> before explicit 16-bit narrowing:\n{msl}"
        );
        assert!(
            msl.contains("ushort(ushort(b[")
                || msl.contains("as_type<half2>(*(device const uint*)(b + bp_block))")
                || msl.contains("as_type<half>(*(device const ushort*)(b + bp_block"),
            "{format}: expected packed half bits to be narrowed or loaded as an exact-width word:\n{msl}"
        );
    }
}

// Text snapshots cannot catch MSL type-system errors: the generated Rust treats
// the shader as an opaque include_str! and Metal only compiles it at runtime.
// Compile each native K-quant library through newLibraryWithSource so both the
// m == 1 warp-decode branch and the tiled prefill branch are checked by Metal.
#[cfg(target_os = "macos")]
#[test]
fn real_metal_compiles_native_q4_k_and_q6_k_prefill_and_decode_msl() {
    for (format, block_bytes) in [("q4_k", 144), ("q6_k", 210)] {
        let test_name = format!("real_compile_{format}_prefill_decode");
        let source = format!(r#"
req [float32]'kernel'unified compute([float32]'kernel'global a, [uint8]'kernel'global weights, int m, int n, int k) throws:
    mut [float32]'kernel'unified y = [0.0 as float32 for ..<m * n]
    kernel.tensors.linear(a, weights, y, m = m, n = n, k = k, format = "{format}")
    y

let [float32] x = [0.0 as float32 for ..<256]
let [uint8] weights = [0 as uint8 for ..<{block_bytes}]
let result = compute(x, weights, 1, 1, 256)
with result:
    print "compiled {format}"
"#);
        let (_msl, _rs) = metal_codegen(&test_name, &source);
        let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join("metal_codegen").join(&test_name).join("test_metal").join("Cargo.toml");
        let run = common::SharedCargo::new("metal_codegen")
            .args(["run", "--quiet", "--manifest-path"])
            .arg(&manifest)
            .env("CARGO_TERM_COLOR", "never")
            .output()
            .unwrap_or_else(|error| panic!("failed to invoke cargo for {format}: {error}"));
        let stderr = String::from_utf8_lossy(&run.stderr);
        if stderr.contains("no Metal device found") {
            eprintln!("skipping real Metal MSL compilation: no Metal device available");
            return;
        }
        assert!(
            run.status.success(),
            "generated {format} program failed while compiling its combined prefill/decode MSL library through newLibraryWithSource:\n--- stdout ---\n{}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&run.stdout),
            stderr,
        );
    }
}

// ─── device — kernel signature ───────────────────────────────────────────────

#[test]
fn device_unified_field_becomes_device_ptr_buffer() {
    let (msl, _) = metal_codegen("unified_ptr", r#"
kernel Scale:
    mut [float32]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(msl.contains("device float* buf [[buffer(0)]]"),
        "expected device float* buf [[buffer(0)]];\ngot:\n{msl}");
}

#[test]
fn device_global_field_becomes_device_ptr_buffer() {
    let (msl, _) = metal_codegen("global_ptr", r#"
kernel G:
    mut [float32]'global buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] + 1.0
"#);
    assert!(msl.contains("device float* buf [[buffer(0)]]"),
        "expected device float* buf [[buffer(0)]] for 'global;\ngot:\n{msl}");
}

#[test]
fn device_entry_point_has_kernel_attribute() {
    let (msl, _) = metal_codegen("kernel_attr", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(msl.contains("kernel void Scale_kernel("),
        "expected 'kernel void Scale_kernel(' entry point;\ngot:\n{msl}");
}

#[test]
fn device_const_scalar_becomes_constant_ptr_with_deref() {
    let (msl, _) = metal_codegen("const_scalar", r#"
kernel C:
    mut [float32]'unified buf
    let float32'const     factor
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * factor
"#);
    assert!(msl.contains("constant float* __factor [[buffer("),
        "expected constant float* __factor [[buffer(N)]];\ngot:\n{msl}");
    assert!(msl.contains("const float factor = *__factor;"),
        "expected deref of __factor into const local;\ngot:\n{msl}");
}

#[test]
fn device_shared_dynamic_becomes_threadgroup_ptr() {
    let (msl, _) = metal_codegen("shared_dynamic", r#"
kernel S:
    mut [float32]'unified out
    let [float32]'actor  scratch
    def ():
        let tid = .thread.x
        out[tid] = scratch[0]
"#);
    assert!(msl.contains("threadgroup float* scratch [[threadgroup(0)]]"),
        "expected threadgroup pointer param for dynamic 'actor;\ngot:\n{msl}");
    // dynamic 'actor must NOT appear as a device buffer param
    assert!(!msl.contains("device float* scratch"),
        "dynamic 'actor must not appear as device buffer;\ngot:\n{msl}");
}

#[test]
fn device_shared_static_declared_in_body() {
    let (msl, _) = metal_codegen("shared_static", r#"
kernel S:
    mut [float32]'unified out
    let [float32, 32]'actor tile
    def ():
        let tid = .thread.x
        out[tid] = tile[0]
"#);
    assert!(msl.contains("threadgroup float tile[32];"),
        "expected threadgroup T name[N] for static 'actor;\ngot:\n{msl}");
    // static 'actor must not appear as a threadgroup param
    assert!(!msl.contains("tile [[threadgroup("),
        "static 'actor must not appear as threadgroup param;\ngot:\n{msl}");
}

#[test]
fn device_local_fixed_array_declared_in_body() {
    let (msl, _) = metal_codegen("local_array", r#"
kernel L:
    mut [float32]'unified out
    let [float32, 8]'local tmp
    def ():
        let tid = .thread.x
        out[tid] = tmp[0]
"#);
    assert!(msl.contains("float tmp[8];"),
        "expected fixed-size local array in body;\ngot:\n{msl}");
}

// ─── device — built-in position parameters ───────────────────────────────────

#[test]
fn device_builtin_position_params_present() {
    let (msl, _) = metal_codegen("builtin_params", r#"
kernel B:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(msl.contains("[[thread_position_in_threadgroup]]"),
        "expected [[thread_position_in_threadgroup]];\ngot:\n{msl}");
    assert!(msl.contains("[[threadgroup_position_in_grid]]"),
        "expected [[threadgroup_position_in_grid]];\ngot:\n{msl}");
    assert!(msl.contains("[[threads_per_threadgroup]]"),
        "expected [[threads_per_threadgroup]];\ngot:\n{msl}");
    assert!(msl.contains("[[threadgroups_per_grid]]"),
        "expected [[threadgroups_per_grid]];\ngot:\n{msl}");
}

#[test]
fn device_gpu_warp_builtins_map_correctly() {
    let (msl, _) = metal_codegen("gpu_warp_builtins", r#"
kernel W:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        let lane = .warp.lane
        let size = .warp.size
        .warp.sync()
        let a = .warp.shuffle_down(buf[tid], 1)
        let b = .warp.shuffle_up(buf[tid], 1)
        let c = .warp.shuffle_xor(buf[tid], 1)
        let d = .warp.shuffle(buf[tid], 0)
        buf[tid] = a + b + c + d + lane + size
"#);
    assert!(msl.contains("[[thread_index_in_simdgroup]]"),
        "expected [[thread_index_in_simdgroup]];\ngot:\n{msl}");
    assert!(msl.contains("[[threads_per_simdgroup]]"),
        "expected [[threads_per_simdgroup]];\ngot:\n{msl}");
    assert!(msl.contains("__simd_lane_id"), "expected __simd_lane_id;\ngot:\n{msl}");
    assert!(msl.contains("__simd_size"), "expected __simd_size;\ngot:\n{msl}");
    assert!(msl.contains("simdgroup_barrier(mem_flags::mem_none)"),
        "expected simdgroup_barrier;\ngot:\n{msl}");
    assert!(msl.contains("simd_shuffle_down("), "expected simd_shuffle_down;\ngot:\n{msl}");
    assert!(msl.contains("simd_shuffle_up("), "expected simd_shuffle_up;\ngot:\n{msl}");
    assert!(msl.contains("simd_shuffle_xor("), "expected simd_shuffle_xor;\ngot:\n{msl}");
    assert!(msl.contains("simd_shuffle("), "expected simd_shuffle;\ngot:\n{msl}");
    // `buf`'s element type is `float` (MSL `float`, simdgroup-valid) — none of the
    // four shuffle calls above need the int32 round-trip cast added below.
    assert!(!msl.contains("int32_t"), "float shuffle should stay uncast;\ngot:\n{msl}");
}

/// Regression test for a real bug found via `perso/boring-llm`: Metal's
/// `simd_shuffle*` template family rejects 64-bit integers
/// (`__is_valid_simdgroup_type<long>` is false), but Boring's default `int`
/// maps to MSL `int64_t` — so `.warp.shuffle` on an `int` local compiled
/// fine through `boring build` but panicked at first kernel dispatch with
/// "no matching function for call to 'simd_shuffle'" (confirmed on real
/// Apple Silicon hardware). Fixed by shuffling through a narrower
/// `int32_t` view and casting back.
#[test]
fn device_gpu_warp_shuffle_int_operand_gets_int32_roundtrip() {
    let (msl, _) = metal_codegen("gpu_warp_shuffle_int", r#"
kernel W:
    mut [float]'unified out
    def ():
        let tid = .thread.x
        var int v = 0
        v = .warp.shuffle(v, 0)
        var int w = 0
        w = .warp.shuffle_down(w, 1)
        out[tid] = v as float32 + w as float32
"#);
    assert!(
        msl.contains("(int64_t)(simd_shuffle((int32_t)(v_), 0))")
            || msl.contains("(int64_t)(simd_shuffle((int32_t)(v), 0))"),
        "expected int32-round-tripped simd_shuffle for `int` operand;\ngot:\n{msl}"
    );
    assert!(
        msl.contains("(int64_t)(simd_shuffle_down((int32_t)(w")
        , "expected int32-round-tripped simd_shuffle_down for `int` operand;\ngot:\n{msl}"
    );
}

#[test]
fn device_gpu_thread_x_maps_to_thread_pos() {
    let (msl, _) = metal_codegen("gpu_thread_x", r#"
kernel B:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(msl.contains("__thread_pos"),
        "expected __thread_pos for .thread;\ngot:\n{msl}");
    assert!(msl.contains("__thread_pos.x"),
        "expected __thread_pos.x for .thread.x;\ngot:\n{msl}");
}

#[test]
fn device_gpu_block_dim_maps_correctly() {
    let (msl, _) = metal_codegen("gpu_block_dim", r#"
kernel B:
    mut [float]'unified buf
    def ():
        let i = .thread.x + .block.x * .block_dim.x
        buf[i] = buf[i] * 2.0
"#);
    assert!(msl.contains("__block_pos.x"),
        "expected __block_pos.x for .block.x;\ngot:\n{msl}");
    assert!(msl.contains("__block_dim.x"),
        "expected __block_dim.x for .block_dim.x;\ngot:\n{msl}");
}

// ─── device — 'actor'global atomics ──────────────────────────────────────────

#[test]
fn device_actor_global_compound_assign_uses_atomic_fetch_add() {
    let (msl, _) = metal_codegen("atomic_add", r#"
kernel A:
    mut [int32]'actor'global counts
    def ():
        let tid = .thread.x
        counts[0] += tid
"#);
    assert!(msl.contains("atomic_fetch_add_explicit"),
        "expected atomic_fetch_add_explicit for 'actor'global += ;\ngot:\n{msl}");
    assert!(msl.contains("memory_order_relaxed"),
        "expected memory_order_relaxed;\ngot:\n{msl}");
}

// Regression test: `try_atomic_assign`/`try_atomic_method_call` used to cast
// every atomic op through `(device atomic_int*)` unconditionally (8 bytes),
// regardless of the field's real element type — a 4-byte `int32`/`uint32`
// field got the same 8-byte cast, corrupting adjacent GPU memory or producing
// a wrong numeric result (the bit pattern of a neighboring element folded
// into the same "atomic word"). Every existing atomic test before this one
// used a bare `[int]` field (64-bit — `int64_t`, the one case the old
// hardcoded `atomic_long` was actually width-correct for), so none of them
// exercised the 32-bit path at all. See `atomic_msl_cast`'s own doc comment.
#[test]
fn device_actor_global_int32_atomic_uses_32bit_intrinsic_not_atomic_long() {
    let (msl, _) = metal_codegen("atomic_add_int32", r#"
kernel A:
    mut [int32]'actor'global counts
    def ():
        let tid = .thread.x
        counts[0] += tid
"#);
    assert!(msl.contains("(device atomic_int*)&counts[0]"),
        "expected a 4-byte `atomic_int` cast for an `int32` element, not the \
         field-width-blind `atomic_long` (8 bytes);\ngot:\n{msl}");
    assert!(!msl.contains("atomic_long"),
        "must not fall back to the 64-bit `atomic_long` cast for a 32-bit element;\ngot:\n{msl}");
    assert!(msl.contains("device int* counts [[buffer(0)]]"),
        "expected a 4-byte `int*` buffer param for an `int32` field, not `int64_t*`;\ngot:\n{msl}");
}

#[test]
fn device_actor_global_uint32_atomic_uses_32bit_intrinsic_not_atomic_long() {
    let (msl, _) = metal_codegen("atomic_add_uint32", r#"
kernel A:
    mut [uint32]'actor'global counts
    def ():
        let tid = .thread.x
        counts[0] += tid
"#);
    assert!(msl.contains("(device atomic_uint*)&counts[0]"),
        "expected a 4-byte `atomic_uint` cast for a `uint32` element, not the \
         field-width-blind `atomic_long` (8 bytes);\ngot:\n{msl}");
    assert!(!msl.contains("atomic_long"),
        "must not fall back to the 64-bit `atomic_long` cast for a 32-bit element;\ngot:\n{msl}");
}

#[test]
fn device_actor_global_field_has_device_ptr_param() {
    let (msl, _) = metal_codegen("atomic_ptr_param", r#"
kernel A:
    mut [int32]'actor'global counts
    def ():
        let tid = .thread.x
        counts[0] += tid
"#);
    assert!(msl.contains("device int* counts [[buffer(0)]]"),
        "expected device int* counts [[buffer(0)]] for 'actor'global;\ngot:\n{msl}");
}

// ─── device/host — 'actor'unified atomics on host+device DRAM ───────────────

#[test]
fn device_actor_unified_compound_assign_uses_atomic_fetch_add() {
    let (msl, rs) = metal_codegen("actor_unified_add", r#"
kernel A:
    mut [int32]'actor'unified counts
    def ():
        let tid = .thread.x
        counts[0] += tid
"#);
    assert!(msl.contains("atomic_fetch_add_explicit"),
        "expected atomic_fetch_add_explicit for 'actor'unified += ;\ngot:\n{msl}");
    assert!(msl.contains("device int* counts [[buffer(0)]]"),
        "expected device int* counts [[buffer(0)]] for 'actor'unified;\ngot:\n{msl}");
    // Unlike 'actor'global, 'actor'unified is host-visible — it must get the same
    // D2H read accessor 'unified fields get.
    assert!(rs.contains("fn read_counts(&self)"),
        "expected a host-side read_counts() accessor for 'actor'unified;\ngot:\n{rs}");
}

// ─── device — sync barrier ────────────────────────────────────────────────────

#[test]
fn device_sync_emits_threadgroup_barrier() {
    let (msl, _) = metal_codegen("sync_barrier", r#"
kernel S:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = 1.0
        sync
        buf[tid] = buf[tid] + 1.0
"#);
    // Metal uses `threadgroup_barrier` for threadgroup memory sync.
    // The sync comment is emitted by the kernel backend as a Stmt::Comment("sync").
    assert!(msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup)"),
        "expected threadgroup_barrier for sync;\ngot:\n{msl}");
}

// ─── host — struct and Metal plumbing ────────────────────────────────────────

#[test]
fn host_prelude_includes_metal_crate() {
    let (_, rs) = metal_codegen("host_prelude", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("use metal::*;"),
        "expected 'use metal::*;' in host prelude;\ngot:\n{rs}");
    assert!(rs.contains("include_str!(\"../kernels/main.metal\")"),
        "expected include_str! for BORING_MSL;\ngot:\n{rs}");
}

#[test]
fn host_pipeline_init_compiles_msl_and_gets_function() {
    let (_, rs) = metal_codegen("host_pipeline", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("new_library_with_source(BORING_MSL"),
        "expected new_library_with_source;\ngot:\n{rs}");
    assert!(rs.contains("\"Scale_kernel\""),
        "expected get_function(\"Scale_kernel\");\ngot:\n{rs}");
    assert!(rs.contains("new_compute_pipeline_state_with_function"),
        "expected new_compute_pipeline_state_with_function;\ngot:\n{rs}");
}

#[test]
fn host_caches_the_default_metal_device() {
    let (_, rs) = metal_codegen("host_device_cache", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("static __BORING_METAL_DEVICE: std::cell::RefCell<Option<Device>>"),
        "expected a process-thread device cache;\ngot:\n{rs}");
    assert!(rs.contains("if let Some(device) = &*c.borrow() { return device.clone(); }"),
        "expected boring_metal_device() to return the cached handle;\ngot:\n{rs}");
    assert_eq!(rs.matches("Device::system_default()").count(), 1,
        "default-device discovery must appear only in the cache miss path;\ngot:\n{rs}");
    assert_eq!(rs.matches("Device::all()").count(), 0, "no device enumeration is emitted;\ngot:\n{rs}");
}

#[test]
fn host_unified_field_is_metal_buffer() {
    let (_, rs) = metal_codegen("host_buffer_field", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("buf: Buffer,"),
        "expected 'buf: Buffer,' for 'unified field;\ngot:\n{rs}");
}

#[test]
fn host_shared_field_absent_from_rust_struct() {
    let (_, rs) = metal_codegen("host_shared_absent", r#"
kernel S:
    mut [float]'unified out
    let [float]'actor  scratch
    def ():
        let tid = .thread.x
        out[tid] = scratch[0]
"#);
    assert!(!rs.contains("scratch: Buffer"),
        "'actor field must not appear as Buffer in Rust struct;\ngot:\n{rs}");
}

#[test]
fn host_init_uploads_array_via_new_buffer_with_data() {
    // The upload doesn't happen inside `Scale::new` itself -- `data`'s param
    // is already a `Buffer` there; the upload happens at the CONSTRUCTOR
    // CALL SITE instead (`emit_kernel_ctor_args`). A source snippet with no
    // such call site (as this test previously had) can never emit
    // `new_buffer_with_data` anywhere regardless of whether the codegen is
    // correct -- this was a stale test from before that refactor.
    let (_, rs) = metal_codegen("host_htod", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k = Scale(data)
"#);
    assert!(rs.contains("new_buffer_with_data"),
        "expected new_buffer_with_data at the Scale(data) constructor call site;\ngot:\n{rs}");
    // `data` is a plain host Vec<f64> (the general pipeline's float
    // convention) but Metal buffers are always f32 (MSL has no native f64) --
    // missing this cast doesn't fail to compile, it silently copies half the
    // intended bytes (mem::size_of::<f32>() against actual f64 data),
    // confirmed by inspecting the generated Rust directly before this fix.
    assert!(rs.contains("as f32"),
        "expected an explicit f64->f32 cast before uploading the host array;\ngot:\n{rs}");
}

#[test]
fn host_fn_float32_param_passed_directly_to_kernel_ctor_is_vec_f32_not_f64() {
    // Regression test: a `pub req [T]'kernel'unified` host function whose
    // `[float32]` parameter is passed DIRECTLY to a kernel struct's own
    // constructor call (`AddKernel(a, n)`) used to have that parameter's
    // Rust element type wrongly forced to `f64` (`is_float_array_param`
    // didn't distinguish `float32` from bare `float`/`float64`, and the
    // general pipeline's own convention for `float32` is already `f32` --
    // there was never an f64/f32 mismatch to bridge for it in the first
    // place). This produced `a: &Vec<f64>` in the generated signature, a
    // real E0308 (`expected &Vec<f64>, found &Vec<f32>`) at every call site
    // passing a genuine `[float32]`-typed Boring value -- confirmed via a
    // real cross-compile `cargo build` before this fix, and via a real
    // Metal run producing the correct output (`2 3 4` for inputs `1 2 3`)
    // after it.
    let (_, rs) = metal_codegen("host_fn_float32_direct_kernel_ctor", r#"
kernel AddKernel:
    let [float32]'global a
    mut [float32]'unified out
    let int n

    init([float32]'global ai, int ni):
        a = ai
        n = ni
        out = [0.0 for i in 0..<ni]

    def ():
        let i = .thread.x
        if i < n:
            out[i] = a[i] + 1.0

pub req [float32]'kernel'unified add_gpu([float32] a, int n) throws:
    mut k = AddKernel(a, n)
    kernel:
        k(block = n)
    k.out
"#);
    assert!(rs.contains("pub fn add_gpu(a: &Vec<f32>, n: isize)"),
        "expected the [float32] param to render as &Vec<f32>, not &Vec<f64>;\ngot:\n{rs}");
    assert!(!rs.contains("a: &Vec<f64>") && !rs.contains("a: Vec<f64>"),
        "the [float32] param must never be declared as a Vec<f64>;\ngot:\n{rs}");
}

#[test]
fn host_fn_chained_resident_call_arg_no_stray_ref() {
    // Regression test: chaining the result of one `pub req [T]'kernel'unified`
    // host function directly into another such function's non-first `[T]`
    // argument, via a single intermediate `let` binding (`let stage1 =
    // add_one_gpu(a, 4); let stage2 = add_one_gpu(stage1, 4)`), used to emit
    // an extraneous leading `&` around the whole `BoringKernelArg<T>` ->
    // `Vec<T>` materializing match-expression at the second call site --
    // `emit_args_coerced`'s `resident_call_vars` branch always hardcoded
    // `&(match &stage1 { ... })` without ever checking whether the callee's
    // declared parameter at that position was actually `T&` (Borrow-
    // qualified). A plain by-value `[float32]'global` param (as here) must
    // receive the materialized `Vec<f32>` itself, not `&Vec<f32>` -- this was
    // a genuine E0308 (`expected Vec<f32>, found &Vec<f32>`) on a real
    // `cargo build`, confirmed fixed by a real Metal run producing the
    // correct output (`3 4 5 6` for inputs `1 2 3 4` through two chained
    // +1.0 kernel dispatches) after this fix.
    let (_, rs) = metal_codegen("host_fn_chained_resident_call_arg", r#"
kernel AddOneKernel:
    let [float32]'global x
    mut [float32]'unified out
    let int n

    init([float32]'global xi, int ni):
        x = xi
        n = ni
        out = [0.0 for i in 0..<ni]

    def ():
        let cell = .thread.x
        if cell < n:
            out[cell] = x[cell] + 1.0

pub req [float32]'kernel'unified add_one_gpu([float32]'global x, int n) throws:
    mut k = AddOneKernel(x, n)
    kernel:
        k(block = 256, grid = 1)
    k.out

[float32] passthrough([float32] x):
    x

def main() throws:
    let a = [1.0, 2.0, 3.0, 4.0]
    let stage1 = add_one_gpu(a, 4)
    let stage2 = add_one_gpu(stage1, 4)
    let result = passthrough(stage2)
    print "{result[0]}"
"#);
    assert!(rs.contains("add_one_gpu(&stage1, 4)"),
        "expected the resident GPU argument to remain resident across the chained call;\ngot:\n{rs}");
    assert!(rs.contains("passthrough(&(match &stage2 {"),
        "expected materialization only at the ordinary host-function boundary;\ngot:\n{rs}");
}

#[test]
fn host_fn_alias_of_resident_local_stays_resident() {
    // Regression test: a plain alias of a resident GPU local (`let z = y`, where
    // `y` is bound to a `'kernel'unified`-returning call) used to fall through to
    // the host-array `let` path, so `z` was never registered as resident and
    // `add2(y, z, n)` wrapped it as `BoringKernelArg::Host(z.clone())` -- a hard
    // E0308 (`expected Vec<f32>, found BoringKernelArg<f32>`) -- and `let z = y;`
    // also moved `y` out from under its own later uses. The alias must be a
    // cheap `Arc::clone`-style `.clone()` that stays resident, exactly like `y`.
    let (_, rs) = metal_codegen("host_fn_resident_alias", r#"
kernel AddKernel:
    let [float32]'global a
    let [float32]'global b
    mut [float32]'unified out
    let int n

    init([float32]'global aa, [float32]'global bb, int nn):
        a = aa
        b = bb
        n = nn
        out = [0.0 as float32 for ..<nn]

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = a[i] + b[i]

pub req [float32]'kernel'unified add2([float32]'kernel'global a, [float32]'kernel'global b, int n) throws:
    mut k = AddKernel(a, b, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out

[float32] passthrough([float32] x):
    x

def main() throws:
    let n = 8
    let x = add2([1.0 as float32 for ..<n], [2.0 as float32 for ..<n], n)
    let y = add2(x, x, n)
    let z = y
    var v = x
    v = y
    let [float32] h = z
    let w = add2(y, z, n)
    let u = add2(v, w, n)
    let r = passthrough(h)
    with u:
        print "{u[0]} {r[0]}"
"#);
    assert!(rs.contains("let z = y.clone();"),
        "a plain alias of a resident local must be a resident clone;\ngot:\n{rs}");
    assert!(rs.contains("add2(&y, &z, n)"),
        "the alias must be passed exactly like the original (resident), not Host-wrapped;\ngot:\n{rs}");
    assert!(!rs.contains("BoringKernelArg::Host(z.clone())"),
        "the alias must never be re-wrapped as a host array;\ngot:\n{rs}");
    assert!(rs.contains("let mut v = x.clone();") && rs.contains("v = y.clone();"),
        "`var` aliases and reassignment from a resident local must stay resident;\ngot:\n{rs}");
    assert!(rs.contains("add2(&v, &w, n)"),
        "an alias of an alias must stay resident;\ngot:\n{rs}");
    assert!(rs.contains("let h = match &z {"),
        "an explicit non-resident annotation must materialize the alias by reference;\ngot:\n{rs}");
}

#[test]
fn resident_buffer_lengths_and_readback_use_declared_device_element_type() {
    let (_, rs) = metal_codegen("resident_element_sizes", r#"
kernel Bytes:
    mut [uint8]'unified out
    init(int n):
        out = [0 as uint8 for ..<n]
    def ():
        let i = .thread.x
        out[i] = (i + 1) as uint8

kernel Ints:
    mut [int32]'unified out
    init(int n):
        out = [0 as int32 for ..<n]
    def ():
        let i = .thread.x
        out[i] = (i + 10) as int32

kernel Doubles:
    mut [float64]'unified out
    init(int n):
        out = [0.0 for ..<n]
    def ():
        let i = .thread.x
        out[i] = (i + 20) as float64

pub req [uint8]'kernel'unified bytes_gpu(int n) throws:
    mut k = Bytes(n)
    kernel:
        k(block = n)
    k.out

pub req [int32]'kernel'unified ints_gpu(int n) throws:
    mut k = Ints(n)
    kernel:
        k(block = n)
    k.out

pub req [float64]'kernel'unified doubles_gpu(int n) throws:
    mut k = Doubles(n)
    kernel:
        k(block = n)
    k.out
"#);

    assert!(rs.contains("fn __boring_gpu_copy_d2h<T: Copy>"));
    assert!(rs.contains("mem::size_of::<T>()"));
    assert!(rs.contains("ptr = buf.contents() as *const T"));
    assert!(rs.contains("k.out.length() as usize) / std::mem::size_of::<u8>()"), "uint8 resident count must use u8 width:\n{rs}");
    assert!(rs.contains("k.out.length() as usize) / std::mem::size_of::<i32>()"), "int32 resident count must use i32 width:\n{rs}");
    // Metal represents both Boring float widths as its native f32 buffer element.
    assert!(rs.contains("k.out.length() as usize) / std::mem::size_of::<f32>()"), "float64 resident count must use Metal's actual device width:\n{rs}");
    assert!(!rs.contains("fn __boring_gpu_copy_d2h<T>(_device: &Device, _queue: &Device, buf: &Buffer) -> Vec<f32>"));
}

#[test]
fn resident_uint8_int32_float64_lengths_and_readback_run_on_metal() {
    let test_name = "resident_element_sizes_run";
    let (_msl, _rs, _toml) = run_metal(test_name, r#"
kernel CopyU8:
    let [uint8]'global src
    mut [uint8]'unified out
    let int n
    init([uint8]'global s, int nn):
        src = s
        n = nn
        out = [0 as uint8 for ..<nn]
    def ():
        let i = .thread.x
        if i < n:
            out[i] = src[i]

kernel CopyI32:
    let [int32]'global src
    mut [int32]'unified out
    let int n
    init([int32]'global s, int nn):
        src = s
        n = nn
        out = [0 as int32 for ..<nn]
    def ():
        let i = .thread.x
        if i < n:
            out[i] = src[i]

kernel CopyF64:
    let [float64]'global src
    mut [float64]'unified out
    let int n
    init([float64]'global s, int nn):
        src = s
        n = nn
        out = [0.0 for ..<nn]
    def ():
        let i = .thread.x
        if i < n:
            out[i] = src[i]

kernel LengthU8:
    let [uint8]'global src
    mut [int32]'unified out
    let int n
    init([uint8]'global s, int nn):
        src = s
        n = nn
        out = [0 as int32 for ..<1]
    def ():
        if .thread.x == 0:
            out[0] = n as int32

kernel LengthI32:
    let [int32]'global src
    mut [int32]'unified out
    let int n
    init([int32]'global s, int nn):
        src = s
        n = nn
        out = [0 as int32 for ..<1]
    def ():
        if .thread.x == 0:
            out[0] = n as int32

kernel LengthF64:
    let [float64]'global src
    mut [int32]'unified out
    let int n
    init([float64]'global s, int nn):
        src = s
        n = nn
        out = [0 as int32 for ..<1]
    def ():
        if .thread.x == 0:
            out[0] = n as int32

pub req [uint8]'kernel'unified upload_u8([uint8]'global src) throws:
    let n = src.length
    mut k = CopyU8(src, n)
    kernel:
        k(block = n)
    k.out
pub req [int32]'kernel'unified upload_i32([int32]'global src) throws:
    let n = src.length
    mut k = CopyI32(src, n)
    kernel:
        k(block = n)
    k.out
pub req [float64]'kernel'unified upload_f64([float64]'global src) throws:
    let n = src.length
    mut k = CopyF64(src, n)
    kernel:
        k(block = n)
    k.out
pub req [int32]'kernel'unified length_u8([uint8]'global src) throws:
    let n = src.length
    mut k = LengthU8(src, n)
    kernel:
        k(block = 1)
    k.out
pub req [int32]'kernel'unified length_i32([int32]'global src) throws:
    let n = src.length
    mut k = LengthI32(src, n)
    kernel:
        k(block = 1)
    k.out
pub req [int32]'kernel'unified length_f64([float64]'global src) throws:
    let n = src.length
    mut k = LengthF64(src, n)
    kernel:
        k(block = 1)
    k.out

def main() throws:
    let a = upload_u8([1 as uint8, 2 as uint8, 3 as uint8, 4 as uint8, 5 as uint8])
    let an = length_u8(a)
    with an:
        print "u8 len={an[0]}"
    with a:
        print "u8 value={a[4]}"
    let b = upload_i32([10 as int32, 20 as int32, 30 as int32])
    let bn = length_i32(b)
    with bn:
        print "i32 len={bn[0]}"
    with b:
        print "i32 value={b[2]}"
    let c = upload_f64([1.5, 2.5])
    let cn = length_f64(c)
    with cn:
        print "f64 len={cn[0]}"
    with c:
        print "f64 value={c[1]}"
"#);

    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "generated Metal resident-buffer repro failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "u8 len=5\nu8 value=5\ni32 len=3\ni32 value=30\nf64 len=2\nf64 value=2.5");
}

// ─── host — __boring_launch ───────────────────────────────────────────────────

#[test]
fn host_boring_launch_signature() {
    let (_, rs) = metal_codegen("host_launch_sig", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("fn __boring_launch(&mut self, block_dim: (u32,u32,u32), grid_dim: Option<(u32,u32,u32)>"),
        "expected __boring_launch with Option grid_dim;\ngot:\n{rs}");
}

#[test]
fn host_boring_launch_dispatches_thread_groups() {
    let (_, rs) = metal_codegen("host_dispatch", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("dispatch_thread_groups("),
        "expected dispatch_thread_groups in __boring_launch;\ngot:\n{rs}");
    assert!(rs.contains("MTLSize"),
        "expected MTLSize for grid/block dims;\ngot:\n{rs}");
}

#[test]
fn host_boring_launch_waits_for_completion() {
    let (_, rs) = metal_codegen("host_wait", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("wait_until_completed()"),
        "expected wait_until_completed() for Metal synchronous launch;\ngot:\n{rs}");
}

#[test]
fn host_auto_grid_sizing_from_first_array_len() {
    let (_, rs) = metal_codegen("auto_grid", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("(n + block_dim.0 - 1) / block_dim.0"),
        "expected auto grid ceil-div expression;\ngot:\n{rs}");
    assert!(rs.contains("grid_dim: Option<(u32,u32,u32)>"),
        "expected Option grid_dim for auto-grid kernel;\ngot:\n{rs}");
}

#[test]
fn host_dynamic_shared_sets_threadgroup_memory_length() {
    let (_, rs) = metal_codegen("threadgroup_mem", r#"
kernel D:
    mut [float]'unified out
    let [float]'actor  scratch
    def ():
        let tid = .thread.x
        out[tid] = scratch[0]
"#);
    assert!(rs.contains("set_threadgroup_memory_length("),
        "expected set_threadgroup_memory_length for dynamic 'actor;\ngot:\n{rs}");
}

#[test]
fn host_encoder_sets_buffer_for_unified_field() {
    let (_, rs) = metal_codegen("set_buffer", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("set_buffer(0, Some(&self.buf)"),
        "expected set_buffer(0, Some(&self.buf));\ngot:\n{rs}");
}

#[test]
fn host_const_scalar_uses_set_bytes() {
    let (_, rs) = metal_codegen("const_set_bytes", r#"
kernel C:
    mut [float]'unified buf
    let float'const     factor
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * factor
"#);
    assert!(rs.contains("set_bytes("),
        "expected set_bytes for 'const scalar field;\ngot:\n{rs}");
    assert!(rs.contains("&self.factor"),
        "expected &self.factor in set_bytes;\ngot:\n{rs}");
}

// ─── host — read accessor ─────────────────────────────────────────────────────

#[test]
fn host_read_accessor_generated_for_unified_array() {
    let (_, rs) = metal_codegen("read_accessor", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("fn read_buf("),
        "expected read_buf accessor for 'unified array;\ngot:\n{rs}");
    assert!(rs.contains("from_raw_parts"),
        "expected unsafe slice in read accessor;\ngot:\n{rs}");
}

#[test]
fn host_gpu_failure_surfaces_as_a_real_error_not_silent_wrong_behavior() {
    // Before this fix, `__boring_metal_flush` only called `wait_until_completed()`
    // and never inspected the command buffer's own status -- a GPU-side failure
    // (invalid threadgroup size, out-of-bounds access, device removal, ...)
    // completed with `status() == Error` and nobody looked, so `read_buf()`
    // happily read back whatever garbage/zeroed memory was left, reporting
    // success regardless. Confirmed via a real `cargo check` against the real
    // `metal` crate that this whole chain (flush -> read_<field> -> call site)
    // compiles end-to-end.
    let (_, rs) = metal_codegen("gpu_failure_surfaces", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k = Scale(data)
kernel:
    k(block = 2)
print "{k.buf[0]}"
"#);
    assert!(rs.contains("fn __boring_metal_flush() -> Result<(), Box<dyn std::error::Error + Send + Sync>>"),
        "expected __boring_metal_flush to return a real Result;\ngot:\n{rs}");
    assert!(rs.contains("buf.status() == MTLCommandBufferStatus::Error"),
        "expected __boring_metal_flush to check the command buffer's completion status;\ngot:\n{rs}");
    assert!(rs.contains("fn read_buf(&self) -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>>"),
        "expected read_buf to propagate a real Result instead of silently returning garbage on failure;\ngot:\n{rs}");
    assert!(rs.contains("__boring_metal_flush()?;"),
        "expected read_buf to propagate __boring_metal_flush's error via ?;\ngot:\n{rs}");
    assert!(rs.contains("k.read_buf()?[0 as usize]"),
        "expected the k.buf[0] read call site to propagate via ? into main()'s own Result;\ngot:\n{rs}");
}

#[test]
fn dtod_ctor_arg_uses_real_device_to_device_copy_not_an_objc_retain() {
    // `Scale(k1.buf)` used to pass `k1.buf.clone()` straight through -- but
    // `Buffer::clone()` in the real `metal` crate is just an ObjC `retain`
    // (a reference-count bump, confirmed against the crate's
    // `foreign_type!`-generated impl), NOT a content copy. k1 and k2 ended up
    // sharing the exact same underlying `MTLBuffer`: dispatching k1 again
    // afterward would silently change k2's "own" buffer too, with no compile
    // error (unlike the analogous bug in cuda::host/rocm::host, a real
    // E0382 the Rust compiler catches). `__boring_metal_buffer_copy`
    // allocates a fresh buffer and enqueues a GPU blit into it instead.
    let (_, rs) = metal_codegen("dtod_candidate", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0, 2.0]
mut k1 = Scale(data)
kernel:
    k1(block = 2)
mut k2 = Scale(k1.buf)
kernel:
    k1(block = 2)
    k2(block = 2)
print "{k1.buf[0]}"
"#);
    assert!(rs.contains("fn __boring_metal_buffer_copy(dev: &Device, buf: &Buffer) -> Result<Buffer, Box<dyn std::error::Error + Send + Sync>>"),
        "expected a real buffer-copy helper (new buffer + GPU blit);\ngot:\n{rs}");
    assert!(rs.contains("blit.copy_from_buffer(buf, 0, &new_buf, 0, len);"),
        "expected the copy helper to enqueue a Metal blit;\ngot:\n{rs}");
    assert!(!rs.contains("std::ptr::copy_nonoverlapping"),
        "device-to-device copies must not memcpy through the CPU;\ngot:\n{rs}");
    assert!(rs.contains("Scale::new(boring_metal_device(), __boring_metal_buffer_copy(&boring_metal_device(), &k1.buf)?)"),
        "expected the k2 constructor call to use the real copy helper, not a bare Buffer::clone() retain;\ngot:\n{rs}");
}

#[test]
fn final_use_kernel_output_to_read_only_input_is_zero_copy() {
    let (_, rs) = metal_codegen("read_only_inline_handoff", r#"
kernel AddOne:
    let [float32]'global a
    mut [float32]'unified out
    let int n
    init([float32]'global ai, int nn):
        a = ai
        n = nn
        out = [0.0 for ..<nn]
    def ():
        let i = .thread.x
        if i < n:
            out[i] = a[i] + 1.0

pub req [float32]'kernel'unified chained([float32]'global x, int n) throws:
    mut k1 = AddOne(x, n)
    kernel:
        k1(block = 256, grid = 1)
    mut k2 = AddOne(k1.out, n)
    kernel:
        k2(block = 256, grid = 1)
    k2.out
"#);
    assert!(rs.contains("AddOne::new(boring_metal_device(), k1.out.clone(), n)"),
        "a final-use output handed to a read-only input should retain the MTLBuffer;\ngot:\n{rs}");
    assert!(!rs.contains("__boring_metal_buffer_copy(&boring_metal_device(), &k1.out)"),
        "the zero-copy hand-off must not allocate or blit;\ngot:\n{rs}");
}

#[test]
fn read_only_input_copies_when_source_kernel_is_used_again() {
    let (_, rs) = metal_codegen("read_only_handoff_source_reused", r#"
kernel Produce:
    mut [float]'unified out
    init([float]'unified initial):
        out = initial
    def ():
        out[.thread.x] = 1.0

kernel Consume:
    let [float]'global input
    init([float]'global value):
        input = value
    def ():
        let x = input[.thread.x]

def run() throws:
    mut k1 = Produce([0.0, 0.0])
    kernel:
        k1(block = 2)
    mut k2 = Consume(k1.out)
    kernel:
        k1(block = 2)
        k2(block = 2)
"#);
    assert!(rs.contains("Consume::new(boring_metal_device(), __boring_metal_buffer_copy(&boring_metal_device(), &k1.out)?)"),
        "a later source-kernel use must preserve independent-value semantics;\ngot:\n{rs}");
}

#[test]
fn read_only_kernel_input_reuses_explicitly_resident_local_buffer() {
    let (_, rs) = metal_codegen("resident_read_only_input", r#"
kernel Produce:
    mut [float]'unified out
    init([float]'unified initial):
        out = initial
    def ():
        out[.thread.x] = 1.0

kernel Consume:
    let [float]'global input
    mut [float]'unified out
    init([float]'global value, [float]'unified result):
        input = value
        out = result
    def ():
        out[.thread.x] = input[.thread.x]

req [float]'kernel'unified produce() throws:
    mut p = Produce([0.0, 0.0])
    kernel:
        p(block = 2)
    p.out

def main() throws:
    let [float]'kernel'unified value = produce()
    mut c = Consume(value, [0.0, 0.0])
    kernel:
        c(block = 2)
"#);
    assert!(rs.contains("BoringKernelArg::Resident(buf, _) => buf.clone()"),
        "read-only Metal input should retain the resident Buffer without copying its contents:\n{rs}");
}

// ─── host — struct `count`/`length` field & method shadowing ─────────────────
//
// A plain (non-kernel) struct's own methods used to be custom-emitted by
// this backend's `HostEmitter` (as opposed to the already-correct general/std
// pipeline splice) for a `Screen`-driven program; a Screen program now takes the
// general pipeline's output for plain fn/struct/enum too (so render-loop host
// helpers work), and these tests pin that neither path shadows a real
// `count`/`length` field or method. The `self.count`/`self.count()`
// guard in `host.rs`'s `expr()` (`Field` and `MethodCall` cases) covers: before
// the fix, a real user field or method literally named `count`/`length`
// (Boring's builtin array-length shortcut) was unconditionally rewritten to
// `.len() as isize` even on `self`, producing `self.len() as isize` — nonsense
// Rust, since `self` has no such method. Mirrors the identical, already-fixed
// guard in the general transpiler (`emit_expr.rs`'s `emit_expr_field` /
// `emit_top.rs`'s `emit_expr_owned`).

#[test]
fn screen_struct_self_count_field_not_shadowed_by_len_builtin() {
    let (_, rs) = metal_codegen("screen_self_count_field", r#"
let width = 4
let height = 4
let screen = Screen(Dimension(width, height), title = "Test")

struct Counter:
    int count
    req int get():
        self.count

kernel Noop:
    mut [uint]'surface pixels
    init():
        pixels = [0 for ..<width * height]
    def ():
        let tid = .thread.x
        pixels[tid] = 0

var k = Noop()
let c = Counter(5)
print "{c.get()}"

kernel:
    loop:
        k(block = (4, 4))
        screen.present(k.pixels)
        break
"#);
    assert!(rs.contains("fn get(&self) -> isize {\n        self.count.clone()\n    }"),
        "expected `self.count` to read the real declared field, not the `.length`/`.count` \
         array-length builtin;\ngot:\n{rs}");
    let user_impl = &rs[rs.find("impl Counter {").expect("user impl")..];
    let user_impl = &user_impl[..user_impl.find("\n}\n").unwrap_or(user_impl.len())];
    assert!(!user_impl.contains("self.len() as isize"),
        "`self.count` must not be shadowed by the `.len() as isize` builtin shortcut;\ngot:\n{rs}");
}

#[test]
fn screen_struct_self_count_method_not_shadowed_by_len_builtin() {
    let (_, rs) = metal_codegen("screen_self_count_method", r#"
let width = 4
let height = 4
let screen = Screen(Dimension(width, height), title = "Test")

struct Ledger:
    int total
    req int count():
        self.total
    req int double_count():
        self.count() * 2

kernel Noop:
    mut [uint]'surface pixels
    init():
        pixels = [0 for ..<width * height]
    def ():
        let tid = .thread.x
        pixels[tid] = 0

var k = Noop()
let ledger = Ledger(10)
print "{ledger.double_count()}"

kernel:
    loop:
        k(block = (4, 4))
        screen.present(k.pixels)
        break
"#);
    assert!(rs.contains("(self.count() * 2)"),
        "expected `self.count()` to call the real declared method, not the `.length`/`.count` \
         array-length builtin;\ngot:\n{rs}");
    let user_impl = &rs[rs.find("impl Ledger {").expect("user impl")..];
    let user_impl = &user_impl[..user_impl.find("\n}\n").unwrap_or(user_impl.len())];
    assert!(!user_impl.contains("self.len() as isize"),
        "`self.count()` must not be shadowed by the `.len() as isize` builtin shortcut;\ngot:\n{rs}");
}

// ─── infrastructure — Cargo.toml ─────────────────────────────────────────────

#[test]
fn cargo_toml_depends_on_metal_crate() {
    let toml = cargo_toml("infra_cargo_toml", r#"
kernel Scale:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(toml.contains("metal"),
        "Cargo.toml must depend on the metal crate;\ngot:\n{toml}");
}

// ─── saxpy example ────────────────────────────────────────────────────────────

#[test]
fn example_saxpy_metal() {
    let src = std::fs::read_to_string("examples/saxpy.br").expect("examples/saxpy.br not found");
    let (msl, rs) = metal_codegen("saxpy_example", &src);

    // MSL kernel
    assert!(msl.contains("kernel void Saxpy_kernel("), "missing Saxpy_kernel;\ngot:\n{msl}");
    assert!(msl.contains("device float* y [[buffer("), "missing y buffer param;\ngot:\n{msl}");

    // Host struct
    assert!(rs.contains("struct Saxpy"),  "missing struct Saxpy;\ngot:\n{rs}");
    assert!(rs.contains("buf: Buffer,") || rs.contains("y: Buffer,"),
        "missing Buffer field in Saxpy;\ngot:\n{rs}");
    assert!(rs.contains("new_library_with_source(BORING_MSL"),
        "missing MSL compile step;\ngot:\n{rs}");
}

// ─── KernelHandle must_use ─────────────────────────────────────────────────────

#[test]
fn kernel_handle_is_must_use() {
    // Dropping a `KernelHandle<T>` without `.wait`/`.inner` used to compile
    // silently -- `#[must_use]` turns that into a compiler warning instead.
    let (_, rs) = metal_codegen("kernel_handle_must_use", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(
        rs.contains("#[must_use = \"a KernelHandle must be waited on (.wait/.inner) or the launch may not be synchronized\"]\nstruct KernelHandle<T>"),
        "expected #[must_use] directly above struct KernelHandle<T>;\ngot:\n{rs}"
    );
}

// ─── GPU error classification ─────────────────────────────────────────────────

#[test]
fn command_buffer_failure_extracts_real_nserror_code() {
    // Previously `status() == MTLCommandBufferStatus::Error` was the only
    // check -- `{:?}` on the status enum just printed the literal word
    // "Error", no indication of the actual cause. `CommandBufferRef`
    // implements `objc::Message` (confirmed against real metal 0.29 source
    // -- the crate's own generated Debug impl relies on this same fact to
    // call `debugDescription`), so the real NSError and its `code` are one
    // `msg_send![..., error]` away, classified against Apple's own
    // MTLCommandBufferError codes. `objc` is now an unconditional
    // dependency (previously only added when `Screen` was present) since
    // every program's `__boring_metal_flush` needs it, not just the display
    // path. Verified to compile clean via a real cargo check against real
    // metal 0.29 + objc 0.2, for both a plain compute program and a real
    // Screen-using example (`examples/plasma_metal.br`) -- confirming no
    // duplicate `extern crate objc;`.
    let (_, rs) = metal_codegen("metal_error_classify", r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0
"#);
    assert!(rs.contains("#[macro_use] extern crate objc;"),
        "expected objc to be an unconditional dependency, not gated on Screen;\ngot:\n{rs}");
    assert!(rs.contains("let buf_ref: &CommandBufferRef = &buf;"),
        "expected a &CommandBufferRef borrow for the msg_send call;\ngot:\n{rs}");
    assert!(rs.contains("objc::msg_send![buf_ref, error]"),
        "expected the real NSError to be fetched via msg_send![.., error];\ngot:\n{rs}");
    assert!(rs.contains("8  => \"out of memory\","),
        "expected MTLCommandBufferError code 8 classified as out of memory;\ngot:\n{rs}");
    assert!(rs.contains("3  => \"page fault (illegal memory access)\","),
        "expected MTLCommandBufferError code 3 classified as illegal memory access;\ngot:\n{rs}");
}

// ─── atomic min/max/swap/cas ───────────────────────────────────────────────────

#[test]
fn device_atomic_method_calls_map_to_msl_intrinsics() {
    // min/max/swap map directly onto MSL's atomic_fetch_min/max_explicit and
    // atomic_exchange_explicit, which already return the previous value like
    // their CUDA/HIP equivalents. cas is a real shape mismatch: MSL's
    // atomic_compare_exchange_weak_explicit takes a pointer to the expected
    // value and returns a bool, not the previous value directly -- bridged
    // via a GNU/Clang statement-expression (`({ ... })`, supported by
    // Metal's Clang-based compiler) so it's still usable as one expression.
    let (msl, _) = metal_codegen("atomic_methods", r#"
kernel Histogram:
    mut [int32]'actor'global counts
    init([int32]'actor'global data):
        counts = data
    def ():
        let bucket = .thread.x
        counts[bucket].min(5)
        counts[bucket].max(5)
        let old_swap = counts[bucket].swap(0)
        let old_cas = counts[bucket].cas(0, 1)
"#);
    assert!(msl.contains("atomic_fetch_min_explicit((device atomic_int*)&counts[bucket], (int)(5), memory_order_relaxed)"),
        "expected atomic_fetch_min_explicit;\ngot:\n{msl}");
    assert!(msl.contains("atomic_fetch_max_explicit((device atomic_int*)&counts[bucket], (int)(5), memory_order_relaxed)"),
        "expected atomic_fetch_max_explicit;\ngot:\n{msl}");
    assert!(msl.contains("atomic_exchange_explicit((device atomic_int*)&counts[bucket], (int)(0), memory_order_relaxed)"),
        "expected atomic_exchange_explicit;\ngot:\n{msl}");
    assert!(msl.contains("atomic_compare_exchange_weak_explicit((device atomic_int*)&counts[bucket], &__boring_cas_exp, (int)(1), memory_order_relaxed, memory_order_relaxed); __boring_cas_exp; }"),
        "expected atomic_compare_exchange_weak_explicit bridged via a statement-expression;\ngot:\n{msl}");
}

// ─── Labeled multi-dimensional arrays (docs/array-multidim-types.md) ───────

#[test]
fn device_labeled_index_lowers_to_row_major_index() {
    let (msl, _) = metal_codegen("labeled_at", r#"
kernel Img:
    mut [float, width = 4, height = 4]'unified img
    init([float, width = 4, height = 4]'unified data):
        img = data
    def ():
        let c = .thread.x
        let r = .thread.y
        img[width = c, height = r] = img[width = c, height = r] * 2.0
"#);
    assert!(msl.contains("img[c + r * 4]"),
        "expected [width=c,height=r] to lower to row-major c + r*width;\ngot:\n{msl}");
}

#[test]
fn device_labeled_array_field_becomes_device_buffer_param() {
    let (msl, _) = metal_codegen("labeled_ptr_param", r#"
kernel Img:
    mut [float32, width = 4, height = 4]'unified img
    init([float32, width = 4, height = 4]'unified data):
        img = data
    def ():
        let c = .thread.x
        let r = .thread.y
        img[width = c, height = r] = 0.0
"#);
    assert!(msl.contains("device float* img [[buffer(0)]]"),
        "expected a LabeledArray field to become a device buffer param, same as [T]'unified;\ngot:\n{msl}");
}

#[test]
fn host_labeled_array_field_infers_2d_grid() {
    let (_, rs) = metal_codegen("labeled_2d_grid", r#"
kernel Img:
    mut [float, width = 16, height = 32]'unified img
    init([float, width = 16, height = 32]'unified data):
        img = data
    def ():
        let c = .thread.x
        let r = .thread.y
        img[width = c, height = r] = img[width = c, height = r] * 2.0
"#);
    assert!(rs.contains("((16 + block_dim.0 - 1) / block_dim.0)"),
        "expected grid.x inferred from width=16;\ngot:\n{rs}");
    assert!(rs.contains("((32 + block_dim.1 - 1) / block_dim.1)"),
        "expected grid.y inferred from height=32;\ngot:\n{rs}");
}

#[test]
fn host_dynamic_labeled_array_field_infers_2d_grid_from_shadow_fields() {
    let (_, rs) = metal_codegen("dynamic_labeled_2d_grid", r#"
kernel Img:
    mut [float, width, height]'unified img
    init([float]'unified data, uint w, uint h):
        img = data.reshape(width = w, height = h)
    def ():
        let c = .thread.x
        let r = .thread.y
        img[width = c, height = r] = img[width = c, height = r] * 2.0
"#);
    assert!(rs.contains("self.__img_axis0"), "expected grid.x inferred from the __img_axis0 shadow field;\ngot:\n{rs}");
    assert!(rs.contains("self.__img_axis1"), "expected grid.y inferred from the __img_axis1 shadow field;\ngot:\n{rs}");
    // No negative "doesn't fall back to 1D" assertion: `self.img.length()`
    // legitimately appears elsewhere, in the `read_img()` accessor.
}

#[test]
fn host_labeled_array_field_is_metal_buffer() {
    let (_, rs) = metal_codegen("labeled_buffer_field", r#"
kernel Img:
    mut [float, width = 4, height = 4]'unified img
    init([float, width = 4, height = 4]'unified data):
        img = data
    def ():
        let c = .thread.x
        let r = .thread.y
        img[width = c, height = r] = img[width = c, height = r] * 2.0
"#);
    assert!(rs.contains("img: Buffer,"),
        "expected bare 'unified LabeledArray field to become a Buffer host field, same as [T]'unified;\ngot:\n{rs}");
}

#[test]
fn gpu_resident_struct_field_stays_resident_through_array_elements() {
    let test_name = "resident_struct_field_array_element";
    let (_, rs) = metal_codegen(test_name, r#"
kernel CopyKernel:
    let [float32]'global src
    mut [float32]'unified out
    let int n
    init([float32]'global s, int nn):
        src = s
        n = nn
        out = [0.0 for ..<nn]
    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = src[i]

kernel MulKernel:
    let [float32]'global w
    let [float32]'global x
    mut [float32]'unified out
    let int n
    init([float32]'global ww, [float32]'global xx, int nn):
        w = ww
        x = xx
        n = nn
        out = [0.0 for ..<nn]
    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = w[i] * x[i]

pub req [float32]'kernel'unified upload_gpu([float32]'global src, int n) throws:
    mut k = CopyKernel(src, n)
    kernel:
        k(block = 256, grid = (n + 255) / 256)
    k.out

pub req [float32]'kernel'unified mul_gpu([float32]'global w, [float32]'global x, int n) throws:
    mut k = MulKernel(w, x, n)
    kernel:
        k(block = 256, grid = (n + 255) / 256)
    k.out

struct Layer:
    [float32]'kernel'unified w
    [float32] host_metadata

struct Model:
    [Layer] layers

struct Outer:
    Model model

def float run_param(Layer& layer, int n) throws:
    let x = [10.0 as float32 for ..<n]
    let y = mul_gpu(layer.w, x, n)
    with y:
        return y[3] as float

def float run_alias(Model& m, int n) throws:
    let layer = m.layers[0]
    let x = [10.0 as float32 for ..<n]
    let y = mul_gpu(layer.w, x, n)
    with y:
        return y[3] as float

def float run_direct(Model& m, int n) throws:
    let x = [10.0 as float32 for ..<n]
    let y = mul_gpu(m.layers[0].w, x, n)
    with y:
        return y[3] as float

def float run_nested(Outer& outer, int n) throws:
    let x = [10.0 as float32 for ..<n]
    let y = mul_gpu(outer.model.layers[0].w, x, n)
    with y:
        return y[3] as float

def float run_loop(Model& m, int n) throws:
    for layer in m.layers:
        return run_param(layer, n)
    return 0.0

def main() throws:
    let n = 4
    let host_w = [1.0 as float32, 2.0 as float32, 3.0 as float32, 4.0 as float32]
    let w = upload_gpu(host_w, n)
    var layers = []
    layers.push(Layer(w, [99.0 as float32]))
    let m = Model(layers)
    let outer = Outer(m)
    print run_direct(m, n)
    print run_alias(m, n)
    print run_param(m.layers[0], n)
    print run_nested(outer, n)
    print run_loop(m, n)
"#);
    assert!(rs.contains("struct Layer"));
    assert!(rs.contains("w: BoringKernelArg<f32>"), "resident field must retain its wrapper:\n{rs}");
    assert!(rs.contains("mul_gpu(&layer.w"),
        "aliased array element's resident field must pass through:\n{rs}");
    assert!(rs.contains("mul_gpu(&m.layers[(0) as usize].w"),
        "direct array-element resident field must pass through without cloning the element:\n{rs}");
    assert!(rs.contains("mul_gpu(&outer.model.layers[(0) as usize].w"),
        "nested field/index chain must retain resident field type:\n{rs}");
    assert!(!rs.contains("m.layers[(0) as usize].clone().w"),
        "reading one resident field must not deep-clone the complete array element:\n{rs}");
    assert!(!rs.contains("BoringKernelArg::Host((layer.w).clone())"));
    assert!(!rs.contains("BoringKernelArg::Host((m.layers[(0) as usize].w).clone())"));
    assert!(rs.contains("pub enum BoringKernelArg<T>"));
    assert!(rs.contains("impl<T: std::fmt::Debug> std::fmt::Debug for BoringKernelArg<T>"));
    assert!(rs.contains("impl<T: PartialEq> PartialEq for BoringKernelArg<T>"));

    let project = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal");
    let run = Command::new("cargo")
        .args(["run", "--release", "--quiet"])
        .current_dir(&project)
        .output()
        .unwrap_or_else(|e| panic!("failed to run generated resident-field project: {e}"));
    assert!(run.status.success(), "generated resident-field project failed:\n{}",
        String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8_lossy(&run.stdout), "40\n40\n40\n40\n40\n");
}

#[test]
fn device_labeled_array_3_axis_lowers_to_row_major_index() {
    let (msl, _) = metal_codegen("labeled_3_axis", r#"
kernel Vol:
    mut [float, x = 4, y = 4, z = 4]'unified vol
    init([float, x = 4, y = 4, z = 4]'unified data):
        vol = data
    def ():
        let tx = .thread.x
        let ty = .thread.y
        let tz = .thread.z
        vol[x = tx, y = ty, z = tz] = vol[x = tx, y = ty, z = tz] * 2.0
"#);
    assert!(msl.contains("vol[tx + ty * 4 + tz * 16]"),
        "expected [x,y,z] to lower to row-major x + y*4 + z*(4*4);\ngot:\n{msl}");
}

#[test]
fn device_shared_labeled_array_becomes_fixed_threadgroup_decl() {
    let (msl, _) = metal_codegen("shared_labeled", r#"
kernel Tile:
    mut [float32]'unified out
    let [float32, width = 4, height = 4]'actor tile
    def ():
        let c = .thread.x
        let r = .thread.y
        out[0] = tile[width = c, height = r]
"#);
    assert!(msl.contains("threadgroup float tile[16];"),
        "expected fixed threadgroup decl sized width*height, declared in the kernel body;\ngot:\n{msl}");
    assert!(!msl.contains("tile [[threadgroup("),
        "static 'actor LabeledArray must not appear as a threadgroup param (that's the dynamic-array path);\ngot:\n{msl}");
}

// ─── .min/.max/.swap/.cas without 'actor — plain, non-atomic fallback ─────────

#[test]
fn atomic_method_calls_degrade_to_plain_read_modify_write_without_actor() {
    // Mirrors the identical CUDA/ROCm fix -- see cuda_codegen.rs's own doc.
    // Metal's compiler is Clang-based, same GNU statement-expression support.
    let (msl, _) = metal_codegen("plain_atomic_methods", r#"
kernel Scale:
    mut [int]'unified buf
    init([int]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        let m = buf[tid].min(5)
        let x = buf[tid].max(5)
        let s = buf[tid].swap(0)
        let c = buf[tid].cas(0, 1)
"#);
    assert!(msl.contains("({ auto __old = buf[tid]; buf[tid] = min(buf[tid], (5)); __old; })"),
        "expected plain min via a GNU statement-expression;\ngot:\n{msl}");
    assert!(msl.contains("({ auto __old = buf[tid]; buf[tid] = max(buf[tid], (5)); __old; })"),
        "expected plain max via a GNU statement-expression;\ngot:\n{msl}");
    assert!(msl.contains("({ auto __old = buf[tid]; buf[tid] = (0); __old; })"),
        "expected plain swap via a GNU statement-expression;\ngot:\n{msl}");
    assert!(msl.contains("({ auto __old = buf[tid]; if (__old == (0)) buf[tid] = (1); __old; })"),
        "expected plain cas via a GNU statement-expression;\ngot:\n{msl}");
}

#[test]
fn device_auto_sync_barrier_found_when_loop_nested_inside_top_level_if() {
    // No explicit `sync` here — this relies on the auto-inserted write-phase barrier
    // (`first_loop_index` in transpiler/helpers.rs). The accumulation loop that reads
    // `shared` cross-thread is nested inside a top-level `if`, not a bare top-level
    // `for`/`while` sibling — `first_loop_index` used to only match a bare top-level
    // loop statement directly, so this shape was invisible to it and no barrier at
    // all was emitted before the loop, a real cross-thread race on shared memory.
    let (msl, _) = metal_codegen("auto_sync_nested_if", r#"
kernel Reduce:
    let [int, 4]'actor shared

    def ():
        let tid = .thread.x
        if tid == 0:
            shared[0] = 0
        if true:
            for i in 0..<4:
                shared[i] = shared[i] + 1
"#);
    assert!(msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup)"),
        "expected an auto-inserted threadgroup_barrier before the loop nested inside \
         the top-level `if`, even with no explicit `sync`;\ngot:\n{msl}");
}

// ─── kernel-touching struct method — hard error, not a silent eprintln! ────────

#[test]
fn kernel_touching_struct_method_is_a_hard_build_error() {
    // A struct method that touches a kernel (constructs one / dispatches one) isn't
    // supported by the general-pipeline splice (see this module's doc comment and
    // `kernel_touching_struct_names`) -- this used to just `eprintln!` a warning and
    // fall through to codegen that's documented as the historical cause of real
    // `E0382`/`E0308` build failures in the *generated* Rust. `boring build` itself
    // must now fail with a clear diagnostic instead of silently writing out a
    // project doomed to fail downstream in `cargo build`.
    let bin = env!("CARGO_BIN_EXE_boring");
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join("kernel_touching_struct_method");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let br_file = tmp.join("test.br");
    fs::write(&br_file, r#"
kernel Scale:
    mut [float]'unified buf
    init([float]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

struct Runner:
    def run():
        let data = [1.0, 2.0]
        mut k = Scale(data)
"#).unwrap();

    let result = Command::new(bin)
        .args(["build", "--target", "metal"])
        .arg(&br_file)
        .output()
        .unwrap();

    assert!(
        !result.status.success(),
        "boring build must fail (exit non-zero) for a kernel-touching struct method \
         instead of silently succeeding with a stderr-only warning"
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("Runner"),
        "error output should name the offending struct `Runner`;\ngot:\n{stderr}"
    );
    assert!(
        !tmp.join("test_metal").join("src").join("main.rs").exists(),
        "boring build should not write out a generated project when it reports \
         this as a hard error"
    );
}

// ─── const-generic kernel field (`kernel Foo<int W, int H>:`) — regression ──
//
// A `'const`-qualified array field whose size is a const-generic expression
// (`[float, W * H]'const`, `Type::ArrayNExpr`) — rather than a literal
// (`[float, 3]`, `Type::ArrayN`) — used to fall through every "is this an
// array field" check in this backend's host codegen (all of which only
// recognized `Type::Array`/`Type::ArrayN`), landing in the scalar fallback
// and producing `weights: ()` (a unit-type struct field!) plus a matching
// `let weights: () = w;` init assignment — a guaranteed E0308 the moment the
// generated Rust was compiled. Separately, the turbofish CONSTRUCTION itself
// (`Blur<3, 1>(...)`) fell through this file's `expr()`'s `/* expr */`
// catch-all (no `ExprKind::GenericCall` arm existed), and the later
// `blur(block = 256)` dispatch wasn't recognized as a kernel launch either
// (`resolve_kernel_type` had no `GenericCall` arm, so `blur` never got
// registered in `var_kernel_type`). All found while verifying
// `linguist/samples/gpu.br` for the 0.9.7 release; see `rust_type`'s
// `Type::ArrayNExpr` arm and this backend's two `resolve_kernel_type`/
// `expr()` `GenericCall` arms for the fix.

#[test]
fn const_generic_array_field_becomes_buffer_not_unit() {
    let (_msl, rs, _toml) = run_metal("const_generic_field", r#"
kernel Blur<int W, int H>:
    let [float, W * H]'const weights
    let [float]'global        input
    mut [float]'global        output

    init([float] w, [float] inp, [float] out):
        weights = w
        input   = inp
        output  = out

    def ():
        let i = .thread.x
        output[i] = weights[0] * input[i]

let w = [0.5]
let pixels = [1.0, 2.0]
mut result = [0.0, 0.0]
mut blur = Blur<1, 1>(w, pixels, result)
kernel:
    blur(block = 2)
"#);
    assert!(
        rs.contains("weights: Buffer,"),
        "expected the const-generic-sized 'const array field to become a \
         Buffer struct field (matching plain `[T, N]'const`), not `()`;\ngot:\n{rs}"
    );
    assert!(
        !rs.contains("weights: (),") && !rs.contains("let weights: () = "),
        "the field/init-assignment must not fall back to the unit type;\ngot:\n{rs}"
    );
    assert!(
        rs.contains("let mut blur = Blur_1_1::new("),
        "expected the turbofish construction `Blur<1, 1>(...)` to emit a plain \
         `Blur_1_1::new(...)` call (monomorphised by `kernel_generic`), \
         not this file's `/* expr */` catch-all;\ngot:\n{rs}"
    );
    assert!(
        rs.contains("blur.__boring_launch("),
        "expected `blur(block = 2)` to be recognized as a kernel launch \
         (`blur.__boring_launch(...)`), not a bogus ordinary function call;\ngot:\n{rs}"
    );
}

// ─── kernel/free-function tail expression → explicit `return` ────────────────
//
// Regression tests for a silent-correctness bug: a device function/method's
// implicit tail expression (the last statement, with no explicit `return`)
// used to be emitted as a bare, discarded statement instead of `return <expr>;`
// — compiles cleanly, runs, and produces silently wrong results (the caller
// always got the pre-call value back). MSL requires an explicit `return` for
// a non-void function, unlike Rust's own implicit-tail-return convention.

#[test]
fn device_kernel_helper_method_tail_expression_emits_return() {
    let (msl, _) = metal_codegen("kernel_helper_tail_return", r#"
kernel AddOneF32:
    mut [float32]'unified data

    def float32 helper(float32 x):
        x + 1.0

    def ():
        let i = .thread.x
        data[i] = self.helper(data[i])
"#);
    assert!(
        msl.contains("return (x + 1.0);") || msl.contains("return x + 1.0;"),
        "expected the kernel helper method's tail expression to be emitted as \
         an explicit `return ...;`, not a discarded bare statement;\ngot:\n{msl}"
    );
    // A trimmed-line-equality check (not a plain substring check) — the bad
    // bare form `(x + 1.0);` is itself a substring of the good `return (x +
    // 1.0);` line, so a naive `!msl.contains(...)` would always incorrectly
    // pass once the fix's own `return ` prefix is present.
    let has_bad_bare_stmt = msl.lines().any(|l| {
        let t = l.trim();
        t == "(x + 1.0);" || t == "x + 1.0;"
    });
    assert!(
        !has_bad_bare_stmt,
        "the old discarded bare-statement form must not still be present \
         alongside the `return` (that would mean the tail statement was \
         duplicated, not fixed);\ngot:\n{msl}"
    );
}

#[test]
fn device_free_function_tail_expression_emits_return() {
    let (msl, _) = metal_codegen("free_fn_tail_return", r#"
def float32 addOne(float32 x):
    x + 1.0

kernel AddOneF32:
    mut [float32]'unified data

    def ():
        let i = .thread.x
        data[i] = addOne(data[i])
"#);
    assert!(
        msl.contains("return (x + 1.0);") || msl.contains("return x + 1.0;"),
        "expected the free function's tail expression to be emitted as an \
         explicit `return ...;`, not a discarded bare statement;\ngot:\n{msl}"
    );
    let has_bad_bare_stmt = msl.lines().any(|l| {
        let t = l.trim();
        t == "(x + 1.0);" || t == "x + 1.0;"
    });
    assert!(
        !has_bad_bare_stmt,
        "the old discarded bare-statement form must not still be present \
         alongside the `return`;\ngot:\n{msl}"
    );
}

// ─── MSL reserved-word identifier collisions ──────────────────────────────────
//
// An ordinary Boring identifier (no special meaning in the language) can
// collide with one of MSL's own builtin scalar type names — `half` (16-bit
// float) is the real-world case that motivated this: a kernel field or local
// named `half` (e.g. `half = d_head / 2` in a RoPE positional-encoding
// kernel) used to be emitted verbatim, producing a confusing MSL *parse*
// error at runtime (`newLibraryWithSource`) rather than a Boring-level error
// — `boring build --target metal` itself always reported success. Fixed by
// `msl_safe_ident` (`src/transpiler/metal/device.rs`): any identifier that
// collides with an MSL reserved word gets a trailing underscore, applied
// consistently at both its declaration and every reference. Verified
// end-to-end against a real Metal compiler (not just these snapshot
// assertions): `boring build --target metal` + `cargo build` + running the
// resulting binary on real Apple Silicon hardware, both before this fix
// (reproducing the exact MSL compile error from the bug report) and after
// (produces the expected output).

#[test]
fn device_field_named_half_is_mangled_not_left_colliding_with_msl_builtin_type() {
    let (msl, _) = metal_codegen("field_named_half", r#"
kernel HalfKernel:
    let [float32]'unified x
    mut [float32]'unified out
    let int'const         half

    init([float32]'unified xs, int h):
        x    = xs
        half = h
        out  = [0.0 for ..<8]

    def ():
        let cell = .thread.x
        if cell < half:
            out[cell] = x[cell]
"#);
    // Declaration and every use must agree on the same mangled name — a bare,
    // unmangled `half` declaration is exactly the collision this test guards
    // against (MSL parses it as its own builtin `half` type, not a variable).
    assert!(msl.contains("const int64_t half_ = *__half;"),
        "expected the deref'd local to be declared as `half_`;\ngot:\n{msl}");
    assert!(msl.contains("cell < half_"),
        "expected the read of the field inside the kernel body to use the \
         same mangled name `half_` as its declaration;\ngot:\n{msl}");
}

#[test]
fn device_local_let_named_half_is_mangled() {
    let (msl, _) = metal_codegen("local_let_named_half", r#"
kernel LocalHalf:
    let int                n
    mut [float32]'unified  out

    init(int nn):
        n   = nn
        out = [0.0 for ..<nn]

    def ():
        let half = n / 2
        let tid = .thread.x
        if tid < half:
            out[tid] = 1.0
"#);
    assert!(!msl.contains("int64_t half ="),
        "a local `let half = ...` must not be emitted as a bare `half` \
         identifier (collides with MSL's builtin `half` type);\ngot:\n{msl}");
    assert!(msl.contains("half_ ="),
        "expected the local to be mangled to `half_`;\ngot:\n{msl}");
    assert!(msl.contains("tid < half_"),
        "expected the later read of the local to use the same mangled name \
         as its declaration;\ngot:\n{msl}");
}

#[test]
fn device_for_loop_var_named_half_is_mangled() {
    let (msl, _) = metal_codegen("for_loop_var_named_half", r#"
kernel LoopHalf:
    mut [float32]'unified out

    def ():
        for half in 0..<4:
            out[half] = 1.0
"#);
    assert!(!msl.contains("int64_t half ="),
        "a for-loop variable named `half` must not be emitted verbatim \
         (collides with MSL's builtin `half` type);\ngot:\n{msl}");
    assert!(msl.contains("int64_t half_ ="),
        "expected the loop variable to be mangled to `half_`;\ngot:\n{msl}");
    assert!(msl.contains("out[half_]"),
        "expected the loop body's reference to the loop variable to use the \
         same mangled name as its declaration;\ngot:\n{msl}");
}

// ─── Free function with a GPU-qualified array parameter — MSL address space ──
//
// A free (non-kernel, non-method) function whose parameter type carries a GPU
// array qualifier (`[T]'global`, `'unified`, `'const`, ...), called from inside a
// kernel's `def()` body, used to transpile its parameter as a bare pointer with no
// MSL address-space qualifier (`uchar* w_packed` instead of `device const uchar*
// w_packed`). A kernel STRUCT FIELD of the identical qualifier already got the
// right address space (`buffer_field_params`); only a free function's OWN
// parameter list fell through `msl_type`'s generic `Type::Qualified(inner, _) =>
// msl_type(inner)` arm, which unconditionally discards the qualifier.
//
// This is invisible to both `boring build --target metal` (reports success
// regardless) and `cargo build`/`cargo run` on the generated Rust (compiles and
// links fine — the Rust host code has no idea what's inside the MSL string
// literal it embeds via `include_str!`). It only surfaces when the Metal API
// actually compiles the embedded MSL source at process *runtime*
// (`new_library_with_source`), with an opaque MSL error nowhere near the Boring
// source: `error: pointer type must have explicit address space qualifier`.
// Reproduced against a real fused-dequantization-style helper (read quantized
// bytes out of a `'global` array from a free function, called from a kernel).
//
// Fixed by `msl_free_fn_param_type` (`src/transpiler/metal/device.rs`), used by
// both `emit_free_device_fn` (free functions) and `emit_device_fn` (a kernel
// method's own extra, non-field parameters — identical bug shape). It also
// matches the `const` a kernel field of the same qualifier gets from a `let`
// binding (`buffer_field_params`) — omitting that second-order fix still
// compiles the MSL cleanly right up until a caller passes a `let`-bound (already
// `device const T*`) field into the free function, which MSL then rejects for
// discarding `const` — a second runtime-only shader-compile failure with the
// exact same invisible-to-`cargo-build` failure mode as the missing address
// space itself.

#[test]
fn device_free_fn_gpu_array_param_gets_address_space_and_constness() {
    let (msl, _) = metal_codegen("free_fn_global_array_param", r#"
float32 dequant_at([uint8]'global w_packed, int idx):
    let b = w_packed[idx]
    (b as float32) * 2.0

kernel Dequant:
    let [uint8]'global w_packed
    mut [float32]'unified out

    init([uint8] w, [float32] o):
        w_packed = w
        out = o

    def ():
        let tid = .thread.x
        out[tid] = dequant_at(w_packed, tid)
"#);
    assert!(
        msl.contains("inline float dequant_at(device const uchar* w_packed, int64_t idx)"),
        "expected the free function's `[uint8]'global` parameter to be emitted \
         with the `device` address space AND `const` (matching the `let`-bound \
         kernel field of the same qualifier, `device const uchar* w_packed \
         [[buffer(0)]]`) -- a bare `uchar* w_packed` compiles fine as Rust/MSL \
         *text* but fails real Metal shader compilation at process runtime with \
         \"pointer type must have explicit address space qualifier\", or (once \
         only the address space is fixed but not constness) \"would lose const \
         qualifier\";\ngot:\n{msl}"
    );
}

// Real end-to-end verification of the above fix: `boring build --target metal` +
// `cargo build` + actually running the resulting binary, which dispatches
// `Dequant`'s kernel and reads back GPU-written results. This is the only way to
// catch this bug class at all -- it is invisible to both `boring build` (always
// reports success) and `cargo build`/`cargo run` on the generated Rust (the buggy
// MSL is just an opaque string literal to Rust) up until the Metal API itself
// compiles that embedded MSL source at runtime. Confirmed this test fails with
// the exact MSL compiler error from the bug report against the pre-fix code, and
// produces the correct GPU-computed values after.
#[test]
fn real_gpu_dispatch_free_fn_with_global_array_param() {
    let test_name = "free_fn_global_array_param_dispatch";
    let (_msl, _rs, _toml) = run_metal(test_name, r#"
float32 dequant_at([uint8]'global w_packed, int idx):
    let b = w_packed[idx]
    (b as float32) * 2.0

kernel Dequant:
    let [uint8]'global w_packed
    mut [float32]'unified out

    init([uint8] w, [float32] o):
        w_packed = w
        out = o

    def ():
        let tid = .thread.x
        out[tid] = dequant_at(w_packed, tid)

let w = [1, 2, 3, 4]
mut result = [0.0, 0.0, 0.0, 0.0]

mut k = Dequant(w, result)
kernel:
    k(block = 4)

print "out[0] = {k.out[0]}"
print "out[1] = {k.out[1]}"
print "out[2] = {k.out[2]}"
print "out[3] = {k.out[3]}"
"#);

    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "expected the generated Metal project to build AND run to completion \
         against a real Metal GPU (dispatching a kernel whose body calls a free \
         function taking a `[uint8]'global` parameter), but it failed:\n\
         --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
    );
    let expected = "out[0] = 2\nout[1] = 4\nout[2] = 6\nout[3] = 8";
    assert_eq!(
        stdout.trim_end(), expected,
        "expected the GPU-computed dequantized values (w[i] * 2.0);\n\
         --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
    );
}

// ─── host — string → numeric parse cast width ─────────────────────────────────

// `(s as float32)` — the documented optional-parse cast form (same shape as
// `(s as int)`) — used to transpile with the parsed value hardcoded to `f64`
// regardless of the cast's actual target width, under EVERY target including
// this one: `s.trim().parse::<f64>().ok()` instead of `::<f32>()`. Harmless as
// long as the f64 value is only ever printed/compared, but a hard `E0308`
// "expected f32, found f64" as soon as it flows into an `f32`-typed slot (a
// function return type, a struct field, ...) -- exactly the shape a real
// program hits parsing a numeric CLI argument or config value declared
// `float32` throughout (matching GPU-facing buffer element types). No real
// Metal GPU needed here: the buggy/fixed code lives entirely in the shared
// host-side cast codegen, never touches device/kernel code.
#[test]
fn host_string_to_float32_cast_uses_f32_not_f64() {
    let (_, rs) = metal_codegen("string_to_float32_cast", r#"
float32 parse_float_arg(string name, string s) throws:
    guard let f = (s as float32) else throw "invalid {name} value: '{s}'"
    f
"#);
    assert!(
        rs.contains("parse::<f32>()"),
        "expected `(s as float32)` to parse as f32, not a hardcoded f64;\ngot:\n{rs}"
    );
    assert!(
        !rs.contains("parse::<f64>()"),
        "found a leftover hardcoded f64 parse for a float32 cast target;\ngot:\n{rs}"
    );
}

// Real end-to-end verification of the above fix: `boring build --target metal` +
// `cargo build` + running the resulting binary. This is the only way to catch
// the compile-time symptom at all -- `boring build` always reports success, and
// a codegen snapshot test alone wouldn't prove the generated Rust actually
// type-checks. Confirmed this test fails to compile (`E0308: expected f32,
// found f64`) against the pre-fix code, and prints the correctly-parsed value
// after.
#[test]
fn real_metal_target_string_to_float32_cast_compiles_and_runs() {
    let test_name = "string_to_float32_cast_run";
    let (_msl, _rs, _toml) = run_metal(test_name, r#"
float32 parse_float_arg(string name, string s) throws:
    guard let f = (s as float32) else throw "invalid {name} value: '{s}'"
    f

let v = parse_float_arg("x", "2.25")
print "{v}"
"#);

    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "expected `parse_float_arg`'s generated Rust to compile and run cleanly \
         under `--target metal` (no real GPU touched -- this function never \
         dispatches a kernel), but it failed:\n\
         --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
    );
    assert_eq!(
        stdout.trim_end(), "2.25",
        "expected the correctly string-parsed float32 value;\n\
         --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
    );
}

// ─── host — string indexing/slicing in a kernel-touching function ─────────────

// `s[i]` (single-char index) and `s[a..<b]` (range slice) on a `string` local
// previously compiled correctly under a plain (non-GPU) `boring build`, but
// failed `cargo build` under `--target metal` (`E0277: the type str cannot be
// indexed by usize` / a `.to_vec()` call on `str`, which doesn't exist) as
// soon as the ENCLOSING function is "kernel-touching" (constructs/dispatches a
// kernel, or takes a kernel-typed param) -- see `metal::host.rs`'s own custom
// `expr()`/`ExprKind::Index` case, which (unlike `emit_expr.rs`'s
// `emit_expr_index` used by the general-pipeline splice for every OTHER
// function) had no string-vs-array distinction at all and always emitted
// Vec-style `[i as usize]`/`[range].to_vec()`. A non-kernel-touching helper
// function doing the exact same string indexing was NEVER affected (it's
// spliced from the general pipeline, which already had correct char-safe
// codegen) -- this test's `main` is deliberately the one doing both the
// string indexing AND the kernel dispatch, so it's forced through the buggy
// custom emitter. Real end-to-end verification (real Metal GPU dispatch),
// same rationale as `real_metal_target_string_to_float32_cast_compiles_and_runs`
// above -- a codegen snapshot alone wouldn't prove the generated Rust actually
// compiles.
#[test]
fn real_metal_target_string_indexing_and_slicing_in_kernel_touching_fn_compiles_and_runs() {
    let test_name = "string_indexing_kernel_touching_fn";
    let (_msl, _rs, _toml) = run_metal(test_name, r#"
kernel NoopKernel:
    mut [float32]'unified out
    init():
        out = [0.0]
    def ():
        out[0] = 1.0

def main() throws:
    let s = "hello world"
    let c = s[1]
    let sub = s[0..<5]
    print "{c}"
    print "{sub}"
    mut k = NoopKernel()
    kernel:
        k(block = 1)
    print "{k.out[0]}"
"#);

    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "expected `main`'s string indexing/slicing to compile and run cleanly \
         under `--target metal` even though `main` also dispatches a real \
         kernel (which is what routes it through the backend's own custom \
         emitter instead of the general pipeline), but it failed:\n\
         --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
    );
    let expected = "e\nhello\n1";
    assert_eq!(
        stdout.trim_end(), expected,
        "expected the char-safe single-index result (\"e\"), the char-safe \
         range-slice result (\"hello\"), and the kernel's own dispatched \
         output (\"1\");\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
    );
}

// ─── host — kernel-less program still gets a real `fn main()` ────────────────

// `rename_top_level_main` always renames the user's `fn main()` to
// `boring_main` before this backend's own host emitter runs (see
// `metal::mod`'s `transpile_metal`) so the general pipeline's kernel-aware
// codegen never collides with a function literally named `main`. Every other
// target (wgpu, cuda) then unconditionally emits a real `fn main()` wrapper
// that calls `boring_main()` -- but this backend's own `emit_program` used to
// gate the entire `fn main()` block behind `self.screen_var.is_some() ||
// top_level_kernel_touching || !kernel_names.is_empty() || program.items...
// Stmt/Let`, with no `has_boring_main` case at all. A program with no
// `Screen`, no `kernel` declarations, and no bare top-level statement/let --
// i.e. a plain `def main():` and nothing else -- satisfied none of those, so
// `fn main()` (and the call to `boring_main()`) was silently omitted
// entirely, leaving `boring_main` defined but never called and the crate
// missing an entry point (`error[E0601]: main function not found`). Confirmed
// this test fails to compile with exactly that error against the pre-fix
// code.
#[test]
fn real_metal_target_kernel_less_program_gets_main_and_runs() {
    let test_name = "kernel_less_program_gets_main";
    let (_msl, rs, _toml) = run_metal(test_name, r#"
def main() throws:
    print "hi"
"#);

    assert!(
        rs.contains("fn main("),
        "expected a real `fn main()` wrapper to be emitted even though this \
         program has no Screen, no kernel declarations, and no bare \
         top-level statement/let;\ngot:\n{rs}"
    );
    assert!(
        rs.contains("boring_main()"),
        "expected the generated `fn main()` to actually call `boring_main()`;\ngot:\n{rs}"
    );

    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "expected the generated Metal project for a kernel-less program to \
         compile AND run to completion (no real GPU touched -- this program \
         never constructs or dispatches a kernel), but it failed:\n\
         --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
    );
    assert_eq!(
        stdout.trim_end(), "hi",
        "expected `boring_main()` to actually run;\n\
         --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
    );
}

// ─── device — multi-branch if-expression inside a kernel body ────────────────

// A kernel `def()` body's `if`/`elif`/.../`else` *expression* (assigned to a
// local, unlike an `if` used as a statement) used to lower to a single
// ternary that only ever checked the FIRST condition, unconditionally using
// the `else` branch's value otherwise -- every `elif` branch's condition
// AND value were silently dropped from the generated MSL entirely, not
// merely miscompiled. Two elif branches is the minimum that actually proves
// nesting: one elif could (in principle, though it wasn't the case here)
// still be papered over by a checker or interpreter path; three branches
// beyond the first `if` leaves no doubt every one of them is independently
// reachable in the emitted ternary chain.
#[test]
fn device_multi_branch_if_expression_emits_full_chain_not_first_condition_only() {
    let (msl, _rs) = metal_codegen("multi_branch_if_expr", r#"
kernel FourWay:
    let [int]'global inp
    mut [int]'unified out
    let int n

    init([int]'global i, int nn):
        inp = i
        n = nn

    def ():
        let idx = .thread.x
        if idx < n:
            let v = inp[idx]
            let r = if v == 0:
                100
            elif v == 1:
                200
            elif v == 2:
                300
            else:
                400
            out[idx] = r
"#);
    assert!(
        msl.contains("((v == 0) ? 100 : ((v == 1) ? 200 : ((v == 2) ? 300 : 400)))"),
        "expected all four branches (if + 2 elif + else) to be nested in the \
         generated ternary chain, not collapsed to just the first condition \
         with the else value as an unconditional fallback (e.g. \
         `((v == 0) ? 100 : 400)`, silently dropping both elif branches);\n\
         got:\n{msl}"
    );
}

// Real end-to-end verification of the above fix: `boring build --target
// metal` + `cargo build` + actually running the resulting binary, which
// dispatches a kernel whose body evaluates a 4-way if/elif/elif/else
// expression per-thread and writes the result back to a GPU buffer. This is
// the only way to catch this bug class for certain -- the buggy generated
// MSL compiles and runs successfully, it just silently computes the wrong
// value for every thread that should have taken an elif branch (confirmed:
// pre-fix this printed "100 400 400 400" instead of "100 200 300 400").
#[test]
fn real_gpu_multi_branch_if_expression_computes_every_branch_correctly() {
    let test_name = "multi_branch_if_expr_dispatch";
    let (_msl, _rs, _toml) = run_metal(test_name, r#"
kernel FourWay:
    let [int]'global inp
    mut [int]'unified out
    let int n

    init([int]'global i, int nn):
        inp = i
        n = nn
        out = [0 for ..<nn]

    def ():
        let idx = .thread.x
        if idx < n:
            let v = inp[idx]
            let r = if v == 0:
                100
            elif v == 1:
                200
            elif v == 2:
                300
            else:
                400
            out[idx] = r

def main() throws:
    let inp = [0, 1, 2, 3]
    mut k = FourWay(inp, 4)
    kernel:
        k(block = 4, grid = 1)
    print "{k.out[0]} {k.out[1]} {k.out[2]} {k.out[3]}"
"#);

    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "expected the generated Metal project (a per-thread 4-way \
         if/elif/elif/else kernel body) to build AND run to completion \
         against a real Metal GPU, but it failed:\n\
         --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
    );
    let expected = "100 200 300 400";
    assert_eq!(
        stdout.trim_end(), expected,
        "expected every branch (if + both elif + else) to compute its own \
         value for the matching thread, not fall through to the else value \
         for any elif-matching thread;\n\
         --- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
    );
}

#[test]
fn device_gpu_warp_builtins_map_correctly_camel_case() {
    let (msl, _) = metal_codegen("gpu_warp_builtins_camel_case", r#"
kernel W:
    mut [float]'unified buf
    def ():
        let tid = .thread.x
        let lane = .warp.lane
        let size = .warp.size
        .warp.sync()
        let a = .warp.shuffleDown(buf[tid], 1)
        let b = .warp.shuffleUp(buf[tid], 1)
        let c = .warp.shuffleXor(buf[tid], 1)
        let d = .warp.shuffle(buf[tid], 0)
        buf[tid] = a + b + c + d + lane + size
"#);
    assert!(msl.contains("[[thread_index_in_simdgroup]]"),
        "expected [[thread_index_in_simdgroup]];\ngot:\n{msl}");
    assert!(msl.contains("[[threads_per_simdgroup]]"),
        "expected [[threads_per_simdgroup]];\ngot:\n{msl}");
    assert!(msl.contains("__simd_lane_id"), "expected __simd_lane_id;\ngot:\n{msl}");
    assert!(msl.contains("__simd_size"), "expected __simd_size;\ngot:\n{msl}");
    assert!(msl.contains("simdgroup_barrier(mem_flags::mem_none)"),
        "expected simdgroup_barrier;\ngot:\n{msl}");
    assert!(msl.contains("simd_shuffle_down("), "expected simd_shuffle_down;\ngot:\n{msl}");
    assert!(msl.contains("simd_shuffle_up("), "expected simd_shuffle_up;\ngot:\n{msl}");
    assert!(msl.contains("simd_shuffle_xor("), "expected simd_shuffle_xor;\ngot:\n{msl}");
    assert!(msl.contains("simd_shuffle("), "expected simd_shuffle;\ngot:\n{msl}");
}

#[test]
fn device_gpu_block_dim_maps_correctly_camel_case() {
    let (msl, _) = metal_codegen("gpu_block_dim_camel_case", r#"
kernel B:
    mut [float]'unified buf
    def ():
        let i = .thread.x + .block.x * .blockDim.x
        buf[i] = buf[i] * 2.0
"#);
    assert!(msl.contains("__block_pos.x"),
        "expected __block_pos.x for .block.x;\ngot:\n{msl}");
    assert!(msl.contains("__block_dim.x"),
        "expected __block_dim.x for .blockDim.x;\ngot:\n{msl}");
}

// ─── device — 'actor'global atomics ──────────────────────────────────────────

// ─── host — launches are batched into shared command buffers ─────────────────

// Each kernel launch used to be committed as its own command buffer (~22 us of
// CPU time per launch). Launches are now encoded into an open batch (one command
// buffer, one compute encoder per launch) that is committed when a host read
// needs the results, when it holds `BORING_METAL_BATCH` launches, or before a
// first-use pipeline compile; committed batches are throttled to
// `BORING_METAL_INFLIGHT` launches in flight.
const BATCHED_LAUNCH_PROGRAM: &str = r#"
kernel AddOneKernel:
    let [float32]'global src
    mut [float32]'unified out
    let int n

    init([float32]'global s, int nn):
        src = s
        n   = nn
        out = [0.0 as float32 for ..<nn]

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = src[i] + 1.0

kernel SumKernel:
    let [float32]'global a
    let [float32]'global b
    mut [float32]'unified out
    let int n

    init([float32]'global x, [float32]'global y, int nn):
        a = x
        b = y
        n = nn
        out = [0.0 as float32 for ..<nn]

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = a[i] + b[i]

pub req [float32]'kernel'unified add_one([float32]'kernel'global x, int n) throws:
    mut k = AddOneKernel(x, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out

pub req [float32]'kernel'unified add2([float32]'kernel'global x, [float32]'kernel'global y, int n) throws:
    mut k = SumKernel(x, y, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out

pub req [float32]'kernel'unified fill([float32]'global src) throws:
    let n = src.length
    mut k = AddOneKernel(src, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out

def main() throws:
    let n = 1000
    let host = [0.0 as float32 for i in 0..<n]
    var x = fill(host)
    var y = fill(host)
    var i = 0
    while i < 300:
        x = add_one(x, n)
        y = add_one(y, n)
        i += 1
    var w = add2(x, y, n)
    i = 0
    while i < 100:
        w = add_one(w, n)
        i += 1
    with w:
        print "{w[0]} {w[n - 1]}"
"#;

#[test]
fn launches_are_encoded_into_shared_command_buffers() {
    let (_msl, rs) = metal_codegen("batched_launch_codegen", BATCHED_LAUNCH_PROGRAM);
    let launch = rs.split("fn __boring_launch").nth(1).expect("no __boring_launch emitted");
    let launch = launch.split("\n    }\n").next().unwrap();
    assert!(!launch.contains("new_command_buffer") && !launch.contains(".commit()"),
        "a launch must not open or commit its own command buffer;\ngot:\n{launch}");
    assert!(launch.contains("__boring_metal_encoder(") && launch.contains("__boring_metal_launched();"),
        "a launch must encode into the open batch;\ngot:\n{launch}");
    assert!(rs.contains("BORING_METAL_BATCH") && rs.contains("BORING_METAL_INFLIGHT"),
        "expected the batch and in-flight limits;\ngot:\n{rs}");
    assert!(rs.contains("fn set_gpu_batch_limit(limit: isize)"),
        "expected the runtime batch-limit hook;\ngot:\n{rs}");
    assert!(rs.contains("__BORING_METAL_BATCH_LIMIT.with(|l| l.set(limit.max(1) as usize))"),
        "expected a mutable, clamped batch limit;\ngot:\n{rs}");
    // Every host read goes through the flush, which commits the open batch.
    let flush = rs.split("fn __boring_metal_flush").nth(1).expect("no flush emitted");
    assert!(flush.trim_start().starts_with("() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {\n    __boring_metal_commit();"),
        "the flush must commit the open batch before waiting;\ngot:\n{flush}");
}

// Real GPU: two interleaved independent chains of 300 dependent launches, a
// kernel joining them, then 100 more; each launch's input is the previous
// launch's output, whose host handle is dropped while the launch is still
// queued. The result must not depend on the batch size (1 = the old
// one-command-buffer-per-launch behaviour) or the in-flight bound.
#[test]
fn real_metal_batched_launches_keep_dependencies_and_lifetimes() {
    let test_name = "batched_launch_run";
    let _ = run_metal(test_name, BATCHED_LAUNCH_PROGRAM);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let build = Command::new("cargo")
        .args(["build", "--release", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    assert!(build.status.success(), "cargo build failed:\n{}", String::from_utf8_lossy(&build.stderr));
    let exe = manifest.parent().unwrap().join("target").join("release").join("test");
    // 1 + 300 on each chain, joined (602), then 100 more.
    for (batch, inflight) in [("1", "64"), ("3", "64"), ("16", "64"), ("16", "20"), ("1000", "1000")] {
        let run = Command::new(&exe)
            .env("BORING_METAL_BATCH", batch)
            .env("BORING_METAL_INFLIGHT", inflight)
            .output()
            .unwrap_or_else(|e| panic!("failed to run {exe:?}: {e}"));
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(run.status.success(), "batch={batch} inflight={inflight} failed:\n{}", String::from_utf8_lossy(&run.stderr));
        assert_eq!(stdout.trim_end(), "702 702",
            "batch={batch} inflight={inflight}: wrong chain result");
    }
}

// Real GPU: the device-to-device copy (`Scale(k1.buf)`) is a blit encoded into
// the open batch; it must see `k1`'s first launch and not its second, whatever
// the batch size. (`k2` scales the copy; a blit ordered after the second `k1`
// launch would make `k2.buf[0]` 8 instead of 4, one shared with `k1` would
// make `k1.buf[0]` 8.)
#[test]
fn real_metal_batched_blit_copy_is_ordered_between_launches() {
    let test_name = "batched_blit_copy_run";
    let _ = run_metal(test_name, r#"
kernel Scale:
    mut [float32]'unified buf
    init([float32]'unified data):
        buf = data
    def ():
        let tid = .thread.x
        buf[tid] = buf[tid] * 2.0

let data = [1.0 as float32, 2.0 as float32]
mut k1 = Scale(data)
kernel:
    k1(block = 2)
mut k2 = Scale(k1.buf)
kernel:
    k1(block = 2)
    k2(block = 2)
print "{k1.buf[0]} {k2.buf[0]}"
"#);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let build = Command::new("cargo")
        .args(["build", "--release", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    assert!(build.status.success(), "cargo build failed:\n{}", String::from_utf8_lossy(&build.stderr));
    let exe = manifest.parent().unwrap().join("target").join("release").join("test");
    for batch in ["1", "2", "16"] {
        let run = Command::new(&exe)
            .env("BORING_METAL_BATCH", batch)
            .output()
            .unwrap_or_else(|e| panic!("failed to run {exe:?}: {e}"));
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(run.status.success(), "batch={batch} failed:\n{}", String::from_utf8_lossy(&run.stderr));
        assert_eq!(stdout.trim_end(), "4 4", "batch={batch}: blit ordered wrongly");
    }
}

// Real GPU: aliases of a resident local (`let z = y`, `var v = x; v = y`, an alias of
// an alias) keep their resident classification through a real Metal dispatch.
// Before the fix the generated Rust did not even compile (`BoringKernelArg::Host(z.clone())`
// where a `Vec<f32>` was expected). x = 1+2 = 3, y = 3+3 = 6, w = y+z = 12,
// u = v+w = 6+12 = 18.
#[test]
fn real_metal_alias_of_resident_local_builds_and_runs() {
    let test_name = "resident_alias_run";
    let _ = run_metal(test_name, r#"
kernel AddKernel:
    let [float32]'global a
    let [float32]'global b
    mut [float32]'unified out
    let int n

    init([float32]'global aa, [float32]'global bb, int nn):
        a = aa
        b = bb
        n = nn
        out = [0.0 as float32 for ..<nn]

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = a[i] + b[i]

pub req [float32]'kernel'unified add2([float32]'kernel'global a, [float32]'kernel'global b, int n) throws:
    mut k = AddKernel(a, b, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out

[float32] passthrough([float32] x):
    x

def main() throws:
    let n = 8
    let x = add2([1.0 as float32 for ..<n], [2.0 as float32 for ..<n], n)
    let y = add2(x, x, n)
    let z = y
    let z2 = z
    var v = x
    v = y
    let w = add2(y, z2, n)
    let u = add2(v, w, n)
    let [float32] h = z
    let r = passthrough(h)
    with w:
        print "{w[0]}"
    with u:
        print "{u[0]}"
    print "{r[0]}"
"#);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(),
        "the generated Metal project must build and run:\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}");
    assert_eq!(stdout.trim_end(), "12\n18\n6",
        "--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}");
}

// ─── Writes to a mut kernel field that is a copy of an init argument ─────────
//
// A `mut` kernel field initialized from an `init` parameter is a COPY of the
// caller's argument, so a kernel write to it is invisible to the caller unless
// the field itself is returned. `check_kernel_copy_writes` (checker/rust_checks.rs)
// warns about the write that is silently dropped.

/// Builds `src` for `target` and returns `boring build`'s stderr; asserts the
/// build itself still succeeds (the diagnostic is a warning, never an error).
fn build_stderr(target: &str, test_name: &str, src: &str) -> String {
    let bin = env!("CARGO_BIN_EXE_boring");
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join(target);
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let br_file = tmp.join("test.br");
    fs::write(&br_file, src).unwrap();
    let result = Command::new(bin)
        .args(["build", "--target", target])
        .arg(&br_file)
        .output()
        .unwrap_or_else(|e| panic!("[{test_name}] failed to invoke boring: {e}"));
    let stderr = String::from_utf8_lossy(&result.stderr).into_owned();
    assert!(result.status.success(), "[{test_name}] boring build --target {target} failed:\n{stderr}");
    stderr
}

const DISCARDED_WRITE_WARNING: &str = "write to `a` is discarded: `a` is a copy of the argument `aa`";

/// The report's repro: `a` is updated in place but only `out` is returned.
const LOST_WRITE_REPRO: &str = r#"
kernel BumpKernel:
    mut [float32]'unified a
    mut [float32]'unified out
    let int n

    init([float32]'unified aa, int nn):
        a = aa
        n = nn
        out = [0.0 as float32 for ..<nn]

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            a[i] = a[i] + 1.0
            out[i] = a[i]

pub req [float32]'kernel'unified bump([float32]'global a, int n) throws:
    mut k = BumpKernel(a, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out
"#;

/// Same kernel as `LOST_WRITE_REPRO`; `tail` is the `req` body's return expression.
fn bump_with_tail(ret_ty: &str, tail: &str) -> String {
    let (kernel, _) = LOST_WRITE_REPRO.split_once("pub req").unwrap();
    format!(
        "{kernel}pub req {ret_ty} bump([float32]'global a, int n) throws:\n    \
         mut k = BumpKernel(a, n)\n    kernel:\n        k(block = 256, grid = ((n + 255) / 256, 1))\n    {tail}\n"
    )
}

#[test]
fn discarded_copy_write_warns_on_every_gpu_target() {
    for target in ["metal", "wgpu", "cuda", "rocm"] {
        let stderr = build_stderr(target, &format!("discarded_write_{target}"), LOST_WRITE_REPRO);
        assert!(stderr.contains(DISCARDED_WRITE_WARNING), "[{target}] expected the warning, got:\n{stderr}");
        assert_eq!(stderr.matches("is discarded").count(), 1, "[{target}] expected exactly one warning:\n{stderr}");
        // Points at the offending argument, not at the kernel or the function.
        assert!(stderr.contains("mut k = BumpKernel(a, n)"), "[{target}] {stderr}");
    }
}

#[test]
fn discarded_copy_write_is_a_warning_not_an_error() {
    // Built (and the generated Rust/MSL emitted) despite the diagnostic.
    let (msl, rs) = metal_codegen("discarded_write_still_builds", LOST_WRITE_REPRO);
    assert!(msl.contains("BumpKernel"), "{msl}");
    assert!(rs.contains("fn bump"), "{rs}");
}

#[test]
fn returned_copy_field_does_not_warn() {
    // Returned alone ...
    let stderr = build_stderr("metal", "discarded_write_returned_alone", &bump_with_tail("[float32]'kernel'unified", "k.a"));
    assert!(!stderr.contains("is discarded"), "{stderr}");
    // ... and inside a returned tuple (the supported way to hand back two outputs).
    let stderr = build_stderr(
        "metal",
        "discarded_write_returned_in_tuple",
        &bump_with_tail("([float32]'kernel'unified, [float32]'kernel'unified)", "(k.a, k.out)"),
    );
    assert!(!stderr.contains("is discarded"), "{stderr}");
}

#[test]
fn copy_field_consumed_by_a_later_kernel_does_not_warn() {
    let (kernel, _) = LOST_WRITE_REPRO.split_once("pub req").unwrap();
    let src = format!(r#"{kernel}
kernel Consume:
    let [float32]'global src
    mut [float32]'unified out
    init([float32]'global s, int nn):
        src = s
        out = [0.0 as float32 for ..<nn]
    def ():
        out[.thread.x] = src[.thread.x]

pub req [float32]'kernel'unified bump_then_copy([float32]'global a, int n) throws:
    mut k = BumpKernel(a, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    mut c = Consume(k.a, n)
    kernel:
        c(block = 256, grid = ((n + 255) / 256, 1))
    c.out
"#);
    let stderr = build_stderr("metal", "discarded_write_consumed_downstream", &src);
    assert!(!stderr.contains("is discarded"), "{stderr}");
}

#[test]
fn read_only_copy_field_does_not_warn() {
    let stderr = build_stderr("metal", "discarded_write_read_only", r#"
kernel FillKernel:
    let [float32]'global src
    mut [float32]'unified out
    let int n

    init([float32]'global s, int nn):
        src = s
        n = nn
        out = [0.0 as float32 for ..<nn]

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = src[i]

pub req [float32]'kernel'unified upload([float32]'global src, int n) throws:
    mut k = FillKernel(src, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out
"#);
    assert!(!stderr.contains("is discarded"), "{stderr}");
}

#[test]
fn fresh_allocation_field_write_does_not_warn() {
    // `out` is built from a fresh allocation, not an argument: writing it is the
    // whole point, and the repro's own `out[i] = ...` must never be flagged.
    let stderr = build_stderr("metal", "discarded_write_fresh_allocation", &bump_with_tail("[float32]'kernel'unified", "k.a"));
    assert!(!stderr.contains("`out` is discarded") && !stderr.contains("write to `out`"), "{stderr}");
}

#[test]
fn scratch_buffer_built_at_the_call_does_not_warn() {
    // The argument is a fresh temporary, so nobody expects to see the write.
    let (kernel, _) = LOST_WRITE_REPRO.split_once("pub req").unwrap();
    let src = format!(r#"{kernel}pub req [float32]'kernel'unified bump_scratch(int n) throws:
    mut k = BumpKernel([0.0 as float32 for ..<n], n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out
"#);
    let stderr = build_stderr("metal", "discarded_write_scratch_argument", &src);
    assert!(!stderr.contains("is discarded"), "{stderr}");
}

#[test]
fn escaping_kernel_instance_does_not_warn() {
    // `k` itself leaves the function (here as a plain value passed on), so the
    // write may well be observed elsewhere -- stay quiet.
    let (kernel, _) = LOST_WRITE_REPRO.split_once("pub req").unwrap();
    let src = format!(r#"{kernel}
def keep(BumpKernel k):
    print "kept"

pub req [float32]'kernel'unified bump_escape([float32]'global a, int n) throws:
    mut k = BumpKernel(a, n)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    keep(k)
    k.out
"#);
    let stderr = build_stderr("metal", "discarded_write_escaping_instance", &src);
    assert!(!stderr.contains("is discarded"), "{stderr}");
}

#[test]
fn discarded_copy_write_warns_through_self_prefix_and_labeled_argument() {
    let src = r#"
kernel BumpKernel:
    mut [float32]'unified a
    mut [float32]'unified out
    let int n

    init([float32]'unified aa, int nn):
        a = aa
        n = nn
        out = [0.0 as float32 for ..<nn]

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            self.a[i] += 1.0
            out[i] = self.a[i]

pub req [float32]'kernel'unified bump([float32]'global x, int n) throws:
    mut k = BumpKernel(nn = n, aa = x)
    kernel:
        k(block = 256, grid = ((n + 255) / 256, 1))
    k.out
"#;
    let stderr = build_stderr("metal", "discarded_write_self_labeled", src);
    assert!(stderr.contains(DISCARDED_WRITE_WARNING), "{stderr}");
}

#[test]
fn screen_key_pressed_is_edge_triggered_and_mouse_is_exposed() {
    let src = r#"
let width  = 64
let height = 48
let screen = Screen(Dimension(width, height), title = "Test")

kernel Fill:
    mut [uint]'surface pixels
    let Dimension dim
    var float32 mx
    var uint mode

    init(Dimension d):
        pixels = [0 for ..<d.width * d.height]
        dim    = d
        mx     = 0.0
        mode   = 0

    def ():
        pixels[0] = 0xFF000000 | mode

var mut k = Fill(Dimension(width, height))

kernel:
    loop:
        k.mx = float32(screen.mouse.x)
        if screen.key_pressed("c") or screen.mouse.left:
            k.mode = 1
        if screen.key("a") and screen.mouse.right and screen.mouse.middle and screen.mouse.y > 3:
            k.mode = 2
        k(block = (16, 16))
        screen.present(k.pixels)
        if screen.key("\x1B"):
            break
"#;
    let (_, rs) = metal_codegen("screen_input", src);
    // Edge-triggered: only a released -> pressed transition feeds the set, cleared after each frame body.
    assert!(rs.contains("if boring_keys.insert(__boring_ks.clone()) { boring_keys_pressed.insert(__boring_ks); }"), "{rs}");
    assert!(rs.contains("boring_keys_pressed.contains(&__boring_key_name(&*(\"c\")))"), "{rs}");
    assert!(rs.contains("boring_keys.contains(&__boring_key_name(&*(\"a\")))"), "{rs}");
    assert!(rs.contains("boring_keys_pressed.clear();"), "{rs}");
    // Mouse: CursorMoved (scaled to buffer pixels) + MouseInput buttons.
    assert!(rs.contains("WindowEvent::CursorMoved"), "{rs}");
    assert!(rs.contains("boring_buf_w"), "{rs}");
    assert!(rs.contains("winit::event::MouseButton::Middle => boring_mouse_middle = __boring_down"), "{rs}");
    assert!(rs.contains("boring_mouse_x as f32"), "{rs}");
    assert!(rs.contains("boring_mouse_left") && rs.contains("boring_mouse_right"), "{rs}");
    assert!(rs.contains("boring_mouse_y > 3"), "{rs}");
}

fn tensor_matmul_through_function_src(qual: &str) -> String {
    format!(r#"
def mm([float32, k = 64, m = 64]'kernel'{qual} a, [float32, n = 64, k = 64]'kernel'{qual} b, mut [float32, n = 64, m = 64]'kernel'{qual} c) throws:
    kernel.tensors.matmul(a, b, c)

def run_it() throws:
    let [float32, k = 64, m = 64]'kernel'{qual} a = [1.0 as float32 for ..<4096]
    let [float32, n = 64, k = 64]'kernel'{qual} b = [1.0 as float32 for ..<4096]
    mut [float32, n = 64, m = 64]'kernel'{qual} c = [0.0 as float32 for ..<4096]
    mm(a, b, c)
    with c:
        print "{{c[0]}} {{c[4095]}}"

run_it()
"#)
}

#[test]
fn host_arrays_passed_to_kernel_qualified_params_are_wrapped_and_mut_written_back() {
    for qual in ["global", "unified"] {
        let (_, rs) = metal_codegen(&format!("tensor_fn_boundary_codegen_{qual}"), &tensor_matmul_through_function_src(qual));
        assert!(rs.contains("fn mm(a: BoringKernelArg<f32>, b: BoringKernelArg<f32>, c: &mut BoringKernelArg<f32>)"), "{qual}:\n{rs}");
        assert!(!rs.contains("mm(a.clone()"), "{qual}: caller must not pass a plain Vec:\n{rs}");
        assert!(rs.contains("let mut __boring_marg_c = BoringKernelArg::Host("), "{qual}: mut arg needs a write-back:\n{rs}");
    }
}

fn tensor_matmul_through_method_src() -> &'static str {
    r#"
struct Op:
    def go(mut [float32, n = 8, m = 8]'kernel'unified c, [float32, k = 8, m = 8]'kernel'global a, [float32, n = 8, k = 8]'kernel'global b) throws:
        kernel.tensors.matmul(a, b, c)

def run_it() throws:
    let [float32, k = 8, m = 8]'kernel'global a = [1.0 as float32 for ..<64]
    let [float32, n = 8, k = 8]'kernel'global b = [1.0 as float32 for ..<64]
    mut [float32, n = 8, m = 8]'kernel'unified c = [0.0 as float32 for ..<64]
    mut o = Op()
    o.go(c, a, b)
    o.go(c, a, b)
    with c:
        print "{c[0]}"

run_it()
"#
}

#[test]
fn host_arrays_passed_to_kernel_qualified_method_params_are_borrowed() {
    let (_, rs) = metal_codegen("tensor_method_boundary_codegen", tensor_matmul_through_method_src());
    assert!(rs.contains("o.go(&mut c, &a, &b)"), "method call must borrow its array args:\n{rs}");
}

#[test]
fn tensor_matmul_through_method_runs_on_metal() {
    let (_msl, _rs, _toml) = run_metal("tensor_method_boundary_run", tensor_matmul_through_method_src());
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join("tensor_method_boundary_run").join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "generated Metal program failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "8");
}

#[test]
fn tensor_matmul_through_function_runs_on_metal() {
    for qual in ["global", "unified"] {
        let test_name = format!("tensor_fn_boundary_run_{qual}");
        let (_msl, _rs, _toml) = run_metal(&test_name, &tensor_matmul_through_function_src(qual));
        let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join("metal_codegen").join(&test_name).join("test_metal").join("Cargo.toml");
        let run = common::SharedCargo::new("metal_codegen")
            .args(["run", "--quiet", "--release", "--manifest-path"])
            .arg(&manifest)
            .env("CARGO_TERM_COLOR", "never")
            .output()
            .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
        let stdout = String::from_utf8_lossy(&run.stdout);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(run.status.success(), "{qual}: generated Metal program failed:\n{stdout}\n{stderr}");
        assert_eq!(stdout.trim_end(), "64 64", "{qual}");
    }
}

// ─── Rust keywords used as Boring identifiers ───

const KEYWORD_IDENTS: &str = r#"
kernel Bump:
    mut [float32]'unified buf
    init([float32]'unified data):
        buf = data
    def ():
        buf[.thread.x] = buf[.thread.x] + 1.0

int twice(int ref, int final):
    ref * final

mut k = Bump([1.0 as float32, 2.0, 3.0, 4.0])
kernel:
    k(block = 4, grid = 1)
let where = kernel.lastChoice(k)
let gen = twice(3, 7)
for dyn in [1, 2]:
    print "dyn {dyn}"
var virtual = 3
virtual = virtual + 1
let f = (int box): box + 1
print "{where} {gen} {f(1)} {k.buf[3]}"
"#;

fn assert_keyword_idents_escaped(rs: &str) {
    for needle in [
        "let r#where = ", "let r#gen = ", "r#where, r#gen, f(1)", "fn twice(r#ref: isize, r#final: isize)",
        "r#ref.wrapping_mul(r#final)", "for r#dyn in ", "|r#box| ",
    ] {
        assert!(rs.contains(needle), "missing `{needle}` in generated host code:\n{rs}");
    }
    for bad in ["let where ", "let gen ", "for dyn in ", "|box|", "let mut virtual "] {
        assert!(!rs.contains(bad), "unescaped `{bad}` in generated host code:\n{rs}");
    }
}

#[test]
fn rust_keyword_identifiers_are_escaped_in_metal_host_code() {
    let (_dev, rs) = metal_codegen("keyword_idents", KEYWORD_IDENTS);
    assert_keyword_idents_escaped(&rs);
}

#[test]
fn rust_keyword_identifiers_build_and_run_on_metal() {
    let test_name = "keyword_idents_run";
    let _ = run_metal(test_name, KEYWORD_IDENTS);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "program failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "dyn 1\ndyn 2\nmetal 21 2 5");
}

/// A top-level `var` in a program that also launches a kernel at top level was inlined as its
/// initial value at every use in `main`, so later writes were invisible (`x = x + 1` printed 3).
#[test]
fn top_level_var_reassignment_is_visible_in_main_on_metal() {
    let test_name = "toplevel_var_reassign_run";
    let _ = run_metal(test_name, r#"
kernel Bump:
    mut [float32]'unified buf
    init([float32]'unified data):
        buf = data
    def ():
        buf[.thread.x] = buf[.thread.x] + 1.0

mut k = Bump([1.0 as float32, 2.0, 3.0, 4.0])
kernel:
    k(block = 4, grid = 1)
var x = 3
x = x + 1
print "{x} {k.buf[3]}"
"#);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "program failed:\n{stdout}\n{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(stdout.trim_end(), "4 5");
}

const TOP_LEVEL_VAR_SHARED_WITH_FN: &str = r#"
kernel Bump:
    mut [float32]'unified buf
    init([float32]'unified data):
        buf = data
    def ():
        buf[.thread.x] = buf[.thread.x] + 1.0

var counter = 3

int readCounter():
    counter

mut k = Bump([1.0 as float32, 2.0, 3.0, 4.0])
kernel:
    k(block = 4, grid = 1)
counter = counter + 1
print "main {counter} helper {readCounter()}"
"#;

#[test]
fn top_level_var_read_by_function_is_shared_with_main_on_metal() {
    let test_name = "toplevel_var_shared_run";
    let _ = run_metal(test_name, TOP_LEVEL_VAR_SHARED_WITH_FN);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "program failed:\n{stdout}\n{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(stdout.trim_end(), "main 4 helper 4");
}

const KEYWORD_FIELDS: &str = r#"
kernel Bump:
    mut [float32]'unified buf
    init([float32]'unified data):
        buf = data
    def ():
        buf[.thread.x] = buf[.thread.x] + 1.0

struct Box2:
    var int final = 1
    var int move = 2

    def bump():
        final += 1
        move = move + final

    req int total():
        final + move

struct Wrap:
    var Box2 inner = Box2()
    var int priv = 0

mut k = Bump([1.0 as float32, 2.0, 3.0, 4.0])
kernel:
    k(block = 4, grid = 1)
mut b = Box2()
b.final = 5
b.final += 1
b.bump()
print "b {b.final} {b.move} {b.total()}"
mut w = Wrap()
w.inner.final = 9
w.priv = w.inner.final + 1
print "w {w.inner.final} {w.priv}"
let c = Box2(final = 7, move = 8)
print "c {c.final} {c.move}"
"#;
const KEYWORD_FIELDS_OUTPUT: &str = "b 7 9 16\nw 9 10\nc 7 8";

fn assert_keyword_fields_escaped(rs: &str) {
    for needle in ["r#final: ", "r#move: ", "self.r#final", "b.r#final = ", "w.inner.r#final = ", "Box2 { r#final: 7, r#move: 8 }", "w.r#priv = "] {
        assert!(rs.contains(needle), "missing `{needle}` in generated host code:\n{rs}");
    }
}

#[test]
fn rust_keyword_struct_fields_are_escaped_in_metal_host_code() {
    let (_dev, rs) = metal_codegen("keyword_fields", KEYWORD_FIELDS);
    assert_keyword_fields_escaped(&rs);
}

#[test]
fn rust_keyword_struct_fields_build_and_run_on_metal() {
    let test_name = "keyword_fields_run";
    let _ = run_metal(test_name, KEYWORD_FIELDS);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "program failed:\n{stdout}\n{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(stdout.trim_end(), KEYWORD_FIELDS_OUTPUT);
}

// ── Fixed-point types in kernels (docs/fixed-point-types.md, "GPU backends") ─────

const FIXED_KERNEL: &str = r#"
kernel Fx:
    let fixed16_16 k
    let [fixed16_16]'unified a
    mut [fixed16_16]'unified out
    mut [fixed8_8]'unified small
    mut [ufixed8_24]'unified frac

    init(fixed16_16 kk, [fixed16_16]'unified aa, [fixed16_16]'unified oo, [fixed8_8]'unified ss, [ufixed8_24]'unified ff):
        k = kk
        a = aa
        out = oo
        small = ss
        frac = ff

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        let fixed16_16 p = a[i] * k
        let fixed16_16 q = a[i] / (k + 1.0)
        out[i] = p + q - 0.5
        small[i] = (a[i] as fixed8_8) * 2.5
        frac[i] = (small[i] as ufixed8_24) / 3
"#;

#[test]
fn fixed_point_kernel_lowers_to_raw_integers() {
    let (msl, _) = metal_codegen("fixed_point_lowering", FIXED_KERNEL);
    // Storage: raw integer types, buffers included.
    assert!(msl.contains("device const int* a"), "{msl}");
    assert!(msl.contains("device short* small"), "{msl}");
    assert!(msl.contains("device uint* frac"), "{msl}");
    assert!(msl.contains("const int k = *__k;"), "{msl}");
    // `*` widens and divides (truncating toward zero); never a shift. `/` scales the dividend.
    assert!(msl.contains("((int)(((int64_t)(a[i]) * (int64_t)(k)) / (int64_t)65536))"), "{msl}");
    assert!(msl.contains("(int64_t)65536) / (int64_t)"), "{msl}");
    assert!(!msl.contains(">> 16"), "{msl}");
    // Untyped literals next to fixed operands fold to the raw integer (0.5 -> 32768, 1.0 -> 65536).
    assert!(msl.contains("((int)32768)") && msl.contains("((int)65536)"), "{msl}");
    // fixed8_8 literal 2.5 -> 640.
    assert!(msl.contains("((short)640)"), "{msl}");
    assert!(!msl.contains("ERROR"), "{msl}");
}

fn metal_codegen_fails(test_name: &str, src: &str) -> String {
    let bin = env!("CARGO_BIN_EXE_boring");
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("metal_codegen").join(test_name);
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let br_file = tmp.join("test.br");
    fs::write(&br_file, src).unwrap();
    let result = Command::new(bin).args(["build", "--target", "metal"]).arg(&br_file).output().unwrap();
    assert!(!result.status.success(), "[{test_name}] expected a compile error");
    String::from_utf8_lossy(&result.stderr).into_owned()
}

#[test]
fn fixed_point_128_bit_format_is_a_compile_error_on_metal() {
    let err = metal_codegen_fails("fixed_point_w128", r#"
kernel Wide:
    mut [fixed64_64]'unified out
    init([fixed64_64]'unified o):
        out = o
    def ():
        let i = .thread.x
        out[i] = out[i] * out[i]
"#);
    assert!(err.contains("fixed64_64") && err.contains("not supported on --target metal"), "{err}");
}

#[test]
fn fixed_point_64_bit_fraction_format_is_a_compile_error_on_metal() {
    let err = metal_codegen_fails("fixed_point_m64", r#"
kernel Frac:
    mut [ufixed0_64]'unified out
    init([ufixed0_64]'unified o):
        out = o
    def ():
        let i = .thread.x
        out[i] = out[i] + out[i]
"#);
    assert!(err.contains("ufixed0_64") && err.contains("not supported on --target metal"), "{err}");
}

const FIXED64_KERNEL: &str = r#"
kernel Wide:
    let [fixed32_32]'unified a
    mut [fixed32_32]'unified out
    mut [ufixed32_32]'unified uout
    mut [fixed48_16]'unified w
    init([fixed32_32]'unified aa, [fixed32_32]'unified oo, [ufixed32_32]'unified uu, [fixed48_16]'unified ww):
        a = aa
        out = oo
        uout = uu
        w = ww
    def ():
        let i = .thread.x
        out[i] = a[i] * a[i] / 3 + 0.5 + fixed32_32.epsilon
        uout[i] = (a[i].abs() as ufixed32_32) * 1.5
        w[i] = (out[i] as fixed48_16).trunc() + (fixed48_16.min).abs()
"#;

#[test]
fn fixed_point_64_bit_lowers_to_helpers() {
    let (msl, _) = metal_codegen("fixed_point_w64_lowering", FIXED64_KERNEL);
    // 64-bit raw storage and helper calls (with the fraction width), emitted once, on demand.
    assert!(msl.contains("device const long* a") && msl.contains("device ulong* uout"), "{msl}");
    assert!(msl.contains("inline long bp_fx_mul_i64(") && msl.contains("inline ulong bp_fx_div_u64("), "{msl}");
    assert_eq!(msl.matches("inline long bp_fx_mul_i64(").count(), 1, "{msl}");
    assert!(msl.contains("mulhi(a, b)"), "{msl}");
    assert!(msl.contains("bp_fx_mul_i64(a[i], a[i], 32u)"), "{msl}");
    assert!(msl.contains("bp_fx_mul_u64("), "{msl}");
    // Untyped literals above the i32 range carry long/ulong suffixes (1.5 -> 6442450944, 0.5 -> 2147483648).
    assert!(msl.contains("6442450944ul") && msl.contains("2147483648l"), "{msl}");
    // min of a signed 64-bit format is not a valid MSL literal; it is spelled as -(2^63-1) - 1.
    assert!(msl.contains("(-9223372036854775807l - 1l)"), "{msl}");
    assert!(!msl.contains(">> 32") && !msl.contains("ERROR"), "{msl}");
}

#[test]
fn fixed_point_helpers_are_absent_without_a_64_bit_format() {
    let (msl, _) = metal_codegen("fixed_point_no_w64_helpers", FIXED_KERNEL);
    assert!(!msl.contains("bp_fx_") && !msl.contains("@bp_fx_helpers@"), "{msl}");
}

#[test]
fn fixed_point_math_member_is_a_compile_error_on_metal() {
    let err = metal_codegen_fails("fixed_point_sqrt", r#"
kernel Roots:
    mut [fixed16_16]'unified out
    init([fixed16_16]'unified o):
        out = o
    def ():
        let i = .thread.x
        out[i] = out[i].sqrt()
"#);
    assert!(err.contains("sqrt") && err.contains("not supported on --target metal"), "{err}");
}

/// The full example (fixed16_16, fixed8_8, fixed8_24, ufixed16_16, members, helper fns) built
/// for Metal and run on the device prints exactly what `boring run` prints.
#[test]
fn fixed_point_kernel_runs_on_metal_and_matches_interpreter() {
    let src = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/fixed_point_kernel.br")).unwrap();
    let test_name = "fixed_point_run";
    run_metal(test_name, &src);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("metal_codegen").join(test_name);
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(dir.join("test_metal").join("Cargo.toml"))
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "generated Metal program failed:\n{stdout}\n{}", String::from_utf8_lossy(&run.stderr));
    let reference = Command::new(env!("CARGO_BIN_EXE_boring")).arg("run").arg(dir.join("test.br")).output().unwrap();
    assert!(reference.status.success(), "{}", String::from_utf8_lossy(&reference.stderr));
    assert_eq!(stdout.trim_end(), String::from_utf8_lossy(&reference.stdout).trim_end());
}

/// Build `src` for Metal, run it on the device and return its stdout.
fn run_metal_stdout(test_name: &str, src: &str) -> String {
    run_metal(test_name, src);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("metal_codegen").join(test_name);
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(dir.join("test_metal").join("Cargo.toml"))
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout).into_owned();
    assert!(run.status.success(), "generated Metal program failed:\n{stdout}\n{}", String::from_utf8_lossy(&run.stderr));
    stdout
}

/// 64-bit formats (fixed32_32, fixed48_16, ufixed32_32, carries across the 32-bit halves,
/// negative operands, truncation toward zero) run on the device and print exactly what
/// `boring run` prints.
#[test]
fn fixed_point_64_kernel_runs_on_metal_and_matches_interpreter() {
    let src = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/fixed_point_kernel64.br")).unwrap();
    let stdout = run_metal_stdout("fixed_point64_run", &src);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("metal_codegen").join("fixed_point64_run");
    let reference = Command::new(env!("CARGO_BIN_EXE_boring")).arg("run").arg(dir.join("test.br")).output().unwrap();
    assert!(reference.status.success(), "{}", String::from_utf8_lossy(&reference.stderr));
    assert_eq!(stdout.trim_end(), String::from_utf8_lossy(&reference.stdout).trim_end());
}

const FIXED64_EDGE: &str = r#"let vals = [1, 2, 3, 4294967295, 4294967296, 4294967297, 1234567890123456, 4611686018427387904, 9223372036854775807, 6148914691236517205, 3037000500, 281474976710655]
let V = 12
let N = 144 * 2

mut [int]'kernel'unified xa = [0 for ..<N]
mut [int]'kernel'unified xb = [0 for ..<N]
mut [int]'kernel'unified o1 = [0 for ..<N]
mut [int]'kernel'unified o2 = [0 for ..<N]
mut [int]'kernel'unified o3 = [0 for ..<N]
mut [int]'kernel'unified o4 = [0 for ..<N]
mut [int]'kernel'unified o5 = [0 for ..<N]
mut [int]'kernel'unified o6 = [0 for ..<N]
for i in 0..<V:
    for j in 0..<V:
        xa[i * V + j] = vals[i]
        xb[i * V + j] = vals[j]
        xa[144 + i * V + j] = 0 - vals[i]
        xb[144 + i * V + j] = vals[j]

kernel Edge:
    let [int]'unified xa
    let [int]'unified xb
    mut [int]'unified o1
    mut [int]'unified o2
    mut [int]'unified o3
    mut [int]'unified o4
    mut [int]'unified o5
    mut [int]'unified o6

    init([int]'unified a, [int]'unified b, [int]'unified p1, [int]'unified p2, [int]'unified p3, [int]'unified p4, [int]'unified p5, [int]'unified p6):
        xa = a
        xb = b
        o1 = p1
        o2 = p2
        o3 = p3
        o4 = p4
        o5 = p5
        o6 = p6

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        let {U}fixed32_32 a = {U}fixed32_32.fromRaw(xa[i])
        let {U}fixed32_32 b = {U}fixed32_32.fromRaw(xb[i])
        o1[i] = (a * b).raw
        o2[i] = (a / b).raw
        let {U}fixed48_16 c = {U}fixed48_16.fromRaw(xa[i])
        let {U}fixed48_16 d = {U}fixed48_16.fromRaw(xb[i])
        o3[i] = (c * d).raw
        o4[i] = (c / d).raw
        let {U}fixed1_63 e = {U}fixed1_63.fromRaw(xa[i])
        let {U}fixed1_63 f = {U}fixed1_63.fromRaw(xb[i])
        o5[i] = (e * f).raw
        o6[i] = (e / f).raw

mut kk = Edge(xa, xb, o1, o2, o3, o4, o5, o6)
kernel:
    kk(block = 144, grid = 2)

for i in 0..<N:
    print "{kk.xa[i]} {kk.xb[i]} {kk.o1[i]} {kk.o2[i]} {kk.o3[i]} {kk.o4[i]} {kk.o5[i]} {kk.o6[i]}"
"#;

/// `*` and `/` of 64-bit formats over an edge sweep (raw values around 2^32, 2^62, 2^63-1, with
/// both signs, plus raws with the top bit set for the unsigned formats) match exact 128-bit
/// arithmetic: truncation toward zero, the final raw wrapping.
#[test]
fn fixed_point_64_mul_div_edge_sweep_matches_exact_math_on_metal() {
    for unsigned in [false, true] {
        let src = FIXED64_EDGE.replace("{U}", if unsigned { "u" } else { "" });
        let out = run_metal_stdout(if unsigned { "fixed_point64_edge_u" } else { "fixed_point64_edge_s" }, &src);
        let mut rows = 0;
        for line in out.lines() {
            let v: Vec<i64> = line.split_whitespace().map(|t| t.parse().unwrap()).collect();
            if v.len() != 8 { continue; }
            let (a, b) = (v[0], v[1]);
            let mut want = vec![];
            for m in [32u32, 16, 63] {
                if unsigned {
                    let (ua, ub) = (a as u64 as u128, b as u64 as u128);
                    want.push(((ua * ub) >> m) as u64 as i64);
                    want.push(((ua << m) / ub) as u64 as i64);
                } else {
                    want.push(((a as i128 * b as i128) / (1i128 << m)) as i64);
                    want.push((((a as i128) << m) / b as i128) as i64);
                }
            }
            assert_eq!(&v[2..], &want[..], "unsigned={unsigned} a={a} b={b}");
            rows += 1;
        }
        assert_eq!(rows, 288);
    }
}

#[test]
fn device_actor_unified_int_atomic_is_a_clear_build_error_not_msl_atomic_long() {
    // `int` is 64-bit on Metal and MSL has no `atomic_long`; one such kernel used to
    // break the whole Metal library at run time. Now a transpile-time diagnostic.
    let bin = env!("CARGO_BIN_EXE_boring");
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("metal_codegen").join("atomic_int64_error");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let br_file = tmp.join("test.br");
    fs::write(&br_file, r#"
kernel Histogram:
    let [int]'unified values
    mut [int]'actor'unified counts
    def ():
        let i = .block.x * .block_dim.x + .thread.x
        counts[values[i] % 4] += 1
"#).unwrap();
    let result = Command::new(bin).args(["build", "--target", "metal"]).arg(&br_file).output().unwrap();
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success(), "build unexpectedly succeeded");
    assert!(stderr.contains("counts") && stderr.contains("int32"),
        "expected a diagnostic naming the field and suggesting int32;\ngot:\n{stderr}");
}

/// `mut [T]'kernel'unified v = []` in an ordinary (non-resident-returning) function used to
/// be a host `Vec<T>`: every later `v = <resident call>` downloaded the result
/// (`__boring_gpu_copy_d2h`, a blocking Metal batch flush) and re-uploaded it when passed on.
/// It must stay a `BoringKernelArg`, so the only readback is the explicit `with`.
#[test]
fn mut_resident_placeholder_slot_stays_resident() {
    let src = r#"
kernel Saxpy:
    let float32 alpha
    let [float32]'unified x
    mut [float32]'unified y

    init(float32 a, [float32]'unified xs, [float32]'unified ys):
        alpha = a
        x = xs
        y = ys

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        y[i] = alpha * x[i] + y[i]

req [float32]'kernel'unified scale_gpu([float32]'kernel'unified xv, float32 factor) throws:
    var [float32] zero = [0.0 as float32, 0.0 as float32]
    mut k = Saxpy(factor, xv, zero)
    kernel:
        k(block = 2)
    k.y

def run([float32] ha, bool flag) throws:
    let a = scale_gpu(ha, 2.0 as float32)
    mut [float32]'kernel'unified v = []
    if flag:
        v = scale_gpu(a, 3.0 as float32)
    else:
        v = a
    v = scale_gpu(v, 4.0 as float32)
    let b = scale_gpu(v, 5.0 as float32)
    with b:
        print "{b[0]}"

run([1.0 as float32, 2.0 as float32], true)
"#;
    let (_msl, rs) = metal_codegen("mut_resident_placeholder_slot", src);
    let run_fn = rs.split("fn run(").nth(1).and_then(|s| s.split("\nfn ").next()).expect("run fn");
    assert!(run_fn.contains("let mut v = BoringKernelArg::Host(vec![]);"), "{run_fn}");
    assert!(!rs.contains("let mut v: Vec<f32>"), "{rs}");
    assert!(run_fn.contains("v = scale_gpu(&v, (4.0 as f32))?;") || run_fn.contains("v = scale_gpu(&v, (4.0 as f32))"), "{run_fn}");
    assert_eq!(run_fn.matches("__boring_gpu_copy_d2h").count(), 1,
        "only the explicit `with b:` may read back, not the assignments to `v`:\n{run_fn}");
}

/// A non-empty literal initialiser keeps the slot a host array, so assigning a resident value
/// to it is a readback: `boring build --target metal` must warn, naming the variable. The
/// empty-placeholder form (stays resident) must not warn.
#[test]
fn host_array_resident_slot_assignment_warns() {
    let build = |target: &str, name: &str, init: &str| -> String {
        let src = format!(r#"
kernel Saxpy:
    let float32 alpha
    let [float32]'unified x
    mut [float32]'unified y

    init(float32 a, [float32]'unified xs, [float32]'unified ys):
        alpha = a
        x = xs
        y = ys

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        y[i] = alpha * x[i] + y[i]

req [float32]'kernel'unified scale_gpu([float32]'kernel'unified xv, float32 factor) throws:
    var [float32] zero = [0.0 as float32, 0.0 as float32]
    mut k = Saxpy(factor, xv, zero)
    kernel:
        k(block = 2)
    k.y

def run([float32] ha) throws:
    let a = scale_gpu(ha, 2.0 as float32)
    mut [float32]'kernel'unified v = {init}
    v = scale_gpu(a, 3.0 as float32)
    with v:
        print "{{v[0]}}"

run([1.0 as float32, 2.0 as float32])
"#);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("metal_codegen").join(format!("{name}_{target}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let br = dir.join("main.br");
        fs::write(&br, src).unwrap();
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_boring"))
            .args(["build", "--target", target]).arg(&br).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    for target in ["metal", "cuda", "rocm", "wgpu"] {
        let warned = build(target, "resident_slot_warn_literal", "[0.0 as float32, 0.0 as float32]");
        assert!(warned.contains("assigning a GPU-resident value to `v` forces a device-to-host readback"), "{target}: {warned}");
        let quiet = build(target, "resident_slot_warn_empty", "[]");
        assert!(!quiet.contains("device-to-host readback"), "{target}: {quiet}");
    }
}

// ─── Named-kernel helper methods reading scalar fields ───────────────────────

const HELPER_READS_SCALAR_FIELD: &str = r#"
kernel DecKernel:
    let [uint8]'global w
    mut [float32]'unified out
    let int n

    init([uint8]'global wi, int nn):
        w = wi
        n = nn
        out = [0.0 for ..<nn]

    def int u16le(int i):
        int(w[i * 2]) | (int(w[i * 2 + 1]) << 8)

    def int scaled(int i):
        u16le(i) + n

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = scaled(i) as float32

pub req [float32]'kernel'unified run_b([uint8]'kernel'global w, int n) throws:
    mut k = DecKernel(w, n)
    kernel:
        k(block = 64, grid = (n + 63) / 64)
    k.out

def main() throws:
    let n = 4
    let w = [1 as uint8, 0 as uint8, 2 as uint8, 1 as uint8, 3 as uint8, 0 as uint8, 0 as uint8, 2 as uint8]
    mut k = DecKernel(w, n)
    kernel:
        k(block = 64, grid = (n + 63) / 64)
    print "{k.out[0]} {k.out[1]} {k.out[2]} {k.out[3]}"
"#;

#[test]
fn helper_method_passes_scalar_const_field_pointer_consistently() {
    let (msl, _rs) = metal_codegen("helper_scalar_field_codegen", HELPER_READS_SCALAR_FIELD);
    assert!(msl.contains("constant int64_t* __n"), "{msl}");
    assert!(msl.contains("const int64_t n = *__n;"), "helper must deref the pointer:\n{msl}");
    assert!(msl.contains("DecKernel_u16le(w, out, __n, i)"), "nested helper call forwards __n:\n{msl}");
    assert!(msl.contains("DecKernel_scaled(w, out, __n, i)"), "entry call forwards __n:\n{msl}");
}

#[test]
fn helper_method_reading_scalar_field_runs_on_metal() {
    let test_name = "helper_scalar_field_run";
    let (_msl, _rs, _toml) = run_metal(test_name, HELPER_READS_SCALAR_FIELD);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "helper scalar-field kernel failed:\n{stdout}\n{stderr}");
    // u16le = 1, 258, 3, 512; + n (4)
    assert_eq!(stdout.trim_end(), "5 262 7 516");
}

const HELPER_READS_LOCAL_SCALAR_FIELD: &str = r#"
kernel AccKernel:
    mut [float32]'unified out
    let int n
    mut int acc

    init(int nn):
        n = nn
        acc = 10
        out = [0.0 for ..<nn]

    def int bump(int i):
        acc = acc + i
        acc + n

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            out[i] = bump(i) as float32

def main() throws:
    let n = 4
    mut k = AccKernel(n)
    kernel:
        k(block = 64, grid = (n + 63) / 64)
    print "{k.out[0]} {k.out[3]}"
"#;

#[test]
fn helper_method_reading_mut_scalar_field_runs_on_metal() {
    let test_name = "helper_local_scalar_field_run";
    let (msl, _rs, _toml) = run_metal(test_name, HELPER_READS_LOCAL_SCALAR_FIELD);
    assert!(msl.contains("thread int64_t& acc"), "{msl}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "helper mut-scalar kernel failed:\n{stdout}\n{stderr}");
    // per thread: acc = 10 + i, result = acc + n = 14 + i
    assert_eq!(stdout.trim_end(), "14 17");
}

// ─── inline kernel `'actor` shared memory ────────────────────────────────────

/// Tiled 16×16 GEMM (y = x · wᵀ, 5×20 · 18×20) written as an inline kernel.
/// `{DECL}` is the shared-tile declaration pair, `{RD_X}`/`{RD_W}`/`{WR_X}`/`{WR_W}` the index forms.
fn inline_tiled_gemm(flat: bool) -> String {
    let (decl, wx, ww, rx, rw) = if flat {
        (
            "mut [float32, 256]'actor",
            "tile_x[ty * 16 + tx]", "tile_w[ty * 16 + tx]",
            "tile_x[ty * 16 + kk]", "tile_w[kk * 16 + tx]",
        )
    } else {
        (
            "mut [float32, width = 16, height = 16]'actor",
            "tile_x[width = tx, height = ty]", "tile_w[width = tx, height = ty]",
            "tile_x[width = kk, height = ty]", "tile_w[width = tx, height = kk]",
        )
    };
    format!(r#"
pub req [float32]'kernel'unified run_c([float32]'kernel'global x, [float32]'kernel'global w, int seq, int d_in, int d_out) throws:
    kernel(block = (16, 16), grid = ((d_out + 15) / 16, (seq + 15) / 16)):
        mut [float32]'unified y = [0.0 for ..<seq * d_out]
        {decl} tile_x
        {decl} tile_w
        let tx = .thread.x
        let ty = .thread.y
        let row = .block.y * .block_dim.y + ty
        let col = .block.x * .block_dim.x + tx
        var float32 acc = 0.0
        for t in 0..<((d_in + 15) / 16):
            let x_col = t * 16 + tx
            let w_row = t * 16 + ty
            if row < seq and x_col < d_in:
                {wx} = x[row * d_in + x_col]
            else:
                {wx} = 0.0
            if w_row < d_in and col < d_out:
                {ww} = w[col * d_in + w_row]
            else:
                {ww} = 0.0
            sync
            for kk in 0..<16:
                acc += {rx} * {rw}
            sync
        if row < seq and col < d_out:
            y[row * d_out + col] = acc
        y

def main() throws:
    let seq = 5
    let d_in = 20
    let d_out = 18
    let [float32] x = [(((i * 7) % 11) as float32) * 0.25 for i in 0..<(seq * d_in)]
    let [float32] w = [(((i * 5) % 13) as float32) * 0.125 for i in 0..<(d_out * d_in)]
    let [float32] y = run_c(x, w, seq, d_in, d_out)
    var float64 err = 0.0
    var float64 sum = 0.0
    for r in 0..<seq:
        for c in 0..<d_out:
            var float32 acc = 0.0
            for k in 0..<d_in:
                acc += x[r * d_in + k] * w[c * d_in + k]
            let float64 d = (y[r * d_out + c] - acc) as float64
            err += d * d
            sum += acc as float64
    print "err={{err}} sum={{sum}}"
"#)
}

fn assert_inline_gemm_codegen(name: &str, flat: bool) {
    let (msl, _rs) = metal_codegen(name, &inline_tiled_gemm(flat));
    assert!(msl.contains("threadgroup float tile_x[256];"), "{msl}");
    assert!(msl.contains("threadgroup float tile_w[256];"), "{msl}");
    assert!(!msl.contains("void*;"), "{msl}");
    assert!(msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"), "{msl}");
}

fn run_inline_gemm(name: &str, flat: bool) {
    let (_msl, _rs, _toml) = run_metal(name, &inline_tiled_gemm(flat));
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "inline tiled GEMM failed:\n{stdout}\n{stderr}");
    let line = stdout.trim_end();
    let err: f64 = line.strip_prefix("err=").and_then(|s| s.split(' ').next())
        .and_then(|s| s.parse().ok()).unwrap_or_else(|| panic!("unexpected output: {line}"));
    assert!(err < 1e-6, "tiled GEMM differs from reference: {line}");
}

#[test]
fn inline_kernel_flat_actor_arrays_emit_threadgroup_memory() {
    assert_inline_gemm_codegen("inline_actor_flat_codegen", true);
}

#[test]
fn inline_kernel_named_axes_actor_arrays_emit_threadgroup_memory() {
    assert_inline_gemm_codegen("inline_actor_axes_codegen", false);
}

#[test]
fn inline_kernel_flat_actor_tiled_gemm_runs_on_metal() {
    run_inline_gemm("inline_actor_flat_run", true);
}

#[test]
fn inline_kernel_named_axes_actor_tiled_gemm_runs_on_metal() {
    run_inline_gemm("inline_actor_axes_run", false);
}

// ─── Generic kernel monomorphisation ─────────────────────────────────────────

const GENERIC_KERNEL_SRC: &str = r#"
float32 pick(int fmt, float32 v):
    if fmt == 0:
        v * 2.0
    else:
        v + 100.0

kernel Scale<int FMT, int N>:
    let [float32]'global x
    mut [float32]'unified y
    let int n
    mut [float32, N]'actor tile
    init([float32]'global xi, int nn):
        x = xi
        n = nn
        y = [0.0 as float32 for ..<nn]
    def ():
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            tile[.thread.x] = x[i]
            if FMT == 0:
                y[i] = pick(FMT, tile[.thread.x])
            else:
                y[i] = pick(FMT, tile[.thread.x])

kernel Unused<int Q>:
    mut [float32]'unified y
    init(int nn):
        y = [0.0 as float32 for ..<nn]
    def ():
        y[.thread.x] = Q as float32

pub req [float32] run_e0([float32]'global x, int n) throws:
    mut k = Scale<0, 64>(x, n)
    kernel:
        k(block = 64, grid = (n + 63) / 64)
    k.y

pub req [float32] run_e1([float32]'global x, int n) throws:
    mut k = Scale<1, 64>(x, n)
    kernel:
        k(block = 64, grid = (n + 63) / 64)
    k.y

def main() throws:
    let n = 4
    let x = [1.0 as float32, 2.0, 3.0, 4.0]
    let a = run_e0(x, n)
    let b = run_e1(x, n)
    print "{a[0]} {a[3]} {b[0]} {b[3]}"
"#;

#[test]
fn generic_kernel_emits_one_specialisation_per_argument_list() {
    let (msl, rs) = metal_codegen("generic_kernel_codegen", GENERIC_KERNEL_SRC);
    assert!(msl.contains("Scale_0_64_kernel") && msl.contains("Scale_1_64_kernel"), "{msl}");
    assert!(rs.contains("Scale_0_64") && rs.contains("Scale_1_64"), "{rs}");
    assert!(!msl.contains("FMT") && !rs.contains("FMT"), "const parameter must be substituted:\n{msl}");
    assert!(msl.contains("threadgroup float tile[64]"), "array size must be const-evaluated:\n{msl}");
    assert!(!msl.contains("Unused") && !rs.contains("Unused"), "an uninstantiated generic emits nothing");
}

#[test]
fn generic_kernel_instantiations_run_on_metal() {
    let test_name = "generic_kernel_run";
    let _ = run_metal(test_name, GENERIC_KERNEL_SRC);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "generic kernel run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "2 8 101 104");
}

#[test]
fn type_generic_kernel_is_a_clear_error_on_metal() {
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("metal_codegen").join("generic_kernel_type_param");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    fs::write(tmp.join("test.br"), r#"
kernel Fill<T>:
    mut [float32]'unified y
    init(int nn):
        y = [0.0 as float32 for ..<nn]
    def ():
        y[.thread.x] = 1.0

def main() throws:
    mut k = Fill<float32>(4)
    kernel:
        k(block = 4, grid = 1)
"#).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--target", "metal"]).arg(tmp.join("test.br")).output().unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("generic kernel `Fill`"), "{}", String::from_utf8_lossy(&result.stderr));
}

// ─── host-built arrays passed to a resident parameter stay host arrays ────────

// `mut [float32] xs = []` filled by `push`/indexation and then handed to a
// `[float32]'kernel'global` parameter used to be inferred `'kernel'global` itself
// (demanded by the callee), so every use -- `xs.push(..)` included -- was emitted
// against a `BoringKernelArg`, E0599 in the generated Rust. It now stays a `Vec<f32>`
// and is wrapped at the call, also when read after the call.
fn host_built_array_program(extra: &str) -> String {
    format!(r#"
pub req [float32]'kernel'unified scale([float32]'kernel'global src, int n) throws:
    kernel(block = 64, grid = (n + 63) / 64):
        mut [float32]'unified dst = [0.0 for ..<n]
        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            dst[i] = src[i] * 2.0
        dst

[float32] passthrough([float32] x):
    x

def main() throws:
    mut [float32] xs = []
    mut [float32] ys = []
    var int i = 0
    while i < 8:
        xs.push(1.5)
        ys.push(2.5)
        i += 1
    ys[0] = 4.0
    let r = scale(xs, 8)
    let s = scale(ys, 8)
    let h = passthrough(r)
    print "{{h[3]}} {{passthrough(s)[0]}}"
{extra}"#)
}

fn assert_host_built_array_compiles(test_name: &str, src: &str) -> String {
    let (_, rs) = metal_codegen(test_name, src);
    assert!(rs.contains("let mut xs: Vec<f32> = vec![];"), "xs must stay a host Vec:\n{rs}");
    assert!(rs.contains("scale(&BoringKernelArg::Host(xs.clone()), 8)"), "host array converted at the call:\n{rs}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(test_name).join("test_metal").join("Cargo.toml");
    let check = common::SharedCargo::new("metal_codegen")
        .args(["check", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    assert!(
        check.status.success(),
        "generated Rust must type-check:\n{}\n--- Rust ---\n{rs}",
        String::from_utf8_lossy(&check.stderr)
    );
    rs
}

#[test]
fn host_built_array_passed_to_resident_param_stays_host_array() {
    assert_host_built_array_compiles("host_built_array_pushed", &host_built_array_program(""));
}

#[test]
fn host_built_array_is_readable_after_resident_call() {
    let rs = assert_host_built_array_compiles("host_built_array_read_after", &host_built_array_program(
        "    print \"{xs[2]} {xs.length}\"\n"));
    assert!(!rs.contains("xs: BoringKernelArg"), "{rs}");
}

/// Reading a `[T]'kernel'unified` struct field by value into a `mut` local used to emit a bare
/// `h.b` (a move out of the struct: E0507, or E0382 when the field is read again), while the
/// same read of a host array cloned. Tuple fields and array elements must clone too.
#[test]
fn resident_struct_field_read_by_value_is_cloned() {
    let src = r#"
struct Holder:
    [float32]'kernel'unified a
    [float32]'kernel'unified b

pub req [float32]'kernel'unified double([float32]'kernel'global x) throws:
    let int n = x.length
    kernel(block = 32, grid = 1):
        mut [float32]'unified out = [0.0 as float32 for ..<n]
        let i = .thread.x
        if i < n:
            out[i] = x[i] * 2.0
        out

req [float32]'kernel'unified pick(Holder h, bool flag) throws:
    mut [float32]'kernel'unified w = []
    if flag:
        w = double(h.a)
    else:
        w = h.b
    let again = double(h.b)
    let _ = w
    again

req [float32]'kernel'unified pick2([Holder] hs, ([float32]'kernel'unified, int) t) throws:
    let x = hs[0].a
    let y = t.0
    let _ = x
    y

def main() throws:
    let h = Holder([1.0, 2.0], [3.0, 4.0])
    let r = pick(h, true)
    print "done"
"#;
    let (_, rs) = metal_codegen("resident_field_read_cloned", src);
    assert!(rs.contains("w = h.b.clone();"), "{rs}");
    assert!(rs.contains("let x = hs[(0) as usize].a.clone();"), "{rs}");
    assert!(rs.contains("let y = t.0.clone();"), "{rs}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join("resident_field_read_cloned").join("test_metal").join("Cargo.toml");
    let check = common::SharedCargo::new("metal_codegen")
        .args(["check", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    assert!(check.status.success(), "generated Rust must type-check:\n{}\n{rs}", String::from_utf8_lossy(&check.stderr));
}

const RESIDENT_SCALE_KERNEL: &str = r#"
kernel Saxpy:
    let TY alpha
    let [TY]'unified x
    mut [TY]'unified y

    init(TY a, [TY]'unified xs, [TY]'unified ys):
        alpha = a
        x = xs
        y = ys

    def ():
        let i = .thread.x + .block.x * .block_dim.x
        y[i] = alpha * x[i] + y[i]

req [TY]'kernel'unified scale_gpu([TY]'kernel'unified xv, TY factor) throws:
    var [TY] zero = [0.0, 0.0]
    mut k = Saxpy(factor, xv, zero)
    kernel:
        k(block = 2)
    k.y
"#;

/// `mut [T]'kernel'unified v = <resident call | resident struct field>` used to be typed
/// `Vec<T>` (the `mut` wrapper hid the qualifier from the residency checks), so each later
/// assignment from a GPU result was a blocking device-to-host readback. Holds for float16 too.
#[test]
fn mut_resident_slot_with_non_empty_initialiser_stays_resident() {
    for ty in ["float32", "float16"] {
        let body = r#"
struct Cache:
    [TY]'kernel'unified hk

def run(Cache lc) throws:
    mut [TY]'kernel'unified v = lc.hk
    v = scale_gpu(v, 4.0 as TY)
    mut [TY]'kernel'unified w = scale_gpu(v, 2.0 as TY)
    w = scale_gpu(w, 5.0 as TY)
    let b = scale_gpu(w, 5.0 as TY)
    with b:
        print "{b[0]}"
"#;
        let src = format!("{RESIDENT_SCALE_KERNEL}{body}").replace("TY", ty);
        let (_msl, rs) = metal_codegen(&format!("mut_resident_slot_init_{ty}"), &src);
        let run_fn = rs.split("fn run(").nth(1).and_then(|s| s.split("\nfn ").next()).expect("run fn");
        assert!(!run_fn.contains("Vec<") || run_fn.matches("Vec<").count() == run_fn.matches("collect::<Vec<").count(),
            "{ty}: slots must not be host Vecs:\n{run_fn}");
        assert_eq!(run_fn.matches("__boring_gpu_copy_d2h").count(), 1,
            "{ty}: only the explicit `with b:` may read back:\n{run_fn}");
    }
}

/// `let y = if c: f_gpu(..) else: g_gpu(..)` over resident results stays resident: no
/// per-branch readback, no re-upload when `y` is passed on.
#[test]
fn if_expression_over_resident_results_stays_resident() {
    let body = r#"
def run([TY] ha, bool flag) throws:
    let a = scale_gpu(ha, 2.0 as TY)
    let y = if flag:
        scale_gpu(a, 3.0 as TY)
    else:
        scale_gpu(a, 4.0 as TY)
    let b = scale_gpu(y, 5.0 as TY)
    with b:
        print "{b[0]}"

run([1.0 as TY, 2.0 as TY], true)
"#;
    let src = format!("{RESIDENT_SCALE_KERNEL}{body}").replace("TY", "float32");
    let (_msl, rs) = metal_codegen("if_expr_resident", &src);
    let run_fn = rs.split("fn run(").nth(1).and_then(|s| s.split("\nfn ").next()).expect("run fn");
    assert_eq!(run_fn.matches("__boring_gpu_copy_d2h").count(), 1,
        "only the explicit `with b:` may read back:\n{run_fn}");
    assert!(!run_fn.contains("BoringKernelArg::Host(y"), "{run_fn}");
}

/// `'kernel'global`/`'kernel'unified` is residency, not ownership: a parameter that is only read or
/// forwarded to a kernel / another GPU function is `&BoringKernelArg<T>` and its call sites lend
/// (`f(&h.a)`) instead of deep-copying the `Host` variant; one that is returned stays by value.
#[test]
fn gpu_array_params_are_borrowed_not_cloned() {
    let src = r#"
struct Holder:
    [float32]'kernel'unified a
    [float32]'kernel'unified b

pub req [float32]'kernel'unified double([float32]'kernel'global x) throws:
    let int n = x.length
    kernel(block = 32, grid = 1):
        mut [float32]'unified out = [0.0 as float32 for ..<n]
        let i = .thread.x
        if i < n:
            out[i] = x[i] * 2.0
        out

pub req [float32]'kernel'unified twice([float32]'kernel'global x) throws:
    let y = double(x)
    double(y)

pub req [float32]'kernel'unified same([float32]'kernel'global x) throws:
    x

def main() throws:
    let h = Holder([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0])
    let r1 = double(h.a)
    let r2 = double(h.a)
    let r3 = twice(h.b)
    let r4 = same(h.a)
    print "done"
"#;
    let (_, rs) = metal_codegen("gpu_array_params_are_borrowed_not_cloned", src);
    assert!(rs.contains("pub fn double(x: &BoringKernelArg<f32>)"), "{rs}");
    assert!(rs.contains("pub fn twice(x: &BoringKernelArg<f32>)"), "{rs}");
    assert!(rs.contains("pub fn same(x: BoringKernelArg<f32>)"), "{rs}");
    assert!(rs.contains("double(&h.a)?"), "{rs}");
    assert!(rs.contains("twice(&h.b)?"), "{rs}");
    assert!(rs.contains("let y = double(x)?;"), "{rs}");
    assert!(rs.contains("double(&y)?"), "{rs}");
    assert!(rs.contains("same((h.a).clone())?"), "{rs}");
    assert!(!rs.contains("double((h.a).clone())"), "{rs}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join("gpu_array_params_are_borrowed_not_cloned").join("test_metal").join("Cargo.toml");
    let check = common::SharedCargo::new("metal_codegen")
        .args(["check", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    assert!(check.status.success(), "generated Rust must type-check:\n{}\n{rs}", String::from_utf8_lossy(&check.stderr));
}

/// `x.length` inside an inline kernel body is emitted in the kernel constructor, where the
/// captured `x` is a Metal `Buffer` (no `.len()`): it must read `length()` / element size.
#[test]
fn inline_kernel_body_length_of_captured_buffer_type_checks() {
    let src = r#"
pub req [float32]'kernel'unified dbl([float32]'kernel'global x) throws:
    kernel(block = 32, grid = 1):
        mut [float32]'unified out = [0.0 as float32 for ..<x.length]
        let i = .thread.x
        if i < x.length:
            out[i] = x[i] * 2.0
        out

def main() throws:
    let r = dbl([1.0, 2.0, 3.0])
    print "done"
"#;
    let name = "inline_kernel_body_length_of_captured_buffer_type_checks";
    let (_, rs) = metal_codegen(name, src);
    assert!(rs.contains("(x.length() as usize / mem::size_of::<f32>()) as isize"), "{rs}");
    assert!(!rs.contains("x.len() as isize as usize"), "{rs}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let check = common::SharedCargo::new("metal_codegen")
        .args(["check", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    assert!(check.status.success(), "generated Rust must type-check:\n{}\n{rs}", String::from_utf8_lossy(&check.stderr));
}

#[test]
fn passthrough_gpu_call_inside_if_else_materializes_and_runs_on_metal() {
    let src = r#"
pub [float32] passthrough([float32] x):
    x

pub req [float32]'kernel'unified gpu_add_one([float32]'kernel'global x, int n) throws:
    let blocks = (n + 63) / 64
    kernel(block = 64, grid = blocks):
        mut [float32]'unified out = [0.0 for ..<n]
        let i = .block.x * 64 + .thread.x
        if i < n:
            out[i] = x[i] + 1.0 as float32
        out

[float32] bug_passthrough_if_else(bool flag, [float32]'kernel'unified g) throws:
    let out = if flag:
        [1.0 as float32, 2.0 as float32]
    else:
        passthrough(gpu_add_one(g, 2))
    out

let g = gpu_add_one([1.0 as float32, 2.0 as float32], 2)
let r = bug_passthrough_if_else(false, g)
print "{r.length} {r[0]} {r[1]}"
"#;
    let name = "passthrough_gpu_call_inside_if_else";
    let (_msl, rs, _toml) = run_metal(name, src);
    assert!(rs.contains("passthrough(&(match gpu_add_one("), "{rs}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "2 3 4");
}

#[test]
fn host_arrays_shared_with_cpu_add_and_reassigned_stay_vec_on_metal() {
    let src = r#"
pub [float32] passthrough([float32] x):
    x

pub req [float32]'kernel'unified gpu_id([float32]'kernel'global x, int n) throws:
    let blocks = (n + 63) / 64
    kernel(block = 64, grid = blocks):
        mut [float32]'unified out = [0.0 for ..<n]
        let i = .block.x * 64 + .thread.x
        if i < n:
            out[i] = x[i]
        out

[float32] cpu_add([float32] a, [float32] b):
    [a[i] + b[i] for i in 0..<a.length]

[float32] bug_normed2(bool cond, [float32] a):
    mut [float32] normed2 = []
    if cond:
        normed2 = a
    else:
        normed2 = cpu_add(a, a)
    cpu_add(normed2, a)

[float32] bug_host_vec_reassigned([float32] x0) throws:
    var mut [float32] x = [x0[i] for i in 0..<x0.length]
    var int i = 0
    while i < 2:
        let x_in = gpu_id(x, 2)
        let delta = passthrough(x_in)
        x = cpu_add(x, delta)
        i += 1
    x

print "{bug_normed2(true, [1.0 as float32, 2.0 as float32]).length}"
print "{bug_host_vec_reassigned([1.0 as float32, 2.0 as float32]).length}"
"#;
    let name = "host_arrays_shared_with_cpu_add_and_reassigned";
    let (_msl, _rs, _toml) = run_metal(name, src);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "2\n2");
}

#[test]
fn kernel_buffer_length_injects_element_count_and_runs_on_metal() {
    let src = r#"
pub [float32] passthrough([float32] x):
    x

pub req [float32]'kernel'unified gpu_norm_len([float32]'kernel'global x, [float32]'kernel'global w, int n, int d) throws:
    let blocks = (n + 63) / 64
    kernel(block = 64, grid = blocks):
        mut [float32]'unified out = [0.0 for ..<n * d]
        let row = .block.x * 64 + .thread.x
        if row < n:
            let w_row = if w.length > d: (row % (w.length / d)) * d else: 0
            out[row * d] = x[row * d] * w[w_row]
        out

let x = [1.0 as float32, 2.0 as float32, 3.0 as float32, 4.0 as float32]
let w = [0.5 as float32, 1.5 as float32, 2.5 as float32, 3.5 as float32]
let r = passthrough(gpu_norm_len(x, w, 2, 2))
print "{r.length} {r[0]} {r[2]}"
"#;
    let name = "kernel_buffer_length_injects_element_count";
    let (msl, _rs, _toml) = run_metal(name, src);
    assert!(!msl.contains("w.length"), "MSL must not emit raw `w.length`:\n{msl}");
    assert!(msl.contains("__boring_len_w"), "MSL must inject buffer length:\n{msl}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "4 0.5 7.5");
}

#[test]
fn global_helper_forwarding_to_global_helper_stays_host_vec() {
    let src = r#"
float32 inner_fn([uint8]'global buf, int i):
    buf[i] as float32

float32 outer_fn([uint8]'global buf, int i):
    inner_fn(buf, i)

pub [float32] passthrough([float32] x):
    x

pub req [float32]'kernel'unified test_kern([uint8]'kernel'global buf, int n) throws:
    kernel(block = 64, grid = 1):
        mut [float32]'unified out = [0.0 for ..<n]
        let i = .thread.x
        if i < n:
            out[i] = outer_fn(buf, i)
        out

let r = passthrough(test_kern([1 as uint8], 1))
let h = outer_fn([2 as uint8], 0)
print "{r.length} {r[0]} {h}"
"#;
    let name = "global_helper_forwarding_to_global_helper_stays_host_vec";
    let (_msl, rs, _toml) = run_metal(name, src);
    assert!(rs.contains("fn inner_fn(buf: &Vec<u8>, i: isize) -> f32"), "{rs}");
    assert!(rs.contains("fn outer_fn(buf: &Vec<u8>, i: isize) -> f32"), "{rs}");
    assert!(!rs.contains("outer_fn(&BoringKernelArg::Host"), "{rs}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "1 1 2");
}

#[test]
fn set_gpu_batch_limit_accepts_int_variable() {
    let src = r#"
pub def set_gpu_batch_limit(int limit): native

static var int batch_limit = 8

pub req [float32]'kernel'unified add_one([float32]'kernel'global x, int n) throws:
    kernel(block = 32, grid = 1):
        mut [float32]'unified out = [0.0 for ..<n]
        let i = .thread.x
        if i < n:
            out[i] = x[i] + 1.0 as float32
        out

def main() throws:
    let int local_limit = 4
    set_gpu_batch_limit(batch_limit)
    set_gpu_batch_limit(local_limit)
    set_gpu_batch_limit(1)
    let r = add_one([1.0 as float32], 1)
    with r:
        print "{r[0]}"
"#;
    let name = "set_gpu_batch_limit_accepts_int_variable";
    let (_msl, rs, _toml) = run_metal(name, src);
    assert!(rs.contains("fn set_gpu_batch_limit(limit: isize)"), "{rs}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "2");
}

#[test]
fn plain_fn_kernel_global_param_into_resident_struct_stays_device_resident() {
    let src = r#"
struct Plane:
    [float32]'kernel'unified f
    [float32]'kernel'unified g

pub req [float32]'kernel'unified scale_gpu([float32]'kernel'global x, int n) throws:
    kernel(block = 32, grid = 1):
        mut [float32]'unified out = [0.0 as float32 for ..<n]
        let i = .thread.x
        if i < n:
            out[i] = x[i] * 2.0 as float32
        out

pub Plane plane_pack([float32]'kernel'global x, int t) throws:
    let zeros = [0.0 as float32 for ..<x.length]
    if t == 0:
        let dg = scale_gpu(zeros, zeros.length)
        Plane(x, dg)
    else:
        let df = scale_gpu(zeros, zeros.length)
        Plane(df, scale_gpu(x, x.length))

pub Plane plane_pack_labeled([float32]'kernel'global x) throws:
    let zeros = [0.0 as float32 for ..<x.length]
    let dg = scale_gpu(zeros, zeros.length)
    Plane(g = dg, f = x)

def main() throws:
    let dev = scale_gpu([1.5 as float32, 2.5 as float32], 2)
    let p0 = plane_pack(dev, 0)
    let p1 = plane_pack(dev, 1)
    let p2 = plane_pack_labeled(dev)
    let out0 = scale_gpu(p0.f, 2)
    let out1 = scale_gpu(p1.g, 2)
    let out2 = scale_gpu(p2.f, 2)
    with out0, out1, out2:
        print "{out0[0]} {out1[1]} {out2[1]}"
"#;
    let name = "plain_fn_kernel_global_param_into_resident_struct";
    let (_msl, rs, _toml) = run_metal(name, src);
    assert!(rs.contains("pub fn plane_pack(x: BoringKernelArg<f32>, t: isize)"), "expected BoringKernelArg<f32> param for plane_pack:\n{rs}");
    assert!(rs.contains("pub fn plane_pack_labeled(x: BoringKernelArg<f32>)"), "expected BoringKernelArg<f32> param for plane_pack_labeled:\n{rs}");
    assert!(!rs.contains("f: BoringKernelArg::Host(x)"), "plane_pack must not wrap x in BoringKernelArg::Host:\n{rs}");
    let main_start = rs.find("fn boring_main()").expect("boring_main emitted");
    let main_end = rs[main_start..].find("\nfn main()").map(|i| main_start + i).unwrap_or(rs.len());
    let main_fn = &rs[main_start..main_end];
    // Only the three `with out0, out1, out2:` reads at the end may copy D2H — never the `plane_pack(dev, ...)` calls.
    assert_eq!(main_fn.matches("__boring_gpu_copy_d2h").count(), 3, "unexpected D2H copy in boring_main:\n{main_fn}");

    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "6 20 10");
}

#[test]
fn if_expr_cast_to_float32_in_host_and_gpu_helper() {
    let src = r#"
float32 int_sign_f32(int sc0_raw):
    (if sc0_raw > 127: sc0_raw - 256 else: sc0_raw) as float32

pub req [float32]'kernel'unified run_gpu(int raw) throws:
    kernel(block = 32, grid = 1):
        mut [float32]'unified out = [0.0 for ..<1]
        if .thread.x == 0:
            out[0] = int_sign_f32(raw)
        out

def main() throws:
    let h = int_sign_f32(250)
    let r = run_gpu(250)
    with r:
        print "{h} {r[0]}"
"#;
    let name = "if_expr_cast_to_float32_in_host_and_gpu_helper";
    let (_msl, rs, _toml) = run_metal(name, src);
    assert!(!rs.contains(".trim().parse"), "{rs}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "-6 -6");
}

#[test]
fn gpu_device_only_helper_with_warp_shuffle_not_emitted_in_host_rust() {
    let src = r#"
def float32 warp_row_dot(float32 v):
    var float32 acc = v
    acc += .warp.shuffleXor(acc, 1)
    acc

pub req [float32]'kernel'unified sum_pairs([float32]'kernel'global x) throws:
    kernel(block = 32, grid = 1):
        mut [float32]'unified out = [0.0 for ..<1]
        let s = warp_row_dot(if .thread.x < x.length: x[.thread.x] else: 0.0)
        if .thread.x == 0:
            out[0] = s
        out

def main() throws:
    let r = sum_pairs([3.0 as float32, 4.0 as float32])
    with r:
        print "{r[0]}"
"#;
    let name = "gpu_device_only_helper_with_warp_shuffle_not_emitted_in_host_rust";
    let (_msl, rs, _toml) = run_metal(name, src);
    assert!(!rs.contains("fn warp_row_dot"), "{rs}");
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "7");
}

#[test]
fn mixed_host_and_gpu_param_resident_materializes_on_host_branch() {
    let src = r#"
pub req [float32]'kernel'unified scale_gpu([float32]'kernel'global src, int n) throws:
    kernel(block = 32, grid = 1):
        mut [float32]'unified out = [0.0 for ..<n]
        let i = .thread.x
        if i < n:
            out[i] = src[i] * 2.0
        out

def float32 select_and_sum(bool use_gpu, [float32] pre_logits) throws:
    var float32 total = 0.0
    if use_gpu:
        let r = scale_gpu(pre_logits, pre_logits.length)
        with r:
            total = r[0] + r[1]
    else:
        var [float32] logits = pre_logits
        total = logits[0] + logits[1]
    total

def main() throws:
    let a = [1.5 as float32, 2.5 as float32]
    let g = select_and_sum(true, a)
    let h = select_and_sum(false, a)
    print "{g} {h}"
"#;
    let name = "mixed_host_and_gpu_param_resident_materializes_on_host_branch";
    let (_msl, _rs, _toml) = run_metal(name, src);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "8 4");
}

#[test]
fn tensor_linear_f16_float16_weights_and_byte_offset_on_metal() {
    let src = r#"
def run_f16([float32]'kernel'unified x, [float16]'kernel'global w, mut [float32]'kernel'unified y, int m, int n, int k, int off) throws:
    kernel.tensors.linear(x, w, y, m = m, n = n, k = k, format = "f16", byte_offset = off)

def run_q8([float32]'kernel'unified x, [uint8]'kernel'global w, mut [float32]'kernel'unified y, int m, int n, int k, int off) throws:
    kernel.tensors.linear(x, w, y, m = m, n = n, k = k, format = "q8_0", byte_offset = off)

def main() throws:
    mut [float16]'kernel'global w_f16 = [float16(0.0) for ..<24]
    # Place 2x8 weights starting at element 8 (byte_offset = 16)
    # row 0: [1, 1, 1, 1, 0, 0, 0, 0], row 1: [0, 0, 0, 0, 2, 2, 2, 2]
    for i in 0..<4:
        w_f16[8 + i] = float16(1.0)
        w_f16[16 + 4 + i] = float16(2.0)
    let [float32]'kernel'unified x1 = [1.0, 2.0, 3.0, 4.0, 1.0, 1.0, 1.0, 1.0]
    mut [float32]'kernel'unified y1 = [0.0, 0.0]
    run_f16(x1, w_f16, y1, 1, 2, 8, 16)
    let [float32]'kernel'unified x2 = [
        1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0,
        3.0, 3.0, 3.0, 3.0, 1.0, 2.0, 3.0, 4.0,
    ]
    mut [float32]'kernel'unified y2 = [0.0 for ..<4]
    run_f16(x2, w_f16, y2, 2, 2, 8, 16)

    # Q8_0: prefix 16 garbage bytes, then 2 rows of k=32 (2 blocks of 34 bytes = 68 bytes)
    # f16(1.0) = 0x3C00 (0x00, 0x3C), i8 = 2 in row 0 and 3 in row 1
    mut [uint8]'kernel'global w_q8 = [0 for ..<84]
    w_q8[16] = 0x00
    w_q8[17] = 0x3C
    w_q8[50] = 0x00
    w_q8[51] = 0x3C
    for i in 0..<32:
        w_q8[16 + 2 + i] = 2
        w_q8[50 + 2 + i] = 3
    let [float32]'kernel'unified x32 = [1.0 for ..<32]
    mut [float32]'kernel'unified y_q8 = [0.0, 0.0]
    run_q8(x32, w_q8, y_q8, 1, 2, 32, 16)
    with y1, y2, y_q8:
        print "{y1[0]} {y1[1]} | {y2[0]} {y2[1]} {y2[2]} {y2[3]} | {y_q8[0]} {y_q8[1]}"
"#;
    let name = "tensor_linear_f16_float16_weights_and_byte_offset_on_metal";
    let (_msl, _rs, _toml) = run_metal(name, src);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "10 8 | 4 16 12 20 | 64 96");
}

#[test]
fn tensor_moe_linear_q8_and_f16_on_metal() {
    let src = r#"
def run_moe_f16([float32]'kernel'unified x, [float16]'kernel'global w, [int32]'kernel'unified ids, mut [float32]'kernel'unified y, int m, int n, int k, int count, int off) throws:
    kernel.tensors.moe_linear(x, w, ids, y, m = m, n = n, k = k, count = count, format = "f16", byte_offset = off)

def run_moe_q8([float32]'kernel'unified x, [uint8]'kernel'global w, [int32]'kernel'unified ids, mut [float32]'kernel'unified y, int m, int n, int k, int count, int off) throws:
    kernel.tensors.moe_linear(x, w, ids, y, m = m, n = n, k = k, count = count, format = "q8_0", byte_offset = off)

def main() throws:
    # 2 experts of shape (n=2, k=4) after a 4-elem (8-byte) header
    mut [float16]'kernel'global w_f16 = [float16(0.0) for ..<20]
    # expert 0: row0=[1,1,1,1], row1=[2,2,2,2]
    # expert 1: row0=[3,3,3,3], row1=[4,4,4,4]
    for i in 0..<4:
        w_f16[4 + i] = float16(1.0)
        w_f16[8 + i] = float16(2.0)
        w_f16[12 + i] = float16(3.0)
        w_f16[16 + i] = float16(4.0)
    let [float32]'kernel'unified x = [
        1.0, 1.0, 1.0, 1.0,
        2.0, 2.0, 2.0, 2.0,
    ]
    let [int32]'kernel'unified ids = [1, 0, 0, 1]
    mut [float32]'kernel'unified y_f16 = [0.0 for ..<8]
    run_moe_f16(x, w_f16, ids, y_f16, 2, 2, 4, 4, 8)

    # 2 experts of q8_0 shape (n=2, k=32) after 8 header bytes -> each expert is 2 * 34 = 68 bytes
    mut [uint8]'kernel'global w_q8 = [0 for ..<144]
    for e in 0..<2:
        for r in 0..<2:
            let blk = 8 + (e * 2 + r) * 34
            w_q8[blk] = 0x00
            w_q8[blk + 1] = 0x3C
            let v = uint8(e * 2 + r + 1)
            for q in 0..<32:
                w_q8[blk + 2 + q] = v
    let [float32]'kernel'unified x32 = [1.0 for ..<32]
    let [int32]'kernel'unified ids1 = [1, 0]
    mut [float32]'kernel'unified y_q8 = [0.0 for ..<4]
    run_moe_q8(x32, w_q8, ids1, y_q8, 1, 2, 32, 2, 8)
    with y_f16, y_q8:
        print "{y_f16[0]} {y_f16[1]} {y_f16[2]} {y_f16[3]} {y_f16[4]} {y_f16[5]} {y_f16[6]} {y_f16[7]} | {y_q8[0]} {y_q8[1]} {y_q8[2]} {y_q8[3]}"
"#;
    let name = "tensor_moe_linear_q8_and_f16_on_metal";
    let (_msl, _rs, _toml) = run_metal(name, src);
    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "12 16 4 8 8 16 24 32 | 96 128 32 64");
}

#[test]
fn plain_fn_kernel_global_param_with_block_stays_device_resident() {
    let src = r#"
pub req [float32]'kernel'unified scale_gpu([float32]'kernel'global x, int n) throws:
    kernel(block = 32, grid = 1):
        mut [float32]'unified out = [0.0 as float32 for ..<n]
        let i = .thread.x
        if i < n:
            out[i] = x[i] * 2.0 as float32
        out

pub float32 inspect_first([float32]'kernel'global x) throws:
    var float32 v = 0.0
    with x:
        v = x[0]
    v

def main() throws:
    let dev = scale_gpu([3.0 as float32, 4.0 as float32], 2)
    print "{inspect_first(dev)}"
"#;
    let name = "plain_fn_kernel_global_param_with_block";
    let (_msl, rs, _toml) = run_metal(name, src);
    assert!(rs.contains("pub fn inspect_first(x: BoringKernelArg<f32>)"), "expected BoringKernelArg<f32> param:\n{rs}");
    let main_start = rs.find("fn boring_main()").expect("boring_main emitted");
    let main_end = rs[main_start..].find("\nfn main()").map(|i| main_start + i).unwrap_or(rs.len());
    let main_fn = &rs[main_start..main_end];
    assert!(!main_fn.contains("__boring_gpu_copy_d2h"), "call site must not copy D2H:\n{main_fn}");

    let manifest = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen").join(name).join("test_metal").join("Cargo.toml");
    let run = common::SharedCargo::new("metal_codegen")
        .args(["run", "--quiet", "--release", "--manifest-path"])
        .arg(&manifest)
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {e}"));
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "Metal run failed:\n{stdout}\n{stderr}");
    assert_eq!(stdout.trim_end(), "6");
}

#[test]
fn direct_index_on_kernel_global_param_outside_with_is_diagnosed() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("metal_codegen")
        .join("direct_index_on_kernel_global_param_outside_with");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let br = dir.join("test.br");
    fs::write(&br, r#"
pub req [float32]'kernel'unified scale_gpu([float32]'kernel'global x, int n) throws:
    kernel(block = 32, grid = 1):
        mut [float32]'unified out = [0.0 as float32 for ..<n]
        let i = .thread.x
        if i < n:
            out[i] = x[i] * 2.0 as float32
        out

def float32 bad([float32]'kernel'global x) throws:
    let y = scale_gpu(x, x.length)
    x[0]
"#).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .args(["build", "--target", "metal"])
        .arg(&br)
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(!out.status.success(), "expected build to fail with diagnostic");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("is GPU-resident and cannot be indexed directly outside a `with x:` block"),
        "expected clear diagnostic, got:\n{stderr}"
    );
}

#[test]
fn int64_and_uint64_lower_to_msl_64bit_ints() {
    let (msl, _) = metal_codegen("int64_uint64", r#"
kernel I64:
    let [int64]'unified a
    mut [uint64]'unified b
    def ():
        let i = .thread.x
        let int64 x = a[i] + 1
        b[i] = x as uint64
"#);
    assert!(msl.contains("device const int64_t* a") && msl.contains("device uint64_t* b"),
        "expected int64_t and uint64_t params;\ngot:\n{msl}");
}

#[test]
fn struct_with_kernel_touching_method_compiles() {
    let (_, rs) = metal_codegen("struct_kernel_method", r#"
kernel Bump:
    mut [float32]'unified buf
    init([float32]'unified data):
        buf = data
    def ():
        buf[.thread.x] = buf[.thread.x] + 1.0

struct Runner:
    float32 scale
    req run([float32]'kernel'unified data):
        mut k = Bump(data)
        kernel:
            k(block = 2, grid = 1)
"#);
    assert!(rs.contains("impl Runner {") && rs.contains("fn run("), "expected impl Runner with run method;\ngot:\n{rs}");
}
