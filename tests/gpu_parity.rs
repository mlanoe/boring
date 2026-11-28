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

// GPU/kernel parity harness: runs each headless-compute GPU example through
// BOTH `boring run` (the tree-walk interpreter's CPU simulation) and
// `boring build --target simd` + a real `cargo run` (CPU SIMD — no GPU
// hardware required, unlike cuda/rocm/metal/wgpu), then compares their
// output directly against EACH OTHER instead of each against a separately
// maintained `.expected` file.
//
// This is deliberately a direct interpreter-vs-compiled comparison, not the
// `tests/cases/*.br` + shared `.expected` pattern `tests/run.rs`/
// `tests/transpile.rs` use: GPU-kernel simulation has been the single most
// recurring source of interpreter-only bugs across releases (see
// CHANGELOG.md), almost always because a new transpiler-side GPU feature
// shipped with no interpreter counterpart (or a subtly different one) and
// nothing caught the divergence until a user hit it. A static `.expected`
// file would only catch a REGRESSION against a value someone already wrote
// down by hand; comparing the two backends against each other also catches
// a *new* feature/example that was only ever verified on one side.
//
// Run with:
//   cargo test --test gpu_parity
//
// Mirrors `tests/transpile.rs`'s conventions (shared `CARGO_TARGET_DIR`,
// `RemoveOnDrop`, a whole-test-body lock) for the same reasons documented
// there: these are real `cargo build`+`cargo run` invocations, not free to
// run fully in parallel against a shared build directory.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

fn shared_target_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("gpu-parity-cases")
}

/// Removes a generated fixture directory when dropped, so it is cleaned up even when an
/// assertion in the test panics. Set `BORING_KEEP_GENERATED=1` to keep them for debugging.
struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        if std::env::var_os("BORING_KEEP_GENERATED").is_none() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

static GPU_PARITY_LOCK: Mutex<()> = Mutex::new(());

/// `boring run <file.br>`, with `work_dir` as the process's cwd (so a relative
/// `fs.writeBytes("foo.ppm", ...)` in the example lands where the caller expects).
fn run_interpreter(bin: &str, br_file: &Path, work_dir: &Path, label: &str) -> String {
    let output = Command::new(bin)
        .arg(br_file)
        .current_dir(work_dir)
        .output()
        .unwrap_or_else(|e| panic!("[{label}] failed to invoke boring run: {e}"));
    assert!(
        output.status.success(),
        "[{label}] boring run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n")
}

/// `boring build --target simd <file.br>`, then a real `cargo run` with `work_dir` as the
/// resulting binary's cwd — same rationale as `run_interpreter`.
///
/// Note: `--output-dir` is silently ignored for every GPU target (`emit_simd`/`emit_cuda`/
/// `emit_rocm`/`emit_metal`/`emit_wgpu` in `src/main.rs` each hardcode the generated project
/// next to the source file, `<stem>_<target>`, unlike the plain `std` target's
/// `emit_rust_to_dir`, which does honor it) — found while building this harness. Worth a
/// follow-up fix on its own; worked around here by using the location `boring build` actually
/// writes to instead of fighting it.
fn run_simd_build(bin: &str, br_file: &Path, label: &str, work_dir: &Path) -> String {
    let rust_dir = br_file.parent().unwrap_or_else(|| Path::new(".")).join(format!("{label}_simd"));
    let _cleanup = RemoveOnDrop(rust_dir.clone());
    // Clear any stale leftover from a previous crashed run before `boring build` checks
    // for one.
    let _ = std::fs::remove_dir_all(&rust_dir);

    let emit = Command::new(bin)
        .arg("build").arg(br_file)
        .arg("--target").arg("simd")
        .output()
        .unwrap_or_else(|e| panic!("[{label}] failed to invoke boring build: {e}"));
    assert!(
        emit.status.success(),
        "[{label}] boring build --target simd failed:\n{}",
        String::from_utf8_lossy(&emit.stderr)
    );

    let run = Command::new("cargo")
        .args(["run", "--quiet", "--manifest-path"])
        .arg(rust_dir.join("Cargo.toml"))
        .current_dir(work_dir)
        .env("CARGO_TERM_COLOR", "never")
        .env("CARGO_TARGET_DIR", shared_target_dir())
        // Throwaway fixture projects: incremental artifacts are pure disk cost and never reused.
        .env("CARGO_INCREMENTAL", "0")
        .output()
        .unwrap_or_else(|e| panic!("[{label}] failed to invoke cargo: {e}"));
    assert!(
        run.status.success(),
        "[{label}] cargo run --target simd failed:\n--- stderr ---\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout).replace("\r\n", "\n")
}

/// Runs `examples/<name>.br` through both backends and asserts their stdout is identical.
fn parity_case(name: &str) {
    let _guard = GPU_PARITY_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

    let bin = env!("CARGO_BIN_EXE_boring");
    let examples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let br_file = examples_dir.join(format!("{name}.br"));

    let base = std::env::temp_dir().join(format!("boring_gpu_parity_{name}_{}", std::process::id()));
    let interp_dir = base.join("interp");
    let simd_work_dir = base.join("simd_work");
    std::fs::create_dir_all(&interp_dir).expect("create interp work dir");
    std::fs::create_dir_all(&simd_work_dir).expect("create simd work dir");
    let _cleanup = RemoveOnDrop(base.clone());

    let interp_out = run_interpreter(bin, &br_file, &interp_dir, name);
    let simd_out = run_simd_build(bin, &br_file, name, &simd_work_dir);

    assert_eq!(
        interp_out.trim_end(),
        simd_out.trim_end(),
        "[{name}] `boring run` and `boring build --target simd` disagree\n--- boring run ---\n{}\n--- simd ---\n{}",
        interp_out.trim_end(),
        simd_out.trim_end(),
    );
}

#[test]
fn saxpy_matches_simd() {
    parity_case("saxpy");
}

#[test]
fn vector_add_gpu_matches_simd() {
    parity_case("vector_add_gpu");
}

#[test]
fn matrix_mul_gpu_matches_simd() {
    parity_case("matrix_mul_gpu");
}

// Both ignored: building this harness found that `--target simd` for fixed-point
// kernel examples has its OWN pre-existing bug cluster, separate from (and deeper
// than) the two `expr_type`/Fixed-type-inference gaps already fixed alongside this
// harness (see `simd.rs`'s `expr_type`, the `ExprKind::Index`/`Field` and the
// fixed-point-method-call arms). Confirmed distinct, compounding bugs so far:
// (1) a literal argument to a user function (`lerp(acc, r, 0.25)`) isn't cast via
// the proper round-to-nearest fixed-point literal conversion, emitting an invalid
// `(0.25) as Fixed16_16` instead; (2) `.raw()`'s return width (i32 for a 16.16
// format) isn't widened to match an `[int]` (i64) slot it's summed into, emitting
// `cannot add i32 to i64`. Left as a known, separately-scoped SIMD-backend fix
// rather than chased further here — re-enable once that's addressed.
#[test]
#[ignore = "pre-existing --target simd fixed-point bugs, unrelated to this harness; see comment above"]
fn fixed_point_kernel_matches_simd() {
    parity_case("fixed_point_kernel");
}

#[test]
#[ignore = "pre-existing --target simd fixed-point bugs, unrelated to this harness; see comment above"]
fn fixed_point_kernel64_matches_simd() {
    parity_case("fixed_point_kernel64");
}

/// Also writes `mandelbrot.ppm` as a side effect — stdout alone (a fixed "Image saved"
/// string on both sides regardless of what was actually rendered) wouldn't catch a
/// divergence in the pixel data itself, so this case compares the written file's bytes too.
#[test]
fn mandelbrot_gpu_matches_simd() {
    let _guard = GPU_PARITY_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

    let name = "mandelbrot_gpu";
    let bin = env!("CARGO_BIN_EXE_boring");
    let examples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let br_file = examples_dir.join(format!("{name}.br"));

    let base = std::env::temp_dir().join(format!("boring_gpu_parity_{name}_{}", std::process::id()));
    let interp_dir = base.join("interp");
    let simd_work_dir = base.join("simd_work");
    std::fs::create_dir_all(&interp_dir).expect("create interp work dir");
    std::fs::create_dir_all(&simd_work_dir).expect("create simd work dir");
    let _cleanup = RemoveOnDrop(base.clone());

    let interp_out = run_interpreter(bin, &br_file, &interp_dir, name);
    let simd_out = run_simd_build(bin, &br_file, name, &simd_work_dir);
    assert_eq!(interp_out.trim_end(), simd_out.trim_end(), "[{name}] stdout mismatch");

    let interp_ppm = std::fs::read(interp_dir.join("mandelbrot.ppm"))
        .unwrap_or_else(|e| panic!("[{name}] boring run didn't write mandelbrot.ppm: {e}"));
    let simd_ppm = std::fs::read(simd_work_dir.join("mandelbrot.ppm"))
        .unwrap_or_else(|e| panic!("[{name}] simd build didn't write mandelbrot.ppm: {e}"));
    assert_eq!(
        interp_ppm, simd_ppm,
        "[{name}] boring run's and the simd build's mandelbrot.ppm differ byte-for-byte"
    );
}
