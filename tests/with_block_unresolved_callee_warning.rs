// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A value held across a `with` block that also escapes into a callee the qualifier-inference
// pass cannot see into stays on the plain (non-`'task`) lock variant by default — but since an
// await inside that unseen callee would then deadlock at runtime with no compile error, this
// narrow subset of the residual gap (docs/qualifiers.md, "The residual gap, and what to do
// about it") gets a default compiler warning, with no `--show-qualifiers` flag needed.
//
// Run with:
//   cargo test --test with_block_unresolved_callee_warning

use std::path::Path;
use std::process::Command;

fn build_stderr(src: &str, name: &str) -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("with_block_unresolved_callee_warning_test_scratch")
        .join(format!("{}_{}", std::process::id(), name));
    std::fs::create_dir_all(&dir).expect("failed to create scratch dir");
    let br_file = dir.join("main.br");
    std::fs::write(&br_file, src).expect("failed to write fixture");
    let out = Command::new(env!("CARGO_BIN_EXE_boring"))
        .arg("build")
        .arg(&br_file)
        .arg("--emit-rust")
        .output()
        .expect("failed to invoke boring");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

const COUNTER: &str = "struct Counter:\n    var int value = 0\n    def inc():\n        value += 1\n\n";

#[test]
fn with_block_plus_unresolved_call_inside_it_warns_without_any_flag() {
    // The unresolved call happens WHILE the lock is held (inside the `with` block's own
    // span) — this is the actual deadlock shape: if `external_fn` itself awaits, the plain
    // lock held across it blocks forever with no compile error.
    let src = format!(
        "{COUNTER}def void run(mut Counter c):\n    with c:\n        c.inc()\n        external_fn(c)\n"
    );
    let stderr = build_stderr(&src, "warns");
    assert_eq!(stderr.matches("warning:").count(), 1, "{stderr}");
    assert!(stderr.contains("`c` is held across a `with` block"), "{stderr}");
    assert!(stderr.contains("deadlock"), "{stderr}");
}

#[test]
fn unresolved_call_after_the_with_block_does_not_warn() {
    // `external_fn` is called only AFTER the `with` block's lock is already released — not
    // in the held span — so there is nothing to warn about.
    let src = format!(
        "{COUNTER}def void run(mut Counter c):\n    with c:\n        c.inc()\n    external_fn(c)\n"
    );
    let stderr = build_stderr(&src, "after");
    assert!(!stderr.contains("warning:"), "{stderr}");
}

#[test]
fn unresolved_callee_without_a_with_block_does_not_warn() {
    // Same unresolved-callee escape, but `c` is never held across a `with` block: only the
    // opt-in `--show-qualifiers` note covers this broader, much noisier shape.
    let src = format!(
        "{COUNTER}def void run(mut Counter c):\n    task c.inc()\n    external_fn(c)\n"
    );
    let stderr = build_stderr(&src, "nowith");
    assert!(!stderr.contains("warning:"), "{stderr}");
}

#[test]
fn with_block_plus_a_known_call_inside_it_does_not_warn() {
    // The callee's signature IS visible to the pass here, so there is nothing undecidable
    // to warn about, even though it's called inside the held span.
    let src = format!(
        "{COUNTER}def void run(mut Counter c):\n    with c:\n        c.inc()\n        opaque(c)\n\n\
         def void opaque(mut Counter c):\n    c.inc()\n"
    );
    let stderr = build_stderr(&src, "visible");
    assert!(!stderr.contains("warning:"), "{stderr}");
}
