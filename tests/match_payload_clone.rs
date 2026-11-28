// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Cost follow-up to tests/self_field_loop_match_borrow.rs: that test pins the
// *correctness* fix for `match some_field:` over a borrowed struct/enum field
// (clone the whole field before matching, so binding arms can take ownership
// without moving out of `&self`/`&mut self`). It never needed to pay for that
// clone when no arm actually binds a variant's payload at all — a "dispatch on
// the tag only" match, the common shape for state-machine-style code. For a
// field-less enum the clone was already free (derives `Copy`); for a
// data-carrying enum (`Shape` in tests/cases/match_payload_clone.br) it was a
// real, unnecessary deep clone on every call.
//
// `emit_match.rs`'s `emit_match` now matches such a tag-only subject *by
// reference* instead (`match &self.shape { ... }`), for a direct field read
// (`self.field`/`other.field`, or the equivalent bare implicit-self spelling)
// — see `is_direct_field_access`/`arms_bind_payload` there. An arm that DOES
// bind a payload still falls back to the pre-existing, safe unconditional
// clone (`area()` in the fixture below).
//
// Same technique as tests/self_field_loop_match_borrow.rs: assert the exact
// codegen shape via `--emit-rust`, then also run the fixture through a real
// `cargo build` for end-to-end confirmation — the same fixture is registered
// in tests/transpile.rs/tests/run.rs for the full `boring build` + `cargo
// run` + interpreter-parity path.
//
// Run with:
//   cargo test --test match_payload_clone

use std::path::Path;
use std::process::Command;

#[test]
fn tag_only_match_over_a_field_borrows_instead_of_cloning() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let case_br = Path::new("tests/cases/match_payload_clone.br");

    let emit = Command::new(bin)
        .arg("build").arg(case_br)
        .arg("--emit-rust")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke boring: {}", e));
    assert!(
        emit.status.success(),
        "boring build --emit-rust failed:\n{}",
        String::from_utf8_lossy(&emit.stderr)
    );
    let generated = String::from_utf8_lossy(&emit.stdout).into_owned();

    let body_of = |fn_sig: &str, next_marker: &str| -> String {
        let start = generated.find(fn_sig)
            .unwrap_or_else(|| panic!("`{}` not found in generated source:\n{}", fn_sig, generated));
        let rest = &generated[start..];
        let end = rest.find(next_marker).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // ── `tag()`: no arm binds a payload — must borrow, never clone ───────────
    let tag_body = body_of("fn tag", "fn area");
    assert!(
        tag_body.contains("match &self.shape {"),
        "expected a tag-only match over `self.shape` to borrow (`match &self.shape`), \
         not clone — generated function:\n{}",
        tag_body
    );
    assert!(
        !tag_body.contains(".clone()"),
        "a tag-only match should never clone the matched field — generated function:\n{}",
        tag_body
    );

    // ── `area()`: arms bind `Copy` payloads — borrow the subject, copy the payloads ──
    let area_body = body_of("fn area", "fn bump");
    assert!(
        area_body.contains("match &self.shape {") && area_body.contains("&Shape::Circle(r) =>"),
        "expected a payload-binding match over `self.shape` to borrow the subject and \
         bind its `Copy` payloads by value (`ref_match_plan`) — generated function:\n{}",
        area_body
    );
    assert!(
        !area_body.contains(".clone()"),
        "a payload-binding match over `self.shape` should no longer clone it — \
         generated function:\n{}",
        area_body
    );

    // ── `bump()`: tag-only dispatch inside a `def` (`&mut self`) method ───────
    let bump_body = body_of("fn bump", "fn describe");
    assert!(
        bump_body.contains("match &self.shape {"),
        "expected a tag-only match inside a mutating method to also borrow, not clone \
         — generated function:\n{}",
        bump_body
    );
    assert!(
        !bump_body.contains(".clone()"),
        "a tag-only match inside a mutating method should never clone the matched field \
         — generated function:\n{}",
        bump_body
    );

    // ── `describe(h)`: tag-only dispatch on an explicit `other.field` (not `self`) ──
    let describe_body = body_of("fn describe", "fn main");
    assert!(
        describe_body.contains("match &h.shape {"),
        "expected a tag-only match over another binding's field (`h.shape`, not `self`) \
         to also borrow, not clone — generated function:\n{}",
        describe_body
    );
    assert!(
        !describe_body.contains(".clone()"),
        "a tag-only match over `h.shape` should never clone the matched field — \
         generated function:\n{}",
        describe_body
    );

    // ── Real `boring build` + `cargo build`, end to end ───────────────────────
    let dir = Path::new("tests/cases/match_payload_clone_unit_rust");
    let build_emit = Command::new(bin)
        .arg("build").arg(case_br)
        .arg("--mode").arg("strict")
        .arg("--threading").arg("multi")
        .arg("--output-dir").arg(dir)
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke boring build: {}", e));
    assert!(
        build_emit.status.success(),
        "boring build failed:\n{}",
        String::from_utf8_lossy(&build_emit.stderr)
    );

    let cargo_build = Command::new("cargo")
        .args(["build", "--quiet", "--manifest-path"])
        .arg(dir.join("Cargo.toml"))
        .env("CARGO_TERM_COLOR", "never")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke cargo: {}", e));
    assert!(
        cargo_build.status.success(),
        "expected the generated project to compile, but `cargo build` \
         failed:\n--- stderr ---\n{}",
        String::from_utf8_lossy(&cargo_build.stderr),
    );

    let _ = std::fs::remove_dir_all(dir);
}
