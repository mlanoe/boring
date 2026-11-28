// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Companion to tests/match_payload_clone.rs, extended to `if let`/`while let`'s own
// pattern-destructuring forms. Before this fix, `emit_match.rs`'s `CondClause::LetPat`
// arm (`if let Pattern = expr:`) and `emit_loop.rs`'s `emit_while_let` explicit-pattern
// branch (`while let Pattern = expr:`) had NO clone/borrow protection at all for a
// field-like scrutinee — unlike `match`'s own subject handling (self_field_loop_match_
// borrow.rs / match_payload_clone.rs). The common bare implicit-self-field spelling
// happened to compile anyway (emit_expr's own generic auto-clone catches it
// independently of match/if-let/while-let codegen), always paying for the clone even
// for a tag-only test — but the explicit `self.field`/`other.field` spelling had no
// such safety net at all: it moved the field by value straight out of a borrowed
// `&self`/`&other`, which only happened to compile when every captured payload field
// was `Copy`, and was a genuine E0507 ("cannot move out of ... behind a shared
// reference") the moment a pattern captured a non-`Copy` payload field.
//
// Both now mirror `match`'s `is_direct_field_access`/`arms_bind_payload` logic: borrow
// (no clone) for a tag-only pattern (no payload captured); clone — the safe fallback,
// and what fixes the E0507 above — whenever the pattern does capture a payload.
//
// Same technique as tests/match_payload_clone.rs: assert the exact codegen shape via
// `--emit-rust`, then also run the fixture through a real `cargo build` for end-to-end
// confirmation — the same fixture is registered in tests/transpile.rs/tests/run.rs for
// the full `boring build` + `cargo run` + interpreter-parity path.
//
// Run with:
//   cargo test --test if_let_payload_clone

use std::path::Path;
use std::process::Command;

#[test]
fn if_let_and_while_let_tag_only_match_borrows_payload_binding_still_clones() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let case_br = Path::new("tests/cases/if_let_payload_clone.br");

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

    // ── `isCircle()`: tag-only `if let` over a bare implicit-self field ───────
    let is_circle_body = body_of("fn isCircle", "fn isCircleExplicit");
    assert!(
        is_circle_body.contains("if let Shape::Circle(_) = &self.shape {"),
        "expected a tag-only `if let` over a bare field to borrow, not clone — \
         generated function:\n{}",
        is_circle_body
    );
    assert!(
        !is_circle_body.contains(".clone()"),
        "a tag-only `if let` should never clone the matched field — generated \
         function:\n{}",
        is_circle_body
    );

    // ── `isCircleExplicit()`: same, explicit `self.shape` spelling ────────────
    let is_circle_explicit_body = body_of("fn isCircleExplicit", "fn labelBare");
    assert!(
        is_circle_explicit_body.contains("if let Shape::Circle(_) = &self.shape {"),
        "expected a tag-only `if let` over `self.shape` to borrow, not clone — \
         generated function:\n{}",
        is_circle_explicit_body
    );
    assert!(
        !is_circle_explicit_body.contains(".clone()"),
        "a tag-only `if let` over `self.shape` should never clone it — generated \
         function:\n{}",
        is_circle_explicit_body
    );

    // ── `labelBare()`/`labelExplicit()`: payload captured — borrow the subject and
    // bind the non-`Copy` payload `ref` (cloned only where an owned value is returned) ──
    let label_bare_body = body_of("fn labelBare", "fn labelExplicit");
    assert!(
        label_bare_body.contains("if let &Shape::Labeled(ref name, _) = &self.shape {")
            && !label_bare_body.contains("self.shape.clone()"),
        "expected a payload-capturing `if let` over a bare field to borrow the subject \
         (`ref_match_plan`) — generated function:\n{}",
        label_bare_body
    );
    let label_explicit_body = body_of("fn labelExplicit", "fn spinUntilLabeled");
    assert!(
        label_explicit_body.contains("if let &Shape::Labeled(ref name, _) = &self.shape {")
            && !label_explicit_body.contains("self.shape.clone()"),
        "expected a payload-capturing `if let` over `self.shape` to borrow it — moving \
         `name: string` (Arc<str>, not `Copy`) out of it by value would be E0507 — \
         generated function:\n{}",
        label_explicit_body
    );

    // ── `spinUntilLabeled()`: tag-only `while let` inside a mutating method ───
    let spin_body = body_of("fn spinUntilLabeled", "fn tagExternal");
    assert!(
        spin_body.contains("while let Shape::Circle(_) = &self.shape {"),
        "expected a tag-only `while let` over a bare field to borrow, not clone — \
         generated function:\n{}",
        spin_body
    );
    assert!(
        !spin_body.contains(".clone()"),
        "a tag-only `while let` should never clone the matched field — generated \
         function:\n{}",
        spin_body
    );

    // ── `tagExternal(h)`: tag-only `if let` over another binding's field ──────
    let tag_external_body = body_of("fn tagExternal", "fn main");
    assert!(
        tag_external_body.contains("if let Shape::Circle(_) = &h.shape {"),
        "expected a tag-only `if let` over `h.shape` (not `self`) to also borrow, \
         not clone — generated function:\n{}",
        tag_external_body
    );

    // ── Real `boring build` + `cargo build`, end to end ───────────────────────
    let dir = Path::new("tests/cases/if_let_payload_clone_unit_rust");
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
        "expected the generated project to compile (this used to fail with E0507 for \
         `labelExplicit` before the fix), but `cargo build` failed:\n--- stderr \
         ---\n{}",
        String::from_utf8_lossy(&cargo_build.stderr),
    );

    let _ = std::fs::remove_dir_all(dir);
}
