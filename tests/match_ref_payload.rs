// Codegen shape of tests/cases/match_ref_payload.br: a payload-binding `match`/`if let`
// over a field or a reused local borrows its subject (`ref_match_plan` in
// src/transpiler/emit_match.rs) instead of cloning it, and keeps the clone where the borrow
// would not compile. The end-to-end build/run is covered by `transpile_test!` and
// `interp_test!` (tests/transpile.rs, tests/run.rs).
//
//   cargo test --test match_ref_payload

use std::path::Path;
use std::process::Command;

#[test]
fn payload_binding_match_borrows_its_subject_when_safe() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let case_br = Path::new("tests/cases/match_ref_payload.br");
    let emit = Command::new(bin)
        .arg("build").arg(case_br)
        .arg("--emit-rust")
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke boring: {}", e));
    assert!(emit.status.success(), "boring build --emit-rust failed:\n{}", String::from_utf8_lossy(&emit.stderr));
    let generated = String::from_utf8_lossy(&emit.stdout).into_owned();
    let body_of = |fn_sig: &str, next_marker: &str| -> String {
        let start = generated.find(fn_sig)
            .unwrap_or_else(|| panic!("`{}` not found in generated source:\n{}", fn_sig, generated));
        let rest = &generated[start..];
        let end = rest.find(next_marker).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    let borrowed = [
        ("fn score", "fn point", &["match &self.node {", "&Node::Leaf(n) =>", "&Node::Pair(ref p, ref s) =>", "&Node::Many(ref xs) =>"][..]),
        ("fn point", "fn label", &["match &self.node {", "&Node::Pair(ref p, _) =>", "p.clone()"][..]),
        ("fn label", "fn items", &["if let &Node::Pair(_, ref s) = &self.node {", "s.clone()"][..]),
        ("fn items", "fn record", &["match &self.node {", "xs.clone()"][..]),
        ("fn record", "fn flip", &["match &self.node {"][..]),
        ("fn localUse", "fn main", &["match &n {", "if let &Node::Many(ref xs) = &n {"][..]),
    ];
    for (sig, next, needles) in borrowed {
        let body = body_of(sig, next);
        for n in needles {
            assert!(body.contains(n), "expected `{}` in `{}` — generated function:\n{}", n, sig, body);
        }
        assert!(!body.contains("self.node.clone()") && !body.contains("n.clone()"),
            "`{}` should borrow its subject, not clone it — generated function:\n{}", sig, body);
    }

    // Arms that reassign the field, call a mutating `self` method, or a `while let` body
    // reassigning its subject: the borrow would not compile, the clone stays.
    for (sig, next) in [("fn flip", "fn deep"), ("fn deep", "fn drain"), ("fn drain", "fn localUse")] {
        let body = body_of(sig, next);
        assert!(body.contains("self.node.clone()"),
            "`{}` must keep cloning its subject — generated function:\n{}", sig, body);
    }
}
