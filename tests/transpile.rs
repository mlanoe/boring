// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Transpiler consistency tests.
//
// Each test:
//   1. Runs `boring build <case>.br --mode <m> --threading <t> --output-dir <dir>`
//   2. Runs `cargo run` on the generated project
//   3. Compares stdout to the same `<case>.expected` used by the interpreter tests
//
// Run with:
//   cargo test --test transpile
//
// The first run compiles all generated Rust projects from scratch (slow).
// Subsequent runs reuse the cargo build cache (fast, < 2s per test).
//
// Every generated project's inner `cargo run`/`cargo build` is pointed at one shared
// build directory (see `shared_target_dir` below) to avoid duplicating tokio/serde's
// build output per fixture -- a per-test target dir once blew past 40GB on a full cold
// run and filled the disk outright. Every test's full emit-build-run sequence is
// serialized from inside this test binary itself (see `TRANSPILE_TEST_LOCK` below), so
// the default multi-threaded test runner is safe to use: only one test's generated
// project is ever being built/run at a time regardless of `--test-threads`. Passing
// `--test-threads=1` explicitly still works and behaves the same -- it's just no longer
// required for correctness. (Historical note: before `TRANSPILE_TEST_LOCK` existed,
// relying on cargo's own file locking to serialize the shared dir was observed to
// sometimes deadlock outright under real parallel load -- test processes parked at 0%
// CPU indefinitely, several stuck on "Blocking waiting for file lock on package cache"
// with no forward progress -- rather than just queue up slowly. A narrower fix that
// locked only the `cargo` step (leaving the `boring build` emit step unlocked/concurrent)
// avoided the deadlock but traded it for a *worse*, silent failure mode: two tests
// sharing the same generated package name (`main`, in project mode) would each report
// success but with the other's actual stdout, because nothing stopped one test's
// unlocked emit step from racing a different test's locked build+run. Locking the whole
// sequence removes that overlap window too.)

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

// Every generated fixture project used to get its own `target/` dir (each one pulling in
// tokio and/or serde as real dependencies, ~100-300MB apiece) -- across 400+ tests that
// blew past 40GB on a full cold run and once filled the disk outright. Point every inner
// `cargo run`/`cargo build` spawned by this suite at one shared build directory instead;
// different generated packages have distinct names so they coexist fine there, and cargo's
// own locking serializes concurrent builds against it. This must NOT be set on the *outer*
// `cargo test` process (only on these inner spawned commands) -- the outer cargo already
// holds a lock on its own target dir, so pointing both at the same path risks a deadlock.
fn shared_target_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("transpile-cases")
}

// Cargo's own locking on `shared_target_dir()` is supposed to just serialize concurrent
// builds against it (slower, but safe). Under real parallel load (the default multi-
// threaded `cargo test` runner spawning many of these inner `cargo build`/`cargo run`
// commands at once) that has been observed to deadlock outright instead: processes parked
// at 0% CPU indefinitely, several stuck on "Blocking waiting for file lock on package
// cache" with no forward progress, well past what a slow-but-serial build would ever take.
// Passing `--test-threads=1` (see the module doc above) avoids it by construction -- only
// ever one full test (emit + build + run) is in flight at a time -- but that depends on
// every invocation remembering the flag.
//
// Take the same property unconditionally, from inside the test binary itself, with an
// in-process mutex held across a *whole* test's emit-build-run sequence (not just the
// `cargo` step). Locking only the `cargo` step was tried first and is NOT enough: every
// generated project (in project mode especially) shares the same package name (`main`)
// in the same `CARGO_TARGET_DIR`, so letting one test's unlocked `boring build` emit step
// run concurrently with a *different* test's locked build+run was enough, on its own, to
// corrupt results -- two tests would each report running successfully but with the
// other's actual output (e.g. `ext_const_promotion` and `ext_enum_const_promotion`
// swapping stdout wholesale), reproducing consistently under `cargo test`'s default
// parallelism even with the `cargo`-step-only lock in place. Serializing the entire test
// body removes that overlap window entirely -- exactly as if every test ran under
// `--test-threads=1`, just automatic. This keeps the shared directory (and its disk
// savings) exactly as-is; it only removes the concurrency that triggers either failure
// mode.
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

// By default only two of the four configs run per case -- `strict+multi` and `managed+single`
// together cover each axis (mode, threading) at least once, and halve the number of generated
// cargo builds. Set `BORING_FULL_CONFIGS=1` (CI does) to run all four. A skipped config returns
// before taking `TRANSPILE_TEST_LOCK`, so it costs nothing.
fn config_enabled(mode_str: &str, threading_str: &str) -> bool {
    std::env::var_os("BORING_FULL_CONFIGS").is_some()
        || matches!((mode_str, threading_str), ("strict", "multi") | ("managed", "single"))
}

static TRANSPILE_TEST_LOCK: Mutex<()> = Mutex::new(());

fn run_transpile_case_with_config(name: &str, mode_str: &str, threading_str: &str) {
    if !config_enabled(mode_str, threading_str) {
        return;
    }
    // Held for this whole function -- see `TRANSPILE_TEST_LOCK`'s doc comment above for why
    // the `cargo` step alone isn't enough to lock.
    let _guard = TRANSPILE_TEST_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

    let bin = env!("CARGO_BIN_EXE_boring");
    let case_dir = Path::new("tests/cases");
    let br_file       = case_dir.join(format!("{}.br", name));
    let expected_file = case_dir.join(format!("{}.expected", name));
    let rust_dir_name = format!("{}_{}_{}_rust", name, mode_str, threading_str);
    let rust_dir      = case_dir.join(&rust_dir_name);
    let _cleanup      = RemoveOnDrop(rust_dir.clone());

    // ── Step 1: emit Rust ─────────────────────────────────────────────────────
    let emit = Command::new(bin)
        .arg("build").arg(&br_file)
        .arg("--mode").arg(mode_str)
        .arg("--threading").arg(threading_str)
        .arg("--output-dir").arg(&rust_dir)
        .output()
        .unwrap_or_else(|e| panic!("[{}@{}+{}] failed to invoke boring: {}", name, mode_str, threading_str, e));

    assert!(
        emit.status.success(),
        "[{}@{}+{}] boring build failed:\n{}",
        name, mode_str, threading_str,
        String::from_utf8_lossy(&emit.stderr)
    );

    // ── Step 2: cargo run ─────────────────────────────────────────────────────
    let run = Command::new("cargo")
        .args(["run", "--quiet", "--manifest-path"])
        .arg(rust_dir.join("Cargo.toml"))
        .env("CARGO_TERM_COLOR", "never")
        .env("CARGO_TARGET_DIR", shared_target_dir())
        // Throwaway fixture projects: incremental artifacts are pure disk cost (~3GB
        // across the suite) and never reused.
        .env("CARGO_INCREMENTAL", "0")
        .output()
        .unwrap_or_else(|e| panic!("[{}@{}+{}] failed to invoke cargo: {}", name, mode_str, threading_str, e));

    assert!(
        run.status.success(),
        "[{}@{}+{}] cargo run failed:\n--- stderr ---\n{}",
        name, mode_str, threading_str,
        String::from_utf8_lossy(&run.stderr)
    );

    // ── Step 3: compare output ────────────────────────────────────────────────
    let actual   = String::from_utf8_lossy(&run.stdout).replace("\r\n", "\n");
    let expected = std::fs::read_to_string(&expected_file)
        .unwrap_or_else(|_| panic!("[{}] missing expected file: {}", name, expected_file.display()))
        .replace("\r\n", "\n");

    assert_eq!(
        actual.trim_end(),
        expected.trim_end(),
        "[{}@{}+{}] output mismatch\n--- expected ---\n{}\n--- actual ---\n{}",
        name, mode_str, threading_str,
        expected.trim_end(),
        actual.trim_end()
    );
}

// Keep the old single-config runner for backwards compatibility during migration.
fn run_transpile_case(name: &str) {
    run_transpile_case_with_config(name, "strict", "multi");
}

macro_rules! transpile_test {
    ($name:ident) => {
        mod $name {
            use super::*;
            #[test]
            fn strict_multi()   { run_transpile_case_with_config(stringify!($name), "strict",  "multi"); }
            #[test]
            fn strict_single()  { run_transpile_case_with_config(stringify!($name), "strict",  "single"); }
            #[test]
            fn managed_multi()  { run_transpile_case_with_config(stringify!($name), "managed", "multi"); }
            #[test]
            fn managed_single() { run_transpile_case_with_config(stringify!($name), "managed", "single"); }
        }
    };
    // Variant for tests that should be ignored in single-thread mode (@singleton + --threading single is a permanent, intentional compile error).
    ($name:ident, ignore_single) => {
        mod $name {
            use super::*;
            #[test]
            fn strict_multi()   { run_transpile_case_with_config(stringify!($name), "strict",  "multi"); }
            #[test]
            #[ignore = "permanent: @singleton needs a Sync static, but --threading single makes 'actor Rc<RefCell<T>> (rejected at compile time by design; see dependency_injection.rs singleton_rejects_under_threading_single)"]
            fn strict_single()  { run_transpile_case_with_config(stringify!($name), "strict",  "single"); }
            #[test]
            fn managed_multi()  { run_transpile_case_with_config(stringify!($name), "managed", "multi"); }
            #[test]
            #[ignore = "permanent: @singleton needs a Sync static, but --threading single makes 'actor Rc<RefCell<T>> (rejected at compile time by design; see dependency_injection.rs singleton_rejects_under_threading_single)"]
            fn managed_single() { run_transpile_case_with_config(stringify!($name), "managed", "single"); }
        }
    };
    // Variant for tests that have both single-thread and managed mode issues.
    ($name:ident, ignore_single_managed) => {
        mod $name {
            use super::*;
            #[test]
            fn strict_multi()   { run_transpile_case_with_config(stringify!($name), "strict",  "multi"); }
            #[test]
            #[ignore = "single-thread mode has known issues with Rc/Arc mixing in weak refs"]
            fn strict_single()  { run_transpile_case_with_config(stringify!($name), "strict",  "single"); }
            #[test]
            #[ignore = "managed mode: method call on a top-level 'owned local emits `.get()/.inc()/.peek()` on Arc<Mutex<T>>/RefCell<T> (E0599), plus move/borrow and orphan-rule errors for operator/Hash impls on the wrapper; verified still failing 2026-11-06"]
            fn managed_multi()  { run_transpile_case_with_config(stringify!($name), "managed", "multi"); }
            #[test]
            #[ignore = "managed mode: method call on a top-level 'owned local emits `.get()/.inc()/.peek()` on Arc<Mutex<T>>/RefCell<T> (E0599), plus move/borrow and orphan-rule errors for operator/Hash impls on the wrapper; verified still failing 2026-11-06"]
            fn managed_single() { run_transpile_case_with_config(stringify!($name), "managed", "single"); }
        }
    };
    // Variant for tests that fail in both single-thread mode variants (strict_single and managed_single).
    ($name:ident, ignore_single_all) => {
        mod $name {
            use super::*;
            #[test]
            fn strict_multi()   { run_transpile_case_with_config(stringify!($name), "strict",  "multi"); }
            #[test]
            #[ignore = "single-thread mode not yet supported for this test"]
            fn strict_single()  { run_transpile_case_with_config(stringify!($name), "strict",  "single"); }
            #[test]
            fn managed_multi()  { run_transpile_case_with_config(stringify!($name), "managed", "multi"); }
            #[test]
            #[ignore = "single-thread mode not yet supported for this test"]
            fn managed_single() { run_transpile_case_with_config(stringify!($name), "managed", "single"); }
        }
    };
}

// Silence dead_code warning for the old helper (used via the macro).
#[allow(dead_code)]
fn _keep_run_transpile_case(name: &str) { run_transpile_case(name); }

// ── Project-mode cases (need a real external Cargo dependency) ─────────────────────────
//
// `run_transpile_case_with_config` above always runs `boring build <file.br> --output-dir
// <dir>` (single-file mode), which never reads a `boring.toml` -- only the no-file
// "project mode" path (`boring build` with the working directory set to a project
// containing one) merges a `[dependencies]` section into the generated Cargo.toml (see
// `main.rs`'s `build_project_with_config` vs. `emit_rust_to_dir`'s other call sites,
// which always pass `extra_deps: &[]`). A case that needs a real external crate --
// tests/cases/ext_const_promotion, exercising a top-level `let` whose initializer calls
// into an external/opaque type (tests/cases/fixtures/ext_geom stands in for something
// like `bevy`/`glam`) -- has to go through that path instead.
fn run_transpile_project_case(name: &str, mode_str: &str, threading_str: &str) {
    if !config_enabled(mode_str, threading_str) {
        return;
    }
    // Held for this whole function -- see `TRANSPILE_TEST_LOCK`'s doc comment above for why
    // the `cargo` step alone isn't enough to lock.
    let _guard = TRANSPILE_TEST_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

    let bin = env!("CARGO_BIN_EXE_boring");
    let project_dir = Path::new("tests/cases").join(name);
    let expected_file = Path::new("tests/cases").join(format!("{}.expected", name));

    // Mirrors `rust_dir_name_full` (src/main.rs) for `main = "src/main.br"` projects: the
    // generated Cargo project lands at `<project_dir>/src/main_rust[_managed][_single]`.
    let rust_dir_name = match (mode_str, threading_str) {
        ("strict",  "multi")  => "main_rust",
        ("strict",  "single") => "main_rust_single",
        ("managed", "multi")  => "main_rust_managed",
        ("managed", "single") => "main_rust_managed_single",
        _ => panic!("[{}] unknown mode/threading combo: {}+{}", name, mode_str, threading_str),
    };
    let rust_dir = project_dir.join("src").join(rust_dir_name);
    let _cleanup = RemoveOnDrop(rust_dir.clone());

    // ── Step 1: emit Rust (project mode: no file arg, cwd = the project dir) ───────────
    let emit = Command::new(bin)
        .arg("build")
        .arg("--mode").arg(mode_str)
        .arg("--threading").arg(threading_str)
        .current_dir(&project_dir)
        .output()
        .unwrap_or_else(|e| panic!("[{}@{}+{}] failed to invoke boring: {}", name, mode_str, threading_str, e));

    assert!(
        emit.status.success(),
        "[{}@{}+{}] boring build failed:\n{}",
        name, mode_str, threading_str,
        String::from_utf8_lossy(&emit.stderr)
    );

    // ── Step 2: cargo run ─────────────────────────────────────────────────────
    let run = Command::new("cargo")
        .args(["run", "--quiet", "--manifest-path"])
        .arg(rust_dir.join("Cargo.toml"))
        .env("CARGO_TERM_COLOR", "never")
        .env("CARGO_TARGET_DIR", shared_target_dir())
        // Throwaway fixture projects: incremental artifacts are pure disk cost (~3GB
        // across the suite) and never reused.
        .env("CARGO_INCREMENTAL", "0")
        .output()
        .unwrap_or_else(|e| panic!("[{}@{}+{}] failed to invoke cargo: {}", name, mode_str, threading_str, e));

    assert!(
        run.status.success(),
        "[{}@{}+{}] cargo run failed:\n--- stderr ---\n{}",
        name, mode_str, threading_str,
        String::from_utf8_lossy(&run.stderr)
    );

    // ── Step 3: compare output ────────────────────────────────────────────────
    let actual   = String::from_utf8_lossy(&run.stdout).replace("\r\n", "\n");
    let expected = std::fs::read_to_string(&expected_file)
        .unwrap_or_else(|_| panic!("[{}] missing expected file: {}", name, expected_file.display()))
        .replace("\r\n", "\n");

    assert_eq!(
        actual.trim_end(),
        expected.trim_end(),
        "[{}@{}+{}] output mismatch\n--- expected ---\n{}\n--- actual ---\n{}",
        name, mode_str, threading_str,
        expected.trim_end(),
        actual.trim_end()
    );
}

macro_rules! transpile_project_test {
    ($name:ident) => {
        mod $name {
            use super::*;
            #[test]
            fn strict_multi()   { run_transpile_project_case(stringify!($name), "strict",  "multi"); }
            #[test]
            fn strict_single()  { run_transpile_project_case(stringify!($name), "strict",  "single"); }
            #[test]
            fn managed_multi()  { run_transpile_project_case(stringify!($name), "managed", "multi"); }
            #[test]
            fn managed_single() { run_transpile_project_case(stringify!($name), "managed", "single"); }
        }
    };
}

// ── Tests ────────────────────────────────────────────────────────────────────
// One entry per interpreter test that has a .expected file.
// Error/rejection tests are excluded (they test compile-time checks, not output).

transpile_test!(basics);
transpile_test!(global_assign_rhs_reads_global);
transpile_test!(strings);
transpile_test!(control_flow);
transpile_test!(match_stmt);
transpile_test!(functions);
transpile_test!(closures);
transpile_test!(throwing_closures);
transpile_test!(method_vs_fn_throws);
transpile_test!(spawn_method_vs_fn_throws);
transpile_test!(spawn_throws_caught_at_handle);
transpile_test!(spawn_throws_join);
transpile_test!(spawn_throws_wait);
transpile_test!(spawn_throws_try_catch);
transpile_test!(error_builtin_display);
transpile_test!(spawn_throws_inline);
transpile_test!(fn_field_struct);
transpile_test!(structs);
transpile_test!(collections);
transpile_test!(error_handling);
transpile_test!(protocols);
transpile_test!(optionals);
transpile_test!(enums);
transpile_test!(for_scenarios);
transpile_test!(newtypes);
transpile_test!(guard);
transpile_test!(with_stmt);
transpile_test!(generics);
// `@api` is a Boring-side marker: it must never reach the generated Rust as an attribute.
transpile_test!(api_attribute);
// Return types written back from `return <expr>` (phase 1 of implicit generics).
transpile_test!(infer_return_types);
transpile_test!(infer_return_types_overloads);
// Untyped `def` parameters as fresh type parameters (phase 2 of implicit generics).
transpile_test!(implicit_generics_params);
// Untyped struct fields as implicit type parameters (phase 3 of implicit generics).
transpile_test!(implicit_generics_fields);
// An untyped field with a default value: the default types it unless the construction overrides it.
transpile_test!(implicit_generics_defaults);
transpile_test!(implicit_generics_calls);
transpile_test!(implicit_generics_view);
transpile_test!(implicit_generics_selfref);
// Untyped parameters against numeric literals (`n > 0`, `x + 1`), phase 4 step 1.
transpile_test!(implicit_generics_literals);
// `len()` on an untyped parameter, bounded by the prelude's BoringLen (phase 4 step 3).
transpile_test!(implicit_generics_methods);
transpile_test!(implicit_generics_struct_params);
transpile_test!(implicit_generics_written_args);
transpile_test!(implicit_generics_specialise);
transpile_test!(implicit_generics_specialise_fields);
transpile_test!(implicit_generics_specialise_slot);
transpile_test!(implicit_generics_specialise_methods);
transpile_test!(implicit_generics_specialise_mod);
transpile_test!(implicit_generics_specialise_ext);
transpile_test!(monomorphize_qualified_arg);
transpile_test!(monomorphize_qualified_infer);
transpile_test!(view_generic_multi);
transpile_test!(operators);
transpile_test!(macros);
transpile_test!(defer);
transpile_test!(do_block);
transpile_test!(tuples);
transpile_test!(format);
transpile_test!(loops);
transpile_test!(traits);

// docs/book.md's own "Type-level methods in traits" example -- a trait's `type
// def`/`type req` members weren't routed into `impl Trait for Struct {}`, only ever
// into the plain `impl Struct {}`, so `cargo build` failed with E0046 even though
// `boring build`'s own diagnostics stayed silent. This is the real `rustc`-build guard
// (tests/run.rs's registration of the same case is only the interpreter baseline it's
// pinned against). See tests/cases/trait_type_level_methods.br's own doc comment.
transpile_test!(trait_type_level_methods);

// docs/book.md's "Traits as types" (dynamic dispatch, `[Trait]`/bare-trait-param
// -> `Box<dyn Trait>`) -- was broken end-to-end for every case except a method's
// own return type when only one concrete type is ever returned: a `[Trait]` array
// literal's elements were never boxed (E0308), iterating it used `.iter().cloned()`
// (E0277: `Box<dyn Trait>` isn't `Clone`), a bare trait-typed parameter transpiled
// to invalid/wrong-dispatch Rust, and a trait-typed receiver's camelCase method
// calls got mangled to snake_case. This is the real `rustc`-build guard (tests/run.rs's
// registration of the same case is only the interpreter baseline it's pinned
// against, which already worked). See tests/cases/trait_dynamic_dispatch.br's own
// doc comment.
transpile_test!(trait_scenarios);
transpile_test!(self_scenarios);
transpile_test!(trait_scenarios_2);
transpile_test!(trait_scenarios_3);
transpile_test!(struct_scenarios);
transpile_test!(trait_scenarios_4);

// `do: ...` used as a value (`let x = do: ...`) whose body contains a `for`
// loop must evaluate to its tail expression, not silently degrade to `()`
// — see tests/cases/do_expr_value_for_loop.br's own doc comment. Found and
// fixed (`src/transpiler/emit_expr.rs`'s `ExprKind::Do` arm) while
// implementing the trailing array-block sugar below, which relies on this.
transpile_test!(misc_scenarios_2);

// Multi-statement closure body containing a `for` loop used to emit `/* complex stmt */`
// (loop silently dropped) — see tests/cases/closure_block_for_loop.br.
transpile_test!(closure_block_for_loop);
transpile_test!(fn_field_forwarded_to_ctor);
// Bare `Fn(args)` param must emit a unit return (was `-> Fn`, E0782) — tests/cases/fn_param_bare_type.br.
transpile_test!(fn_param_bare_type);

// Trailing array-block sugar (docs/book.md, "Trailing array-block sugar") —
// real `rustc`-build guard for both the flat (plain array-literal) and
// control-flow (imperative `Vec` builder + `.push()` boxing) desugarings.
// Deliberately callee = a free function, not a struct constructor: a struct
// with a `[Trait]`-typed field hits a *pre-existing*, unrelated transpiler
// gap (an unconditional `#[derive(Clone, PartialEq)]` that doesn't compile
// for `dyn Trait` — see tests/cases/array_block_flat_transpile.br's own doc
// comment and this crate's PR description for the filed follow-up). The
// other array_block_* cases (nested, if, labeled-args, the wrong-type
// negative test) are interpreter-only (tests/run.rs) — they exercise the
// same desugaring paths already covered here in real Rust, so a full 4-way
// rustc build per case would be redundant.
transpile_test!(array_block_flat_transpile);
transpile_test!(array_block_keyed_for);
transpile_test!(array_move_remove_indices);
transpile_test!(array_block_for_transpile);
transpile_test!(array_block_multiline_closure_arg_transpile);
transpile_test!(implicit_self_field_over_global);
transpile_test!(fn_field_bare_call);
transpile_test!(numeric);
transpile_test!(float_width_cross_eq);
transpile_test!(int_width_cross_assert_eq);
transpile_test!(assert_eq_string_literal);
transpile_test!(string_assign_alias_no_move);
transpile_test!(scalar_catch);
transpile_test!(modules);
// `use boring.collections` — the first-party stdlib mechanism (docs/cross-
// project-code-sharing-gap.md's stdlib work), backed by src/stdlib_embed.rs.
// See tests/cases/boring_stdlib_collections.br's own doc comment. Paired
// with tests/run.rs's registration above for the `boring run` side.
transpile_test!(boring_stdlib_collections);
transpile_test!(boring_stdlib_identity);
transpile_test!(boring_stdlib_ui);
transpile_test!(view_state_lowering);
transpile_test!(view_scenarios_2);
transpile_test!(view_state_array_methods);
transpile_test!(view_state_empty_set);
transpile_test!(view_state_set_dict_mutation);
transpile_test!(view_bind_env);
transpile_test!(view_state_string_split);
transpile_test!(view_scenarios);
transpile_test!(fn_scenarios_2);
transpile_test!(misc_scenarios_6);
transpile_test!(external_non_clone_collection);
transpile_test!(view_env_provide);
transpile_test!(actor_scenarios);
transpile_test!(actor_slot_double_read);
transpile_test!(view_env_only);
transpile_test!(view_env_closure_capture);
transpile_test!(view_env_shapes);
// Named cross-project dependency (docs/cross-project-code-sharing-gap.md's [deps]
// work): `use numlib.big_uint.*` resolves against tests/cases/fixtures/dep_numlib via
// tests/cases/cross_project_dep/boring.toml's own `[deps]` section. Project mode (its
// own boring.toml, not a flat tests/cases/<name>.br file) so a real `cargo run`
// exercises the generated Rust — same reason `ext_tuple_construct` needs project
// mode. Paired with tests/run.rs's `cross_project_dep` test for the `boring run` side.
transpile_project_test!(cross_project_dep);
// [deps]-based cross-project MONOMORPHIZATION: extends `cross_project_dep` above with a
// turbofish-triggered generic specialization (src/transpiler/monomorphize.rs) whose
// generic struct declaration (`Wrapper<T>`, with a `type let T` field depending on its
// own type param -- the same shape `monomorphize_cross_file_main`/`monomorphize_struct`
// exercise same-project) lives in a DEPENDENCY project
// (tests/cases/fixtures/dep_monomorphize) reached via
// tests/cases/cross_project_dep_monomorphize/boring.toml's own `[deps]` section, while
// the concrete turbofish call site lives in the CONSUMING project's src/main.br. Paired
// with tests/run.rs's `cross_project_dep_monomorphize` for the `boring run` side and
// tests/emit_rust_modules.rs's `emit_rust_includes_deps_cross_project_monomorphized_module`
// for the `--emit-rust` side.
transpile_project_test!(cross_project_dep_monomorphize);
transpile_test!(ownership);
transpile_test!(tasks);
transpile_test!(channels);
transpile_test!(streams);
transpile_test!(stream_methods);
transpile_test!(stream_throws_free);
transpile_test!(let_pattern);
transpile_test!(environment_builtin);
transpile_test!(result_compat);
transpile_test!(multi_catch);
transpile_test!(implicit_self);
transpile_test!(shadowing);
transpile_test!(sibling_branch_local_type);
transpile_test!(for_destructure);
transpile_test!(for_string_membership_early_exit);
transpile_test!(struct_spread);
transpile_test!(default_rest);
transpile_test!(tuple_string);
transpile_test!(tuple_methods);
transpile_test!(tuple_map);
transpile_test!(array_pop_remove);
transpile_test!(optional_pop_tail_call);
transpile_test!(discard_pop_statement);
transpile_test!(transpiler_coerce);
transpile_test!(external_method_vs_user_trait_name);
transpile_test!(string_len_chars);
// Merged scenarios (one cargo build instead of seven) -- generated from the individual
// string_*.br cases by tools/merge_cases.py; see that script's header.
transpile_test!(string_scenarios);
transpile_test!(mixed_modulo);
transpile_test!(range_unary);
transpile_test!(closure_colon);
transpile_test!(collections2);
transpile_test!(join_handle);
transpile_test!(join_returns_string);
transpile_test!(fn_scenarios_3);
transpile_test!(shared_trait_do_block_return);
transpile_test!(dict_scenarios);
transpile_test!(optional_scenarios_2);
transpile_test!(downcast_else_local);
transpile_test!(vec_contains_string_literal);
transpile_test!(overload_trait_vs_struct_loop_var);
transpile_test!(mut_scenarios_3);
transpile_test!(range_bound_through_lock);
transpile_test!(task_timeout);
transpile_test!(select);
transpile_test!(auto_ref_infer);
transpile_test!(qualifiers_actor);
// Regression: a camelCase user struct method on an 'actor/'guard local var must
// keep its real name in the generated Rust, not get rewritten by map_method's
// builtin fallback -- see tests/cases/actor_guard_camel_case_method.br's own
// doc comment and try_emit_mutex_method/try_emit_rwlock_method's fix.
transpile_test!(actor_guard_camel_case_method);
transpile_test!(qualified_scenarios);
transpile_test!(assert_eq_call_field_length);
transpile_test!(pipe);
transpile_test!(inline_match);
transpile_test!(supertraits);
transpile_test!(type_cast);
transpile_test!(int_literal_overflow_cast);
transpile_test!(array_index_as_cast);
transpile_test!(index_cast_expr);
transpile_test!(builtin_error_enum);
transpile_test!(typed_catch_match_error);
// A type-level method's (`type def`/`type req`/`type set`) `throws` was previously
// ignored entirely by `emit_type_method` (src/transpiler/emit_struct.rs) -- no
// `Result<T, E>` wrapping, so `throw` fell through to a bare `panic!(...)` under
// `boring build` even though `boring run` (the interpreter) already handled it
// correctly. Untyped `throws:` and typed `throws Type:` both exercised: typed_throws
// additionally needs its thrown enum registered as a typed error (Display/BoringVal
// impls) the same way a regular throwing function's typed throws_ty already is.
transpile_test!(type_def_typed_throws);
transpile_test!(type_method_throws_untyped);
// An untyped `let x = "literal"` local (no `let string x = ...` annotation) was left as
// a raw `&'static str` instead of Boring's normal `Arc<str>`/`Rc<str>` `string`
// representation -- fine at the `let` site itself (a literal has `'static` lifetime),
// but a mismatch (`expected Arc<str>, found &str`) once passed to a `type def` static
// method's `string` parameter. Fixed in `compute_let_ty_and_value`
// (src/transpiler/emit_let.rs) by promoting the local at declaration regardless of
// mutability, matching what an explicit `string` annotation already produced.
transpile_test!(misc_scenarios_5);
// An enum's
// `type_methods` were silently dropped from codegen entirely -- `enum Foo { A(isize) }`
// with no `impl Foo { fn make() ... }` block, even though the call site (`Foo::make()`)
// was still emitted. Fixed in `emit_enum` (src/transpiler/emit_struct.rs), reusing the
// same `emit_type_method` helper the struct side already used. `enum_type_def` is the
// exact untyped repro from the doc; `enum_type_def_throws` additionally covers a typed
// `throws Type:` clause on an enum type method, mirroring `type_def_typed_throws` (item 4).
transpile_test!(enum_type_def);
transpile_test!(enum_type_def_throws);
// Type-level reflection on enums: `introspect().methods` lists `type def`/`type req`
// (shared with run/itest) and `Method.call` invokes one (build only, needs `FieldValue`).
transpile_test!(enum_type_methods_introspect);
transpile_test!(enum_type_methods_call);
transpile_test!(match_inline_guard_alt);
// `Field.set` on a struct's `type var` via reflection (build: `FieldValue`; run twin below in run.rs).
transpile_test!(type_var_introspect_set);
// `Type<Args>.method(...)`: explicit type arguments on a type-level call (struct and enum).
transpile_test!(generic_type_method_call);
transpile_test!(ref_identity);
transpile_test!(int_float_literal_compare);
transpile_test!(float32_math_builtins);
transpile_test!(float_math_builtins_width_all);
transpile_test!(pow_method_float_width);
transpile_test!(pow_method_int_unaffected);
transpile_test!(pow_method_int_exponent_var);
transpile_test!(float32_struct_method_math);
// Same gap as float32_struct_method_math above, but for a plain `let`-bound local
// variable computed from an unannotated arithmetic expression, in an ordinary
// (non-method) function — see tests/cases/float32_local_var_math.br's doc comment.
transpile_test!(float32_local_var_math);
transpile_test!(float16_array_literal_width_and_cast);
transpile_test!(fixed_point_basic);
transpile_test!(fixed_point_globals);
transpile_test!(fixed_point_tuples);
transpile_test!(fixed_point_collections);
transpile_test!(typed_tuple_idents);
transpile_test!(fixed_point_struct_fn);
transpile_test!(fixed_point_members);
transpile_test!(fixed_point_policies);
transpile_test!(fixed_point_wide);
transpile_test!(fixed_point_math);
transpile_test!(float32_array_literal_width_and_cast);
transpile_test!(float64_array_literal_width_and_cast);
transpile_test!(optional_interp_numeric);
// Top-level `let` constants referenced from a free function, a struct method, AND an
// enum method — regression test for the transpiler silently dropping the `const`
// declaration for a module-scope `let` whenever nothing but a function/method body
// referenced it (the reference compiled fine under `boring run`, since the tree-walk
// interpreter tracks globals directly, but `boring build`'s emitted Rust failed with
// E0425 "cannot find value" -- this case's real value is the `cargo run` compile this
// harness performs, not just the interpreter comparison `tests/run.rs` also runs here).
transpile_test!(top_level_const);
// `.pointee` — explicit dereference for opaque/external Rust types (Deref/DerefMut),
// e.g. Bevy's `Single<T>`/`Mut<T>`. Real `Box<T>` stands in for the foreign type here
// so this stays a self-contained transpile+cargo-build case (no extra Cargo
// dependency) — transpiler-only by nature (the interpreter has no runtime concept of
// an external Rust value to deref), so this is NOT in tests/run.rs.
transpile_test!(pointee);
// `pub let` at module scope must emit `pub const` (private `let` stays a private
// `const`) -- this single-crate run only proves the generated code still compiles
// and runs correctly for both; it can't observe cross-module visibility on its own,
// since the generated project is a single binary crate with no sibling module
// importing it. `pub_module_const.rs` is the test that actually exercises that
// (a hand-written sibling file in a real two-file crate, built with `cargo build`).
transpile_test!(pub_top_level_const);
// Same caveat as `pub_top_level_const` above -- this single-crate run only proves
// `pub let SCOREBOARD_FONT_SIZE`/`SCOREBOARD_TEXT_PADDING` (zero in-file consumers,
// the actual bug-report shape) still compile and run inside their own crate. It
// can't observe promotion-vs-not on its own, since nothing in this file needs to
// see them either way -- that's exactly `pub_module_const.rs`'s
// `pub_let_with_no_in_file_consumer_is_visible_across_modules` test's job: a real
// two-file crate where a hand-written sibling module reads the constant, which
// only compiles if it was promoted to a real `pub const` despite never being
// referenced anywhere in the `.br` file itself.
transpile_test!(pub_top_level_const_unused);
// A bare, untyped top-level int constant (`let LIMIT = 5`) must transpile to `isize`
// (matching `int`'s own mapping and how a `let`-bound local already behaves), not
// `i64` -- comparing it against an ordinary `int`-typed value used to fail real
// `cargo build` with a type mismatch even though `boring build` reported success.
// See `tests/cases/untyped_top_level_int_const.br`'s header comment for the full bug.
transpile_test!(untyped_top_level_int_const);
// `pub let`/used-elsewhere `let` STRING constants (`top_level_let_is_string_literal`,
// src/transpiler/mod.rs) -- the scalar cases above never exercised this path at all, since
// `top_level_let_is_const_safe` never matches a string. Unlike `pub_top_level_const_unused`
// (zero in-file consumers, needs `pub_module_const.rs`'s cross-module `cargo build` to prove
// anything), every constant here IS read from another function in the same file
// (`is_add`/`is_sub`/`reveal_private`), so this single-crate `cargo run` already proves
// promotion on its own: an un-promoted string `let` stays a `fn main()` local, and
// `block_opcode_is(opcode, OP_ADD)` (etc.) would fail to compile with E0425 "cannot find
// value" rather than silently producing a wrong runtime value. Also covers the explicit-
// type-annotation sibling (`pub let string OP_SUB = ...`) and confirms a private-but-
// used `let` (`PRIVATE_USED`) promotes too, not just `pub` ones -- run across all four
// mode/threading combinations catches both the `Sync`-required-for-`static` `Arc<str>`-
// vs-`Rc<str>` mismatch under `--threading single` (see `emit_expr_owned`'s
// `global_string_const_names` arm, src/transpiler/emit_top.rs) and the invalid-syntax
// failure the bug report was originally about.
transpile_test!(pub_top_level_string_const);
// A top-level `let` whose initializer calls into an external/opaque type -- one hand-
// verified as a `const fn` (`Duration.from_secs`/`from_millis`, see
// `Transpiler::KNOWN_EXTERNAL_CONST_FNS`) -- promotes as a plain `const`, same as a
// scalar literal. Companion to `ext_const_promotion` below, which covers the `static`
// fallback for a constructor NOT on that list.
transpile_test!(const_promotion_known_fn);
// A struct field literally named `count` used to be hijacked by the
// `.length`/`.count` -> `.len() as isize` collection-length builtin in BOTH
// `emit_expr_field` and its owned-context twin `emit_expr_owned` (their
// `is_user_field` guard resolved the receiver's struct type only for the
// literal `self` receiver, so a function parameter, a local `let`, and a
// field-of-field chain all fell through to the builtin) -- `Thing` here has
// no `.len()` method at all, so this used to fail to compile outright; this
// case's real value is exactly that real `cargo run` compile, same rationale
// as `top_level_const` above.
transpile_test!(field_scenarios);
// String-interpolating a struct field whose type is an array (`[int]`,
// `[string]`, and one level of field chaining) emitted a bare
// `println!("{}", p.scores)` on a `Vec<isize>`/`Vec<Rc<str>>` field -- these
// have no `Display` impl, so it failed to compile (E0277) even though the
// exact same array in a local variable was already wrapped in the
// transpiler's `BoringFmt` shim. This case's real value is the `cargo run`
// compile, same rationale as `struct_count_field` above.
// `.add()`/`.contains()`/`.remove()` on a `{T}` (Set) struct field: the
// transpiler's set-method remapping (`add` -> `HashSet::insert`, etc.) only
// recognized a bare local variable tracked in `set_vars`, never a struct
// field of Set type -- neither the bare-field-name form used inside the
// struct's own methods (`seen.add(x)`) nor the external field-chain form
// (`f.seen.contains(...)`). Both fell through to the generic method-name
// fallback and emitted `.add(...)`/`.remove(...)` verbatim, which doesn't
// exist on `HashSet` -- fails to compile (E0599), only caught by `cargo run`
// (this test), not `boring run`. See tests/cases/struct_set_field_methods.br's
// own doc comment and expr_is_set in src/transpiler/emit_methods.rs.
transpile_test!(struct_set_field_methods);
// Calling a user struct's own `remove(...)` method from *outside* the
// struct (`instance.remove(key)`) -- the call-site "remove" dispatch only
// checked for a HashMap/HashSet `self_type` or a tracked set/dict-var
// receiver, never `is_user_struct_receiver`, so a struct's own `remove`
// method got the Vec-style negative-index-wrapping treatment applied to its
// (non-index) argument -- fails to compile (E0605/E0308), only caught by
// `cargo run` (this test), not `boring run`. See
// tests/cases/struct_custom_remove_call_site.br's own doc comment and the
// `remove` branch in src/transpiler/emit_methods.rs.
transpile_test!(struct_custom_remove_call_site);
// A `T?`-returning method (or `let T?` binding) whose value is a bare
// dict-index (`table[key]`, no `else` fallback) mis-transpiled to broken
// Rust: `expr_is_declared_optional` had no case for `ExprKind::Index`, so
// the tail-return/`return`/`let` "already Option-shaped, don't re-wrap in
// Some(...)" checks all missed it, and separately `emit_expr_index`'s bare
// dict-access branch only recognized a tracked local `dict_vars` entry, not
// an implicit self dict-field accessed by bare name -- so it fell through
// to Vec-style `[(key) as usize]` indexing. Combined:
// `req string? get_it(string key): table[key]` emitted
// `Some(self.table[(key) as usize].clone())` (E0605/E0308), only caught by
// `cargo run` (this test), not `boring run`. See
// tests/cases/dict_index_optional_return.br's own doc comment,
// `expr_is_declared_optional` in src/transpiler/emit_methods.rs, and the new
// `want_raw_dict_get` flag threaded through emit_stmt.rs/emit_flow.rs/
// emit_let.rs/emit_expr.rs.
transpile_test!(dict_index_optional_return);
// `if let bound = dict[key]:` with NO `else` clause, where the dict-index
// expression is written directly as the `if let` scrutinee -- not routed
// through a `T?`-declared local or a `T?`-returning method first (unlike
// dict_index_optional_return.br above), and the enclosing method/function's
// own return type is NOT itself Optional. `emit_cond_clauses`
// (src/transpiler/emit_match.rs) always wraps its scrutinee in a `Some(...)`
// pattern but never set the `want_raw_dict_get` flag before emitting it, so
// `emit_expr_index`'s dict-access branch fell through to its default
// panic-on-missing-key `.get(key).cloned().expect("dict key not found")`
// suffix -- which already unwraps `Option<V>` to `V` before this function
// wraps it in `Some(...)`. That produced `if let Some(found) =
// by_name.get(&*key).cloned().expect("dict key not found") { ... }`: doesn't
// type-check (`Some(_)` can't match a bare non-Option value), and even
// setting that aside, `.expect()` panics on a missing key instead of falling
// through past the `if let` -- defeating the entire point of using `if let`
// over a plain `let` here. See tests/cases/if_let_dict_index_no_else.br's own
// doc comment.
transpile_test!(if_let_dict_index_no_else);
transpile_test!(if_let_expression);
transpile_test!(dict_index_nil_context);
// Dict `[key]` indexing (read via `else`, write via `=`) with a non-integer
// (string) key always cast the key `as usize` -- invalid for `Arc<str>` --
// whenever the dict-typed receiver wasn't recognized as a dict: `dict_vars`
// was only ever populated from local `let`/`var` declarations, never from
// function parameters, and the struct-field Dict check matched `Type::Dict(..)`
// directly, missing every `mut`/`var mut` dict field (wrapped in `Type::Mut(..)`
// at parse time). A second, separate bug dropped the `self.` prefix entirely
// on `table[id] = v` when `table` was an implicit-self struct field (the
// assignment-target codegen path never checked `self_type`/`struct_fields`
// the way the read path already did) -- neither compiles as real Rust, which
// only `cargo run` (this test), not `boring run`, catches. See tests/cases/
// dict_string_key_index.br's own doc comment.
// `local_var.dict_field[key]` read through a struct-typed local OTHER than
// `self` -- a `for`-loop-bound value here, the shape that actually surfaced
// this downstream (scratch-boring's `check_touching_object_hats`). The
// dict-index-through-a-struct-field branch in `emit_expr_index`
// (src/transpiler/emit_expr.rs) only ever resolved the field's struct type
// for the literal receiver `self`; any other local fell through to the
// generic Vec-style `(key) as usize` numeric-index codegen, invalid against
// a `HashMap<Arc<str>, _>` key (E0308/E0605). Fixed by delegating to
// `expr_is_dict` (src/transpiler/emit_methods.rs), which already resolves a
// non-self local's struct type generically via `var_struct_types`/
// `var_struct_type`. See tests/cases/dict_field_via_non_self_local.br's own
// doc comment.
transpile_test!(dict_field_via_non_self_local);

// A top-level (main-body) call site passing a struct-typed local (a struct-
// element array here) whose bare NAME collides with some other already-
// emitted function's own auto-ref-inferred `Borrow`/`BorrowMut` parameter
// silently dropped the required `&`/`&mut` at the call site (E0308) --
// `Transpiler::inferred_qualifiers` (keyed by bare variable name) is never
// reset for the synthesized top-level `main()`, unlike every real function
// body (which reruns `infer_qualifiers`, clearing it, via `emit_body`).
// Found while writing `dict_field_via_non_self_local` just above, which
// exercises the same top-level call shape. See tests/cases/
// top_level_call_inferred_qualifier_leak.br's own doc comment.
transpile_test!(top_level_call_inferred_qualifier_leak);
// A `var StructType` parameter (docs/CLAUDE.md: "passes `&mut T`; changes are
// visible at the call site") actually cloned the argument before taking the
// `&mut` reference -- `&mut v.clone()` borrows a throwaway temporary, so the
// callee's mutation never reached the real caller variable. Only reachable
// via a real compile+run (the interpreter's object model has no such
// clone-before-mutate step to get wrong). See tests/cases/
// var_struct_param_mutation.br's own doc comment.
// A user-declared method/field whose name collides with a builtin Rust Iterator/Vec
// adapter (`position`, `count`) must dispatch to the user's own declaration, on both
// a struct AND an enum -- see the file's own doc comment for the full writeup of the
// bug this guards against (an enum receiver was invisible to the "is this a real user
// type" check, so `map_method`/`map_field` fired unconditionally regardless of what the
// enum actually declared).
transpile_test!(builtin_name_user_members);
transpile_test!(implicit_self_length_nontail);
transpile_test!(narrowing_cast_if_let);
// A `string`-typed STRUCT FIELD (not a bare local/parameter) cast to a fixed-width
// integer inside `guard let`/`if let` used to be misclassified as a numeric narrowing
// cast (wrongly emitting `isize::try_from(t.field.clone())`, which doesn't compile --
// `TryFrom<Arc<str>>`/`Rc<str>` isn't implemented for `isize`) instead of the correct
// string-parse codegen. See the file's own doc comment for the full writeup.
transpile_test!(guard_let_cast_struct_field);
// `'guard` / `'actor` (and `'task`) enum payloads bound in a pattern are lock locals.
transpile_test!(guard_enum_payload_binding);
transpile_test!(guard_task_enum_payload_binding);
transpile_test!(misc_scenarios_11);
// `try`/`try?` used to only be recognized as a prefix inside `parse_else_expr`,
// one precedence level above where `guard let x = EXPR`/`if let x = EXPR`
// clauses parse their RHS (`parse_or`) -- so a bare (unparenthesized)
// `guard let x = try? foo() else ...` was a parse error. See
// tests/cases/try_prefix_in_cond_clause_noparen.br's own doc comment.
transpile_test!(try_prefix_in_cond_clause_noparen);
// Vec::first()/last() and HashMap::get(k) return Option<&T> in Rust; Boring's
// first()/last()/get() are documented (book.md) as owned `T?`. This is the real
// value of this case: `cargo run` on the emitted Rust only compiles if `.cloned()`
// was inserted AND the already-Option-shaped result wasn't double-wrapped in
// Some(...) (which fails to type-check against `Option<isize>`).
transpile_test!(option_owned_methods);
// Regression test: a cast whose operand is *exactly* a bare struct-field or
// list-index access (nothing else wrapping it) used to transpile as a
// string-parse (`.trim().parse::<T>()`) instead of a numeric `as T` cast,
// even when the field/element type is statically known to be numeric —
// `error[E0599]: no method named 'trim' found for type 'f32'` and friends.
// `(expr * struct.field) as T` already worked; only the bare form was broken.
// Explicit `T&` parameters used to hide the pointee struct from nested
// field/index/method-result type resolution, making numeric casts emit string
// parsing (`f32.trim().parse()`). Covers immutable/mutable/rebindable borrows
// and an explicitly borrowed local alias.
// Regression: `ord(c) < 32` / `ord(c) << 1` — see tests/cases/cast_lhs_of_lt.br.
transpile_test!(cast_scenarios);
// Regression: `(if cond: a else: b) as T`, where every branch is an ordinary
// numeric expression — the if/else's own branches weren't recognized by any
// of emit_expr_cast's numeric-source checks, so the cast fell through to the
// string-parse fallback (`.trim().parse::<T>()`) — `error[E0599]: no method
// named 'trim' found for type 'isize'` and friends. See
// tests/cases/if_else_cast_numeric.br's own doc comment for the full repro.
transpile_test!(if_else_cast_numeric);
transpile_test!(nested_numeric_cast);
transpile_test!(unresolved_field_cast_numeric);
// `(s.length as float)` numeric cast, `parseFloat`/`parseInt` on field/param strings, string-literal
// promotion in `assert_eq`/`join` — see tests/cases/string_len_cast_parse_field.br.
// Note: nil_assign (type inference for nil variables), pattern_some (Some/None on non-Option),
// and closure_break (break inside closure) are interpreter-only tests — not added here.

// Three related bugs, all only reachable with a genuinely external (non-Boring) type --
// see tests/cases/ext_const_promotion/src/main.br's own doc comment for the full
// writeup, and tests/cases/fixtures/ext_geom for the stand-in external crate:
//   1. A top-level `let` calling into an external type's (non-const-fn) constructor used
//      to stay a `fn main()` local instead of being promoted to module scope, dropped
//      out of scope for every other function that referenced it (E0425 in real Rust,
//      even though `boring run`'s interpreter resolved it fine).
//   2. Field access on such a promoted value (`PADDLE_SIZE.x`) used to mis-emit as a
//      type-level path lookup (`PADDLE_SIZE::x`) instead of a real field access.
//   3. Using such a promoted value at a struct-literal field VALUE position
//      (`Sprite(color = PADDLE_COLOR)`) -- unlike a `.field` read or method-call
//      receiver, this needs the exact type `T`, not `LazyLock<T>` (Rust never
//      auto-derefs an owned value there). Covers both the fix (a hand-verified
//      `const fn` call promotes straight to `const`, already exactly `T`) and the
//      documented escape valve for a call that stays `static ... LazyLock<T>`
//      (explicit `.pointee`).
// Needs project mode (a real `boring.toml` + `[dependencies]`), not the single-file
// `run_transpile_case_with_config` every other case above uses — see
// `run_transpile_project_case`'s doc for why.
transpile_project_test!(ext_const_promotion);

// Companion to `ext_const_promotion` just above, covering a different initializer
// shape into the same const-promotion decision: a top-level `let` calling into an
// external *enum's* tuple variant via the dot-shorthand (`FontSize.Px(33.0)`) rather
// than an external struct's associated function (`Color.srgb(...)`). Boring parses
// both shapes identically (`MethodCall(Var(Type), method, args)`), but the const-vs-
// static decision used to only recognize the hand-verified-const-fn allowlist
// (`Transpiler::KNOWN_EXTERNAL_CONST_FNS`), so an enum tuple-variant construction
// always fell back to `static ... LazyLock<T>` -- valid Rust at a `.field` read, but a
// real `cargo build` E0308 at a struct-literal field-VALUE position (the position
// `ext_enum_const_promotion/src/main.br`'s `make_label` actually exercises), same
// failure mode as `ext_const_promotion`'s `PADDLE_COLOR`/`PADDLE_SIZE` before their own
// fix. See `Transpiler::is_external_enum_variant_construction` (src/transpiler/mod.rs)
// for the fix -- unlike `KNOWN_EXTERNAL_CONST_FNS`, this needs no allowlist at all,
// since constructing an enum variant is unconditionally const-evaluable in Rust
// regardless of which enum/variant. Needs project mode for the same reason as
// `ext_const_promotion` (a real `[dependencies]` path crate).
transpile_project_test!(ext_enum_const_promotion);

// Bare `Type(args)` construction of a genuinely external/opaque tuple struct with no
// inherent `new()` (e.g. bevy's `Mesh2d`/`MeshMaterial2d`) used to unconditionally
// rewrite to `Type::new(args)`, which doesn't compile (E0599) -- see tests/cases/
// ext_tuple_construct/src/main.br's own doc comment, tests/cases/fixtures/ext_tuple for
// the stand-in external crate, and `Transpiler::KNOWN_EXTERNAL_TUPLE_STRUCTS`'s doc in
// src/transpiler/mod.rs for the fix. Needs project mode for the same reason as
// `ext_const_promotion` just above (a real `[dependencies]` path crate).
transpile_project_test!(ext_tuple_construct);

// task_791a91d0: the field-resolution guard `struct_count_field` added (a real struct
// field named `count`/`length` must win over the `.len() as isize` builtin) only
// resolved the receiver's struct type for a *plain* `Named` parameter -- a Bevy system
// parameter declared through the `Res<T>`/`ResMut<T>` deref-transparent wrapper (the
// realistic, common shape for a Bevy resource read) still fell through to the builtin
// on the same field name. See tests/cases/ext_res_field/src/main.br's own doc comment,
// tests/cases/fixtures/ext_res for the stand-in `Res`/`ResMut` crate, and
// `TRANSPARENT_WRAPPER_GENERICS`'s doc in src/transpiler/emit_methods.rs for the fix.
// Needs project mode for the same reason as `ext_const_promotion` above (a real
// `[dependencies]` path crate) -- and specifically a real `cargo run`, not just
// `boring run`: the interpreter resolves field access dynamically and never hits this
// codegen-only bug.
transpile_project_test!(ext_res_field);

// Follow-up to `ext_res_field` above and to `struct_custom_remove_call_site` (ff7d29b):
// that fix's `is_user_struct_receiver` guard (`expr_receiver_is_known_user_type` in
// src/transpiler/emit_methods.rs) still resolved a `Var` receiver's type from
// `var_struct_types`/`var_types` alone -- unlike `resolve_expr_struct_type`, it never saw
// through a `Res<T>`/`ResMut<T>` system-param wrapper (`TRANSPARENT_WRAPPER_GENERICS`), so
// a struct's own `remove(...)` method called on a `ResMut<T>`-wrapped receiver (the
// realistic Bevy-system shape) still mis-transpiled as the builtin Vec/HashMap `.remove`.
// See tests/cases/ext_res_remove/src/main.br's own doc comment. Needs project mode/a real
// `cargo run` for the same reason as `ext_res_field`.
transpile_project_test!(ext_res_remove);

// `res.dict_field[k] = v` through a `ResMut<T>` wrapper must `insert`, not `get_mut().expect(..)`
// (panicked on a first-time key). See tests/cases/ext_res_dict_insert/src/main.br.
transpile_project_test!(ext_res_dict_insert);

// `TextColor` specifically (bevy::prelude::TextColor, bevy_text 0.19) -- the concrete
// case that motivated auditing/extending `Transpiler::KNOWN_EXTERNAL_TUPLE_STRUCTS`
// beyond `Mesh2d`/`MeshMaterial2d` above; see tests/cases/text_color_construct/src/
// main.br's own doc comment. Reuses the `ext_tuple` fixture crate (extended with a
// stand-in `TextColor`), same reason as `ext_tuple_construct`.
transpile_project_test!(text_color_construct);

// `ClearColor` specifically (bevy::prelude::ClearColor, bevy_camera 0.19) -- found
// migrating `breakout-boring/src/lib.rs`'s `BACKGROUND_COLOR` constant to a genuine
// Boring `Startup` system; third instance of the same `KNOWN_EXTERNAL_TUPLE_STRUCTS`
// gap after `Mesh2d`/`MeshMaterial2d` and `TextColor` above. See tests/cases/
// clear_color_construct/src/main.br's own doc comment. Reuses the `ext_tuple` fixture
// crate (extended with a stand-in `ClearColor`), same reason as `ext_tuple_construct`.
transpile_project_test!(clear_color_construct);

// `boring.toml [external_fns]`'s built-in `KNOWN_EXTERNAL_FN_BORROWS` supplement
// (src/transpiler/mod.rs) -- `std::mem::swap`/`replace`/`take` argument-borrow
// whitelisting, plus the `expr_is_path_receiver` fix for `mem.take(t)` being
// misidentified as the generic Vec/Iterator `.take(n)` adapter. See tests/cases/
// mem_borrow_builtins.br's own doc comment. Zero external Cargo dependency (std::mem
// only), so single-file mode is enough -- no boring.toml/[external_fns] needed here,
// since this exercises the compiler's *built-in* table, not a project-declared one.
transpile_test!(misc_scenarios_10);

// A mutable array binding passed to a `std::io::Read`-family method (`sock.read(buf)`) is
// lent as `&mut` instead of moved, and a non-`Clone` std type (`TcpStream`) passed by value
// to a Boring function is moved instead of auto-`.clone()`d. See tests/cases/
// external_read_buffer.br's own doc comment. Loopback TCP only.

// A `var` (rebindable out-parameter) param on a Boring-declared struct *method* is lent as
// `&mut <place>` at the call site (was a by-value `.clone()`: E0308 / lost mutation). See
// tests/cases/method_var_param.br's own doc comment.
transpile_test!(method_var_param);

// A `mut [T]`/`mut {K=V}`/`mut {T}` param lends the caller's content as `&mut` (free function
// and struct method alike; was a by-value clone / move, the callee's writes lost). See
// tests/cases/mut_collection_param.br's own doc comment; the interpreter side is the same
// case in tests/run.rs.
transpile_test!(mut_collection_param);

// A `mut` user-struct param lends the caller's value as `&mut` too: a free function's
// (field write / compound assign / `def` call on it, incl. a one-uppercase-letter struct name)
// and a struct method's (incl. a bare struct field as the argument, a forwarded lent param,
// a trait method's implementer) -- was a by-value clone, the callee's writes lost. See
// tests/cases/mut_struct_param.br's own doc comment; the interpreter side is the same case in
// tests/run.rs.
transpile_test!(mut_scenarios);

// The same `mut` struct / `mut [T]` lending when the receiver's type is only reachable through
// declarations: indexed `[T]`/`[mut T]`/`[Trait]`/dict elements, loop variables, call and method-call
// results, closure parameters (typed or taken from the collection), a trait-bounded generic `T`,
// `'actor`/`'shared` receivers -- was a by-value argument against the `&mut T` signature (E0308). See
// tests/cases/mut_param_unresolved_receiver.br's own doc comment; the interpreter side is the same case
// in tests/run.rs.

// A `mut` parameter of an associated function (`type def`/`type req`) is lent as `&mut` too:
// the signature is `&mut T`, the `Type.f(x)` call site lends `&mut place`. Interpreter side:
// the same case in tests/run.rs.
transpile_test!(mut_param_type_method);

// Storing a lent `mut` param in a member needs an explicit `.clone()` (the bare form is a checker
// error, tests/cases/error_mut_param_store.br); the copy is independent in both backends.
transpile_test!(mut_param_store_clone);
// A plain value stored into a `'actor` member (implicit-self `kept = p`) is wrapped and independent.
transpile_test!(mut_param_store_actor);
// A `mut` param stored by bare name into a `T'actor` member is inferred `'actor`: the caller's variable
// (promoted to `'actor`) and the member are one object, and a non-stored `mut` param still lends `&mut`.
transpile_test!(mut_param_store_actor_infer);
// Same inference for `obj.field = p` when `obj`'s struct type is known (self field, typed param/local).
transpile_test!(mut_param_store_actor_infer_obj);
// ... and for a push/index store into a `[T'actor]` / `{K = T'actor}` member (the caller's handle).
transpile_test!(mut_param_store_actor_infer_elems);
transpile_test!(qualified_member_store);
// Managed mode: a `T'owned` member is an `Arc<Mutex<T>>`/`RefCell<T>`, read and written through its guard.
transpile_test!(managed_owned_member_read);
transpile_test!(managed_owned_member_call);
transpile_test!(actor_collection_element_access);
transpile_test!(managed_owned_param_push);
transpile_test!(mut_elem_alias);
transpile_test!(mut_elem_alias_script);
transpile_test!(mut_elem_local_bind_not_alias);
// A struct is a set element / dict key: auto-derived `Eq + Hash` when every field is hashable.
transpile_test!(struct_set_dict_key);
transpile_test!(struct_transient_hash);
transpile_test!(struct_value_eq);
// Non-unit enums too (`{Shape}`, `{Shape = V}`, a struct field of enum type).
transpile_test!(enum_set_dict_key);
transpile_test!(empty_set_default_struct_elem);
// Bare read-only struct/enum/collection params of non-trait methods are lent as `&T` like free
// functions' (trait methods, shared names and stored params stay by value); also across files.
transpile_test!(method_param_borrow);
transpile_test!(method_param_borrow_xfile_main);
transpile_test!(method_param_borrow_def);

// A `mut` argument lent to a method of a different receiver (`self.a.bump(self.inner)`, `x.bump(y)`)
// is valid Rust and must keep compiling, as must the documented fix for lending a field to a method
// of its own struct (copy into a local, call, assign back). Rejected counterparts:
// tests/lend_own_field_build_fails.rs.
transpile_test!(lend_disjoint_receiver_ok);

// A bare-`mut` local collection initialised from another variable (`mut {K=V} x = env`) is
// tracked as a dict/array/set like the `var` form -- `Type::Mut(..)` wrapper looked through in
// `emit_let`'s metadata tracking (was `x["k"] = v` array-indexing / un-rewritten `.add`).
transpile_test!(mut_scenarios_2);

// A `mut`/`var mut` collection local passed by value (struct / enum-variant constructor field, by-value
// call arg) is cloned like a `var`/`let` one, so it can be reused afterwards (was a move -> rustc E0382);
// array/set locals of any spelling are cloned in a constructor field too. Lent `mut [T]` params and `var`
// out-params keep `&mut`. `Type::Mut(..)` wrapper looked through in `emit_expr_owned`'s clone arm.

// Last-use analysis (`src/transpiler/last_use.rs`): a by-value read that is provably the variable's
// last use is a Rust move, every other read (loop body, other branch, later closure/defer, same
// statement as a borrow, ...) must still clone -- compile+run in all four configs.
transpile_test!(misc_scenarios_8);
transpile_test!(misc_scenarios);
transpile_test!(destructured_slice_by_value_reuse);
transpile_test!(lend_and_read_same_local_lock_wrapper);


// `push` onto a `mut`/`var mut` local `[Trait]` array boxes the element like the `var` form --
// `Type::Mut(..)` wrapper looked through in the push path's element-trait lookup (was E0308).

// An array literal bound to a `mut [mut Trait]` local (element-`mut` spelling,
// `Type::Array(Type::Mut(Named))`) boxes each element, like the plain `[Trait]` form -- the
// element's `Type::Mut` wrapper is looked through at every `[Trait]` match (was E0308).
transpile_test!(dyn_struct_fields_optional);
transpile_test!(dyn_struct_transitive_iflet);
transpile_test!(dyn_return_borrowed_field_req_trait);
transpile_test!(trait_param_forward_method_field_name_clash);
transpile_test!(dyn_return_borrowed_field_shared);
transpile_test!(shared_dyn_local_call);
transpile_test!(shared_dyn_tree_copy);
transpile_test!(shared_dyn_def_trait_stays_boxed);

// A Boring-declared struct method named like a builtin Vec/iterator index method (`swap`,
// `insert`, `drain`, ...) no longer gets its first argument cast `as usize`. See
// tests/cases/method_name_collides_builtin.br's own doc comment.
transpile_test!(misc_scenarios_7);

// `@derive(Serialize, Deserialize)`/`fromJson<T>()`/`json()` -- see tests/cases/
// json_serde_rename.br's own doc comment for the two real bugs this pins (a bare,
// as-documented `@derive(Serialize, Deserialize)` never compiled at all: no serde
// import was ever emitted, and the auto Display impl assumed Debug unconditionally)
// plus the field-level `@serde(rename = "...")` addition. Now registered in
// tests/run.rs too -- both `fromJson` and `json(v)` are real on the interpreter side
// (src/interpreter/json.rs), so this case's second line agrees between backends too.
transpile_test!(json_scenarios);
// `@serde(tag = "t")` / `@serde(tag = "t", content = "c")` enums: `json(v)` / `fromJson<T>` must
// match real serde. Also registered in tests/run.rs against the same .expected file.
transpile_test!(json_serde_tagged_enums);

// Bare `Variant(7)` for an optional payload (`Variant(int?)`) must wrap in `Some(..)` in the
// generated Rust (was rustc E0308). Also registered in tests/run.rs.
transpile_test!(enum_variant_optional_payload_ctor);

// Recursive optional enum payload (`Link(int, Chain?)`): declaration, constructor and match
// must agree on `Option<Box<T>>`. Also registered in tests/run.rs.
transpile_test!(enum_recursive_optional_payload);

// `fromJson<P>` for a one-letter declared type. Also registered in tests/run.rs.
transpile_test!(json_single_letter_type_names);

// docs/try-wrap-double-handling-bug.md -- `try? EXPR` used to double-handle builtins
// (`fromJson<T>(s)`, `fs.read`/`fs.readLines`/`fs.readBytes`) that already do their own
// Result->Option/panic handling in a plain context: `.ok()` got appended a second time
// (didn't compile), `fs.read`'s inner `.unwrap()` panicked on a real read failure
// instead of yielding `None`, and a `try? EXPR` tail-returned from a `T?` function got
// an extra `Some(...)` wrapped around its already-`Option<T>` value. See
// tests/cases/try_wrap_double_handling.br's own doc comment for the full breakdown.
// Now registered in tests/run.rs too (it never used `json()`, only `fromJson`, so a
// real interpreter-side `fromJson` makes both backends agree byte-for-byte).
transpile_test!(throws_call_else_default);
transpile_test!(collection_interp);
transpile_test!(interp_escaped_quote_hole);

// docs/interpreter-untagged-enum-fromjson-mismatch.md -- `boring run` and `boring build`
// printed completely different things for `fromJson<T>` on a `@serde(untagged)` enum,
// because the interpreter's `fromJson` was a no-op stub returning its input string and
// its enum `Display` formatted payloads with Display where the compiled program uses
// derived `Debug`. Unlike json_serde_rename/try_wrap_double_handling above, these three
// ARE registered in tests/run.rs too, against these same .expected files -- pinning the
// same bytes for both backends is precisely the regression test for that divergence.
// See each fixture's own doc comment for what it covers:
//   json_untagged_enum   -- the doc's repro (untagged enum, every JSON shape)
//   json_serde_shapes    -- struct rename/rename_all + externally-tagged enums
//   enum_derive_no_debug -- the enum auto-`Display` missing the struct path's
//                           `will_have_debug` gate: `@derive(Clone, Serialize,
//                           Deserialize)` on an enum emitted `write!(f, "{:?}", self)`
//                           for a non-`Debug` type and never compiled.

// docs/self-field-loop-match-borrow-bug.md -- a `for`/`match` directly over a bare
// struct field (implicit `self.field`) inside a `req`/`def` method generated Rust
// that consumed the field by value even though the method only holds a borrowed
// `&self`/`&mut self`: `for s in items:` over a `[T]` field emitted
// `self.items.into_iter()` (E0507), `match status:` over an enum field bound arms
// by value out of the same borrow, and `for k, v in scores:` over a `{K=V}` field
// mis-transpiled through the array-style auto-enumerate path
// (`.enumerate().map(|(i, v)| (i as isize, v))`), binding the loop var to the
// whole `(k, v)` pair instead of just the value. See tests/cases/
// self_field_loop_match_borrow.br's own doc comment. Also registered in
// tests/run.rs -- the interpreter's output is the semantic baseline this pins
// the compiled output against.
transpile_test!(self_field_loop_match_borrow);
transpile_test!(match_outer_subject_in_loop);

// Cost follow-up to self_field_loop_match_borrow above: a `match` over a borrowed
// struct/enum field whose arms never bind a variant's payload (tag-only dispatch)
// now matches by reference instead of cloning the whole field — see tests/cases/
// match_payload_clone.br's own doc comment and tests/match_payload_clone.rs
// (which asserts the exact codegen shape directly). Also registered in
// tests/run.rs for the interpreter-parity baseline.
transpile_test!(match_payload_clone);

// Same follow-up extended to `if let`/`while let`'s own pattern-destructuring forms —
// which, for the explicit `self.field`/`other.field` spelling, also fixes a real
// pre-existing E0507 (not just a cost issue): see tests/cases/if_let_payload_clone.br's
// own doc comment and tests/if_let_payload_clone.rs. Also registered in tests/run.rs.
transpile_test!(if_let_payload_clone);

// Payload-binding match/if let/while let over a field or reused local: borrowed instead
// of cloned when `ref_match_plan` proves it safe (tests/match_ref_payload.rs checks the shape).
transpile_test!(match_ref_payload);

// Bare variant patterns over optional subjects (`if let`/`while let`/`match`) and `int_field += xs.len()`.
transpile_test!(optional_variant_pattern);

// `int` <- `uint`/`len()` in let, assignment and call arguments.
transpile_test!(int_uint_coerce);

// Follow-up to e0247ff ("assigning a plain value to a T? struct field misses Some()
// wrap"): that fix's `target_field_ty` resolution (`emit_expr_assign` in
// src/transpiler/emit_expr.rs) only ever consulted `struct_fields`, which exists solely
// for a Boring-*declared* struct -- a field on an EXTERNAL type (a real Rust struct
// Boring never parsed a `struct` for, e.g. Bevy's own `Sprite { custom_size:
// Option<Vec2>, .. }`) still transpiled a plain-value assignment as a bare
// `sprite.custom_size = v;` instead of `sprite.custom_size = Some(v);` -- confirmed by a
// real `boring build` + `cargo build` against `perso/scratch-boring`'s own
// `sync_costume_from_looks_states`. Fixed by `Transpiler::KNOWN_EXTERNAL_OPTIONAL_FIELDS`/
// `is_known_external_optional_field` (src/transpiler/mod.rs), consulted alongside
// `target_field_ty` in `emit_expr_assign`, plus a `resolve_struct_name` fix needed to
// even reach it: a `var mut Sprite s = ...`-style binding's own `s.ty` is
// `Type::Mut(Named("Sprite"))`, not a bare `Named`, so `resolve_struct_name`'s `var_types`
// fallback missed it before stripping `Type::Mut` via `without_mut()`. `Sprite`/
// `custom_size` is a built-in whitelist entry (see that const's doc comment for the
// real-Bevy-source audit), also configurable per-project via `boring.toml`
// `[external_types]`'s new `optional_fields` array. See tests/cases/
// ext_optional_field_assign/src/main.br's own doc comment. Needs project mode/a real
// `cargo run` for the same reason as `ext_const_promotion` above (a real
// `[dependencies]` path crate) -- `boring run`'s interpreter has no `Option<T>`-vs-`T`
// Rust type distinction to ever hit this bug.
transpile_project_test!(ext_optional_field_assign);

// Regression: `emit_introspect_struct_impl`/`emit_introspect_enum_impl` cached
// `introspect()`'s per-type `IntrospectInfo` behind a plain `static
// std::sync::OnceLock<...>` unconditionally -- under `--threading single`,
// `IntrospectInfo.typeName`/`variantName` are `Rc<str>` (not `Sync`), and `static` items
// are checked for `Sync` regardless of whether the Boring program itself ever crosses a
// thread, so this failed a real `cargo build` with E0277 ("`Rc<str>` cannot be shared
// between threads safely") even though the identical source compiled fine under
// `--threading multi` (`Arc<str>`, which is `Sync`). Fixed by switching to a
// `thread_local!` `OnceCell<&'static ...>` (no `Sync` bound needed) under Single -- see
// `emit_introspect_struct_impl`'s doc comment. `strict_single`/`managed_single` here are
// exactly the two combos that used to fail to compile.
transpile_test!(introspect_thread_safety);

// Regression: named qualifier groups ('one/'many/'mut/'req, docs/qualifiers.md's
// "Qualifier unions and groups" section) on a function parameter -- their only
// documented use site. 'mut and 'req are reserved keywords (TokenKind::Mut /
// TokenKind::Req), not TokenKind::Ident, so both the tick-lookahead in
// is_type_start_before_ident and the qualifier match in parse_type_qualifier missed
// them (Ident-only qualifier words), failing every param of the form `T'mut name` /
// `T'req name` with "expected RParen, got Tick". 'one/'many happened to parse already,
// by accident of the same lookahead gap landing on the qualifier word itself. See
// tests/cases/qualifier_group_param.br's own doc comment.
transpile_test!(qualifier_group_param);

// Regression: a local declared `T'many` and passed to group parameters is promoted to the
// shared handle they resolve to (no throwaway wrapper, no moved value); see the case's doc comment.
transpile_test!(qualifier_group_local_caller);

// Regression: `pre_scan`'s built-in `Error`/`MethodKind`/`FieldValue` enum seeding used
// to run unconditionally on every call, and in a multi-file build `pre_scan` runs once
// per `.br` file -- so a later file's call would re-clobber an earlier file's own enum
// registration for a colliding variant name (e.g. a user `Value` enum's `Int`/`Str`
// variants vs. `FieldValue`'s own). See enum_variant_shadow.br's own doc comment and
// src/transpiler/mod.rs's `pre_scan`/`builtins_seeded`.
transpile_test!(enum_variant_shadow);

// Boring-side monomorphization (V1, docs task): a fully-concrete turbofish
// construction/call site (`Struct<T>(...)` / `fn<T>(...)`) for a user-defined
// generic struct/free-fn now gets a specialized, non-generic Rust clone
// alongside the existing (unmodified) `impl<T: Clone> ...` generic-emission
// path -- see `src/transpiler/monomorphize.rs`'s module doc comment.
//
// `monomorphize_struct`: a generic struct's `type let` field depends on its
// own type parameter (the exact shape `static_generic_bad.br`/
// `tests/static_qualifier.rs` rejects when NO concrete instantiation exists
// anywhere) -- but this file has one (`Wrapper<string>(...)`), so it now
// compiles: the generic copy silently omits that one static, the specialized
// `Wrapper_string` copy gets its own concrete one instead.
transpile_test!(monomorphize_struct);
// `monomorphize_fn`: a free generic function called via turbofish at two
// different concrete instantiations (int, string) in the same file.
// `monomorphize_mut_arg`: a generic struct instantiated with a `mut`-qualified
// concrete type argument (`Container<mut Point>(...)`) -- the docs/book.md
// "Generic structs" known gap (propagating `mut` through generic
// instantiation into the field's own permission check). The specialized
// clone substitutes `T` with the concrete `mut Point` directly, so
// `c.item.move_to(...)` compiles through ordinary (non-generic) `mut Type`
// field support.
transpile_test!(monomorphize_mut_arg);
// `monomorphize_cross_file_main` (+ `monomorphize_cross_file_lib.br`, `use`d by
// it): the cross-file extension of `monomorphize_struct` above -- `Wrapper<T>`'s
// decl (with the same "`type let` depends on T" shape) lives in
// `monomorphize_cross_file_lib.br`, while the turbofish construction site
// (`Wrapper<string>(...)`) lives in this, a DIFFERENT file that `use`s it. Proves
// monomorphization now folds the whole reachable `use` graph's generic decls and
// turbofish call sites together (via `deep_pre_scan`), not just one file's own
// items -- see `src/transpiler/monomorphize.rs`'s module doc comment. Project-mode
// `boring build` (what this macro drives) already writes each `use`d file's Rust
// as its own `include!`d module, so this also exercises that the specialized
// `Wrapper_string` clone lands in `monomorphize_cross_file_lib.br`'s own module
// (the declaring file) rather than duplicated into every caller.
transpile_test!(monomorphize_cross_file_main);
// A specialized free function declared in an imported file must have its mangled
// signature registered before the caller is emitted, including shared (`[T]&`)
// and mutable (`mut [T]`) argument borrows.
transpile_test!(monomorphize_cross_file_borrow_main);
// `monomorphize_method`: a generic METHOD call via explicit turbofish
// (`obj.method<T>(...)`) on a NON-generic struct -- the method itself
// introduces its own type param, separate from anything the struct declares
// (V1 method-monomorphization extension; see `src/transpiler/monomorphize.rs`'s
// module doc comment). Resolution is name-only (no receiver-type tracking):
// the method's bare name must be unique among every reachable generic method.
transpile_test!(monomorphize_method);
// `monomorphize_method_on_generic_struct`: composes struct-level and
// method-level specialization -- a generic struct (`Box<T>`) with its own
// concrete turbofish construction site AND a method with its own separate
// type param (`U`, distinct from the struct's `T`) called via its own
// turbofish. The specialized method clone is appended to the struct BEFORE
// struct-level specialization runs, so it's carried along into the
// specialized struct clone too.
transpile_test!(monomorphize_method_on_generic_struct);
// `monomorphize_optional_method`: same generic-method-turbofish shape as
// `monomorphize_method` above, but called through OPTIONAL CHAINING
// (`obj?.method<T>(...)`) on an `Optional<Box>` binding instead of a plain
// `Box` binding -- exercises the `?.method<T>(...)` parser/transpiler/
// monomorphize extension (candidate collection recognizes an `OptionalField`
// callee, and the rewrite produces `OptionalMethodCall` instead of a plain
// `MethodCall`, preserving the nil short-circuit).
transpile_test!(monomorphize_optional_method);
// `monomorphize_ext_method`: same generic-method-turbofish shape as
// `monomorphize_method` above, but the method is declared inside an `ext`
// block (`ext Wrapper: def convert<U>(...): ...`) rather than directly on
// the struct's own body -- proves the registration/append widening to
// `Item::Ext` (see `src/transpiler/monomorphize.rs`'s `MethodOwnerKind`)
// resolves and specializes correctly, appending the clone into the SAME
// `ext` block rather than the struct's own `methods` list.
transpile_test!(monomorphize_ext_method);
// `monomorphize_enum_method`: same generic-method-turbofish shape again, but
// the method is declared directly on an `enum` -- proves the registration/
// append widening to `Item::Enum` resolves and specializes correctly.
transpile_test!(monomorphize_enum_method);
// `optional_let_throws_non_optional_return`: `let int? x = compute()` where
// `compute` is `throws` but its declared return type is a plain `int`, not
// `int?` -- `emit_let_value_optional`'s `already_opt` check used to treat
// ANY throws-propagated call ending in `?` as already `Option<T>`-shaped
// with no check of the callee's actual return type, generating
// `let x: Option<isize> = compute()?;` (E0308: expected `Option<isize>`,
// found `isize`) instead of wrapping in `Some(...)` (audit finding #6).
// `guard_let_else_panic_throws`: `guard let ... else: panic(...)` (both the
// multi-line `else:` block form and the single-line `else panic(...)` form)
// inside a `throws`-declared function used to fail real `cargo build` with
// `error[E0308]: 'else' clause of 'let...else' does not diverge` — the
// transpiler's "throws function needs an implicit `Ok(())`" tail padding
// (meant for the actual function body) also fired for a `guard`'s
// else-BODY, appending a spurious `Ok(())` right after the diverging
// `panic!(...)` call. See `emit_guard` in `src/transpiler/emit_flow.rs`.
transpile_test!(guard_let_else_panic_throws);
// `init_bare_field_assign`: an init() body written entirely as bare
// (non-`self.`-prefixed) field assignments (`c1 = a`) used to always miss
// `emit_init`'s `all_self_assigns` fast-path check (which only recognized
// explicit `self.field = expr`), falling into the "general case" that
// zero-prefills every field via `Default::default()` — a hard compile
// failure for struct-typed fields, since Boring structs don't implement
// `Default`. See `emit_init` in `src/transpiler/emit_struct.rs`.
// `init_bare_field_assign_qualified`: same bug as `init_bare_field_assign`,
// for 'shared/'actor/'guard-qualified fields assigned via bare names.
// `labeled_ctor_init_call`: a labeled-argument constructor call
// (`Name(label = value, ...)`) on a struct whose init() has a body used to
// always build a struct literal keyed by the *label*, ignoring
// `struct_has_init_body` entirely — broken whenever an init param name
// doesn't match the real field name (bogus nonexistent-field struct literal,
// init() body never run), and also broken for out-of-declaration-order
// labeled args. See `try_emit_labeled_init_call` in
// `src/transpiler/emit_expr.rs`.
transpile_test!(labeled_scenarios);
// `labeled_array`: labeled multi-dim arrays (chained-for comprehension, shape-only
// fill, fixed-shape declaration, reshape/flatten, relabel). The comprehension
// desugars to a `Block` that opens with a value-less `var __comp_L_C`; the block
// emitter used to panic ("Let statement in expression context must have an
// initializer value") and, once past that, reject the assignment as undeclared.
transpile_test!(labeled_array);
// `labeled_ctor_init_call_qualified`: same bug as `labeled_ctor_init_call`,
// for a 'actor-qualified field constructed via a labeled arg whose init
// param name differs from the field name.
// `owned_call_arg_no_double_box`: passing a `Counter'owned` (Box<Counter>)
// variable to a plain function call re-wrapped it in a second
// `Box::new(...)` — `bump(ac)` emitted `bump(Box::new(ac))`, a
// `Box<Box<Counter>>` argument that doesn't type-check against `bump`'s
// `Box<Counter>` parameter. The Box-wrap dispatch in `emit_let_value`
// (`src/transpiler/emit_let.rs`) only looked at the target parameter's
// `'owned`/`'new` qualifier, never at whether the source expression was
// already boxed itself. Managed mode (`Arc<Mutex<T>>`) hits an unrelated,
// pre-existing gap calling a method directly on a top-level managed-owned
// variable (`ac.get()`) — see `ignore_managed`'s doc.
transpile_test!(owned_call_arg_no_double_box);
// `owned_ctor_arg_no_double_box`: same double-`Box::new(...)` bug as
// `owned_call_arg_no_double_box`, for a positional struct-constructor call
// on a struct whose `init()` has a body (`Holder(ac)` → `Holder::new(...)`,
// see `try_emit_labeled_init_call`'s sibling positional-arg path in
// `src/transpiler/emit_expr.rs`) — emitted `Holder::new(Box::new(ac))`
// before the fix.
transpile_test!(owned_ctor_arg_no_double_box);
// `new_owned_no_double_or_missing_box`: two related `T'new` bugs. (1) Missing
// wrap: `mut Counter'new ac = Counter(3)` emitted a bare `Counter { .. }`
// initializer with no `Box::new(...)` against the (correctly-emitted)
// `Box<Counter>` type annotation — a `mut`/`var mut` binding's type parses as
// `Type::Mut(Qualified(Counter, New))`, and `emit_let_value`'s dispatch never
// saw through the `Type::Mut` permission wrapper to find the `'owned`/`'new`
// qualifier underneath (a plain `let` binding, with no `Type::Mut` wrapper,
// was never affected). (2) Double wrap: passing the resulting `Box<Counter>`
// to `bump` hit the same double-`Box::new(...)` bug as
// `owned_call_arg_no_double_box`, via `'new`'s inference-to-`'owned`
// fallback instead of an explicit `'owned` annotation.
transpile_test!(new_owned_no_double_or_missing_box);
// `owned_operator_rhs_no_double_box`: same double-`Box::new(...)` bug as
// `owned_call_arg_no_double_box`, for a struct operator method's rhs operand
// (`a + b` → `a.clone().add(b.clone())`, see the `BinOp` struct-operator
// dispatch in `src/transpiler/emit_expr.rs`) when the rhs is itself already
// `'owned` — emitted `a.clone().add(Box::new(b.clone()))` before the fix.
// Managed mode hits the same pre-existing gap as the other tests above (plus
// a `Arc<Mutex<Box2>>`/`RefCell<Box2>` orphan-rule error from the operator
// trait impls being generated for the wrapper type directly).
transpile_test!(owned_operator_rhs_no_double_box);
// `init_owned_trait_param`: an explicit body-`init`'s `Trait'owned` parameter
// (the `@inject`-relevant shape — docs/book.md §33's
// `'owned` transient-dependency case, `desugar_inject.rs`'s synthesized init)
// — two compounding bugs, both pre-existing and unrelated to `@inject`
// itself: (1) the param's own type got boxed twice (`Box<Box<dyn Greeter>>`)
// because `emit_type`'s `Type::Qualified(_, OwnerQual::Owned)` arm wrapped
// `emit_named_type`'s output in another `Box<...>` even when that output was
// already `Box<dyn Trait>` (Priority 4, a trait name always self-boxes);
// (2) the default expression (`freshGreeter()`, returning bare `impl
// Greeter`) was never `Box::new(...)`-wrapped at the omitting call site,
// because `struct_init_defaults` (`src/transpiler/mod.rs`) rendered each
// default via the qualifier-blind `emit_expr` instead of the qualifier-aware
// `emit_let_value`. Fixing both surfaced a third, previously-latent bug: a
// bare/`'owned` trait field (`Box<dyn Trait>`) was never excluded from the
// struct's auto-derived `Clone`/`PartialEq`/`Debug` the way a `[Trait]` array
// field already was (`emit_struct.rs`'s `has_non_clone_field`/
// `has_non_debug_trait_array_field`), so it still failed to compile
// (E0277/E0369) even once the field carried the right, single-boxed type.
// Managed mode used to wrap a `Trait'owned` type as `Arc<Mutex<Box<dyn Trait>>>`; a trait object
// is `Box<dyn Trait>` in every mode (`emit_type`'s `OwnerQual::Owned` arm), so all four
// configurations are exercised.
transpile_test!(init_owned_trait_param);
// `init_bare_trait_param`: sibling to `init_owned_trait_param` above, but for
// a BARE (unqualified) trait-typed init param — `Greeter greeter =
// greeterProvider()`, no `'owned` written at all. Same underlying
// `struct_init_defaults` bug (qualifier-blind `emit_expr` instead of the
// qualifier-aware `emit_let_value`), but reached through a different gate:
// there's no explicit qualifier for the old check to key off, so the fix
// also recognizes a bare param whose type is a known trait name (a trait
// object is unsized, so a bare trait-typed field is *always* `Box<dyn
// Trait>` — not decided by chapter-30's per-function usage-based inference
// the way an ordinary bare struct-typed field is). See
// `tests/init_bare_trait_param.rs` for the codegen-shape half. No known
// managed-mode gap here (unlike `init_owned_trait_param`'s `ignore_managed`)
// since there's no `'owned` call-site wrapping involved.
transpile_test!(init_bare_trait_param);
// `var_param_bare_trait_assign`: assigning to a bare-trait `var` out-param boxes the value.
transpile_test!(var_scenarios);
// `var_rebind_alias_independent`: `var c2 = c1` then rebinding either is independent, for bare/'owned/'shared/'actor/'guard/trait-typed locals.
// All four configs run (managed `'owned` locals now call through their lock/guard).
transpile_test!(var_rebind_owned);

// ── Strict-mode size-based return-type auto-boxing (docs/transpilation-modes.md
//    "Size-based auto-boxing") ────────────────────────────────────────────────
//
// A function with a BARE (unqualified) return type naming a struct larger than
// `--inline-auto-bytes` (default 256) gets its signature silently size-boxed to
// `Box<T>` by `emit_type`'s "Priority 6" (`emit_named_type` in
// src/transpiler/emit_top.rs) — but before this fix, that decision only ever
// touched the rendered *type string*, never the value-producing side, so the
// body stayed an unwrapped `T` where `Box<T>` was declared (E0308).
// `promote_bare_return_ty` (src/transpiler/emit_top.rs) now rewrites the return
// type itself to `Type::Qualified(_, OwnerQual::Owned)` up front so every
// existing `'owned`-aware return/tail-expression/constructor code path already
// used for an explicit `T'owned` annotation applies here too.
transpile_test!(oversized_scenarios);
// Companion case: the constructor is bound to a local first and returned via a
// bare tail variable (`let b = Big(...); b`). This also depends on a second,
// closely-related fix in `compute_let_ty_and_value` (src/transpiler/emit_let.rs):
// a bare local's own size-inferred `'owned` qualifier (Priority 5, a separate,
// pre-existing mechanism — docs/qualifiers.md) previously only ever changed its
// *annotation*, never its *value*, so `b`'s own `let` was already broken before
// it even reached the return. Managed mode variants now un-ignored: `resolve_fallback`
// (src/transpiler/infer_qualifiers.rs) no longer applies this size-based fallback at
// all in managed mode (size-based auto-boxing is strict-mode-only per
// docs/transpilation-modes.md), so `b` stays plain `Big`/inline there, matching the
// function's own unpromoted managed-mode return type — see the `.br` file's own doc
// comment and docs/qualifiers.md's now-closed "Managed mode and a bare oversized local
// variable" section for the previously-open gap this closes.
// Contrast case: a struct SMALLER than the threshold must never be size-boxed,
// in either return shape — guards `promote_bare_return_ty`/the
// `compute_let_ty_and_value` fix against firing unconditionally.
// Sibling case: a bare oversized struct used as a STRUCT FIELD must stay
// completely unaffected (a separate, already-correct suppression mechanism,
// `emit_field_type`) — pins that down against a future regression. Managed mode
// variants now un-ignored — see the `.br` file's own doc comment for why the same
// `resolve_fallback` mode-awareness fix above also closes this sibling gap.
// Sibling case (previously out-of-scope bug, tracked separately — see
// oversized_struct_field_stays_inline.br's header comment): a bare oversized
// struct used as a free-function PARAMETER with no other usage signal must
// auto-ref to a plain `&T`/`&mut T` (docs/book.md ch. 30's "universal borrow"
// pre-fallback), not `&Box<T>`/`&mut Box<T>` — `emit_type`'s
// `OwnerQual::Borrow`/`OwnerQual::BorrowMut` branches now suppress Priority 6
// on their `Named` inner the same way the `OwnerQual::Owned` branch already
// did (src/transpiler/emit_top.rs).

// ── `'atomic` qualifier (see docs/qualifiers.md's `'atomic` section) ────────────────

// Part 1: explicit `'atomic` operation mapping — bare read (load), plain assignment
// (store), compound assign (fetch_add/fetch_sub), `.swap(...)`.
transpile_test!(atomic_explicit_ops);
// Part 2: automatic `'actor` → `'atomic` promotion — the positive (fires) case.
// `tests/atomic_qualifier.rs` additionally inspects the generated Rust to confirm
// the atomic representation is really emitted, not just that stdout matches.
transpile_test!(atomic_promotion_actor);
// Part 2: promotion conservatively suppressed by `with`-block usage (criterion 4) —
// must produce the exact same result as the promoted version above.
transpile_test!(atomic_promotion_suppressed_with);
// Regression pin for the `'atomic` binding-permission fix (bare `let`/`var` are
// now read-only for every mutating op — compound assign, plain store,
// `.swap()` — `mut`/`var mut` required, see CHANGELOG.md's [Unreleased] entry
// and docs/qualifiers.md's `'atomic` "Binding permission" section): the
// automatic `'actor`/`'guard` → `'atomic` promotion pass must still carry
// forward a mutation-permitting binding for a bare-`var`-declared `'actor`
// source (never itself written as `'atomic`, so the new rule must not apply to
// it) — end-to-end compile-and-run proof, complementing
// `tests/atomic_qualifier.rs`'s codegen-inspection half of the same regression.
transpile_test!(atomic_promotion_binding_permission_regression);

// Regression: a *scalar* `'actor`/`'guard` local's own bare-`Var` read/write (no
// fields to route a mutation through, unlike a struct-typed binding) must go
// through the lock — both outside and inside a `with` block. See the fixture's
// own doc comment and `src/transpiler/mod.rs`'s `var_lock_scalar`.
transpile_test!(actor_scenarios_2);

// Regression: `outer_var.field.method(args)` (a plain, non-`self` local variable)
// through an `'actor`-qualified struct field must route through the lock/borrow
// guard, same as the already-working `self.field.method()` case — see the fixture's
// own doc comment and `try_emit_actor_field_method` (src/transpiler/emit_methods.rs).

// `'observed` composable ownership-qualifier suffix (docs/book.md's "'observed"
// section): all four legal compositions, `.value` read-only never notifying,
// `Subscription`'s Drop genuinely unsubscribing, multiple subscribers all firing on
// one write. `tests/observed_qualifier.rs` additionally covers the `'shared'observed`
// checker rejection, the `mut`/`var` binding regression, and bare `'observed`
// qualifier-inference resolution (representation-inspection tests, no full build).
transpile_test!(observed_qualifier);

// `@singleton` (docs/book.md §33): first-call-wins memoization
// behind a compiler-synthesized LazyLock, proven end-to-end — the constructor's side
// effect (`print`) runs exactly once despite two calls, and both call sites end up
// holding the *same* shared `'actor` cell (a mutation through either handle is visible
// through the other). `tests/dependency_injection.rs` covers the checker-rejection and
// generated-Rust-text-inspection half of this feature (no full build).
//
// `ignore_single`: under `--threading single`, `'actor` collapses to `Rc<RefCell<T>>`,
// which isn't `Sync` — a `static`/`LazyLock<T>` (what `@singleton` compiles to)
// requires `T: Sync` regardless of threading mode, exactly the same constraint
// `'static` already enforces (`Transpiler::static_sync_violation`, reused verbatim by
// `emit_singleton_fn`). This is a real, permanent restriction, not a TODO — see
// `tests/dependency_injection.rs`'s `singleton_rejects_under_threading_single` for the
// compile-error-message assertion this case exists to complement.
transpile_test!(singleton_di, ignore_single);

// `@inject` (docs/book.md §33): two independent structs,
// each with an `@inject` field of the same type, resolved against one
// `@provide` + `@singleton` provider — both end up sharing the same underlying
// instance with no parameter threaded through by hand. `ignore_single`: same
// `@singleton`/`--threading single` `Sync` restriction as `singleton_di` above
// (the provider here is also `@singleton`).
transpile_test!(inject_di, ignore_single);

// `@inject`/`@provide` with `'static` (docs/book.md §33) —
// full end-to-end proof, unblocked once task_ce5a4ff9 (the missing `&'static` wrap
// on a bare constructor-call return) was fixed on `main`.
transpile_test!(static_di);

// Regression test: a function's own declared `'actor`/`'guard`/`'shared` return-type
// qualifier was never applied to a bare constructor-call return value — neither a bare
// tail expression nor an explicit `return` — so the generated Rust failed to compile
// (E0308: expected e.g. `Arc<Mutex<Counter>>`, found the bare `Counter` struct literal).
// Found while implementing `@singleton` (docs/book.md §33), which
// uses exactly this bare-constructor-return shape for every `@provide` worked example.
// See `src/transpiler/emit_stmt.rs`'s `wrap_return_for_qualifier` doc for the fix.
transpile_test!(actor_guard_shared_return_qualifier);
transpile_test!(actor_collection_field_ops);
transpile_test!(positional_ctor_qualified_fields);
transpile_test!(positional_ctor_task_fields);

// Regression test: a bare (unannotated) local assigned from a call to a
// `'shared`-returning function got the wrong inferred qualifier (`Inline` instead of
// `Shared`), so passing it to a `'shared`-typed parameter re-wrapped it a second time
// (E0308). Found while verifying `'guard`/`'actor` (already correct via
// `infer_local_actor_vars`) had no `'shared` counterpart. See
// `src/transpiler/infer_qualifiers.rs`'s `infer_local_shared_vars` doc for the fix.
transpile_test!(shared_return_callsite_no_double_wrap);

// Regression test: an inline `let v = if cond: a else: b` (or `let v = match
// ...`) immediately followed on the next line by a tail expression starting
// with `(`/`[` used to get fused onto the if/else (or match) expression as a
// call/index/tuple — `parse_if_stmt`/`parse_match_stmt`'s inline-arm
// lookahead eagerly consumed the statement's trailing newline while scanning
// for a following `elif`/`else`/match-arm, leaving the postfix-continuation
// loop no `Newline` token to recognize the statement boundary with. This is
// the transpiler-side half: the original bug's actual failure mode here was
// a real `cargo build` compile error (E0618, "expected function, found
// isize") from a missing `;` after the fused-in if/else block, not just a
// wrong runtime value — see tests/cases/inline_if_else_next_line_postfix.br's
// own doc comment and `parse_postfix_inner` in src/parser/parse_expr.rs.
transpile_test!(inline_if_else_next_line_postfix);
transpile_test!(return_if_expression);

transpile_test!(numeric_method_parity);

transpile_test!(conditional_cast_boundaries);

transpile_test!(collection_named_methods);

// Regression test: a set-typed (`{T}`) parameter wasn't registered in `set_vars` (only
// `let`/`var` locals were), so `s.add(x)` was emitted as-is (E0599) and `s.remove(x)` as an
// array remove-at (E0308); `set_vars` also leaked from one function into the next. See
// `seed_param_locals` in `src/transpiler/emit_top.rs`.
transpile_test!(misc_scenarios_4);

// Regression test: a plain `[T]` parameter used only via `.length`/`.count` was promoted to a
// GPU-resident `BoringKernelArg<T>` parameter by the exclusive-ctor-arg scan (the size query counted
// as a use without ever disqualifying it), a type that doesn't exist on non-GPU targets. See
// `scan_expr_var_arg` in `src/ast/mod.rs`.
transpile_test!(array_param_length_only);
transpile_test!(shared_dyn_array_param_returned);

// A struct method calling a sibling through `self.` (the bare form is a diagnostic, covered by
// `tests/bare_sibling_method_call_build_fails.rs`), and a same-named top-level function still
// winning a bare call.

// `var mut`/`mut` collection locals and parameters (the permitted forms of content mutation once a
// bare `var` collection is rebindable-only) still transpile to Rust that compiles and runs.
transpile_test!(var_mut_collection_ok);
// A `mut` struct param whose struct has a dynamic field (`mut [string] log`) is lent as `&mut` too
// (it is outside universal borrow inference): was by value, the caller never saw `push`.

// Same case through `boring build`: `Rt` holding `M?` (which holds a `Node?` trait object) must
// not derive Debug/Clone/PartialEq (E0277/E0369 before `type_holds_dyn` saw through `TypeParam`).

transpile_test!(parse_scenarios);
transpile_test!(misc_scenarios_9);
transpile_test!(view_callbacks_capture_state_handles);
transpile_test!(view_callback_self_method_with_children);
transpile_test!(trait_object_no_rebox);
transpile_test!(trait_object_fallback_optional);
transpile_test!(misc_scenarios_3);
transpile_test!(fn_field_optional_call);
transpile_test!(fn_handle_pass_and_str_arg);
transpile_test!(fn_scenarios);
transpile_test!(optional_scenarios);
transpile_test!(closure_scenarios);

// `[self.field] as [[uint8]]` clones the byte-array field (was E0507), and a method's array param
// used in several calls compiles. See the fixture's header.
transpile_test!(len_int_return);
transpile_test!(inline_ctor_field_method_call);
transpile_test!(width_scenarios);
transpile_test!(cast_scenarios_2);
transpile_test!(string_call_cast_parse);
transpile_test!(index_scenarios);
transpile_test!(trait_downcast);
transpile_test!(trait_downcast_build);
transpile_test!(trait_default_string_forward);
transpile_test!(trait_borrow_contract_impls);
transpile_test!(throws_scenarios);
transpile_test!(lend_and_read_same_local);
transpile_test!(last_use_move);
transpile_test!(var_struct_param_mutation);
transpile_test!(bytes_array_field_and_param_reuse);

// See tests/cases/closure_pass_body_struct_arg.br (`pass` emitted as a `//` comment).
transpile_test!(closure_pass_body_struct_arg);
transpile_test!(unresolved_receiver_user_method_name);

// Labelled generic arguments (`Pair<K = int, V = string>`), normalised to positional after
// parsing; see tests/cases/labelled_generics.br and, for callees declared in other files,
// the `[deps]` + sibling-file project tests/cases/labelled_generics_xfile.
transpile_test!(labelled_generics);
transpile_project_test!(labelled_generics_xfile);

// Qualifier parameters (`struct Board<'elem>`, `Board<elem'actor>`): one specialised copy per
// argument, for structs, enums and `ext` blocks; see tests/cases/qualifier_params.br.
transpile_test!(qualifier_params);

// Qualifier-generic declarations in a `[deps]` project and a sibling file; the instances are
// requested from two files. See tests/cases/qualifier_params_xfile.
transpile_project_test!(qualifier_params_xfile);

// Inference of the qualifier arguments at construction (`Board(cells = [a, b])`): the expected
// type, then the written qualifier of the arguments; see tests/cases/qualifier_infer.br and, with
// the declarations in a `[deps]` project, tests/cases/qualifier_infer_xfile.
transpile_test!(qualifier_infer);
// Method-call arguments and nested-function returns as expected types (see qualifier_gaps_calls.br).
transpile_test!(qualifier_gaps_calls);
// Bare enum constructors and qualified patterns with a proof (see qualifier_gaps_enums.br).
transpile_test!(qualifier_gaps_enums);
// Declaration headers whose `<...>` list spans several lines (see qualifier_gaps_headers.br).
transpile_test!(qualifier_gaps_headers);
// A suffix added to a passed-on qualifier parameter (see qualifier_gaps_suffix.br).
transpile_test!(qualifier_gaps_suffix);
// The same gaps across files and a `[deps]` project (see tests/cases/qualifier_gaps_xfile).
transpile_project_test!(qualifier_gaps_xfile);
transpile_project_test!(qualifier_infer_xfile);

// Default values (`'elem = 'inline`) and chained qualifiers (`elem'actor'observed`) of qualifier
// parameters; see tests/cases/qualifier_defaults_chains.br.
transpile_test!(qualifier_defaults_chains);

// The same declarations in a `[deps]` project and a sibling file: the default instance requested
// from two files is emitted once. See tests/cases/qualifier_defaults_xfile.
transpile_project_test!(qualifier_defaults_xfile);

// A qualifier parameter passed to an enclosing struct (`Board<elem'cells>` inside
// `struct Game<'cells>`), through struct, enum and `ext`; see tests/cases/qualifier_enclosing.br.
transpile_test!(qualifier_enclosing);

// The whole chain (`'actor'observed`) travels through the enclosing struct and names the instances
// (`Holder_actor_observed`, `Held_actor_observed`); see tests/cases/qualifier_enclosing_chains.br.
transpile_test!(qualifier_enclosing_chains);

// The same pass-through across files: `Game`/`Board` in a `[deps]` project and a sibling file, a
// struct of the entry file passing its own parameter to the dependency's `Game`. See
// tests/cases/qualifier_enclosing_xfile.
transpile_project_test!(qualifier_enclosing_xfile);

// Functions and methods generic over a qualifier (`int count<'q>(Board<elem'q> b)`): explicit and
// implicit declaration, bound and default, a parameter passed on, a method with a parameter of its
// own; see tests/cases/qualifier_fns.br.
transpile_test!(qualifier_fns);

// The specialisation cascades through the functions a function calls, through itself and through
// mutual recursion, and a return type is read against the expected type; see
// tests/cases/qualifier_fns_cascade.br.
transpile_test!(qualifier_fns_cascade);

// Methods with a parameter of their own on a non-generic struct, an `ext` block and an enum, and a
// function mixing a type and a qualifier parameter; see tests/cases/qualifier_fns_methods.br.
transpile_test!(qualifier_fns_methods);

// A `'owned` local passed to a same-typed parameter isn't re-wrapped in managed mode. No
// managed+multi config: its eager `__p1_mg` lock guard is still alive when the local is
// moved into the call (E0505) — a separate, pre-existing gap.
mod managed_owned_local_arg {
    use super::*;
    #[test]
    fn strict_multi()   { run_transpile_case_with_config("managed_owned_local_arg", "strict",  "multi"); }
    #[test]
    fn strict_single()  { run_transpile_case_with_config("managed_owned_local_arg", "strict",  "single"); }
    #[test]
    fn managed_single() { run_transpile_case_with_config("managed_owned_local_arg", "managed", "single"); }
}

// The same functions and a method declared in a `[deps]` project, called from the entry file and
// a sibling: each instance is requested from several files and emitted once. See
// tests/cases/qualifier_fns_xfile.
transpile_project_test!(qualifier_fns_xfile);


// Four codegen bugs found porting `view` into the self-hosted interpreter: a `for` var over
// `mut xs = [Decl]{}` (optional field not re-wrapped), `if let`/`match` on a local read again
// later (no move), and `arr + [x]` on a `[T]` parameter. See
// tests/cases/optional_reuse_and_array_concat.br (also an interpreter case in tests/run.rs).
transpile_test!(optional_reuse_and_array_concat);
transpile_test!(lock_handle_field_argument);
transpile_test!(task_local_to_task_param);
transpile_test!(trait_shared_array_inferred_push);
transpile_test!(cast_lt_comparison);
transpile_test!(view_state_param_stays_lent);
transpile_test!(var_mut_param_forwarded);
transpile_test!(for_var_shadows_float_local);

// Same output as `boring run` (tests/run.rs) for the built-ins and idioms the interpreter gained.
transpile_test!(typed_empty_array);
transpile_test!(interp_builtin_parity);
transpile_test!(interp_builtin_parity_2);
transpile_test!(build_builtin_parity);
transpile_test!(optional_array_discarded_pop);
transpile_test!(optional_elem_contains);
transpile_test!(mem_places);
transpile_test!(optional_builtin_stored);
transpile_test!(optional_hole_untyped_let);
transpile_test!(optional_reassign_untyped_var);
transpile_test!(dict_untyped_index_optional_arg);
transpile_test!(optional_if_coercion);
// 0.9.15 regressions of 803d835: `coll[i].field` on an `'actor`/`'guard` element must lock it;
// a parameter keeps its signature qualifier in nested body slices (match arms, if branches), and
// that qualifier is inferred knowing the function's return type (a returned parameter escapes);
// a borrowed parameter compared with a value compares through the reference; a `mut` parameter
// stays lent whatever it is passed to; `return x` in a match arm of a `T?` function is `Some(x)`, and a `let` initialised
// by a match/if inside such an arm is not.
transpile_test!(indexed_lock_field_read);
transpile_test!(param_qual_nested_slice);
transpile_test!(param_returned_via_alias);
transpile_test!(borrowed_param_compare);
transpile_test!(mut_param_forwarded);
transpile_test!(optional_match_arm_return);
transpile_test!(optional_let_in_arm);
transpile_test!(string_pattern_borrowed_payload);
transpile_test!(match_ref_copy_payload_name_clash);
