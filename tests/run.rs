use std::path::Path;
use std::process::Command;

fn run_case(name: &str) {
    let bin = env!("CARGO_BIN_EXE_boring");
    let case_dir = Path::new("tests/cases");
    let br_file = case_dir.join(format!("{}.br", name));
    let expected_file = case_dir.join(format!("{}.expected", name));

    let output = Command::new(bin)
        .arg(&br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));

    assert!(
        output.status.success(),
        "test '{}' exited with error:\n{}",
        name,
        String::from_utf8_lossy(&output.stderr)
    );

    // Normalise line endings so tests pass on Windows (CRLF → LF)
    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    let expected = std::fs::read_to_string(&expected_file)
        .unwrap_or_else(|_| panic!("missing expected file: {}", expected_file.display()))
        .replace("\r\n", "\n");

    assert_eq!(
        actual.trim_end(),
        expected.trim_end(),
        "test '{}' output mismatch\n--- expected ---\n{}\n--- actual ---\n{}",
        name,
        expected.trim_end(),
        actual.trim_end()
    );
}

fn run_error_case(name: &str) {
    let bin = env!("CARGO_BIN_EXE_boring");
    let case_dir = Path::new("tests/cases");
    let br_file = case_dir.join(format!("{}.br", name));
    let error_file = case_dir.join(format!("{}.error", name));

    let output = Command::new(bin)
        .arg(&br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));

    assert!(
        !output.status.success(),
        "test '{}' expected to fail but exited successfully",
        name
    );

    let stderr = String::from_utf8_lossy(&output.stderr);
    let expected = std::fs::read_to_string(&error_file)
        .unwrap_or_else(|_| panic!("missing error file: {}", error_file.display()));

    let expected = expected.trim();
    assert!(
        stderr.contains(expected),
        "test '{}': stderr mismatch\n--- expected to contain ---\n{}\n--- actual stderr ---\n{}",
        name,
        expected,
        stderr
    );
}

/// Exact diagnostic test: normalises the file path in `-->` lines to `<file>`
/// then compares the full stderr against the `.error` snapshot.
fn run_error_case_exact(name: &str) {
    let bin = env!("CARGO_BIN_EXE_boring");
    let case_dir = Path::new("tests/cases");
    let br_file = case_dir.join(format!("{}.br", name));
    let error_file = case_dir.join(format!("{}.error", name));

    let output = Command::new(bin)
        .arg(&br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));

    assert!(
        !output.status.success(),
        "test '{}' expected to fail but exited successfully",
        name
    );

    let path_str = br_file.to_string_lossy();
    let raw = String::from_utf8_lossy(&output.stderr).replace("\r\n", "\n");
    let actual = raw
        .replace(path_str.as_ref(), "<file>")
        .trim_end()
        .to_string();

    let expected = std::fs::read_to_string(&error_file)
        .unwrap_or_else(|_| panic!("missing error file: {}", error_file.display()))
        .replace("\r\n", "\n")
        .trim_end()
        .to_string();

    assert_eq!(
        actual, expected,
        "test '{}': diagnostic mismatch\n--- expected ---\n{}\n--- actual ---\n{}",
        name, expected, actual
    );
}

macro_rules! interp_test {
    ($name:ident) => {
        #[test]
        fn $name() {
            run_case(stringify!($name));
        }
    };
}

macro_rules! error_test {
    ($name:ident) => {
        #[test]
        fn $name() {
            run_error_case(stringify!($name));
        }
    };
}

macro_rules! error_test_exact {
    ($name:ident) => {
        #[test]
        fn $name() {
            run_error_case_exact(stringify!($name));
        }
    };
}

// ── Interpreter tests ────────────────────────────────────────────────────────

interp_test!(basics);
interp_test!(move_struct_actor_alias_ok);
interp_test!(struct_store_by_value);
interp_test!(guard_let_mut_field_escape);
interp_test!(if_let_mut_field_escape);
interp_test!(strings);
interp_test!(range_bound_through_lock);
interp_test!(mut_scenarios_3);
interp_test!(overload_trait_vs_struct_loop_var);
interp_test!(vec_contains_string_literal);
interp_test!(downcast_else_local);
interp_test!(optional_scenarios_2);
interp_test!(dict_scenarios);
interp_test!(shared_trait_do_block_return);
interp_test!(fn_scenarios_3);
interp_test!(join_returns_string);
interp_test!(control_flow);
interp_test!(match_stmt);
interp_test!(functions);
interp_test!(uppercase_fn_shorthand_typed_param);
interp_test!(closures);
interp_test!(throwing_closures);
interp_test!(method_vs_fn_throws);
interp_test!(spawn_method_vs_fn_throws);
interp_test!(spawn_throws_caught_at_handle);
interp_test!(spawn_throws_join);
interp_test!(spawn_throws_wait);
interp_test!(spawn_throws_try_catch);
interp_test!(error_builtin_display);
interp_test!(spawn_throws_inline);
interp_test!(fn_field_struct);
interp_test!(structs);
interp_test!(collections);
interp_test!(error_handling);
interp_test!(tasks);
interp_test!(channels);
interp_test!(protocols);
interp_test!(optionals);
interp_test!(enums);
interp_test!(for_scenarios);
interp_test!(streams);
interp_test!(stream_methods);
interp_test!(stream_throws_free);
interp_test!(newtypes);
interp_test!(guard);
interp_test!(with_stmt);
interp_test!(generics);
interp_test!(operators);
interp_test!(ord_chr);
interp_test!(macros);
interp_test!(defer);
interp_test!(do_block);
interp_test!(tuples);
interp_test!(tuple_methods);
interp_test!(tuple_map);
interp_test!(inline_loops);
interp_test!(format);
interp_test!(loops);
interp_test!(traits);
// docs/book.md's "Type-level methods in traits" example -- `boring run` (this
// interpreter path) is only the semantic baseline; tests/transpile.rs's registration
// of the same case is what actually guards the bug (a real `cargo build`). See
// tests/cases/trait_type_level_methods.br's own doc comment.
interp_test!(trait_type_level_methods);
// docs/book.md's "Traits as types" (dynamic dispatch, `[Trait]`/bare-trait-param).
// `boring run` (this interpreter path) already worked; tests/transpile.rs's
// registration of the same case is what actually guards the bug (a real
// `cargo build`). See tests/cases/trait_dynamic_dispatch.br's own doc comment.
interp_test!(trait_scenarios);
interp_test!(self_scenarios);
interp_test!(trait_scenarios_2);
interp_test!(trait_scenarios_3);
interp_test!(var_scenarios);
interp_test!(var_rebind_owned);
interp_test!(struct_scenarios);
interp_test!(trait_scenarios_4);
interp_test!(trait_enum_param);
interp_test!(numeric);
interp_test!(float_width_cross_eq);
interp_test!(int_width_cross_assert_eq);
interp_test!(assert_eq_string_literal);
interp_test!(string_assign_alias_no_move);
interp_test!(scalar_catch);
interp_test!(modules);
// `use boring.collections` — the first-party stdlib mechanism (docs/cross-
// project-code-sharing-gap.md's stdlib work), backed by src/stdlib_embed.rs.
// See tests/cases/boring_stdlib_collections.br's own doc comment. Paired
// with tests/transpile.rs's registration below for the `boring build` side.
interp_test!(boring_stdlib_collections);
interp_test!(boring_stdlib_identity);
interp_test!(boring_stdlib_ui);
error_test!(boring_stdlib_identity_float_key);

// Named cross-project dependency (docs/cross-project-code-sharing-gap.md's [deps]
// work): `use numlib.big_uint.*` resolves against tests/cases/fixtures/dep_numlib
// via tests/cases/cross_project_dep/boring.toml's own `[deps]` section. Doesn't fit
// `interp_test!`'s flat `tests/cases/<name>.br` convention (this is a small project
// with its own boring.toml, like `transpile_project_test!` cases) -- `run_file`
// discovers that boring.toml itself via `find_project_root`, independent of the test
// runner's cwd, so no `current_dir` juggling is needed here unlike the
// `transpile_project_test!` counterpart below (project-mode `boring build` reads
// `./boring.toml` from cwd). Paired with tests/transpile.rs's registration for the
// `boring build` + real `cargo run` side.
#[test]
fn cross_project_dep() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/cross_project_dep/src/main.br");

    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));

    assert!(
        output.status.success(),
        "cross_project_dep exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "21\n42");
}

// [deps]-based cross-project MONOMORPHIZATION: extends `cross_project_dep` above --
// `Wrapper<T>` (a generic struct with a `type let T` field depending on its own type
// param, per src/transpiler/monomorphize.rs's module doc comment) is declared in the
// DEPENDENCY project (tests/cases/fixtures/dep_monomorphize/src/wrapper.br), reached via
// tests/cases/cross_project_dep_monomorphize/boring.toml's own `[deps]` section, while
// the concrete turbofish construction site (`Wrapper<string>(...)`) lives in the
// CONSUMING project's src/main.br. Proves the whole-reachable-file-graph
// generic-instantiation collection extends across a `[deps]` project boundary, not just
// a same-project `use` (already covered by `monomorphize_cross_file_main`/
// `monomorphize_cross_file_lib`). Paired with tests/transpile.rs's
// `transpile_project_test!(cross_project_dep_monomorphize)` and
// tests/emit_rust_modules.rs's
// `emit_rust_includes_deps_cross_project_monomorphized_module`.
#[test]
fn cross_project_dep_monomorphize() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/cross_project_dep_monomorphize/src/main.br");

    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));

    assert!(
        output.status.success(),
        "cross_project_dep_monomorphize exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "hi\nhi");
}

// Real, multi-file `use` bug found migrating whisper-boring's
// examples/transcribe.br: a top-level `let` constant from a module reached
// transitively (`use model`, which itself does `use audio`) before being
// `use`d directly (`use audio`, right after) used to stay undefined in the
// importing file's scope. See tests/cases/use_transitive_const/main.br's own
// doc comment and exec_use's `loaded_modules` cache comment in
// src/interpreter/mod.rs for the fix. Uses `run_case`'s flat-file convention
// indirectly via a real file path (like `cross_project_dep` above) since the
// bug only reproduces with real sibling files on disk, not the stdin-piped
// single-file form `interp_test!` uses.
#[test]
fn use_transitive_then_direct_const() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/use_transitive_const/main.br");

    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));

    assert!(
        output.status.success(),
        "use_transitive_then_direct_const exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "16000\n0.5\n2");
}

interp_test!(ownership);
interp_test!(let_pattern);
interp_test!(environment_builtin);
interp_test!(result_compat);
interp_test!(multi_catch);
interp_test!(implicit_self);
interp_test!(nil_assign);
interp_test!(shadowing);
interp_test!(sibling_branch_local_type);
interp_test!(struct_spread);
interp_test!(default_rest);
interp_test!(tuple_string);
interp_test!(array_pop_remove);
interp_test!(optional_pop_tail_call);
interp_test!(closure_break);
interp_test!(transpiler_coerce);
interp_test!(pattern_some);
interp_test!(string_len_chars);
interp_test!(string_scenarios);
interp_test!(mixed_modulo);
interp_test!(range_unary);
interp_test!(closure_colon);
interp_test!(for_destructure);
interp_test!(numeric_separators);
interp_test!(task_timeout);
interp_test!(try_else_block);
interp_test!(throws_call_else_default);
interp_test!(collection_interp);
interp_test!(error_match);
interp_test!(fn_shorthand);
interp_test!(camel_to_snake);
interp_test!(qualifiers_actor);
interp_test!(lazy);
interp_test!(array_comprehension);
interp_test!(array_comp_iter);
interp_test!(callable_struct);
interp_test!(fixed_array);
interp_test!(labeled_array);
interp_test!(auto_ref_infer);
interp_test!(collections2);
interp_test!(join_handle);
interp_test!(select);
interp_test!(triple_string);
interp_test!(pipe);
interp_test!(inline_match);
interp_test!(supertraits);
interp_test!(type_cast);
interp_test!(int_literal_overflow_cast);
interp_test!(builtin_error_enum);
interp_test!(multi_variant_catch_dispatch);
interp_test!(type_def_typed_throws);
interp_test!(type_method_throws_untyped);
interp_test!(misc_scenarios_5);
interp_test!(ref_identity);
interp_test!(int_float_literal_compare);
interp_test!(float32_math_builtins);
interp_test!(pow_method_float_width);
interp_test!(float32_struct_method_math);
// Same gap as float32_struct_method_math above, but for a plain `let`-bound local
// variable computed from an unannotated arithmetic expression, in an ordinary
// (non-method) function — see tests/cases/float32_local_var_math.br's doc comment.
interp_test!(float32_local_var_math);
interp_test!(float16_array_literal_width_and_cast);
interp_test!(fixed_point_basic);
interp_test!(fixed_point_globals);
interp_test!(fixed_point_tuples);
interp_test!(fixed_point_collections);
interp_test!(typed_tuple_idents);
interp_test!(fixed_point_struct_fn);
interp_test!(fixed_point_members);
interp_test!(fixed_point_policies);
interp_test!(fixed_point_wide);
interp_test!(fixed_point_math);
interp_test!(float32_array_literal_width_and_cast);
interp_test!(interpreter_float32_assign);
interp_test!(float64_array_literal_width_and_cast);
interp_test!(optional_interp_numeric);
// Generic METHOD call via turbofish (`obj.method<T>(...)`, V1 monomorphization
// extension -- src/transpiler/monomorphize.rs's module doc comment). The
// interpreter erases type args for every generic call (see
// `eval_expr_generic_call`'s doc comment) and dispatches straight to
// `eval_expr_method_call` -- this proves that new `ExprKind::Field` callee arm
// actually calls the method (not a field-access error) rather than just
// compiling. Also covered on the transpiler side (both mode/threading
// combos) by `transpile_test!(monomorphize_method)` in tests/transpile.rs,
// which reuses the same fixture file.
interp_test!(monomorphize_method);
// Same interpreter-path proof, for a generic method (`describe<U>`) declared
// on an ALSO-generic struct (`Box<T>`) -- the struct's own `T` and the
// method's own separate `U` are both erased in the interpreter, so this only
// exercises dispatch, not specialization (that's `transpile.rs`'s job via
// `transpile_test!(monomorphize_method_on_generic_struct)`, same fixture file).
interp_test!(monomorphize_method_on_generic_struct);
// Same interpreter-path proof, for the OPTIONAL-CHAINED generic method call
// (`obj?.method<T>(...)`) -- the interpreter erases type args and dispatches
// via `eval_expr_optional_method_call`, proving the new `ExprKind::OptionalField`
// callee arm in `eval_expr_generic_call` short-circuits to nil / calls the
// method correctly, not just that it compiles. Also covered on the
// transpiler side by `transpile_test!(monomorphize_optional_method)` in
// tests/transpile.rs, which reuses the same fixture file.
interp_test!(monomorphize_optional_method);
// Same interpreter-path proof, for a generic method declared inside an `ext`
// block rather than directly on the struct's own body -- the interpreter
// erases type args and dispatches via `eval_expr_method_call` same as any
// other method call, so this only exercises dispatch (specialization is
// `transpile.rs`'s job via `transpile_test!(monomorphize_ext_method)`, same
// fixture file).
interp_test!(monomorphize_ext_method);
// Same interpreter-path proof, for a generic method declared directly on an
// enum.
interp_test!(monomorphize_enum_method);
interp_test!(top_level_const);
interp_test!(pub_top_level_const);
interp_test!(pub_top_level_const_unused);
// `pub let`/used-elsewhere `let` STRING constants -- unlike the scalar cases just above,
// promotion to a Rust module-level item requires a dedicated `top_level_let_is_string_literal`
// check (a plain scalar-literal check never matches a string). This run only proves the
// interpreter (entirely unaffected by transpiler promotion) evaluates it correctly -- unlike
// `pub_top_level_const_unused` above, every constant here HAS an in-file consumer
// (`is_add`/`is_sub`/`reveal_private` each read one across a function boundary), so
// `transpile.rs`'s single-crate `transpile_test!` run is what actually proves promotion: if
// the string stayed a `fn main()` local, those calls would fail to compile (E0425) rather
// than just produce a wrong runtime value.
interp_test!(pub_top_level_string_const);
// A struct field literally named `count` -- must never be hijacked by the
// `.length`/`.count` collection-length builtin. The interpreter's `get_field`
// was never affected (its Array/Set/Dict shortcuts are gated by value type,
// never reached for a struct/Object); this is here to lock that in.
// A stored field and a method may share a name: bare access reads the field,
// while call syntax dispatches the method. Method-first field lookup used to
// make the method's `self.uid` recursively call itself until stack overflow.
interp_test!(field_scenarios);
// String-interpolating a struct field whose type is an array (`[int]`,
// `[string]`, and one level of field chaining). The interpreter never had
// this bug (see tests/transpile.rs's registration for the real regression
// coverage) -- kept here anyway so the runtime values stay locked in.
// `.add()`/`.contains()`/`.remove()` on a `{T}` (Set) struct field, called both
// as a bare field name from inside the struct's own methods (`seen.add(x)`)
// and from outside it (`f.seen.contains(...)`). The interpreter never had this
// bug -- it only affected `--emit-rust` output, where the transpiler's
// set-method remapping (`add` -> `insert`) only recognized a bare local
// variable tracked in `set_vars`, not a struct field of Set type (see
// tests/transpile.rs's registration for the real regression coverage).
// Kept here anyway so the runtime values stay pinned down too.
interp_test!(struct_set_field_methods);
// `instance.remove(key)` called from outside a struct that has its own
// user-defined `remove(...)` method backed by a dict field. The interpreter
// never had this bug either -- it only affected `--emit-rust` output, where
// the call-site "remove" dispatch mistook the struct's own method for
// Vec::remove and wrapped its string argument in negative-index-wrapping
// usize codegen (see tests/transpile.rs's registration for the real
// regression coverage). Kept here anyway so the runtime values stay pinned
// down too.
interp_test!(struct_custom_remove_call_site);
// A `T?`-returning method/`let` whose value is a bare dict-index (`table[key]`,
// no `else` fallback) mis-transpiled to broken Rust in `--emit-rust` output
// (array-style `as usize` indexing double-wrapped in `Some(...)`) -- the
// interpreter (this test) never had the bug; kept here anyway so the runtime
// values stay pinned down too (see tests/transpile.rs's registration for the
// real regression coverage).
interp_test!(dict_index_optional_return);
interp_test!(dict_index_nil_context);
// Dict `[key]` indexing (read + write) with a string key, as a function
// parameter and as an implicit-self struct field. The interpreter (this
// test) never caught the underlying bugs -- both were only visible in
// `--emit-rust` output (see tests/transpile.rs's registration for the real
// regression coverage) -- kept here anyway so the runtime *values* stay
// pinned down too. See tests/cases/dict_string_key_index.br's own doc comment.
// `local_var.dict_field[key]` read through a struct-typed local OTHER than
// `self` (here a `for`-loop-bound value). The interpreter (this test) never
// caught the underlying bug -- it was `--emit-rust`-only codegen (see
// tests/transpile.rs's registration for the real regression coverage) --
// kept here anyway so the runtime values stay pinned down too. See
// tests/cases/dict_field_via_non_self_local.br's own doc comment.
interp_test!(dict_field_via_non_self_local);
// A top-level call-site borrow drop from a stale `inferred_qualifiers` name
// collision. The interpreter (this test) never caught this either -- it was
// a `--emit-rust`-only codegen bug (see tests/transpile.rs). See
// tests/cases/top_level_call_inferred_qualifier_leak.br's own doc comment.
interp_test!(top_level_call_inferred_qualifier_leak);
// A `var StructType` parameter must mutate the caller's variable directly
// (docs/CLAUDE.md: "changes are visible at the call site"), not a throwaway
// clone of it. The interpreter (this test) never caught this either -- it
// was a `--emit-rust`-only codegen bug (see tests/transpile.rs). See
// tests/cases/var_struct_param_mutation.br's own doc comment.

// `type def`/`type req` must
// parse inside an `enum` body, not just a `struct` body. Now registered in
// both tests/run.rs and tests/transpile.rs (see tests/cases/enum_type_def.br's
// own doc comment) -- the transpiler codegen gap for this is fixed too.
interp_test!(enum_type_def);
// An enum's type-level method's
// `throws Type:` clause must be wrapped in Result<T, E> by the transpiler,
// the same as a struct's already is (item 4). `boring run` side of this
// pairs with tests/transpile.rs's registration below.
interp_test!(enum_type_def_throws);
interp_test!(enum_type_methods_introspect);
// Reflection exchanges `FieldValue` under `boring run` as under `boring build`: the same
// fixtures as tests/transpile.rs.
interp_test!(type_var_introspect_set);
interp_test!(enum_type_methods_call);
interp_test!(introspect_thread_safety);
interp_test!(match_inline_guard_alt);
interp_test!(generic_type_method_call);

// Most dangerous of the four: a
// silent wrong-value bug, not a compile error: a two-branch
// `if let x = expr: A else: B` used as a nested (non-tail) expression used
// to always evaluate to `B`, and the same shape as a function's direct tail
// statement used to fail with an unrelated "return value discarded" error.
interp_test!(if_let_expr_nested);
interp_test!(if_let_expression);

// Unary `-` on a genuinely
// int64/int128-tagged value (as opposed to the generic untyped `Value::Int`)
// used to fail with "cannot negate Int64"/"cannot negate Int128".
interp_test!(tagged_int_negate);

// The interpreter's move-checker
// used to treat int64/int128-tagged scalars as non-Copy, wrongly raising
// "use of moved value" on a plain `let t = n` reuse, unlike the generic
// untyped `int`.
interp_test!(tagged_int_copy);
// Vec::first()/last() and HashMap::get(k) return Option<&T> in Rust; Boring's
// first()/last()/get() are documented as owned `T?`. Regression test for the
// transpiler double-wrapping an already-Option-shaped result in Some(...), and
// for `.cloned()` insertion producing owned values. Interpreter-side (this file)
// is the semantic baseline; `transpile_test!` below exercises the actual bug.
interp_test!(option_owned_methods);

// docs/interpreter-untagged-enum-fromjson-mismatch.md -- the interpreter's
// `fromJson<T>(s)` was a no-op stub (returned its string argument unparsed, for every
// `T`), and its `Display` for an enum payload used Display recursively where the
// compiled program uses derived `Debug`. Both fixed; all three fixtures are registered
// in tests/transpile.rs against the SAME .expected files, which is what pins the
// interpreter/compiled parity these bugs were about.

// tests/cases/json_serde_rename.br's own doc comment covers the two `@derive(Serialize,
// Deserialize)` transpiler bugs it pins; it was transpile-only because the interpreter's
// `json(v)` was still a stub printing its own Value repr instead of real JSON (see
// eval_json in src/interpreter/json.rs). Now that `json(v)` really serializes, this
// registers here too, against the same .expected file as tests/transpile.rs.
interp_test!(json_scenarios);
// Same case as the transpile_test of the same name: serde's internally / adjacently tagged
// enum representations (`@serde(tag)`, `@serde(tag, content)`) must agree byte-for-byte.
interp_test!(json_serde_tagged_enums);

// Same case as the transpile_test of the same name: bare optional-payload variant constructors.
interp_test!(enum_variant_optional_payload_ctor);
interp_test!(enum_recursive_optional_payload);
interp_test!(json_single_letter_type_names);

// docs/try-wrap-double-handling-bug.md -- transpiler-only until now, because its
// `fromJson<Thing>` lines depended on the interpreter's stub. With a real `fromJson`
// the interpreter matches the compiled output byte-for-byte, so the same .expected
// file is pinned for both backends. (Its sibling tests/cases/json_serde_rename.br
// stays transpiler-only: the interpreter's `json(v)` *serializer* is still a stub.)

// docs/self-field-loop-match-borrow-bug.md -- transpiler-only bug (the interpreter
// never had a borrow-checker to violate: bare/implicit self-field reads always just
// worked dynamically). Registered here too since the interpreter's output is the
// semantic baseline `transpile_test!` below is pinned against.
interp_test!(self_field_loop_match_borrow);
interp_test!(match_outer_subject_in_loop);
interp_test!(match_payload_clone);
interp_test!(if_let_payload_clone);
interp_test!(match_ref_payload);
interp_test!(optional_variant_pattern);
interp_test!(int_uint_coerce);

// Regression: named qualifier groups ('one/'many/'mut/'req) on a function
// parameter -- see tests/cases/qualifier_group_param.br's doc comment and the
// matching `transpile_test!` in tests/transpile.rs for the parser-level bug.
interp_test!(qualifier_group_param);
interp_test!(qualifier_group_local_caller);
interp_test!(cast_scenarios);
interp_test!(if_else_cast_numeric);
interp_test!(nested_numeric_cast);
interp_test!(unresolved_field_cast_numeric);

// Regression: `boring run` (the interpreter) had the analogous bug to the
// transpiler's `in_instance_setter` recursion guard (see
// tests/setter_param_shadows_field.rs and this shared .br case's own doc
// comment) -- the instance-setter-dispatch code in
// src/interpreter/methods.rs had no check for "are we already executing
// this exact setter", so a setter whose parameter is named like the field
// it assigns (`set balance(balance): self.balance = balance`) recursed into
// itself forever, aborting with a stack overflow instead of printing `42`.
interp_test!(setter_param_shadows_field);

// Regression: the checker's `mut 'shared`/`mut 'static` rejection
// (type_has_shared/type_has_static in src/checker/mod.rs) used to recurse into
// `Type::Array`, wrongly treating `mut [T] arr`'s *structural* mutation
// (push/pop on the array itself) as if it were trying to unlock content
// mutation on a `'shared`/`'static` element — rejecting `mut [Point'shared]
// arr = []`/`mut [Point'static] arr = []`, which are valid and compile fine.
interp_test!(mut_array_shared_element);

// A `mut [T]`/`mut {K=V}` parameter lends the caller's content: the callee's writes are visible
// to the caller, for a free function and a struct method alike (a method call used to lose
// them), including through a struct-field argument. Same case as the transpile_test of the
// same name -- both backends must print the identical output.
interp_test!(mut_collection_param);
interp_test!(dyn_struct_fields_optional);
interp_test!(dyn_struct_transitive_iflet);
interp_test!(dyn_return_borrowed_field_req_trait);
interp_test!(trait_param_forward_method_field_name_clash);
interp_test!(dyn_return_borrowed_field_shared);
interp_test!(shared_dyn_local_call);
interp_test!(shared_dyn_tree_copy);
interp_test!(shared_dyn_def_trait_stays_boxed);

// Same case as the transpile_test of the same name (a `mut`/`var mut` collection passed by value is
// never invalidated for the caller) -- the interpreter must print the identical output.

// Same case as the transpile_test of the same name (last-use move analysis) -- identical output.
interp_test!(misc_scenarios_8);
interp_test!(misc_scenarios);
interp_test!(destructured_slice_by_value_reuse);
interp_test!(assert_eq_call_field_length);
interp_test!(lend_and_read_same_local_lock_wrapper);
// Interpreter side of tests/actor_field_arg_no_deadlock.rs (the compiled binaries run under a
// timeout there, since a regression is a hang) -- identical output.
interp_test!(actor_field_arg_no_deadlock);

// Same for a `mut` user-struct parameter (free function and struct method): the callee's field
// writes are visible to the caller. Same case as the transpile_test of the same name.
interp_test!(mut_scenarios);

// Same for a `mut` parameter of an associated function (`type def`): the callee's writes are
// visible to the caller. Same case as the transpile_test of the same name.
interp_test!(mut_param_type_method);

// A struct method's `var` out-param rebinds the caller's variable under `boring run` too (the
// interpreter used to propagate only a free function's). Same case as the transpile_test.
interp_test!(method_var_param);
interp_test!(var_param_labeled_reorder);
interp_test!(var_param_labeled_reorder_method);

// A `mut` argument lent to a method of a DIFFERENT receiver (disjoint fields / distinct locals) is
// valid Rust and stays accepted; the same case is compile+run in tests/transpile.rs. Its rejected
// counterparts (the argument inside the receiver's own object) are tests/lend_own_field_build_fails.rs.
interp_test!(lend_disjoint_receiver_ok);

// ── Error / rejection tests ──────────────────────────────────────────────────

// `use boring.<module>` for an unrecognized module name is a hard error,
// unlike the generic filesystem `use` loader's silent no-op (which assumes
// a native Rust module — not applicable to `boring`, never a real crate).
error_test!(error_unknown_boring_stdlib_module);
error_test_exact!(error_undefined_var);
error_test_exact!(error_uncaught_throw);
error_test_exact!(error_move_source);
error_test_exact!(error_immutable_param);
error_test_exact!(error_immutable_let);
// A lent `mut` struct/collection parameter cannot be stored in a member by bare name (`kept = p`,
// `all.push(p)`): the interpreter aliased, the transpiled Rust silently cloned. `.clone()` is explicit.
error_test!(error_mut_param_store);
error_test!(error_mut_param_store_actor_trait);
error_test!(error_mut_param_store_actor_trait_xfile);
error_test!(error_mut_param_store_shared);
error_test!(error_mut_param_store_actor_elems);
error_test!(error_actor_param_field_arg);
// Unhashable set elements / dict keys (a float field, an `'actor` element) are checker errors.
error_test!(error_struct_set_float_elem);
error_test!(error_set_actor_elem);
error_test!(error_enum_set_float_elem);
error_test!(error_struct_set_transient_elem);
// Same check for an unannotated set/dict literal whose element/key is a struct constructor call.
error_test!(error_set_literal_float_elem);
error_test!(error_dict_literal_float_key);
interp_test!(ok_set_literal_hashable_ctor);
interp_test!(mut_param_store_clone);
interp_test!(mut_param_store_actor);
interp_test!(mut_param_store_actor_infer);
interp_test!(mut_param_store_actor_infer_obj);
interp_test!(mut_param_store_actor_infer_elems);
interp_test!(qualified_member_store);
interp_test!(managed_owned_member_read);
interp_test!(managed_owned_member_call);
interp_test!(actor_collection_element_access);
interp_test!(managed_owned_param_push);
interp_test!(mut_elem_alias);
interp_test!(mut_elem_local_bind_not_alias);
interp_test!(struct_set_dict_key);
interp_test!(struct_transient_hash);
interp_test!(struct_value_eq);
interp_test!(enum_set_dict_key);
interp_test!(empty_set_default_struct_elem);
interp_test!(method_param_borrow);
interp_test!(method_param_borrow_xfile_main);
interp_test!(method_param_borrow_def);
// A bare `var` collection (local or parameter) is rebindable only: `.push()`/`v[i] = x`/`d[k] = x`/
// `s.add()` need `mut`/`var mut` — same content-mutation rule user structs follow.
error_test_exact!(error_var_collection_content_mutation);
// `self.bump(inner)` -- a field of `self` lent to a `mut` parameter of a method of `self` -- is two
// overlapping `&mut` borrows in the generated Rust; rejected at the Boring source (see also
// tests/lend_own_field_build_fails.rs for the other shapes and `boring build`).
error_test_exact!(error_lend_own_field_to_self_method);
error_test_exact!(error_immutable_guard_let_field);
error_test_exact!(error_immutable_if_let_field);
error_test_exact!(error_immutable_loop_var);
error_test_exact!(error_mut_shared);
error_test_exact!(error_lazy_assign);
error_test_exact!(error_lazy_regular_assign);
error_test_exact!(error_conformance_missing);
error_test_exact!(error_must_use);
error_test_exact!(error_array_comp_nonzero);
error_test!(error_array_comp_iter_non_array);
error_test!(error_field_mut_reassign);
error_test!(error_default_rest_spread_conflict);
error_test!(error_default_rest_positional_conflict);
// The checker never walked `init`/`set`/`as`/trait-default bodies at all
// (src/checker/mod.rs's `check_struct`/`check_enum`/`check_ext`/`check_item`)
// — see tests/cases/error_immutable_local_in_init.br's own doc comment.
error_test!(error_immutable_local_in_init);

// INT_MIN / -1, INT_MIN % -1, and -INT_MIN all overflow i64 — the interpreter
// must raise a clean RuntimeError, not panic the process (audit finding #1).
error_test!(error_int_min_div_neg1);
error_test!(error_int_min_rem_neg1);
error_test!(error_int_min_neg);

// arr[i].min()/.max()/.swap()/.cas() must reject a wrong argument count
// cleanly, not panic on a raw args[0]/args[1] index (audit finding #2).
error_test!(error_index_atomic_method_arity);

// Negative counts to "x".repeat(n)/array-fill/-alloc/-comp must clamp to 0,
// not wrap to a huge usize and attempt a gigantic allocation (finding #3).
interp_test!(negative_count_no_oom);
// An unchecked block/grid thread-count product must raise a clean
// RuntimeError, not overflow usize or attempt an unbounded allocation
// (finding #3).
error_test!(error_kernel_thread_cap);
error_test!(error_kernel_unknown_member);
error_test!(error_array_fill_alloc_cap);
error_test!(error_array_alloc_cap);
error_test!(error_array_comp_cap);
error_test!(error_string_repeat_cap);

// `let int? x = compute()` where `compute` is `throws` but returns a plain
// (non-Optional) type — the interpreter path (`boring run`) for this file,
// see tests/transpile.rs's `optional_let_throws_non_optional_return` for the
// transpiler-side real-compile regression (audit finding #6).

// `guard let ... else: panic(...)` inside a `throws` function — the
// interpreter path (`boring run`) for this file, see tests/transpile.rs's
// `guard_let_else_panic_throws` for the transpiler-side real-compile
// regression (`else` clause of `let...else` does not diverge, E0308).
interp_test!(guard_let_else_panic_throws);

// Bare (non-`self.`-prefixed) field assignment in init() — the interpreter
// path (`boring run`) for these files, see tests/transpile.rs's
// `init_bare_field_assign`/`init_bare_field_assign_qualified` for the
// transpiler-side real-compile regression (`emit_init`'s general-case
// zero-prefill emitting `Default::default()` for non-`Default` field types).

// A plain function call to an `'owned` parameter is not a move — the
// interpreter (`boring run`) path for these files, see tests/transpile.rs's
// `owned_call_arg_no_double_box`/`new_owned_no_double_or_missing_box` for the
// transpiler-side regressions. `boring run` used to invalidate the caller's
// variable after ANY call to a function with a matching `'owned` parameter
// regardless of `mut`/`var` (`src/interpreter/eval_expr.rs`'s
// `eval_expr_call`), so the second call in each of these files used to fail
// with "undefined variable" instead of matching `boring build`'s clone
// semantics (source stays usable, prints the same value twice).
interp_test!(owned_call_arg_no_double_box);
interp_test!(new_owned_no_double_or_missing_box);

// Trailing array-block sugar (docs/book.md, "Trailing array-block sugar") —
// generalizes the existing trailing-closure sugar to a trailing `[dyn Trait]`
// array argument. See src/parser/parse_array_block.rs and
// src/desugar_array_block.rs for the implementation.
interp_test!(misc_scenarios_2);
interp_test!(closure_block_for_loop);
interp_test!(fn_field_forwarded_to_ctor);
interp_test!(fn_param_bare_type);
interp_test!(array_block_flat);
interp_test!(array_block_nested);
interp_test!(array_block_if);
interp_test!(array_block_for);
interp_test!(inline_ctor_field_method_call);
interp_test!(array_block_keyed_for);
interp_test!(array_block_keyed_for_identifiable);
interp_test!(view_state_lowering);
interp_test!(view_state_array_methods);
interp_test!(view_state_empty_set);
interp_test!(view_state_set_dict_mutation);
interp_test!(view_body_lowering);
interp_test!(view_runtime_methods);
interp_test!(view_state_owner_report);
interp_test!(view_bind_owner_report);
interp_test!(view_sited_blocks);
interp_test!(view_props);
interp_test!(view_actions);
interp_test!(view_bind_slot_field_hop);
interp_test!(implicit_self_actor_field_alias);
interp_test!(view_lifecycle_actions);
interp_test!(view_state_seed_values);
interp_test!(view_env_provide);
interp_test!(view_env_closure_capture);
interp_test!(view_env_shapes);
interp_test!(view_scenarios);
interp_test!(view_array_block_closure_arg);
interp_test!(view_bind_env);
interp_test!(actor_scenarios);
interp_test!(view_state_string_split);
interp_test!(view_env_only);
error_test!(view_bind_literal_arg);
error_test!(view_bind_projection_no_key);
error_test!(view_bind_without_ui);
error_test!(view_state_shadow);
error_test!(view_state_no_initializer);
error_test!(array_block_keyed_for_float_key);
interp_test!(view_decl_parse);
error_test!(array_block_keyed_for_imperative);
interp_test!(array_block_labeled_args);
interp_test!(array_block_trailing_closure_regression);
interp_test!(array_block_flat_transpile);
interp_test!(array_block_multiline_closure_arg);
interp_test!(array_block_multiline_closure_arg_transpile);
interp_test!(implicit_self_field_over_global);
interp_test!(fn_field_bare_call);
interp_test!(array_move_remove_indices);
interp_test!(array_block_for_transpile);
error_test!(array_block_wrong_type);
error_test!(error_dot_variant_unknown);
error_test!(trait_downcast_not_implementor);

// A multiline trailing closure/trailing body used as a bare expression-statement
// (not a `let`/`var` RHS, not a `return` value) used to fail to parse when
// followed by another statement in the same block ("expected newline, got
// <token>") — see tests/cases/trailing_body_bare_stmt_multiline.br's own header
// comment and `ends_with_multiline_trailing_closure` in src/parser/parse_stmt.rs.
interp_test!(trailing_body_bare_stmt_multiline);

// Resolution redesign (src/desugar_array_block.rs's decision table): the
// disambiguation between collect/tail/closure-literal/error is now driven
// by resolving the callee against this file's own signature table, not by
// the callee's casing — see src/parser/parse_array_block.rs's module doc
// comment for the full write-up of why the old uppercase-led gate was
// wrong, and this crate's final report for the fix.
interp_test!(array_block_lowercase_collect);
interp_test!(array_block_tail_fn_last_param);
interp_test!(array_block_closure_literal_block);

// Regression: an inline `let v = if cond: a else: b` (or `let v = match ...`)
// immediately followed on the next line by a tail expression starting with
// `(`/`[` used to get fused onto the if/else (or match) expression as a
// call/index/tuple, because `parse_if_stmt`/`parse_match_stmt`'s inline-arm
// lookahead eagerly consumed the statement's trailing newline. See
// tests/cases/inline_if_else_next_line_postfix.br's own doc comment and
// `parse_postfix_inner` in src/parser/parse_expr.rs for the fix. Paired with
// tests/transpile.rs's registration for the real-`cargo build` side (the
// original bug's actual failure mode there was a compile error, not a wrong
// value).
interp_test!(inline_if_else_next_line_postfix);
interp_test!(return_if_expression);

// Regression: `instantiate_kernel_struct` (the kernel-struct constructor path,
// eval_gpu.rs) used to bind `init()` params and copy field values straight
// from the init env, without the param-type coercion an ordinary struct's
// `init` gets for free by running through `call.rs`'s `call_function`. A
// `[float32]` field constructed from untyped float literals therefore stayed
// `Value::Float64` under `boring run`'s kernel-simulation path, and a math
// method taking an argument (`.powf`, `.atan2`, `.log`, `.clamp`) on an
// explicitly float32-typed value hard-errored with "pow: argument must be a
// number" — while the real compiled build was always correct, since Rust's
// static typing gives the literal the right width regardless. See
// tests/cases/kernel_float32_math_method_args.br's own doc comment and
// CHANGELOG.md.
interp_test!(kernel_float32_math_method_args);

// Regression: `arr[i] = <bare literal>` (in `assign`'s `ExprKind::Index` arm
// and its `try_fast_array_index_assign` fast path, src/interpreter/methods.rs)
// wrote the literal's default-width value (`Value::Int`/`Value::Float64`)
// straight into the slot with no coercion, even when the array's other
// elements already carried a narrower declared type (e.g. `Value::Float32`,
// coerced there earlier by construction). A later arithmetic op mixing that
// slot with a genuine narrow-typed value then hard-errored ("cannot multiply
// Float32 and Float") under `boring run` — a general array-index-assignment
// gap, not kernel-specific, but most visible in kernel code since kernel
// arithmetic is strict about mixing numeric widths. Fixed via
// `coerce_array_elem_literal` (src/interpreter/exec.rs), which uses the
// slot's own pre-existing value as a type witness. See
// tests/cases/kernel_float32_array_index_literal_assign.br's own doc comment
// and CHANGELOG.md.
interp_test!(kernel_float32_array_index_literal_assign);

// Kernel simulation memory: every simulated thread owns a private copy of each field, so the
// footprint is live threads x field size x `size_of::<Value>()`. See the case's own header, the
// block-permit comment in `run_kernel_parallel` (src/interpreter/eval_gpu.rs) and the
// `value_stays_small` unit test.
interp_test!(kernel_sim_many_threads_big_field);
interp_test!(kernel_aux_method_return_type_first);
interp_test!(kernel_aux_method_fast_path);

// Ordinary (non-kernel) struct construction/field-assignment never coerced
// field values to their declared field type under `boring run` — see each
// case's own doc comment and CHANGELOG.md.
interp_test!(struct_field_scalar_coercion_no_init);
interp_test!(struct_field_array_coercion_explicit_init);
interp_test!(struct_field_scalar_coercion_init_shortcut);
interp_test!(struct_field_scalar_coercion_method_assign);

// Interpreter parity with the transpiler numerical fixtures.
interp_test!(pow_method_int_unaffected);
interp_test!(pow_method_int_exponent_var);

interp_test!(numeric_method_parity);

interp_test!(conditional_cast_boundaries);

interp_test!(collection_named_methods);

// Same cases as the transpile_tests of the same name -- both backends print identical output.
interp_test!(misc_scenarios_4);
interp_test!(array_param_length_only);
interp_test!(shared_dyn_array_param_returned);
interp_test!(var_mut_collection_ok);

// A single-uppercase-letter struct name (`struct M`) parses its uses as `Type::TypeParam`;
// see tests/cases/single_letter_struct_holds_dyn.br.

interp_test!(parse_scenarios);
interp_test!(misc_scenarios_9);
interp_test!(view_callbacks_capture_state_handles);
interp_test!(view_callback_self_method_with_children);
interp_test!(clone_deep_copy);
interp_test!(trait_object_no_rebox);
interp_test!(trait_object_fallback_optional);
interp_test!(misc_scenarios_3);
interp_test!(fn_field_optional_call);
interp_test!(fn_handle_pass_and_str_arg);
interp_test!(fn_scenarios);
interp_test!(optional_scenarios);
interp_test!(closure_scenarios);
interp_test!(len_int_return);
interp_test!(width_scenarios);
interp_test!(cast_scenarios_2);
interp_test!(string_call_cast_parse);
interp_test!(index_scenarios);
interp_test!(trait_downcast);
interp_test!(trait_downcast_build);
interp_test!(trait_default_string_forward);
interp_test!(trait_borrow_contract_impls);
interp_test!(throws_scenarios);
interp_test!(lend_and_read_same_local);
interp_test!(last_use_move);
interp_test!(var_struct_param_mutation);
interp_test!(bytes_array_field_and_param_reuse);

// Multi-line closure whose body is only `pass`, as a struct-ctor argument: `// pass` used to
// swallow the closing delimiters on the flattened closure line.
interp_test!(closure_pass_body_struct_arg);
interp_test!(unresolved_receiver_user_method_name);

// Labelled generic arguments (`Pair<K = int, V = string>`): see tests/cases/labelled_generics.br.
interp_test!(labelled_generics);

// Labelled generic arguments naming parameters declared in other files (a `[deps]` project and
// a sibling `use`): the same program `transpile_project_test!(labelled_generics_xfile)` builds.
#[test]
fn labelled_generics_xfile() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/labelled_generics_xfile/src/main.br");

    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));

    assert!(
        output.status.success(),
        "labelled_generics_xfile exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "1\none\n7\n5");
}

// Qualifier parameters (`Board<elem'actor>`): the interpreter ignores qualifiers, so it runs the
// same program `transpile_test!(qualifier_params)` builds.
interp_test!(qualifier_params);

// Qualifier arguments inferred at construction: the interpreter erases them, so it runs the
// program `transpile_test!(qualifier_infer)` builds.
interp_test!(qualifier_infer);

// Defaults and chained qualifiers of qualifier parameters: erased by the interpreter, so it runs
// the program `transpile_test!(qualifier_defaults_chains)` builds.
interp_test!(qualifier_defaults_chains);

// Same program as `transpile_test!(qualifier_enclosing)`: the interpreter erases the parameters.
interp_test!(qualifier_enclosing);
interp_test!(qualifier_enclosing_chains);
interp_test!(qualifier_fns);
interp_test!(qualifier_fns_cascade);
interp_test!(qualifier_fns_methods);
interp_test!(qualifier_gaps_calls);
interp_test!(qualifier_gaps_enums);
interp_test!(qualifier_gaps_headers);
interp_test!(qualifier_gaps_suffix);
interp_test!(managed_owned_local_arg);

// The project `transpile_project_test!(qualifier_defaults_xfile)` builds, run by the interpreter.
#[test]
fn qualifier_defaults_xfile() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/qualifier_defaults_xfile/src/main.br");
    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));
    assert!(
        output.status.success(),
        "qualifier_defaults_xfile exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "2 3\n41\n9\n2 1");
}

// The project `transpile_project_test!(qualifier_enclosing_xfile)` builds, run by the interpreter.
#[test]
fn qualifier_enclosing_xfile() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/qualifier_enclosing_xfile/src/main.br");
    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));
    assert!(
        output.status.success(),
        "qualifier_enclosing_xfile exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "5 6\n43\n0 0");
}

// The project `transpile_project_test!(qualifier_fns_xfile)` builds, run by the interpreter.
#[test]
fn qualifier_fns_xfile() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/qualifier_fns_xfile/src/main.br");
    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));
    assert!(
        output.status.success(),
        "qualifier_fns_xfile exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "1 2 4\n3 6\n2\n3");
}

// The project `transpile_project_test!(qualifier_gaps_xfile)` builds, run by the interpreter.
#[test]
fn qualifier_gaps_xfile() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/qualifier_gaps_xfile/src/main.br");
    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));
    assert!(
        output.status.success(),
        "qualifier_gaps_xfile exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "holder 1\na empty\nb full 4\nwrap 1 2\n13");
}

// The project `transpile_project_test!(qualifier_params_xfile)` builds, run by the interpreter.
#[test]
fn qualifier_params_xfile() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/qualifier_params_xfile/src/main.br");

    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));

    assert!(
        output.status.success(),
        "qualifier_params_xfile exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "2\n4\n40\n5\nfull 9");
}

// The project `transpile_project_test!(qualifier_infer_xfile)` builds, run by the interpreter.
#[test]
fn qualifier_infer_xfile() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/qualifier_infer_xfile/src/main.br");

    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));

    assert!(
        output.status.success(),
        "qualifier_infer_xfile exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "3\n40\n5\nfull 9");
}

#[test]
fn private_fn_module_isolation() {
    let bin = env!("CARGO_BIN_EXE_boring");
    let br_file = Path::new("tests/cases/private_fn_module_isolation/main.br");
    let output = Command::new(bin)
        .arg(br_file)
        .output()
        .unwrap_or_else(|e| panic!("failed to run boring: {}", e));
    assert!(
        output.status.success(),
        "private_fn_module_isolation exited with error:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    assert_eq!(actual.trim_end(), "true true");
}
error_test!(error_task_param_in_sync_fn);

// Interpreter/transpiler parity: cases `boring build` already ran and `boring run` rejected or
// ran differently (local function overloads, `[T]{}`, the array mutators of the book's
// content-mutation list, `fold`, string aliases, `toString`, int/float scalar methods).
interp_test!(free_fn_overloading);
interp_test!(optional_reuse_and_array_concat);
interp_test!(local_fn_overload_repeat);
interp_test!(typed_empty_array);
interp_test!(interp_builtin_parity);

// Interpreter/transpiler parity, second pass: every remaining `tests/cases` fixture with an
// `.expected` file whose `boring run` output already matched it, but that only `tests/transpile.rs`
// registered. What stays transpile-only calls into Rust the interpreter has no access to:
// the external-type
// projects (`ext_*`, `clear_color_construct`, `text_color_construct`: Bevy types).
interp_test!(actor_collection_field_ops);
interp_test!(actor_field_alias_assign);
interp_test!(actor_guard_camel_case_method);
interp_test!(actor_guard_shared_return_qualifier);
interp_test!(actor_scenarios_2);
interp_test!(actor_slot_double_read);
interp_test!(api_attribute);
interp_test!(array_index_as_cast);
interp_test!(atomic_explicit_ops);
interp_test!(atomic_promotion_actor);
interp_test!(atomic_promotion_binding_permission_regression);
interp_test!(atomic_promotion_suppressed_with);
interp_test!(builtin_name_user_members);
interp_test!(closure_self_mutating_method);
interp_test!(const_promotion_known_fn);
interp_test!(discard_pop_statement);
interp_test!(dollar_after_unbalanced_brace);
interp_test!(dollar_string);
interp_test!(enum_variant_shadow);
interp_test!(external_method_vs_user_trait_name);
interp_test!(external_non_clone_collection);
interp_test!(fixed_point_tuple_slots);
interp_test!(float_math_builtins_width_all);
interp_test!(fn_scenarios_2);
interp_test!(for_string_membership_early_exit);
interp_test!(for_var_shadows_float_local);
interp_test!(global_assign_rhs_reads_global);
interp_test!(guard_let_cast_struct_field);
interp_test!(if_let_dict_index_no_else);
interp_test!(if_let_scope_exit_reuse);
interp_test!(implicit_generics_calls);
interp_test!(implicit_generics_defaults);
interp_test!(implicit_generics_fields);
interp_test!(implicit_generics_literals);
interp_test!(implicit_generics_methods);
interp_test!(implicit_generics_params);
interp_test!(implicit_generics_selfref);
interp_test!(implicit_generics_specialise);
interp_test!(implicit_generics_specialise_ext);
interp_test!(implicit_generics_specialise_fields);
interp_test!(implicit_generics_specialise_methods);
interp_test!(implicit_generics_specialise_mod);
interp_test!(implicit_generics_specialise_slot);
interp_test!(implicit_generics_struct_params);
interp_test!(implicit_generics_view);
interp_test!(implicit_generics_written_args);
interp_test!(implicit_self_length_nontail);
interp_test!(index_cast_expr);
interp_test!(infer_return_types);
interp_test!(infer_return_types_overloads);
interp_test!(init_bare_trait_param);
interp_test!(init_owned_trait_param);
interp_test!(inject_di);
interp_test!(interp_escaped_quote_hole);
interp_test!(labeled_scenarios);
interp_test!(lock_handle_field_argument);
interp_test!(match_subject_reused_in_arm);
interp_test!(method_overloading);
interp_test!(misc_scenarios_11);
interp_test!(misc_scenarios_6);
interp_test!(misc_scenarios_7);
interp_test!(monomorphize_cross_file_borrow_main);
interp_test!(monomorphize_cross_file_main);
interp_test!(monomorphize_mut_arg);
interp_test!(monomorphize_qualified_arg);
interp_test!(monomorphize_qualified_infer);
interp_test!(monomorphize_struct);
interp_test!(mut_elem_alias_script);
interp_test!(mut_scenarios_2);
interp_test!(narrowing_cast_if_let);
interp_test!(observed_qualifier);
interp_test!(oversized_scenarios);
interp_test!(owned_ctor_arg_no_double_box);
interp_test!(owned_operator_rhs_no_double_box);
interp_test!(pointee);
interp_test!(positional_ctor_qualified_fields);
interp_test!(positional_ctor_task_fields);
interp_test!(qualified_scenarios);
interp_test!(raw_apostrophe_string);
interp_test!(raw_single_quote_string);
interp_test!(reserved_word_identifiers);
interp_test!(self_mutating_call);
interp_test!(shared_return_callsite_no_double_wrap);
interp_test!(singleton_di);
interp_test!(static_di);
interp_test!(string_collection_literals);
interp_test!(task_local_to_task_param);
interp_test!(trait_shared_array_inferred_push);
interp_test!(cast_lt_comparison);
interp_test!(try_prefix_in_cond_clause_noparen);
interp_test!(typed_catch_match_error);
interp_test!(untyped_top_level_int_const);
interp_test!(var_mut_param_forwarded);
interp_test!(var_param_free);
interp_test!(view_generic_multi);
interp_test!(view_scenarios_2);
interp_test!(view_state_param_stays_lent);
interp_test!(interp_builtin_parity_2);
interp_test!(build_builtin_parity);

error_test!(error_nested_optional_first);
error_test!(error_nested_optional_find_field);

error_test!(error_nested_optional_pop);
error_test!(error_nested_optional_dict_get);
interp_test!(optional_array_discarded_pop);
interp_test!(optional_elem_contains);
interp_test!(misc_scenarios_10);
interp_test!(mem_places);
error_test!(error_nested_optional_dict_get_default);

error_test!(error_optional_into_plain_let);
error_test!(error_optional_into_plain_return);
error_test!(error_optional_into_plain_first);
error_test!(error_try_optional_not_throws);
interp_test!(optional_builtin_stored);
interp_test!(optional_hole_untyped_let);
interp_test!(optional_reassign_untyped_var);
interp_test!(dict_untyped_index_optional_arg);
interp_test!(optional_if_coercion);
interp_test!(indexed_lock_field_read);
interp_test!(param_qual_nested_slice);
interp_test!(param_returned_via_alias);
interp_test!(borrowed_param_compare);
interp_test!(mut_param_forwarded);
interp_test!(optional_match_arm_return);
interp_test!(guard_enum_payload_binding);
interp_test!(guard_task_enum_payload_binding);
interp_test!(match_ref_copy_payload_name_clash);
interp_test!(string_pattern_borrowed_payload);
interp_test!(optional_let_in_arm);
