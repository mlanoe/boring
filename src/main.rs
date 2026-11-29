// Copyright (C) 2026 MickaÃ«l LANOÃ‹
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of Boring.
// Boring is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// See the LICENSE file at the project root for the full text.

// Signal is used for interpreter control flow; boxing Value variants would add heap allocations in the hot loop
#![allow(clippy::result_large_err)]

pub mod errors;
pub mod lexer;
pub mod ast;
pub mod fixed;
pub mod fixed_math_core;
pub mod fixed_wide_core;
#[cfg(test)]
mod fixed_wide_vectors;
pub mod parser;
pub mod infer_param_generics;
pub mod specialize_untyped;
pub mod show_types;
pub mod bri;
pub mod api_snapshot;
pub mod infer_return_types;
pub mod infer_actor_params;
pub mod infer_actor_elems;
pub mod infer_ecs_components;
pub mod qual_infer;
pub mod desugar_labeled_array;
pub mod desugar_inline_kernel;
pub mod desugar_tensor_fields;
pub mod desugar_tensor_quals;
pub mod desugar_array_block;
pub mod desugar_inject;
pub mod desugar_view_modifiers;
pub mod desugar_gpu_optional;
pub mod desugar_gpu_struct;
pub mod view_perm;
pub mod ast_walk;
pub mod escape_keyword_fields;
pub mod downcast;
pub mod lower_view;
pub mod interpreter;
pub mod checker;
mod git_deps;
mod multi_bench;
#[cfg(test)]
#[allow(dead_code)]
mod multi_policy;
#[cfg(test)]
#[allow(dead_code)]
mod multi_unified;
mod multi_target;
mod semver;
pub mod stdlib_embed;
pub mod transpiler;
pub mod validator;
mod tensor_formats;

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process;

// â”€â”€â”€ Diagnostics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

struct Ansi { on: bool }
impl Ansi {
    fn new() -> Self { Self { on: std::io::stderr().is_terminal() } }
    fn red(&self, s: &str)    -> String { if self.on { format!("\x1b[31;1m{s}\x1b[0m") } else { s.to_string() } }
    fn blue(&self, s: &str)   -> String { if self.on { format!("\x1b[34;1m{s}\x1b[0m") } else { s.to_string() } }
    fn dim(&self, s: &str)    -> String { if self.on { format!("\x1b[2m{s}\x1b[0m")    } else { s.to_string() } }
    fn bold(&self, s: &str)   -> String { if self.on { format!("\x1b[1m{s}\x1b[0m")    } else { s.to_string() } }
    fn yellow(&self, s: &str) -> String { if self.on { format!("\x1b[33;1m{s}\x1b[0m") } else { s.to_string() } }
}


/// Print a Rust-style diagnostic with source context.
///
/// ```text
/// error: <message>
///  --> path/to/file.br:5:3
///   |
/// 5 | let z = x + y
///   |   ^
/// ```
fn report_error(path: &Path, source: &str, line: usize, col: usize, len: usize, message: &str) {
    let (path, source, line) = errors::resolve_merged_line(path, source, line);
    let (path, source) = (path.as_path(), source.as_str());
    let c = Ansi::new();
    eprintln!("{} {}", c.red("error:"), c.bold(message));
    if line == 0 {
        eprintln!(" {} {}", c.blue("-->"), path.display());
        return;
    }
    let col_s = if col > 0 { format!(":{}", col) } else { String::new() };
    eprintln!(" {} {}:{}{}", c.blue("-->"), path.display(), line, col_s);
    let width = line.to_string().len();
    let pad   = " ".repeat(width);
    eprintln!("{} {}", pad, c.dim("|"));
    let src_line = source.lines().nth(line.saturating_sub(1)).unwrap_or("");
    eprintln!("{} {} {}", c.dim(&line.to_string()), c.dim("|"), src_line);
    if col > 0 {
        let underline = "^".repeat(len.max(1));
        eprintln!("{} {} {}", pad, c.dim("|"), c.red(&format!("{}{}", " ".repeat(col.saturating_sub(1)), underline)));
    } else {
        eprintln!("{} {}", pad, c.dim("|"));
    }
}

/// Runs `desugar_array_block` and reports+exits on its (rare) resolution
/// error the same way every other pipeline stage here does, via
/// `report_error`. Reused across every `boring run`/`boring build` entry
/// point below — see `desugar_array_block`'s own module doc comment for what
/// this pass does and why it can fail.
fn desugar_array_block_or_exit(path: &Path, source: &str, program: ast::Program) -> ast::Program {
    // Imported callables (sibling files, `[deps]`, stdlib) take part in resolution. A `[deps]`
    // error is deliberately not reported here — the pass that consumes the same map right
    // after (`desugar_inject_or_exit`'s caller) already reports it with its own diagnostic.
    let deps = find_project_root(path)
        .and_then(|root| {
            let toml_src = std::fs::read_to_string(root.join("boring.toml")).ok()?;
            BoringToml::parse(&toml_src).resolve_deps(&root).ok()
        })
        .unwrap_or_default();
    match desugar_array_block::desugar_array_block_with_imports(program, path.parent(), &deps) {
        Ok(p) => p,
        Err(e) => {
            report_error(path, source, e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    }
}

/// Runs `desugar_inject` (docs/book.md §33's `@inject`
/// resolution/desugaring pass) and reports+exits on a resolution error the
/// same way every other pipeline stage here does — mirrors
/// `desugar_array_block_or_exit` immediately above, for the identical reason.
/// `checker::check`, additionally told about the fn/struct/enum signatures of the files
/// `program` `use`s (only the call-argument type check consumes them).
fn check_with_imports(
    path: &Path,
    program: &ast::Program,
    deps: &std::collections::HashMap<String, PathBuf>,
) -> checker::CheckResult {
    let imported = match path.parent() {
        Some(dir) => desugar_inject::collect_imported_items(&program.items, dir, deps),
        None => Vec::new(),
    };
    checker::check_with_imports(program, &imported)
}

fn desugar_inject_or_exit(
    path: &Path,
    source: &str,
    program: ast::Program,
    deps: &std::collections::HashMap<String, PathBuf>,
) -> ast::Program {
    match desugar_inject::desugar_inject(program, current_env_flag().as_deref(), path.parent(), deps)
        .and_then(|p| lower_view::lower_module_with_imports(p, path.parent(), deps))
    {
        Ok(p) => p,
        Err(e) => {
            report_error(path, source, e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    }
}

/// `@provide(env = "...")` (docs/book.md §33): reads the
/// current build's environment once, from a `--env <value>` flag anywhere in
/// `argv` — a self-contained Boring-CLI concern read directly from
/// `std::env::args()` rather than threaded through every subcommand's own
/// bespoke argument parser (`parse_build_command`/`parse_run_command`/the GPU
/// targets' own parsing), since it needs to reach every one of them
/// identically and none of them otherwise share a common options struct.
/// `None` when no `--env` flag was given at all — every provider's `env` is
/// then unconditionally unmatched, so resolution always falls back to a
/// plain (`env`-less) provider, exactly as if this build had no notion of
/// environments at all.
fn current_env_flag() -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == "--env")
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn report_warning(path: &Path, source: &str, line: usize, col: usize, len: usize, message: &str) {
    let (path, source, line) = errors::resolve_merged_line(path, source, line);
    let (path, source) = (path.as_path(), source.as_str());
    let c = Ansi::new();
    eprintln!("{} {}", c.yellow("warning:"), c.bold(message));
    if line == 0 {
        eprintln!(" {} {}", c.blue("-->"), path.display());
        return;
    }
    let col_s = if col > 0 { format!(":{}", col) } else { String::new() };
    eprintln!(" {} {}:{}{}", c.blue("-->"), path.display(), line, col_s);
    let width = line.to_string().len();
    let pad   = " ".repeat(width);
    eprintln!("{} {}", pad, c.dim("|"));
    let src_line = source.lines().nth(line.saturating_sub(1)).unwrap_or("");
    eprintln!("{} {} {}", c.dim(&line.to_string()), c.dim("|"), src_line);
    if col > 0 {
        let underline = "^".repeat(len.max(1));
        eprintln!("{} {} {}", pad, c.dim("|"), c.yellow(&format!("{}{}", " ".repeat(col.saturating_sub(1)), underline)));
    } else {
        eprintln!("{} {}", pad, c.dim("|"));
    }
}

fn report_lex_errors(path: &Path, source: &str, errors: &[lexer::LexError]) {
    for e in errors {
        report_error(path, source, e.line(), e.col(), e.len(), &e.msg());
    }
}

fn report_transpile_errors(path: &Path, source: &str, errors: &[transpiler::TranspileError]) {
    for e in errors {
        report_error(path, source, e.line, e.col, e.len, &e.message);
    }
}

fn report_transpile_warnings(path: &Path, source: &str, warnings: &[transpiler::TranspileError]) {
    for w in warnings {
        report_warning(path, source, w.line, w.col, w.len, &w.message);
    }
}

/// `--show-qualifiers`: lists every `'kernel'global`/`'kernel'unified` the compiler inferred
/// for a `kernel.tensors.*` operand, with the reason (`desugar_tensor_quals`). Always drains
/// the pass's decisions so they never pile up when the flag is off.
fn report_inferred_qualifiers(path: &Path) {
    let decisions = desugar_tensor_quals::take_decisions();
    if std::env::var_os("BORING_SHOW_QUALIFIERS").is_none() { return; }
    if decisions.is_empty() {
        eprintln!("inferred GPU qualifiers: none ({})", path.display());
        return;
    }
    eprintln!("inferred GPU qualifiers ({}):", path.display());
    for d in &decisions {
        eprintln!("  {}:{}:{}  {}::{}  {}  - {}", path.display(), d.line, d.col, d.scope, d.name, d.qual, d.why);
    }
}

/// `--show-qualifiers`, CPU half: the ownership qualifiers (`'owned`, `'actor`, borrows...)
/// the transpiler inferred for unannotated parameters and `let`s. Call after a transpile;
/// always drains so decisions never pile up when the flag is off.
fn report_inferred_cpu_qualifiers(path: &Path) {
    let mut decisions = transpiler::take_cpu_decisions();
    if std::env::var_os("BORING_SHOW_QUALIFIERS").is_none() { return; }
    decisions.dedup_by(|a, b| a.scope == b.scope && a.name == b.name && a.line == b.line);
    if decisions.is_empty() {
        eprintln!("inferred CPU qualifiers: none ({})", path.display());
        return;
    }
    eprintln!("inferred CPU qualifiers ({}):", path.display());
    for d in &decisions {
        match &d.why {
            Some(why) => eprintln!("  {}:{}:{}  {}::{}  {}  - {}: {}", path.display(), d.line, d.col, d.scope, d.name, d.qual, d.kind, why),
            None => eprintln!("  {}:{}:{}  {}::{}  {}  - {}", path.display(), d.line, d.col, d.scope, d.name, d.qual, d.kind),
        }
        if let Some(note) = &d.note { eprintln!("      note: {note}"); }
    }
}

fn report_check_result(path: &Path, source: &str, result: checker::CheckResult) -> bool {
    report_inferred_qualifiers(path);
    for w in &result.warnings {
        report_warning(path, source, w.line, w.col, w.len, &w.message);
    }
    for e in &result.errors {
        report_error(path, source, e.line, e.col, e.len, &e.message);
    }
    !result.errors.is_empty()
}

// â”€â”€â”€ boring.toml â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// Minimal `boring.toml` representation.
struct BoringToml {
    name:    String,
    version: String,
    main:    String,
    /// Optional `[project]` `ecs = "bevy" | "boring"` backend selection.
    ecs:     Option<transpiler::EcsBackend>,
    /// Raw `[dependencies]` lines (e.g. `bevy = { version = "0.19", default-features = false }`),
    /// copied verbatim into the generated Cargo.toml's own `[dependencies]` section — see
    /// `Self::parse`'s doc comment for why this stays text, not a real TOML value.
    dependencies: Vec<String>,
    /// `[external_types]` `tuple_structs = [...]` entries — project-declared supplement to
    /// the transpiler's built-in `KNOWN_EXTERNAL_TUPLE_STRUCTS` (see that const's doc
    /// comment in `transpiler/mod.rs`). Threaded into `TranspileConfig::external_tuple_structs`
    /// by `build_project_with_config`.
    external_tuple_structs: Vec<String>,
    /// `[external_types]` `const_fns = [...]` entries, each written `"Type::method"` and
    /// split here into `(type, method)` pairs — project-declared supplement to
    /// `KNOWN_EXTERNAL_CONST_FNS`. Threaded into `TranspileConfig::external_const_fns`.
    external_const_fns: Vec<(String, String)>,
    /// `[external_types]` `optional_fields = [...]` entries, each written `"Type::field"` and
    /// split here into `(type, field)` pairs, same first-`::`-split convention as `const_fns`
    /// — project-declared supplement to `KNOWN_EXTERNAL_OPTIONAL_FIELDS`. Threaded into
    /// `TranspileConfig::external_optional_fields`.
    external_optional_fields: Vec<(String, String)>,
    /// `[external_types]` `include = [...]` entries — paths (relative to this `boring.toml`'s
    /// own directory) to other files with their own `[external_types]` section, folded into
    /// `external_tuple_structs`/`external_const_fns`/`external_optional_fields` above by
    /// `resolve_external_types_includes`.
    /// Lets several sibling projects (e.g. multiple Bevy games) share one canonical
    /// declarations file instead of each repeating the same entries. Consumed and drained by
    /// `resolve_external_types_includes` — empty again once `load_project_toml` returns.
    external_types_includes: Vec<String>,
    /// `[derives]` `traits = [...]` entries — project-declared supplement to the
    /// transpiler's built-in `KNOWN_DERIVABLE_TRAITS` (see that const's doc comment in
    /// `transpiler/mod.rs`). A name in this list, when it appears in a struct/enum's header
    /// `as Trait1, Trait2:` list, is routed into `#[derive(...)]` instead of requiring a
    /// manual `impl Trait for X { ... }` — e.g. Bevy's `Component`/`Resource`. Threaded into
    /// `TranspileConfig::known_derives` by `build_project_with_config`.
    derive_traits: Vec<String>,
    /// `[derives]` `include = [...]` entries — same shape and semantics as
    /// `external_types_includes`, but for `derive_traits`. Consumed and drained by
    /// `resolve_derive_includes` — empty again once `load_project_toml` returns.
    derive_includes: Vec<String>,
    /// `[deps]` entries — named dependencies on other Boring *projects* (as opposed to
    /// `[dependencies]`'s Rust crates), each `(name, raw_value)`. `raw_value` is kept as
    /// opaque text here (same "the format is tiny" philosophy as `[dependencies]`) and only
    /// interpreted by `resolve_deps`, which turns it into an actual filesystem path (or
    /// rejects it) — see that method's doc comment for the value grammar
    /// (`"../path"` or `{ path = "..." }` or `{ git = "..." }`).
    deps: Vec<(String, String)>,
    /// `[external_fns]` entries — project-declared supplement to the transpiler's built-in
    /// `KNOWN_EXTERNAL_FN_BORROWS` (see that const's doc comment in `transpiler/mod.rs`).
    /// Each line is `"Qualifier::method" = ["&mut", "&", ...]` — `Qualifier` is an external
    /// type name for a method call, or a free function's fully-qualified module path (see
    /// `KNOWN_EXTERNAL_FN_BORROWS`'s doc comment for the exact split); the array is one
    /// borrow-form entry (`"&"`, `"&mut"`, or `""`) per call argument after the receiver.
    /// Parsed here into `(qualifier, method, borrows)` triples by `Self::parse_external_fn_key`
    /// splitting the key on its *last* `::` (a free function's qualifier can itself contain
    /// `::`, e.g. `"std::mem::swap"` splits to qualifier `"std::mem"`, method `"swap"`).
    /// Threaded into `TranspileConfig::external_fns`.
    external_fns: Vec<(String, String, Vec<String>)>,
    /// `[external_fns]` `include = [...]` entries — same shape and semantics as
    /// `external_types_includes`/`derive_includes`, but for `external_fns`. Consumed and
    /// drained by `resolve_external_fns_includes` — empty again once `load_project_toml`
    /// returns.
    external_fns_includes: Vec<String>,
    /// `[external_fields]` entries — `"Type.field" = "FieldType"`, declaring the type of a field of an
    /// external (Rust-side) type so `para.level.isRtl()` can resolve its receiver. Threaded into
    /// `TranspileConfig::external_field_types` as `(type, field, field_type)`.
    external_field_types: Vec<(String, String, String)>,
    tensor_linear: transpiler::tensor_host::TensorLinearConfig,
}

/// One `[deps]` entry's interpreted value — see `BoringToml::resolve_deps`. Both variants carry
/// an optional `version` requirement (`"^1.2"`/`"~1.0"`/`"=1.2.3"`, parsed by `crate::semver`) —
/// a **compatibility assertion**, not a solver input: a `path`/`git` entry already names one
/// exact, singular target, so there is nothing to pick between. When present, `resolve_deps_into`
/// checks it once against the target's own `[project] version` and errors out if it doesn't
/// satisfy — see that method's doc comment.
#[derive(Debug, PartialEq)]
enum DepSpec {
    Path { path: String, version_req: Option<String> },
    Git { url: String, gitref: GitRef, version_req: Option<String> },
}

/// Which ref of a `git` dependency to check out — see `git_deps::resolve_git_dep`.
/// `Default` means "whatever the remote's default branch is" (a plain `git clone`
/// with no `--branch`). Exactly one of `branch`/`tag`/`rev` may be given in a
/// `{ git = "...", ... }` table; giving more than one is a `parse_dep_value` error
/// since it's ambiguous which one should win.
#[derive(Debug, PartialEq, Clone)]
enum GitRef {
    Default,
    Branch(String),
    Tag(String),
    Rev(String),
}

/// Where a resolved `[deps]` entry came from — see `BoringToml::resolve_deps_into`'s doc
/// comment for the collision policy this drives (the top-level project's own entry always
/// wins over a transitive one with the same name).
#[derive(Clone, Copy, PartialEq, Debug)]
enum DepOrigin {
    TopLevel,
    Transitive,
}

impl BoringToml {
    /// Parse a `boring.toml` file.  No external dependency â€” the format is tiny: flat
    /// `key = value` lines, plus two recognized section headers. `[dependencies]`'s body
    /// lines are kept as opaque text (not parsed) and spliced verbatim into the generated
    /// Cargo.toml's `[dependencies]` section by `emit_rust_to_dir`. This is the only way
    /// today to add an external Cargo dependency (e.g. `bevy`) without hand-editing the
    /// generated project after `boring build` — Boring itself has no opinion on the
    /// value's syntax (inline tables, feature arrays, etc. all pass through as-is).
    /// `[external_types]`'s recognized keys (`tuple_structs`/`const_fns`, each a plain
    /// inline string array, plus `include`, an array of paths to other files with their own
    /// `[external_types]` section — see `resolve_external_types_includes`) *are* interpreted,
    /// unlike `[dependencies]` — they're project-declared supplements to the transpiler's own
    /// hand-verified `KNOWN_EXTERNAL_TUPLE_STRUCTS`/`KNOWN_EXTERNAL_CONST_FNS` (see those
    /// consts' doc comments in `transpiler/mod.rs`), which the transpiler needs as actual data
    /// (a type name, or a `(type, method)` pair), not opaque text to copy elsewhere. Always
    /// additive: a project can only add entries, never remove or override a built-in one.
    /// `[derives]` (`traits`/`include`) follows the exact same shape and rationale, for
    /// `KNOWN_DERIVABLE_TRAITS` instead — see `resolve_derive_includes`.
    fn parse(src: &str) -> Self {
        let mut name    = String::new();
        let mut version = "0.1.0".to_string();
        let mut main    = "main.br".to_string();
        let mut ecs     = None;
        let mut dependencies = Vec::new();
        let mut external_tuple_structs = Vec::new();
        let mut external_const_fns = Vec::new();
        let mut external_optional_fields = Vec::new();
        let mut external_types_includes = Vec::new();
        let mut derive_traits = Vec::new();
        let mut derive_includes = Vec::new();
        let mut deps = Vec::new();
        let mut external_fns = Vec::new();
        let mut external_fns_includes = Vec::new();
        let mut external_field_types = Vec::new();
        let mut in_external_fields = false;
        let mut tensor_linear = transpiler::tensor_host::TensorLinearConfig::default();
        let mut in_dependencies = false;
        let mut in_external_types = false;
        let mut in_derives = false;
        let mut in_deps = false;
        let mut in_external_fns = false;
        let mut tensor_linear_section: Option<&str> = None;

        for line in src.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') {
                in_dependencies = line == "[dependencies]";
                in_external_types = line == "[external_types]";
                in_derives = line == "[derives]";
                in_deps = line == "[deps]";
                in_external_fns = line == "[external_fns]";
                in_external_fields = line == "[external_fields]";
                tensor_linear_section = match line {
                    "[tensor.matmul]" => Some("matmul"),
                    "[tensor.linear]" => Some("all"),
                    "[tensor.linear.decode]" => Some("decode"),
                    "[tensor.linear.prefill]" => Some("prefill"),
                    _ => None,
                };
                continue;
            }
            if let Some(shape) = tensor_linear_section {
                if let Some((key, raw_value)) = line.split_once('=') {
                    let key = key.trim();
                    if let Some(value) = Self::extract_value(raw_value) {
                        match (shape, key) {
                            ("matmul", "algorithm") => tensor_linear.matrix_algorithm = Some(value),
                            ("all", "algorithm") => {
                                tensor_linear.decode_algorithm = Some(value.clone());
                                tensor_linear.prefill_algorithm = Some(value);
                            }
                            ("decode", "algorithm") => tensor_linear.decode_algorithm = Some(value),
                            ("prefill", "algorithm") => tensor_linear.prefill_algorithm = Some(value),
                            ("prefill", "precision") => tensor_linear.prefill_precision = Some(value),
                            ("decode", format) => { tensor_linear.decode_formats.insert(format.to_string(), value); }
                            ("prefill", format) => { tensor_linear.prefill_formats.insert(format.to_string(), value); }
                            _ => {}
                        }
                    }
                }
            } else if in_dependencies {
                dependencies.push(line.to_string());
            } else if in_deps {
                // Same one-line-per-entry style as `[dependencies]`, but keyed: split on the
                // first `=` into (name, raw_value). `resolve_deps` interprets `raw_value`.
                if let Some((name, value)) = line.split_once('=') {
                    deps.push((name.trim().to_string(), value.trim().to_string()));
                }
            } else if in_external_fields {
                if let Some((key, value)) = line.split_once('=') {
                    let key = key.trim().trim_matches('"');
                    let value = value.trim().trim_matches('"');
                    if let Some((ty, field)) = key.rsplit_once('.') {
                        if !ty.is_empty() && !field.is_empty() && !value.is_empty() {
                            external_field_types.push((ty.to_string(), field.to_string(), value.to_string()));
                        }
                    }
                }
            } else if in_external_fns {
                if let Some(rest) = line.strip_prefix("include") {
                    external_fns_includes = Self::extract_array(rest);
                } else if let Some((key, value)) = line.split_once('=') {
                    // `"Qualifier::method" = ["&mut", "&mut"]` — key is a quoted string; the
                    // value is a positional array, so — unlike every other `extract_array`
                    // call site in this file (`tuple_structs`/`const_fns`/`traits`/`include`,
                    // where a blank entry never carries meaning) — an empty `""` element here
                    // is a real, meaningful "by value, no borrow" placeholder that MUST keep
                    // its position (e.g. `["&", "", "&mut"]` for `resvg::render(tree: &Tree,
                    // transform: Transform, pixmap: &mut PixmapMut)` — the by-value `transform`
                    // in the middle). `extract_array`'s own `.filter(|s| !s.is_empty())` would
                    // silently drop that element and shift every later position left — found
                    // via exactly this `resvg::render` real-crate repro, where it turned
                    // `["&", "", "&mut"]` into `["&", "&mut"]` and mis-borrowed both later
                    // arguments. `extract_borrow_array` below is `extract_array` without that
                    // filter — used only here, never for the other whitelist tables.
                    let key = key.trim().trim_matches('"');
                    if let Some((qualifier, method)) = Self::parse_external_fn_key(key) {
                        external_fns.push((qualifier, method, Self::extract_borrow_array(value)));
                    }
                }
            } else if in_external_types {
                if let Some(rest) = line.strip_prefix("tuple_structs") {
                    external_tuple_structs = Self::extract_array(rest);
                } else if let Some(rest) = line.strip_prefix("const_fns") {
                    external_const_fns = Self::extract_array(rest)
                        .into_iter()
                        .filter_map(|entry| entry.split_once("::").map(|(t, m)| (t.to_string(), m.to_string())))
                        .collect();
                } else if let Some(rest) = line.strip_prefix("optional_fields") {
                    external_optional_fields = Self::extract_array(rest)
                        .into_iter()
                        .filter_map(|entry| entry.split_once("::").map(|(t, f)| (t.to_string(), f.to_string())))
                        .collect();
                } else if let Some(rest) = line.strip_prefix("include") {
                    external_types_includes = Self::extract_array(rest);
                }
            } else if in_derives {
                if let Some(rest) = line.strip_prefix("traits") {
                    derive_traits = Self::extract_array(rest);
                } else if let Some(rest) = line.strip_prefix("include") {
                    derive_includes = Self::extract_array(rest);
                }
            } else if let Some(rest) = line.strip_prefix("name") {
                if let Some(v) = Self::extract_value(rest) { name = v; }
            } else if let Some(rest) = line.strip_prefix("version") {
                if let Some(v) = Self::extract_value(rest) { version = v; }
            } else if let Some(rest) = line.strip_prefix("main") {
                if let Some(v) = Self::extract_value(rest) { main = v; }
            } else if let Some(rest) = line.strip_prefix("ecs") {
                if let Some(v) = Self::extract_value(rest) {
                    match v.as_str() {
                        "bevy" | "bevy_ecs" => ecs = Some(transpiler::EcsBackend::Bevy),
                        "boring" => ecs = Some(transpiler::EcsBackend::Boring),
                        other => {
                            eprintln!("error: unknown ecs backend '{}' in boring.toml — expected \"bevy\" or \"boring\"", other);
                            process::exit(1);
                        }
                    }
                }
            }
        }
        BoringToml {
            name, version, main, ecs, dependencies,
            external_tuple_structs, external_const_fns, external_optional_fields, external_types_includes,
            derive_traits, derive_includes, deps,
            external_fns, external_fns_includes, external_field_types,
            tensor_linear,
        }
    }

    /// Splits an `[external_fns]` key on its *last* `::` into `(qualifier, method)` — e.g.
    /// `"std::mem::swap"` → `("std::mem", "swap")`, `"ZipFile::readToEnd"` →
    /// `("ZipFile", "readToEnd")`. Unlike `[external_types]`'s `const_fns` (which splits
    /// `"Type::method"` on the *first* `::` since a type name never itself contains `::`), a
    /// free function's qualifier is a full module path that can contain further `::` of its
    /// own, so only the last segment can safely be assumed to be the method name. Returns
    /// `None` for a key with no `::` at all (silently skipped, same "malformed entry is
    /// dropped rather than a hard parse error" convention `const_fns`'s `filter_map` already
    /// uses).
    fn parse_external_fn_key(key: &str) -> Option<(String, String)> {
        key.rsplit_once("::").map(|(q, m)| (q.to_string(), m.to_string()))
    }

    /// Resolves this `boring.toml`'s `[external_types]` `include` paths (each relative to
    /// `boring_toml_dir`, i.e. this `boring.toml`'s own directory), folding each included
    /// file's own `tuple_structs`/`const_fns` into this project's own lists — this is what
    /// lets several sibling projects (e.g. multiple Bevy games) share one canonical
    /// declarations file instead of each repeating the same entries (see `boring-bevylib`'s
    /// `external_types.toml` for a real example). Single-level only: an included file's own
    /// `include` key, if it has one, is silently ignored rather than followed recursively —
    /// deliberately simple, no cycle detection needed as a result. Drains
    /// `external_types_includes` as it goes (idempotent: calling this twice is a no-op the
    /// second time). Returns an error message (rather than exiting directly) on the first
    /// unreadable include path, so this stays independently unit-testable.
    fn resolve_external_types_includes(&mut self, boring_toml_dir: &Path) -> Result<(), String> {
        for include_path in std::mem::take(&mut self.external_types_includes) {
            let resolved = boring_toml_dir.join(&include_path);
            let included_src = std::fs::read_to_string(&resolved).map_err(|e| {
                format!("cannot read external_types include '{}': {}", resolved.display(), e)
            })?;
            let included = Self::parse(&included_src);
            self.external_tuple_structs.extend(included.external_tuple_structs);
            self.external_const_fns.extend(included.external_const_fns);
            self.external_optional_fields.extend(included.external_optional_fields);
        }
        Ok(())
    }

    /// Resolves this `boring.toml`'s `[derives]` `include` paths the same way
    /// `resolve_external_types_includes` resolves `[external_types]`'s — same relative-to-dir
    /// resolution, same single-level (no recursion into a nested `include`), same
    /// additive-only fold into `derive_traits`, same idempotent drain-based design, and same
    /// `Result<(), String>` return so this stays independently unit-testable rather than
    /// exiting directly.
    fn resolve_derive_includes(&mut self, boring_toml_dir: &Path) -> Result<(), String> {
        for include_path in std::mem::take(&mut self.derive_includes) {
            let resolved = boring_toml_dir.join(&include_path);
            let included_src = std::fs::read_to_string(&resolved).map_err(|e| {
                format!("cannot read derives include '{}': {}", resolved.display(), e)
            })?;
            let included = Self::parse(&included_src);
            self.derive_traits.extend(included.derive_traits);
        }
        Ok(())
    }

    /// Resolves this `boring.toml`'s `[external_fns]` `include` paths the same way
    /// `resolve_external_types_includes`/`resolve_derive_includes` do — same relative-to-dir
    /// resolution, same single-level (no recursion into a nested `include`), same
    /// additive-only fold into `external_fns`, same idempotent drain-based design, and same
    /// `Result<(), String>` return so this stays independently unit-testable rather than
    /// exiting directly.
    fn resolve_external_fns_includes(&mut self, boring_toml_dir: &Path) -> Result<(), String> {
        for include_path in std::mem::take(&mut self.external_fns_includes) {
            let resolved = boring_toml_dir.join(&include_path);
            let included_src = std::fs::read_to_string(&resolved).map_err(|e| {
                format!("cannot read external_fns include '{}': {}", resolved.display(), e)
            })?;
            let included = Self::parse(&included_src);
            self.external_fns.extend(included.external_fns);
        }
        Ok(())
    }

    /// Resolves this `boring.toml`'s `[deps]` entries — named dependencies on other Boring
    /// *projects* (`use <name>.xxx` resolving to `<name>`'s own `src/` directory), as opposed
    /// to `[dependencies]`'s Rust crates. See `docs/cross-project-code-sharing-gap.md` for the
    /// motivation and `docs/book.md` §15 for the user-facing syntax. Each entry's raw value is
    /// either a bare path string (`numlib = "../boring-numlib"`) or a small inline table
    /// (`numlib = { path = "../boring-numlib" }` / `{ git = "..." }`) — parsed by
    /// `parse_dep_value` below, which is deliberately not a real TOML-inline-table parser
    /// (single level, string values only — matches this whole file's "the format is tiny"
    /// philosophy). Resolution rules, checked for every entry regardless of value shape:
    /// - `name` may not be `std`, `crate`, or `boring` — those are the compiler's own reserved
    ///   `use` prefixes (Rust stdlib, current crate, and the first-party embedded stdlib
    ///   respectively) and can never be shadowed by a project dependency.
    /// - `git = "..."` clones the repo into a persistent local cache the first time it's
    ///   needed and reuses/refreshes it on later resolutions — see `git_deps::resolve_git_dep`
    ///   for the caching/refresh strategy. An optional `branch`/`tag`/`rev` key picks which ref
    ///   to check out (default: the remote's default branch).
    /// - A `path` value resolves to `<boring_toml_dir>/<path>/src` (the dependency is just a
    ///   directory with a `src/` convention, not required to have its own `boring.toml`) —
    ///   relative to *this* `boring.toml`'s own directory, same as
    ///   `resolve_external_types_includes`.
    /// - **Transitive**: if a dependency's own root directory has a `boring.toml` with its own
    ///   `[deps]`, those are followed too (recursively) — see `resolve_deps_into`'s doc comment
    ///   for the full walk/collision policy. This is the one place `[deps]` does NOT mirror
    ///   `resolve_external_types_includes`/`resolve_derive_includes`'s deliberately single-level
    ///   `include` — a project dependency graph needs real transitive resolution (B's own `.br`
    ///   source may `use C.xxx`), where `[external_types]`'s shared-declarations `include` never
    ///   needed more than one level.
    ///   Returns an error message (rather than exiting directly) on the first invalid entry, so
    ///   this stays independently unit-testable, same convention as the `include` resolvers.
    fn resolve_deps(&self, boring_toml_dir: &Path) -> Result<std::collections::HashMap<String, PathBuf>, String> {
        let mut resolved: std::collections::HashMap<String, (PathBuf, DepOrigin)> = std::collections::HashMap::new();
        let mut visited: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
        self.resolve_deps_into(boring_toml_dir, &mut resolved, &mut visited, true)?;
        Ok(resolved.into_iter().map(|(name, (path, _origin))| (name, path)).collect())
    }

    /// Recursive worker behind `resolve_deps` — resolves `self`'s own `[deps]` (the project
    /// whose parsed `BoringToml` `self` is, rooted at `boring_toml_dir`) into `resolved`,
    /// recursing into any dependency that itself has a `boring.toml` with its own `[deps]`.
    ///
    /// **Cycle/diamond guard**: `visited` holds the canonicalized `boring_toml_dir` of every
    /// project already fully expanded. Checked first, unconditionally (top-level call included)
    /// — a dependency graph with a cycle (B's `[deps]` names something resolving back to A's
    /// own directory) or a diamond (A depends on B and C, both of which depend on D) terminates
    /// cleanly and does D's own work at most once, regardless of how many paths reach it.
    ///
    /// **Collision policy** (same name, different resolved target, discovered twice — user-
    /// confirmed, see `docs/cross-project-code-sharing-gap.md`): the *top-level* project's own
    /// explicit `[deps]` entry always wins, however it's discovered relative to a transitive
    /// one with the same name — a deliberate override, same spirit as a top-level manifest
    /// pinning a version in a real package manager. Two entries where **neither** is the
    /// top-level's own is a hard error naming both conflicting targets — there's no principled
    /// way to pick one silently. Note this is *not* true per-dependency namespace isolation
    /// (`use` resolution is one flat name→path map per interpreter/transpiler instance, not
    /// scoped per source file) — a deliberate, documented simplification, not a bug.
    fn resolve_deps_into(
        &self,
        boring_toml_dir: &Path,
        resolved: &mut std::collections::HashMap<String, (PathBuf, DepOrigin)>,
        visited: &mut std::collections::HashSet<PathBuf>,
        is_top_level: bool,
    ) -> Result<(), String> {
        let canonical_dir = boring_toml_dir.canonicalize().unwrap_or_else(|_| boring_toml_dir.to_path_buf());
        if !visited.insert(canonical_dir) {
            return Ok(()); // already fully expanded (cycle or diamond) — nothing more to do
        }

        // A `branch`/`tag`/default-branch git dependency is pinned to the commit it last
        // resolved to via `boring.lock` (see `git_deps::BoringLock`) — otherwise it would
        // silently drift between builds/machines. `rev`-pinned dependencies never touch it
        // (already exact). Loaded once per project directory in the graph (top-level or
        // transitive) and only rewritten if something in it actually changed.
        let mut lock = crate::git_deps::BoringLock::load(boring_toml_dir);
        // `--locked`/`--offline` (`boring run`/`boring build`) reach here via env vars, not a
        // threaded parameter — same convention this file already uses for other cross-cutting
        // CLI-ish settings (`BORING_PATH`, `BORING_CACHE_DIR`) rather than adding a `policy`
        // parameter to every intermediate function between CLI parsing and here (`run_project`,
        // `emit_rust_with_version_and_config`, `emit_cuda`/`emit_rocm`/`emit_metal`/`emit_wgpu`,
        // ...). Set once, right after CLI parsing, by `parse_run_flags`/`parse_build_command`.
        // Applies uniformly across the whole graph, transitive dependencies included.
        let policy = crate::git_deps::DepPolicy::from_env();
        for (name, raw_value) in &self.deps {
            if matches!(name.as_str(), "std" | "crate" | "boring") {
                return Err(format!(
                    "'{}' is a reserved name and cannot be used as a [deps] dependency name",
                    name
                ));
            }
            let (dep_root, src, version_req) = match Self::parse_dep_value(raw_value)? {
                DepSpec::Path { path: p, version_req } => {
                    let dep_root = boring_toml_dir.join(p);
                    // Canonicalized so two different relative routes to the *same* real
                    // directory (e.g. reached via two different dependents in a diamond) compare
                    // equal below, instead of comparing their literal, differently-`..`-strewn
                    // path strings as if they were different targets. Falls back to the raw
                    // (non-canonical) join if the directory doesn't exist yet -- keeps the
                    // existing lenient "a path dependency isn't required to exist" behavior
                    // rather than turning a missing directory into a resolution error here.
                    let dep_root = dep_root.canonicalize().unwrap_or(dep_root);
                    let src = dep_root.join("src");
                    (dep_root, src, version_req)
                }
                DepSpec::Git { url, gitref, version_req } => {
                    let src = crate::git_deps::resolve_git_dep_with_lock(name, &url, &gitref, &mut lock, policy)
                        .map_err(|e| format!("dep '{}': {}", name, e))?;
                    let dep_root = src.parent().unwrap_or(&src).to_path_buf();
                    (dep_root, src, version_req)
                }
            };

            // This entry's own `boring.toml`, if it has one — read (at most) once and shared
            // between the version-compatibility check below and the transitive-recursion step
            // further down, rather than reading/parsing it twice.
            let nested_toml_path = dep_root.join("boring.toml");
            let nested = std::fs::read_to_string(&nested_toml_path).ok().map(|text| Self::parse(&text));

            // `version = "^1.2"` (see this entry's `DepSpec` doc comment): a compatibility
            // *assertion* against whatever this one line actually resolved to — checked
            // independently of the collision-merge below, so a transitive entry later shadowed
            // by a top-level override still gets its own version checked against what it itself
            // named (the honest, least-surprising semantics: each line answers for its own claim).
            if let Some(req_str) = &version_req {
                let Some(nested) = &nested else {
                    return Err(format!(
                        "dep '{}' declares version = \"{}\" but has no boring.toml to check a version against",
                        name, req_str
                    ));
                };
                let req = crate::semver::VersionReq::parse(req_str).map_err(|e| {
                    format!("dep '{}' declares an invalid version requirement \"{}\": {}", name, req_str, e)
                })?;
                let actual = crate::semver::Version::parse(&nested.version).map_err(|e| {
                    format!(
                        "dep '{}' resolved to '{}', whose boring.toml has an invalid version \"{}\": {}",
                        name, dep_root.display(), nested.version, e
                    )
                })?;
                if !req.matches(&actual) {
                    return Err(format!(
                        "dep '{}' requires version {} but '{}' (resolved from '{}') declares version {}",
                        name, req, dep_root.display(), raw_value, actual
                    ));
                }
            }

            let origin = if is_top_level { DepOrigin::TopLevel } else { DepOrigin::Transitive };
            let should_recurse = match resolved.get(name) {
                None => {
                    resolved.insert(name.clone(), (src.clone(), origin));
                    true
                }
                Some((existing_src, _)) if *existing_src == src => {
                    false // same dependency reached a second way (diamond) — already expanded
                }
                Some((_, DepOrigin::TopLevel)) => {
                    false // top-level already claimed this name — ignore the differing transitive one
                }
                Some((_, DepOrigin::Transitive)) if matches!(origin, DepOrigin::TopLevel) => {
                    // The top-level project's own entry always wins, however it's discovered
                    // relative to a transitive one already sitting under this name.
                    resolved.insert(name.clone(), (src.clone(), DepOrigin::TopLevel));
                    true
                }
                Some((existing_src, _)) => {
                    return Err(format!(
                        "'{}' resolves to two different targets in the dependency graph ('{}' \
                         vs '{}') — rename one of them (there is no automatic way to pick between \
                         two conflicting transitive dependencies)",
                        name, existing_src.display(), src.display()
                    ));
                }
            };

            if should_recurse {
                if let Some(nested) = &nested {
                    nested.resolve_deps_into(&dep_root, resolved, visited, false)?;
                }
            }
        }
        lock.save(boring_toml_dir)?;
        Ok(())
    }

    /// Parses one `[deps]` entry's raw value — either a quoted path string, or a small
    /// `{ key = "value", ... }` inline table looking for `path` or `git` (+ optional
    /// `branch`/`tag`/`rev`) keys. Not a general TOML inline-table parser: single level,
    /// string values only, no nested tables/arrays — matches `extract_value`/`extract_array`'s
    /// existing "the format is tiny" style. Unlike the old first-match-wins version, this reads
    /// every key in the table before deciding, since `git` needs to see a possible
    /// `branch`/`tag`/`rev` key alongside it regardless of which order they're written in.
    fn parse_dep_value(raw: &str) -> Result<DepSpec, String> {
        let raw = raw.trim();
        if let Some(stripped) = raw.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            let mut path = None;
            let mut git = None;
            let mut branch = None;
            let mut tag = None;
            let mut rev = None;
            let mut version_req = None;
            for pair in stripped.split(',') {
                let pair = pair.trim();
                if pair.is_empty() { continue; }
                let Some((key, value)) = pair.split_once('=') else { continue };
                let value = value.trim().trim_matches('"').to_string();
                match key.trim() {
                    "path"    => path = Some(value),
                    "git"     => git = Some(value),
                    "branch"  => branch = Some(value),
                    "tag"     => tag = Some(value),
                    "rev"     => rev = Some(value),
                    "version" => version_req = Some(value),
                    _ => {}
                }
            }
            if path.is_some() && git.is_some() {
                return Err(format!("[deps] entry '{}' has both 'path' and 'git' — pick one", raw));
            }
            if let Some(p) = path {
                return Ok(DepSpec::Path { path: p, version_req });
            }
            if let Some(url) = git {
                let gitref = match (branch, tag, rev) {
                    (None, None, None) => GitRef::Default,
                    (Some(b), None, None) => GitRef::Branch(b),
                    (None, Some(t), None) => GitRef::Tag(t),
                    (None, None, Some(r)) => GitRef::Rev(r),
                    _ => return Err(format!(
                        "[deps] entry '{}' gives more than one of branch/tag/rev — pick one", raw
                    )),
                };
                return Ok(DepSpec::Git { url, gitref, version_req });
            }
            return Err(format!("[deps] entry '{}' has no recognized 'path' or 'git' key", raw));
        }
        if raw.starts_with('"') {
            return Ok(DepSpec::Path { path: raw.trim_matches('"').to_string(), version_req: None });
        }
        Err(format!("[deps] entry '{}' is neither a quoted path nor a {{ path/git = ... }} table", raw))
    }

    /// Extract the value from `= "value"` or `= value`.
    fn extract_value(rest: &str) -> Option<String> {
        let rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == '=').trim();
        if rest.starts_with('"') {
            Some(rest.trim_matches('"').to_string())
        } else if !rest.is_empty() {
            Some(rest.to_string())
        } else {
            None
        }
    }

    /// Extract a plain inline string array from `= ["a", "b"]` — used for
    /// `[external_types]`'s `tuple_structs`/`const_fns` keys. Not general TOML array
    /// parsing (no nesting, no non-string elements) — matches this parser's "the format is
    /// tiny" philosophy (see `Self::parse`'s doc comment).
    fn extract_array(rest: &str) -> Vec<String> {
        let rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == '=').trim();
        let inner = rest.trim_start_matches('[').trim_end_matches(']');
        inner
            .split(',')
            .map(|s| s.trim().trim_matches('"').to_string())
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// `extract_array` without its `.filter(|s| !s.is_empty())` — for `[external_fns]`'s
    /// per-argument borrow-form arrays only, where a bare `""` element is a meaningful "by
    /// value" placeholder whose *position* matters (see the call site's own doc comment for
    /// why dropping it silently misaligns every later argument). Every other bracketed-array
    /// value in `boring.toml` (`tuple_structs`, `const_fns`, `traits`, any `include`) is an
    /// unordered set of names, where an accidental blank/trailing-comma entry is noise to
    /// discard, not signal — `extract_array` keeps its filter for those.
    fn extract_borrow_array(rest: &str) -> Vec<String> {
        let rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == '=').trim();
        let inner = rest.trim_start_matches('[').trim_end_matches(']').trim();
        // A genuinely empty array (`= []`, a zero-argument call) must stay `vec![]`, not the
        // single-blank-element `vec![""]` that `"".split(',')` would otherwise produce — that
        // single blank would then be misread as "argument 0 is by value" for a call that
        // actually takes no arguments at all.
        if inner.is_empty() {
            return Vec::new();
        }
        inner
            .split(',')
            .map(|s| s.trim().trim_matches('"').to_string())
            .collect()
    }
}

// `BoringToml` parsing (a large, self-contained concern) is tested right next to its
// own impl block rather than at file end, unlike the interpreter/parser/transpiler's
// convention of one trailing `mod tests` — moving this ~600-line module past the
// ~1700 lines of CLI/project-scaffolding code that follow it would separate it from
// what it tests for no real benefit, so this one lint is deliberately suppressed
// rather than "fixed" by relocation.
#[allow(clippy::items_after_test_module)]
#[cfg(test)]
mod boring_toml_tests {
    /// Per-call unique suffix for scratch dirs: PID alone can be reused after a crashed run
    /// that left its dir behind, so also mix in a timestamp and a process-wide counter.
    fn unique_suffix() -> String {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        format!("{}_{}_{}", std::process::id(), nanos, COUNTER.fetch_add(1, Ordering::Relaxed))
    }

    use super::{BoringToml, DepSpec, GitRef};
    use std::path::{Path, PathBuf};

    #[test]
    fn dependencies_section_captured_verbatim() {
        let src = "[project]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[dependencies]\nbevy = { version = \"0.19\", default-features = false }\nserde = { version = \"1\", features = [\"derive\"] }\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.name, "demo");
        assert_eq!(toml.dependencies, vec![
            "bevy = { version = \"0.19\", default-features = false }".to_string(),
            "serde = { version = \"1\", features = [\"derive\"] }".to_string(),
        ]);
    }

    #[test]
    fn no_dependencies_section_is_empty() {
        let src = "[project]\nname = \"demo\"\nversion = \"0.1.0\"\n";
        let toml = BoringToml::parse(src);
        assert!(toml.dependencies.is_empty());
    }

    #[test]
    fn tensor_linear_sections_parse_shape_and_format_overrides() {
        let src = "[project]\nname = \"demo\"\n\n[tensor.matmul]\nalgorithm = \"native\"\n\n[tensor.linear]\nalgorithm = \"auto\"\n\n[tensor.linear.decode]\nq8_0 = \"warp\"\n\n[tensor.linear.prefill]\nalgorithm = \"scalar\"\nprecision = \"half\"\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.tensor_linear.matrix_algorithm.as_deref(), Some("native"));
        assert_eq!(toml.tensor_linear.decode_algorithm.as_deref(), Some("auto"));
        assert_eq!(toml.tensor_linear.prefill_algorithm.as_deref(), Some("scalar"));
        assert_eq!(toml.tensor_linear.prefill_precision.as_deref(), Some("half"));
        assert_eq!(toml.tensor_linear.decode_formats.get("q8_0").map(String::as_str), Some("warp"));
    }

    #[test]
    fn dependencies_before_project_section_still_parses_name() {
        // Section order shouldn't matter — `name`/`version`/`main` are read
        // whenever we're not inside `[dependencies]`, regardless of position.
        let src = "[dependencies]\nbevy = \"0.19\"\n\n[project]\nname = \"demo\"\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.name, "demo");
        assert_eq!(toml.dependencies, vec!["bevy = \"0.19\"".to_string()]);
    }

    #[test]
    fn external_types_section_parses_tuple_structs_and_const_fns() {
        let src = "[project]\nname = \"demo\"\n\n[external_types]\ntuple_structs = [\"Mesh2d\", \"OuterColor\"]\nconst_fns = [\"Vec3::new\", \"Duration::from_secs\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.external_tuple_structs, vec!["Mesh2d".to_string(), "OuterColor".to_string()]);
        assert_eq!(toml.external_const_fns, vec![
            ("Vec3".to_string(), "new".to_string()),
            ("Duration".to_string(), "from_secs".to_string()),
        ]);
    }

    #[test]
    fn no_external_types_section_is_empty() {
        let src = "[project]\nname = \"demo\"\n";
        let toml = BoringToml::parse(src);
        assert!(toml.external_tuple_structs.is_empty());
        assert!(toml.external_const_fns.is_empty());
        assert!(toml.external_optional_fields.is_empty());
    }

    #[test]
    fn external_types_section_parses_optional_fields() {
        // Same "Type::field" shape and first-`::`-split convention as `const_fns` — see
        // `TranspileConfig::external_optional_fields`'s doc comment.
        let src = "[external_types]\noptional_fields = [\"Sprite::custom_size\", \"Transform::translation\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.external_optional_fields, vec![
            ("Sprite".to_string(), "custom_size".to_string()),
            ("Transform".to_string(), "translation".to_string()),
        ]);
    }

    #[test]
    fn external_types_optional_fields_without_double_colon_are_skipped() {
        // Same "malformed entry is dropped rather than a hard parse error" convention as
        // `const_fns` above.
        let src = "[external_types]\noptional_fields = [\"NotAPair\", \"Sprite::custom_size\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.external_optional_fields, vec![("Sprite".to_string(), "custom_size".to_string())]);
    }

    #[test]
    fn external_types_const_fns_without_double_colon_are_skipped() {
        // A malformed entry (no `Type::method` shape) is silently dropped rather than
        // panicking or corrupting the pair list — same "always-valid fallback over an
        // optimistic guess" philosophy as `is_known_external_const_fn` itself.
        let src = "[external_types]\nconst_fns = [\"NotAPair\", \"Vec3::new\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.external_const_fns, vec![("Vec3".to_string(), "new".to_string())]);
    }

    #[test]
    fn external_types_include_parses_to_raw_paths() {
        let src = "[external_types]\ninclude = [\"../shared/external_types.toml\"]\ntuple_structs = [\"LocalOnly\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.external_types_includes, vec!["../shared/external_types.toml".to_string()]);
        assert_eq!(toml.external_tuple_structs, vec!["LocalOnly".to_string()]);
    }

    #[test]
    fn resolve_external_types_includes_folds_in_shared_declarations() {
        let dir = std::env::temp_dir().join(format!(
            "boring_toml_include_test_{}",
            unique_suffix()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("shared_external_types.toml"),
            "[external_types]\ntuple_structs = [\"Shared1\", \"Shared2\"]\nconst_fns = [\"Vec3::new\"]\noptional_fields = [\"Sprite::custom_size\"]\n",
        ).unwrap();

        let mut toml = BoringToml::parse(
            "[external_types]\ninclude = [\"shared_external_types.toml\"]\ntuple_structs = [\"LocalOnly\"]\n",
        );
        toml.resolve_external_types_includes(&dir).unwrap();

        assert_eq!(toml.external_tuple_structs, vec!["LocalOnly".to_string(), "Shared1".to_string(), "Shared2".to_string()]);
        assert_eq!(toml.external_const_fns, vec![("Vec3".to_string(), "new".to_string())]);
        assert_eq!(toml.external_optional_fields, vec![("Sprite".to_string(), "custom_size".to_string())]);
        // Drained after resolving — calling again is a no-op, not a double-fold.
        assert!(toml.external_types_includes.is_empty());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn resolve_external_types_includes_reports_missing_file_without_exiting() {
        let dir = std::env::temp_dir().join(format!(
            "boring_toml_include_missing_test_{}",
            unique_suffix()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let mut toml = BoringToml::parse("[external_types]\ninclude = [\"does_not_exist.toml\"]\n");
        let result = toml.resolve_external_types_includes(&dir);
        assert!(result.is_err());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn resolve_external_types_includes_does_not_recurse() {
        // An included file's own `include` key is ignored, not followed — deliberately
        // single-level, see `resolve_external_types_includes`'s doc comment.
        let dir = std::env::temp_dir().join(format!(
            "boring_toml_include_no_recurse_test_{}",
            unique_suffix()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("level1.toml"),
            "[external_types]\ninclude = [\"level2.toml\"]\ntuple_structs = [\"Level1\"]\n",
        ).unwrap();
        std::fs::write(
            dir.join("level2.toml"),
            "[external_types]\ntuple_structs = [\"Level2\"]\n",
        ).unwrap();

        let mut toml = BoringToml::parse("[external_types]\ninclude = [\"level1.toml\"]\n");
        toml.resolve_external_types_includes(&dir).unwrap();

        assert_eq!(toml.external_tuple_structs, vec!["Level1".to_string()]);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn derives_section_parses_traits() {
        let src = "[project]\nname = \"demo\"\n\n[derives]\ntraits = [\"Component\", \"Resource\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.derive_traits, vec!["Component".to_string(), "Resource".to_string()]);
    }

    #[test]
    fn no_derives_section_is_empty() {
        let src = "[project]\nname = \"demo\"\n";
        let toml = BoringToml::parse(src);
        assert!(toml.derive_traits.is_empty());
    }

    #[test]
    fn derives_include_parses_to_raw_paths() {
        let src = "[derives]\ninclude = [\"../shared/derives.toml\"]\ntraits = [\"LocalOnly\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.derive_includes, vec!["../shared/derives.toml".to_string()]);
        assert_eq!(toml.derive_traits, vec!["LocalOnly".to_string()]);
    }

    #[test]
    fn resolve_derive_includes_folds_in_shared_declarations() {
        let dir = std::env::temp_dir().join(format!(
            "boring_toml_derives_include_test_{}",
            unique_suffix()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("shared_derives.toml"),
            "[derives]\ntraits = [\"Shared1\", \"Shared2\"]\n",
        ).unwrap();

        let mut toml = BoringToml::parse(
            "[derives]\ninclude = [\"shared_derives.toml\"]\ntraits = [\"LocalOnly\"]\n",
        );
        toml.resolve_derive_includes(&dir).unwrap();

        assert_eq!(toml.derive_traits, vec!["LocalOnly".to_string(), "Shared1".to_string(), "Shared2".to_string()]);
        // Drained after resolving — calling again is a no-op, not a double-fold.
        assert!(toml.derive_includes.is_empty());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn resolve_derive_includes_reports_missing_file_without_exiting() {
        let dir = std::env::temp_dir().join(format!(
            "boring_toml_derives_include_missing_test_{}",
            unique_suffix()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let mut toml = BoringToml::parse("[derives]\ninclude = [\"does_not_exist.toml\"]\n");
        let result = toml.resolve_derive_includes(&dir);
        assert!(result.is_err());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn resolve_derive_includes_does_not_recurse() {
        // An included file's own `include` key is ignored, not followed — deliberately
        // single-level, see `resolve_derive_includes`'s doc comment.
        let dir = std::env::temp_dir().join(format!(
            "boring_toml_derives_no_recurse_test_{}",
            unique_suffix()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("level1.toml"),
            "[derives]\ninclude = [\"level2.toml\"]\ntraits = [\"Level1\"]\n",
        ).unwrap();
        std::fs::write(
            dir.join("level2.toml"),
            "[derives]\ntraits = [\"Level2\"]\n",
        ).unwrap();

        let mut toml = BoringToml::parse("[derives]\ninclude = [\"level1.toml\"]\n");
        toml.resolve_derive_includes(&dir).unwrap();

        assert_eq!(toml.derive_traits, vec!["Level1".to_string()]);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn deps_section_parses_plain_path_string() {
        let src = "[deps]\nnumlib = \"../boring-numlib\"\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.deps, vec![("numlib".to_string(), "\"../boring-numlib\"".to_string())]);
    }

    #[test]
    fn deps_section_parses_inline_table() {
        let src = "[deps]\nnumlib = { path = \"../boring-numlib\" }\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.deps, vec![("numlib".to_string(), "{ path = \"../boring-numlib\" }".to_string())]);
    }

    #[test]
    fn resolve_deps_resolves_path_to_src_dir() {
        let dir = PathBuf::from("/some/project");
        let toml = BoringToml::parse("[deps]\nnumlib = \"../boring-numlib\"\n");
        let resolved = toml.resolve_deps(&dir).unwrap();
        assert_eq!(resolved.get("numlib"), Some(&dir.join("../boring-numlib").join("src")));
    }

    #[test]
    fn resolve_deps_accepts_inline_table_path_form() {
        let dir = PathBuf::from("/some/project");
        let toml = BoringToml::parse("[deps]\nnumlib = { path = \"../boring-numlib\" }\n");
        let resolved = toml.resolve_deps(&dir).unwrap();
        assert_eq!(resolved.get("numlib"), Some(&dir.join("../boring-numlib").join("src")));
    }

    // Real git clone/fetch/checkout coverage (via a local, no-network fixture repo) lives in
    // `git_deps::tests` — these here only cover `parse_dep_value`'s pure parsing of the `git`
    // inline-table shape, no subprocess involved.

    #[test]
    fn parse_dep_value_git_defaults_to_default_ref() {
        let spec = BoringToml::parse_dep_value("{ git = \"https://example.com/x\" }").unwrap();
        assert_eq!(spec, DepSpec::Git { url: "https://example.com/x".to_string(), gitref: GitRef::Default, version_req: None });
    }

    #[test]
    fn parse_dep_value_git_accepts_branch_tag_rev() {
        let branch = BoringToml::parse_dep_value("{ git = \"u\", branch = \"main\" }").unwrap();
        assert_eq!(branch, DepSpec::Git { url: "u".to_string(), gitref: GitRef::Branch("main".to_string()), version_req: None });

        let tag = BoringToml::parse_dep_value("{ git = \"u\", tag = \"v1.0\" }").unwrap();
        assert_eq!(tag, DepSpec::Git { url: "u".to_string(), gitref: GitRef::Tag("v1.0".to_string()), version_req: None });

        let rev = BoringToml::parse_dep_value("{ git = \"u\", rev = \"abc123\" }").unwrap();
        assert_eq!(rev, DepSpec::Git { url: "u".to_string(), gitref: GitRef::Rev("abc123".to_string()), version_req: None });

        // Key order shouldn't matter.
        let reordered = BoringToml::parse_dep_value("{ rev = \"abc123\", git = \"u\" }").unwrap();
        assert_eq!(reordered, DepSpec::Git { url: "u".to_string(), gitref: GitRef::Rev("abc123".to_string()), version_req: None });
    }

    #[test]
    fn parse_dep_value_accepts_optional_version_alongside_path_or_git() {
        let path_spec = BoringToml::parse_dep_value("{ path = \"../numlib\", version = \"^1.2\" }").unwrap();
        assert_eq!(path_spec, DepSpec::Path { path: "../numlib".to_string(), version_req: Some("^1.2".to_string()) });

        let git_spec = BoringToml::parse_dep_value("{ git = \"u\", branch = \"main\", version = \"~2.0\" }").unwrap();
        assert_eq!(git_spec, DepSpec::Git {
            url: "u".to_string(), gitref: GitRef::Branch("main".to_string()), version_req: Some("~2.0".to_string()),
        });

        // A bare quoted-path entry has no way to spell a version — always None.
        let bare = BoringToml::parse_dep_value("\"../numlib\"").unwrap();
        assert_eq!(bare, DepSpec::Path { path: "../numlib".to_string(), version_req: None });
    }

    #[test]
    fn parse_dep_value_rejects_multiple_refs() {
        let err = BoringToml::parse_dep_value("{ git = \"u\", branch = \"main\", tag = \"v1\" }").unwrap_err();
        assert!(err.contains("more than one"), "unexpected error: {err}");
    }

    #[test]
    fn parse_dep_value_rejects_path_and_git_together() {
        let err = BoringToml::parse_dep_value("{ path = \"../x\", git = \"u\" }").unwrap_err();
        assert!(err.contains("both 'path' and 'git'"), "unexpected error: {err}");
    }

    #[test]
    fn resolve_deps_rejects_reserved_names() {
        for reserved in ["std", "crate", "boring"] {
            let src = format!("[deps]\n{reserved} = \"../whatever\"\n");
            let toml = BoringToml::parse(&src);
            let err = toml.resolve_deps(&PathBuf::from("/some/project")).unwrap_err();
            assert!(err.contains("reserved"), "unexpected error for '{reserved}': {err}");
        }
    }

    #[test]
    fn no_deps_section_is_empty() {
        let toml = BoringToml::parse("[project]\nname = \"demo\"\n");
        assert!(toml.deps.is_empty());
        assert!(toml.resolve_deps(&PathBuf::from("/some/project")).unwrap().is_empty());
    }

    #[test]
    fn external_fns_section_parses_method_and_free_function_keys() {
        let src = "[external_fns]\n\"ZipFile::readToEnd\" = [\"&mut\"]\n\"std::mem::swap\" = [\"&mut\", \"&mut\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.external_fns, vec![
            ("ZipFile".to_string(), "readToEnd".to_string(), vec!["&mut".to_string()]),
            ("std::mem".to_string(), "swap".to_string(), vec!["&mut".to_string(), "&mut".to_string()]),
        ]);
    }

    #[test]
    fn no_external_fns_section_is_empty() {
        let toml = BoringToml::parse("[project]\nname = \"demo\"\n");
        assert!(toml.external_fns.is_empty());
    }

    #[test]
    fn external_fns_key_without_double_colon_is_skipped() {
        let src = "[external_fns]\n\"NotAPair\" = [\"&mut\"]\n\"Tree::from_str\" = [\"\", \"&\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.external_fns, vec![
            ("Tree".to_string(), "from_str".to_string(), vec!["".to_string(), "&".to_string()]),
        ]);
    }

    #[test]
    fn external_fns_key_splits_on_last_double_colon() {
        // A free function's qualifier is a module path that can itself contain further
        // `::` — unlike `[external_types]`'s `const_fns` (first-`::` split, safe there
        // since a type name never contains `::`), this must split on the LAST `::` so
        // `"std::mem::swap"` yields qualifier `"std::mem"`, not `"std"`.
        let src = "[external_fns]\n\"std::mem::swap\" = [\"&mut\", \"&mut\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.external_fns, vec![
            ("std::mem".to_string(), "swap".to_string(), vec!["&mut".to_string(), "&mut".to_string()]),
        ]);
    }

    #[test]
    fn external_fns_borrow_array_preserves_positional_empty_string() {
        // Regression test for the exact bug the `resvg::render` real-crate repro found:
        // `extract_array` (used by every other bracketed-array value in this file) drops
        // empty-string elements entirely, which is fine for an unordered name list but
        // corrupts a *positional* borrow-form array — `["&", "", "&mut"]` (by-value
        // argument in the middle) must stay three elements, not collapse to two and
        // silently misalign every later position. `extract_borrow_array` (used only for
        // `[external_fns]` values) must keep the blank entry in place.
        let src = "[external_fns]\n\"resvg::render\" = [\"&\", \"\", \"&mut\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.external_fns, vec![
            ("resvg".to_string(), "render".to_string(),
             vec!["&".to_string(), "".to_string(), "&mut".to_string()]),
        ]);
    }

    #[test]
    fn external_fns_include_parses_to_raw_paths() {
        let src = "[external_fns]\ninclude = [\"../shared/external_fns.toml\"]\n\"LocalType::localMethod\" = [\"&mut\"]\n";
        let toml = BoringToml::parse(src);
        assert_eq!(toml.external_fns_includes, vec!["../shared/external_fns.toml".to_string()]);
        assert_eq!(toml.external_fns, vec![
            ("LocalType".to_string(), "localMethod".to_string(), vec!["&mut".to_string()]),
        ]);
    }

    #[test]
    fn resolve_external_fns_includes_folds_in_shared_declarations() {
        let dir = std::env::temp_dir().join(format!("boring_test_external_fns_{}", unique_suffix()));
        std::fs::create_dir_all(&dir).unwrap();
        let shared_path = dir.join("shared_external_fns.toml");
        std::fs::write(&shared_path, "[external_fns]\n\"Shared::sharedMethod\" = [\"&\"]\n").unwrap();
        let src = format!("[external_fns]\ninclude = [\"{}\"]\n\"Local::localMethod\" = [\"&mut\"]\n", shared_path.file_name().unwrap().to_str().unwrap());
        let mut toml = BoringToml::parse(&src);
        toml.resolve_external_fns_includes(&dir).unwrap();
        assert!(toml.external_fns.contains(&("Shared".to_string(), "sharedMethod".to_string(), vec!["&".to_string()])));
        assert!(toml.external_fns.contains(&("Local".to_string(), "localMethod".to_string(), vec!["&mut".to_string()])));
        std::fs::remove_dir_all(&dir).ok();
    }

    // ── Transitive [deps] resolution (resolve_deps_into) ────────────────────────────────
    // Plain path dependencies throughout (not git) -- the recursion/collision logic is
    // identical either way, and git's own mechanics (clone/fetch/lock) already have their own
    // dedicated coverage in git_deps.rs::tests. No `src/` directories are actually created:
    // `resolve_deps` never checks a path dependency's `src/` exists (unlike a git dependency,
    // which does) -- only the `boring.toml` files that drive the recursion are needed here.

    /// Creates and canonicalizes a directory in one step. Assertions below compare against
    /// these canonical paths because `resolve_deps_into` itself canonicalizes every path
    /// dependency's root (see its own comment) — on macOS in particular, `std::env::temp_dir()`
    /// commonly involves a symlink (`/tmp` → `/private/tmp`), so a raw, non-canonicalized
    /// `PathBuf` built by hand here would never compare equal to what resolution returns even
    /// when they name the exact same real directory.
    fn make_canonical_dir(path: &Path) -> PathBuf {
        std::fs::create_dir_all(path).unwrap();
        path.canonicalize().unwrap()
    }

    #[test]
    fn resolve_deps_follows_transitive_dependency_with_no_collision() {
        let tmp = std::env::temp_dir().join(format!("boring_transitive_chain_{}", unique_suffix()));
        let _ = std::fs::remove_dir_all(&tmp);
        let a = make_canonical_dir(&tmp.join("a"));
        let b = make_canonical_dir(&tmp.join("b"));
        let c = make_canonical_dir(&tmp.join("c"));
        std::fs::write(b.join("boring.toml"), "[deps]\nc = \"../c\"\n").unwrap();

        let toml = BoringToml::parse("[deps]\nb = \"../b\"\n");
        let resolved = toml.resolve_deps(&a).unwrap();

        assert_eq!(resolved.get("b"), Some(&b.join("src")));
        assert_eq!(resolved.get("c"), Some(&c.join("src")), "B's own transitive dependency on C must be followed");

        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn resolve_deps_terminates_on_a_dependency_cycle() {
        let tmp = std::env::temp_dir().join(format!("boring_transitive_cycle_{}", unique_suffix()));
        let _ = std::fs::remove_dir_all(&tmp);
        let a = make_canonical_dir(&tmp.join("a"));
        let b = make_canonical_dir(&tmp.join("b"));
        // B depends back on A -- a real cycle.
        std::fs::write(b.join("boring.toml"), "[deps]\nback = \"../a\"\n").unwrap();

        let toml = BoringToml::parse("[deps]\nb = \"../b\"\n");
        // Must terminate (not hang) and resolve both names.
        let resolved = toml.resolve_deps(&a).unwrap();
        assert_eq!(resolved.get("b"), Some(&b.join("src")));
        assert_eq!(resolved.get("back"), Some(&a.join("src")));

        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn resolve_deps_diamond_with_matching_targets_is_not_a_collision() {
        let tmp = std::env::temp_dir().join(format!("boring_transitive_diamond_ok_{}", unique_suffix()));
        let _ = std::fs::remove_dir_all(&tmp);
        let a = make_canonical_dir(&tmp.join("a"));
        let b = make_canonical_dir(&tmp.join("b"));
        let c = make_canonical_dir(&tmp.join("c"));
        let d = make_canonical_dir(&tmp.join("d"));
        // B and C both depend on the same D, under the same name -- a diamond, not a conflict.
        std::fs::write(b.join("boring.toml"), "[deps]\nshared = \"../d\"\n").unwrap();
        std::fs::write(c.join("boring.toml"), "[deps]\nshared = \"../d\"\n").unwrap();

        let toml = BoringToml::parse("[deps]\nb = \"../b\"\nc = \"../c\"\n");
        let resolved = toml.resolve_deps(&a).unwrap();
        assert_eq!(resolved.get("shared"), Some(&d.join("src")));

        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn resolve_deps_diamond_with_conflicting_transitive_targets_is_an_error() {
        let tmp = std::env::temp_dir().join(format!("boring_transitive_diamond_conflict_{}", unique_suffix()));
        let _ = std::fs::remove_dir_all(&tmp);
        let a = make_canonical_dir(&tmp.join("a"));
        let b = make_canonical_dir(&tmp.join("b"));
        let c = make_canonical_dir(&tmp.join("c"));
        make_canonical_dir(&tmp.join("d1"));
        make_canonical_dir(&tmp.join("d2"));
        // B and C each declare "shared" for a DIFFERENT target -- neither is A's own top-level
        // entry, so this must be a hard error, not an arbitrary silent pick.
        std::fs::write(b.join("boring.toml"), "[deps]\nshared = \"../d1\"\n").unwrap();
        std::fs::write(c.join("boring.toml"), "[deps]\nshared = \"../d2\"\n").unwrap();

        let toml = BoringToml::parse("[deps]\nb = \"../b\"\nc = \"../c\"\n");
        let err = toml.resolve_deps(&a).unwrap_err();
        assert!(err.contains("shared"), "unexpected error: {err}");
        assert!(err.contains("two different targets"), "unexpected error: {err}");

        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn resolve_deps_top_level_entry_overrides_a_conflicting_transitive_one() {
        let tmp = std::env::temp_dir().join(format!("boring_transitive_override_{}", unique_suffix()));
        let _ = std::fs::remove_dir_all(&tmp);
        let a = make_canonical_dir(&tmp.join("a"));
        let b = make_canonical_dir(&tmp.join("b"));
        let d1 = make_canonical_dir(&tmp.join("d1"));
        make_canonical_dir(&tmp.join("d2"));
        // B transitively wants "shared" = d2, but A's own top-level [deps] already says d1 --
        // A's explicit choice must win silently, no error.
        std::fs::write(b.join("boring.toml"), "[deps]\nshared = \"../d2\"\n").unwrap();

        let toml = BoringToml::parse("[deps]\nshared = \"../d1\"\nb = \"../b\"\n");
        let resolved = toml.resolve_deps(&a).unwrap();
        assert_eq!(resolved.get("shared"), Some(&d1.join("src")), "the top-level project's own entry must win");

        std::fs::remove_dir_all(&tmp).ok();
    }

    // ── `version` requirement compatibility check ───────────────────────────────────────
    // Same "plain path dependencies, no git/subprocess" fixture pattern as the transitive
    // tests above — the version check runs identically regardless of how the target resolved.

    #[test]
    fn resolve_deps_version_requirement_satisfied_by_dependency_is_not_an_error() {
        let tmp = std::env::temp_dir().join(format!("boring_version_ok_{}", unique_suffix()));
        let _ = std::fs::remove_dir_all(&tmp);
        let a = make_canonical_dir(&tmp.join("a"));
        let numlib = make_canonical_dir(&tmp.join("numlib"));
        std::fs::write(numlib.join("boring.toml"), "[project]\nname = \"numlib\"\nversion = \"1.4.0\"\n").unwrap();

        let toml = BoringToml::parse("[deps]\nnumlib = { path = \"../numlib\", version = \"^1.0\" }\n");
        let resolved = toml.resolve_deps(&a).unwrap();
        assert_eq!(resolved.get("numlib"), Some(&numlib.join("src")));

        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn resolve_deps_version_requirement_unsatisfied_by_dependency_is_an_error() {
        let tmp = std::env::temp_dir().join(format!("boring_version_unsatisfied_{}", unique_suffix()));
        let _ = std::fs::remove_dir_all(&tmp);
        let a = make_canonical_dir(&tmp.join("a"));
        let numlib = make_canonical_dir(&tmp.join("numlib"));
        std::fs::write(numlib.join("boring.toml"), "[project]\nname = \"numlib\"\nversion = \"0.9.0\"\n").unwrap();

        let toml = BoringToml::parse("[deps]\nnumlib = { path = \"../numlib\", version = \"^1.0\" }\n");
        let err = toml.resolve_deps(&a).unwrap_err();
        assert!(err.contains("numlib"), "unexpected error: {err}");
        assert!(err.contains("^1.0"), "unexpected error: {err}");
        assert!(err.contains("0.9.0"), "unexpected error: {err}");

        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn resolve_deps_version_requirement_with_no_nested_boring_toml_is_an_error() {
        let tmp = std::env::temp_dir().join(format!("boring_version_no_toml_{}", unique_suffix()));
        let _ = std::fs::remove_dir_all(&tmp);
        let a = make_canonical_dir(&tmp.join("a"));
        // No boring.toml written for "numlib" -- just a bare directory, same as an ordinary
        // (versionless) path dependency is allowed to be.
        make_canonical_dir(&tmp.join("numlib"));

        let toml = BoringToml::parse("[deps]\nnumlib = { path = \"../numlib\", version = \"^1.0\" }\n");
        let err = toml.resolve_deps(&a).unwrap_err();
        assert!(err.contains("numlib"), "unexpected error: {err}");
        assert!(err.contains("no boring.toml"), "unexpected error: {err}");

        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn resolve_deps_without_a_version_key_is_unaffected() {
        // No `version` key at all -- the check must not run, and a dependency with no
        // boring.toml (or an unparseable one) must resolve exactly as before this feature.
        let tmp = std::env::temp_dir().join(format!("boring_version_absent_{}", unique_suffix()));
        let _ = std::fs::remove_dir_all(&tmp);
        let a = make_canonical_dir(&tmp.join("a"));
        let numlib = make_canonical_dir(&tmp.join("numlib"));

        let toml = BoringToml::parse("[deps]\nnumlib = \"../numlib\"\n");
        let resolved = toml.resolve_deps(&a).unwrap();
        assert_eq!(resolved.get("numlib"), Some(&numlib.join("src")));

        std::fs::remove_dir_all(&tmp).ok();
    }
}

/// File-mode counterpart of `load_project_toml`: finds the `boring.toml` next to (or above)
/// `path` via `find_project_root` and returns its parsed, include-resolved tables, or `None`
/// when the file lives outside any project. Lets `boring build some/file.br` honour the same
/// `[dependencies]`/`[external_types]`/`[derives]`/`[external_fns]` as project mode.
fn load_toml_for_file(path: &str) -> Option<BoringToml> {
    let root = find_project_root(Path::new(path))?;
    let toml_src = std::fs::read_to_string(root.join("boring.toml")).ok()?;
    let mut toml = BoringToml::parse(&toml_src);
    for r in [
        toml.resolve_external_types_includes(&root),
        toml.resolve_derive_includes(&root),
        toml.resolve_external_fns_includes(&root),
    ] {
        if let Err(e) = r {
            eprintln!("error: {}", e);
            process::exit(1);
        }
    }
    Some(toml)
}

/// Config plus extra `[dependencies]` lines for a file-argument build.
fn file_mode_config(path: &str, config: transpiler::TranspileConfig, ecs_override: Option<transpiler::EcsBackend>) -> (transpiler::TranspileConfig, Vec<String>) {
    match load_toml_for_file(path) {
        Some(toml) => (config_with_toml(config, &toml, ecs_override), toml.dependencies.clone()),
        None => (config, Vec::new()),
    }
}

/// Layers a project's transpile-affecting tables onto a CLI-derived config.
fn config_with_toml(config: transpiler::TranspileConfig, toml: &BoringToml, ecs_override: Option<transpiler::EcsBackend>) -> transpiler::TranspileConfig {
    transpiler::TranspileConfig {
        ecs_backend: ecs_override.or(toml.ecs).unwrap_or(config.ecs_backend),
        external_tuple_structs: toml.external_tuple_structs.clone(),
        external_const_fns: toml.external_const_fns.clone(),
        external_optional_fields: toml.external_optional_fields.clone(),
        known_derives: toml.derive_traits.clone(),
        external_fns: toml.external_fns.clone(),
        external_field_types: toml.external_field_types.clone(),
        ..config
    }
}

/// Load `boring.toml` from the current directory, or exit with an error.
fn load_project_toml() -> (BoringToml, PathBuf) {
    let toml_path = PathBuf::from("boring.toml");
    let src = match std::fs::read_to_string(&toml_path) {
        Ok(s) => s,
        Err(_) => {
            eprintln!("error: no boring.toml found in current directory");
            eprintln!("hint:  use `boring new <name>` to create a new project");
            process::exit(1);
        }
    };
    let mut toml = BoringToml::parse(&src);
    if toml.name.is_empty() {
        eprintln!("error: boring.toml is missing a `name` field");
        process::exit(1);
    }
    // `[external_types]` `include` paths are resolved relative to boring.toml's own
    // directory (CWD here, since `toml_path` is always the bare "boring.toml" above) —
    // not relative to whatever directory `boring build` happens to be run from otherwise.
    let toml_dir = toml_path.parent().unwrap_or_else(|| Path::new("."));
    if let Err(e) = toml.resolve_external_types_includes(toml_dir) {
        eprintln!("error: {}", e);
        process::exit(1);
    }
    if let Err(e) = toml.resolve_derive_includes(toml_dir) {
        eprintln!("error: {}", e);
        process::exit(1);
    }
    if let Err(e) = toml.resolve_external_fns_includes(toml_dir) {
        eprintln!("error: {}", e);
        process::exit(1);
    }
    (toml, toml_path)
}

/// Walk up from `start` (a file or directory) looking for an ancestor directory
/// containing `boring.toml`, treating it as the project root. Returns `None` if
/// no such ancestor exists (e.g. a standalone script run outside any project).
///
/// Used by `boring run` so a script under `test/` or `examples/` can `use` a
/// module that lives under the project's `src/` directory without requiring
/// `BORING_PATH` to be set manually — mirroring the `src/`-rooted layout
/// `boring build` already assumes for a project's `boring.toml`.
fn find_project_root(start: &Path) -> Option<PathBuf> {
    // Resolve to an absolute path first: a relative `start` like "foo.br" (no
    // directory component) must still walk up from the real current directory,
    // not stop after checking CWD once because the relative path ran out of
    // components.
    let absolute = start.canonicalize().ok()?;
    let mut dir: &Path = if absolute.is_dir() { &absolute } else { absolute.parent()? };
    loop {
        if dir.join("boring.toml").is_file() {
            return Some(dir.to_path_buf());
        }
        dir = dir.parent()?;
    }
}

// â”€â”€â”€ Entry point â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

fn main() {
    // Windows default stack is 1 MB â€” too small for the interpreter's recursive
    // descent (expression evaluation, type resolution, pattern matching).
    // Spawn a new thread with a much larger stack so the same code runs
    // everywhere. Each level of *interpreted* recursion (e.g. a user-defined
    // function calling itself) costs far more native stack than it looks like
    // it should: one Boring-level call spans a whole chain of native frames
    // (eval_expr -> call_fn -> exec_block -> exec_stmt -> eval_expr -> ...),
    // and in an unoptimized debug build of `boring` itself, the interpreter's
    // large match-based eval_expr/exec_stmt functions don't get their stack
    // slots reused across match arms the way a release build's optimizer
    // would, multiplying the per-call cost roughly 10x. With the previous
    // 8 MB, a debug build of the interpreter overflowed on a plain recursive
    // function (e.g. a factorial) after only ~15-20 levels of recursion —
    // even a release build only reached ~190 levels. 256 MB is only a
    // virtual-memory reservation (pages are committed lazily as the stack
    // actually grows), so it costs nothing for shallow programs; it raises
    // that ceiling to roughly the thousands in debug builds and much higher
    // in release builds.
    const STACK_SIZE: usize = 256 * 1024 * 1024; // 256 MB
    let builder = std::thread::Builder::new().stack_size(STACK_SIZE);
    let handler = builder.spawn(run).expect("failed to spawn main thread");
    match handler.join() {
        Ok(()) => {}
        Err(e) => {
            // The worker thread panicked â€” print the payload for diagnosis.
            let msg = if let Some(s) = e.downcast_ref::<&str>() {
                format!("internal error: {}", s)
            } else if let Some(s) = e.downcast_ref::<String>() {
                format!("internal error: {}", s)
            } else {
                "internal error: unexpected panic in worker thread".to_string()
            };
            eprintln!("{}", msg);
            std::process::exit(101);
        }
    }
}

/// Parse `boring run [--gpu <profile>] [--ecs <bevy|boring>] [file.br]` flags.
/// Returns (gpu_profile_name, target, ecs_override, file_path).
fn parse_run_flags(args: &[String]) -> (Option<String>, Option<String>, Option<transpiler::EcsBackend>, Option<&str>) {
    let mut gpu: Option<String> = None;
    let mut target: Option<String> = None;
    let mut ecs: Option<transpiler::EcsBackend> = None;
    let mut file: Option<&str>  = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--gpu" => {
                i += 1;
                if let Some(name) = args.get(i) {
                    gpu = Some(name.clone());
                } else {
                    eprintln!("error: --gpu requires a profile name");
                    process::exit(1);
                }
            }
            "--target" => {
                i += 1;
                match args.get(i) {
                    Some(t) if interpreter::gpu_profile::TARGETS.contains(&t.as_str()) => target = Some(t.clone()),
                    Some(t) => {
                        eprintln!("error: unknown target '{t}'");
                        eprintln!("hint:  supported targets: {}", interpreter::gpu_profile::TARGETS.join(", "));
                        process::exit(1);
                    }
                    None => {
                        eprintln!("error: --target requires a value");
                        process::exit(1);
                    }
                }
            }
            // Set once, immediately — read back via DepPolicy::from_env() (src/git_deps.rs)
            // wherever a [deps] resolution actually happens, rather than threading a `policy`
            // parameter through every intermediate function between here and there.
            "--locked" => { std::env::set_var("BORING_LOCKED", "1"); }
            "--offline" => { std::env::set_var("BORING_OFFLINE", "1"); }
            // Read back by `report_inferred_qualifiers` — same "well-known name, not a
            // threaded parameter" shape as `--locked`/`--offline`.
            "--show-qualifiers" => { std::env::set_var("BORING_SHOW_QUALIFIERS", "1"); }
            // `@provide(env = "...")` (docs/book.md §33) — just
            // recognized here so it isn't rejected as an unknown flag; the actual value is
            // read back independently by `current_env_flag()` (`main.rs`), the same
            // "set/read via a well-known name, not threaded as a parameter" shape as
            // `--locked`/`--offline` just above.
            "--env" => {
                i += 1;
                if args.get(i).is_none() {
                    eprintln!("error: --env requires a value");
                    process::exit(1);
                }
            }
            "--ecs" => {
                i += 1;
                match args.get(i).map(|s| s.as_str()) {
                    Some("bevy") | Some("bevy_ecs") => ecs = Some(transpiler::EcsBackend::Bevy),
                    Some("boring") => ecs = Some(transpiler::EcsBackend::Boring),
                    Some(other) => {
                        eprintln!("error: unknown ecs backend '{other}' — expected bevy or boring");
                        process::exit(1);
                    }
                    None => {
                        eprintln!("error: --ecs requires a value (bevy or boring)");
                        process::exit(1);
                    }
                }
            }
            "--" => {
                // Everything after `--` is passed to the script via args() — stop parsing here.
                break;
            }
            s if !s.starts_with('-') => {
                if file.is_some() {
                    eprintln!("error: unexpected extra argument '{s}' (a file was already given)");
                    process::exit(1);
                }
                file = Some(args[i].as_str());
            }
            other => {
                eprintln!("error: unknown run flag '{other}'");
                process::exit(1);
            }
        }
        i += 1;
    }
    (gpu, target, ecs, file)
}

/// `boring update [<name>]` — forces a fresh resolution of one (or, with no `name`, every) git
/// `[deps]` dependency, ignoring `boring.lock`'s existing pin, and rewrites the lock with
/// whatever it lands on. Ordinary `boring run`/`boring build` deliberately do the opposite
/// (`BoringToml::resolve_deps` prefers the lock over the network) — this command is the only
/// way to deliberately move a `branch`/`tag`/default-branch dependency forward. A `rev`-pinned
/// dependency is reported and skipped (already exact; edit `boring.toml` to change it) rather
/// than treated as an error, and a `path` dependency named explicitly is a real error (nothing
/// to update). Must be run from a project directory (the same `./boring.toml`-in-cwd convention
/// `boring build`'s own project mode already uses — see `load_project_toml`).
fn parse_update_command(args: &[String]) {
    let name_filter: Option<&str> = match args.first() {
        None => None,
        Some(s) if !s.starts_with('-') => Some(s.as_str()),
        Some(other) => {
            eprintln!("error: unknown update flag '{other}'");
            process::exit(1);
        }
    };

    let (toml, toml_path) = load_project_toml();
    let boring_toml_dir = toml_path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut lock = git_deps::BoringLock::load(&boring_toml_dir);

    let mut matched = name_filter.is_none();
    let mut any_git_dep = false;
    for (name, raw_value) in &toml.deps {
        if let Some(filter) = name_filter {
            if name != filter { continue; }
        }
        let spec = match BoringToml::parse_dep_value(raw_value) {
            Ok(s) => s,
            Err(e) => { eprintln!("error: {e}"); process::exit(1); }
        };
        let (url, gitref) = match spec {
            DepSpec::Git { url, gitref, .. } => (url, gitref),
            DepSpec::Path { .. } => {
                if name_filter.is_some() {
                    eprintln!("error: '{name}' is a path dependency — nothing to update");
                    process::exit(1);
                }
                continue;
            }
        };
        matched = true;
        any_git_dep = true;
        match git_deps::update_git_dep(name, &url, &gitref, &mut lock) {
            Ok(git_deps::UpdateOutcome::AlreadyExact) => {
                println!("{name}: pinned to an exact commit in boring.toml — nothing to update");
            }
            Ok(git_deps::UpdateOutcome::UpToDate(sha)) => {
                println!("{name}: already up to date ({})", &sha[..sha.len().min(12)]);
            }
            Ok(git_deps::UpdateOutcome::Updated(Some(old), new)) => {
                println!("{name}: updated {} → {}", &old[..old.len().min(12)], &new[..new.len().min(12)]);
            }
            Ok(git_deps::UpdateOutcome::Updated(None, new)) => {
                println!("{name}: locked at {}", &new[..new.len().min(12)]);
            }
            Err(e) => {
                eprintln!("error: dep '{name}': {e}");
                process::exit(1);
            }
        }
    }

    if let Some(filter) = name_filter {
        if !matched {
            eprintln!("error: no [deps] entry named '{filter}'");
            process::exit(1);
        }
    } else if !any_git_dep {
        println!("no git dependencies to update");
    }

    if let Err(e) = lock.save(&boring_toml_dir) {
        eprintln!("error: {e}");
        process::exit(1);
    }
}

/// Usage text for `boring <sub> --help`. Every flag the matching parser accepts must be named
/// here; `tests/cli_subcommand_help.rs` extracts the flags from the parser source and checks it.
fn subcommand_help(sub: &str) -> Option<&'static str> {
    Some(match sub {
        "build" => "\
Usage: boring build [flags] [file.br]

Emit a Cargo project from boring.toml (project mode, no file) or from a single file.

Flags:
    --target <t>            Backend: cuda, rocm, metal, wgpu, vulkan, simd
    --linux                 Emit a Linux kernel (Rust-for-Linux, no_std) project
    --mode <m>              Memory mode: strict (default) or managed
    --threading <t>         multi (default) or single
    --ecs <backend>         ECS backend: bevy (default) or boring
    --window                Open a native 2D window when using --ecs boring
    --output-dir <dir>      Directory to write the generated project into
    --inline-auto-bytes <n> Size threshold for automatic 'inline qualifier inference
    --instrument            Instrument functions (coverage + trace journals)
    --emit-rust             Print generated Rust to stdout (no project created)
    --emit-bri[=mono|full]  Also write the .bri (Boring inferred) files to <project>/bri/:
                            valid Boring showing what the compiler decided (mono: the program
                            after specialisation; full: also the inferred ownership qualifiers)
    --compile               Transpile, then run cargo build in the generated project
    --rust-options \"<f>\"   Extra flags for cargo build (implies --compile)
    --sanitize <s>          Sanitizer: address, thread or memory (nightly toolchain)
    --locked                Fail instead of creating/updating a boring.lock entry
    --offline               Never touch the network for a git [deps] dependency
    --show-qualifiers       List the inferred ownership qualifiers, with the reason of each (`check --emit-bri=full` writes the result into a file)
    --env <name>            Environment name for @provide(env = \"...\")
    -h, --help              Print this help
",
        "run" => "\
Usage: boring run [flags] [file.br] [-- script args]

Run a single file, or the project in the current directory (boring.toml) when no file is given.

Flags:
    --gpu <profile>         GPU simulation profile (built-in name or path/to/profile.toml)
    --ecs <backend>         ECS backend: boring (default in interpreter) or bevy
    --target <t>            Check the GPU profile can use backend t (cuda, rocm, metal, wgpu, ...)
    --locked                Fail instead of creating/updating a boring.lock entry
    --offline               Never touch the network for a git [deps] dependency
    --show-qualifiers       List the inferred ownership qualifiers, with the reason of each (`check --emit-bri=full` writes the result into a file)
    --env <name>            Environment name for @provide(env = \"...\")
    --                      Everything after is passed to the script (args())
    -h, --help              Print this help
",
        "check" => "\
Usage: boring check [--show-types] [--emit-bri[=mono|full]] [--out <dir>] <file.br>

Type-check a file without running it.

Flags:
    --show-types            Print the headers inferred for untyped parameters/fields (`--emit-bri` shows them in the whole program)
    --emit-bri[=mono|full]  Print the .bri (Boring inferred) of the file on stdout: valid Boring
                            that shows what the compiler decided (mono: the program after
                            specialisation, the default; full: also the inferred ownership qualifiers)
    --out <dir>             With --emit-bri: write <dir>/<file>.bri instead of printing it
    -h, --help              Print this help
",
        "api" => "\
Usage: boring api <file.br>
       boring api --check <snapshot> <file.br>

Print a snapshot of the file's @api signatures, or compare against a snapshot.

Flags:
    --check <snapshot>      Fail on a removed/changed @api signature
    -h, --help              Print this help
",
        "update" => "\
Usage: boring update [<name>]

Refresh every git [deps] dependency (or just <name>) and re-pin boring.lock.

Flags:
    -h, --help              Print this help
",
        "new" => "\
Usage: boring new <name>

Create a new project directory with a boring.toml and main.br.

Flags:
    -h, --help              Print this help
",
        _ => return None,
    })
}

fn run() {
    let args: Vec<String> = std::env::args().collect();

    // `boring <sub> --help` / `-h`: print that subcommand's usage on stdout, exit 0.
    // Only flags before a `--` separator count (after it they belong to the script).
    if let Some(sub) = args.get(2).and(args.get(1)) {
        if let Some(text) = subcommand_help(sub) {
            let wants_help = args[2..].iter().take_while(|a| a.as_str() != "--")
                .any(|a| a == "--help" || a == "-h");
            if wants_help {
                print!("{text}");
                process::exit(0);
            }
        }
    }

    match args.get(1).map(|s| s.as_str()) {
        Some("--help") | Some("-h") => {
            print_help();
            process::exit(0);
        }

        // â”€â”€ Project commands â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        Some("new") => {
            let name = args.get(2).unwrap_or_else(|| {
                eprintln!("usage: boring new <name>");
                process::exit(1);
            });
            new_project(name);
        }
        Some("run") => {
            // Parse optional: --gpu <profile> --ecs <bevy|boring> before the file path.
            let run_args = &args[2..];
            let (gpu_profile_name, run_target, ecs_override, file_arg) = parse_run_flags(run_args);
            // `--gpu P --target T`: refuse a profile that cannot belong to backend T
            // (e.g. an NVIDIA profile with `--target metal`). `--target` alone has nothing to check.
            if let (Some(name), Some(target)) = (&gpu_profile_name, &run_target) {
                let checked = interpreter::gpu_profile::GpuProfile::load(name)
                    .and_then(|p| p.check_target(target));
                if let Err(e) = checked {
                    eprintln!("error: {e}");
                    process::exit(1);
                }
            }
            // Everything after a `--` separator is the script's own argv, passed
            // through untouched (see args()'s doc comment in interpreter/mod.rs).
            // `parse_run_flags` already rejects any bare positional beyond the file,
            // so `--` is the only way script args reach here.
            let script_args: Vec<String> = match run_args.iter().position(|s| s == "--") {
                Some(sep) => run_args[sep + 1..].to_vec(),
                None => Vec::new(),
            };
            match file_arg {
                Some(path) => run_file(path, gpu_profile_name.as_deref(), ecs_override, &script_args),
                None       => run_project(ecs_override, &script_args),
            }
        }
        Some("build") => {
            // The UI runtime adapter (`View` methods generated by `lower_view`) is interpreter-only.
            lower_view::set_runtime_methods(false);
            let build_args = &args[2..];
            parse_build_command(build_args);
        }
        Some("update") => {
            parse_update_command(&args[2..]);
        }
        Some("check") => {
            let rest = &args[2..];
            let show = rest.iter().any(|a| a == "--show-types");
            let bri = parse_emit_bri_flag(rest);
            let out_dir = rest.iter().position(|a| a == "--out").and_then(|i| rest.get(i + 1)).cloned();
            let mut skip_next = false;
            let path = rest.iter().find(|a| {
                if skip_next { skip_next = false; return false; }
                if *a == "--out" { skip_next = true; return false; }
                !a.starts_with("--")
            });
            let Some(path) = path else {
                eprintln!("usage: boring check [--show-types] [--emit-bri[=mono|full]] [--out <dir>] <file.br>");
                process::exit(1);
            };
            check_file(path, show);
            if let Some(mode) = bri {
                emit_bri_for_check(path, mode, out_dir.as_deref());
            }
        }

        Some("api") => api_command(&args[2..]),

        Some(path) => run_file(path, None, None, &args[2..]),
        None => {
            print_help();
            process::exit(1);
        }
    }
}

fn print_help() {
    eprintln!("Boring language runner and transpiler");
    eprintln!();
    eprintln!("USAGE:");
    eprintln!("    boring new <name>          Create a new project");
    eprintln!("    boring run                 Run the project in the current directory");
    eprintln!("    boring run <file.br>       Run a single file");
    eprintln!("    boring run --gpu <profile> <file.br>  Run with a GPU simulation profile");
    eprintln!("                               Built-in profiles: default, v100, a100, rtx3090, rtx4090, h100,");
    eprintln!("                                                  m1, m2, m3 (Apple), rx6600, rx7900xtx (AMD)");
    eprintln!("    boring run --gpu <profile> --target <t> <file.br>  Same, erroring if the profile's vendor can't use target t");
    eprintln!("                               (nvidia: cuda|wgpu, amd: rocm|wgpu, apple: metal|wgpu, generic: any)");
    eprintln!("                               Custom profile:    --gpu path/to/profile.toml");
    eprintln!("    boring run --locked        Fail instead of creating/updating a boring.lock entry");
    eprintln!("    boring run --show-qualifiers  List the inferred qualifiers: 'kernel'global/'kernel'unified for kernel.tensors operands, plus CPU ownership ('owned/'actor/borrow...) of unannotated params and lets (also on build)");
    eprintln!("    boring run --offline       Never touch the network for a git [deps] dependency");
    eprintln!("    boring check --show-types <file.br>  Print the headers inferred for untyped parameters/fields (implicit generics); `--emit-bri` shows them in the whole program");
    eprintln!("    boring check --emit-bri[=mono|full] [--out <dir>] <file.br>  Print (or write) the .bri \"Boring inferred\" file: valid Boring showing what the compiler decided");
    eprintln!("    boring api <file.br>       Print a snapshot of the file's @api signatures");
    eprintln!("    boring api --check <snapshot> <file.br>  Fail on a removed/changed @api signature compared with a snapshot");
    eprintln!("    boring build               Emit a Cargo project from boring.toml");
    eprintln!("    boring build <file.br>     Emit a Cargo project from a single file");
    eprintln!("    boring build --mode managed              Use managed memory mode (Arc<Mutex> defaults)");
    eprintln!("    boring build --threading single          Use single-thread Tokio runtime");
    eprintln!("    boring build --instrument                Instrument functions (coverage + trace journals)
    boring build --emit-rust                 Print generated Rust source to stdout (no project created)
    boring build --sanitize address|thread|memory  Enable a sanitizer (requires nightly toolchain)
    boring build --compile                   Transpile then run cargo build in the generated project
    boring build --rust-options \"<flags>\"   Pass extra flags to cargo build (implies --compile)
                                            Example: --rust-options \"--release\"");
    eprintln!("    boring build --locked      Fail instead of creating/updating a boring.lock entry");
    eprintln!("    boring build --offline     Never touch the network for a git [deps] dependency");
    eprintln!("    boring build --linux                     Emit a Linux kernel Cargo project from boring.toml");
    eprintln!("    boring build --linux <file.br>           Emit a Linux kernel Cargo project from a single file");
    eprintln!("    boring build --target cuda               Emit a CUDA Cargo project from boring.toml");
    eprintln!("    boring build --target cuda <file.br>     Emit a CUDA Cargo project from a single file");
    eprintln!("    boring build --target rocm               Emit a ROCm/HIP Cargo project from boring.toml (AMD GPUs)");
    eprintln!("    boring build --target rocm <file.br>     Emit a ROCm/HIP Cargo project from a single file");
    eprintln!("    boring build --target metal              Emit a Metal Cargo project from boring.toml");
    eprintln!("    boring build --target metal <file.br>    Emit a Metal Cargo project from a single file");
    eprintln!("    boring build --target wgpu               Emit a wgpu Cargo project from boring.toml (Windows/Linux/macOS)");
    eprintln!("    boring build --target wgpu <file.br>     Emit a wgpu Cargo project from a single file");
    eprintln!("    boring build --target vulkan             Emit a native Vulkan (GLSL/SPIR-V + ash) Cargo project from boring.toml");
    eprintln!("    boring build --target vulkan <file.br>   Emit a native Vulkan Cargo project from a single file");
    eprintln!("    boring build --target simd               Emit a CPU SIMD Cargo project from boring.toml");
    eprintln!("    boring build --target simd <file.br>     Emit a CPU SIMD Cargo project from a single file");
    eprintln!("    boring <file.br>           Run a single file (shorthand)");
    eprintln!("    boring update              Refresh every git [deps] dependency and re-pin boring.lock");
    eprintln!("    boring update <name>       Refresh just that one git dependency");
}

// â”€â”€â”€ Project commands â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// `boring new <name>` â€” scaffold a project directory.
fn new_project(name: &str) {
    // Validate name
    if name.starts_with('-') || name.contains('/') || name.contains('\\') {
        eprintln!("error: invalid project name '{}'", name);
        process::exit(1);
    }

    let project_dir = PathBuf::from(name);
    if project_dir.exists() {
        eprintln!("error: directory '{}' already exists", name);
        process::exit(1);
    }

    // Create directory
    if let Err(e) = std::fs::create_dir(&project_dir) {
        eprintln!("error: cannot create directory '{}': {}", name, e);
        process::exit(1);
    }

    // Write boring.toml
    let toml_content = format!(
        "[project]\nname = \"{name}\"\nversion = \"0.1.0\"\n"
    );
    let toml_path = project_dir.join("boring.toml");
    if let Err(e) = std::fs::write(&toml_path, toml_content) {
        eprintln!("error: cannot write boring.toml: {}", e);
        process::exit(1);
    }

    // Write main.br
    let main_content = format!("print \"Hello from {name}!\"\n");
    let main_path = project_dir.join("main.br");
    if let Err(e) = std::fs::write(&main_path, main_content) {
        eprintln!("error: cannot write main.br: {}", e);
        process::exit(1);
    }

    eprintln!("Created project '{}'", name);
    eprintln!("    cd {name} && boring run");
}

/// `boring run` â€” run the project described by `boring.toml` in the current directory.
fn run_project(ecs_override: Option<transpiler::EcsBackend>, script_args: &[String]) {
    let (toml, _) = load_project_toml();
    run_file(&toml.main, None, ecs_override.or(toml.ecs), script_args);
}

/// `boring build` — emit a Cargo project from the `boring.toml` main file.
fn build_project_with_config(config: transpiler::TranspileConfig, ecs_override: Option<transpiler::EcsBackend>) {
    let (toml, _) = load_project_toml();
    // Merge `boring.toml`'s `[external_types]` supplement into the CLI-flag-derived config
    // — same "layer project config on top" shape as `config_with_dir` below in
    // `emit_rust_to_dir`, just at the `boring.toml`-loading point instead of the
    // source-file-loading point.
    let config = config_with_toml(config, &toml, ecs_override);
    emit_rust_with_version_and_config(&toml.main, &toml.version, config, &toml.dependencies);
}

/// `boring build --linux` — emit a Linux kernel Cargo project from `boring.toml`.
fn build_project_kernel() {
    let (toml, _) = load_project_toml();
    emit_kernel_with_version(&toml.main, &toml.version);
}

/// Parse `boring build [flags] [file.br]` arguments after the `build` subcommand.
fn parse_build_command(build_args: &[String]) {
    use transpiler::{TranspileConfig, TranspileMode, ThreadingMode};

    let mut target_kernel = false;
    let mut target_cuda   = false;
    let mut target_rocm   = false;
    let mut target_metal  = false;
    let mut target_wgpu   = false;
    let mut target_vulkan = false;
    let mut target_simd   = false;
    let mut multi_skipped: Vec<(multi_target::Backend, String)> = Vec::new();
    let mut mode = TranspileMode::Strict;
    let mut threading = ThreadingMode::Multi;
    let mut ecs_override: Option<transpiler::EcsBackend> = None;
    let mut ecs_window = false;
    let mut inline_auto_bytes: usize = 256;
    let mut instrument = false;
    let mut sanitize: Option<&'static str> = None;
    let mut emit_rust = false;
    let mut emit_bri: Option<bri::BriMode> = None;
    let mut compile = false;
    let mut rust_options: Vec<String> = Vec::new();
    let mut file: Option<&str> = None;
    let mut output_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < build_args.len() {
        match build_args[i].as_str() {
            "--target" => {
                i += 1;
                // A backend name, `all`, or a comma-separated list (`cuda,metal`).
                let Some(value) = build_args.get(i) else {
                    eprintln!("error: --target requires a value");
                    eprintln!("hint:  supported targets: cuda, rocm, metal, wgpu, simd, all, or a comma-separated list (use --linux for Rust-for-Linux)");
                    process::exit(1);
                };
                if value.trim() == "vulkan" {
                    target_vulkan = true;
                } else {
                    match multi_target::parse_targets(value) {
                        Ok((backends, skipped)) => {
                            for backend in &backends {
                                match backend {
                                    multi_target::Backend::Cuda  => target_cuda  = true,
                                    multi_target::Backend::Rocm  => target_rocm  = true,
                                    multi_target::Backend::Metal => target_metal = true,
                                    multi_target::Backend::Wgpu  => target_wgpu  = true,
                                    multi_target::Backend::Simd  => target_simd  = true,
                                }
                            }
                            multi_skipped.extend(skipped);
                        }
                        Err(msg) => {
                            eprintln!("error: {}", msg);
                            eprintln!("hint:  supported targets: cuda, rocm, metal, wgpu, vulkan, simd, all, or a comma-separated list (use --linux for Rust-for-Linux)");
                            process::exit(1);
                        }
                    }
                }
            }
            "--linux" => target_kernel = true,
            "--mode" => {
                i += 1;
                match build_args.get(i).map(|s| s.as_str()) {
                    Some("strict")  => mode = TranspileMode::Strict,
                    Some("managed") => mode = TranspileMode::Managed,
                    Some(m) => {
                        eprintln!("error: unknown mode '{}' â€” expected strict or managed", m);
                        process::exit(1);
                    }
                    None => {
                        eprintln!("error: --mode requires a value (strict or managed)");
                        process::exit(1);
                    }
                }
            }
            "--threading" => {
                i += 1;
                match build_args.get(i).map(|s| s.as_str()) {
                    Some("multi")  => threading = ThreadingMode::Multi,
                    Some("single") => threading = ThreadingMode::Single,
                    Some(t) => {
                        eprintln!("error: unknown threading model '{}' â€” expected single or multi", t);
                        process::exit(1);
                    }
                    None => {
                        eprintln!("error: --threading requires a value (single or multi)");
                        process::exit(1);
                    }
                }
            }
            "--ecs" => {
                i += 1;
                match build_args.get(i).map(|s| s.as_str()) {
                    Some("bevy") | Some("bevy_ecs") => ecs_override = Some(transpiler::EcsBackend::Bevy),
                    Some("boring") => ecs_override = Some(transpiler::EcsBackend::Boring),
                    Some(e) => {
                        eprintln!("error: unknown ecs backend '{}' — expected bevy or boring", e);
                        process::exit(1);
                    }
                    None => {
                        eprintln!("error: --ecs requires a value (bevy or boring)");
                        process::exit(1);
                    }
                }
            }
            "--window" => ecs_window = true,
            "--output-dir" => {
                i += 1;
                match build_args.get(i) {
                    Some(dir) => output_dir = Some(PathBuf::from(dir)),
                    None => {
                        eprintln!("error: --output-dir requires a path");
                        process::exit(1);
                    }
                }
            }
            "--inline-auto-bytes" => {
                i += 1;
                match build_args.get(i).and_then(|s| s.parse::<usize>().ok()) {
                    Some(n) => inline_auto_bytes = n,
                    None => {
                        eprintln!("error: --inline-auto-bytes requires a positive integer");
                        process::exit(1);
                    }
                }
            }
            "--instrument" => instrument = true,
            "--emit-rust"  => emit_rust = true,
            // `.bri` ("Boring inferred") output, written to `<project>/bri/` (docs/design-notes/typed-specialisation.md).
            "--emit-bri" => emit_bri = Some(bri::BriMode::Mono),
            a if a.starts_with("--emit-bri=") => emit_bri = parse_emit_bri_flag(&build_args[i..=i]),
            "--compile"    => compile = true,
            // See parse_run_flags's matching arms for why these are env vars, not a threaded
            // parameter — read back via DepPolicy::from_env() (src/git_deps.rs).
            "--locked"  => { std::env::set_var("BORING_LOCKED", "1"); }
            "--offline" => { std::env::set_var("BORING_OFFLINE", "1"); }
            "--show-qualifiers" => { std::env::set_var("BORING_SHOW_QUALIFIERS", "1"); }
            // `@provide(env = "...")` (docs/book.md §33) — see
            // `parse_run_flags`'s matching arm for why this is just recognized (not stored)
            // here; the value is read back independently by `current_env_flag()`.
            "--env" => {
                i += 1;
                if build_args.get(i).is_none() {
                    eprintln!("error: --env requires a value");
                    process::exit(1);
                }
            }
            "--rust-options" => {
                i += 1;
                match build_args.get(i) {
                    Some(opts) => {
                        rust_options.extend(opts.split_whitespace().map(|s| s.to_string()));
                        compile = true;
                    }
                    None => {
                        eprintln!("error: --rust-options requires a value");
                        process::exit(1);
                    }
                }
            }
            "--sanitize" => {
                i += 1;
                match build_args.get(i).map(|s| s.as_str()) {
                    Some("address") => sanitize = Some("address"),
                    Some("thread")  => sanitize = Some("thread"),
                    Some("memory")  => sanitize = Some("memory"),
                    Some(s) => {
                        eprintln!("error: unknown sanitizer '{}' â€” expected address, thread, or memory", s);
                        process::exit(1);
                    }
                    None => {
                        eprintln!("error: --sanitize requires a value (address, thread, or memory)");
                        process::exit(1);
                    }
                }
            }
            arg if !arg.starts_with('-') => {
                file = Some(&build_args[i]);
            }
            arg => {
                eprintln!("error: unknown flag '{}'", arg);
                process::exit(1);
            }
        }
        i += 1;
    }

    let selected_backends: Vec<multi_target::Backend> = [
        (target_cuda, multi_target::Backend::Cuda),
        (target_rocm, multi_target::Backend::Rocm),
        (target_metal, multi_target::Backend::Metal),
        (target_wgpu, multi_target::Backend::Wgpu),
        (target_simd, multi_target::Backend::Simd),
    ].into_iter().filter(|(on, _)| *on).map(|(_, b)| b).collect();
    let multi_target_build = selected_backends.len() > 1;
    if target_kernel && !selected_backends.is_empty() {
        eprintln!("error: --linux cannot be combined with --target");
        process::exit(1);
    }
    if multi_target_build && emit_rust {
        eprintln!("error: --emit-rust does not support several targets; select one");
        process::exit(1);
    }

    if target_kernel && threading != ThreadingMode::Multi {
        eprintln!("error: --threading is not available for the linux target");
        process::exit(1);
    }

    if target_cuda && threading != ThreadingMode::Multi {
        eprintln!("error: --threading is not available for the cuda target");
        process::exit(1);
    }
    if target_rocm && threading != ThreadingMode::Multi {
        eprintln!("error: --threading is not available for the rocm target");
        process::exit(1);
    }
    if target_metal && threading != ThreadingMode::Multi {
        eprintln!("error: --threading is not available for the metal target");
        process::exit(1);
    }

    if target_wgpu && threading != ThreadingMode::Multi {
        eprintln!("error: --threading is not available for the wgpu target");
        process::exit(1);
    }
    if target_vulkan && threading != ThreadingMode::Multi {
        eprintln!("error: --threading is not available for the vulkan target");
        process::exit(1);
    }
    if target_simd && threading != ThreadingMode::Multi {
        eprintln!("error: --threading is not available for the simd target");
        process::exit(1);
    }

    // Several backends in one crate (`--target all` / `--target cuda,metal`).
    if multi_target_build {
        let (path, version) = match file {
            Some(path) => (path.to_string(), "0.1.0".to_string()),
            None => {
                let (toml, _) = load_project_toml();
                (toml.main.clone(), toml.version.clone())
            }
        };
        let project_dir = multi_target::emit_multi(&path, &version, &selected_backends, &multi_skipped);
        if compile {
            run_cargo_build(&project_dir, &rust_options);
        }
        return;
    }

    // CUDA target â€” short-circuit before the general config path.
    if target_cuda {
        match file {
            Some(path) => { emit_cuda(path, "0.1.0"); return; }
            None => {
                let (toml, _) = load_project_toml();
                emit_cuda(&toml.main, &toml.version);
                return;
            }
        }
    }

    // ROCm target — short-circuit before the general config path.
    if target_rocm {
        match file {
            Some(path) => { emit_rocm(path, "0.1.0"); return; }
            None => {
                let (toml, _) = load_project_toml();
                emit_rocm(&toml.main, &toml.version);
                return;
            }
        }
    }

    // Metal target.
    if target_metal {
        match file {
            Some(path) => { emit_metal(path, "0.1.0"); return; }
            None => {
                let (toml, _) = load_project_toml();
                emit_metal(&toml.main, &toml.version);
                return;
            }
        }
    }

    // wgpu target.
    if target_wgpu {
        match file {
            Some(path) => { emit_wgpu(path, "0.1.0"); return; }
            None => {
                let (toml, _) = load_project_toml();
                emit_wgpu(&toml.main, &toml.version);
                return;
            }
        }
    }

    // Vulkan target.
    if target_vulkan {
        match file {
            Some(path) => { emit_vulkan(path, "0.1.0"); return; }
            None => {
                let (toml, _) = load_project_toml();
                emit_vulkan(&toml.main, &toml.version);
                return;
            }
        }
    }

    if target_simd {
        match file {
            Some(path) => { emit_simd(path, "0.1.0"); return; }
            None => {
                let (toml, _) = load_project_toml();
                emit_simd(&toml.main, &toml.version);
                return;
            }
        }
    }

    if emit_bri.is_some() && (emit_rust || target_kernel || target_cuda || target_rocm || target_metal || target_wgpu || target_vulkan || target_simd) {
        eprintln!("error: --emit-bri writes into the generated Rust project of a plain `boring build`; it does not combine with --emit-rust, --linux or --target (use `boring check --emit-bri` for a standalone .bri)");
        process::exit(1);
    }

    let ecs_backend = ecs_override.unwrap_or(transpiler::EcsBackend::Boring);
    let config = TranspileConfig { mode, threading, ecs_backend, ecs_window, inline_auto_bytes, instrument, sanitize, source_dir: PathBuf::new(), gpu_kernels: Vec::new(), gpu_kernel_generic_names: std::collections::HashMap::new(), is_gpu_target: false, is_simd_target: false, wgpu_dynamic_block: false, gpu_top_level_handled_by_host: false, screen_setup: None, external_tuple_structs: Vec::new(), external_const_fns: Vec::new(), external_optional_fields: Vec::new(), known_derives: Vec::new(), deps: std::collections::HashMap::new(), external_fns: Vec::new(), external_field_types: Vec::new(), unified_routing: false };

    if emit_rust {
        match file {
            Some(path) => {
                // Same `[external_types]`/`[derives]`/`external_fns` merge as the `None`
                // branch below — needed here too since `boring build --emit-rust some/file.br`
                // (file passed explicitly) and `boring build --emit-rust` (relying on
                // boring.toml's `main` field pointing at that same file) must produce the
                // same transpile config for the same source file. `find_project_root` is the
                // same helper `print_rust`'s own `[deps]` resolution below already uses to
                // locate this file's `boring.toml`.
                let config = match load_toml_for_file(path) {
                    Some(toml) => config_with_toml(config, &toml, ecs_override),
                    None => config,
                };
                print_rust(path, config)
            }
            None => {
                let (toml, _) = load_project_toml();
                let config = config_with_toml(config, &toml, ecs_override);
                print_rust(&toml.main, config);
            }
        }
        return;
    }

    let project_dir = match (target_kernel, file, output_dir) {
        (true,  Some(path), _)          => { emit_kernel(path); return; }
        (true,  None, _)                => { build_project_kernel(); return; }
        (false, Some(path), Some(dir))  => {
            let (config, deps) = file_mode_config(path, config, ecs_override);
            emit_rust_to_dir(path, "0.1.0", config, dir.clone(), &deps);
            dir
        }
        (false, Some(path), None)       => {
            let stem = std::path::Path::new(path)
                .file_stem().map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "output".to_string());
            let base = std::path::Path::new(path).parent().unwrap_or(std::path::Path::new("."));
            let dir = base.join(rust_dir_name_full(&stem, &config.threading, &config.mode));
            let (config, deps) = file_mode_config(path, config, ecs_override);
            emit_rust_with_version_and_config(path, "0.1.0", config, &deps);
            dir
        }
        (false, None, _)                => {
            let (toml, _) = load_project_toml();
            let stem = std::path::Path::new(&toml.main)
                .file_stem().map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "output".to_string());
            let base = std::path::Path::new(&toml.main).parent().unwrap_or(std::path::Path::new("."));
            let dir = base.join(rust_dir_name_full(&stem, &config.threading, &config.mode));
            build_project_with_config(config, ecs_override);
            dir
        }
    };

    if let Some(level) = emit_bri {
        let entry = match file {
            Some(path) => path.to_string(),
            None => load_project_toml().0.main,
        };
        write_bri_files(&project_dir, Path::new(&entry), level);
    }

    if compile {
        run_cargo_build(&project_dir, &rust_options);
    }
}

fn run_cargo_build(project_dir: &PathBuf, rust_options: &[String]) {
    let mut cmd = std::process::Command::new("cargo");
    cmd.arg("build");
    cmd.args(rust_options);
    cmd.current_dir(project_dir);

    eprintln!("Running: cargo build {}", rust_options.join(" "));
    match cmd.status() {
        Ok(status) if status.success() => {}
        Ok(status) => {
            eprintln!("error: cargo build exited with status {}", status);
            process::exit(status.code().unwrap_or(1));
        }
        Err(e) => {
            eprintln!("error: failed to invoke cargo: {}", e);
            process::exit(1);
        }
    }
}

// â”€â”€â”€ Core: interpret â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// `boring check [--show-types] <file.br>`: lex + parse (every inference pass runs in `parse`),
/// then print the implicit-generics headers when asked. Does not run the semantic checker.
fn check_file(path: &str, show_types: bool) {
    let path = PathBuf::from(path);
    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read '{}': {}", path.display(), e);
            process::exit(1);
        }
    };
    let tokens = match lexer::lex_all(&source) {
        Ok(t) => t,
        Err(errors) => {
            report_lex_errors(&path, &source, &errors);
            process::exit(1);
        }
    };
    infer_actor_params::set_import_context(&path);
    let program = match parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => {
            report_error(&path, &source, e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    };
    if show_types {
        // Imported declarations (sibling files, `[deps]`, stdlib) take part, as in `run`/`build`.
        let deps = find_project_root(&path)
            .and_then(|root| {
                let toml_src = std::fs::read_to_string(root.join("boring.toml")).ok()?;
                BoringToml::parse(&toml_src).resolve_deps(&root).ok()
            })
            .unwrap_or_default();
        let imported = match path.parent() {
            Some(dir) => infer_return_types::collect_inference_imports(&program.items, dir, &deps),
            None => Vec::new(),
        };
        let out = show_types::render_with_imports(&program, &imported);
        if !out.is_empty() {
            println!("{out}");
        }
    }
    // The same semantic checker `boring run`/`boring build` run before doing anything else
    // (same front-end desugarings, same `[deps]`), so `check` rejects exactly what they reject
    // — before, it only lexed and parsed, and exited 0 on e.g. a missing required argument.
    let deps = match find_project_root(&path) {
        Some(root) => match std::fs::read_to_string(root.join("boring.toml")) {
            Ok(toml_src) => match BoringToml::parse(&toml_src).resolve_deps(&root) {
                Ok(resolved) => resolved,
                Err(e) => {
                    eprintln!("error: {e}");
                    process::exit(1);
                }
            },
            Err(_) => Default::default(),
        },
        None => Default::default(),
    };
    let program = desugar_inline_kernel::desugar_inline_kernels(program);
    let program = desugar_labeled_array::desugar_labeled_array(program);
    let program = desugar_array_block_or_exit(&path, &source, program);
    let program = desugar_inject_or_exit(&path, &source, program, &deps);
    if report_check_result(&path, &source, check_with_imports(&path, &program, &deps)) {
        process::exit(1);
    }
}

/// `--emit-bri` / `--emit-bri=mono` / `--emit-bri=full` among `args`: the requested `.bri` level.
/// An unknown level is a usage error.
fn parse_emit_bri_flag(args: &[String]) -> Option<bri::BriMode> {
    for a in args {
        if a == "--emit-bri" {
            return Some(bri::BriMode::Mono);
        }
        if let Some(level) = a.strip_prefix("--emit-bri=") {
            return match level {
                "mono" => Some(bri::BriMode::Mono),
                "full" => Some(bri::BriMode::Full),
                other => {
                    eprintln!("error: unknown --emit-bri level '{other}' (expected mono or full)");
                    process::exit(1);
                }
            };
        }
    }
    None
}

/// The program as the parser leaves it for `path` (every inference and specialisation pass runs in
/// `parse`), before the later desugarings (`desugar_inline_kernel`, `desugar_labeled_array`,
/// `desugar_array_block`, `desugar_inject`), which a `.bri` reader runs again, with its source
/// text. Exits with a diagnostic on error.
fn front_end_program(path: &Path) -> (ast::Program, String) {
    let source = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read '{}': {}", path.display(), e);
            process::exit(1);
        }
    };
    let tokens = match lexer::lex_all(&source) {
        Ok(t) => t,
        Err(errors) => {
            report_lex_errors(path, &source, &errors);
            process::exit(1);
        }
    };
    infer_actor_params::set_import_context(path);
    let program = match parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => {
            report_error(path, &source, e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    };
    (program, source)
}

/// The text of the `.bri` of `path` at `mode`. `full` runs the compile pipeline up to the transpile
/// (the ownership inference lives there) to collect the qualifiers it chooses. Exits on error.
fn bri_text(path: &Path, mode: bri::BriMode) -> String {
    bri_text_and_uses(path, mode).0
}

/// Like `bri_text`, also giving the names of the bare `use <name>` imports of the file (sibling
/// files of the same project).
fn bri_text_and_uses(path: &Path, mode: bri::BriMode) -> (String, Vec<String>) {
    specialize_untyped::clear_origins();
    let (program, source) = front_end_program(path);
    let uses: Vec<String> = program.items.iter().filter_map(|i| match i {
        ast::Item::Use(u) if u.path.len() == 1 && u.items.is_empty() && !u.glob => Some(u.path[0].clone()),
        _ => None,
    }).collect();
    let mut decisions: Vec<bri::full::QualDecision> = Vec::new();
    let mut shared = transpiler::SharedDecision::default();
    let deps = find_project_root(path)
        .and_then(|root| {
            let toml_src = std::fs::read_to_string(root.join("boring.toml")).ok()?;
            BoringToml::parse(&toml_src).resolve_deps(&root).ok()
        })
        .unwrap_or_default();
    // `full` also shows what the transpiler's monomorphizer made (explicit `<..>` and qualifier-generic instances).
    // It needs the registrations the transpiler makes while scanning the whole file graph, which can stop on sugar
    // the later desugarings remove (a labeled multi-dimensional array): the file then keeps its generics as written.
    let program = if mode == bri::BriMode::Full {
        let source_dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let cfg = transpiler::TranspileConfig { source_dir, deps: deps.clone(), ..Default::default() };
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| transpiler::monomorphized_for_bri(&program, cfg)));
        std::panic::set_hook(previous_hook);
        match result { Ok(Some(p)) => p, _ => program }
    } else { program };
    if mode == bri::BriMode::Full {
        let d = desugar_inline_kernel::desugar_inline_kernels(program.clone());
        // Taken here: the check below reports and drains them.
        let gpu = desugar_tensor_quals::take_decisions();
        let d = desugar_labeled_array::desugar_labeled_array(d);
        let d = desugar_array_block_or_exit(path, &source, d);
        let d = desugar_inject_or_exit(path, &source, d, &deps);
        let d = escape_keyword_fields::escape_keyword_fields(d);
        if report_check_result(path, &source, check_with_imports(path, &d, &deps)) { process::exit(1); }
        let source_dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let cfg = transpiler::TranspileConfig { source_dir, deps, ..Default::default() };
        let out = transpiler::transpile_with_config(&d, cfg);
        if !out.errors.is_empty() {
            // The program needs a target this command does not select (a kernel on `std`): the
            // transpiler's choices are not available, so the file shows what `mono` shows.
            eprintln!("warning: {}: the transpiler cannot run on it here, so the .bri has no inferred qualifiers ({})",
                path.display(), out.errors.first().map(|e| e.to_string()).unwrap_or_default());
            let _ = transpiler::take_shared_decision();
            let _ = transpiler::take_cpu_decisions();
            return match bri::print_program_mode(&program, mode, &decisions, &shared) {
                Ok(t) => (t, uses),
                Err(e) => { eprintln!("error: {path}: {e}", path = path.display()); process::exit(1); }
            };
        }
        shared = transpiler::take_shared_decision();
        let mut cpu = transpiler::take_cpu_decisions();
        for g in gpu {
            let qual = if g.qual == "'kernel'unified" { ast::OwnerQual::GpuUnified } else { ast::OwnerQual::GpuGlobal };
            decisions.push(bri::full::QualDecision { scope: g.scope, name: g.name, line: g.line, col: g.col, is_param: false, either_kind: true, qual });
        }
        cpu.dedup_by(|a, b| a.scope == b.scope && a.name == b.name && a.line == b.line);
        for c in cpu {
            let Some(qual) = c.qualifier else { continue };
            decisions.push(bri::full::QualDecision { scope: c.scope, name: c.name, line: c.line, col: c.col, is_param: c.kind == "param", either_kind: false, qual });
        }
    }
    match bri::print_program_mode(&program, mode, &decisions, &shared) {
        Ok(t) => (t, uses),
        Err(e) => {
            eprintln!("error: {path}: {e}", path = path.display());
            process::exit(1);
        }
    }
}

/// Writes the `.bri` of `entry` and of every sibling file it reaches through a bare `use <name>`
/// into `<project_dir>/bri/<stem>.bri` (next to `src/`, not in Cargo's `target/`).
fn write_bri_files(project_dir: &Path, entry: &Path, mode: bri::BriMode) {
    let out_dir = project_dir.join("bri");
    if let Err(e) = std::fs::create_dir_all(&out_dir) {
        eprintln!("error: cannot create '{}': {}", out_dir.display(), e);
        process::exit(1);
    }
    let mut queue = vec![entry.to_path_buf()];
    let mut seen: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    while let Some(path) = queue.pop() {
        let key = path.canonicalize().unwrap_or_else(|_| path.clone());
        if !seen.insert(key) { continue; }
        let (text, uses) = bri_text_and_uses(&path, mode);
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "output".into());
        let target = out_dir.join(format!("{stem}.bri"));
        if let Err(e) = std::fs::write(&target, text) {
            eprintln!("error: cannot write '{}': {}", target.display(), e);
            process::exit(1);
        }
        eprintln!("wrote {}", target.display());
        let dir = path.parent().unwrap_or(Path::new("."));
        for name in uses {
            let sibling = dir.join(format!("{name}.br"));
            if sibling.is_file() { queue.push(sibling); }
        }
    }
}

/// `boring check --emit-bri[=level] [--out <dir>] <file.br>`: the `.bri` of `file.br` on stdout, or
/// in `<dir>/<stem>.bri` with `--out`.
fn emit_bri_for_check(path: &str, mode: bri::BriMode, out_dir: Option<&str>) {
    let path = PathBuf::from(path);
    let text = bri_text(&path, mode);
    match out_dir {
        None => print!("{text}"),
        Some(dir) => {
            let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "output".into());
            let target = PathBuf::from(dir).join(format!("{stem}.bri"));
            if let Err(e) = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(&target, text)) {
                eprintln!("error: cannot write '{}': {}", target.display(), e);
                process::exit(1);
            }
        }
    }
}

/// `boring api <file.br>` prints the snapshot of the file's `@api` signatures;
/// `boring api --check <snapshot> <file.br>` compares them with a snapshot taken earlier and exits
/// non-zero on a breaking change (a removed or changed entry).
fn api_command(rest: &[String]) {
    let usage = || {
        eprintln!("usage: boring api <file.br>");
        eprintln!("       boring api --check <snapshot> <file.br>");
        process::exit(1);
    };
    let load = |path: &str| -> ast::Program {
        let path = PathBuf::from(path);
        let source = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("error: cannot read '{}': {}", path.display(), e);
            process::exit(1);
        });
        let tokens = match lexer::lex_all(&source) {
            Ok(t) => t,
            Err(errors) => {
                report_lex_errors(&path, &source, &errors);
                process::exit(1);
            }
        };
        infer_actor_params::set_import_context(&path);
        match parser::parse(tokens) {
            Ok(p) => p,
            Err(e) => {
                report_error(&path, &source, e.line(), e.col(), e.len(), &e.msg());
                process::exit(1);
            }
        }
    };
    match rest {
        [file] if !file.starts_with("--") => print!("{}", api_snapshot::render(&load(file))),
        [flag, snapshot, file] if flag == "--check" => {
            let text = std::fs::read_to_string(snapshot).unwrap_or_else(|e| {
                eprintln!("error: cannot read '{snapshot}': {e}");
                process::exit(1);
            });
            let old = api_snapshot::parse_snapshot(&text).unwrap_or_else(|e| {
                eprintln!("error: bad snapshot '{snapshot}': {e}");
                process::exit(1);
            });
            let d = api_snapshot::diff(&old, &api_snapshot::collect(&load(file)));
            eprint!("{}", api_snapshot::report(&d));
            if d.breaking() {
                process::exit(1);
            }
        }
        _ => usage(),
    }
}

fn run_file(path: &str, gpu_profile: Option<&str>, ecs_override: Option<transpiler::EcsBackend>, script_args: &[String]) {
    // argv[0]-style convention (see interpreter/mod.rs's `args()` doc comment):
    // the script's own path is the "program name", exactly as typed on the
    // command line — mirrors `sys.argv[0]` in Python for an interpreted script.
    let program_name = path.to_string();
    let path = PathBuf::from(path);

    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read '{}': {}", path.display(), e);
            process::exit(1);
        }
    };

    let tokens = match lexer::lex_all(&source) {
        Ok(t) => t,
        Err(errors) => {
            report_lex_errors(&path, &source, &errors);
            process::exit(1);
        }
    };

    infer_actor_params::set_import_context(&path);
    let program = match parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => {
            report_error(&path, &source, e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    };
    let program = desugar_inline_kernel::desugar_inline_kernels(program);
    let program = desugar_labeled_array::desugar_labeled_array(program);
    let program = desugar_array_block_or_exit(&path, &source, program);

    // Resolve this project's `[deps]` (if any) up front, before `desugar_inject` runs —
    // both its own same-project-multi-file registry widening (extended to also follow a
    // dep-qualified `use <name>.xxx`) and the interpreter's own `use` dispatch
    // (`exec_named_dep_use`, via `interp.set_deps` below) need the same resolved
    // `name -> path` map. Errors here (a reserved name, an unsupported `git = ...`
    // entry, ...) are fatal — same fail-fast convention as `load_project_toml`'s own
    // [external_types]/[derives] include resolution.
    let mut deps = std::collections::HashMap::new();
    let mut toml_ecs: Option<transpiler::EcsBackend> = None;
    if let Some(root) = find_project_root(&path) {
        if let Ok(toml_src) = std::fs::read_to_string(root.join("boring.toml")) {
            let toml = BoringToml::parse(&toml_src);
            toml_ecs = toml.ecs;
            match toml.resolve_deps(&root) {
                Ok(resolved) => deps = resolved,
                Err(e) => {
                    eprintln!("error: {e}");
                    process::exit(1);
                }
            }
        }
    }
    let resolved_ecs = ecs_override.or(toml_ecs);

    let program = desugar_inject_or_exit(&path, &source, program, &deps);

    if report_check_result(&path, &source, check_with_imports(&path, &program, &deps)) {
        process::exit(1);
    }

    // The interpreter never transpiles, so the CPU ownership inference only runs here, for the report.
    if std::env::var_os("BORING_SHOW_QUALIFIERS").is_some() {
        let source_dir = path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
        let cfg = transpiler::TranspileConfig { source_dir, deps: deps.clone(), ..Default::default() };
        let _ = transpiler::transpile_with_config(&program, cfg);
        report_inferred_cpu_qualifiers(&path);
    }

    // The compiled program shares a struct field only where it is a lock handle (`'actor`/
    // `'guard`, written or inferred) and copies every other one on a by-value read; the
    // interpreter needs the same set of fields to behave identically.
    let lock_fields = {
        let source_dir = path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
        let cfg = transpiler::TranspileConfig { source_dir, deps: deps.clone(), ..Default::default() };
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let out = transpiler::transpile_with_config(&program, cfg);
            let copies: Vec<_> = out.errors.into_iter().filter(transpiler::is_implicit_copy_error).collect();
            (transpiler::take_lock_fields(), copies)
        })).unwrap_or_default();
        let _ = transpiler::take_cpu_decisions();
        found
    };
    let (lock_fields, copy_errors) = lock_fields;
    // `boring build` rejects an implicit copy of a lock handle; `boring run` must too.
    if !copy_errors.is_empty() {
        report_transpile_errors(&path, &source, &copy_errors);
        process::exit(1);
    }

    let mut interp = interpreter::Interpreter::new();
    interp.lock_fields = lock_fields;
    interp.ecs_backend = resolved_ecs;

    // Forwarded to the `args()`/`raw_args()` builtins — see `user_args`'s doc
    // comment on `Interpreter`. argv[0] is the program name (this script), then
    // whatever the caller resolved as the script's own trailing arguments.
    interp.user_args = {
        let mut v = vec![program_name];
        v.extend(script_args.iter().cloned());
        v
    };

    if let Some(name) = gpu_profile {
        match interpreter::gpu_profile::GpuProfile::load(name) {
            Ok(profile) => interp.gpu_profile = profile,
            Err(e) => {
                eprintln!("error: {e}");
                eprintln!("available profiles: {}", interpreter::gpu_profile::BUILTIN_PROFILES);
                process::exit(1);
            }
        }
    }

    // Add the file's directory to the search path for `use` resolution
    if let Some(dir) = path.parent() {
        interp.add_search_path(dir.to_path_buf());
    }

    // If this file belongs to a project (an ancestor directory has a
    // `boring.toml`), also search that project's `src/` directory — so a
    // script under `test/` or `examples/` can `use` a module that lives in
    // `src/` without needing `BORING_PATH` set. See `find_project_root`.
    if let Some(root) = find_project_root(&path) {
        let src_dir = root.join("src");
        if src_dir.is_dir() {
            interp.add_search_path(src_dir);
        }
    }
    // Already resolved above (needed earlier, for desugar_inject_or_exit).
    interp.set_deps(deps);

    // Add BORING_PATH entries (uses OS path-list separator: `:` on Unix, `;` on Windows)
    if let Ok(env_path) = std::env::var("BORING_PATH") {
        for p in std::env::split_paths(&env_path) {
            interp.add_search_path(p);
        }
    }

    if let Err(e) = interp.exec_program(&program) {
        // An error raised inside an imported module carries that module's file: report
        // against it (and its own source line), not the entry file.
        match e.file.as_ref().filter(|f| !f.as_os_str().is_empty()) {
            Some(file) => {
                let file_source = std::fs::read_to_string(file).unwrap_or_default();
                report_error(file, &file_source, e.line, e.col, e.len, &e.message);
            }
            None => report_error(&path, &source, e.line, e.col, e.len, &e.message),
        }
        process::exit(1);
    }

    // After execution: write PPM for every Screen that received at least one frame.
    // In simulation mode without --preview, this is the only visual output.
    let screens: Vec<(String, interpreter::Value)> = {
        let g = interp.global.borrow();
        g.all_bindings().into_iter()
            .filter(|(_, v)| matches!(v, interpreter::Value::Screen { frame, .. } if *frame.borrow() > 0))
            .collect()
    };
    for (name, val) in screens {
        if let interpreter::Value::Screen { pixels, width, height, .. } = val {
            let w = *width.borrow() as usize;
            let h = *height.borrow() as usize;
            let px = pixels.borrow();
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let ppm_path = path.with_file_name(format!("{}_{}.ppm", stem, name));
            if let Ok(mut f) = std::fs::File::create(&ppm_path) {
                use std::io::Write;
                let _ = writeln!(f, "P6\n{} {}\n255", w, h);
                for pixel in px.iter().take(w * h) {
                    let r = ((*pixel >> 16) & 0xFF) as u8;
                    let g = ((*pixel >>  8) & 0xFF) as u8;
                    let b = ( *pixel        & 0xFF) as u8;
                    let _ = f.write_all(&[r, g, b]);
                }
                eprintln!("wrote {}", ppm_path.display());
            }
        }
    }
}

// â”€â”€â”€ Core: transpile â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// Transpile a `.br` file and print the generated Rust source to stdout.
fn print_rust(path: &str, config: transpiler::TranspileConfig) {
    let path = PathBuf::from(path);
    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read '{}': {}", path.display(), e);
            process::exit(1);
        }
    };
    let tokens = match lexer::lex_all(&source) {
        Ok(t) => t,
        Err(errors) => { report_lex_errors(&path, &source, &errors); process::exit(1); }
    };
    infer_actor_params::set_import_context(&path);
    let program = match parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => { report_error(&path, &source, e.line(), e.col(), e.len(), &e.msg()); process::exit(1); }
    };
    let program = desugar_inline_kernel::desugar_inline_kernels(program);
    let program = desugar_labeled_array::desugar_labeled_array(program);
    let program = desugar_array_block_or_exit(&path, &source, program);
    // Same [deps] resolution as emit_rust_to_dir, so `--emit-rust` (project mode or a
    // standalone file) resolves `use <name>.xxx` identically to a real `boring build` —
    // resolved up front now, before desugar_inject_or_exit, so its own registry widening
    // can also follow a dep-qualified `use <name>.xxx`, not just a bare same-project one.
    let mut deps = config.deps.clone();
    if let Some(root) = find_project_root(&path) {
        if let Ok(toml_src) = std::fs::read_to_string(root.join("boring.toml")) {
            match BoringToml::parse(&toml_src).resolve_deps(&root) {
                Ok(resolved) => deps.extend(resolved),
                Err(e) => {
                    eprintln!("error: {e}");
                    process::exit(1);
                }
            }
        }
    }
    let program = desugar_inject_or_exit(&path, &source, program, &deps);
    let program = escape_keyword_fields::escape_keyword_fields(program);
    if report_check_result(&path, &source, check_with_imports(&path, &program, &deps)) { process::exit(1); }
    // Same `source_dir` derivation as `emit_rust_to_dir` — without it, a local
    // `use <file>` resolves relative to the *process* cwd instead of the source
    // file's own directory, so `--emit-rust` run from anywhere other than the
    // file's directory would silently fail to find it (falls through to being
    // emitted as a bogus external `use` path instead of inlining the module).
    let source_dir = path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
    let config = transpiler::TranspileConfig { source_dir, deps, ..config };
    let out = transpiler::transpile_with_config(&program, config);
    report_transpile_warnings(&path, &source, &out.warnings);
    report_inferred_cpu_qualifiers(&path);
    if !out.errors.is_empty() { report_transpile_errors(&path, &source, &out.errors); process::exit(1); }
    print!("{}", out.code);
    // `--emit-rust` prints a single Rust stream on stdout, so cross-file/cross-project
    // `use` imports (which the project-mode path below writes as their own `src/<name>.rs`
    // and pulls in via `include!`, see `emit_rust_to_dir`) have nowhere else to go — inline
    // each module's code directly here instead, under a banner naming its source file.
    // Module code never re-emits the prelude/imports (see `prelude_emitted` in
    // `transpiler::mod::emit_program`), so simple concatenation into one flat namespace
    // is exactly what `include!` would have produced anyway.
    for (mod_name, mod_code) in &out.modules {
        println!("\n// ─── module: {} ───", mod_name);
        print!("{}", mod_code);
    }
}

fn rust_dir_name_full(stem: &str, threading: &transpiler::ThreadingMode, mode: &transpiler::TranspileMode) -> String {
    let managed = matches!(mode, transpiler::TranspileMode::Managed);
    let single  = matches!(threading, transpiler::ThreadingMode::Single);
    match (managed, single) {
        (false, false) => format!("{}_rust", stem),
        (false, true)  => format!("{}_rust_single", stem),
        (true,  false) => format!("{}_rust_managed", stem),
        (true,  true)  => format!("{}_rust_managed_single", stem),
    }
}

fn emit_rust_with_version_and_config(path: &str, version: &str, config: transpiler::TranspileConfig, extra_deps: &[String]) {
    let path = PathBuf::from(path);

    // Determine output project directory next to the source file
    let stem = path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    let base_dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let project_dir = base_dir.join(rust_dir_name_full(&stem, &config.threading, &config.mode));

    emit_rust_to_dir(path.to_str().unwrap_or(""), version, config, project_dir, extra_deps);
}

fn emit_rust_to_dir(path: &str, version: &str, config: transpiler::TranspileConfig, project_dir: PathBuf, extra_deps: &[String]) {
    let path = PathBuf::from(path);

    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read '{}': {}", path.display(), e);
            process::exit(1);
        }
    };

    let tokens = match lexer::lex_all(&source) {
        Ok(t) => t,
        Err(errors) => {
            report_lex_errors(&path, &source, &errors);
            process::exit(1);
        }
    };

    infer_actor_params::set_import_context(&path);
    let program = match parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => {
            report_error(&path, &source, e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    };
    let program = desugar_inline_kernel::desugar_inline_kernels(program);
    let program = desugar_labeled_array::desugar_labeled_array(program);
    let program = desugar_array_block_or_exit(&path, &source, program);

    // Resolve boring.toml's [deps] the same way run_file does for `boring run` — via
    // find_project_root, so this works uniformly for both project mode (`boring build`,
    // no file arg) and a standalone file (`boring build path/to/file.br`), covering both
    // without needing separate handling in build_project_with_config/the --emit-rust
    // branch. See docs/cross-project-code-sharing-gap.md. Resolved up front, before
    // desugar_inject_or_exit, so its own registry widening can also follow a
    // dep-qualified `use <name>.xxx`, not just a bare same-project one.
    let mut deps = config.deps.clone();
    if let Some(root) = find_project_root(&path) {
        if let Ok(toml_src) = std::fs::read_to_string(root.join("boring.toml")) {
            match BoringToml::parse(&toml_src).resolve_deps(&root) {
                Ok(resolved) => deps.extend(resolved),
                Err(e) => {
                    eprintln!("error: {e}");
                    process::exit(1);
                }
            }
        }
    }
    let program = desugar_inject_or_exit(&path, &source, program, &deps);
    let program = escape_keyword_fields::escape_keyword_fields(program);

    if report_check_result(&path, &source, check_with_imports(&path, &program, &deps)) {
        process::exit(1);
    }

    let source_dir = path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
    let config_with_dir = transpiler::TranspileConfig { source_dir, deps, ..config.clone() };
    let transpile_out = transpiler::transpile_with_config(&program, config_with_dir);
    report_transpile_warnings(&path, &source, &transpile_out.warnings);
    report_inferred_cpu_qualifiers(&path);
    if !transpile_out.errors.is_empty() { report_transpile_errors(&path, &source, &transpile_out.errors); process::exit(1); }
    let rust_code = transpile_out.code;
    let has_streams = transpile_out.has_streams;
    let uses_log = transpile_out.uses_log;
    let uses_thiserror = transpile_out.uses_thiserror;
    let uses_reqwest = transpile_out.uses_reqwest;
    let uses_tokio_util = transpile_out.uses_tokio_util;
    let uses_serde = transpile_out.uses_serde;
    let uses_unicode = transpile_out.uses_unicode;
    let uses_local_channel = transpile_out.uses_local_channel;
    let extra_modules = transpile_out.modules;

    let stem = path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());

    // Create directory layout
    let src_dir = project_dir.join("src");
    if let Err(e) = std::fs::create_dir_all(&src_dir) {
        eprintln!("error: cannot create '{}': {}", src_dir.display(), e);
        process::exit(1);
    }

    // Write per-module .rs files (one per `use <file>.br` import).
    // Each file is included into main.rs via `include!` so they share the same flat namespace.
    let mut include_prefix = String::new();
    for (mod_name, mod_code) in &extra_modules {
        let mod_path = src_dir.join(format!("{}.rs", mod_name));
        if let Err(e) = std::fs::write(&mod_path, mod_code) {
            eprintln!("error: cannot write '{}': {}", mod_path.display(), e);
            process::exit(1);
        }
        include_prefix.push_str(&format!("include!(\"{}.rs\");\n", mod_name));
    }

    // Write src/main.rs  (strip the old standalone rustc comment if present)
    let clean_code = rust_code
        .strip_prefix("// Generated by boring build. Compile with: rustc --edition 2021 <file.rs>\n")
        .unwrap_or(&rust_code);
    let main_rs_code = if include_prefix.is_empty() {
        clean_code.to_string()
    } else {
        format!("{}\n{}", include_prefix, clean_code)
    };
    let main_rs = src_dir.join("main.rs");
    if let Err(e) = std::fs::write(&main_rs, main_rs_code) {
        eprintln!("error: cannot write '{}': {}", main_rs.display(), e);
        process::exit(1);
    }

    // Write Cargo.toml
    let stream_deps = if has_streams {
        "\nasync-stream = \"0.3\"\ntokio-stream = \"0.1\"\nfutures-core = \"0.3\"\n"
    } else {
        ""
    };
    let log_dep = if uses_log {
        "\nlog = \"0.4\"\n"
    } else {
        ""
    };
    let thiserror_dep = if uses_thiserror {
        "\nthiserror = \"1\"\n"
    } else {
        ""
    };
    let reqwest_dep = if uses_reqwest {
        "\nreqwest = { version = \"0.12\", features = [\"json\"] }\n"
    } else {
        ""
    };
    let tokio_util_dep = if uses_tokio_util {
        "\ntokio-util = \"0.7\"\n"
    } else {
        ""
    };
    let serde_dep = if uses_serde {
        "\nserde = { version = \"1\", features = [\"derive\", \"rc\"] }\nserde_json = \"1\"\n"
    } else {
        ""
    };
    let unicode_dep = if uses_unicode {
        "\nunicode-segmentation = \"1\"\nunicode-width = \"0.2\"\n"
    } else {
        ""
    };
    let local_channel_dep = if uses_local_channel {
        "\nlocal-channel = \"0.1\"\n"
    } else {
        ""
    };
    // Extra dependencies declared under `[dependencies]` in `boring.toml` (e.g.
    // `bevy = { version = "0.19", default-features = false }`) — copied verbatim,
    // one per line, after the crates the transpiler adds on its own. This is the
    // only source of dependencies Boring doesn't infer from `.br` usage itself.
    let user_deps = if extra_deps.is_empty() {
        String::new()
    } else {
        format!("\n{}\n", extra_deps.join("\n"))
    };
    let window_deps = if rust_code.contains("pub fn run_ecs_window(") {
        "\nwinit = \"0.28\"\nsoftbuffer = \"0.3\""
    } else {
        ""
    };
    let cargo_toml = format!(
        r#"[package]
name = "{stem}"
version = "{version}"
edition = "2024"

[[bin]]
name = "{stem}"
path = "src/main.rs"

[dependencies]
tokio = {{ version = "1", features = ["full"] }}
half = {{ version = "2", features = ["bytemuck", "serde"] }}{stream_deps}{log_dep}{thiserror_dep}{reqwest_dep}{tokio_util_dep}{serde_dep}{unicode_dep}{local_channel_dep}{window_deps}{user_deps}"#
    );
    let cargo_path = project_dir.join("Cargo.toml");
    if let Err(e) = std::fs::write(&cargo_path, cargo_toml) {
        eprintln!("error: cannot write '{}': {}", cargo_path.display(), e);
        process::exit(1);
    }

    // Write .cargo/config.toml when managed mode or --sanitize is requested.
    let needs_cargo_config = config.mode == transpiler::TranspileMode::Managed
        || config.sanitize.is_some();
    if needs_cargo_config {
        let cargo_config_dir = project_dir.join(".cargo");
        if let Err(e) = std::fs::create_dir_all(&cargo_config_dir) {
            eprintln!("error: cannot create '.cargo/': {}", e);
            process::exit(1);
        }
        let mut cargo_config = String::new();
        // Managed mode: automatically enable backtraces so panics show the full call stack.
        if config.mode == transpiler::TranspileMode::Managed {
            cargo_config.push_str("[env]\nRUST_BACKTRACE = \"1\"\n");
        }
        // Sanitizer: inject rustflags targeting the host triple (requires nightly toolchain).
        if let Some(ref san) = config.sanitize {
            let host = host_target();
            if !cargo_config.is_empty() { cargo_config.push('\n'); }
            cargo_config.push_str(&format!(
                "[build]\nrustflags = [\"-Zsanitizer={san}\"]\ntarget = \"{host}\"\n",
                san = san, host = host
            ));
        }
        let config_path = cargo_config_dir.join("config.toml");
        if let Err(e) = std::fs::write(&config_path, cargo_config) {
            eprintln!("error: cannot write '{}': {}", config_path.display(), e);
            process::exit(1);
        }
        if config.sanitize.is_some() {
            eprintln!("note: sanitizer enabled â€” run with: cargo +nightly run");
        }
    }

    eprintln!("Generated Cargo project at '{}'", project_dir.display());
    eprintln!("  cd {} && cargo run", project_dir.display());
}

/// Returns the host Rust target triple by invoking `rustc --version --verbose`.
fn host_target() -> String {
    let output = std::process::Command::new("rustc")
        .args(["--version", "--verbose"])
        .output()
        .ok();
    if let Some(out) = output {
        let s = String::from_utf8_lossy(&out.stdout);
        for line in s.lines() {
            if let Some(target) = line.strip_prefix("host: ") {
                return target.trim().to_string();
            }
        }
    }
    "x86_64-unknown-linux-gnu".to_string()
}

// â”€â”€â”€ Core: kernel transpile â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

// â”€â”€â”€ Core: CUDA transpile â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

// Parse `path` and recursively inline every `use <file>.br` import reachable
// from it, returning one flattened `Program` with all items concatenated
// (entry file first) and `Item::Use` entries dropped once resolved.
// GPU targets (wgpu/cuda/metal) parse a single file with no `use` resolution
// otherwise, unlike the std/Rust target which resolves `use` imports into
// separate modules via the transpiler's own source_dir-based mechanism.
// A `use` is resolved relative to the importing file's own directory first
// (like the std target), then against each `BORING_PATH` entry (matching
// `boring run`'s search-path behavior — see `run_file`'s `add_search_path`
// calls), so e.g. `test/foo.br` can `use sibling` when `sibling.br` lives in
// `src/` and `BORING_PATH` points there. Circular/duplicate imports are
// visited once. On any read/lex/parse error, reports it in the usual style
// and exits.
fn parse_and_merge_program(path: &str) -> ast::Program {
    let path = PathBuf::from(path);
    let mut visited = std::collections::HashSet::new();
    let mut items = Vec::new();
    let mut search_paths: Vec<PathBuf> = Vec::new();
    let mut deps: std::collections::HashMap<String, PathBuf> = std::collections::HashMap::new();
    // Mirror `run_file`'s project-root discovery: a file under `test/` or
    // `examples/` can `use` a module living in the project's `src/` directory
    // without requiring `BORING_PATH` to be set manually. Also resolve that
    // project's boring.toml [deps] the same way, so `use <name>.xxx` works
    // under GPU targets too — see docs/cross-project-code-sharing-gap.md.
    if let Some(root) = find_project_root(&path) {
        let src_dir = root.join("src");
        if src_dir.is_dir() {
            search_paths.push(src_dir);
        }
        if let Ok(toml_src) = std::fs::read_to_string(root.join("boring.toml")) {
            match BoringToml::parse(&toml_src).resolve_deps(&root) {
                Ok(resolved) => deps = resolved,
                Err(e) => {
                    eprintln!("error: {e}");
                    process::exit(1);
                }
            }
        }
    }
    if let Ok(env_path) = std::env::var("BORING_PATH") {
        search_paths.extend(std::env::split_paths(&env_path));
    }
    merge_into(&path, &mut visited, &mut items, &search_paths, &deps);
    let program = desugar_inline_kernel::desugar_inline_kernels(ast::Program { items });
    let program = desugar_labeled_array::desugar_labeled_array(program);
    let program = match desugar_array_block::desugar_array_block(program) {
        Ok(p) => p,
        Err(e) => {
            report_error(&path, &std::fs::read_to_string(&path).unwrap_or_default(), e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    };
    match desugar_inject::desugar_inject(program, current_env_flag().as_deref(), path.parent(), &deps)
        .and_then(|p| lower_view::lower_module_with_imports(p, path.parent(), &deps))
    {
        Ok(p) => escape_keyword_fields::escape_keyword_fields(p),
        Err(e) => {
            report_error(&path, &std::fs::read_to_string(&path).unwrap_or_default(), e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    }
}

fn merge_into(
    path: &Path,
    visited: &mut std::collections::HashSet<PathBuf>,
    items: &mut Vec<ast::Item>,
    search_paths: &[PathBuf],
    deps: &std::collections::HashMap<String, PathBuf>,
) {
    let canonical = match path.canonicalize() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: cannot resolve '{}': {}", path.display(), e);
            process::exit(1);
        }
    };
    if !visited.insert(canonical.clone()) {
        return; // already merged (circular or duplicate `use`)
    }

    let source = match std::fs::read_to_string(&canonical) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read '{}': {}", canonical.display(), e);
            process::exit(1);
        }
    };

    let tokens = match lexer::lex_all(&source) {
        Ok(t) => t,
        Err(errors) => {
            report_lex_errors(&canonical, &source, &errors);
            process::exit(1);
        }
    };

    let mut tokens = tokens;
    // The entry file (first one merged) keeps its plain lines; every other file gets its own.
    if visited.len() > 1 {
        errors::shift_token_lines(&mut tokens, errors::register_merged_file(&canonical, None));
    }
    infer_actor_params::set_import_context(&canonical);
    let program = match parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => {
            report_error(&canonical, &source, e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    };

    let dir = canonical.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
    for item in program.items {
        if let ast::Item::Use(u) = &item {
            // `use boring.<module>` — first-party stdlib, resolved against the embedded
            // source in `stdlib_embed` rather than the filesystem. Checked before the
            // on-disk search below since `boring` is never a real sibling file/crate.
            if u.path.first().map(String::as_str) == Some("boring") {
                let module = u.path.get(1).map(String::as_str).unwrap_or("");
                match stdlib_embed::lookup(module) {
                    Some(src) => {
                        merge_stdlib_into(module, src, visited, items, search_paths, deps);
                        continue;
                    }
                    None => {
                        eprintln!("error: unknown boring stdlib module '{}'", module);
                        process::exit(1);
                    }
                }
            }
            // `use <name>.xxx` for a declared [deps] dependency (see BoringToml::resolve_deps,
            // docs/cross-project-code-sharing-gap.md) -- resolves against that dependency's
            // own root instead of the generic search-path scan below. A file genuinely
            // missing under a *declared* dependency is a hard error, unlike an ordinary
            // unresolved `use` (kept as a literal Rust import a few lines down) -- the user
            // named this dependency for exactly this purpose.
            if let Some(root) = u.path.first() {
                if let Some(dep_root) = deps.get(root.as_str()) {
                    let rel: PathBuf = u.path[1..].iter().collect::<PathBuf>().with_extension("br");
                    let candidate = dep_root.join(&rel);
                    if candidate.exists() {
                        merge_into(&candidate, visited, items, search_paths, deps);
                        continue;
                    }
                    eprintln!(
                        "error: cannot find '{}' in dependency '{}' (looked in {})",
                        rel.display(), root, dep_root.display()
                    );
                    process::exit(1);
                }
            }
            let rel: PathBuf = u.path.iter().collect::<PathBuf>().with_extension("br");
            let candidate = std::iter::once(&dir)
                .chain(search_paths.iter())
                .map(|base| base.join(&rel))
                .find(|c| c.exists());
            if let Some(candidate) = candidate {
                merge_into(&candidate, visited, items, search_paths, deps);
                continue; // inlined -- the `use` item itself is now redundant
            }
            // Not a boring source file (e.g. `use std.collections`) -- keep the
            // item as-is so callers that also run the general transpiler over
            // this merged program (which knows how to emit real Rust `use`
            // statements for external crates) still see it.
        }
        items.push(item);
    }
}

/// `use boring.<module>` counterpart of `merge_into` for GPU targets --
/// parses embedded stdlib source (already looked up by the caller) instead
/// of reading a file, and recurses into its own `use` items the same way
/// (so a stdlib module can itself `use boring.other` or a sibling file).
fn merge_stdlib_into(
    module: &str,
    source: &str,
    visited: &mut std::collections::HashSet<PathBuf>,
    items: &mut Vec<ast::Item>,
    search_paths: &[PathBuf],
    deps: &std::collections::HashMap<String, PathBuf>,
) {
    let synthetic = stdlib_embed::synthetic_path(module);
    if !visited.insert(synthetic) {
        return; // already merged (circular or duplicate `use`)
    }

    let tokens = match lexer::lex_all(source) {
        Ok(t) => t,
        Err(errors) => {
            report_lex_errors(Path::new(&format!("boring.{module}")), source, &errors);
            process::exit(1);
        }
    };
    let mut tokens = tokens;
    errors::shift_token_lines(&mut tokens, errors::register_merged_file(Path::new(&format!("boring.{module}")), Some(source)));
    let program = match parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => {
            report_error(Path::new(&format!("boring.{module}")), source, e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    };

    for item in program.items {
        if let ast::Item::Use(u) = &item {
            if u.path.first().map(String::as_str) == Some("boring") {
                let sub_module = u.path.get(1).map(String::as_str).unwrap_or("");
                match stdlib_embed::lookup(sub_module) {
                    Some(src) => {
                        merge_stdlib_into(sub_module, src, visited, items, search_paths, deps);
                        continue;
                    }
                    None => {
                        eprintln!("error: unknown boring stdlib module '{}'", sub_module);
                        process::exit(1);
                    }
                }
            }
            if let Some(root) = u.path.first() {
                if let Some(dep_root) = deps.get(root.as_str()) {
                    let rel: PathBuf = u.path[1..].iter().collect::<PathBuf>().with_extension("br");
                    let candidate = dep_root.join(&rel);
                    if candidate.exists() {
                        merge_into(&candidate, visited, items, search_paths, deps);
                        continue;
                    }
                    eprintln!(
                        "error: cannot find '{}' in dependency '{}' (looked in {})",
                        rel.display(), root, dep_root.display()
                    );
                    process::exit(1);
                }
            }
            let rel: PathBuf = u.path.iter().collect::<PathBuf>().with_extension("br");
            let candidate = search_paths.iter().map(|base| base.join(&rel)).find(|c| c.exists());
            if let Some(candidate) = candidate {
                merge_into(&candidate, visited, items, search_paths, deps);
                continue;
            }
        }
        items.push(item);
    }
}

fn tensor_linear_config_for_source(path: &Path) -> transpiler::tensor_host::TensorLinearConfig {
    let Some(root) = find_project_root(path) else { return Default::default() };
    let Ok(source) = std::fs::read_to_string(root.join("boring.toml")) else { return Default::default() };
    let config = BoringToml::parse(&source).tensor_linear;
    if config.matrix_algorithm.as_deref().is_some_and(|value| !matches!(value, "auto" | "native" | "scalar" | "tf32" | "rocblas")) {
        eprintln!("error: unsupported tensor matrix algorithm '{}' (expected auto, native, scalar, tf32, or rocblas)", config.matrix_algorithm.as_deref().unwrap());
        process::exit(1);
    }
    let valid = |value: &str| matches!(value, "auto" | "native" | "scalar" | "portable" | "warp" | "warp-broadcast" | "rows" | "split-k");
    for value in config.decode_algorithm.iter().chain(config.prefill_algorithm.iter())
        .chain(config.decode_formats.values()).chain(config.prefill_formats.values()) {
        if !valid(value) {
            eprintln!("error: unsupported tensor linear algorithm '{}' (expected auto, native, scalar, portable, warp, warp-broadcast, rows, or split-k)", value);
            process::exit(1);
        }
    }
    if config.decode_algorithm.as_deref().is_some_and(|value| matches!(value, "rows" | "split-k")) {
        eprintln!("error: tensor linear decode algorithm '{}' is Q8_0-specific; set it as q8_0 under [tensor.linear.decode]", config.decode_algorithm.as_deref().unwrap());
        process::exit(1);
    }
    for (format, algorithm) in &config.decode_formats {
        if matches!(algorithm.as_str(), "rows" | "split-k") && format != "q8_0" {
            eprintln!("error: tensor linear decode algorithm '{}' is implemented only for q8_0", algorithm);
            process::exit(1);
        }
        if matches!(algorithm.as_str(), "warp" | "warp-broadcast") && !matches!(format.as_str(), "q8_0" | "q5_0" | "q4_0" | "iq4_nl" | "q6_k" | "q4_k" | "q3_k" | "q2_k" | "q5_k" | "q5_1" | "q4_1" | "f16" | "bf16" | "f32" | "float32") {
            eprintln!("error: tensor linear decode algorithm '{}' is not implemented for {}", algorithm, format);
            process::exit(1);
        }
    }
    if config.prefill_algorithm.as_deref().is_some_and(|value| matches!(value, "warp" | "warp-broadcast" | "rows" | "split-k")) || config.prefill_formats.values().any(|value| matches!(value.as_str(), "warp" | "warp-broadcast" | "rows" | "split-k")) {
        eprintln!("error: tensor linear warp and Q8 decode diagnostic algorithms are not implemented for prefill; use auto or scalar");
        process::exit(1);
    }
    if config.prefill_precision.as_deref().is_some_and(|value| !matches!(value, "float" | "half" | "mixed")) {
        eprintln!("error: unsupported tensor linear prefill precision '{}' (expected float, half or mixed)", config.prefill_precision.as_deref().unwrap());
        process::exit(1);
    }
    config
}

/// A kernel marked `@only(.gpu)` cannot be built for the CPU target, nor one marked `@only(.cpu)`
/// for a GPU target: a single-target build has nowhere else to run it.
/// Can a target that runs on `runs_on` meet `@only(only)`? `Gpu` for a target stands for "a GPU
/// whose memory model is only known at run time".
fn runs_on_admits(runs_on: ast::DeviceClass, only: ast::DeviceClass) -> bool {
    use ast::DeviceClass::*;
    match (runs_on, only) {
        (a, b) if a == b => true,
        (Gpu, Discrete | Integrated) | (Discrete | Integrated, Gpu) => true,
        _ => false,
    }
}

fn check_only_placement(program: &ast::Program, path: &Path, target: &str, runs_on: ast::DeviceClass) {
    let mut failed = false;
    for item in &program.items {
        if let ast::Item::Kernel(kernel) = item {
            if kernel.only.is_some_and(|only| !runs_on_admits(runs_on, only)) {
                let wants = kernel.only.map_or("gpu", ast::DeviceClass::name);
                let runs = if runs_on == ast::DeviceClass::Cpu { "the CPU" } else { "a GPU" };
                eprintln!(
                    "error: {}:{}: kernel `{}` is `@only(.{wants})` but `--target {target}` runs on {runs}",
                    path.display(), kernel.line, kernel.name
                );
                failed = true;
            }
        }
    }
    if failed {
        process::exit(1);
    }
}

fn emit_cuda(path: &str, version: &str) {
    install_kernel_target_project_config(Path::new(path));
    let program = parse_and_merge_program(path);
    let path = PathBuf::from(path);
    check_only_placement(&program, &path, "cuda", ast::DeviceClass::Discrete);

    // Kernel-dispatch-qualifier check only -- the four GPU emit_* functions used
    // to skip the checker entirely (only `run`/plain `build` called it), so e.g. a
    // `'shared`-qualified kernel instance dispatched via `kernel:` went unrejected
    // on every GPU target. The FULL checker isn't safe to turn on here yet (a
    // pre-existing, unrelated GPU-resident-tuple-return opacity false positive --
    // see `checker::check_kernel_dispatch_only`'s doc), so only this one check runs.
    let source = std::fs::read_to_string(&path).unwrap_or_default();
    if report_check_result(&path, &source, checker::check_kernel_dispatch_only(&program)) {
        process::exit(1);
    }

    let stem = path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    let base_dir    = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let project_dir = base_dir.join(format!("{}_cuda", stem));

    let tensor_config = tensor_linear_config_for_source(&path);
    let cuda_out = transpiler::cuda::transpile_cuda_with_tensor_config(&program, &stem, version, &tensor_config);
    if !cuda_out.warnings.is_empty() {
        let source = std::fs::read_to_string(&path).unwrap_or_default();
        report_transpile_warnings(&path, &source, &cuda_out.warnings);
    }
    if !cuda_out.errors.is_empty() {
        let source = std::fs::read_to_string(&path).unwrap_or_default();
        report_transpile_errors(&path, &source, &cuda_out.errors);
        process::exit(1);
    }

    // Create directory layout.
    let src_dir     = project_dir.join("src");
    let kernels_dir = project_dir.join("kernels");
    for dir in [&src_dir, &kernels_dir] {
        if let Err(e) = std::fs::create_dir_all(dir) {
            eprintln!("error: cannot create '{}': {}", dir.display(), e);
            process::exit(1);
        }
    }

    // src/main.rs
    let main_rs = src_dir.join("main.rs");
    if let Err(e) = std::fs::write(&main_rs, &cuda_out.host_rs) {
        eprintln!("error: cannot write '{}': {}", main_rs.display(), e);
        process::exit(1);
    }

    // kernels/main.cu
    let cu_file = kernels_dir.join("main.cu");
    if let Err(e) = std::fs::write(&cu_file, &cuda_out.device_cu) {
        eprintln!("error: cannot write '{}': {}", cu_file.display(), e);
        process::exit(1);
    }

    // build.rs
    let build_rs = project_dir.join("build.rs");
    if let Err(e) = std::fs::write(&build_rs, &cuda_out.build_rs) {
        eprintln!("error: cannot write '{}': {}", build_rs.display(), e);
        process::exit(1);
    }

    // Cargo.toml
    let cargo_toml = project_dir.join("Cargo.toml");
    if let Err(e) = std::fs::write(&cargo_toml, kernel_target_cargo_toml(&cuda_out.cargo_toml, false, &path)) {
        eprintln!("error: cannot write '{}': {}", cargo_toml.display(), e);
        process::exit(1);
    }

    eprintln!("Generated CUDA project at '{}'", project_dir.display());
    eprintln!("  Requires CUDA toolkit (nvcc) and a CUDA-capable GPU.");
    eprintln!("  cd {} && cargo build", project_dir.display());
    if !cuda_out.kernel_names.is_empty() {
        eprintln!("  Kernels: {}", cuda_out.kernel_names.join(", "));
    }
}

fn emit_rocm(path: &str, version: &str) {
    install_kernel_target_project_config(Path::new(path));
    let program = parse_and_merge_program(path);
    let path = PathBuf::from(path);
    check_only_placement(&program, &path, "rocm", ast::DeviceClass::Discrete);

    // See `emit_cuda`'s identical check for why this is needed here too.
    let source = std::fs::read_to_string(&path).unwrap_or_default();
    if report_check_result(&path, &source, checker::check_kernel_dispatch_only(&program)) {
        process::exit(1);
    }

    let stem = path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    let base_dir    = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let project_dir = base_dir.join(format!("{}_rocm", stem));

    let tensor_config = tensor_linear_config_for_source(&path);
    let rocm_out = transpiler::rocm::transpile_rocm_with_tensor_config(&program, &stem, version, &tensor_config);
    if !rocm_out.warnings.is_empty() {
        let source = std::fs::read_to_string(&path).unwrap_or_default();
        report_transpile_warnings(&path, &source, &rocm_out.warnings);
    }
    if !rocm_out.errors.is_empty() {
        let source = std::fs::read_to_string(&path).unwrap_or_default();
        report_transpile_errors(&path, &source, &rocm_out.errors);
        process::exit(1);
    }

    // Create directory layout.
    let src_dir     = project_dir.join("src");
    let kernels_dir = project_dir.join("kernels");
    for dir in [&src_dir, &kernels_dir] {
        if let Err(e) = std::fs::create_dir_all(dir) {
            eprintln!("error: cannot create '{}': {}", dir.display(), e);
            process::exit(1);
        }
    }

    // src/main.rs
    let main_rs = src_dir.join("main.rs");
    if let Err(e) = std::fs::write(&main_rs, &rocm_out.host_rs) {
        eprintln!("error: cannot write '{}': {}", main_rs.display(), e);
        process::exit(1);
    }

    // kernels/main.hip
    let hip_file = kernels_dir.join("main.hip");
    if let Err(e) = std::fs::write(&hip_file, &rocm_out.device_hip) {
        eprintln!("error: cannot write '{}': {}", hip_file.display(), e);
        process::exit(1);
    }

    // build.rs
    let build_rs = project_dir.join("build.rs");
    if let Err(e) = std::fs::write(&build_rs, &rocm_out.build_rs) {
        eprintln!("error: cannot write '{}': {}", build_rs.display(), e);
        process::exit(1);
    }

    // Cargo.toml
    let cargo_toml = project_dir.join("Cargo.toml");
    if let Err(e) = std::fs::write(&cargo_toml, kernel_target_cargo_toml(&rocm_out.cargo_toml, false, &path)) {
        eprintln!("error: cannot write '{}': {}", cargo_toml.display(), e);
        process::exit(1);
    }

    eprintln!("Generated ROCm project at '{}'", project_dir.display());
    eprintln!("  Requires the ROCm toolkit (hipcc) and an AMD GPU.");
    eprintln!("  cd {} && cargo build", project_dir.display());
    if !rocm_out.kernel_names.is_empty() {
        eprintln!("  Kernels: {}", rocm_out.kernel_names.join(", "));
    }
}

fn emit_metal(path: &str, version: &str) {
    install_kernel_target_project_config(Path::new(path));
    let program = parse_and_merge_program(path);
    let path = PathBuf::from(path);
    check_only_placement(&program, &path, "metal", ast::DeviceClass::Gpu);

    // See `emit_cuda`'s identical check for why this is needed here too.
    let source = std::fs::read_to_string(&path).unwrap_or_default();
    if report_check_result(&path, &source, checker::check_kernel_dispatch_only(&program)) {
        process::exit(1);
    }

    let stem = path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    let base_dir    = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let project_dir = base_dir.join(format!("{}_metal", stem));

    let tensor_config = tensor_linear_config_for_source(&path);
    let metal_out = transpiler::metal::transpile_metal_with_tensor_config(&program, &stem, version, &tensor_config);
    if !metal_out.warnings.is_empty() {
        let source = std::fs::read_to_string(&path).unwrap_or_default();
        report_transpile_warnings(&path, &source, &metal_out.warnings);
    }
    if !metal_out.errors.is_empty() {
        let source = std::fs::read_to_string(&path).unwrap_or_default();
        report_transpile_errors(&path, &source, &metal_out.errors);
        process::exit(1);
    }

    // Create directory layout.
    let src_dir     = project_dir.join("src");
    let kernels_dir = project_dir.join("kernels");
    for dir in [&src_dir, &kernels_dir] {
        if let Err(e) = std::fs::create_dir_all(dir) {
            eprintln!("error: cannot create '{}': {}", dir.display(), e);
            process::exit(1);
        }
    }

    // src/main.rs
    let main_rs = src_dir.join("main.rs");
    if let Err(e) = std::fs::write(&main_rs, &metal_out.host_rs) {
        eprintln!("error: cannot write '{}': {}", main_rs.display(), e);
        process::exit(1);
    }

    // kernels/main.metal
    let metal_file = kernels_dir.join("main.metal");
    if let Err(e) = std::fs::write(&metal_file, &metal_out.device_msl) {
        eprintln!("error: cannot write '{}': {}", metal_file.display(), e);
        process::exit(1);
    }

    // Cargo.toml (no build.rs â€” MSL compiled at runtime via newLibraryWithSource)
    let cargo_toml = project_dir.join("Cargo.toml");
    if let Err(e) = std::fs::write(&cargo_toml, kernel_target_cargo_toml(&metal_out.cargo_toml, false, &path)) {
        eprintln!("error: cannot write '{}': {}", cargo_toml.display(), e);
        process::exit(1);
    }

    eprintln!("Generated Metal project at '{}'", project_dir.display());
    eprintln!("  Requires macOS 11+ with Metal-capable GPU.");
    eprintln!("  cd {} && cargo build", project_dir.display());
    if !metal_out.kernel_names.is_empty() {
        eprintln!("  Kernels: {}", metal_out.kernel_names.join(", "));
    }
}

fn emit_wgpu(path: &str, version: &str) {
    install_kernel_target_project_config(Path::new(path));
    let program = parse_and_merge_program(path);
    let path = PathBuf::from(path);
    check_only_placement(&program, &path, "wgpu", ast::DeviceClass::Gpu);

    // See `emit_cuda`'s identical check for why this is needed here too.
    let source = std::fs::read_to_string(&path).unwrap_or_default();
    if report_check_result(&path, &source, checker::check_kernel_dispatch_only(&program)) {
        process::exit(1);
    }

    let stem = path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    let base_dir    = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let project_dir = base_dir.join(format!("{}_wgpu", stem));

    let tensor_config = tensor_linear_config_for_source(&path);
    let wgpu_out = transpiler::wgpu::transpile_wgpu_with_tensor_config(&program, &stem, version, &tensor_config);
    if !wgpu_out.warnings.is_empty() {
        let source = std::fs::read_to_string(&path).unwrap_or_default();
        report_transpile_warnings(&path, &source, &wgpu_out.warnings);
    }
    if !wgpu_out.errors.is_empty() {
        // Best-effort source for pretty-printing (line/col + a caret under the
        // offending text) -- accurate for errors in the entry file itself; an error
        // originating in a `use`-imported file (parse_and_merge_program flattens
        // several files into one Program) will show against the wrong text, but
        // still reports the right message, line, and column.
        let source = std::fs::read_to_string(&path).unwrap_or_default();
        report_transpile_errors(&path, &source, &wgpu_out.errors);
        process::exit(1);
    }

    // Create directory layout.
    let src_dir     = project_dir.join("src");
    let shaders_dir = project_dir.join("shaders");
    for dir in [&src_dir, &shaders_dir] {
        if let Err(e) = std::fs::create_dir_all(dir) {
            eprintln!("error: cannot create '{}': {}", dir.display(), e);
            process::exit(1);
        }
    }

    // src/main.rs
    let main_rs = src_dir.join("main.rs");
    if let Err(e) = std::fs::write(&main_rs, &wgpu_out.host_rs) {
        eprintln!("error: cannot write '{}': {}", main_rs.display(), e);
        process::exit(1);
    }

    // shaders/main.wgsl
    let wgsl_file = shaders_dir.join("main.wgsl");
    if let Err(e) = std::fs::write(&wgsl_file, &wgpu_out.device_wgsl) {
        eprintln!("error: cannot write '{}': {}", wgsl_file.display(), e);
        process::exit(1);
    }

    // shaders/main_emulated.wgsl — only emitted when some kernel uses `.warp.*`;
    // the host chooses between this and main.wgsl at runtime based on whether the
    // adapter has `wgpu::Features::SUBGROUP` (see transpiler::wgpu::device::WarpMode).
    if let Some(emulated) = &wgpu_out.device_wgsl_emulated {
        let wgsl_emulated_file = shaders_dir.join("main_emulated.wgsl");
        if let Err(e) = std::fs::write(&wgsl_emulated_file, emulated) {
            eprintln!("error: cannot write '{}': {}", wgsl_emulated_file.display(), e);
            process::exit(1);
        }
    }

    // Cargo.toml
    let cargo_toml = project_dir.join("Cargo.toml");
    if let Err(e) = std::fs::write(&cargo_toml, kernel_target_cargo_toml(&wgpu_out.cargo_toml, wgpu_out.uses_unicode, &path)) {
        eprintln!("error: cannot write '{}': {}", cargo_toml.display(), e);
        process::exit(1);
    }

    eprintln!("Generated wgpu project at '{}'", project_dir.display());
    eprintln!("  Requires a DirectX 12 (Windows), Vulkan (Windows/Linux), or Metal (macOS) capable GPU.");
    eprintln!("  cd {} && cargo build", project_dir.display());
    if !wgpu_out.kernel_names.is_empty() {
        eprintln!("  Kernels: {}", wgpu_out.kernel_names.join(", "));
    }
}

fn emit_vulkan(path: &str, version: &str) {
    install_kernel_target_project_config(Path::new(path));
    let program = parse_and_merge_program(path);
    let path = PathBuf::from(path);
    check_only_placement(&program, &path, "vulkan", ast::DeviceClass::Gpu);

    let source = std::fs::read_to_string(&path).unwrap_or_default();
    if report_check_result(&path, &source, checker::check_kernel_dispatch_only(&program)) {
        process::exit(1);
    }

    let stem = path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    let base_dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let project_dir = base_dir.join(format!("{}_vulkan", stem));

    let tensor_config = tensor_linear_config_for_source(&path);
    let vk_out = transpiler::vulkan::transpile_vulkan_with_tensor_config(&program, &stem, version, &tensor_config);
    if !vk_out.warnings.is_empty() {
        let source = std::fs::read_to_string(&path).unwrap_or_default();
        report_transpile_warnings(&path, &source, &vk_out.warnings);
    }
    if !vk_out.errors.is_empty() {
        let source = std::fs::read_to_string(&path).unwrap_or_default();
        report_transpile_errors(&path, &source, &vk_out.errors);
        process::exit(1);
    }

    let src_dir = project_dir.join("src");
    let shaders_dir = project_dir.join("shaders");
    for dir in [&src_dir, &shaders_dir] {
        if let Err(e) = std::fs::create_dir_all(dir) {
            eprintln!("error: cannot create '{}': {}", dir.display(), e);
            process::exit(1);
        }
    }

    let main_rs = src_dir.join("main.rs");
    if let Err(e) = std::fs::write(&main_rs, &vk_out.host_rs) {
        eprintln!("error: cannot write '{}': {}", main_rs.display(), e);
        process::exit(1);
    }

    let glsl_file = shaders_dir.join("main.comp");
    if let Err(e) = std::fs::write(&glsl_file, &vk_out.device_glsl) {
        eprintln!("error: cannot write '{}': {}", glsl_file.display(), e);
        process::exit(1);
    }

    let build_rs = project_dir.join("build.rs");
    if let Err(e) = std::fs::write(&build_rs, &vk_out.build_rs) {
        eprintln!("error: cannot write '{}': {}", build_rs.display(), e);
        process::exit(1);
    }

    let cargo_toml = project_dir.join("Cargo.toml");
    if let Err(e) = std::fs::write(&cargo_toml, kernel_target_cargo_toml(&vk_out.cargo_toml, vk_out.uses_unicode, &path)) {
        eprintln!("error: cannot write '{}': {}", cargo_toml.display(), e);
        process::exit(1);
    }

    eprintln!("Generated vulkan project at '{}'", project_dir.display());
    eprintln!("  cd {} && cargo build", project_dir.display());
    if !vk_out.kernel_names.is_empty() {
        eprintln!("  Kernels: {}", vk_out.kernel_names.join(", "));
    }
}
/// Cargo.toml for a `--target simd|wgpu` project: the transpiler's own manifest plus what the std
/// target adds around it — the unicode crates the grapheme / display-width methods lower to, and
/// `boring.toml`'s `[dependencies]` (of the project owning `source`). A crate the manifest
/// already names is not added twice; the project's own declarations win over the inferred ones.
/// Loads `[external_types]`/`[derives]`/`[external_fns]` (with their `include`s) from the
/// source's `boring.toml` and installs them as the kernel-target backends' base config —
/// the same tables project-mode threads explicitly via `build_project_with_config`.
fn install_kernel_target_project_config(source: &Path) {
    let Some(root) = find_project_root(source) else { return };
    let Ok(toml_src) = std::fs::read_to_string(root.join("boring.toml")) else { return };
    let mut toml = BoringToml::parse(&toml_src);
    for r in [
        toml.resolve_external_types_includes(&root),
        toml.resolve_derive_includes(&root),
        toml.resolve_external_fns_includes(&root),
    ] {
        if let Err(e) = r { eprintln!("error: {}", e); process::exit(1); }
    }
    transpiler::set_kernel_target_project_config(transpiler::TranspileConfig {
        external_tuple_structs: toml.external_tuple_structs.clone(),
        external_const_fns: toml.external_const_fns.clone(),
        external_optional_fields: toml.external_optional_fields.clone(),
        known_derives: toml.derive_traits.clone(),
        external_fns: toml.external_fns.clone(),
        external_field_types: toml.external_field_types.clone(),
        ..Default::default()
    });
}

fn kernel_target_cargo_toml(base: &str, uses_unicode: bool, source: &Path) -> String {
    let crate_name = |line: &str| line.split('=').next().unwrap_or("").trim().to_string();
    let mut project_deps: Vec<String> = Vec::new();
    if let Some(root) = find_project_root(source) {
        if let Ok(toml_src) = std::fs::read_to_string(root.join("boring.toml")) {
            project_deps = BoringToml::parse(&toml_src).dependencies;
        }
    }
    let mut extra: Vec<String> = Vec::new();
    extra.push("half = { version = \"2\", features = [\"bytemuck\", \"serde\"] }".to_string());
    if uses_unicode {
        extra.push("unicode-segmentation = \"1\"".to_string());
        extra.push("unicode-width = \"0.2\"".to_string());
    }
    extra.retain(|l| !project_deps.iter().any(|p| crate_name(p) == crate_name(l)));
    extra.extend(project_deps);
    let declared: std::collections::HashSet<String> = base.lines().map(crate_name).collect();
    extra.retain(|l| !declared.contains(&crate_name(l)));
    if extra.is_empty() {
        return base.to_string();
    }
    let mut out = base.to_string();
    if !out.contains("[dependencies]") {
        if !out.ends_with('\n') { out.push('\n'); }
        out.push_str("\n[dependencies]\n");
    } else if !out.ends_with('\n') {
        out.push('\n');
    }
    // `[dependencies]` is the last section in both manifests, so appending lands inside it.
    for line in extra {
        out.push_str(&line);
        out.push('\n');
    }
    out
}

fn emit_simd(path: &str, version: &str) {
    install_kernel_target_project_config(Path::new(path));
    let program = parse_and_merge_program(path);
    let path = PathBuf::from(path);
    check_only_placement(&program, &path, "simd", ast::DeviceClass::Cpu);
    let source = std::fs::read_to_string(&path).unwrap_or_default();
    if report_check_result(&path, &source, checker::check_kernel_dispatch_only(&program)) { process::exit(1); }
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "output".into());
    let base = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let project_dir = base.join(format!("{}_simd", stem));
    let out = transpiler::simd::transpile_simd(&program, &stem, version);
    if !out.errors.is_empty() { report_transpile_errors(&path, &source, &out.errors); process::exit(1); }
    let src = project_dir.join("src");
    if let Err(e) = std::fs::create_dir_all(&src) { eprintln!("error: cannot create '{}': {}", src.display(), e); process::exit(1); }
    if let Err(e) = std::fs::write(src.join("main.rs"), out.host_rs) { eprintln!("error: cannot write SIMD source: {}", e); process::exit(1); }
    if let Err(e) = std::fs::write(project_dir.join("Cargo.toml"), kernel_target_cargo_toml(&out.cargo_toml, out.uses_unicode, &path)) { eprintln!("error: cannot write SIMD manifest: {}", e); process::exit(1); }
    eprintln!("Generated CPU SIMD project at '{}'", project_dir.display());
    eprintln!("  Runtime dispatch: AVX-512 / AVX2 / SSE2 / NEON, with scalar fallback.");
    eprintln!("  cd {} && cargo build --release", project_dir.display());
    if !out.kernel_names.is_empty() { eprintln!("  Kernels: {}", out.kernel_names.join(", ")); }
}

fn emit_kernel(path: &str) {
    emit_kernel_with_version(path, "0.1.0");
}

fn emit_kernel_with_version(path: &str, version: &str) {
    let path = PathBuf::from(path);

    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read '{}': {}", path.display(), e);
            process::exit(1);
        }
    };

    let tokens = match lexer::lex_all(&source) {
        Ok(t) => t,
        Err(errors) => {
            report_lex_errors(&path, &source, &errors);
            process::exit(1);
        }
    };

    infer_actor_params::set_import_context(&path);
    infer_actor_elems::disable();
    let program = match parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => {
            report_error(&path, &source, e.line(), e.col(), e.len(), &e.msg());
            process::exit(1);
        }
    };
    let program = desugar_inline_kernel::desugar_inline_kernels(program);
    let program = desugar_labeled_array::desugar_labeled_array(program);
    let program = desugar_array_block_or_exit(&path, &source, program);
    // No [deps] resolution for the Linux target (no_std, no Cargo dependency
    // management) — an empty map simply means a dep-qualified `use <name>.xxx` never
    // matches here, same as before this parameter existed.
    let program = desugar_inject_or_exit(&path, &source, program, &std::collections::HashMap::new());

    // Validate for kernel-mode compatibility.
    let diags = validator::validate_kernel(&program);
    let mut has_errors = false;
    for diag in &diags {
        match diag.level {
            validator::DiagLevel::Warning => eprintln!("warning: {}", diag.message),
            validator::DiagLevel::Error   => {
                eprintln!("error: {}", diag.message);
                has_errors = true;
            }
        }
    }
    if has_errors {
        process::exit(1);
    }

    // Qualifier parameters bounded to `'inline|owned` (the only ones `validate_kernel` lets
    // through) become one declaration per instance, as in the std transpiler.
    let program = transpiler::specialise_qualifier_params(&program);
    let kernel_out = transpiler::kernel::transpile_kernel(&program);
    if !kernel_out.errors.is_empty() {
        report_transpile_errors(&path, &source, &kernel_out.errors);
        process::exit(1);
    }
    let rust_code  = kernel_out.code;

    // Determine output project directory next to the source file.
    let stem = path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    let base_dir    = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let project_dir = base_dir.join(format!("{}_linux", stem));

    // Create directory layout.
    let src_dir = project_dir.join("src");
    if let Err(e) = std::fs::create_dir_all(&src_dir) {
        eprintln!("error: cannot create '{}': {}", src_dir.display(), e);
        process::exit(1);
    }

    // Write src/lib.rs (kernel modules are library crates).
    let lib_rs = src_dir.join("lib.rs");
    if let Err(e) = std::fs::write(&lib_rs, rust_code) {
        eprintln!("error: cannot write '{}': {}", lib_rs.display(), e);
        process::exit(1);
    }

    // Write Cargo.toml â€” no tokio; the kernel crate is provided by the build system.
    let cargo_toml = format!(
        r#"[package]
name = "{stem}"
version = "{version}"
edition = "2024"

[lib]
name = "{stem}"
path = "src/lib.rs"

[dependencies]
# kernel crate is provided by the build system (Linux kernel Rust infrastructure)
"#
    );
    let cargo_path = project_dir.join("Cargo.toml");
    if let Err(e) = std::fs::write(&cargo_path, cargo_toml) {
        eprintln!("error: cannot write '{}': {}", cargo_path.display(), e);
        process::exit(1);
    }

    eprintln!("Generated Linux kernel Cargo project at '{}'", project_dir.display());
    eprintln!("  Build with the Linux kernel build system (make -C /path/to/linux M=$PWD)");
}
