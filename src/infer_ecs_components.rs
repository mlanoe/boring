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

//! Infer `is_component = true` on user-declared `data` / `struct` types that
//! are instantiated inside `Entity(...)`, `.spawn(...)`, or `.insert(...)`
//! (and transitively on their `@require(...)` dependencies).
//!
//! Explicit `@component` / `component X:` / `as Component` remain supported for
//! library modules or components never spawned in the same file.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::ast_walk::Walker;

pub fn infer_ecs_components(program: &mut Program) {
    let mut candidate_structs = HashSet::new();
    let mut require_edges: HashMap<String, Vec<String>> = HashMap::new();
    let mut seeded_components = HashSet::new();
    let mut fn_return_structs: HashMap<String, Vec<String>> = HashMap::new();
    collect_struct_info(&program.items, &mut candidate_structs, &mut require_edges, &mut seeded_components);
    if candidate_structs.is_empty() {
        return;
    }
    collect_fn_return_structs(&program.items, &candidate_structs, &mut fn_return_structs);

    let mut var_types = HashMap::new();
    let mut inferred = seeded_components;
    collect_from_items(&mut program.items, &candidate_structs, &fn_return_structs, &mut var_types, &mut inferred);

    // Propagate through `@require(A, B, ...)` on any component type.
    loop {
        let mut added = false;
        let current: Vec<String> = inferred.iter().cloned().collect();
        for name in current {
            if let Some(reqs) = require_edges.get(&name) {
                for req in reqs {
                    if candidate_structs.contains(req) && inferred.insert(req.clone()) {
                        added = true;
                    }
                }
            }
        }
        if !added {
            break;
        }
    }

    apply_inferred(&mut program.items, &inferred);
}

fn collect_struct_info(
    items: &[Item],
    candidates: &mut HashSet<String>,
    require_edges: &mut HashMap<String, Vec<String>>,
    seeded: &mut HashSet<String>,
) {
    for item in items {
        match item {
            Item::Struct(s) if !s.is_resource && !s.is_game && !s.is_view => {
                candidates.insert(s.name.clone());
                if s.is_component {
                    seeded.insert(s.name.clone());
                }
                if let Some(attr) = s.attrs.iter().find(|a| a.name == "require") {
                    require_edges.insert(s.name.clone(), attr.args.clone());
                }
            }
            Item::Mod(m) => collect_struct_info(&m.items, candidates, require_edges, seeded),
            _ => {}
        }
    }
}

fn collect_type_candidates(ty: &Type, candidates: &HashSet<String>, out: &mut Vec<String>) {
    match ty {
        Type::Named(n) if candidates.contains(n) => out.push(n.clone()),
        Type::Tuple(elems) => {
            for e in elems {
                collect_type_candidates(e, candidates, out);
            }
        }
        _ => {}
    }
}

fn collect_fn_return_structs(
    items: &[Item],
    candidates: &HashSet<String>,
    fn_return_structs: &mut HashMap<String, Vec<String>>,
) {
    for item in items {
        match item {
            Item::Fn(f) => {
                if let Some(ret) = &f.return_ty {
                    let mut out = Vec::new();
                    collect_type_candidates(ret, candidates, &mut out);
                    if !out.is_empty() {
                        fn_return_structs.insert(f.name.clone(), out);
                    }
                }
            }
            Item::Mod(m) => collect_fn_return_structs(&m.items, candidates, fn_return_structs),
            _ => {}
        }
    }
}

fn expr_struct_name(
    expr: &Expr,
    candidates: &HashSet<String>,
    var_types: &HashMap<String, String>,
) -> Option<String> {
    match &expr.kind {
        ExprKind::Call(callee, _) => {
            if let ExprKind::Var(name) = &callee.kind {
                if candidates.contains(name) {
                    return Some(name.clone());
                }
            }
            None
        }
        ExprKind::MethodCall(obj, _, _) => {
            if let ExprKind::Var(name) = &obj.kind {
                if candidates.contains(name) {
                    return Some(name.clone());
                }
            }
            None
        }
        ExprKind::Var(name) => var_types.get(name).cloned(),
        _ => None,
    }
}

fn collect_component_expr_types(
    expr: &Expr,
    candidates: &HashSet<String>,
    fn_return_structs: &HashMap<String, Vec<String>>,
    var_types: &HashMap<String, String>,
    inferred: &mut HashSet<String>,
) {
    match &expr.kind {
        ExprKind::Tuple(elems) => {
            for e in elems {
                collect_component_expr_types(e, candidates, fn_return_structs, var_types, inferred);
            }
        }
        ExprKind::Call(callee, _) => {
            if let ExprKind::Var(name) = &callee.kind {
                if candidates.contains(name) {
                    inferred.insert(name.clone());
                } else if let Some(ret_names) = fn_return_structs.get(name) {
                    for rn in ret_names {
                        inferred.insert(rn.clone());
                    }
                }
            }
        }
        _ => {
            if let Some(name) = expr_struct_name(expr, candidates, var_types) {
                inferred.insert(name);
            }
        }
    }
}

fn record_let_var_type(
    let_stmt: &LetStmt,
    candidates: &HashSet<String>,
    var_types: &mut HashMap<String, String>,
) {
    if let Some(ty) = &let_stmt.ty {
        if let Some(name) = ty.name() {
            if candidates.contains(name) {
                var_types.insert(let_stmt.name.clone(), name.to_string());
                return;
            }
        }
    }
    if let Some(val) = &let_stmt.value {
        if let Some(name) = expr_struct_name(val, candidates, var_types) {
            var_types.insert(let_stmt.name.clone(), name);
        }
    }
}

fn is_ecs_spawn_or_insert(recv: &Expr, method: &str, args: &[Arg]) -> bool {
    match method {
        "spawn" => matches!(&recv.kind, ExprKind::Var(n) if n == "commands")
            || matches!(&recv.kind, ExprKind::Field(_, f) if f == "commands"),
        "insert" => args.len() == 1
            && matches!(&recv.kind, ExprKind::MethodCall(_, m, _) if m == "entity"),
        _ => false,
    }
}

fn scan_expr_and_stmts(
    candidates: &HashSet<String>,
    fn_return_structs: &HashMap<String, Vec<String>>,
    var_types: &mut HashMap<String, String>,
    inferred: &mut HashSet<String>,
    stmts: &mut [Stmt],
) {
    let var_types_cell = RefCell::new(var_types);
    let mut on_expr = |e: &mut Expr| match &e.kind {
        ExprKind::Call(callee, args) | ExprKind::TrailingArrayBlock { callee, args, .. }
            if matches!(&callee.kind, ExprKind::Var(n) if n == "Entity") =>
        {
            let vt = var_types_cell.borrow();
            for arg in args {
                if arg.label.as_deref() == Some("children") {
                    continue;
                }
                collect_component_expr_types(&arg.value, candidates, fn_return_structs, *vt, inferred);
            }
        }
        ExprKind::MethodCall(recv, method, args) if is_ecs_spawn_or_insert(recv, method, args) => {
            let vt = var_types_cell.borrow();
            for arg in args {
                collect_component_expr_types(&arg.value, candidates, fn_return_structs, *vt, inferred);
            }
        }
        _ => {}
    };
    let mut on_stmt = |s: &mut Stmt| {
        if let Stmt::Let(l) = s {
            let mut vt = var_types_cell.borrow_mut();
            record_let_var_type(l, candidates, *vt);
        }
    };
    Walker { expr: &mut on_expr, stmt: &mut on_stmt }.stmts(stmts);
}

fn scan_expr(
    candidates: &HashSet<String>,
    fn_return_structs: &HashMap<String, Vec<String>>,
    var_types: &HashMap<String, String>,
    inferred: &mut HashSet<String>,
    expr: &mut Expr,
) {
    let mut on_expr = |e: &mut Expr| match &e.kind {
        ExprKind::Call(callee, args) | ExprKind::TrailingArrayBlock { callee, args, .. }
            if matches!(&callee.kind, ExprKind::Var(n) if n == "Entity") =>
        {
            for arg in args {
                if arg.label.as_deref() == Some("children") {
                    continue;
                }
                collect_component_expr_types(&arg.value, candidates, fn_return_structs, var_types, inferred);
            }
        }
        ExprKind::MethodCall(recv, method, args) if is_ecs_spawn_or_insert(recv, method, args) => {
            for arg in args {
                collect_component_expr_types(&arg.value, candidates, fn_return_structs, var_types, inferred);
            }
        }
        _ => {}
    };
    let mut on_stmt = |_s: &mut Stmt| {};
    Walker { expr: &mut on_expr, stmt: &mut on_stmt }.expr(expr);
}

fn collect_from_items(
    items: &mut [Item],
    candidates: &HashSet<String>,
    fn_return_structs: &HashMap<String, Vec<String>>,
    var_types: &mut HashMap<String, String>,
    inferred: &mut HashSet<String>,
) {
    for item in items {
        match item {
            Item::Let(l) => {
                record_let_var_type(l, candidates, var_types);
                if let Some(val) = &mut l.value {
                    scan_expr(candidates, fn_return_structs, var_types, inferred, val);
                }
            }
            Item::Fn(f) => {
                scan_expr_and_stmts(candidates, fn_return_structs, var_types, inferred, &mut f.body);
            }
            Item::Struct(s) => {
                for m in &mut s.methods {
                    scan_expr_and_stmts(candidates, fn_return_structs, var_types, inferred, &mut m.body);
                }
            }
            Item::Ext(e) => {
                for m in &mut e.methods {
                    scan_expr_and_stmts(candidates, fn_return_structs, var_types, inferred, &mut m.body);
                }
            }
            Item::Stmt(s) => {
                scan_expr_and_stmts(candidates, fn_return_structs, var_types, inferred, std::slice::from_mut(s));
            }
            Item::Mod(m) => {
                collect_from_items(&mut m.items, candidates, fn_return_structs, var_types, inferred);
            }
            _ => {}
        }
    }
}

fn apply_inferred(items: &mut [Item], inferred: &HashSet<String>) {
    for item in items {
        match item {
            Item::Struct(s) if !s.is_resource && !s.is_game && !s.is_view && inferred.contains(&s.name) => {
                s.is_component = true;
            }
            Item::Mod(m) => apply_inferred(&mut m.items, inferred),
            _ => {}
        }
    }
}
