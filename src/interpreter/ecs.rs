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

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::ast::*;
use crate::ast_walk::Walker;
use super::{err, make_object, Env, EnvRef, Eval, Interpreter, RuntimeError, Signal, Value};

/// Sentinel ObjectInner type_name for ambient `commands` handle in ECS systems.
pub(crate) const ECS_COMMANDS_TYPE: &str = "__BoringEcsCommands";
/// Sentinel ObjectInner type_name for `commands.entity(e)` handle.
pub(crate) const ECS_ENTITY_COMMANDS_TYPE: &str = "__BoringEcsEntityCommands";
/// Sentinel ObjectInner type_name for ambient `ecs` namespace handle (`ecs.time`, `ecs.entity`, `ecs.commands`, `ecs.resource`).
pub(crate) const ECS_NS_TYPE: &str = "__BoringEcsNs";
/// Sentinel ObjectInner type_name for ambient `resource` namespace handle (`resource.score`).
pub(crate) const ECS_RESOURCE_NS_TYPE: &str = "__BoringEcsResourceNs";
/// Sentinel ObjectInner type_name for ambient `Asset` in ECS systems / startup entities.
pub(crate) const ECS_ASSET_TYPE: &str = "__BoringEcsAsset";

#[derive(Debug, Clone, Default)]
pub struct EcsState {
    pub next_id: usize,
    pub tick: i64,
    pub generations: Vec<i64>,
    pub alive: Vec<bool>,
    /// Per-entity map of component type name -> Value (Value::Object for structs so mutations are shared).
    pub components: Vec<HashMap<String, Value>>,
    pub added_ticks: Vec<HashMap<String, i64>>,
    pub changed_ticks: Vec<HashMap<String, i64>>,
    /// Inverted index: component type name -> entity ids (ascending, for `query_entities`'
    /// existing lowest-id-first determinism) that currently carry it. Kept in lockstep with
    /// `components` at every mutation site (`spawn_entity`, `despawn`, the `insert` entity
    /// command) so `query_entities` can intersect the smallest matching set instead of
    /// scanning every live entity — the `with_types` filter is the one that actually narrows
    /// a query, `without`/`added`/`changed` stay a per-candidate check afterward.
    pub component_index: HashMap<String, std::collections::BTreeSet<usize>>,
    pub free_ids: Vec<usize>,
    /// Resources keyed by type name or variable name.
    pub resources: HashMap<String, Value>,
    /// `@require(Transform, Collider)` on a `@component` declaration: component type name ->
    /// the other component type names to auto-insert whenever this one is spawned (mirrors
    /// the transpiler's `Transpiler::component_requires`, kept so `boring run` and `boring
    /// build` behave the same way under `--ecs boring`).
    pub component_requires: HashMap<String, Vec<String>>,
    /// Every `@component` struct's own declaration, kept so a required component can be
    /// freshly instantiated at each spawn (`instantiate_default_struct` needs the decl, and
    /// re-running it per spawn — rather than caching one `Value` — matters: a cached
    /// `Value::Object` is an `Rc<RefCell<_>>`, so cloning it would alias every entity's
    /// auto-inserted component onto the same shared object).
    pub component_decls: HashMap<String, StructDecl>,
    /// Maps `@resource` variable name (e.g. "score") to its resource key if different.
    pub resource_var_names: HashSet<String>,
    pub pending_despawns: Vec<usize>,
    pub current_entity: Option<(i64, i64)>,
    pub time_delta: f64,
    pub time_elapsed: f64,
    pub just_pressed_keys: HashSet<String>,
    pub just_released_keys: HashSet<String>,
    pub pending_events: Vec<(String, Value)>,
    pub observers: HashMap<String, Vec<FnDecl>>,
    pub active: bool,
}

impl EcsState {
    pub fn new() -> Self {
        Self {
            tick: 1,
            time_delta: 0.016,
            ..Default::default()
        }
    }

    pub fn spawn_entity(&mut self, comps: Vec<(String, Value)>) -> Value {
        let idx = if let Some(free) = self.free_ids.pop() {
            self.alive[free] = true;
            self.components[free].clear();
            self.added_ticks[free].clear();
            self.changed_ticks[free].clear();
            free
        } else {
            let idx = self.next_id;
            self.next_id += 1;
            self.generations.push(0);
            self.alive.push(true);
            self.components.push(HashMap::new());
            self.added_ticks.push(HashMap::new());
            self.changed_ticks.push(HashMap::new());
            idx
        };
        for (ty, val) in comps {
            self.components[idx].insert(ty.clone(), val);
            self.added_ticks[idx].insert(ty.clone(), self.tick);
            self.component_index.entry(ty.clone()).or_default().insert(idx);
            self.changed_ticks[idx].insert(ty, self.tick);
        }
        self.make_entity_value(idx)
    }

    pub fn make_entity_value(&self, idx: usize) -> Value {
        let gen = self.generations.get(idx).copied().unwrap_or(0);
        make_object(
            "Entity".to_string(),
            vec![
                ("id".to_string(), Value::Int(idx as i64)),
                ("generation".to_string(), Value::Int(gen)),
            ],
        )
    }

    pub fn despawn(&mut self, idx: usize) {
        if idx < self.alive.len() && self.alive[idx] {
            self.alive[idx] = false;
            self.generations[idx] += 1;
            for ty in self.components[idx].keys() {
                if let Some(set) = self.component_index.get_mut(ty) {
                    set.remove(&idx);
                }
            }
            self.components[idx].clear();
            self.added_ticks[idx].clear();
            self.changed_ticks[idx].clear();
            self.free_ids.push(idx);
        }
    }

    pub fn queue_despawn(&mut self, idx: usize) {
        if !self.pending_despawns.contains(&idx) {
            self.pending_despawns.push(idx);
        }
    }

    pub fn apply_commands(&mut self) {
        let despawns = std::mem::take(&mut self.pending_despawns);
        for idx in despawns {
            self.despawn(idx);
        }
    }

    pub fn query_entities(
        &self,
        with_types: &[String],
        without_types: &[String],
        added_types: &[String],
        changed_types: &[String],
    ) -> Vec<usize> {
        let mut out = Vec::new();
        // `with_types` is what actually narrows a query — a tag/component only a handful of
        // entities carry. Intersecting the smallest such index (ascending, so output order
        // matches the old full scan's lowest-id-first order) avoids walking every live entity
        // just to query a few of them. `without`/`added`/`changed` stay a per-candidate check:
        // they only ever shrink the already-narrowed candidate set further.
        if with_types.is_empty() {
            for idx in 0..self.alive.len() {
                if self.alive[idx]
                    && self.entity_matches_filters(idx, with_types, without_types, added_types, changed_types)
                {
                    out.push(idx);
                }
            }
            return out;
        }
        let smallest = with_types
            .iter()
            .min_by_key(|t| self.component_index.get(t.as_str()).map_or(0, |s| s.len()));
        let Some(smallest) = smallest else { return out };
        let Some(candidates) = self.component_index.get(smallest.as_str()) else { return out };
        for &idx in candidates {
            if self.alive[idx]
                && self.entity_matches_filters(idx, with_types, without_types, added_types, changed_types)
            {
                out.push(idx);
            }
        }
        out
    }

    fn entity_matches_filters(
        &self,
        idx: usize,
        with_types: &[String],
        without_types: &[String],
        added_types: &[String],
        changed_types: &[String],
    ) -> bool {
        let comps = &self.components[idx];
        if !with_types.iter().all(|t| comps.contains_key(t)) {
            return false;
        }
        if without_types.iter().any(|t| comps.contains_key(t)) {
            return false;
        }
        if !added_types
            .iter()
            .all(|t| self.added_ticks[idx].get(t).copied() == Some(self.tick))
        {
            return false;
        }
        if !changed_types
            .iter()
            .all(|t| self.changed_ticks[idx].get(t).copied() == Some(self.tick))
        {
            return false;
        }
        true
    }

    pub fn advance_tick(&mut self) {
        self.tick += 1;
        self.time_elapsed += self.time_delta;
        self.just_pressed_keys.clear();
        self.just_released_keys.clear();
        if let Some(Value::Object(o)) = self.resources.get("ButtonInput").cloned() {
            let mut inner = o.borrow_mut();
            for (k, v) in &mut inner.fields {
                if k == "just_pressed" || k == "just_released" {
                    *v = Value::Set(Vec::new());
                }
            }
        }
    }
}

pub(crate) fn extract_where_filters(
    where_clause: &Option<QueryWhereClause>,
    with_types: &mut Vec<String>,
    without_types: &mut Vec<String>,
    added_types: &mut Vec<String>,
    changed_types: &mut Vec<String>,
) {
    if let Some(clause) = where_clause {
        for term in &clause.terms {
            match term {
                QueryFilterTerm::With(t) => with_types.push(t.clone()),
                QueryFilterTerm::Without(t) => without_types.push(t.clone()),
                QueryFilterTerm::Added(t) => {
                    with_types.push(t.clone());
                    added_types.push(t.clone());
                }
                QueryFilterTerm::Changed(t) => {
                    with_types.push(t.clone());
                    changed_types.push(t.clone());
                }
            }
        }
    }
}

fn type_base_name(ty: &Type) -> Option<String> {
    match ty {
        Type::Named(n) => Some(n.split('<').next().unwrap_or(n).trim().to_string()),
        Type::Generic(n, _) => Some(n.clone()),
        Type::Mut(inner) | Type::Optional(inner) => type_base_name(inner),
        _ => ty.name().map(|s| s.to_string()),
    }
}

fn is_optional_type(ty: &Type) -> bool {
    match ty {
        Type::Optional(_) => true,
        Type::Mut(inner) => is_optional_type(inner),
        _ => false,
    }
}

fn fn_uses_ecs(f: &FnDecl) -> bool {
    if f.ecs_where_clause.is_some() {
        return true;
    }
    if observer_event_name(f).is_some() {
        return true;
    }
    if f.attrs.iter().any(|a| {
        matches!(
            a.name.to_ascii_lowercase().as_str(),
            "schedule" | "startup" | "update" | "fixedupdate" | "fixed_update"
                | "postupdate" | "post_update" | "observer" | "observe" | "after" | "before" | "chain"
                | "state" | "instate" | "in_state"
        )
    }) {
        return true;
    }
    let mut found_expr = false;
    let mut found_stmt = false;
    let mut on_expr = |e: &mut Expr| {
        if matches!(e.kind, ExprKind::EcsFetch(_)) {
            found_expr = true;
        }
    };
    let mut on_stmt = |s: &mut Stmt| {
        if let Stmt::For(for_stmt) = s {
            if for_stmt.where_clause.is_some() || for_stmt.var_types.iter().any(|t| t.is_some()) {
                found_stmt = true;
            }
        }
    };
    let mut body = f.body.clone();
    Walker { expr: &mut on_expr, stmt: &mut on_stmt }.stmts(&mut body);
    found_expr || found_stmt
}

pub(crate) fn program_uses_ecs_interp(program: &Program) -> bool {
    fn items_use(items: &[Item]) -> bool {
        items.iter().any(|item| match item {
            Item::Struct(s) => {
                s.is_component || s.is_resource || s.is_game || s.methods.iter().any(fn_uses_ecs)
            }
            Item::Let(l) => l.is_resource || l.is_startup_entity() || l.is_asset_let(),
            Item::Fn(f) => fn_uses_ecs(f),
            Item::Use(u) => u.path.first().map(|s| s == "ecs").unwrap_or(false),
            Item::Mod(m) => items_use(&m.items),
            _ => false,
        })
    }
    items_use(&program.items)
}

fn value_component_type_name(val: &Value) -> Option<String> {
    match val {
        Value::Object(o) => Some(o.borrow().type_name.clone()),
        _ => None,
    }
}

fn flatten_spawn_arg(val: Value, out: &mut Vec<(String, Value)>) {
    match val {
        Value::Tuple(items) => {
            for item in items {
                flatten_spawn_arg(item, out);
            }
        }
        other => {
            if let Some(ty) = value_component_type_name(&other) {
                out.push((ty, other));
            }
        }
    }
}

impl Interpreter {
    pub(crate) fn load_boring_ecs_stdlib(&mut self) -> Result<(), RuntimeError> {
        let Some(src) = crate::stdlib_embed::lookup("ecs") else {
            return Ok(());
        };
        let synth = crate::stdlib_embed::synthetic_path("ecs");
        if self.loaded.contains(&synth) {
            return Ok(());
        }
        self.loaded.insert(synth);
        let tokens = crate::lexer::lex_all(src).map_err(|es| RuntimeError {
            message: format!("lex error in stdlib/ecs.br: {:?}", es.first()),
            line: 0, col: 0, len: 0, file: None,
        })?;
        let prog = crate::parser::parse(tokens).map_err(|e| RuntimeError {
            message: format!("parse error in stdlib/ecs.br: {}", e.msg()),
            line: 0, col: 0, len: 0, file: None,
        })?;
        for item in &prog.items {
            if let Err(Signal::Error(e)) = self.exec_item(item, Rc::clone(&self.global)) {
                return Err(e);
            }
        }
        self.type_var_store.insert(
            "Vec2::ONE".to_string(),
            make_object("Vec2".to_string(), vec![("x".to_string(), Value::Float32(1.0)), ("y".to_string(), Value::Float32(1.0))]),
        );
        self.type_var_store.insert(
            "Vec2::ZERO".to_string(),
            make_object("Vec2".to_string(), vec![("x".to_string(), Value::Float32(0.0)), ("y".to_string(), Value::Float32(0.0))]),
        );
        Ok(())
    }

    pub(crate) fn init_ecs_resources(&mut self, program: &Program) {
        self.ecs.active = true;
        // Ensure Time and ButtonInput resources exist
        if !self.ecs.resources.contains_key("Time") {
            let time_val = make_object(
                "Time".to_string(),
                vec![
                    ("delta".to_string(), Value::Float64(self.ecs.time_delta)),
                    ("elapsed".to_string(), Value::Float64(self.ecs.time_elapsed)),
                ],
            );
            self.ecs.resources.insert("Time".to_string(), time_val.clone());
            self.ecs.resources.insert("time".to_string(), time_val);
        }
        if !self.ecs.resources.contains_key("ButtonInput") {
            let input_val = make_object(
                "ButtonInput".to_string(),
                vec![
                    ("held".to_string(), Value::Set(Vec::new())),
                    ("just_pressed".to_string(), Value::Set(Vec::new())),
                    ("just_released".to_string(), Value::Set(Vec::new())),
                ],
            );
            self.ecs.resources.insert("ButtonInput".to_string(), input_val.clone());
            self.ecs.resources.insert("input".to_string(), input_val);
        }

        if !self.ecs.resources.contains_key("AssetServer") {
            self.ecs.resources.insert(
                "AssetServer".to_string(),
                make_object("AssetServer".to_string(), vec![("next_handle".to_string(), Value::Int(1))]),
            );
        }
        if !self.ecs.resources.contains_key("TextUiWriter") {
            self.ecs.resources.insert(
                "TextUiWriter".to_string(),
                make_object("TextUiWriter".to_string(), Vec::new()),
            );
        }
        if !self.ecs.resources.contains_key("Assets") {
            self.ecs.resources.insert(
                "Assets".to_string(),
                make_object("Assets".to_string(), vec![("next_handle".to_string(), Value::Int(1))]),
            );
        }
        self.global.borrow_mut().define("Asset", make_object(ECS_ASSET_TYPE.to_string(), Vec::new()));
        for item in &program.items {
            match item {
                Item::Struct(s) if s.is_component => {
                    self.ecs.component_decls.insert(s.name.clone(), s.clone());
                    if let Some(attr) = s.attrs.iter().find(|a| a.name == "require") {
                        self.ecs.component_requires.insert(s.name.clone(), attr.args.clone());
                    }
                }
                Item::Struct(s) if s.is_resource || s.is_game => {
                    if !self.ecs.resources.contains_key(&s.name) {
                        if let Ok(val) = self.instantiate_default_struct(s) {
                            if s.is_game {
                                if let Value::Object(o) = &val {
                                    let inner = o.borrow();
                                    let w = inner.fields.iter().find(|(k, _)| k == "width").and_then(|(_, v)| match v {
                                        Value::Int(i) => Some(*i),
                                        _ => None,
                                    }).unwrap_or(800);
                                    let h = inner.fields.iter().find(|(k, _)| k == "height").and_then(|(_, v)| match v {
                                        Value::Int(i) => Some(*i),
                                        _ => None,
                                    }).unwrap_or(600);
                                    self.ecs.resources.insert(
                                        "Framebuffer".to_string(),
                                        make_object(
                                            "Framebuffer".to_string(),
                                            vec![
                                                ("width".to_string(), Value::Int(w)),
                                                ("height".to_string(), Value::Int(h)),
                                                ("pixels".to_string(), Value::Array(Rc::new(Vec::new()))),
                                            ],
                                        ),
                                    );
                                }
                            }
                            self.ecs.resources.insert(s.name.clone(), val.clone());
                            let lower = s.name.to_ascii_lowercase();
                            self.ecs.resources.insert(lower, val);
                        }
                    }
                }
                Item::Enum(e) if !e.variants.is_empty() && e.variants.iter().all(|v| v.fields.is_empty()) => {
                    if !self.ecs.resources.contains_key(&e.name) {
                        let first = &e.variants[0].name;
                        let val = Value::EnumVariant {
                            type_name: e.name.clone(),
                            variant: first.clone(),
                            fields: Vec::new(),
                        };
                        self.ecs.resources.insert(e.name.clone(), val);
                    }
                }
                Item::Let(l) if l.is_resource => {
                    if let Some(val) = self.global.borrow().get(&l.name) {
                        self.ecs.resources.insert(l.name.clone(), val);
                        self.ecs.resource_var_names.insert(l.name.clone());
                    }
                }
                _ => {}
            }
        }
    }

    fn instantiate_default_struct(&mut self, s: &StructDecl) -> Result<Value, Signal> {
        let mut fields = Vec::new();
        for f in &s.fields {
            let val = if let Some(def_expr) = &f.default {
                self.eval_expr(def_expr, Rc::clone(&self.global))?
            } else {
                Value::Nil
            };
            fields.push((f.name.clone(), val));
        }
        Ok(make_object(s.name.clone(), fields))
    }

    /// `@require(...)` (see `EcsState::component_requires`): for every component name already
    /// in `comps`, auto-insert whatever it declares as required and isn't already present —
    /// following the chain transitively (a required component can itself require more).
    /// A fresh instance is built per spawn (never a cached `Value` — see the field doc on
    /// `component_decls` for why cloning one would be wrong).
    fn expand_required_components(&mut self, comps: &mut Vec<(String, Value)>) -> Result<(), Signal> {
        let mut seen: HashSet<String> = comps.iter().map(|(n, _)| n.clone()).collect();
        let mut queue: Vec<String> = comps.iter().map(|(n, _)| n.clone()).collect();
        while let Some(name) = queue.pop() {
            let Some(reqs) = self.ecs.component_requires.get(&name).cloned() else { continue };
            for req in reqs {
                if !seen.insert(req.clone()) {
                    continue;
                }
                if let Some(decl) = self.ecs.component_decls.get(&req).cloned() {
                    let val = self.instantiate_default_struct(&decl)?;
                    comps.push((req.clone(), val));
                }
                queue.push(req);
            }
        }
        Ok(())
    }

    fn sync_time_resource(&mut self) {
        if let Some(Value::Object(o)) = self.ecs.resources.get("Time").cloned() {
            let mut inner = o.borrow_mut();
            for (k, v) in &mut inner.fields {
                if k == "delta" {
                    *v = Value::Float64(self.ecs.time_delta);
                } else if k == "elapsed" {
                    *v = Value::Float64(self.ecs.time_elapsed);
                }
            }
        }
    }

    pub(crate) fn eval_ecs_fetch(&mut self, f: &EcsFetchExpr, _env: EnvRef, line: usize) -> Eval {
        let mut with_types = Vec::new();
        let mut without_types = Vec::new();
        let mut added_types = Vec::new();
        let mut changed_types = Vec::new();

        for comp in &f.components {
            if !comp.is_option {
                if let Some(name) = type_base_name(&comp.ty) {
                    if name != "Entity" {
                        with_types.push(name);
                    }
                }
            }
        }
        extract_where_filters(
            &f.where_clause,
            &mut with_types,
            &mut without_types,
            &mut added_types,
            &mut changed_types,
        );

        let matching = self.ecs.query_entities(&with_types, &without_types, &added_types, &changed_types);

        if f.kind == EcsFetchKind::Any && f.components.is_empty() {
            return Ok(Value::Bool(!matching.is_empty()));
        }

        let mut projected = Vec::new();
        for idx in matching {
            if f.components.len() == 1 {
                let c = &f.components[0];
                let val = self.project_fetch_component(idx, c);
                projected.push(val);
            } else {
                let mut tuple = Vec::new();
                for c in &f.components {
                    tuple.push(self.project_fetch_component(idx, c));
                }
                projected.push(Value::Tuple(tuple));
            }
            if matches!(f.kind, EcsFetchKind::First | EcsFetchKind::Any) {
                break;
            }
            if f.kind == EcsFetchKind::Single && projected.len() > 1 {
                return Err(err("query single: expected at most one matching entity, found multiple", line));
            }
        }

        match f.kind {
            EcsFetchKind::All => Ok(Value::Array(Rc::new(projected))),
            EcsFetchKind::First | EcsFetchKind::Any => {
                if let Some(first) = projected.into_iter().next() {
                    Ok(first)
                } else if f.is_optional {
                    Ok(Value::Nil)
                } else {
                    Err(err("query first: no matching entity found", line))
                }
            }
            EcsFetchKind::Single => {
                if projected.len() == 1 {
                    Ok(projected.swap_remove(0))
                } else if projected.is_empty() {
                    if f.is_optional {
                        Ok(Value::Nil)
                    } else {
                        Err(err("query single: no matching entity found", line))
                    }
                } else {
                    Err(err("query single: expected at most one matching entity, found multiple", line))
                }
            }
        }
    }

    fn project_fetch_component(&self, idx: usize, comp: &EcsFetchComponent) -> Value {
        let Some(name) = type_base_name(&comp.ty) else {
            return Value::Nil;
        };
        if name == "Entity" {
            return self.ecs.make_entity_value(idx);
        }
        match self.ecs.components[idx].get(&name) {
            Some(v) => v.clone(),
            None => Value::Nil,
        }
    }

    pub(crate) fn exec_ecs_for(&mut self, s: &ForStmt, env: EnvRef) -> Result<(), Signal> {
        let mut with_types = Vec::new();
        let mut without_types = Vec::new();
        let mut added_types = Vec::new();
        let mut changed_types = Vec::new();

        for ty_opt in &s.var_types {
            if let Some(ty) = ty_opt {
                if !is_optional_type(ty) {
                    if let Some(name) = type_base_name(ty) {
                        if name != "Entity" {
                            with_types.push(name);
                        }
                    }
                }
            }
        }
        extract_where_filters(
            &s.where_clause,
            &mut with_types,
            &mut without_types,
            &mut added_types,
            &mut changed_types,
        );

        let matching = self.ecs.query_entities(&with_types, &without_types, &added_types, &changed_types);
        let prev_entity = self.ecs.current_entity;

        for idx in matching {
            let gen = self.ecs.generations[idx];
            self.ecs.current_entity = Some((idx as i64, gen));
            let child = Env::child(Rc::clone(&env));
            child.borrow_mut().define("entity", self.ecs.make_entity_value(idx));

            for (var, ty_opt) in s.vars.iter().zip(s.var_types.iter()) {
                let val = if let Some(ty) = ty_opt {
                    match type_base_name(ty).as_deref() {
                        Some("Entity") => self.ecs.make_entity_value(idx),
                        Some(name) => self.ecs.components[idx].get(name).cloned().unwrap_or(Value::Nil),
                        None => Value::Nil,
                    }
                } else {
                    self.ecs.make_entity_value(idx)
                };
                child.borrow_mut().define_mut(var, val);
                if ty_opt.as_ref().map(|t| matches!(t, Type::Mut(_))).unwrap_or(false) {
                    child.borrow_mut().mark_content_mutable(var);
                }
            }

            match self.exec_block(&s.body, child) {
                Ok(()) | Err(Signal::Continue) => {}
                Err(Signal::Break(_)) => break,
                Err(e) => {
                    self.ecs.current_entity = prev_entity;
                    return Err(e);
                }
            }
            for ty_opt in &s.var_types {
                if let Some(ty) = ty_opt {
                    if matches!(ty, Type::Mut(_)) {
                        if let Some(name) = type_base_name(ty) {
                            if name != "Entity" {
                                self.ecs.changed_ticks[idx].insert(name, self.ecs.tick);
                            }
                        }
                    }
                }
            }
        }

        self.ecs.current_entity = prev_entity;
        Ok(())
    }

    fn bind_ecs_ambient_env(&self, env: &EnvRef) {
        let mut e = env.borrow_mut();
        e.define_mut("commands", make_object(ECS_COMMANDS_TYPE.to_string(), Vec::new()));
        e.mark_content_mutable("commands");
        e.define("ecs", make_object(ECS_NS_TYPE.to_string(), Vec::new()));
        e.define("resource", make_object(ECS_RESOURCE_NS_TYPE.to_string(), Vec::new()));
        e.define("Asset", make_object(ECS_ASSET_TYPE.to_string(), Vec::new()));
        if let Some(t) = self.ecs.resources.get("Time") {
            e.define("time", t.clone());
        }
        if let Some(inp) = self.ecs.resources.get("ButtonInput") {
            e.define("input", inp.clone());
        }
        for (name, val) in &self.ecs.resources {
            if name.chars().next().map(|c| c.is_lowercase()).unwrap_or(false) {
                e.define_mut(name, val.clone());
                e.mark_content_mutable(name);
            }
        }
        if let Some((id, gen)) = self.ecs.current_entity {
            e.define(
                "entity",
                make_object(
                    "Entity".to_string(),
                    vec![
                        ("id".to_string(), Value::Int(id)),
                        ("generation".to_string(), Value::Int(gen)),
                    ],
                ),
            );
        }
    }

    fn spawn_startup_entity_args(&mut self, args: &[Arg]) -> Result<Value, Signal> {
        let mut comps = Vec::new();
        let mut child_arg_lists: Vec<&[Arg]> = Vec::new();
        for a in args {
            if a.label.as_deref() == Some("children") {
                if let ExprKind::Array(items) = &a.value.kind {
                    for item in items {
                        if let ExprKind::Call(_, child_args) = &item.kind {
                            child_arg_lists.push(child_args);
                        }
                    }
                }
                continue;
            }
            let val = self.eval_expr(&a.value, Rc::clone(&self.global))?;
            flatten_spawn_arg(val, &mut comps);
        }
        self.expand_required_components(&mut comps)?;
        let parent_val = self.ecs.spawn_entity(comps);
        for child_args in child_arg_lists {
            let _ = self.spawn_startup_entity_args(child_args)?;
        }
        Ok(parent_val)
    }

    pub(crate) fn run_ecs_game_loop(&mut self, program: &Program) -> Result<(), RuntimeError> {
        let mut startup: Vec<(Option<String>, FnDecl)> = Vec::new();
        let mut fixed_update: Vec<(Option<String>, FnDecl)> = Vec::new();
        let mut update: Vec<(Option<String>, FnDecl)> = Vec::new();
        let mut post_update: Vec<(Option<String>, FnDecl)> = Vec::new();
        self.ecs.observers.clear();

        if !self.ecs.resources.contains_key("AssetServer") {
            self.ecs.resources.insert(
                "AssetServer".to_string(),
                make_object("AssetServer".to_string(), vec![("next_handle".to_string(), Value::Int(1))]),
            );
        }
        if !self.ecs.resources.contains_key("TextUiWriter") {
            self.ecs.resources.insert(
                "TextUiWriter".to_string(),
                make_object("TextUiWriter".to_string(), Vec::new()),
            );
        }
        if !self.ecs.resources.contains_key("Assets") {
            self.ecs.resources.insert(
                "Assets".to_string(),
                make_object("Assets".to_string(), vec![("next_handle".to_string(), Value::Int(1))]),
            );
        }
        self.global.borrow_mut().define("Asset", make_object(ECS_ASSET_TYPE.to_string(), Vec::new()));
        for item in &program.items {
            match item {
                Item::Struct(s) => {
                    for m in &s.methods {
                        if fn_uses_ecs(m) {
                            if let Some(ev_name) = observer_event_name(m) {
                                self.ecs.observers.entry(ev_name).or_default().push(m.clone());
                            } else {
                                classify_system(Some(s.name.clone()), m.clone(), &mut startup, &mut fixed_update, &mut update, &mut post_update);
                            }
                        }
                    }
                }
                Item::Fn(f) if fn_uses_ecs(f) => {
                    if let Some(ev_name) = observer_event_name(f) {
                        self.ecs.observers.entry(ev_name).or_default().push(f.clone());
                    } else {
                        classify_system(None, f.clone(), &mut startup, &mut fixed_update, &mut update, &mut post_update);
                    }
                }
                _ => {}
            }
        }

        let startup = sort_systems_topologically(startup);
        let fixed_update = sort_systems_topologically(fixed_update);
        let update = sort_systems_topologically(update);
        let post_update = sort_systems_topologically(post_update);

        let max_frames: usize = std::env::var("BORING_ECS_FRAMES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);

        let map_sig = |sig: Signal| -> RuntimeError {
            match sig {
                Signal::Error(e) => e,
                other => RuntimeError::new(format!("unexpected signal in startup entity: {other:?}"), 0, 0, 0),
            }
        };
        self.global.borrow_mut().define("Asset", make_object(ECS_ASSET_TYPE.to_string(), Vec::new()));
        for item in &program.items {
            if let Item::Let(l) = item {
                if l.is_asset_let() {
                    if let Some(val_expr) = &l.value {
                        let val = self.eval_expr(val_expr, Rc::clone(&self.global)).map_err(&map_sig)?;
                        self.global.borrow_mut().define(&l.name, val.clone());
                        self.ecs.resources.insert(l.name.clone(), val);
                        self.ecs.resource_var_names.insert(l.name.clone());
                    }
                }
            }
        }
        for item in &program.items {
            if let Item::Let(l) = item {
                if l.is_startup_entity() {
                    if let Some(Expr { kind: ExprKind::Call(_, args), .. }) = &l.value {
                        let entity_val = self.spawn_startup_entity_args(args).map_err(&map_sig)?;
                        self.global.borrow_mut().define(&l.name, entity_val.clone());
                        self.ecs.resources.insert(l.name.clone(), entity_val);
                        self.ecs.resource_var_names.insert(l.name.clone());
                    }
                }
            }
        }

        for (comp, f) in &startup {
            if self.system_state_matches(f) {
                self.run_ecs_system(comp.as_deref(), f)?;
            }
        }

        for _ in 0..max_frames {
            self.sync_time_resource();
            for (comp, f) in &fixed_update {
                if self.system_state_matches(f) {
                    self.run_ecs_system(comp.as_deref(), f)?;
                }
            }
            for (comp, f) in &update {
                if self.system_state_matches(f) {
                    self.run_ecs_system(comp.as_deref(), f)?;
                }
            }
            for (comp, f) in &post_update {
                if self.system_state_matches(f) {
                    self.run_ecs_system(comp.as_deref(), f)?;
                }
            }
            self.render_ecs_2d_frame(program);
            self.ecs.advance_tick();
        }

        Ok(())
    }

    fn render_ecs_2d_frame(&mut self, program: &Program) {
        let has_renderables = self.ecs.alive.iter().enumerate().any(|(i, &a)| {
            a && (self.ecs.components[i].contains_key("Sprite")
                || self.ecs.components[i].contains_key("Mesh2d")
                || self.ecs.components[i].contains_key("Text"))
        });
        let dump_ppm = std::env::var_os("BORING_ECS_RENDER").is_some();
        if !has_renderables && !dump_ppm {
            return;
        }
        let Some(Value::Object(fb_rc)) = self.ecs.resources.get("Framebuffer").cloned() else {
            return;
        };
        let (w, h) = {
            let fb = fb_rc.borrow();
            let w = fb.fields.iter().find(|(k, _)| k == "width").and_then(|(_, v)| match v {
                Value::Int(i) => Some((*i).max(1) as usize),
                _ => None,
            }).unwrap_or(800);
            let h = fb.fields.iter().find(|(k, _)| k == "height").and_then(|(_, v)| match v {
                Value::Int(i) => Some((*i).max(1) as usize),
                _ => None,
            }).unwrap_or(600);
            (w, h)
        };

        // Determine clear_color from @game resource if present
        let mut clear_argb: u32 = 0xFF181818;
        self.global.borrow_mut().define("Asset", make_object(ECS_ASSET_TYPE.to_string(), Vec::new()));
        for item in &program.items {
            if let Item::Struct(s) = item {
                if s.is_game {
                    if let Some(Value::Object(g)) = self.ecs.resources.get(&s.name) {
                        for (k, v) in &g.borrow().fields {
                            if matches!(k.as_str(), "clear_color" | "clearColor" | "background_color" | "backgroundColor") {
                                clear_argb = pack_color_value(v);
                            }
                        }
                    }
                }
            }
        }

        let mut buf = vec![clear_argb; w * h];
        // Collect renderable items sorted by Transform.translation.z
        struct DrawItem { z: f32, cx: f32, cy: f32, sx: f32, sy: f32, color: u32, is_circle: bool }
        let mut items = Vec::new();
        for idx in 0..self.ecs.alive.len() {
            if !self.ecs.alive[idx] { continue; }
            let Some(trans) = self.ecs.components[idx].get("Transform") else { continue; };
            let (cx, cy, z, sx, sy) = extract_transform(trans);
            if let Some(sprite) = self.ecs.components[idx].get("Sprite") {
                let (col, custom_sz) = extract_sprite(sprite);
                let (rw, rh) = match custom_sz {
                    Some((cw, ch)) => (cw * sx, ch * sy),
                    None => (sx, sy),
                };
                items.push(DrawItem { z, cx, cy, sx: rw, sy: rh, color: col, is_circle: false });
            } else if self.ecs.components[idx].get("Mesh2d").is_some() {
                items.push(DrawItem { z, cx, cy, sx, sy, color: 0xFFFF8080, is_circle: true });
            }
        }
        items.sort_by(|a, b| a.z.partial_cmp(&b.z).unwrap_or(std::cmp::Ordering::Equal));

        for d in items {
            let screen_x = (w as f32) / 2.0 + d.cx;
            let screen_y = (h as f32) / 2.0 - d.cy;
            if d.is_circle {
                let radius = (d.sx.abs() / 2.0).max(1.0);
                let x0 = ((screen_x - radius).floor() as isize).max(0) as usize;
                let x1 = ((screen_x + radius + 1.0).ceil() as isize).min(w as isize).max(0) as usize;
                let y0 = ((screen_y - radius).floor() as isize).max(0) as usize;
                let y1 = ((screen_y + radius + 1.0).ceil() as isize).min(h as isize).max(0) as usize;
                let r2 = radius * radius;
                for y in y0..y1 {
                    let dy = (y as f32) + 0.5 - screen_y;
                    let row = y * w;
                    for x in x0..x1 {
                        let dx = (x as f32) + 0.5 - screen_x;
                        if dx * dx + dy * dy <= r2 {
                            buf[row + x] = d.color;
                        }
                    }
                }
            } else {
                let hw = d.sx.abs() / 2.0;
                let hh = d.sy.abs() / 2.0;
                let x0 = ((screen_x - hw).floor() as isize).max(0) as usize;
                let x1 = ((screen_x + hw).ceil() as isize).min(w as isize).max(0) as usize;
                let y0 = ((screen_y - hh).floor() as isize).max(0) as usize;
                let y1 = ((screen_y + hh).ceil() as isize).min(h as isize).max(0) as usize;
                for y in y0..y1 {
                    let row = y * w;
                    for x in x0..x1 {
                        buf[row + x] = d.color;
                    }
                }
            }
        }

        // Draw Text entities (HUD / Score)
        for idx in 0..self.ecs.alive.len() {
            if !self.ecs.alive[idx] { continue; }
            let Some(text_val) = self.ecs.components[idx].get("Text") else { continue; };
            let text_str = if let Value::Object(o) = text_val {
                o.borrow().fields.iter().find(|(k, _)| k == "value").and_then(|(_, v)| match v {
                    Value::Str(s) => Some(s.to_string()),
                    _ => None,
                }).unwrap_or_default()
            } else {
                String::new()
            };
            if text_str.is_empty() { continue; }
            let col = self.ecs.components[idx].get("TextColor").and_then(|tc| {
                if let Value::Object(o) = tc {
                    o.borrow().fields.iter().find(|(k, _)| k == "color").map(|(_, v)| pack_color_value(v))
                } else { None }
            }).unwrap_or(0xFFFFFFFF);
            let (tx, ty) = extract_node_pos(self.ecs.components[idx].get("Node"));
            draw_text_5x7_buf(&mut buf, w, h, tx, ty, &text_str, col, 2);
        }

        if dump_ppm {
            let existing = self.global.borrow().get("ecs_screen");
            match existing {
                Some(Value::Screen { pixels, frame, .. }) => {
                    *pixels.borrow_mut() = buf.clone();
                    *frame.borrow_mut() += 1;
                }
                _ => {
                    let screen = Value::Screen {
                        width: Rc::new(std::cell::RefCell::new(w as u64)),
                        height: Rc::new(std::cell::RefCell::new(h as u64)),
                        title: "Boring ECS".to_string(),
                        frame: Rc::new(std::cell::RefCell::new(1)),
                        resized: Rc::new(std::cell::RefCell::new(false)),
                        keys: Rc::new(std::cell::RefCell::new(Vec::new())),
                        pixels: Rc::new(std::cell::RefCell::new(buf.clone())),
                        created_at: Box::new(std::time::Instant::now()),
                    };
                    self.global.borrow_mut().define("ecs_screen", screen);
                }
            }
        }

        let val_buf: Vec<Value> = buf.into_iter().map(Value::Uint32).collect();
        let mut fb = fb_rc.borrow_mut();
        for (k, v) in &mut fb.fields {
            if k == "pixels" {
                *v = Value::Array(Rc::new(val_buf));
                break;
            }
        }
    }

    fn system_state_matches(&self, f: &FnDecl) -> bool {
        for attr in &f.attrs {
            if attr.name.eq_ignore_ascii_case("state") || attr.name.eq_ignore_ascii_case("instate") || attr.name.eq_ignore_ascii_case("in_state") {
                for arg in &attr.args {
                    let parts: Vec<&str> = arg.split(&['.', ':'][..]).filter(|s| !s.is_empty()).collect();
                    if parts.len() == 2 {
                        let (enum_name, variant_name) = (parts[0], parts[1]);
                        match self.ecs.resources.get(enum_name) {
                            Some(Value::EnumVariant { type_name, variant, .. })
                                if type_name == enum_name && variant == variant_name => {}
                            _ => return false,
                        }
                    }
                }
            }
        }
        true
    }

    fn run_ecs_system(&mut self, owner_comp: Option<&str>, f: &FnDecl) -> Result<(), RuntimeError> {
        let has_inline_queries = fn_has_inline_query_or_for(&f.body);
        let mut comp_params: Vec<(String, String, bool)> = Vec::new();
        let mut res_params: Vec<(String, String)> = Vec::new();

        for p in &f.params {
            if let Some(ty) = &p.ty {
                if let Some(ty_name) = type_base_name(ty) {
                    if matches!(ty_name.as_str(), "Commands" | "Time" | "ButtonInput" | "TextUiWriter")
                        || self.ecs.resources.contains_key(&ty_name)
                    {
                        res_params.push((p.name.clone(), ty_name));
                    } else if ty_name != "Entity" {
                        comp_params.push((p.name.clone(), ty_name, is_optional_type(ty)));
                    }
                }
            }
        }

        let is_per_entity = owner_comp.is_some()
            || (!has_inline_queries && (!comp_params.is_empty() || f.ecs_where_clause.is_some()));

        if !is_per_entity {
            let child = Env::child(Rc::clone(&self.global));
            self.bind_ecs_ambient_env(&child);
            for (pname, rname) in &res_params {
                if rname == "Commands" {
                    child.borrow_mut().define_mut(pname, make_object(ECS_COMMANDS_TYPE.to_string(), Vec::new()));
                    child.borrow_mut().mark_content_mutable(pname);
                } else if let Some(val) = self.ecs.resources.get(rname) {
                    child.borrow_mut().define_mut(pname, val.clone());
                    child.borrow_mut().mark_content_mutable(pname);
                }
            }
            self.exec_system_body(&f.body, child)?;
            self.ecs.apply_commands();
            self.flush_ecs_events()?;
            return Ok(());
        }

        let mut with_types = Vec::new();
        let mut without_types = Vec::new();
        let mut added_types = Vec::new();
        let mut changed_types = Vec::new();
        if let Some(oc) = owner_comp {
            with_types.push(oc.to_string());
        }
        for (_, tname, opt) in &comp_params {
            if !opt {
                with_types.push(tname.clone());
            }
        }
        extract_where_filters(
            &f.ecs_where_clause,
            &mut with_types,
            &mut without_types,
            &mut added_types,
            &mut changed_types,
        );

        let matching = self.ecs.query_entities(&with_types, &without_types, &added_types, &changed_types);
        let prev_entity = self.ecs.current_entity;

        for idx in matching {
            let gen = self.ecs.generations[idx];
            self.ecs.current_entity = Some((idx as i64, gen));
            let child = Env::child(Rc::clone(&self.global));
            self.bind_ecs_ambient_env(&child);

            if let Some(oc) = owner_comp {
                if let Some(self_val) = self.ecs.components[idx].get(oc) {
                    child.borrow_mut().define_mut("self", self_val.clone());
                    child.borrow_mut().mark_content_mutable("self");
                }
            }
            for (pname, tname, _) in &comp_params {
                let val = self.ecs.components[idx].get(tname).cloned().unwrap_or(Value::Nil);
                child.borrow_mut().define_mut(pname, val);
                child.borrow_mut().mark_content_mutable(pname);
            }
            for (pname, rname) in &res_params {
                if let Some(val) = self.ecs.resources.get(rname) {
                    child.borrow_mut().define_mut(pname, val.clone());
                    child.borrow_mut().mark_content_mutable(pname);
                }
            }

            self.exec_system_body(&f.body, child)?;
            if let Some(oc) = owner_comp {
                if f.mutating {
                    self.ecs.changed_ticks[idx].insert(oc.to_string(), self.ecs.tick);
                }
            }
            for p in &f.params {
                if let Some(ty) = &p.ty {
                    if matches!(ty, Type::Mut(_)) {
                        if let Some(tname) = type_base_name(ty) {
                            if tname != "Entity" && self.ecs.components[idx].contains_key(&tname) {
                                self.ecs.changed_ticks[idx].insert(tname, self.ecs.tick);
                            }
                        }
                    }
                }
            }
        }

        self.ecs.current_entity = prev_entity;
        self.ecs.apply_commands();
        self.flush_ecs_events()?;
        Ok(())
    }

    fn flush_ecs_events(&mut self) -> Result<(), RuntimeError> {
        while !self.ecs.pending_events.is_empty() {
            let events = std::mem::take(&mut self.ecs.pending_events);
            for (ev_name, ev_val) in events {
                let obs_list = self.ecs.observers.get(&ev_name).cloned().unwrap_or_default();
                for obs in obs_list {
                    let child = Env::child(Rc::clone(&self.global));
                    self.bind_ecs_ambient_env(&child);
                    if let Some(first_p) = obs.params.first() {
                        let trigger_obj = make_object(
                            format!("On<{ev_name}>"),
                            vec![("event".to_string(), ev_val.clone())],
                        );
                        child.borrow_mut().define(&first_p.name, trigger_obj);
                    }
                    for p in obs.params.iter().skip(1) {
                        if let Some(ty) = &p.ty {
                            if let Some(ty_name) = type_base_name(ty) {
                                if ty_name == "Commands" {
                                    child.borrow_mut().define_mut(&p.name, make_object(ECS_COMMANDS_TYPE.to_string(), Vec::new()));
                                    child.borrow_mut().mark_content_mutable(&p.name);
                                } else if let Some(val) = self.ecs.resources.get(&ty_name) {
                                    child.borrow_mut().define_mut(&p.name, val.clone());
                                    child.borrow_mut().mark_content_mutable(&p.name);
                                }
                            }
                        }
                    }
                    self.exec_system_body(&obs.body, child)?;
                    self.ecs.apply_commands();
                }
            }
        }
        Ok(())
    }

    fn exec_system_body(&mut self, body: &[Stmt], env: EnvRef) -> Result<(), RuntimeError> {
        match self.exec_block(body, env) {
            Ok(()) | Err(Signal::Return(_)) => Ok(()),
            Err(Signal::Error(e)) => Err(e),
            Err(Signal::Exception(v)) => Err(RuntimeError {
                message: format!("unhandled exception in ECS system: {}", v),
                line: 0, col: 0, len: 0, file: None,
            }),
            Err(_) => Ok(()),
        }
    }

    pub(crate) fn handle_ecs_commands_method(
        &mut self,
        method: &str,
        args: &[Value],
        line: usize,
    ) -> Option<Eval> {
        match method {
            "spawn" => {
                let mut comps = Vec::new();
                for arg in args {
                    flatten_spawn_arg(arg.clone(), &mut comps);
                }
                if let Err(sig) = self.expand_required_components(&mut comps) {
                    return Some(Err(sig));
                }
                let entity_val = self.ecs.spawn_entity(comps);
                let eid = match &entity_val {
                    Value::Object(o) => o.borrow().fields.first().and_then(|(_, v)| match v {
                        Value::Int(i) => Some(*i),
                        _ => None,
                    }).unwrap_or(0),
                    _ => 0,
                };
                Some(Ok(make_object(
                    ECS_ENTITY_COMMANDS_TYPE.to_string(),
                    vec![("id".to_string(), Value::Int(eid))],
                )))
            }
            "spawn_empty" | "spawnEmpty" => {
                let entity_val = self.ecs.spawn_entity(Vec::new());
                let eid = match &entity_val {
                    Value::Object(o) => o.borrow().fields.first().and_then(|(_, v)| match v {
                        Value::Int(i) => Some(*i),
                        _ => None,
                    }).unwrap_or(0),
                    _ => 0,
                };
                Some(Ok(make_object(
                    ECS_ENTITY_COMMANDS_TYPE.to_string(),
                    vec![("id".to_string(), Value::Int(eid))],
                )))
            }
            "entity" => {
                let eid = match args.first() {
                    Some(Value::Object(o)) => o.borrow().fields.iter().find(|(k, _)| k == "id").and_then(|(_, v)| match v {
                        Value::Int(i) => Some(*i),
                        _ => None,
                    }).unwrap_or(0),
                    Some(Value::Int(i)) => *i,
                    _ => return Some(Err(err("commands.entity() expects an Entity", line))),
                };
                Some(Ok(make_object(
                    ECS_ENTITY_COMMANDS_TYPE.to_string(),
                    vec![("id".to_string(), Value::Int(eid))],
                )))
            }
            "trigger" => {
                if let Some(ev) = args.first() {
                    if let Some(ev_name) = value_component_type_name(ev) {
                        self.ecs.pending_events.push((ev_name, ev.clone()));
                        return Some(Ok(Value::Void));
                    }
                }
                Some(Err(err("commands.trigger() expects an event struct", line)))
            }
            "insert_resource" | "insertResource" => {
                if let Some(res) = args.first() {
                    if let Some(res_name) = value_component_type_name(res) {
                        self.ecs.resources.insert(res_name, res.clone());
                        return Some(Ok(Value::Void));
                    }
                }
                Some(Err(err("commands.insert_resource() expects a resource struct", line)))
            }
            _ => None,
        }
    }

    pub(crate) fn handle_ecs_entity_commands_method(
        &mut self,
        entity_id: i64,
        method: &str,
        args: &[Value],
    ) -> Option<Eval> {
        let idx = entity_id.max(0) as usize;
        match method {
            "despawn" => {
                self.ecs.queue_despawn(idx);
                Some(Ok(Value::Void))
            }
            "insert" => {
                let mut comps = Vec::new();
                for arg in args {
                    flatten_spawn_arg(arg.clone(), &mut comps);
                }
                if idx < self.ecs.alive.len() && self.ecs.alive[idx] {
                    for (ty, val) in comps {
                        // Mirror `World.insertComponent` (stdlib/ecs.br): a component the
                        // entity didn't already have is newly "added" this tick (so
                        // `where added T` fires), not just "changed" — this `already` guard
                        // was missing here, so a late `commands.entity(e).insert(...)` never
                        // satisfied `added T`, even on its very first insertion.
                        let already = self.ecs.components[idx].contains_key(&ty);
                        self.ecs.components[idx].insert(ty.clone(), val);
                        if !already {
                            self.ecs.added_ticks[idx].insert(ty.clone(), self.ecs.tick);
                            self.ecs.component_index.entry(ty.clone()).or_default().insert(idx);
                        }
                        self.ecs.changed_ticks[idx].insert(ty, self.ecs.tick);
                    }
                }
                Some(Ok(Value::Void))
            }
            "id" => Some(Ok(self.ecs.make_entity_value(idx))),
            "with_children" | "withChildren" => Some(Ok(Value::Void)),
            _ => None,
        }
    }
}

fn fn_has_inline_query_or_for(body: &[Stmt]) -> bool {
    let mut found_expr = false;
    let mut found_stmt = false;
    let mut on_expr = |e: &mut Expr| {
        if matches!(e.kind, ExprKind::EcsFetch(_)) {
            found_expr = true;
        }
    };
    let mut on_stmt = |s: &mut Stmt| {
        if let Stmt::For(for_stmt) = s {
            if for_stmt.where_clause.is_some() || for_stmt.var_types.iter().any(|t| t.is_some()) {
                found_stmt = true;
            }
        }
    };
    let mut cloned = body.to_vec();
    Walker { expr: &mut on_expr, stmt: &mut on_stmt }.stmts(&mut cloned);
    found_expr || found_stmt
}

fn classify_system(
    comp: Option<String>,
    f: FnDecl,
    startup: &mut Vec<(Option<String>, FnDecl)>,
    fixed_update: &mut Vec<(Option<String>, FnDecl)>,
    update: &mut Vec<(Option<String>, FnDecl)>,
    post_update: &mut Vec<(Option<String>, FnDecl)>,
) {
    let is_startup = f.attrs.iter().any(|a| {
        a.name.eq_ignore_ascii_case("startup")
            || (a.name.eq_ignore_ascii_case("schedule") && a.args.iter().any(|x| x.eq_ignore_ascii_case("startup")))
    });
    let is_fixed = f.attrs.iter().any(|a| {
        a.name.eq_ignore_ascii_case("fixedupdate")
            || a.name.eq_ignore_ascii_case("fixed_update")
            || (a.name.eq_ignore_ascii_case("schedule")
                && a.args.iter().any(|x| x.eq_ignore_ascii_case("fixedupdate") || x.eq_ignore_ascii_case("fixed_update")))
    });
    let is_post = f.attrs.iter().any(|a| {
        a.name.eq_ignore_ascii_case("postupdate")
            || a.name.eq_ignore_ascii_case("post_update")
            || (a.name.eq_ignore_ascii_case("schedule")
                && a.args.iter().any(|x| x.eq_ignore_ascii_case("postupdate") || x.eq_ignore_ascii_case("post_update")))
    });
    if is_startup {
        startup.push((comp, f));
    } else if is_fixed {
        fixed_update.push((comp, f));
    } else if is_post {
        post_update.push((comp, f));
    } else {
        update.push((comp, f));
    }
}

fn observer_event_name(f: &FnDecl) -> Option<String> {
    if let Some(first) = f.params.first() {
        if let Some(ty) = &first.ty {
            match ty {
                Type::Generic(g, args) if (g == "On" || g == "Trigger") && args.len() == 1 => {
                    return args[0].name().map(|s| s.to_string());
                }
                Type::Named(n) if n.starts_with("On<") && n.ends_with('>') => {
                    return Some(n[3..n.len() - 1].trim().to_string());
                }
                Type::Named(n) if n.starts_with("Trigger<") && n.ends_with('>') => {
                    return Some(n[8..n.len() - 1].trim().to_string());
                }
                _ => {}
            }
        }
    }
    None
}

fn extract_f32(v: &Value) -> f32 {
    match v {
        Value::Float32(f) => *f,
        Value::Float64(f) => *f as f32,
        Value::Int(i) => *i as f32,
        _ => 0.0,
    }
}

fn pack_color_value(v: &Value) -> u32 {
    if let Value::Object(o) = v {
        let inner = o.borrow();
        let get = |name: &str, def: f32| {
            inner.fields.iter().find(|(k, _)| k == name).map(|(_, val)| extract_f32(val)).unwrap_or(def)
        };
        let r = (get("r", 1.0) * 255.0).clamp(0.0, 255.0) as u32;
        let g = (get("g", 1.0) * 255.0).clamp(0.0, 255.0) as u32;
        let b = (get("b", 1.0) * 255.0).clamp(0.0, 255.0) as u32;
        let a = (get("a", 1.0) * 255.0).clamp(0.0, 255.0) as u32;
        return (a << 24) | (r << 16) | (g << 8) | b;
    }
    0xFFFFFFFF
}

fn extract_vec3(v: &Value) -> (f32, f32, f32) {
    if let Value::Object(o) = v {
        let inner = o.borrow();
        let get = |name: &str, def: f32| {
            inner.fields.iter().find(|(k, _)| k == name).map(|(_, val)| extract_f32(val)).unwrap_or(def)
        };
        return (get("x", 0.0), get("y", 0.0), get("z", 0.0));
    }
    (0.0, 0.0, 0.0)
}

fn extract_transform(v: &Value) -> (f32, f32, f32, f32, f32) {
    if let Value::Object(o) = v {
        let inner = o.borrow();
        let trans = inner.fields.iter().find(|(k, _)| k == "translation").map(|(_, val)| extract_vec3(val)).unwrap_or((0.0, 0.0, 0.0));
        let scale = inner.fields.iter().find(|(k, _)| k == "scale").map(|(_, val)| extract_vec3(val)).unwrap_or((1.0, 1.0, 1.0));
        return (trans.0, trans.1, trans.2, scale.0, scale.1);
    }
    (0.0, 0.0, 0.0, 1.0, 1.0)
}

fn extract_sprite(v: &Value) -> (u32, Option<(f32, f32)>) {
    if let Value::Object(o) = v {
        let inner = o.borrow();
        let col = inner.fields.iter().find(|(k, _)| k == "color").map(|(_, val)| pack_color_value(val)).unwrap_or(0xFFFFFFFF);
        let sz = inner.fields.iter().find(|(k, _)| k == "custom_size").and_then(|(_, val)| {
            if let Value::Object(so) = val {
                let s = so.borrow();
                let x = s.fields.iter().find(|(k, _)| k == "x").map(|(_, x)| extract_f32(x)).unwrap_or(1.0);
                let y = s.fields.iter().find(|(k, _)| k == "y").map(|(_, y)| extract_f32(y)).unwrap_or(1.0);
                Some((x, y))
            } else {
                None
            }
        });
        return (col, sz);
    }
    (0xFFFFFFFF, None)
}

fn extract_node_pos(node: Option<&Value>) -> (isize, isize) {
    let Some(Value::Object(o)) = node else { return (12, 12); };
    let inner = o.borrow();
    let val_px = |name: &str, def: isize| -> isize {
        match inner.fields.iter().find(|(k, _)| k == name).map(|(_, v)| v) {
            Some(Value::EnumVariant { variant, fields, .. }) if variant == "Px" => {
                fields.first().map(|v| extract_f32(v) as isize).unwrap_or(def)
            }
            _ => def,
        }
    };
    (val_px("left", 12), val_px("top", 12))
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [31, 2, 4, 2, 1, 17, 14],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 30, 1, 1, 17, 14],
        '6' => [6, 8, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 2, 12],
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [28, 18, 17, 17, 17, 18, 28],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'J' => [7, 2, 2, 2, 2, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 25, 21, 19, 17, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 27, 17],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        ':' => [0, 4, 4, 0, 4, 4, 0],
        '.' => [0, 0, 0, 0, 0, 4, 4],
        '-' => [0, 0, 0, 14, 0, 0, 0],
        '!' => [4, 4, 4, 4, 4, 0, 4],
        '+' => [0, 4, 4, 31, 4, 4, 0],
        '=' => [0, 0, 31, 0, 31, 0, 0],
        '(' => [2, 4, 8, 8, 8, 4, 2],
        ')' => [8, 4, 2, 2, 2, 4, 8],
        '/' => [1, 2, 2, 4, 8, 8, 16],
        _ => [0; 7],
    }
}

fn draw_text_5x7_buf(buf: &mut [u32], w: usize, h: usize, x: isize, y: isize, text: &str, color: u32, scale: isize) {
    let s = scale.max(1);
    let mut cx = x;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..s {
                        let py = y + (ry as isize) * s + sy;
                        if py >= 0 && (py as usize) < h {
                            for sx in 0..s {
                                let px = cx + (rx as isize) * s + sx;
                                if px >= 0 && (px as usize) < w {
                                    buf[(py as usize) * w + (px as usize)] = color;
                                }
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * s;
    }
}

fn sort_systems_topologically(systems: Vec<(Option<String>, FnDecl)>) -> Vec<(Option<String>, FnDecl)> {
    let n = systems.len();
    if n <= 1 {
        return systems;
    }
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    for (idx, (comp, f)) in systems.iter().enumerate() {
        name_to_idx.insert(f.name.to_ascii_lowercase(), idx);
        if let Some(c) = comp {
            name_to_idx.insert(format!("{}_{}", c, f.name).to_ascii_lowercase(), idx);
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<usize> = vec![0; n];
    for (i, (_, f)) in systems.iter().enumerate() {
        for attr in &f.attrs {
            if attr.name.eq_ignore_ascii_case("after") {
                for target in &attr.args {
                    if let Some(&j) = name_to_idx.get(&target.to_ascii_lowercase()) {
                        if i != j && !adj[j].contains(&i) {
                            adj[j].push(i);
                            in_deg[i] += 1;
                        }
                    }
                }
            } else if attr.name.eq_ignore_ascii_case("before") {
                for target in &attr.args {
                    if let Some(&j) = name_to_idx.get(&target.to_ascii_lowercase()) {
                        if i != j && !adj[i].contains(&j) {
                            adj[i].push(j);
                            in_deg[j] += 1;
                        }
                    }
                }
            }
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    loop {
        let next = (0..n).find(|&i| !visited[i] && in_deg[i] == 0);
        let Some(u) = next else { break };
        visited[u] = true;
        order.push(u);
        for &v in &adj[u] {
            in_deg[v] -= 1;
        }
    }
    for i in 0..n {
        if !visited[i] {
            order.push(i);
        }
    }
    let mut opts: Vec<Option<(Option<String>, FnDecl)>> = systems.into_iter().map(Some).collect();
    order.into_iter().filter_map(|i| opts[i].take()).collect()
}
