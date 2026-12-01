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

//! `fromJson<T>(s)` for `boring run` — a **type-directed** JSON materializer.
//!
//! Syntax parsing is delegated to `serde_json` (`serde_json::from_str::<serde_json::Value>`),
//! which gives a generic JSON tree; everything below then walks that tree against the
//! *Boring* target type (`crate::ast::Type` plus the interpreter's own `EnumDecl`/`StructDecl`
//! tables) and builds a `crate::interpreter::Value`. `serde`'s `Deserialize` derive machinery
//! is deliberately not involved: Boring types are user-declared at Boring-source level and
//! only exist as interpreter data at runtime, so there is no static Rust type to derive into.
//!
//! The goal is 1:1 parity with what `boring build` + real `serde` produce for the same source,
//! because the interpreter is meant to mirror the transpiler's semantics — see
//! docs/interpreter-untagged-enum-fromjson-mismatch.md for the divergence that prompted this
//! (before it, `fromJson<T>` was a no-op that returned its *input string* for every `T`).
//!
//! Supported today: scalars, `string`, `[T]`, `{T}`, `{K=V}` (string, integer, and bool
//! keys), tuples, `T?`, structs (with `@serde(rename = "...")`, `@serde(rename_all = "...")`,
//! `@serde(flatten)`, `@serde(skip*)`), and enums in `@serde(untagged)`, `@serde(tag = "...")`,
//! `@serde(tag = "...", content = "...")`, and serde's default externally-tagged shape.
//!
//! Not supported (materialization refuses, so `fromJson` yields the absent optional rather
//! than a silently-wrong value): arbitrary non-scalar dict keys.
//!
//! The other direction, `json(v)` (the serializer `eval_expr.rs`'s `json` builtin calls
//! into via [`Interpreter::eval_json`]), walks the interpreter's own `Value` into a
//! `serde_json::Value` and prints it with `serde_json::to_string`, reusing the same
//! `@serde(...)` attribute helpers below so field/variant key naming matches the
//! materializer above and real serde. It shares that materializer's tag-mode gap
//! (`@serde(tag = "...")` isn't recognized, so those enums serialize externally-tagged
//! instead) but has no equivalent to the "refuse rather than guess wrong" fallback: every
//! `Value` a `@derive(Serialize)` type can actually hold has a well-defined JSON shape, so
//! there is nothing to fail on at the top level.

use std::rc::Rc;

use serde_json::Value as Json;

use crate::ast::{Attr, EnumDecl, StructDecl, Type};
use crate::interpreter::{make_object, EnvRef, Interpreter, Value};

// ─── `@serde(...)` attribute helpers ─────────────────────────────────────────

/// Split one raw attribute arg into `(key, value)`.
///
/// Attr args are unstructured token soup rebuilt by the parser's `collect_attr_arg`
/// with no separators, so `@serde(rename = "x")` arrives as the single string
/// `rename="x"` and `@serde(untagged)` as `untagged`. Surrounding quotes on the
/// value are stripped.
fn split_attr_arg(arg: &str) -> (&str, Option<&str>) {
    match arg.find('=') {
        Some(i) => {
            let key = arg[..i].trim();
            let val = arg[i + 1..].trim().trim_matches('"');
            (key, Some(val))
        }
        None => (arg.trim(), None),
    }
}

/// True when any `@serde(...)` attr carries the bare flag `flag` (e.g. `untagged`).
fn has_serde_flag(attrs: &[Attr], flag: &str) -> bool {
    attrs.iter().filter(|a| a.name == "serde").any(|a| {
        a.args.iter().any(|arg| matches!(split_attr_arg(arg), (k, None) if k == flag))
    })
}

/// The value of a `key = "..."` pair inside any `@serde(...)` attr.
fn serde_str_arg(attrs: &[Attr], key: &str) -> Option<String> {
    for a in attrs.iter().filter(|a| a.name == "serde") {
        for arg in &a.args {
            if let (k, Some(v)) = split_attr_arg(arg) {
                if k == key {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}

/// Apply serde's `rename_all` case conversion to one identifier.
///
/// Mirrors `serde_derive`'s own `RenameRule` table. The transpiler never needs this —
/// it emits `#[serde(rename_all = "...")]` verbatim and lets real serde do the work —
/// so there is no existing shared helper to reuse; this is the interpreter-side
/// equivalent, deliberately kept to the rules serde actually recognises (an unknown
/// rule name is a no-op here, where real serde would reject it at compile time).
fn apply_rename_rule(name: &str, rule: &str) -> String {
    // Boring identifiers are conventionally camelCase or snake_case; normalise to
    // lowercase words first so every rule below is a pure join.
    let words = split_identifier_words(name);
    match rule {
        "lowercase" => words.join(""),
        "UPPERCASE" => words.join("").to_uppercase(),
        "PascalCase" => words.iter().map(|w| capitalize(w)).collect::<Vec<_>>().join(""),
        "camelCase" => {
            let mut out = String::new();
            for (i, w) in words.iter().enumerate() {
                if i == 0 { out.push_str(w); } else { out.push_str(&capitalize(w)); }
            }
            out
        }
        "snake_case" => words.join("_"),
        "SCREAMING_SNAKE_CASE" => words.join("_").to_uppercase(),
        "kebab-case" => words.join("-"),
        "SCREAMING-KEBAB-CASE" => words.join("-").to_uppercase(),
        _ => name.to_string(),
    }
}

/// Break an identifier into lowercase words at `_`/`-` separators and camelCase humps.
fn split_identifier_words(name: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in name.chars() {
        if ch == '_' || ch == '-' {
            if !cur.is_empty() { words.push(std::mem::take(&mut cur)); }
        } else if ch.is_uppercase() && !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
            cur.push(ch.to_ascii_lowercase());
        } else {
            cur.push(ch.to_ascii_lowercase());
        }
    }
    if !cur.is_empty() { words.push(cur); }
    words
}

fn capitalize(w: &str) -> String {
    let mut cs = w.chars();
    match cs.next() {
        Some(c) => c.to_uppercase().collect::<String>() + cs.as_str(),
        None => String::new(),
    }
}

/// The JSON key a struct field / enum variant is (de)serialized under:
/// a per-item `@serde(rename = "...")` wins, then the container's
/// `@serde(rename_all = "...")`, else the Boring spelling verbatim.
fn json_key(name: &str, own_attrs: &[Attr], container_attrs: &[Attr]) -> String {
    if let Some(r) = serde_str_arg(own_attrs, "rename") {
        return r;
    }
    match serde_str_arg(container_attrs, "rename_all") {
        Some(rule) => apply_rename_rule(name, &rule),
        None => name.to_string(),
    }
}

// ─── Type-directed materialization ───────────────────────────────────────────

impl Interpreter {
    /// Entry point for `fromJson<T>(s)`: parse `src` and materialize it as `T`.
    /// Returns `Value::Nil` (the interpreter's "None") on a JSON syntax error or
    /// any shape/type mismatch, matching the transpiler's `serde_json::from_str(..).ok()`.
    pub(crate) fn eval_from_json(&mut self, src: &str, ty: &Type, env: &EnvRef, line: usize) -> Value {
        match serde_json::from_str::<Json>(src) {
            Ok(json) => self.json_to_value(&json, ty, env, line).unwrap_or(Value::Nil),
            Err(_) => Value::Nil,
        }
    }

    /// Alias-resolve `ty` and strip the wrappers that carry no JSON meaning.
    ///
    /// `'inline`/`'owned`/`'shared`/... and `mut` are representation/permission hints only —
    /// the interpreter stores the same `Value` either way. This has to loop: the built-in
    /// alias table already maps `Named("string")`/`Named("int")` onto *qualified* types
    /// (`Type::Qualified(Type::Str, Copy)` and friends), so a single unwrap is not enough
    /// for e.g. `mut string` or a user alias chain.
    fn resolve_json_type(&self, ty: &Type) -> Type {
        let mut cur = self.resolve_type(ty);
        loop {
            match cur {
                Type::Qualified(inner, _) | Type::Mut(inner) => cur = self.resolve_type(&inner),
                // The parser reads any single uppercase letter as a type parameter, so
                // `fromJson<P>` for a declared `enum P` / `struct P` arrives as
                // `TypeParam("P")`. `resolve_type` already looked it up in the bound
                // type-parameter frames; what is left names a declared type.
                Type::TypeParam(name) => return Type::Named(name),
                other => return other,
            }
        }
    }

    /// Build a `Value` of Boring type `ty` out of the generic JSON node `json`.
    /// `None` means "this JSON does not fit that type" — the caller decides whether
    /// that is a hard failure (top level) or just a rejected untagged-enum candidate.
    pub(crate) fn json_to_value(
        &mut self,
        json: &Json,
        ty: &Type,
        env: &EnvRef,
        line: usize,
    ) -> Option<Value> {
        let ty = self.resolve_json_type(ty);

        match &ty {
            // `T?` — JSON null is the absent case, anything else recurses into `T`.
            Type::Optional(inner) => {
                if json.is_null() {
                    Some(Value::Nil)
                } else {
                    self.json_to_value(json, inner, env, line)
                }
            }

            Type::Bool => json.as_bool().map(Value::Bool),

            Type::Int => json.as_i64().map(Value::Int),
            Type::Int8 => json.as_i64().and_then(|n| i8::try_from(n).ok()).map(Value::Int8),
            Type::Int16 => json.as_i64().and_then(|n| i16::try_from(n).ok()).map(Value::Int16),
            Type::Int32 => json.as_i64().and_then(|n| i32::try_from(n).ok()).map(Value::Int32),
            Type::Int64 => json.as_i64().map(Value::Int64),
            Type::Int128 => json.as_i64().map(|n| Value::Int128(n as i128)),
            Type::Uint => json.as_u64().map(Value::Uint),
            Type::Uint8 => json.as_u64().and_then(|n| u8::try_from(n).ok()).map(Value::Uint8),
            Type::Uint16 => json.as_u64().and_then(|n| u16::try_from(n).ok()).map(Value::Uint16),
            Type::Uint32 => json.as_u64().and_then(|n| u32::try_from(n).ok()).map(Value::Uint32),
            Type::Uint64 => json.as_u64().map(Value::Uint64),
            Type::Uint128 => json.as_u64().map(|n| Value::Uint128(n as u128)),

            // A JSON integer is a valid float (serde accepts `1` for an `f64` field),
            // which is exactly what makes the doc's `JNum(1.0)` output correct.
            Type::Float16 => json.as_f64().map(|n| Value::Float16(half::f16::from_f32(n as f32))),
            Type::Float32 => json.as_f64().map(|n| Value::Float32(n as f32)),
            Type::Float64 => json.as_f64().map(Value::Float64),

            Type::Str => json.as_str().map(|s| Value::Str(s.to_string())),

            Type::Array(elem) | Type::ArrayN(elem, _) => {
                let arr = json.as_array()?;
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    out.push(self.json_to_value(item, elem, env, line)?);
                }
                if let Type::ArrayN(_, n) = &ty {
                    if out.len() != *n { return None; }
                }
                Some(Value::Array(Rc::new(out)))
            }

            Type::Set(elem) => {
                let arr = json.as_array()?;
                let mut out: Vec<Value> = Vec::with_capacity(arr.len());
                for item in arr {
                    let v = self.json_to_value(item, elem, env, line)?;
                    if !out.contains(&v) { out.push(v); }
                }
                Some(Value::Set(out))
            }

            Type::Tuple(elems) => {
                let arr = json.as_array()?;
                if arr.len() != elems.len() { return None; }
                let mut out = Vec::with_capacity(arr.len());
                for (item, ety) in arr.iter().zip(elems.iter()) {
                    out.push(self.json_to_value(item, ety, env, line)?);
                }
                Some(Value::Tuple(out))
            }

            // JSON object keys are always strings; scalar keys (string, int*, uint*, bool)
            // parse from those string keys, matching `serde_json`.
            Type::Dict(k, v) => {
                let key_ty = self.resolve_json_type(k);
                let obj = json.as_object()?;
                let mut pairs = Vec::with_capacity(obj.len());
                for (key, val) in obj {
                    let k_val = Self::json_key_to_value(key, &key_ty)?;
                    pairs.push((k_val, self.json_to_value(val, v, env, line)?));
                }
                Some(Value::Dict(pairs))
            }

            Type::Named(name) => {
                if let Some(decl) = self.enums.get(name).cloned() {
                    return self.json_to_enum(json, &decl, env, line);
                }
                let decl = match env.borrow().get(name) {
                    Some(Value::Struct { decl, .. }) => decl,
                    _ => match self.global.borrow().get(name) {
                        Some(Value::Struct { decl, .. }) => decl,
                        _ => return None,
                    },
                };
                self.json_to_struct(json, &decl, env, line)
            }

            _ => None,
        }
    }

    /// Build a struct instance (an interpreter `Object`) from a JSON object,
    /// honoring `@serde(rename = "...")` per field and `@serde(rename_all = "...")`
    /// on the struct. A field absent from the JSON falls back to its Boring default
    /// (`#[serde(default)]`-like) and is otherwise a mismatch — except an optional
    /// field, which becomes `Nil` the way serde makes a missing `Option<T>` `None`.
    fn json_to_struct(
        &mut self,
        json: &Json,
        decl: &StructDecl,
        env: &EnvRef,
        line: usize,
    ) -> Option<Value> {
        let obj = json.as_object()?;
        let mut fields: Vec<(String, Value)> = Vec::with_capacity(decl.fields.len());
        let consumed_keys: std::collections::HashSet<String> = decl.fields.iter()
            .filter(|f| !has_serde_flag(&f.attrs, "flatten")
                && !has_serde_flag(&f.attrs, "skip")
                && !has_serde_flag(&f.attrs, "skip_deserializing"))
            .map(|f| json_key(&f.name, &f.attrs, &decl.attrs))
            .collect();
        for f in &decl.fields {
            if has_serde_flag(&f.attrs, "skip") || has_serde_flag(&f.attrs, "skip_deserializing") {
                let val = if let Some(default_expr) = f.default.clone() {
                    self.eval_expr(&default_expr, Rc::clone(env)).ok()?
                } else if matches!(self.resolve_json_type(&f.ty), Type::Optional(_)) {
                    Value::Nil
                } else {
                    return None;
                };
                fields.push((f.name.clone(), val));
                continue;
            }
            if has_serde_flag(&f.attrs, "flatten") {
                let f_ty = self.resolve_json_type(&f.ty);
                let val = if matches!(f_ty, Type::Dict(..)) {
                    let filtered: serde_json::Map<String, Json> = obj.iter()
                        .filter(|(k, _)| !consumed_keys.contains(*k))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    self.json_to_value(&Json::Object(filtered), &f.ty, env, line)?
                } else {
                    self.json_to_value(json, &f.ty, env, line)?
                };
                fields.push((f.name.clone(), val));
                continue;
            }
            let key = json_key(&f.name, &f.attrs, &decl.attrs);
            let val = match obj.get(&key) {
                Some(j) => self.json_to_value(j, &f.ty, env, line)?,
                None => {
                    if let Some(default_expr) = f.default.clone() {
                        self.eval_expr(&default_expr, Rc::clone(env)).ok()?
                    } else if matches!(self.resolve_json_type(&f.ty), Type::Optional(_)) {
                        Value::Nil
                    } else {
                        return None;
                    }
                }
            };
            fields.push((f.name.clone(), val));
        }
        Some(make_object(decl.name.clone(), fields))
    }

    /// Build an enum value from JSON, in whichever representation the enum's
    /// `@serde(...)` attrs select: `untagged`, or serde's default externally-tagged form.
    fn json_to_enum(
        &mut self,
        json: &Json,
        decl: &EnumDecl,
        env: &EnvRef,
        line: usize,
    ) -> Option<Value> {
        if has_serde_flag(&decl.attrs, "untagged") {
            self.json_to_enum_untagged(json, decl, env, line)
        } else if let Some(tag_key) = serde_str_arg(&decl.attrs, "tag") {
            match serde_str_arg(&decl.attrs, "content") {
                Some(content_key) => {
                    self.json_to_enum_adjacent(json, decl, &tag_key, &content_key, env, line)
                }
                None => self.json_to_enum_internal(json, decl, &tag_key, env, line),
            }
        } else {
            self.json_to_enum_external(json, decl, env, line)
        }
    }

    /// `#[serde(untagged)]`: try every variant in declaration order and take the first
    /// that materializes — exactly serde's own algorithm (it runs each variant's
    /// `Deserialize` and keeps the first that doesn't error), which is why declaration
    /// order is load-bearing here.
    fn json_to_enum_untagged(
        &mut self,
        json: &Json,
        decl: &EnumDecl,
        env: &EnvRef,
        line: usize,
    ) -> Option<Value> {
        for v in &decl.variants {
            if let Some(fields) = self.try_variant_payload(json, &v.fields, env, line) {
                return Some(Value::EnumVariant {
                    type_name: decl.name.clone(),
                    variant: v.name.clone(),
                    fields,
                });
            }
        }
        None
    }

    /// serde's adjacently-tagged representation (`@serde(tag = "t", content = "c")`):
    /// `{"t": "Variant", "c": payload}`, key order irrelevant. The payload is the value
    /// itself for one field, an N-element array for N > 1, and absent (or `null`) for a
    /// field-less variant. A missing content reads as `null`, so a `T?` payload
    /// becomes `nil`, as in serde. Unknown extra keys are ignored.
    fn json_to_enum_adjacent(
        &mut self,
        json: &Json,
        decl: &EnumDecl,
        tag_key: &str,
        content_key: &str,
        env: &EnvRef,
        line: usize,
    ) -> Option<Value> {
        let obj = json.as_object()?;
        let tag = obj.get(tag_key)?.as_str()?;
        let v = decl.variants.iter()
            .find(|v| json_key(&v.name, &v.attrs, &decl.attrs) == tag)?
            .clone();
        let content = obj.get(content_key).unwrap_or(&Json::Null);
        let fields = self.try_variant_payload(content, &v.fields, env, line)?;
        Some(Value::EnumVariant {
            type_name: decl.name.clone(),
            variant: v.name.clone(),
            fields,
        })
    }

    /// serde's internally-tagged representation (`@serde(tag = "t")`): the tag sits
    /// inside the payload's own object, `{"t": "Variant", ...payload keys}`. Only
    /// field-less variants and one-field variants holding a struct or a `{string=T}`
    /// dict are representable (the checker rejects the rest); the payload is the
    /// object minus the tag key. Unknown extra keys are ignored on a field-less variant.
    fn json_to_enum_internal(
        &mut self,
        json: &Json,
        decl: &EnumDecl,
        tag_key: &str,
        env: &EnvRef,
        line: usize,
    ) -> Option<Value> {
        let obj = json.as_object()?;
        let tag = obj.get(tag_key)?.as_str()?;
        let v = decl.variants.iter()
            .find(|v| json_key(&v.name, &v.attrs, &decl.attrs) == tag)?
            .clone();
        let fields = match v.fields.len() {
            0 => vec![],
            1 => {
                let mut rest = obj.clone();
                rest.remove(tag_key);
                vec![self.json_to_value(&Json::Object(rest), &v.fields[0].ty, env, line)?]
            }
            _ => return None,
        };
        Some(Value::EnumVariant {
            type_name: decl.name.clone(),
            variant: v.name.clone(),
            fields,
        })
    }

    /// serde's default (externally-tagged) representation:
    ///   * a field-less variant  → the bare JSON string `"VariantName"`
    ///   * a variant with fields → the single-key object `{"VariantName": payload}`,
    ///     where `payload` is the value itself for one field and an N-element array
    ///     for N > 1.
    fn json_to_enum_external(
        &mut self,
        json: &Json,
        decl: &EnumDecl,
        env: &EnvRef,
        line: usize,
    ) -> Option<Value> {
        if let Some(tag) = json.as_str() {
            let v = decl.variants.iter()
                .find(|v| v.fields.is_empty() && json_key(&v.name, &v.attrs, &decl.attrs) == tag)?;
            return Some(Value::EnumVariant {
                type_name: decl.name.clone(),
                variant: v.name.clone(),
                fields: vec![],
            });
        }
        let obj = json.as_object()?;
        if obj.len() != 1 { return None; }
        let (tag, payload) = obj.iter().next()?;
        let v = decl.variants.iter()
            .find(|v| json_key(&v.name, &v.attrs, &decl.attrs) == tag.as_str())?
            .clone();
        let fields = self.try_variant_payload(payload, &v.fields, env, line)?;
        Some(Value::EnumVariant {
            type_name: decl.name.clone(),
            variant: v.name.clone(),
            fields,
        })
    }

    /// Materialize one variant's payload fields against `json`, or `None` if it doesn't fit.
    ///
    /// * 0 fields — matches JSON `null` only. (A field-less Boring variant transpiles to a
    ///   Rust *unit* variant, and a unit variant under `#[serde(untagged)]` deserializes
    ///   from `null`; this is what makes `JNull()` pick up the doc repro's `null` element.)
    /// * 1 field  — the JSON value *is* the payload.
    /// * N fields — a JSON array of exactly N elements, matched positionally.
    fn try_variant_payload(
        &mut self,
        json: &Json,
        fields: &[crate::ast::VariantField],
        env: &EnvRef,
        line: usize,
    ) -> Option<Vec<Value>> {
        match fields.len() {
            0 => {
                if json.is_null() { Some(vec![]) } else { None }
            }
            1 => Some(vec![self.json_to_value(json, &fields[0].ty, env, line)?]),
            n => {
                let arr = json.as_array()?;
                if arr.len() != n { return None; }
                let mut out = Vec::with_capacity(n);
                for (item, f) in arr.iter().zip(fields.iter()) {
                    out.push(self.json_to_value(item, &f.ty, env, line)?);
                }
                Some(out)
            }
        }
    }

    // ─── Serialization (`json(v)`) ───────────────────────────────────────────

    /// Entry point for `json(v)`: serialize `v` to a compact JSON string, matching
    /// what `serde_json::to_string(&v)` would print for the compiled equivalent.
    pub(crate) fn eval_json(&self, v: &Value, env: &EnvRef) -> String {
        serde_json::to_string(&self.value_to_json(v, env)).unwrap_or_else(|_| "null".to_string())
    }

    /// Look up the `StructDecl` a `Value::Object`'s `type_name` was built from —
    /// mirrors `json_to_value`'s `Type::Named` branch, but keyed by the value's own
    /// recorded type name rather than a static `Type`, since that's all an `Object`
    /// carries at runtime.
    fn lookup_struct_decl(&self, name: &str, env: &EnvRef) -> Option<StructDecl> {
        match env.borrow().get(name) {
            Some(Value::Struct { decl, .. }) => Some(*decl),
            _ => match self.global.borrow().get(name) {
                Some(Value::Struct { decl, .. }) => Some(*decl),
                _ => None,
            },
        }
    }

    /// Build a `serde_json::Value` out of an interpreter `Value`, honoring the same
    /// `@serde(rename = "...")` / `@serde(rename_all = "...")` attrs `json_to_value`
    /// reads for the opposite direction.
    fn value_to_json(&self, v: &Value, env: &EnvRef) -> Json {
        match v {
            Value::Uninitialized | Value::Moved(_) | Value::Nil | Value::Void => Json::Null,
            Value::Bool(b) => Json::Bool(*b),

            Value::Int(n) | Value::Int64(n) => Json::from(*n),
            Value::Int8(n) => Json::from(*n),
            Value::Int16(n) => Json::from(*n),
            Value::Int32(n) => Json::from(*n),
            // No native 128-bit JSON number -- same i64/u64 ceiling `json_to_value`'s
            // `Type::Int128`/`Type::Uint128` branches already accept on the way in.
            Value::Int128(n) => Json::from(*n as i64),
            Value::Uint(n) | Value::Uint64(n) => Json::from(*n),
            Value::Uint8(n) => Json::from(*n),
            Value::Uint16(n) => Json::from(*n),
            Value::Uint32(n) => Json::from(*n),
            Value::Uint128(n) => Json::from(*n as u64),

            Value::Float16(f) => {
                serde_json::Number::from_f64(f.to_f32() as f64).map(Json::Number).unwrap_or(Json::Null)
            }
            Value::Float32(f) => {
                serde_json::Number::from_f64(*f as f64).map(Json::Number).unwrap_or(Json::Null)
            }
            Value::Float64(f) => {
                serde_json::Number::from_f64(*f).map(Json::Number).unwrap_or(Json::Null)
            }

            Value::Str(s) => Json::String(s.clone()),

            Value::Array(a) => Json::Array(a.iter().map(|x| self.value_to_json(x, env)).collect()),
            Value::ByteArray(a) => Json::Array(a.iter().map(|&b| Json::from(b)).collect()),
            Value::IntArray(a) => Json::Array(a.iter().map(|&n| Json::from(n)).collect()),
            Value::FloatArray(a) => Json::Array(a.iter().map(|&f| {
                serde_json::Number::from_f64(f).map(Json::Number).unwrap_or(Json::Null)
            }).collect()),
            Value::Tuple(t) => Json::Array(t.iter().map(|x| self.value_to_json(x, env)).collect()),
            Value::Set(s) => Json::Array(s.iter().map(|x| self.value_to_json(x, env)).collect()),

            // JSON object keys are always strings -- the same restriction `json_to_value`'s
            // `Type::Dict` branch enforces on the way in. A non-`Str` key (already outside
            // what `fromJson` can ever produce) falls back to its Display form rather than
            // silently dropping the entry.
            Value::Dict(pairs) => {
                let mut obj = serde_json::Map::with_capacity(pairs.len());
                for (k, val) in pairs {
                    let key = match k {
                        Value::Str(s) => s.clone(),
                        other => format!("{other}"),
                    };
                    obj.insert(key, self.value_to_json(val, env));
                }
                Json::Object(obj)
            }

            Value::Object(inner) => {
                let inner = inner.borrow();
                match self.lookup_struct_decl(&inner.type_name, env) {
                    Some(decl) => {
                        let mut obj = serde_json::Map::with_capacity(decl.fields.len());
                        for f in &decl.fields {
                            if has_serde_flag(&f.attrs, "skip") || has_serde_flag(&f.attrs, "skip_serializing") {
                                continue;
                            }
                            if let Some((_, val)) = inner.fields.iter().find(|(n, _)| *n == f.name) {
                                if has_serde_flag(&f.attrs, "flatten") {
                                    if let Json::Object(sub) = self.value_to_json(val, env) {
                                        for (sk, sv) in sub {
                                            obj.insert(sk, sv);
                                        }
                                    }
                                } else {
                                    let key = json_key(&f.name, &f.attrs, &decl.attrs);
                                    obj.insert(key, self.value_to_json(val, env));
                                }
                            }
                        }
                        Json::Object(obj)
                    }
                    // No declaration on record (shouldn't happen for a `@derive(Serialize)`
                    // type) -- fall back to the raw field list, undecorated.
                    None => {
                        let mut obj = serde_json::Map::with_capacity(inner.fields.len());
                        for (k, val) in &inner.fields {
                            obj.insert(k.clone(), self.value_to_json(val, env));
                        }
                        Json::Object(obj)
                    }
                }
            }

            Value::EnumVariant { type_name, variant, fields } => match self.enums.get(type_name) {
                Some(decl) => self.enum_variant_to_json(decl, variant, fields, env),
                None => Json::Null,
            },

            // Not JSON-representable -- functions, channels, screens, ranges, and the rest
            // never appear in a field of a `@derive(Serialize)` type, so this is dead in
            // practice; `null` is the least-surprising fallback if it's ever hit.
            _ => Json::Null,
        }
    }

    /// Serialize one enum variant's payload per serde's rules: `@serde(untagged)` writes
    /// just the payload (or `null` for a field-less variant, mirroring `try_variant_payload`'s
    /// read side); otherwise the default externally-tagged shape (bare string tag for a
    /// field-less variant, `{"tag": payload}` otherwise).
    fn enum_variant_to_json(
        &self,
        decl: &EnumDecl,
        variant_name: &str,
        fields: &[Value],
        env: &EnvRef,
    ) -> Json {
        let empty: Vec<Attr> = Vec::new();
        let variant_attrs = decl.variants.iter()
            .find(|v| v.name == variant_name)
            .map(|v| v.attrs.as_slice())
            .unwrap_or(&empty);
        let tag = json_key(variant_name, variant_attrs, &decl.attrs);

        let payload = match fields.len() {
            0 => None,
            1 => Some(self.value_to_json(&fields[0], env)),
            _ => Some(Json::Array(fields.iter().map(|f| self.value_to_json(f, env)).collect())),
        };

        if has_serde_flag(&decl.attrs, "untagged") {
            payload.unwrap_or(Json::Null)
        } else if let Some(tag_key) = serde_str_arg(&decl.attrs, "tag") {
            let mut obj = serde_json::Map::new();
            obj.insert(tag_key, Json::String(tag));
            match serde_str_arg(&decl.attrs, "content") {
                // Adjacent: `{"t": tag, "c": payload}`; no `c` for a field-less variant.
                Some(content_key) => {
                    if let Some(p) = payload { obj.insert(content_key, p); }
                }
                // Internal: the payload object's keys are flattened next to the tag (the
                // checker guarantees a one-field variant holds a struct or a dict).
                None => {
                    if let Some(Json::Object(inner)) = payload {
                        for (k, v) in inner { obj.insert(k, v); }
                    }
                }
            }
            Json::Object(obj)
        } else if fields.is_empty() {
            Json::String(tag)
        } else {
            let mut obj = serde_json::Map::with_capacity(1);
            obj.insert(tag, payload.unwrap_or(Json::Null));
            Json::Object(obj)
        }
    }

    fn json_key_to_value(key: &str, key_ty: &Type) -> Option<Value> {
        match key_ty {
            Type::Str => Some(Value::Str(key.to_string())),
            Type::Bool => match key {
                "true" => Some(Value::Bool(true)),
                "false" => Some(Value::Bool(false)),
                _ => None,
            },
            Type::Int => key.parse::<i64>().ok().map(Value::Int),
            Type::Int64 => key.parse::<i64>().ok().map(Value::Int64),
            Type::Int8 => key.parse::<i8>().ok().map(Value::Int8),
            Type::Int16 => key.parse::<i16>().ok().map(Value::Int16),
            Type::Int32 => key.parse::<i32>().ok().map(Value::Int32),
            Type::Int128 => key.parse::<i128>().ok().map(Value::Int128),
            Type::Uint => key.parse::<u64>().ok().map(Value::Uint),
            Type::Uint64 => key.parse::<u64>().ok().map(Value::Uint64),
            Type::Uint8 => key.parse::<u8>().ok().map(Value::Uint8),
            Type::Uint16 => key.parse::<u16>().ok().map(Value::Uint16),
            Type::Uint32 => key.parse::<u32>().ok().map(Value::Uint32),
            Type::Uint128 => key.parse::<u128>().ok().map(Value::Uint128),
            _ => None,
        }
    }
}
