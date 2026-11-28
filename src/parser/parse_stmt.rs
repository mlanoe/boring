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

use super::*;
use crate::ast::*;
use crate::lexer::TokenKind;

impl Parser {
    // ─── Statements ─────────────────────────────────────────────────────────

    pub(crate) fn parse_block(&mut self) -> Result<Vec<Stmt>, ParseError> {
        // Recursion guard: every nested block (an `if`/`while`/`for`/`match`
        // arm/`try`/`guard`/`with`/closure/... body) re-enters here, so
        // guarding this single chokepoint bounds the whole statement-nesting
        // recursion (thousands of nested `if`s, etc.) against a stack-overflow
        // crash — same pattern as the expression-recursion guard in `parse_or`.
        let line = self.line();
        let col = self.col();
        self.depth += 1;
        if self.depth > crate::parser::MAX_EXPR_DEPTH {
            self.depth -= 1;
            return Err(ParseError::Generic {
                line, col,
                msg: format!("block nested too deeply (limit: {})", crate::parser::MAX_EXPR_DEPTH), len: self.tok_len(),
            });
        }
        let result = self.parse_block_inner();
        self.depth -= 1;
        result
    }

    fn parse_block_inner(&mut self) -> Result<Vec<Stmt>, ParseError> {
        // Skip comment tokens (and newlines) that may appear before the indent
        while matches!(self.peek(), TokenKind::Comment(_) | TokenKind::Newline | TokenKind::Semicolon) {
            self.advance();
        }
        self.expect(&TokenKind::Indent)?;
        let stmts = self.parse_stmts_until_dedent()?;
        self.eat(&TokenKind::Dedent);
        Ok(stmts)
    }

    pub(crate) fn parse_stmts_until_dedent(&mut self) -> Result<Vec<Stmt>, ParseError> {
        let mut stmts = Vec::new();
        loop {
            self.skip_newlines();
            if self.check(&TokenKind::Dedent) || self.check(&TokenKind::Eof)
                || self.check(&TokenKind::RParen)
                || self.check(&TokenKind::RBracket)
                || self.check(&TokenKind::RBrace)
            {
                break;
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    pub(crate) fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        if self.is_dispatch_stmt() {
            return self.parse_dispatch_stmt();
        }
        match self.peek().clone() {
            TokenKind::Comment(text) => {
                self.advance();
                while self.is_newline() { self.advance(); }
                Ok(Stmt::Comment(text))
            }
            TokenKind::Let | TokenKind::Mut | TokenKind::Var | TokenKind::Static | TokenKind::Lazy => {
                if self.is_let_destructure() {
                    let line = self.line();
                    let col = self.col();
                    let _is_static = self.eat(&TokenKind::Static);
                    let (binding, var_mut) = self.consume_binding_keyword();
                    Ok(Stmt::LetDestructure(self.parse_let_destructure(binding, var_mut, line, col)?))
                } else {
                    Ok(Stmt::Let(self.parse_let_stmt()?))
                }
            }
            TokenKind::Return => Ok(Stmt::Return(self.parse_return_stmt()?)),
            TokenKind::Yield => {
                let line = self.line();
                let _col = self.col();
                self.advance(); // consume `yield`
                let expr = self.parse_expr()?;
                self.expect_newline_soft();
                Ok(Stmt::Yield(expr, line))
            }
            TokenKind::Break => {
                let line = self.line();
                let _col = self.col();
                self.advance();
                // `break expr` — optional value; newline/dedent/eof = no value
                let value = if self.is_newline()
                    || self.check(&TokenKind::Dedent)
                    || self.check(&TokenKind::Eof)
                {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect_newline_soft();
                Ok(Stmt::Break(line, value))
            }
            TokenKind::Continue => {
                let line = self.line();
                let _col = self.col();
                self.advance();
                self.expect_newline()?;
                Ok(Stmt::Continue(line))
            }
            TokenKind::Throw => Ok(Stmt::Throw(self.parse_throw_stmt()?)),
            TokenKind::If => {
                // `if let …` → multi-clause if-let; `if expr:` → regular if
                if self.tokens.get(self.pos + 1).map(|t| &t.kind) == Some(&TokenKind::Let) {
                    Ok(Stmt::IfLet(self.parse_if_let_stmt()?))
                } else {
                    Ok(Stmt::If(self.parse_if_stmt()?))
                }
            }
            TokenKind::Match => Ok(Stmt::Match(self.parse_match_stmt()?)),
            TokenKind::While => {
                // `while let x = expr:` → while-let (like Rust's `while let Some(x) = expr`)
                if self.tokens.get(self.pos + 1).map(|t| &t.kind) == Some(&TokenKind::Let) {
                    Ok(Stmt::WhileLet(self.parse_while_let_stmt()?))
                } else {
                    Ok(Stmt::While(self.parse_while_stmt()?))
                }
            }
            TokenKind::Do => {
                let line = self.line();
                let col = self.col();
                self.advance(); // consume 'do'
                self.expect(&TokenKind::Colon)?;
                if !self.is_newline() && !self.check(&TokenKind::Eof) {
                    // Inline form: `do: stmt [while cond]`
                    let body = self.parse_inline_stmts()?;
                    if self.check(&TokenKind::While) {
                        self.advance(); // consume 'while'
                        let condition = self.parse_expr()?;
                        self.expect_newline_soft();
                        Ok(Stmt::DoWhile(DoWhileStmt { body, condition, line, col }))
                    } else {
                        self.expect_newline_soft();
                        Ok(Stmt::Expr(Expr { kind: ExprKind::Do(body), line, col, len: self.tok_len()}))
                    }
                } else {
                    self.expect_newline()?;
                    let body = self.parse_block()?;
                    self.skip_newlines();
                    if self.check(&TokenKind::While) {
                        // do: ... while cond  →  do-while loop
                        self.advance(); // consume 'while'
                        let condition = self.parse_expr()?;
                        self.expect_newline()?;
                        Ok(Stmt::DoWhile(DoWhileStmt { body, condition, line, col }))
                    } else {
                        // do: ...  →  scoped block expression (no while)
                        Ok(Stmt::Expr(Expr { kind: ExprKind::Do(body), line, col, len: self.tok_len()}))
                    }
                }
            }
            TokenKind::Loop => Ok(Stmt::Loop(self.parse_loop_stmt()?)),
            TokenKind::Wait => {
                let line = self.line();
                let _col = self.col();
                self.advance(); // consume `wait`
                let dur = self.parse_expr()?;
                self.expect_newline_soft();
                Ok(Stmt::Wait(dur, line))
            }
            TokenKind::For => Ok(Stmt::For(self.parse_for_stmt()?)),
            TokenKind::Guard => Ok(Stmt::Guard(self.parse_guard_stmt()?)),
            // `with <name> [, <name> ...]:` — scoped access block. Only ever reached here,
            // at top-level statement dispatch; the other `with` (inline `match expr with …`)
            // is consumed inside `parse_match_stmt` after `match` + subject, never here —
            // no grammar conflict between the two uses of the keyword.
            TokenKind::With => Ok(Stmt::With(self.parse_with_stmt()?)),
            TokenKind::Try => {
                // `try:` block form → TryStmt
                // `try expr else …` inline form → expression statement
                let next = self.tokens.get(self.pos + 1).map(|t| &t.kind);
                if matches!(next, Some(TokenKind::Colon)) {
                    Ok(Stmt::Try(self.parse_try_stmt()?))
                } else {
                    // Inline: parse as expression statement (handles assignment too)
                    let _line = self.line();
                    let expr = self.parse_expr()?;
                    self.expect_newline_soft();
                    Ok(Stmt::Expr(expr))
                }
            }
            TokenKind::Defer => Ok(Stmt::Defer(self.parse_defer_stmt()?)),
            TokenKind::Def => Ok(Stmt::Fn(self.parse_fn_decl(false, true)?)),
            TokenKind::Req => Ok(Stmt::Fn(self.parse_fn_decl(false, false)?)),
            TokenKind::Struct => Ok(Stmt::Struct(self.parse_struct_decl(false)?)),
            TokenKind::Enum   => Ok(Stmt::Enum(self.parse_enum_decl(false)?)),
            TokenKind::Mod    => Ok(Stmt::Mod(self.parse_mod_decl(false)?)),
            TokenKind::Use => {
                // `use Name as Type` — local type alias
                let after_ident = self.tokens.get(self.pos + 2).map(|t| &t.kind);
                if matches!(after_ident, Some(TokenKind::As)) {
                    Ok(Stmt::Alias(self.parse_alias_decl()?))
                } else {
                    Err(ParseError::Generic {
                        line: self.line(), col: self.col(),
                        msg: "use inside a function body must be a type alias: `use Name as Type`".into(), len: self.tok_len(),
                    })
                }
            }
            TokenKind::Pub => {
                self.advance();
                // `pub static let/var` or `pub let/var` → static variable
                if matches!(self.peek(), TokenKind::Static | TokenKind::Let | TokenKind::Var) {
                    Ok(Stmt::Let(self.parse_let_stmt_pub(true)?))
                } else if self.check(&TokenKind::Req) {
                    Ok(Stmt::Fn(self.parse_fn_decl(true, false)?))
                } else if self.check(&TokenKind::Struct) {
                    Ok(Stmt::Struct(self.parse_struct_decl(true)?))
                } else if self.check(&TokenKind::Enum) {
                    Ok(Stmt::Enum(self.parse_enum_decl(true)?))
                } else {
                    Ok(Stmt::Fn(self.parse_fn_decl(true, true)?))
                }
            }
            TokenKind::Task => {
                // `task def …` / `task req …` / `task RetType …` — function declaration
                match self.tokens.get(self.pos + 1).map(|t| &t.kind) {
                    Some(TokenKind::Def) => return Ok(Stmt::Fn(self.parse_fn_decl(false, true)?)),
                    Some(TokenKind::Req) => return Ok(Stmt::Fn(self.parse_fn_decl(false, false)?)),
                    _ if self.is_task_fn_shorthand() => return Ok(Stmt::Fn(self.parse_fn_decl(false, true)?)),
                    _ => {}
                }
                // Otherwise: `task expr` — spawn expression
                let task_expr = self.parse_task_expr()?;
                if self.is_newline() || self.check(&TokenKind::Eof) {
                    self.skip_newlines();
                }
                Ok(Stmt::Expr(task_expr))
            }
            // `kernel:` / `kernel: expr` / `kernel expr` — unnamed GPU execution block.
            // Distinct from `kernel Foo:` struct declaration (which has a name after `kernel`).
            // Accepted forms:
            //   kernel:          ← multiline block
            //       k(block=N)
            //   kernel: k(block=N)   ← single-line with colon
            //   kernel k(block=N)    ← single-line without colon
            // `kernel Foo:` is a struct declaration — skip it here.
            // `kernel k(`, `kernel:`, `kernel <newline>` → kernel block.
            TokenKind::Kernel if !matches!(self.tokens.get(self.pos + 1).map(|t| &t.kind), Some(TokenKind::LParen | TokenKind::Dot)) && !matches!(
                (self.tokens.get(self.pos + 1).map(|t| &t.kind),
                 self.tokens.get(self.pos + 2).map(|t| &t.kind)),
                (Some(TokenKind::Ident(_)), Some(TokenKind::Colon))
            ) => {
                let line = self.line();
                let col = self.col();
                self.advance(); // consume `kernel`
                self.eat(&TokenKind::Colon); // optional `:`
                let body = if self.is_newline() || self.check(&TokenKind::Eof) {
                    self.expect_newline()?;
                    self.parse_block()?
                } else {
                    // Single-line: wrap the single statement into a one-element body.
                    let stmt = self.parse_stmt()?;
                    vec![stmt]
                };
                Ok(Stmt::KernelBlock(crate::ast::KernelBlockStmt { body, line, col }))
            }
            // `pass` — empty block placeholder (no-op, like Python).
            TokenKind::Pass => {
                self.advance();
                self.expect_newline_soft();
                Ok(Stmt::Comment("pass".to_string()))
            }
            // `sync` — GPU thread synchronization barrier (no-op in simulation mode).
            TokenKind::Sync => {
                self.advance();
                self.expect_newline_soft();
                Ok(Stmt::Comment("sync".to_string())) // no-op: treated as a comment
            }
            _ => {
                let line = self.line();
                let col = self.col();
                // `print -x` / `write -x`: a command-style call whose first argument starts with a
                // unary minus. Parsed as an expression first, it reads as the subtraction
                // `print - x` ("cannot subtract print and Int"), which no program can mean.
                let negative_command = matches!(self.peek(), TokenKind::Ident(n) if n == "print" || n == "write")
                    && matches!(self.tokens.get(self.pos + 1).map(|t| &t.kind), Some(TokenKind::Minus));
                if negative_command {
                    let name = match self.peek() { TokenKind::Ident(n) => n.clone(), _ => unreachable!() };
                    self.advance();
                    let callee = Expr { kind: ExprKind::Var(name), line, col, len: self.tok_len() };
                    let mut args = Vec::new();
                    loop {
                        let arg = self.parse_or()?;
                        args.push(Arg { label: None, value: arg, spread: false, default_rest: false });
                        if !self.eat(&TokenKind::Comma) { break; }
                    }
                    self.expect_newline()?;
                    return Ok(Stmt::Expr(Expr { kind: ExprKind::Call(Box::new(callee), args), line, col, len: self.tok_len() }));
                }
                // Parse lhs (no assignment — parse_expr doesn't produce Assign nodes)
                let lhs = self.parse_expr()?;

                // Multi-target assignment: `a, b = b, a` (simultaneous tuple swap / destructure).
                // Detected when the first expression is followed by `,` before `=`.
                if self.check(&TokenKind::Comma) {
                    let mut lhs_list = vec![lhs];
                    while self.eat(&TokenKind::Comma) {
                        if self.check(&TokenKind::Eq) { break; }
                        lhs_list.push(self.parse_expr()?);
                    }
                    self.expect(&TokenKind::Eq)?;
                    let mut rhs_list = vec![self.parse_else_expr()?];
                    while self.eat(&TokenKind::Comma) {
                        if self.is_newline() || self.check(&TokenKind::Eof) { break; }
                        rhs_list.push(self.parse_else_expr()?);
                    }
                    self.expect_newline_soft();
                    let lhs_tuple = Expr { kind: ExprKind::Tuple(lhs_list), line, col, len: self.tok_len() };
                    let rhs_tuple = Expr { kind: ExprKind::Tuple(rhs_list), line, col, len: self.tok_len() };
                    return Ok(Stmt::Expr(Expr { kind: ExprKind::Assign(Box::new(lhs_tuple), Box::new(rhs_tuple)), line, col, len: self.tok_len() }));
                }

                // Simple assignment: `lhs = rhs`
                if self.eat(&TokenKind::Eq) {
                    let rhs = self.parse_else_expr()?;
                    self.expect_newline_soft(); // soft: inline `if…else` RHS may have already consumed the newline
                    return Ok(Stmt::Expr(Expr { kind: ExprKind::Assign(Box::new(lhs), Box::new(rhs)), line, col, len: self.tok_len()}));
                }
                // Compound assignment: desugar `lhs op= rhs` → `lhs = lhs op rhs`
                let compound_op = match self.peek() {
                    TokenKind::PlusEq      => Some(BinOp::Add),
                    TokenKind::MinusEq     => Some(BinOp::Sub),
                    TokenKind::StarEq      => Some(BinOp::Mul),
                    TokenKind::SlashEq     => Some(BinOp::Div),
                    TokenKind::PercentEq   => Some(BinOp::Rem),
                    TokenKind::AmpersandEq => Some(BinOp::BitAnd),
                    TokenKind::PipeEq      => Some(BinOp::BitOr),
                    TokenKind::CaretEq     => Some(BinOp::BitXor),
                    _ => None,
                };
                let shift = if compound_op.is_none() { self.peek_shift_assign() } else { None };
                let (compound_op, ntok) = match (compound_op, shift) {
                    (Some(o), _) => (Some(o), 1),
                    (None, Some((o, n))) => (Some(o), n),
                    _ => (None, 0),
                };
                if let Some(op) = compound_op {
                    for _ in 0..ntok { self.advance(); }
                    let rhs = self.parse_else_expr()?;
                    let binop = Expr { kind: ExprKind::BinOp(op, Box::new(lhs.clone()), Box::new(rhs)), line, col, len: self.tok_len()};
                    self.expect_newline_soft();
                    return Ok(Stmt::Expr(Expr { kind: ExprKind::Assign(Box::new(lhs), Box::new(binop)), line, col, len: self.tok_len()}));
                }
                // Write-once / nil-coalescing assignment: `lhs ?= rhs`
                // Emits ExprKind::QuestionAssign; the transpiler distinguishes lazy vs optional.
                if self.eat(&TokenKind::QuestionEq) {
                    let rhs = self.parse_else_expr()?;
                    self.expect_newline_soft();
                    return Ok(Stmt::Expr(Expr { kind: ExprKind::QuestionAssign(Box::new(lhs), Box::new(rhs)), line, col, len: self.tok_len()}));
                }

                // Command-style call: `print "hello"` or `print "{}", expr, expr2`
                // Only at statement level, only when the base expression is a bare Var.
                // Accepts multiple comma-separated arguments without parentheses.
                let expr = if let ExprKind::Var(_) = &lhs.kind {
                    if self.peek_starts_expr() {
                        let mut args = Vec::new();
                        loop {
                            let arg = self.parse_or()?;
                            args.push(Arg { label: None, value: arg , spread: false, default_rest: false});
                            if !self.eat(&TokenKind::Comma) { break; }
                        }
                        Expr { kind: ExprKind::Call(Box::new(lhs), args), line, col, len: self.tok_len()}
                    } else {
                        lhs
                    }
                } else {
                    lhs
                };
                // Soft (tolerant) termination when `expr` is a not-yet-resolved
                // trailing array-block node (`ExprKind::TrailingArrayBlock` — see
                // its own doc comment and `parse_array_block.rs`'s module doc
                // comment), or a call/method-call ending in a *multiline* trailing
                // closure/trailing body (`parse_trailing_closure`/`parse_trailing_body`/
                // `parse_trailing_closure_no_paren` — see `ends_with_multiline_trailing_closure`):
                // parsing either already consumed its own trailing indented block
                // (and, when nested — e.g. `Row:` as a bare line inside `Column:`'s
                // body — its own enclosing block's Dedent too), so the current token
                // here is often already a `Dedent`, not a `Newline`. Every other
                // expression shape keeps the strict check unchanged.
                if matches!(&expr.kind, ExprKind::TrailingArrayBlock { .. })
                    || matches!(&expr.kind, ExprKind::KernelLaunch { kernel, .. } if matches!(kernel.kind, ExprKind::Block(_)))
                    || ends_with_multiline_trailing_closure(&expr)
                {
                    self.expect_newline_soft();
                } else {
                    self.expect_newline()?;
                }
                Ok(Stmt::Expr(expr))
            }
        }
    }

    pub(crate) fn parse_let_stmt(&mut self) -> Result<LetStmt, ParseError> {
        self.parse_let_stmt_pub(false)
    }

    pub(crate) fn parse_let_stmt_pub(&mut self, is_pub: bool) -> Result<LetStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        // optional `static` before `let` / `var`
        let is_static = self.eat(&TokenKind::Static);
        // Leading keyword phrase: `let`, `mut` (shorthand for `let mut`), `var`,
        // `var mut`, or `lazy` — see `consume_binding_keyword`'s doc.
        let (binding, var_mut) = self.consume_binding_keyword();
        // Does this binding grant content-mutation permission? — `Mut` always
        // does (bare/`let mut`, §1); `Var` only with the explicit second `mut`.
        // Used below to wrap an *explicit* type in `Type::Mut` (or upgrade a
        // borrow to its mutable form) right here at parse time. When the type
        // is inferred instead (`ty` stays `None`), there is no `Type` node to
        // wrap — the checker consults `var_mut`/`binding` once the concrete
        // type is known (mirroring `check_tuple_mut_constraint`'s existing
        // inferred-type handling).
        let wrap_mut = matches!(binding, BindingKind::Mut)
            || (matches!(binding, BindingKind::Var) && var_mut);
        // `let name = value`         — no type annotation, borrow by default
        // `let type name = value`    — explicit type annotation (boring convention)
        let (name, ty) = if self.is_type_start_before_ident() {
            // Remember where the type itself starts, for the error message below
            // if it turns out to already carry a qualifier.
            let type_line = self.line();
            let type_col = self.col();
            let base = self.parse_type()?;
            // `parse_type()` already consumes any tick/`&` qualifier written
            // directly after the type (`parse_type_inner`'s own "Apply ownership
            // qualifier" step) — so if `base` comes back as `Type::Qualified`,
            // the type position already carries one. Needed below to reject a
            // second, independent qualifier written after the name.
            let type_pos_qualified = matches!(base, Type::Qualified(_, _));
            // Defensive/likely-redundant given the above, but kept as-is —
            // harmless no-op when `parse_type()` already consumed the qualifier.
            let ty = self.parse_type_qualifier(base)?;
            // `mut Type` / `mut Type&` / `var mut Type&` → apply the permission
            // to the type itself (owned form wraps in `Type::Mut`; borrow form
            // upgrades to its mutable qualifier) — see `wrap_type_mut`'s doc.
            let ty = if wrap_mut { Self::wrap_type_mut(ty) } else { ty };
            let name = self.expect_ident()?;
            // `var T name'qualifier = value` — qualifier after the name applies to the type.
            // But a qualifier already sitting on the type (`type_pos_qualified`) makes a
            // second one here ambiguous/redundant, not a legitimate compound chain — a real
            // compound qualifier (`'actor'task`, `'shared'weak`) is written as a single
            // tick-sequence in ONE position, and `parse_type_qualifier` already consumes
            // that whole chain in its one call above. Two qualifiers arriving from two
            // different syntactic positions (type position + name position) is instead
            // rejected outright: there is no defined precedence for which one would win,
            // and the transpiler has no sane way to emit a doubly-qualified type (see
            // docs/qualifiers.md).
            let ty = if self.check(&TokenKind::Tick) {
                let next_kind = self.tokens.get(self.pos + 1).map(|t| t.kind.clone());
                if matches!(next_kind, Some(TokenKind::Ident(_)) | Some(TokenKind::Task) | Some(TokenKind::Guard) | Some(TokenKind::Static) | Some(TokenKind::New)) {
                    if type_pos_qualified {
                        return Err(ParseError::Generic {
                            msg: format!(
                                "qualifier written on both the type (at {}:{}) and the name (at {}:{}) — \
                                 an ownership qualifier belongs on the type OR on the name, never both; \
                                 remove one of them (a compound chain like 'actor'task is written in a single position)",
                                type_line, type_col, self.line(), self.col(),
                            ),
                            line: self.line(), col: self.col(), len: self.tok_len(),
                        });
                    }
                    self.parse_type_qualifier(ty)?
                } else {
                    ty
                }
            } else {
                ty
            };
            (name, Some(ty))
        } else {
            let name = self.expect_ident()?;
            if self.check(&TokenKind::Tick) {
                let next_kind = self.tokens.get(self.pos + 1).map(|t| t.kind.clone());
                match &next_kind {
                    // `name'qualifier = Ctor(...)` → qualifier on variable, type inferred from RHS
                    Some(TokenKind::Ident(_)) | Some(TokenKind::Task) | Some(TokenKind::Guard) | Some(TokenKind::Static) | Some(TokenKind::New) => {
                        // Do NOT advance here — parse_type_qualifier consumes the tick + qualifier itself.
                        let placeholder = Type::Named("_".to_string());
                        let qualified = self.parse_type_qualifier(placeholder)?;
                        self.expect(&TokenKind::Eq)?;
                        let value = self.parse_expr()?;
                        self.expect_newline_soft();
                        // Infer the real base type from the constructor call in the RHS.
                        let ty = if let ExprKind::Call(callee, _) = &value.kind {
                            if let ExprKind::Var(type_name) = &callee.kind {
                                if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                                    // Replace the `_` placeholder with the actual constructor type.
                                    let base = Type::Named(type_name.clone());
                                    Some(Self::replace_type_base(qualified, base))
                                } else { Some(qualified) }
                            } else { Some(qualified) }
                        } else {
                            // `x'qual = <literal>` where the RHS isn't a constructor call — most
                            // commonly a scalar `'atomic` counter/flag (`x'atomic = 0`), but this
                            // applies to any qualifier: there is no callee to infer the base type
                            // from, so infer it directly from the literal's own kind instead
                            // (int → `int`, bool → `bool`, float → `float64`; a negated int/float
                            // literal unwraps the same way). Fixes a pre-existing gap where a
                            // scalar initializer under a non-`'atomic` qualifier (e.g. a plain
                            // `x'actor = 0`) silently left the `_` placeholder unresolved, which
                            // the transpiler then emitted verbatim as `Mutex<_>` — never a valid
                            // Rust type. Anything else (a variable read, a more complex
                            // expression) is left as the `_` placeholder, same as before.
                            fn infer_scalar_literal_base(e: &Expr) -> Option<Type> {
                                match &e.kind {
                                    ExprKind::Int(_) => Some(Type::Int),
                                    ExprKind::UInt64(_) => Some(Type::Uint),
                                    ExprKind::Bool(_) => Some(Type::Bool),
                                    ExprKind::Float(_) => Some(Type::Float64),
                                    ExprKind::UnaryOp(_, inner) => infer_scalar_literal_base(inner),
                                    _ => None,
                                }
                            }
                            match infer_scalar_literal_base(&value) {
                                Some(base) => Some(Self::replace_type_base(qualified, base)),
                                None => Some(qualified),
                            }
                        };
                        let ty = if wrap_mut { ty.map(Self::wrap_type_mut) } else { ty };
                        return Ok(LetStmt { binding, var_mut, is_pub, is_static, name, ty, value: Some(value), is_lazy: false, is_resource: false, attrs: Vec::new(), line, col });
                    }
                    _ => {}
                }
            }
            (name, None)
        };
        // `lazy T name` — deferred write-once binding, no initializer allowed.
        if matches!(binding, BindingKind::Lazy) {
            self.expect_newline_soft();
            return Ok(LetStmt { binding, var_mut, is_pub, is_static, name, ty, value: None, is_lazy: true, is_resource: false, attrs: Vec::new(), line, col });
        }
        // `let v` / `var v` — deferred initialisation (no `= expr`).
        if !self.check(&TokenKind::Eq) {
            self.expect_newline_soft();
            return Ok(LetStmt { binding, var_mut, is_pub, is_static, name, ty, value: None, is_lazy: false, is_resource: false, attrs: Vec::new(), line, col });
        }
        self.expect(&TokenKind::Eq)?;
        let value = self.parse_expr()?;
        self.expect_newline_soft();
        Ok(LetStmt { binding, var_mut, is_pub, is_static, name, ty, value: Some(value), is_lazy: false, is_resource: false, attrs: Vec::new(), line, col })
    }

    /// Parse the binding list of a destructuring `let`.
    /// Handles both the parenthesised form `(a, b)` and the bare form `a, b`.
    /// Called after the statement's own mandatory leading keyword phrase
    /// (`binding`/`var_mut`) has already been consumed — that phrase doubles as
    /// element 0's own keyword (see docs/book.md's grammar note:
    /// "the statement's own leading keyword phrase [is] mandatory on the *first*
    /// element"). Element 1+ may each carry their own explicit `let`/`mut`/
    /// `var`(` mut`); an unmarked element defaults per §4's bare-vs-parenthesised
    /// rule: bare → always `let`, parenthesised → inherits `binding`/`var_mut`.
    pub(crate) fn parse_let_destructure(&mut self, binding: BindingKind, var_mut: bool, line: usize, col: usize) -> Result<LetDestructureStmt, ParseError> {
        let parens = self.eat(&TokenKind::LParen);
        if parens { self.skip_newlines_and_indent(); }
        let mut bindings = Vec::new();
        let mut index = 0usize;
        // Tracks whether an earlier element in a *bare* list carried its own
        // explicit, non-trivial (not plain `let`) keyword — the specific shape
        // §4 flags as a readability trap for the next unmarked element.
        let mut saw_nontrivial_keyword = false;
        loop {
            if parens && self.check(&TokenKind::RParen) { break; }
            if !parens && (self.check(&TokenKind::Eq) || self.check(&TokenKind::Eof)) { break; }

            // Element 0's keyword is the statement's own leading phrase, already
            // consumed by the caller. Element 1+ may carry its own.
            let own_keyword: Option<(BindingKind, bool)> = if index == 0 {
                Some((binding.clone(), var_mut))
            } else if matches!(self.peek(), TokenKind::Let | TokenKind::Var | TokenKind::Mut) {
                Some(self.consume_binding_keyword())
            } else {
                None
            };
            let is_explicit = own_keyword.is_some();
            let bare_unmarked_after_keyworded_sibling = !parens && !is_explicit && saw_nontrivial_keyword;

            // Each slot: optional type + name, or just `_`
            let (name, ty) = if self.check(&TokenKind::Ident(String::from("_"))) {
                self.advance();
                ("_".to_string(), None)
            } else if self.is_type_start_before_ident() {
                let ty = self.parse_type()?;
                let name = self.expect_ident()?;
                (name, Some(ty))
            } else {
                (self.expect_ident()?, None)
            };

            // Resolve this slot's binding: its own explicit keyword, or the
            // bare-vs-parenthesised default (docs/book.md).
            let (elem_binding, elem_var_mut) = own_keyword.unwrap_or_else(|| {
                if parens { (binding.clone(), var_mut) } else { (BindingKind::Let, false) }
            });
            let elem_wrap_mut = matches!(elem_binding, BindingKind::Mut)
                || (matches!(elem_binding, BindingKind::Var) && elem_var_mut);
            let ty = if elem_wrap_mut { ty.map(Self::wrap_type_mut) } else { ty };

            let nontrivial = !matches!(elem_binding, BindingKind::Let) || elem_var_mut;
            if is_explicit && nontrivial { saw_nontrivial_keyword = true; }

            bindings.push(DestructureBinding {
                name, ty,
                binding: elem_binding,
                var_mut: elem_var_mut,
                bare_unmarked_after_keyworded_sibling,
            });
            index += 1;
            if !self.eat(&TokenKind::Comma) { break; }
            self.skip_newlines_and_indent();
        }
        if parens { self.skip_newlines_and_indent(); self.expect(&TokenKind::RParen)?; }
        self.expect(&TokenKind::Eq)?;
        let value = self.parse_expr()?;
        self.expect_newline_soft();
        Ok(LetDestructureStmt { binding, var_mut, bindings, value, line, col })
    }

    pub(crate) fn parse_return_stmt(&mut self) -> Result<ReturnStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::Return)?;
        let value = if self.is_newline() || self.check(&TokenKind::Eof) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        // soft: an inline `if…else` / `match` operand may have already consumed the newline
        self.expect_newline_soft();
        Ok(ReturnStmt { value, line, col })
    }

    pub(crate) fn parse_throw_stmt(&mut self) -> Result<ThrowStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::Throw)?;
        let value = if self.is_newline() || self.check(&TokenKind::Eof) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect_newline_soft();
        Ok(ThrowStmt { value, line, col })
    }

    pub(crate) fn parse_if_stmt(&mut self) -> Result<IfStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::If)?;
        let saved = self.allow_noparen_closure;
        self.allow_noparen_closure = false; self.allow_trailing_closure = false;
        let cond = self.parse_expr()?;
        self.allow_noparen_closure = saved; self.allow_trailing_closure = true;
        self.expect(&TokenKind::Colon)?;

        // Check if the body is inline (no newline) or a block
        if !self.is_newline() && !self.check(&TokenKind::Eof) {
            // Inline then-statement: `if c: stmt [; stmt]* [elif c: stmt]* [else [:] stmt]`
            let then_stmts = self.parse_inline_stmts_if_body()?;
            let mut branches = vec![(cond, then_stmts)];
            let mut else_body = None;
            // Same-line elif/else
            loop {
                if self.check(&TokenKind::Elif) {
                    if self.tokens.get(self.pos + 1).map(|t| &t.kind) == Some(&TokenKind::Let) {
                        let elif_line = self.line();
                        let elif_col = self.col();
                        self.advance();
                        else_body = Some(vec![Stmt::IfLet(self.parse_if_let_tail(elif_line, elif_col)?)]);
                        break;
                    }
                    self.advance();
                    let saved = self.allow_noparen_closure;
                    self.allow_noparen_closure = false; self.allow_trailing_closure = false;
                    let elif_cond = self.parse_expr()?;
                    self.allow_noparen_closure = saved; self.allow_trailing_closure = true;
                    self.expect(&TokenKind::Colon)?;
                    let elif_stmts = self.parse_inline_stmts_if_body()?;
                    branches.push((elif_cond, elif_stmts));
                } else if self.check(&TokenKind::Else) {
                    self.advance();
                    else_body = Some(self.parse_else_body_stmts()?);
                    break;
                } else {
                    break;
                }
            }
            // If no else was found on the same line, check next line(s) for elif/else
            if else_body.is_none() {
                self.expect_newline()?;
                loop {
                    self.skip_newlines();
                    if self.check(&TokenKind::Elif) {
                        if self.tokens.get(self.pos + 1).map(|t| &t.kind) == Some(&TokenKind::Let) {
                            let elif_line = self.line();
                            let elif_col = self.col();
                            self.advance();
                            else_body = Some(vec![Stmt::IfLet(self.parse_if_let_tail(elif_line, elif_col)?)]);
                            break;
                        }
                        self.advance();
                        let saved = self.allow_noparen_closure;
                        self.allow_noparen_closure = false; self.allow_trailing_closure = false;
                        let elif_cond = self.parse_expr()?;
                        self.allow_noparen_closure = saved; self.allow_trailing_closure = true;
                        self.expect(&TokenKind::Colon)?;
                        let elif_body = if !self.is_newline() && !self.check(&TokenKind::Eof) {
                            self.parse_inline_stmts_if_body()?
                        } else {
                            self.expect_newline()?;
                            self.parse_block()?
                        };
                        branches.push((elif_cond, elif_body));
                    } else if self.check(&TokenKind::Else) {
                        self.advance();
                        else_body = Some(self.parse_else_body_stmts()?);
                        break;
                    } else {
                        break;
                    }
                }
            } else if self.is_newline() || self.check(&TokenKind::Eof) {
                self.expect_newline_soft();
            }
            return Ok(IfStmt { branches, else_body, line, col });
        }

        self.expect_newline()?;
        let body = self.parse_block()?;
        let mut branches = vec![(cond, body)];
        let mut else_body = None;

        loop {
            self.skip_newlines();
            if self.check(&TokenKind::Elif) {
                if self.tokens.get(self.pos + 1).map(|t| &t.kind) == Some(&TokenKind::Let) {
                    let elif_line = self.line();
                    let elif_col = self.col();
                    self.advance();
                    else_body = Some(vec![Stmt::IfLet(self.parse_if_let_tail(elif_line, elif_col)?)]);
                    break;
                }
                self.advance();
                let saved_elif = self.allow_noparen_closure;
                self.allow_noparen_closure = false; self.allow_trailing_closure = false;
                let elif_cond = self.parse_expr()?;
                self.allow_noparen_closure = saved_elif; self.allow_trailing_closure = true;
                self.expect(&TokenKind::Colon)?;
                let elif_body = if !self.is_newline() && !self.check(&TokenKind::Eof) {
                    self.parse_inline_stmts_if_body()?
                } else {
                    self.expect_newline()?;
                    self.parse_block()?
                };
                branches.push((elif_cond, elif_body));
            } else if self.check(&TokenKind::Else) {
                self.advance();
                else_body = Some(self.parse_else_body_stmts()?);
                break;
            } else {
                break;
            }
        }

        Ok(IfStmt { branches, else_body, line, col })
    }

    /// Parse one condition clause: `let name = expr` or a boolean expression.
    /// Called inside `if let` and `guard let` comma-separated clause lists.
    pub(crate) fn parse_cond_clause(&mut self) -> Result<CondClause, ParseError> {
        if self.eat(&TokenKind::Let) {
            // `let Some(x) = expr` / `let Ok(v) = expr` / `let Variant(a, b) = expr`
            // Detect: next token is Ident and the one after is `(`
            let is_pattern = matches!(self.peek().clone(), TokenKind::Ident(_))
                && matches!(self.tokens.get(self.pos + 1).map(|t| &t.kind), Some(TokenKind::LParen));
            if is_pattern {
                let pat = self.parse_pattern()?;
                self.expect(&TokenKind::Eq)?;
                let expr = self.parse_or_with_try_prefix()?;
                Ok(CondClause::LetPat(pat, expr))
            } else {
                let name_line = self.line();
                let name_col = self.col();
                let name = self.expect_ident()?;
                // Swift-style shorthand: `if let v:` ≡ `if let v = v:`
                if !self.check(&TokenKind::Eq) {
                    let expr = Expr { kind: ExprKind::Var(name.clone()), line: name_line, col: name_col, len: name.len() };
                    return Ok(CondClause::Let(name, expr));
                }
                self.expect(&TokenKind::Eq)?;
                let expr = self.parse_or_with_try_prefix()?;
                Ok(CondClause::Let(name, expr))
            }
        } else {
            Ok(CondClause::Expr(self.parse_or_with_try_prefix()?))
        }
    }

    /// Parse a comma-separated list of `CondClause`s until `stop` token.
    /// Does not consume the stop token.
    pub(crate) fn parse_cond_clauses(&mut self, stop: &TokenKind) -> Result<Vec<CondClause>, ParseError> {
        let saved_np = self.allow_noparen_closure;
        let saved_tc = self.allow_trailing_closure;
        self.allow_noparen_closure = false;
        self.allow_trailing_closure = false;
        let mut clauses = vec![self.parse_cond_clause()?];
        while self.eat(&TokenKind::Comma) {
            clauses.push(self.parse_cond_clause()?);
        }
        self.allow_noparen_closure = saved_np;
        self.allow_trailing_closure = saved_tc;
        if !self.check(stop) {
            return Err(ParseError::Generic {
                line: self.line(), col: self.col(),
                msg: format!("expected {:?} after condition clauses, got {:?}", stop, self.peek()), len: self.tok_len(),
            });
        }
        Ok(clauses)
    }

    /// Parse a single `elif`/`elif let` branch (the `Elif` token has already been consumed).
    /// Supports both `elif let x = a, y > 0:` and a plain `elif y > 0:` (no `let`).
    fn parse_if_let_elif_branch(&mut self) -> Result<IfLetBranch, ParseError> {
        let clauses = self.parse_cond_clauses(&TokenKind::Colon)?;
        self.expect(&TokenKind::Colon)?;
        let body = if !self.is_newline() && !self.check(&TokenKind::Eof) {
            self.parse_inline_stmts_if_body()?
        } else {
            self.expect_newline()?;
            self.parse_block()?
        };
        Ok(IfLetBranch { clauses, body })
    }

    pub(crate) fn parse_if_let_stmt(&mut self) -> Result<IfLetStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::If)?;
        self.parse_if_let_tail(line, col)
    }

    /// Parse the clauses, body, and trailing `elif`/`else` chain of an `if let`
    /// or `elif let` (after the leading `If` or `Elif` token has been consumed).
    fn parse_if_let_tail(&mut self, line: usize, col: usize) -> Result<IfLetStmt, ParseError> {
        // Parse one or more comma-separated clauses until `:`
        let clauses = self.parse_cond_clauses(&TokenKind::Colon)?;
        self.expect(&TokenKind::Colon)?;

        if !self.is_newline() && !self.check(&TokenKind::Eof) {
            // Inline: `if let n = expr: body [elif let ...: body]* [else body]`
            let then_body = self.parse_inline_stmts_if_body()?;
            let mut elif_branches = Vec::new();
            let mut else_body = None;
            loop {
                if self.check(&TokenKind::Elif) {
                    self.advance();
                    elif_branches.push(self.parse_if_let_elif_branch()?);
                } else if self.check(&TokenKind::Else) {
                    self.advance();
                    self.eat(&TokenKind::Colon);
                    else_body = Some(self.parse_inline_stmts()?);
                    break;
                } else {
                    break;
                }
            }
            if else_body.is_none() {
                self.expect_newline()?;
                loop {
                    self.skip_newlines();
                    if self.check(&TokenKind::Elif) {
                        self.advance();
                        elif_branches.push(self.parse_if_let_elif_branch()?);
                    } else if self.check(&TokenKind::Else) {
                        self.advance();
                        self.eat(&TokenKind::Colon);
                        else_body = Some(self.parse_else_body_stmts()?);
                        break;
                    } else {
                        break;
                    }
                }
            } else if self.is_newline() || self.check(&TokenKind::Eof) {
                self.expect_newline_soft();
            }
            return Ok(IfLetStmt { clauses, then_body, elif_branches, else_body, line, col });
        }

        self.expect_newline()?;
        let then_body = self.parse_block()?;
        let mut elif_branches = Vec::new();
        let mut else_body = None;
        loop {
            self.skip_newlines();
            if self.check(&TokenKind::Elif) {
                self.advance();
                elif_branches.push(self.parse_if_let_elif_branch()?);
            } else if self.check(&TokenKind::Else) {
                self.advance();
                self.eat(&TokenKind::Colon);
                else_body = Some(self.parse_else_body_stmts()?);
                break;
            } else {
                break;
            }
        }
        Ok(IfLetStmt { clauses, then_body, elif_branches, else_body, line, col })
    }

    pub(crate) fn parse_match_stmt(&mut self) -> Result<MatchStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::Match)?;
        let saved = self.allow_noparen_closure;
        self.allow_noparen_closure = false; self.allow_trailing_closure = false;
        let subject = self.parse_expr()?;
        self.allow_noparen_closure = saved; self.allow_trailing_closure = true;
        // Inline form: `match expr with Pat1: val1, Pat2: val2, _: val3`
        if self.check(&TokenKind::With) {
            self.advance();
            let arms = self.parse_inline_match_arms()?;
            return Ok(MatchStmt { subject, arms, line, col });
        }
        self.expect(&TokenKind::Colon)?;
        self.expect_newline()?;
        self.expect(&TokenKind::Indent)?;
        let mut arms = Vec::new();
        loop {
            self.skip_newlines();
            if self.check(&TokenKind::Dedent) || self.check(&TokenKind::Eof)
                || self.check(&TokenKind::RParen)
                || self.check(&TokenKind::RBracket)
                || self.check(&TokenKind::RBrace)
            { break; }
            arms.push(self.parse_match_arm()?);
        }
        self.eat(&TokenKind::Dedent);
        Ok(MatchStmt { subject, arms, line, col })
    }

    /// Parse inline match arms: `Pat: val, Pat: val, ...`
    /// Used after `match expr with`. Arms separated by `,`.
    /// Arm bodies are parsed with parse_or() — no trailing comma ambiguity since bodies
    /// are simple expressions and `,` is not a binary operator in Boring.
    pub(crate) fn parse_inline_match_arms(&mut self) -> Result<Vec<MatchArm>, ParseError> {
        let mut arms = Vec::new();
        loop {
            let line = self.line();
            let col = self.col();
            // Same arm head as the block form: `P1 | P2 if cond: body`. A bare
            // tuple pattern is not accepted here (`,` separates inline arms) —
            // write it parenthesised.
            let mut patterns = vec![self.parse_pattern()?];
            while self.eat(&TokenKind::Pipe) {
                patterns.push(self.parse_pattern()?);
            }
            let guard = if self.eat(&TokenKind::If) {
                let saved = self.allow_noparen_closure;
                self.allow_noparen_closure = false;
                let g = self.parse_or()?;
                self.allow_noparen_closure = saved;
                Some(g)
            } else {
                None
            };
            self.expect(&TokenKind::Colon)?;
            let body_expr = self.parse_or()?;
            let body = MatchBody::Block(vec![Stmt::Expr(body_expr)]);
            arms.push(MatchArm { patterns, guard, body, line, col });
            if !self.eat(&TokenKind::Comma) { break; }
            self.skip_newlines();
        }
        Ok(arms)
    }

    pub(crate) fn parse_match_arm(&mut self) -> Result<MatchArm, ParseError> {
        let line = self.line();
        let col = self.col();
        // Each alternative is a (possibly bare-tuple) pattern; alternatives separated by `|`.
        let mut patterns = vec![self.parse_pattern_or_tuple()?];
        while self.eat(&TokenKind::Pipe) {
            patterns.push(self.parse_pattern_or_tuple()?);
        }
        // Optional guard: `pattern if cond:`
        // Disable no-paren closure so `ident: body` is not mistaken for a closure.
        let guard = if self.eat(&TokenKind::If) {
            let saved = self.allow_noparen_closure;
            self.allow_noparen_closure = false;
            let g = self.parse_or()?;
            self.allow_noparen_closure = saved;
            Some(g)
        } else {
            None
        };
        self.expect(&TokenKind::Colon)?;

        // Body: either inline stmt (on same line) or a block
        let body = if self.is_newline() {
            self.advance();
            let stmts = self.parse_block()?;
            MatchBody::Block(stmts)
        } else {
            // Disable no-paren closures in arm bodies: `_: expr` after a block-consuming
            // inline stmt (like `if`) would otherwise mistake the next arm's `_:` for a
            // trailing closure appended to the expression.
            let saved_npc = self.allow_noparen_closure;
            self.allow_noparen_closure = false;
            let stmts = self.parse_inline_stmts()?;
            self.allow_noparen_closure = saved_npc;
            self.expect_newline_soft();
            MatchBody::Block(stmts)
        };

        Ok(MatchArm { patterns, guard, body, line, col })
    }

    /// Parse a pattern that may be a bare tuple: `a, b, c` (no parens required).
    /// Used at the top level of a match arm where `,` is not an OR separator.
    pub(crate) fn parse_pattern_or_tuple(&mut self) -> Result<Pattern, ParseError> {
        let first = self.parse_pattern()?;
        if self.check(&TokenKind::Comma) {
            let mut elems = vec![first];
            while self.eat(&TokenKind::Comma) {
                self.skip_newlines_and_indent();
                elems.push(self.parse_pattern()?);
            }
            Ok(Pattern::Tuple(elems))
        } else {
            Ok(first)
        }
    }

    pub(crate) fn parse_pattern(&mut self) -> Result<Pattern, ParseError> {
        // Recursion guard: every nested sub-pattern (tuple elements, variant
        // payload fields, `Some(...)`, ...) re-enters here, so guarding this
        // single chokepoint bounds the whole pattern-nesting recursion
        // (deeply nested `((((...))))` tuple/variant patterns in a `match`)
        // against a stack-overflow crash — same pattern as the
        // expression-recursion guard in `parse_or`.
        let line = self.line();
        let col = self.col();
        self.depth += 1;
        if self.depth > crate::parser::MAX_EXPR_DEPTH {
            self.depth -= 1;
            return Err(ParseError::Generic {
                line, col,
                msg: format!("pattern nested too deeply (limit: {})", crate::parser::MAX_EXPR_DEPTH), len: self.tok_len(),
            });
        }
        let result = self.parse_pattern_inner();
        self.depth -= 1;
        result
    }

    fn parse_pattern_inner(&mut self) -> Result<Pattern, ParseError> {
        // Tuple pattern: `(pat, pat, ...)`
        if self.check(&TokenKind::LParen) {
            self.advance();
            self.skip_newlines_and_indent();
            let mut elems = Vec::new();
            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                elems.push(self.parse_pattern()?);
                if !self.eat(&TokenKind::Comma) { break; }
                self.skip_newlines_and_indent();
            }
            self.skip_newlines_and_indent();
            self.expect(&TokenKind::RParen)?;
            return Ok(Pattern::Tuple(elems));
        }

        match self.peek().clone() {
            TokenKind::Ident(s) if s == "_" => {
                self.advance();
                Ok(Pattern::Wildcard)
            }
            TokenKind::Ident(s) => {
                self.advance();
                if s == "nil" {
                    Ok(Pattern::Lit(LitPattern::Nil))
                } else if s == "some" || s == "Some" {
                    // `Some(pat)` — non-nil Optional with inner binding
                    // `Some`      — bare: matches any non-nil value (wildcard inner)
                    if self.check(&TokenKind::LParen) {
                        self.advance();
                        let inner = self.parse_pattern()?;
                        self.expect(&TokenKind::RParen)?;
                        Ok(Pattern::Some(Box::new(inner)))
                    } else {
                        Ok(Pattern::Some(Box::new(Pattern::Wildcard)))
                    }
                } else if s == "none" || s == "None" {
                    Ok(Pattern::None)
                } else if s.starts_with(|c: char| c.is_uppercase())
                    && self.check(&TokenKind::Lt)
                    && matches!(self.tokens.get(self.pos + 1).map(|t| &t.kind), Some(TokenKind::Ident(l)) if l.starts_with(|c: char| c.is_lowercase()))
                    && matches!(self.tokens.get(self.pos + 2).map(|t| &t.kind), Some(TokenKind::Tick))
                {
                    // Qualified variant pattern naming the instance of a qualifier-generic enum:
                    // `Slot<elem'actor>.Full(p)`. The arguments are kept in the name,
                    // `Slot<actor>::Full`, until `qual_infer` turns it into the instance's name.
                    let (lt_line, lt_col) = (self.line(), self.col());
                    self.advance(); // `<`
                    let args = self.parse_generic_arg_list(ArgTarget::Type(&s), |p| p.parse_generic_type_arg())?;
                    let mut shown = Vec::new();
                    // The lenient first parse (declarations only) keeps the arguments unresolved.
                    let lenient = self.generic_decls.is_none();
                    for a in &args {
                        match a {
                            _ if lenient => {}
                            Type::QualArg(c) if OwnerQual::chain_name(c).is_some() => shown.push(OwnerQual::chain_name(c).unwrap()),
                            _ => return Err(ParseError::Generic {
                                line: lt_line, col: lt_col, len: 1,
                                msg: "a pattern takes concrete qualifier arguments only (`Slot<elem'actor>.Full(p)`)".to_string(),
                            }),
                        }
                    }
                    self.expect(&TokenKind::Dot)?;
                    let variant = self.expect_ident()?;
                    let mut sp = Vec::new();
                    if self.check(&TokenKind::LParen) {
                        self.advance();
                        self.skip_newlines_and_indent();
                        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                            sp.push(self.parse_pattern()?);
                            if !self.eat(&TokenKind::Comma) { break; }
                            self.skip_newlines_and_indent();
                        }
                        self.skip_newlines_and_indent();
                        self.expect(&TokenKind::RParen)?;
                    }
                    Ok(Pattern::Variant(format!("{}<{}>::{}", s, shown.join(","), variant), sp))
                } else if self.check(&TokenKind::LParen) {
                    // Generic variant with payload fields
                    self.advance();
                    let mut sub_pats = Vec::new();
                    self.skip_newlines_and_indent();
                    while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                        sub_pats.push(self.parse_pattern()?);
                        if !self.eat(&TokenKind::Comma) { break; }
                        self.skip_newlines_and_indent();
                    }
                    self.skip_newlines_and_indent();
                    self.expect(&TokenKind::RParen)?;
                    Ok(Pattern::Variant(s, sub_pats))
                } else if s.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                    && self.check(&TokenKind::Dot)
                    && matches!(self.tokens.get(self.pos + 1).map(|t| &t.kind),
                                Some(TokenKind::Ident(v)) if v.chars().next().map(|c| c.is_uppercase()).unwrap_or(false))
                {
                    // Qualified variant pattern: `Error.Expired` or `Status.Ok(v)`
                    // Stored internally as `Enum::Variant` so emit_pattern emits it verbatim.
                    self.advance(); // consume `.`
                    let variant = self.expect_ident()?;
                    let sub_pats = if self.check(&TokenKind::LParen) {
                        self.advance();
                        let mut sp = Vec::new();
                        self.skip_newlines_and_indent();
                        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                            sp.push(self.parse_pattern()?);
                            if !self.eat(&TokenKind::Comma) { break; }
                            self.skip_newlines_and_indent();
                        }
                        self.skip_newlines_and_indent();
                        self.expect(&TokenKind::RParen)?;
                        sp
                    } else { vec![] };
                    Ok(Pattern::Variant(format!("{}::{}", s, variant), sub_pats))
                } else {
                    // Could be a variant name or a binding
                    // If starts uppercase => variant, else => bind
                    if s.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                        Ok(Pattern::Variant(s, vec![]))
                    } else {
                        Ok(Pattern::Bind(s))
                    }
                }
            }
            TokenKind::Int(n) => {
                self.advance();
                Ok(Pattern::Lit(LitPattern::Int(n)))
            }
            TokenKind::Float(f) => {
                self.advance();
                Ok(Pattern::Lit(LitPattern::Float(f)))
            }
            TokenKind::Str(s) => {
                let s = s.clone();
                self.advance();
                Ok(Pattern::Lit(LitPattern::Str(s)))
            }
            TokenKind::Bool(b) => {
                self.advance();
                Ok(Pattern::Lit(LitPattern::Bool(b)))
            }
            TokenKind::Nil => {
                self.advance();
                Ok(Pattern::Lit(LitPattern::Nil))
            }
            _ => Err(ParseError::Generic {
                line: self.line(), col: self.col(),
                msg: format!("expected pattern, got {:?}", self.peek()), len: self.tok_len(),
            }),
        }
    }

    /// `while let name = expr:` — while-let loop, binds the result of `expr` each iteration.
    pub(crate) fn parse_while_let_stmt(&mut self) -> Result<WhileLetStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::While)?;
        self.expect(&TokenKind::Let)?;
        // `while let Some(x) = expr:` — detect pattern form
        let is_pattern = matches!(self.peek().clone(), TokenKind::Ident(_))
            && matches!(self.tokens.get(self.pos + 1).map(|t| &t.kind), Some(TokenKind::LParen));
        let (name, pattern) = if is_pattern {
            let pat = self.parse_pattern()?;
            ("".to_string(), Some(pat))
        } else {
            (self.expect_ident()?, None)
        };
        // Swift-style shorthand: `while let v:` ≡ `while let v = v:`
        let saved = self.allow_noparen_closure;
        let value = if !is_pattern && !self.check(&TokenKind::Eq) {
            Expr { kind: ExprKind::Var(name.clone()), line, col, len: self.tok_len()}
        } else {
            self.expect(&TokenKind::Eq)?;
            self.allow_noparen_closure = false; self.allow_trailing_closure = false;
            let v = self.parse_expr()?;
            self.allow_noparen_closure = saved; self.allow_trailing_closure = true;
            v
        };
        self.expect(&TokenKind::Colon)?;
        let body = if !self.is_newline() && !self.check(&TokenKind::Eof) {
            let stmts = self.parse_inline_stmts()?;
            self.expect_newline_soft();
            stmts
        } else {
            self.expect_newline()?;
            self.parse_block()?
        };
        Ok(WhileLetStmt { name, pattern, value, body, line, col })
    }

    pub(crate) fn parse_while_stmt(&mut self) -> Result<WhileStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::While)?;
        let saved = self.allow_noparen_closure;
        self.allow_noparen_closure = false; self.allow_trailing_closure = false;
        let condition = self.parse_expr()?;
        self.allow_noparen_closure = saved; self.allow_trailing_closure = true;
        self.expect(&TokenKind::Colon)?;
        let body = if !self.is_newline() && !self.check(&TokenKind::Eof) {
            let stmts = self.parse_inline_stmts()?;
            self.expect_newline_soft();
            stmts
        } else {
            self.expect_newline()?;
            self.parse_block()?
        };
        Ok(WhileStmt { condition, body, line, col })
    }

    pub(crate) fn parse_loop_stmt(&mut self) -> Result<LoopStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::Loop)?;
        self.expect(&TokenKind::Colon)?;
        let body = if !self.is_newline() && !self.check(&TokenKind::Eof) {
            let stmts = self.parse_inline_stmts()?;
            self.expect_newline_soft();
            stmts
        } else {
            self.expect_newline()?;
            self.parse_block()?
        };
        Ok(LoopStmt { body, line, col })
    }

    /// Returns true if the current position starts an ECS query loop form:
    /// `for [entity,] [mut] Type var [, ...] [where filter]:`
    pub(crate) fn is_for_ecs_query_ahead(&self) -> bool {
        let mut i = self.pos;
        let mut has_where = false;
        let mut has_in = false;
        while i < self.tokens.len() {
            match &self.tokens[i].kind {
                TokenKind::Colon | TokenKind::Newline | TokenKind::Eof => break,
                TokenKind::Where => { has_where = true; break; }
                TokenKind::In => { has_in = true; break; }
                _ => i += 1,
            }
        }
        if has_where { return true; }
        if has_in { return false; }
        // If no `in` and no `where`, check if starts with `mut Type` or `Type name`
        if matches!(self.peek(), TokenKind::Mut) { return true; }
        if let TokenKind::Ident(s) = self.peek() {
            if s == "entity" {
                if let Some(TokenKind::Comma) = self.tokens.get(self.pos + 1).map(|t| &t.kind) {
                    return true;
                }
            }
            if Self::is_type_name(s) {
                // Check if followed by an ident (e.g. `Type var`) or `?`
                if let Some(TokenKind::Ident(_)) = self.tokens.get(self.pos + 1).map(|t| &t.kind) {
                    return true;
                }
                if let Some(TokenKind::Question) = self.tokens.get(self.pos + 1).map(|t| &t.kind) {
                    return true;
                }
            }
        }
        false
    }

    /// Returns true if the current position starts a `for var [, var] in` binding form.
    /// Scans forward past comma-separated idents; returns true only if `in` follows.
    pub(crate) fn is_for_with_vars(&self) -> bool {
        if !self.peek_is_ident() { return false; }
        let mut i = self.pos;
        loop {
            match self.tokens.get(i).map(|t| &t.kind) {
                Some(k) if Self::is_ident_kind(k) => { i += 1; }
                Some(TokenKind::Comma)    => { i += 1; }
                Some(TokenKind::In)       => return true,
                _                         => return false,
            }
        }
    }

    pub(crate) fn parse_for_stmt(&mut self) -> Result<ForStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::For)?;

        let saved = self.allow_noparen_closure;
        self.allow_noparen_closure = false; self.allow_trailing_closure = false;

        let (vars, var_types, iterable, key, where_clause, where_expr) = if self.is_for_ecs_query_ahead() {
            // ECS query loop: `for entity, ScratchSprite sprite where ScratchSprite:`
            let mut vars = Vec::new();
            let mut var_types = Vec::new();
            while !self.check(&TokenKind::Colon) && !self.check(&TokenKind::Where) && !self.check(&TokenKind::Eof) {
                let is_mut = self.eat(&TokenKind::Mut);
                let is_entity = !is_mut && matches!(self.peek(), TokenKind::Ident(s) if s == "entity");
                if is_entity {
                    self.advance();
                    vars.push("entity".to_string());
                    var_types.push(Some(Type::Named("Entity".to_string())));
                } else if is_mut || matches!(self.peek(), TokenKind::Ident(s) if Self::is_type_name(s)) {
                    let mut ty = self.parse_type()?;
                    if is_mut {
                        ty = Type::Mut(Box::new(ty));
                    }
                    if self.eat(&TokenKind::Question) {
                        ty = Type::Optional(Box::new(ty));
                    }
                    let var_name = if self.peek_is_ident() && !matches!(self.peek(), TokenKind::Where) {
                        self.expect_ident()?
                    } else {
                        match &ty {
                            Type::Named(n) => n.to_lowercase(),
                            Type::Mut(inner) => inner.name().map(|n| n.to_lowercase()).unwrap_or_else(|| format!("comp_{}", vars.len())),
                            _ => format!("comp_{}", vars.len()),
                        }
                    };
                    vars.push(var_name);
                    var_types.push(Some(ty));
                } else {
                    let var_name = self.expect_ident()?;
                    vars.push(var_name);
                    var_types.push(None);
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            let where_clause = if self.eat(&TokenKind::Where) {
                Some(self.parse_query_where_clause()?)
            } else {
                None
            };
            let iterable = Expr {
                kind: ExprKind::Nil,
                line, col, len: 0,
            };
            (vars, var_types, iterable, None, where_clause, None)
        } else if self.is_for_with_vars() {
            // `for i in expr:` or `for i, j in expr:` — explicit variable(s)
            let mut vars = vec![self.expect_ident()?];
            while self.eat(&TokenKind::Comma) {
                vars.push(self.expect_ident()?);
            }
            let var_types = vec![None; vars.len()];
            self.expect(&TokenKind::In)?;
            let iterable = self.parse_expr()?;
            // `for x in xs with <key>:` — iteration identity (boring-ui keyed rows).
            let key = if self.eat(&TokenKind::With) { Some(self.parse_expr()?) } else { None };
            let where_expr = if self.eat(&TokenKind::Where) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            (vars, var_types, iterable, key, None, where_expr)
        } else {
            // `for expr:` — no variable, implicit `_` (e.g. `for 1..<8:`)
            let iterable = self.parse_expr()?;
            let where_expr = if self.eat(&TokenKind::Where) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            (vec!["_".to_string()], vec![None], iterable, None, None, where_expr)
        };

        self.allow_noparen_closure = saved; self.allow_trailing_closure = true;
        self.expect(&TokenKind::Colon)?;
        let body = if !self.is_newline() && !self.check(&TokenKind::Eof) {
            let stmts = self.parse_inline_stmts()?;
            self.expect_newline_soft();
            stmts
        } else {
            self.expect_newline()?;
            self.parse_block()?
        };
        Ok(ForStmt { vars, var_types, iterable, key, where_clause, where_expr, body, line, col })
    }

    /// `with <name> [, <name> ...]:` — scoped access block.
    /// Each name must already be bound in scope; qualifier and read/write access
    /// level are resolved later by the checker, not here.
    pub(crate) fn parse_with_stmt(&mut self) -> Result<WithStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::With)?;

        let mut names = vec![self.expect_ident()?];
        while self.eat(&TokenKind::Comma) {
            names.push(self.expect_ident()?);
        }

        self.expect(&TokenKind::Colon)?;
        let body = if !self.is_newline() && !self.check(&TokenKind::Eof) {
            let stmts = self.parse_inline_stmts()?;
            self.expect_newline_soft();
            stmts
        } else {
            self.expect_newline()?;
            self.parse_block()?
        };
        Ok(WithStmt { names, body, line, col })
    }

    pub(crate) fn parse_guard_stmt(&mut self) -> Result<GuardStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::Guard)?;

        // `guard let …` or `guard let …, …` → Clauses
        // `guard boolexpr else` → plain Expr (single clause, no let)
        let cond = if self.check(&TokenKind::Let) {
            let clauses = self.parse_cond_clauses(&TokenKind::Else)?;
            GuardCond::Clauses(clauses)
        } else {
            let saved = self.allow_noparen_closure;
            self.allow_noparen_closure = false; self.allow_trailing_closure = false;
            let expr = self.parse_or()?;
            self.allow_noparen_closure = saved; self.allow_trailing_closure = true;
            GuardCond::Expr(expr)
        };

        self.expect(&TokenKind::Else)?;
        let else_body = self.parse_else_body_stmts()?;
        Ok(GuardStmt { cond, else_body, line, col })
    }

    /// After `else`: optionally consume `:`, then parse a block (if next is Newline)
    /// or a single statement inline.
    pub(crate) fn parse_else_body_stmts(&mut self) -> Result<Vec<Stmt>, ParseError> {
        self.eat(&TokenKind::Colon);
        if self.is_newline() {
            self.expect_newline()?;
            self.parse_block()
        } else {
            let stmts = self.parse_inline_stmts()?;
            self.expect_newline_soft();
            Ok(stmts)
        }
    }

    /// After `else`: optionally consume `:`, then parse a block-as-expr (if next is Newline)
    /// or a single expression inline.
    pub(crate) fn parse_else_body_expr(&mut self) -> Result<Expr, ParseError> {
        let line = self.line();
        let col = self.col();
        self.eat(&TokenKind::Colon);
        if self.is_newline() {
            self.expect_newline()?;
            let stmts = self.parse_block()?;
            Ok(Expr { kind: ExprKind::Block(stmts), line, col, len: self.tok_len()})
        } else {
            self.parse_or()
        }
    }

    pub(crate) fn parse_try_stmt(&mut self) -> Result<TryStmt, ParseError> {
        let line = self.line();
        let col = self.col();
        self.expect(&TokenKind::Try)?;
        self.expect(&TokenKind::Colon)?;
        self.expect_newline()?;
        let body = self.parse_block()?;
        let mut catch_clauses = Vec::new();

        loop {
            self.skip_newlines();
            if self.check(&TokenKind::Catch) {
                let catch_line = self.line();
                let catch_col = self.col();
                self.advance();
                let mut types = Vec::new();
                let mut variant: Option<String> = None;
                // Optional type list — supports `catch Error.Variant:` for variant dispatch.
                if matches!(self.peek(), TokenKind::Ident(_)) {
                    let first_type = self.expect_ident()?;
                    // Check for `.Variant` suffix: `catch Error.Expired:`
                    if self.eat(&TokenKind::Dot) {
                        variant = Some(self.expect_ident()?);
                        types.push(first_type);
                        // No comma-separated multi-type when using variant syntax.
                    } else {
                        types.push(first_type);
                        while self.eat(&TokenKind::Comma) {
                            types.push(self.expect_ident()?);
                        }
                    }
                }
                self.expect(&TokenKind::Colon)?;
                self.expect_newline()?;
                let catch_body = self.parse_block()?;
                catch_clauses.push(CatchClause { types, variant, body: catch_body, line: catch_line, col: catch_col });
            } else {
                break;
            }
        }

        Ok(TryStmt { body, catch_clauses, line, col })
    }


    pub(crate) fn parse_defer_stmt(&mut self) -> Result<Vec<Stmt>, ParseError> {
        self.expect(&TokenKind::Defer)?;
        // Three forms:
        //   defer:          — multiline block (colon + newline + indent)
        //   defer: expr     — inline single expression
        //   defer expr      — no colon, single expression (command-style)
        if self.check(&TokenKind::Colon) {
            self.advance(); // consume `:`
            if self.is_newline() {
                // Multiline block
                self.advance();
                Ok(self.parse_block()?)
            } else {
                // Inline: `defer: stmt [; stmt]*`
                let stmts = self.parse_inline_stmts()?;
                self.expect_newline_soft();
                Ok(stmts)
            }
        } else {
            // No colon: `defer stmt` — parse as inline statement (may be assignment)
            let stmt = self.parse_inline_stmt()?;
            self.expect_newline_soft();
            Ok(vec![stmt])
        }
    }
}

/// True when `expr` is a call/method-call whose last argument is a *multiline*
/// trailing closure or trailing body (`ClosureBody::Block`, produced by
/// `parse_trailing_closure` / `parse_trailing_body` / `parse_trailing_closure_no_paren`
/// in `parse_expr.rs`).
///
/// Those parsers, on a multiline body, recurse into `parse_block`, which consumes
/// the block's own `Indent`, its statements (each ending on its own `Newline`),
/// and finally the block's closing `Dedent` — so by the time they return, the
/// token stream sits right after that `Dedent`, not at a pending `Newline` the
/// way an inline-body call would. Used at statement level (see `parse_stmt`'s
/// default arm) to relax the strict `expect_newline()` the same way the
/// pre-existing `ExprKind::TrailingArrayBlock` check does, for the exact same
/// reason: a single-line trailing closure/body (`ClosureBody::Expr`) never
/// touches `Indent`/`Dedent` at all, so it keeps the strict check unchanged.
fn ends_with_multiline_trailing_closure(expr: &Expr) -> bool {
    let args = match &expr.kind {
        ExprKind::Call(_, args)
        | ExprKind::MethodCall(_, _, args)
        | ExprKind::OptionalMethodCall(_, _, args)
        | ExprKind::GenericCall(_, _, args) => args,
        _ => return false,
    };
    matches!(
        args.last().map(|a| &a.value.kind),
        Some(ExprKind::Closure(_, _, ClosureBody::Block(_), _, _))
    )
}
