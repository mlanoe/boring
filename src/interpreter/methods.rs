use super::*;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

impl Interpreter {
    pub(crate) fn call_method(&mut self, obj: Value, method: &str, args: Vec<Value>, line: usize, out_self: &mut Option<Value>) -> Eval {
        if let Value::Object(o) = &obj {
            let (ty, eid) = {
                let inner = o.borrow();
                let id = inner.fields.iter().find(|(k, _)| k == "id").and_then(|(_, v)| match v {
                    Value::Int(i) => Some(*i),
                    _ => None,
                }).unwrap_or(0);
                (inner.type_name.clone(), id)
            };
            if ty == crate::interpreter::ecs::ECS_COMMANDS_TYPE {
                if let Some(res) = self.handle_ecs_commands_method(method, &args, line) {
                    return res;
                }
            } else if ty == crate::interpreter::ecs::ECS_ENTITY_COMMANDS_TYPE {
                if let Some(res) = self.handle_ecs_entity_commands_method(eid, method, &args) {
                    return res;
                }
            } else if ty == crate::interpreter::ecs::ECS_ASSET_TYPE && method == "add" && args.len() == 1 {
                let id = self.ecs.resources.len() as i64 + 1;
                return Ok(make_object("Handle".to_string(), vec![("id".to_string(), Value::Int(id))]));
            } else if ty == crate::interpreter::ecs::ECS_NS_TYPE && method == "despawn" && args.is_empty() {
                if let Some((id, _)) = self.ecs.current_entity {
                    self.ecs.queue_despawn(id.max(0) as usize);
                    return Ok(Value::Void);
                }
                return Err(err("ecs.despawn() called outside an entity query/system", line));
            }
        }
        if matches!(method, "isSome" | "is_some") && args.is_empty() {
            return Ok(Value::Bool(!matches!(obj, Value::Nil)));
        }
        if matches!(method, "isNone" | "is_none") && args.is_empty() {
            return Ok(Value::Bool(matches!(obj, Value::Nil)));
        }
        if !matches!(&obj, Value::Object(_) | Value::EnumVariant { .. }) {
            match method {
                "unwrap" if args.is_empty() => {
                    return if matches!(obj, Value::Nil) {
                        Err(err("called `Option::unwrap()` on a `None` value", line))
                    } else {
                        Ok(obj)
                    };
                }
                "expect" if args.len() == 1 => {
                    return if matches!(obj, Value::Nil) {
                        Err(err(format!("{}", args[0]), line))
                    } else {
                        Ok(obj)
                    };
                }
                "unwrap_or" | "unwrapOr" if args.len() == 1 => {
                    return if matches!(obj, Value::Nil) {
                        Ok(args.into_iter().next().unwrap())
                    } else {
                        Ok(obj)
                    };
                }
                _ => {}
            }
        }
        if matches!(method, "to_string" | "toString") && args.is_empty() && matches!(obj, Value::Str(_)) {
            return Ok(obj);
        }
        if let Value::Fixed(raw, fmt) = &obj {
            if let Some(res) = Self::fixed_method(*raw, fmt, method, &args, line) {
                return res;
            }
        }
        // `'atomic` scalar `.swap(v)`: store `v`, return the previous value. The new value is
        // written back through `out_self`, like any mutating method on a value receiver.
        if method == "swap" && args.len() == 1 && matches!(&obj,
            Value::Int(_) | Value::Uint(_) | Value::Bool(_) | Value::Uint8(_) | Value::Int8(_)
            | Value::Int16(_) | Value::Int32(_) | Value::Int64(_) | Value::Int128(_)
            | Value::Uint16(_) | Value::Uint32(_) | Value::Uint64(_) | Value::Uint128(_))
        {
            let new = match (&obj, &args[0]) {
                (Value::Uint(_), Value::Int(n)) if *n >= 0 => Value::Uint(*n as u64),
                (_, v) => v.clone(),
            };
            *out_self = Some(new);
            return Ok(obj);
        }
        // Rust's `is_positive` / `is_negative` on signed integers.
        if matches!(method, "isPositive" | "isNegative" | "is_positive" | "is_negative") && args.is_empty() {
            let sign = match &obj {
                Value::Int(n) | Value::Int64(n) => Some(n.signum() as i32),
                Value::Int8(n) => Some(n.signum() as i32),
                Value::Int16(n) => Some(n.signum() as i32),
                Value::Int32(n) => Some(n.signum()),
                Value::Int128(n) => Some(n.signum() as i32),
                _ => None,
            };
            if let Some(sg) = sign {
                return Ok(Value::Bool(if method.ends_with("Positive") || method.ends_with("positive") { sg > 0 } else { sg < 0 }));
            }
        }
        // Integer powers retain their width and never round through a float.
        // The transpiler converts the exponent to Rust's u32 as well.
        if method == "pow" && matches!(&obj,
            Value::Int(_) | Value::Uint(_) | Value::Uint8(_) | Value::Int8(_)
            | Value::Int16(_) | Value::Int32(_) | Value::Int64(_) | Value::Int128(_)
            | Value::Uint16(_) | Value::Uint32(_) | Value::Uint64(_) | Value::Uint128(_))
        {
            if args.len() != 1 {
                return Err(err("pow: expected one integer exponent", line));
            }
            let exponent = match &args[0] {
                Value::Int(n) => *n as u32,
                Value::Uint(n) => *n as u32,
                Value::Uint8(n) => *n as u32,
                Value::Int8(n) => *n as u32,
                Value::Int16(n) => *n as u32,
                Value::Int32(n) => *n as u32,
                Value::Int64(n) => *n as u32,
                Value::Int128(n) => *n as u32,
                Value::Uint16(n) => *n as u32,
                Value::Uint32(n) => *n,
                Value::Uint64(n) => *n as u32,
                Value::Uint128(n) => *n as u32,
                _ => return Err(err("pow: expected one integer exponent", line)),
            };
            let result = match obj {
                Value::Int(n) => n.checked_pow(exponent).map(Value::Int),
                Value::Uint(n) => n.checked_pow(exponent).map(Value::Uint),
                Value::Uint8(n) => n.checked_pow(exponent).map(Value::Uint8),
                Value::Int8(n) => n.checked_pow(exponent).map(Value::Int8),
                Value::Int16(n) => n.checked_pow(exponent).map(Value::Int16),
                Value::Int32(n) => n.checked_pow(exponent).map(Value::Int32),
                Value::Int64(n) => n.checked_pow(exponent).map(Value::Int64),
                Value::Int128(n) => n.checked_pow(exponent).map(Value::Int128),
                Value::Uint16(n) => n.checked_pow(exponent).map(Value::Uint16),
                Value::Uint32(n) => n.checked_pow(exponent).map(Value::Uint32),
                Value::Uint64(n) => n.checked_pow(exponent).map(Value::Uint64),
                Value::Uint128(n) => n.checked_pow(exponent).map(Value::Uint128),
                _ => unreachable!(),
            };
            return result.ok_or_else(|| err("pow: integer overflow", line));
        }
        // `ByteArray` method dispatch — the hot paths (len/first/last/push/slice/
        // getAt/index-API/contains) stay packed; anything else inflates to a
        // real `Array` and re-dispatches through the normal path below. See
        // `Value::ByteArray`'s doc comment for why this variant exists.
        if let Value::ByteArray(bytes) = &obj {
            if let Some(result) = self.call_bytearray_method(Rc::clone(bytes), method, &args, line)? {
                const MUTATING: &[&str] = &["push", "removeAt"];
                if MUTATING.contains(&method) {
                    out_self.replace(result.clone());
                }
                return Ok(result);
            }
            let inflated = Value::inflate_byte_array(bytes);
            return self.call_method(inflated, method, args, line, out_self);
        }
        // `IntArray`/`FloatArray` method dispatch — same packed-hot-path/inflate-
        // and-redispatch design as `ByteArray` just above (see its doc comment).
        if let Value::IntArray(ints) = &obj {
            if let Some(result) = self.call_intarray_method(Rc::clone(ints), method, &args, line)? {
                const MUTATING: &[&str] = &["push", "removeAt"];
                if MUTATING.contains(&method) {
                    out_self.replace(result.clone());
                }
                return Ok(result);
            }
            let inflated = Value::inflate_int_array(ints);
            return self.call_method(inflated, method, args, line, out_self);
        }
        if let Value::FloatArray(floats) = &obj {
            if let Some(result) = self.call_floatarray_method(Rc::clone(floats), method, &args, line)? {
                const MUTATING: &[&str] = &["push", "removeAt"];
                if MUTATING.contains(&method) {
                    out_self.replace(result.clone());
                }
                return Ok(result);
            }
            let inflated = Value::inflate_float_array(floats);
            return self.call_method(inflated, method, args, line, out_self);
        }
        // Screen built-in method dispatch.
        if let Value::Screen { width: _width, height: _height, frame, resized, keys, pixels, title: _title, .. } = &obj {
            match method {
                // screen.present(pixels_array) — write pixel buffer; advance frame counter.
                // In simulation mode: store the pixels for PPM output.
                "present" => {
                    let buf = match args.into_iter().next() {
                        Some(Value::Array(v)) => v.iter().map(|x| match x {
                            Value::Uint(n) => *n as u32,
                            Value::Int(n)  => *n as u32,
                            _ => 0u32,
                        }).collect::<Vec<u32>>(),
                        Some(Value::IntArray(v)) => v.iter().map(|&n| n as u32).collect::<Vec<u32>>(),
                        _ => vec![],
                    };
                    *pixels.borrow_mut() = buf;
                    *frame.borrow_mut() += 1;
                    *resized.borrow_mut() = false;
                    return Ok(Value::Void);
                }
                // screen.key("q") — check whether key was pressed this frame.
                "key" => {
                    let key = match args.into_iter().next() {
                        Some(Value::Str(s)) => s.to_string(),
                        _ => return Ok(Value::Bool(false)),
                    };
                    let pressed = keys.borrow().contains(&key);
                    return Ok(Value::Bool(pressed));
                }
                _ => return Err(err(format!("Screen has no method '{}'", method), line)),
            }
        }
        // Screen property access as method call (screen.dimension(), screen.resized(), etc.).
        // These are also handled in field-access — keep both paths consistent.

        // KernelHandle<T> method dispatch — .wait() and .done()
        if let Value::KernelHandle { result } = &obj {
            return match method {
                "wait" => Ok(*result.clone()),
                "done" => Ok(Value::Bool(true)),
                _ => Err(err(format!("no method '{}' on KernelHandle", method), line)),
            };
        }
        // Future<T> method dispatch — .value() and .wait() as method-call syntax.
        // These mirror the field-access forms `future.value` / `future.wait`.
        if let Value::Future(inner) = &obj {
            match method {
                "value" => {
                    if !self.task_context {
                        return Err(err("'value()' requires a task context: the calling function must be marked 'task'", line));
                    }
                    return rethrow_task_failure(*inner.clone());
                }
                "wait" => {
                    if !self.task_context {
                        return Err(err("'wait()' requires a task context: the calling function must be marked 'task'", line));
                    }
                    rethrow_task_failure(*inner.clone())?;
                    return Ok(Value::Nil);
                }
                "done" => {
                    // Non-blocking poll — always true in the interpreter (eager evaluation)
                    return Ok(Value::Bool(true));
                }
                "cancel" | "abort" => {
                    // Cancellation is not supported in the interpreter — no-op (the
                    // task already ran to completion eagerly by the time this is
                    // called, since `task:` bodies aren't truly concurrent here).
                    // `abort` is JoinHandle's real name for this same operation
                    // (`future.abort()` in examples/todo.br's cancellation demo) —
                    // was missing here entirely, unlike its `cancel` synonym.
                    return Ok(Value::Nil);
                }
                _ => {}
            }
        }

        // RustType method dispatch — `HashMap.new()`, `Vec.with_capacity(n)`, etc.
        if let Value::RustType { ref name } = obj {
            if name == "File" && method == "open" {
                let path = match args.first() {
                    Some(Value::Str(path)) => path.clone(),
                    Some(other) => {
                        return Err(err(
                            format!("File.open: expected Str, got {}", other.type_name()),
                            line,
                        ))
                    }
                    None => return Err(err("File.open: missing path", line)),
                };
                std::fs::File::open(&path)
                    .map_err(|e| Signal::Exception(Value::Str(e.to_string())))?;
                return Ok(make_object("File".to_string(), vec![
                    ("path".to_string(), Value::Str(path)),
                ]));
            }
            if name == "TcpListener" && method == "bind" {
                let addr = match args.first() { Some(Value::Str(a)) => a.clone(), _ => return Err(err("TcpListener.bind: expected an address string", line)) };
                let l = std::net::TcpListener::bind(&addr).map_err(|e| Signal::Exception(Value::Str(e.to_string())))?;
                let id = self.sockets.len() as u64 + 1;
                self.sockets.insert(id, Socket::Listener(l));
                return Ok(make_object("TcpListener".to_string(), vec![("id".to_string(), Value::Uint(id))]));
            }
            if name == "TcpStream" && method == "connect" {
                let addr = match args.first() { Some(Value::Str(a)) => a.clone(), _ => return Err(err("TcpStream.connect: expected an address string", line)) };
                let st = std::net::TcpStream::connect(&addr).map_err(|e| Signal::Exception(Value::Str(e.to_string())))?;
                return Ok(self.new_stream(st));
            }
            if name == "SystemTime" && method == "now" {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_err(|e| err(format!("SystemTime.now: {e}"), line))?
                    .as_nanos();
                return Ok(make_object("SystemTime".to_string(), vec![
                    ("unixNanos".to_string(), Value::Uint128(nanos)),
                ]));
            }
            if name == "Duration" {
                let unit: Option<u128> = match method {
                    "from_secs" | "fromSecs" => Some(1_000_000_000),
                    "from_millis" | "fromMillis" => Some(1_000_000),
                    "from_micros" | "fromMicros" => Some(1_000),
                    "from_nanos" | "fromNanos" => Some(1),
                    _ => None,
                };
                if let Some(unit) = unit {
                    let n = match args.first() {
                        Some(Value::Float64(f)) if method.ends_with("secs") || method.ends_with("Secs") => (*f * 1e9) as u128,
                        Some(v) => match match v {
                            Value::Int(i) | Value::Int64(i) => Some(*i as i128),
                            Value::Uint(u) | Value::Uint64(u) => Some(*u as i128),
                            Value::Int32(i) => Some(*i as i128),
                            Value::Uint32(u) => Some(*u as i128),
                            _ => None,
                        } {
                            Some(i) if i >= 0 => (i as u128) * unit,
                            _ => return Err(err(format!("Duration.{}: expected a non-negative integer", method), line)),
                        },
                        None => return Err(err(format!("Duration.{}: missing argument", method), line)),
                    };
                    return Ok(make_object("Duration".to_string(), vec![
                        ("nanos".to_string(), Value::Uint128(n)),
                    ]));
                }
            }
            // `new` → same as calling the constructor
            if method == "new" {
                return Self::construct_rust_type(name, args, line);
            }
            // Any other static method → produce an opaque Object result
            return Ok(make_object(name.clone(), vec![]));
        }

        // First check built-in methods for primitive types
        match &obj {
            Value::Str(_) => {
                if let Some(result) = self.call_str_method(&obj, method, &args, line)? {
                    return Ok(result);
                }
            }
            Value::Array(_) => {
                // pop/remove need special handling: they must set out_self to the
                // SHORTENED array AND return the extracted element (not the new array).
                if method == "pop" {
                    if let Value::Array(arr_rc) = obj {
                        let mut arr_owned = Value::rc_vec_into_owned(arr_rc);
                        if arr_owned.is_empty() {
                            // array.br declares `req T? pop(): native — nil if empty`,
                            // matching first()/last()'s Value::Nil-on-empty handling
                            // below — no element to remove, so out_self is left
                            // untouched (the array stays empty either way).
                            return Ok(Value::Nil);
                        }
                        let last = arr_owned.pop().unwrap();
                        *out_self = Some(Value::Array(arr_owned.into()));
                        return Ok(last);
                    }
                    unreachable!()
                }
                // `drain(a..<b)` removes that range and returns the removed elements, like
                // `Vec::drain` collected: same shape as `pop` (shortened receiver + a result).
                if method == "drain" {
                    if let Value::Array(arr_rc) = obj {
                        let (start, end) = match args.first() {
                            Some(Value::Range { start, end, inclusive }) =>
                                (*start, if *inclusive { *end + 1 } else { *end }),
                            _ => return Err(err("drain: expected a range (`arr.drain(0..<2)`)", line)),
                        };
                        let len = arr_rc.len() as i64;
                        if start < 0 || end < start || end > len {
                            return Err(err(format!("drain: range {}..{} out of bounds (len {})", start, end, len), line));
                        }
                        let mut arr_owned = Value::rc_vec_into_owned(arr_rc);
                        let removed: Vec<Value> = arr_owned.drain(start as usize..end as usize).collect();
                        *out_self = Some(Value::Array(arr_owned.into()));
                        return Ok(Value::Array(removed.into()));
                    }
                    unreachable!()
                }
                if method == "remove" {
                    if let Value::Array(arr_rc) = obj {
                        let mut arr_owned = Value::rc_vec_into_owned(arr_rc);
                        let idx_val = args.first().cloned().unwrap_or(Value::Int(0));
                        let idx = self.expect_int(idx_val, line)?;
                        let idx = if idx < 0 { arr_owned.len() as i64 + idx } else { idx };
                        let removed = if idx >= 0 && (idx as usize) < arr_owned.len() {
                            arr_owned.remove(idx as usize)
                        } else {
                            Value::Nil
                        };
                        *out_self = Some(Value::Array(arr_owned.into()));
                        return Ok(removed);
                    }
                    unreachable!()
                }
                // Methods recognized by call_array_method — safe to MOVE `obj` into it
                // rather than clone: since call_array_method always returns Some(_) for
                // these, we never fall through to the generic "no method" path below that
                // would otherwise need the original `obj`. Moving (instead of an Rc clone
                // that keeps this function's `obj` alive concurrently) lets the array's
                // Rc<Vec<Value>> reach a unique-owner refcount, so the mutation methods
                // (push, etc.) can rewrite the Vec in place instead of deep-cloning it.
                const KNOWN_ARRAY_METHODS: &[&str] = &[
                    "len", "length", "push", "contains", "first", "last", "reverse", "sort", "sortBy",
                    "map", "filter", "reduce", "join", "any", "all", "find", "indexOf", "flatMap", "flat",
                    "zip", "enumerate", "slice", "insert", "remove", "append", "extend", "count", "min", "max", "sum",
                    "isEmpty", "reversed", "sorted", "sortedBy", "take", "drop", "joined",
                    "firstIndex", "nextIndex", "removeAt", "getAt", "move", "removeIndices",
                    "dedup", "swap", "truncate", "fill", "retain", "fold", "shuffle", "clear",
                ];
                if KNOWN_ARRAY_METHODS.contains(&method) {
                    let result = match self.call_array_method(obj, method, args, line)? {
                        Some(result) => result,
                        None => return Err(err(format!("no method '{}' on Array", method), line)),
                    };
                    const MUTATING: &[&str] = &["push", "append", "extend", "insert", "sort", "sortBy", "reverse", "removeAt", "move", "removeIndices", "dedup", "swap", "truncate", "fill", "retain", "shuffle", "clear"];
                    if MUTATING.contains(&method) {
                        if let Value::Array(_) = &result {
                            *out_self = Some(result.clone());
                        }
                    }
                    return Ok(result);
                }
                if let Some(result) = self.call_array_method(obj.clone(), method, args.clone(), line)? {
                    // For mutating array methods, set out_self so the caller can write back.
                    const MUTATING: &[&str] = &["push", "append", "extend", "insert", "sort", "sortBy", "reverse", "removeAt", "move", "removeIndices", "dedup", "swap", "truncate", "fill", "retain", "shuffle", "clear"];
                    if MUTATING.contains(&method) {
                        if let Value::Array(_) = &result {
                            *out_self = Some(result.clone());
                        }
                    }
                    return Ok(result);
                }
            }
            Value::Dict(_) => {
                if let Some(result) = self.call_dict_method(&obj, method, &args, line)? {
                    const MUTATING: &[&str] = &["set", "put", "insert", "remove", "removeAt", "clear"];
                    if MUTATING.contains(&method) {
                        if let Value::Dict(_) = &result {
                            *out_self = Some(result.clone());
                        }
                    }
                    return Ok(result);
                }
            }
            Value::Set(_) => {
                if let Some(result) = self.call_set_method(obj.clone(), method, args.clone(), line)? {
                    const MUTATING: &[&str] = &["add", "insert", "remove", "removeAt", "clear"];
                    if MUTATING.contains(&method) {
                        if let Value::Set(_) = &result {
                            *out_self = Some(result.clone());
                        }
                    }
                    return Ok(result);
                }
            }
            Value::Float64(f) => {
                let result = match method {
                    "sqrt"  => Some(Value::Float64(f.sqrt())),
                    "cbrt"  => Some(Value::Float64(f.cbrt())),
                    "abs"   => Some(Value::Float64(f.abs())),
                    "floor" => Some(Value::Float64(f.floor())),
                    "ceil"  => Some(Value::Float64(f.ceil())),
                    "round" => Some(Value::Float64(f.round())),
                    "trunc" => Some(Value::Float64(f.trunc())),
                    "fract" => Some(Value::Float64(f.fract())),
                    "exp"   => Some(Value::Float64(f.exp())),
                    "exp2"  => Some(Value::Float64(f.exp2())),
                    "ln"    => Some(Value::Float64(f.ln())),
                    "log2"  => Some(Value::Float64(f.log2())),
                    "log10" => Some(Value::Float64(f.log10())),
                    "sin"   => Some(Value::Float64(f.sin())),
                    "cos"   => Some(Value::Float64(f.cos())),
                    "tan"   => Some(Value::Float64(f.tan())),
                    "asin"  => Some(Value::Float64(f.asin())),
                    "acos"  => Some(Value::Float64(f.acos())),
                    "atan"  => Some(Value::Float64(f.atan())),
                    "sinh"  => Some(Value::Float64(f.sinh())),
                    "cosh"  => Some(Value::Float64(f.cosh())),
                    "tanh"  => Some(Value::Float64(f.tanh())),
                    "sign" | "signum" => Some(Value::Float64(f.signum())),
                    "isNaN" | "is_nan" => Some(Value::Bool(f.is_nan())),
                    "isInfinite" | "is_infinite" => Some(Value::Bool(f.is_infinite())),
                    "isFinite" | "is_finite" => Some(Value::Bool(f.is_finite())),
                    "toInt" | "int" => Some(Value::Int(*f as i64)),
                    "min" | "max" => {
                        let o = match args.first() {
                            Some(Value::Float64(o)) => *o,
                            Some(Value::Int(n)) => *n as f64,
                            _ => return Err(err(format!("{}: argument must be a number", method), line)),
                        };
                        Some(Value::Float64(if method == "min" { f.min(o) } else { f.max(o) }))
                    }
                    "powi" => match args.first() {
                        Some(Value::Int(n)) => Some(Value::Float64(f.powi(*n as i32))),
                        _ => return Err(err("powi: argument must be an integer", line)),
                    },
                    "pow" | "powf" => {
                        let exp = args.first().cloned().unwrap_or(Value::Float64(1.0));
                        let e = match exp {
                            Value::Float64(e) => e,
                            Value::Int(n)   => n as f64,
                            _ => return Err(err("pow: argument must be a number", line)),
                        };
                        Some(Value::Float64(f.powf(e)))
                    }
                    "log" => {
                        let base = args.first().cloned().unwrap_or(Value::Float64(std::f64::consts::E));
                        let b = match base {
                            Value::Float64(b) => b,
                            Value::Int(n)   => n as f64,
                            _ => return Err(err("log: base must be a number", line)),
                        };
                        Some(Value::Float64(f.log(b)))
                    }
                    "atan2" => {
                        let other = args.first().cloned().unwrap_or(Value::Float64(0.0));
                        let o = match other {
                            Value::Float64(o) => o,
                            Value::Int(n)   => n as f64,
                            _ => return Err(err("atan2: argument must be a number", line)),
                        };
                        Some(Value::Float64(f.atan2(o)))
                    }
                    "clamp" => {
                        if args.len() < 2 { return Err(err("clamp: requires two arguments (min, max)", line)); }
                        let lo = match &args[0] { Value::Float64(v) => *v, Value::Int(n) => *n as f64, _ => return Err(err("clamp: min must be a number", line)) };
                        let hi = match &args[1] { Value::Float64(v) => *v, Value::Int(n) => *n as f64, _ => return Err(err("clamp: max must be a number", line)) };
                        Some(Value::Float64(f.clamp(lo, hi)))
                    }
                    _ => None,
                };
                if let Some(v) = result { return Ok(v); }
            }
            // Mirror of the Float64 block above, at f32 precision throughout —
            // Rust's f32 has the identical method surface to f64, so this is a
            // direct port, not new algorithm design (docs/float-width-types.md §8).
            Value::Float32(f) => {
                let result = match method {
                    "sqrt"  => Some(Value::Float32(f.sqrt())),
                    "cbrt"  => Some(Value::Float32(f.cbrt())),
                    "abs"   => Some(Value::Float32(f.abs())),
                    "floor" => Some(Value::Float32(f.floor())),
                    "ceil"  => Some(Value::Float32(f.ceil())),
                    "round" => Some(Value::Float32(f.round())),
                    "trunc" => Some(Value::Float32(f.trunc())),
                    "fract" => Some(Value::Float32(f.fract())),
                    "exp"   => Some(Value::Float32(f.exp())),
                    "exp2"  => Some(Value::Float32(f.exp2())),
                    "ln"    => Some(Value::Float32(f.ln())),
                    "log2"  => Some(Value::Float32(f.log2())),
                    "log10" => Some(Value::Float32(f.log10())),
                    "sin"   => Some(Value::Float32(f.sin())),
                    "cos"   => Some(Value::Float32(f.cos())),
                    "tan"   => Some(Value::Float32(f.tan())),
                    "asin"  => Some(Value::Float32(f.asin())),
                    "acos"  => Some(Value::Float32(f.acos())),
                    "atan"  => Some(Value::Float32(f.atan())),
                    "sinh"  => Some(Value::Float32(f.sinh())),
                    "cosh"  => Some(Value::Float32(f.cosh())),
                    "tanh"  => Some(Value::Float32(f.tanh())),
                    "sign" | "signum" => Some(Value::Float32(f.signum())),
                    "isNaN" | "is_nan" => Some(Value::Bool(f.is_nan())),
                    "isInfinite" | "is_infinite" => Some(Value::Bool(f.is_infinite())),
                    "isFinite" | "is_finite" => Some(Value::Bool(f.is_finite())),
                    "toInt" | "int" => Some(Value::Int(*f as i64)),
                    "min" | "max" => {
                        let o = match args.first() {
                            Some(Value::Float32(o)) => *o,
                            Some(Value::Float64(o)) => *o as f32,
                            Some(Value::Int(n)) => *n as f32,
                            _ => return Err(err(format!("{}: argument must be a number", method), line)),
                        };
                        Some(Value::Float32(if method == "min" { f.min(o) } else { f.max(o) }))
                    }
                    "powi" => match args.first() {
                        Some(Value::Int(n)) => Some(Value::Float32(f.powi(*n as i32))),
                        _ => return Err(err("powi: argument must be an integer", line)),
                    },
                    "pow" | "powf" => {
                        let exp = args.first().cloned().unwrap_or(Value::Float32(1.0));
                        let e = match exp {
                            Value::Float32(e) => e,
                            // A bare untyped literal argument (`v.x.pow(2.0)`) always
                            // defaults to `Value::Float64` regardless of the receiver's
                            // width — method-call arguments aren't coerced against any
                            // declared param type the way a real typed parameter is, so
                            // a genuinely `Value::Float32` receiver (now that struct/
                            // kernel-field construction correctly coerces to it — see
                            // CHANGELOG.md) must still accept a `Float64` exponent here.
                            Value::Float64(e) => e as f32,
                            Value::Int(n)   => n as f32,
                            _ => return Err(err("pow: argument must be a number", line)),
                        };
                        Some(Value::Float32(f.powf(e)))
                    }
                    "log" => {
                        let base = args.first().cloned().unwrap_or(Value::Float32(std::f32::consts::E));
                        let b = match base {
                            Value::Float32(b) => b,
                            Value::Float64(b) => b as f32,
                            Value::Int(n)   => n as f32,
                            _ => return Err(err("log: base must be a number", line)),
                        };
                        Some(Value::Float32(f.log(b)))
                    }
                    "atan2" => {
                        let other = args.first().cloned().unwrap_or(Value::Float32(0.0));
                        let o = match other {
                            Value::Float32(o) => o,
                            Value::Float64(o) => o as f32,
                            Value::Int(n)   => n as f32,
                            _ => return Err(err("atan2: argument must be a number", line)),
                        };
                        Some(Value::Float32(f.atan2(o)))
                    }
                    "clamp" => {
                        if args.len() < 2 { return Err(err("clamp: requires two arguments (min, max)", line)); }
                        let lo = match &args[0] { Value::Float32(v) => *v, Value::Float64(v) => *v as f32, Value::Int(n) => *n as f32, _ => return Err(err("clamp: min must be a number", line)) };
                        let hi = match &args[1] { Value::Float32(v) => *v, Value::Float64(v) => *v as f32, Value::Int(n) => *n as f32, _ => return Err(err("clamp: max must be a number", line)) };
                        Some(Value::Float32(f.clamp(lo, hi)))
                    }
                    _ => None,
                };
                if let Some(v) = result { return Ok(v); }
            }
            Value::Float16(f) => {
                let value = f.to_f32();
                let result = match method {
                    "sqrt" => Some(Value::Float16(half::f16::from_f32(value.sqrt()))),
                    "cbrt" => Some(Value::Float16(half::f16::from_f32(value.cbrt()))),
                    "abs" => Some(Value::Float16(half::f16::from_f32(value.abs()))),
                    "floor" => Some(Value::Float16(half::f16::from_f32(value.floor()))),
                    "ceil" => Some(Value::Float16(half::f16::from_f32(value.ceil()))),
                    "round" => Some(Value::Float16(half::f16::from_f32(value.round()))),
                    "trunc" => Some(Value::Float16(half::f16::from_f32(value.trunc()))),
                    "fract" => Some(Value::Float16(half::f16::from_f32(value.fract()))),
                    "exp" => Some(Value::Float16(half::f16::from_f32(value.exp()))),
                    "exp2" => Some(Value::Float16(half::f16::from_f32(value.exp2()))),
                    "ln" => Some(Value::Float16(half::f16::from_f32(value.ln()))),
                    "log2" => Some(Value::Float16(half::f16::from_f32(value.log2()))),
                    "log10" => Some(Value::Float16(half::f16::from_f32(value.log10()))),
                    "sin" => Some(Value::Float16(half::f16::from_f32(value.sin()))),
                    "cos" => Some(Value::Float16(half::f16::from_f32(value.cos()))),
                    "tan" => Some(Value::Float16(half::f16::from_f32(value.tan()))),
                    "asin" => Some(Value::Float16(half::f16::from_f32(value.asin()))),
                    "acos" => Some(Value::Float16(half::f16::from_f32(value.acos()))),
                    "atan" => Some(Value::Float16(half::f16::from_f32(value.atan()))),
                    "sinh" => Some(Value::Float16(half::f16::from_f32(value.sinh()))),
                    "cosh" => Some(Value::Float16(half::f16::from_f32(value.cosh()))),
                    "tanh" => Some(Value::Float16(half::f16::from_f32(value.tanh()))),
                    "sign" | "signum" => Some(Value::Float16(half::f16::from_f32(value.signum()))),
                    "pow" | "powf" => {
                        let exp = match args.first() {
                            Some(Value::Float16(e)) => e.to_f32(),
                            Some(Value::Float32(e)) => *e,
                            Some(Value::Float64(e)) => *e as f32,
                            Some(Value::Int(n)) => *n as f32,
                            _ => return Err(err("pow: argument must be a number", line)),
                        };
                        Some(Value::Float16(half::f16::from_f32(value.powf(exp))))
                    }
                    "log" => {
                        let base = match args.first() {
                            Some(Value::Float16(b)) => b.to_f32(),
                            Some(Value::Float32(b)) => *b,
                            Some(Value::Float64(b)) => *b as f32,
                            Some(Value::Int(n)) => *n as f32,
                            _ => return Err(err("log: base must be a number", line)),
                        };
                        Some(Value::Float16(half::f16::from_f32(value.log(base))))
                    }
                    "atan2" => {
                        let other = match args.first() {
                            Some(Value::Float16(o)) => o.to_f32(),
                            Some(Value::Float32(o)) => *o,
                            Some(Value::Float64(o)) => *o as f32,
                            Some(Value::Int(n)) => *n as f32,
                            _ => return Err(err("atan2: argument must be a number", line)),
                        };
                        Some(Value::Float16(half::f16::from_f32(value.atan2(other))))
                    }
                    "clamp" => {
                        if args.len() < 2 { return Err(err("clamp: requires two arguments (min, max)", line)); }
                        let number = |v: &Value| match v {
                            Value::Float16(n) => Some(n.to_f32()), Value::Float32(n) => Some(*n),
                            Value::Float64(n) => Some(*n as f32), Value::Int(n) => Some(*n as f32), _ => None,
                        };
                        let lo = number(&args[0]).ok_or_else(|| err("clamp: min must be a number", line))?;
                        let hi = number(&args[1]).ok_or_else(|| err("clamp: max must be a number", line))?;
                        Some(Value::Float16(half::f16::from_f32(value.clamp(lo, hi))))
                    }
                    "isNaN" | "is_nan" => Some(Value::Bool(f.is_nan())),
                    "isInfinite" | "is_infinite" => Some(Value::Bool(f.is_infinite())),
                    "isFinite" | "is_finite" => Some(Value::Bool(f.is_finite())),
                    "toInt" | "int" => Some(Value::Int(value as i64)),
                    _ => None,
                };
                if let Some(v) = result { return Ok(v); }
            }
            // `int` scalar methods the transpiler maps onto `isize`'s own (`abs`, `pow`, `min`,
            // `max`, `clamp`, `signum`), with the same overflow behaviour as the arithmetic
            // operators' debug-build panic: an error rather than a silent wrap.
            Value::Int(n) => {
                let int_arg = |i: usize| match args.get(i) {
                    Some(Value::Int(v)) => Ok(*v),
                    _ => Err(err(format!("{}: argument must be an integer", method), line)),
                };
                let result = match method {
                    "abs" => Some(n.checked_abs().ok_or_else(|| err("abs: integer overflow", line))?),
                    "pow" => {
                        let e = int_arg(0)?;
                        let e = u32::try_from(e).map_err(|_| err("pow: exponent must be between 0 and 2^32 - 1", line))?;
                        Some(n.checked_pow(e).ok_or_else(|| err("pow: integer overflow", line))?)
                    }
                    "min" => Some((*n).min(int_arg(0)?)),
                    "max" => Some((*n).max(int_arg(0)?)),
                    "clamp" => {
                        let (lo, hi) = (int_arg(0)?, int_arg(1)?);
                        if lo > hi { return Err(err("clamp: min must not be greater than max", line)); }
                        Some((*n).clamp(lo, hi))
                    }
                    "sign" | "signum" => Some(n.signum()),
                    _ => None,
                };
                if let Some(v) = result { return Ok(Value::Int(v)); }
            }
            Value::Channel { buf, is_sender, .. }
                if method == "send" => {
                    if !is_sender {
                        return Err(err("send called on a channel receiver", line));
                    }
                    let val = args.into_iter().next().unwrap_or(Value::Nil);
                    buf.borrow_mut().push_back(val);
                    return Ok(Value::Void);
                }
            // `receiver.recv()` — pop the oldest queued value, or `Nil` once drained.
            // Matches the documented `while let x = receiver.recv():` idiom (book.md's
            // "stop looping when the producer closes" shorthand): every sender in this
            // synchronous, single-threaded simulation has already run to completion
            // by the time a spawned `task:` consumer's recv loop starts (`task:`
            // bodies are evaluated eagerly, not truly concurrently — see
            // `Value::Future`'s doc), so the queue draining to empty is
            // indistinguishable from — and stands in for — a real closed channel.
            // This was previously entirely unimplemented (`send` had a dispatch arm,
            // `recv` never did), so every `receiver.recv()` call failed outright.
            Value::Channel { buf, is_sender, .. }
                if method == "recv" => {
                    if *is_sender {
                        return Err(err("recv called on a channel sender", line));
                    }
                    return Ok(buf.borrow_mut().pop_front().unwrap_or(Value::Nil));
                }
            _ => {}
        }

        // `.toString()` on a scalar or a string: its interpolated form (`"{x}"`), as
        // `to_string()` gives in generated Rust.
        if method == "toString" && args.is_empty()
            && matches!(&obj, Value::Str(_) | Value::Bool(_) | Value::Int(_) | Value::Uint(_)
                | Value::Float16(_) | Value::Float32(_) | Value::Float64(_))
        {
            return Ok(Value::Str(format!("{}", obj)));
        }

        // `.upgrade()` — weak reference upgrade: returns the object if still live, else Nil.
        // In the interpreter, weak references share the same runtime value as strong refs;
        // the "gone-nil-on-drop" behaviour requires a full ownership system.
        if method == "upgrade" && args.is_empty() {
            return match &obj {
                Value::Object(_) | Value::EnumVariant { .. } => Ok(obj),
                _ => Ok(Value::Nil),
            };
        }

        // `.clone()` — universal deep copy for all non-primitive types.
        if method == "clone" && args.is_empty() {
            return Ok(obj);
        }

        // std::sync::atomic::Atomic{Usize,Isize,U8,...,Bool} method dispatch.
        // The interpreter has no real threading, so these are modeled as a plain
        // single-field Object (see `construct_rust_type`, eval_expr.rs) holding the
        // current value; every fetch_*/load/store op below runs synchronously
        // against that one field. `Ordering` args (SeqCst, etc.) are accepted and
        // ignored — they're meaningless without real concurrent access.
        const ATOMIC_TYPES: &[&str] = &[
            "AtomicUsize", "AtomicIsize", "AtomicU8", "AtomicU16", "AtomicU32", "AtomicU64",
            "AtomicI8", "AtomicI16", "AtomicI32", "AtomicI64", "AtomicBool",
        ];
        if let Value::Object(inner_rc) = &obj {
            let type_name = inner_rc.borrow().type_name.clone();
            if ATOMIC_TYPES.contains(&type_name.as_str()) {
                let is_bool = type_name == "AtomicBool";
                match method {
                    "load" | "into_inner" | "get_mut" => {
                        let inner = inner_rc.borrow();
                        return Ok(inner.fields.iter().find(|(k, _)| k == "value")
                            .map(|(_, v)| v.clone()).unwrap_or(Value::Int(0)));
                    }
                    "store" => {
                        let new_val = args.into_iter().next().unwrap_or(Value::Int(0));
                        let mut inner = inner_rc.borrow_mut();
                        if let Some(f) = inner.fields.iter_mut().find(|(k, _)| k == "value") {
                            f.1 = new_val;
                        }
                        return Ok(Value::Void);
                    }
                    "fetch_add" | "fetch_sub" | "fetch_or" | "fetch_and" | "fetch_xor" | "swap" => {
                        let arg = args.into_iter().next().unwrap_or(Value::Int(0));
                        let mut inner = inner_rc.borrow_mut();
                        if let Some((_, cur)) = inner.fields.iter_mut().find(|(k, _)| k == "value") {
                            let old = cur.clone();
                            if is_bool {
                                let cur_b = matches!(cur, Value::Bool(true));
                                let arg_b = matches!(arg, Value::Bool(true));
                                *cur = Value::Bool(match method {
                                    "swap"      => arg_b,
                                    "fetch_or"  => cur_b || arg_b,
                                    "fetch_and" => cur_b && arg_b,
                                    "fetch_xor" => cur_b != arg_b,
                                    _ => cur_b,
                                });
                            } else {
                                let cur_i = self.expect_int(cur.clone(), line)?;
                                let arg_i = self.expect_int(arg, line)?;
                                *cur = Value::Int(match method {
                                    "fetch_add" => cur_i.wrapping_add(arg_i),
                                    "fetch_sub" => cur_i.wrapping_sub(arg_i),
                                    "fetch_or"  => cur_i | arg_i,
                                    "fetch_and" => cur_i & arg_i,
                                    "fetch_xor" => cur_i ^ arg_i,
                                    "swap"      => arg_i,
                                    _ => cur_i,
                                });
                            }
                            return Ok(old);
                        }
                        return Ok(Value::Int(0));
                    }
                    "compare_exchange" | "compare_exchange_weak" => {
                        let mut it = args.into_iter();
                        let expected = it.next().unwrap_or(Value::Int(0));
                        let new_val = it.next().unwrap_or(Value::Int(0));
                        let mut inner = inner_rc.borrow_mut();
                        if let Some((_, cur)) = inner.fields.iter_mut().find(|(k, _)| k == "value") {
                            let old = cur.clone();
                            return if Self::values_equal(cur, &expected) {
                                *cur = new_val;
                                Ok(Value::EnumVariant { type_name: "Result".into(), variant: "Ok".into(), fields: vec![old] })
                            } else {
                                Ok(Value::EnumVariant { type_name: "Result".into(), variant: "Err".into(), fields: vec![old] })
                            };
                        }
                        return Ok(Value::EnumVariant { type_name: "Result".into(), variant: "Err".into(), fields: vec![Value::Int(0)] });
                    }
                    _ => {}
                }
            }
        }

        // tokio::sync::Semaphore method dispatch — opaque in the interpreter (no real
        // concurrency to limit, so every permit is granted immediately). `acquire`/
        // `try_acquire` return `Nil`, matching the common `_ = semaphore.acquire()`
        // discard idiom; `available_permits` reports the semaphore as always-open.
        if let Value::Object(inner_rc) = &obj {
            if inner_rc.borrow().type_name == "Semaphore" {
                return match method {
                    "acquire" | "try_acquire" | "acquire_owned" | "try_acquire_owned" => Ok(Value::Nil),
                    "available_permits" => Ok(Value::Int(i64::MAX)),
                    "add_permits" | "close" | "forget_permits" => Ok(Value::Void),
                    "is_closed" => Ok(Value::Bool(false)),
                    _ => Err(err(format!("no method '{}' on Semaphore", method), line)),
                };
            }
        }

        // `Introspect` (v2, handle-based) — read-only/write-through structural reflection
        // for `as Introspect` types. Interpreter mirror of the transpiler's synthesized
        // `impl Introspect for X` (src/transpiler/emit_struct.rs,
        // `emit_introspect_struct_impl`/`emit_introspect_enum_impl`), but dynamically
        // typed: `introspect()` builds a real `IntrospectInfo`/`Field`/`Method` VALUE
        // (`Value::Object` — see `try_introspect_method`) rather than a Rust struct, and
        // the six reflection-handle methods below dispatch on the RECEIVER's runtime
        // `type_name` being `"Field"`/`"Method"` (`try_introspect_handle_call`) — there is
        // no compile-time "is this struct/enum type Introspect-conforming" check to gate
        // on the way the transpiler's `struct_fields`/`struct_protocols` tables allow;
        // both checked narrowly (exact method name, and — for `introspect` — the
        // receiver's own declared `protocols` containing `"Introspect"`) so a plain method
        // sharing one of these names on some unrelated type is unaffected.
        if method == "introspect" {
            if let Some(result) = self.try_introspect_method(&obj) {
                return result;
            }
        }
        const INTROSPECT_HANDLE_METHODS: &[&str] =
            &["get", "set", "request", "modify", "call"];
        if INTROSPECT_HANDLE_METHODS.contains(&method) {
            if let Some(result) = self.try_introspect_handle_call(&obj, method, &args, line) {
                return result;
            }
        }

        // Struct method dispatch
        match obj.clone() {
            Value::Object(inner_rc) => {
                let (type_name, fields) = {
                    let inner = inner_rc.borrow();
                    (inner.type_name.clone(), inner.fields.clone())
                };
                if type_name == "File" && method == "metadata" {
                    let path = fields
                        .iter()
                        .find_map(|(name, value)| {
                            if name == "path" {
                                if let Value::Str(path) = value {
                                    Some(path)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        })
                        .ok_or_else(|| err("invalid File value", line))?;
                    let metadata = std::fs::metadata(path)
                        .map_err(|e| Signal::Exception(Value::Str(e.to_string())))?;
                    return Ok(make_object("Metadata".to_string(), vec![
                        ("len".to_string(), Value::Uint64(metadata.len())),
                    ]));
                }
                if type_name == "TcpListener" || type_name == "TcpStream" {
                    if let Some(r) = self.socket_method(&type_name, &fields, method, &args, line) { return r; }
                }
                if type_name == "Metadata" && method == "len" {
                    return fields
                        .iter()
                        .find_map(|(name, value)| {
                            if name == "len" {
                                Some(value.clone())
                            } else {
                                None
                            }
                        })
                        .ok_or_else(|| err("invalid Metadata value", line));
                }
                if type_name == "SystemTime" && method == "durationSince" {
                    let current = fields.iter().find_map(|(name, value)| {
                        if name == "unixNanos" {
                            if let Value::Uint128(nanos) = value { Some(*nanos) } else { None }
                        } else { None }
                    }).ok_or_else(|| err("invalid SystemTime value", line))?;
                    let earlier = match args.first() {
                        Some(Value::RustType { name }) if name == "UNIX_EPOCH" => 0,
                        Some(Value::Object(value)) => {
                            let value = value.borrow();
                            if value.type_name != "SystemTime" {
                                return Err(err("durationSince expects a SystemTime", line));
                            }
                            value.fields.iter().find_map(|(name, value)| {
                                if name == "unixNanos" {
                                    if let Value::Uint128(nanos) = value { Some(*nanos) } else { None }
                                } else { None }
                            }).ok_or_else(|| err("invalid SystemTime value", line))?
                        }
                        _ => return Err(err("durationSince expects a SystemTime", line)),
                    };
                    let nanos = current.checked_sub(earlier)
                        .ok_or_else(|| err("the second SystemTime is later than the first", line))?;
                    return Ok(make_object("Duration".to_string(), vec![
                        ("nanos".to_string(), Value::Uint128(nanos)),
                    ]));
                }
                if type_name == "Duration" {
                    let div: Option<u128> = match method {
                        "asSecs" | "as_secs" => Some(1_000_000_000),
                        "asMillis" | "as_millis" => Some(1_000_000),
                        "asMicros" | "as_micros" => Some(1_000),
                        "asNanos" | "as_nanos" => Some(1),
                        _ => None,
                    };
                    if let Some(div) = div {
                        let nanos = fields.iter().find_map(|(name, value)| {
                            if name == "nanos" {
                                if let Value::Uint128(nanos) = value { Some(*nanos) } else { None }
                            } else { None }
                        }).ok_or_else(|| err("invalid Duration value", line))?;
                        let q = nanos / div;
                        return Ok(if div == 1_000_000_000 { Value::Uint64(q as u64) } else { Value::Uint128(q) });
                    }
                }
                let struct_val = self.global.borrow().get(&type_name);
                if let Some(Value::Struct { decl, captured }) = struct_val {
                    // Push type-param bindings inferred from this object's field values,
                    // plus any associated type definitions (e.g. `type Output = int`).
                    let pushed_type_params = !decl.type_params.is_empty() || !decl.assoc_type_defs.is_empty();
                    if pushed_type_params {
                        let mut bindings = if !decl.type_params.is_empty() {
                            Self::infer_struct_type_params(&decl, &fields)
                        } else {
                            HashMap::new()
                        };
                        for atd in &decl.assoc_type_defs {
                            bindings.insert(atd.name.clone(), atd.ty.clone());
                        }
                        self.type_param_stack.push(bindings);
                    }

                    let obj_clone = obj.clone();
                    let result = (|| -> Eval {
                        // Look in methods — use best-match overload resolution
                        if let Some(fn_decl) = Self::find_best_method(&decl.methods, method, &args).cloned() {
                            let fn_env = Env::child(Rc::clone(&captured));
                            fn_env.borrow_mut().define_mut("self", obj_clone.clone());
                            let result = self.call_fn(&fn_decl, Rc::clone(&fn_env), args, line, false)?;
                            *out_self = fn_env.borrow().get("self");
                            return Ok(result);
                        }
                        // Optionals are transparent here (`T?` is the value or nil): a Rust-style
                        // `Option::unwrap_or`/`unwrap`/`expect` on a present struct value yields the value itself.
                        if (method == "unwrap_or" || method == "unwrapOr" || method == "expect") && args.len() == 1 {
                            return Ok(obj_clone.clone());
                        }
                        if method == "unwrap" && args.is_empty() {
                            return Ok(obj_clone.clone());
                        }
                        if method.is_empty() {
                            Err(err(format!("'{}' is not callable — no anonymous `def ()` or `req ()` defined", type_name), line))
                        } else {
                            Err(err(format!("no method '{}' on type '{}'", method, type_name), line))
                        }
                    })();

                    if pushed_type_params {
                        self.type_param_stack.pop();
                    }
                    return result;
                }
                Err(err(format!("no method '{}' on type '{}'", method, type_name), line))
            }
            Value::EnumNamespace { name, variants, .. } => {
                if let Some(variant_val) = variants.get(method) {
                    // Constructor call with args: Enum.Variant(fields)
                    if args.is_empty() {
                        Ok(variant_val.clone())
                    } else {
                        match variant_val.clone() {
                            Value::EnumVariant { type_name, variant, .. } =>
                                Ok(Value::EnumVariant { type_name, variant, fields: args }),
                            other => Ok(other),
                        }
                    }
                } else {
                    Err(err(format!("enum '{}' has no variant '{}'", name, method), line))
                }
            }
            Value::EnumVariant { ref type_name, ref variant, ref fields } => {
                let ns = self.global.borrow().get(type_name);
                if let Some(Value::EnumNamespace { methods, captured, .. }) = ns {
                    let fn_decl = Self::find_best_method(&methods, method, &args).cloned();
                    if let Some(fn_decl) = fn_decl {
                        // Use the captured env from the enum's definition site, not self.global.
                        // This mirrors how struct methods work (Struct::captured) and allows
                        // enum methods to see module-level variables defined after the enum.
                        let fn_env = Env::child(captured);
                        fn_env.borrow_mut().define_mut("self", obj.clone());
                        let result = self.call_fn(&fn_decl, Rc::clone(&fn_env), args, line, false)?;
                        *out_self = fn_env.borrow().get("self");
                        return Ok(result);
                    }
                }
                if type_name == "Result" {
                    let payload = fields.first().cloned().unwrap_or(Value::Nil);
                    match method {
                        "isOk" | "is_ok" if args.is_empty() => return Ok(Value::Bool(variant == "Ok")),
                        "isErr" | "is_err" if args.is_empty() => return Ok(Value::Bool(variant == "Err")),
                        "ok" if args.is_empty() => return Ok(if variant == "Ok" { payload } else { Value::Nil }),
                        "err" if args.is_empty() => return Ok(if variant == "Err" { payload } else { Value::Nil }),
                        "unwrap" if args.is_empty() => {
                            return if variant == "Ok" {
                                Ok(payload)
                            } else {
                                Err(err(format!("called `Result::unwrap()` on an `Err` value: {}", payload), line))
                            };
                        }
                        "expect" if args.len() == 1 => {
                            return if variant == "Ok" {
                                Ok(payload)
                            } else {
                                Err(err(format!("{}: {}", args[0], payload), line))
                            };
                        }
                        "unwrap_or" | "unwrapOr" if args.len() == 1 => {
                            return Ok(if variant == "Ok" { payload } else { args.into_iter().next().unwrap() });
                        }
                        _ => {}
                    }
                } else if (method == "unwrap" && args.is_empty())
                    || ((method == "unwrap_or" || method == "unwrapOr" || method == "expect") && args.len() == 1)
                {
                    return Ok(obj);
                }
                Err(err(format!("method '{}' not found on enum variant", method), line))
            }
            Value::Tuple(ref elems) => {
                match method {
                    "length" | "count" if args.is_empty() => {
                        Ok(Value::Int(elems.len() as i64))
                    }
                    "isEmpty" if args.is_empty() => {
                        Ok(Value::Bool(elems.is_empty()))
                    }
                    "first" if args.is_empty() => {
                        elems.first().cloned().ok_or_else(|| {
                            err("'first()' called on empty tuple", line)
                        })
                    }
                    "last" if args.is_empty() => {
                        elems.last().cloned().ok_or_else(|| {
                            err("'last()' called on empty tuple", line)
                        })
                    }
                    "all" | "any" if args.len() == 1 => {
                        let is_all = method == "all";
                        let closure = args.into_iter().next().unwrap_or(Value::Nil);
                        let elems = elems.clone();
                        for item in elems {
                            let r = self.call_value(closure.clone(), vec![item], line, false)?;
                            let b = self.expect_bool(r, line)?;
                            if is_all && !b { return Ok(Value::Bool(false)); }
                            if !is_all && b  { return Ok(Value::Bool(true)); }
                        }
                        Ok(Value::Bool(is_all))
                    }
                    "map" if args.len() == 1 => {
                        // Apply the closure to each slot independently, returning a new tuple.
                        // Heterogeneous-safe: each element is passed individually.
                        let closure = args.into_iter().next().unwrap_or(Value::Nil);
                        let elems = elems.clone();
                        let mut result = Vec::with_capacity(elems.len());
                        for item in elems {
                            result.push(self.call_value(closure.clone(), vec![item], line, false)?);
                        }
                        Ok(Value::Tuple(result))
                    }
                    _ => Err(err(format!("no method '{}' on Tuple", method), line)),
                }
            }
            other => {
                Err(err(format!("no method '{}' on {}", method, other.type_name()), line))
            }
        }
    }

    /// `introspect()` interception for a struct/enum instance — see this trait's call site
    /// in `call_method` above. Returns `None` whenever `obj` isn't a struct/enum instance at
    /// all, or its type's declared `protocols` don't list `"Introspect"` — the caller falls
    /// through to ordinary method dispatch in that case.
    ///
    /// v2 design (handle-based, see `boring_introspect_trait_design` memo's "FINAL v2
    /// design"): builds a real `IntrospectInfo`/`Field`/`Method` VALUE (`Value::Object`,
    /// via the shared `make_object` helper) rather than a Rust struct. `get()`/`request()`/
    /// etc. (handled by `try_introspect_handle_call` below) exchange values through the
    /// built-in `FieldValue` enum, same variants as `boring build`'s (see `introspect_wrap`);
    /// arguments may also be plain values, which only the interpreter accepts.
    ///
    /// Each `Field`/`Method` object carries two hidden bookkeeping fields alongside the
    /// five/four documented ones — `__ownerType` (the struct/enum name, needed by the
    /// type-level `get()`/`call()` forms, which have no instance to derive it from) and
    /// `__kind` (`"instance"` or `"type"`, mirroring the transpiler's `FieldAccess`/
    /// `MethodAccess::Instance`/`Type` split) — read back by `try_introspect_handle_call`.
    /// These never leak into the documented API: `Field`/`Method` aren't themselves
    /// `Introspect`-conforming, so nothing ever reflects on *them*.
    ///
    /// Scope note, matching the transpiler exactly: enum variant fields have no `var`/`mut`
    /// mechanism in Boring at all (`VariantField` carries only a name/type, no mutability
    /// flag), so `isMutable`/`isRebindable` are always `false` for an enum field's `Field`
    /// entry — there is no Boring-source syntax that would grant either permission. Type-
    /// level members: an enum gets `type def`/`type req` methods only — there is
    /// no `EnumDecl::type_vars` at all (enums have no `type let`/`type var`, so an enum
    /// gets type-level *methods* only, never type-level fields). `type var` (mutable type-level fields) and
    /// `TypeMethodKind::Set` are excluded too, matching the transpiler's own deferred scope.
    fn try_introspect_method(&self, obj: &Value) -> Option<Eval> {
        use crate::ast::TypeMethodKind;
        let field_obj = |name: &str, is_pub: bool, is_instance: bool, is_mutable: bool,
                          is_rebindable: bool, owner_type: &str, kind: &str| -> Value {
            make_object("Field".to_string(), vec![
                ("name".to_string(), Value::Str(name.to_string())),
                ("isPublic".to_string(), Value::Bool(is_pub)),
                ("isInstance".to_string(), Value::Bool(is_instance)),
                ("isMutable".to_string(), Value::Bool(is_mutable)),
                ("isRebindable".to_string(), Value::Bool(is_rebindable)),
                ("__ownerType".to_string(), Value::Str(owner_type.to_string())),
                ("__kind".to_string(), Value::Str(kind.to_string())),
            ])
        };
        // `is_callable`/`method_kind` are the interpreter's mirror of the transpiler's
        // `introspect_method_is_callable`/`MethodKind` — much narrower here, since the
        // interpreter is dynamically typed and `call_fn` already handles variadic/
        // defaulted params and `throws` propagation generically (no `FieldValue`
        // marshaling boundary to hit). The only real exclusion is `task`/`stream`: a
        // genuinely different call shape (real cooperative scheduling / a collected
        // stream) that `request`/`modify` don't attempt, matching the transpiler's own
        // scope cut — deliberate PARITY between the two backends, not a technical
        // necessity on this dynamically-typed side (`call_fn` could technically run
        // either kind synchronously).
        let method_kind_value = |is_task: bool, is_stream: bool| -> Value {
            let variant = if is_task { "Task" } else if is_stream { "Stream" } else { "Plain" };
            Value::EnumVariant { type_name: "MethodKind".to_string(), variant: variant.to_string(), fields: vec![] }
        };
        let method_obj = |name: &str, is_pub: bool, is_instance: bool, is_mutable: bool,
                           is_task: bool, is_stream: bool, throws: bool,
                           owner_type: &str, kind: &str| -> Value {
            make_object("Method".to_string(), vec![
                ("name".to_string(), Value::Str(name.to_string())),
                ("isPublic".to_string(), Value::Bool(is_pub)),
                ("isInstance".to_string(), Value::Bool(is_instance)),
                ("isMutable".to_string(), Value::Bool(is_mutable)),
                ("isCallable".to_string(), Value::Bool(!is_task && !is_stream)),
                ("isThrowing".to_string(), Value::Bool(throws)),
                ("kind".to_string(), method_kind_value(is_task, is_stream)),
                ("__ownerType".to_string(), Value::Str(owner_type.to_string())),
                ("__kind".to_string(), Value::Str(kind.to_string())),
            ])
        };
        match obj {
            Value::Object(inner_rc) => {
                let (type_name, fields) = {
                    let inner = inner_rc.borrow();
                    (inner.type_name.clone(), inner.fields.clone())
                };
                let Some(Value::Struct { decl, .. }) = self.global.borrow().get(&type_name) else { return None; };
                if !decl.protocols.iter().any(|p| p == "Introspect") { return None; }
                let mut all_fields: Vec<Value> = fields.iter().map(|(name, _)| {
                    let fd = decl.fields.iter().find(|f| &f.name == name);
                    field_obj(name,
                        fd.map(|f| f.is_pub).unwrap_or(true),
                        true,
                        fd.map(|f| f.ty.grants_mut()).unwrap_or(false),
                        fd.map(|f| f.mutable).unwrap_or(false),
                        &type_name, "instance")
                }).collect();
                let mut all_methods: Vec<Value> = decl.methods.iter()
                    .filter(|m| !m.is_native)
                    .map(|m| method_obj(&m.name, m.is_pub, true, m.mutating, m.task, m.stream, m.throws, &type_name, "instance"))
                    .collect();
                // Type-level `type let` fields / `type def`/`type req` methods — struct
                // only, `type let` only (no `type var`), `Def`/`Req` only (no `Set`).
                // `TypeMethod` has no `stream` concept at all (only `task`).
                for tv in &decl.type_vars {
                    // `type var` is rebindable only when its type is a primitive/string
                    // (same round-trip rule as `boring build`'s `FieldValue` setter).
                    let rebindable = tv.mutable && tv.ty.as_ref().map(Self::introspect_prim_kind).is_some_and(|k| k.is_some());
                    all_fields.push(field_obj(&tv.name, tv.is_pub, false, false, rebindable, &type_name, "type"));
                }
                for tm in &decl.type_methods {
                    if matches!(tm.kind, TypeMethodKind::Set) { continue; }
                    all_methods.push(method_obj(&tm.name, tm.is_pub, false,
                        matches!(tm.kind, TypeMethodKind::Def), tm.task, false, tm.throws, &type_name, "type"));
                }
                // A struct has no variants of its own — treated as its own single,
                // permanent "variant", mirroring `emit_introspect_struct_impl`.
                Some(Ok(make_object("IntrospectInfo".to_string(), vec![
                    ("typeName".to_string(), Value::Str(type_name.clone())),
                    ("variantName".to_string(), Value::Str(type_name.clone())),
                    ("variantIndex".to_string(), Value::Int(0)),
                    ("fields".to_string(), Value::Array(Rc::new(all_fields))),
                    ("methods".to_string(), Value::Array(Rc::new(all_methods))),
                ])))
            }
            Value::EnumVariant { type_name, variant, .. } => {
                let Some(Value::EnumNamespace { protocols, methods, type_methods, .. }) = self.global.borrow().get(type_name) else { return None; };
                if !protocols.iter().any(|p| p == "Introspect") { return None; }
                // Only NAMED variant fields are exposed — same rule as
                // `emit_introspect_enum_impl` (no string to look an unnamed positional
                // field up by). `self.enums` (keyed by enum name) holds the declared
                // `EnumVariant`/`VariantField` list this needs.
                let decl_variant = self.enums.get(type_name)
                    .and_then(|d| d.variants.iter().find(|v| &v.name == variant));
                let variant_index = self.enums.get(type_name)
                    .and_then(|d| d.variants.iter().position(|v| &v.name == variant))
                    .unwrap_or(0);
                let field_objs: Vec<Value> = decl_variant
                    .map(|v| v.fields.iter().filter_map(|f| f.name.as_deref())
                        .map(|fname| field_obj(fname, true, true, false, false, type_name, "instance"))
                        .collect())
                    .unwrap_or_default();
                let mut method_objs: Vec<Value> = methods.iter().filter(|m| !m.is_native)
                    .map(|m| method_obj(&m.name, m.is_pub, true, m.mutating, m.task, m.stream, m.throws, type_name, "instance"))
                    .collect();
                // Type-level `type def`/`type req` methods (no `Set`) — same as a struct.
                // Enums have no `type let`/`type var`, so there are no type-level fields.
                for tm in type_methods.iter() {
                    if matches!(tm.kind, TypeMethodKind::Set) { continue; }
                    method_objs.push(method_obj(&tm.name, tm.is_pub, false,
                        matches!(tm.kind, TypeMethodKind::Def), tm.task, false, tm.throws, type_name, "type"));
                }
                Some(Ok(make_object("IntrospectInfo".to_string(), vec![
                    ("typeName".to_string(), Value::Str(type_name.clone())),
                    ("variantName".to_string(), Value::Str(variant.clone())),
                    ("variantIndex".to_string(), Value::Int(variant_index as i64)),
                    ("fields".to_string(), Value::Array(Rc::new(field_objs))),
                    ("methods".to_string(), Value::Array(Rc::new(method_objs))),
                ])))
            }
            _ => None,
        }
    }

    /// Intercepts the five reflection-handle method calls (`get`/`set` on a
    /// `Field`, `request`/`modify`/`call` on a `Method`) — dynamically-typed counterpart
    /// to the transpiler's `try_emit_introspect_handle_call` (emit_methods.rs). Returns
    /// `None` (decline, fall through to ordinary dispatch) whenever `obj` isn't a `Field`/
    /// `Method` value — `Field`/`Method` are never registered as a `Value::Struct`/
    /// `EnumNamespace` global the way a real Boring-declared type would be, so nothing
    /// else in the interpreter could handle these five names on such a receiver anyway.
    /// There is no `getMut` — dropped post-ship on both backends (see the design memo):
    /// never a real capability even under `boring build`, since a scalar field can't be
    /// `mut`-qualified in Boring at all, and every other field type fell back to an opaque
    /// handle Boring source couldn't consume anyway.
    ///
    /// Field/method resolution is fully dynamic here (re-derived from the `instance`
    /// argument's own runtime type on every call for `get`/`set`/`request`/`modify`)
    /// rather than trusting the `Field`/`Method` value's own hidden `__ownerType` bookkeeping
    /// for the instance-scoped forms — natural in a dynamically-typed runtime, and slightly
    /// more permissive than the transpiler's static downcast-or-throw (a `Field` handle
    /// obtained from one instance can validly be used against another same-shaped instance
    /// here without a "wrong instance type" error, since there is no static type to check
    /// against — only the field/method actually being present on the instance matters).
    /// The type-level forms (`get()`/`call()` with no instance) still need `__ownerType`,
    /// since there is no instance argument to derive a type from at all.
    fn try_introspect_handle_call(&mut self, obj: &Value, method: &str, args: &[Value], line: usize) -> Option<Eval> {
        let Value::Object(inner_rc) = obj else { return None; };
        let (recv_type, handle_fields) = {
            let inner = inner_rc.borrow();
            (inner.type_name.clone(), inner.fields.clone())
        };
        if recv_type != "Field" && recv_type != "Method" { return None; }
        let str_field = |name: &str| -> String {
            handle_fields.iter().find(|(n, _)| n == name)
                .and_then(|(_, v)| if let Value::Str(s) = v { Some(s.clone()) } else { None })
                .unwrap_or_default()
        };
        let bool_field = |name: &str| -> bool {
            handle_fields.iter().find(|(n, _)| n == name)
                .and_then(|(_, v)| if let Value::Bool(b) = v { Some(*b) } else { None })
                .unwrap_or(false)
        };
        let name = str_field("name");
        let owner_type = str_field("__ownerType");
        let is_instance = str_field("__kind") == "instance";
        Some(match (recv_type.as_str(), method, is_instance) {
            ("Field", "get", true)     => self.introspect_field_get(args, &name, line),
            ("Field", "get", false)    => self.introspect_type_field_get(&owner_type, &name, line),
            ("Field", "set", true)     => self.introspect_field_set(args, &name, bool_field("isRebindable"), line),
            ("Field", "set", false)    => self.introspect_type_field_set(&owner_type, &name, bool_field("isRebindable"), args, line),
            ("Method", "request", _)   => self.introspect_method_request(args, &name, line),
            ("Method", "modify", _)    => self.introspect_method_modify(args, &name, line),
            ("Method", "call", _)      => self.introspect_type_method_call(&owner_type, &name, args, line),
            _ => Err(err(format!("no method '{}' on {}", method, recv_type), line)),
        })
    }

    fn introspect_field_get(&self, args: &[Value], field_name: &str, line: usize) -> Eval {
        let instance = args.first().ok_or_else(|| err("get() requires an instance argument", line))?;
        match instance {
            Value::Object(inner_rc) => {
                let (type_name, value) = {
                    let inner = inner_rc.borrow();
                    (inner.type_name.clone(), inner.fields.iter().find(|(n, _)| n == field_name).map(|(_, v)| v.clone()))
                };
                let value = value.ok_or_else(|| err(format!("no field '{}' on instance", field_name), line))?;
                let ty = self.introspect_struct_field_ty(&type_name, field_name);
                Ok(self.introspect_wrap(value, ty.as_ref(), true))
            }
            Value::EnumVariant { type_name, variant, fields } => {
                let decl_variant = self.enums.get(type_name)
                    .and_then(|d| d.variants.iter().find(|v| &v.name == variant));
                let idx = decl_variant
                    .and_then(|v| v.fields.iter().position(|f| f.name.as_deref() == Some(field_name)));
                let value = idx.and_then(|i| fields.get(i).cloned())
                    .ok_or_else(|| introspect_throw(format!("field '{}' is not present on the current runtime variant", field_name)))?;
                // An enum variant's field never becomes `Nested` (same scope as `boring build`).
                let ty = decl_variant.and_then(|v| idx.map(|i| v.fields[i].ty.clone()));
                Ok(self.introspect_wrap(value, ty.as_ref(), false))
            }
            _ => Err(err("get() requires a struct/enum instance argument", line)),
        }
    }

    fn introspect_type_field_get(&self, owner_type: &str, field_name: &str, line: usize) -> Eval {
        let key = format!("{}::{}", owner_type, field_name);
        let value = self.type_var_store.get(&key).cloned()
            .ok_or_else(|| err(format!("no type-level field '{}' on '{}'", field_name, owner_type), line))?;
        let ty = match self.global.borrow().get(owner_type) {
            Some(Value::Struct { decl, .. }) => decl.type_vars.iter().find(|t| t.name == field_name).and_then(|t| t.ty.clone()),
            _ => None,
        };
        Ok(self.introspect_wrap(value, ty.as_ref(), true))
    }

    /// Declared type of field `field_name` of struct `type_name`, when both are known.
    fn introspect_struct_field_ty(&self, type_name: &str, field_name: &str) -> Option<Type> {
        match self.global.borrow().get(type_name) {
            Some(Value::Struct { decl, .. }) => decl.fields.iter().find(|f| f.name == field_name).map(|f| f.ty.clone()),
            _ => None,
        }
    }

    /// Wraps a reflected value in the `FieldValue` variant `boring build` gives it, chosen
    /// from the DECLARED type like the transpiler's `introspect_field_value_expr` (so an
    /// `int?` holding 3 is `Other("Some(3)")`, not `Int(3)`); from the value's own kind only
    /// when no type is written. `allow_nested` is true for a struct's field (instance or
    /// `type let`), the only place a type declaring `as Introspect` becomes
    /// `Nested`/`Actor`/`Guard`; everything else is `Other` with the value's Rust-`Debug` text.
    fn introspect_wrap(&self, value: Value, ty: Option<&Type>, allow_nested: bool) -> Value {
        let fv = |variant: &str, v: Value| Value::EnumVariant {
            type_name: "FieldValue".to_string(), variant: variant.to_string(), fields: vec![v],
        };
        let mut resolved = ty.map(|t| self.resolve_type(t));
        while let Some(Type::Mut(inner)) = resolved { resolved = Some(*inner); }
        let declared_kind = resolved.as_ref().map(Self::introspect_prim_kind);
        let (value_kind, payload) = match &value {
            Value::Int(n) | Value::Int64(n) => (Some("int"), Value::Int(*n)),
            Value::Uint(n) | Value::Uint64(n) => (Some("int"), Value::Int(*n as i64)),
            Value::Uint8(n) => (Some("int"), Value::Int(*n as i64)),
            Value::Int8(n) => (Some("int"), Value::Int(*n as i64)),
            Value::Int16(n) => (Some("int"), Value::Int(*n as i64)),
            Value::Int32(n) => (Some("int"), Value::Int(*n as i64)),
            Value::Uint16(n) => (Some("int"), Value::Int(*n as i64)),
            Value::Uint32(n) => (Some("int"), Value::Int(*n as i64)),
            Value::Int128(n) => (Some("int"), Value::Int(*n as i64)),
            Value::Uint128(n) => (Some("int"), Value::Int(*n as i64)),
            Value::Float32(f) => (Some("float"), Value::Float64(*f as f64)),
            Value::Float64(f) => (Some("float"), Value::Float64(*f)),
            Value::Bool(_) => (Some("bool"), value.clone()),
            Value::Str(_) => (Some("string"), value.clone()),
            _ => (None, Value::Nil),
        };
        let kind = match declared_kind {
            None => value_kind,                                   // no written type
            Some(k) if k == value_kind => k,
            Some(Some("float")) if value_kind == Some("int") => Some("float"),
            Some(_) => None,
        };
        match kind {
            Some("int") => return fv("Int", payload),
            Some("float") => return fv("Float", match payload { Value::Int(n) => Value::Float64(n as f64), p => p }),
            Some("bool") => return fv("Bool", payload),
            Some("string") => return fv("Str", payload),
            _ => {}
        }
        if allow_nested {
            let nested = match resolved.as_ref() {
                Some(Type::Named(n)) => Some(("Nested", n)),
                Some(Type::Qualified(inner, q)) => match (inner.as_ref(), q) {
                    (Type::Named(n), OwnerQual::Inline | OwnerQual::Owned | OwnerQual::Shared) => Some(("Nested", n)),
                    (Type::Named(n), OwnerQual::Actor | OwnerQual::ActorTask) => Some(("Actor", n)),
                    (Type::Named(n), OwnerQual::Guard | OwnerQual::GuardTask) => Some(("Guard", n)),
                    _ => None,
                },
                _ => None,
            };
            if let Some((variant, name)) = nested {
                let declares = match self.global.borrow().get(name) {
                    Some(Value::Struct { decl, .. }) => decl.protocols.iter().any(|p| p == "Introspect"),
                    Some(Value::EnumNamespace { protocols, .. }) => protocols.iter().any(|p| p == "Introspect"),
                    _ => false,
                };
                if declares && matches!(value, Value::Object(_) | Value::EnumVariant { .. }) {
                    return fv(variant, value);
                }
            }
        }
        fn debug_text(v: &Value, ty: Option<&Type>) -> String {
            match (v, ty) {
                (Value::Void, _) => "()".to_string(),
                (Value::Nil, Some(Type::Optional(_))) | (Value::Nil, None) => "None".to_string(),
                (v, Some(Type::Optional(inner))) => format!("Some({})", debug_text(v, Some(inner))),
                (v, _) => super::debug_repr(v),
            }
        }
        fv("Other", Value::Str(debug_text(&value, resolved.as_ref())))
    }

    /// The reverse: an argument written `FieldValue.Int(5)` gives its payload and its variant
    /// name; a plain value (the form `boring run` took before it had `FieldValue`) is kept.
    fn introspect_unwrap(value: Value) -> (Value, Option<String>) {
        match value {
            Value::EnumVariant { type_name, variant, mut fields } if type_name == "FieldValue" && fields.len() == 1 =>
                (fields.pop().unwrap(), Some(variant)),
            other => (other, None),
        }
    }

    /// Checks an unwrapped argument against the primitive kind of its declared type, with
    /// the transpiler's own message; a type that is not a primitive/string is not checked.
    fn introspect_check_kind(&self, ty: Option<&Type>, value: &Value, variant: Option<&str>, label: &str) -> Result<(), Signal> {
        let Some(kind) = ty.map(|t| self.resolve_type(t)).as_ref().and_then(Self::introspect_prim_kind) else { return Ok(()); };
        let value_ok = matches!((kind, value),
            ("int", Value::Int(_) | Value::Uint(_) | Value::Uint8(_) | Value::Int8(_) | Value::Int16(_) | Value::Int32(_)
                | Value::Int64(_) | Value::Int128(_) | Value::Uint16(_) | Value::Uint32(_) | Value::Uint64(_) | Value::Uint128(_))
            | ("float", Value::Float32(_) | Value::Float64(_))
            | ("bool", Value::Bool(_)) | ("string", Value::Str(_)));
        let variant_ok = match variant {
            None => true,
            Some(v) => matches!((kind, v), ("int", "Int") | ("float", "Float") | ("bool", "Bool") | ("string", "Str")),
        };
        if value_ok && variant_ok { return Ok(()); }
        let expected = match kind { "int" => "an integer", "float" => "a float", "bool" => "a bool", _ => "a string" };
        Err(introspect_throw(format!("wrong argument type for '{}': expected {}", label, expected)))
    }

    /// Unwraps the `[FieldValue]` arguments of `request`/`modify`/`call` and checks each
    /// against its parameter's declared type.
    fn introspect_call_args(&self, args: Vec<Value>, params: &[Param]) -> Result<Vec<Value>, Signal> {
        args.into_iter().enumerate().map(|(i, a)| {
            let (v, variant) = Self::introspect_unwrap(a);
            if let Some(p) = params.get(i) {
                self.introspect_check_kind(p.ty.as_ref(), &v, variant.as_deref(), &p.name)?;
            }
            Ok(v)
        }).collect()
    }

    fn introspect_field_set(&self, args: &[Value], field_name: &str, is_rebindable: bool, line: usize) -> Eval {
        if !is_rebindable {
            return Err(introspect_throw(format!("field '{}' is not rebindable", field_name)));
        }
        let instance = args.first().ok_or_else(|| err("set() requires an instance argument", line))?;
        let (value, variant) = Self::introspect_unwrap(args.get(1).cloned().unwrap_or(Value::Nil));
        match instance {
            Value::Object(inner_rc) => {
                let type_name = inner_rc.borrow().type_name.clone();
                let ty = self.introspect_struct_field_ty(&type_name, field_name);
                self.introspect_check_kind(ty.as_ref(), &value, variant.as_deref(), field_name)?;
                let mut inner = inner_rc.borrow_mut();
                match inner.fields.iter_mut().find(|(n, _)| n == field_name) {
                    Some(slot) => { slot.1 = value; Ok(Value::Void) }
                    None => Err(err(format!("no field '{}' on instance", field_name), line)),
                }
            }
            // Never reached today — `isRebindable` is always `false` for an enum field's
            // `Field` entry (see `try_introspect_method`'s doc comment), so this arm exists
            // only for a defensive, clear message if that ever changes.
            _ => Err(err("set() on an enum instance is not supported — enum variant data has no var/mut mechanism", line)),
        }
    }

    /// `Some(kind)` when `ty` is a primitive/string that round-trips through `FieldValue`
    /// ("int" | "float" | "bool" | "string"); mirrors the transpiler's `introspect_resolve_ty`.
    fn introspect_prim_kind(ty: &Type) -> Option<&'static str> {
        let mut ty = ty;
        while let Type::Mut(inner) = ty { ty = inner; }
        match ty {
            Type::Int | Type::Uint | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
            | Type::Uint8 | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128 => Some("int"),
            Type::Float32 | Type::Float64 => Some("float"),
            Type::Bool => Some("bool"),
            Type::Str => Some("string"),
            // `string` resolves to `Str'shared` (Rc<str>); a plain pointer qualifier doesn't
            // change how the leaf round-trips through `FieldValue`.
            Type::Qualified(inner, OwnerQual::Inline | OwnerQual::Owned | OwnerQual::Shared) =>
                Self::introspect_prim_kind(inner),
            Type::Named(n) => match n.as_str() {
                "int" | "uint" | "int8" | "int16" | "int32" | "int64" | "int128"
                | "uint8" | "uint16" | "uint32" | "uint64" | "uint128" | "byte" => Some("int"),
                "float" | "float32" | "float64" => Some("float"),
                "bool" => Some("bool"),
                "string" => Some("string"),
                _ => None,
            },
            _ => None,
        }
    }

    /// Type-level `Field.set(value)` for a `type var`. Like a direct `Type.x = v`, it goes
    /// through `type set x` when one is declared, else writes the store. Diagnostics mirror
    /// the instance-level `set`: `type let` → "not rebindable"; a value of the wrong
    /// primitive kind → "wrong argument type" (parity with `boring build`).
    fn introspect_type_field_set(&mut self, owner_type: &str, field_name: &str, is_rebindable: bool, args: &[Value], line: usize) -> Eval {
        if !is_rebindable {
            return Err(introspect_throw(format!("field '{}' is not rebindable", field_name)));
        }
        let (value, variant) = Self::introspect_unwrap(
            args.first().cloned().ok_or_else(|| err("set() requires a value argument", line))?);
        let found = self.global.borrow().get(owner_type);
        let Some(Value::Struct { decl, captured }) = found else {
            return Err(err(format!("unknown type '{}'", owner_type), line));
        };
        let Some(tv) = decl.type_vars.iter().find(|t| t.name == field_name) else {
            return Err(err(format!("no type-level field '{}' on '{}'", field_name, owner_type), line));
        };
        if !tv.mutable {
            return Err(introspect_throw(format!("field '{}' is not rebindable", field_name)));
        }
        self.introspect_check_kind(tv.ty.as_ref(), &value, variant.as_deref(), field_name)?;
        let setter = decl.type_methods.iter()
            .find(|m| m.kind == TypeMethodKind::Set && m.name == field_name).cloned();
        if let Some(setter) = setter {
            if !self.in_type_setter {
                self.in_type_setter = true;
                let r = self.call_type_method(owner_type, &setter, vec![value], captured, line).map(|_| Value::Void);
                self.in_type_setter = false;
                return r;
            }
        }
        self.type_var_store.insert(format!("{}::{}", owner_type, field_name), value);
        Ok(Value::Void)
    }

    fn introspect_method_request(&mut self, args: &[Value], method_name: &str, line: usize) -> Eval {
        let instance = args.first().cloned().ok_or_else(|| err("request() requires an instance argument", line))?;
        let call_args = Self::introspect_unpack_call_args(args.get(1));
        let (fn_decl, captured) = self.introspect_resolve_instance_method(&instance, method_name, line)?;
        Self::introspect_check_callable(&fn_decl, line)?;
        if fn_decl.mutating {
            return Err(introspect_throw(format!("method '{}' requires mutable access — use modify()", method_name)));
        }
        let call_args = self.introspect_call_args(call_args, &fn_decl.params)?;
        let fn_env = Env::child(captured);
        fn_env.borrow_mut().define_mut("self", instance);
        let result = self.call_fn(&fn_decl, fn_env, call_args, line, false)?;
        Ok(self.introspect_wrap(result, fn_decl.return_ty.as_ref(), false))
    }

    fn introspect_method_modify(&mut self, args: &[Value], method_name: &str, line: usize) -> Eval {
        let instance = args.first().cloned().ok_or_else(|| err("modify() requires an instance argument", line))?;
        let call_args = Self::introspect_unpack_call_args(args.get(1));
        let (fn_decl, captured) = self.introspect_resolve_instance_method(&instance, method_name, line)?;
        Self::introspect_check_callable(&fn_decl, line)?;
        let call_args = self.introspect_call_args(call_args, &fn_decl.params)?;
        let fn_env = Env::child(captured);
        fn_env.borrow_mut().define_mut("self", instance);
        let result = self.call_fn(&fn_decl, fn_env, call_args, line, false)?;
        Ok(self.introspect_wrap(result, fn_decl.return_ty.as_ref(), false))
    }

    /// `request`/`modify`/type-level `call()`'s shared "is this actually callable"
    /// gate — mirrors the transpiler's `Method.isCallable`/`MethodAccess`'s
    /// `Some`/`None` slot (see `emit_introspect_prelude`'s doc comment): `task`/`stream`
    /// methods are excluded, deliberately for PARITY with the transpiler backend (see
    /// `try_introspect_method`'s doc comment on `is_callable`/`method_kind`), not because
    /// `call_fn` itself couldn't run either kind of body here.
    fn introspect_check_callable(fn_decl: &FnDecl, line: usize) -> Result<(), Signal> {
        if fn_decl.task || fn_decl.stream {
            let _ = line;
            return Err(introspect_throw(format!(
                "method '{}' is not callable via reflection — task/stream methods cannot be invoked this way",
                fn_decl.name
            )));
        }
        Ok(())
    }

    fn introspect_type_method_call(&mut self, owner_type: &str, method_name: &str, args: &[Value], line: usize) -> Eval {
        let call_args = Self::introspect_unpack_call_args(args.first());
        let found = self.global.borrow().get(owner_type);
        let (type_methods, captured) = match found {
            Some(Value::Struct { decl, captured }) => (decl.type_methods.clone(), captured),
            Some(Value::EnumNamespace { type_methods, captured, .. }) => ((*type_methods).clone(), captured),
            _ => return Err(err(format!("unknown type '{}'", owner_type), line)),
        };
        let Some(tm) = type_methods.iter().find(|m| m.name == method_name).cloned() else {
            return Err(err(format!("no type method '{}' on '{}'", method_name, owner_type), line));
        };
        if tm.task {
            return Err(introspect_throw(format!(
                "method '{}' is not callable via reflection — task methods cannot be invoked this way",
                tm.name
            )));
        }
        let call_args = self.introspect_call_args(call_args, &tm.params)?;
        let result = self.call_type_method(owner_type, &tm, call_args, captured, line)?;
        Ok(self.introspect_wrap(result, tm.return_ty.as_ref(), false))
    }

    /// `request`/`modify`'s second argument and `call`'s first argument are each a Boring
    /// `[...]` array of call arguments — unwrap the `Value::Array`, or treat anything else
    /// (missing, wrong shape) as "no arguments" rather than erroring, matching the
    /// permissive style already used elsewhere in this file for optional trailing args.
    fn introspect_unpack_call_args(v: Option<&Value>) -> Vec<Value> {
        match v {
            Some(Value::Array(arr)) => (**arr).clone(),
            _ => Vec::new(),
        }
    }

    /// Resolves `method_name` against `instance`'s own runtime type (a struct `Value::Object`
    /// or an enum `Value::EnumVariant`) — shared by `introspect_method_request`/`_modify`.
    fn introspect_resolve_instance_method(&self, instance: &Value, method_name: &str, line: usize) -> Result<(FnDecl, EnvRef), Signal> {
        match instance {
            Value::Object(inner_rc) => {
                let type_name = inner_rc.borrow().type_name.clone();
                let Some(Value::Struct { decl, captured }) = self.global.borrow().get(&type_name) else {
                    return Err(err(format!("wrong instance type for method '{}'", method_name), line));
                };
                decl.methods.iter().find(|m| m.name == method_name).cloned()
                    .map(|fd| (fd, captured))
                    .ok_or_else(|| err(format!("no method '{}' on type '{}'", method_name, type_name), line))
            }
            Value::EnumVariant { type_name, .. } => {
                let Some(Value::EnumNamespace { methods, captured, .. }) = self.global.borrow().get(type_name) else {
                    return Err(err(format!("wrong instance type for method '{}'", method_name), line));
                };
                methods.iter().find(|m| m.name == method_name).cloned()
                    .map(|fd| (fd, captured))
                    .ok_or_else(|| err(format!("no method '{}' on enum '{}'", method_name, type_name), line))
            }
            _ => Err(err("request()/modify() require a struct/enum instance argument", line)),
        }
    }

    /// Find the best-matching overload in `methods` for the given `method_name` and `args`.
    /// When there is only one candidate with that name, return it directly.
    /// With multiple candidates, pick the one whose parameter types all match the runtime args.
    fn find_best_method<'a>(methods: &'a [FnDecl], method_name: &str, args: &[Value]) -> Option<&'a FnDecl> {
        let candidates: Vec<&FnDecl> = methods.iter().filter(|m| m.name == method_name).collect();
        if candidates.len() <= 1 {
            return candidates.into_iter().next();
        }
        // Multiple overloads — find best arity + type match
        for decl in &candidates {
            let min_args = decl.params.iter().filter(|p| p.default.is_none()).count();
            let max_args = decl.params.len();
            if args.len() < min_args || args.len() > max_args {
                continue;
            }
            let mut matched = true;
            let mut pos_idx = 0;
            for arg in args {
                let (val, param) = match arg {
                    Value::Labeled { label, value } => {
                        match decl.params.iter().find(|p| p.name == *label) {
                            Some(p) => (value.as_ref(), p),
                            None => { matched = false; break; }
                        }
                    }
                    other => {
                        while pos_idx < decl.params.len() && args.iter().any(|a| matches!(a, Value::Labeled { label, .. } if *label == decl.params[pos_idx].name)) {
                            pos_idx += 1;
                        }
                        if pos_idx >= decl.params.len() {
                            matched = false;
                            break;
                        }
                        let p = &decl.params[pos_idx];
                        pos_idx += 1;
                        (other, p)
                    }
                };
                if let Some(ty) = &param.ty {
                    if !Self::value_matches_type_static(val, ty) {
                        matched = false;
                        break;
                    }
                }
            }
            if matched {
                return Some(decl);
            }
        }
        // Fallback: candidate matching arity first
        candidates.iter().find(|d| {
            let min = d.params.iter().filter(|p| p.default.is_none()).count();
            let max = d.params.len();
            args.len() >= min && args.len() <= max
        }).copied().or_else(|| candidates.into_iter().next())
    }

    /// Simplified static type check for overload resolution (no self reference needed).
    fn value_matches_type_static(val: &Value, ty: &crate::ast::Type) -> bool {
        let val = match val {
            Value::Labeled { value, .. } => value.as_ref(),
            other => other,
        };
        use crate::ast::Type;
        match ty {
            Type::Int    => matches!(val, Value::Int(_)),
            Type::Uint   => matches!(val, Value::Uint(_)),
            Type::Uint8  => matches!(val, Value::Uint8(_)),
            Type::Int8   => matches!(val, Value::Int8(_)),
            Type::Int16  => matches!(val, Value::Int16(_)),
            Type::Int32  => matches!(val, Value::Int32(_)),
            Type::Int64  => matches!(val, Value::Int64(_)),
            Type::Int128 => matches!(val, Value::Int128(_)),
            Type::Uint16 => matches!(val, Value::Uint16(_)),
            Type::Uint32 => matches!(val, Value::Uint32(_)),
            Type::Uint64 => matches!(val, Value::Uint64(_)),
            Type::Uint128 => matches!(val, Value::Uint128(_)),
            Type::Float16  => matches!(val, Value::Float16(_)),
            Type::Float32  => matches!(val, Value::Float32(_)),
            Type::Float64  => matches!(val, Value::Float64(_)),
            Type::Str    => matches!(val, Value::Str(_)),
            Type::Bool   => matches!(val, Value::Bool(_)),
            Type::Qualified(inner, _) => Self::value_matches_type_static(val, inner),
            Type::Named(name) => match name.as_str() {
                "int"    => matches!(val, Value::Int(_)),
                "uint"   => matches!(val, Value::Uint(_)),
                "uint8"  => matches!(val, Value::Uint8(_)),
                "int8"   => matches!(val, Value::Int8(_)),
                "int16"  => matches!(val, Value::Int16(_)),
                "int32"  => matches!(val, Value::Int32(_)),
                "int64"  => matches!(val, Value::Int64(_)),
                "int128" => matches!(val, Value::Int128(_)),
                "uint16" => matches!(val, Value::Uint16(_)),
                "uint32" => matches!(val, Value::Uint32(_)),
                "uint64" => matches!(val, Value::Uint64(_)),
                "uint128" => matches!(val, Value::Uint128(_)),
                "float16" | "f16" => matches!(val, Value::Float16(_)),
                "float32" | "f32" => matches!(val, Value::Float32(_)),
                "float" | "float64" | "f64" => matches!(val, Value::Float64(_)),
                "bool"   => matches!(val, Value::Bool(_)),
                "string" => matches!(val, Value::Str(_)),
                _ => true, // Unknown named type — don't reject
            },
            Type::Optional(_) => true, // Accept any value for optional params
            Type::Array(_)    => matches!(val, Value::Array(_) | Value::ByteArray(_) | Value::IntArray(_) | Value::FloatArray(_)),
            Type::Dict(_, _)  => matches!(val, Value::Dict(_)),
            Type::Set(_)      => matches!(val, Value::Set(_)),
            _ => true,
        }
    }

    pub(crate) fn call_str_method(&mut self, obj: &Value, method: &str, args: &[Value], line: usize) -> Result<Option<Value>, Signal> {
        let s = match obj {
            Value::Str(s) => s.clone(),
            _ => unreachable!(),
        };
        match method {
            "len" => Ok(Some(Value::Int(s.chars().count() as i64))),
            "count" if args.is_empty() => Ok(Some(Value::Int(s.chars().count() as i64))),
            "contains" => {
                let sub = self.expect_str(args.first().cloned().unwrap_or(Value::Nil), line)?;
                Ok(Some(Value::Bool(s.contains(sub.as_str()))))
            }
            "startsWith" | "hasPrefix" => {
                let sub = self.expect_str(args.first().cloned().unwrap_or(Value::Nil), line)?;
                Ok(Some(Value::Bool(s.starts_with(sub.as_str()))))
            }
            "endsWith" | "hasSuffix" => {
                let sub = self.expect_str(args.first().cloned().unwrap_or(Value::Nil), line)?;
                Ok(Some(Value::Bool(s.ends_with(sub.as_str()))))
            }
            "split" => {
                let sep = self.expect_str(args.first().cloned().unwrap_or(Value::Nil), line)?;
                let parts: Vec<Value> = s.split(sep.as_str()).map(|p| Value::Str(p.to_string())).collect();
                Ok(Some(Value::Array(parts.into())))
            }
            "trim" => Ok(Some(Value::Str(s.trim().to_string()))),
            "trimStart" => Ok(Some(Value::Str(s.trim_start().to_string()))),
            "trimEnd"   => Ok(Some(Value::Str(s.trim_end().to_string()))),
            "as_bytes" | "asBytes" | "into_bytes" | "intoBytes" => Ok(Some(Value::ByteArray(Rc::new(s.as_bytes().to_vec())))),
            "asRef" | "as_ref" => Ok(Some(Value::Str(s.to_string()))),
            "upper" | "toUpper" | "toUpperCase" | "uppercased" | "to_upper" => Ok(Some(Value::Str(s.to_uppercase()))),
            "lower" | "toLower" | "toLowerCase" | "lowercased" | "to_lower" => Ok(Some(Value::Str(s.to_lowercase()))),
            "replace" | "replaceAll" => {
                let from = self.expect_str(args.first().cloned().unwrap_or(Value::Nil), line)?;
                let to = self.expect_str(args.get(1).cloned().unwrap_or(Value::Nil), line)?;
                Ok(Some(Value::Str(s.replace(from.as_str(), to.as_str()))))
            }
            "chars" => {
                let chars: Vec<Value> = s.chars().map(|c| Value::Str(c.to_string())).collect();
                Ok(Some(Value::Array(chars.into())))
            }
            "lines" => {
                let lines: Vec<Value> = s.lines().map(|l| Value::Str(l.to_string())).collect();
                Ok(Some(Value::Array(lines.into())))
            }
            "slice" => {
                let char_count = s.chars().count();
                let start_i = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let start = if start_i < 0 {
                    (char_count as i64 + start_i).max(0) as usize
                } else {
                    (start_i as usize).min(char_count)
                };
                let end = match args.get(1).cloned() {
                    Some(v) => {
                        let end_i = self.expect_int(v, line)?;
                        if end_i < 0 {
                            (char_count as i64 + end_i).max(0) as usize
                        } else {
                            (end_i as usize).min(char_count)
                        }
                    }
                    None => char_count,
                };
                let result: String = s.chars().skip(start).take(end.saturating_sub(start)).collect();
                Ok(Some(Value::Str(result)))
            }
            "repeat" => {
                let n = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let n = (n.max(0)) as usize;
                check_alloc_count(n, line)?;
                Ok(Some(Value::Str(s.repeat(n))))
            }
            "parseInt" => {
                match s.trim().parse::<i64>() {
                    Ok(n) => Ok(Some(Value::Int(n))),
                    Err(_) => Ok(Some(Value::Nil)),
                }
            }
            "parseFloat" => {
                match s.trim().parse::<f64>() {
                    Ok(f) => Ok(Some(Value::Float64(f))),
                    Err(_) => Ok(Some(Value::Nil)),
                }
            }
            "parseFloat32" => {
                match s.trim().parse::<f32>() {
                    Ok(f) => Ok(Some(Value::Float32(f))),
                    Err(_) => Ok(Some(Value::Nil)),
                }
            }
            "parseFloat16" => {
                match s.trim().parse::<f32>() {
                    Ok(f) => Ok(Some(Value::Float16(half::f16::from_f32(f)))),
                    Err(_) => Ok(Some(Value::Nil)),
                }
            }
            "indexOf" => {
                let sub = self.expect_str(args.first().cloned().unwrap_or(Value::Nil), line)?;
                // Offsets are in Unicode scalar values (same unit as `length`/`slice`/`s[i]`),
                // not UTF-8 bytes.
                match s.find(sub.as_str()) {
                    Some(i) => Ok(Some(Value::Int(s[..i].chars().count() as i64))),
                    None => Ok(Some(Value::Nil)),
                }
            }
            "isEmpty" => Ok(Some(Value::Bool(s.is_empty()))),
            "graphemes" => {
                let parts: Vec<Value> = unicode_segmentation::UnicodeSegmentation::graphemes(s.as_str(), true)
                    .map(|g| Value::Str(g.to_string())).collect();
                Ok(Some(Value::Array(parts.into())))
            }
            "graphemeSlice" => {
                let n = unicode_segmentation::UnicodeSegmentation::graphemes(s.as_str(), true).count();
                let from = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let to = self.expect_int(args.get(1).cloned().unwrap_or(Value::Int(n as i64)), line)?;
                // Out-of-range bounds clamp to [0, graphemeCount]; an inverted range is "".
                let from = from.clamp(0, n as i64) as usize;
                let to = to.clamp(0, n as i64) as usize;
                let result: String = unicode_segmentation::UnicodeSegmentation::graphemes(s.as_str(), true)
                    .skip(from).take(to.saturating_sub(from)).collect();
                Ok(Some(Value::Str(result)))
            }
            _ => Ok(None),
        }
    }

    pub(crate) fn call_array_method(&mut self, obj: Value, method: &str, args: Vec<Value>, line: usize) -> Result<Option<Value>, Signal> {
        let arr = match obj {
            Value::Array(a) => a,
            _ => unreachable!(),
        };
        match method {
            "collect" if args.is_empty() => Ok(Some(Value::Array(arr))),
            "len" | "length" => Ok(Some(Value::Int(arr.len() as i64))),
            "clear" if args.is_empty() => Ok(Some(Value::Array(Vec::new().into()))),
            "push" => {
                let mut new_arr = Value::rc_vec_into_owned(arr);
                new_arr.push(args.into_iter().next().unwrap_or(Value::Nil));
                Ok(Some(Value::Array(new_arr.into())))
            }
            "contains" => {
                let target = args.into_iter().next().unwrap_or(Value::Nil);
                Ok(Some(Value::Bool(arr.contains(&target))))
            }
            "first" => Ok(Some(arr.first().cloned().unwrap_or(Value::Nil))),
            "last" => Ok(Some(arr.last().cloned().unwrap_or(Value::Nil))),
            "reverse" => {
                let mut new_arr = Value::rc_vec_into_owned(arr);
                new_arr.reverse();
                Ok(Some(Value::Array(new_arr.into())))
            }
            "sort" => {
                let mut new_arr = Value::rc_vec_into_owned(arr);
                new_arr.sort_by(|a, b| {
                    match (a, b) {
                        (Value::Int(x), Value::Int(y)) => x.cmp(y),
                        (Value::Float16(x), Value::Float16(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float64(x), Value::Float64(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float32(x), Value::Float32(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Str(x), Value::Str(y)) => x.cmp(y),
                        _ => eval_expr::numeric_order(a, b).unwrap_or(std::cmp::Ordering::Equal),
                    }
                });
                Ok(Some(Value::Array(new_arr.into())))
            }
            "sortBy" => {
                // sortBy (elem): key_expr  — sort by a key extractor closure (ascending).
                // Negate the key for descending: sortBy (e): -e.score
                let closure = args.into_iter().next().unwrap_or(Value::Nil);
                let arr = Value::rc_vec_into_owned(arr);
                let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(arr.len());
                for item in arr {
                    let key = self.call_value(closure.clone(), vec![item.clone()], line, false)?;
                    keyed.push((key, item));
                }
                keyed.sort_by(|(ka, _), (kb, _)| {
                    match (ka, kb) {
                        (Value::Int(a), Value::Int(b))     => a.cmp(b),
                        (Value::Float16(a), Value::Float16(b)) => a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float64(a), Value::Float64(b)) => a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float32(a), Value::Float32(b)) => a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Int(a), Value::Float64(b))   => (*a as f64).partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float64(a), Value::Int(b))   => a.partial_cmp(&(*b as f64)).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Int(a), Value::Float32(b))   => (*a as f32).partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float32(a), Value::Int(b))   => a.partial_cmp(&(*b as f32)).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Str(a), Value::Str(b))     => a.cmp(b),
                        _                                   => std::cmp::Ordering::Equal,
                    }
                });
                let sorted: Vec<Value> = keyed.into_iter().map(|(_, v)| v).collect();
                Ok(Some(Value::Array(sorted.into())))
            }
            "map" => {
                let closure = args.into_iter().next().unwrap_or(Value::Nil);
                let mut result = Vec::new();
                for item in Value::rc_vec_into_owned(arr) {
                    let r = self.call_value(closure.clone(), vec![item], line, false)?;
                    result.push(r);
                }
                Ok(Some(Value::Array(result.into())))
            }
            "filter" => {
                let closure = args.into_iter().next().unwrap_or(Value::Nil);
                let mut result = Vec::new();
                for item in Value::rc_vec_into_owned(arr) {
                    let r = self.call_value(closure.clone(), vec![item.clone()], line, false)?;
                    let b = self.expect_bool(r, line)?;
                    if b { result.push(item); }
                }
                Ok(Some(Value::Array(result.into())))
            }
            // In-place mutators (the caller writes the returned array back): same semantics as
            // the `Vec` methods the transpiler maps them to.
            "dedup" if args.is_empty() => {
                let mut new_arr = Value::rc_vec_into_owned(arr);
                new_arr.dedup();
                Ok(Some(Value::Array(new_arr.into())))
            }
            "swap" => {
                if args.len() != 2 { return Err(err("swap: expected two indices", line)); }
                let len = arr.len() as i64;
                let i = self.expect_int(args[0].clone(), line)?;
                let j = self.expect_int(args[1].clone(), line)?;
                for k in [i, j] {
                    if k < 0 || k >= len {
                        return Err(err(format!("swap: index {k} out of range for array of length {len}"), line));
                    }
                }
                let mut new_arr = Value::rc_vec_into_owned(arr);
                new_arr.swap(i as usize, j as usize);
                Ok(Some(Value::Array(new_arr.into())))
            }
            // In-place Fisher-Yates shuffle, on the same generator `boring build` emits:
            // xorshift64 seeded from the OS entropy behind `RandomState` (no dependency).
            // The order differs on every call, in both modes.
            "shuffle" => {
                if !args.is_empty() { return Err(err("shuffle: takes no argument", line)); }
                use std::hash::{BuildHasher, Hasher};
                let mut state = std::collections::hash_map::RandomState::new().build_hasher().finish() | 1;
                let mut new_arr = Value::rc_vec_into_owned(arr);
                for i in (1..new_arr.len()).rev() {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    new_arr.swap(i, (state % (i as u64 + 1)) as usize);
                }
                Ok(Some(Value::Array(new_arr.into())))
            }
            "truncate" => {
                let n = self.expect_int(args.into_iter().next().unwrap_or(Value::Nil), line)?;
                if n < 0 { return Err(err("truncate: length must not be negative", line)); }
                let mut new_arr = Value::rc_vec_into_owned(arr);
                new_arr.truncate(n as usize);
                Ok(Some(Value::Array(new_arr.into())))
            }
            "fill" => {
                if args.len() != 1 { return Err(err("fill: expected one value", line)); }
                let v = args.into_iter().next().unwrap();
                let n = arr.len();
                drop(arr);
                Ok(Some(Value::Array(vec![v; n].into())))
            }
            "retain" => {
                let closure = args.into_iter().next().unwrap_or(Value::Nil);
                let mut result = Vec::new();
                for item in Value::rc_vec_into_owned(arr) {
                    let r = self.call_value(closure.clone(), vec![item.clone()], line, false)?;
                    if self.expect_bool(r, line)? { result.push(item); }
                }
                Ok(Some(Value::Array(result.into())))
            }
            "reduce" | "fold" => {
                // reduce(init, closure) — initial value first, closure second
                let init = args.first().cloned().unwrap_or(Value::Nil);
                let closure = args.get(1).cloned().unwrap_or(Value::Nil);
                let mut acc = init;
                for item in Value::rc_vec_into_owned(arr) {
                    acc = self.call_value(closure.clone(), vec![acc, item], line, false)?;
                }
                Ok(Some(acc))
            }
            "join" => {
                let sep = match args.first() {
                    Some(Value::Str(s)) => s.clone(),
                    _ => String::new(),
                };
                let parts: Vec<String> = arr.iter().map(|v| format!("{}", v)).collect();
                Ok(Some(Value::Str(parts.join(&sep))))
            }
            "any" => {
                let closure = args.into_iter().next().unwrap_or(Value::Nil);
                for item in Value::rc_vec_into_owned(arr) {
                    let r = self.call_value(closure.clone(), vec![item], line, false)?;
                    if self.expect_bool(r, line)? { return Ok(Some(Value::Bool(true))); }
                }
                Ok(Some(Value::Bool(false)))
            }
            "all" => {
                let closure = args.into_iter().next().unwrap_or(Value::Nil);
                for item in Value::rc_vec_into_owned(arr) {
                    let r = self.call_value(closure.clone(), vec![item], line, false)?;
                    if !self.expect_bool(r, line)? { return Ok(Some(Value::Bool(false))); }
                }
                Ok(Some(Value::Bool(true)))
            }
            "find" => {
                let closure = args.into_iter().next().unwrap_or(Value::Nil);
                for item in Value::rc_vec_into_owned(arr) {
                    let r = self.call_value(closure.clone(), vec![item.clone()], line, false)?;
                    if self.expect_bool(r, line)? { return Ok(Some(item)); }
                }
                Ok(Some(Value::Nil))
            }
            "indexOf" => {
                let target = args.into_iter().next().unwrap_or(Value::Nil);
                // `indexOf((t): pred)` — a closure/predicate argument (same shorthand
                // `.find()` above accepts) finds by predicate, not by equality: a
                // `Value::Closure`/`Fn`/`NativeFn` never equals a `Task`/etc. element via
                // `==`, so the equality branch below would silently always return `Nil`
                // for this call shape (confirmed via examples/todo.br's `complete_task`,
                // which always threw "not found" before this fix).
                if matches!(target, Value::Closure { .. } | Value::Fn { .. } | Value::NativeFn { .. } | Value::OverloadedFn { .. }) {
                    for (i, item) in Value::rc_vec_into_owned(arr).into_iter().enumerate() {
                        let r = self.call_value(target.clone(), vec![item], line, false)?;
                        if self.expect_bool(r, line)? { return Ok(Some(Value::Int(i as i64))); }
                    }
                    return Ok(Some(Value::Nil));
                }
                for (i, item) in arr.iter().enumerate() {
                    if item == &target { return Ok(Some(Value::Int(i as i64))); }
                }
                Ok(Some(Value::Nil))
            }
            "flatMap" => {
                let closure = args.into_iter().next().unwrap_or(Value::Nil);
                let mut result = Vec::new();
                for item in Value::rc_vec_into_owned(arr) {
                    let r = self.call_value(closure.clone(), vec![item], line, false)?;
                    match r {
                        Value::Array(inner) => result.extend(Value::rc_vec_into_owned(inner)),
                        other => match Value::as_value_vec(&other) {
                            Some(inner) => result.extend(inner),
                            None => result.push(other),
                        },
                    }
                }
                Ok(Some(Value::Array(result.into())))
            }
            "flat" => {
                let mut result = Vec::new();
                for item in Value::rc_vec_into_owned(arr) {
                    match item {
                        Value::Array(inner) => result.extend(Value::rc_vec_into_owned(inner)),
                        other => match Value::as_value_vec(&other) {
                            Some(inner) => result.extend(inner),
                            None => result.push(other),
                        },
                    }
                }
                Ok(Some(Value::Array(result.into())))
            }
            "zip" => {
                let other = args.into_iter().next().and_then(|v| Value::as_value_vec(&v)).unwrap_or_default();
                let result: Vec<Value> = Value::rc_vec_into_owned(arr).into_iter().zip(other)
                    .map(|(a, b)| Value::Tuple(vec![a, b]))
                    .collect();
                Ok(Some(Value::Array(result.into())))
            }
            "enumerate" => {
                let result: Vec<Value> = Value::rc_vec_into_owned(arr).into_iter().enumerate()
                    .map(|(i, v)| Value::Tuple(vec![Value::Int(i as i64), v]))
                    .collect();
                Ok(Some(Value::Array(result.into())))
            }
            "slice" => {
                let len = arr.len();
                let start_i = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let start = if start_i < 0 {
                    (len as i64 + start_i).max(0) as usize
                } else {
                    (start_i as usize).min(len)
                };
                let end = match args.get(1).cloned() {
                    Some(v) => {
                        let end_i = self.expect_int(v, line)?;
                        if end_i < 0 {
                            (len as i64 + end_i).max(0) as usize
                        } else {
                            (end_i as usize).min(len)
                        }
                    }
                    None => len,
                };
                Ok(Some(Value::Array(arr[start..end.max(start)].to_vec().into())))
            }
            "insert" => {
                let idx_i = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let val = args.get(1).cloned().unwrap_or(Value::Nil);
                let mut new_arr = Value::rc_vec_into_owned(arr);
                let idx = if idx_i < 0 {
                    (new_arr.len() as i64 + idx_i).max(0) as usize
                } else {
                    (idx_i as usize).min(new_arr.len())
                };
                new_arr.insert(idx, val);
                Ok(Some(Value::Array(new_arr.into())))
            }
            "remove" => {
                let idx = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let mut new_arr = Value::rc_vec_into_owned(arr);
                let idx = if idx < 0 { new_arr.len() as i64 + idx } else { idx };
                if idx >= 0 && (idx as usize) < new_arr.len() {
                    new_arr.remove(idx as usize);
                }
                Ok(Some(Value::Array(new_arr.into())))
            }
            // `move(from, to)`: `to` is the element's final index. Both indices are validated
            // before anything changes; equal indices are a no-op.
            "move" => {
                let from = self.expect_int(args.first().cloned().unwrap_or(Value::Nil), line)?;
                let to = self.expect_int(args.get(1).cloned().unwrap_or(Value::Nil), line)?;
                let len = arr.len() as i64;
                if from < 0 || from >= len || to < 0 || to >= len {
                    return Err(err(format!("move: indices {from} -> {to} out of range for array of length {len}"), line));
                }
                let mut new_arr = Value::rc_vec_into_owned(arr);
                if from != to {
                    let item = new_arr.remove(from as usize);
                    new_arr.insert(to as usize, item);
                }
                Ok(Some(Value::Array(new_arr.into())))
            }
            // `removeIndices(indices)`: unique, strictly ascending indices into the
            // pre-mutation array, removed atomically.
            "removeIndices" => {
                let idxs: Rc<Vec<Value>> = match args.into_iter().next() {
                    Some(Value::Array(a)) => a,
                    Some(other) => match Value::as_value_vec(&other) {
                        Some(v) => Rc::new(v),
                        None => return Err(err("removeIndices: expected an array of indices".to_string(), line)),
                    },
                    None => return Err(err("removeIndices: expected an array of indices".to_string(), line)),
                };
                let len = arr.len() as i64;
                let mut prev = -1i64;
                let mut drop = Vec::with_capacity(idxs.len());
                for v in idxs.iter() {
                    let i = self.expect_int(v.clone(), line)?;
                    if i < 0 || i >= len {
                        return Err(err(format!("removeIndices: index {i} out of range for array of length {len}"), line));
                    }
                    if i <= prev {
                        return Err(err("removeIndices: indices must be unique and strictly ascending".to_string(), line));
                    }
                    prev = i;
                    drop.push(i as usize);
                }
                let mut next_drop = drop.iter().peekable();
                let kept: Vec<Value> = Value::rc_vec_into_owned(arr).into_iter().enumerate()
                    .filter(|(i, _)| if next_drop.peek() == Some(&i) { next_drop.next(); false } else { true })
                    .map(|(_, v)| v)
                    .collect();
                Ok(Some(Value::Array(kept.into())))
            }
            "append" => {
                let other = args.into_iter().next().and_then(|v| Value::as_value_vec(&v)).unwrap_or_default();
                let mut new_arr = Value::rc_vec_into_owned(arr);
                new_arr.extend(other);
                Ok(Some(Value::Array(new_arr.into())))
            }
            // `extend(iterable)`: like the transpiler's `Vec::extend` — accepts an array,
            // a set, or a range (not just an array like `append`).
            "extend" => {
                let other: Vec<Value> = match args.into_iter().next() {
                    Some(v @ (Value::Array(_) | Value::ByteArray(_) | Value::IntArray(_) | Value::FloatArray(_))) =>
                        Value::as_value_vec(&v).unwrap_or_default(),
                    Some(Value::Set(items)) => items,
                    Some(Value::Range { start, end, inclusive }) => {
                        let end = if inclusive { end.saturating_add(1) } else { end };
                        (start..end).map(Value::Int).collect()
                    }
                    Some(other) => return Err(err(format!("extend: expected an array, set or range, got {}", other.type_name()), line)),
                    None => vec![],
                };
                let mut new_arr = Value::rc_vec_into_owned(arr);
                new_arr.extend(other);
                Ok(Some(Value::Array(new_arr.into())))
            }
            "count" => {
                match args.into_iter().next() {
                    Some(closure @ (Value::Closure { .. } | Value::Fn { .. } | Value::NativeFn { .. })) => {
                        let mut n = 0i64;
                        for item in Value::rc_vec_into_owned(arr) {
                            let r = self.call_value(closure.clone(), vec![item], line, false)?;
                            if self.expect_bool(r, line)? { n += 1; }
                        }
                        Ok(Some(Value::Int(n)))
                    }
                    _ => Ok(Some(Value::Int(arr.len() as i64))),
                }
            }
            "min" => {
                let result = arr.iter().min_by(|a, b| match (a, b) {
                    (Value::Int(x), Value::Int(y)) => x.cmp(y),
                    (Value::Float16(x), Value::Float16(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                    (Value::Float64(x), Value::Float64(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                    (Value::Float32(x), Value::Float32(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                    _ => super::eval_expr::numeric_order(a, b).unwrap_or(std::cmp::Ordering::Equal),
                }).cloned().unwrap_or(Value::Nil);
                Ok(Some(result))
            }
            "max" => {
                let result = arr.iter().max_by(|a, b| match (a, b) {
                    (Value::Int(x), Value::Int(y)) => x.cmp(y),
                    (Value::Float16(x), Value::Float16(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                    (Value::Float64(x), Value::Float64(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                    (Value::Float32(x), Value::Float32(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                    _ => super::eval_expr::numeric_order(a, b).unwrap_or(std::cmp::Ordering::Equal),
                }).cloned().unwrap_or(Value::Nil);
                Ok(Some(result))
            }
            "sum" => {
                // Sized integers (`[uint]`, `[int32]`, ...) sum in their own width.
                if !matches!(arr.first(), Some(Value::Int(_)) | None) {
                    if let Some(total) = super::eval_expr::sum_integers(&arr) {
                        return Ok(Some(total));
                    }
                }
                let mut int_sum = 0i64;
                let mut float_sum = 0.0f64;
                let mut float32_sum = 0.0f32;
                let mut float16_sum = half::f16::ZERO;
                let mut has_float = false;
                let mut has_float32 = false;
                let mut has_float16 = false;
                for item in arr.iter() {
                    match item {
                        Value::Int(n) => int_sum += n,
                        Value::Float64(f) => { float_sum += f; has_float = true; }
                        Value::Float32(f) => { float32_sum += f; has_float32 = true; }
                        Value::Float16(f) => { float16_sum += *f; has_float16 = true; }
                        _ => {}
                    }
                }
                if has_float16 {
                    Ok(Some(Value::Float16(float16_sum + half::f16::from_f32(int_sum as f32))))
                } else if has_float32 {
                    Ok(Some(Value::Float32(int_sum as f32 + float32_sum)))
                } else if has_float {
                    Ok(Some(Value::Float64(int_sum as f64 + float_sum)))
                } else {
                    Ok(Some(Value::Int(int_sum)))
                }
            }
            "isEmpty" => Ok(Some(Value::Bool(arr.is_empty()))),
            "reversed" => {
                let mut new_arr = Value::rc_vec_into_owned(arr);
                new_arr.reverse();
                Ok(Some(Value::Array(new_arr.into())))
            }
            "sorted" => {
                let mut new_arr = Value::rc_vec_into_owned(arr);
                new_arr.sort_by(|a, b| match (a, b) {
                    (Value::Int(x), Value::Int(y)) => x.cmp(y),
                    (Value::Float16(x), Value::Float16(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                    (Value::Float64(x), Value::Float64(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                    (Value::Float32(x), Value::Float32(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                    (Value::Str(x), Value::Str(y)) => x.cmp(y),
                    _ => std::cmp::Ordering::Equal,
                });
                Ok(Some(Value::Array(new_arr.into())))
            }
            "sortedBy" => {
                let closure = args.into_iter().next().unwrap_or(Value::Nil);
                let new_arr = Value::rc_vec_into_owned(arr);
                let mut sort_err: Option<Signal> = None;
                // Pre-pass approach: map each element to a sort key, then sort by key
                // index. `sort_by` takes an `Fn`, not `FnMut`, so it can't call back
                // into `self.call_value` (which needs `&mut self`) directly — hence
                // the two-phase map-then-sort-by-key below, rather than a single
                // `sort_by` comparator closure.
                let keys: Vec<Value> = {
                    let mut ks = Vec::new();
                    for item in &new_arr {
                        match self.call_value(closure.clone(), vec![item.clone()], line, false) {
                            Ok(k) => ks.push(k),
                            Err(e) => { sort_err = Some(e); break; }
                        }
                    }
                    ks
                };
                if let Some(e) = sort_err { return Err(e); }
                let mut indices: Vec<usize> = (0..new_arr.len()).collect();
                indices.sort_by(|&i, &j| {
                    match (&keys[i], &keys[j]) {
                        (Value::Int(x), Value::Int(y)) => x.cmp(y),
                        (Value::Float16(x), Value::Float16(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float64(x), Value::Float64(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Float32(x), Value::Float32(y)) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
                        (Value::Str(x), Value::Str(y)) => x.cmp(y),
                        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
                        _ => std::cmp::Ordering::Equal,
                    }
                });
                let sorted: Vec<Value> = indices.into_iter().map(|i| new_arr[i].clone()).collect();
                Ok(Some(Value::Array(sorted.into())))
            }
            "take" => {
                let n = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let n = (n.max(0)) as usize;
                Ok(Some(Value::Array(Value::rc_vec_into_owned(arr).into_iter().take(n).collect::<Vec<_>>().into())))
            }
            "drop" => {
                let n = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let n = (n.max(0)) as usize;
                Ok(Some(Value::Array(Value::rc_vec_into_owned(arr).into_iter().skip(n).collect::<Vec<_>>().into())))
            }
            "joined" => {
                let sep = match args.first() {
                    Some(Value::Str(s)) => s.clone(),
                    _ => String::new(),
                };
                let parts: Vec<String> = arr.iter().map(|v| format!("{}", v)).collect();
                Ok(Some(Value::Str(parts.join(&sep))))
            }
            // ── Index API ──────────────────────────────────────────────────────────
            "firstIndex" => {
                if arr.is_empty() {
                    Ok(Some(Value::Nil))
                } else {
                    Ok(Some(Value::Index(IndexValue::Array(0))))
                }
            }
            "nextIndex" => {
                match args.into_iter().next().unwrap_or(Value::Nil) {
                    Value::Index(IndexValue::Array(pos)) => {
                        let next = pos + 1;
                        if next < arr.len() {
                            Ok(Some(Value::Index(IndexValue::Array(next))))
                        } else {
                            Ok(Some(Value::Nil))
                        }
                    }
                    _ => Err(err("nextIndex: expected an ArrayIndex value", line)),
                }
            }
            "removeAt" => {
                match args.into_iter().next().unwrap_or(Value::Nil) {
                    Value::Index(IndexValue::Array(pos)) => {
                        if pos >= arr.len() {
                            return Err(err(format!("removeAt: index {} out of bounds (len {})", pos, arr.len()), line));
                        }
                        let mut new_arr = Value::rc_vec_into_owned(arr);
                        new_arr.remove(pos);
                        Ok(Some(Value::Array(new_arr.into())))
                    }
                    _ => Err(err("removeAt: expected an ArrayIndex value", line)),
                }
            }
            "getAt" => {
                match args.into_iter().next().unwrap_or(Value::Nil) {
                    Value::Index(IndexValue::Array(pos)) => {
                        arr.get(pos).cloned()
                            .map(Some)
                            .ok_or_else(|| err(format!("getAt: index {} out of bounds (len {})", pos, arr.len()), line))
                    }
                    _ => Err(err("getAt: expected an ArrayIndex value", line)),
                }
            }
            _ => Ok(None),
        }
    }

    /// `ByteArray`-native fast paths — the operations a binary-format parser
    /// actually uses in a tight loop over a large buffer. Returning `Ok(None)`
    /// tells the caller (`call_method`) to inflate to a real `Array` and
    /// re-dispatch, so every array method still works correctly on a
    /// `ByteArray`, just without the packed-memory win for the rarer ones.
    pub(crate) fn call_bytearray_method(&mut self, bytes: Rc<Vec<u8>>, method: &str, args: &[Value], line: usize) -> Result<Option<Value>, Signal> {
        match method {
            "len" | "length" | "count" if args.is_empty() => Ok(Some(Value::Int(bytes.len() as i64))),
            "isEmpty" => Ok(Some(Value::Bool(bytes.is_empty()))),
            "first" => Ok(Some(bytes.first().map(|&b| Value::Uint8(b)).unwrap_or(Value::Nil))),
            "last" => Ok(Some(bytes.last().map(|&b| Value::Uint8(b)).unwrap_or(Value::Nil))),
            "contains" => match args.first() {
                Some(Value::Uint8(n)) => Ok(Some(Value::Bool(bytes.contains(n)))),
                _ => Ok(None), // not a byte — let the inflate fallback compare it generically
            },
            "push" => match args.first() {
                Some(Value::Uint8(n)) => {
                    let mut new_arr = Value::rc_bytes_into_owned(bytes);
                    new_arr.push(*n);
                    Ok(Some(Value::ByteArray(Rc::new(new_arr))))
                }
                // Pushing a non-byte onto a `[uint8]` array degrades it to a plain
                // `Array` — same permissiveness `call_array_method`'s own `push`
                // already has (no element-type check there either).
                _ => Ok(None),
            },
            "slice" => {
                let len = bytes.len();
                let resolve = |v: i64| -> usize {
                    if v < 0 { (len as i64 + v).max(0) as usize } else { (v as usize).min(len) }
                };
                let start = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let start = resolve(start);
                let end = match args.get(1).cloned() {
                    Some(v) => resolve(self.expect_int(v, line)?),
                    None => len,
                };
                Ok(Some(Value::ByteArray(Rc::new(bytes[start..end.max(start)].to_vec()))))
            }
            "firstIndex" => {
                if bytes.is_empty() {
                    Ok(Some(Value::Nil))
                } else {
                    Ok(Some(Value::Index(IndexValue::Array(0))))
                }
            }
            "nextIndex" => match args.first().cloned().unwrap_or(Value::Nil) {
                Value::Index(IndexValue::Array(pos)) => {
                    let next = pos + 1;
                    if next < bytes.len() {
                        Ok(Some(Value::Index(IndexValue::Array(next))))
                    } else {
                        Ok(Some(Value::Nil))
                    }
                }
                _ => Err(err("nextIndex: expected an ArrayIndex value", line)),
            },
            "getAt" => match args.first().cloned().unwrap_or(Value::Nil) {
                Value::Index(IndexValue::Array(pos)) => {
                    bytes.get(pos).map(|&b| Some(Value::Uint8(b)))
                        .ok_or_else(|| err(format!("getAt: index {} out of bounds (len {})", pos, bytes.len()), line))
                }
                _ => Err(err("getAt: expected an ArrayIndex value", line)),
            },
            "removeAt" => match args.first().cloned().unwrap_or(Value::Nil) {
                Value::Index(IndexValue::Array(pos)) => {
                    if pos >= bytes.len() {
                        return Err(err(format!("removeAt: index {} out of bounds (len {})", pos, bytes.len()), line));
                    }
                    let mut new_arr = Value::rc_bytes_into_owned(bytes);
                    new_arr.remove(pos);
                    Ok(Some(Value::ByteArray(Rc::new(new_arr))))
                }
                _ => Err(err("removeAt: expected an ArrayIndex value", line)),
            },
            _ => Ok(None),
        }
    }

    /// `IntArray`-native fast paths — `call_bytearray_method`'s counterpart for
    /// `[int]`. See its doc comment for the inflate-and-redispatch fallback.
    pub(crate) fn call_intarray_method(&mut self, ints: Rc<Vec<i64>>, method: &str, args: &[Value], line: usize) -> Result<Option<Value>, Signal> {
        match method {
            "len" | "length" | "count" if args.is_empty() => Ok(Some(Value::Int(ints.len() as i64))),
            "isEmpty" => Ok(Some(Value::Bool(ints.is_empty()))),
            "first" => Ok(Some(ints.first().map(|&n| Value::Int(n)).unwrap_or(Value::Nil))),
            "last" => Ok(Some(ints.last().map(|&n| Value::Int(n)).unwrap_or(Value::Nil))),
            "contains" => match args.first() {
                Some(Value::Int(n)) => Ok(Some(Value::Bool(ints.contains(n)))),
                _ => Ok(None),
            },
            "push" => match args.first() {
                Some(Value::Int(n)) => {
                    let mut new_arr = Value::rc_ints_into_owned(ints);
                    new_arr.push(*n);
                    Ok(Some(Value::IntArray(Rc::new(new_arr))))
                }
                _ => Ok(None),
            },
            "slice" => {
                let len = ints.len();
                let resolve = |v: i64| -> usize {
                    if v < 0 { (len as i64 + v).max(0) as usize } else { (v as usize).min(len) }
                };
                let start = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let start = resolve(start);
                let end = match args.get(1).cloned() {
                    Some(v) => resolve(self.expect_int(v, line)?),
                    None => len,
                };
                Ok(Some(Value::IntArray(Rc::new(ints[start..end.max(start)].to_vec()))))
            }
            "firstIndex" => {
                if ints.is_empty() { Ok(Some(Value::Nil)) } else { Ok(Some(Value::Index(IndexValue::Array(0)))) }
            }
            "nextIndex" => match args.first().cloned().unwrap_or(Value::Nil) {
                Value::Index(IndexValue::Array(pos)) => {
                    let next = pos + 1;
                    if next < ints.len() { Ok(Some(Value::Index(IndexValue::Array(next)))) } else { Ok(Some(Value::Nil)) }
                }
                _ => Err(err("nextIndex: expected an ArrayIndex value", line)),
            },
            "getAt" => match args.first().cloned().unwrap_or(Value::Nil) {
                Value::Index(IndexValue::Array(pos)) => {
                    ints.get(pos).map(|&n| Some(Value::Int(n)))
                        .ok_or_else(|| err(format!("getAt: index {} out of bounds (len {})", pos, ints.len()), line))
                }
                _ => Err(err("getAt: expected an ArrayIndex value", line)),
            },
            "removeAt" => match args.first().cloned().unwrap_or(Value::Nil) {
                Value::Index(IndexValue::Array(pos)) => {
                    if pos >= ints.len() {
                        return Err(err(format!("removeAt: index {} out of bounds (len {})", pos, ints.len()), line));
                    }
                    let mut new_arr = Value::rc_ints_into_owned(ints);
                    new_arr.remove(pos);
                    Ok(Some(Value::IntArray(Rc::new(new_arr))))
                }
                _ => Err(err("removeAt: expected an ArrayIndex value", line)),
            },
            _ => Ok(None),
        }
    }

    /// `FloatArray`-native fast paths — `call_bytearray_method`'s counterpart for
    /// `[float]`. See its doc comment for the inflate-and-redispatch fallback.
    pub(crate) fn call_floatarray_method(&mut self, floats: Rc<Vec<f64>>, method: &str, args: &[Value], line: usize) -> Result<Option<Value>, Signal> {
        match method {
            "len" | "length" | "count" if args.is_empty() => Ok(Some(Value::Int(floats.len() as i64))),
            "isEmpty" => Ok(Some(Value::Bool(floats.is_empty()))),
            "first" => Ok(Some(floats.first().map(|&f| Value::Float64(f)).unwrap_or(Value::Nil))),
            "last" => Ok(Some(floats.last().map(|&f| Value::Float64(f)).unwrap_or(Value::Nil))),
            "contains" => match args.first() {
                Some(Value::Float64(f)) => Ok(Some(Value::Bool(floats.contains(f)))),
                _ => Ok(None),
            },
            "push" => match args.first() {
                Some(Value::Float64(f)) => {
                    let mut new_arr = Value::rc_floats_into_owned(floats);
                    new_arr.push(*f);
                    Ok(Some(Value::FloatArray(Rc::new(new_arr))))
                }
                _ => Ok(None),
            },
            "slice" => {
                let len = floats.len();
                let resolve = |v: i64| -> usize {
                    if v < 0 { (len as i64 + v).max(0) as usize } else { (v as usize).min(len) }
                };
                let start = self.expect_int(args.first().cloned().unwrap_or(Value::Int(0)), line)?;
                let start = resolve(start);
                let end = match args.get(1).cloned() {
                    Some(v) => resolve(self.expect_int(v, line)?),
                    None => len,
                };
                Ok(Some(Value::FloatArray(Rc::new(floats[start..end.max(start)].to_vec()))))
            }
            "firstIndex" => {
                if floats.is_empty() { Ok(Some(Value::Nil)) } else { Ok(Some(Value::Index(IndexValue::Array(0)))) }
            }
            "nextIndex" => match args.first().cloned().unwrap_or(Value::Nil) {
                Value::Index(IndexValue::Array(pos)) => {
                    let next = pos + 1;
                    if next < floats.len() { Ok(Some(Value::Index(IndexValue::Array(next)))) } else { Ok(Some(Value::Nil)) }
                }
                _ => Err(err("nextIndex: expected an ArrayIndex value", line)),
            },
            "getAt" => match args.first().cloned().unwrap_or(Value::Nil) {
                Value::Index(IndexValue::Array(pos)) => {
                    floats.get(pos).map(|&f| Some(Value::Float64(f)))
                        .ok_or_else(|| err(format!("getAt: index {} out of bounds (len {})", pos, floats.len()), line))
                }
                _ => Err(err("getAt: expected an ArrayIndex value", line)),
            },
            "removeAt" => match args.first().cloned().unwrap_or(Value::Nil) {
                Value::Index(IndexValue::Array(pos)) => {
                    if pos >= floats.len() {
                        return Err(err(format!("removeAt: index {} out of bounds (len {})", pos, floats.len()), line));
                    }
                    let mut new_arr = Value::rc_floats_into_owned(floats);
                    new_arr.remove(pos);
                    Ok(Some(Value::FloatArray(Rc::new(new_arr))))
                }
                _ => Err(err("removeAt: expected an ArrayIndex value", line)),
            },
            _ => Ok(None),
        }
    }

    pub(crate) fn call_dict_method(&mut self, obj: &Value, method: &str, args: &[Value], line: usize) -> Result<Option<Value>, Signal> {
        let pairs = match obj {
            Value::Dict(p) => p.clone(),
            _ => unreachable!(),
        };
        match method {
            "keys" => Ok(Some(Value::Array(pairs.into_iter().map(|(k, _)| k).collect::<Vec<_>>().into()))),
            "values" => Ok(Some(Value::Array(pairs.into_iter().map(|(_, v)| v).collect::<Vec<_>>().into()))),
            "len" | "length" => Ok(Some(Value::Int(pairs.len() as i64))),
            "contains" | "containsKey" | "contains_key" | "has" => {
                let key = args.first().cloned().unwrap_or(Value::Nil);
                Ok(Some(Value::Bool(pairs.iter().any(|(k, _)| Value::key_eq(k, &key)))))
            }
            "get" => {
                let key = args.first().cloned().unwrap_or(Value::Nil);
                let default = args.get(1).cloned().unwrap_or(Value::Nil);
                let found = pairs.into_iter().find(|(k, _)| Value::key_eq(k, &key)).map(|(_, v)| v);
                Ok(Some(found.unwrap_or(default)))
            }
            "remove" => {
                let key = args.first().cloned().unwrap_or(Value::Nil);
                let new_pairs: Vec<(Value, Value)> = pairs.into_iter().filter(|(k, _)| !Value::key_eq(k, &key)).collect();
                Ok(Some(Value::Dict(new_pairs)))
            }
            "map" => {
                let closure = args.iter().next().cloned().unwrap_or(Value::Nil);
                let mut result = Vec::new();
                for (k, v) in pairs {
                    let new_v = self.call_value(closure.clone(), vec![k.clone(), v], line, false)?;
                    result.push((k, new_v));
                }
                Ok(Some(Value::Dict(result)))
            }
            "filter" => {
                let closure = args.iter().next().cloned().unwrap_or(Value::Nil);
                let mut result = Vec::new();
                for (k, v) in pairs {
                    let keep = self.call_value(closure.clone(), vec![k.clone(), v.clone()], line, false)?;
                    if self.expect_bool(keep, line)? { result.push((k, v)); }
                }
                Ok(Some(Value::Dict(result)))
            }
            "isEmpty" => Ok(Some(Value::Bool(pairs.is_empty()))),
            "clear" if args.is_empty() => Ok(Some(Value::Dict(Vec::new()))),
            "count"   => Ok(Some(Value::Int(pairs.len() as i64))),
            "set" | "put" | "insert" => {
                let key = args.first().cloned().unwrap_or(Value::Nil);
                let val = args.get(1).cloned().unwrap_or(Value::Nil);
                let mut new_pairs = pairs;
                let mut found = false;
                for (k, v) in &mut new_pairs {
                    if Value::key_eq(k, &key) { *v = val.clone(); found = true; break; }
                }
                if !found { new_pairs.push((key, val)); }
                Ok(Some(Value::Dict(new_pairs)))
            }
            // ── Index API ──────────────────────────────────────────────────────────
            "firstIndex" => {
                if pairs.is_empty() {
                    Ok(Some(Value::Nil))
                } else {
                    Ok(Some(Value::Index(IndexValue::DictKey(Box::new(pairs[0].0.clone())))))
                }
            }
            "nextIndex" => {
                match args.iter().next().cloned().unwrap_or(Value::Nil) {
                    Value::Index(IndexValue::DictKey(key)) => {
                        let pos = pairs.iter().position(|(k, _)| k == &*key);
                        match pos {
                            Some(p) if p + 1 < pairs.len() => {
                                Ok(Some(Value::Index(IndexValue::DictKey(Box::new(pairs[p + 1].0.clone())))))
                            }
                            _ => Ok(Some(Value::Nil)),
                        }
                    }
                    _ => Err(err("nextIndex: expected a DictIndex value", line)),
                }
            }
            "removeAt" => {
                match args.iter().next().cloned().unwrap_or(Value::Nil) {
                    Value::Index(IndexValue::DictKey(key)) => {
                        let new_pairs: Vec<(Value, Value)> =
                            pairs.into_iter().filter(|(k, _)| k != &*key).collect();
                        Ok(Some(Value::Dict(new_pairs)))
                    }
                    _ => Err(err("removeAt: expected a DictIndex value", line)),
                }
            }
            _ => Ok(None),
        }
    }

    pub(crate) fn call_set_method(&mut self, obj: Value, method: &str, args: Vec<Value>, line: usize) -> Result<Option<Value>, Signal> {
        let set = match obj {
            Value::Set(s) => s,
            _ => unreachable!(),
        };
        match method {
            "clear" if args.is_empty() => Ok(Some(Value::Set(Vec::new()))),
            // `insert` is the name `HashSet` gives it, which `boring build` accepts as is.
            "add" | "insert" => {
                let val = args.into_iter().next().unwrap_or(Value::Nil);
                let mut new_set = set;
                if !new_set.iter().any(|x| Value::key_eq(x, &val)) { new_set.push(val); }
                Ok(Some(Value::Set(new_set)))
            }
            "remove" => {
                let val = args.into_iter().next().unwrap_or(Value::Nil);
                let new_set: Vec<Value> = set.into_iter().filter(|v| !Value::key_eq(v, &val)).collect();
                Ok(Some(Value::Set(new_set)))
            }
            // `has` is the alias the book gives `contains` for dicts and sets alike.
            "contains" | "has" => {
                let val = args.into_iter().next().unwrap_or(Value::Nil);
                Ok(Some(Value::Bool(set.iter().any(|x| Value::key_eq(x, &val)))))
            }
            "toArray" => Ok(Some(Value::Array(set.into()))),
            "isEmpty" => Ok(Some(Value::Bool(set.is_empty()))),
            "count" | "len" | "length" => Ok(Some(Value::Int(set.len() as i64))),
            "union" => {
                let other = match args.into_iter().next() {
                    Some(Value::Set(s)) => s,
                    Some(other) => Value::as_value_vec(&other).unwrap_or_default(),
                    None => vec![],
                };
                let mut new_set = set;
                for v in other {
                    if !new_set.iter().any(|x| Value::key_eq(x, &v)) { new_set.push(v); }
                }
                Ok(Some(Value::Set(new_set)))
            }
            "intersection" => {
                let other = match args.into_iter().next() {
                    Some(Value::Set(s)) => s,
                    Some(other) => Value::as_value_vec(&other).unwrap_or_default(),
                    None => vec![],
                };
                let new_set: Vec<Value> = set.into_iter().filter(|v| other.iter().any(|o| Value::key_eq(o, v))).collect();
                Ok(Some(Value::Set(new_set)))
            }
            "difference" => {
                let other = match args.into_iter().next() {
                    Some(Value::Set(s)) => s,
                    Some(other) => Value::as_value_vec(&other).unwrap_or_default(),
                    None => vec![],
                };
                let new_set: Vec<Value> = set.into_iter().filter(|v| !other.iter().any(|o| Value::key_eq(o, v))).collect();
                Ok(Some(Value::Set(new_set)))
            }
            "isSubset" => {
                let other = match args.into_iter().next() {
                    Some(Value::Set(s)) => s,
                    Some(other) => Value::as_value_vec(&other).unwrap_or_default(),
                    None => vec![],
                };
                Ok(Some(Value::Bool(set.iter().all(|v| other.iter().any(|o| Value::key_eq(o, v))))))
            }
            "isSuperset" => {
                let other = match args.into_iter().next() {
                    Some(Value::Set(s)) => s,
                    Some(other) => Value::as_value_vec(&other).unwrap_or_default(),
                    None => vec![],
                };
                Ok(Some(Value::Bool(other.iter().all(|o| set.iter().any(|v| Value::key_eq(v, o))))))
            }
            // ── Index API ──────────────────────────────────────────────────────────
            // Set indices are READ-ONLY — writing through them is forbidden because
            // modifying an element would break the uniqueness invariant.
            "firstIndex" => {
                if set.is_empty() {
                    Ok(Some(Value::Nil))
                } else {
                    Ok(Some(Value::Index(IndexValue::Set(0))))
                }
            }
            "nextIndex" => {
                match args.into_iter().next().unwrap_or(Value::Nil) {
                    Value::Index(IndexValue::Set(pos)) => {
                        let next = pos + 1;
                        if next < set.len() {
                            Ok(Some(Value::Index(IndexValue::Set(next))))
                        } else {
                            Ok(Some(Value::Nil))
                        }
                    }
                    _ => Err(err("nextIndex: expected a SetIndex value", line)),
                }
            }
            // removeAt on a set: remove the element at this opaque position.
            // Returns the new set (mutation via write-back, listed in MUTATING).
            "removeAt" => {
                match args.into_iter().next().unwrap_or(Value::Nil) {
                    Value::Index(IndexValue::Set(pos)) => {
                        if pos >= set.len() {
                            return Err(err(format!("removeAt: set index {} out of bounds (len {})", pos, set.len()), line));
                        }
                        let mut new_set = set;
                        new_set.remove(pos);
                        Ok(Some(Value::Set(new_set)))
                    }
                    _ => Err(err("removeAt: expected a SetIndex value", line)),
                }
            }
            // getAt — explicit read via SetIndex; useful in transpiled code where
            // `set[i]` is not valid Rust syntax for HashSet.
            "getAt" => {
                match args.into_iter().next().unwrap_or(Value::Nil) {
                    Value::Index(IndexValue::Set(pos)) => {
                        set.get(pos).cloned()
                            .map(Some)
                            .ok_or_else(|| err(format!("getAt: index {} out of bounds (len {})", pos, set.len()), line))
                    }
                    _ => Err(err("getAt: expected a SetIndex value", line)),
                }
            }
            _ => Ok(None),
        }
    }

    pub(crate) fn get_field(&mut self, obj: Value, field: &str, line: usize) -> Eval {
        if let Value::Fixed(raw, fmt) = &obj {
            if field == "raw" {
                return Ok(super::fixed_ops::raw_as_value(*raw, fmt));
            }
        }
        match obj {
            // Screen property access.
            Value::Screen { ref width, ref height, ref frame, ref resized, ref created_at, .. } => {
                match field {
                    "dimension" => {
                        let w = *width.borrow();
                        let h = *height.borrow();
                        let inner = crate::interpreter::ObjectInner {
                            type_name: "Dimension".into(),
                            fields: vec![
                                ("width".into(),  Value::Uint(w)),
                                ("height".into(), Value::Uint(h)),
                            ],
                        };
                        Ok(Value::Object(Rc::new(RefCell::new(inner))))
                    }
                    "resized" => Ok(Value::Bool(*resized.borrow())),
                    // No real window in simulation: scale factor is always 1.
                    "scale"   => Ok(Value::Float32(1.0)),
                    "frame"   => Ok(Value::Uint(*frame.borrow())),
                    "width"   => Ok(Value::Uint(*width.borrow())),
                    "height"  => Ok(Value::Uint(*height.borrow())),
                    // "seconds elapsed since loop start" (docs/gpu-display.md) —
                    // was entirely unimplemented; see the `created_at` field's doc.
                    "time"    => Ok(Value::Float64(created_at.elapsed().as_secs_f64())),
                    other => Err(err(format!("Screen has no field '{}'", other), line)),
                }
            }
            // `Range.start` / `Range.end` (std.ops.Range).
            Value::Range { start, .. } if field == "start" => Ok(Value::Int(start)),
            Value::Range { end, .. } if field == "end" => Ok(Value::Int(end)),
            // KernelHandle.done() / .wait — simulation: kernel already ran, always done.
            Value::KernelHandle { result } if field == "done" => {
                let _ = result; // mark as used
                Ok(Value::Bool(true))
            }
            Value::KernelHandle { result } if field == "wait" => Ok(*result),
            // Future.done() — always true in the interpreter (futures are evaluated eagerly)
            Value::Future(_) if field == "done" => Ok(Value::Bool(true)),
            Value::Future(inner) if field == "value" => {
                if !self.task_context {
                    return Err(err("'.value' requires a task context: the calling function must be marked 'task'", line));
                }
                rethrow_task_failure(*inner)
            }
            Value::Future(inner) if field == "wait" => {
                // wait: join the future and discard the result (void)
                if !self.task_context {
                    return Err(err("'.wait' requires a task context: the calling function must be marked 'task'", line));
                }
                rethrow_task_failure(*inner)?;
                Ok(Value::Nil)
            }
            Value::Object(ref inner_rc) => {
                let (type_name, fields) = {
                    let inner = inner_rc.borrow();
                    (inner.type_name.clone(), inner.fields.clone())
                };
                // A stored field wins over a same-named zero-param method. Explicit
                // calls (`obj.name()`) use method dispatch, while field expressions
                // (`obj.name`) must read the field; checking the getter first makes a
                // method such as `req int uid(): self.uid` recurse forever.
                for (name, val) in &fields {
                    if name == field { return Ok(val.clone()); }
                }
                // With no stored field, allow a zero-param req method to act as a
                // property getter.
                let struct_val = self.global.borrow().get(&type_name);
                if let Some(Value::Struct { decl, captured }) = struct_val {
                    if let Some(method) = decl.methods.iter().find(|m| m.name == field && !m.mutating && m.params.is_empty()).cloned() {
                        if method.task && !self.task_context {
                            return Err(err(
                                format!("req method '{}' is a task and must be called from a task context", method.name),
                                line,
                            ));
                        }
                        let pushed = !decl.type_params.is_empty();
                        if pushed {
                            let bindings = Self::infer_struct_type_params(&decl, &fields);
                            self.type_param_stack.push(bindings);
                        }
                        let fn_env = Env::child(Rc::clone(&captured));
                        fn_env.borrow_mut().define_mut("self", obj.clone());
                        // Push a fresh defer frame so that any `defer:` inside the getter
                        // runs when the getter returns, not when the enclosing function exits.
                        self.defer_stack.push(Vec::new());
                        let result = self.eval_body_as_expr(&method.body, Rc::clone(&fn_env));
                        if let Some(frame) = self.defer_stack.pop() {
                            for deferred in frame.into_iter().rev() {
                                let _ = self.exec_block(&deferred, Rc::clone(&fn_env));
                            }
                        }
                        if pushed { self.type_param_stack.pop(); }
                        return result;
                    }
                }
                Err(err(format!("field '{}' not found on '{}'", field, type_name), line))
            }
            Value::EnumNamespace { name, variants, .. } => {
                if let Some(v) = variants.get(field) {
                    Ok(v.clone())
                } else {
                    Err(err(format!("enum '{}' has no variant '{}'", name, field), line))
                }
            }
            Value::EnumVariant { ref type_name, ref variant, ref fields } => {
                // Check named fields first using the stored EnumDecl
                let type_name_owned = type_name.clone();
                let variant_owned = variant.clone();
                let fields_owned = fields.clone();
                if let Some(enum_decl) = self.enums.get(&type_name_owned).cloned() {
                    if let Some(variant_decl) = enum_decl.variants.iter().find(|v| v.name == variant_owned) {
                        for (i, vf) in variant_decl.fields.iter().enumerate() {
                            if vf.name.as_deref() == Some(field) {
                                if let Some(val) = fields_owned.get(i) {
                                    return Ok(val.clone());
                                }
                            }
                        }
                    }
                }
                let ns = self.global.borrow().get(&type_name_owned);
                if let Some(Value::EnumNamespace { methods, .. }) = ns {
                    let method = methods.iter()
                        .find(|m| m.name == field && !m.mutating && m.params.is_empty())
                        .cloned();
                    if let Some(method) = method {
                        if method.task && !self.task_context {
                            return Err(err(
                                format!("req method '{}' is a task and must be called from a task context", method.name),
                                line,
                            ));
                        }
                        let fn_env = Env::child(Rc::clone(&self.global));
                        fn_env.borrow_mut().define_mut("self", obj.clone());
                        // Same defer-frame isolation as the struct getter above.
                        self.defer_stack.push(Vec::new());
                        let result = self.eval_body_as_expr(&method.body, Rc::clone(&fn_env));
                        if let Some(frame) = self.defer_stack.pop() {
                            for deferred in frame.into_iter().rev() {
                                let _ = self.exec_block(&deferred, Rc::clone(&fn_env));
                            }
                        }
                        return result;
                    }
                }
                Err(err(format!("enum variant has no field '{}'", field), line))
            }
            Value::Tuple(elems) => {
                // Tuple field access by index name: .0, .1, ...
                if let Ok(idx) = field.parse::<usize>() {
                    elems.get(idx).cloned().ok_or_else(|| {
                        err(format!("tuple index {} out of bounds", idx), line)
                    })
                } else {
                    Err(err(format!("invalid tuple field '{}'", field), line))
                }
            }
            Value::RustType { ref name } => {
                // Allow `TypeName.new` — returns itself as a constructor stub.
                // `HashMap.new()` will call construct_rust_type when invoked.
                if field == "new" {
                    Ok(Value::RustType { name: name.clone() })
                } else {
                    // Sub-type access: `HashMap.Entry` etc. — treat as opaque RustType
                    Ok(Value::RustType { name: format!("{}::{}", name, field) })
                }
            }
            Value::Array(ref arr) if field == "length" || field == "count" || field == "len" => {
                Ok(Value::Int(arr.len() as i64))
            }
            Value::ByteArray(ref arr) if field == "length" || field == "count" || field == "len" => {
                Ok(Value::Int(arr.len() as i64))
            }
            Value::IntArray(ref arr) if field == "length" || field == "count" || field == "len" => {
                Ok(Value::Int(arr.len() as i64))
            }
            Value::FloatArray(ref arr) if field == "length" || field == "count" || field == "len" => {
                Ok(Value::Int(arr.len() as i64))
            }
            Value::Set(ref elems) if field == "length" || field == "count" || field == "len" => {
                Ok(Value::Int(elems.len() as i64))
            }
            Value::Dict(ref pairs) if field == "length" || field == "count" || field == "len" => {
                Ok(Value::Int(pairs.len() as i64))
            }
            Value::Str(ref s) if field == "length" || field == "len" => {
                Ok(Value::Int(s.chars().count() as i64))
            }
            Value::Str(ref s) if field == "graphemeCount" => {
                Ok(Value::Int(unicode_segmentation::UnicodeSegmentation::graphemes(s.as_str(), true).count() as i64))
            }
            // Terminal cell width: each grapheme cluster is 0..=2 cells wide.
            Value::Str(ref s) if field == "displayWidth" => {
                let w: usize = unicode_segmentation::UnicodeSegmentation::graphemes(s.as_str(), true)
                    .map(|g| unicode_width::UnicodeWidthStr::width(g).min(2)).sum();
                Ok(Value::Int(w as i64))
            }
            other => Err(err(format!("cannot access field '{}' on {}", field, other.type_name()), line)),
        }
    }

    pub(crate) fn get_index(&mut self, obj: Value, idx: Value, line: usize, col: usize, len: usize) -> Eval {
        match obj {
            Value::Array(arr) => {
                let pos: usize = match idx {
                    Value::Index(IndexValue::Array(p)) => p,
                    other => {
                        let i = self.expect_int(other, line)?;
                        let i = if i < 0 { arr.len() as i64 + i } else { i };
                        if i < 0 || i as usize >= arr.len() {
                            return Err(err_span(format!("array index {} out of bounds (len {})", i, arr.len()), line, col, len));
                        }
                        i as usize
                    }
                };
                arr.get(pos).cloned()
                    .ok_or_else(|| err_span(format!("array index {} out of bounds (len {})", pos, arr.len()), line, col, len))
            }
            Value::ByteArray(arr) => {
                let pos: usize = match idx {
                    Value::Index(IndexValue::Array(p)) => p,
                    other => {
                        let i = self.expect_int(other, line)?;
                        let i = if i < 0 { arr.len() as i64 + i } else { i };
                        if i < 0 || i as usize >= arr.len() {
                            return Err(err_span(format!("array index {} out of bounds (len {})", i, arr.len()), line, col, len));
                        }
                        i as usize
                    }
                };
                arr.get(pos).map(|&b| Value::Uint8(b))
                    .ok_or_else(|| err_span(format!("array index {} out of bounds (len {})", pos, arr.len()), line, col, len))
            }
            Value::IntArray(arr) => {
                let pos: usize = match idx {
                    Value::Index(IndexValue::Array(p)) => p,
                    other => {
                        let i = self.expect_int(other, line)?;
                        let i = if i < 0 { arr.len() as i64 + i } else { i };
                        if i < 0 || i as usize >= arr.len() {
                            return Err(err_span(format!("array index {} out of bounds (len {})", i, arr.len()), line, col, len));
                        }
                        i as usize
                    }
                };
                arr.get(pos).map(|&n| Value::Int(n))
                    .ok_or_else(|| err_span(format!("array index {} out of bounds (len {})", pos, arr.len()), line, col, len))
            }
            Value::FloatArray(arr) => {
                let pos: usize = match idx {
                    Value::Index(IndexValue::Array(p)) => p,
                    other => {
                        let i = self.expect_int(other, line)?;
                        let i = if i < 0 { arr.len() as i64 + i } else { i };
                        if i < 0 || i as usize >= arr.len() {
                            return Err(err_span(format!("array index {} out of bounds (len {})", i, arr.len()), line, col, len));
                        }
                        i as usize
                    }
                };
                arr.get(pos).map(|&f| Value::Float64(f))
                    .ok_or_else(|| err_span(format!("array index {} out of bounds (len {})", pos, arr.len()), line, col, len))
            }
            Value::Dict(pairs) => {
                // Accept either a DictIndex or a raw key value.
                let key = match idx {
                    Value::Index(IndexValue::DictKey(k)) => *k,
                    other => other,
                };
                for (k, v) in &pairs {
                    if Value::key_eq(k, &key) { return Ok(v.clone()); }
                }
                Ok(Value::Nil) // Dict access returns nil for missing keys
            }
            Value::Set(set) => {
                // Set subscript is READ-ONLY and requires an opaque SetIndex.
                match idx {
                    Value::Index(IndexValue::Set(pos)) => {
                        set.get(pos).cloned()
                            .ok_or_else(|| err_span(format!("set index {} out of bounds (len {})", pos, set.len()), line, col, len))
                    }
                    _ => Err(err_span("set subscript requires a set index — use firstIndex() / nextIndex()", line, col, len)),
                }
            }
            Value::Str(s) => {
                let i = self.expect_int(idx, line)?;
                let chars: Vec<char> = s.chars().collect();
                let i = if i < 0 { chars.len() as i64 + i } else { i };
                if i < 0 || i as usize >= chars.len() {
                    Err(err_span(format!("string index {} out of bounds", i), line, col, len))
                } else {
                    Ok(Value::Str(chars[i as usize].to_string()))
                }
            }
            Value::Object(ref inner_rc) => {
                let type_name = inner_rc.borrow().type_name.clone();
                let has_get = {
                    let g = self.global.borrow();
                    if let Some(Value::Struct { ref decl, .. }) = g.get(&type_name) {
                        decl.methods.iter().any(|m| m.name == "get")
                    } else {
                        false
                    }
                };
                if has_get {
                    let mut out_self = None;
                    return self.call_method(obj, "get", vec![idx], line, &mut out_self);
                }
                Err(err_span(format!("cannot index into {}: method 'get' is not defined", type_name), line, col, len))
            }
            other => Err(err_span(format!("cannot index into {}", other.type_name()), line, col, len)),
        }
    }

    /// Fast path for `var_name[idx] = val` on a plain local variable holding an
    /// array. The generic path (in `assign`, below) reads the array via
    /// `eval_expr` (cloning the `Rc<Vec<Value>>` out of the env slot while the
    /// slot's own copy stays alive), so copy-on-write in `Value::rc_vec_into_owned`
    /// always has to deep-clone — the same O(n)-per-write issue `.push()` had (see
    /// `try_fast_mutating_array_call`'s doc comment). Taking the value out of the
    /// slot instead drops that to one owner in the common unaliased case, making
    /// index-assignment O(1) instead of O(n) per write (so a loop writing n
    /// elements is O(n), not O(n^2)) — the mel-spectrogram/matrix code this
    /// interpreter runs writes every element of large flat arrays this way.
    ///
    /// `idx_expr` is evaluated first (while the slot is still intact) so a
    /// self-referential index like `arr[arr.length - 1] = v` still sees the real
    /// array. Returns `None` if `name` doesn't currently hold an array — the
    /// caller falls through to the generic path unchanged, without having
    /// evaluated `idx_expr` (no risk of double evaluation).
    #[inline(never)]
    fn try_fast_array_index_assign(
        &mut self,
        name: &str,
        idx_expr: &Expr,
        val: Value,
        env: &EnvRef,
        line: usize,
    ) -> Option<Result<(), Signal>> {
        // Packed `[uint8]` byte-buffer case — same rationale (avoid an O(n)
        // deep clone per write), same fast path, but the backing store is
        // `Rc<Vec<u8>>`, not `Rc<Vec<Value>>`.
        if matches!(env.borrow().get(name), Some(Value::ByteArray(_))) {
            return self.try_fast_bytearray_index_assign(name, idx_expr, val, env, line);
        }
        if matches!(env.borrow().get(name), Some(Value::IntArray(_))) {
            return self.try_fast_intarray_index_assign(name, idx_expr, val, env, line);
        }
        if matches!(env.borrow().get(name), Some(Value::FloatArray(_))) {
            return self.try_fast_floatarray_index_assign(name, idx_expr, val, env, line);
        }
        if !matches!(env.borrow().get(name), Some(Value::Array(_))) {
            return None;
        }
        // `'sync` fields need to write through to block-shared storage (see
        // `Interpreter::sync_fields`) — bail out to `assign`'s slower Index path,
        // which handles them explicitly, instead of writing to this thread's own
        // private `env` copy where no other thread in the block would see it.
        if self.sync_fields.contains_key(name) {
            return None;
        }
        Some((|| {
            let idx = self.eval_expr(idx_expr, Rc::clone(env))?;
            let taken = env.borrow_mut().take(name).unwrap_or(Value::Nil);
            let arr_rc = match taken {
                Value::Array(rc) => rc,
                other => {
                    // Extremely unlikely (idx evaluation somehow changed the
                    // variable's type mid-expression) — restore and report clearly.
                    env.borrow_mut().force_set(name, other);
                    return Err(err(format!("'{}' is no longer an array", name), line));
                }
            };
            let mut arr = Value::rc_vec_into_owned(arr_rc);
            let pos_result: Result<usize, Signal> = match idx {
                Value::Index(IndexValue::Array(p)) => Ok(p),
                other => {
                    let i = self.expect_int(other, line)?;
                    let i = if i < 0 { arr.len() as i64 + i } else { i };
                    if i < 0 || i as usize >= arr.len() {
                        Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line))
                    } else {
                        Ok(i as usize)
                    }
                }
            };
            match pos_result {
                Ok(pos) => {
                    if pos < arr.len() {
                        arr[pos] = Self::coerce_array_elem_literal(val, &arr[pos]);
                    }
                    env.borrow_mut().force_set(name, Value::Array(arr.into()));
                    Ok(())
                }
                Err(e) => {
                    env.borrow_mut().force_set(name, Value::Array(arr.into()));
                    Err(e)
                }
            }
        })())
    }

    /// `ByteArray` counterpart of `try_fast_array_index_assign`. A non-`Uint8`
    /// value being written in (rare — e.g. `bytes[i] = someString`) degrades
    /// the variable to a plain `Array`, mirroring `push`'s same fallback.
    fn try_fast_bytearray_index_assign(
        &mut self,
        name: &str,
        idx_expr: &Expr,
        val: Value,
        env: &EnvRef,
        line: usize,
    ) -> Option<Result<(), Signal>> {
        if self.sync_fields.contains_key(name) {
            return None;
        }
        Some((|| {
            let idx = self.eval_expr(idx_expr, Rc::clone(env))?;
            let taken = env.borrow_mut().take(name).unwrap_or(Value::Nil);
            let arr_rc = match taken {
                Value::ByteArray(rc) => rc,
                other => {
                    env.borrow_mut().force_set(name, other);
                    return Err(err(format!("'{}' is no longer an array", name), line));
                }
            };
            if let Value::Uint8(b) = val {
                let mut arr = Value::rc_bytes_into_owned(arr_rc);
                let pos_result: Result<usize, Signal> = match idx {
                    Value::Index(IndexValue::Array(p)) => Ok(p),
                    other => {
                        let i = self.expect_int(other, line)?;
                        let i = if i < 0 { arr.len() as i64 + i } else { i };
                        if i < 0 || i as usize >= arr.len() {
                            Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line))
                        } else {
                            Ok(i as usize)
                        }
                    }
                };
                return match pos_result {
                    Ok(pos) => {
                        if pos < arr.len() { arr[pos] = b; }
                        env.borrow_mut().force_set(name, Value::ByteArray(arr.into()));
                        Ok(())
                    }
                    Err(e) => {
                        env.borrow_mut().force_set(name, Value::ByteArray(arr.into()));
                        Err(e)
                    }
                };
            }
            // Non-byte value: degrade to a plain Array before writing it in.
            let mut arr = match Value::inflate_byte_array(&arr_rc) {
                Value::Array(a) => Value::rc_vec_into_owned(a),
                _ => unreachable!(),
            };
            let pos_result: Result<usize, Signal> = match idx {
                Value::Index(IndexValue::Array(p)) => Ok(p),
                other => {
                    let i = self.expect_int(other, line)?;
                    let i = if i < 0 { arr.len() as i64 + i } else { i };
                    if i < 0 || i as usize >= arr.len() {
                        Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line))
                    } else {
                        Ok(i as usize)
                    }
                }
            };
            match pos_result {
                Ok(pos) => {
                    if pos < arr.len() { arr[pos] = val; }
                    env.borrow_mut().force_set(name, Value::Array(arr.into()));
                    Ok(())
                }
                Err(e) => {
                    env.borrow_mut().force_set(name, Value::Array(arr.into()));
                    Err(e)
                }
            }
        })())
    }

    /// `IntArray` counterpart of `try_fast_bytearray_index_assign`. A non-`Int`
    /// value degrades the variable to a plain `Array`, same fallback.
    fn try_fast_intarray_index_assign(
        &mut self,
        name: &str,
        idx_expr: &Expr,
        val: Value,
        env: &EnvRef,
        line: usize,
    ) -> Option<Result<(), Signal>> {
        if self.sync_fields.contains_key(name) {
            return None;
        }
        Some((|| {
            let idx = self.eval_expr(idx_expr, Rc::clone(env))?;
            let taken = env.borrow_mut().take(name).unwrap_or(Value::Nil);
            let arr_rc = match taken {
                Value::IntArray(rc) => rc,
                other => {
                    env.borrow_mut().force_set(name, other);
                    return Err(err(format!("'{}' is no longer an array", name), line));
                }
            };
            if let Value::Int(n) = val {
                let mut arr = Value::rc_ints_into_owned(arr_rc);
                let pos_result: Result<usize, Signal> = match idx {
                    Value::Index(IndexValue::Array(p)) => Ok(p),
                    other => {
                        let i = self.expect_int(other, line)?;
                        let i = if i < 0 { arr.len() as i64 + i } else { i };
                        if i < 0 || i as usize >= arr.len() {
                            Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line))
                        } else {
                            Ok(i as usize)
                        }
                    }
                };
                return match pos_result {
                    Ok(pos) => {
                        if pos < arr.len() { arr[pos] = n; }
                        env.borrow_mut().force_set(name, Value::IntArray(arr.into()));
                        Ok(())
                    }
                    Err(e) => {
                        env.borrow_mut().force_set(name, Value::IntArray(arr.into()));
                        Err(e)
                    }
                };
            }
            // Non-int value: degrade to a plain Array before writing it in.
            let mut arr = match Value::inflate_int_array(&arr_rc) {
                Value::Array(a) => Value::rc_vec_into_owned(a),
                _ => unreachable!(),
            };
            let pos_result: Result<usize, Signal> = match idx {
                Value::Index(IndexValue::Array(p)) => Ok(p),
                other => {
                    let i = self.expect_int(other, line)?;
                    let i = if i < 0 { arr.len() as i64 + i } else { i };
                    if i < 0 || i as usize >= arr.len() {
                        Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line))
                    } else {
                        Ok(i as usize)
                    }
                }
            };
            match pos_result {
                Ok(pos) => {
                    if pos < arr.len() { arr[pos] = val; }
                    env.borrow_mut().force_set(name, Value::Array(arr.into()));
                    Ok(())
                }
                Err(e) => {
                    env.borrow_mut().force_set(name, Value::Array(arr.into()));
                    Err(e)
                }
            }
        })())
    }

    /// `FloatArray` counterpart of `try_fast_bytearray_index_assign`. A non-`Float64`
    /// value degrades the variable to a plain `Array`, same fallback.
    fn try_fast_floatarray_index_assign(
        &mut self,
        name: &str,
        idx_expr: &Expr,
        val: Value,
        env: &EnvRef,
        line: usize,
    ) -> Option<Result<(), Signal>> {
        if self.sync_fields.contains_key(name) {
            return None;
        }
        Some((|| {
            let idx = self.eval_expr(idx_expr, Rc::clone(env))?;
            let taken = env.borrow_mut().take(name).unwrap_or(Value::Nil);
            let arr_rc = match taken {
                Value::FloatArray(rc) => rc,
                other => {
                    env.borrow_mut().force_set(name, other);
                    return Err(err(format!("'{}' is no longer an array", name), line));
                }
            };
            if let Value::Float64(f) = val {
                let mut arr = Value::rc_floats_into_owned(arr_rc);
                let pos_result: Result<usize, Signal> = match idx {
                    Value::Index(IndexValue::Array(p)) => Ok(p),
                    other => {
                        let i = self.expect_int(other, line)?;
                        let i = if i < 0 { arr.len() as i64 + i } else { i };
                        if i < 0 || i as usize >= arr.len() {
                            Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line))
                        } else {
                            Ok(i as usize)
                        }
                    }
                };
                return match pos_result {
                    Ok(pos) => {
                        if pos < arr.len() { arr[pos] = f; }
                        env.borrow_mut().force_set(name, Value::FloatArray(arr.into()));
                        Ok(())
                    }
                    Err(e) => {
                        env.borrow_mut().force_set(name, Value::FloatArray(arr.into()));
                        Err(e)
                    }
                };
            }
            // Non-float value: degrade to a plain Array before writing it in.
            let mut arr = match Value::inflate_float_array(&arr_rc) {
                Value::Array(a) => Value::rc_vec_into_owned(a),
                _ => unreachable!(),
            };
            let pos_result: Result<usize, Signal> = match idx {
                Value::Index(IndexValue::Array(p)) => Ok(p),
                other => {
                    let i = self.expect_int(other, line)?;
                    let i = if i < 0 { arr.len() as i64 + i } else { i };
                    if i < 0 || i as usize >= arr.len() {
                        Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line))
                    } else {
                        Ok(i as usize)
                    }
                }
            };
            match pos_result {
                Ok(pos) => {
                    if pos < arr.len() { arr[pos] = val; }
                    env.borrow_mut().force_set(name, Value::Array(arr.into()));
                    Ok(())
                }
                Err(e) => {
                    env.borrow_mut().force_set(name, Value::Array(arr.into()));
                    Err(e)
                }
            }
        })())
    }

    /// True when `expr`'s root binding (walking through field/index/optional-field
    /// accesses) is `self` — i.e. a write through it mutates `self`'s own state.
    fn expr_rooted_at_self(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Var(name) => name == "self",
            ExprKind::Field(inner, _)
            | ExprKind::OptionalField(inner, _)
            | ExprKind::Index(inner, _) => Self::expr_rooted_at_self(inner),
            _ => false,
        }
    }

    /// `assign` for writing a content-mutated value (`s.log.push(x)`, `s.log[i] = x`,
    /// a `mut` param's final value) back to its place: unlike a user-written
    /// `s.log = ...`, this is permitted on a `mut`-typed field that isn't `var`.
    pub(crate) fn new_stream(&mut self, st: std::net::TcpStream) -> Value {
        let id = self.sockets.len() as u64 + 1;
        self.sockets.insert(id, Socket::Stream(st));
        make_object("TcpStream".to_string(), vec![("id".to_string(), Value::Uint(id))])
    }

    fn socket_bytes(v: Option<&Value>) -> Option<Vec<u8>> {
        match v {
            Some(Value::ByteArray(b)) => Some(b.to_vec()),
            Some(Value::Str(s)) => Some(s.as_bytes().to_vec()),
            Some(Value::Array(a)) => Some(a.iter().map(|x| match x { Value::Uint8(b) => *b, Value::Int(n) => *n as u8, _ => 0 }).collect()),
            _ => None,
        }
    }

    /// `std.net` loopback sockets: `TcpListener` (`local_addr`, `accept`) and `TcpStream`
    /// (`write`, `write_all`, `flush`, `peer_addr`). `read`/`read_exact` fill a caller buffer and
    /// are handled at the call site (they need to write the buffer back).
    fn socket_method(&mut self, type_name: &str, fields: &[(String, Value)], method: &str, args: &[Value], line: usize) -> Option<Eval> {
        use std::io::Write;
        let id = fields.iter().find_map(|(k, v)| if k == "id" { if let Value::Uint(i) = v { Some(*i) } else { None } } else { None })?;
        let exc = |e: std::io::Error| Signal::Exception(Value::Str(e.to_string()));
        match (type_name, method) {
            ("TcpListener", "local_addr" | "localAddr") => {
                let Some(Socket::Listener(l)) = self.sockets.get(&id) else { return None };
                Some(l.local_addr().map(|a| Value::Str(a.to_string())).map_err(exc))
            }
            ("TcpListener", "accept") => {
                let accepted = match self.sockets.get(&id) { Some(Socket::Listener(l)) => l.accept(), _ => return None };
                Some(accepted.map(|(st, a)| Value::Tuple(vec![self.new_stream(st), Value::Str(a.to_string())])).map_err(exc))
            }
            ("TcpStream", "write_all" | "writeAll" | "write") => {
                let Some(bytes) = Self::socket_bytes(args.first()) else { return Some(Err(err("write: expected a byte buffer", line))) };
                let Some(Socket::Stream(st)) = self.sockets.get_mut(&id) else { return None };
                if method == "write" { Some(st.write(&bytes).map(|n| Value::Uint(n as u64)).map_err(exc)) }
                else { Some(st.write_all(&bytes).map(|_| Value::Void).map_err(exc)) }
            }
            ("TcpStream", "flush") => {
                let Some(Socket::Stream(st)) = self.sockets.get_mut(&id) else { return None };
                Some(st.flush().map(|_| Value::Void).map_err(exc))
            }
            ("TcpStream", "peer_addr" | "peerAddr" | "local_addr" | "localAddr") => {
                let Some(Socket::Stream(st)) = self.sockets.get(&id) else { return None };
                let a = if method.starts_with("peer") { st.peer_addr() } else { st.local_addr() };
                Some(a.map(|a| Value::Str(a.to_string())).map_err(exc))
            }
            _ => None,
        }
    }

    /// `stream.read(buf)` / `stream.read_exact(buf)`: reads into a copy of `buf` and returns the
    /// new buffer plus the byte count (`read_exact` returns `None` for the count).
    pub(crate) fn socket_read(&mut self, stream: &Value, buf: &Value, exact: bool) -> Result<(Value, Option<usize>), Signal> {
        use std::io::Read;
        let Value::Object(o) = stream else { return Err(err("read: not a stream", 0)) };
        let id = o.borrow().fields.iter().find_map(|(k, v)| if k == "id" { if let Value::Uint(i) = v { Some(*i) } else { None } } else { None });
        let mut bytes = Self::socket_bytes(Some(buf)).ok_or_else(|| err("read: expected a byte buffer", 0))?;
        let Some(Socket::Stream(st)) = id.and_then(|i| self.sockets.get_mut(&i)) else { return Err(err("read: closed stream", 0)) };
        let exc = |e: std::io::Error| Signal::Exception(Value::Str(e.to_string()));
        let n = if exact { st.read_exact(&mut bytes).map_err(exc)?; None } else { Some(st.read(&mut bytes).map_err(exc)?) };
        let out = match buf { Value::Array(_) => Value::Array(bytes.iter().map(|b| Value::Uint8(*b)).collect::<Vec<_>>().into()), _ => Value::ByteArray(Rc::new(bytes)) };
        Ok((out, n))
    }

    pub(crate) fn assign_content(&mut self, target: &Expr, val: Value, env: EnvRef, line: usize) -> Result<(), Signal> {
        let prev = std::mem::replace(&mut self.in_content_writeback, true);
        let r = self.assign(target, val, env, line);
        self.in_content_writeback = prev;
        r
    }

    pub(crate) fn assign(&mut self, target: &Expr, val: Value, env: EnvRef, line: usize) -> Result<(), Signal> {
        // Consumed here so it can't leak into setter bodies / nested evaluation.
        let content_wb = std::mem::take(&mut self.in_content_writeback);
        match &target.kind {
            ExprKind::Var(name) => {
                // `_` is the explicit discard sink — evaluate for side effects, store nothing.
                if name == "_" { return Ok(()); }
                // Use a scoped block so the borrow_mut() is dropped before any recursive call.
                // Implicit self: a `self` field shadows a same-named global/outer binding.
                if env.borrow().resolves_to_self_field(name) {
                    let self_expr = Expr { kind: ExprKind::Var("self".to_string()), line, col: 0, len: 0 };
                    let field_expr = Expr { kind: ExprKind::Field(Box::new(self_expr), name.clone()), line, col: 0, len: 0 };
                    self.in_content_writeback = content_wb;
                    return self.assign(&field_expr, val, Rc::clone(&env), line);
                }
                let set_result = env.borrow_mut().set(name, val.clone());
                match set_result {
                    Ok(true) => {}
                    Ok(false) => {
                        // Not found in scope — check implicit self before creating a new local.
                        let has_self_field = env.borrow().get("self")
                            .map(|sv| matches!(&sv, Value::Object(rc) if rc.borrow().fields.iter().any(|(k,_)| k == name)))
                            .unwrap_or(false);
                        if has_self_field {
                            // Delegate to field assignment (handles mutability + setters).
                            let self_expr = Expr { kind: ExprKind::Var("self".to_string()), line, col: 0, len: 0 };
                            let field_expr = Expr { kind: ExprKind::Field(Box::new(self_expr), name.clone()), line, col: 0, len: 0 };
                            return self.assign(&field_expr, val, Rc::clone(&env), line);
                        }
                        // Not a declaration: `let`/`var`/`mut` introduce bindings, a bare `x = v`
                        // only reassigns (`boring build` rejects it too).
                        return Err(err(format!("cannot assign to undeclared variable '{}'; fix: declare it with `var {} = ...`", name, name), line));
                    }
                    Err(()) => return Err(err(format!("cannot assign to immutable variable '{}'", name), line)),
                }
                Ok(())
            }
            ExprKind::Field(obj_expr, field) => {
                // Type-level assignment: `Counter.count = v`
                if let ExprKind::Var(type_name) = &obj_expr.kind {
                    if type_name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                        let is_struct = self.global.borrow().get(type_name)
                            .map(|v| matches!(v, Value::Struct { .. }))
                            .unwrap_or(false);
                        if is_struct {
                            let key = format!("{}::{}", type_name, field);
                            // Check mutability: type let is immutable
                            let is_mutable = {
                                let g = self.global.borrow();
                                if let Some(Value::Struct { ref decl, .. }) = g.get(type_name) {
                                    decl.type_vars.iter()
                                        .find(|tv| tv.name == *field)
                                        .map(|tv| tv.mutable)
                                        .unwrap_or(false)
                                } else { false }
                            };
                            if !is_mutable {
                                return Err(err(
                                    format!("cannot assign to 'type let {}' — use 'type var' for mutable type variables", field),
                                    line,
                                ));
                            }
                            // Check if type set exists for this field (skip when already inside a setter)
                            let setter_opt = if !self.in_type_setter {
                                let g = self.global.borrow();
                                if let Some(Value::Struct { ref decl, .. }) = g.get(type_name) {
                                    decl.type_methods.iter()
                                        .find(|m| m.kind == crate::ast::TypeMethodKind::Set && m.name == *field)
                                        .cloned()
                                } else { None }
                            } else { None };
                            if let Some(setter) = setter_opt {
                                let captured = {
                                    let g = self.global.borrow();
                                    if let Some(Value::Struct { captured, .. }) = g.get(type_name) {
                                        Rc::clone(&captured)
                                    } else { Rc::clone(&env) }
                                };
                                self.in_type_setter = true;
                                let r = self.call_type_method(type_name, &setter, vec![val], captured, line).map(|_| ());
                                self.in_type_setter = false;
                                return r;
                            }
                            self.type_var_store.insert(key, val);
                            return Ok(());
                        }
                    }
                }
                // Check: cannot mutate a let binding's field.
                // `self` is excluded — it's always bound via `define_mut` (see
                // every `fn_env.define_mut("self", ...)` call site) regardless of
                // `def`/`req`, so this never distinguished self-field-write
                // legality anyway; that's `self.current_method_mutating` below
                // ("cannot mutate non-transient field from a req method").
                if let ExprKind::Var(binding_name) = &obj_expr.kind {
                    if binding_name != "self" && !env.borrow().is_content_mutable(binding_name) {
                        return Err(err(
                            format!("cannot mutate field '{}' on non-mut binding '{}' — declare it with `mut` or `var mut` to permit content mutation", field, binding_name),
                            line,
                        ));
                    }
                    // `var T'shared` is reassignable but has no interior mutability
                    // (Arc<T> — same restriction as calling a mutating method on it).
                    if !env.borrow().is_actor(binding_name) && env.borrow().is_shared(binding_name) {
                        return Err(err(
                            format!("cannot assign to field '{}' on shared binding '{}' — use T'actor for interior mutability", field, binding_name),
                            line,
                        ));
                    }
                }
                // `arr[i].field = v` — same permission as `arr[i].method()`
                // (see `eval_expr.rs`'s identical check): the collection's own
                // declared element type must grant `mut` — `[mut Point] arr`
                // vs plain `[Point] arr` (docs/book.md).
                if let ExprKind::Index(inner_obj, _idx) = &obj_expr.kind {
                    if let ExprKind::Var(coll_name) = &inner_obj.kind {
                        if let Some(coll_ty) = env.borrow().get_declared_type(coll_name) {
                            if let Some(elem_ty) = coll_ty.index_element_type() {
                                if !elem_ty.grants_mut() {
                                    return Err(err(
                                        format!("cannot assign to field '{}' on an element of '{}' — its declared element type doesn't grant content mutation; declare it `[mut T]`/`{{K = mut V}}`", field, coll_name),
                                        line,
                                    ));
                                }
                            }
                        }
                    }
                }
                let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
                match obj {
                    Value::Object(ref inner_rc) => {
                        let (type_name, fields) = {
                            let inner = inner_rc.borrow();
                            (inner.type_name.clone(), inner.fields.clone())
                        };
                        // Check for setter first — unless we're already inside that
                        // exact setter's own body (see `in_instance_setter`'s doc
                        // comment): its own `self.field = ...` must be a plain field
                        // write, not infinite recursion into itself.
                        let struct_val = self.global.borrow().get(&type_name);
                        if let Some(Value::Struct { decl, captured }) = struct_val {
                            let setter_opt = if self.in_instance_setter.as_deref() != Some(field.as_str()) {
                                decl.setters.iter().find(|s| s.name == *field).cloned()
                            } else {
                                None
                            };
                            if let Some(setter) = setter_opt {
                                if setter.task && !self.task_context {
                                    return Err(err(
                                        format!("setter '{}' is a task and must be called from a task context", setter.name),
                                        line,
                                    ));
                                }
                                let pushed = !decl.type_params.is_empty();
                                if pushed {
                                    let bindings = Self::infer_struct_type_params(&decl, &fields);
                                    self.type_param_stack.push(bindings);
                                }
                                let fn_env = Env::child(Rc::clone(&captured));
                                fn_env.borrow_mut().define_mut("self", obj.clone());
                                fn_env.borrow_mut().define(&setter.param_name, val);
                                let prev_in_instance_setter =
                                    self.in_instance_setter.replace(setter.name.clone());
                                let result = self.exec_block(&setter.body, Rc::clone(&fn_env));
                                self.in_instance_setter = prev_in_instance_setter;
                                if pushed { self.type_param_stack.pop(); }
                                result?;
                                // Write back self (setter may have mutated it)
                                if let Some(new_self) = fn_env.borrow().get("self") {
                                    self.assign(obj_expr, new_self, env, line)?;
                                }
                                return Ok(());
                            }
                        }
                        // Fall through to raw field write — check mutability first
                        // Do struct lookup BEFORE borrow_mut to avoid double borrow
                        let mut field_ty: Option<crate::ast::Type> = None;
                        {
                            let struct_val = self.global.borrow().get(&type_name);
                            if let Some(Value::Struct { decl, .. }) = struct_val {
                                if let Some(fd) = decl.fields.iter().find(|f| f.name == *field) {
                                    if !(fd.mutable
                                        || self.in_init_body
                                        || (self.current_method_mutating && Self::expr_rooted_at_self(obj_expr))
                                        || (decl.is_component && self.ecs.active)
                                        || content_wb && (fd.ty.grants_mut() || matches!(
                                            fd.ty.without_mut(),
                                            crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Actor | crate::ast::OwnerQual::ActorTask | crate::ast::OwnerQual::Guard | crate::ast::OwnerQual::GuardTask))))
                                    {
                                        return Err(err(format!("cannot assign to immutable field '{}'", field), line));
                                    }
                                    // In a req (non-mutating) method, only transient fields may be written
                                    // (init bodies are always allowed to write any field).
                                    // Only writes rooted at `self` are gated: a `req` method
                                    // promises not to mutate `self`, not other objects — e.g.
                                    // a `mut` parameter's content may be mutated by the callee
                                    // (docs/book.md, "`mut` vs `var` on a struct parameter").
                                    // An `'actor`/`'guard` field has interior mutability (the lock),
                                    // so a *content* write through it is fine from a `req` method.
                                    let locked_content = content_wb && matches!(fd.ty.without_mut(),
                                        crate::ast::Type::Qualified(_, crate::ast::OwnerQual::Actor | crate::ast::OwnerQual::ActorTask | crate::ast::OwnerQual::Guard | crate::ast::OwnerQual::GuardTask));
                                    if !self.current_method_mutating
                                        && !fd.transient
                                        && !locked_content
                                        && !self.in_init_body
                                        && Self::expr_rooted_at_self(obj_expr)
                                    {
                                        return Err(err(
                                            format!("cannot mutate non-transient field '{}' from a req method", field),
                                            line,
                                        ));
                                    }
                                    field_ty = Some(fd.ty.clone());
                                }
                            }
                        }
                        // Coerce to the field's declared type — a plain
                        // `self.field = <bare literal>` assignment from inside
                        // an ordinary (non-init) mutating method used to write
                        // the literal's default numeric width straight through
                        // (e.g. `Value::Float64` into a `var float32` field),
                        // the same class of `boring run` simulation-fidelity
                        // gap as struct construction — see CHANGELOG.md.
                        let val = match field_ty {
                            Some(ty) => {
                                let resolved_ty = self.resolve_type(&ty);
                                if self.assign_rhs_nonliteral && matches!(val, Value::Int(_) | Value::Float64(_)) {
                                    if let Type::Fixed(fmt) = super::strip_qualifiers(resolved_ty.without_mut()) {
                                        return Err(err(format!(
                                            "cannot assign {} to field '{field}': expected {}; convert explicitly with `as {}`",
                                            val.type_name(), fmt.name(), fmt.name()), line));
                                    }
                                }
                                Self::coerce_to_type(val, &resolved_ty)
                            }
                            None => val,
                        };
                        // Mutate in-place through the Rc<RefCell<>> — no write-back needed
                        let mut inner_mut = inner_rc.borrow_mut();
                        for (k, v) in &mut inner_mut.fields {
                            if k == field { *v = val.clone(); break; }
                        }
                        Ok(())
                    }
                    Value::EnumVariant { ref type_name, .. } => {
                        let ns = self.global.borrow().get(type_name);
                        if let Some(Value::EnumNamespace { setters, .. }) = ns {
                            let setter_opt = if self.in_instance_setter.as_deref() != Some(field.as_str()) {
                                setters.iter().find(|s| s.name == *field).cloned()
                            } else {
                                None
                            };
                            if let Some(setter) = setter_opt {
                                if setter.task && !self.task_context {
                                    return Err(err(
                                        format!("setter '{}' is a task and must be called from a task context", setter.name),
                                        line,
                                    ));
                                }
                                let fn_env = Env::child(Rc::clone(&self.global));
                                fn_env.borrow_mut().define_mut("self", obj.clone());
                                fn_env.borrow_mut().define(&setter.param_name, val);
                                let prev_in_instance_setter =
                                    self.in_instance_setter.replace(setter.name.clone());
                                let result = self.exec_block(&setter.body, Rc::clone(&fn_env));
                                self.in_instance_setter = prev_in_instance_setter;
                                result?;
                                // Write back self (setter may have mutated it)
                                if let Some(new_self) = fn_env.borrow().get("self") {
                                    self.assign(obj_expr, new_self, env, line)?;
                                }
                                return Ok(());
                            }
                        }
                        Err(err(format!("enum variant has no settable field '{}'", field), line))
                    }
                    _ => Err(err("cannot assign field on non-object", line)),
                }
            }
            ExprKind::Index(obj_expr, idx_expr) => {
                if let ExprKind::SliceRange { start, end, inclusive } = &idx_expr.kind {
                    return self.assign_slice_range(
                        obj_expr,
                        start.as_deref(),
                        end.as_deref(),
                        *inclusive,
                        val,
                        env,
                        line,
                    );
                }
                // Fast path — see `try_fast_array_index_assign`'s doc comment. Kept in
                // its own #[inline(never)] function so this stays out of `assign`'s
                // (recursive) stack frame — see `try_fast_mutating_array_call` for why
                // that matters in this interpreter's debug-build stack budget.
                if let ExprKind::Var(name) = &obj_expr.kind {
                    if let Some(result) = self.try_fast_array_index_assign(name, idx_expr, val.clone(), &env, line) {
                        return result;
                    }
                    // `'sync` fields: write straight into the block-shared backing
                    // array instead of this thread's own private env copy, so every
                    // other thread in the block observes it once they cross the next
                    // barrier. See `Interpreter::sync_fields`'s doc comment.
                    if let Some(shared) = self.sync_fields.get(name).cloned() {
                        let idx = self.eval_expr(idx_expr, Rc::clone(&env))?;
                        let i = self.expect_int(idx, line)?;
                        let mut arr = shared.lock().unwrap();
                        let pos = if i < 0 { arr.len() as i64 + i } else { i };
                        if pos < 0 || pos as usize >= arr.len() {
                            return Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line));
                        }
                        let Some(tv) = super::eval_gpu::to_thread_value(&val) else {
                            return Err(err("value is not valid 'sync field data", line));
                        };
                        arr[pos as usize] = tv;
                        return Ok(());
                    }
                }
                // Evaluate the object before the index — matches the real evaluation
                // order of `obj[idx] = val` in the transpiled Rust (and left-to-right
                // evaluation in general), so side effects in `obj`/`idx` fire in the
                // order the source implies.
                let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
                let idx = self.eval_expr(idx_expr, Rc::clone(&env))?;
                match obj {
                    Value::Array(arr_rc) => {
                        let mut arr = Value::rc_vec_into_owned(arr_rc);
                        let pos: usize = match idx {
                            Value::Index(IndexValue::Array(p)) => p,
                            other => {
                                let i = self.expect_int(other, line)?;
                                let i = if i < 0 { arr.len() as i64 + i } else { i };
                                if i < 0 || i as usize >= arr.len() {
                                    return Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line));
                                }
                                i as usize
                            }
                        };
                        if pos < arr.len() {
                            arr[pos] = Self::coerce_array_elem_literal(val, &arr[pos]);
                        }
                        self.assign_content(obj_expr, Value::Array(arr.into()), env, line)?;
                    }
                    Value::ByteArray(arr_rc) => {
                        if let Value::Uint8(b) = val {
                            let mut arr = Value::rc_bytes_into_owned(arr_rc);
                            let pos: usize = match idx {
                                Value::Index(IndexValue::Array(p)) => p,
                                other => {
                                    let i = self.expect_int(other, line)?;
                                    let i = if i < 0 { arr.len() as i64 + i } else { i };
                                    if i < 0 || i as usize >= arr.len() {
                                        return Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line));
                                    }
                                    i as usize
                                }
                            };
                            if pos < arr.len() { arr[pos] = b; }
                            self.assign_content(obj_expr, Value::ByteArray(arr.into()), env, line)?;
                        } else {
                            // Non-byte value: degrade to a plain Array (mirrors `push`'s fallback).
                            let mut arr = match Value::inflate_byte_array(&arr_rc) {
                                Value::Array(a) => Value::rc_vec_into_owned(a),
                                _ => unreachable!(),
                            };
                            let pos: usize = match idx {
                                Value::Index(IndexValue::Array(p)) => p,
                                other => {
                                    let i = self.expect_int(other, line)?;
                                    let i = if i < 0 { arr.len() as i64 + i } else { i };
                                    if i < 0 || i as usize >= arr.len() {
                                        return Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line));
                                    }
                                    i as usize
                                }
                            };
                            if pos < arr.len() { arr[pos] = val; }
                            self.assign_content(obj_expr, Value::Array(arr.into()), env, line)?;
                        }
                    }
                    Value::IntArray(arr_rc) => {
                        if let Value::Int(n) = val {
                            let mut arr = Value::rc_ints_into_owned(arr_rc);
                            let pos: usize = match idx {
                                Value::Index(IndexValue::Array(p)) => p,
                                other => {
                                    let i = self.expect_int(other, line)?;
                                    let i = if i < 0 { arr.len() as i64 + i } else { i };
                                    if i < 0 || i as usize >= arr.len() {
                                        return Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line));
                                    }
                                    i as usize
                                }
                            };
                            if pos < arr.len() { arr[pos] = n; }
                            self.assign_content(obj_expr, Value::IntArray(arr.into()), env, line)?;
                        } else {
                            // Non-int value: degrade to a plain Array (mirrors `push`'s fallback).
                            let mut arr = match Value::inflate_int_array(&arr_rc) {
                                Value::Array(a) => Value::rc_vec_into_owned(a),
                                _ => unreachable!(),
                            };
                            let pos: usize = match idx {
                                Value::Index(IndexValue::Array(p)) => p,
                                other => {
                                    let i = self.expect_int(other, line)?;
                                    let i = if i < 0 { arr.len() as i64 + i } else { i };
                                    if i < 0 || i as usize >= arr.len() {
                                        return Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line));
                                    }
                                    i as usize
                                }
                            };
                            if pos < arr.len() { arr[pos] = val; }
                            self.assign_content(obj_expr, Value::Array(arr.into()), env, line)?;
                        }
                    }
                    Value::FloatArray(arr_rc) => {
                        if let Value::Float64(f) = val {
                            let mut arr = Value::rc_floats_into_owned(arr_rc);
                            let pos: usize = match idx {
                                Value::Index(IndexValue::Array(p)) => p,
                                other => {
                                    let i = self.expect_int(other, line)?;
                                    let i = if i < 0 { arr.len() as i64 + i } else { i };
                                    if i < 0 || i as usize >= arr.len() {
                                        return Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line));
                                    }
                                    i as usize
                                }
                            };
                            if pos < arr.len() { arr[pos] = f; }
                            self.assign_content(obj_expr, Value::FloatArray(arr.into()), env, line)?;
                        } else {
                            // Non-float value: degrade to a plain Array (mirrors `push`'s fallback).
                            let mut arr = match Value::inflate_float_array(&arr_rc) {
                                Value::Array(a) => Value::rc_vec_into_owned(a),
                                _ => unreachable!(),
                            };
                            let pos: usize = match idx {
                                Value::Index(IndexValue::Array(p)) => p,
                                other => {
                                    let i = self.expect_int(other, line)?;
                                    let i = if i < 0 { arr.len() as i64 + i } else { i };
                                    if i < 0 || i as usize >= arr.len() {
                                        return Err(err(format!("array index {} out of bounds (len {})", i, arr.len()), line));
                                    }
                                    i as usize
                                }
                            };
                            if pos < arr.len() { arr[pos] = val; }
                            self.assign_content(obj_expr, Value::Array(arr.into()), env, line)?;
                        }
                    }
                    Value::Dict(mut pairs) => {
                        let key = match idx {
                            Value::Index(IndexValue::DictKey(k)) => *k,
                            other => other,
                        };
                        let mut found = false;
                        for (k, v) in &mut pairs {
                            if Value::key_eq(k, &key) {
                                *v = Self::coerce_array_elem_literal(val.clone(), v);
                                found = true;
                                break;
                            }
                        }
                        if !found {
                            let val = pairs.first()
                                .map(|(_, existing)| Self::coerce_array_elem_literal(val.clone(), existing))
                                .unwrap_or(val);
                            pairs.push((key, val));
                        }
                        self.assign_content(obj_expr, Value::Dict(pairs), env, line)?;
                    }
                    Value::Set(_) => {
                        return Err(err(
                            "cannot assign to a set element via index — \
                             set elements are their own keys; use remove() + add() instead",
                            line,
                        ));
                    }
                    Value::Object(ref inner_rc) => {
                        let type_name = inner_rc.borrow().type_name.clone();
                        let has_set = {
                            let g = self.global.borrow();
                            if let Some(Value::Struct { ref decl, .. }) = g.get(&type_name) {
                                decl.methods.iter().any(|m| m.name == "set")
                            } else {
                                false
                            }
                        };
                        if has_set {
                            let mut out_self = None;
                            self.call_method(obj.clone(), "set", vec![idx, val], line, &mut out_self)?;
                            if let Some(new_self) = out_self {
                                self.assign(obj_expr, new_self, env, line)?;
                            }
                            return Ok(());
                        }
                        return Err(err(format!("cannot index-assign on {}: method 'set' is not defined", type_name), line));
                    }
                    _ => return Err(err("cannot index-assign on non-array/dict", line)),
                }
                Ok(())
            }
            ExprKind::LabeledIndex(obj_expr, args) => {
                let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
                if let Value::Object(ref inner_rc) = obj {
                    let type_name = inner_rc.borrow().type_name.clone();
                    let has_set = {
                        let g = self.global.borrow();
                        if let Some(Value::Struct { ref decl, .. }) = g.get(&type_name) {
                            decl.methods.iter().any(|m| m.name == "set")
                        } else {
                            false
                        }
                    };
                    if has_set {
                        let mut arg_vals = self.eval_args(args, Rc::clone(&env))?;
                        arg_vals.push(val);
                        let mut out_self = None;
                        self.call_method(obj.clone(), "set", arg_vals, line, &mut out_self)?;
                        if let Some(new_self) = out_self {
                            self.assign(obj_expr, new_self, env, line)?;
                        }
                        return Ok(());
                    }
                    Err(err(format!("cannot index-assign on {}: method 'set' is not defined", type_name), line))
                } else {
                    Err(err("cannot index-assign on non-object", line))
                }
            }
            _ => Err(err("invalid assignment target", line)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assign_slice_range(
        &mut self,
        obj_expr: &Expr,
        start: Option<&Expr>,
        end: Option<&Expr>,
        inclusive: bool,
        val: Value,
        env: EnvRef,
        line: usize,
    ) -> Result<(), Signal> {
        let obj = self.eval_expr(obj_expr, Rc::clone(&env))?;
        let eval_bound = |this: &mut Self, expr: &Expr| -> Result<i64, Signal> {
            let v = this.eval_expr(expr, Rc::clone(&env))?;
            this.expect_int(v, line)
        };
        let resolve_bounds = |this: &mut Self, len: usize| -> Result<(usize, usize), Signal> {
            let len_i = len as i64;
            let resolve = |v: i64| -> usize {
                let i = if v < 0 { (len_i + v).max(0) } else { v.min(len_i) };
                i as usize
            };
            let lo = match start {
                Some(e) => resolve(eval_bound(this, e)?),
                None => 0,
            };
            let hi = match end {
                Some(e) => {
                    let r = resolve(eval_bound(this, e)?);
                    if inclusive { (r + 1).min(len) } else { r }
                }
                None => len,
            };
            Ok((lo.min(len), hi.min(len).max(lo.min(len))))
        };
        let to_values = |v: Value| -> Result<Vec<Value>, Signal> {
            match v {
                Value::Array(a) => Ok(a.to_vec()),
                Value::IntArray(a) => Ok(a.iter().map(|&n| Value::Int(n)).collect()),
                Value::FloatArray(a) => Ok(a.iter().map(|&f| Value::Float64(f)).collect()),
                Value::ByteArray(a) => Ok(a.iter().map(|&b| Value::Uint8(b)).collect()),
                other => Err(err(format!("cannot splice {} into array range", other.type_name()), line)),
            }
        };
        match obj {
            Value::Array(arr_rc) => {
                let (lo, hi) = resolve_bounds(self, arr_rc.len())?;
                let rep = to_values(val)?;
                let mut arr = Value::rc_vec_into_owned(arr_rc);
                arr.splice(lo..hi, rep);
                self.assign_content(obj_expr, Value::Array(arr.into()), env, line)
            }
            Value::IntArray(arr_rc) => {
                let (lo, hi) = resolve_bounds(self, arr_rc.len())?;
                let rep_vals = to_values(val)?;
                if rep_vals.iter().all(|v| matches!(v, Value::Int(_))) {
                    let rep: Vec<i64> = rep_vals.into_iter().map(|v| match v {
                        Value::Int(n) => n,
                        _ => unreachable!(),
                    }).collect();
                    let mut arr = Value::rc_ints_into_owned(arr_rc);
                    arr.splice(lo..hi, rep);
                    self.assign_content(obj_expr, Value::IntArray(arr.into()), env, line)
                } else {
                    let mut arr = match Value::inflate_int_array(&arr_rc) {
                        Value::Array(a) => Value::rc_vec_into_owned(a),
                        _ => unreachable!(),
                    };
                    arr.splice(lo..hi, rep_vals);
                    self.assign_content(obj_expr, Value::Array(arr.into()), env, line)
                }
            }
            Value::FloatArray(arr_rc) => {
                let (lo, hi) = resolve_bounds(self, arr_rc.len())?;
                let rep_vals = to_values(val)?;
                if rep_vals.iter().all(|v| matches!(v, Value::Float64(_))) {
                    let rep: Vec<f64> = rep_vals.into_iter().map(|v| match v {
                        Value::Float64(f) => f,
                        _ => unreachable!(),
                    }).collect();
                    let mut arr = Value::rc_floats_into_owned(arr_rc);
                    arr.splice(lo..hi, rep);
                    self.assign_content(obj_expr, Value::FloatArray(arr.into()), env, line)
                } else {
                    let mut arr = match Value::inflate_float_array(&arr_rc) {
                        Value::Array(a) => Value::rc_vec_into_owned(a),
                        _ => unreachable!(),
                    };
                    arr.splice(lo..hi, rep_vals);
                    self.assign_content(obj_expr, Value::Array(arr.into()), env, line)
                }
            }
            Value::ByteArray(arr_rc) => {
                let (lo, hi) = resolve_bounds(self, arr_rc.len())?;
                let rep_vals = to_values(val)?;
                if rep_vals.iter().all(|v| matches!(v, Value::Uint8(_))) {
                    let rep: Vec<u8> = rep_vals.into_iter().map(|v| match v {
                        Value::Uint8(b) => b,
                        _ => unreachable!(),
                    }).collect();
                    let mut arr = Value::rc_bytes_into_owned(arr_rc);
                    arr.splice(lo..hi, rep);
                    self.assign_content(obj_expr, Value::ByteArray(arr.into()), env, line)
                } else {
                    let mut arr = match Value::inflate_byte_array(&arr_rc) {
                        Value::Array(a) => Value::rc_vec_into_owned(a),
                        _ => unreachable!(),
                    };
                    arr.splice(lo..hi, rep_vals);
                    self.assign_content(obj_expr, Value::Array(arr.into()), env, line)
                }
            }
            other => Err(err(format!("cannot slice-assign on {}", other.type_name()), line)),
        }
    }

    /// Convert a value to its display string, honouring `as string:` conversions.
    /// Falls back to `format!("{}", val)` when no conversion is defined.
    pub(crate) fn display_value(&mut self, val: Value, line: usize) -> Result<String, Signal> {
        if matches!(&val, Value::Object(_) | Value::EnumVariant { .. }) {
            let str_ty = Type::Str;
            if let Ok(Value::Str(s)) = self.cast_value(val.clone(), &str_ty, line) { return Ok(s) }
        }
        Ok(format!("{}", val))
    }

    /// Handle `print`, `write`, and log-level builtins with `as string:` conversions.
    pub(crate) fn call_display_builtin(&mut self, name: &str, args: &[Value], line: usize) -> Eval {
        let output = if args.len() >= 2 {
            if let Value::Str(fmt) = &args[0] {
                // Format string mode: `print "{}", val` — same logic as macro_format
                // but using display_value for each positional argument.
                let fmt = fmt.clone();
                let mut result = String::new();
                let mut arg_iter = args.iter().skip(1);
                let mut chars = fmt.chars().peekable();
                while let Some(c) = chars.next() {
                    if c == '{' {
                        match chars.peek() {
                            Some('}') => {
                                chars.next();
                                let val = arg_iter.next().cloned().unwrap_or(Value::Nil);
                                result.push_str(&self.display_value(val, line)?);
                            }
                            Some(':') => {
                                let mut spec = String::new();
                                chars.next();
                                for ch in chars.by_ref() {
                                    if ch == '}' { break; }
                                    spec.push(ch);
                                }
                                let val = arg_iter.next().unwrap_or(&Value::Nil);
                                let formatted = match spec.as_str() {
                                    "?" | "#?" => format!("{:?}", val),
                                    "x"  => if let Value::Int(n) = val { format!("{:x}", n) } else { format!("{}", val) },
                                    "X"  => if let Value::Int(n) = val { format!("{:X}", n) } else { format!("{}", val) },
                                    "b"  => if let Value::Int(n) = val { format!("{:b}", n) } else { format!("{}", val) },
                                    "o"  => if let Value::Int(n) = val { format!("{:o}", n) } else { format!("{}", val) },
                                    "e"  => match val {
                                        Value::Float64(f) => format!("{:e}", f),
                                        Value::Float16(f) => format!("{:e}", f),
                                        Value::Float32(f) => format!("{:e}", f),
                                        _ => format!("{}", val),
                                    },
                                    "E"  => match val {
                                        Value::Float64(f) => format!("{:E}", f),
                                        Value::Float16(f) => format!("{:E}", f),
                                        Value::Float32(f) => format!("{:E}", f),
                                        _ => format!("{}", val),
                                    },
                                    _ => format!("{}", val),
                                };
                                result.push_str(&formatted);
                            }
                            Some('{') => {
                                chars.next();
                                result.push('{');
                            }
                            _ => result.push(c),
                        }
                    } else if c == '}' && chars.peek() == Some(&'}') {
                        chars.next();
                        result.push('}');
                    } else {
                        result.push(c);
                    }
                }
                result
            } else {
                // Multiple non-format-string args: space-separated
                let parts: Vec<String> = args.iter()
                    .map(|v| self.display_value(v.clone(), line))
                    .collect::<Result<_, _>>()?;
                parts.join(" ")
            }
        } else {
            // Single arg (or zero)
            let parts: Vec<String> = args.iter()
                .map(|v| self.display_value(v.clone(), line))
                .collect::<Result<_, _>>()?;
            parts.join(" ")
        };

        match name {
            "print"  => println!("{}", output),
            "write"  => print!("{}", output),
            "error"  => eprintln!("[ERROR] {}", output),
            "warn"   => eprintln!("[WARN] {}", output),
            "info"   => eprintln!("[INFO] {}", output),
            "debug"  => eprintln!("[DEBUG] {}", output),
            "trace"  => eprintln!("[TRACE] {}", output),
            _        => println!("{}", output),
        }
        Ok(Value::Nil)
    }

    #[allow(clippy::only_used_in_recursion)]
    pub(crate) fn cast_value(&mut self, val: Value, ty: &Type, line: usize) -> Eval {
        // Resolve aliases (int→Int, string→Str, etc.) before dispatching
        let resolved = self.resolve_type(ty);
        let ty = &resolved;

        // Check for an as_decl on the object's struct first — user-defined conversions
        // take priority over built-in casts.
        if let Value::Object(ref inner_rc) = val {
            let type_name = inner_rc.borrow().type_name.clone();
            let struct_val = self.global.borrow().get(&type_name);
            if let Some(Value::Struct { decl, captured }) = struct_val {
                if let Some(as_decl) = decl.conversions.iter().find(|a| {
                    type_matches(strip_qualifiers(&self.resolve_type(&a.ty)), strip_qualifiers(ty))
                }) {
                    let body = as_decl.body.clone();
                    let fn_env = Env::child(captured);
                    fn_env.borrow_mut().define_mut("self", val);
                    return self.eval_body_as_expr(&body, fn_env);
                }
            }
        }

        // Check for an as_decl on the enum variant's namespace.
        if let Value::EnumVariant { ref type_name, .. } = val {
            let ns = self.global.borrow().get(type_name);
            if let Some(Value::EnumNamespace { conversions, captured, .. }) = ns {
                if let Some(as_decl) = conversions.iter().find(|a| {
                    type_matches(strip_qualifiers(&self.resolve_type(&a.ty)), strip_qualifiers(ty))
                }) {
                    let body = as_decl.body.clone();
                    let fn_env = Env::child(captured);
                    fn_env.borrow_mut().define_mut("self", val);
                    return self.eval_body_as_expr(&body, fn_env);
                }
            }
        }

        // Fixed-point sources of a cast to int/float go through the exact integer
        // part / the nearest f64, then the ordinary numeric arms below
        // (`fixed -> int` truncates toward zero; docs/fixed-point-types.md).
        let val = match (&val, strip_qualifiers(ty)) {
            (Value::Fixed(raw, fmt), Type::Int | Type::Uint | Type::Uint8
                | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128) => Value::Int128(fmt.to_int(*raw)),
            (Value::Fixed(raw, fmt), Type::Float16 | Type::Float32 | Type::Float64) => Value::Float64(fmt.to_f64(*raw)),
            _ => val,
        };

        match ty {
            // Strip ownership qualifiers — `int` = Qualified(Int, Copy), etc.
            Type::Qualified(inner, _) => self.cast_value(val, inner, line),
            // `as fixedN_M`: fixed->fixed shifts by the difference of M, int->fixed is
            // exact, float->fixed truncates toward zero. Anything that does not fit
            // (or NaN/inf) is `nil`, like every other narrowing cast.
            Type::Fixed(to) => {
                let raw = match &val {
                    Value::Fixed(raw, from) => from.convert_to(*raw, to),
                    Value::Float64(f) => to.from_f64_trunc(*f),
                    Value::Float32(f) => to.from_f64_trunc(*f as f64),
                    Value::Float16(f) => to.from_f64_trunc(f.to_f64()),
                    Value::Bool(b) => to.from_int(*b as i128),
                    other => numeric_as_i128(other).and_then(|i| to.from_int(i)),
                };
                Ok(raw.map(|r| Value::Fixed(r, *to)).unwrap_or(Value::Nil))
            }
            // `as int`/`as uint8`/`as int32`/... — every numeric kind is a valid source for
            // every other numeric kind's cast target (mirrors Rust's own `as` cast, which is
            // exactly the escape hatch users reach for since direct arithmetic between two
            // *distinct* fixed-width kinds is otherwise a type error). One macro arm covers
            // the full 13x13 matrix (12 numeric kinds + bool/string) instead of hand-listing
            // each pair, using `TryFrom` (implemented by std for every integer-width pair).
            Type::Int | Type::Uint | Type::Uint8
                | Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128 => {
                macro_rules! cast_to {
                    ($Variant:ident, $ty:ty) => {
                        Ok(match val {
                            Value::Int(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Uint(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Uint8(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Int8(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Int16(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Int32(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Int64(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Int128(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Uint16(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Uint32(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Uint64(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Uint128(n) => <$ty>::try_from(n).map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Float64(f) => {
                                if f >= <$ty>::MIN as f64 && f <= <$ty>::MAX as f64 { Value::$Variant(f as $ty) } else { Value::Nil }
                            }
                            Value::Float16(f) => {
                                let f = f.to_f32();
                                if f as f64 >= <$ty>::MIN as f64 && f as f64 <= <$ty>::MAX as f64 { Value::$Variant(f as $ty) } else { Value::Nil }
                            }
                            Value::Float32(f) => {
                                if f as f64 >= <$ty>::MIN as f64 && f as f64 <= <$ty>::MAX as f64 { Value::$Variant(f as $ty) } else { Value::Nil }
                            }
                            Value::Str(ref s) => s.trim().parse::<$ty>().map(Value::$Variant).unwrap_or(Value::Nil),
                            Value::Bool(b) => Value::$Variant(if b { 1 as $ty } else { 0 as $ty }),
                            _ => Value::Nil,
                        })
                    };
                }
                match ty {
                    Type::Int => cast_to!(Int, i64),
                    Type::Uint => cast_to!(Uint, u64),
                    Type::Uint8 => cast_to!(Uint8, u8),
                    Type::Int8 => cast_to!(Int8, i8),
                    Type::Int16 => cast_to!(Int16, i16),
                    Type::Int32 => cast_to!(Int32, i32),
                    Type::Int64 => cast_to!(Int64, i64),
                    Type::Int128 => cast_to!(Int128, i128),
                    Type::Uint16 => cast_to!(Uint16, u16),
                    Type::Uint32 => cast_to!(Uint32, u32),
                    Type::Uint64 => cast_to!(Uint64, u64),
                    Type::Uint128 => cast_to!(Uint128, u128),
                    _ => unreachable!(),
                }
            }
            Type::Float64 => match val {
                Value::Float16(f) => Ok(Value::Float64(f.to_f32() as f64)),
                Value::Float64(f) => Ok(Value::Float64(f)),
                Value::Float32(f) => Ok(Value::Float64(f as f64)),
                Value::Int(n) => Ok(Value::Float64(n as f64)),
                Value::Uint(n) => Ok(Value::Float64(n as f64)),
                Value::Uint8(n) => Ok(Value::Float64(n as f64)),
                Value::Int8(n) => Ok(Value::Float64(n as f64)),
                Value::Int16(n) => Ok(Value::Float64(n as f64)),
                Value::Int32(n) => Ok(Value::Float64(n as f64)),
                Value::Int64(n) => Ok(Value::Float64(n as f64)),
                Value::Int128(n) => Ok(Value::Float64(n as f64)),
                Value::Uint16(n) => Ok(Value::Float64(n as f64)),
                Value::Uint32(n) => Ok(Value::Float64(n as f64)),
                Value::Uint64(n) => Ok(Value::Float64(n as f64)),
                Value::Uint128(n) => Ok(Value::Float64(n as f64)),
                Value::Str(s) => Ok(s.trim().parse::<f64>().map(Value::Float64).unwrap_or(Value::Nil)),
                _ => Ok(Value::Nil),
            },
            // `as float32` — bit-truncating narrowing from float64 (Rust `as f32`
            // semantics: silent precision loss, overflow saturates to infinity —
            // docs/float-width-types.md §4, no stricter checked narrowing invented here).
            Type::Float16 => {
                let f = match val {
                    Value::Float16(f) => return Ok(Value::Float16(f)),
                    Value::Float32(f) => f,
                    Value::Float64(f) => f as f32,
                    Value::Int(n) => n as f32,
                    Value::Uint(n) => n as f32,
                    Value::Uint8(n) => n as f32,
                    Value::Int8(n) => n as f32,
                    Value::Int16(n) => n as f32,
                    Value::Int32(n) => n as f32,
                    Value::Int64(n) => n as f32,
                    Value::Int128(n) => n as f32,
                    Value::Uint16(n) => n as f32,
                    Value::Uint32(n) => n as f32,
                    Value::Uint64(n) => n as f32,
                    Value::Uint128(n) => n as f32,
                    Value::Bool(n) => if n { 1.0 } else { 0.0 },
                    Value::Str(s) => return Ok(s.trim().parse::<f32>().ok()
                        .map(|v| Value::Float16(half::f16::from_f32(v))).unwrap_or(Value::Nil)),
                    _ => return Ok(Value::Nil),
                };
                Ok(Value::Float16(half::f16::from_f32(f)))
            }
            Type::Float32 => match val {
                Value::Float16(f) => Ok(Value::Float32(f.to_f32())),
                Value::Float32(f) => Ok(Value::Float32(f)),
                Value::Float64(f) => Ok(Value::Float32(f as f32)),
                Value::Int(n) => Ok(Value::Float32(n as f32)),
                Value::Uint(n) => Ok(Value::Float32(n as f32)),
                Value::Uint8(n) => Ok(Value::Float32(n as f32)),
                Value::Int8(n) => Ok(Value::Float32(n as f32)),
                Value::Int16(n) => Ok(Value::Float32(n as f32)),
                Value::Int32(n) => Ok(Value::Float32(n as f32)),
                Value::Int64(n) => Ok(Value::Float32(n as f32)),
                Value::Int128(n) => Ok(Value::Float32(n as f32)),
                Value::Uint16(n) => Ok(Value::Float32(n as f32)),
                Value::Uint32(n) => Ok(Value::Float32(n as f32)),
                Value::Uint64(n) => Ok(Value::Float32(n as f32)),
                Value::Uint128(n) => Ok(Value::Float32(n as f32)),
                Value::Str(s) => Ok(s.trim().parse::<f32>().map(Value::Float32).unwrap_or(Value::Nil)),
                _ => Ok(Value::Nil),
            },
            Type::Str => Ok(Value::Str(format!("{}", val))),
            Type::Bool => match val {
                Value::Bool(b) => Ok(Value::Bool(b)),
                _ => Ok(Value::Nil),
            },
            // `x as T?` — cast to the inner type; Nil is returned on failure.
            Type::Optional(inner) => self.cast_value(val, inner, line),
            // `n as A` where `A` is a user struct/enum and `n` holds a struct/enum value (the
            // dynamic type behind a trait object): a checked downcast — the value itself when
            // its runtime type is `A`, `nil` otherwise (docs/book.md, "Downcasting a trait
            // object"). Anything that is not a user type on both sides stays a no-op.
            // (A single-letter struct name such as `A` parses as `TypeParam`; an unbound one
            // reaches here unchanged, so it is treated as the named type.)
            Type::Named(target) | Type::TypeParam(target) => {
                let runtime = match &val {
                    Value::Object(rc) => Some(rc.borrow().type_name.clone()),
                    Value::EnumVariant { type_name, .. } => Some(type_name.clone()),
                    _ => None,
                };
                let target_is_user_type = runtime.is_some()
                    && matches!(self.global.borrow().get(target), Some(Value::Struct { .. } | Value::EnumNamespace { .. }));
                match runtime {
                    Some(rt) if target_is_user_type && rt != *target => Ok(Value::Nil),
                    _ => Ok(val),
                }
            }
            _ => Ok(val),
        }
    }

    /// Matches `pattern` against `value`, collecting bound names into `bindings`.
    ///
    /// `mut_names` collects the subset of those names that are bound directly
    /// to an enum variant field declared `mut Type` (see docs/book.md
    /// for the modifier itself) — the caller should `mark_content_mutable` each
    /// one on the arm's child env once bound, so `def` methods can be called
    /// through them (mirrors how `let`/param binding already does this for a
    /// `mut`-qualified type). Struct destructuring (`Point(x, y)`) never adds to
    /// `mut_names` — struct fields don't parse `mut Type` yet, only enum variant
    /// fields do (an accidental side effect of the generic `mut`-prefix type
    /// parser, not yet a deliberately supported struct feature).
    pub(crate) fn match_pattern(&self, pattern: &Pattern, value: &Value, bindings: &mut HashMap<String, Value>, mut_names: &mut HashSet<String>) -> bool {
        match pattern {
            Pattern::Wildcard => true,
            Pattern::Bind(name) => {
                bindings.insert(name.clone(), value.clone());
                true
            }
            Pattern::Lit(lit) => match (lit, value) {
                (LitPattern::Int(n), Value::Int(v)) => n == v,
                // For NaN: treat NaN == NaN as true (pattern matching, not arithmetic).
                (LitPattern::Float(f), Value::Float64(v)) => (f.is_nan() && v.is_nan()) || f == v,
                (LitPattern::Float(f), Value::Float16(v)) => (f.is_nan() && v.is_nan()) || *f == v.to_f32() as f64,
                (LitPattern::Float(f), Value::Float32(v)) => (f.is_nan() && v.is_nan()) || *f == *v as f64,
                (LitPattern::Str(s), Value::Str(v)) => s == v,
                (LitPattern::Bool(b), Value::Bool(v)) => b == v,
                (LitPattern::Nil, Value::Nil) => true,
                _ => false,
            },
            Pattern::None => matches!(value, Value::Nil),
            Pattern::Some(inner) => {
                match value {
                    // User-defined enum variant named "Some"/"some" — treat like
                    // a variant match: bind the inner pattern to the payload field(s).
                    Value::EnumVariant { variant, fields, .. }
                        if variant == "Some" || variant == "some" =>
                    {
                        if fields.len() == 1 {
                            self.match_pattern(inner, &fields[0], bindings, mut_names)
                        } else if fields.is_empty() {
                            // Bare variant Some (no payload) — wildcard always matches
                            matches!(inner.as_ref(), Pattern::Wildcard)
                        } else {
                            false
                        }
                    }
                    // Boring Optional: nil does not match Some
                    Value::Nil => false,
                    // Any other non-nil value: unwrap into inner pattern
                    _ => self.match_pattern(inner, value, bindings, mut_names),
                }
            }
            Pattern::Variant(name, sub_pats) => {
                // `Some(x)` / `None` parses as Variant("Some"/"None", ...) — treat as an
                // Option unwrap ONLY when the value is not a real enum variant named "Some"/"None".
                // If it *is* a real enum variant with that name, fall through to normal matching.
                let value_is_enum_with_name = matches!(value,
                    Value::EnumVariant { variant: v, .. } if v == name.as_str()
                );
                if !value_is_enum_with_name {
                    if (name == "Some" || name == "some") && sub_pats.len() == 1 {
                        return if matches!(value, Value::Nil) {
                            false
                        } else {
                            self.match_pattern(&sub_pats[0], value, bindings, mut_names)
                        };
                    }
                    if (name == "None" || name == "none") && sub_pats.is_empty() {
                        return matches!(value, Value::Nil);
                    }
                }
                match value {
                    Value::EnumVariant { type_name, variant, fields, .. } => {
                        // Qualified pattern `TypeName::Variant` (from `TypeName.Variant` in source)
                        // or bare `Variant` — both must match the enum variant.
                        let name_matches = if let Some((enum_ty, var_name)) = name.split_once("::") {
                            // `Slot<actor>::Full`: the qualifier arguments of a qualifier-generic enum
                            // are erased at run time.
                            let enum_ty = enum_ty.split('<').next().unwrap_or(enum_ty);
                            type_name == enum_ty && variant == var_name
                        } else {
                            variant == name
                        };
                        if !name_matches { return false; }
                        // Arity check: bare `Variant` (no sub-pats) must match a no-field variant.
                        // `Variant(a, b)` must match the exact field count.
                        // Without this, `Color.Red` would match `Red(1, 2)` — wrong.
                        if sub_pats.is_empty() && !fields.is_empty() { return false; }
                        if !sub_pats.is_empty() && sub_pats.len() != fields.len() { return false; }
                        // Declared field types for this variant, if the enum is known —
                        // used only to flag `mut`-qualified fields bound bare (`Pattern::Bind`)
                        // directly at this level into `mut_names`.
                        let field_decls = self.enums.get(type_name.as_str())
                            .and_then(|decl| decl.variants.iter().find(|v| &v.name == variant))
                            .map(|v| &v.fields);
                        for (i, (pat, field_val)) in sub_pats.iter().zip(fields.iter()).enumerate() {
                            if let (Pattern::Bind(bname), Some(fields_decl)) = (pat, field_decls) {
                                if fields_decl.get(i).map(|f| f.ty.grants_mut()).unwrap_or(false) {
                                    mut_names.insert(bname.clone());
                                }
                            }
                            if !self.match_pattern(pat, field_val, bindings, mut_names) {
                                return false;
                            }
                        }
                        true
                    }
                    Value::Object(inner_rc) => {
                        // Struct destructuring: `Point(x, y)` matches a Point object,
                        // binding sub-patterns positionally to fields in declaration order.
                        let inner = inner_rc.borrow();
                        if inner.type_name != *name { return false; }
                        if sub_pats.len() != inner.fields.len() && !sub_pats.is_empty() { return false; }
                        for (pat, (_, field_val)) in sub_pats.iter().zip(inner.fields.iter()) {
                            if !self.match_pattern(pat, field_val, bindings, mut_names) {
                                return false;
                            }
                        }
                        true
                    }
                    _ => false,
                }
            }
            Pattern::Tuple(sub_pats) => {
                let owned;
                let elems: &[Value] = match value {
                    Value::Tuple(v) => v,
                    Value::Array(v) => v,
                    Value::IntArray(v) => { owned = v.iter().map(|&n| Value::Int(n)).collect::<Vec<_>>(); &owned }
                    Value::FloatArray(v) => { owned = v.iter().map(|&f| Value::Float64(f)).collect::<Vec<_>>(); &owned }
                    _ => return false,
                };
                if sub_pats.len() != elems.len() { return false; }
                for (pat, elem) in sub_pats.iter().zip(elems.iter()) {
                    if !self.match_pattern(pat, elem, bindings, mut_names) {
                        return false;
                    }
                }
                true
            }
        }
    }

    // ─── Ownership qualifier check ──────────────────────────────────────────

    /// Recursively verify that every user-defined named type (struct / enum) in a
    /// type annotation carries an explicit ownership qualifier.
    ///
    /// Validates that a type annotation is well-formed under boring's ownership model.
    ///
    /// With the new semantics (`T` = stack-owned, `T&` = borrow):
    ///
    /// Acceptable:
    ///   `User`         → Named("User")                     ✓  stack-owned (default)
    ///   `User&`        → Qualified(Named("User"), Borrow)  ✓  borrow (&User in Rust)
    ///   `User'`        → Qualified(Named("User"), Owned)   ✓  heap-owned (Box<User>)
    ///   `User'auto`    → Qualified(Named("User"), Auto)    ✓  Rc<User>
    ///   `User'shared`  → Qualified(Named("User"), Task)    ✓  Arc<User>
    ///   `User'?`       → Optional(Qualified(...))          ✓
    ///   `string`       → resolves to Qualified(Str, Task)  ✓  (primitive alias)
    ///   `int`          → resolves to Qualified(Int, Copy)  ✓
    ///   `T`, `K`       → TypeParam, deferred               ✓
    ///
    /// Not acceptable:
    ///   `Int` (bare)   → use `int` alias                   ✗
    ///   `Float` (bare) → use `float` alias                 ✗
    pub(crate) fn check_type_has_qualifier(&self, ty: &Type, line: usize) -> Result<(), Signal> {
        // Resolve aliases first (int → Qualified(Int,Copy), String → Str, …)
        let resolved = self.resolve_type(ty);
        self.check_resolved_qualifier(&resolved, line)
    }

    pub(crate) fn check_resolved_qualifier(&self, ty: &Type, line: usize) -> Result<(), Signal> {
        match ty {
            // Special types — always OK
            Type::Nil | Type::Void | Type::Never => Ok(()),

            // Bare primitive types: stack-allocated by default, always valid.
            Type::Int | Type::Uint | Type::Uint8 | Type::Float16 | Type::Fixed(_) | Type::Float32 | Type::Float64 | Type::Bool => Ok(()),
            Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128 => Ok(()),
            // Bare String without qualifier: requires explicit qualification.
            Type::Str => Err(err("use 'string' instead of bare 'String' (which has no ownership qualifier)", line)),

            // Type parameters — resolved later, skip
            Type::TypeParam(_) | Type::QualArg(_) => Ok(()),

            // Explicitly qualified — ownership is stated; no need to recurse into inner
            Type::Qualified(_, _) => Ok(()),

            // Bare named type → stack-owned (the default in boring).
            // `Dog d` = `Dog` on the stack, same as Rust's default.
            // Use `Dog&` for a borrow, `Dog'owned` for Box<Dog>.
            Type::Named(_) => Ok(()),

            // Optional — check the wrapped type
            Type::Optional(inner) => self.check_resolved_qualifier(inner, line),

            // Collection element / key / value types
            Type::Array(elem) | Type::ArrayN(elem, _) | Type::ArrayNExpr(elem, _) | Type::Set(elem) => self.check_resolved_qualifier(elem, line),
            Type::LabeledArray(elem, _) => self.check_resolved_qualifier(elem, line),
            Type::ConstInt(_) => Ok(()),
            Type::Dict(k, v) => {
                self.check_resolved_qualifier(k, line)?;
                self.check_resolved_qualifier(v, line)
            }
            Type::Tuple(elems) => {
                for e in elems { self.check_resolved_qualifier(e, line)?; }
                Ok(())
            }

            // Function types — check param and return types
            Type::Fn(ret, params, _, _, _) => {
                if let Some(r) = ret { self.check_resolved_qualifier(r, line)?; }
                for p in params { self.check_resolved_qualifier(p, line)?; }
                Ok(())
            }

            // Generic applications — check type arguments
            Type::Generic(_, args) => {
                for a in args { self.check_resolved_qualifier(a, line)?; }
                Ok(())
            }

            // impl Trait — transparent, delegate to inner type
            Type::Dyn(inner) | Type::Impl(inner) => self.check_resolved_qualifier(inner, line),

            // Associated type reference — no ownership qualifier needed (resolved later)
            Type::SelfAssoc(_) | Type::AssocOf(_, _) => Ok(()),

            // `mut Type` — a Boring-only permission, no ownership qualifier of its
            // own; check the wrapped type.
            Type::Mut(inner) => self.check_resolved_qualifier(inner, line),
        }
    }

    // ─── Type helpers ───────────────────────────────────────────────────────

    pub(crate) fn expect_bool(&self, val: Value, line: usize) -> Result<bool, Signal> {
        match val {
            Value::Bool(b) => Ok(b),
            other => Err(err(format!("expected Bool, got {}", other.type_name()), line)),
        }
    }

    pub(crate) fn expect_int(&self, val: Value, line: usize) -> Result<i64, Signal> {
        match val {
            Value::Int(n)  => Ok(n),
            Value::Uint(n) => Ok(n as i64),
            Value::Uint8(n) => Ok(n as i64),
            Value::Int8(n) => Ok(n as i64),
            Value::Int16(n) => Ok(n as i64),
            Value::Int32(n) => Ok(n as i64),
            Value::Int64(n) => Ok(n),
            Value::Int128(n) => Ok(n as i64),
            Value::Uint16(n) => Ok(n as i64),
            Value::Uint32(n) => Ok(n as i64),
            Value::Uint64(n) => Ok(n as i64),
            Value::Uint128(n) => Ok(n as i64),
            other => Err(err(format!("expected Int, got {}", other.type_name()), line)),
        }
    }

    pub(crate) fn expect_str(&self, val: Value, line: usize) -> Result<String, Signal> {
        match val {
            Value::Str(s) => Ok(s),
            other => Err(err(format!("expected Str, got {}", other.type_name()), line)),
        }
    }

    // ─── Generics helpers ──────────────────────────────────────────────────────

    /// Infer the boring type of a runtime value.
    pub(crate) fn type_of_value(val: &Value) -> Type {
        match val {
            Value::Int(_)   => Type::Int,
            Value::Uint(_)  => Type::Uint,
            Value::Uint8(_) => Type::Uint8,
            Value::Int8(_)  => Type::Int8,
            Value::Int16(_) => Type::Int16,
            Value::Int32(_) => Type::Int32,
            Value::Int64(_) => Type::Int64,
            Value::Int128(_) => Type::Int128,
            Value::Uint16(_) => Type::Uint16,
            Value::Uint32(_) => Type::Uint32,
            Value::Uint64(_) => Type::Uint64,
            Value::Uint128(_) => Type::Uint128,
            Value::Float16(_) => Type::Float16,
            Value::Float32(_) => Type::Float32,
            Value::Float64(_) => Type::Float64,
            Value::Str(_)   => Type::Str,
            Value::Bool(_)  => Type::Bool,
            Value::Nil      => Type::Nil,
            Value::Void     => Type::Void,
            Value::Array(elems) => {
                let elem_ty = elems.first().map(Self::type_of_value).unwrap_or(Type::Nil);
                Type::Array(Box::new(elem_ty))
            }
            Value::ByteArray(_) => Type::Array(Box::new(Type::Uint8)),
            Value::IntArray(_) => Type::Array(Box::new(Type::Int)),
            Value::FloatArray(_) => Type::Array(Box::new(Type::Float64)),
            Value::Tuple(elems) => Type::Tuple(elems.iter().map(Self::type_of_value).collect()),
            Value::Dict(pairs) => {
                let k = pairs.first().map(|(k, _)| Self::type_of_value(k)).unwrap_or(Type::Nil);
                let v = pairs.first().map(|(_, v)| Self::type_of_value(v)).unwrap_or(Type::Nil);
                Type::Dict(Box::new(k), Box::new(v))
            }
            Value::Set(elems) => {
                let elem_ty = elems.first().map(Self::type_of_value).unwrap_or(Type::Nil);
                Type::Set(Box::new(elem_ty))
            }
            Value::Object(inner) => Type::Named(inner.borrow().type_name.clone()),
            Value::EnumVariant { type_name, .. } => Type::Named(type_name.clone()),
            Value::Future(_)  => Type::Generic("Future".into(), vec![]),
            Value::Range { .. } => Type::Named("Range".into()),
            _                 => Type::Named("_".into()),
        }
    }

    /// Recursively unify `param_ty` (a type annotation that may contain TypeParam / Named-as-param)
    /// with `actual_ty` (the runtime type of the actual argument) to extract bindings.
    /// Only names that appear in `type_params` (the function/struct's declared params) are bound.
    pub(crate) fn infer_from_type_params(
        type_params: &[String],
        param_ty: &Type,
        actual_ty: &Type,
        bindings: &mut HashMap<String, Type>,
    ) {
        match param_ty {
            // TypeParam("T") or Named("T") where T is in the declared type params list.
            // Guard: don't store a self-referential binding (T → Named("T")) — that would
            // cause resolve_type to loop forever when it finds the binding and re-resolves it.
            Type::TypeParam(name) if type_params.contains(name) => {
                let is_self_ref = matches!(actual_ty, Type::TypeParam(n) | Type::Named(n) if n == name);
                if !is_self_ref {
                    bindings.entry(name.clone()).or_insert_with(|| actual_ty.clone());
                }
            }
            Type::Named(name) if type_params.contains(name) => {
                let is_self_ref = matches!(actual_ty, Type::TypeParam(n) | Type::Named(n) if n == name);
                if !is_self_ref {
                    bindings.entry(name.clone()).or_insert_with(|| actual_ty.clone());
                }
            }
            Type::Optional(inner) => {
                // T? with a nil argument tells us nothing about T — skip to avoid
                // incorrectly binding T = Nil when another param will provide the real type.
                if matches!(actual_ty, Type::Nil) { return; }
                let inner_actual = match actual_ty {
                    Type::Optional(i) => i.as_ref().clone(),
                    other              => other.clone(),
                };
                Self::infer_from_type_params(type_params, inner, &inner_actual, bindings);
            }
            Type::Array(elem)   => {
                if let Type::Array(ae) = actual_ty {
                    Self::infer_from_type_params(type_params, elem, ae, bindings);
                }
            }
            Type::Set(elem)     => {
                if let Type::Set(ae) = actual_ty {
                    Self::infer_from_type_params(type_params, elem, ae, bindings);
                }
            }
            Type::Dict(k, v)    => {
                if let Type::Dict(ak, av) = actual_ty {
                    Self::infer_from_type_params(type_params, k, ak, bindings);
                    Self::infer_from_type_params(type_params, v, av, bindings);
                }
            }
            Type::Tuple(elems)  => {
                if let Type::Tuple(aelems) = actual_ty {
                    for (e, a) in elems.iter().zip(aelems.iter()) {
                        Self::infer_from_type_params(type_params, e, a, bindings);
                    }
                }
            }
            Type::Qualified(inner, _) => {
                // Strip qualifier and recurse (e.g. T'copy → T)
                Self::infer_from_type_params(type_params, inner, actual_ty, bindings);
            }
            Type::Generic(name, param_args) => {
                // Generic<A, B, ...> matched against Generic<X, Y, ...>
                if let Type::Generic(aname, actual_args) = actual_ty {
                    if name == aname && param_args.len() == actual_args.len() {
                        for (p, a) in param_args.iter().zip(actual_args.iter()) {
                            Self::infer_from_type_params(type_params, p, a, bindings);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Infer type-parameter bindings for a generic struct from its instantiated field values.
    pub(crate) fn infer_struct_type_params(decl: &StructDecl, obj_fields: &[(String, Value)]) -> HashMap<String, Type> {
        let mut bindings = HashMap::new();
        if decl.type_params.is_empty() { return bindings; }
        for field_decl in &decl.fields {
            if let Some((_, val)) = obj_fields.iter().find(|(n, _)| n == &field_decl.name) {
                Self::infer_from_type_params(
                    &decl.type_params,
                    &field_decl.ty,
                    &Self::type_of_value(val),
                    &mut bindings,
                );
            }
        }
        bindings
    }

    /// Verify that each `where T as Trait` constraint is satisfied by the inferred concrete type.
    /// Primitives (Int, Float, Str, Bool) skip enforcement — they are assumed to satisfy any trait.
    pub(crate) fn check_where_clause(
        &self,
        where_clause: &[(String, String)],
        bindings: &HashMap<String, Type>,
        line: usize,
    ) -> Result<(), Signal> {
        for (param, trait_name) in where_clause {
            let Some(concrete_ty) = bindings.get(param) else { continue };
            let base = strip_qualifiers(concrete_ty);
            // Primitives are assumed to satisfy any constraint
            match base {
                Type::Int | Type::Uint | Type::Uint8 | Type::Float64 | Type::Str | Type::Bool => continue,
                Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
                    | Type::Uint16 | Type::Uint32 | Type::Uint64 | Type::Uint128 => continue,
                _ => {}
            }
            let type_name = match base {
                Type::Named(n) => n.as_str(),
                _ => continue, // complex / anonymous types — skip
            };
            // Check if the struct satisfies the trait:
            // 1. Explicit protocols declaration in struct header
            // 2. Explicit conformance block
            // 3. Qualified method (e.g. `def Trait.method()`)
            // 4. Structural: all required trait methods are present in the struct
            let struct_val = self.global.borrow().get(type_name);
            let has_trait = match struct_val {
                Some(Value::Struct { decl, .. }) => {
                    if decl.protocols.iter().any(|p| p == trait_name) || decl.methods.iter().any(|m| m.qualifier.as_deref() == Some(trait_name.as_str())) { true }
                    else {
                        // Structural: check all trait method signatures exist in struct methods
                        if let Some(trait_decl) = self.traits.get(trait_name.as_str()) {
                            let struct_method_names: std::collections::HashSet<&str> =
                                decl.methods.iter().map(|m| m.name.as_str()).collect();
                            trait_decl.signatures.iter().all(|sig| struct_method_names.contains(sig.name.as_str()))
                        } else {
                            false
                        }
                    }
                }
                Some(Value::EnumNamespace { methods, protocols, .. }) => {
                    if protocols.iter().any(|p| p == trait_name) || methods.iter().any(|m| m.qualifier.as_deref() == Some(trait_name.as_str())) { true }
                    else {
                        if let Some(trait_decl) = self.traits.get(trait_name.as_str()) {
                            let method_names: std::collections::HashSet<&str> =
                                methods.iter().map(|m| m.name.as_str()).collect();
                            trait_decl.signatures.iter().all(|sig| method_names.contains(sig.name.as_str()))
                        } else {
                            false
                        }
                    }
                }
                _ => false,
            };
            if !has_trait {
                return Err(err(
                    format!("type '{}' does not conform to trait '{}'", type_name, trait_name),
                    line,
                ));
            }
        }
        Ok(())
    }

    // ─── Built-in `fs` module ─────────────────────────────────────────────────
    //
    // `fs.read("path")`, `fs.write(...)`, etc.  Uses synchronous std::fs in the
    // interpreter (no async runtime).  Errors are surfaced as Signal::Exception.

    pub(crate) fn call_fs_method(&mut self, method: &str, args: Vec<Value>, line: usize) -> Eval {
        // Helper: extract string argument at position `idx`.
        macro_rules! str_arg {
            ($idx:expr) => {
                match args.get($idx) {
                    Some(Value::Str(s)) => s.clone(),
                    Some(v) => format!("{}", v),
                    None => return Err(err(
                        format!("fs.{}: missing argument {}", method, $idx), line)),
                }
            };
        }
        macro_rules! fs_err {
            ($e:expr) => {
                return Err(Signal::Exception(Value::Str(format!("{}", $e))))
            };
        }

        match method {
            "read" => {
                let path = str_arg!(0);
                match std::fs::read_to_string(&path) {
                    Ok(s)  => Ok(Value::Str(s)),
                    Err(e) => fs_err!(e),
                }
            }
            "readLines" => {
                let path = str_arg!(0);
                match std::fs::read_to_string(&path) {
                    Ok(s) => {
                        let lines = s.lines()
                            .map(|l| Value::Str(l.to_string()))
                            .collect::<Vec<_>>();
                        Ok(Value::Array(lines.into()))
                    }
                    Err(e) => fs_err!(e),
                }
            }
            "write" => {
                let path    = str_arg!(0);
                let content = str_arg!(1);
                match std::fs::write(&path, content.as_bytes()) {
                    Ok(())  => Ok(Value::Void),
                    Err(e)  => fs_err!(e),
                }
            }
            "append" => {
                use std::io::Write as _;
                let path    = str_arg!(0);
                let content = str_arg!(1);
                let result = std::fs::OpenOptions::new()
                    .append(true).create(true).open(&path)
                    .and_then(|mut f| f.write_all(content.as_bytes()));
                match result {
                    Ok(())  => Ok(Value::Void),
                    Err(e)  => fs_err!(e),
                }
            }
            "exists" => {
                let path = str_arg!(0);
                Ok(Value::Bool(std::path::Path::new(&path).exists()))
            }
            "isDir" => {
                let path = str_arg!(0);
                Ok(Value::Bool(std::path::Path::new(&path).is_dir()))
            }
            "isFile" => {
                let path = str_arg!(0);
                Ok(Value::Bool(std::path::Path::new(&path).is_file()))
            }
            "mkdir" => {
                let path = str_arg!(0);
                match std::fs::create_dir_all(&path) {
                    Ok(())  => Ok(Value::Void),
                    Err(e)  => fs_err!(e),
                }
            }
            "remove" => {
                let path = str_arg!(0);
                // Try file first; fall back to directory tree.
                let result = std::fs::remove_file(&path)
                    .or_else(|_| std::fs::remove_dir_all(&path));
                match result {
                    Ok(())  => Ok(Value::Void),
                    Err(e)  => fs_err!(e),
                }
            }
            "rename" | "move" => {
                let from = str_arg!(0);
                let to   = str_arg!(1);
                match std::fs::rename(&from, &to) {
                    Ok(())  => Ok(Value::Void),
                    Err(e)  => fs_err!(e),
                }
            }
            "copy" => {
                let from = str_arg!(0);
                let to   = str_arg!(1);
                match std::fs::copy(&from, &to) {
                    Ok(_)   => Ok(Value::Void),
                    Err(e)  => fs_err!(e),
                }
            }
            "list" => {
                let path = str_arg!(0);
                match std::fs::read_dir(&path) {
                    Ok(rd) => {
                        let mut entries = Vec::new();
                        for entry in rd {
                            match entry {
                                Ok(e) => entries.push(Value::Str(
                                    e.file_name().to_string_lossy().to_string())),
                                Err(e) => fs_err!(e),
                            }
                        }
                        Ok(Value::Array(entries.into()))
                    }
                    Err(e) => fs_err!(e),
                }
            }
            "readBytes" => {
                let path = str_arg!(0);
                match std::fs::read(&path) {
                    // Packed `ByteArray`, not one `Value::Uint8` per byte — a
                    // several-hundred-MB file used to need a `Vec<Value>` at
                    // ~352 bytes/element (hundreds of GB) to hold it. See
                    // `Value::ByteArray`'s doc comment.
                    Ok(bytes) => Ok(Value::ByteArray(Rc::new(bytes))),
                    Err(e) => fs_err!(e),
                }
            }
            "writeBytes" => {
                let path = str_arg!(0);
                let bytes = match args.get(1) {
                    Some(Value::ByteArray(arr)) => (**arr).clone(),
                    Some(Value::Array(arr)) => {
                        let mut out = Vec::with_capacity(arr.len());
                        for v in arr.iter() {
                            match v {
                                Value::Uint8(n) => out.push(*n),
                                other => {
                                    return Err(err(
                                        format!(
                                            "fs.writeBytes: expected [uint8] elements, found {}",
                                            other.type_name()
                                        ),
                                        line,
                                    ))
                                }
                            }
                        }
                        out
                    }
                    _ => {
                        return Err(err(
                            "fs.writeBytes: expected [uint8] as second argument",
                            line,
                        ))
                    }
                };
                match std::fs::write(&path, &bytes) {
                    Ok(())  => Ok(Value::Void),
                    Err(e)  => fs_err!(e),
                }
            }
            other => Err(err(format!("fs.{}: unknown function", other), line)),
        }
    }
}


/// Any integer `Value` as `i128` (`None` for non-integers, and for a `uint128`
/// above `i128::MAX`).
fn numeric_as_i128(v: &Value) -> Option<i128> {
    Some(match v {
        Value::Int(n) => *n as i128,
        Value::Uint(n) => *n as i128,
        Value::Uint8(n) => *n as i128,
        Value::Int8(n) => *n as i128,
        Value::Int16(n) => *n as i128,
        Value::Int32(n) => *n as i128,
        Value::Int64(n) => *n as i128,
        Value::Int128(n) => *n,
        Value::Uint16(n) => *n as i128,
        Value::Uint32(n) => *n as i128,
        Value::Uint64(n) => *n as i128,
        Value::Uint128(n) => i128::try_from(*n).ok()?,
        _ => return None,
    })
}

/// A reflection failure `boring build` returns as an `Err` (`IntrospectError`): thrown, so
/// `try`/`try?`/`catch` see it under `boring run` too.
fn introspect_throw(message: String) -> Signal {
    Signal::Exception(Value::Str(message))
}
