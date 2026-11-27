# The new programming language is Boring

Boring is a high-level language that transpiles to Rust. It is designed to feel lighter than Rust while mapping its types, ownership model, and performance-oriented constructs explicitly to Rust. Boring source can be run directly with the interpreter or transpiled with `boring build`; target-specific constructs and backend limitations are called out in the relevant chapters.

Boring's own semantics — memory management, ownership, and the qualifiers in [chapter 21](#21-ownership-qualifiers) especially — follow Rust's directly rather than inventing an independent model, so prior familiarity with Rust's concepts (ownership, borrowing, `Rc`/`Arc`, `Mutex`/`RwLock`) makes this book much easier to follow. [The Rust Programming Language](https://doc.rust-lang.org/book/) is the standard reference if you need to pick those up first.

---

## How to use this book

This file is the reader-facing language reference. Read chapters 1–15 in order for a first tour of the language, then choose the track that matches the program you are building. Chapters 16–23 cover data flow, ownership and concurrency; chapters 24–31 are reference and advanced material; chapters 32–33 cover GPU computing and dependency injection. The separate documents linked under [Further Reading](#further-reading) are focused references, backend guides, implementation-status reports, and design records. A document marked **Draft**, **Plan**, or **Proposed** does not define shipped language behavior.

## Table of Contents

### Language fundamentals

1. [Getting Started](#1-getting-started)
2. [Variables and Mutability](#2-variables-and-mutability)
3. [Data Types](#3-data-types)
4. [Collections](#4-collections)
5. [Functions](#5-functions)
6. [Comments](#6-comments)
7. [Control Flow](#7-control-flow)
8. [Structs](#8-structs)
9. [Enums and Pattern Matching](#9-enums-and-pattern-matching)
10. [Traits and Extensions](#10-traits-and-extensions)
11. [Error Handling](#11-error-handling)
12. [Optionals](#12-optionals)
13. [Generics](#13-generics)
14. [Closures and Higher-Order Functions](#14-closures-and-higher-order-functions)
15. [Modules](#15-modules)

### Data flow, ownership and concurrency

16. [Pipe Operator](#16-pipe-operator)
17. [Streams](#17-streams-stream--yield)
18. [Channels](#18-channels-channel)
19. [Task handles and parallel awaiting](#19-task-handles-and-parallel-awaiting)
20. [`Future<T>`](#20-futuret--polling-and-cancellation)
21. [Ownership Qualifiers](#21-ownership-qualifiers)
22. [Defer](#22-defer)
23. [Tasks (Async)](#23-tasks-async)

### Reference and advanced topics

24. [Attributes](#24-attributes)
25. [Format Specifiers](#25-format-specifiers)
26. [Built-in Functions](#26-built-in-functions)
27. [Appendix: Boring → Rust Mapping](#27-appendix-boring--rust-mapping)
28. [Diagnostics](#28-diagnostics)
29. [Advanced](#29-advanced)
30. [Qualifier Inference](#30-qualifier-inference)
31. [Debugging & Profiling](#31-debugging--profiling)

### Specialized systems

32. [GPU Computing](#32-gpu-computing)
33. [Dependency Injection](#33-dependency-injection)
34. [Entity Component System (ECS)](#34-entity-component-system-ecs)

---

## 1. Getting Started

### Creating a project

```sh
boring new my_project   # scaffold a project directory
cd my_project
boring run              # interpret main.br
boring build                      # emit a Cargo project (→ my_project_rust/)
boring build --threading single   # emit to my_project_rust_single/ (both can coexist)
boring build --compile            # emit a Cargo project and immediately compile it
```

`boring new` creates:

```
my_project/
├── boring.toml   # project metadata
└── main.br       # entry point
```

**`boring.toml`**

```toml
[project]
name    = "my_project"
version = "0.1.0"
main    = "main.br"     # optional, defaults to main.br
```

### Running a single file

```sh
boring hello.br              # interpret directly
boring build hello.br        # emit a Cargo project next to the file
boring check hello.br        # parse + semantic checks only (same diagnostics as run/build), no execution
```

### Hello, World

```boring
print "Hello, World!"
```

**Rust equivalent**
```rust
fn main() {
    println!("Hello, World!");
}
```

String interpolation is built-in — no explicit `format!` needed:

```boring
let name = "World"
print "Hello, {name}!"
```

---

## 2. Variables and Mutability

Boring separates two orthogonal concepts:

- **Rebindable**: can the variable point to a different instance?
- **Mutable** (content-mutable): can the pointed instance be modified — `def` calls, field writes, structural collection mutation?

Unlike many languages, these two axes are controlled **independently**, and `mut` lives in the **type**, not just the binding keyword — `mut Type` composes the same way anywhere a type appears (a tuple slot, a struct field, an array element, a generic argument), not only at the top of a variable declaration. Four combinations exist for a local binding:

| Form | Rebindable | Mutable |
|---|---|---|
| `let Type a` | no | no |
| `let mut Type a` (≡ `mut Type a`) | no | yes |
| `var Type a` | yes | no |
| `var mut Type a` | yes | yes |

`lazy` is a fifth, orthogonal keyword: a deferred, write-once binding — no rebind, no mutation, assigned exactly once via `?=`.

`mut x = 42; x = 43` is a compile error, which is the whole point of writing `mut` instead of `var` in the first place.

> **Rule of thumb:** these four forms aren't four independent choices to weigh every time — they collapse to two questions. First, is the type a scalar (`int`/`uint`/`float`/`bool`)? If so, `mut` is off the table (no `def` methods to unlock — see below), so the only choice is `let` (never reassigned) vs `var` (reassigned). Otherwise, default to `let` (never touched) vs `mut` (fixed identity, content changed via `def`); reach for `var`/`var mut` only when the binding itself genuinely needs to point at a *different* instance later — the rarest of the four in practice.

### Immutable bindings — `let`

```boring
struct Counter:
    var int value = 0
    def inc(): value += 1
    req int get(): value

let Counter c = Counter()
c.get()          # ok — req methods work on let
# c.inc()        # ERROR — def requires the type to carry mut
# c = Counter()  # ERROR — let cannot be rebound
```

Fixed binding, immutable instance. Neither the binding nor the instance can change.

### Fixed mutable bindings — `mut`

```boring
mut Counter c = Counter()
c.inc()          # ok — def methods work: c's type is mut Counter
c.inc()
c.get()          # 2
# c = Counter()  # ERROR — mut cannot be rebound
```

Fixed binding, content-mutable instance. `mut Counter c` is exactly `let mut Counter c` — the bare keyword is sugar for that, always, with no other reading. The pointer never changes — the compiler can apply alias analysis, loop-invariant hoisting, and register allocation optimizations that `var` prevents.

**`mut` on a scalar is a compile error**, not a silent downgrade to `var`. Primitives (`int`, `uint`, `float`, `bool`) expose no `def` methods, so there's nothing for `mut` to unlock:

```boring
# mut a = 0        # ERROR — no def methods exist on int; use `var` for a rebindable scalar
var a = 0          # ok — rebindable scalar
a = 1              # ok — rebind
mut Counter c = Counter()  # ok — fixed binding, content-mutable instance
# c = Counter()    # still an error — mut on struct is non-rebindable
```

(An earlier version of Boring treated `mut` on a scalar as equivalent to `var` — that shortcut is retired.)

The rule is position-independent: `mut` (and `var mut`) on a scalar is rejected for function/method/`init` parameters (`def f(mut int n)`), struct and enum fields, and nested inside a type — `[mut int]`, `{string=mut int}`, `(mut int, string)`. A scalar parameter the callee must update for the caller is spelled `var int n` (an out-parameter); `mut int'atomic` and `mut` on structs/collections are unaffected.

### Rebindable bindings — `var`

```boring
var Counter c = Counter()
# c.inc()          # ERROR — var alone does not grant content mutation
c = Counter()      # ok — rebind to a fresh instance
c.get()            # 0
```

Rebindable binding — the variable can point to a different instance. On its own, `var` grants **only** rebinding, not content mutation — write `var mut` for both:

```boring
var mut Counter c = Counter()
c.inc()          # ok — both rebindable and content-mutable
c = Counter()    # ok — rebind
c.get()          # 0 — started over
```

The difference between `mut` and `var mut` is rebindability:

```boring
mut Counter a = Counter()
var mut Counter b = Counter()

a.inc()          # ok
b.inc()          # ok
# a = Counter()  # ERROR — mut cannot be rebound
b = Counter()    # ok — var mut can
```

### Built-in collections follow the same rule

Arrays `[T]`, dictionaries `{K=V}` and sets `{T}` are not special: *content* mutation — a mutating method (`push`, `pop`, `append`, `extend`, `insert`, `remove`, `add`, `set`, `put`, `clear`, `sort`, `sortBy`, `reverse`, `shuffle`, `dedup`, `retain`, `truncate`, `drain`, `swap`, `fill`) or an element assignment (`v[i] = x`, `d[k] = x`, including `+=` and friends) — needs a content-mutable binding, exactly like a `def` call on a struct:

```boring
var [int] v = [1]
v = [1, 2, 3]        # ok — rebinding is what `var` grants
# v.push(4)          # ERROR — `v` is `var` (rebindable only, not content-mutable)
# v[0] = 9           # ERROR — same

var mut [int] w = [1]
w.push(2)            # ok
w[0] = 9             # ok
mut {string=int} d = {"a" = 1}
d["b"] = 2           # ok — fixed binding, content-mutable
```

Prefer plain `mut` whenever the binding is never reassigned — `var mut` is only for a collection that is both rebound and mutated.

The same holds for parameters: a `mut` or `var mut` parameter may be mutated (and a `mut` collection parameter is lent to the callee by reference, see [`mut` vs `var` on a struct parameter](#mut-vs-var-on-a-struct-parameter)), a bare `var` parameter — rebindable out-parameter — or a plain parameter may not. Non-mutating methods (`length`, `map`, `filter`, `sorted`, `reversed`, `removeAt`, `contains`, ...) work on any binding. Nested places blame the root binding (`m[0].push(2)` needs `m` to be `mut`), unless an element type is itself `mut` (`[mut [int]] m` — `m` can't grow, but `m[0].push(2)` is fine, see [element mutability](#element-mutability--mut-t-vs-mut-t)).

The check lives in the semantic checker, so `boring run` and `boring build` agree. It only fires where the receiver is *known* to be a built-in collection — an explicit collection type, a collection literal/comprehension initializer, or a call to a function declared to return a collection; an unannotated binding of unknown type (e.g. the result of a method call or of a type alias) is never rejected.

### `mut` composes into any type position

Since `mut` is a modifier on the **type**, not a fifth binding keyword, it nests anywhere a type can appear — a tuple slot, a struct field (see [§8](#8-structs)), an array element or dict value (see [§4](#4-collections)), or a generic argument:

```boring
let (mut Point, string) t = (Point(0, 0), "origin")   # slot 0 is content-mutable, slot 1 isn't
t.0.move_to(1, 1)   # ok
# t.1 = "elsewhere" # ERROR — the tuple binding itself isn't `var`/reassignable at that slot
```

`mut Type` is only accepted where the checker can attach a stable, addressable permission to it — a tuple slot, a struct field, an array element, or a dict value. It's rejected on a scalar (above), on `'shared` (no interior mutability to unlock), on a whole tuple as a block (`mut (T1, T2) t` — no in-place mutation surface for a tuple *as a whole*, only per-slot), on a `'weak` reference (nothing but `.upgrade()`/`.clone()` to call on it), and on a set element (`HashSet<T>` has no mutable element access in Rust).

> There's also a **borrowed** form, `mut Type&`, for values that are references rather than owned data — needed for things like a Bevy-ECS-style query. It's a more advanced topic; see [Advanced — Explicit borrow syntax: `T&`](#advanced--explicit-borrow-syntax-t).

### Coercion is one-way

A `mut Type` value carries strictly more permission than a plain `Type` value, so it's always safe to use where only `Type` is expected, and never safe the other way:

```boring
def readOnly(Point p): ...
def mutate(mut Point p): p.x = 1

mut Point a = Point(0, 0)
let Point b = Point(0, 0)

readOnly(a)   # ok — mut Point widens to Point
mutate(a)     # ok — a already is mut Point
# mutate(b)   # ERROR — Point cannot be used where mut Type is required
```

Inference follows the same direction: a variable's type inferred from another variable's value always resolves to the **plain** type, never to `mut Type`, even when the source is `mut`-typed — `mut`-ness is requested explicitly at each binding site, never inherited implicitly through aliasing.

```boring
let mut Point b = Point(0, 0)
let a = b       # a's inferred type is Point, NOT mut Point
```

### Compound assignment operators

The operators `+=`, `-=`, `*=`, `/=` and `%=` update a variable in place.
They are statements only (not expressions).

```boring
var x = 10
x += 5    # 15
x -= 3    # 12
x *= 2    # 24
x /= 4    # 6
x %= 4    # 2
```

**Rust equivalent**
```rust
let mut x: isize = 10;
x += 5;   // 15
x -= 3;   // 12
x *= 2;   // 24
x /= 4;   // 6
x %= 4;   // 2
```

These operators work on all numeric types (`int`, `uint`, `float`).
String concatenation is not done with `+=` — use reassignment instead: `var string s = "hi"` then `s = "{s} more"`.

### Explicit type annotations

The type is written **before** the name:

```boring
let int x = 42
let float pi = 3.14159
let string label = "ok"
var bool flag = true
```

**Rust equivalent**
```rust
let x: isize = 42;
let pi: f64 = 3.14159;
let label: &str = "ok";   // literal stays &str; promoted to Rc<str> when stored
let mut flag: bool = true;
```

### Deferred initialisation

Declare a variable without an initial value and assign it in each branch of an `if`/`else` or `match`. Useful when the computation is too imperative for the expression form `let v = if ...:`.

```boring
# if/else
let v
if condition:
    v = "big"
else:
    v = "small"
print v

# match
var n
match status:
    200: n = "ok"
    404: n = "not found"
    _:   n = "error"
```

**Rules:**
- Works with `let`, `mut`, and `var`.
- Reading the variable before any assignment is a **runtime error**: `variable 'v' used before being assigned`.
- The transpiler emits `let v;` / `let mut v;` and Rust's own control-flow analysis ensures every path assigns the variable before use.

**Rust equivalent**
```rust
let v;
if condition {
    v = "big";
} else {
    v = "small";
}
```

> **Prefer the expression form** when branches are simple:
> `let v = if condition: "big" else: "small"`

### Move semantics

Assigning a non-Copy value to a new binding **moves** it — the source binding becomes inaccessible:

```boring
let a = [1, 2, 3]
let b = a          # a is moved into b
print b            # [1, 2, 3]
print a            # error: use of moved value 'a': the value was moved
                    #        and is no longer accessible — use .clone() to make a copy
```

- Copy types (`int`, `uint`, `float`, `bool`, `string`, `nil`) are unaffected — assigning them always copies, both bindings stay usable.
- Non-Copy types (structs, arrays, dicts, sets, enums, tuples) are moved on assignment and rebinding. **Function parameters are an exception** — the transpiler passes them by reference automatically, so calling a function never moves a value.
- For `'shared`/`'actor`/`'guard` bindings, assignment is an implicit alias (no move, no deep copy — just a refcount increment). Both bindings remain valid.
- For other non-Copy types, call `.clone()` to make an explicit deep copy instead of moving: `let b = a.clone()` leaves `a` usable.
- There is no explicit move-marker syntax — the transpiler infers moves vs. copies from the value's type.

---

## 3. Data Types

### Scalar types

| Boring         | Rust            | Notes                              |
|----------------|-----------------|-------------------------------------|
| `int`          | `isize`         | pointer-width signed integer        |
| `uint`         | `usize`         | pointer-width unsigned integer      |
| `int8`         | `i8`            | 8-bit signed integer                |
| `int16`        | `i16`           | 16-bit signed integer               |
| `int32`        | `i32`           | 32-bit signed integer               |
| `int64`        | `i64`           | 64-bit signed integer               |
| `int128`       | `i128`          | 128-bit signed integer              |
| `uint8`        | `u8`            | 8-bit unsigned integer              |
| `uint16`       | `u16`           | 16-bit unsigned integer             |
| `uint32`       | `u32`           | 32-bit unsigned integer             |
| `uint64`       | `u64`           | 64-bit unsigned integer             |
| `uint128`      | `u128`          | 128-bit unsigned integer            |
| `float16`      | `half::f16`     | 16-bit IEEE 754 floating-point      |
| `float32`      | `f32`           | 32-bit floating-point               |
| `float64`      | `f64`           | 64-bit floating-point (`float` is a pure alias of this — see below) |
| `bool`         | `bool`          | `true` / `false`                    |
| `string`       | `&str` (literal) / `Rc<str>` · `Arc<str>` (stored/computed) | Literals stay `&str`; the transpiler promotes to `Rc<str>` (single-thread) or `Arc<str>` (multi-thread) when the context requires it |

The Rust-style spellings `i8`/`i16`/`i32`/`i64`/`i128`/`isize`, `u8`/`u16`/`u32`/`u64`/`u128`/`usize`, and `f16`/`f32`/`f64` are accepted as aliases for the corresponding Boring name (`i32` ≡ `int32`, `isize` ≡ `int`, `f16` ≡ `float16`, etc.) and transpile identically.

**`float` is `float64`, not a third type.** Unlike `int`/`uint` (which map to pointer-width `isize`/`usize`, independent of `int64`/`uint64`), `float` has no independent identity — write `float`, get exactly `float64`, indistinguishable at every stage after parsing. This is why the table above lists `float32`/`float64` as the two real members of the family rather than giving `float` its own row.

### Fixed-width integers

Each fixed-width type is a distinct type at runtime — mixing two *different* explicit fixed-width types in one expression (`a_uint16 + a_int32`) is a type error, same as Rust's own refusal to implicitly coerce between distinct integer types. Cast explicitly instead:

```boring
let uint16 a = 100
let int32 b = 5
let c = (a as int32) + b   # explicit cast required
```

A fixed-width value mixes freely with a bare integer literal or an `int`/`uint`-typed value (the flexible kind literals use by default):

```boring
let uint32 count = 10
let bigger = count + 1     # fine — `1` is the flexible `int` literal kind
```

Casting to a narrower type checks the range and produces `nil` (or errors, depending on context) if the value doesn't fit — same as the existing `uint8` behavior (`300 as uint8` is out of range).

Scalar types (`int`, `uint`, `float`, `uint8`, …) take no generic arguments, so a `<` right after `as <scalar>` is always an operator: `255 as uint << 24` is a shift and `a as int < b` a comparison. Only non-scalar type names (`Foo<T>`) open a generic argument list there.

> `kernel` struct fields (GPU targets) have their own, narrower per-backend width support than the host-side types above — see [chapter 32, GPU Computing](#32-gpu-computing).

### Fixed-width floats

`float16`/`float32`/`float64` follow the exact same strict-mixing rule as the fixed-width integers above — two different resolved widths never mix implicitly in arithmetic:

```boring
let float32 a = 1.0
let float64 b = 2.0
let c = a + b               # ERROR — cannot mix float32 and float64
let c = (a as float64) + b  # OK — explicit cast
```

An untyped float literal mixes freely with either width, resolved from context — the same precedent as an untyped int literal mixing with any fixed-width integer:

```boring
let float32 a = 1.0
let c = a + 3.14   # OK — 3.14 resolves to float32 here
let float16 h = 1.0
let d = h + 2.0    # OK — 2.0 resolves to float16 here
```

`float` is `float64`'s alias (see "Scalar types" above), so it participates in this rule exactly as `float64` would — `a_float32_var + a_float_var` is exactly as much a type error as mixing two explicit `float32`/`float64` values.

### Integer literals

```boring
let a = 42
let b = -7
```

Any base is supported:

```boring
let hex = 0xFF_AA_00      # hexadecimal
let bin = 0b1111_0000     # binary
let oct = 0o755           # octal
```

#### Digit separators `_`

Use `_` anywhere inside a numeric literal to improve readability. The underscores are stripped — they have no effect on the value:

```boring
let million  = 1_000_000
let billion  = 1_000_000_000
let color    = 0xFF_AA_00     # hex
let byte     = 0b1111_0000    # binary
```

Works in all bases (decimal, hex, binary, octal) and in floats.

### Float literals

```boring
let pi = 3.14159
let e  = 2.71828
```

```boring
let pi_precise = 3.141_592_653   # digit separator for readability
let avogadro   = 6.022_140_76
```

### Boolean literals

```boring
let yes = true
let no  = false
```

### String types and inference

**Use bare `string` by default** — it works everywhere: function parameters, return types, variables, and fields. The compiler figures out the memory representation automatically.

```boring
let a = "hello"                # string — inferred from literal
let string b = "world"         # same
let string c = a + " " + b     # string — concatenation
let string d = "Hi, {a}!"      # string — interpolation
```

> Boring infers the string representation automatically. String literals stay as `&str`; the transpiler promotes them to `Rc<str>` (single-thread) or `Arc<str>` (multi-thread) when the context requires it (storage in a variable, field, collection, or concatenation). See [Advanced — Strings](#advanced--strings-string) for details.

### String interpolation

Any expression can be embedded with `{expr}`:

```boring
let name = "Alice"
let age  = 30
print "Name: {name}, Age: {age}"
print "Next year: {age + 1}"
```

**Rust equivalent**
```rust
println!("Name: {}, Age: {}", name, age);
println!("Next year: {}", age + 1);
```

**Collections** can be interpolated too, identically under `boring run` and `boring build`: arrays render as `[1, 2, 3]`, string elements unquoted (`[a, b]`), dicts as `{k: 1, j: 2}`, sets as `{7, 8}`. Dict and set iteration order is unspecified, so print a one-element dict/set, or sort first, when the output must be deterministic (e.g. in tests). The transpiler picks the formatter from the hole's static type and recurses through nested arrays/dicts/sets, tuples (`([1], [a])`) and optionals (`nil` when absent), including `for` loop variables over collections; a hole whose type it cannot resolve falls back to Rust's `{:?}` (strings quoted).

**Optionals in a debug hole.** `"{x}"` renders an optional as `nil` or its value, but the debug form `"{x:?}"` is Rust's `{:?}` of the `Option`: `Some(4)` / `None`, with the width and fill of the spec applied to the payload (`{x:>8?}` is `Some(       4)`), and the same wherever the type says `T?` inside an array, tuple, dict value or struct field (`[Some(1), None]`, `Link { next: Some(2), v: 7 }`). Both modes agree for a hole whose type is written or evident: a `T?` binding, parameter, field or return type, `first()`/`last()`/`find()`/`indexOf()`/`get(k)`/`parseInt()`, `try?`, and an untyped binding initialised from one of these. An optional of an optional (an `int??`) cannot arise from a written type, and `first()`/`last()`/`find()` of a `[int?]` is refused by the checker, so the two modes cannot disagree on one.

### Multi-line strings — `"""..."""`

Triple-quoted strings span multiple lines. The indentation of the closing `"""` is stripped from every content line automatically, so the string body can be aligned with the surrounding code.

```boring
let sql = """
    SELECT *
    FROM users
    WHERE age > 18
    """

let html = """
    <div class="box">
        <p>Hello!</p>
    </div>
    """
```

The first newline (right after the opening `"""`) and the last newline (right before the closing `"""`) are stripped. The result is a clean string without leading or trailing newlines.

**Interpolation** works the same as in regular strings — `{expr}` is a hole:

```boring
let table  = "orders"
let limit  = 100

let query = """
    SELECT *
    FROM {table}
    LIMIT {limit}
    """
```

**Literal `{` and `}`** follow the same escaping rules as regular strings: use `{{` for a literal `{` and `}}` for a literal `}`:

```boring
let json_tpl = """
    {{"id": {user_id}, "active": true}}
    """
# → {"id": 42, "active": true}
```

**Single-line form** — `"""text"""` is valid and equivalent to `"text"`:

```boring
let msg = """Hello, World!"""
```

**Rust equivalent** — triple strings are expanded at lex time; the emitted Rust uses a regular string with `\n` for newlines and `format!` for interpolation:

```rust
let sql = format!("SELECT *\nFROM users\nWHERE age > 18\n");
let query = format!("SELECT *\nFROM {}\nLIMIT {}\n", table, limit);
```

### Raw strings — `'''...'''`

`'''...'''` is a **raw** string: nothing inside is interpreted. No `{expr}` interpolation, no `{{`/`}}` doubling, no `\n`/`\t` escapes — every character up to the next `'''` is literal, including `"`, `{`, `}` and `\`. It exists for text that is full of those characters (JSON, SQL, regexes, Windows paths):

```boring
let body = '''{"name": "Alice", "tags": ["a", "b"]}'''

let query = '''
    SELECT * FROM t
    WHERE data->>'k' = "{not_a_hole}"
    '''

let path = '''C:\temp\new'''     # backslashes stay backslashes
```

Multiline raw strings follow the same dedent and first/last-newline rules as `"""` (the indentation of the closing delimiter is stripped from every line). A raw string has no escape for `'''` itself: text that contains three consecutive apostrophes can't be written this way.

Use `"""` when you want interpolation, `'''` when you don't. Three consecutive apostrophes never occur in a qualifier (`T'actor'task`), so `'''` needs no surrounding context to be recognised.

**Single-line raw strings: `'...'`.** A single `'` also opens a raw string — no interpolation, no escapes, `"`/`{`/`}`/`\` literal — that ends at the next `'` on the same line (`''` is the empty string). There is no way to write a `'` inside it: use `'''...'''` or `"..."` for that. A line that ends before the closing `'` is an "unterminated string" error.

```boring
let re = '\d+{2}'
let greeting = 'say "hi"'
```

`'` is also the ownership-qualifier tick, so the lexer decides from the character **directly before** it (a qualifier is always glued to the end of a type or name):

- preceded by a letter, digit or `_`, or by `]`, `}`, `)`, `>`, `?` or `&` → qualifier (`T'actor`, `w'shared`, `[int]'kernel`, `{string=int}'actor`, `(int, string)'shared`, `Slot<T>'actor`, `T&'static`). An optional qualified type is written `T'actor? x` (the `?` follows the qualifier, the form used everywhere in the test suite); the parser also tolerates `T?'actor x`, and the lexer treats a `'` after `?` as a qualifier for that reason;
- anything else — whitespace, `(`, `[`, `{`, `,`, `=`, an operator, start of input — → string (`f('a')`, `['x', 'y']`, `print 'a'`).

`&&`, `->` and `=>` end in `&`/`>` but are operators, so `a&&'x'`, `f->'x'` and `m=>'x'` are strings. One glued case stays a qualifier and fails to parse: a string right after a closing token with no space, such as `c>'a'` or `f(x)'a'`; put a space before the quote.

**Rust equivalent** — an ordinary string literal with the content escaped (no `format!`), identical to what a `"..."` literal with no holes produces:

```rust
let body: Arc<str> = Arc::<str>::from("{\"name\": \"Alice\", \"tags\": [\"a\", \"b\"]}");
```

### `$` interpolation — `$"..."` and `$"""..."""`

A `$` in front of a string changes its interpolation syntax: holes are written `$name` or `${expr}`, and `{` / `}` become ordinary characters. It is meant for text that is full of braces (JSON, CSS, generated code) where `{{`/`}}` doubling is noisy:

```boring
let name = "Alice"
let age  = 30

print $"hello $name, next year ${age + 1}"
# → hello Alice, next year 31

let body = $"""{"name": "$name", "age": $age, "tags": ["a", "b"]}"""
# → {"name": "Alice", "age": 30, "tags": ["a", "b"]}
```

| In `$"..."` / `$"""..."""` | Meaning |
|---|---|
| `$name` | hole for the identifier `name` (letters, digits, `_`; stops at the first other character) |
| `${expr}` | hole for any expression, including `${n:.2f}` format specifiers |
| `$$` | a literal `$` |
| `$` followed by anything else (`$1`, `$ `, end of string) | a literal `$` |
| `{`, `}` | literal braces — never a hole |

`$user.name` interpolates `user` followed by the text `.name`; write `${user.name}` for a field access.

The rest behaves like the string it prefixes: `$"..."` is single-line and processes `\n`, `\"` and the other escapes like `"..."`; `$"""..."""` is multiline with the same dedent and first/last-newline rules as `"""` and keeps backslashes literal. Only the hole syntax differs, so a plain `"..."` or `"""..."""` is unchanged — `"{x}"` still interpolates.

**Rust equivalent** — rewritten to the regular form before parsing, so it produces the same `format!` call as the equivalent `"..."`:

```rust
let body = format!("{{\"name\": \"{}\", \"age\": {}, \"tags\": [\"a\", \"b\"]}}", name, age);
```

### `print` and `write`

`print` outputs with a trailing newline; `write` outputs without one.

```boring
print "hello, {name}!"    # with newline → println!
write "loading..."        # without newline → print!
print ""                  # blank line
```

Both accept two styles — choose whichever reads more naturally:

```boring
# Inline interpolation — embed expressions directly
print "a={a}, b={b}"

# Positional substitution — `{}` placeholders, arguments after the string
print "a={}, b={}", a, b
write "{} / {}", numerator, denominator
```

### Tuples

Boring tuples are anonymous, fixed-length groups of values with per-element types.

#### Tuple literals and index access

```boring
let t = (42, "hello")      # inferred element types
let a = t.0                # 42  (int)
let b = t.1                # "hello"  (string)
```

**Rust equivalent**
```rust
let t = (42isize, Arc::from("hello"));
let a = t.0;
let b = t.1;
```

#### Typed tuple variable

The type annotation `(T1, T2)` is written **before** the name, consistent with all other type annotations. This is especially useful to guide generic inference:

```boring
let (int, string) t = (0, "hello")
```

**Rust equivalent**
```rust
let t: (isize, Arc<str>) = (0isize, Arc::from("hello"));
```

A tuple *as a whole* has no in-place mutation surface — no user-definable
methods on the tuple itself — so `mut` on a typed tuple **variable** is
rejected at check time (whether the tuple type is explicit or only inferred
from a literal initializer): there is no operation `mut` on the whole tuple
would unlock that `let` doesn't already allow. `var` remains valid and
meaningful — it allows reassigning `t` to a whole new tuple:

```boring
let (int, string) t = (0, "hello")   # fixed, read-only — fine
var (int, string) t = (0, "hello")   # reassignable — fine
t = (1, "world")

# mut (int, string) t = (0, "hello")   # ERROR — tuples have no in-place mutation
# mut t = (0, "hello")                 # ERROR too — same rule, inferred type
```

**Individual slots are a different matter.** `mut` composes into a tuple's
*element* positions — each slot is fixed and addressable (`t.0`, `t.1`),
exactly like a struct field, so a slot's `mut`-ness controls whether `def`
can be called on whatever it holds:

```boring
struct Point: var int x; var int y

let (mut Point, string) t = (Point(0, 0), "origin")
t.0.move_to(5, 5)     # ok — slot 0's type is `mut Point`
# t.1 = "elsewhere"   # ERROR — slot 1 isn't reassignable (the binding is `let`)
```

This does not conflict with the whole-tuple rejection above — `mut` *before*
the tuple's parentheses (`mut (T1, T2) t`) governs the whole tuple and stays
rejected; `mut` *inside* the parentheses (`(mut T1, T2) t`) is a different
grammar position, governing one slot.

#### Destructuring

Each destructured element may carry its own explicit `let`/`mut`/`var`/`var mut`
keyword. An unmarked element's default depends on whether the destructure is
parenthesised:

```boring
let a, b = t                    # bare — a: let, b: let (bare always defaults to let)
let (a, b) = t                   # parenthesised — a: let, b: let (inherits the group's `let`)
let mut a, b = t                 # bare — a: mut, b: LET — b does NOT inherit `mut`
let mut (a, b) = t                # parenthesised — a: mut, b: mut (both inherit the group's `mut`)
let (mut a, b) = t                 # parenthesised — a: mut (explicit), b: let (inherits the group's `let`)
```

**This is a real readability trap on the bare form specifically**: `let mut
a, b = t` reads, at a glance, like the keyword phrase governs the whole
line — it doesn't; `b` quietly defaults to plain `let`. The rule is
unambiguous once learned (bare defaults to `let` unconditionally, per
element, regardless of a sibling's own keyword; parenthesised inherits the
group's own leading keyword instead) but is exactly the kind of thing worth
double-checking — the compiler emits a lint warning for precisely this shape
(an unmarked bare element right after a differently-keyworded one).

Every statement that uses a single keyword throughout, marked or not, means
exactly what it always did — only the *mixed* case above is new:

```boring
let a, b = t               # bare
let (a, b) = t             # parenthesised
let int a, string b = t    # bare with per-variable types
let (int a, string b) = t  # parenthesised with per-variable types
```

In these, each variable gets its own type annotation; types on one variable do **not** apply to the others.

**Rust equivalent**
```rust
let (a, b) = t;   // types inferred from tuple
```

#### Tuple return type

```boring
(int, int) minmax([int] nums):
    (nums[0], nums[1])
```

**Rust equivalent**
```rust
fn minmax(nums: Vec<isize>) -> (isize, isize) {
    (nums[0].clone(), nums[1].clone())
}
```

#### Tuple methods

Tuples expose a small set of methods. Because tuple elements can have different types, methods like `filter` or `sort` that assume a homogeneous element type do not exist on tuples.

| Boring                  | Description                                      |
|-------------------------|--------------------------------------------------|
| `t.length()`            | Number of elements (compile-time constant)       |
| `t.isEmpty()`           | `true` for the unit tuple `()`                   |
| `t.first()`             | First element (`t.0`)                            |
| `t.last()`              | Last element (`t.N-1`)                           |
| `t.map(x: expr)`        | Apply a closure to each slot; returns a new tuple of the same arity |
| `t.all(x: cond)`        | `true` if the closure returns `true` for every element |
| `t.any(x: cond)`        | `true` if the closure returns `true` for at least one element |

`map` works correctly for heterogeneous tuples because Rust infers the result type of each slot independently. The primary use case is applying the same operation to every element — for example extracting a field from a pair of structs, or testing a condition across a group of futures:

```boring
# Extract a field from each element
struct Point:
    int x
    int y

let points = (Point(1, 2), Point(3, 4))
let (x1, x2) = points.map(:x)      # (1, 3)

# Poll a group of futures
let f1 = task compute1()
let f2 = task compute2()
while !(f1, f2).all(:done): wait fromSecs(1)
let (r1, r2) = (f1, f2).map(:value)
```

**Rust equivalent of `map`**
```rust
let (x1, x2) = {
    let __t = points;
    ({ let __x = __t.0.clone(); __x.x }, { let __x = __t.1.clone(); __x.x },)
};
```

### Type casting — `as`

```boring
let n    = "42" as int          # Option<int>
let f    = 42 as float
let s    = 3 as string
let safe = ("42" as int) else -1
```

**Rust equivalent**
```rust
let n: Option<isize> = "42".parse().ok();
let f = 42isize as f64;
let s = 3isize.to_string();
let safe = "42".parse::<isize>().unwrap_or(-1);
```

Supported cast targets: `int`, `uint`, `float`, `string`, `bool`, and any type that implements `Display` or `FromStr`.

`as` on a **trait object** is a different operation — a checked downcast to a concrete struct or enum, see [Downcasting a trait object](#downcasting-a-trait-object).

### Reference identity — `===`

`===` tests whether two variables point to the **exact same object in memory**, bypassing any user-defined `==`. Two objects may compare equal with `==` while being distinct instances; `===` distinguishes them. `==` on structs is by value: same type and every field equal (recursively, also inside arrays, tuples, optionals and enum payloads), matching the derived Rust `PartialEq`; a user-defined `eq` takes precedence. In `boring run`, a struct whose Rust derive would drop `PartialEq` (`'actor`/`'guard`/`dyn`/`Fn` fields) is still compared field by field. `==` on structs is by value: same type and every field equal (recursively, also inside arrays, tuples, optionals and enum payloads), matching the derived Rust `PartialEq`; a user-defined `eq` takes precedence. In `boring run`, a struct whose Rust derive would drop `PartialEq` (`'actor`/`'guard`/`dyn`/`Fn` fields) is still compared field by field.

```boring
struct Point:
    init(pub int x, pub int y)

let Point'shared a = Point(x = 1, y = 2)
let b = a                      # b is an alias of a — same reference (implicit Rc/Arc clone)
let c = Point(x = 1, y = 2)   # c is a new, distinct object

print "{a === b}"   # true  — same reference
print "{a === c}"   # false — same value, different object
```

For `'shared`, `'actor`, and `'guard` qualifiers, assignment is always an **implicit alias** — the reference count is incremented automatically, and both bindings stay valid. No `.clone()` needed.

For unqualified structs and `'inline`/`'owned` types, plain assignment **moves** the value (see "Move semantics" above).

For primitive types (`int`, `float`, `bool`) which have value semantics, `===` behaves like `==`.

**Rust equivalent**
```rust
Arc::ptr_eq(&a, &b)   // T'shared objects (multi-thread)
Rc::ptr_eq(&a, &b)    // T'shared objects (single-thread)
```

---

## 4. Collections

### Arrays — `[T]`

```boring
let numbers = [1, 2, 3, 4, 5]
let [int] empty = []
```

**Rust equivalent**
```rust
let numbers: Vec<isize> = vec![1, 2, 3, 4, 5];
let empty: Vec<isize> = Vec::new();
```

#### `boring run` memory note — `[uint8]`

Under the tree-walk interpreter (`boring run`, not `boring build`), every array element is normally boxed as a full interpreter `Value` — several hundred bytes each on a 64-bit target, regardless of what the element actually holds — so a large generic array can cost far more memory than its logical size suggests. `[uint8]` is the one element type the interpreter special-cases with a packed backing store (a real `Vec<u8>`, one byte per element): `fs.readBytes()`'s result, and any `[uint8]`-typed `let`/`var`/comprehension, get this automatically, so reading and indexing through a multi-hundred-MB file no longer risks exhausting memory. Other element types (`[int]`, `[float]`, …) don't have a packed form yet — a very large array of those still pays the full per-`Value` cost. This is purely a `boring run` characteristic; `boring build`'s transpiled Rust always uses real `Vec<T>` regardless of element type.

#### Element mutability — `[mut T]` vs `mut [T]`

`mut` on the collection's own type (`mut [Point] arr`) and `mut` on the **element** type (`[mut Point] arr`) control two independent things — see [§2](#2-variables-and-mutability):

- **`[mut Point] arr`** — the array itself can't grow/shrink/reassign entries (unless also `mut`/`var mut`, see below), but every element already in it can have `def` called on it: `arr[0].move_to(...)`.
- **`mut [Point] arr`** — the reverse: `arr` supports structural mutation (`push`, `insert`, index-assign), but elements are plain `Point` — no `def` calls through an index read.
- **`mut [mut Point] arr`** — both.

```boring
struct Point: var int x; var int y

let [mut Point] a = [Point(0, 0), Point(1, 1)]
a[0].x = 5           # ok — element type is mut Point
a[0].move_to(1, 1)   # ok

let [Point] b = [Point(0, 0)]
# b[0].x = 5         # ERROR — element type is plain Point, not mut Point
# b[0].move_to(1, 1) # ERROR — same reason
```

This is checked for a bare `Var` collection with an explicit type annotation (an inferred-type collection's element permission isn't tracked).

**Aliasing an element (`let q = arr[0]`).** In `boring run` a struct element read is the element itself, so `let q = arr[0]; arr[0].x = 9.0; print q.x` prints `9`. A `Vec<Point>` cannot do that in Rust (an index read copies; a borrow would forbid the later write), so when a file contains such an element binding (`let`/`mut`/`var` initialized by `coll[i]` / `d[k]`, inside a function or at script level), every declared `[mut T]` / `{K = mut V}` type in it whose element is a non-generic struct declared in the same file is inferred `[mut T'actor]` / `{K = mut V'actor}` (`Arc<Mutex<T>>`, `Rc<RefCell<T>>` in single-thread mode), and `q` is a handle to the same element: `boring build` prints `9` too, in all four configs. The cost is a lock per element access, so write `[mut T'inline]` (or `'owned`) to opt out of the inference and keep a plain value with copy semantics. Not rewritten: plain `[T]` (nothing can be written through the alias), generic or foreign-file struct elements, a struct a kernel mentions (or a field type of one), and `boring build --linux` (the `no_std` emitter has no lock-aware element access). Array/dict literals wrapped automatically are the ones initializing a declared `let`; assign `[Point(..)]` elsewhere through `push`/`d[k] = ...`. See `--show-qualifiers`.

**One qualifier per declared type, and why.** The inference decides per *declaration* (a field, parameter, return type or annotated `let`), never per variable, because every use of a type must agree on its Rust type: `Board.cells` is either `Vec<Point>` or `Vec<Arc<Mutex<Point>>>` for the whole program. A struct whose field would want different qualifiers in different places has no single answer today, so you choose it yourself by writing the qualifier on the field; a written qualifier always wins over the inference:

```boring
struct Board:
    var [mut Point'actor] cells = []    # shared handles: `let q = b.cells[0]` aliases, one lock per access

struct FastBoard:
    var [mut Point'inline] cells = []   # plain Vec<Point>: no lock, but `let q = b.cells[0]` is a copy
```

- `'actor`: elements are shared (`Arc<Mutex<T>>`), the alias works, every access locks.
- `'inline`: plain values, no lock, an element read is a copy.
- `'owned`: plain values, each in a `Box`, same trade-off as `'inline`.

A program that needs both behaviours for the same data declares two structs, one per choice, or one struct with a *qualifier parameter* (`struct Board<'elem>`, `Board<elem'actor>`, see "Qualifier parameters"). Two shapes of "decide at the use site" were considered:

- *A Rust generic over the element handle* (`struct Board<H> { cells: Vec<H> }`, `H = Point` or `Arc<Mutex<Point>>`, behind a trait). Not adopted: Rust cannot abstract over "plain or locked", so every field access, method call and literal would go through a `with(|p| ..)` closure, which makes the generated Rust unreadable and lets the copy/alias semantics diverge between the two instantiations.
- *Monomorphization on the Boring side* (a specialised copy per choice, reusing the turbofish monomorphization). **Adopted**: this is what a qualifier parameter does (`Board_actor`, `Board_inline`, see "Qualifier parameters"), with the choice written, or inferred at the construction from written evidence. The two copies are distinct types, so a function that wants to stay open over the choice declares a qualifier parameter of its own.

On `--target metal|cuda|rocm` the kernel-file host emitters resolve a collection field against the receiver's struct (`b.items` is looked up as `(B, items)`), so two structs may declare a same-named field with different qualifiers.


#### Array fill and comprehension

Two shorthand forms create arrays without listing every element:

```boring
let zeros  = [0 for ..<10]             # fill: 10 zeros
let squares = [i * i for i in ..<5]   # comprehension: [0, 1, 4, 9, 16]
```

The range must be `..<n` (exclusive, starting at 0) or `0..<n`. In the comprehension form, `i` is bound to the index (0-based, type `int`). Both forms produce a `[T]` (`Vec<T>`).

An inclusive `..=n` (or `0..=n`) is also accepted in both forms, producing `n + 1` elements (indices `0..=n`):

```boring
let zeros_incl  = [0 for ..=10]           # fill: 11 zeros (indices 0..=10)
let squares_incl = [i * i for i in ..=5] # comprehension: [0, 1, 4, 9, 16, 25]
```

**Rust equivalent**
```rust
let zeros: Vec<isize>   = vec![0isize; 10];
let squares: Vec<isize> = (0..5isize).map(|i| i * i).collect();
```

#### Fixed-size arrays — `[T, N]`

A compile-time size can be given as a second element of the type, separated by a comma. The result is a stack-allocated array of exactly `N` elements, analogous to Rust's `[T; N]`.

```boring
let [float, 4] v = [1.0, 2.0, 3.0, 4.0]
let [int, 3]   z = [0 for ..<3]

struct Mat2:
    [float, 4] data                   # inline in a struct field

let m = Mat2(data= [0.0, 1.0, 0.0, 1.0])
print m.data[0]                       # 0
```

**Rust equivalent**
```rust
let v: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
let z: [isize; 3] = [0isize; 3];
```

`N` must be a non-negative integer literal — it cannot be a runtime variable. Use `[T]` (`Vec<T>`) when the size is dynamic.

#### Labeled multi-dimensional arrays — `[T, width, height]`

For 2 or more dimensions, `[T, N]`'s comma-separated slot generalizes into a
list of **labels** — every index and every axis size is then read by name,
not by position, so it's never ambiguous which one means rows and which
means columns:

```boring
let [float, width, height] a = [ 0.0 for width = 3, height = 4 ]  # dynamic shape
let [float, width = 3, height = 4] b                              # fixed shape

let v = a[width = 1, height = 2]   # order-free — a[height = 2, width = 1] is identical
let w = a.width                    # 3 — read-only shape-query property
```

- `[T, width, height]` (no `=`) — dynamic shape, sized at construction.
- `[T, width = W, height = H]` — fixed shape, compile-time sizes (`W`/`H` may
  be integer literals or const-generic expressions).
- The **first label declared is the fastest-varying axis** in memory
  (row-major storage) — `[T, width, height]` and `[T, height, width]` are
  different (transposed) types.
- `a[label = value, ...]` indexing requires every axis to be labeled — there
  is no positional form — and reads correctly regardless of the order the
  labels are written in.
- `a.label` — each declared axis is a read-only property, same no-parens
  convention as `arr.length` or a struct's `req` getter.
- `flat.reshape(width = W, height = H)` / `a.flatten()` convert to and from
  a plain `[T]` explicitly — never implicitly.

Chained `for` clauses build one directly, one clause per axis:

```boring
let grid = [ f(width, height) for width in ..<W for height in ..<H ]
```

Full reference — the fill shorthand (`[0.0 for width = w, height = h]`),
`.reshape()`/`.flatten()`, and the cross-label safety rule for passing
arrays between differently-labeled parameters:
[`array-multidim-types.md`](array-multidim-types.html). GPU-kernel-specific
behavior (qualifiers, grid inference): [`gpu-module.md`](gpu-module.html).

#### Array slicing

A sub-array can be extracted with slice syntax. The result is a new `[T]` containing a copy of the selected elements.

```boring
let a = [10, 20, 30, 40, 50]

let b = a[1..<3]   # [20, 30]        — exclusive: indices 1 and 2
let c = a[..<3]    # [10, 20, 30]    — from start up to (not including) 3
let d = a[2..]     # [30, 40, 50]    — from index 2 to end
let e = a[..]      # [10, 20, 30, 40, 50]  — full copy
let f = a[1..=3]   # [20, 30, 40]   — inclusive: indices 1, 2 and 3
```

Exclusive ranges are spelled `..<` (Swift-style), never bare `..` — `a[1..3]` is a parse error pointing you at `a[1..<3]`. Inclusive ranges (`..=`) are unaffected. `a[M..]`/`a[..]` (no upper bound) also keep their bare `..` — there's nothing there for `..<` to disambiguate.

Out-of-range bounds are clamped silently. An empty range (e.g. `a[3..<1]`) produces `[]`.

**Rust equivalent**
```rust
let b = a[1..3].to_vec();
let c = a[..3].to_vec();
let d = a[2..].to_vec();
let e = a[..].to_vec();
let f = a[1..=3].to_vec();
```

#### Array methods

| Boring                      | Rust                              |
|-----------------------------|-----------------------------------|
| `arr.length`                | `arr.len()`                       |
| `arr.first()`                | `arr.first().cloned()`            |
| `arr.last()`                 | `arr.last().cloned()`             |
| `arr.push(v)`               | `arr.push(v)`                     |
| `arr.pop()`                 | `arr.pop()`                       |
| `arr.append(other)`         | `arr.extend(other)`               |
| `arr.insert(i, v)`          | `arr.insert(i, v)`                |
| `arr.remove(i)`             | `arr.remove(i)`                   |
| `arr.drain(a..<b)`          | `arr.drain(a..b).collect::<Vec<_>>()` — removes the range, returns the removed elements |
| `arr.contains(v)`           | `arr.contains(&v)`                |
| `arr.sort()`                | `arr.sort()`                      |
| `arr.reverse()`             | `arr.reverse()`                   |
| `arr.shuffle()`             | in-place Fisher–Yates shuffle on a built-in generator (no `rand` dependency); a different order on every call |
| `arr.map((x): expr)`        | `arr.iter().map(\|x\| expr).collect()` |
| `arr.filter((x): cond)`     | `arr.iter().filter(\|x\| cond).cloned().collect()` |
| `arr.reduce(init, (a,b): expr)` | `arr.iter().fold(init, \|a,b\| expr)` |
| `arr.any((x): cond)`        | `arr.iter().any(\|x\| cond)`      |
| `arr.all((x): cond)`        | `arr.iter().all(\|x\| cond)`      |
| `arr.join(sep)`             | `arr.join(sep)`                   |
| `arr.flat()`                | `arr.concat()`                    |
| `arr.isEmpty()`             | `arr.is_empty()`                  |
| `iter.collect()`            | `.collect::<Vec<_>>()` — materializes an iterator or collection query into an array |

> See also [Collection queries](#collection-queries-query-kind--in-collection-where-cond--projection) for declarative SQL/LINQ-style querying (`query x in numbers where x % 2 == 0 |> x * 2`).

```boring
let doubled  = numbers.map((n): n * 2)
let evens    = numbers.filter((n): n % 2 == 0)
let total    = numbers.reduce(0, (acc, n): acc + n)
```

### Dictionaries — `{K=V}`

```boring
let {string=int} scores = {"Alice" = 90, "Bob" = 85}
let {int=int} empty_map = {=}
```

**Rust equivalent**
```rust
let scores: HashMap<Arc<str>, isize> = HashMap::from([...]); // literals coerced via .to_arc()
let empty_map: HashMap<isize, isize> = HashMap::new();
```

`mut` on the **value** position — `{K = mut V}` — is the dict analogue of `[mut T]`: it controls whether `def` calls work on values fetched via `d[k]` or iteration, independent of `mut {K=V} d` (structural `d[k]=v`/insertion/removal on the dict itself). Keys never accept `mut` — mutating one in place would invalidate the hash table, for either Boring or the underlying Rust `HashMap`.

**Pointer qualifiers on the element of a literal (`'actor`, `'guard`, `'shared`, `'owned`, `'inline`).** The qualifier is written on the element, value or slot type and applies to every literal kind: `[mut Counter'guard] a = [...]`, `{string = mut Counter'actor} d = {...}`, `(mut Counter'shared, int) t = (...)`, `{Counter'owned} s = {...}`. Each element is built as that type: a fresh value is wrapped (`Arc<Mutex>`, `Arc<RwLock>`, `Arc`, `Box`, or the bare value for `'inline`), and a field that already is a lock handle of the *same* flavour is shared into the collection rather than copied, so a `def` call through `a[0]`, `d["k"]` or `t.0` mutates the field itself. A `def` call through such an element or tuple slot goes through its lock; add `mut` on the element for that (see above). A set cannot hold `'actor`/`'guard` elements (a lock has no `Hash`/`Eq`), which is a compile error, and a set of managed-mode `'owned` values is not supported for the same reason (an `'owned` value is a lock cell there). `[T'inline]`, `'shared` and strict-mode `'owned` sets need `#derive(Eq, Hash)` on `T`.

#### Dictionary methods

A dictionary subscript has two context-dependent forms. A plain value read,
`d[k]`, requires the key to exist and traps with `dict key not found` when it
does not. In an optional-lookup context—`d[k] == nil`, `d[k] != nil`,
`if let value = d[k]`, a `T?` return/binding, or `d[k] else fallback`—a missing
key is `nil` instead. Thus `d[k] == nil` is a valid absence test (equivalent to
`!d.contains(k)`), while `d.contains(k)` is the clearest choice when only
membership is needed. This rule is independent of the dictionary's value type.

| Boring                      | Rust                              |
|-----------------------------|-----------------------------------|
| `d.keys()`                  | `d.keys().cloned().collect()`     |
| `d.values()`                | `d.values().cloned().collect()`   |
| `d.contains(k)`             | `d.contains_key(&k)`              |
| `d.remove(k)`               | `d.remove(&k)`                    |
| `d.length`                  | `d.len()`                         |
| `d.isEmpty()`               | `d.is_empty()`                    |
| `d.map((k,v): expr)`        | `d.iter().map(\|(k,v)\| expr).collect()` |
| `d.filter((k,v): cond)`     | `d.into_iter().filter(\|(k,v)\| cond).collect()` |

### Sets — `{T}`

```boring
let {int} unique = {1, 2, 3, 2, 1}   # deduplicates → {1, 2, 3}
let {int} empty_set = {}
```

**Rust equivalent**
```rust
let unique: HashSet<isize> = HashSet::from([1, 2, 3]);
let empty_set: HashSet<isize> = HashSet::new();
```

`{mut T}` (element-`mut` on a set) is rejected outright — not a Boring design choice, a hard Rust limitation: `HashSet<T>` deliberately exposes no mutable element access at all (no `iter_mut()`, no `get_mut()`), because mutating an element in place could change its `Hash`/`Eq` behavior and silently corrupt the set's buckets. `mut {T}` (mutable on the *set itself* — structural `add`/`remove`) is unaffected and works normally.

#### Struct elements and dict keys — `Eq`/`Hash`

A user struct can be a set element or a dict key (`{Key}`, `{Key = V}`, `{Key'shared}`, `{Key'owned}`). The generated Rust struct automatically derives `Eq, Hash` (next to `PartialEq`) whenever every field is hashable: integers, `bool`, `string`, enums whose variant payloads are all hashable (unit or not), arrays/optionals/tuples of those, `'shared`/`'owned` fields of those, and other structs that qualify. Not hashable: `float` (Rust floats are not `Eq`/`Hash`), sets, dicts, `'actor`/`'guard` handles, generic enums, external types, and structs with a custom `eq` operator; such a struct simply gets no `Hash`. An explicit `@derive(...)` is taken at its word and must list `Eq, Hash` itself.

The checker rejects a declared `{T}` / `{K = V}` type whose element/key is a `float`, an `'actor`/`'guard` handle, or a struct/enum holding one (e.g. "this type cannot be a set element: field `x` of `Key`: a float is not `Eq`/`Hash`"). A set/dict literal without a type annotation is checked only when the element/key is a direct struct constructor call (`{Key(1.0)}`, `{Key(1.0) = 2}`); any other unannotated element expression isn't checked and fails in rustc instead.

#### Set methods

| Boring                | Rust                          |
|-----------------------|-------------------------------|
| `s.contains(v)`       | `s.contains(&v)`              |
| `s.add(v)`            | `s.insert(v)`                 |
| `s.remove(v)`         | `s.remove(&v)`                |
| `s.length`            | `s.len()`                     |
| `s.isEmpty()`         | `s.is_empty()`                |

### Index — opaque collection cursor

Boring provides safe iteration over collections through an opaque `Index<T>` type. `firstIndex()` and `nextIndex(idx)` return `nil` when the collection is exhausted — no integer arithmetic needed.

**Array example**
```boring
var nums = [10, 20, 30, 40]
var i = nums.firstIndex()
while let idx = i:
    print "elem: {nums[idx]}"
    i = nums.nextIndex(idx)
nums = nums.removeAt(nums.firstIndex())   # new array without first element
print nums                                 # [20, 30, 40]
```

**Modifying elements with `[]`** — `nums[idx] = value` works for arrays and dicts, on a `mut` (or `var mut`) binding:
```boring
mut nums = [10, 20, 30]
var i = nums.firstIndex()
while let idx = i:
    nums[idx] = nums[idx] * 2             # double each element in place
    i = nums.nextIndex(idx)
print nums                                 # [20, 40, 60]

mut d = {"a" = 1, "b" = 2}
var k = d.firstIndex()
while let idx = k:
    d[idx] = d[idx] + 10                  # update each value in place
    k = d.nextIndex(idx)
print d                                    # {"a" = 11, "b" = 12}
```

> Sets are read-only via index — `s[idx]` is not allowed. Use `getAt` to read and `remove` + `add` to modify.

**Set example** — sets cannot be subscripted with `s[idx]`; use `getAt` instead:
```boring
var s = {10, 20, 30}
var j = s.firstIndex()
while let idx = j:
    print "set: {s.getAt(idx)}"
    j = s.nextIndex(idx)
s = s.removeAt(s.firstIndex())
```

**Dict example** — the index is the key:
```boring
var d = {"a" = 1, "b" = 2}
var k = d.firstIndex()
while let idx = k:
    print "{idx} → {d[idx]}"
    k = d.nextIndex(idx)
```

**Optional type annotation**
```boring
var Index<[int]> cursor = nums.firstIndex()
```

**Index method reference**

| Method                    | Array / Set         | Dict                  | Description                          |
|---------------------------|---------------------|-----------------------|--------------------------------------|
| `c.firstIndex()`          | `Option<usize>`     | `Option<K>`           | First index, or `nil` if empty       |
| `c.nextIndex(idx)`        | `Option<usize>`     | `Option<K>`           | Next index after `idx`, or `nil`     |
| `c.removeAt(idx)`         | new collection      | new collection        | Copy of collection without `idx`     |
| `c.getAt(idx)`            | element             | value                 | Element at index (required for sets) |

**Reordering and bulk removal (arrays only, mutating — need a `mut`/`var mut` binding):**

| Method | Effect |
|---|---|
| `a.move(from, to)` | Moves one element so it ends at final index `to` (`[a,b,c,d].move(1, 3)` → `[a,c,d,b]`). Equal indices are a no-op. |
| `a.removeIndices(idxs)` | Removes every index in `idxs` as one operation. `idxs` must be unique and strictly ascending, and refers to the array *before* removal. |

An out-of-range index (or unordered/duplicate `removeIndices` list) is a runtime error raised before the array changes.

**Rust equivalent** — the transpiler emits `BoringArrayIndex`, `BoringDictIndex`, and `BoringSetIndex` extension traits in the preamble:
```rust
// arrays / sets → Option<usize>; dicts → Option<K>
let mut i = nums.boring_first_index();
while let Some(idx) = i {
    println!("{}", nums[idx]);
    i = nums.boring_next_index(idx);
}
```

---

## 5. Functions

### Basic definition

When a return type is explicitly written, `def` can be omitted — the declaration reads like Java or C++:

```boring
int add(int a, int b):      # def omitted — return type present
    a + b

def int add(int a, int b):  # equivalent — explicit def
    a + b
```

The last expression in the body is the implicit return value. No `return` keyword needed.

**Rust equivalent**
```rust
fn add(a: isize, b: isize) -> isize {
    a + b
}
```

### The `def` keyword is optional

When a return type is present, `def` can be omitted entirely:

```boring
int f(int n): n * 2       # no keyword — return type implies def
def int f(int n): n * 2   # identical — explicit def
```

`def` is **required** when there is no return type (void functions):

```boring
def log(string msg):      # def required — no return type
    print "[LOG] {msg}"
```

> `req` (introduced in section 8 — Structs) is also available for top-level functions to signal that a function is pure. Both produce the same Rust `fn` at the top level.

Functions can return any collection type — arrays, sets, and dicts are all supported return types:

```boring
[int] first_n(int n):
    mut result = []
    for i in 1..=n: result.push(i)
    result

{int} unique_squares():
    {1, 4, 9, 4, 1}                # deduplicates automatically

{string=int} char_count(string s):
    mut counts = {=}
    for ch in s.chars():
        counts[ch] = (counts[ch] else 0) + 1
    counts
```

**Rust equivalent**
```rust
fn first_n(n: isize) -> Vec<isize> { (1..=n).collect() }
fn unique_squares() -> std::collections::HashSet<isize> { [1,4,9].into() }
fn char_count(s: &str) -> std::collections::HashMap<Arc<str>, isize> { ... }
```

### Multi-line parameter lists

Both definitions and call sites accept newlines inside `(...)`. A trailing comma is optional.

```boring
int add(
    int a,
    int b,
):
    a + b

let result = add(
    10,
    20,
)
```

Works for `def`, `req`, and any call expression.

### Inferred types — closures only

Closures can omit parameter types — the type is inferred at call time:

```boring
let double = (n): n * 2      # n inferred as int or float at call site
let add    = (a, b): a + b

double(3)      # 6
double(1.5)    # 3.0
```

`def` / `req` declarations **require** explicit type annotations on every parameter. This keeps function signatures self-documenting and ensures valid Rust output:

```boring
def int add(int a, int b):   # required
    a + b
```

Omitting a type on a `def` parameter is a parse error.

### `void` functions

`void` can be omitted — a function with no return type is implicitly void. Three forms are all equivalent:

```boring
def greet(string name):        # no return type — implicitly void
    print "Hello, {name}!"

def void greet(string name):   # explicit void with def
    print "Hello, {name}!"

void greet(string name):       # explicit void, def omitted
    print "Hello, {name}!"
```

**Rust equivalent**
```rust
fn greet(name: &str) {
    println!("Hello, {}!", name);
}
```

### Explicit `return`

```boring
int abs_val(int n):
    if n < 0: return -n
    n
```

### Default parameters

```boring
string say(string msg = "hi"):
    msg
```

```boring
say()        # "hi"
say("hello") # "hello"
```

**Rust equivalent** (default values are inlined at call sites)
```rust
fn say(msg: &str) -> Arc<str> { Arc::<str>::from(msg.to_string()) }
```

### Labeled arguments

Any argument can be passed by name using `name= value` syntax. Labels allow calling out of declaration order and make call sites self-documenting.

```boring
string greet(string name, string greeting):
    "{greeting}, {name}!"

# Positional
greet("Alice", "Hello")                        # Hello, Alice!

# All labels — any order
greet(greeting = "Hi", name = "Bob")             # Hi, Bob!

# Mix: positional first, then labeled
greet("Carol", greeting = "Hey")                # Hey, Carol!
```

Labels also combine naturally with default parameters:

```boring
string format_num(int n, int base = 10, bool pad = false):
    ...

format_num(255)                    # base=10, pad=false
format_num(255, base = 16)          # hex, pad=false
format_num(255, base = 16, pad = true)
```

Every parameter without a default must be supplied: a call that omits one (`format_num()`) is a checker **error** in `boring run`, `boring build` and `boring check` alike — it is never run, and never emitted as Rust that rustc would reject. A `T?` parameter without a default is still required (there is no implicit `nil`; write `T? x = nil` to make it optional). The other call-shape diagnostics — too many positional arguments, an unknown label, an argument bound twice — remain warnings.

**Rust equivalent**
```rust
// Rust has no labeled args — keyword crates simulate them;
// boring compiles labeled calls to positional in declaration order.
greet("Alice".into(), "Hello".into())
greet("Bob".into(), "Hi".into())   // reordered to declaration order
```

### Pass-by-reference — automatic

Structs, enums, arrays, dicts, and sets are **always passed by reference** — you never write `&`. The transpiler injects `&` automatically; the caller keeps ownership and the value is never copied.

```boring
struct Point:
    float x
    float y

float length(Point p):          # p is &Point in Rust — no annotation needed
    (p.x * p.x + p.y * p.y)

def print_points(Point a, Point b):
    print "({a.x}, {a.y}) and ({b.x}, {b.y})"

let p = Point(3.0, 4.0)
let q = Point(0.0, 1.0)
let l = length(p)               # passes &p
print_points(p, q)              # both available after the call — no move
```

**Rust equivalent** (generated automatically)
```rust
fn length(p: &Point) -> f64 { p.x * p.x + p.y * p.y }
fn print_points(a: &Point, b: &Point) { ... }

length(&p);
print_points(&p, &q);
```

Primitive types (`int`, `float`, `bool`, `uint`) are `Copy` in Rust — they are always passed by value, with no overhead.

> When you need to **modify** the caller's variable, use `var` (see below). When you need to **share ownership** across threads or store the value, use a qualifier (`'shared`, `'actor`, etc.).

### Mutable parameters — `var`

Prefix a parameter with `var` to allow the callee to modify the caller's variable. The transpiler passes the argument by `&mut` — changes to the parameter are visible at the call site.

```boring
def add_one(var int x):
    x += 1

var n = 5
add_one(n)
print n    # 6
```

**Rust equivalent**
```rust
fn add_one(x: &mut isize) { *x += 1; }
let mut n = 5isize;
add_one(&mut n);
println!("{}", n); // 6
```

**For reference-counted types** (`T'shared`), `var` makes the local pointer reassignable — the object itself remains immutable through a shared reference. Field mutation and mutating methods are still forbidden.

- For `T'shared` (single-thread, `Rc<T>`): if you need to mutate, hold the value directly with `var` instead of sharing it via `T'shared`.
- For `T'shared` (multi-thread, `Arc<T>`): use `T'actor` when shared state needs to be written.

```boring
struct Counter:
    var int value = 0

def show(var Counter'shared c):
    print c.value          # OK — reading is always allowed
    c = Counter()          # OK — var lets you rebind the Arc/Rc pointer
    # c.value = c.value + 1  # ERROR — cannot mutate through T'shared; use T'actor
```

### `mut` vs `var` on a struct parameter

`let` is implicit on every parameter with no keyword (`compute(Point a)` ≡ `compute(let Point a)`). Adding `mut` doesn't remove that implicit `let` — it only unlocks content mutation, not reseating the caller's variable:

| Param form | Rebind caller (`a = X`) | Mutate content (`a.method()`) |
|---|---|---|
| `Point a` (no keyword) | no | no |
| `mut Point a` (≡ `let mut Point a`) | no | yes |
| `var Point a` | yes | no |
| `var mut Point a` | yes | yes |

```boring
def mutate(mut Point p): p.move_to(1, 1)   # callee may mutate p's content
def reseat(var Point p): p = Point(0, 0)   # callee may replace the caller's p
```

This is the opposite collapse direction from the bare `mut` keyword on a local binding (`mut` on a local binding ≡ `let mut`, never `var mut` — see [Fixed mutable bindings — `mut`](#fixed-mutable-bindings--mut)) — and deliberately so. For a local binding, `var` only ever affects the same scope, so folding a rebind permission into the bare `mut` shorthand is a low-stakes convenience. For a parameter, `var` grants the callee the ability to overwrite the *caller's own variable* across the call boundary — a materially bigger capability, so it must stay opt-in and spelled out explicitly, never implied by `mut` alone.

**A `mut` struct (or enum) parameter lends the caller's own value, by `&mut`.** The table above holds in `boring run` and in `boring build` alike: `def poke(mut Point p): p.x = 7` changes the caller's `p` (signature `&mut Point`, call site `poke(&mut p)` — never a `.clone()`, whose write would land on the throwaway copy). For a free function that `&mut` is the universal borrow of "[Universal borrow as inference output](#universal-borrow-as-inference-output)": writing a field (`p.x = 7`, `p.x += 1`), calling a `def` method on it, or doing nothing at all all resolve the same way. For a struct/trait *method* (`def fill(mut Point p)`), where universal borrow inference is off, the lend is unconditional — the signature is `&mut Point` whatever the body does, a header-only trait signature included, and every call site (`s.fill(p)`) lends `&mut p` (a bare struct field `other.fill(inner)` lends `&mut self.inner`; a `mut` parameter of the caller is reborrowed). As with collections the caller must pass a content-mutable binding (`mut` or `var`, not `let`), and `var` is only for rebinding.

**A `mut` parameter stored in an `'actor` member is itself `'actor`.** In a non-trait method, `kept = p` / `self.kept = p` against a member declared `var Point'actor kept` is the one store that can keep the caller's own object: the member and the caller's variable must denote the *same* object, which in Rust is an `Arc<Mutex<Point>>` (`Rc<RefCell<Point>>` in single-thread mode), not a `&mut`. So instead of the diagnostic below, the parameter is inferred `Point'actor p` (as if written `mut Point'actor p`), nothing is copied, and the stored value aliases the caller's: `h.keep(p); p.x = 9` is visible as `h.kept.x`, in `boring run` and `boring build` alike. The *caller's* variable then becomes `'actor` as well (`--show-qualifiers` lists both choices: the method's parameter, "stored by bare name into an 'actor member", and the caller's `let`, "the usage constraints leave only 'actor"), so every other use of it goes through the lock — field reads and writes lock for the statement, and passing it to an ordinary `mut` parameter lends the locked value (`&mut *p.lock().unwrap()`, held until the end of the call statement: lending it to a method of the very object that holds the same handle in an `'actor` member would deadlock). A variable argument is promoted (a `let` binding too: the handle is not reseated); a struct-field or element argument (`h.keep(o.inner)`) has no handle to share and is a checker error naming the place. The inference applies where the stored place is a `T'actor` member of the method's own struct (bare name or `self.name`), a `T'actor` member of another object whose struct type is positively known (`self.inner.kept = p` with `inner` a field of a declared struct type, `other.kept = p` with `other` a parameter or annotated local of one), or an element of a `[T'actor]` / `{K = T'actor}` member (`xs.push(p)`, `d[k] = p`: the element is the caller's own handle, not a copy), and `p`'s type is exactly `T`; it does not apply to trait methods or to methods named like a method of a trait of the same file or of any file it `use`s (sibling files, `[deps]`, `boring.*` stdlib: their signature is the trait's contract), overloaded or generic methods, and a `T'shared` member (shared mutable aliasing needs `'actor`: no interior mutability in `'shared`), a plain member, `obj.field = p` where `obj`'s struct type is not positively known, or a parameter also stored somewhere that is not an `'actor` member keep the diagnostic below. A `mut` parameter that is not stored stays a lent `&mut T`.

**A lent `mut` parameter cannot be stored in a member by bare name.** Because the parameter is the caller's own value lent for the call, `kept = p`, `holder.kept = p` or `all.push(p)` would have to either alias it (impossible in the generated Rust, where it is a `&mut T`) or copy it silently. Boring does neither: it is a checker error, in `boring run` and `boring build` alike, and the same rule applies to `mut [T]` / `mut {K=V}` / `mut {T}` parameters. Write the copy explicitly — `kept = p.clone()`, `all.push(p.clone())` — which gives an independent value in both backends, or, if the field must keep sharing the caller's value, declare it `T'actor` (see above; a `'shared` member cannot alias a `mut` value).

**Storing a plain value into a qualified member.** `owOne = p` / `shOne = p` (a `Point'owned` / `Point'shared` field) and `xs.push(p)` into a `[Point'shared]` / `[Point'actor]` / `[Point'owned]` collection, or `d[k] = p` / `d.set(k, p)` into a `{K = Point'shared}` / `'actor` / `'owned` dict, store an independent copy of the (borrowed or by-value) parameter, wrapped in the slot's pointer (`Box`, `Arc`, `Arc<Mutex>`), in `boring run` and `boring build` alike. A value that is already `'shared`/`'actor`/`'owned` is aliased, never wrapped twice.

**Reading through a lock-held element.** `h.acArr[0].y`, `h.acArr[0].x = 5.0`, `h.acArr[0].bump()` over `[T'actor]` / `{K = T'actor}` / `[T'guard]` (and `[T'owned]` / `{K = T'owned}` in managed mode) lock the element in place; `let q = h.acArr[0]` binds an `'actor` handle to the element. A method call on a managed-mode `T'owned` member (`h.one.bump()`) works the same as its field reads. `let q = coll[i]` over a managed `'owned` element binds an independent copy of the value (like strict mode's `Box<T>`), not a handle; `boring run` aliases it, so avoid writing through `q` if the result must agree.

**Collections (`mut [T]`, `mut {K=V}`, `mut {T}`) follow the same table, by reference.** `mut [uint8] b` lends the caller's array: the callee's `b[0] = 7` / `b.push(..)` is visible to the caller afterwards, for a free function and a struct method alike, in `boring run` and `boring build` (signature `&mut Vec<u8>`, call site `&mut buf` — never cloned, never moved). The caller must pass a content-mutable binding (`mut` or `var`, not `let`); bare `mut` is enough since nothing is reassigned:

```boring
def fill(mut [uint8] b): b[0] = 7 as uint8

def main():
    mut [uint8] buf = [0 as uint8 for i in 0..<4]
    fill(buf)
    print buf[0]    # 7
```

`var [T] b` lets the callee *rebind* the caller's array (`b = [...]`) but, like any bare `var`, not mutate its content — `b.push(..)` / `b[i] = x` on a `var` (or plain) collection parameter is a checker error; write `var mut [T] b` for "both" (the checker tells `var` and `var mut` apart: `Param.var_mut`).

**The two permissions are enforced independently** in `boring run` and `boring build`. A bare `var Point p` parameter can be rebound (`p = Point(0, 0)`, visible to the caller) and read, but `p.x = 5` and `p.move_to(1, 1)` are errors — write `var mut Point p` for both, or `mut Point p` to mutate without rebinding (rebinding a `mut` parameter is rejected too).

> For variadic parameters (`values...`), see [Advanced — Variadic parameters](#advanced--variadic-parameters).

### Function overloading

Multiple functions can share the same name as long as their parameter types differ. The compiler selects the right variant at the call site based on the argument types:

```boring
string describe(int n):    "number: {n}"
string describe(float f):  "float: {f}"
string describe(string s): "text: {s}"
string describe(bool b):   "flag: {b}"

describe(42)       # → "number: 42"
describe(3.14)     # → "float: 3.14"
describe("hello")  # → "text: hello"
describe(true)     # → "flag: true"
```

Multi-parameter overloads work the same way — the full signature (all parameter types) must be unique:

```boring
string fn(int a, string b): "{a}/{b}"
string fn(int a, bool c):   "{a}/{c}"
string fn(int a):           "{a}"
```

**Rust equivalent** — the transpiler mangles names with the parameter types:
```rust
fn describe__int(n: isize) -> Arc<str> { ... }
fn describe__float(f: f64) -> Arc<str> { ... }
fn describe__string(s: Arc<str>) -> Arc<str> { ... }
fn describe__bool(b: bool) -> Arc<str> { ... }
```
Call sites are resolved statically: `describe(42)` → `describe__int(42)`.

**Struct methods** can also be overloaded within `ext` blocks:

```boring
struct Animal:
    string name

ext Animal:
    req string speak(int times):    "{self.name} x{times}"
    req string speak(string sound): "{self.name}: {sound}!"

let a = Animal(name = "Dog")
print a.speak(3)       # → Dog x3
print a.speak("woof")  # → Dog: woof!
```

**Rust equivalent** — method names are also mangled:
```rust
fn speak__int(&self, times: isize) -> Arc<str> { ... }
fn speak__string(&self, sound: Arc<str>) -> Arc<str> { ... }
```

---

**Conflict detection** — the compiler rejects overloads that create ambiguity. A function with default parameters can be called with fewer arguments; if that reduced call matches another overload, it is an error:

```boring
string fn(int n, string s = "x"):  # callable as fn(int) OR fn(int, string)
string fn(int n):                   # ERROR — conflicts at arity 1
```

```
error: ambiguous overload for 'fn' — 'fn(int, string=default)' and 'fn(int)'
       both match a call with 1 argument(s)
```

**Limitations**

| Context | Status |
|---|---|
| Free functions in the same file | ✅ fully supported |
| Struct methods declared inline in `struct` | ✅ fully supported |
| Struct methods in `ext` blocks (same file) | ✅ fully supported |
| Free functions across the files of a project (`use <file>`, `[deps]` `use <name>.<file>.*`) | ✅ fully supported |
| Struct methods split between a `struct` body and `ext` blocks in other files | ✅ fully supported |

Overloads declared in different files of one project resolve by argument type exactly like same-file ones, under `boring run` and `boring build`. The same ambiguity rules apply across files: two declarations whose parameter types match (or where a default parameter makes a shorter call match both) are an error — `ambiguous overload for 'describe' across files` — reported at the entry file's declaration, never a silent choice of one file's version. (Within one file, an `ext` method with exactly the signature of a `struct` method still replaces it; across files that pair is the ambiguity error.)

---

### Throwing functions — `throws`

A function that may fail is annotated with `throws`. It returns `Result<T, Box<dyn Error>>` in Rust.

```boring
int divide(int a, int b) throws:
    guard b != 0 else throw "division by zero"
    a / b
```

**Rust equivalent**
```rust
fn divide(a: isize, b: isize) -> Result<isize, Box<dyn std::error::Error>> {
    if b == 0 { return Err("division by zero".into()); }
    Ok(a / b)
}
```

### Function-typed parameters (higher-order)

```boring
int apply(int f(int), int x):
    f(x)
```

**Rust equivalent**
```rust
fn apply(f: impl Fn(isize) -> isize, x: isize) -> isize {
    f(x)
}
```

---

## 6. Comments

```boring
# This is a comment
let x = 42   # inline comment (not preserved by the transpiler)
```

**Rust equivalent** (full-line comments are preserved by `boring build`)
```rust
// This is a comment
let x: isize = 42;
```

Only full-line comments are preserved in the transpiled output. Inline comments are stripped.

---

## 7. Control Flow

### `if` / `elif` / `else`

`if` is an **expression** — it returns a value.

```boring
string sign(int n):
    if n > 0: "+" elif n < 0: "-" else "0"
```

An `if` expression is also accepted directly after `return` (`return if k == "a": "x" else: "y"`, or the multi-line block form).

Block form:

```boring
if score >= 90:
    print "A"
elif score >= 80:
    print "B"
else:
    print "C"
```

**Rust equivalent**
```rust
if score >= 90 {
    println!("A");
} else if score >= 80 {
    println!("B");
} else {
    println!("C");
}
```

The `then` and `else` branches can be independently inline or multiline — all four combinations are valid:

```boring
# both inline
if ok: print "yes" else: print "no"

# inline then, multiline else
if ok: print "yes"
else:
    log "no"
    return

# multiline then, inline else
if ok:
    log "yes"
    proceed()
else: return

# both multiline (standard block form — shown above)
```

### `if let`

Unwrap an optional and bind it in a single step:

```boring
let string? maybe = "found"
if let v = maybe:
    print "got: {v}"
```

**Rust equivalent**
```rust
if let Some(v) = maybe {
    println!("got: {}", v);
}
```

#### `if let` shorthand

When the binding name is the same as the variable being unwrapped, the `= expr` part can be omitted — like Swift:

```boring
let string? name = get_name()

if let name:            # ≡  if let name = name:
    print "hello {name}"
else:
    print "anonymous"
```

Multiple clauses work too:

```boring
let int? age = get_age()

if let name, let age:
    print "{name} is {age}"
```

#### `elif let`

`elif` chains onto an `if let`, with its own comma-separated clause list — tried in order, first match wins:

```boring
if let v = a:
    print "a = {v}"
elif let v = b, v > 0:
    print "b = {v} (positive)"
elif c > 10:
    print "c is large"
else:
    print "nothing matched"
```

A plain boolean `elif` (no `let`) is also allowed, as in the `c > 10` branch above. The reverse works too: an `elif let` may follow a plain boolean `if` (or `elif`), in statement, expression and inline forms:

```boring
if mode == 0:
    print "zero"
elif let v = opt, v > 10:
    print "big: {v}"
else:
    print "other"
```

#### `if let` as an expression

`if let` can also produce a value, like the plain `if cond: a else: b` expression. Every form above works (`if let v = opt:`, the shorthand `if let name:`, comma-separated clauses, `elif let`), with the same unwrapping rules; the value is that of the branch taken. An `else` is **required** (without it the expression would have no value — use the statement form, or `opt else fallback`).

```boring
let int? n = get()
let a = if let v = n: v else: 0
let b = if let v = n: v elif let w = other: w + 100 else: -1
let label = if let name, name != "": "hi {name}" else: "anon"
```

It is sugar for a `do:` block whose tail is the statement-form `if let`, and transpiles to `{ if let Some(v) = n { v } else { 0 } }`.

### `guard`

Early exit if a condition fails:

```boring
string check(int n):
    guard n >= 0 else return "negative"
    "ok ({n})"
```

**Rust equivalent**
```rust
fn check(n: isize) -> Arc<str> {
    if n < 0 { return Arc::from("negative"); }
    Arc::<str>::from(format!("ok ({})", n))
}
```

### `guard let`

Unwrap an optional, or exit early:

```boring
string connect(string? host):
    guard let h = host else return "no host"
    "Connecting to {h}"
```

The shorthand form works here too — omit `= var` when names match:

```boring
string connect(string? host):
    guard let host else return "no host"   # ≡  guard let host = host else …
    "Connecting to {host}"
```

**Rust equivalent**
```rust
fn connect(host: Option<Arc<str>>) -> Arc<str> {
    let Some(host) = host else { return Arc::from("no host"); };
    Arc::<str>::from(format!("Connecting to {}", host))
}
```

There is no `guard let mut b = …` / `guard var mut b = …` form — the unwrapped binding is always a plain `let`. To get a mutable binding out of a `guard let`/`if let`, follow up with an ordinary `var mut T c = b`:

```boring
guard let h = host else return "no host"
var mut h2 = h        # now content-mutable / rebindable
```

### `match`

```boring
string describe(int n):
    match n:
        0:           "zero"
        1 | 2 | 3:   "small"
        x if x < 0: "negative"
        _:           "large"
```

**Rust equivalent**
```rust
fn describe(n: isize) -> Arc<str> {
    match n {
        0          => "zero",
        1 | 2 | 3  => "small",
        x if x < 0 => "negative",
        _          => "large",
    }
}
```

### `while`

```boring
var i = 0
while i < 5:
    i += 1
```

Inline form:

```boring
var i = 0
while i < 5: i += 1
```

**Rust equivalent**
```rust
let mut i = 0isize;
while i < 5 { i += 1; }
```

### `while let`

Loop while an expression returns a non-`nil` value, binding it each iteration.
The loop stops as soon as the expression returns `nil`.

Inline form:

```boring
while let v = next_item(): process(v)
```

Block form:

```boring
int? next_item(int i):
    if i < 3: i else nil   # returns nil when exhausted

var idx = 0
while let v = next_item(idx):
    print "got {v}"
    idx += 1
```

**Rust equivalent**
```rust
while let Some(v) = next_item(idx) {
    println!("got {}", v);
    idx += 1;
}
```

The idiom is especially useful with channels and iterators — stop looping
when the producer closes (returns `nil`):

```boring
# consume all ids sent over a channel
while let task_id = receiver.recv():
    process(task_id)
```

**Rust equivalent**
```rust
while let Some(task_id) = receiver.recv().await {
    process(task_id).await;
}
```

The shorthand also applies:

```boring
var line = read_line()

while let line:           # ≡  while let line = line:
    process(line)
    line = read_line()
```

### `for` over a collection

```boring
for word in ["boring", "is", "fun"]:
    print "  {word}"
```

Inline form — body on the same line as `for`:

```boring
for word in ["boring", "is", "fun"]: print "  {word}"
```

**Rust equivalent**
```rust
for word in ["boring", "is", "fun"].iter() {
    println!("  {}", word);
}
```

### `for` with index — auto-enumerate

When two variables are given and the collection is an array of **non-tuple** values, the index is automatically injected as the first variable — no `.enumerate()` call needed:

```boring
let fruits = ["apple", "banana", "cherry"]

# Shorthand — i = index, v = element
for i, v in fruits:
    print "{i}: {v}"
# 0: apple
# 1: banana
# 2: cherry

# Equivalent long form — still works
for i, v in fruits.enumerate():
    print "{i}: {v}"
```

**Rust equivalent**
```rust
for (i, v) in fruits.iter().enumerate() {
    println!("{}: {}", i, v);
}
```

> If the array already contains tuples (e.g. from `.zip()` or `.enumerate()`), the two-variable form destructures the tuple instead of re-enumerating:
> ```boring
> let pairs = [(1, "one"), (2, "two")]
> for a, b in pairs:    # a=1, b="one" — tuple destructuring, not auto-enumerate
>     print "{a}-{b}"
> ```

### `for` over a dict — key-value destructuring

Two variables over a dict automatically bind to key and value, in order. No `firstIndex`/`nextIndex` needed:

```boring
let scores = {"Alice" = 90, "Bob" = 85, "Carol" = 92}

for name, score in scores:
    print "{name}: {score}"
# Alice: 90
# Bob: 85
# Carol: 92
```

**Rust equivalent**
```rust
for (name, score) in scores.iter() {
    println!("{}: {}", name, score);
}
```

A single variable over a dict binds the key only:

```boring
for name in scores:
    print name   # Alice, Bob, Carol
```

### `for` over a range

```boring
for k in 1..=5:       # inclusive: 1, 2, 3, 4, 5
    print "{k}"

for k in 1..<5:       # exclusive: 1, 2, 3, 4
    print "{k}"
```

**Rust equivalent**
```rust
for k in 1isize..=5 { println!("{}", k); }
for k in 1isize..5  { println!("{}", k); }
```

#### `boring run` memory note — `for` over a range, string, or dict

Under the tree-walk interpreter (`boring run`, not `boring build`), `for i in 0..<n:`/`0..=n:`, `for c in someString:`, and `for k, v in someDict:` all iterate lazily — one `Value` produced and discarded per iteration, the same memory profile as an equivalent `while` loop — regardless of how large the range/string/dict is. Other iterables (`[T]` arrays, `{T}` sets, tuples) don't have a lazy form yet — they're already fully materialized collections to begin with, so iterating one walks its existing `Vec<Value>` at the same per-element cost noted in the `[T]` array section above, rather than an additional up-front collection step.

### `for` without a variable — repeat N times

When you only need to repeat a body without using the index, omit the binding entirely:

```boring
for 1..=5:
    print "tick"          # prints "tick" five times

# The explicit form with _ is equivalent
for _ in 1..=5:
    print "tick"
```

**Rust equivalent**
```rust
for _ in 1isize..=5 { println!("tick"); }
```

### `for ... where` filter guard

A `where` guard can be added directly to any `for` loop to filter elements before entering the loop body:

```boring
let numbers = [1, 2, 3, 4, 5, 6]

for n in numbers where n % 2 == 0:
    print "{n}"    # 2, 4, 6

for k, v in {"a" = 10, "b" = 3, "c" = 20} where v > 5:
    print "{k}: {v}"
```

**Rust equivalent**
```rust
for n in numbers.iter().cloned() {
    if !(n % 2 == 0) { continue; }
    println!("{}", n);
}
```

### Collection queries: `query [kind] ... in collection [where cond] [|> projection]`

Beyond Bevy ECS entity queries, Boring supports expressive queries on collections, ranges, and iterators:

```boring
let nums = [1, 2, 3, 4, 5]

# Filtering with `where`:
let evens = query x in nums where x % 2 == 0

# Filtering and projecting with `|>`:
let doubled_evens = query x in nums where x % 2 == 0 |> x * 10

# Collecting into a vector/array:
let arr = (query x in nums where x > 2 |> x * 2).collect()
# Or via pipeline syntax:
let arr2 = query x in nums where x > 2 |> x * 2 |> collect()
```

#### Quantifiers (`all`, `first`, `any`, `single`)

- `all` (default when omitted): returns an iterator of all matching elements.
- `first` / `first?`: returns the first matching element (`T` or `T?` with `?`).
- `any` / `any?`: returns any matching element without enforcing traversal order (`T` or `T?` with `?`).
- `single` / `single?`: asserts exactly one matching element (`T` or `T?` with `?`); panics / throws if more than one match exists.

```boring
let first_match = query first? x in nums where x > 3        # Some(4)
let single_item = query single? x in nums where x == 5       # Some(5)
let any_match   = query any? x in nums where x % 2 != 0      # Some(1)
```

**Rust equivalent**
Transpiles directly to zero-cost idiomatic Rust iterator chains (`.into_iter().filter(...).map(...)`, `.next()`, `.collect::<Vec<_>>()`).

### `loop` with `break` and `continue`

```boring
var acc = 0
var idx = 0
loop:
    idx += 1
    if idx % 2 == 0: continue
    acc += idx
    if idx >= 7: break
```

Inline form:

```boring
loop: tick()
```

**Rust equivalent**
```rust
let mut acc = 0isize;
let mut idx = 0isize;
loop {
    idx += 1;
    if idx % 2 == 0 { continue; }
    acc += idx;
    if idx >= 7 { break; }
}
```

### `loop` as expression

A `loop:` block can produce a value. Use `break expr` to return the value; the result is bound with `let`:

```boring
let found = loop:
    let x = next_item()
    if x > 10: break x

print "found: {found}"   # first x > 10
```

Counting with an accumulator:

```boring
var n = 0
let total = loop:
    n += 1
    if n >= 5: break n * 2

print "total: {total}"   # 10
```

**Rust equivalent**
```rust
let total = loop {
    n += 1;
    if n >= 5 { break n * 2; }
};
```

---

### `do` / `while`

```boring
var j = 0
do:
    j += 1
while j < 3
```

Inline form:

```boring
var j = 0
do: j += 1 while j < 3
```

**Rust equivalent**
```rust
let mut j = 0isize;
loop {
    j += 1;
    if !(j < 3) { break; }
}
```

### `do:` — scoped block

`do:` without `while` creates an isolated scope. It has its own `defer` frame and returns the value of its last expression. Useful to limit variable lifetimes or compute a value in a block:

```boring
let result = do:
    let a = expensive_compute()
    let b = a * 2
    b + 1          # value of the do block

# a and b are not accessible here
```

**Rust equivalent**
```rust
let result = {
    let a = expensive_compute();
    let b = a * 2;
    b + 1
};
```

`defer` inside a `do:` block runs when the block exits, not when the function exits:

```boring
let msg = do:
    defer: print "block done"
    "hello"
print "after: {msg}"   # prints "block done" first, then "after: hello"
```

### `;` — statement separator

A semicolon separates statements on the same line. It is equivalent to a newline:

```boring
x = 1; print x
let a = 10; let b = 20; print a + b
```

This works inside any block, including loop and condition bodies:

```boring
for i in 0..<5: print i; total += i
if ok: log "start"; proceed()
```

Semicolons are optional everywhere — they exist for cases where grouping related statements on a single line improves readability.

---

## 8. Structs

```boring
struct Vec2:
    float x
    float y

    req float len():
        sqrt(x * x + y * y)      # implicit self: x → self.x

    req Vec2 add(Vec2 other):
        Vec2(x = x + other.x, y = y + other.y)

    as string:
        "({x}, {y})"
```

Explicit `self.` is always valid too — both forms are equivalent:

```boring
    req float len():
        sqrt(self.x * self.x + self.y * self.y)   # same as above
```

**Rust equivalent**
```rust
struct Vec2 { x: f64, y: f64 }

impl Vec2 {
    fn len(&self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
    fn add(&self, other: Vec2) -> Vec2 {
        Vec2 { x: self.x + other.x, y: self.y + other.y }
    }
}
impl std::fmt::Display for Vec2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({}, {})", self.x, self.y)
    }
}
```

### Empty structs — `pass`

A struct with no fields and no methods uses `pass` as a placeholder body, either inline or indented — both are equivalent:

```boring
struct Empty: pass

struct AlsoEmpty:
    pass

let e = Empty()
```

**Rust equivalent**
```rust
struct Empty;
```

### Constructors

Without an explicit `init`, structs are constructed with named fields:

```boring
let v = Vec2(x = 3.0, y = 4.0)
```

**Rust equivalent**
```rust
let v = Vec2 { x: 3.0, y: 4.0 };
```

### `init` — custom constructors

`init` defines a constructor. Without a body, each parameter automatically declares and initialises the matching field. `pub` makes the field public, `var` makes it mutable.

```boring
struct Point:
    init(pub float x, pub float y)

let p = Point(1.0, 2.0)
```

**Rust equivalent**
```rust
struct Point { pub x: f64, pub y: f64 }

impl Point {
    pub fn new(x: f64, y: f64) -> Self { Self { x, y } }
}
let p = Point::new(1.0, 2.0);
```

With a body, `init` parameters are local variables — assign fields explicitly via `self`. `pub` has no meaning here:

```boring
struct Circle:
    pub float x
    pub float y
    pub float radius

    init(float x, float y, float radius = 1.0):
        self.x = x
        self.y = y
        self.radius = radius

let c = Circle(0.0, 0.0)        # radius defaults to 1.0
let d = Circle(1.0, 2.0, 5.0)
```

**Rust equivalent**
```rust
impl Circle {
    pub fn new(x: f64, y: f64, radius: f64) -> Self {
        Self { x, y, radius }
    }
}
```

### Mutable fields

Fields get the same four-way as local bindings ([§2](#2-variables-and-mutability)) — `var` (reassignment, `self.field = x`) and `mut` (content mutation, `self.field.method()`) are independent axes, not one flag:

| Field | Reassignable (`self.field = x`) | Content-mutable (`self.field.method()`) |
|---|---|---|
| `let Point p` (default, no keyword) | no | no |
| `mut Point p` (≡ `let mut Point p`) | no | yes |
| `var Point p` | yes | no |
| `var mut Point p` | yes | yes |

```boring
struct Inner:
    var int n = 0
    def bump(): n += 1

struct Outer:
    mut Inner a       # content-mutable only
    var mut Inner b    # both
    let Inner c         # neither

mut o = Outer(a = Inner(), b = Inner(), c = Inner())
o.a.bump()     # ok — a's type is mut Inner
o.b.bump()     # ok — b's type is mut Inner too (var mut includes mut)
o.b = Inner()  # ok — b is reassignable (var)
# o.a = Inner() # ERROR — a isn't reassignable
# o.c.bump()    # ERROR — c grants neither
```

A field's *own* `mut`/`var` only matters once the containing binding (`o`
above) already permits reaching it at all — `o` itself still needs `mut`/`var
mut` to read or write **any** field this way, exactly like calling a method
on `o` directly would; a plain `let o` or `var o` (without the second `mut`)
blocks every field access above regardless of each field's own keyword.

Scalar (primitive) fields work the same as scalar local bindings: `mut` on
one is a checker error (nothing to unlock), so a plain non-struct field only
ever needs `var` if it should be reassignable.

### `req` vs `def`

`req` ("request") declares a **read-only** method — it does not mutate the object and can be called on any receiver. `def` declares a **mutating** method — it may modify the object and can only be called on a receiver whose *type* carries `mut` (`mut Type`/`var mut Type` — plain `var Type` is **not** enough on its own).

| Boring keyword | Mutates `self` | Callable on   | Rust receiver  |
|----------------|----------------|---------------|----------------|
| `req`          | no             | any binding | `&self`        |
| `def`          | yes            | `mut`/`var mut` only | `&mut self`    |

```boring
struct Counter:
    var int value = 0

    req int get():        # read-only — &self
        self.value

    def inc():            # mutating — &mut self
        self.value += 1

let c = Counter()
c.get()    # ok — req on any binding
# c.inc()  # error — def requires the type to carry mut

var mc = Counter()
# mc.inc()   # error — var alone does not grant content mutation

var mut mc2 = Counter()
mc2.inc()   # ok — var mut grants both
mc2.get()   # ok — req works on any binding
```

**`req` and `def` for top-level functions**

Both keywords are also valid for top-level free functions (outside any struct). At the top level there is no `self`, so both produce the same `fn` in Rust — the distinction is **documentation intent**:

```boring
req bool positive(int n): n > 0        # pure, no side effects — use req
req string upper(string s): s.upper()  # pure — use req

def log(string msg):                   # has side effects — use def
    print "[LOG] {msg}"
```

> **Summary** — all three forms are equivalent when a return type is present:
> ```boring
> int f(int n): n * 2       # shortest — def implied
> def int f(int n): n * 2   # explicit def
> req int f(int n): n * 2   # pure — signals no side effects
> ```

### Implicit `self`

Inside a method body, bare field names automatically resolve to `self.field` — the explicit `self.` prefix is optional:

```boring
struct Point:
    float x
    float y

    req float distance(Point other):
        let dx = x - other.x    # x  → self.x
        let dy = y - other.y    # y  → self.y
        sqrt(dx * dx + dy * dy)

    req string label():
        "({x}, {y})"            # interpolation works too
```

Writes work the same way — assigning to a bare name that matches a field updates `self.field`:

```boring
struct Counter:
    var int value = 0

    def inc():
        value = value + 1       # reads and writes self.value

    def add(int n):
        value = value + n
```

**Local variables shadow fields.** If a local is declared with the same name as a field, the local takes precedence — `self.field` is still available with the explicit prefix:

```boring
struct Box:
    int width
    int height

    req int scaled(int factor):
        let width = factor * 2  # local — shadows self.width
        width + height          # local width, self.height
```

**Calling another method of the same struct still requires `self.`.** Implicit `self` (above) only covers *fields* — bare *method* calls inside a method body do not resolve to `self.method(...)` the way bare field access resolves to `self.field`. This mirrors Rust, where `self.field` and `self.method()` are both required, but it can be surprising coming from Python/Swift, where a bare call is often allowed:

```boring
struct Ids:
    var [int] items = []

    req bool has(int id):
        items.contains(id)     # OK — bare field access, no self. needed

    def add(int id):
        if not has(id):        # ERROR — bare call, not resolved to self.has(id)
            items.push(id)
```

`boring build` rejects the bare call with a Boring diagnostic:

```text
error: cannot call method 'has' without a receiver inside struct 'Ids' — implicit `self` only applies to fields; write `self.has(...)`
```

(A top-level function or a local/parameter with the same name as a sibling method is not flagged — the bare call resolves to that, as usual.)

The fix is the diagnostic's own suggestion — prefix the call with `self.`:

```boring
struct Ids:
    var [int] items = []

    req bool has(int id):
        items.contains(id)

    def add(int id):
        if not self.has(id):   # fixed — explicit self.
            items.push(id)
```

### Properties — `req` getter + `set` setter

A computed property pairs a `req` getter (no parentheses when called) with a `set` setter:

```boring
struct Temperature:
    var float celsius

    req float fahrenheit():
        self.celsius * 9.0 / 5.0 + 32.0

    set fahrenheit(float f):
        self.celsius = (f - 32.0) * 5.0 / 9.0

var mut t = Temperature(celsius = 0.0)   # a setter call content-mutates — needs mut/var mut
print "{t.fahrenheit}"         # 32.0  — getter via req
t.fahrenheit = 212.0           # setter via set
print "{t.celsius}"            # 100.0
```

**Rust equivalent**
```rust
impl Temperature {
    fn fahrenheit(&self) -> f64 {
        self.celsius * 9.0 / 5.0 + 32.0
    }
    fn set_fahrenheit(&mut self, f: f64) {
        self.celsius = (f - 32.0) * 5.0 / 9.0;
    }
}
// t.fahrenheit()        — getter
// t.set_fahrenheit(212.0) — setter
```

`set` can also be declared `pub` and supports `throws` / `task`:

```boring
pub set name(string value) throws:
    guard value.length > 0 else throw "name cannot be empty"
    self._name = value
```

### Type-level members — `type`

`type` methods and variables belong to the struct itself, not to any instance. They are accessed via `TypeName.member`.

```boring
struct Counter:
    int value

    type let int MAX = 100          # immutable constant (private by default)
    pub type var int count = 0      # mutable, shared across all instances

    pub type def Counter zero():    # factory method
        Counter(value = 0)

    pub type req int max_val():     # read-only associated function
        Counter.MAX

    pub type set count(int v):      # setter with validation logic
        if v >= 0: Counter.count = v
```

```boring
Counter.MAX              # 100
Counter.count            # 0
Counter.count = 42       # direct assignment (calls type set if one exists)
let c = Counter.zero()   # factory method
Counter.max_val()        # 100
```

| Boring | Rust |
|--------|------|
| `type let T NAME = v` | `const NAME: T = v` inside `impl` |
| `type var T name = v` | `static NAME: Mutex<T> = Mutex::new(v)` |
| `type def/req ret f()` | `fn f() -> ret` (no `self`) inside `impl` |
| `type set name(T v):` | `fn set_name(v: T)` (no `self`) inside `impl` |
| `Type.method()` | `Type::method()` |
| `Type.CONST` | `Type::CONST` |

`type def`/`type req`/`type set` also work inside an `enum` body (payload and generic enums included; `Shape.circle(2.0)` → `Shape::circle(2.0)`). `type let`/`type var` are **not** supported on enums — the parser rejects them.

### `as string:`

Defines how a struct is converted to a string (implements `Display`):

```boring
as string:
    "({self.x}, {self.y})"
```

**Rust equivalent**
```rust
impl std::fmt::Display for Vec2 { ... }
```

### `as TraitName:` — inline conformance

See [Traits and Extensions](#10-traits-and-extensions).

### Composition and implicit conversion — `as Type:`

Boring does not support struct inheritance. Use composition (embed the other struct as a named field) and define `as Type:` for an implicit, user-controlled conversion.

```boring
struct Animal:
    init(pub string name)
    var string sound = "..."
    req string speak(): self.sound
    set sound(string s): self.sound = s

struct Dog:
    init(pub Animal base, pub string breed)
    as Animal:          # conversion body — produces an Animal from a Dog
        self.base
    req string describe(): self.base.name + " (" + self.breed + ")"

var d = Dog(base = Animal(name = "Rex"), breed = "Labrador")
let a = d as Animal                 # explicit cast — calls the as Animal: body
let Animal b = d                    # implicit — type annotation triggers conversion
string greet(Animal a): "Hello " + a.name
print greet(d)                      # implicit — argument coerced at call site
```

The conversion is applied automatically whenever the expected type is known:
- explicit cast: `d as Animal`
- typed let: `let Animal b = d`
- function argument: `greet(d)` where `greet` expects `Animal`

#### Mutable access to the inner struct

When the conversion body is a bare field access (`self.base`), the transpiler also generates a `_mut` variant that returns a mutable reference to the inner struct. This allows calling mutating methods directly:

```boring
d.into_animal_mut().set_sound("woof")   # mutates d.base.sound in place
```

**Rust equivalent**
```rust
impl Dog {
    fn into_animal(&self) -> Animal { self.base.clone() }        // for casts
    fn into_animal_mut(&mut self) -> &mut Animal { &mut self.base } // for mutation
    fn describe(&self) -> Arc<str> { ... }
}
// Rust doesn't coerce automatically — call .into_animal() explicitly
greet(d.into_animal());
```

The `_mut` variant is only generated when the body is exactly `self.field`. For computed bodies (constructed values, string conversions, etc.) only the immutable method is emitted — returning `&mut T` on a temporary would be invalid Rust.

The `as Type:` body is a single expression that produces a value of the target type. Method dispatch is always on the concrete type — there is no dynamic dispatch between structs.

### Anonymous call operator — `def ()` / `req ()`

A struct can be made callable by defining a method with an empty name. Use `req ()` for a read-only call (callable on `let` and `var` bindings), or `def ()` for a mutating call (callable on `var` bindings only).

```boring
struct Adder:
    int base
    req int ():          # callable on let, returns int
        base + 10

let a = Adder(base= 5)
print a()                # 15
```

```boring
struct Counter:
    var int value = 0
    def ():              # callable on var, mutates state
        value += 1

var c = Counter()
c()
c()
c()
print c.value            # 3
```

**Rust equivalent**
```rust
impl Adder {
    fn __call__(&self) -> isize { self.base + 10 }
}
impl Counter {
    fn __call__(&mut self) { self.value += 1; }
}
```

`obj()` at a call site dispatches to `__call__` when `obj` is a known struct instance. Calling a struct that has no `def ()`/`req ()` defined is a runtime error.

### Subscript operator — conventional `get` / `set` indexing

Any `struct` or `data` type can support the bracket indexing syntax `[]` (both 1D and multi-dimensional) by defining conventional `get` and `set` methods.

Rather than introducing dedicated operator keywords or traits, Boring desugars subscript access into method calls:

* **Read `obj[...]`** — desugars to `obj.get(...)`
* **Write `obj[...] = val`** — desugars to `obj.set(..., val)`
* **Compound modify `obj[...] += val`** — desugars to `obj.set(..., obj.get(...) + val)`

#### 1D Subscript Access

For structures wrapping an indexed collection, slot table, or key-value lookup:

```boring
struct SlotBuffer:
    var [int] items

    # Read: req get
    req int get(int slot):
        return self.items[slot]

    # Write: def set
    def set(int slot, int value):
        self.items[slot] = value

mut buf = SlotBuffer([10, 20, 30])

# Read
let score = buf[1]         # 20 (calls buf.get(1))

# Write
buf[1] = 99                # calls buf.set(1, 99)

# Compound assignment
buf[1] += 1                # calls buf.set(1, buf.get(1) + 1)
print buf[1]               # 100
```

#### Multi-Dimensional Indexing with Labels

For structures requiring multiple coordinates or keys (e.g. grids, ECS variable tables), methods define multiple parameters. At the call site, multi-dimensional indexing uses **mandatory labels in free order**:

```boring
struct Grid:
    var [int] cells # 10x10 row-major

    req int get(int x, int y):
        return self.cells[y * 10 + x]

    def set(int x, int y, int value):
        self.cells[y * 10 + x] = value

mut g = Grid([0 for 100])

# Write using labels
g[x = 2, y = 3] = 42

# Read: order-free at the use site
let v0 = g[y = 3, x = 2]   # 42 (calls g.get(x = 2, y = 3))

# Compound assignment
g[x = 2, y = 3] += 8       # 50
```

#### Method Overloading

A struct can define multiple `get` and `set` overloads (e.g., supporting both 1D and labeled multi-D access on the same instance):

```boring
struct VariableTable:
    var [int] globals
    var {string = int} locals

    req int get(int slot):
        return self.globals[slot]

    req int get(int slot, string sprite):
        return self.locals[sprite + "_" + slot.toString()] else 0

    def set(int slot, int value):
        self.globals[slot] = value

    def set(int slot, string sprite, int value):
        self.locals[sprite + "_" + slot.toString()] = value

mut vars = VariableTable([0, 0], {=})
vars[0] = 10
vars[slot = 0, sprite = "hero"] = 42

print vars[0]                              # 10
print vars[sprite = "hero", slot = 0]      # 42
```

#### Read-Only Subscripts

A struct that declares `req get(...)` without a corresponding `def set(...)` is read-only. Attempting to assign to `obj[...]` produces a compile-time error:
```boring
struct Lookup:
    {string = int} table
    req int? get(string key): return self.table[key]

let l = Lookup({"score" = 100})
let s = l["score"] else 0     # OK: 100
# l["score"] = 200            # ERROR: method 'set' is not defined
```

#### Optionals and `else`

When `get` returns an optional type `T?`, the standard `else` fallback works naturally:
```boring
let val = table[key] else defaultValue
```

### Pure Value Types — `data`

In addition to general-purpose `struct`, Boring provides the `data` keyword for declaring pure value types (Plain Old Data / POD):

```boring
pub data Point:
    float x = 0.0
    float y = 0.0

pub data Velocity:
    float dx
    float dy

# Zero-sized unit tag
pub data Marker: pass
```

#### Differences between `struct` and `data`
* **Pure Value Semantics**: A `data` type represents pure, identity-less data intended to be stored linearly in cache-friendly arrays or tables.
* **Allowed Field Types**: Scalars (`int`, `float`, `bool`), strings (`string`), fixed-size arrays (`[float, 2]`, `[float, 3]`, `[int]`), spatial types (`Transform`), enums, optional values (`Point?`), and other `data` types.
* **Forbidden Field Types**: Pointer and concurrency qualifiers (`'actor`, `'shared`, lock handles, references). A `data` type cannot hold references to external managed actors or mutexes.
* **Guarantees**: The compiler statically ensures that every `data` is `Send + Sync + 'static`, copyable or clonable without side-effects, and optimal for CPU cache locality and parallel processing.
* **ECS Integration**: All components in Boring's native ECS (Chapter 34) must be declared with `data` via `@component data`.

Automatic trait derives for `data` include `Debug`, `Clone`, `PartialEq`, and where all fields support it, `Eq` and `Hash`. Unit data types (`pass` with no fields) additionally derive `Copy` and `Default`.

---

## 9. Enums and Pattern Matching

```boring
enum Expr:
    Num(int value)
    Add(int left, int right)
    Mul(int left, int right)
```

**Rust equivalent**
```rust
#[derive(Clone)]
enum Expr {
    Num(isize),
    Add(isize, isize),
    Mul(isize, isize),
}
```

### Constructing variants

```boring
let e = Expr.Num(7)
let a = Expr.Add(3, 4)
```

**Rust equivalent**
```rust
let e = Expr::Num(7);
let a = Expr::Add(3, 4);
```

### Matching on enums

```boring
int eval(Expr e):
    match e:
        Num(v):      v
        Add(l, r):   l + r
        Mul(l, r):   l * r
```

**Rust equivalent**
```rust
fn eval(e: Expr) -> isize {
    match e {
        Expr::Num(v)      => v,
        Expr::Add(l, r)   => l + r,
        Expr::Mul(l, r)   => l * r,
    }
}
```

### Match guards

```boring
match e:
    Num(v) if v == 0: "zero"
    Num(_):           "literal"
    Add(_, _):        "addition"
    _:                "other"
```

> **Inline form** — for simple cases that fit on one line, use `match expr with Pat: val, ...:
> ```boring
> let kind = match e with Num(_): "number", _: "operator"
> ```
> See [Inline match — `match … with`](#inline-match--match--with) for details.

### Struct destructuring in `match`

`match` works on struct values just like on enum variants. List the field bindings positionally inside parentheses:

```boring
struct Point:
    init(pub float x, pub float y)

string describe_point(Point p):
    match p:
        Point(0.0, 0.0): "origin"
        Point(x, 0.0):   "on x-axis at {x}"
        Point(0.0, y):   "on y-axis at {y}"
        Point(x, y):     "({x}, {y})"

print describe_point(Point(0.0, 0.0))   # origin
print describe_point(Point(3.0, 0.0))   # on x-axis at 3
print describe_point(Point(1.0, 2.0))   # (1, 2)
```

Guards work on destructured struct fields too:

```boring
match p:
    Point(x, y) if x == y: "on diagonal"
    Point(x, y):            "off diagonal ({x}, {y})"
```

**Rust equivalent**
```rust
match p {
    Point { x, y } if x == y => "on diagonal",
    Point { x, y }           => format!("off diagonal ({}, {})", x, y),
}
```

### Enum variant shorthand

When the expected type is known from context — a typed function parameter or an explicit `let T` annotation — you can write `.Variant` instead of `Enum.Variant`:

```boring
enum Direction:
    North
    South
    East
    West

string label(Direction d):
    match d:
        North: "north"
        South: "south"
        East:  "east"
        West:  "west"

# Full form
print label(Direction.North)

# Shorthand — type inferred from the parameter annotation
print label(.North)
print label(.South)
```

The dot signals that `North` is a variant of whichever enum is expected at that position. It works in assignments too:

```boring
let Direction dir = .East     # same as Direction.East
```

**Rust equivalent**
```rust
// No direct equivalent — Rust requires the full path Direction::North.
// The transpiler resolves .North to Direction::North using the type context.
```

### Enum methods — `req` and `def`

Enums can declare methods with the same `req`/`def` keywords as structs ([§8](#8-structs), [`req` vs `def`](#req-vs-def)) — inside the body, after the variants:

```boring
enum EColor:
    Red
    Green
    Blue

    def string ename():        # mutating keyword, but nothing to mutate
        match self:
            Red: "red"
            Green: "green"
            Blue: "blue"

enum EDirection:
    North
    South
    East
    West

    req string label():        # read-only getter
        match self:
            North: "nord"
            South: "sud"
            East: "est"
            _: "ouest"

let ec = EColor.Red
print ec.ename()          # "red" — def works on a plain let binding

let ed = EDirection.South
print ed.label             # "sud" — req getter, no parens needed
```

By default `def` and `req` are **interchangeable** on an enum: `EColor` and
`EDirection` above have no variant field declared `mut` (see the next
section), so there is no `self.field = x` for `def` to unlock, and both
keywords transpile to `&self`. Neither requires the receiver's type to carry
`mut`/`var mut` — `ec` and `ed` above are plain `let` bindings and both calls
compile and run. The choice between them is documentation intent only,
exactly like `req`/`def` on top-level free functions ([§8](#8-structs)): use
`req` for a pure accessor (`label`), `def` if the method reads as an action
even though it can't actually mutate (`ename`). A future compiler version may
tighten this and reject `def` on such enums outright, since it currently
promises a mutation guarantee it cannot enforce there — prefer `req` in new
code unless mirroring existing `def` usage. (An enum with a `mut`-qualified
variant field, next section, is the one case where this interchangeability
*doesn't* hold — `def` there is real.)

**Rust equivalent**
```rust
impl EColor {
    fn ename(&self) -> Rc<str> {
        match self {
            EColor::Red => "red".into(),
            EColor::Green => "green".into(),
            EColor::Blue => "blue".into(),
        }
    }
}
```

### Enum variant fields — `mut Type`

A variant field can itself carry `mut`, the same modifier a tuple slot,
struct field, or collection element can.
This is the one case where an enum's own `def` method is a *real* mutation,
not just documentation intent — it needs (and gets) a genuine `&mut self`,
and the enum instance itself needs `mut`/`var mut` to call it, exactly like a
struct:

```boring
struct Point:
    var int x = 0

    def bump(): x += 1
    req int getx(): x

enum Holder:
    Value(mut Point p)     # this field grants content mutation

    def bumpit():
        match self:
            Value(p):
                p.bump()    # `p` is bound `&mut Point` here — no `mut`/`ref mut`
                            # needed on the pattern itself (see below)

mut h = Holder.Value(Point(x = 5))
h.bumpit()
match h:
    Value(p): print p.getx()   # 6 — the mutation is real, not a disconnected copy

# let h2 = Holder.Value(Point(x = 0))
# h2.bumpit()   # ERROR — h2 is not declared `mut`, same rule as a struct

# enum Holder2:
#     Value(Point p)        # no `mut` on the field
#     def bumpit(): ...      # back to the previous section: def == req, `&self`
```

Matching bare `self` inside a `&mut self` method always matches a reference
(`&mut Self` in the generated Rust) — Rust's own match ergonomics then bind
`p` as `&mut Point` automatically, with no `mut p`/`ref mut p` annotation
needed or accepted (writing `mut p` there is a hard compile error: "cannot
mutably bind by value within an implicitly-borrowing pattern"). This only
applies to matching `self` itself; matching a plain owned local of enum type
elsewhere still needs the usual `mut` promotion to call a `def` method
through a bound field, same as any owned match subject.

Whether `def` gets `&mut self` is decided **per enum type**, not per method
body: if the enum has a `mut`-qualified field anywhere, every `def` method on
it gets `&mut self`, even one that never touches that field. Use `req` for a
method that only reads, to avoid requiring a `mut` receiver unnecessarily.

**Rust equivalent**
```rust
enum Holder {
    Value(Point),
}
impl Holder {
    fn bumpit(&mut self) {
        match self {
            Holder::Value(p) => { p.bump(); }
        }
    }
}
```

### Leading-dot static method calls

The same shorthand works for **static method calls** on external types when the expected
type is known. Instead of writing the full `TypeName.method(args)`, use `.method(args)`:

```boring
# Full form
wait(Duration.fromSecs(5))
wait(Duration.fromMillis(500))
timeout(Duration.fromSecs(10)): fetch(url)

# Shorthand — type inferred from the parameter annotation
wait(.fromSecs(5))
wait(.fromMillis(500))
timeout(.fromSecs(10)): fetch(url)
```

Works wherever the expected type is unambiguous:

```boring
void schedule(Duration delay): ...

schedule(.fromSecs(1))           # Duration inferred from parameter type
schedule(.fromMillis(100))

task(.fromSecs(5)): heavy()      # Duration inferred from task(Duration)
```

The transpiler applies `camelCase → snake_case` conversion automatically:

| Boring | Rust |
|---|---|
| `.fromSecs(5)` | `Duration::from_secs(5)` |
| `.fromMillis(100)` | `Duration::from_millis(100)` |
| `.fromMicros(500)` | `Duration::from_micros(500)` |
| `.North` | `Direction::North` |
| `.Expired` | `Error::Expired` |

> **Limitation** — the shorthand requires a single unambiguous type at the call site.
> When the type cannot be inferred (no annotation, overloaded parameter), use the full form.

### Inline match — `match … with`

When a match fits on one line, use the `with` form instead of an indented block:

```boring
let s = match x with 0: "zero", 1: "one", _: "other"
```

Arms are separated by `,`. Each arm is `Pattern: expression` — the same syntax as block match arms, just without the newline and indent.

```boring
# Block form (multi-line)
match status:
    200: "ok"
    404: "not found"
    _:   "error"

# Inline form (single line)
let msg = match status with 200: "ok", 404: "not found", _: "error"
```

Useful inside expressions, closures, and function arguments:

```boring
scores.map((s): match s with 0: "fail", 100: "perfect", _: "pass")
```

**Rules:**
- `with` replaces the `:` + newline + indent of the block form.
- Arm bodies are expressions (no block statements).
- Guards (`if cond`) and pattern alternatives (`|`) work exactly as in the block form: `match n with 0 | 1: "small", x if x > 100: "huge", _: "mid"`. The arm head (`P1 | P2 if cond`) always ends at the `:`, so `|` and `if` are unambiguous; the guard is parsed like a block-form guard. The one difference: a *bare* tuple pattern (`1, 2: …`) is not allowed inline because `,` separates arms — write `(1, 2): …`.

**Rust equivalent** — the transpiler emits a standard `match` block:
```rust
let msg = match status {
    200 => "ok",
    404 => "not found",
    _   => "error",
};
```

---

## 10. Traits and Extensions

### Defining a trait

```boring
trait Named:
    req string name()

trait Describable:
    req string describe()
```

**Rust equivalent**
```rust
trait Named       { fn name(&self)     -> Arc<str>; }
trait Describable { fn describe(&self) -> Arc<str>; }
```

### Type-level methods in traits

A trait can require associated functions (no `self`) using the same `type def` / `type req` syntax:

```boring
trait Factory:
    type def Self create()        # must return an instance of Self
    type req string type_name()   # read-only, no instance needed
```

Implementing structs provide matching `type def` / `type req` members:

```boring
struct Dog as Factory:
    string name

    pub type def Dog create():
        Dog(name = "Rex")

    pub type req string type_name():
        "Dog"
```

```boring
let d = Dog.create()    # Dog.type_name() = "Dog"
```

**Rust equivalent**
```rust
trait Factory {
    fn create() -> Self;
    fn type_name() -> Arc<str>;
}
impl Dog {
    pub fn create() -> Dog { Dog { name: Arc::from("Rex") } }
    pub fn type_name() -> Arc<str> { Arc::from("Dog") }
}
```

### Declaring trait conformance — header or `ext`

Traits can be claimed in the struct header (`struct Foo as Trait1, Trait2:`) and their methods implemented directly in the struct body:

```boring
struct Animal as Named, Describable:
    string species
    string sound

    req string name():
        self.species

    req string describe():
        "{self.species} says {self.sound}"
```

Alternatively, use an `ext` block to attach conformance to a type that is already defined:

```boring
struct Animal:
    string species
    string sound

ext Animal as Named:
    req string name():
        self.species

ext Animal as Describable:
    req string describe():
        "{self.species} says {self.sound}"
```

Both forms produce the same Rust:

**Rust equivalent**
```rust
impl Named for Animal {
    fn name(&self) -> Arc<str> { self.species.clone() }
}
impl Describable for Animal {
    fn describe(&self) -> Arc<str> {
        Arc::<str>::from(format!("{} says {}", self.species, self.sound))
    }
}
```

### Adding methods to an existing type — `ext`

```boring
ext Animal:
    req bool louder_than(Animal other):
        self.sound.length > other.sound.length
```

**Rust equivalent**
```rust
impl Animal {
    fn louder_than(&self, other: &Animal) -> bool {
        self.sound.len() > other.sound.len()
    }
}
```

A single method can also be declared at the top level using the qualified form `TypeName.method()`, which is exactly equivalent to wrapping it in an `ext` block:

```boring
req bool Animal.louder_than(Animal other):
    self.sound.length > other.sound.length

# equivalent to:
ext Animal:
    req bool louder_than(Animal other):
        self.sound.length > other.sound.length
```

All qualifiers (`def`, `req`, `set`, `task`) are accepted in the qualified form.

### Implementing a trait for an existing type — `ext … as Trait:`

```boring
trait Greetable:
    req string greet()

ext Animal as Greetable:
    req string greet():
        "Hi, I'm a {self.species}!"
```

**Rust equivalent**
```rust
impl Greetable for Animal {
    fn greet(&self) -> Arc<str> {
        Arc::<str>::from(format!("Hi, I'm a {}!", self.species))
    }
}
```

### Supertraits — `trait B as A:`

A trait can require another trait using `as`. Any type implementing `B` must also implement `A`:

```boring
trait Named:
    req string name()

# Describable requires Named — implementing types must satisfy both
trait Describable as Named:
    req string describe():           # default implementation can call name()
        "{self.name()} (no description)"

struct Animal as Describable:        # satisfies both Named and Describable
    string species
    req string name(): self.species
    req string describe(): "{self.species} says meow"
```

**Rust equivalent**
```rust
trait Named { fn name(&self) -> Arc<str>; }

trait Describable: Named {           // supertrait
    fn describe(&self) -> Arc<str> {
        Arc::<str>::from(format!("{} (no description)", self.name()))
    }
}
```

Multiple supertraits: `trait C as A, B:`.

---

### Default method implementations

A trait can provide a default body for any method. Implementing types inherit it automatically when they don't override it.

```boring
trait Greetable:
    req string name()

    req string greet():   # default — uses name()
        "Hello, I'm {self.name()}!"

struct Dog as Greetable:
    string name

    req string name():
        self.name

    # greet() not overridden → uses the default
```

Overriding the default:

```boring
struct Robot as Greetable:
    string id

    req string name():
        self.id

    req string greet():         # custom override
        "Beep boop, I am {self.id}."
```

Using `ext` when the type is defined separately:

```boring
struct Cat:
    string name

ext Cat as Greetable:
    req string name():
        self.name
    # greet() inherited from trait default
```

**Rust equivalent**
```rust
trait Greetable {
    fn name(&self) -> Arc<str>;
    fn greet(&self) -> Arc<str> {
        Arc::<str>::from(format!("Hello, I'm {}!", self.name()))
    }
}
```

### Associated types

A trait can declare an *associated type* — a type placeholder that each implementing struct fills in concretely.

```boring
trait Container:
    type Item               # abstract — each struct provides a concrete type

    req Item first()
    req int  count()
```

The implementing struct provides the concrete type with `type Item = …`:

```boring
struct IntBox:
    [int] values

    type Item = int         # concrete definition

    as Container:
        req Item first():
            self.values[0]

        req int count():
            self.values.length
```

Inside the trait body `Item` is shorthand for `Self.Item` — both spellings are accepted:

```boring
trait Transformer:
    type Input
    type Output

    req Self.Output transform(Self.Input value)
```

**Rust equivalent**
```rust
trait Container {
    type Item;
    fn first(&self) -> Self::Item;
    fn count(&self) -> isize;
}
impl Container for IntBox {
    type Item = isize;
    fn first(&self) -> isize { self.values[0].clone() }
    fn count(&self) -> isize { self.values.len() as isize }
}
```

### Generic Associated Types (GAT)

An associated type can itself be parameterised by a lifetime, forming a *Generic Associated Type* (GAT). Write the lifetime parameter as `&a` inside angle brackets after the type name.

```boring
trait Producer:
    type Item<&a>               # GAT — parameterised by lifetime 'a

    req Item<&a> next()

struct Counter:
    init(pub int value)

    type Item<&a> = int         # concrete definition at struct body level

ext Counter as Producer:
    req Item<&a> next():
        self.value + 1

let c = Counter(value = 10)
print c.next()                  # 11
```

**Rust equivalent**
```rust
trait Producer {
    type Item<'a>;
    fn next<'a>(&'a self) -> Self::Item<'a>;
}
impl Producer for Counter {
    type Item<'a> = isize;
    fn next<'a>(&'a self) -> isize { self.value + 1 }
}
```

### Traits as types

A trait name used as a return or parameter type means **dynamic dispatch** — the concrete type is selected at runtime via a vtable. The value is heap-allocated (`Box<dyn Trait>`):

```boring
trait Drawable:
    req void draw()

req Drawable clone_shape()         # → Box<dyn Drawable>  (heap, dynamic dispatch)
[Drawable] shapes                  # → Vec<Box<dyn Drawable>>
```

**Rust equivalent**
```rust
fn clone_shape(&self) -> Box<dyn Drawable> { … }
shapes: Vec<Box<dyn Drawable>>,
```

For **static dispatch** (no heap allocation, function determines the concrete type), use the `<Trait>` shorthand — see [Generics — trait shorthand](#trait-shorthand--trait).

### Downcasting a trait object

`as` applied to a value whose static type is a bare trait, with a struct or enum that implements the trait as the target, is a **checked downcast**. Its result is optional (`A?`): the value when the dynamic type is `A`, `nil` otherwise. There is no separate `as?` — a trait-object cast can always fail, so it always yields an optional, and the usual `if let` / `else` / `guard` forms unwrap it:

```boring
trait Node:
    req string name()

struct A as Node:
    int x
    req string name(): "A"

struct B as Node:
    string s
    req string name(): "B"

def pick(Node n):
    let a = n as A
    if let found = a:
        print "A {found.x}"
    else:
        print "not A"

def main():
    pick(A(x = 3))     # A 3
    pick(B(s = "q"))   # not A
```

**Rust equivalent**
```rust
pub trait BoringAnyCast { fn boring_as_any(&self) -> &dyn std::any::Any; }
pub trait Node: BoringAnyCast { fn name(&self) -> Arc<str>; }
impl BoringAnyCast for A { fn boring_as_any(&self) -> &dyn std::any::Any { self } }   // one per implementor

fn pick(n: Box<dyn Node>) {
    let a = n.boring_as_any().downcast_ref::<A>().cloned();   // Option<A>
    ...
}
```

The transpiler adds the `BoringAnyCast` supertrait only to traits that have an implementor used as an `as` target, so a program that never downcasts compiles exactly as before.

- **Where it applies.** The source's static type must be known to be a trait: a parameter or local declared with the trait type, a struct field, or an array element (`nodes[i] as A`). A function whose bare-trait return type becomes `impl Trait` (see above) returns a concrete type, not a trait object, so there is nothing to downcast. `Node`, `Node'owned`, `Node'shared` and `Node'actor` are all supported (`'actor` downcasts through the lock). Any other qualifier (`'guard`, `'weak`, ...) is rejected with a clear error. The target may be a struct or an enum.
- **Target must implement the trait.** `n as Plain` where `Plain` does not implement `Node` (directly, through `ext Plain as Node`, or through a sub-trait of `Node`) can never succeed and is a compile error rather than a silent `nil`.
- **The result is a copy in `boring build`.** The transpiler returns `Option<A>` by cloning the value out of the trait object (structs auto-derive `Clone`; a struct holding a non-`Clone` field cannot be downcast, and `rustc` says so). `boring run` hands back the same object. Do not rely on mutating the downcast result to change the original — read it, or re-store it.
- **Everything else is unchanged.** `as` to a numeric type, `string` or `bool`, a user-defined `as Type:` conversion, a newtype wrap, and `as` on a value that is not a trait object keep their existing meaning.
- **Limits.** The implementor must be `'static` (no borrowed `T&` fields), and a generic trait object (`Node<T>`) is not recognised as a downcast source.

### Introspect — read-only reflection

`Introspect` is a built-in trait — no `trait Introspect:` declaration needed — that gives a struct or enum Java-`java.lang.reflect`-style access to its own shape at runtime: one `introspect()` call returns a descriptor object exposing `Field`/`Method` **handles**, which you then call to read (and, where the language permits it, write) the underlying data. Declare `Introspect` in the header, and the compiler synthesizes the whole `impl` for you from the type's own field/method list:

```boring
struct Point as Introspect:
    float x
    float y
    string label
    bool active

    req string describe():
        "Point({x}, {y})"

def main() throws:
    let p = Point(x = 1.5, y = 2.5, label = "origin", active = true)
    let info = p.introspect()
    print "type: {info.typeName}"
    for f in info.fields:
        let v = f.get(p)
        print "  {f.name} = {v:?}"
    for m in info.methods:
        let r = m.request(p, [])
        print "  {m.name}() = {r:?}"
# type: Point
#   x = Float(1.5)
#   y = Float(2.5)
#   label = Str("origin")
#   active = Bool(true)
#   describe() = Str("Point(1.5, 2.5)")
```

`introspect()` returns an `IntrospectInfo`:

```boring
struct IntrospectInfo:
    string typeName
    string variantName    # struct: == typeName ; enum: current runtime variant's name
    uint variantIndex      # struct: 0 ; enum: current runtime variant's index
    [Field] fields          # struct: all fields ; enum: current variant's NAMED fields only
    [Method] methods        # scoped to the WHOLE type, never per-variant
```

Each `Field`/`Method` is a small handle, resolved once and reusable against any matching instance:

```boring
struct Field:
    string name
    bool isPublic
    bool isInstance     # false = type-level (`type let`/`type var`) — see below
    bool isMutable        # informational — `mut`/`var mut` on the field's own type; gates nothing (see note below)
    bool isRebindable     # `var`/`var mut` on the field — gates set()

    req FieldValue get(Introspect instance) throws
    req void set(mut Introspect instance, FieldValue value) throws   # throws if !isRebindable

struct Method:
    string name
    bool isPublic
    bool isInstance      # false = type-level (`type def`/`type req`) — see below
    bool isMutable          # informational: true = backed by `def` (mutating)
    bool isCallable         # false = task/stream, or a variadic/defaulted/non-reflectable-
                             # typed parameter — request()/modify()/call() throw a clear
                             # "not callable via reflection" error rather than being generated
                             # a call body that could never work — see "Method visibility" below
    bool isThrowing          # informational: true = the underlying method is `throws`-declared
    MethodKind kind          # Plain | Task | Stream — see below

    req FieldValue request(Introspect instance, [FieldValue] args) throws   # req-backed
    req FieldValue modify(mut Introspect instance, [FieldValue] args) throws # def-backed
```

`MethodKind` is a small built-in enum, always available (no declaration needed, same as `Error`):

```boring
enum MethodKind:
    Plain
    Task
    Stream
```

`get(instance)`/`request(instance, args)` above are what the first example already used. `set`/`modify` add write access — see "Mutation" below. All five `throws` — call sites need a `throws` (or `try`) context, same as any other throwing call, so `def main() throws:` above isn't incidental.

> **Design note** — `request`/`modify` are two separate methods (not one `call()` overloaded on mutability) precisely so a `req`-backed `Method` can be called by ANY caller (`request`, taking just `&`-access) while a `def`-backed one needs `modify` (`&mut`-access) — calling `request` on a `def`-backed method throws at runtime ("requires mutable access — use modify()"); calling `modify` on a `req`-backed one works fine (a mutable reference always reborrows as a shared one).

`get`/`request`/`modify` all resolve leaf values through `FieldValue`, a small type-erased tagged union:

| `FieldValue` variant | Holds |
|---|---|
| `Int(isize)` | any integer type (`int`, `uint`, `int8`..`int128`, `uint8`..`uint128`) |
| `Float(f64)` | `float32` or `float64`/`float` |
| `Bool(bool)` | `bool` |
| `Str(...)` | `string` — holds `Rc<str>` (single-thread) or `Arc<str>` (multi-thread) |
| `Nested(Introspect)` | an `'inline`/`'owned`/`'shared` field whose OWN type also declares `as Introspect` — a real, recursively-introspectable value, not a Debug string. See "Recursive reflection" below. |
| `Actor(Introspect)` / `Guard(Introspect)` | same, for an `'actor`/`'guard`-qualified field — shape visible, but recursing further is a degraded, cleanly-failing case. See "Recursive reflection" below. |
| `Other(String)` | anything else (a nested struct/enum whose type DOESN'T declare `as Introspect`, a collection, `T?`, …) — the field's own `{:?}` (Debug) rendering |

#### Method visibility — `info.methods` is exhaustive except `native`

Every method appears in `info.methods` — **`native`** (its body is runtime-implemented, nothing Boring-level to call) is the only true exclusion. This includes `task`/`stream` methods and methods with a variadic/defaulted/non-`FieldValue`-representable-typed parameter (a nested struct, a collection, …) — shapes that used to be silently excluded outright. Whether a real call body actually exists for a given `Method` is a separate question, answered by `isCallable`:

- **`kind: Task`/`Stream`** — a genuinely different call shape (a `Future`/an iterator of values, not one synchronous `FieldValue`) that `request`/`modify` don't attempt. Always `isCallable: false`.
- **A variadic, defaulted, or non-primitive-typed parameter** — `Other`'s Debug string can't be reconstructed back into an arbitrary concrete type (see the `FieldValue` table above), and there's no argument-count-with-defaults resolution attempted. Always `isCallable: false`.
- **Everything else — including `throws`-declared methods — is `isCallable: true`.** `throws` used to be excluded too; it no longer is (see below). The return type is never a reason to exclude a method (like a field, it always has a `FieldValue` to fall back to, via `Other`).

Calling `request`/`modify`/`call` on an `isCallable: false` `Method` throws a clear `"method '<name>' is not callable via reflection — ..."` error — never a silent wrong result, a panic, or a mis-dispatch to the wrong call shape.

> **`throws` methods are genuinely callable, not just visible.** `request`/`modify` on a `throws`-backed `Method` actually calls the underlying method and propagates any thrown error as a real error from `request`/`modify` itself — catchable with `try`/`try?`, same as calling the method directly would be.

> **Note** — a struct/enum/`ext` method can be declared `stream` (see [§17](#17-streams-stream--yield)), and `MethodKind.Stream` is wired end-to-end on both backends: such a `Method` reports `kind: Stream`. (A `stream` signature in a `trait` is still rejected.)

> **Limitation — literal `FieldValue` arguments.** Building `request`/`modify`/`set` call arguments (`FieldValue.Str("hi")`) with a string LITERAL directly runs into an auto-promotion mismatch: a literal argument to any Boring-declared-type call is auto-promoted to `Arc<str>`/`Rc<str>`, which doesn't always line up cleanly with what the receiving parameter expects. Route the value through a variable first when in doubt.
>
> **`boring run` — same `FieldValue`.** `FieldValue` is a built-in enum under `boring run` too: `get`/`request`/`modify`/`call` return the same variants as `boring build` (`Int(5)`, `Str("a")`, `Other("[1, 2]")`...), and `set`/`request`/`modify`/`call` take `FieldValue.Int(100)`-style arguments. The interpreter also accepts a plain value there (`f.set(instance, 100)`, `m.request(instance, [5])`), which `boring build` does not: write the `FieldValue` form for a program meant for both.
>
> **Reflection errors are catchable in both modes.** `request`/`modify`/`call` on a non-callable `Method`, `set` on a non-rebindable field, an argument of the wrong kind, `request` on a `def`-backed method: each is a thrown error under `boring run` as under `boring build`, caught by `try`/`try?`/`catch`.

Example — a `task` method's `Method` entry, and a `throws` method actually being called:

```boring
struct Widget as Introspect:
    var int count

    task req int fetchCount():
        count

    req int risky(int x) throws:
        guard x != 0 else throw Error.InvalidInput
        100 / x

def main() throws:
    let w = Widget(count = 5)
    let info = w.introspect()
    for m in info.methods:
        if m.name == "fetchCount":
            print "{m.name}: kind={m.kind == MethodKind.Task}, isCallable={m.isCallable}"
        if m.name == "risky":
            let ok = m.request(w, [FieldValue.Int(5)])
            print "risky(5) = {ok:?}"
            let bad = try? m.request(w, [FieldValue.Int(0)])
            print "risky(0) threw: {bad == nil}"
# fetchCount: kind=true, isCallable=false
# risky(5) = Int(20)
# risky(0) threw: true
```

(Verified with a real `cargo build`+run and with `boring run`.)

**Rust equivalent** (abridged)
```rust
enum FieldValue { Int(isize), Float(f64), Bool(bool), Str(Arc<str>), Other(String) }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MethodKind { Plain, Task, Stream }
trait Introspect: std::any::Any {
    fn introspect(&self) -> &'static IntrospectInfo;
}
struct Field { name: Arc<str>, isPublic: bool, isInstance: bool, isMutable: bool, isRebindable: bool, /* .. */ }
impl Field {
    fn get(&self, instance: &dyn Introspect) -> Result<FieldValue, IntrospectError> { /* .. */ }
}
struct Method { name: Arc<str>, isPublic: bool, isInstance: bool, isMutable: bool, isCallable: bool, isThrowing: bool, kind: MethodKind, /* .. */ }
impl Introspect for Point {
    fn introspect(&self) -> &'static IntrospectInfo {
        static INFO: std::sync::OnceLock<IntrospectInfo> = std::sync::OnceLock::new();
        INFO.get_or_init(|| IntrospectInfo {
            typeName: Arc::from("Point"),
            fields: vec![Field { name: Arc::from("x"), /* .. */ }, /* .. */],
            methods: vec![/* .. */],
            ..
        })
    }
}
```
Each `Field`/`Method` carries a plain Rust `fn` pointer, wrapped in `Option` (`None` when `isCallable`/a setter isn't available — no closures either way, nothing to capture, one named free function per field/method) that downcasts the `&dyn Introspect`/`&mut dyn Introspect` it's given back to the concrete type via `std::any::Any` before touching the real field/method — this is what lets a `Field`/`Method` resolved from one instance be called against any other instance of the same type.

> **`introspect()` is computed once per type, not per call.** The `IntrospectInfo` returned isn't rebuilt on every `.introspect()` — it's backed by a per-type `static` (`OnceLock`, one entry for a struct; a `OnceLock<Vec<IntrospectInfo>>` indexed by `variantIndex()` for an enum, since fields vary by variant but nothing about *how* to compute them depends on which instance is asking). This is transparent to Boring source — `let info = w.introspect(); info.fields` behaves identically whether the underlying Rust value is owned or `&'static` — Boring already treats every struct-typed value as reference-like (see the parameter-passing rules). (The same pattern backs `Device(index = n)` adapter enumeration in the wgpu host emitter — a static computed once, not a language-level feature.)

#### Mutation — `set`/`modify`

`set()` writes a whole new value into a rebindable (`var`/`var mut`) field; `modify()` calls a mutating (`def`-backed) method. Both work identically under `boring build` and `boring run`.

```boring
struct Counter as Introspect:
    var int value = 0
    let string label = "c"

    def bump(int by):
        value = value + by

def main() throws:
    mut c = Counter(value = 10, label = "hits")
    let info = c.introspect()

    for f in info.fields:
        if f.name == "value":
            f.set(c, FieldValue.Int(100))

    print "after set: value={c.value}"     # 100

    for m in info.methods:
        if m.name == "bump":
            let r = m.modify(c, [FieldValue.Int(1)])
            print "bump() = {r:?}"

    print "after modify: value={c.value}"  # 101
```

#### Recursive reflection — `Nested`/`Actor`/`Guard`

`get()` on a field whose OWN type also declares `as Introspect` doesn't fall back to `Other`'s Debug string — it returns a real, recursively-introspectable value: `Nested` for `'inline`/`'owned`/`'shared`, `Actor`/`Guard` for `'actor`/`'guard` (separate tags, identical payload shape — the split is purely for provenance, telling you which qualifier the field had). Every one of these wraps an `Introspect` value you can call `.introspect()` on again, just like the original instance:

```boring
struct Inner as Introspect:
    int value
    string label

struct Outer as Introspect:
    Inner inline_inner
    Inner'owned owned_inner
    Inner'shared shared_inner

def main() throws:
    let o = Outer(
        inline_inner = Inner(value = 1, label = "a"),
        owned_inner = Inner(value = 2, label = "b"),
        shared_inner = Inner(value = 3, label = "c"),
    )
    let info = o.introspect()
    for f in info.fields:
        match f.get(o):
            Nested(inner_obj):
                let inner_info = inner_obj.introspect()
                print "{f.name}: type={inner_info.typeName}"
                for inner_f in inner_info.fields:
                    print "    {inner_f.name} = {inner_f.get(inner_obj):?}"
            _:
                pass
# inline_inner: type=Inner
#     value = Int(1)
#     label = Str("a")
# owned_inner: type=Inner
#     value = Int(2)
#     label = Str("b")
# shared_inner: type=Inner
#     value = Int(3)
#     label = Str("c")
```

`'actor`/`'guard` fields work the same way for the FIRST level — `inner_obj.introspect()` shows the nested value's shape — but a `Field`/`Method` obtained from THAT `introspect()` call, used again against the same `inner_obj`, fails cleanly rather than working: `RefCell`/`Mutex`/`RwLock`'s own `Introspect` impl deliberately does not delegate the internal downcast hook through the lock (the same borrow-checker wall that killed an earlier `getMut()` design for this feature — a lock guard's lifetime is independent of `&self`'s, so a reference borrowed from a temporary guard can never be handed back). This is a real, permanent limitation, not a bug:

```boring
struct Counter as Introspect:
    int n

struct Holder as Introspect:
    Counter'actor locked

def main() throws:
    let h = Holder(locked = Counter(n = 1))
    let info = h.introspect()
    match info.fields[0].get(h):
        Actor(inner_obj):
            let inner_info = inner_obj.introspect()       # works — shows the shape
            print "type: {inner_info.typeName}"
            let failed = try? inner_info.fields[0].get(inner_obj)
            print "recursing into a field failed cleanly: {failed == nil}"
        _:
            pass
# type: Counter
# recursing into a field failed cleanly: true
```

Both examples are `boring build`-verified (real `cargo build`+run); see [`examples/introspect_nested_demo.br`](../examples/introspect_nested_demo.br) for the combined version (all five qualifiers on one struct).

> **Qualifying rules.** A field gets `Nested`/`Actor`/`Guard` only when its own type declares `as Introspect` — anything else still falls back to `Other`, exactly as before. `'inline`/`'owned` additionally require the target type to be `Clone` (the default for a plain struct — see [Mutable fields](#mutable-fields) — unless it holds a non-`Clone` field like an atomic, or an explicit `@derive(...)` omits `Clone`); `'shared`/`'actor`/`'guard` need no such check — cloning there only ever bumps a handle's refcount, never clones the wrapped value itself.
>
> **Scope, this round** — read-only: `get()` produces `Nested`/`Actor`/`Guard`, but `set()` on a nested-Introspect-typed field is not attempted (same as any other `Other`-falling-back field). Struct fields only — an enum's own variant fields (`Circle(Point center)`) keep falling back to `Other`; a `type let` field of a struct gets the same treatment as an ordinary field for free (it goes through the identical codegen path).
>
> **`boring run`** — same variants: `get()` on such a field returns `Nested(x)`/`Actor(x)`/`Guard(x)` from the field's declared qualifier, so a `match` written for one mode works in the other, and it prints the same (`Nested(Counter)`). Two differences remain: the interpreter does not apply the `Clone` requirement of `'inline`/`'owned` (a non-`Clone` nested type is `Nested` there, `Other` in generated Rust), and recursing through an `Actor`/`Guard` payload succeeds there instead of failing cleanly.

#### On enums

An enum's field set depends on which variant a given value actually is, so `introspect()`'s `variantName`/`variantIndex`/`fields` all answer per the runtime variant — `methods`, in contrast, is the same list regardless of variant (an enum's methods don't vary by variant, only its fields do):

```boring
enum Shape as Introspect:
    Circle(float radius)
    Rect(float width, float height)
    Point

    req string kind():
        "shape"

def describe(Shape s) throws:
    let info = s.introspect()
    print "{info.variantName} (#{info.variantIndex})"
    for f in info.fields:
        print "  {f.name} = {f.get(s):?}"
    for m in info.methods:
        print "  {m.name}() = {m.request(s, []):?}"

describe(Shape.Circle(2.0))
# Circle (#0)
#   radius = Float(2.0)
#   kind() = Str("shape")

describe(Shape.Point)
# Point (#2)
#   kind() = Str("shape")
```

Only **named** variant fields (`Circle(float radius)`, not a bare positional `Circle(float)`) are reachable — a field with no name has no string to look it up by. Enum variant fields never expose `set()` (`isRebindable` is always `false`): unlike a struct field, `VariantField` has no `var`/`mut` mechanism at all in Boring — there is no source syntax (`shape.radius = x`) that would grant this permission in the first place.

A struct has no variants of its own — it's treated as its own single, permanent "variant": `introspect().variantName` returns its type name and `variantIndex` is always `0`. This is what lets a struct and an enum share one uniform interface.

#### Type-level members

`type let`/`type var`/`type def`/`type req` members (see [Type-level members](#type-level-members--type) above) fold into the SAME `Field`/`Method` structs as ordinary instance members — `isInstance: false` marks them, and `get`/`set` (on `Field`) drop the `instance` argument entirely (an arity-differing overload — Boring's documented overloading resolves by parameter *count*, and `type let`/`type var` state is global/shared, not owned by any particular instance, so there's no instance to pass):

```boring
struct MathBox as Introspect:
    float x

    pub type let int maxItems = 10

    pub type req int square(int n):
        n * n

def main() throws:
    let m = MathBox(x = 1.0)
    let info = m.introspect()
    for f in info.fields:
        if !f.isInstance:
            let v = f.get()
            print "type field {f.name} = {v:?}"
    for meth in info.methods:
        if !meth.isInstance:
            let r = meth.call([FieldValue.Int(6)])
            print "type method {meth.name}(6) = {r:?}"
# type field maxItems = Int(10)
# type method square(6) = Int(36)
```

**`type var` — `set` by reflection.** A struct's `type var` appears as a type-level `Field` with `isRebindable: true`, and `f.set(value)` (no instance argument, mirroring `get()`) writes the shared state — the same state `Type.x` reads and `Type.x = v` writes:

```boring
struct Config as Introspect:
    int id
    pub type let int limit = 10
    pub type var int count = 0

def main() throws:
    let info = Config(id = 1).introspect()
    for f in info.fields:
        if f.name == "count": f.set(FieldValue.Int(42))
    print "{Config.count}"    # 42
```

Behaviour, identical in `boring run` and `boring build`: `set` goes through the field's `type set` when one is declared (exactly like the direct assignment `Config.count = v`, so validation logic still applies); a `type let` is `isRebindable: false` and `set` fails with `field 'limit' is not rebindable`; a value of the wrong primitive kind fails with `wrong argument type for 'count': expected an integer` (in `build` these are `Err(IntrospectError)`, in `run` a runtime error). As with instance fields, only `int`/`float`/`bool`/`string`-typed `type var`s round-trip through `FieldValue` — a `type var` of any other type reports `isRebindable: false` and keeps `get()` only.

Type-level methods use `call(args)` — no `request`/`modify` split, since there's no caller-privilege boundary to gate on instance mutability (there's no instance) the way `request`/`modify` gate on `Introspect instance` vs `mut Introspect instance`.

> **Scope** — instance-level reflection (`introspect()`, `Field`, `Method`) covers **structs and enums**. The *type-level* part described here covers a struct's `type let` (read-only) fields and `type def`/`type req` methods (`call`), and an **enum's** `type def`/`type req` methods (`call`; the same `Method` entries appear in every variant's `introspect().methods`). A struct's `type var` is readable and settable by reflection (see above). Not covered: `type set` as a standalone reflected method (it is applied automatically when `set`ting its `type var`), and **generic** structs/enums (no single type-parameter-independent Rust item to point a plain `fn` at). Enums have no `type let`/`type var` at all (rejected by the parser), so an enum has no type-level *fields* to reflect. `boring run` accepts raw values in `call([...])`, whereas `boring build` needs `FieldValue` (see the example above).

#### Dynamic dispatch

`Introspect` never has a member that returns `Self`, so — unlike the `Factory` trait above, whose `type def Self create()` has no `self` receiver and is only ever called statically (`Point.create()`), safely returning `Self` — it stays **object-safe**. A bare `Introspect` in type position means `Box<dyn Introspect>` (see [Traits as types](#traits-as-types) above), so a collection of values whose concrete types differ can still all be inspected uniformly:

```boring
struct Point as Introspect:
    float x
    float y
    string label

enum Shape as Introspect:
    Circle(float radius)
    Rect(float width, float height)
    Point

def main() throws:
    let [Introspect] items = [Point(x = 1.0, y = 2.0, label = "a"), Shape.Circle(3.0)]
    for item in items:
        print item.introspect().typeName
# Point
# Shape
```

**Rust equivalent**
```rust
let items: Vec<Box<dyn Introspect>> = vec![
    Box::new(Point { x: 1.0, y: 2.0, label: Arc::from("a") }),
    Box::new(Shape::Circle(3.0)),
];
for item in &items {
    println!("{}", item.introspect().typeName);
}
```

> **`boring build` only** — the `[Introspect] items = [...]` heterogeneous-array-literal form above needs the transpiler's trait-array-literal boxing machinery, which the interpreter (`boring run`) doesn't implement. The core reflection calls (`get`/`set`/`request`/`modify`/`call`, struct and enum) work identically under both backends — see the callout above for the one exception (`FieldValue.X(...)`-literal call arguments).

> **Note** — `Introspect` has no way to construct a new instance; adding one would mean returning `Self`, which a `dyn Introspect` value can't do. Pair it with [`Factory`](#type-level-methods-in-traits) (above) when you need both — its `type def`/`type req` members have no `self` receiver, so they're only ever called statically and can safely return `Self`:

```boring
trait Factory:
    type def Self create()

struct Point as Introspect, Factory:
    float x
    float y

    pub type def Point create():
        Point(x = 0.0, y = 0.0)

def main() throws:
    let p = Point.create()
    print p.introspect().typeName   # Point
```

> **Note** — `Introspect` is not a real derive macro (there's no proc macro backing it — the compiler synthesizes the `impl` directly from the struct's/enum's own declared fields/methods). Declare it in the header (`struct X as Introspect:` / `enum X as Introspect:`); `@derive(Introspect)` is rejected with a clear error pointing back here.

---

## 11. Error Handling

### Standard error enum — `Error`

Boring provides a built-in `Error` enum that is always available without any import. Use it instead of string errors for common failure conditions.

```boring
throw Error.Expired       # timeout expired
throw Error.Cancelled     # task was cancelled
throw Error.NotFound      # element not found
throw Error.InvalidInput  # bad argument
throw Error.OutOfBounds   # index out of range
```

Both styles below are equivalent — choose whichever you prefer:

**Style 1 — `catch` per variant (concise):**

```boring
try:
    let data = timeout(.fromSecs(5), fetch())
catch Error.Expired:
    print "timed out"
catch Error.Cancelled:
    print "task cancelled"
```

Each `catch Error.Variant:` clause handles exactly one variant.
Unlisted variants are **re-thrown** automatically to the caller.

**Style 2 — global `catch` + `match error:` (flexible):**

```boring
try:
    let data = timeout(.fromSecs(5), fetch())
catch Error:
    match error:
        Error.Expired:    print "timed out"
        Error.Cancelled:  print "task cancelled"
        _:                print "other error: {error}"
```

`catch Error:` binds `error` as a typed `Error` value.  
`{error}` in interpolation calls `Display` (e.g. `"timeout expired"`) — identically under `boring run` and the transpiled program.  
`match error: Error.Variant:` dispatches on variants — `_:` catches the rest.

**With a final `catch:` for other error types:**

```boring
try:
    process()
catch Error.InvalidInput:
    print "invalid input"
catch Error.NotFound:
    print "resource not found"
catch:
    print "unexpected error: {error}"   # catches everything else
```

**Rust equivalent**
```rust
#[derive(Debug, Clone)]
enum Error { Expired, Cancelled, NotFound, InvalidInput, OutOfBounds }
impl std::fmt::Display for Error { … }
impl std::error::Error for Error {}
```

| Variant | Thrown by | Meaning |
|---------|-----------|---------|
| `Error.Expired` | `timeout()` | Timer fired before the future completed |
| `Error.Cancelled` | `timeout()` in cancellable fn | Enclosing task was cancelled |
| `Error.NotFound` | user code | Key, file, or element not found |
| `Error.InvalidInput` | user code | Argument failed validation |
| `Error.OutOfBounds` | user code | Index outside valid range |

---

### Throwing functions

Annotate a function with `throws` to indicate it can fail:

```boring
int divide(int a, int b) throws:
    guard b != 0 else throw "division by zero"
    a / b
```

### `try … else` — expression with fallback

`try … else` is an **expression** that calls a throwing function (or runs a block of statements) and returns a fallback value if an exception is raised.
Unlike `try … catch:` (which is a statement), it always produces a value.

The variable **`error`** is automatically bound in the `else` branch to the **original thrown value** — the same value that was passed to `throw`. Its type is preserved:
- `throw "msg"` → `error` is a `string`
- `throw MyEnum.Variant` → `error` is `MyEnum.Variant` (matchable with `match`)
- `throw 42` → `error` is an `int`

String interpolation **`{error}`** always works regardless of the thrown type, because every Boring value has a Display representation.

All four combinations of inline / block bodies are valid:

```boring
# 1. inline try, inline else
let r1 = try divide(10, 0) else -1

# 2. inline try, block else  (error available)
let r2 = try divide(10, 0) else:
    print "failed: " + error
    -1

# 3. block try, inline else
let r3 = try:
    let x = compute()
    transform(x)
else -1

# 4. block try, block else — match on typed error
enum AppError:
    NotFound
    Timeout
    InvalidInput(string)

risky(int n) throws AppError:
    if n == 1: throw AppError.NotFound
    if n == 2: throw AppError.InvalidInput("bad value")

let r4 = try risky(1) else:
    match error:
        AppError.NotFound:          "not found"
        AppError.InvalidInput(msg): "invalid: {msg}"
        _:                          "other: {error}"
print r4   # not found
```

| Form | Try body | Else body | `error` bound |
|------|----------|-----------|---------------|
| `try expr else expr` | expression | expression | ✓ original thrown value |
| `try expr else: block` | expression | block | ✓ original thrown value |
| `try: block else expr` | block | expression | ✓ original thrown value |
| `try: block else: block` | block | block | ✓ original thrown value |

The last expression in each branch is the value of the whole expression.
Intermediate statements in a block try body propagate exceptions automatically — any throwing call that fails triggers the else branch.

> **`error` binding summary** — consistent across all error-handling forms:
> - `try … else` → `error` is the **original thrown value** (any type, matchable)
> - `catch:` → `error` is the **original thrown value** (same — `match error:` works)
> - `catch String:` → `error: string` — the original string value
> - `catch Int:` → `error: int` — the original integer value
> - `catch Float:` → `error: float` — the original float value
> - `catch Bool:` → `error: bool` — the original boolean value
> - `catch String, Int:` → desugared to one arm per type — `error: string` in the String arm, `error: int` in the Int arm
> - `catch MyEnum:` → `error: &MyEnum` — typed value, for dispatch

### `try: … catch:` — block form

`catch:` is a **statement** (does not produce a value) and binds `error` to the **original thrown value**, exactly like `try … else`. `match error:` with typed patterns works the same way:

```boring
try:
    risky()
catch:
    match error:
        AppError.NotFound:          print "not found"
        AppError.InvalidInput(msg): print "invalid: {msg}"
        _:                          print "other: {error}"
```

Bare `throw` (re-throw) inside a `catch:` body forwards the original error unchanged:

```boring
try:
    fetch(url)
catch:
    log_error(error)
    throw   # re-throw the original error to the caller
```

### Typed `catch`

Catch only errors of a specific type:

```boring
try:
    throw "something"
catch String:
    print "string error: {error}"
catch:
    print "other error"
```

The `error` variable is automatically bound in each catch block to the **original thrown value** with its native type:
- `catch:` → `error` is the original thrown value — matchable with `match error:`
- `catch String:` → `error: string`  •  `catch Int:` → `error: int`  •  `catch Float:` → `error: float`
- `catch MyEnum:` → `error: &MyEnum` — typed value for variant dispatch
- `catch String, Int:` → desugared to one arm per type — body duplicated with native error type per arm

String interpolation `{error}` always works regardless of the thrown type.

### Variant-level `catch`

For enum errors, catch individual variants with dot notation:

```boring
task string fetch(string url) throws:
    if url == "":
        throw Error.InvalidInput
    if url == "notfound":
        throw Error.NotFound
    return "ok"

try:
    let data = fetch(url)
    print "got: {data}"
catch Error.InvalidInput:
    print "invalid URL"
catch Error.NotFound:
    print "resource missing"
# Error.Expired, Error.Cancelled, etc. are re-thrown if not listed
```

Rules:
- Each `catch Enum.Variant:` clause handles exactly one variant.
- You can list any number of variants for the same enum.
- Variants of the same enum are grouped into a single runtime dispatch.
- Any variant **not** listed is **re-thrown** to the caller (or panics in `main` if uncaught).
- You can still add a plain `catch Enum:` or `catch:` after variant clauses to handle everything else.

### Multi-catch — multiple types, one handler

List types separated by commas to handle them in a single block:

```boring
try:
    throw "oops"
catch String, Int:
    print "string or int: {error}"

try:
    throw 42
catch String, Int:
    print "string or int: {error}"    # same handler, different type
```

`catch String, Int:` desugars to one arm per type — the body is duplicated, and `error` keeps its native type in each arm (`string` in the String arm, `int` in the Int arm). Rust type-checking validates the body against each arm independently:

```boring
# OK — {error} works for all types (Display)
catch String, Int: print "error: {error}"

# OK — each arm handles its type correctly
catch String, Int:
    match error:
        string s: print "string: {s}"
        int n:    print "int: {n}"
```

Any number of types can be combined:

```boring
try:
    do_something()
catch String, Int, Float:
    print "any scalar error: {error}"
catch:
    print "other: {error}"
```

Multiple typed clauses are still matched top-down — the first matching clause runs, the rest are skipped:

```boring
try:
    throw "hello"
catch Int:
    print "int"         # not reached
catch String:
    print "string"      # ← runs
```

### `guard … else throw`

```boring
string read_file(string path) throws:
    guard path.length > 0 else throw "empty path"
    "contents of {path}"
```

### Propagation across nested `throws` functions

A `throw` automatically propagates through every `throws` function in the call stack until it is caught by a `try:` block. No explicit forwarding is required.

```boring
int parse_int(string s) throws:
    guard s.length > 0 else throw "empty string"
    guard let n = (s as int) else throw "not a number: {s}"
    n

int double_parse(string s) throws:
    parse_int(s) * 2          # error from parse_int propagates up automatically

string process(string s) throws:
    let n = double_parse(s)   # error from double_parse propagates up automatically
    "result: {n}"

try:
    print process("42")      # result: 84
    print process("abc")     # throws → propagates through double_parse → process → caught here
catch:
    print "caught: {error}"  # caught: not a number: abc
```

A `throw` inside `parse_int` travels up through `double_parse` and `process` without any extra
syntax in those intermediate functions — they simply need to be marked `throws`.

> For the generated Rust representation (`BoringError`, `?` insertion), see [Advanced — Error handling internals](#advanced--error-handling-internals).

### Typed error — `throws ErrorType`

Append a concrete type name after `throws` to narrow the error from `Box<dyn Error>` to that type.
The type is most naturally an enum, but any type works.

```boring
enum CalcError:
    DivByZero
    Overflow

int checked_divide(int a, int b) throws CalcError:
    guard b != 0 else throw CalcError.DivByZero
    guard (a / b) < 1000000 else throw CalcError.Overflow
    a / b

let r1 = try checked_divide(10, 2) else -1     # 5
let r2 = try checked_divide(10, 0) else -1     # -1  (DivByZero)
```

The error type can also be a **module-qualified path**: `throws io.Error`, `throws db.QueryError` — the dot separator maps to `::` in Rust.

> For the internal Rust representation (`BoringError::Other`, `TypeId`, `BoringError::Str`/`String`) and the full untyped/typed comparison table, see [Advanced — Error handling internals](#advanced--error-handling-internals).

### `try?` — Result to Option

`try? expr` is shorthand for `try expr else nil`. It converts a `throws` function call (or a raw `Result<T, E>`) into an optional value: success becomes the value, any error becomes `nil`.

**With `throw` (idiomatic Boring)**
```boring
int divide(int a, int b) throws:
    if b == 0: throw "division by zero"
    return a / b

let int? r1 = try? divide(10, 2)   # 5
let int? r2 = try? divide(10, 0)   # nil

if let v = r1:
    print "got {v}"                 # got 5
```

**Rust equivalent**
```rust
fn divide(a: isize, b: isize) -> Result<isize, Box<dyn std::error::Error>> {
    if b == 0 { return Err("division by zero".into()); }
    Ok(a / b)
}

let r1 = divide(10, 2).ok();   // Some(5)
let r2 = divide(10, 0).ok();   // None

if let Some(v) = r1 { println!("got {}", v); }
```

**With `Result<T, E>` (Rust interop)**

When calling a function that returns a raw `Result<T, E>` (e.g. from a Rust library), `try?` works the same way:

```boring
Result<int, string> parse_count(string s):
    if s == "": return Err("empty input")
    return Ok(s.len())

let int? n = try? parse_count("hello")   # 5
let int? m = try? parse_count("")        # nil
```

> For a detailed compatibility matrix between Boring's `throw`/`catch` system and Rust's native `Result<T, E>` types, see [Advanced — Compatibility with Rust `Result` types](#advanced--compatibility-with-rust-result-types).

---

## 12. Optionals

An optional type is written `T?`. The absence of a value is `nil`.

```boring
let int? some_val = 42
let int? no_val   = nil
```

**Rust equivalent**
```rust
let some_val: Option<isize> = Some(42);
let no_val:   Option<isize> = None;
```

### `else` — nil coalescing

```boring
print "{some_val else 0}"   # 42
print "{no_val   else 0}"   # 0
```

**Rust equivalent**
```rust
println!("{}", some_val.unwrap_or(0));
println!("{}", no_val.unwrap_or(0));
```

### Optional fields in structs

```boring
struct Config:
    string? host
    int?    port
```

### `if let` — conditional unwrap

```boring
if let host = cfg.host:
    print "host = {host}"
```

### `guard let` — unwrap or early return

```boring
string connect(Config c):
    guard let host = c.host else return "no host"
    guard let port = c.port else return "no port"
    "Connecting to {host}:{port}"
```

### Optional chaining — `?.`

```boring
let name = user?.profile?.name
```

**Rust equivalent**
```rust
let name = user.and_then(|u| u.profile).map(|p| p.name);
```

### Optional call — `f?(args)`

Calls an optional function-typed value only when it is non-nil; otherwise the expression is `nil`. The result is optional (`int?` for a function returning `int`); with a `void` function it works as a plain statement.

```boring
use MakeInt as def int(int)
use Hook as def void()

struct S:
    MakeInt? make = nil
    Hook? hook = nil

def main():
    let s = S(make = (x):
        x + 7)
    let r = s.make?(3)      # 10 (an `int?`)
    let n = S().make?(3)    # nil
    s.hook?()               # no-op: hook is nil
```

It is sugar for `if f != nil: f(args) else: nil`, so the callee must be a side-effect-free variable or field path (`f`, `s.make`, `self.a.make`); anything else (`getF()?(x)`) is a parse error — bind it with `if let` first. Optional locals of function type are not yet supported by the transpiler independently of this syntax (`let MakeInt? f = ...`); use struct fields or parameters.

---

## 13. Generics

### Generic functions

```boring
T identity(T x):
    x

T first([T] items):
    items[0]
```

**Rust equivalent**
```rust
fn identity<T>(x: T) -> T { x }
fn first<T>(items: Vec<T>) -> T { items[0].clone() }
```

### Type parameter inferred from arguments

```boring
identity(42)      # T = int
identity("hello") # T = string
first([10, 20])   # T = int
```

### Generic structs

```boring
struct Pair<T, U>:
    T first
    U second

let p = Pair(10, "hello")
print "{p.first} / {p.second}"   # 10 / hello
```

**Rust equivalent**
```rust
struct Pair<T, U> { first: T, second: U }
```


### Explicit type arguments (turbofish)

A call that names its type arguments, `Struct<T>(...)`, `fn<T>(...)` or `obj.method<T>(...)`, gets its own specialised copy (`identity_int`); any other use stays an ordinary generic, with the type argument inferred.

```boring
def T identity(T x):
    x

print identity<int>(42)      # the specialised identity_int
print identity(42)           # unchanged: ordinary inferred generic
```

A method can introduce a type parameter of its own, separate from its struct's, and be called the same way:

```boring
struct Box<T>:
    var T value

    def U describe<U>(U extra):
        extra

mut b = Box<int>(5)
print b.describe<string>("hello")
```

How a method call is matched (by name), the `ext` and `enum` cases, optional chaining (`obj?.method<T>(...)`) and `mut` type arguments are in [Advanced — Explicit type arguments in depth](#advanced--explicit-type-arguments-in-depth).

### Trait constraints — `as`

Use `as` inside `<…>` to require a trait on a type parameter.

```boring
struct Wrapper<T as Display>:
    T item

string describe<T as Display>(T x):
    "value: {x}"

let w = Wrapper(3.14)
print describe(w.item)            # value: 3.14
```

Multiple constraints use `+`, mirroring Rust:

```boring
struct Tagged<T as Display + Eq>:
    T value
    string tag

let t = Tagged(42, "answer")
print "{t.tag} = {t.value}"       # answer = 42
```

**Rust equivalent**
```rust
struct Wrapper<T: Display> { item: T }
fn describe<T: Display>(x: T) -> String { format!("value: {}", x) }
struct Tagged<T: Display + Eq> { value: T, tag: String }
```

### Trait shorthand — `<Trait>`

When a type parameter is constrained by a trait and used **only once**, you can omit the explicit type parameter name and write `<Trait>` directly. This is a specialized generic — the compiler generates a fresh anonymous type parameter.

```boring
# <Drawable> in return position → impl Drawable (static dispatch, no heap allocation)
<Drawable> scale(float factor):
    Circle(radius = self.radius * factor)

# <Drawable> in parameter position → impl Drawable parameter
string describe(<Drawable> shape):
    shape.draw()

# Multiple <Drawable> — each is INDEPENDENT (different concrete types allowed)
<Drawable> transform(<Drawable> other):
    Circle(radius = 1.0)
```

**Rust equivalent**
```rust
fn scale(&self, factor: f64) -> impl Drawable { … }
fn describe(&self, shape: impl Drawable) -> Arc<str> { … }
fn transform(&self, other: impl Drawable) -> impl Drawable { … }
```

When you need the **same concrete type** in multiple positions — or you need to name the type parameter — use the explicit form:

```boring
# T must be the SAME type for parameter and return value
T echo<T as Drawable>(T shape):
    shape

# Two uses of the same type T
bool same_size<T as Drawable>(T a, T b):
    a.width() == b.width()
```

**Full comparison table**

| Boring | Rust | When |
|---|---|---|
| `Drawable f()` | `Box<dyn Drawable>` | Different concrete types at runtime |
| `<Drawable> f()` | `impl Drawable` | Single use, function picks type |
| `<Drawable> f(<Drawable> x)` | `(impl Drawable) -> impl Drawable` | Independent impl params |
| `T f<T as Drawable>(T x)` | `fn<T: Drawable>(T) -> T` | Same type in multiple positions |
| `struct S<T as Drawable>` | `struct S<T: Drawable>` | Generic struct with bound |

> **Rule of thumb:** use `<Trait>` for the common single-use case. Switch to `Trait` (bare) only when you need to collect or store values of *different* concrete types at runtime. Use explicit `T<T as Trait>` when the same type must appear in multiple positions.

### Labelled generic arguments

A generic argument can name the parameter it is for: `Pair<K = int, V = string>`, `Grid<N = 4>`. The label is the parameter's declared name, and the list is written the same way everywhere an argument list appears — constructor/function call, method turbofish, type position, `ext` header.

```boring
struct Pair<K, V>:
    K first
    V second

struct Grid<uint N>:
    int x

let a = Pair<K = int, V = string>(1, "one")
let b = Pair<V = string, K = int>(2, "two")     # any order among the labelled
let c = Pair<int, V = string>(3, "three")       # positional first, then labelled
let g = Grid<N = 4>(1)
let r = pick<U2 = string, T2 = int>(5, "x")     # function and method turbofish too
```

**Rules**
- Positional arguments come first, then labelled ones; a positional argument after a labelled one is an error.
- A parameter is given at most once (positionally or by label), and once any argument of a list is labelled **every** parameter must be given — there are no default arguments.
- Labels are scoped to their own list: in `Pair<K = int, V = Pair<K = string, V = int>>` the nested list has its own `K` and `V`. A trailing comma is allowed.
- Only uppercase-initial names are labels (declared type and const parameters are), so `a < b, c = d > (e)` and call-argument labels (`f(x = 1)`) are unaffected.
- A lifetime parameter has no label; give it positionally, first.

Labels are resolved right after parsing, against the callee's declaration — in this file or in a file it `use`s (sibling files, `[deps]` projects, `boring.*`) — and replaced by the positional arguments. Everything after that (checker, interpreter, transpiler, monomorphizer) sees positional arguments, so `boring run` and `boring build` behave and fail identically, and `Pair<K = int, V = string>` and `Pair<int, string>` are the same instance (one specialisation, `Pair_int_string`).

**Errors** (all with the position of the argument): `unknown generic parameter `X` of `Pair` (parameters: K, V)`, `generic parameter `K` of `Pair` is given more than once`, `positional generic argument after a labelled one`, `missing generic argument `V` of `Pair``, `takes 2 generic argument(s), got more`, and `labelled generic arguments need the declaration of `Name` in scope` when the callee is not declared in this file or an imported one (a built-in generic such as `Vec` has no labels).

In an `ext` header, labels name an instance: `ext Pair<K = int, V = string>:` is `ext Pair<int, string>:`; it cannot be mixed with parameters declared with `as`. A method turbofish whose receiver is not a bare type name (`obj.m<T = int>()`) is resolved by the method's name, which must be declared with one parameter list in scope.

**Rust equivalent**: none of its own — `Pair::<isize, Arc<str>>`, as for the positional spelling.

### Qualifier parameters

A struct, enum or `ext` block can leave the qualifier of some of its members open and let each use choose it. The parameter is **declared** with a leading tick (`'elem`, like a lifetime parameter, so it is never mistaken for a type parameter), **passed** as `label'qualifier` (`elem'actor`, the qualifier flavour of a labelled argument) and **used** as `T'label`:

```boring
struct Board<'elem>:
    var [mut Point'elem] cells = []

    def add(Point'elem p):
        cells.push(p)

let Board<elem'actor> a = Board()       # shared handles: `let q = a.cells[0]` aliases
mut b = Board<elem'inline>()            # plain values: no lock, an element read is a copy
```

This is the use-site answer to "One qualifier per declared type" (see *Element mutability*): `Board<elem'actor>` and `Board<elem'inline>` are two distinct, plain, non-generic types in the generated Rust (`Board_actor`, `Board_inline`, named like `Pair_int_string`), each with its methods and `ext` blocks, so the Rust stays readable and no "plain or locked" generic exists.

**In short**

- **Declare** `<'elem>` (it ranges over every qualifier a bare `T` may take), narrow it with `as` (`<'elem as 'inline|owned>`) and give it a default (`= 'inline`). **Pass** it as `Board<elem'actor>`: a qualifier parameter has no positional form.
- **A bare construction needs no `<...>`** when the written qualifier of an argument (`Board(cells = [a, b])` with `a` declared `Point'actor`) or the expected type (`let Board<elem'actor> b = Board()`) determines it. Otherwise it is an error, ``cannot infer qualifier parameter `elem` of `Board`, write `Board<elem'...>` ``, unless every parameter has a default.
- **Functions and methods** declare their own: `int count<'q>(Board<elem'q> b)` is specialised once per instance it is called with.
- `boring run` ignores qualifiers; `boring build` specialises.

Bounds with `as`, defaults, chains (`'observed`), passing a parameter on to an enclosing struct, enums and `ext` blocks, the exact order of the inference and the errors are in [Advanced — Qualifier parameters in depth](#advanced--qualifier-parameters-in-depth).

**A type argument carries its qualifier.** A plain `<T>` takes a qualified type as its argument: `T = Counter'actor` binds `T` to `Counter'actor` itself, and the declaration is specialised for it (`Entry_Counter_actor`), so what a use of `T` emits (the lock of an `'actor`, the plain access of an `'owned`) follows the argument:

```boring
struct Entry<T>:
    var mut T value

let Counter'actor c = Counter(5)
var mut e = Entry(c)                                        # T = Counter'actor, from the type written on c
var mut Entry<Counter'actor> f = Entry<Counter'actor>(c)    # written out
e.value.inc()                                               # takes the lock
```

- **Inference.** A bare construction or call infers `T` from a variable whose type is *written* with a qualifier (`let Counter'actor c`), and only then; any other call stays on the ordinary generic path.
- **A qualifier written on a slot is a constraint.** `def show<T>(T'owned a)` and `def show(a'owned)` refuse an argument written with another qualifier, naming both.
- **A field that follows a qualifier while another stays fixed** needs a qualifier parameter of its own: `struct Entry<T, 'q>`.

More in [Advanced — Qualifier parameters in depth](#advanced--qualifier-parameters-in-depth).

### Const generics — `<uint N>`

A **const generic** is a compile-time integer or bool value that is part of a type's signature. Write it as `<uint N>` (or `<int N>`, `<bool N>`) inside the generic parameter list — the type comes first, then the name, just like a regular variable declaration.

```boring
struct Stack<T, uint N>:
    [T]  data          # runtime storage
    int  len

    req uint capacity():
        N              # use N as a compile-time constant value

    req bool is_full():
        len == N as int
```

**Rust equivalent**
```rust
struct Stack<T: Clone + std::fmt::Debug, const N: usize> {
    data: Vec<T>,
    len:  isize,
}
impl<T: Clone + std::fmt::Debug, const N: usize> Stack<T, N> {
    fn capacity(&self) -> usize { N }
    fn is_full(&self)  -> bool  { self.len == N as isize }
}
```

Const generics work on functions too. The implicit type-param collection picks up `<uint N>` from parameter types automatically:

```boring
# N is inferred from the param type `Stack<T, uint N>` — no explicit <T, uint N> needed
T get(Stack<T, uint N> s, int i):
    guard i < N as int else throw Error.OutOfBounds
    s.data[i]

uint capacity_of(Stack<T, uint N> s):
    N
```

**Rust equivalent**
```rust
fn get<T: Clone + std::fmt::Debug, const N: usize>(s: &Stack<T, N>, i: isize) -> T {
    if !(i < N as isize) { return Err(…) }
    s.data[i as usize].clone()
}
fn capacity_of<T: Clone + std::fmt::Debug, const N: usize>(s: &Stack<T, N>) -> usize { N }
```

Or declare them explicitly and use `N` directly as a value in the body:

```boring
string describe<T, uint N>(Stack<T, uint N> s):
    "capacity={N}, used={s.len}"
```

| Boring syntax | Rust equivalent | Notes |
|---------------|-----------------|-------|
| `<uint N>` | `const N: usize` | Most common — array lengths, capacities |
| `<int N>` | `const N: isize` | Signed integer constant |
| `<bool B>` | `const B: bool` | Feature flag at compile time |

> `uint` maps to `usize` (not `u64`) for const generics — `usize` is the standard Rust type for sizes and indices.

### Compile-time dispatch (`dispatch`)

A const generic argument must be a literal (`Kernel<8>`), so building a const-generic kernel from a *runtime* value used to need a hand-written ladder, one copy of the body per value. `dispatch` writes that ladder for you:

```boring
req [float32]'kernel'unified warp_broadcast_gpu([float32]'kernel'global x, [uint8]'kernel'global w_packed,
                       [float32]'kernel'global bv, int fmt, int seq, int d_in, int d_out) throws:
    ...
    dispatch fmt in [8, 6, 2, 20]:
        mut k = WarpBroadcastKernel<fmt>(x, w_packed, bv, seq, d_in, d_out, warps_per_block)
        kernel:
            k(block = (32, warps_per_block), grid = (gx, gy))
        return k.y
```

The body is parsed once, then expanded **in the parser** into `if fmt == 8: ... elif fmt == 6: ... elif ... else: throw`, with `fmt` replaced by the arm's integer literal in expressions and in generic-argument/type positions (`WarpBroadcastKernel<fmt>` becomes `WarpBroadcastKernel<8>`, and `fmt` in the body reads `8`). Each arm therefore instantiates its own specialised kernel — there is no runtime parameter — on every backend that supports const-generic kernels (Metal, CUDA, ROCm, wgpu) and in `req` functions; later stages only see an ordinary `if` ladder.

- `NAME` is a plain variable; the values are integer literals (negative allowed), at least one, no duplicates. The substitution is purely textual over the arm's body: do not rebind `NAME` inside it.
- A value matching no arm throws `dispatch: unsupported fmt = 5 (expected one of [8, 6, 2, 20])`, so the enclosing function must be `throws`. To handle it yourself (or to use `dispatch` in a function that cannot throw), add an `else:` block after the body.
- Control flow is that of the ladder: an arm that does not `return` falls through to the code after the `dispatch`.
- `dispatch` is a contextual keyword: it only starts a statement when followed by `IDENT in`, so existing variables and functions named `dispatch` are unaffected.

### Inferred return types

A top-level `def` written without a return type, whose body says `return <expr>`, gets the type of that expression:

```boring
struct Response<S, P>:
    S status
    P payload

def fetchGreeting():                       # -> Response<int, string>
    return Response(status = 200, payload = "hello world")

def fetchScores():                         # -> Response<int, [int]>
    return Response(status = 200, payload = [12, 7, 31])

def next(int n):                           # -> int
    return n + 1
```

One generic struct, two instantiations, nothing written. The rewritten signature is what the checker, the interpreter and the generated Rust see, so `boring run` and `boring build` agree.

What it can type: literals, typed parameters and `let` bindings, arithmetic and comparisons, a cast, arrays and tuples of those, a struct built with `Name(...)` (a generic struct's parameters are unified from the argument types), an enum variant, a field read, a call to another function whose return type is written or itself inferred, and a `type def` factory call.

It is **best effort and never an error**. If the type of any returned expression cannot be determined (an unknown or imported function, a method call, an empty `[]` that nothing constrains, two `return`s of different types), the function is left exactly as written. Not typed this way, on purpose:

- A trailing expression is not turned into a return value. With a written return type the last expression is already the result; with none, the function stays `void` and the expression stays a discarded statement. Inferring a type from it would change the signature of every existing function that ends on a call, so only an explicit `return <expr>` counts.
- Overloaded names (one name, several declarations) are inferred per declaration, each body typed with its own parameters. A call to an overloaded name from inside a body is not typed (the overload is chosen by argument type), so a return that depends on one stays unresolved; when an overload returns a value whose type cannot be determined this way it is an error (`write the return type`), not a silent `void`.
- Recursive functions, mutually recursive ones, generic functions, methods (`def Type.name()` and struct/enum/`ext` members), `task`/`stream`/`native` functions, `def mut`, and functions inside a `mod` block.
- Qualified, borrowed and `mut` types: they belong to the qualifier inference.
- A function, struct or enum declared in a file the current one `use`s is seen like a local one: `def mk(): return Resp(...)` with `Resp` in `types.br` gets `Resp<int, string>`. Imports follow the usual visibility rules (a bare `use name` of a sibling file brings every top-level item, a multi-segment or `[deps]` one only the `pub` items, narrowed by `use mod(A, B)`; the embedded `boring.*` stdlib is read too), and a local declaration shadows an import. The checks that look at declarations (an untyped field given `[]`/`nil`, an array mixing two instances of an implicit-parameter struct) see imported structs as well. A callee that resolves nowhere (an unreadable import, an external Rust function) still leaves the return type unwritten: that is not an error, since `return g()` of a `void` external function is valid.
- An `@api` function: its signature must be written, and `@api` reports a returned value with no written return type.

A written `void` return type cannot be told from an omitted one, so a body that says `return <value>` under an explicit `void` is rewritten too instead of being reported (it was a contradiction before and still is when the value's type cannot be determined).

### Untyped parameters

A parameter of a top-level `def` can be written without a type. It is then a fresh type parameter of that function (named `T_<parameter>` in the generated Rust and in diagnostics), and each untyped parameter is its own parameter:

```boring
def show(label, value):                    # <T_label, T_value>, both Display
    print "{label}: {value}"

def twice(n):                              # <T_n>: Add + Copy, returns T_n
    return n + n

show("count", 3)                           # T_label = string, T_value = int
show(1, 2.5)                               # T_label = int,    T_value = float
```

The bounds are read off the *direct* uses of the parameter in the body, because a bare type parameter has no operations: printed or interpolated (`print x`, `"{x}"`) gives `Display`; `==`/`!=` between two untyped parameters gives `PartialEq`, `<`/`>`/`<=`/`>=` gives `PartialOrd` (`PartialOrd<T_b>` when the two sides are different parameters); `n + n`, `-`, `*`, `/`, `%` with the same parameter on both sides gives the operator trait with `Output = T_n`, and `Copy`. The return type is inferred as in [Inferred return types](#inferred-return-types) and may be the parameter's own type (`def keep(x): return x` is `T_x`).

Passing the parameter as is to another function of the same scope (the file, or the same `mod`) carries that function's bounds over (an untyped parameter's inferred ones, or the bounds written on a generic parameter such as `<T as Display>`; a name declared more than once, an overload, is ambiguous and propagates nothing): `def describe(y): label(y)` needs `Display` when `label(x)` prints `x` (through any number of hops). The untyped-field construction error (`[]`/`nil` for an untyped field) also looks inside a `mod`. Bounds that name another parameter (`PartialOrd<T_b>`) are not carried over, and neither are a labelled argument or a literal. What does not add a bound, on purpose: passing the parameter to a function this rule cannot see (a method, another file), a method call on it, and `x + 1`. The generated Rust is then rejected by rustc with the missing bound named, and writing the parameter's type is the way out. Two untyped parameters are independent, so `def larger(a, b)` returning either one cannot be typed (it needs `a` and `b` to share one type: write `T larger(T a, T b)`). Such a function is an error, `cannot infer the return type of `larger``, instead of silently becoming `void`. The error is raised only when a returned expression certainly produces a value (a literal, a variable, a field or index read, an array or tuple, a cast, arithmetic), whatever the conditions around it, so a `void` function (`def log(x): print x`) or one returning a call it cannot see through is never reported. Functions declared inside a `mod` get the same inference and the same error (each `mod` is its own scope for resolving calls).

Still an error, with the same message as before: an untyped parameter of a method (`def Type.name(..)`), of a `task`/`stream`/`native` function, or one with a default value.

### Untyped fields

A field of a `struct` can be written without a type: a lone name, with or without `let`/`var`/`mut`. It is then a fresh type parameter of the struct (named `T_<field>` in the generated Rust and in diagnostics), fixed by each construction, so one declaration gives as many instances as it is built with:

```boring
struct Response:
    status              # no keyword: same as `let status`, immutable
    var payload         # `var`/`mut` work as on a typed field, the type stays generic

def fetchGreeting():                       # -> Response<int, string>
    return Response(status = 200, payload = "hello world")

def fetchScores():                         # -> Response<int, [int]>
    return Response(status = 200, payload = [12, 7, 31])
```

It is the same thing as writing `struct Response<S, P>` with `S status` and `P payload`, minus the parameters. As for an [untyped `def` parameter](#untyped-parameters), the bounds come from how the struct's own methods use the field directly (`"{status}"` or `self.status` interpolated or printed gives `Display`, `==` gives `PartialEq`, ...); a use that adds no bound is rejected by rustc, naming it, and writing the field's type is the way out.

A field may have a default value (`retries = 0`): the default types the field only when the construction does not supply it, and an argument always wins. `Request(url = "/x")` is `Request<string, int>`, `Request(url = "/x", retries = 1.5)` is `Request<string, float>`; the default is not evaluated in the second one, so it need not be compatible with the overriding type. There is no implicit numeric coercion (`retries = 1` binds `int`; write `1.0` for a `float`). A field of a `view` follows the rules in "Untyped fields of a view" below, and an argument with no type of its own (`Response(status = 200, payload = [])`, `{}`, `{=}`, `nil`) is an error naming the field (`cannot infer the type of `Response.payload``): there is nothing to fix the parameter with, so give the field a type.

**Naming the struct in a type.** The struct is generic over its untyped fields, so a mention of it in a type position must write the arguments, in field order: `Response<int, string> make()`, `let Response<int, string> r = ...`. A bare `Response` there is an error naming the struct and its parameters (`` `Response` has implicit parameters (status, payload): a mention of it in a type must give their types, in that order, e.g. `Response<int, int>` ``), reported by `boring run` and `boring build` alike. It is the same rule as for a [qualifier parameter](#qualifier-parameters) (a bare use needs its arguments), and it replaces a rustc `E0107` on generated code that `boring run` used to let through. A construction, `Response(status = 200, payload = "x")`, needs no arguments: they come from the values. The labelled form (`Response<status = int, ...>`) is not accepted for implicit parameters yet.

**One exception: a parameter of a `def`.** A parameter typed with the bare struct makes the *function* generic over that struct's parameters, a fresh set for each parameter, so the caller chooses them:

```boring
def describe(Response r):             # describe<T_r__status, T_r__payload>(Response<..> r)
    print "{r.status}"                # T_r__status: Display; payload needs nothing

def both(Response a, Response b):     # two independent instances
    print "{a.status} {b.status}"
    describe(a)                       # bounds flow through the call, as for untyped parameters
```

The bounds are read off the uses of `r.field` in the body with the rules of [untyped parameters](#untyped-parameters), each `r.field` counting as an untyped parameter of its own (printed gives `Display`, `r.status > 0` gives `PartialOrd<isize>`, ...); a use that cannot be bounded is an error naming it (`cannot use the untyped parameter `r.status` with the method call `.foo()``). A method call on `r` (`r.summary()`) also brings the struct's own bounds. Only a top-level `def` or one in a `mod`, and only a struct of the same file or `mod` whose parameters are all implicit; a `task`/`stream`/`native` function, a method (`def Type.f`), a parameter with a default value, `Response?`/`[Response]`, a return type, a field and a `let` annotation keep the error above (write `Response<int, string>`). A struct imported from another file is not handled yet either.

A struct that names itself, a view's fields and what an untyped parameter or field cannot do are in [Advanced — A struct that names itself, and arrays of instances](#advanced--a-struct-that-names-itself-and-arrays-of-instances), [Advanced — Untyped fields of a view](#advanced--untyped-fields-of-a-view) and [Advanced — What an untyped parameter or field cannot do](#advanced--what-an-untyped-parameter-or-field-cannot-do).

## 14. Closures and Higher-Order Functions

### Inline closure

```boring
let double  = (n): n * 2
let add_one = (n): n + 1
```

**Rust equivalent**
```rust
let double  = |n: isize| n * 2;
let add_one = |n: isize| n + 1;
```

### Block closure

```boring
let classify = (int n):
    if n > 0: "pos"
    elif n < 0: "neg"
    else: "zero"
```

**Rust equivalent**
```rust
let classify = |n: isize| {
    if n > 0 { "pos" } else if n < 0 { "neg" } else { "zero" }
};
```

### Closures as arguments

```boring
numbers.map((n): n * 2)
numbers.filter((n): n % 2 == 0)
```

### Trailing closures

When the last argument of a call is a closure, it can be written **outside the parentheses** — or the parentheses can be omitted entirely when there are no other arguments. The closure follows the call with a space, then the usual `(params): body` syntax.

```boring
# Standard — closure inside parens
numbers.map((n): n * 2)

# Trailing — closure outside parens (no other args)
numbers.map (n): n * 2

# Trailing with prior args
numbers.reduce(0) (acc, n): acc + n
```

**Multi-line trailing closure** — the body is indented as a block:

```boring
let big = [1, 10, 2, 9, 3].filter (n):
    n > 5
# [10, 9]
```

**No-paren single-parameter shorthand** — when the closure takes exactly one parameter and its body is a single expression, the parentheses around the parameter can also be dropped:

```boring
# (n): ... → n: ...
numbers.map n: n * 2
numbers.filter n: n % 2 == 0
```

All three forms produce identical results:

```boring
let words = ["hello", "world", "boring"]

# equivalent — all yield ["HELLO", "WORLD", "BORING"]
let a = words.map((w): w.upper())
let b = words.map (w): w.upper()
let c = words.map(:upper())          # closure shorthand (field/method on arg) — parens required
```

**Rust equivalent**
```rust
numbers.iter().map(|n| n * 2).collect::<Vec<_>>()
numbers.iter().filter(|n| n % 2 == 0).cloned().collect::<Vec<_>>()
```

> **Note** — a multiline trailing closure cannot be immediately chained with `.method()`. Wrap the whole call in parentheses instead:
> ```boring
> # Error — ambiguous where the closure ends
> # list.filter (n):
> #     n > 0
> # .map((n): n * 2)
>
> # OK — explicit parens
> let result = (list.filter (n):
>     n > 0).map((n): n * 2)
> ```

**Zero-arg trailing body** — when the trailing closure takes no parameters, three forms are available:

```boring
# Inside the argument list — explicit zero-arg closure
timeout(.fromSecs(5), (): fetch(url))

# After the argument list — bare colon separator
timeout(.fromSecs(5)): fetch(url)

# Without any separator — command style (same-line only)
timeout(.fromSecs(5)) fetch(url)
```

The three forms are equivalent. Choose the one that reads most naturally:
- `():` inside parens — always unambiguous, works anywhere
- `f(args): body` — clean for single-expression bodies
- `f(args) body` — closest to `task(dur) expr` style; same-line only

Multi-line zero-arg body uses the colon form:

```boring
timeout(.fromSecs(10)):
    let data = download(url)
    parse(data)
```

**Limitation — single-identifier argument ambiguity**

When the content between `()` consists **only of bare identifiers**, the parser cannot tell whether they are call arguments or closure parameters, and resolves them as **closure parameters**:

```boring
timeout(deadline): fetch(url)    # (deadline): is a 1-param closure, NOT a call arg
timeout(dur1, dur2): fetch(url)  # (dur1, dur2): is a 2-param closure
```

The truly unambiguous forms are those where at least one argument contains something that cannot be a closure parameter — an operator, a dot, a literal, or a function call:

```boring
timeout(Instant.now() + dur): fetch(url)   # unambiguous (contains .)
timeout(.fromSecs(5)): fetch(url)          # unambiguous (contains .)
timeout(5): fetch(url)                     # unambiguous (literal)
```

**`do` — unambiguous trailing closure marker**

Use `do` after a call to introduce a trailing closure when the arguments are plain identifiers. `do` is optional — it is only needed when other forms would be ambiguous. It supports all closure shapes:

```boring
# Zero-arg
timeout(deadline) do: fetch(url)       # ← deadline is a call arg, not a closure param
timeout(deadline) do fetch(url)        # same, no separator

# Single param
nums.map do (n): n * 2                 # explicit parens
nums.map do n: n * 2                   # no-paren shorthand

# Multi-param
nums.reduce(0) do (acc, n): acc + n    # explicit parens
nums.reduce(0) do acc, n: acc + n      # no-paren shorthand

# Multiline
timeout(deadline) do:
    let data = download(url)
    parse(data)
```

All existing trailing closure forms remain valid and are preferred when unambiguous. `do` is a deliberate escape hatch for the identifier-only argument case.

### Closures in collections

```boring
let pipeline = [double, add_one, double]
var val = 3
for fn in pipeline:
    val = fn(val)
```

### Closure shorthand

When a closure works on a single argument, three compact forms are available:

| Form | Meaning | Example |
|---|---|---|
| `(p): expr` | standard closure | `(p): p.name` |
| `(p, q): expr` | two-param closure | `(acc, n): acc + n` |
| `(): expr` | zero-arg closure | `(): fetch()` |
| `p: expr` | no-paren single param | `p: p.length > 3` |
| `:member` | implicit param, field/method | `:name`, `:upper()` |
| `:member op value` | implicit param + operator | `:length > 3`, `:age == 18` |

```boring
struct Person:
    string name
    int    age

    req bool is_adult():
        self.age >= 18

let people = [Person(name = "Alice", age = 30), Person(name = "Bob", age = 15)]

# All equivalent forms
let names   = people.map((p): p.name)    # standard
let names2  = people.map(p: p.name)      # no-paren param
let names3  = people.map(:name)          # implicit param

let adults  = people.filter((p): p.age >= 18)   # standard
let adults2 = people.filter(p: p.age >= 18)      # no-paren param
let adults3 = people.filter(:age >= 18)          # implicit param + operator
let adults4 = people.filter(:is_adult())         # implicit param, method
```

The `:` prefix signals an implicit-param closure; what follows is a member access on the argument, optionally continued with a binary operator:

```boring
let words = ["the", "quick", "brown", "fox"]

words.filter(:length > 3)          # keeps words longer than 3 chars
words.map(:upper())                # upper-cases each word
words.filter(:length == 5)         # exact length match
```

Chaining is supported — `:a.b` becomes `(x): x.a.b`:

```boring
struct Address:
    string city

struct Employee:
    Address address

let employees = [Employee(address = Address(city = "Paris"))]
let cities = employees.map(:address.city)    # (e): e.address.city
```

The `:field op expr` form covers only a single operator. For compound conditions, use the named-param form:

```boring
# compound condition — use named param
words.filter(w: w.length > 3 and w.length < 8)
```

**Rust equivalent**
```rust
people.iter().map(|p| p.name.clone()).collect::<Vec<_>>();
people.iter().filter(|p| p.age >= 18).cloned().collect::<Vec<_>>();
words.iter().filter(|__x| __x.len() as isize > 3).cloned().collect::<Vec<_>>();
```

### Trailing array-block sugar

The trailing-closure sugar above is keyed on the *type of the callee's last parameter*: when it's `Fn(...)`-typed, a trailing `(params): body` is a closure. The same idea generalizes to a second case: when the last parameter is a **trait-object array** — `[dyn SomeTrait]` (see [Traits as types](#traits-as-types)) — a bare call name (optionally with other, labeled, arguments) followed by `:` and an indented block of **one item per line** desugars to that trailing array argument instead.

```boring
Column:
    Text("{count}")
    Row:
        Button("-").on_click(Message.Decrement)
        Button("+").on_click(Message.Increment)
```

is exactly equivalent to:

```boring
Column([
    Text("{count}"),
    Row([
        Button("-").on_click(Message.Decrement),
        Button("+").on_click(Message.Increment),
    ]),
])
```

An item may carry a multi-line closure argument: indent the closure body relative to the item and close the call's `)` on the body's last line.

```boring
Column:
    Button(label = "+", onActivate = ():
        taps += 1)
    Button(label = "-", onActivate = ():
        taps -= 1)
```

`if`/`elif`/`else` and `for` are allowed as lines inside the block, desugaring to an imperative builder (push per line, conditional push for `if`, looped push for `for`) instead of a plain array literal:

```boring
Column:
    Text("{count}")
    if show_details:
        Text("more info")
    for item in items:
        Text("{item}")
```

conceptually desugars to:

```rust
{
    let mut __children: Vec<Box<dyn View>> = Vec::new();
    __children.push(Box::new(Text::new(format!("{}", count))));
    if show_details {
        __children.push(Box::new(Text::new("more info")));
    }
    for item in items.iter() {
        __children.push(Box::new(Text::new(format!("{}", item))));
    }
    Column::new(__children)
}
```

Nesting works: a line inside the block that is itself another trailing array-block call (`Row:` above) is resolved the same way, independently, before its parent is.

**Keyed iteration — `for x in xs with <key>:`.** Inside a collect block, a `for` may carry a `with <key>` clause giving each iteration an identity. The iteration's items are gathered into one array and pushed as a single `KeyedGroup(key, items)` element (so the key identifies the whole iteration subtree, however many items it emits); nested keyed loops nest their groups. `KeyedGroup` is an ordinary symbol the caller must have in scope — the compiler gives it no meaning beyond this call shape, and the library that defines the collecting trait (e.g. a UI toolkit) provides it. A `for … with` anywhere else (an imperative loop, a trailing-closure body) is a checker error: there is no iteration identity to attach the key to. Key *types* are bounded by `IdentityKey` (see `boring.identity`); the call-site bound check and omitting `with` for an `Identifiable` element are not implemented yet.

**Disambiguation is by resolution, not by spelling.** `Column:` (bare) shares its exact token shape — `Ident Colon` followed by a real indented block — with the pre-existing no-paren closure shorthand just above (`n: n * 2`'s multi-line form), and `Column(args):` shares its shape with the pre-existing "zero-arg trailing body" sugar (`timeout(...): body`). Rather than telling these apart by how the callee is spelled (an earlier revision required an uppercase-led name — abandoned, since PascalCase-for-types is a convention this compiler doesn't otherwise check as a semantic rule, and it wrongly forced *every* uppercase-led `Ident: <block>` into this sugar even when it should have been an ordinary trailing closure), the parser produces one generic node for the ambiguous shape and resolution decides its meaning by looking `callee` up in this file's own declarations:

| `callee` resolves to... | Meaning |
|---|---|
| a known function/struct constructor whose **last parameter is `[dyn SomeTrait]`** | this sugar — collect into that trailing array argument |
| a known function/struct constructor whose **last parameter is `Fn(...)`** | the ordinary, pre-existing trailing-closure sugar (tail semantics) — exactly `callee(...args, (): body)` |
| a known function/struct constructor whose **last parameter is anything else** | a compile error naming the mismatched type — never silently misinterpreted |
| not a known callable in this file at all, written **with** an (even empty) `(...)` argument list | the ordinary trailing-closure sugar (tail semantics) — this is what `Column():`/`timeout(...):` already meant before this sugar existed, for any callee this resolution step simply doesn't know about (a builtin, an external function, anything not declared in *this* file) |
| not a known callable in this file at all, written **without** any parentheses | the pre-existing no-paren closure-literal shorthand, unchanged — `callee`'s own name becomes the closure's single implicit parameter |

Only the "known callable, wrong last-parameter type" row is a hard error — every other outcome resolves to something runnable, so this sugar can never misfire on a call site whose callee it simply doesn't recognize (crucially, this keeps builtins/external functions used with the pre-existing zero-arg trailing-body sugar working exactly as before). Resolution also sees callees declared in imported files — same-project siblings (`use lib`, `use lib.Column`), `[deps]` projects, and `boring.*` stdlib modules — with the ordinary import visibility (a bare `use` imports everything; a multi-segment or dependency `use` imports only `pub` items, narrowed to the named ones), and a local declaration shadows an imported one. A transparent `use Alias as Original` declaration also gives `Alias` the imported callable's signature, so the alias selects the same collect or trailing-closure semantics; a `type Alias as Original` newtype remains a distinct constructor.

**Scoping rules**

1. **No chaining after a multiline trailing array-block**, for the same parsing-ambiguity reason a multiline trailing closure can't be chained (see the note above). Pass any "modifier" arguments as ordinary labeled arguments before the colon instead:
   ```boring
   Column(spacing = 8):
       Text("a")
       Text("b")
   ```
2. **Expression position only, and only after a real indented block.** `Column: expr` on a single line (no block) is never this sugar — it stays the pre-existing closure shorthand's meaning unconditionally, regardless of resolution. This sugar is only ever considered for a call name (or call-with-labeled-args) directly followed by `:` and a newline-then-indented block, so it never shadows any statement/item-level construct (`struct`/`enum`/`trait` declarations, `match`, `if`/`for`/`while` statements, function/method definitions all keep their existing grammar unchanged).

---

## 15. Modules

### Defining a module

```boring
mod math_utils:
    pub float hypot(float a, float b):
        sqrt(a * a + b * b)

    pub float clamp_f(float v, float lo, float hi):
        max(lo, min(v, hi))
```

**Rust equivalent**
```rust
mod math_utils {
    pub fn hypot(a: f64, b: f64) -> f64 { (a*a + b*b).sqrt() }
    pub fn clamp_f(v: f64, lo: f64, hi: f64) -> f64 { lo.max(v.min(hi)) }
}
```

### Importing — `use`

> Every form below is a **multi-segment** path (`module.item`, `module.*`).
> For splitting one project across sibling `.br` files with a bare,
> single-segment `use <name>` (no dot), see [Same-project multi-file — bare
> `use <name>`](#same-project-multi-file--bare-use-name) further down.

Import all public items from a module:

```boring
use math_utils.*
```

**Rust equivalent**
```rust
use math_utils::*;
```

Import one or several items by name:

```boring
use math_utils.hypot
use math_utils.hypot, clamp_f
```

**Rust equivalent**
```rust
use math_utils::hypot;
use math_utils::{hypot, clamp_f};
```

Rust standard library:

```boring
use std.collections.HashMap, HashSet
use std.io.Write, BufRead
```

**Rust equivalent**
```rust
use std::collections::{HashMap, HashSet};
use std::io::{Write, BufRead};
```

### First-party stdlib — `use boring.<module>`

`boring.<module>` resolves against the compiler's own embedded standard
library (`stdlib/*.br`, compiled straight into the `boring` binary — see
`stdlib/README.md`) rather than a project-relative file. It works
identically under `boring run` and `boring build`, with no setup: since
`boring` is only ever installed as a single binary (`cargo install --git`/
`--path .`), there is no separate stdlib directory to place anywhere.

```boring
use boring.collections.*             # everything in the module
use boring.collections.Stack         # one item
use boring.collections.Stack, Queue  # several items
```

The same rule as any other multi-segment `use` applies (see above): a bare
`use boring.collections`, with no `.*` and no named items, does **not**
mean "the whole module" — the parser always treats a path's final segment
as a selected item name, so that would mean "import the item `collections`
from a module named `boring`". Always write `.*` or name concrete items.

**What's in `boring.*` today:**

| Module | Provides |
|---|---|
| `boring.collections` | `Stack<T>` (LIFO) and `Queue<T>` (FIFO) — genuine composite types built on `[T]`, not re-exports of anything already global |
| `boring.identity` | `IdentityKey` (marker trait with a native blanket implementation for every owned `Clone + Eq + Hash` type — floats, dicts, sets and function values are excluded) and `Identifiable` (`type ID as IdentityKey` + `req ID id()`), the element-identity contract for keyed iteration (`for x in xs with key:`, see [Trailing array-block sugar](#trailing-array-block-sugar)) |

**Nothing already free moves behind an import.** `[T]`/`{T}`/`{K=V}`
literals and every native method already callable on them, the always-
loaded global functions (`print`, `assert`, `pow`, …), and the built-in
`Error` enum stay unconditionally global exactly as before — see the
"Built-in Types & Functions Reference" below. A `boring.*` module only ever
adds *new* functionality that doesn't already exist for free.

### Named cross-project dependencies — `[deps]` and `use <name>.xxx`

A project can declare a dependency on *another Boring project's* source in
its own `boring.toml`:

```toml
[deps]
numlib   = "../boring-numlib"                           # a path — resolved
                                                         # relative to this
                                                         # boring.toml's own
                                                         # directory
otherlib = { path = "../other-lib" }                    # same thing, explicit
somelib  = { git = "https://github.com/me/somelib" }    # git — default branch
pinned   = { git = "...", rev = "a1b2c3d" }              # git — exact commit
onbranch = { git = "...", branch = "main" }              # git — a branch
attag    = { git = "...", tag = "v1.2.0" }               # git — a tag
```

A `git` dependency is cloned into a persistent local cache the first time
it's needed (`~/Library/Caches/boring/git-deps` on macOS, `~/.cache/boring/
git-deps` on Linux, or `$BORING_CACHE_DIR` if set). A `rev`-pinned
dependency needs no network at all once its commit is cached — it's
already exact. `branch`/`tag`/the default branch are **pinned to whatever
commit they last resolved to** in a `boring.lock` file (auto-created next
to `boring.toml`, analogous to `Cargo.lock`) — resolving the same project
again reuses that exact commit, with no fetch and no drift, even if the
upstream branch has since moved on. Run `boring update` (or `boring update
<name>` for just one dependency) to deliberately move a `branch`/`tag`/
default-branch dependency forward — it force-refreshes, ignoring the
current lock entry, and rewrites `boring.lock` with whatever it lands on.
Changing what a dependency asks for in `boring.toml` (e.g. switching
branches) is detected automatically and invalidates its old lock entry.
Only one of `branch`/`tag`/`rev` may be given.

`boring.lock` is generated, not hand-edited — but is a plain text file
worth committing to version control, same as `Cargo.lock`, so every clone
of the project resolves the same commits.

`boring run`/`boring build` accept two flags for stronger guarantees:

- **`--locked`** — refuse to create or change a `boring.lock` entry. A
  dependency that already has a matching lock entry is unaffected either
  way; a brand-new dependency, or one whose `boring.toml` config changed
  (different URL, switched branch), becomes a hard error instead of a
  silent fresh resolve-and-write. Run `boring update` first if that's what
  you actually want.
- **`--offline`** — refuse any network access. Something already fully
  resolvable from the local cache (a `rev`-pinned dependency, or a
  `branch`/`tag`/default-branch dependency with a matching lock entry
  whose commit is cached) still works; anything that would need a `git
  clone`/`git fetch` is a hard error instead of an attempt.

Using both together is the strictest combination — good for CI: a build
either reproduces exactly what's committed with zero network calls, or
fails loudly instead of silently doing something different. `boring
update` ignores both flags — forcing a fresh resolution past the lock is
its entire purpose.

An entry can also declare a **`version` requirement**, checked against the
dependency's own `[project] version`:

```toml
[deps]
numlib  = { path = "../boring-numlib", version = "^1.2" }
somelib = { git = "...", branch = "main", version = "~2.0" }
```

Three forms, same semantics as Cargo's: `^1.2` ("compatible with" — the
left-most nonzero component is fixed, everything to its right may vary
upward: `^1.2.3` matches `1.9.0` but not `2.0.0`; a `0.x` version treats
minor as that boundary instead, and `0.0.x` treats patch as it — `^0.2.3`
matches `0.2.9` but not `0.3.0`; `^0.0.3` matches only `0.0.3`); `~1.2`
("patch-level only" — `~1.2.3` matches `1.2.9` but not `1.3.0`; `~1`
with no minor given allows any `1.x.y`); `=1.2.3` (exact). A bare
`version = "1.2.3"` with no leading symbol defaults to `^`, same as
Cargo's own bare-version dependency shorthand.

**Important — this is a compatibility *assertion*, not a version
solver.** A `path` or `git` (`branch`/`tag`/`rev`) entry already names one
exact, singular target — there is no registry and no list of candidate
versions for Boring to search over and pick a "best fit" from, unlike a
real package manager resolving several dependents' ranges against one
shared package. `version` just declares what you expect and gets you a
clear error at resolve time if the dependency you're actually pointing at
doesn't declare a satisfying version, instead of silently building
against a possibly-incompatible sibling project:

```
error: dep 'numlib' requires version ^1.0.0 but '/path/to/numlib'
(resolved from '{ path = "../numlib", version = "^1.0" }') declares
version 0.9.0
```

A dependency with no `boring.toml` at all (a `path` dependency isn't
required to have one) is an error too if `version` is given — there's
nothing to check the requirement against. Checked once per `[deps]` line
against whatever that line itself resolved to, independent of the
transitive collision-merge below: a transitive entry later shadowed by a
top-level override with the same name still gets its own version checked
against what it itself named. This does **not** change the "two different
targets" collision policy at all — that's still an unconditional hard
error regardless of version compatibility, since there's still only one
literal target per `[deps]` line to reconcile.

Either way, the dependency is just a plain directory with a `src/`
convention — it doesn't need its own `boring.toml`. Import from it exactly
like `boring.<module>`:

```boring
use numlib.big_uint.*             # everything in numlib/src/big_uint.br
use numlib.big_uint.BigUint       # one item
use numlib.big_uint.BigUint, BigInt
```

Same rule as `boring.*` above: a bare `use numlib.big_uint`, with no `.*`
and no named items, does **not** mean "the whole module" — the parser
always treats a multi-segment path's final segment as a selected item
name.

This works identically under `boring run` and `boring build` (including
the GPU targets), resolved via `find_project_root` from whatever file you
point the compiler at — no need to `cd` into the project first. A file
genuinely missing under a *declared* dependency's `src/` is a hard error
(you named the dependency for exactly this purpose); an ordinary prefix
that isn't a declared dependency name (e.g. a real external crate) falls
through to the usual behavior unaffected.

**Rules:**
- `std`, `crate`, and `boring` are reserved — a project cannot declare a
  dependency under any of those names.
- **Transitive**: if `numlib` itself has its own `boring.toml` `[deps]`,
  those are followed too, recursively — so `numlib`'s own dependencies'
  names become available to your project as well (and to `numlib`'s own
  source). Cycles and diamonds (two dependencies sharing a third) are
  handled — a project's `[deps]` is only ever expanded once, however many
  paths reach it. If the *same name* resolves to two different targets
  somewhere in the graph, your project's own top-level `[deps]` entry
  always wins if it declares that name; otherwise it's a hard error (no
  automatic pick — rename one side).
- A `git` dependency needs the `git` CLI installed and on `PATH`.

See `docs/cross-project-code-sharing-gap.md` for the motivation (sharing a
real module — e.g. an exact-arithmetic `BigUint` tower — between sibling
projects without copy-pasting it). For splitting *this* project's own
sources across sibling files, without a separate project directory or a
`[deps]` entry, see the next section.

### Same-project multi-file — bare `use <name>`

A **bare, single-segment `use <name>`** (no dot at all) is a third, distinct
import form — separate from `mod name: ...` blocks, multi-segment `use
module.item`, and the `[deps]`/`use boring.<module>` forms above. It lets a
single project split its source across multiple sibling `.br` files with no
`boring.toml` setup at all — used throughout the self-hosted interpreter (`boring-self-interpreter`)
(`main.br` does `use tokens`, `use ast`, `use lexer`, … against sibling
`tokens.br`/`ast.br`/`lexer.br` files) and in `scratch-boring/boring/
scratch.br` + `sb3_loader.br`.

```boring
use tokens     # loads ./tokens.br (sibling of the file containing this line)
use ast
use lexer
```

**Resolution rule**: the parser treats any `use` path with exactly one
segment (no `.`) as "load `<name>.br` and import everything", rather than
"import the item `<name>`" (that reading only applies once a path has two or
more segments — see the multi-segment forms above). The file is searched
for, in order:

1. The **directory of the file containing the `use` statement** (not the
   entry file, not the process's cwd) — always checked first, and, for a
   chain of sibling imports, each file's *own* directory is used at its own
   nesting level.
2. The current project's `src/` directory, if the file belongs to a project
   (an ancestor directory has a `boring.toml`) — **only** under `boring run`
   and the GPU targets (`--target cuda|rocm|metal|wgpu`). Plain `boring
   build`/`--emit-rust` does **not** add this fallback; it only ever checks
   the current file's own directory.
3. `BORING_PATH` entries — same caveat as step 2, `boring run`/GPU targets
   only.

The search differs a little by command:

- `boring run` searches the file's own directory, then the project's `src/`,
  then `BORING_PATH`.
- The GPU targets merge every reachable sibling file into one flat program
  before transpiling, using the same three-step search order.
- Plain `boring build`/`--emit-rust` resolves only against the current file's
  directory: no project `src/` fallback, no `BORING_PATH`.

**Every top-level item is imported unconditionally, `pub` or not.** Unlike
the multi-segment forms above (where `pub` gates which names a selective
import may name), a bare `use <name>` pulls in every item the target file
declares regardless of visibility — within one project, all symbols from a
sibling file are accessible; `pub` only matters once a *different* project
imports across a `[deps]`/`boring.*` boundary.

**No slash syntax.** There is no `use sub/foo` — a file in a subdirectory
needs the dotted multi-segment form instead, which does map dots to path
components:

```boring
use sub.foo.*        # loads ./sub/foo.br, imports everything
use sub.foo.SomeItem # loads ./sub/foo.br, imports just SomeItem (must be pub)
```

**Gotcha — duplicate `use` of the same external item across two sibling
files is a real `E0252`.** When two files that both get pulled into the same
compiled program each `use` the same external (non-Boring) item, and both
files end up inlined into one flat Rust scope, `rustc` sees the same `use`
line twice in one module and rejects it:

```boring
# a.br
use zip.ZipArchive
...

# b.br
use zip.ZipArchive
...

# main.br
use a
use b
```

Both `a.br` and `b.br` emit `use zip::ZipArchive;`, and since `boring
build`/`--emit-rust` splices sibling files into `main.rs` via `include!`
(literally sharing one namespace) and the GPU targets merge them into a
single `Program` before emission, both land in the same scope → `rustc`
error `E0252: the name 'ZipArchive' is defined multiple times`. `boring run`
never hits this (it interprets, it doesn't compile Rust), so the bug only
surfaces when actually building. Fix: keep each external-crate `use` in only
**one** of the sibling files that end up in the same compiled program.

### Type aliases — `use … as`

Rename or qualify a type:

```boring
use NodeRef as Node'shared      # Arc<Node> or Rc<Node> depending on --threading
use Score   as int              # isize
```

When the original names a callable type such as an imported struct constructor,
the alias is callable too and keeps the original signature. This includes
trailing array-block resolution: `use Stack as Column` makes `Stack:` collect
children exactly as `Column:` does.

**Rust equivalent**
```rust
type NodeRef = Arc<Node>;
type Score   = isize;
```

### Newtype wrappers — `type … as`

A newtype creates a **distinct type** that wraps an existing one. Unlike a type alias, `UserId` and `OrderId` are incompatible even though both wrap `uint` — the compiler rejects accidental mix-ups.

```boring
type UserId  as uint
type OrderId as uint
type Email   as string
```

**Construction** — same syntax as an enum variant or struct call:

```boring
let id    = UserId(42)
let order = OrderId(99)
let email = Email("alice@example.com")
```

**Unwrapping** — use the existing `as` cast syntax:

```boring
let n = id as uint      # → id.0
```

**Display** — the inner value is used automatically in string interpolation:

```boring
print "user {id}"       # prints "user 42"
```

**Rust equivalent**

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct UserId(usize);

impl From<usize> for UserId { fn from(v: usize) -> Self { UserId(v) } }
impl From<UserId> for usize { fn from(v: UserId) -> usize { v.0 } }
impl std::fmt::Display for UserId { … }
```

The `Copy` derive is added automatically for numeric inner types (`uint`, `int`, `float`, `bool`). String newtypes use `String` as the inner type and do not derive `Copy`.

Alias a function type — the return type comes first, then the parameter types in parentheses. Optional prefixes: `req` (pure, `Fn`) or `def` (mutating, `FnMut`, the default); `task` (async). Optional suffix: `throws`.

```boring
use Predicate   as req bool(int)              # pure:    impl Fn(isize) -> bool
use Transformer as def int(int)               # mutable: impl FnMut(isize) -> isize
use Parser      as string(string) throws         # impl FnMut(&str) -> Result<…>
use AsyncFetch  as task string(string) throws    # async FnMut → Result<…>
use Worker      as req task int() throws      # pure async: impl Fn() -> Future<…>
```

**Rust equivalent**
```rust
type Predicate  = fn(isize) -> bool;
type Parser     = fn(&str) -> Result<Arc<str>, Box<dyn std::error::Error>>;
// async and throws/task equivalents are function signatures, not type aliases in plain Rust
```

Built-in primitives (`int`, `uint`, `float`, `bool`) are always `Copy` Rust types — they carry no qualifier. `string` literals emit as `&str`; the transpiler promotes them to `Rc<str>` (single-thread) or `Arc<str>` (multi-thread) when they are stored or concatenated. See [Advanced — Strings](#advanced--strings-string).

### Built-in Types & Functions Reference

Everything below is a language **primitive** — always in scope, no `use`
needed, whether you're calling `boring run` or `boring build`. This section
replaces the standalone `stdlib/array.br` / `builtins.br` / `channel.br` /
`dict.br` / `future.br` / `string.br` doc files that used to sit unwired in
`stdlib/` (nothing ever loaded them — see
`docs/cross-project-code-sharing-gap.md`); `stdlib/` itself is now reserved
for genuinely *importable* `boring.*` modules (see above).

**Array (`[T]`)** — `def` mutates in place (needs a `var`/`mut` binding);
`req` returns a new value, leaving the receiver untouched.

| Method | Returns | Notes |
|---|---|---|
| `push(item)`, `insert(i, item)`, `append(other)`, `reverse()`, `sort()` | `void` (`def`) | mutating |
| `pop()`, `first()`, `last()` | `T?` | nil if empty |

On an array whose element type is itself optional (`[int?]`), `first()`, `last()`, `find(pred)` and a `pop()` whose result is used are a checker error (so are `get(k)` and `get(k, default)` of a dict whose values are optional, `{K=V?}`): the result would be an optional of an optional (absent, present but `nil`, present with a value), which Boring has no type for and which `boring run` cannot tell apart. Index it instead (`xs[0]`, after a `length` check; for a dict, `contains(k)` then `d[k]`). A `pop()` on a line of its own, with the result discarded, is fine.

| `find(pred)` | `T?` | first match, nil if none |
| `indexOf(item)` | `int?` | `nil` if absent |
| `reversed()`, `sorted()`, `sortedBy(key)`, `slice(from, to)`, `take(n)`, `drop(n)`, `filter(pred)` | `[T]` | new array |
| `map(f)`, `flatMap(f)`, `flat()`, `zip(other)`, `enumerate()` | `[any]` | new array |
| `reduce(init, f)` | `any` | fold left |
| `any(pred)`, `all(pred)`, `isEmpty()`, `contains(item)` | `bool` | |
| `count()` (also `len`, `length`) | `int` | |
| `sum()`, `min()`, `max()` | `any` | numeric elements |
| `join(sep)` (also `joined`) | `string` | |

The methods of this table that return `T?` (and `parseInt()` / `parseFloat*()` of a string) cannot be stored in, or returned as, a plain `T`: `let int j = a.indexOf(x)` and `int f(): return a.indexOf(x)` are checker errors (the `nil` of an absent item has nowhere to go; `boring build` would hand an `Option<isize>` to an `isize`). Declare `int?`, or unwrap first: `let int j = a.indexOf(x) else -1`, `if let j = a.indexOf(x):`. The receiver has to be known to be a built-in array or string (a literal, a typed or evident binding, a field of the struct): a user type's own `indexOf` is checked against its own declaration.

`firstIndex()`/`nextIndex(i)`/`getAt(i)`/`removeAt(i)` are an **internal
cursor-based protocol** backing generic `for`/index-based iteration across
`[T]`/`{K=V}`/`{T}` uniformly (`i` is an opaque cursor value from
`firstIndex()`, not a plain integer) — reach for `arr[i]`/`arr[i] = v` for
direct indexed access instead; that always works and is what these exist to
support internally.

**Dict (`{K=V}`) and Set (`{T}`)**

| Method | Returns | Notes |
|---|---|---|
| `set(key, value)` (also `put`), `remove(key)` — dict; `add(item)`, `remove(item)` — set | `void` (`def`) | mutating |
| `get(key)` | `V?` | nil if absent (dict) |
| `contains(key)` (also `containsKey`, `has`) | `bool` | |
| `isEmpty()`, `count()` (also `len`, `length`) | | |
| `union(other)`, `intersection(other)`, `difference(other)` | new set | set only |
| `isSubset(other)` | `bool` | set only |

Dict literals use `=`, not `:` — `{"a" = 1, "b" = 2}`; a bare `{}` is an
empty **set**, `{=}` is an empty **dict**.

**String** — strings are immutable; every method returns a new value. Text is UTF-8, but
every offset and count Boring exposes is in **Unicode scalar values** (code points), in
both `boring run` and `boring build`: `length`, `slice`, `s[i]`, `s[a..<b]`, `indexOf`
and `chars()` all use the same unit (never UTF-8 bytes). `"héllo…😀é".length` is `8`, and
`"e\u0301".length` is `2`. For user-perceived characters use the grapheme/width
primitives below.

| Method | Returns |
|---|---|
| `isEmpty()`, `contains(s)`, `startsWith(s)`, `endsWith(s)` | `bool` |
| `indexOf(s)` | `int?` — scalar-value offset of the first match, `nil` if absent |
| `trim()`, `upper()` (also `toUpper`/`toUpperCase`), `lower()` (also `toLower`/`toLowerCase`), `replace(old, new)`, `slice(from, to)`, `repeat(n)` | `string` |
| `split(sep)`, `chars()`, `lines()` | `[string]` |
| `graphemes()` | `[string]` — extended grapheme clusters (UAX #29) |
| `graphemeSlice(from, to)` | `string` — cut by grapheme index, never splits a cluster; out-of-range bounds clamp to `0...graphemeCount`, an inverted range is `""` |
| `parseInt()`, `parseFloat()`, `parseFloat16()`, `parseFloat32()` | `int?` / `float?` / `float16?` / `float32?` |
| `.length` (property, not a call) | `int` — number of Unicode scalar values |
| `.graphemeCount` (property) | `int` — number of grapheme clusters (`"e\u0301".graphemeCount` is `1`) |
| `.displayWidth` (property) | `int` — terminal cell width: the sum over grapheme clusters of the cluster's width capped at 2 (East Asian wide/fullwidth and emoji presentation = 2, combining marks and zero-width = 0, everything else 1) |

`graphemes()`, `graphemeCount`, `displayWidth` and `graphemeSlice` use the
`unicode-segmentation` and `unicode-width` crates, in the interpreter and in generated
projects alike (the transpiler adds them to the generated `Cargo.toml` only when used), so
both modes always agree. A text field's caret should step by grapheme (`graphemes()` /
`graphemeSlice`), and column layout/truncation should measure with `displayWidth`.

**Global functions** — pre-loaded, no `use` needed.

- I/O: `print(msg)`, `write(msg)` (no trailing newline), `readLine()`, `environment(name) -> string?`, `args()` / `raw_args()` — CLI arguments, argv[0]-style: `args()[0]` is the program name (the `.br` script under `boring run`, the binary's own invoked path in a `boring build` binary — reflects renames/aliases), `args()[1..]` are its real arguments. `environment` returns `nil` for a missing or non-Unicode process variable, so `environment("NAME") else "fallback"` maps directly to Rust's `std::env::var("NAME").ok()`. `raw_args()` is the same today; it exists for symmetry with `boring run`'s own flag parsing (`--gpu`, `--`), which never reaches user code either way.
- Process: `exit(code)`
- Characters: `ord(c)`, `chr(code)`
- Conversion: `int(v)`, `uint(v)`, `float(v)` (alias of `float64`), `float16(v)`, `float32(v)`, `float64(v)`, `str(v)`
- Collections: `len(coll)`
- Math: `abs`, `floor`, `ceil`, `round`, `sqrt`, `pow`, `log`/`log2`/`log10`, `sin`/`cos`/`tan`/`asin`/`acos`/`atan`/`atan2`, `clamp`, `sign`, `isNaN`, `isInfinite`, `min`, `max` — the same surface is available for `float16`, `float32`, and `float64`; half-precision transcendental operations are evaluated through `float32` and rounded back to `float16` at each operation boundary
- Assertions: `assert(cond, msg?)`, `assert_eq(a, b)`, `assert_neq(a, b)`, `panic(msg)`
- Ownership: `drop(v)`
- Result: `Ok(value)`, `Err(error)`
- Constants: `PI`, `E`, `INF`, `NAN`

**Channels, `Future<T>`, and `task`** — see [§14 Closures and Higher-Order
Functions](#14-closures-and-higher-order-functions) and the `task`/`wait`/
`timeout` coverage throughout this book for the full async model. Quick
reference:

- `channel<T>(capacity)` → `(Sender<T>, Receiver<T>)`. `tx.send(value)` (task,
  suspends until room), `tx.clone()`; `rx.recv()` (task) → `T?`, nil when
  every sender has dropped — prefer `for x in rx:`.
- `Future<T>` is the handle returned by any `task` expression: `f.value`/
  `f.value()` awaits and returns `T` (throws on task failure); `f.wait`
  awaits and discards; both take an optional `Duration`/`Instant` deadline,
  throwing `Error.Expired` if it elapses. `f.done()` polls without
  blocking; `f.cancel()` signals cancellation. A `throws` task body's error
  surfaces at `.value`/`.wait` (also on an inline `(task: f()).value`), where
  `try`/`try?`/`try … else` catch it. `.wait` yields no value, so
  `try f.wait else 0` is a checker error — use `try? f.wait`, a `try:`/`catch:`
  block, or `try f.value else 0`.
- `wait(duration_or_deadline)` pauses the current task.
  `timeout(duration_or_deadline, callable)` races a callable against a
  timer, throwing `Error.Expired` on expiry.

**Built-in `Error` enum** — always available, no declaration needed:
`Error.Expired`, `.Cancelled`, `.NotFound`, `.InvalidInput`, `.OutOfBounds`.
Use `throw Error.Expired`, `catch Error:`, or `match err: Error.Expired: …`.

---

## 16. Pipe Operator (`|>`)

The pipe operator `|>` chains operations left-to-right, passing the left-hand value as the first argument (or receiver) of the right-hand call. The syntax is inspired by **F#** and **Julia**, where `|>` is the idiomatic way to compose pipelines without nesting parentheses.

```boring
let result = value |> f(extra_args)
```

**Dispatch rules** (resolved at compile time):

| Right-hand side | Boring desugaring | Rust output |
|-----------------|-------------------|-------------|
| Field name      | `value |> field`  | `value.field` |
| Known function  | `f(value, args)`  | `f(value, args)` |
| Method name     | `value.f(args)`   | `value.f(args)` |
| Forced method   | `value |> .f(args)` | `value.f(args)` |

### Examples

```boring
int double(int n): n * 2
int inc(int n):    n + 1

# Single-line
let x = 5 |> double() |> inc() |> inc()   # 12

# Multi-line (continuation lines indented)
let y = 5
    |> double()
    |> inc()
# y == 11
```

String methods via pipe:

```boring
let shout = "  hello  "
    |> trim()
    |> upper()
# shout == "HELLO"
```

Mixed function and method dispatch:

```boring
[int] keep_positive([int] arr):
    arr.filter(n: n > 0)

let nums = [-1, 2, -3, 4]
    |> keep_positive()   # function dispatch: keep_positive(nums)
    |> map(n: n * 2)     # method dispatch:  nums.map(...)
    |> reversed()        # method dispatch:  nums.reversed()
```

Field projection and forced method dispatch:

```boring
let name = user |> profile |> display_name  # user.profile.display_name
let text = value |> .toString()              # always a method call
```

### Rules

- A bare identifier projects a field: `value |> field` is `value.field`.
- An identifier followed by `(…)` uses normal pipe dispatch: a known standalone
  function receives the piped value as its first argument; otherwise it is a method.
- A leading dot forces method dispatch: `value |> .method(args)`.
- Argument-free calls still require `()`: `value |> double()`.
- Multi-line pipes must indent the continuation lines relative to the start of the expression.

---

## 17. Streams (`stream` / `yield`)

A **stream function** is declared with the `stream` keyword instead of `def` or `task`. It lazily produces a sequence of values with `yield`, and callers consume it with a plain `for` loop — no extra syntax needed at the call site.

```boring
stream int count_up(int n):
    var i = 0
    while i < n:
        yield i
        i += 1

for x in count_up(5):
    print x   # 0  1  2  3  4
```

### Semantics

| Aspect | Behaviour |
|--------|-----------|
| Execution | Lazy under `boring build` — the body runs only as the consumer pulls values. `boring run` (the interpreter) runs the body to completion at the call and then iterates the collected values, so side effects, a mid-stream `throw`, or an endless `while true: yield` behave differently there (the latter never returns) |
| Concurrency | Stream bodies are implicitly async; `await` is allowed inside them |
| Consumption | `for item in stream_fn(args):` — no `await` needed at the call site |
| Error handling | Add `throws ErrorType` to propagate errors; consumed with `try`/`catch` |

### Composing streams

Stream functions can consume other streams — just `for` over them inside the body:

```boring
stream string greet_msgs(string name):
    yield "Hello, " + name + "!"
    yield "Goodbye, " + name + "!"

stream string greet_all([string] names):
    for name in names:
        for msg in greet_msgs(name):
            yield msg

for line in greet_all(["Alice", "Bob"]):
    print line
# Hello, Alice!  Goodbye, Alice!  Hello, Bob!  Goodbye, Bob!
```

### Error-yielding streams

```boring
stream string read_lines(string path) throws IOError:
    let file = File.open(path)
    for line in file.lines():
        yield line
```

The `throws` annotation wraps each item in `Result<T, E>`. Callers unwrap with `try`:

```boring
for line in read_lines("/etc/hosts"):
    let text = try line else continue
    print text
```

### Stream methods

A method of a struct, enum or `ext` block can be a stream too: write `stream` (optionally `stream<N>`) before the method, with the same `def`/`req` rules as any method — `stream req int ro(int n)` borrows `self` read-only, a bare `stream int m()` (like `def`) needs a content-mutable binding. `pub stream` makes it public. Fields are read bare, as in any method body, and `throws` works.

```boring
struct Counter:
    var int base = 10

    stream req int upTo(int n):
        for i in 0..<n:
            yield base + i

enum Shape:
    Sq(int)
    Ci(int)

    stream req int sides():
        match self:
            Sq(a):
                yield a
                yield a
            Ci(r):
                yield r

let c = Counter(5)
for x in c.upTo(3):
    print x          # 5  6  7
for s in Shape.Sq(7).sides():
    print s          # 7  7
```

`for x in obj.m(args):` consumes it exactly like a free stream function. A method and a free function (or methods of two types) may share a name — they are tracked per type. The stream borrows `self` for as long as it is consumed, so the receiver cannot be mutated meanwhile; hold no lock across a `yield` on a `'actor`/`'guard` receiver. A `stream` method with `throws` always uses the async (`try_stream!`) form and `throw` inside it ends the stream with the error.

**Rust equivalent** (`stream req int upTo`, sequential body)
```rust
fn upTo(&self, n: isize) -> impl Iterator<Item = isize> + '_ { … }
```
The `+ '_` is emitted on every method stream (Rust 2021 does not capture `&self` implicitly), for both the `impl Iterator` and `impl Stream` forms.

Not supported yet: `stream` in a `trait` signature (a clear parse error).

A method that itself contains `for x in <async stream>:` (a stream with `wait` or `task` calls) must be declared `task` (`task def sum(...)`): methods are never implicitly async, and `boring build` rejects the plain form with a diagnostic naming the fix. Free functions are promoted to `async` automatically.

### Transpilation

The transpiler chooses between two emission strategies depending on whether the stream body is **sequential** or **async**:

| Body contains | Strategy | Rust emitted |
|---------------|----------|--------------|
| No `wait`, no `task` calls | Sequential — `impl Iterator` | Collects all values into a `Vec`, returns `vec.into_iter()` |
| Has `wait` or `task` calls | Async — `impl Stream` | `async_stream::stream! { … }` |

#### Sequential streams — `impl Iterator`

When the body has no `wait` statements and makes no `task` function calls, the transpiler treats it as a plain iterator. The body runs eagerly: every `yield` pushes a value into a `Vec`, and the function returns `vec.into_iter()`. No async runtime is needed.

```boring
stream int count_up(int n):
    var i = 0
    while i < n:
        yield i
        i += 1
```

**Rust equivalent**
```rust
fn count_up(n: isize) -> impl Iterator<Item = isize> {
    let mut __items: Vec<isize> = Vec::new();
    let mut i = 0isize;
    while i < n {
        __items.push(i);
        i += 1;
    }
    __items.into_iter()
}
```

Consumers compile to a plain Rust `for` loop — no `await`, no pinning:

```rust
for x in count_up(5) { … }
```

#### Async streams — `impl Stream`

When the body contains `wait` or calls a `task` function, the transpiler emits an `async_stream::stream!` block:

```boring
stream string fetch_pages([string] urls):
    for url in urls:
        let html = task fetch(url)
        yield html.value
```

**Rust equivalent**
```rust
fn fetch_pages(urls: Vec<Arc<str>>) -> impl futures_core::Stream<Item = Arc<str>> {
    async_stream::stream! {
        for url in urls {
            let html = tokio::spawn(async move { fetch(url).await });
            yield html.await.unwrap();
        }
    }
}
```

Consumers compile to a `while let Some(item) = stream.next().await` loop pinned with `std::pin::pin!`.

#### `throws` streams

Adding `throws` wraps each item in `Result<T, E>` and uses `async_stream::try_stream!`:

```boring
stream string read_lines(string path) throws IOError:
    let file = File.open(path)
    for line in file.lines():
        yield line
```

**Rust equivalent**
```rust
fn read_lines(path: Arc<str>) -> impl futures_core::Stream<Item = Result<String, IOError>> {
    async_stream::try_stream! {
        let file = File::open(&*path)?;
        for line in file.lines() {
            yield line?;
        }
    }
}
```

---

## 18. Channels (`channel`)

Boring provides **typed mpsc channels** via the built-in `channel` function. A channel carries values from one or more senders to a single receiver; both endpoints are obtained from one call.

### Creating a channel

Three equivalent syntaxes — choose whichever reads more naturally:

```boring
# A — explicit type argument, capacity as call argument
let tx, rx = channel<int>(32)

# B — type inferred from the binding annotation
let int tx, rx = channel(32)

# C — capacity as second type parameter
let tx, rx = channel<int, 32>
```

All three forms are fully interchangeable. The transpiler extracts the capacity from whichever position it appears — second type argument or first call argument — and forwards it to the backend. On the **tokio backend** it becomes the argument to `tokio::sync::mpsc::channel(N)`. On the **kernel backend** it sets the size of the pre-allocated ring buffer; see [Rust-for-Linux target](linux-target.html).

#### Capacity in single-thread mode

When the transpiler targets single-thread mode (`--threading single`), `channel` maps to `local_channel::mpsc` instead of tokio mpsc. `local_channel` is **unbounded** — the capacity argument is accepted syntactically but has no effect at runtime. Prefer omitting it to make the intent clear, or leave it as documentation:

```boring
# single-thread mode — capacity is ignored; channel is unbounded
let tx, rx = channel<int>(4)
```

**Transpilation comparison**

| Mode | Boring | Rust emitted |
|------|--------|--------------|
| Multi-thread (default) | `channel<int>(32)` or `channel<int, 32>` | `tokio::sync::mpsc::channel::<isize>(32)` |
| Single-thread | `channel<int>(32)` or `channel<int, 32>` | `local_channel::mpsc::channel::<isize>()` — unbounded |
| Kernel (`channel<T, N>`) | `channel<int, 32>` | `kernel_channel::<isize, 32>()` → `KernelSender/Receiver<isize, 32>` |
| Kernel (`channel<T>(cap)`) | `channel<int>(32)` | `dyn_kernel_channel::<isize>(32)` → `DynKernelSender/Receiver<isize>` |


### Sending and receiving

```boring
# Sender — .send() is async; it blocks until there is room in the buffer
tx.send(42)

# Clone the sender to share it across multiple tasks
let tx2 = tx.clone()

# Receiver — iterate with a plain for loop; exits when all senders are dropped
for n in rx:
    print n
```

### Full example

```boring
let tx, rx = channel<int>(4)

let producer = task:
    tx.send(10)
    tx.send(20)
    tx.send(30)
    drop(tx)          # closing the sender ends the for loop on the receiver side

let consumer = task:
    for n in rx:
        print n       # prints 10, 20, 30

producer.wait
consumer.wait
```

String channels use the binding-annotation form:

```boring
let string tx, rx = channel(8)

let h = task:
    tx.send("hello")
    tx.send("world")
    drop(tx)

for msg in rx:
    print msg
h.wait
```

### Transpilation

```rust
// let tx, rx = channel<int>(4)
let (tx, mut rx) = tokio::sync::mpsc::channel::<isize>(4);

// tx.send(v)
tx.send(v).await.unwrap();

// for n in rx:
while let Some(n) = rx.recv().await { … }
```

Functions that contain a `channel(…)` call or a `task:` expression are automatically marked `#[tokio::main] async`.

### Rules

- The receiver variable is always `mut` (required by `tokio::sync::mpsc::Receiver`).
- Dropping all senders closes the channel — the receiver loop exits cleanly.
- Multiple senders are supported via `tx.clone()`.

### Other channel kinds

Boring provides three additional channel types for specialised patterns:

| Boring | Tokio (multi-thread) | Single-thread | Use case |
|--------|----------------------|---------------|----------|
| `oneshot<T>()` | `tokio::sync::oneshot` | `tokio::sync::oneshot` | Single response — request/reply |
| `broadcast<T>(cap)` | `tokio::sync::broadcast` | `local_broadcast` (`!Send`) | Fan-out to N independent consumers |
| `watch<T>(initial)` | `tokio::sync::watch` | `tokio::sync::watch` | Observable current value |

#### `oneshot<T>()` — single-shot response

A oneshot channel carries exactly one value from sender to receiver. The sender is consumed when `send` is called; the receiver is consumed when the value is read.

```boring
task run():
    let tx, rx = oneshot<int>()
    task: tx.send(42)        # sender consumed on send
    let result = rx.value    # waits for the single value
    print result
```

**Rust equivalent**
```rust
let (tx, rx) = tokio::sync::oneshot::channel::<isize>();
tokio::spawn(async move { tx.send(42).ok(); });
let result = rx.await.unwrap();
```

| Operation | Boring | Rust emitted |
|-----------|--------|--------------|
| Create | `let tx, rx = oneshot<T>()` | `tokio::sync::oneshot::channel::<T>()` |
| Send | `tx.send(v)` | `tx.send(v).ok()` — non-async, consumes `tx` |
| Receive | `rx.value` or `rx.recv()` | `rx.await.unwrap()` — consumes `rx` |

**Rules:**
- `tx.send(v)` is synchronous (non-blocking) — it moves the value into the channel immediately.
- Both endpoints can be sent across threads (`Send`). The same behavior applies in single-thread mode — `tokio::sync::oneshot` is used in both.
- Reading `rx.value` (or calling `rx.recv()`) consumes `rx`; it cannot be used again.

#### `broadcast<T>(cap)` — fan-out

A broadcast channel delivers every sent message to **all current subscribers** independently. Each receiver maintains its own read cursor.

```boring
task run():
    let tx, rx = broadcast<string>(16)
    let rx2 = tx.subscribe()        # second independent consumer

    task:
        tx.send("hello")
        tx.send("world")

    for msg in rx:
        print "rx1: {msg}"
    for msg in rx2:
        print "rx2: {msg}"
```

**Rust equivalent (multi-thread)**
```rust
let (tx, mut rx) = tokio::sync::broadcast::channel::<Arc<str>>(16);
let mut rx2 = tx.subscribe();
// ...
while let Ok(msg) = rx.recv().await { println!("rx1: {}", msg); }
while let Ok(msg) = rx2.recv().await { println!("rx2: {}", msg); }
```

| Operation | Boring | Rust emitted |
|-----------|--------|--------------|
| Create | `let tx, rx = broadcast<T>(cap)` | `tokio::sync::broadcast::channel::<T>(cap)` |
| Add consumer | `let rx2 = tx.subscribe()` | `tx.subscribe()` |
| Send | `tx.send(v)` | `tx.send(v).ok()` — non-async |
| Receive | `rx.recv()` | `rx.recv().await.unwrap()` |
| Iterate | `for msg in rx:` | `while let Ok(msg) = rx.recv().await {` |
| Poll ready | `f.done` | `tokio::time::timeout(Duration::ZERO, rx.recv()).await.is_ok()` |

**Single-thread mode** — In single-thread mode, broadcast maps to an inlined `local_broadcast` primitive (emitted as a prelude in the generated file). It uses `Rc<RefCell<VecDeque<T>>>` per subscriber slot and `tokio::sync::Notify` for wakeups. The only bound on `T` is `Clone`. The API is identical at the Boring level; only the emitted Rust differs:

```rust
// single-thread broadcast — emitted by the transpiler
let tx = local_broadcast::<Arc<str>>();
let mut rx = tx.subscribe();
let mut rx2 = tx.subscribe();
// send
tx.send(Arc::from("hello"));
// receive (returns T directly, not Result<T, _>)
while let Some(msg) = rx.recv().await { … }
```

The capacity argument is accepted but has no effect for `local_broadcast` (the buffer grows dynamically).

#### `watch<T>(initial)` — observable value

A watch channel holds a single *current* value. Senders overwrite it; receivers either read the current value without waiting or wait for the next change.

```boring
task run():
    let tx, rx = watch<int>(0)      # initial value = 0

    task:
        tx.send(1)
        tx.send(2)

    for val in rx:                  # fires on each change
        print "changed: {val}"
        if val >= 2: break

    print "current: {rx.value}"     # current value, no wait
```

**Rust equivalent**
```rust
let (tx, mut rx) = tokio::sync::watch::channel::<isize>(0);
// ...
while rx.changed().await.is_ok() {
    let val = rx.borrow().clone();
    println!("changed: {}", val);
    if val >= 2 { break; }
}
println!("current: {}", rx.borrow().clone());
```

| Operation | Boring | Rust emitted |
|-----------|--------|--------------|
| Create | `let tx, rx = watch<T>(init)` | `tokio::sync::watch::channel::<T>(init)` |
| Send | `tx.send(v)` | `tx.send(v).ok()` — non-async, overwrites current value |
| Wait for change + read | `rx.recv()` | `rx.changed().await.ok(); rx.borrow().clone()` |
| Read current (no wait) | `rx.value` | `rx.borrow().clone()` |
| Iterate changes | `for val in rx:` | `while rx.changed().await.is_ok() { let val = rx.borrow().clone();` |

**Rules:**
- `rx.value` never blocks — it returns the most recent value immediately.
- Intermediate values can be skipped: if the sender writes twice before the receiver polls, only the latest value is seen.
- `watch` is available in both multi-thread and single-thread modes — `tokio::sync::watch` is used in both (its internals use `Arc` which is always `Send`).

---

## 19. Task handles and parallel awaiting

### Capturing a JoinHandle — `let f = task: expr`

A bare `task:` statement spawns a task and discards its handle. Prefix it with a `let` binding to capture the `JoinHandle`:

```boring
let f1 = task: fetch_users()
let f2 = task: fetch_products()
```

Both tasks run concurrently from the moment they are spawned.

### Awaiting a handle — `f.value`

Read `.value` on a handle to await its result:

```boring
let users    = f1.value
let products = f2.value
```

Inside a `throws` function `.value` becomes `.await?`; elsewhere it becomes `.await.unwrap()`.

### Parallel await — `let a, b = join(task f1(), task f2())`

`join` drives multiple tasks to completion simultaneously using `tokio::join!`.
Tasks can be inlined directly — no intermediate variable needed:

```boring
let users, products = join(task fetch_users(), task fetch_products())
print users
print products
```

Use `var` for mutable bindings, `_` to discard a result:

```boring
var users, _ = join(task fetch_users(), task log_access())
```

The parenthesised form `let (a, b) = join(...)` is also accepted and equivalent.

### Full example

```boring
int fetch_users() throws:
    wait .fromMillis(10)
    return 42

int fetch_products() throws:
    wait .fromMillis(10)
    return 99

void run() throws:
    # Sequential await
    let f1 = task fetch_users()
    let f2 = task fetch_products()
    let users    = f1.value
    let products = f2.value
    print users    # 42
    print products # 99

    # Parallel await — inline tasks
    let users2, products2 = join(task fetch_users(), task fetch_products())
    print users2    # 42
    print products2 # 99
```

### Transpilation

```rust
// let f1 = task fetch_users()
let f1 = tokio::spawn(async move { fetch_users().await });

// let users = f1.value
let users = f1.await.expect("task panicked");

// let users2, products2 = join(task fetch_users(), task fetch_products())
let (__jh0, __jh1) = tokio::join!(
    tokio::spawn(async move { fetch_users().await }),
    tokio::spawn(async move { fetch_products().await }),
);
let users2    = __jh0?;
let products2 = __jh1?;
```

---

## 20. `Future<T>` — polling and cancellation

`task f()` returns a `Future<T>` handle immediately. The handle exposes three properties and one method:

| Member | Form | Description |
|--------|------|-------------|
| `f.value` | property / `f.value(dur)` | Await the result. Throws `Error.Expired` on timeout, `Error.Cancelled` on cancel. |
| `f.done` | property / `f.done()` | Non-blocking poll — `true` if the result is ready. |
| `f.cancel()` | method | Signal the task to stop. `.value` then throws `Error.Cancelled`. |
| `f.wait` | property | Await without returning the value (fire-and-forget style). |

### Polling with `f.done`

```boring
task int compute(int x):
    wait .fromMillis(50)
    x * 2

task void run():
    let f = task compute(21)

    while !f.done:
        wait .fromMillis(10)

    print f.value   # 42
```

### Waiting with a timeout

```boring
task void run() throws:
    let f = task slow_op()

    try:
        let result = f.value(.fromSecs(5))
        print "got: {result}"
    catch Error.Expired:
        f.cancel()
        print "timed out — task cancelled"
```

### Polling two futures (replaces `select:`)

```boring
task void run() throws:
    let f1 = task fetch_users()
    let f2 = task fetch_posts()

    while !f1.done and !f2.done:
        wait .fromMillis(10)

    if f1.done: print f1.value
    if f2.done: print f2.value
```

### Transpilation

```rust
// let f = task compute(21)
let f = tokio::spawn(async move { compute(21).await });

// f.done
tokio::time::timeout(std::time::Duration::ZERO, f).await.is_ok()

// f.value(.fromSecs(5))
tokio::time::timeout(Duration::from_secs(5), f).await
    .map_err(|_| Error::Expired)??

// f.cancel()
__cancel_f.cancel()
```

## `wait` — pause async

`wait dur` suspends the current task for the specified duration. Equivalent to `tokio::time::sleep(dur).await`.

```boring
wait .fromMillis(500)
wait .fromSecs(1)
```

Used freely inside `loop:` to create periodic loops with explicit placement:

```boring
task monitor():
    var int ticks = 0
    loop:
        wait .fromSecs(1)   # pause first, then body
        ticks += 1
        info "heartbeat #{ticks}"
        if ticks >= 5: break
```

```boring
task process():
    loop:
        let item = queue.recv()      # body first
        handle(item)
        wait .fromMillis(10)  # then pause
```

**Rust equivalent**
```rust
async fn monitor() {
    let mut ticks: isize = 0;
    loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        ticks += 1;
        log::info!("heartbeat #{}", ticks);
        if ticks >= 5 { break; }
    }
}
```

| Form | Semantics |
|---|---|
| `wait dur` | pause for `dur` at the current point |
| `loop: wait dur; body` | pause **before** each iteration |
| `loop: body; wait dur` | run **immediately**, then pause |

### `wait` with absolute deadline — `Instant`

Instead of a relative duration, `wait` also accepts an `Instant` (an absolute point in time). The transpiler automatically picks the right primitive based on the argument type:

```boring
# Relative duration → tokio::time::sleep(dur).await
wait Duration.fromSecs(5)
wait(Duration.fromMillis(500))

# Absolute deadline → tokio::time::sleep_until(instant).await
wait(Instant.now() + Duration.fromSecs(5))

let deadline = Instant.now() + Duration.fromSecs(10)
wait(deadline)   # explicit form recommended for Instant variables
```

| Boring | Generated Rust |
|---|---|
| `wait(Duration.fromSecs(n))` | `tokio::time::sleep(Duration::from_secs(n)).await` |
| `wait(Instant.now() + dur)` | `tokio::time::sleep_until(instant).await` |
| `wait(deadline)` *(Instant variable)* | `tokio::time::sleep_until(deadline).await` |

---

### Wall-clock time — `SystemTime`

`Instant` is monotonic and is suitable for elapsed durations and deadlines, but
it deliberately has no Unix timestamp. Use Rust's wall-clock `SystemTime` and
`UNIX_EPOCH` when an external protocol needs seconds since 1970:

```boring
use std.time.SystemTime
use std.time.UNIX_EPOCH

def uint64 unixTimestamp() throws:
    SystemTime.now().durationSince(UNIX_EPOCH).asSecs()
```

This maps directly to
`(SystemTime::now().duration_since(UNIX_EPOCH)?).as_secs()`. As for other
operations known to return `Result`, Boring inserts the Rust propagation `?`
inside a `throws` function; source-level `?.` remains the optional-chaining
operator.

---

### Task with built-in timeout — `task(Duration): body`

Pass a `Duration` directly to `task` to spawn a task that automatically expires:

```boring
# Positional — duration is the first argument
let f = task(Duration.fromSecs(5)): fetch(url)

# Labeled — same thing, more explicit
let f = task(timeout = Duration.fromMillis(500)):
    let data = download(url)
    parse(data)
```

When the deadline elapses before the body completes, awaiting the handle throws `Error.Expired`. Handle it with `try … else` or `catch`:

```boring
# Inline else — concise fallback
let result = try f.value else "timed out"

# Block else — full error dispatch
let result = try:
    let f = task(Duration.fromSecs(3)): fetch(url)
    f.value
else:
    match error:
        Error.Expired: "request timed out"
        _:             "other error: {error}"
```

**vs `timeout(dur, fut)` and `f.value(dur)`**

| Syntax | When to prefer |
|--------|---------------|
| `task(dur): body` | Spawning a new task that should expire; result is a JoinHandle |
| `timeout(dur, fut)` | Applying a deadline to an existing future expression |
| `f.value(dur)` / `f.wait(dur)` | Deadline on the **await** only — task keeps running on expiry |

`task(dur): body` is equivalent to spawning `tokio::spawn(async move { tokio::time::timeout(dur, body).await? })`.

**Rust equivalent**
```rust
let f = tokio::spawn(async move {
    tokio::time::timeout(Duration::from_secs(5), async move {
        fetch(url).await
    }).await?
});
// f.await.unwrap()?  →  T or Error::Expired
```

---

## `timeout` — race a future against a timer

`timeout` applies a time limit to an asynchronous computation. If the computation completes in time, its result is returned. Otherwise, `Error.Expired` is thrown.

### Supported syntaxes

```boring
# ① Explicit form — two arguments
timeout(Duration.fromSecs(5), fetch)           # Callable<T> (function reference)
timeout(Duration.fromSecs(5), (): fetch(url))  # explicit zero-arg closure

# ② Trailing body with `:`
timeout(Duration.fromSecs(5)): fetch(url)

# ③ Command style — no separator (same line)
timeout(Duration.fromSecs(5)) fetch(url)

# ④ Multi-line
timeout(Duration.fromSecs(10)):
    let data = download(url)
    parse(data)
```

Forms ②③④ are syntactic sugar for form ①. They are interchangeable.

### Automatic Duration / Instant dispatch

The same `timeout` name works with a `Duration` (relative delay) **or** an `Instant` (absolute deadline). The transpiler automatically picks `timeout` or `timeout_at` based on the type of the first argument:

```boring
# Duration → tokio::time::timeout(dur, …).await?
timeout(Duration.fromSecs(5)): fetch(url)

# Inline Instant → tokio::time::timeout_at(instant, …).await?
timeout(Instant.now() + Duration.fromSecs(5)): fetch(url)

# Instant variable — use the two-arg form (avoids syntactic ambiguity)
let deadline = Instant.now() + Duration.fromSecs(10)
timeout(deadline, (): fetch(url))
```

The main use of absolute deadlines is to **share a time limit** across multiple operations:

```boring
let deadline = Instant.now() + Duration.fromSecs(10)

let data   = timeout(deadline, (): fetchData(url))
let parsed = timeout(deadline, (): parse(data))
let saved  = timeout(deadline, (): save(parsed))
```

### Error handling

`timeout` throws `Error.Expired` if the deadline is exceeded. Use `try … else` or `catch`:

```boring
# Inline fallback
let result = try timeout(Duration.fromSecs(5)) fetch(url)
             else "timed out"

# Block try/catch
try:
    let body = timeout(Duration.fromSecs(10)): download(url)
    process(body)
catch Error.Expired:
    print "request timed out"
```

### Inside a cancellable function

Inside a **cancellable** `task` function (one that can receive `.cancel()`), `timeout` races three branches simultaneously using `select!`: the future itself, the timer, and the cancellation token. Both expiry and cancellation throw distinct typed errors (`Error.Expired` / `Error.Cancelled`).

```boring
task string fetch_user(string url) throws:
    let body = timeout(Duration.fromSecs(10)) download(url)
    parse(body)
```

```boring
try:
    fetch_user(url)
catch Error.Expired:
    print "request timed out"
catch Error.Cancelled:
    print "task was cancelled"
```

> **Prefer `task(Duration): body`** for the common case of spawning a task with a deadline — it is simpler and does not require a cancellable function context. Use `timeout(dur): body` when you need a deadline on an expression without spawning.

### Transpilation

| Boring | Generated Rust |
|---|---|
| `timeout(dur): f()` | `tokio::time::timeout(dur, f()).await?` |
| `timeout(Instant.now() + d): f()` | `tokio::time::timeout_at(instant, f()).await?` |
| `timeout(deadline, (): f())` *(Instant variable)* | `tokio::time::timeout_at(deadline, f()).await?` |
| *(in cancellable)* `timeout(dur): f()` | `tokio::select! { r = f() => Ok(r), _ = sleep(dur) => Err(Expired), _ = cancel => Err(Cancelled) }?` |

---

## 21. Ownership Qualifiers

Boring exposes Rust's ownership model through **type qualifiers** written after a `'` tick.

### Qualifier on the variable name — type inferred

When the type can be inferred from the right-hand side, the qualifier can be attached to the **variable name** instead of the type. The two forms are equivalent:

```boring
let Worker'shared w  = Worker(name = "alice", jobs = 5)   # explicit type
let w'shared         = Worker(name = "alice", jobs = 5)   # inferred — qualifier on name

var Counter'actor c = Counter()   # explicit type
var c'actor         = Counter()   # inferred — qualifier on name
```

**Rust equivalent**
```rust
let w: Arc<Worker>               = Arc::new(Worker { name: Arc::from("alice"), jobs: 5 });
let mut c: Arc<Mutex<Counter>>   = Arc::new(Mutex::new(Counter { value: 0 }));
```

The qualifier-on-name form is especially concise when the type is obvious from context. The full `Type'qualifier name` form remains valid and is preferred when the type needs to be explicit.

**One position, not both.** A qualifier goes on the type OR on the name — never both on the same binding:

```boring
let Counter'actor c'guard = Counter(0)   # ERROR — qualifier on both the type and the name
```

This is a compile error, not silently resolved by picking one qualifier over the other — there is no defined precedence between the two, and no use case needs it: a real compound qualifier chain (`'actor'task`, `'shared'weak`) is already written as a single tick-sequence in one position, so writing a second, independent qualifier in the other position only adds ambiguity, never expressiveness.

### Qualifier shorthands and reference

A handful of type forms are pure shorthand and resolve to the same Rust type regardless of `--mode`:

| Boring shorthand | Rust | Meaning |
|------------------|------|---------|
| `T?` | `Option<T>` | Optional value |
| `[T]` | `Vec<T>` | Dynamic array |
| `{T}` | `HashSet<T>` | Unordered set |
| `{K=V}` | `HashMap<K, V>` | Key-value map |

A bare, unqualified struct/enum type (`let c = Counter(0)`) is different: it has no fixed shorthand mapping — its Rust representation depends on how the variable is used, resolved by the qualifier-inference algorithm in [chapter 30 — Qualifier Inference](#30-qualifier-inference). Explicit qualifiers (`T'inline`, `T'owned`, `T'shared`, etc.) are **contracts** and are never affected by the mode or by inference.

In managed mode, an inferred/unqualified struct resolves to `Arc<Mutex<T>>` with `--threading multi` (default) or `RefCell<T>` with `--threading single`.

All ownership qualifiers:

| Boring type        | `--threading multi`                   | `--threading single`  | Semantics                             |
|--------------------|---------------------------------------|-----------------------|---------------------------------------|
| `T'inline`         | `T`                                   | `T`                   | Inline, no indirection — copied on pass for primitives |
| `T'owned`          | `Box<T>`                              | `Box<T>`              | Exclusive heap ownership              |
| `T'shared`         | `Arc<T>`                              | `Rc<T>`               | Shared ref-counted, read-only         |
| `T'actor`          | `Arc<std::sync::Mutex<T>>`            | `Rc<RefCell<T>>`      | Shared mutable — sync, no tokio required |
| `T'actor'task` / `T'task` | `Arc<tokio::sync::Mutex<T>>`   | not supported         | Shared mutable — async, hold lock across `.await` |
| `T'guard`          | `Arc<std::sync::RwLock<T>>`           | `Rc<RefCell<T>>`      | Shared mutable — reader-writer, sync  |
| `T'guard'task`     | `Arc<tokio::sync::RwLock<T>>`         | not supported         | Reader-writer — async context         |
| `T'atomic`         | `Arc<AtomicX>`                        | `Rc<Cell<X>>`         | Lock-free — scalar-only (`int`/`uint`/`bool`/sized ints), see below |
| `T'shared'weak`    | `std::sync::Weak<T>`                  | `Weak<T>`             | Weak ref to `T'shared`                |
| `T'actor'weak`     | `std::sync::Weak<Mutex<T>>`           | `Weak<RefCell<T>>`    | Weak ref to `T'actor`                 |
| `T'guard'weak`     | `std::sync::Weak<RwLock<T>>`          | `Weak<RefCell<T>>`    | Weak ref to `T'guard`                 |
| `T'static`         | `&'static T`                          | `&'static T`          | Constant global instance, no refcount — see below |
| `T'inline'observed`| `BoringObserved<T>`                   | `BoringObserved<T>`   | Observed, no sharing — see below      |
| `T'owned'observed` | `BoringObserved<Box<T>>`              | `BoringObserved<Box<T>>` | Observed, exclusive heap — see below |
| `T'actor'observed` | `BoringObserved<Arc<Mutex<T>>>`       | `BoringObserved<Rc<RefCell<T>>>` | Observed, shared mutable — see below |
| `T'guard'observed` | `BoringObserved<Arc<RwLock<T>>>`      | `BoringObserved<Rc<RefCell<T>>>` | Observed, reader-writer — see below |
| `T?`               | `Option<T>`                           | `Option<T>`           | Optional value                        |

### `'observed` — a composable sharing/notification suffix

`'observed` is a **composable suffix**, written the same way as the `'actor'task`/
`'actor'weak` compound suffixes above — it always chains onto an existing base
qualifier, never stands alone with one fixed mapping:

```boring
struct FormModel:
    var string name = ""
    def setName(string s): name = s

def main():
    mut FormModel'actor'observed model = FormModel()
    let sub = model.subscribe((obj):
        print "model changed"
    )
    model.setName("Ada")   # prints "model changed"
```

**Method calls dispatch transparently, exactly like `'actor`/`'guard` alone
already do.** A `T'actor`/`T'guard` value normally acquires and releases its lock
once per method call or field access with no explicit step (chapter 21's own
example: `c.increment()` transpiles to `c.lock().unwrap().increment()`) — `'observed`
follows the same convention rather than requiring anything extra for the ordinary
case. `model.setName("Ada")` above locks `model`'s base value, calls `setName`,
releases the lock, and *then* notifies every subscriber — all from that one,
ordinary-looking call.

**Representation.** `T'observed` adds an independently-locked subscriber list
alongside the base value — conceptually:

```rust
struct BoringObserved<V> { value: V, subscribers: /* separate, independently-locked list of callbacks */ }
```

`V` is exactly whatever the base qualifier alone would already produce (see the table
above) — `'inline'observed`/`'owned'observed` need no sharing at all, so `subscribers`
is a plain local list; `'actor'observed`/`'guard'observed` need `subscribers` to be its
own ref-counted, lockable storage too, kept **separate** from `value`'s own lock (if
any) specifically so `.value` stays a plain, cheap field access that never touches
`subscribers` — see below.

| Base | Composition | Verdict |
|---|---|---|
| `'inline` | `'inline'observed` | valid — sole owner, but still observable |
| `'owned` | `'owned'observed` | valid — same, plus heap indirection |
| `'actor` | `'actor'observed` | valid — shared, exclusive-lock (`Mutex`) access |
| `'guard` | `'guard'observed` | valid — shared, reader-writer (`RwLock`) access |
| `'shared` | `'shared'observed` | **rejected** — compile error. `'shared` has no interior mutability at all (`Rc`/`Arc<T>`, no lock), so an observed cell wrapping one could never have anything to notify subscribers about — mirrors the existing `mut 'shared` rejection's style (`cannot combine 'observed with 'shared`). |

**`.value` — the explicit, silent escape hatch.** `someObservedValue.value` reads or
writes the underlying base value directly — ordinary field access, never a special
method — and it *never* touches `subscribers` or triggers a notification, even for a
deliberate mutation:

```boring
model.value.setName("Ada")   # renames silently — no subscriber fires
```

Whatever the base qualifier normally requires to call a `def` method or write a field
still applies unchanged through `.value` — `model.value.setName(...)` locks
`model.value` exactly the way a bare `FormModel'actor` variable's own `.setName(...)`
call would; it just skips the notification step afterward. Reach for `.value` only
when you specifically want a silent read or a silent mutation — the ordinary,
everyday path is the direct call shown above.

**Write notification.** A recognized mutation reaching the base value **directly**
(not through `.value`) — a `def` method call, or (for `'inline'observed`/
`'owned'observed`) a direct assignment — locks `subscribers` and invokes every
registered callback synchronously, *after* the value's own lock (if any) has already
been released. This is a plain, general-purpose primitive: the callbacks are
arbitrary `fn (T'observed)` closures the subscriber provided, with no UI framework,
scheduler, or async machinery involved.

**`subscribe()` / `Subscription`.**

```boring
struct Subscription:
    # opaque handle — dropping it removes its own callback from whatever it subscribed to

def T'observed.subscribe(fn (T'observed) callback) -> Subscription:
    ...
```

`subscribe()` appends `callback` to the observed value's subscriber list and returns a
`Subscription` — an opaque handle whose `Drop` removes exactly that callback from the
list it came from (ordinary RAII, no manual unsubscribe call needed). `callback` takes
exactly one parameter: a reference to the *same* observed value (the one holding both
`value` and `subscribers`), supplied fresh at each notification call — not a
zero-argument closure. This matters because a `Subscription` is meant to be held
long-term, potentially well past the scope where `subscribe()` was called: if
`subscribe()` is invoked from inside a method of the type that owns the observed field
(`self.name.subscribe((obj): ...)`), a zero-argument callback would have to separately
capture `self` to reach the current value at notification time — a real Rust lifetime
problem (`self` must then remain valid for the `Subscription`'s entire lifetime), not
just an inconvenience. Taking the observed value as a parameter sidesteps that
entirely: the callback never needs to pre-capture anything.

It's a **reference**, never a clone, and deliberately so: `'actor'observed`/
`'guard'observed` could cheaply clone their Arc-based handle to `value`, but
`'inline'observed`/`'owned'observed` have no shareable handle at all (`value` is a
bare `T`/`Box<T>`, with no `Clone` bound anywhere in the picture) — cloning simply
isn't an option for those two, so a borrow is the one representation that works
uniformly across all four legal base compositions. This falls out of Boring's own
existing [universal-borrow inference](#universal-borrow-as-inference-output) for
read-only struct-shaped parameters — declaring the
callback parameter as `T'observed` already means "receives a reference", the same as
any other struct-shaped parameter:

```boring
mut Counter'actor'observed c = Counter(0)
let sub = c.subscribe((obj):
    print "changed, now {obj.value.current()}"
)
c.inc()      # prints "changed, now 1"
# ... sub goes out of scope here ...
c.inc()      # does NOT print anything — sub's callback was already removed
```

Reading `.value` off the callback's own parameter (`obj.value.current()` above) works
exactly like `.value` anywhere else on an `'observed` value — same lock/borrow
lowering as the base qualifier, and it never itself re-triggers notification. This is
what actually proves the fix: for `'inline'observed`/`'owned'observed` in particular,
`obj.value` is the *only* way the callback could ever reach the current value — there
was never a separate shareable handle it could have captured instead.

Multiple independent `subscribe()` calls on the same `'observed` value each get their
own `Subscription`; a single write notifies every subscriber still registered at that
moment.

**Qualifier inference for bare `'observed`.** Written with no explicit base
(`FormModel'observed model = ...`), `'observed` resolves through the same
candidate-elimination / priority-fallback chain [chapter 30](#30-qualifier-inference)
already used for an ordinary bare struct — `'shared` is simply never a candidate (it's
never a legal `'observed` resolution). A genuine multi-owner usage signal (e.g. passed
to something that demands `'actor`) narrows the candidate set down before the fallback
even runs, so `'actor'observed` is chosen directly — mirroring how an otherwise-bare,
unqualified struct already infers toward `'actor` today. Absent such a signal, the
existing size-based `--inline-auto-bytes` threshold ([Size-based auto-boxing](transpilation-modes.md)) decides `'inline'observed` vs `'owned'observed`, the
same way it already decides inline-vs-boxed for any other otherwise-unqualified
struct — no separate inference algorithm.

**Binding × qualifier — no new rule.** `'observed` falls into whatever row its base
qualifier already occupies in [Binding × qualifier combinations](#binding--qualifier-combinations)
below: `'actor'observed`/`'guard'observed` follow the existing `'actor`/`'guard` row
(`var` alone is rebind-only and does not unlock a `def` call, direct or through
`.value`; `mut`/`var mut` does) — the same rule that already applies to a bare
`'actor`/`'guard` binding, unchanged.

**Scope.** `'observed` is implemented for local `let`/`mut`/`var` bindings, struct
fields, function/method parameters, and return types.

### `'observed` on struct fields, parameters, and return types

Beyond a local binding, `'observed` also composes onto a struct field
declaration, a function/method parameter, and a return type — this is what lets
`boring-ui`'s design (`docs/design-notes/boring-ui-draft.md`) put `'observed` on a
`view`/model *field*, and what unblocks the `@ObservedObject`-shaped case there
(a view receiving an already-observed model from outside, not just constructing
one inline):

```boring
struct FormModel:
    var string name = ""
    def setName(string s): name = s

struct View:
    mut FormModel'actor'observed model     # field — same composition rules as a local

    init(FormModel'actor'observed model):  # parameter — an @ObservedObject-shaped
        self.model = model                 # constructor receiving a shared model

    def mount():
        let sub = self.model.subscribe((obj):
            print "view saw {obj.value.getName()}"
        )
        self.model.setName("Ada")           # dispatches transparently + notifies,
                                             # exactly like a local 'observed binding

def FormModel'actor'observed makeModel():   # return type — constructs and hands
    FormModel()                             # back a fresh 'observed value
```

Every rule already documented above for a local binding — transparent method
dispatch (`self.model.setName(...)`, locks/calls/unlocks/notifies), the `.value`
silent escape hatch, `subscribe()`'s one-parameter callback, the `'shared'observed`
rejection, and the `mut`/`var mut` binding × qualifier row — applies identically
at these three new positions; nothing about the composition or the runtime
representation (`BoringObserved<V>`) changes based on *where* the qualifier
appears.

**Bare `'observed` at these positions defaults to `'actor'observed`** — a
deliberately **simpler** rule than a bare *local* binding gets. A bare local
(`FormModel'observed x = ...`) resolves its base through the full usage-based
candidate-elimination/priority-fallback pipeline (chapter 30) by analyzing how
`x` is used within its own enclosing function body. A field, parameter, or return
type has no equally narrow, single-body usage signal to analyze at its own
declaration site — a field's real "usage" spans arbitrary external call sites
across the whole program, and a parameter's/return's spans every caller — so
rather than build three new cross-body/cross-call-site inference passes, a bare
`'observed` field/parameter/return type resolves straight to the shared,
lockable `'actor'observed` base. This is
directionally the same choice the local pipeline's own multi-owner signal makes,
just applied unconditionally instead of only on a detected signal — fields,
parameters, and return types are exactly the shapes most likely to cross an
ownership boundary in the first place.

**Construction.** A field's own `= expr` default (or an explicit `init` param's
assignment `self.field = param`) initializes both `value` and a fresh, empty
subscriber list, the same as a local `'observed let`'s initializer — this falls
out of the same construction path as a local binding, reused for field defaults, labeled-arg struct-
literal construction (`Container(model = FormModel())`), and return-type
wrapping alike. Passing an *already*-`'observed`-typed value into a matching
field/parameter (the `@ObservedObject` case above: `View(m)` where `m` is already
`FormModel'actor'observed`) clones the whole `BoringObserved<V>` wrapper instead
of re-wrapping it — a cheap, identity-preserving clone for `'actor'observed`/
`'guard'observed` (both `value` and the subscriber list are Arc/Rc-based), a real
independent clone for `'inline'observed`/`'owned'observed`, matching Boring's
normal by-value struct-argument semantics elsewhere.

**Auto-derive interaction.** `BoringObserved<V>` has its own hand-written
`Clone`/`Debug`/`PartialEq`/`Default` impls, each bounded only on `V` (never on
its internal subscriber-list bookkeeping, which is always Rc/Arc-based
regardless of base qualifier and so never needs a bound of its own). A
containing struct's auto-derived `Clone`/`Debug`/`PartialEq` therefore works for
an `'observed` field of any base exactly when `V` itself satisfies the same
trait — always true for `'actor'observed`/`'guard'observed` (`V` is
`Arc<Mutex<T>>`/`Arc<RwLock<T>>`, never conditional on `T`), and true for
`'inline'observed`/`'owned'observed` whenever the wrapped struct `T` itself would
already get that trait (the ordinary case). No separate "does the wrapped struct
actually implement Clone" recursive check was added for this — Boring has no
such recursive check for an ordinary non-observed nested struct field either (a
pre-existing, orthogonal gap, not something this extension needs to fix to close
its own). In non-async multi-thread mode specifically, a struct with an
`'actor'observed`/`'guard'observed` field skips `PartialEq` (mirroring the
pre-existing exclusion for a plain `'actor`/`'guard` field in that same mode —
`Arc<Mutex<T>>`/`Arc<RwLock<T>>` has none there either).

**Known gaps, not covered by this pass** (see the codebase's own tracked
follow-ups): field-level `mut`/`var mut` permission for a `def` call reached
through `self.field` (`'actor`/`'guard`/`'observed` alike) IS now enforced —
the compiler
closes what used to be a gap here, pushing the same "not declared `mut`"
diagnostic a local binding's own permission check already produced. Dispatch
through a field is still scoped to `self.field`; an arbitrary
`outer_var.field.method()` has a separate, pre-existing mistranspile for a plain
`'actor` field too. Reading a bare field (not calling a method) through `.value`
on an `'actor'observed`/`'guard'observed` value doesn't route through the lock —
use a `req` getter method through `.value` instead. Reassigning an entire
`'observed` field wholesale (`self.model = aFreshValue`) doesn't re-wrap the
right-hand side — same pre-existing gap as a plain `'actor`/`'guard` field.
Assigning a function call's `'observed`-typed return value into an explicitly
re-annotated local double-wraps it — call the function once and use its result
directly (assign straight into a matching field/parameter, or a plain, ordinary
local with no `'observed` annotation of its own) instead of re-declaring an
`'observed`-annotated local for it.

### `'static` — constant global instances

`T'static` is different in kind from every other qualifier above: it
doesn't wrap a freshly constructed value in some form of indirection — it
names a value that is constructed exactly **once**, lives for the entire
program, and is referenced everywhere as a bare `&'static T`. No `Rc`/
`Arc`, no refcount, no heap allocation for the reference itself.

```boring
let Config'static APP_CONFIG = Config(debug = false)   # top level

req show(Config'static cfg):
    print "debug: {cfg.debug}"

show(APP_CONFIG)
```

**Rust equivalent**
```rust
static APP_CONFIG: std::sync::LazyLock<Config> =
    std::sync::LazyLock::new(|| Config { debug: false });

fn show(cfg: &'static Config) { println!("debug: {}", cfg.debug); }

show(&APP_CONFIG);
```

A `T'static` value can only be **constructed** at one of three sites:

- **Top level** — `let T'static NAME = Ctor(...)`.
- **Inside `main`** — the identical form, hoisted to the same module-level
  `static` before `main`'s body runs.
- **A `type let` field** — always implicitly `'static`, never annotated:
  `type let T NAME = Ctor(...)` on a struct (see §20, "Type-level
  members"). This is the only site where the qualifier is never written —
  a `type let` field has no other possible interpretation, since it names
  exactly one instance per struct declaration.

Anywhere else, a `T'static` binding's initializer must already be a
reference to an existing `'static` value (a bare name, not a constructor
call) — attempting to construct a fresh instance outside these three
sites is a compile error:

```boring
req make():
    let Config'static cfg = Config(debug = false)  # error: cannot construct
                                                     # a 'static instance here
```

This extends to call arguments too — passing a value that isn't itself
already `'static`-typed into a parameter that demands `'static` is
rejected the same way:

```boring
req show(Config'static cfg): ...

def main():
    let c = Config(debug = false)
    show(c)   # error: cannot pass a non-'static value where 'static is expected
```

**No interior mutability.** `mut 'static` is a compile error, exactly like
`mut 'shared` — a bare `&'static T` has nothing for `mut` to unlock.

**`Sync` requirement, independent of `--threading`.** A Rust
`static`/`LazyLock<T>` requires `T: Sync` regardless of the threading
flag. A `'static` value that nests a `'shared`/`'actor`/`'guard`/`'weak`
field is rejected under `--threading single` specifically — those
qualifiers collapse to non-`Sync` `Rc`/`RefCell` in single-thread mode
(unlike `--threading multi`, where they're already `Arc`-based and
`Sync`, so nesting one is fine):

```boring
struct Outer:
    Inner'shared inner

let Outer'static G = Outer(inner = Inner())
# --threading single: error, 'shared collapses to Rc<T>, not Sync
# --threading multi:  fine, 'shared is Arc<T>, Sync
```

**Generic structs.** A `type let` field whose type does **not** depend on
the struct's own type parameter becomes a genuine cross-instantiation
singleton — one static, shared regardless of how many concrete
instantiations of the generic struct exist. A field whose type **does**
depend on the type parameter is rejected outright — a Rust `static` cannot
be generic, so there is no single instance to share across
instantiations — **unless** a concrete turbofish specialization of the
struct exists somewhere in the program (see "Explicit type arguments (turbofish)"
earlier in this chapter): the specialized, non-generic copy has no type parameter left to
depend on, so the field compiles fine *for that copy*, while the struct's
still-generic form keeps rejecting it.

```boring
struct Display<T>:
    T value
    type let Logger shared_logger = Logger()   # OK — one instance, any T
    type let T default = value                 # error on the generic form —
                                                # OK if Display<Concrete> is
                                                # specialized elsewhere
```

`'req` accepts `'static` in addition to `'shared` (both are always
immutable, and `'static` is, if anything, more restrictive):

```boring
def process(Counter'req c):   # accepts 'shared or 'static
    print c.value
```

### `'atomic` — lock-free scalar qualifier

`T'atomic` is structurally in the same family as `T'actor`/`T'guard` (a
smart-pointer storage/synchronization choice), not a provenance qualifier
like `T'static` — it participates in the same candidate-elimination
inference system, just never wins the plain fallback (see below). Unlike
`'actor`/`'guard`, it is never a real lock: it wraps a scalar in a
genuinely lock-free `std::sync::atomic` type (`Rc<Cell<X>>` single-thread,
since there's no real concurrency to protect against there):

```boring
mut counter'atomic = 0
counter += 5             # fetch_add — a single atomic instruction
let old = counter.swap(100)
```

`'atomic` gets no exception from Boring's own binding-permission discipline
either, same as `'actor`/`'guard`: a bare `let counter'atomic = 0` is
read-only — `counter += 5`/`.swap(...)` are compile errors — because a scalar
`'atomic` binding has no separate "rebind the pointer" operation the way a
struct `'actor`/`'guard` binding does; every assignment on it (`=`, `+=`,
`-=`, `.swap()`) is content-mutation through the shared lock-free cell, so it
needs `mut`/`var mut` exactly like `'actor`/`'guard`'s own `def`-method gate.
`var` alone stays rebind-only, not content-mutable — see "Binding × qualifier
combinations" below.

**Scalar-only**: `int`/`uint`/`bool` and every fixed-width
`int8`..`int64`/`uint8`..`uint64` — never `float`/`float32`/`float64` (no
stable `std::sync::atomic` float type) and never `int128`/`uint128` (no
`AtomicI128`/`AtomicU128` in stable `std`); a struct/enum is rejected
outright, same reasoning. All generated operations use
`Ordering::SeqCst` — the conservative default, no ordering-tuning surface
yet.

`'atomic` is inserted into the priority-ordered fallback chain
(chapter 30) right after `'actor`(/`'actor'task`) — but since `'actor`
is checked first, it always wins that tie-break, so **`'atomic` is never
chosen by inference alone**: it's reachable only via an explicit
`x'atomic` annotation or an explicit call-site demand (a parameter typed
`T'atomic`).

`'atomic` has no lock/guard object for `with` to hold across a scoped
block, so `with x: ...` on an `'atomic`-qualified `x` is a hard compile
error — see "Scoped access blocks — `with`" below.

> A separate, purely additive optimization pass automatically promotes a
> local `'actor`/`'guard`-qualified scalar to `'atomic` when it provably
> never escapes its function, every access is a single recognized atomic
> operation, and it's never used inside a `with` block. See
> [`docs/qualifiers.md`'s `'atomic` section](qualifiers.md#atomic--lock-free-scalar-qualifier)
> for the full type-compatibility table, operation mapping, and the
> promotion pass's four criteria in detail.

> Qualifier groups (`T'one`, `T'many`, `T'mut`, `T'req`) — a parameter-only constraint mechanism — have moved to ["Advanced — Qualifier groups"](#advanced--qualifier-groups-tone-tmany-tmut-treq).

### Transpilation flags

```
boring build --mode strict|managed     # memory management (default: strict)
boring build --threading single|multi  # concurrency model (default: multi)
```

`--threading` is not available for the `--linux` target.

### Binding × qualifier combinations

Each qualifier imposes constraints on `mut`. `mut`/`var mut` are forbidden with `'shared` — it is a compile error (no interior mutability to unlock).

`'actor`/`'guard` get no special case in the table below — they're checked exactly like every other type ([§2](#2-variables-and-mutability)): `var` alone is rebind-only, never content-mutable, full stop. (An earlier revision of Boring let `var T'actor x` unlock `def` calls on the strength of the qualifier alone; that exception is retired — see `var mut`.)

`'atomic` gets the same treatment as `'actor`/`'guard`, not `'shared`'s — it has real interior mutability (a lock-free cell), it's just never a *lock*. Unlike a struct-typed `'actor`/`'guard` binding, a scalar `'atomic` binding has no separate "rebind the pointer" operation at all — `x = v`/`x += v`/`x.swap(v)` are all content-mutation through the shared cell — so `let`/bare `var` are read-only (any of those ops is a compile error) and `mut`/`var mut` are required to permit them, exactly mirroring `'actor`/`'guard`'s own `def`-method gate.

| Binding | `'shared` | `'actor` | `'guard` | `'atomic` | `'inline` | `'owned` |
|---|---|---|---|---|---|---|
| `let` | yes | yes | yes | yes | yes | yes |
| `mut` | **error** | yes | yes | yes | yes | yes |
| `var` | yes | yes | yes | yes | yes | yes |
| `var mut` | **error** | yes | yes | yes | yes | yes |
| `lazy` | yes | yes | yes | yes | yes | yes |

Qualifiers carry three kinds of information: Rust mapping, passing semantics, and mutability constraints:

| Qualifier | Passing semantics | Mutability |
|---|---|---|
| `'shared` | by reference (`&Arc<T>`) — no refcount increment | forbidden — immutable shared ref |
| `'actor` | by reference (`&Arc<Mutex<T>>`) — no refcount increment | interior mutability — exclusive lock (Mutex) |
| `'guard` | by reference (`&Arc<RwLock<T>>`) — no refcount increment | interior mutability — shared reads / exclusive writes (RwLock) |
| `'inline` | move | determined by `let`/`mut`/`var` |
| `'owned` | move | determined by `let`/`mut`/`var` |

### `let`, `mut`, `var` with `T'shared` and `T'actor`

`var` on a reference-counted type allows **reassigning the pointer** but never unlocks `def` method calls on its own — the shared value stays read-only unless the type also carries `mut`. For mutation: hold the value with `mut`/`var mut` + plain ownership, or use `T'actor`/`T'guard` (with `mut`/`var mut`) for shared mutable state.

| Declaration | Reassign | `req` methods | `def` methods |
|---|---|---|---|
| `let T'shared x` / `let x'shared` | ✗ | ✓ | ✗ |
| `var T'shared x` / `var x'shared` | ✓ | ✓ | ✗ — `'shared` has no interior mutability, `mut`/`var mut` are compile errors on it |
| `let T'actor x` / `let x'actor` | ✗ | ✓ | ✗ |
| `mut T'actor x` / `mut x'actor` | ✗ | ✓ | ✓ |
| `var T'actor x` / `var x'actor` | ✓ | ✓ | ✗ — `var` alone no longer suffices; use `var mut` |
| `var mut T'actor x` | ✓ | ✓ | ✓ |
| `let T'guard x` / `let x'guard` | ✗ | ✓ | ✗ |
| `mut T'guard x` / `mut x'guard` | ✗ | ✓ | ✓ |
| `var T'guard x` / `var x'guard` | ✓ | ✓ | ✗ — same as `'actor` above |
| `var mut T'guard x` | ✓ | ✓ | ✓ |

```boring
struct Counter:
    var int value = 0
    def inc(): self.value += 1
    req int get():  self.value

var c'shared  = Counter()
var c2'shared = Counter()
c = c2        # OK — reassign the Arc/Rc pointer
c.get()       # OK — req (non-mutating) methods work fine
# c.inc()     # ERROR — def methods are forbidden on T'shared regardless of mut/var
              #         use T'actor (with mut/var mut) for shared mutable state

var mut d'actor = Counter()
d.inc()       # OK — var mut grants both rebind and content mutation
d = Counter() # OK — rebind
```

`T'atomic` follows the same `mut`/`var mut`-gated pattern as `T'actor`/`T'guard` above, with one structural difference: a scalar `'atomic` binding has no operation that reassigns the pointer separately from mutating its content — `x = v`/`x += v`/`x -= v`/`x.swap(v)` are *all* content-mutation through the shared lock-free cell (there is no `x = Counter()`-style fresh construction the way a struct `'actor`/`'guard` binding has). So there is no `Reassign` column to fill in independently — every one of those operations is gated by the same single `mut`/`var mut` requirement, and bare `let`/`var` are read-only for all of them:

| Declaration | Bare read | `+=`/`-=`/`=`/`.swap()` |
|---|---|---|
| `let T'atomic x` / `let x'atomic` | ✓ | ✗ |
| `mut T'atomic x` / `mut x'atomic` | ✓ | ✓ |
| `var T'atomic x` / `var x'atomic` | ✓ | ✗ — `var` alone no longer suffices; use `var mut` |
| `var mut T'atomic x` | ✓ | ✓ |

```boring
mut e'atomic = 0
e += 5        # OK — mut grants content mutation
let old = e.swap(10)  # OK

var f'atomic = 0
# f += 5      # ERROR — `var` alone is rebind-only for every other qualifier,
              #         but a scalar 'atomic has no separate rebind operation
              #         to grant, so this is simply a compile error; use
              #         `var mut` (or `mut`, if it never needs a `= newAtomic`
              #         whole-value replacement, which for a scalar is the
              #         same operation anyway)
```

> Boring also has an **explicit borrow syntax**, `T&` — rarely needed, since structs and enums are already passed by reference automatically (see [Pass-by-reference — automatic](#pass-by-reference--automatic)). See [Advanced — Explicit borrow syntax: `T&`](#advanced--explicit-borrow-syntax-t) for when and how to use it.

### Built-in type aliases

The primitive types are defined as aliases with an explicit qualifier:

Primitives (`int`, `uint`, `float`, `bool`) are always `Copy` Rust types — they carry no qualifier. `string` always compiles to `Rc<str>` (single-thread) or `Arc<str>` (multi-thread).

```boring
let int   x = 42    # isize
let uint  n = 100   # usize
```

> For `string` details see [Advanced — Strings](#advanced--strings-string).

### Weak references — `T'shared'weak`, `T'actor'weak`, `T'guard'weak`

A `'weak` qualifier produces a non-owning pointer that does not prevent the pointee from being dropped. The base qualifier is written explicitly or inferred from the right-hand side:

| Qualifier          | Rust type (multi)               | Meaning                         |
|--------------------|---------------------------------|---------------------------------|
| `T'shared'weak`    | `std::sync::Weak<T>`            | Weak ref to `T'shared`          |
| `T'actor'weak`     | `std::sync::Weak<Mutex<T>>`     | Weak ref to `T'actor`           |
| `T'guard'weak`     | `std::sync::Weak<RwLock<T>>`    | Weak ref to `T'guard`           |

At a **binding site** the base qualifier can be inferred from the right-hand side — writing `'weak` alone is enough:

| RHS qualifier  | Inferred weak type      | Rust                                      |
|----------------|-------------------------|-------------------------------------------|
| `'shared`      | `T'shared'weak`         | `Weak<T>` / `std::sync::Weak<T>`          |
| `'actor`       | `T'actor'weak`          | `std::sync::Weak<Mutex<T>>`               |
| `'guard`       | `T'guard'weak`          | `std::sync::Weak<RwLock<T>>`              |

**Assigning** a strong reference to a weak binding automatically calls `Rc::downgrade` or `Arc::downgrade`. Calling **`.upgrade()`** returns the strong reference or `nil` if the object was already dropped.

```boring
struct Resource:
    init(pub string label)

# Strong ref (Rc in single-thread, Arc in multi-thread)
let Resource'shared strong = Resource(label = "config.toml")
let Resource'shared'weak w1 = strong   # downgrade → Weak<Resource>

# Qualifier inferred from RHS
let a'shared = Resource(label = "shared")
let b'weak   = a                       # Weak<Resource> (inferred from a)

# .upgrade() recovers the strong reference
let r = w1.upgrade()
print r.label                          # config.toml
```

**Rust equivalent (multi-thread)**
```rust
let strong: Arc<Resource> = Arc::new(Resource { label: Arc::from("config.toml") });
let w1: std::sync::Weak<Resource> = Arc::downgrade(&strong);

let r = w1.upgrade().unwrap();
println!("{}", r.label);
```

Weak refs break **reference cycles** — a parent holds a strong ref to its children, each child holds a weak back-ref to its parent.

```boring
string describe(Resource'shared'weak w):
    let r = w.upgrade()
    "resource: {r.label}"

print describe(w1)   # resource: config.toml
```

> The transpiler selects `Weak<T>` (single-thread) or `std::sync::Weak<T>` (multi-thread) based on `--threading`.

> In most programs you never need to write a qualifier explicitly. The transpiler infers the right one from how each variable is used. See [chapter 30 — Qualifier Inference](#30-qualifier-inference) for the full inference algorithm, including signal table, size-based fallback, and cross-function propagation.

### Scoped access blocks — `with`

A `T'actor`/`T'guard` value normally acquires and releases its lock **once per method call or field access** — `c.increment()` transpiles to `c.lock().unwrap().increment()`. `with` holds the lock across an entire block instead, so several operations happen under one critical section:

```boring
struct Counter:
    var int value = 0

    def increment():
        value += 1

var mut c'actor = Counter(0)

with c:
    c.increment()
    c.increment()
    c.increment()
print c.value   # 3
```

**Rust equivalent**
```rust
let mut c: Arc<std::sync::Mutex<Counter>> = Arc::new(std::sync::Mutex::new(Counter { value: 0 }));
{
    let mut c = c.lock().unwrap();
    c.increment();
    c.increment();
    c.increment();
}
println!("{}", c.lock().unwrap().value);
```

Existing per-call locking is unchanged for code that doesn't use `with` — this is purely additive.

`with` is one keyword, not a read/write pair — the access level is decided per block:

- **`let`/`var`-bound name (no `mut`)** — always read-only (`var` alone doesn't grant content mutation either — see [§2](#2-variables-and-mutability) — so there is nothing to scan for).
- **`mut`/`var mut`-bound name** — the compiler scans the block's own body (recursing into `if`/`while`/`for`/`match`/closures nested inside it, but never into a called function's own body) for a direct assignment, an index/field assignment, or a `def` (mutating) method call on the name. Found → the block gets write access; not found → read-only, even though the binding could support a mutation elsewhere in the program.

```boring
struct Cell:
    var int value = 0

    req int peek():
        value

    def bump():
        value += 1

var mut b'guard = Cell(10)

with b:
    print b.peek()   # read-only block — RwLock::read()

with b:
    b.bump()          # mutation found — RwLock::write()
```

`'actor`/`'actor'task` always acquire the same `Mutex` either way — a `Mutex` has no shared-read mode, so the scan only decides which method calls are legal inside the block (`def` vs `req`), not what gets locked.

Multiple names may be listed together — each gets its own acquire/release, but the block reads as one critical section:

```boring
with a, b:
    a.increment()
    b.increment()
```

Nesting a block on the **same** name inside itself is a compile error (double-acquire — `Mutex`/`RwLock` are not reentrant). Nesting on **different** names is unrestricted.

> `with` also has a GPU-specific use — materializing a `kernel` struct's `'unified`/`'global` field exactly once instead of on every access, including across a function-call boundary. See [chapter 32, GPU Computing](#32-gpu-computing).

> `with` is not valid on a `T'atomic` binding — atomics have no lock/guard object to hold across a scoped block (every access is already a single, independent atomic operation). See ["`'atomic` — lock-free scalar qualifier"](#atomic--lock-free-scalar-qualifier) above.

---

## 22. Defer

`defer` registers a block of code to run when the enclosing function exits, regardless of how it exits. Multiple defers execute in **LIFO** order (last registered, first executed).

```boring
string with_cleanup():
    var log = ""
    defer: log = "{log}+closed"
    log = "open+work"
    log
# result: "open+work+closed"
```

```boring
string lifo():
    var log = ""
    defer: log = "{log}A"
    defer: log = "{log}B"
    defer: log = "{log}C"
    log
# result: "CBA"
```

**Rust equivalent**
```rust
fn with_cleanup() -> Arc<str> {
    let mut log = Arc::<str>::from("");
    // body
    log = Arc::from("open+work");
    let __ret = log.clone();
    // defers (LIFO)
    log = Arc::<str>::from(format!("{}+closed", log));
    __ret.clone()
}
```

---

## 23. Tasks (Async)

### Declaring a `task` function

Mark a function as asynchronous with `task`. It behaves as a normal function in the interpreter
(runs synchronously); `task` only affects the transpiled Rust output.

```boring
task int fetch(int a, int b):
    a + b
```

**Rust equivalent**
```rust
async fn fetch(a: isize, b: isize) -> isize { a + b }
```

> The `task` prefix works with all function qualifiers: `task req` (non-mutating async), `task set` (async setter), and `task def` (explicit mutating async — `def` is always optional when a return type is present). Write `task int fetch(...)` or `task f()` for the common cases.

### Spawning a task — `task expr` / `task: expr`

Use `task` as a keyword-expression to spawn an async computation and obtain a future.
Both inline and block forms are available:

```boring
let f1 = task fetch(10, 20)     # inline — no colon needed

let f2 = task: fetch(99, 1)     # inline with colon

let f3 = task:                  # block form
    fetch(1, 2)
```

**Rust equivalent**
```rust
let f1 = tokio::spawn(async move { fetch(10, 20).await });
let f2 = tokio::spawn(async move { fetch(99, 1).await });
let f3 = tokio::spawn(async move { fetch(1, 2).await });
```

### Detached task — fire and forget

Omit the `let` binding to spawn a task without keeping a future.
The task runs in the background; its result is discarded.

```boring
task log(string msg):
    print "bg: {msg}"

def main():
    task log("hello")   # detached — no future returned
    task log("world")   # detached
    print "main done"
```

**Rust equivalent**
```rust
tokio::spawn(async move { log("hello").await });  // JoinHandle dropped → detached
tokio::spawn(async move { log("world").await });
println!("main done");
```

> **`main` never needs `task`**
> The compiler always treats `main` as an async entry-point when its body uses any async
> construct (`task`, `wait`, `timeout`, calls to task functions, etc.).
> Writing `def main():` is equivalent to `task main():` — the `task` qualifier is accepted
> but redundant.

```boring
task log(string msg):
    print "bg: {msg}"

# main is NOT marked task — the compiler handles it
task log("hello")
task log("world")
print "main done"
```
>
> Transpiles to the same `#[tokio::main] async fn main()` shown above.

### CPU-bound tasks — automatic `spawn_blocking`

When `task` is applied to a **synchronous** function (declared with `def`, not `task`),
the compiler automatically uses `tokio::task::spawn_blocking` instead of `tokio::spawn`.
No annotation needed — the function's declaration tells the compiler everything.

```boring
# Async function — runs on the tokio runtime
task string fetch(string url):
    download(url)

# Sync function — CPU-intensive, will block if not offloaded
Data compress(Data d):
    heavy_computation(d)

def main():
    # task fn → tokio::spawn (async, non-blocking)
    let f1 = task fetch(url)

    # def fn → tokio::task::spawn_blocking (blocking thread pool)
    let f2 = task compress(data)

    print f1.value   # awaits the async task
    print f2.value   # awaits the blocking task
```

**Rust equivalent**
```rust
let f1 = tokio::spawn(async move { fetch(url).await });
let f2 = tokio::task::spawn_blocking(move || compress(data));

println!("{}", f1.await.unwrap());
println!("{}", f2.await.unwrap());
```

The rule is simple:

| Function declared as | `task f(args)` emits |
|---|---|
| `task f(…):` (async) | `tokio::spawn(async move { f(args).await })` |
| `def f(…):` (sync) | `tokio::task::spawn_blocking(move \|\| f(args))` |

> **Note** — block-form `task: { ... }` always uses `tokio::spawn`. Blocks may contain
> channel sends, actor method calls, or other async operations that look synchronous
> but require the async runtime.
>
> If the block is purely synchronous (no `task` calls, no channel operations) and you
> want `spawn_blocking`, extract it into a named `def` function — `def` functions cannot
> call `task` functions, so extracting truly synchronous work is always valid:
>
> ```boring
> def int heavy(): crunch_numbers(1_000_000)   # purely sync — valid def
>
> let f = task heavy()   # → spawn_blocking, auto-detected
> ```
>
> If the block contains async calls (`task`, `wait`, `timeout`, channel sends…),
> `spawn_blocking` is not appropriate — those operations require the async runtime.
> In that case, `tokio::spawn` is the correct primitive and the block form is correct as-is.

### Awaiting a future — `.value` and `.wait`

Assign the task to a variable and call `.value` to wait for its result, or `.wait` to wait
without capturing the return value (void). If the task threw, the error is re-thrown in the caller.
**The calling function must also be marked `task`** — you cannot await outside an async context.

```boring
task int compute(int n):
    n * n

task notify(string msg):
    print "done: {msg}"

def main():
    let f = task compute(7)
    let result = f.value        # waits and captures the result: 49
    print result

    let fn = task notify("ping")
    fn.wait                     # waits but discards the result (void)
    print "notified"
```

**Rust equivalent**
```rust
async fn compute(n: isize) -> isize { n * n }

#[tokio::main]
async fn main() {
    let f = tokio::spawn(async move { compute(7).await });
    let result = f.await.unwrap();   // .value
    println!("{}", result);

    let fn = tokio::spawn(async move { notify("ping").await });
    fn.await.unwrap();               // .wait — result discarded
    println!("notified");
}
```

| Form | Returns | Throws | Use when |
|------|---------|--------|----------|
| `f.value` | the task's result | any error from the task | you need the return value |
| `f.wait`  | nothing (void)    | any error from the task | you only need synchronisation |

### Awaiting with a timeout — `.value(dur)` and `.wait(dur)`

Pass a `Duration` or an `Instant` to set a deadline on the await call.
If the deadline elapses before the task finishes, `Error.Expired` is thrown in
**the caller** — the task itself keeps running unaffected.

```boring
task int fetch(string url):
    # ... slow network call ...
    42

def main():
    let f = task fetch("https://example.com")

    # Relative timeout — throw Error.Expired after 5 s
    let result = try f.value(Duration.fromSecs(5)) else -1
    print result                       # -1 if timed out, 42 otherwise

    # Absolute deadline shared across several awaits
    let deadline = Instant.now() + Duration.fromSecs(10)
    let a = task fetch("https://a.com")
    let b = task fetch("https://b.com")
    print a.value(deadline)            # throws Error.Expired if past deadline
    print b.value(deadline)            # same shared deadline

    # Discard the result but still enforce a cap
    let g = task fetch("https://bg.com")
    g.wait(Duration.fromMillis(500))   # throws Error.Expired if too slow
```

**Rust equivalent**
```rust
let handle = tokio::spawn(async move { fetch(url).await });

// f.value(dur)
let result = tokio::time::timeout(dur, handle).await??;

// f.value(inst)
let result = tokio::time::timeout_at(inst, handle).await??;
```

| Form | Returns | Timeout arg | Throws on expiry |
|------|---------|-------------|-----------------|
| `f.value` / `f.value()` | `T` | — | — |
| `f.wait`  / `f.wait()`  | void | — | — |
| `f.value(Duration)` | `T` | relative | `throws` (Error.Expired or task error) |
| `f.value(Instant)`  | `T` | absolute | `throws` (Error.Expired or task error) |
| `f.wait(Duration)`  | void | relative | `throws` (Error.Expired or task error) |
| `f.wait(Instant)`   | void | absolute | `throws` (Error.Expired or task error) |

> **Note:** `Error.Expired` is thrown in the **caller** only. The spawned task
> continues running in the background. To also stop it, call `f.cancel()` after
> catching the error.

### Parallel tasks

Spawn multiple tasks before awaiting any of them to run them in parallel:

```boring
task int fetch(int a, int b):
    a + b

task string greet(string name):
    "hello, {name}"

def main():
    let f1 = task fetch(10, 20)
    let f2 = task greet("world")
    print f1.value             # 30
    print f2.value             # hello, world
```

**Rust equivalent**
```rust
async fn fetch(a: isize, b: isize) -> isize { a + b }
async fn greet(name: &str) -> Arc<str> { Arc::<str>::from(format!("hello, {}", name)) }

#[tokio::main]
async fn main() {
    let f1 = tokio::spawn(async move { fetch(10, 20).await });
    let f2 = tokio::spawn(async move { greet("world").await });
    println!("{}", f1.await.unwrap());   // 30
    println!("{}", f2.await.unwrap());   // hello, world
}
```

### `main` — entry point

`main` is always the program entry point. It never needs the `task` qualifier — the compiler
detects async usage automatically and wraps it in `#[tokio::main]` when needed:

```boring
def main():                  # plain — sync if body has no async constructs
    print "hello"

def main():                  # auto-promoted to async — uses task, wait, timeout, etc.
    let f = task fetch(1, 2)
    print f.value

def main() throws:           # can also throw
    let f = task fetch(1, 2)
    print f.value
```

**Rust equivalent**
```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let f = tokio::spawn(async move { fetch(1, 2).await });
    println!("{}", f.await.unwrap());
    Ok(())
}
```

> The interpreter runs `task` functions synchronously. Tasks and `.value` behave like a regular
> function call at runtime; the async machinery only appears in the transpiled Rust output.

### Data capture — no explicit `move` needed

Boring analyses the variables used inside each `task` body and applies the right ownership
strategy automatically — no `move` keyword or explicit `.clone()` required.

| Variable type          | Capture strategy                                             |
|------------------------|--------------------------------------------------------------|
| `int`, `float`, `bool` | Copied into the task (Copy types)                           |
| `string`               | `Rc::clone` / `Arc::clone` — cheap reference count bump, no data copy |
| `T'actor`              | `Arc::clone` — the mutex is shared across the tasks          |
| `T'` (owned)           | Moved into the task; the outer binding is invalidated        |
| Array / Dict / Set without qualifier | **Blocked** — use `T'shared` or `T'actor` instead |

```boring
task string transform(string s):
    "done: {s}"

def main():
    let string label = "hello"      # string — Rc<str>, cheap clone into the task
    let f = task transform(label)   # Rc::clone — no data copy
    print label                    # hello  (outer binding intact)
    print f.value                  # done: hello
```

**Rust equivalent**
```rust
async fn transform(s: &str) -> Arc<str> { Arc::<str>::from(format!("done: {}", s)) }

#[tokio::main]
async fn main() {
    let label: Rc<str> = Rc::from("hello");
    // Rc::clone is cheap — no data copy:
    let f = tokio::spawn(async move { transform(label).await });
    println!("{}", label);              // hello
    println!("{}", f.await.unwrap());   // done: hello
}
```

### Task methods — `self` must be `T'shared`

A method marked `task` takes ownership of the receiver as `Arc<Self>`.
This allows the future to safely cross thread boundaries without borrowing.
The struct variable must therefore be declared with the `'shared` qualifier.

```boring
struct Worker:
    string name
    int jobs

task Worker.run():
    print "worker {self.name} processing {self.jobs} jobs"

def main():
    let w'shared = Worker(name = "alice", jobs = 5)
    let f = task w.run()      # Arc::clone(&w) is inserted automatically
    print w.name             # alice — w is still accessible
    f.value                   # wait for run() to finish
```

**Rust equivalent**
```rust
async fn run(self: Arc<Self>) -> () {
    println!("worker {} processing {} jobs", self.name, self.jobs);
}

#[tokio::main]
async fn main() {
    let w: Arc<Worker> = Arc::new(Worker { name: "alice", jobs: 5 });
    let f = tokio::spawn({ let w = Arc::clone(&w); async move { w.run().await } });
    println!("{}", w.name);    // alice — Arc still accessible
    f.await.unwrap();
}
```

A plain struct (without `'shared`) cannot be used with `task w.method()` — the interpreter
will reject the capture at runtime, and the generated Rust would not compile
(`tokio::spawn` requires `'static` bounds that a borrowed `&self` cannot satisfy).

### Shared mutable state — `T'actor` / `T'actor'task`

`T'shared` gives read-only shared access (`Arc<T>`). When multiple tasks need to
**read and write** the same struct, use **`T'actor`** — this wraps the value in
`Arc<std::sync::Mutex<T>>` and inserts `.lock().unwrap()` automatically at every
field access and method call. No explicit locking is ever written in Boring source.

Mutation goes through the lock, not through `&mut self` on the binding — but Boring
still gates it on the binding itself, with **no exception** for `'actor`/`'guard`
([§2](#2-variables-and-mutability)): `mut`/`var mut` unlock `def` calls, plain `var`
(no `mut`) only allows reassigning the pointer, and `let` gives a **read-only**
handle — `req` methods and field reads work, but `def` calls are rejected, exactly as
for any other type. Use `mut`/`var mut` when the binding itself needs to mutate the
shared value; use `let` (or plain `var`, if it also needs reassigning) to hand out a
read-only view of the same underlying lock.

In an **async context** (inside a `task` function), use **`T'actor'task`** instead —
this uses `Arc<tokio::sync::Mutex<T>>` and inserts `.lock().await` so the lock can
be held across `.await` points.

```boring
struct SharedCount:
    var int value = 0
    def inc():
        self.value += 1
    req int get():
        self.value

def main():
    mut c'actor = SharedCount()
    c.inc()                    # → c.lock().unwrap().inc()
    c.inc()
    print "count = {c.value}"  # → c.lock().unwrap().value

task async_main():
    mut c'actor'task = SharedCount()
    c.inc()                    # → c.lock().await.inc()
    c.inc()
    print "count = {c.value}"  # → c.lock().await.value
```

**Rust equivalent (sync)**
```rust
let mut c: Arc<std::sync::Mutex<SharedCount>> =
    Arc::new(std::sync::Mutex::new(SharedCount::new()));
c.lock().unwrap().inc();
c.lock().unwrap().inc();
println!("count = {}", c.lock().unwrap().value);
```

**Rust equivalent (async)**
```rust
let mut c: Arc<tokio::sync::Mutex<SharedCount>> =
    Arc::new(tokio::sync::Mutex::new(SharedCount::new()));
c.lock().await.inc();
c.lock().await.inc();
println!("count = {}", c.lock().await.value);
```

The same pattern works for struct fields:

```boring
struct App:
    SharedCount'actor'task counter    # field is Arc<tokio::sync::Mutex<SharedCount>>

    task bump():
        self.counter.inc()               # → self.counter.lock().await.inc()
        print "now = {self.counter.value}"
```

| Qualifier | Rust type | Semantics |
|---|---|---|
| `T'shared` | `Arc<T>` (multi) / `Rc<T>` (single) | read-only shared; task methods use `self: Arc<Self>` |
| `T'actor` | `Arc<std::sync::Mutex<T>>` | shared mutable; sync lock (`.lock().unwrap()`) |
| `T'actor'task` | `Arc<tokio::sync::Mutex<T>>` | shared mutable; async lock (`.lock().await`), safe across await points |
| `T'guard` | `Arc<std::sync::RwLock<T>>` | reader-writer; sync (`read()`/`write()`) |
| `T'guard'task` | `Arc<tokio::sync::RwLock<T>>` | reader-writer; async (`read().await`/`write().await`) |

> Use `'actor'task` / `'guard'task` inside `task` functions. Use bare `'actor` / `'guard` in sync code. A parameter of a non-`task` function typed `'actor'task`/`'guard'task` (or `'task`) is a compile error: its body would have to `.await` the lock.

### Read-heavy shared state — `T'guard` / `T'guard'task`

When reads dominate, **`T'guard`** uses a `RwLock` instead of a `Mutex`. Multiple
tasks can read concurrently; a write acquires an exclusive lock. The transpiler
automatically chooses the right lock mode based on the method declaration:

- `req` methods and field reads → `.read()` / `.read().await` (shared lock, concurrent)
- `def` methods and field writes → `.write()` / `.write().await` (exclusive lock)

```boring
struct Counter:
    var int value = 0
    req int get():
        self.value
    def inc():
        self.value += 1

task run():
    mut c'guard'task = Counter()
    c.inc()                   # → c.write().await.inc()
    c.inc()
    print "count = {c.get()}" # → c.read().await.get()
```

**Rust equivalent**
```rust
let c: Arc<tokio::sync::RwLock<Counter>> =
    Arc::new(tokio::sync::RwLock::new(Counter::new()));
c.write().await.inc();
c.write().await.inc();
println!("count = {}", c.read().await.get());
```

Weak references work the same as with `'actor`:

```boring
let c'guard'task  = Counter()
let w'guard'weak  = c          # Arc::downgrade(&c)

if let strong = w.upgrade():
    print strong.get()         # → strong.read().await.get()
```

| `'actor` / `'actor'task` | `'guard` / `'guard'task` |
|---|---|
| `Arc<std::sync::Mutex<T>>` / `Arc<tokio::sync::Mutex<T>>` | `Arc<std::sync::RwLock<T>>` / `Arc<tokio::sync::RwLock<T>>` |
| `.lock()` for everything | `.read()` / `.write()` |
| Fair, no starvation risk | Can starve writers under heavy read load |
| Lower overhead for write-heavy workloads | Better throughput when reads dominate |

> Use `'actor` / `'actor'task` as the default. Switch to `'guard` / `'guard'task` when profiling shows lock contention and reads significantly outnumber writes.

### Task cancellation — `f.cancel()`

Boring supports **graceful cancellation** of spawned tasks via `f.cancel()`. Once signalled, any subsequent `.value` call throws `Error.Cancelled`.

#### Simple cancellation

```boring
task void run() throws:
    let f = task worker()

    wait .fromMillis(100)
    f.cancel()

    try:
        f.wait
    catch Error.Cancelled:
        print "worker cancelled"
```

#### Cancel + throw pattern

```boring
task string process() throws:
    wait .fromMillis(500)
    return "result"

task void run() throws:
    let f = task process()
    f.cancel()

    try:
        let v = f.value
        print v
    catch Error.Cancelled:
        print "cancelled before result"
```

#### How the transpiler handles cancellation

| Boring concept | Transpiled Rust |
|----------------|-----------------|
| `f.cancel()` | `__cancel_f.cancel()` (via the per-spawn `CancellationToken`) |
| `f.done` | `tokio::time::timeout(Duration::ZERO, f).await.is_ok()` |
| `f.wait` on a `throws` task (in `throws` context) | `{ let _ = f.await.unwrap()?; }` — propagates the task error |
| `f.value` on a `throws` task (in `throws` context) | `f.await.unwrap()?` — propagates the task error |

The `tokio-util` crate (`tokio-util = { version = "0.7", features = ["sync"] }`) is added to `Cargo.toml` automatically when `f.cancel()` is used.

---

## 24. Attributes

Attributes are written with `@` and apply to the next declaration.
**Parentheses are optional** — both forms are accepted and produce identical output.

```boring
# Without parentheses (preferred for brevity)
@derive Debug, Clone, PartialEq
struct Color:
    int r
    int g
    int b

# With parentheses (also accepted, backward compatible)
@derive(Debug, Clone, PartialEq)
struct Color:
    int r
    int g
    int b
```

**Rust equivalent**
```rust
#[derive(Debug, Clone, PartialEq)]
struct Color { r: isize, g: isize, b: isize }
```

A more Boring-flavored equivalent exists too, for these built-in traits: naming them in the struct's own `as Trait:` header — normally trait *conformance* (see [§10](#10-traits-and-extensions)) — is recognized instead as a request to derive them, no method bodies needed:

```boring
struct Color as Debug, Clone, PartialEq:
    int r
    int g
    int b
```

This only works for a whitelist of zero-dependency std derive macros (`Debug`, `Clone`, `Copy`, `PartialEq`, `Eq`, `PartialOrd`, `Ord`, `Hash`, `Default`, plus anything your project adds via `boring.toml`'s `[derives]`) and has one caveat around the auto-default every struct/enum with no explicit `@derive` already gets — see [Advanced — derive-trait whitelist](#advanced--derive-trait-whitelist-as-trait-routed-into-derive) for the full rules before converting an existing `@derive(...)` to this form.

**An explicit `@derive(...)` is the exact derive list — it replaces the automatic `Debug`/`Clone`/`PartialEq`, it does not add to them.** `@derive(Default)` alone leaves the struct without `Debug` or `Clone` (rustc: "doesn't implement `Debug`" as soon as it is printed or sits in a `Debug`/`Clone` struct), so write `@derive(Debug, Clone, Default)`; a struct that needs only the automatic set plus `Default` can instead be built with `WidthMemo()` and no `@derive`, since a field's declared `= expr` initializer (including a struct-valued one on an `'actor` field) is always used rather than `Default::default()`.

The no-parentheses form applies to all `@` attributes, including `@error` on enum variants:

```boring
enum Shape:
    @error "unknown shape: {0}"    # no parentheses
    Unknown(string)

    @error("unsupported operation") # parentheses — also valid
    Unsupported
```

**Multiple attributes on the same line** are chained by juxtaposition — no separator between them:

```boring
@derive(Debug, Clone) @serde(rename_all = "camelCase")
struct Config:
    int level
```

This also works with the no-parentheses form, since `@` always starts a new attribute and therefore also ends the previous attribute's bare (paren-free) argument list:

```boring
@derive Debug, Clone @inline @serde rename_all = "camelCase"
struct Config:
    int level
```

Both are equivalent to stacking the same attributes one per line — same-line chaining is purely a formatting choice.

---

### `@api` — a signature other projects can rely on

`pub` says an item is visible; it says nothing about whether other projects may depend on it staying the same. `@api` says that, and the compiler holds the item to it:

```boring
@api(since = "1.0")
pub struct Counter:
    var int n = 0

    pub def inc():
        n += 1

    pub req int get():
        n

@api
pub def int double(int x):
    return x * 2
```

- **It requires `pub`** (`@api requires pub`), like `@provide`.
- **The signature must be written out in full.** A function that returns a value has its return type written (the [return-type inference](#inferred-return-types) skips `@api` items, and an `@api` function with a `return <value>` and no written type is an error), every parameter typed, every qualifier parameter declared (`<'q>`, not introduced by its first use), and a `pub type let`/`type var` of an `@api` type needs its type written rather than inferred from its value. Inside the body, inference is unaffected. An untyped parameter or a `pub` field without a type (see [untyped parameters](#untyped-parameters) and fields) is an error under `@api`: an inferred type would silently become part of the API. Non-`pub` fields stay free to infer.
- **On a `struct` or `enum` it covers every `pub` member** (fields, methods, `type` members, setters, conversions): the attribute is not repeated on each one. Non-`pub` members are not part of the API.
- **Arguments are free text.** `since = "..."` and `deprecated = "..."` are documentation for readers and tooling; they are never parsed or compared with `boring.toml`'s `version`, and never emitted to Rust. Any other argument, a non-string value or a repeated key is an error.
- **Exposure warning.** An `@api` signature that mentions a type declared in the same program without `@api` produces a warning (the equivalent of Rust's private-in-public lint): the API would depend on a type free to change. A type declared in an imported file is not known to the checker and is never flagged.
- **Where it applies.** `def`/`req` functions, `struct`, `enum` and `view`. On a `trait`, `ext`, `mod` or any other item it is a compile error rather than a silent no-op.
- **It guarantees form; `boring api` guarantees stability.** `@api` alone does not notice that a signature changed between two versions. `boring api <file.br>` prints a snapshot of every `@api` entry (the item, each `pub` field, method, variant and `type` member, one `key<TAB>signature` line each, sorted); keep it in version control. `boring api --check <snapshot> <file.br>` compares the current signatures with it: a removed or changed entry is **breaking** (exit code 1), a new one is only reported (`added:`). `since`/`deprecated` take no part. The comparison is deliberately conservative (any change to a signature counts, even one that would be compatible in Rust). It reads one file; an `@api` item declared in another file is not seen. In `boring run` and `boring build` the attribute changes nothing else: it never reaches the generated Rust.

## 25. Format Specifiers

Format specifiers in Boring are **identical to Rust's** `std::fmt` specifiers. They follow the colon inside an interpolation `{expr:spec}`.

| Specifier   | Example           | Output (for `n=255`, `f=0.753`)  |
|-------------|-------------------|----------------------------------|
| `x`         | `{n:x}`           | `ff`                             |
| `X`         | `{n:X}`           | `FF`                             |
| `b`         | `{n:b}`           | `11111111`                       |
| `o`         | `{n:o}`           | `377`                            |
| `e`         | `{f:.2e}`         | `7.53e-1`                        |
| `E`         | `{f:.2E}`         | `7.53E-1`                        |
| `.N`        | `{f:.3}`          | `0.753`                          |
| `+.N`       | `{f:+.2}`         | `+0.75`                          |
| `W`         | `{n:8}`           | `     255`                       |
| `0W`        | `{n:08}`          | `00000255`                       |
| `<W`        | `{n:<8}`          | `255     `                       |
| `^W`        | `{n:^8}`          | `  255   `                       |
| `?`         | `{val:?}`         | debug representation             |
| `#x`        | `{n:#x}`          | `0xff`                           |

```boring
let n     = 255
let ratio = 0.753
print "hex: {n:x}, bin: {n:b}"
print "float: {ratio:.3}, sci: {ratio:.2e}"
print "padded: '{n:8}', zero: '{n:08}'"
```

---

## 26. Built-in Functions

These functions are available without any import.

### I/O

| Function       | Description                        |
|----------------|------------------------------------|
| `print s`               | Print with newline — inline interpolation: `print "hi, {name}"` |
| `print "{}", expr`      | Print with newline — positional substitution: `print "a={}, b={}", a, b` |
| `write(s)`              | Print without newline              |
| `readLine()`            | Read a line from stdin             |
| `str(s)`                | Convert to String; also accepts format styles: `str("{x}")`, `str("{}", x)`, `str("a={}, b={}", a, b)` |

### Log-level builtins

`error`, `warn`, `info`, `debug`, and `trace` work exactly like `print` — same string
interpolation syntax, same `{}` positional holes — but write to **stderr** with a log level
prefix.

In the interpreter each call uses `eprintln!` with a `[LEVEL]` prefix.
In transpiled code they map to the matching `log` crate macros (`log::error!`, `log::warn!`,
etc.). When any log-level builtin is used, `log = "0.4"` is automatically added to the
generated `Cargo.toml`.

```boring
error "connection failed: {reason}"
warn "retrying in {delay}s"
info "server started on port {port}"
debug "value = {x}"
trace "entering parse_expr"
```

**Rust equivalent**
```rust
log::error!("connection failed: {}", reason);
log::warn!("retrying in {}s", delay);
log::info!("server started on port {}", port);
log::debug!("value = {}", x);
log::trace!("entering parse_expr");
```

| Builtin   | Interpreter (stderr)         | Transpiled            |
|-----------|------------------------------|-----------------------|
| `error …` | `[ERROR] …`                  | `log::error!(…)`      |
| `warn …`  | `[WARN] …`                   | `log::warn!(…)`       |
| `info …`  | `[INFO] …`                   | `log::info!(…)`       |
| `debug …` | `[DEBUG] …`                  | `log::debug!(…)`      |
| `trace …` | `[TRACE] …`                  | `log::trace!(…)`      |

### File system — `fs`

File system operations are available as methods on the built-in `fs` namespace.
No import is required.  All operations are `throws` — call them inside a `throws` function or wrap with `try … else`.

In **async** functions (`task`) the calls use `tokio::fs` with `.await`; in synchronous functions they use `std::fs` (blocking).

```boring
def main() throws:
    fs.write("out.txt", "hello\nworld")
    let content = fs.read("out.txt")        # string
    let lines   = fs.readLines("out.txt")   # [string]

    fs.append("log.txt", "event\n")

    if fs.exists("config.json"):
        let cfg = fs.read("config.json")

    fs.mkdir("data/archive")                # create_dir_all
    let entries = fs.list("data")           # [string] of entry names

    fs.rename("old.txt", "new.txt")
    fs.copy("src.txt", "dst.txt")
    fs.remove("tmp.txt")                    # file or directory tree
```

| Expression | Return type | Throws | Rust (async) |
|---|---|:---:|---|
| `fs.read(path)` | `string` | ✓ | `tokio::fs::read_to_string(path).await?` |
| `fs.readLines(path)` | `[string]` | ✓ | read + `.lines()` collect |
| `fs.readBytes(path)` | `[uint8]` | ✓ | `tokio::fs::read(path).await?` |
| `fs.write(path, content)` | `void` | ✓ | `tokio::fs::write(path, …).await?` |
| `fs.writeBytes(path, bytes)` | `void` | ✓ | `tokio::fs::write(path, &bytes).await?` |
| `fs.append(path, content)` | `void` | ✓ | `OpenOptions::append(true).open(path).await?` |
| `fs.exists(path)` | `bool` | — | `tokio::fs::metadata(path).await.is_ok()` |
| `fs.isDir(path)` | `bool` | — | `Path::new(path).is_dir()` |
| `fs.isFile(path)` | `bool` | — | `Path::new(path).is_file()` |
| `fs.mkdir(path)` | `void` | ✓ | `tokio::fs::create_dir_all(path).await?` |
| `fs.remove(path)` | `void` | ✓ | `remove_file` or `remove_dir_all` |
| `fs.rename(from, to)` | `void` | ✓ | `tokio::fs::rename(from, to).await?` |
| `fs.copy(src, dst)` | `void` | ✓ | `tokio::fs::copy(src, dst).await?` |
| `fs.list(path)` | `[string]` | ✓ | `tokio::fs::read_dir` + collect names |

### Math

| Function        | Rust equivalent       |
|-----------------|-----------------------|
| `abs(x)`        | `x.abs()`             |
| `min(a, b)`     | `a.min(b)`            |
| `max(a, b)`     | `a.max(b)`            |
| `clamp(v,lo,hi)`| `v.clamp(lo, hi)`     |
| `floor(x)`      | `x.floor()`           |
| `ceil(x)`       | `x.ceil()`            |
| `round(x)`      | `x.round()`           |
| `sqrt(x)`       | `x.sqrt()`            |
| `pow(x, y)`     | `x.powf(y)`           |
| `log(x)`        | `x.ln()`              |
| `log2(x)`       | `x.log2()`            |
| `log10(x)`      | `x.log10()`           |
| `sin(x)`        | `x.sin()`             |
| `cos(x)`        | `x.cos()`             |
| `tan(x)`        | `x.tan()`             |
| `asin(x)`       | `x.asin()`            |
| `acos(x)`       | `x.acos()`            |
| `atan(x)`       | `x.atan()`            |
| `atan2(y, x)`   | `f64::atan2(y, x)`    |

### Math constants (also available as identifiers)

| Boring | Rust                    | Value        |
|--------|-------------------------|--------------|
| `PI`   | `std::f64::consts::PI`  | 3.14159…     |
| `E`    | `std::f64::consts::E`   | 2.71828…     |
| `TAU`  | `std::f64::consts::TAU` | 6.28318…     |

### String methods

| Method                       | Rust equivalent                      |
|------------------------------|--------------------------------------|
| `s.length`                   | `s.len()`                            |
| `s.contains(sub)`            | `s.contains(sub)`                    |
| `s.startsWith(prefix)`       | `s.starts_with(prefix)`              |
| `s.endsWith(suffix)`         | `s.ends_with(suffix)`                |
| `s.trim()`                   | `s.trim().to_string()`               |
| `s.upper()` / `s.toUpper()`  | `s.to_uppercase()`                   |
| `s.lower()` / `s.toLower()`  | `s.to_lowercase()`                   |
| `s.replace(from, to)`        | `s.replace(from, to)`                |
| `s.split(sep)`               | `s.split(sep).collect::<Vec<_>>()`   |
| `s.chars()`                  | `s.chars().collect::<Vec<_>>()`      |
| `s.repeat(n)`                | `s.repeat(n)`                        |
| `s.isEmpty()`                | `s.is_empty()`                       |

### Ownership

| Function | Description |
|----------|-------------|
| `drop(x)` | Explicitly release ownership of `x`. Maps to Rust's `drop()`. In the interpreter this is a no-op (reference-counting handles cleanup automatically). |

```boring
let buf = [1, 2, 3, 4, 5]
drop(buf)                   # free early, before the scope ends
```

**Rust equivalent**
```rust
let buf = vec![1isize, 2, 3, 4, 5];
drop(buf);
```

### JSON serialization — `json` / `fromJson`

`json(v)` serializes any `@derive(Serialize)` value to a JSON string.
`fromJson<T>(s)` parses a JSON string into a `T` that implements `@derive(Deserialize)`.

When either builtin is used, the compiler automatically adds `serde` (with the `derive` and `rc`
features) and `serde_json` to the generated `Cargo.toml`.

```boring
@derive(Debug, Clone, Serialize, Deserialize)
struct User:
    string name
    int age

let u = User(name = "Alice", age = 30)

let s = json(u)                     # → '{"name":"Alice","age":30}'

let u2 = fromJson<User>(s)         # → User? (nil on parse error)
```

**Rust equivalent**
```rust
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct User {
    name: Arc<str>,
    age:  isize,
}

let s: String = serde_json::to_string(&u).unwrap_or_default();

let u2: Option<User> = serde_json::from_str::<User>(&s).ok();
```

`@derive(...)` is used verbatim here — unlike a struct with no `@derive` at all (which
auto-derives `Debug`/`Clone`/`PartialEq`), an explicit list gets exactly what it names, nothing
implied. `Debug` is included above because the compiler's auto-generated `Display` impl (the
one that makes `print "{u}"` and `{}`-interpolation work on the whole value) delegates to
`{:?}` and is skipped entirely — not silently broken — when the explicit list omits `Debug`.
`Serialize`/`Deserialize` don't need `Clone`/`Debug` themselves; add them only when you also
want those on `User`. Bare `Serialize`/`Deserialize` (no `serde::` prefix needed) are
recognized and qualified to the full path automatically, since Boring never emits a `use
serde::...;` import.

#### Field names and JSON keys

A struct field's name is carried into the generated Rust struct exactly as written — Boring
never renames it to `snake_case` the way it does with method names. So a field written in
Boring's own camelCase convention (`dataFormat`, `isStage`) already matches a JSON API that
also uses camelCase keys (the common case: most JSON outside the Rust ecosystem is camelCase),
with no rename annotation needed at all.

Two escape hatches exist for when a JSON key still doesn't match:

- A struct-level `@serde(rename_all = "camelCase")` (or `"snake_case"`, `"kebab-case"`, ...)
  passes through verbatim to the generated `#[derive(...)]` — any other `@name(args)` not
  named `derive` does the same. This only has an effect when the field itself is written in
  Rust's idiomatic `snake_case` (serde's case converters assume that as the source spelling);
  it's a no-op on an already-camelCase Boring field.
- A per-field `@name(args)` line directly above a field is emitted as a real attribute on
  that field, for the cases a blanket `rename_all` can't reach at all — most commonly a JSON
  key that isn't a valid Boring identifier in the first place (a bare number, a key with a
  hyphen, a Rust keyword):

  ```boring
  struct Costume:
      string dataFormat
      @serde(rename = "1")
      int assetIndex
  ```

#### Enums: tagged representations

An enum under `@derive(Serialize, Deserialize)` follows serde's representations, identically
under `boring run` and `boring build` (`json` and `fromJson<T>` alike):

| attribute | `Circle(1.5)` | `Rect(2.0, 3.0)` | field-less `Dot` |
|-----------|---------------|------------------|------------------|
| none (external, default) | `{"Circle":1.5}` | `{"Rect":[2.0,3.0]}` | `"Dot"` |
| `@serde(untagged)` | `1.5` | `[2.0,3.0]` | `null` |
| `@serde(tag = "t", content = "c")` (adjacent) | `{"t":"Circle","c":1.5}` | `{"t":"Rect","c":[2.0,3.0]}` | `{"t":"Dot"}` |
| `@serde(tag = "t")` (internal) | not representable | not representable | `{"t":"Dot"}` |

- **Adjacent**: the content is the value itself for one field, an array for N fields, and absent
  for a field-less variant (reading also accepts `"c": null` there, and a missing `c` for a
  `T?` payload gives `nil`). Key order and unknown extra keys are ignored on read.
- **Internal**: the tag is written inside the payload's own object, so a variant must be
  field-less or hold exactly one struct (`{"kind":"point","x":3,"y":4}`) or `{string=T}` dict.
  A variant with several fields, or one field of any other type (a number, string, array,
  optional, enum), is a compile-time error in both modes (`@serde(tag = "..", content = "..")`
  is the form to use); serde itself would reject it with an obscure derive error or only
  at runtime.
- `rename` / `rename_all` apply to the variant names (the tag values) in every form.

#### `fromJson` in a `throws` context

In a function declared with `throws`, `fromJson` propagates the parse error automatically:

```boring
task User fetch_user(string url) throws:
    let resp = reqwest.get(url).send().value
    let body = resp.text().value
    let user = fromJson<User>(body)   # throws on parse error
    return user
```

**Rust equivalent**
```rust
async fn fetch_user(url: &str) -> Result<User, Box<dyn Error>> {
    let resp = reqwest::get(url).await?.text().await?;
    let user = serde_json::from_str::<User>(&resp)?;
    Ok(user)
}
```

#### `try?` form

Outside a `throws` context use `try? fromJson<T>(s)` to get `Option<T>`:

```boring
let user = try? fromJson<User>(raw)
if let user:
    print "got {user.name}"
```

| Boring | Context | Rust |
|--------|---------|------|
| `json(v)` | any | `serde_json::to_string(&v).unwrap_or_default()` |
| `fromJson<T>(s)` | `throws` / `try` body | `serde_json::from_str::<T>(&s)?` |
| `fromJson<T>(s)` | plain | `serde_json::from_str::<T>(&s).ok()` |
| `try? fromJson<T>(s)` | any | `serde_json::from_str::<T>(&s).ok()` |

### Debugging

These builtins are available without any import and are designed for interactive debugging.

#### `dbg`

Prints the expression's value to **stderr** with the source file and line number, then returns
the value unchanged.  Usable inline inside any expression.

```boring
let x = dbg(add(3, 4))     # [src/main.rs:12] add(3, 4) = 7
let y = dbg(x * x)         # [src/main.rs:13] x * x = 49
```

```rust
let x = dbg!(add(3, 4));
let y = dbg!(x * x);
```

#### `todo` / `unreachable`

Placeholder panics for unfinished code paths.

```boring
int not_yet(int x):
    todo()                  # panics with "not yet implemented"

int impossible(int x):
    unreachable()           # panics with "entered unreachable code"
```

```rust
fn not_yet(x: isize) -> isize { todo!() }
fn impossible(x: isize) -> isize { unreachable!() }
```

Both accept an optional message argument:

```boring
todo("implement sorting")
unreachable("variant {v} should have been handled above")
```

| Builtin | Rust | Purpose |
|---------|------|---------|
| `dbg(expr)` | `dbg!(expr)` | Print value + location, return value |
| `todo()` | `todo!()` | Mark unfinished code — panics if reached |
| `unreachable()` | `unreachable!()` | Assert a code path is never taken |
| `assert(cond)` | `assert!(cond)` | Runtime assertion — panics on failure |
| `assert(cond, msg)` | `assert!(cond, "{:?}", msg)` | Assertion with message |
| `assert_eq(a, b)` | `assert_eq!(a, b)` | Assert equality |
| `assert_neq(a, b)` | `assert_ne!(a, b)` | Assert inequality |
| `panic()` | `panic!("explicit panic")` | Unconditional panic |
| `panic(msg)` | `panic!("{:?}", msg)` | Panic with message |

---

## 27. Appendix: Boring → Rust Mapping

### Declarations

| Boring                              | Rust                                          |
|-------------------------------------|-----------------------------------------------|
| `let x = v`                         | `let x = v;`                                  |
| `var x = v`                         | `let mut x = v;`                              |
| `let T x = v`                       | `let x: T = v;`                               |
| `let x'q = v`                       | `let x: Q<T> = Q::new(v);` — qualifier on name, type inferred |
| `req R f(T a):  body`               | `fn f(&self, a: T) -> R { body }`             |
| `def R f(T a):  body`               | `fn f(&mut self, a: T) -> R { body }`         |
| `R f(T a):  body`                   | same as `def R f(T a): body` — `def` implicit when return type is present |
| `req R ():  body`                   | `fn __call__(&self) -> R { body }` — anonymous call, callable on `let`/`var` |
| `def ():  body`                     | `fn __call__(&mut self) { body }` — anonymous call, callable on `var` only |
| `set prop(T v): body`               | `fn set_prop(&mut self, v: T) { body }`       |
| `def R f(T a) throws:  body`        | `fn f(&mut self, a: T) -> Result<R, Box<dyn Error>>` |
| `def R f(T a) throws E.T: body`     | `fn f(&mut self, a: T) -> Result<R, E::T>`           |
| `task R f(T a):  body`              | `async fn f(a: T) -> R`                       |
| `task R f(T a):  body`          | same as `task R f(T a): body` — `def` always optional when return type is present |
| `task req R f(T a):  body`          | `async fn f(&self, a: T) -> R`                |
| `task set prop(T v):  body`         | `async fn set_prop(&mut self, v: T)`          |
| `def R f(T vals...):  body`         | `fn f(&mut self, vals: Vec<T>) -> R`          |
| `type N as T`                       | `struct N(T)` + `From<T>`, `From<N>`, `Display` impls |
| `struct S:  fields`                 | `struct S { fields }` + `impl S { ... }`      |
| `S(..base, field = v)`              | `S { field: v, ..base }` — struct update syntax |
| `field` (bare name in method body)  | `self.field` — implicit self; local variables shadow fields |
| `as T:  expr` (in struct body)      | `fn into_t(&self) -> T { expr }` inside `impl S`; if body is `self.field`, also `fn into_t_mut(&mut self) -> &mut T` |
| `enum E:  variants`                 | `enum E { variants }` (always `#[derive(Clone)]`) |
| `trait T:  req methods`             | `trait T { fn methods; }`                     |
| `ext S:  methods`                   | `impl S { methods }`                          |
| `ext S as T:  methods`              | `impl T for S { methods }`                    |
| `def S.f(T a):  body`               | `impl S { fn f(&mut self, a: T) { body } }`   |
| `mod m:  items`                     | `mod m { items }`                             |
| `pub def …`                         | `pub fn …`                                    |
| `@attr(…)`                          | `#[attr(…)]`                                  |

### Types

| Boring            | Alias for       | Rust                                  |
|-------------------|-----------------|---------------------------------------|
| `int`             | `Int'inline`     | `isize`                               |
| `uint`            | `Uint'inline`    | `usize`                               |
| `float`           | `Float64'inline` | `f64` (pure alias of `float64`)       |
| `float32`         | `Float32'inline` | `f32`                                 |
| `float64`         | `Float64'inline` | `f64`                                 |
| `bool`            | `Bool'inline`    | `bool`                                |
| `string` (literal)         | —               | `&str` — zero allocation; promoted to `Rc<str>`/`Arc<str>` when stored |
| `string` (stored/computed) | —               | `Rc<str>` (single-thread) / `Arc<str>` (multi-thread)                 |
| `T`     | `T'inline`  | `T` (inline, Rust default)            |
| `T'new` | —           | `Box<T>` / `Arc<T>` / `Arc<Mutex<T>>` / `Arc<RwLock<T>>` — any indirection, inferred |
| `T?`    | —           | `Option<T>`                           |
| `T?&`   | —           | `&Option<T>`                          |
| `[T]`      | `Vec<T>`    | `Vec<T>` — dynamic array              |
| `[T, N]`   | —           | `[T; N]` — fixed-size stack array     |
| `{K=V}` | `Dict<K,V>` | `HashMap<K, V>`                       |
| `{T}`   | `Set<T>`    | `HashSet<T>`                          |
| `(T1, T2)`         | —           | `(T1, T2)`                            |
| `T'inline`         | —           | `T` — inline (read only), copied on pass |
| `T'shared`         | —           | `Arc<T>` (multi) / `Rc<T>` (single)  |
| `T'actor`          | —           | `Arc<std::sync::Mutex<T>>` — shared mutable, sync lock |
| `T'actor'task`     | —           | `Arc<tokio::sync::Mutex<T>>` — shared mutable, async lock |
| `T'guard`          | —           | `Arc<std::sync::RwLock<T>>` — concurrent reads, exclusive writes (sync) |
| `T'guard'task`     | —           | `Arc<tokio::sync::RwLock<T>>` — concurrent reads, exclusive writes (async) |
| `T'shared'weak`    | —           | `Weak<T>` — weak ref to `Arc<T>`      |
| `T'actor'weak`     | —           | `Weak<Mutex<T>>` — weak ref to actor  |
| `T'guard'weak`     | —           | `Weak<RwLock<T>>` — weak ref to guard |
| `Index<T>`         | —           | `Option<usize>` (array/set) or `Option<K>` (dict) |
| `Trait` (bare)     | —           | `Box<dyn Trait>` — dynamic dispatch, heap |
| `<Trait>`          | —           | `impl Trait` — static dispatch, no allocation |
| `<uint N>` in generic list | — | `const N: usize` — const generic parameter |
| `<int N>` in generic list  | — | `const N: isize` |
| `<bool B>` in generic list | — | `const B: bool` |

### Expressions

| Boring                     | Rust                                        |
|----------------------------|---------------------------------------------|
| `"Hello, {name}!"`         | `format!("Hello, {}!", name)`               |
| `"""…"""`                  | multi-line string — dedented at lex time, same interpolation rules |
| `{{` / `}}`  in a string   | literal `{` / `}` (both in `"…"` and `"""…"""`) |
| `1_000_000` / `0xFF_AA_00` | digit separator `_` — stripped at lex time, any base |
| `nil`                      | `None`                                      |
| `val else default`         | `val.unwrap_or(default)`                    |
| `expr as T`                | `expr as T` / `expr.parse::<T>().ok()` / `expr.into_t()` (user-defined) / `expr.0` (newtype unwrap) |
| `(expr as T) else default` | `expr.parse::<T>().unwrap_or(default)`      |
| `a === b`                   | `Arc::ptr_eq(&a, &b)` — reference identity (bypasses user-defined `==`) |
| `x += n` / `-=` / `*=` / `/=` / `%=` | `x += n` etc. (numeric types only) |
| `x ?= expr`                           | `x = x.unwrap_or_else(\|\| expr)` — assign if nil |
| `let x = …` (name already in scope)   | `let x = …` — Rust shadowing; type may change freely |
| `1..=5`                     | `1isize..=5`                                |
| `1..<5`                   | `1isize..5`                                 |
| `obj[i]` (struct with `get`) | `obj.get(i)` — conventional subscript getter |
| `obj[i] = v` (struct with `set`) | `obj.set(i, v)` — conventional subscript setter |
| `obj[x = a, y = b]` (struct) | `obj.get(x = a, y = b)` — multi-D labeled subscript getter |
| `obj[x = a, y = b] = v` (struct) | `obj.set(x = a, y = b, v)` — multi-D labeled subscript setter |
| `x?.field`                 | `x.map(\|v\| v.field)`                      |
| `f?(args)`                | `if f.is_some() { Some((f.as_ref().unwrap().lock().unwrap())(args)) } else { None }` |
| `task fn(args)`            | `tokio::spawn(async move { fn(args).await })`  |
| `future.value`             | `future.await.unwrap()`                     |
| `future.wait`              | `future.await.unwrap()` (result discarded)  |
| `drop(x)`                  | `drop(x)`                                   |
| `name!(args)`              | `name!(args)` (pass-through)                |
| `f(args) (p): body`        | `f(args, \|p\| body)` — trailing closure, explicit params |
| `f(args) p: body`          | `f(args, \|p\| body)` — trailing closure, no-paren single param |
| `f(args): body`            | `f(args, \|\| body)` — zero-arg trailing body |
| `f(args) expr`             | `f(args, \|\| expr)` — zero-arg trailing body (no separator) |
| `f(args) do (p, q): body`  | `f(args, \|p, q\| body)` — unambiguous `do` trailing, multi-param |
| `f(args) do p: body`       | `f(args, \|p\| body)` — unambiguous `do` trailing, no-paren |
| `f(args) do: body`         | `f(args, \|\| body)` — unambiguous `do` trailing, zero-arg |
| `f(args) do expr`          | `f(args, \|\| expr)` — unambiguous `do` trailing, zero-arg no separator |
| `wait(dur)`                | `tokio::time::sleep(dur).await` |
| `wait(instant)`            | `tokio::time::sleep_until(instant).await` |
| `timeout(dur): f()`        | `tokio::time::timeout(dur, f()).await?` |
| `timeout(instant): f()`    | `tokio::time::timeout_at(instant, f()).await?` |
| `:field` / `:method()`     | `\|x\| x.field` / `\|x\| x.method()`  (closure shorthand) |
| `.Variant`                 | `Enum::Variant` — enum variant shorthand, type inferred from context |
| `.method(args)`            | `Type::method(args)` — static method shorthand, type inferred from context |
| `val \|> f(args)`          | `f(val, args)` (known function) or `val.f(args)` (method) |
| `for x in stream_fn():` | `while let Some(x) = stream.next().await {` (pinned) |
| `channel<T>(n)` / `let T tx, rx = channel(n)` | `tokio::sync::mpsc::channel::<T>(n)` |
| `tx.send(v)` | `tx.send(v).await.unwrap()` |
| `for msg in rx:` | `while let Some(msg) = rx.recv().await {` |
| `oneshot<T>()` | `tokio::sync::oneshot::channel::<T>()` |
| `rx.value` / `rx.recv()` (oneshot) | `rx.await.unwrap()` |
| `broadcast<T>(cap)` | `tokio::sync::broadcast::channel::<T>(cap)` |
| `for msg in rx:` (broadcast) | `while let Ok(msg) = rx.recv().await {` |
| `tx.subscribe()` | `tx.subscribe()` — new broadcast receiver |
| `watch<T>(init)` | `tokio::sync::watch::channel::<T>(init)` |
| `rx.value` (watch) | `rx.borrow().clone()` — current value, no wait |
| `rx.recv()` (watch) | `rx.changed().await.ok(); rx.borrow().clone()` |
| `for val in rx:` (watch) | `while rx.changed().await.is_ok() { let val = rx.borrow().clone();` |
| `tx.send(v)` (oneshot / broadcast / watch) | `tx.send(v).ok()` — non-async |
| `json(v)` | `serde_json::to_string(&v).unwrap_or_default()` — auto-adds `serde`+`serde_json` deps |
| `fromJson<T>(s)` | `serde_json::from_str::<T>(&s).ok()` (plain) / `?` in `throws` context |
| `let f = task: expr` | `let f = tokio::spawn(async move { expr.await })` |
| `f.value` | `f.await.unwrap()` (or `f.await?` in `throws` context) |
| `f.done` | `tokio::time::timeout(Duration::ZERO, f).await.is_ok()` |
| `f.cancel()` | `__cancel_f.cancel()` — signals the spawned task via its token |
| `let a, b = join(f1, f2)` | `let (__jh0, __jh1) = tokio::join!(f1, f2); let a = __jh0.unwrap(); …` |
| `wait dur` | `tokio::time::sleep(dur).await` |
| `task(dur): body` | `tokio::spawn(async move { tokio::time::timeout(dur, async move { body }).await? })` |

### Control flow

| Boring                         | Rust                                   |
|--------------------------------|----------------------------------------|
| `if c: a elif c2: b else d`    | `if c { a } else if c2 { b } else { d }` |
| `if let x = opt:`              | `if let Some(x) = opt {`               |
| `if let x:`                    | `if let Some(x) = x {` (shorthand)     |
| `if let x = a: … elif let y = b: …` | `if let Some(x) = a { … } else if let Some(y) = b { … }` |
| `while let x = expr:`         | `while let Some(x) = expr {`           |
| `guard c else return v`       | `if !c { return v; }`                  |
| `guard let x = opt else return v` | `let Some(x) = opt else { return v; };` |
| `guard let x else return v`    | `let Some(x) = x else { return v; };` (shorthand) |
| `match v:  p: e`               | `match v { p => e, }`                  |
| `for x in coll:`               | `for x in coll.iter().cloned() {`      |
| `for i, v in arr:`             | `for (i, v) in arr.iter().enumerate() {` — auto-enumerate when elements are not tuples |
| `for i, v in arr.enumerate():` | same as above — explicit form still works |
| `for a, b in tuple_arr:`       | `for (a, b) in tuple_arr.iter() {` — tuple destructuring when elements are tuples |
| `for k, v in dict:`            | `for (k, v) in dict.iter() {`          |
| `for k in a..=b:`              | `for k in a..=b {`                     |
| `for k in a..<b:`              | `for k in a..b {`                      |
| `for a..=b:`                   | `for _ in a..=b {`                     |
| `for a..<b:`                   | `for _ in a..b {`                      |
| `loop:`                        | `loop {`                               |
| `let x = loop: break v`        | `let x = loop { break v; }`            |
| `do: … while c`                | `loop { …; if !c { break; } }`         |
| `do: …` (no while)             | `{ … }` (scoped block expression)      |
| `throw "msg"`                  | `return Err("msg".into())`             |
| `try e else d`                 | closure/async block pattern with `error` bound |
| `catch String:`                | typed catch — dispatches on `BoringError` variant |
| `catch String, Int:`           | multi-catch — same handler for multiple types |
| `defer: block`                 | (LIFO cleanup before return)           |

---

## 28. Diagnostics

Boring prints errors in the same format as `rustc` — file path, line number, column, the source line, and a caret pointing at the exact token.

### Error format

```
error: <message>
 --> path/to/file.br:<line>:<col>
  |
N | source line text
  |   ^^^
```

The caret (`^`) spans the width of the offending token. Single-character tokens produce one `^`; identifiers and literals produce as many `^` as the token is wide.

Example — accessing an undefined variable:

```
error: undefined variable 'conter' — did you mean 'counter'?
 --> hello.br:3:7
  |
3 | print conter
  |       ^^^^^^
```

### "Did you mean?"

When an undefined variable name is close to a name in scope, Boring suggests the likely intended name. The suggestion uses edit distance: a name is proposed only if it differs by at most `max(2, len ÷ 3)` characters from the unknown identifier.

### Warnings

Warnings use the same format but print in yellow with a `warning:` prefix instead of `error:`:

```
warning: `BigStruct` is 320 bytes inline; consider `BigStruct'owned` to heap-allocate
 --> main.br:12:1
  |
12 | struct BigStruct:
   | ^
```

### Multiple errors

The lexer collects **all** errors in a single pass before stopping, so a file with several bad characters reports each one individually rather than stopping at the first.

Parse errors (unexpected token, unterminated string, bad indentation) and runtime errors (type mismatches, array index out of bounds, division by zero, uncaught throws) all use the same format.

---

## 29. Advanced

This chapter covers features you will rarely need in everyday code. They exist for performance tuning, low-level Rust interop, or unusual architectural patterns. Feel free to skip it until a specific need arises.

---

### Advanced — Strings: `string`

Boring has one user-facing string type — `string` — whose concrete Rust representation is inferred automatically. You should use bare `string` everywhere; the compiler picks the right form.

#### Inference rules

| Context                                                  | Rust type emitted                          |
|----------------------------------------------------------|--------------------------------------------|
| Bare string literal (not stored or compared)             | `&str`                                     |
| Literal stored in a variable, field, or collection       | `Rc::<str>::from("…")` / `Arc::<str>::from("…")` |
| Concatenation or interpolation (`a + b`, `"Hi, {x}!"`)  | `Rc::<str>::from(format!(…))` / `Arc::<str>::from(format!(…))` |
| Already a `Rc<str>` / `Arc<str>` expression             | used as-is                                 |

String literals start as `&str` and are promoted to `Rc<str>` (single-thread) or `Arc<str>` (multi-thread) whenever the context requires heap ownership. This happens automatically — no annotation needed.

#### String representation in tasks

When a string is captured by a task:

| String kind          | Capture strategy                                            |
|----------------------|-------------------------------------------------------------|
| Literal `string`     | `&str` copied directly into the task — zero allocation             |
| Stored `string`      | `Arc::clone` — task and outer scope both keep access, no data copy |

```boring
task string transform(string s):
    "done: {s}"

def main():
    let string label = "hello"      # literal — stored as Rc<str>
    let f = task transform(label)   # Arc::clone — no data copy
    print label                     # hello
    print f.value                   # done: hello
```

### Advanced — Variable shadowing

A `let` or `var` can redeclare a name that is already in scope. The new binding **hides** the previous one — the old value is gone, the new one takes over. The type may change freely:

```boring
let val = 10
let val = "toto"   # shadows the int; val is now a string
print val          # toto

let n = "42"
let n = (n as int) else 0   # parse in place — no temporary name needed
print n            # 42
```

The mutability of the shadow is independent of the original:

```boring
var score = 100
let score = score + 1   # shadow as immutable — score is now let
# score = 0             # error: cannot assign to immutable variable 'score'

let count = 0
var count = count + 1   # shadow as mutable — count is now var
count += 4
print count             # 5
```

Shadowing inside an inner block does not affect the outer binding — this follows the same scoping rules as Rust:

```boring
let x = 7
if true:
    let x = x * 2   # inner shadow
    print x          # 14
print x              # 7 — outer binding unchanged
```

**Rust equivalent** — translates directly to Rust shadowing:
```rust
let val: isize = 10;
let val: &str = "toto";

let n: &str = "42";
let n: isize = n.trim().parse().unwrap_or(0);
```

### Advanced — Explicit borrow syntax: `T&`

> **You rarely need this.** Structs and enums are already passed by reference automatically (see [Pass-by-reference — automatic](#pass-by-reference--automatic)). Reach for `T&` only when you need an explicit lifetime annotation, must lock in the borrow convention regardless of how the function body evolves, or need a borrowed value to compose into a tuple or generic argument (see below).

Borrows are written with `&` directly after the type name. The binding keyword defines what the callee can do with the reference:

| Syntax | Rust type | Semantics |
|---|---|---|
| `T& m` / `let T& m` | `&T` | read-only — callee cannot modify content or binding |
| `mut T& m` | `&mut T` | callee can modify the content of the caller's instance |
| `var T m` | `&mut T` | callee can rebind the caller's variable, not mutate its content (`var mut T m` for both; `mut T m` ≡ `mut T& m` without the explicit borrow syntax) |

| Form          | Rust type     | Notes                                                  |
|---------------|---------------|--------------------------------------------------------|
| `T&`          | `&T`          | Universal borrow — coerced from any qualifier          |
| `mut T&`      | `&mut T`      | Mutable universal borrow                               |
| `T?&`         | `&Option<T>`  | Borrow an optional                                     |
| `T&a`         | `&'a T`       | Borrow with explicit lifetime                          |

Lifetimes are only valid in borrow position (`&`), never on owned qualifiers (`'`). The lifetime letter is declared as a type parameter with `<'a>` and can appear anywhere a borrow is written:

```boring
# both params and return tied to the same lifetime 'a
# no need to declare <'a> — lifetimes are inferred from usage
string&a longest(string&a x, string&a y):
    if x.len() > y.len(): x else y
```

**Rust equivalent**
```rust
fn longest<'a>(x: &'a str, y: &'a str) -> &'a str {
    if x.len() > y.len() { x } else { y }
}
```

Borrow forms with lifetime:

| Boring | Rust | Meaning |
|--------|------|---------|
| `T&a` | `&'a T` | borrow a value |
| `T'owned&a` | `&'a Box<T>` | borrow a heap-allocated value |

#### Borrowed tuple slots: `mut Type&`

`Type&` is a borrow (`&Type` in Rust); `mut Type&` is a mutable borrow (`&mut Type`). Unlike the owned `mut Type` form (see [§2](#2-variables-and-mutability)), `Type&`/`mut Type&` are genuine, distinct Rust types, so they compose freely into tuples and generic arguments — exactly what a Bevy-ECS-style query needs:

```boring
struct Position: var float x; var float y
struct Velocity: var float dx; var float dy

var p = Position(x = 0.0, y = 0.0)
var v = Velocity(dx = 1.0, dy = 0.0)
let (Position&, mut Velocity&) pair = (p, v)
pair.1.dx = pair.1.dx + 1.0   # ok — slot 1 is a mutable borrow
# pair.0.x = 5.0              # ERROR — slot 0 is a plain (immutable) borrow
```

There's no sigil for this (`Type!`/`Type*` were both considered and dropped) — `mut Type&` stays consistent with the rest of Boring's spelled-out-keyword surface syntax.

### Advanced — `transient` fields and `?=` nil-coalescing assignment

These two features are designed to work together for the **lazy-initialisation / cache pattern**: a `transient` field can be written from a `req` (non-mutating) method, and `?=` initialises it only on the first access.

#### `transient` — mutable field from a `req` method

A `transient` field may be written **from a `req` (non-mutating) method**, enabling a lazy cache without making the whole method `def`. Boring compiles `transient` fields to Rust's `std::cell::Cell<T>` (for `Copy` types) or `std::cell::RefCell<T>` (for non-`Copy` types).

```boring
struct TextStats:
    string text
    transient int? _length = nil     # cache for expensive computation

    req int length():
        _length ?= text.length       # compute once, cache; no-op if already set
        _length else 0

let s = TextStats(text = "hello, world")
print s.length    # computes: 12
print s.length    # served from cache: 12
```

Rules:
- A `transient` field is always `var` (mutable) — the `var` keyword is redundant and omitted.
- A `transient` field with a non-`Copy` type (e.g. `string?`) uses `RefCell` in the emitted Rust.
- Reads from outside the struct are plain field accesses — no special syntax.
- `transient` fields are **not** serialised by default (their name conventionally starts with `_`).

**Rust equivalent**
```rust
use std::cell::Cell;

struct TextStats {
    text: Arc<str>,
    _length: Cell<Option<isize>>,
}
impl TextStats {
    fn length(&self) -> isize {
        if let Some(cached) = self._length.get() { return cached; }
        let n = self.text.len() as isize;
        self._length.set(Some(n));   // &self is enough — Cell provides interior mutability
        n
    }
}
```

#### `?=` — nil-coalescing assignment

`x ?= expr` assigns `expr` to `x` **only if `x` is currently `nil`**. If `x` already has a value, the expression is not evaluated and `x` is unchanged. It is equivalent to `x = x else expr`.

```boring
var host = nil
host ?= "localhost"    # nil    → assigns "localhost"
host ?= "example.com"  # non-nil → no-op
print host             # localhost
```

**Rust equivalent** — `x ?= expr` maps to `x = x.unwrap_or_else(|| expr)`:
```rust
host = host.unwrap_or_else(|| Arc::from("localhost"));
```

### Advanced — `lazy` binding

`lazy` is a binding keyword for **deferred, write-once initialisation**. Unlike `let`, which requires a value immediately, a `lazy` binding is declared without a value and must be initialised later with `?=`. After the first `?=`, the binding becomes immutable.

```boring
lazy int x
x ?= compute_value()   # first call — initialises x
x ?= compute_value()   # subsequent calls — no-op
```

#### Binding table (extended)

| Binding | Rebindable | Mutable | Initialisation |
|---|---|---|---|
| `let` | no | no | immediate — `=` required |
| `mut` | no | yes | immediate — `=` required |
| `var` | yes | no | immediate — `=` required |
| `var mut` | yes | yes | immediate — `=` required |
| `lazy` | no | no | deferred — `?=` required, immutable after first assignment |

#### Rules

- **Declaration**: `lazy T name` — no `=` and no value at the declaration site.
- **Initialisation**: `name ?= expr` — evaluates `expr` and assigns it; if already initialised, `expr` is not evaluated and the call is a no-op.
- **Plain `=` is forbidden**: assigning a `lazy` binding with `=` is a compile-time error (transpiler) or a runtime error (interpreter).
- **Qualifiers**: `lazy` is incompatible with `mut` and `var` — the binding is always immutable once set.

#### Typical use — one-time computed constant

```boring
lazy [float] weights
weights ?= load_weights("model.bin")   # loaded once; subsequent calls no-op
```

#### Difference from `transient`

| | `transient` | `lazy` |
|---|---|---|
| Scope | struct field only | any binding (local, global) |
| Write | multiple times | once — immutable after first `?=` |
| From `req` | yes | depends on binding location |
| Rust | `Cell<T>` / `RefCell<T>` | `std::cell::OnceCell<T>` |

`transient` is for mutable caches in struct methods. `lazy` is for deferred constants: it enforces that the value is set once and never changed.

#### Rust equivalent

```rust
let weights: std::cell::OnceCell<Vec<f64>> = std::cell::OnceCell::new();
weights.get_or_init(|| load_weights("model.bin"));
```

### Advanced — Struct spread — `..other`

Pass `..base` as an argument to copy all fields from `base`, then override only the ones you want:

```boring
struct Config:
    init(pub string host, pub int port, pub bool tls)

let defaults = Config(host = "localhost", port = 8080, tls = false)

let prod    = Config(..defaults, host = "prod.example.com", tls = true)
let staging = Config(..defaults, port = 9090)
```

Arguments are resolved left-to-right — later entries override earlier ones. This means:
- `Config(..defaults, host = "prod")` — spread first, then override specific fields ✓
- `Config(host = "prod", ..defaults)` — spread overwrites the earlier `host`

**Rust equivalent** — translates to Rust's struct update syntax:
```rust
let prod = Config { host: "prod.example.com".to_string(), tls: true, ..defaults.clone() };
```

### Advanced — External-typed top-level constants

A top-level `let` whose initializer is a scalar literal always transpiles to a plain Rust `const`:

```boring
let float32 LEFT_WALL = -450.0
```
```rust
const LEFT_WALL: f32 = -450.0;
```

A top-level `let` whose initializer calls into an external/opaque type — `Color.srgb(...)`, `Vec2.new(...)`, anything that isn't one of this file's own `struct`/`enum` constructors — is promoted the same way *when* the transpiler can be sure the call is a Rust `const fn`. A small hand-verified list (`Duration.from_secs`/`from_millis`/`from_micros`/`from_nanos`, `Vec2`/`Vec3`/`Vec3A`/`Vec4`'s `new`/`splat`, and `bevy_color::Color`'s constructors — `srgb`, `hsl`, `oklch`, etc.) drives this. A call on that list promotes cleanly:

```boring
let PADDLE_COLOR = Color.srgb(0.3, 0.3, 0.7)
```
```rust
const PADDLE_COLOR: Color = Color::srgb(0.3, 0.3, 0.7);
```

A call that **isn't** on that list falls back to a lazily-initialized `static`, since guessing `const` and being wrong is a `cargo build` error (`E0015`) that only surfaces long after `boring build` already reported success:

```rust
static PADDLE_SIZE: std::sync::LazyLock<Point2> = std::sync::LazyLock::new(|| Point2::new(120.0, 20.0));
```

**The trap**: `LazyLock<T>` implements `Deref<Target = T>`, so Rust auto-derefs it for free at a method-call receiver or a `.field` read — `PADDLE_SIZE.x`, `SPAWN_DELAY.as_secs()` work with no changes. It does **not** auto-deref at a struct-literal field value, a by-value function argument, or a return position — those need the exact type `T`, and Rust never inserts a `Deref` coercion for an owned value, only for references. Using the bare identifier there compiles under `boring build` but fails a real `cargo build`:

```rust
commands.spawn(Sprite { color: PADDLE_SIZE, ..Default::default() });
//                              ^^^^^^^^^^^ expected `Point2`, found `LazyLock<Point2>`
```

Reach for the `.pointee` postfix deref at exactly that call site:

```boring
commands.spawn(Sprite(color = PADDLE_SIZE.pointee, _))
```

The most reliable way to sidestep this entirely is to check whether the external constructor you're using is on the hand-verified `const fn` list above (or add it, once verified against the defining crate's own source) — a `const`-promoted value is already the exact type `T` everywhere, so `.pointee` is never needed for it.

**Extending the list from your own project**: rather than patching the compiler, declare your own hand-verified entries in `boring.toml`'s `[external_types]` section — this supplements the built-in list above (and the tuple-struct list used for plain `Type(args)` construction, e.g. bevy's `Mesh2d`/`TextColor`), it never overrides or removes an entry from it:

```toml
[external_types]
tuple_structs = ["MyBevyMarker"]     # Type(args) instead of Type::new(args)
const_fns = ["Vec3::new", "MyExternalType::from_parts"]  # "Type::method" pairs
```

Same rule applies as for the built-in lists: only add an entry once you've verified against the defining crate's source that it's actually a plain tuple struct (no inherent `new()`) or actually a `const fn` — a wrong entry produces invalid Rust that `boring build` won't catch, only `cargo build` will (`E0599`/`E0015`).

Several sibling projects can also share one canonical declarations file instead of each repeating the same entries, via `include`:

```toml
[external_types]
include = ["../shared/external_types.toml"]   # path relative to this boring.toml
```

The included file has its own `[external_types]` section, folded into this project's lists (additive, single-level — a nested `include` inside the included file is not followed). See `boring-bevylib/external_types.toml` in the `boring`-adjacent Bevy-game projects for a real example.

### Advanced — `[external_fns]`: argument-borrow whitelist for external calls

A call into an external (non-Boring) function or method has, by construction, no real Rust signature for the transpiler to consult when emitting its arguments — every argument is emitted by value unless something overrides it. That's a problem for an external signature that takes `&T`/`&mut T` in a position *other than* the receiver: the receiver itself is fine (Rust auto-resolves `&mut self` from an owned place expression at a method-call receiver on its own), but an argument *after* the receiver that needs a reference produces invalid Rust if emitted by value.

The compiler ships a small hand-verified table for exactly this — `std::mem`'s three most common functions:

```boring
var int a = 1
var int b = 2
mem.swap(a, b)              # std::mem::swap(&mut a, &mut b) — both args &mut

var int c = 10
let int old = mem.replace(c, 20)   # std::mem::replace(&mut c, 20) — only the first arg &mut

var int d = 5
let int taken = mem.take(d)        # std::mem::take(&mut d) — its one arg &mut
```

**Extending the list from your own project**: same shape as `[external_types]`/`[derives]` — declare your own hand-verified entries in `boring.toml`'s `[external_fns]` section rather than patching the compiler. This supplements the built-in table; it never overrides or removes an entry from it:

```toml
[external_fns]
"ZipFile::readToEnd" = ["&mut"]                    # method call: "Qualifier::method" = per-arg borrows
"resvg::render" = ["&", "", "&mut"]                # free function: full call-site path, split on the LAST "::"
```

The key's `Qualifier` is either the external type name for an instance-method call (matched against the receiver's Boring-declared type, e.g. `ZipFile entry = ...; entry.readToEnd(buf)`), or a free function's fully-qualified call-site path (`"std::mem::swap"`, `"resvg::render"`) — since a free function's qualifier can itself contain further `::`, the key is always split on its **last** `::`, not its first (unlike `[external_types]`'s `const_fns`, where a type name never contains `::`, so the first-`::` split is safe there instead). The value is one borrow-form entry per argument **after** the receiver (a free function has no receiver to exclude, so every argument counts starting at index 0) — each entry is `"&"`, `"&mut"`, or `""` (by value, the default). A shorter array than the call's actual argument count just leaves the remaining trailing arguments at the by-value default, rather than erroring.

Same rule as every other hand-verified whitelist in this doc: only add an entry once you've checked the defining crate's own signature — a wrong entry produces invalid Rust that `boring build` won't catch, only `cargo build` will (a borrow where none is needed, or a missing one, both surface as a `cargo build` type error).

`[external_fns]` also supports `include = [...]`, same additive/single-level semantics as `[external_types]`/`[derives]`:

```toml
[external_fns]
include = ["../shared/external_fns.toml"]   # path relative to this boring.toml
```

### Advanced — `[external_fields]`: types of fields of external types

The transpiler has no declaration for an external (Rust-side) type's fields, so in `para.level.isRtl()` the receiver `para.level` has an unknown type. When a user `trait` also declares `isRtl`, that method name is then kept verbatim instead of being converted to `is_rtl`. Declare the field's type in `boring.toml`:

```toml
[external_fields]
"Para.level" = "Level"      # "ExternalType.field" = "FieldType"
```

`para.level` now resolves to `Level` (an external type), so the call becomes `para.level.is_rtl()`. A plain `let Level lvl = para.level` has the same effect without any table. No `include` support.

### Advanced — External calls that fill a byte buffer (`read`, `read_exact`, ...)

Passing a **mutable array** to a `std::io::Read`-family method just works — the transpiler lends it out as a mutable borrow instead of moving it:

```boring
use std.net.TcpStream
use std.io.Read

def int fill(mut TcpStream sock, mut [uint8] b) throws:
    let n = try? sock.read(b)            # sock.read(&mut *b)
    guard let n else throw "read failed"
    return n as int

def int fill_local(mut TcpStream sock) throws:
    var mut [uint8] buf = [0 as uint8 for i in 0..<64]
    let n = try? sock.read(buf)          # sock.read(&mut buf)
    guard let n else throw "read failed"
    return n as int
```

The rule is deliberately narrow, because the receiver type is open-ended (`File`, `TcpStream`, `Stdin`, `BufReader<_>`, a decompressor, ...) so it is keyed on the **method name** plus the **argument**, not on a declared receiver type: an array binding passed to one of `read`, `read_exact`, `read_to_end`, `read_at`, `read_exact_at`, `recv`, `recv_from`, `peek`, `peek_from` on an **external** receiver is emitted as `&mut buf` (`&mut *buf` for an array parameter, which already is a `&mut Vec<_>`). A `&mut Vec<u8>` deref-coerces to `&mut [u8]`, and is also what `read_to_end` takes.

The callee changes the array's **contents**, so the binding must be content-mutable: a `mut [T]` parameter, or a `mut`/`var mut` local. A bare `var` (rebindable only) array — parameter or local — is rejected with a Boring error instead of silently granting mutation. Nothing else changes: any other method keeps by-value emission (so `tx.send(buf)` still moves the array), a `let`/plain-parameter array is left to rustc, and a method of that name declared by a Boring `struct`/`trait` is untouched.

Not covered (use `boring.toml`'s `[external_fns]` above, or a Boring wrapper): other external methods that take a buffer by `&mut` under a different name, read-only `&[u8]` parameters (`write_all(&[u8])` — declare `"TcpStream::writeAll" = ["&"]`), and `read_line`/`read_to_string`, whose `&mut String` target has no Boring equivalent (`string` is `Rc<str>`/`Arc<str>`).

**By-value arguments of non-`Clone` std types.** Boring's value semantics normally auto-`.clone()` a non-`Copy` argument passed to a Boring function. For std types that are deliberately not `Clone` (`TcpStream`, `TcpListener`, `UdpSocket`, `File`, `Stdin`/`Stdout`/`Stderr`, `BufReader`/`BufWriter`, `Child*`, `JoinHandle`, `Receiver`, `Mutex`, `RwLock`, ...) the argument is **moved** instead, exactly as in hand-written Rust: use it afterwards and rustc reports a use-after-move — call the type's own `try_clone()` first if you need two handles, or declare the parameter `var TcpStream s` to lend a `&mut` instead. A parameter or non-`mut` receiver of such a type that is only used through `&mut self` methods (`sock.read(..)`) must itself be declared `mut`/`var` (`def f(mut TcpStream sock)`), as Rust requires. The same holds for a `let`/`var` binding whose declared type is one of these and whose value is a field read: `var TcpStream server = pair.0` (with `pair` from `listener.accept()`) is a move of the tuple element, not a `.clone()`; `Clone` types (`Duration`, your own structs) keep cloning. The type may also be left off: a small fixed table of well-known std results lets the compiler type the element itself — `TcpListener.accept()`/`UnixListener.accept()` → `(TcpStream, SocketAddr)`/`(UnixStream, SocketAddr)`, `Command.spawn()` → `Child` (whose `stdin`/`stdout`/`stderr` fields are non-`Clone` too) — followed through `try?` and `guard let` (`let l = try? TcpListener.bind(..)`, `guard let listener = l`, `let p = try? listener.accept()`, `guard let pair = p`, `var server = pair.0`). Anything outside that table (a handle returned by your own function, an `if let` binding, a type behind a chain the table does not know) is untyped, so the read still clones: declare the type (`var TcpStream s = pair.0`) or destructure (`var (s, peer) = pair`). A Boring `struct` that reuses a std name (`struct TcpListener`) is your own type and is never looked up in the table.

### Advanced — `char`s and tuple-item iterators with external crates

Boring has no `char` type: `s.chars()` is a builtin returning `[string]` (one scalar per element) and `ord(ch)` takes such a string. Rust APIs bounded on `char` (`swash::text::analyze<I: IntoIterator + Clone>(chars) where I::Item: Borrow<char>`, `String::from_iter`, ...) would reject that representation, so:

- **`x.chars()` written directly as an argument of an external callee** (an imported free function, an associated function or a method of an external type, without `[external_fns]` metadata) is emitted as the real `(&*x).chars()` iterator, `Item = char`, unchanged. Anywhere else (`let cs = x.chars()`, a Boring function argument) it stays the `[string]` builtin. There is deliberately no `char` literal or `toChar()`: a `char` only ever flows from `str::chars()` into an external API, never into Boring values.
- **Iterating an external call's result.** `for item in analyze(text.chars()):` works (`.into_iter()` is added; the iterator need not be `Clone`-able). Two loop variables over a call to a free function imported with `use` *destructure* the tuple items — `for props, boundary in analyze(text.chars()):` — instead of auto-enumerating as they do over a Boring array. The explicit form `item.0` / `item.1` always works too.

```boring
use swash.text.analyze
use swash.text.cluster.Boundary

for props, boundary in analyze(text.chars()):
    if boundary == Boundary.Mandatory:
        ...
```

Limits: only the direct `x.chars()` argument form is rewritten (not `x.chars().filter(..)`, which is the Boring array builtin), and the tuple-destructuring rule applies to imported free functions only; for an external method returning a tuple iterator use `item.0`/`item.1`.

### Advanced — String literals as external call arguments (known limitation)

A string literal passed **directly** as an argument to a method or function call on an
**external type** (a Rust type defined outside the `.br` file — a hand-written struct, a
third-party crate type, anything Boring never parsed a `struct`/`enum` declaration for)
transpiles as a raw `&'static str`, *not* `string`'s usual `Rc<str>`/`Arc<str>`
representation:

```boring
def bool direct_external_call(Sb3Block blk):
    blk.opcode_is("literal_direct")
```
```rust
fn direct_external_call(blk: Sb3Block) -> bool {
    blk.opcode_is("literal_direct")   // &'static str, NOT Arc::<str>::from(...)
}
```

This compiles fine when the external method's Rust signature takes `&str` (`&'static
str` is a subtype of `&str` — the common case for idiomatic Rust APIs) but fails to
compile (`E0308: expected Arc<str>, found &'static str`) when the signature takes an
owned `Arc<str>`/`Rc<str>` — which does happen, e.g. a hand-written type that stores the
value or hands it to another owned-`Arc<str>` API.

**Why**: the promotion from a bare literal to `Arc::<str>::from("...")` (used e.g. for arguments to a Boring-declared function/method, where the callee's `string`
parameter type is known from its own signature) only happens where the transpiler has an
actual Boring-level parameter type to coerce toward. A call into an external type has, by
definition, no such signature for Boring to consult — there is no way to distinguish "this
external method wants `&str`" from "this external method wants `Arc<str>`" from the `.br`
source alone, so the argument falls back to the same representation as any other bare
expression.

**This is not going to become a safe default to change**: emitting `Arc::<str>::from(...)`
unconditionally for every literal argument to an external call would fix the `Arc<str>`-
parameter case above, but silently break the (more common) `&str`-parameter case — an
owned `Arc<str>`/`Rc<str>` value does not coerce to `&str` at a by-value argument position
(`Deref` coercion only applies through an actual reference, e.g. `&Arc<str>` → `&str`;
there is no reference here to coerce through). Since Boring cannot see the external
signature, it cannot pick the right representation automatically, and defaulting either
way trades one working case for a different broken one.

**Workarounds**, in order of preference:

```boring
# 1. `as string` cast at the call site — the lightest fix, one call, no new function:
blk.opcode_is("literal_direct" as string)

# 2. Route through a Boring-declared function/method with a `string`-typed parameter —
#    useful when the same literal (or several) needs the conversion repeatedly, since the
#    parameter's known `string` type is what drives the coercion, not the cast:
def bool block_opcode_is(Sb3Block blk, string op):
    blk.opcode_is(op)   # `op` is already `Arc<str>` here — this call is fine as-is

block_opcode_is(blk, "operator_add")
```

Either form works today with no compiler changes; a computed/interpolated string
(`"{x}"`) or a value already bound to a `string` variable passed to an external call is
unaffected by this gap — only a *bare literal* used directly as the argument expression
hits it.

### Advanced — derive-trait whitelist (`as Trait:` routed into `#[derive(...)]`)

`struct Foo as Trait1, Trait2:` / `enum Foo as Trait1, Trait2:` normally means trait *conformance*: Boring emits `impl Trait for Foo { ...only the methods Trait requires... }`, expecting the struct/enum body to provide those methods itself.

Some names in that position aren't traits you'd ever implement by hand — they're Rust derive macros (`Debug`, `Clone`, or a third-party one like Bevy's `Component`), which generate their `impl` entirely mechanically and have no method body for Boring code to provide. A name recognized as a derive macro is routed into `#[derive(...)]` instead — merged into the struct/enum's existing derive line (or, for an enum, an additional stacked `#[derive(...)]` line) rather than emitting a broken `impl` block:

```boring
@derive(Component, Debug, Clone)     # still works — explicit, unconditional escape hatch
pub struct Velocity:
    float x
    float y

# once Component is registered (see below), this is equivalent:
pub struct Velocity as Component, Debug, Clone:
    float x
    float y
```

...**almost** equivalent, actually — see the auto-default caveat right below before mechanically converting an existing `@derive(...)` to a header.

Built into the compiler: `Debug`, `Clone`, `Copy`, `PartialEq`, `Eq`, `PartialOrd`, `Ord`, `Hash`, `Default` — zero-Cargo-dependency std traits only. `Serialize`/`Deserialize`/`thiserror::Error` are deliberately **not** on this list even though they're also pure derive macros: they already have their own compiler-tracked auto-dependency injection (serde only when `json()`/`fromJson()` are used; thiserror only via `@error` variant attrs — see the section below), and routing them through this generic whitelist wouldn't wire that up. Keep using `@derive(Serialize, Deserialize)` / rely on `@error` for those.

**Why `@derive(...)` is still worth reaching for, even for whitelisted names: it's what turns off the auto-default.** Every struct/enum with *no* explicit `@derive(...)` attribute at all gets an automatic `Debug`/`Clone`/`PartialEq` (plus `Default` when needed — see this section's own `#[derive(Debug, Clone, PartialEq)]` default earlier in this doc), independently of any header `as Trait:` list. A header only *adds* its whitelisted names on top of that default — it never disables it, because there's nothing about writing `as Trait:` that says "this is now the exhaustive list." Converting `@derive(Component, Debug)` (no `Clone`, no `PartialEq`) to `struct X as Component, Debug:` therefore silently gains `Clone`/`PartialEq` it didn't have before. Usually harmless — but not always: a type that relies on *not* having a method (e.g. a `#[derive(Deref)]` wrapper whose `.clone()` is meant to auto-deref to the wrapped field's own `Clone`, not clone the wrapper itself) breaks the moment the wrapper gains its own `Clone`, since Rust's method resolution always prefers an exact-type match over `Deref`-based lookup.

An **empty `@derive()`** (or bare `@derive` with no arguments) sidesteps this: it still counts as "this struct declared an explicit derive list" (so the auto-default never runs), while a header `as Trait:` list keeps contributing its whitelisted names on top of it — giving an *exact*, non-broadened derive set with header syntax:

```boring
@derive()                              # suppresses the auto-default entirely
pub struct Paddle as Component, Debug:  # header still routes Component/Debug into #[derive(...)]
    pass
```

This transpiles to exactly `#[derive(Component, Debug)]` — no `Clone`, no `PartialEq` snuck in. Reach for this whenever a struct/enum's original, hand-picked `@derive(...)` list was narrower than what the auto-default alone would produce and you still want header syntax for the whitelisted names.

**Extending the list from your own project** — same shape as `[external_types]`:

```toml
[derives]
traits = ["Component", "Resource"]            # Bevy derive macros, for example
include = ["../boring-bevylib/derives.toml"]  # shared declarations, same additive/single-level rules
```

If you add `Serialize`/`Deserialize`/similar here yourself, you're responsible for also declaring the matching `[dependencies]` entry — this mechanism only decides *how to emit* a name, it doesn't manage Cargo dependencies.

**`ext Foo as Trait:` cannot use a derive-macro name.** An `ext` block attaches to a type defined elsewhere — Rust has no way to retroactively add `#[derive(...)]` to an already-declared `struct`/`enum`. Declare the derive on the type's own `struct`/`enum` header (or via `@derive(...)`) instead; `boring build` rejects the `ext` form with an error rather than silently emitting a broken `impl`.

### Advanced — `thiserror` integration

When any enum variant carries an `@error` attribute, the transpiler automatically adds `#[derive(Debug, thiserror::Error)]` to the enum and `thiserror = "1"` to the generated `Cargo.toml`. No `@derive(thiserror::Error)` is needed on the enum itself.

The `@error` message supports thiserror's `{0}`, `{1}` field references and named field syntax.

```boring
enum AppError:
    @error "file not found: {0}"
    NotFound(string)
    @error "permission denied"
    Denied
    @error "io error: {0}"
    Io(string)

riskyOp() throws AppError:
    throw AppError.Denied

def main():
    try:
        riskyOp()
    catch AppError:
        print "caught: {error}"   # error = thiserror's Display output
```

**Rust equivalent**
```rust
#[derive(Debug, thiserror::Error)]
enum AppError {
    #[error("file not found: {0}")]
    NotFound(String),
    #[error("permission denied")]
    Denied,
    #[error("io error: {0}")]
    Io(String),
}
```

> **Catching errors from native Rust functions** — `catch TheirErrorType:` also works for
> errors propagated via `?` from native Rust functions called in a `throws` context. This lets
> you integrate with any third-party Rust library that returns `Result<T, E>` where
> `E: std::error::Error`.

### Advanced — Compatibility with Rust `Result` types

Boring's `throw`/`catch` system wraps errors in `BoringError` at runtime. Rust functions that return `Result<T, E>` (where `E` is not `BoringError`) integrate differently depending on how you consume them:

| Syntax | Works with `throws` | Works with `def Result<T,E>` | Notes |
|---|:---:|:---:|---|
| `try f() else d` | ✓ | ✓ | any mix of inline/block bodies; `error` bound in else |
| `try? f()` | ✓ | ✓ | emits `.ok()` — `Result<T,E>` → `Option<T>`; no `error` binding |
| `try: block else …` | ✓ | ✓ | block try body; same `error` binding rules |
| `try:` … `catch:` (untyped) | ✓ | ✓ | statement; `error` bound as string via `to_string()` |
| `try:` … `catch String e:` (typed) | ✓ | ✗ | typed `catch` dispatches via `BoringError` downcast — does not match errors from `def Result<T,E>` functions |
| `if let Ok(v) = f():` | — | ✓ | idiomatic pattern for `def Result<T,E>` |
| `if let Err(e) = f():` | — | ✓ | idiomatic pattern for `def Result<T,E>` |

**Rule of thumb:** use `throw`/`catch` for Boring-defined error logic; use `if let Ok`/`Err` or `try?` for functions that return `Result<T, E>` directly.

### Advanced — Variadic parameters

The last parameter can collect remaining arguments with `...`:

```boring
int sum(int values...):
    var total = 0
    for v in values:
        total = total + v
    total

sum(1, 2, 3, 4, 5)    # 15
```

**Rust equivalent**
```rust
fn sum(values: Vec<isize>) -> isize {
    values.iter().sum()
}
sum(vec![1, 2, 3, 4, 5]);
```

### Advanced — Error handling internals

This section describes the generated Rust representation for Boring's `throw`/`catch` system.

#### Propagation — `BoringError` and `?`

Every `throws` function returns `Result<T, Box<dyn std::error::Error>>`. String-literal throws are wrapped in `BoringError::Str` (zero allocation); interpolated-string throws use `BoringError::String`. The Boring compiler inserts `?` automatically on every call to a `throws` function from inside another `throws` function, so errors propagate up the call stack without explicit forwarding:

```rust
fn parse_int(s: Arc<str>) -> Result<isize, Box<dyn std::error::Error>> {
    if !(s.len() as isize > 0) {
        return Err(Box::new(BoringError::Str("empty string")));
    }
    let Some(n) = s.trim().parse::<isize>().ok() else {
        return Err(Box::new(BoringError::String(Arc::<str>::from(format!("not a number: {}", s)))));
    };
    Ok(n)
}

fn double_parse(s: Arc<str>) -> Result<isize, Box<dyn std::error::Error>> {
    Ok(parse_int(s.clone())? * 2)   // ? inserted by the compiler
}

fn process(s: Arc<str>) -> Result<Arc<str>, Box<dyn std::error::Error>> {
    let n = double_parse(s.clone())?;
    Ok(Arc::<str>::from(format!("result: {}", n)))
}
```

#### Typed errors — `BoringError::Other` and `TypeId`

When a function declares `throws CalcError`, typed errors are wrapped in `BoringError::Other` with a `TypeId` so `catch CalcError:` can dispatch correctly at the catch site. The return type remains `Result<T, Box<dyn Error>>` in both typed and untyped cases.

```rust
fn checked_divide(a: isize, b: isize) -> Result<isize, Box<dyn std::error::Error>> {
    if !(b != 0) {
        return Err(Box::new(BoringError::Other(
            std::any::TypeId::of::<CalcError>(),
            Box::new(CalcError::DivByZero),
        )));
    }
    if !((a / b) < 1000000) {
        return Err(Box::new(BoringError::Other(
            std::any::TypeId::of::<CalcError>(),
            Box::new(CalcError::Overflow),
        )));
    }
    Ok(a / b)
}

let r1 = checked_divide(10, 2).unwrap_or_else(|_| -1);   // 5
let r2 = checked_divide(10, 0).unwrap_or_else(|_| -1);   // -1
```

The `TypeId` uniquely identifies `CalcError` at the catch site regardless of module — two types with the same name in different modules are never confused.

| | Untyped `throws` | Typed `throws CalcError` |
|---|---|---|
| Return type | `Result<T, Box<dyn Error>>` | `Result<T, Box<dyn Error>>` |
| Throw wrapping | `BoringError::Str` / `BoringError::String` | `BoringError::Other(TypeId::of::<CalcError>(), …)` |
| `catch:` (untyped) | ✓ catches everything | ✓ catches unmatched errors |
| `catch CalcError:` | ✗ | ✓ dispatches via `TypeId` |
| `try … else` | ✓ | ✓ |
| Propagate with `?` | ✓ | ✓ (unwrapped at the catching `try:` block) |

#### Enum error types are always typed, even from untyped `throws`

`BoringError::Other` routing (previous section) is **not** limited to functions that declare `throws EnumName:` themselves. Any user-defined enum that is the direct target of a `throw` *anywhere* in the program — even from a plain untyped `throws:` function — is automatically registered as a typed error type, and gets the same `Display`/`Error` impls and `BoringError::Other(TypeId, …)` wrapping as if every one of its throw sites had declared `throws EnumName:` explicitly:

```boring
enum StopSignal:
    Stop

def exec(int n) throws:            # untyped — no `throws StopSignal:` here
    if n > 0:
        throw StopSignal.Stop

try:
    exec(1)
catch StopSignal.Stop:             # still dispatches correctly via TypeId
    print "stopped"
```

This matters because, without it, `throw StopSignal.Stop` from an untyped `throws:` function would stringify the value via `Display` into `BoringError::String` — discarding which variant it was — and `catch StopSignal.Stop:` anywhere else in the program could never downcast back out of it. That failure mode used to be silent at the Boring level: the generated Rust either failed to compile with a plain "`StopSignal` doesn't implement `Display`" (if the enum had no `Display` impl of its own), or, once a hand-written `as string:` papered over that, compiled cleanly and only failed at runtime — the `catch` clause never fired, and the error surfaced instead as an unhandled-error panic. Registering *any* thrown enum as typed, independent of which function's `throws` clause mentions it, closes this gap: there is no untyped/typed distinction left for enums to fall into by accident. (Discovered implementing scratch-boring's `control_stop`, where the fix originally required declaring `throws StopSignal:` explicitly, before this guarantee existed at the compiler level.)

One consequence: a hand-written `as string:` on an enum that is ever thrown now always conflicts with the auto-generated `Display` impl (`E0119`, duplicate `impl Display`) — the same trade-off `throws EnumName:` already made before this fix. Remove the `as string:`; the auto-generated `Display` (delegating to `Debug`) covers the same need.

#### Fixed-width scalar throws — `BoringError::Scalar`

`int8`..`int128`, `uint8`..`uint128`, `float32`, and `float64` route through their own `BoringError::Scalar(ScalarKind, u128)` variant, not `BoringError::Other`. The compiler already knows, statically, that a thrown value here is exactly one of twelve small `Copy` kinds — `Other`'s `TypeId` + heap-allocated `Box<dyn Any>` machinery exists for arbitrary user-defined enums/structs the compiler *can't* enumerate in advance, and paying that cost for a plain `i8` or `f32` would be pure overhead.

```boring
def risky(bool asFloat) throws:
    if asFloat:
        let float32 f = 3.5
        throw f
    let int8 x = 5
    throw x
```

```rust
fn risky(as_float: bool) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if as_float {
        let f: f32 = 3.5;
        return Err(Box::new(BoringError::scalar_f32(f)));
    }
    let x: i8 = 5;
    return Err(Box::new(BoringError::scalar_i8(x)));
}
```

`catch Int8:` / `catch Float32:` each compile to a guard on the `ScalarKind` tag, binding `error` as the real native type (`i8`, `f32`, …) reconstructed from the shared `u128` payload — not a stringified `Arc<str>` the way the untyped `Int`/`Float`/`Bool` fast paths do:

```rust
BoringError::Scalar(ScalarKind::Int8, __bits) => { let error: i8 = __bits as i128 as i8; /* body */ }
BoringError::Scalar(ScalarKind::Float32, __bits) => { let error: f32 = f32::from_bits(__bits as u32); /* body */ }
```

`Other` still exists, unchanged, for exactly what only it can do — genuine user-defined `throws ErrorType` enums/structs.

#### Qualified error type paths

The error type in a `throws` clause can be a **module-qualified path** using dot notation — the dot separator is translated to `::` in Rust:

```boring
string read_file(string path) throws io.Error:
    guard path != "" else throw io.Error.NotFound
    "content of {path}"
```

```rust
fn read_file(path: Arc<str>) -> Result<Arc<str>, io::Error> { ... }
```

Any depth of qualification is supported: `throws a.b.c.Error` → `a::b::c::Error`.

---

### Advanced — Macros

Boring supports calling Rust macros directly with `!`:

```boring
eprintln!("debug: value = {}", 42)   # stderr — no Boring built-in for this
assert!(2 + 2 == 4)
assert_eq!(add(2, 3), 5)
let msg = format!("{} + {} = {}", 1, 2, add(1, 2))
```

All three call forms are supported:

```boring
name!(args)    # parentheses
name![args]    # brackets
name!{args}    # braces
```

**Rust equivalent** — passed through verbatim:
```rust
println!("value = {}", 42);
assert!(2 + 2 == 4);
assert_eq!(add(2, 3), 5);
let msg = format!("{} + {} = {}", 1, 2, add(1, 2));
```

---

### Advanced — Qualifier parameters in depth

The short version is in "Qualifier parameters" (Generics): declare `<'elem>`, pass `Board<elem'actor>`, let the construction infer it. This section holds the rules behind it: bounds, defaults, chains, passing a parameter on, functions, enums, targets and what was rejected.

**Declaration**

| Form | `elem` ranges over |
|---|---|
| `struct Board<'elem>` | every qualifier a bare `T` may take: `'inline`, `'owned`, `'shared`, `'actor`, `'guard` |
| `struct Board<'elem as 'new>` | the indirection set of `T'new`: `'owned`, `'shared`, `'actor`, `'guard` |
| `struct Board<'elem as 'inline\|owned>` | the listed qualifiers (`'one` = `inline\|owned`, `'many` = `shared\|actor\|guard` work too) |
| `struct Cache<T, 'q as 'new>` | mixes with type (`T`), const (`uint N`) and lifetime (`&a`) parameters |
| `struct Board<'elem = 'inline>` | the full set, with a default (see "Default value") |
| `struct Cache<'q as 'inline\|owned = 'inline>` | the listed qualifiers, with a default that belongs to them |
| `struct Watched<'q as 'actor\|'actor'observed>` | members may be chains (see "Chained qualifiers") |

A qualifier argument outside the bound is an error, and so is a default outside it, and so is a label that is a qualifier word (`'actor`) or that equals a type parameter's name. `mut` stays on the element (`[mut Point'elem]`), it is not part of the parameter. Inside the declaration `'elem` is accepted wherever a written qualifier is (`T'elem`, `[T'elem]`, `{K = mut V'elem}`, `T'elem?`); not as a chained qualifier (`T'elem'observed`), and not in a struct that does not declare it. The `<...>` list of a declaration may span several lines (struct, enum, `ext`, function, method): every tick in it is a qualifier tick, so `struct Pair<` / `    'a as 'actor|guard,` / `    'b` / `>:` reads as expected.

**Use.** A use names its arguments with `<...>`, or leaves them to the construction when it determines them (see "Inference at construction"), or to the parameter's default (see "Default value"). The argument is one qualifier (`'inline`, `'owned`, `'shared`, `'actor` or `'guard`, optionally chained, see "Chained qualifiers"), written glued to the label, and a qualifier parameter has no positional form:

```boring
mut a = Board<elem'actor>()                     # constructor
let Board<elem'actor> a = Board()               # binding: the constructor on the right takes the declared instance
def int fill(var Board<elem'actor> b): ...      # parameter, return type, field, ...
let c = Cache<T = int, q'shared>(1)             # next to a labelled type argument
```

- A bare construction (`Board()`, `Board(cells = [a, b])`, `Slot.Full(p)`) needs no `<...>` when the construction determines every parameter, see "Inference at construction" below. Otherwise, and when no default applies, it is an error: ``cannot infer qualifier parameter `elem` of `Board`, write `Board<elem'...>```. A bare *type* (`let Board b`) is that error too, unless every parameter of `Board` has a default.
- `Board<elem'actor>` in a function signature just names a concrete type. It says how `Board` stores its elements *internally* and imposes nothing on the function, which stays an ordinary, non-generic function (and is unrelated to the qualifier of the parameter itself: `Board<elem'actor>'shared b`, `mut Board<elem'actor> b`, ... are inferred as for any struct). A function that wants to stay generic over the element qualifier is not part of this version.
- `Container<T'actor>` keeps its ordinary meaning (type argument `T`, qualified `'actor`) unless `Container` declares a qualifier parameter named `T`, in which case it is that parameter's argument. A declaration cannot have a type parameter and a qualifier parameter of the same name, so the reading is never ambiguous.

**Inference at construction.** Like the constructor of a generic type in other languages, `<...>` is only written when the construction does not determine the parameter. The evidence, in order (two pieces of evidence that disagree are an error, never a guess):

1. explicit arguments, `Board<elem'actor>(...)`: used as written;
2. the expected type: `let Board<elem'actor> b = Board()`, a field default, a function/constructor parameter, an argument of a method call whose receiver has a written type (`h.put(Board())` reads the parameter of `put`; an unknown receiver proves nothing), a return type or the tail expression of a function (a `return` inside a nested function is read against that function's own type), or the left side of an assignment, whose type is written as a known `Board<...>`;
3. the *written* qualifier of the arguments that feed a `T'elem` slot (`T'elem`, `[mut T'elem]`, `{K = mut V'elem}`, in a field, an `init` or an enum variant payload): a binding, parameter or field declared `Point'actor`, directly or as the elements of an array/dict/set literal;
4. nothing determines it: the error above.

```boring
let Point'actor a = Point(1)
let Point'actor b = Point(2)
let board = Board(cells = [a, b])               # Board<elem'actor>
mut Board<elem'inline> empty = Board()          # from the expected type
let s = Slot.Full(q)                            # q declared Point'inline: Slot<elem'inline>
```

Only a qualifier that is *written* counts: `let p = Point(1)` (its qualifier is itself inferred) and a fresh literal (`Board(cells = [Point(1)])`) give no evidence, so those constructions still need `<...>` or an expected type. There is no inference from how the value is used afterwards (`let b = Board()` followed by `b.add(actorPoint)` stays an error). The result is exactly the explicit instance: `Board(cells = [a, b])` and `Board<elem'actor>(cells = [a, b])` are the same `Board_actor`. Evidence outside the declared bound is a bound error, and a conflict (`[a, b]` with `a'actor` and `b'inline`, or an expected `Board<elem'actor>` with an `'inline` argument) reports both sources: ``conflicting qualifiers for `elem` of `Board`: `'actor` (declared on `a`) and `'inline` (declared on `b`); write `Board<elem'...>` to choose``. A declaration that mixes unlinked type and qualifier parameters (`Cache<T, 'q>`) is only resolved through an expected type that names all of its arguments (a plain `<T>`, see "A type argument carries its qualifier", infers it from a variable written with a qualifier): the specialiser has no type-argument inference (it specialises explicit `<...>` sites only, and the type of an argument expression is not known at that stage), so `Cache(5)` cannot tell `T`, which is also why its qualifier evidence is not used; a function receiving `Board<elem'actor>` is not affected by how its argument was inferred.

**Default value.** A qualifier parameter may declare a default after its optional bound, `= 'qualifier`:

```boring
struct Board<'elem = 'inline>:                       # no bound: the full set, default 'inline
    var [mut Point'elem] cells = []

struct Cache<'elem as 'inline|owned = 'inline>:      # bound, then default

mut a = Board()                                      # Board<elem'inline>
mut Board b = Board()                                # bare type: the same instance
let Point'actor p = Point(1)
mut c = Board(cells = [p])                           # evidence wins: Board<elem'actor>
mut Board<elem'actor> d = Board()                    # so does an explicit argument or expected type
```

The default is a declared, explicit choice, so it is not a guess: it is the **last** step of the evidence order, after explicit arguments, the expected type and the written qualifier of the arguments, and before the "cannot infer" error. It never overrides evidence and never takes part in a conflict (`Board(cells = [actorPoint])` is `Board_actor` even though the default is `'inline`), and evidence outside the bound stays an error (the default does not rescue it). A default must belong to the bound. A parameter may be defaulted independently of the others, and a defaulted one may be followed by one without a default (all arguments are labelled). A bare `Board`, as a construction or in a type position (field, parameter, return type, `let`), is valid when **every** parameter has a default, and means the default instance: the same specialisation, with the same name (`Board_inline`), as the explicit `Board<elem'inline>`. Two caveats: a bare *type* annotation is the default instance, so `let Board b = Board(cells = [actorPoint])` is a type mismatch (write `Board<elem'actor>`, or drop the annotation), and a bare `Board` inside `Board`'s own declaration is the default instance too, not "myself".

**Chained qualifiers.** An argument, a bound member and a default are *chains*: a base qualifier optionally followed by one composable suffix (`'observed`, `'weak`; `'actor'task` and `'guard'task` are bases), exactly the chains valid on a type:

```boring
mut a = Board<elem'actor'observed>()
struct Watched<'q as 'actor|'actor'observed|'inline'observed = 'actor'observed>:
    mut Point'q pt = Point()
```

The validity rules are those of the same chain written on a type: `'shared'observed` is an error (a bound or default that spells it is rejected at the declaration, an argument at the use), `'weak` needs `'shared`/`'actor`/`'guard`. **Membership in the bound is by whole chain**: `as 'actor` does not admit `'actor'observed`, write `as 'actor|'actor'observed` (there is no wildcard). A use site substitutes the whole chain, `Point'elem` becomes `Point'actor'observed`, and the instance name joins the chain with `_` so it cannot collide with a plain qualifier instance: `Board_actor_observed`. The written qualifier of an argument that is itself a chain (`Point'actor'observed p`) is evidence as a whole chain. A chain is not accepted for the parameter use (`T'elem'observed`; to add a suffix when *passing* the parameter on, see below). The interpreter has no `'observed`, so `boring run` erases the chain like any qualifier; the runtime support of `'observed` in the generated Rust is emitted when an instance with an `'observed` chain exists, even if only a `use`d file spells it. An `'observed` element inside an enum variant payload is not supported by `'observed` itself yet.

**Passing the parameter to an enclosing struct.** A struct that holds a qualifier-generic struct can hand its own parameter on, written explicitly: `elem'cells` inside a declaration of `'cells` reads "my `cells` is `Board`'s `elem`". The two names are independent.

```boring
struct Board<'elem = 'inline>:
    var [mut Point'elem] cells = []

struct Game<'cells = 'inline>:
    var mut Board<elem'cells> board = Board<elem'cells>()   # Game's 'cells is Board's 'elem
    var int turn = 0

let Game<cells'actor> g = Game()        # Game_actor holds Board_actor holds Point'actor
let Game g2 = Game()                    # Game_inline / Board_inline (the defaults)
let Board<elem'actor> b = Board()
let g3 = Game(board = b)                # cells = actor, read off the written qualifier of b
```

- **Always explicit.** A `Board` or `Board()` written with no argument in a field of `Game` takes **`Board`'s own default**, never `Game`'s parameter; there is no implicit propagation and no invisible generic. A field typed `Board<elem'cells>` whose value is a bare `Board()` is an error (```Board` here takes its own default for `elem`, not `cells` of the enclosing declaration; write `Board<elem'cells>` to pass it on``).
- **Cascade.** A specialised enclosing declaration specialises what it holds, through struct fields, `init`s, method signatures and bodies, enum payloads and `ext` blocks, chains included: `Game<cells'actor'observed>` holds `Board<elem'actor'observed>` (`Game_actor_observed`, `Board_actor_observed`). A struct that holds itself (`Node<q'q>?`) or two structs that hold each other resolve without instantiating forever: instances are tracked by `(declaration, chain)`, a pair already seen is not specialised again.
- **A concrete value freezes the instance.** `var Board<elem'actor> b` in a struct fixes `Board_actor`; that struct needs no parameter of its own.
- **The names are checked at the declaration.** The passed name must be a parameter of the enclosing struct, enum or `ext` (``unknown qualifier parameter `cells` ``, with the position), and the enclosing **bound must fit inside the receiving one**: `struct G<'c>` (full bound) cannot pass `c` to `Cell<'q as 'new>`, `'c as 'actor|'inline` can pass it only to a parameter whose bound contains both `actor` and `inline`. A default applies to a parameter only when it is not passed on.
- **Inference extends.** `Game(board = b)` takes `cells` from the written qualifier of `b` (a `Board<elem'actor>` binding, parameter or field, or an explicit `Board<elem'actor>()`), with the usual conflict rule; a construction under an expected `Game<cells'actor>` makes its `board` argument a `Board<elem'actor>`.
- **A suffix added on the way.** `Held<q'c'observed>` inside `struct Holder<'c as 'actor|'guard>` passes the value of `c` followed by `'observed`: `Holder<c'actor>` holds `Held<q'actor'observed>`. The chain rules are unchanged (`'shared'observed` and two suffixes are errors) and are checked for **every member of the enclosing bound** at the declaration, with membership of each resulting chain in the receiving bound, so `struct Bad<'c>` (which allows `'shared`) cannot add `'observed`: narrow it, ``'c as 'actor|'guard``. A suffix can therefore never accumulate along a cycle (`grow<q'q'observed>` in `grow` is the same error).
- **Not covered**: a qualifier-generic trait. A plain function takes the concrete instance (`def f(Game<cells'actor> g)`); one that should stay generic over the qualifier declares its own parameter, see the next section.

**Functions and methods generic over a qualifier.** A function or a method can declare a qualifier parameter of its own, so that it works for any instance of a qualifier-generic struct instead of one `Board<elem'actor>`. The parameter is **visible in the signature**: it is declared with `<'q>` (bound and default as on a struct), or introduced by its first occurrence in the signature.

```boring
int count<'q>(Board<elem'q> b):                  # declared
    b.cells.len()

int count2(Board<elem'q> b):                     # introduced by its use: no `<'q>` written
    count(b)                                     # passed on, inferred

def add<'q as 'inline|owned = 'inline>(mut Board<elem'q> b, Point'q p):   # bound, then default
    b.cells.push(p)

struct Game<'cells = 'inline>:
    var mut Board<elem'cells> board = Board<elem'cells>()
    var int turns = 0

    def merge<'q>(Board<elem'q> other):          # the method's own parameter, distinct from 'cells
        turns += count(other)

let Board<elem'actor> a = Board()
count(a)                                         # q = actor, read off the written qualifier of a
count<q'owned>(Board<elem'owned>())              # explicit
```

- **One specialised, non-generic copy per instance**, named like a type instance with the chain joined by `_`: `count_actor`, `count_owned`, `count_actor_observed`. There is no generic Rust function (no Rust generic over "plain or locked"), so each call is resolved at compile time.
- **Declaration is optional, and only in a signature.** A qualifier identifier that appears in the parameters or the return type without being declared, and is not one of the qualifier words (`'shared`, `'actor`, `'guard`, `'inline`, `'owned`, `'new`, `'weak`, `'task`, `'observed`, `'static`, `'atomic`, the GPU and kernel qualifiers, the groups...), is introduced by its first occurrence. A declaration with `<'q ...>` is **required as soon as the parameter needs a bound or a default**. The omission does not extend to a struct, enum, `ext` or trait (there the `<'cells>` is part of the type's contract: `var Board<elem'q> b` in a struct is ``unknown qualifier parameter `q` ``), nor to the body (a `'q` the signature does not introduce is an error). A parameter named like one of the enclosing struct's is an error for a method (`'cells` is the struct's). A parameter introduced implicitly that is written **once** in the whole function, signature and body, relates to nothing and is most likely a typo for another name: a warning (``qualifier parameter `q` is never related to another use``), never an error; declare it with `<'q>` to silence it.
- **The bound is checked at the declaration.** `<'q as 'inline|owned = 'inline>` follows the struct rules: the default must belong to the bound, and a parameter passed on (`Board<elem'q>`) must have a bound that fits inside the receiving one (``the bound of `q` ... is not within the bound of `elem` in `Board` ``). A call whose evidence leaves the bound is an error naming the source of the evidence.
- **Calls infer the parameter from written qualifiers only**, in the order of "Inference at construction": explicit arguments (`count<q'owned>(..)`), the expected type against the return type (`let Board<elem'actor> b = fresh()`), the *written* qualifier of the arguments that feed a `T'q` or `Board<elem'q>` slot, then the declared default. Two pieces of evidence that disagree are a conflict (both are named, `write add<q'...> to choose`), a piece outside the bound is a bound error, and when nothing determines the parameter the call reports ``cannot infer qualifier parameter `q` of `count`, write `count<q'...>` ``. A binding whose qualifier is itself inferred, a fresh construction or a bare `Board` is no evidence: there is no inference by usage. A function that also declares unlinked type parameters (`def f<T, 'q>(..)`) is called with its generic arguments written out (`f<T = int, q'actor>(1, b)`), type arguments are not inferred; a plain `<T>` whose argument is a variable written with a qualifier infers it (see "A type argument carries its qualifier").
- **The parameter is passed on.** Inside the body `Board<elem'q>` names the same parameter (locals, constructions: `Board<elem'q>()`), and a call to another qualifier-generic function either names it, `g<q'q>(b)`, or lets it be inferred from an argument written `Board<elem'q>`. The specialisation cascades through bodies: `count2_actor` calls `count_actor`, and a function that calls itself with its own parameter (polymorphic recursion) or two functions calling each other resolve to the instances reachable from the calls actually written. The set is finite by construction: an argument is a written chain or a parameter passed on whole, never built from another one (`q'q'observed` is rejected), so no instance can grow.
- **Methods: one instance per method instance, only for the calls that exist.** A method (of a struct, an enum or an `ext` block, generic or not) may declare its own parameter next to the ones of its type. `g.merge(o)` and `g.merge(a)` with `o` and `a` of two different instances create `merge_owned` and `merge_actor`, nothing else; they are attached to every instance of the type that exists (`Game_actor`, and `Game_inline` if the program also builds it). The method's receiver is read from its written type (`self` inside the type itself); a call whose receiver type is not written and whose name is shared with another method must name the parameter: ``write `merge<q'...>` ``. A trait method cannot declare a qualifier parameter (qualifier-generic traits are not covered).
- **Cross-file.** A function declared in a `use`d file or a `[deps]` project is specialised for the instances every file asks for, emitted once by the file that declares it.
- **Known limits.** A string interpolation is parsed on its own, without the declarations of the file: an explicit `count<q'owned>(..)` or a `Board<elem'owned>()` written *inside* `"{...}"` is not resolved, bind it to a name first. An error found while inferring a call inside an interpolation is reported at the start of the string.
- **Targets.** `boring run` ignores qualifiers (same diagnostics, same output); `boring build` specialises; the GPU host emitters share the general emission; `--linux` accepts a declaration whose bound is `'inline|owned` and rejects any other, with or without a call (see "Targets" below).

**Enums and `ext` blocks.** `enum Slot<'elem as 'new>: Full(Point'elem)` is specialised the same way (`Slot_inline`). `ext Board<'elem>:` adds its methods to **every** instance; `ext Board<elem'actor>:` only to that instance (it is dropped if the program never uses it). A bare constructor takes its instance from the same evidence as a struct: `Slot.Full(p)` from the written qualifier of `p`, an expected type (`let Slot<elem'inline> s = Slot.Full(Point(1))`, a parameter, a field), or the declared default (`Slot.Empty` of `enum Slot<'elem = 'inline>`). A pattern is read the same way: `Slot.Full(p):` follows the written type of the match subject (a declared name, or a call of a function that declares its return type), or the instance of the subject the compiler resolved for it; `Slot<elem'inline>.Full(p):` names the instance itself (checked against the bound and the subject's written type) and takes concrete arguments only. The unqualified `Full(p):` keeps working.

**What is checked, and when.** Everything about the *arguments* (unknown label, argument given twice, outside the bound, positional use, bare use, name clashes) is reported while parsing, with a position, so `boring run` and `boring build` give the same diagnostic. The *body* of a qualifier-generic declaration is checked once, unspecialised, where `'elem` is unresolved: checks that depend on the element qualifier are left to rustc for the specialised copy. In particular the "cannot store the `mut` parameter" diagnostic (a lent `mut` parameter pushed into a member) is not raised inside such a declaration, and the `'actor` promotion of such a parameter is not applied to the copies. Declare the parameter `Point'elem p` instead of `mut Point p`, as above: it then follows the instance.

**Targets.** (Defaults and chains change nothing here.) `boring run` ignores qualifiers, so it runs the unspecialised program; `boring build` (standard, single-threaded, managed) specialises, across files too (`[deps]` and `use`d files; one `Board_actor` is emitted by the file that declares `Board`, however many files ask for it). The GPU host emitters (`--target metal|cuda|rocm|wgpu`) reuse the general emission and get the same specialised copies. `--linux` (the `no_std` emitter, which has no lock-aware element access) accepts a qualifier parameter whose **whole bound is kernel-safe**, `'inline` and `'owned` (`struct Board<'elem as 'inline|owned>`), and specialises it before emission (`Board_inline`, `Board_owned`, `count_owned`, ...); a bound that also allows `'actor`, `'guard`, `'shared` or a chain is rejected, naming them (``qualifier parameters whose bound allows 'actor, ... are not supported on the Rust-for-Linux Linux target``): narrow it with `as 'inline|owned`.

**Considered and not built.**
- **Invisible parameters** (a struct with a field whose qualifier inference leaves open would be implicitly generic over it, like an elided Rust lifetime). Rejected: *contagion* (a `def f(MonPoint m)` would need the hidden parameter too, contradicting "a `Board<elem'actor>` imposes nothing on the function that receives it"), *instance explosion* (one instance per field is N^k copies, and recursive structs need a fixed point), *whole-program inference* (the choice at each construction would depend on how the value is used far away), and a *hidden representation* (editing a distant function body would change the instance built, with nothing visible). If it is ever built: one parameter per struct, never per field, and no contagion. Until then an explicit `Board<elem'actor>` is the only selection mechanism.
- **Inference from usage** (`let b = Board()` followed by `b.add(actorPoint)`): only a *written* qualifier is evidence, see "Inference at construction". The inferred instance cannot be displayed on request either (`--explain-inference` was designed, not built).
- **Type-argument inference for a mixed `Cache<T, 'q>`** (the unlinked long form; a plain `<T>` takes a qualified argument instead, see "A type argument carries its qualifier"): the monomorphizer specialises explicit turbofish sites only (every other generic use stays on the generic-Rust path, where rustc infers `T`), and a qualifier-generic declaration has no such fallback. Inferring `T` would need expression typing (literals, calls, fields, coercions), a second mechanism rather than an extension of the first. An expected type naming every argument (`let Cache<T = int, q'shared> c = Cache(1)`) resolves it.
- **A chain on the use** (`T'elem'observed`): the suffix is added when the parameter is passed on, see "A suffix added on the way".

**Rust equivalent**: two plain structs, `struct Board_actor { cells: Vec<Arc<Mutex<Point>>> }` and `struct Board_inline { cells: Vec<Point> }`, plus their `impl` blocks. A `boring run` of a program that relies on the copy semantics of `'inline` (`let q = b.cells[0]; q.x = 9`) sees an alias, as it does for every `'inline` today.

**A type argument carries its qualifier, in depth.** The example and the three main rules are in "Qualifier parameters" (Generics); the details:

- **Inference.** A bare construction or call of a generic struct or function infers `T` from a variable whose type is *written* with a qualifier (`let Counter'actor c`), and only then: any other call stays on the ordinary generic path (rustc infers it), and an argument whose qualifier is not written gives no evidence. Every type parameter must be determined this way, otherwise the call is left generic.
- **A qualifier written on a slot is a constraint.** `def show<T>(T'owned a)` and, for an untyped parameter, `def show(a'owned)` refuse an argument written with another qualifier, naming both (``the parameter `a'owned` of `show` expects that qualifier, but this argument is written `'actor` ``). An argument whose qualifier is not written is not refused. The qualifier compared is the one written directly on the base type (`Counter'actor'weak` is `'actor`).
- **One parameter, one qualifier.** Because `T` carries its qualifier, a slot `T'inline` next to a slot `T` cannot hold a `T` given as `Counter'actor`. A declaration that needs a field to follow a qualifier while another stays fixed declares the qualifier parameter separately: `struct Entry<T, 'q>` with `let T'q res` and `let T'inline fallback`, instantiated `Entry<T = Counter, q'actor>`. Its type argument is not inferred (see above): an expected type naming every argument resolves it.
- **Specialisation** is per concrete type argument, qualifier included: `Entry_Counter_actor`, `Entry_Counter_owned`, like any generic instance. Under `boring run` qualifiers are ignored, so the same program runs unspecialised.
- **Why not a hidden parameter.** An untyped field (`struct Response: payload`) stays a type parameter only, its qualifier following the inference for bare fields; it does not get an invisible qualifier parameter (see "Considered and not built" above: contagion, instance explosion). A qualifier travels with the type it was written on.

### Advanced — Explicit type arguments in depth

The short version is in "Explicit type arguments (turbofish)" (Generics).

Resolution here is deliberately **name-only** — the receiver's own resolved type is never tracked. A method call site is specialized only when its bare method name (`describe` in the example of "Explicit type arguments (turbofish)") is unique among every generic method reachable from the whole file graph; if two or more declarations anywhere declare a method with the same name and its own type parameter, the call site is left as ordinary generic Rust (`obj.method::<T>(args)`) instead — a safe, silent fallback, not an error.

This same name-uniqueness rule covers a method's declaring item regardless of whether it's a `struct`, an `ext` block, or an `enum` — a method with its own type parameter declared inside an `ext TypeName:` block, or directly on an `enum`, is specialized exactly like a struct method:

```boring
struct Wrapper:
    var int value = 0

ext Wrapper:
    def U convert<U>(U x):
        x

mut w = Wrapper(5)
print w.convert<int>(42)   # → w.convert_int(42)

enum Shape:
    Circle(float radius)

    def U convert2<U>(U x):
        x

let s = Shape.Circle(1.0)
print s.convert2<int>(42)  # → s.convert2_int(42)
```

The ambiguity check spans all three kinds together: a struct's own-generic `convert<T>` and an unrelated `ext` block's own-generic `convert<T>` sharing the same bare name anywhere in the reachable file graph makes `convert` ambiguous, and every call site naming it — on either type — falls back to ordinary generic Rust, exactly as if two structs had collided.

**Optional chaining** — `obj?.method<T>(...)` — is also supported, with the same name-uniqueness restriction and the same silent-fallback behavior on an ambiguous method name:

```boring
struct OConverter:
    var int value = 0

    def T2 convert<T2>(T2 x):
        x

let OConverter'owned? c = OConverter(5)
print c?.convert<int>(42)   # → c.clone().map(|mut __v| __v.convert_int(42))
```

The short-circuit (nil-propagating) semantics of `?.` are preserved exactly — only the method name resolved by the turbofish gets swapped for its specialized clone.

**`mut` type arguments.** `Container<mut Point>` for `struct Container<T>: T item` works for an explicit, fully concrete call (`Container<mut Point>(...)`): `c.item.move_to(...)` is checked with the field typed `mut Point`. Propagating a `mut` type argument into the field's permission check is not implemented for the *inferred* generic path (no turbofish), see [Mutable fields](#mutable-fields).

### Advanced — Lifetime and bound arguments at use sites

When *calling* a generic function or annotating a variable, you can supply type arguments that include bare lifetimes and trait bounds for documentation purposes:

```boring
# Definition — constraint is declared here
copy_items<T as Clone>(Container<T> src, Container<T> dst):
    for item in src.items:
        print "copying: {item}"

# Use site — just pass the concrete type, no constraint needed
copy_items<int>(src, dst)

# Variable declaration with lifetime in type argument
var Container<&a, string> buf = Container(items = ["x", "y"])
```

**Rules:**
- `&a` in a type argument position becomes `'a` in the emitted Rust.
- Constraints (`as Bound`) belong only on the **definition** — never repeat them at call sites.

**Rust equivalent**
```rust
copy_items::<isize>(src, dst);           // bound already on fn, not repeated at call site
let buf: Container<'a, Arc<str>>;   // lifetime preserved
```

### Advanced — Reading the inferred headers

`boring check --show-types file.br` prints the signature each untyped parameter or field turned into, one line per declaration, so that a header nobody wrote can still be read:

```
def describe<y>(y) where y: Display
def keep<x>(x) -> x
struct Request<url, retries>
    url
    retries
```

After the declarations, `uses:` lists each construction of such a struct with the types it was fixed to (`line:column`, the field name standing for its parameter), so one struct with two instantiations reads as two lines:

```
uses:
  6:16  Response<status = int, payload = string>
  9:16  Response<status = int, payload = [int]>
```

A construction whose parameters cannot be determined (an unknown callee, a typeless `[]`) is left out, exactly as in the return-type inference. A struct declared in a `use`d file (sibling, `[deps]`, stdlib) is typed too; its own declaration is listed by the file that declares it.

Only declarations with an implicit type parameter are listed. An implicit parameter is shown under the name of the parameter or field it comes from (`<x>` for `def keep(x)`, `<url, retries>` for `Request`; the generated Rust calls it `T_x`, which never appears here), and a parameter or field with no written type is shown bare. An inferred return type shows after `->`, and the bounds read off the body after `where`. In `uses:`, a parameter fixed by a field's default value, because the construction left the field out, is marked `(default)` (`Request<url = string, retries = int (default)>`). It parses the file and runs the inference passes but not the semantic checker, and it lists the declarations of that file only.

### Advanced — A struct that names itself, and arrays of instances

Inside a struct whose parameters are all implicit, a bare mention of the struct is the struct with its own parameters: in `struct Node: value / Node? next`, `next` is `Node<T_value>?`, so a chain is homogeneous (`Node(value = 1, next = Node(value = 2, next = nil))` is a `Node<int>`). The same goes for the struct's method signatures and `init` parameters. `nil` for an optional field binds nothing, the other fields decide. A mention that already carries arguments (`Node<int>? next`) keeps them, and an explicit annotation always wins over inference.

An array holds one type, so `[a(), b()]` where `a()` is a `Response<int, string>` and `b()` a `Response<int, int>` is an error naming both instances, not a rustc mismatch. Only elements whose type is certain count (a constructor, or a call whose return type is known).

### Advanced — Untyped fields of a view

A `view` accepts untyped fields too, with one rule per kind of field:

```boring
view Badge:
    bind var label        # generic: fixed by what the parent hands over (`T_label`)
    note                  # a plain prop: generic over the construction, like a struct field
    state taps = 0        # `int`: a state slot has the type of its literal default
    state ratio = 1.5     # `float`; `"text"` is `string`, `true` is `bool`, `-2` is `int`
    env string theme      # an env value still needs its type
```

A `state` slot is seeded by its default and never supplied from outside, and an `env` value comes from a provider and has no initializer, so no construction could fix a type parameter for them: `state` takes the type of its default, which must be a literal (`cannot infer the type of `state taps` from its default` otherwise, `has no type and no default` with none), and `env` keeps requiring a written type (`` `env theme` needs a written type ``). A `bind` value generic over its use still needs its permission written (`bind var`, `bind mut`, `bind var mut`), as for an explicit `bind T name`, since the mutation surface of a generic value cannot be classified. The same limits as for a struct apply to the field's uses (`label.len()` is an error, printing and comparing are fine).

A generic view and its trait implementations now carry the bounds of the view's own `impl` (`Clone`, the inferred or written `where` ones), plus `Send + Sync` in multi-threaded output because `View` has those supertraits there. Before, an explicitly generic view (`view Card<T as Display>`) failed in rustc in several configurations.

### Advanced — What an untyped parameter or field cannot do

An untyped parameter or field is a bare type parameter: it can be printed, compared with another untyped one, combined with itself by arithmetic, and compared with or combined with a **numeric literal on its right**. Any other use is an error that names it, instead of a rustc failure on generated code:

```boring
def size(x):
    return x.len()        # error: cannot use the untyped parameter `x` with the method call `.len()`
def inc(x):
    return 1 + x          # error: ... with a literal on its left (write the parameter first: `x + literal`)
def add(a, b):
    return a + b          # error: ... with `b`, another untyped parameter (a separate type; to share one type write `T f(T a, T b)`)
```

**Literals.** `n > 0`, `n == 1`, `x + 1`, `x * 2.5 - 0.5` are accepted: the literal fixes the operand type (`int` literals are `isize`, `float` literals `f64`), and the parameter gets the bound that says so (`PartialOrd<isize>`, `Add<isize, Output = T_x>` plus `Copy`; the result of the arithmetic is the parameter's own type again, so `return x + 1` types the function). `def isPositive(n): return n > 0` is therefore callable with an `int`, and `def scaled(x): return x * 2.5` with a `float`; calling the first with a `float` is a type error in the generated Rust, exactly as passing a `float` to `isize`-bounded code would be (`boring run`, being dynamic, would accept it: write the type, or a generic, when both numeric types must work). A literal on the *left* (`0 < n`, `1 + x`) would need the bound on the literal's type, not on the parameter, so it is an error with the fix named: put the parameter first. These bounds also flow through calls (a bound that names only the callee's own parameter, such as `Add<Output = T_n>`, is carried over to the caller's parameter).

**Other files.** Bounds flow through a call into a function of another file too: a bare sibling `use`, a `pub` function of a selective or qualified `use`, a `[deps]` project and the embedded stdlib (`use boring.<module>`) all count, resolved like the return-type inference sees them; a local function of the same name shadows the import. The imported function's bounds are the ones fixed when its own file parsed.

**`len()`.** `x.len()` (no arguments) is allowed on an untyped parameter or field: Rust has no std `len` trait, so the parameter is bounded by `BoringLen`, a small trait in the generated prelude implemented for arrays, dicts, sets and strings (scalar-value count, like `string.len()`). The result is a `uint` (as for a known array or dict), so `def size(x): return x.len()` is typed `uint`; any type that is not one of those collections fails in the generated Rust naming `BoringLen`.

**Not done, on purpose.** There is no *bound* for any other method call (`push`, `abs`, a user method: no trait to name), and two separate untyped parameters are never related (`def larger(a, b)` returning either: each parameter is its own type, so no sound return type exists without a shared `T`). A method call, a field read and an index on an untyped parameter are not refused any more, they are specialised: see [Typed specialisation](#advanced--typed-specialisation-of-untyped-parameters).

The reported uses are a method call (`clone`, `to_string` and `len()` are allowed; `to_string` adds `Display`, `len()` adds `BoringLen`), a field read, an index, and an operator whose other operand is neither the same parameter nor (on its right) a numeric literal. A name that the body binds again (a `let`, a loop variable, a closure parameter) is not the parameter and is never reported; for a struct field, neither is a method parameter of the same name. Write the type (`[int] x`, `int x`, `T x`) to use the value further.

A **recursive** function (directly, or through other functions of its scope) that returns a value needs its return type written: `int fact(int n)`. Inferring it would need a fixpoint over the cycle, and without the check such a function silently became `void`. A recursive function that returns nothing is unaffected.

A **struct with untyped fields is generic**, and device code only has concrete structs: building one bare in a kernel, in a function a kernel calls, or naming it in a kernel field or a reachable signature is an error on every GPU backend (`simd`, `metal`, `wgpu`, `cuda`, `rocm`). Write the field types (`int v`), instantiate it explicitly (`Wrap<int>(v = i, n = 2)`, the types in field order; `metal`/`wgpu`/`cuda`/`rocm` specialise it like any generic struct, see [GPU module](gpu-module.html#type-generics-not-on-kernels-yes-on-structs-and-helper-functions)), or use a concrete struct there. Trait method signatures keep requiring written types.

### Advanced — Typed specialisation of untyped parameters

A method call, a field read or write, or an index on an untyped parameter cannot be a Rust generic: what `a.inc()` emits depends on the *qualifier* of the argument (an `'actor` takes the lock, an `'owned` does not). So such a function is not generic, it is **specialised**: every call is typed from the *written* type of its argument, the function is copied with that type, and the call goes to the copy.

```boring
struct Counter:
    var int n = 0
    def inc(): n += 1

def bump(var mut a):
    a.inc()

def main():
    var mut Counter c = Counter()
    var mut Counter'actor d = Counter()
    bump(c)        # calls bump_Counter
    bump(d)        # calls bump_Counter_actor, which takes the lock
```

The argument must be a plain variable bound once, with its type written (`var mut Counter'actor d`, a typed parameter, a typed `let`); a variable bound twice with different types, or a value whose type is not written, is an error that names it (`cannot specialise `bump` for this call: ...`). A function that only forwards its parameter to another one that is specialised (`def twice(var mut b): bump(b)`) is specialised too. A qualifier can be written on the parameter, `def bump(var mut a'owned)` or `def show<T>(T'owned a)`: an argument written with another qualifier is an error naming both. A function nothing calls keeps the plain "write its type" error.

**Where it applies.** Free functions, methods of a `struct` or `enum` and of an `ext` of a plain type, inside a `mod` (nested ones too), and across files for what is `pub` (the function stays in its library, nothing generic is emitted for it, and each file that calls it gets its own typed copy: `bump_Counter` in the caller's module). A method is found by its name, so the name must be declared once among the methods the calling file sees (a method in two types, an overload, or the same name in the calling file's own types, is refused, or is an error that says so when the receiver is written with the imported type). Not covered, and kept as the error above: trait default methods (the signatures of a trait are its contract and are always typed), an `ext` of a generic's instance, kernels, `task` and `stream` functions, a `pub` function whose body names something the calling file cannot see.

`BORING_SHOW_MONO=1` prints the headers of the copies; `boring check --emit-bri` shows them in the whole program, with where each comes from (below).

### Advanced — Boring inferred files (`.bri`)

`boring check --emit-bri[=mono|full] file.br` prints, and `boring build --emit-bri[=mono|full] file.br` writes into `<stem>_rust/bri/<file>.bri` (for the file and the sibling files it `use`s), a "Boring inferred" file: ordinary Boring that shows what the compiler decided, complete and readable, so that an error in the generated Rust can be traced to a choice you can see.

| Level | What it shows |
|---|---|
| `mono` (the default) | The program after parsing and the inference of types: the return types written back, the specialised copies of untyped-parameter functions (`bump_Counter_actor`, with a trailing comment saying what it is a copy of and where it was first called), the implicit generics with the bounds the compiler derived as a comment (`# inferred: T_x as Display`). |
| `full` | Also the transpiler's choices: ownership qualifiers it inferred for locals and parameters (`'actor`, `'owned`, `'shared`...), the traits it made shared (`[Shape'shared]`), the GPU residency of tensor operands (`'global` / `'unified`), and the instances its monomorphizer made (the generic `Board<'elem>` is replaced by `Board_actor`, `Board_inline`, ... with the patterns on them renamed). |

What `full` does **not** write is a default: an `inline` local, a borrowed parameter, an `'actor` on a `mut` binding. Written by hand, a qualifier is a constraint and changes the code, so it would no longer be a report. A few things have no spelling (the redundant `clone` the generated Rust sometimes has).

A `.bri` is Boring: `boring run x.bri` prints what `boring run x.br` prints, and `boring build x.bri` generates the same Rust (for `full`, over the project's test corpus, for all but a handful of cases that differ by a redundant cast or clone). It is meant to be read, not edited: re-reading it is how the compiler is tested, so the generated Rust is the same as the source's. `--show-qualifiers` still gives the *reason* of each qualifier and `--show-types` the per-use view of untyped parameters; the `.bri` shows the result.

### Advanced — Implicit generics: design notes

The sections above are the reference; this is why they are the way they are, and what is deliberately left out.

- **The invariant.** An omitted type becomes an ordinary generic parameter, and every member must be fully typed at each construction, so an instantiation is never partial. A value that constrains nothing (`Response(status = 200, payload = [])`, `payload = nil`) is an error, not a guess. After inference every binding has one concrete type, exactly as if written: there is no dynamic typing and `boring run` and `boring build` agree (apart from numeric literals, see below).
- **Mechanism.** The parser writes a placeholder `T_<name>` for each omitted parameter or field type and adds it to the declaration's type parameters; small inference steps (one for bounds, one for return types and for the parameters of a construction) then write the missing annotations back before the checker and the transpiler run. Everything after them sees plain explicit generics, so the interpreter, checker and transpiler are untouched. There is no general unifier: Boring has no type variables, and rustc still resolves what happens *inside* a body.
- **Why `@api` is per item.** Stability could have been inferred from "library" (no `main`, or a `boring.toml` key), but a library may grow a demo `main`, and no heuristic can say which of a project's `pub` items other projects use. `pub` already means visibility only, so a marker on the item says it where the code is. `@api` guarantees *form* (a written signature); `boring api --check` guarantees *stability*.
- **Defaults and ambiguity.** Literals default (`42` is `int`, `1.0` is `float`); two pieces of evidence that disagree are an error, never a pick. A default value types a parameter only when the construction leaves the field out; a supplied argument always wins, and there is no implicit numeric coercion (`retries = 1` against `let retries = 0.5` binds `int`). `--show-types` marks the ones that came from a default.
- **Where omission is allowed.** Struct fields, `view` props (not `env`), `def` parameters and return types. Not trait/protocol method signatures (they are the contract), not methods, and a recursive function must write its return type (inference would need a fixpoint with polymorphic recursion). `nil` for an optional field binds nothing.
- **Bounds stay minimal.** An implicit parameter gets the blanket `Clone` plus what the body shows directly (printing, comparison, same-parameter or literal arithmetic, `len`, and whatever flows through calls, including into other files). Anything else is a Boring error naming the use, not a rustc error on generated code. A literal fixes its operand type (`isize`/`f64`), so `boring run`, being dynamic, accepts `isPositive(2.5)` where `build` rejects it.
- **Names.** The user never wrote `T_x`, so diagnostics and `--show-types` show an implicit parameter by the parameter or field it comes from (`Response<status = int, payload = string>`).
- **Qualifiers.** Type parameters only: an omitted type never introduces a hidden qualifier. A qualifier travels with the type it is written on ("A type argument carries its qualifier").
- **GPU.** Generic structs and helper functions are monomorphised in device code by explicit instantiation (`Pair<float32>`, `twice<int>`); a bare construction of an untyped-field struct, an uninstantiated generic call and `kernel K<T>` stay Boring errors.

Known limits, by design or not yet solved:

- Two untyped parameters are two independent types, so `def larger(a, b)` returning either cannot be typed: relating them needs a written `T`.
- Method calls on an untyped parameter other than `len`, `clone` and `to_string` are errors.
- A variable holding an empty collection passed to an untyped field (`let e = []; R(payload = e)`) is left to rustc, because a later `push` can legitimately type it; only a directly written `[]`, `{}`, `{=}` or `nil` is reported.
- `boring check --show-types` and `boring api` read one file (`--show-types` follows `use` for the types of constructions, not for declarations); `boring api --check` compares signatures conservatively, any change counts.

---

### Advanced — kernel placement and the `'new` qualifier

Ordinary construction has no placement operator: write `Counter()` and use an
explicit ownership qualifier such as `'owned`, `'shared`, or `'actor` when a
particular storage representation is required. Ownership transfer between
bindings is implicit — see ["Move semantics"](#move-semantics) above; there is
no explicit move-marker syntax.

GPU/SIMD kernels have no placement syntax: a declared `kernel` is constructed like any
other struct, and the backend and device it runs on are chosen at run time (see
[multi-target builds](multi-target.html)). The older `Device(...)`, `Device.all()`,
`kernel(device) Name(...)`, and `kernel(target = ..., device = ...)` forms were
removed and are rejected with a diagnostic.

```boring
mut scale = Scale(n)
scale(block = 256, grid = 64)
```

`'new` remains a compatibility qualifier for delayed initialisation. It is not
related to device placement:

```boring
let Counter v           # delayed init — 'inline included
let Counter'new v       # delayed init — 'inline excluded (legacy spelling)
let Counter'actor v     # delayed init — explicit qualifier
```

`'new` is a **candidate-set qualifier**, not a caller-facing acceptance group (contrast with the qualifier groups below): it seeds the same candidate-elimination inference used for a bare `T`, just with `'inline` excluded from the starting set. That is why, unlike those four groups, `'new` keeps narrowing by usage on **local variables** too, not only on parameters:

```boring
let v'new = Counter()
spawn_actor(v)   # demands 'actor → v narrows all the way to 'actor, not just "some indirection"
```

See [chapter 21 — Qualifier shorthands and reference](#qualifier-shorthands-and-reference) for the master qualifier↔Rust mapping, and [chapter 30 — `T'new`](#tnew--the-indirection-hint) for the full inference mechanics (candidate set, fallback, optional forms).

### Advanced — Qualifier groups (`T'one`, `T'many`, `T'mut`, `T'req`)

On function parameters, a qualifier group expresses "this parameter accepts any qualifier from this set". The transpiler narrows the set further using the same inference signals as for anonymous variables.

```boring
def process(Counter'mut c):   # 'mut → accepts 'inline, 'owned, 'actor, 'guard
    spawn_actor(c)            # demands 'actor → infers 'actor for c
```

| Group | Accepted qualifiers |
|---|---|
| `T'one` | `'inline`, `'owned` — single-owner forms |
| `T'many` | `'shared`, `'actor`, `'guard` — shared-owner forms |
| `T'mut` | `'inline`, `'owned`, `'actor`, `'guard` — any mutable form |
| `T'req` | `'shared`, `'static` — always immutable |

Pipe-separated unions are also valid: `T'inline|owned` accepts only `'inline` or `'owned`.

Groups have no Rust representation — no trait bound is emitted. The constraint is enforced at the Boring level: the transpiler rejects callers that pass a qualifier outside the declared group, and uses the body's inference signals to resolve to a single concrete qualifier for emission. If inference cannot resolve to one qualifier, the first member of the group is used as fallback.

**A local passed to a group parameter.** The group parameter resolves to one concrete qualifier from its body (`'actor` → `&Arc<Mutex<T>>`, `'shared` → `Arc<T>`, …), so a *caller* handing it a local must hold that same handle. A local declared with a group (`mut Counter'many a = Counter(0)`) is therefore inferred like a group parameter: its candidates start as the group's members and every call it is passed to narrows them. It is emitted as if written with the resolved qualifier (`Counter'actor a`), reused across all its calls: no temporary wrapper, nothing moved, a mutation made through `bump(a)` is visible to the next `peek(a)`, in `boring run` and `boring build` alike (`--show-qualifiers` lists the local and says it was narrowed by the parameters it is passed to).

```boring
def bump(mut Counter'many c): c.inc()          # inferred 'actor
def peek(Counter'many c): print "v={c.value}"  # inferred 'shared

mut Counter'many a = Counter(0)
bump(a)
peek(a)          # v=1
```

A local has one qualifier for all its uses. When its calls resolve differently, an `'actor` demand wins (`mut 'shared` is an error): `a` above is `'actor`, and the `'shared` parameter `peek` receives an immutable snapshot of its value taken under the lock at the call. A `'shared` local with no `'actor`/`'guard` demand stays `Arc<T>` shared by reference count; a `'one` local needs no handle and stays a plain value. Contradictory demands that no qualifier satisfies (e.g. `'actor` and `'guard`) are the usual "no valid qualifier" error.

> Apart from that caller case, groups are not needed on local variables: the inference starting set already covers the same information, and writing an explicit qualifier is clearer. `'new` (above) is a different kind of thing — a candidate-set qualifier, not an acceptance group — which is why it's documented separately and does narrow on local variables.

---

## 30. Qualifier Inference

Boring's ownership qualifiers (`'inline`, `'owned`, `'shared`, `'actor`, `'guard`, `'atomic`) describe how a value is stored and shared at runtime. In most code you never write them — the compiler infers the right one from how each variable is used. This chapter explains the full inference system.

### The zero-annotation goal

Boring aims to let you write code that looks like a high-level scripting language while emitting Rust that is as precise and zero-cost as hand-written systems code. The qualifier system is the bridge: it maps naturally to `T`, `Box<T>`, `Arc<T>`, `Arc<Mutex<T>>`, and `Arc<RwLock<T>>` without forcing you to spell those types out.

```boring
let c = Counter(0)      # qualifier not written — inferred from use
spawn_actor(c)          # demands 'actor → c inferred as Arc<Mutex<Counter>>
```

The emitted Rust is identical to what you would write by hand, but you never had to decide.

### Constraint elimination

Each unqualified local variable starts as a candidate for every qualifier: `{Inline, Owned, Shared, Actor, Guard}`. Every usage signal narrows the set by eliminating qualifiers that are incompatible. When exactly one candidate remains, it is chosen. When none remain, the constraints are contradictory and the compiler reports an error. When several remain, the compiler applies a priority-ordered fallback (see below).

| Signal | Compatible qualifiers |
|---|---|
| Call site demanding `T'shared` | `{Shared}` |
| Call site demanding `T'actor` | `{Actor}` |
| Call site demanding `T'guard` | `{Guard}` |
| Call site demanding `T'atomic` | `{Atomic}` |
| Call site demanding `T'inline` | `{Inline}` |
| Call site demanding `T'owned` | `{Owned}` |
| `def` method call on the variable | `{Inline, Owned, Actor, Guard}` |
| `mut` binding (`mut x = ...`) | `{Inline, Owned, Actor, Guard}` |
| Task capture as method receiver | `{Actor, Guard}` |
| Task capture, read-only | `{Shared, Actor, Guard}` |
| `req` method call | *(no constraint — all qualifiers remain)* |

Each signal intersects the current candidate set. The order of signals does not matter.

### Priority-ordered fallback

When the candidate set still contains multiple qualifiers after all signals are applied, the transpiler resolves the tie using the following algorithm:

**Step 1 — `'inline` candidate.** If `'inline` is in the candidate set:

| Context | Decision |
|---|---|
| Struct field (any binding — `let`, `mut`, `var`) | `'inline` — field bytes are part of the parent allocation; no indirection regardless of size |
| Local variable, sizeof(T) ≤ `--inline-auto-bytes` | `'inline` |
| Local variable, sizeof(T) > `--inline-auto-bytes` | skip `'inline`; continue with step 3 |

All bare-T struct fields suppress size-based auto-boxing. This applies to `var` fields as well as `let`/`mut` fields — a `var` field is still stored in-place inside the struct. Boxing it would add unnecessary indirection and fragment the allocation. `T'new` fields are not affected: an indirection hint always produces `Box<T>` when no other signal narrows it further.

```boring
struct Wrapper:
    let BigData inner       # bare T — always inline regardless of size
    var BigData heavy       # var field — also inline, no size-based Box
    let BigData'new backup  # T'new — Box<BigData> (no narrowing signal to pick otherwise)
```

**Step 2 — ordered chain.** If `'inline` was not selected, the transpiler picks the first qualifier present in the remaining candidates, in this order:

`'owned` > `'shared` > `'actor` > `'atomic` > `'guard`

> `'atomic` sits between `'actor` and `'guard` in this chain, but that position is inert for default selection: `'actor` is checked first and always wins whenever both remain candidates, so `'atomic` is never chosen by this fallback alone — only by an explicit `x'atomic` annotation or an explicit call-site demand. A separate, later optimization pass can still automatically *promote* an already-`'actor`/`'guard`-resolved local scalar to `'atomic` when it's provably safe — see [chapter 21, "`'atomic` — lock-free scalar qualifier"](#atomic--lock-free-scalar-qualifier) and `docs/qualifiers.md`'s `'atomic` section for the full design.

### Threshold

The inline size threshold is configurable:

```
boring build --inline-auto-bytes 512  # promote locals > 512 bytes to Box<T>
```

Default: 256 bytes.

> The size estimate is best-effort: it sums struct fields recursively but treats `Vec`, `HashMap`, and pointer-sized types as 8–16 bytes. The estimate is conservative — when in doubt the transpiler prefers `'owned` over a potentially large inline frame.

### Example: sharing + mutation → conflict

```boring
let c = Counter(0)
c.inc()             # def call → eliminates Shared → {Inline, Owned, Actor, Guard}
share_with(c)       # demands 'shared → intersect to {Shared}
                    # result: {} → error: no qualifier satisfies all constraints
```

This is correct: `Arc<T>` does not support `.inc()` (a mutating method). The developer must choose: either pass `c` to `share_with` only, or use `T'guard` explicitly to get `Arc<RwLock<T>>`.

### Return-type demand

If the function has a declared return type with a qualifier, a bare variable in tail position or in a `return` statement inherits that qualifier.

```boring
Counter'actor make_counter():
    let c = Counter(0)   # anonymous
    c                    # tail expression → infers 'actor from return type
```

### Alias propagation

`let y = x` makes `y` an alias of `x`. Any constraint applied to either one is propagated to the whole group.

```boring
let c = Counter(0)
let d = c               # d is an alias of c
spawn_actor(d)          # demands 'actor on d → also applied to c
```

### Task captures

Variables captured by a `task:` body must be `Arc`-based so they can be cloned and moved into the async closure.

- Captured as a method receiver (e.g. `c.inc()` inside the task) → `{Actor, Guard}`
- Captured read-only → `{Shared, Actor, Guard}`

```boring
let c = Counter(0)
task:
    c.inc()    # c is a receiver inside the task → infers 'actor
```

### Parameter auto-apply

Parameters without an explicit qualifier, with `'new` (the candidate-set qualifier), or with a qualifier group (`T'mut`, `T'many`, …) are all subject to body inference. The inferred qualifier is applied automatically at emission — the Rust function signature carries the correct type even if the Boring source does not.

```boring
def process(Counter c):     # bare — full candidate set
    spawn_actor(c)          # demands 'actor → fn process(c: Arc<Mutex<Counter>>)

def process(Counter'new c): # 'new — {Owned, Shared, Actor, Guard}
    spawn_actor(c)          # demands 'actor → fn process(c: Arc<Mutex<Counter>>)

def process(Counter'mut c): # group — {Inline, Owned, Actor, Guard}
    spawn_actor(c)          # demands 'actor → fn process(c: Arc<Mutex<Counter>>)
```

If the body provides no narrowing signal, the fallback for bare `T` is size-based, for `T'new` is `'owned`, and for a group is the first member of the group.

A function's own **return type**, when written bare, is a distinct case from a
parameter or local variable: it has no per-use-site signal to narrow at all (a
return position has exactly one "use" — the value flowing out), so this inference
pass never runs on it directly. It still gets the same size-based fallback,
applied separately: the compiler
rewrites a bare return type naming a struct over `--inline-auto-bytes` (strict
mode only) to `Type::Qualified(_, OwnerQual::Owned)` before the signature is
rendered, so the emitted `Box<T>` return and the function's body (`return`
statements, tail expressions, constructor calls) agree — see
`docs/transpilation-modes.md`'s "Size-based auto-boxing" → "Function return
types" for the full writeup, including the one known managed-mode gap it doesn't
cover.

### Universal borrow as inference output

When a bare parameter has no storage signal and no qualifier demand signal, the inference resolves to a **universal borrow** — `Counter&` or `mut Counter&` — as a pre-fallback step, before the size-based chain.

```boring
req display(Counter c):   # no storage, read-only → infers Counter& → fn display(c: &Counter)
    print c.value

def reset(mut Counter c): # no storage, mut declared → infers mut Counter& → fn reset(c: &mut Counter)
    c.value = 0
```

Callers can pass any qualifier. The transpiler acquires the lock at the call site for `'actor` and `'guard` arguments, exactly as for an explicit `Counter&` parameter.

**Mutability is declared, not inferred.** `mut` on a parameter is always written explicitly; it is not inferred from the body. A `def` method call on an immutable parameter is a compile error (`declare mut Counter n`).

A **storage signal** (field assignment, task capture, return with ownership qualifier, or field-destructuring pattern such as `guard let Some(x) = n.field` / `if let Some(x) = n.field` / `let x = n.field`) or a **qualifier demand signal** (passed to a function expecting a specific qualifier) causes the inference to fall back to the normal constraint-elimination path instead.

This applies to every user struct/enum in a **free function** parameter, including structs with dynamic fields (arrays, dicts, sets) of unknown size — a by-value parameter there would force a deep `.clone()` at every call site. Two exceptions stay by value: types that some function returns as `T'actor`/`T'guard` (bare `T` params of those default to `'actor` propagation), and the method cases below. Write `T&` explicitly if you need the borrow regardless.

**Method parameters.** A bare, read-only struct/enum/array/dict/set parameter of a `req` or `def` method of a struct or enum is resolved by the same inference (`req float sum(Point p)` is `fn sum(&self, p: &Point)`; call sites emit `&p`, in any order and across files). A `def` call whose argument overlaps its receiver (`self.addAll(self.items)`) is passed a copy (`&self.items.clone()`), exactly what by-value passing did, because a borrow would conflict with `&mut self`. A call site cannot always know its receiver's type, so for such a receiver the signature is found by method *name*: every method bearing that name must be a plain struct/enum method and all must borrow the same positions (a free function of the same name does not matter). The name need *not* be unique: `peek(Point p)` declared on two structs, both read-only, is `&Point` on both, for resolved and unresolved receivers alike. Otherwise — one same-named method needs ownership, takes a different set of borrowed positions, or is a trait method, field, piped/bare value or labeled call target — every parameter of every method of that name stays by value, at every call site, *including* calls whose receiver type is known (`Counter.take` loses its borrow because `Other.take` needs its parameter owned). A method that implements a trait method keeps by-value parameters (it must match the trait's signature), as do overloaded, generic or `task`/`stream` methods and any method called with labeled arguments. A parameter stored into a field, returned, captured, matched on, or otherwise needing ownership stays by value exactly as in a free function. Write `T&` explicitly to force the borrow.

| Parameter | Signals | Emitted form |
|---|---|---|
| `Counter c` | none | `&Counter` |
| `mut Counter c` | none | `&mut Counter` |
| `Counter c` | qualifier demand | concrete qualifier |
| `Counter c` | storage | concrete qualifier |

The same rule applies to generic parameters: `T c` without signals infers `&T`; `mut T c` infers `&mut T`. Optionals (`Counter? c`), `'new` parameters (`Counter'new c`), `var` parameters, explicit qualifier groups, and the method parameters excluded above are not candidates for universal borrow inference. The explicit forms `Counter& c` and `mut Counter& c` lock in the behavior regardless of future body changes. (A `mut Counter c` method parameter needs no annotation: it is lent as `&mut Counter` unconditionally, see "`mut` vs `var` on a struct parameter".)

**A universal borrow is never subject to size-based auto-boxing.** Because it resolves as a *pre-fallback*, before the size-based chain (`docs/transpilation-modes.md`'s "Size-based auto-boxing") even runs, a struct over `--inline-auto-bytes` still renders as a plain `&Counter`/`&mut Counter` when it resolves to a universal borrow — never `&Box<Counter>`/`&mut Box<Counter>`.

### Cross-function propagation

Before any body is emitted, a pre-pass infers every function's parameter qualifiers and writes them into the signatures callers see, then repeats until nothing changes (bounded by the number of functions and methods). A caller therefore learns its callee's qualifier whatever the declaration order, a chain declared in reverse order resolves, and mutually recursive functions or methods are covered.

```boring
def relay(Counter c):     # declared before its callee: still inferred 'actor
    process(c)

def process(Counter c):   # inferred 'actor from body
    spawn_actor(c)

let c = Counter(0)
relay(c)                  # c infers 'actor
```

The same pre-pass covers the methods of structs, enums and `ext` blocks: `first(Counter c): self.second(c)` declared *before* `second(Counter c): spawn_actor(c)` takes the same `Counter'actor` handle as `second`, as does a method forwarding to a free function and a free function forwarding to a method, within a file or across files (`use`).

A qualifier written by the user is never overwritten; only parameters left bare are refined. For methods, propagation reaches a call only when the receiver's type is statically known where the call is read: `self`, a local of known type (including a `let t = s` alias), a constructor call `Type(..)`, or a `self.field` / `local.field` chain over declared fields. A call on a receiver whose type the pass cannot see (a method's return value, an element of an array, a generic value) is not propagated, and neither is a method name overloaded within one type (a single declaration is needed to know which signature applies); the callee's own signature is still correct, but the caller keeps its plain parameter. Annotate the caller's parameter explicitly (`Counter'actor c`) in those cases.

The fixed point also covers mutual recursion between free functions, between methods that call each other (`self.ping(c)` / `self.pong(c)`) and across files. A `mut` struct parameter of a method is lent as `&mut T` unless its body hands it to something that demands a lock handle: then the pre-pass resolves it to `'actor`/`'guard` like a free function's (`first(mut Counter c): self.second(c)` with `second` forwarding to `bump(Counter'actor)`).

### Struct field inference

Private and public fields with no explicit qualifier are inferred from the struct's own method bodies using the same constraint-elimination algorithm. Only fields of struct types (`Named` types) are candidates.

```boring
struct Service:
    Counter stats        # no qualifier

    def record():
        spawn_actor(stats)   # demands 'actor
        # inferred: stats: Arc<Mutex<Counter>>
```

Results are applied at emit time: the field is emitted with the inferred Rust wrapper, and all `self.stats` accesses in method bodies are wrapped or unwrapped accordingly. Public fields are resolved from internal usage only — external callers must work with the inferred type. Generating per-qualifier struct variants would leak implementation details through the module boundary.

The scan covers every file of the project (the files `use`d, directly or not, and `[deps]` projects), not only the struct's own: after all files are registered and the parameter qualifiers of functions and methods are inferred, each field is inferred again from every body, where `x.field` on a local `x` of the struct's type counts like `self.field` does inside the struct. The type of `x` is known for a parameter or a `let` with a declared type, a constructor call `Type(..)`, a `let` alias of one of these, and a `a.b.field` chain over declared fields. A field passed to a function whose parameter is inferred (a forwarding function, in any file) follows through that parameter. Constraints only narrow, so the result does not depend on the order the files are visited, and a cycle between files is harmless. A qualifier written on the field is never touched. If the uses in several files cannot be satisfied by one qualifier, the build stops with `conflicting qualifier requirements for field `S.f`` naming the functions that disagree; write the qualifier on the field to settle it.

Same scope as inside the struct: the signals are a `def` call on the field, a task capture, and the field passed to a function or a *method* parameter that demands a qualifier (the receiver's type is resolved like `x` above, and the method must not be overloaded). A bare `stats` inside a method counts as `self.stats` (it is not seen as the field where a parameter or a local of the same name shadows it, anywhere in that body), and every kind of expression is walked: a `def` call inside a `task:` block, a closure, a loop or a `match` arm counts like one at the top of the method. Value flows of a field are followed too, with the exact rules:

| Flow | Status |
|---|---|
| `f(self.stats)` / `x.m(svc.stats)` where the parameter demands a qualifier (any file) | a demand; an `'actor`/`'guard` demand needs exactly that qualifier on the field (a plain field would be wrapped into a fresh lock around a copy at the call site) |
| `mut c = svc.stats` (a `let` bound once) | `c` is another name of the field: a demand on `c` is a demand on the field, and `c` shares the handle (`Arc::clone`) whatever its own uses would infer |
| `for s in services: s.stats`, `services[i].stats`, `owner.items[i].stats` | resolved when `services` is a `[S]` (declared, parameter, `[S(..)]` literal or a field of that array type) |
| `S'actor pick(Service s): s.stats` (a function declared to return a lock handle) | the returned field is a demand for that qualifier, and the function returns a shared handle |
| `show(svc.stats)` where `show`'s parameter is a plain borrow (`Counter c`) | the field is borrowed through its guard for the duration of the call statement (`show(&*svc.stats.lock().unwrap())`, `.borrow()` in single-threaded builds, `.lock().await` / `.read().await` for the `'task` variants); the same holds for a local lock handle |
| `svcs[0].stats.m()` | the method is called through the field's guard |

Also followed: a field placed in an array/dict literal bound to a *declared* lock-qualified element type (`let [Counter'actor] arr = [svc.stats]`, `{K = Counter'actor}`) is a demand for that qualifier; the literal holds shared handles and `for x in arr` / `arr[i]` use them as such.

What is **not** followed, and why (each is a deliberate consequence of Boring's value semantics, not a missing pass):

- **`boring run` agrees with `boring build` on these reads.** A struct-valued field read by value (`let c = s.stats`, `d = s.stats`, a bare `return s.stats`, a method returning a field, a nested path `o.svc.stats`, an array/dict/tuple literal element, a constructor argument) is an independent copy in both; only a field that is a lock handle (`'actor`/`'guard`, written or inferred) is shared. The interpreter gets the set of such fields from the transpiler's analysis at startup. Reading an element (`let q = arr[0]`) is unchanged: it aliases the element, as described above.
- A field placed in an *unannotated* array, dict or tuple literal (`let arr = [svc.stats]`, `for x in [svc.stats]`). The element type of such a literal is the field's declared, bare type: each element is an independent copy, so a demand on the element is not a demand on the field. When the field is itself a lock handle (declared or inferred from another use), the copy cannot be expressed (`boring run` copies, a build would silently share the handle), and the build is rejected for array, dict and tuple literals alike with a message naming the fix instead of an opaque rustc error: declare the element type (`[Counter'actor]`) and the field is inferred from it. A plain (non-lock) field in such a literal is an ordinary value copy and stays valid. When the elements of such a literal are then handed to a parameter that demands a shared handle (`'actor`/`'guard`, free function or method), or captured by a `task`, while the field is a plain (unqualified) struct field, the build is rejected too — the callee would mutate a copy and the mutation would be silently lost. The message names the field and both fixes: write the qualifier on the field (`Counter'actor stats`), or keep the handle in a local (`mut c = svc.stats`) and pass that. A literal that is only read (`[svc.stats, other.stats]` summed or printed) is a legitimate value copy and stays valid, as does a field already written with the qualifier. A lock-handle field in a *set* literal (`{svc.stats}`) is rejected as well: a lock is not `Hash`/`Eq` (a struct without lock fields still derives them, so `{svc.stats}` of a plain field builds). The demand is looked for in the scope of the binding (the statements after the `let` in its block, the body of the `for`); a method is resolved by its receiver's type when that local is typed, otherwise by name when only one struct declares it. A bare `def` call on the element (`x.inc()`) is not treated as a demand, same as for `self.field`: it mutates the copy.
- A field returned from a function whose return type is bare (`Counter pick(Service s): s.stats`), and an rvalue handed to a parameter that demands a lock (`bump(pick(svc))`): when the field is a lock handle the build is rejected with the fix in the message (declare the return type `Counter'actor pick(..)` and the field is inferred from it); an rvalue is a by-value copy, wrapped into a fresh lock at the call.
- A local bound more than once, or shadowed by a loop variable, pattern or closure parameter of the same name, is never treated as an alias: it could hold something else.

A task that captures a lock-handle (or `'shared`) field of `self` clones the handle before the spawn (`let __self_stats = self.stats.clone();` and the body uses the clone), since a `'static` future cannot borrow `self`. A struct with a lock-handle field does not derive `Eq`/`Hash`, and reading such a field through a local of the struct in another file locks it, like inside the struct.

### The `mut` binding keyword

`mut x = expr` marks a fixed binding with a mutable instance. It contributes a mutation signal at the declaration site — equivalent to a `def` method call on the same line, but earlier. This allows the compiler to narrow the candidate set before any method calls are seen.

```boring
mut c = Counter(0)      # eliminates Shared → {Inline, Owned, Actor, Guard}
spawn_actor(c)          # demands 'actor → infers 'actor
```

### Explicit annotation as escape hatch

When inference cannot resolve a unique qualifier — for example when a variable is used in two mutually exclusive ways — you annotate explicitly:

```boring
let Counter'guard c = Counter(0)   # developer decides: RwLock
```

An explicit qualifier has the highest priority and overrides all inference signals. The compiler will still validate that the declared qualifier is compatible with the usage in the body.

### `T'new` — the indirection hint

`T'new` signals that the value must not be inline, but leaves the exact kind of indirection to the inference pass. It restricts the initial candidate set to `{Owned, Shared, Actor, Guard}`, eliminating `Inline` from the start. It is a **candidate-set qualifier**, not a caller-facing acceptance group like `'one`/`'many`/`'mut`/`'req` (§29, [Advanced — Qualifier groups](#advanced--qualifier-groups-tone-tmany-tmut-treq)) — which is why, like a bare `T`, it keeps narrowing by usage on local variables, not just on parameters.

```boring
let c'new = Counter(0)     # 'new → candidates: {Owned, Shared, Actor, Guard}
spawn_actor(c)             # demands 'actor → {Actor} → emits Arc<Mutex<Counter>>
```

If no signal further constrains the set, the fallback is `'owned` (`Box<T>`):

```boring
let c'new = Counter(0)     # 'new, no further signal → Box<Counter>
```

This is distinct from the plain `T` fallback, which is `'inline` for small types. `T'new` is the right form when you know a value should live on the heap or be shared, but the specific qualifier depends on how it is used.

### Optional forms — `T?` and `T'new?`

Optional variables (`T?` and `T'new?`) participate in inference the same way as their non-optional counterparts. The inferred qualifier is applied to the **inner type** of the `Option`, not to the `Option` itself.

```boring
let c? = some(Counter(0))   # T? → full candidate set
spawn_actor(c?)             # demands Counter'actor → infers 'actor
# emits: Option<Arc<Mutex<Counter>>>
```

```boring
let c'new? = some(Counter(0))  # T'new? → restricted set {Owned, Shared, Actor, Guard}
                                # no signal → fallback → Option<Box<Counter>>
```

`T?` with inferred `'actor` becomes `Option<Arc<Mutex<Counter>>>` — the `Option` wraps the qualified value, not the other way around. Conflict detection works the same as for bare variables.

## 31. Debugging & Profiling

Boring provides several layers of debugging support, from language-level builtins to build flags that activate Rust's own tooling.  All flags are orthogonal and composable.

| Tool | Activation | What it does |
|------|------------|--------------|
| `dbg`, `todo`, `unreachable`, `assert` | language builtins | Inspect values and guard invariants at the source level |
| `--mode managed` | build flag | Automatic backtraces + `#[track_caller]` on every function |
| `--sanitize` | build flag | Detect memory errors and data races via Rust sanitizers |
| `--instrument` | build flag | Per-function call counts and wall-clock timings |
| `--compile` | build flag | Transpile then immediately invoke `cargo build` |
| `--rust-options` | build flag | Pass extra flags to `cargo build` (implies `--compile`) |

---

### 32.1 Language builtins

These builtins are available without any import.  They are described in full in [§26 Built-in Functions](#26-built-in-functions); this section summarises the debugging-specific ones.

| Builtin | Rust | Purpose |
|---------|------|---------|
| `dbg(expr)` | `dbg!(expr)` | Print `[file:line] expr = value` to stderr; returns value |
| `todo()` | `todo!()` | Panic placeholder for unfinished code paths |
| `unreachable()` | `unreachable!()` | Assert a code path is never taken |
| `assert(cond)` | `assert!(cond)` | Runtime assertion — panics on failure |
| `assert(cond, msg)` | `assert!(cond, "{:?}", msg)` | Assertion with message |
| `assert_eq(a, b)` | `assert_eq!(a, b)` | Assert equality |
| `assert_neq(a, b)` | `assert_ne!(a, b)` | Assert inequality |
| `panic()` / `panic(msg)` | `panic!(…)` | Unconditional panic |

`dbg` is usable inline inside any expression and returns its argument unchanged:

```boring
let x = dbg(add(3, 4))     # stderr: [src/main.rs:12] add(3, 4) = 7
let y = dbg(x * x)         # stderr: [src/main.rs:13] x * x = 49
```

---

### 32.2 `--mode managed` — enhanced error reporting

When you build with `--mode managed`, two behaviours are activated automatically — no source changes required.

#### Automatic backtraces

A `.cargo/config.toml` is written into the generated project:

```toml
[env]
RUST_BACKTRACE = "1"
```

Every panic prints a full stack trace without having to set any environment variable by hand.

#### `#[track_caller]` on all functions

Every function and method receives `#[track_caller]`.  When a function panics (via `assert`, `todo`, `unreachable`, or `panic`), Rust reports the **call site** rather than the panic site deep inside the standard library.

```boring
def assert_bigger(int a, int b):
    assert a > b, "expected {a} > {b}"

assert_bigger(3, 10)   # ← this line appears in the panic message
```

Combined with `RUST_BACKTRACE=1`, panics in managed mode give you the full picture immediately.

```sh
boring build --mode managed main.br
cd main_rust && cargo run
```

---

### 32.3 `--sanitize` — memory and concurrency error detection

Enables a Rust sanitizer in the generated Cargo project.  A `.cargo/config.toml` is written with the appropriate `rustflags` and the host target triple (detected automatically via `rustc --version --verbose`):

```toml
[build]
rustflags = ["-Zsanitizer=address"]
target    = "aarch64-apple-darwin"
```

> **Requires a nightly toolchain.**  Run the generated project with `cargo +nightly run`.

```sh
boring build --sanitize address main.br   # heap/stack overflows, use-after-free
boring build --sanitize thread  main.br   # data races
boring build --sanitize memory  main.br   # reads of uninitialised memory
```

| Sanitizer | Detects |
|-----------|---------|
| `address` | Heap buffer overflow, stack buffer overflow, use-after-free, use-after-return |
| `thread` | Data races — concurrent reads/writes without synchronisation |
| `memory` | Use of uninitialised memory |

When `--mode managed` and `--sanitize` are both active, the generated `.cargo/config.toml` includes both the `[env]` and `[build]` sections.

---

### 32.4 `--instrument` — call counts and wall-clock profiling

`boring build --instrument` adds zero-dependency, RAII-based profiling to every function.  No changes to Boring source files are needed.

```sh
boring build --instrument main.br
```

An inline `__boring_instrument` module is prepended to the Rust output — no extra `Cargo.toml` dependency.  Every function body receives a `Span` guard:

```rust
fn add(a: isize, b: isize) -> isize {
    let _boring_span = __boring_instrument::Span::enter("add");
    // … body …
}
impl Greeter {
    fn hello(&self) -> Arc<str> {
        let _boring_span = __boring_instrument::Span::enter("Greeter::hello");
        // … body …
    }
}
```

`Span` fires on normal return, early return, and panic unwind alike.  `main` additionally receives a `DumpGuard` that flushes results to disk even when a panic propagates to the top level:

```rust
fn main() {
    let _boring_dump = __boring_instrument::DumpGuard;   // dropped last → writes files
    let _boring_span = __boring_instrument::Span::enter("main");
    // …
}
```

> **Note** — `panic = "abort"` bypasses all destructors; the output files are not written on abort.  The default (`panic = "unwind"`) is unaffected.

#### Output files

Two files are written in the current working directory on program exit:

**`boring_coverage.json`** — per-function aggregated statistics, sorted alphabetically:

```json
{
  "Greeter::hello": {"calls": 1, "total_us": 66, "avg_us": 66},
  "add":            {"calls": 1, "total_us": 0,  "avg_us": 0},
  "fact":           {"calls": 6, "total_us": 24, "avg_us": 4},
  "main":           {"calls": 1, "total_us": 829,"avg_us": 829}
}
```

| Field | Description |
|-------|-------------|
| `calls` | Number of times the function was called |
| `total_us` | Cumulative wall-clock time across all calls (µs) |
| `avg_us` | Average wall-clock time per call (µs) |

**`boring_trace.json`** — all calls in [Chrome Trace Format](https://docs.google.com/document/d/1CvAClvFfyA5R-PhYUmn5OOQtYMH4h6I0nSsKchNAySU/), directly openable in **Perfetto** (`ui.perfetto.dev`) and **Speedscope** (`speedscope.app`):

```json
{
  "traceEvents": [
    {"name":"add", "ph":"X","ts":1781467928688709,"dur":0,  "pid":1,"tid":1,"cat":"boring"},
    {"name":"fact","ph":"X","ts":1781467928689060,"dur":14, "pid":1,"tid":1,"cat":"boring"},
    {"name":"main","ph":"X","ts":1781467928688708,"dur":383,"pid":1,"tid":1,"cat":"boring"}
  ],
  "displayTimeUnit": "ms"
}
```

| Field | Value |
|-------|-------|
| `name` | Function name (`Type::method` for methods) |
| `ph` | `"X"` — complete event (timestamp + duration in one record) |
| `ts` | Call entry timestamp — microseconds since Unix epoch |
| `dur` | Wall-clock duration of this specific call (µs) |
| `cat` | `"boring"` — filterable category in Perfetto |

To open in Perfetto: `ui.perfetto.dev` → *Open trace file* → `boring_trace.json`.  
To open in Speedscope: `speedscope.app` → drag and drop `boring_trace.json`.

---

### 32.5 `--compile` and `--rust-options` — single-pass build

By default `boring build` only generates the Cargo project — you then run `cargo build` yourself.  `--compile` fuses the two steps:

```sh
boring build --compile main.br          # transpile + cargo build (debug)
boring build --compile                  # same, using boring.toml
```

`--rust-options "<flags>"` passes extra arguments verbatim to `cargo build` and implies `--compile`:

```sh
boring build --rust-options "--release" main.br
boring build --rust-options "--release --features tracing"
boring build --rust-options "--release"   # project-mode via boring.toml
```

The flags are split on whitespace so a single quoted string covers multiple cargo arguments.

`--rust-options` is independent of `--sanitize`.  To enable a sanitizer and build in one step:

```sh
boring build --sanitize address --rust-options "+nightly build" main.br
```

Or keep the two steps separate when nightly is required — `boring build --sanitize` writes `.cargo/config.toml` and then you run `cargo +nightly run` manually.

### 32.6 Combining all debug tools

All flags are independent and composable:

```sh
boring build \
    --mode managed \
    --sanitize address \
    --instrument \
    main.br
cd main_rust && cargo +nightly run
```

With `--compile` the last two lines collapse into one when a sanitizer is not needed:

```sh
boring build \
    --mode managed \
    --instrument \
    --compile \
    main.br
```

This single command produces a binary that:
- Prints full stack traces on every panic (`RUST_BACKTRACE=1`)
- Reports the exact call site on panics (`#[track_caller]`)
- Writes `boring_coverage.json` + `boring_trace.json` on exit

| Flag | Cargo.toml dep | `.cargo/config.toml` | Toolchain |
|------|---------------|----------------------|-----------|
| `--mode managed` | — | `[env] RUST_BACKTRACE=1` | stable |
| `--sanitize` | — | `[build] rustflags + target` | **nightly** |
| `--instrument` | — | — | stable |
| `--compile` | — | — | stable |
| `--rust-options` | — | — | stable |

---

## 32. GPU Computing

Boring can target GPUs directly, alongside the standard Rust (CPU) backend: a `kernel Name:` struct declares device-resident state and dispatchable work, compiled by one of four GPU backends — `boring build --target cuda|rocm|metal|wgpu`. This chapter covers the two things that show up as soon as you write a kernel's fields: each backend's own numeric type system supports a narrower set of widths than the host-side types from [chapter 3](#3-data-types), and reading a `'unified`/`'global` field back from the GPU needs the `with` block from [chapter 21](#21-ownership-qualifiers) to avoid a transfer on every access. Everything else — `kernel` syntax, memory qualifiers, dispatch, atomics, multi-device — lives in the linked references below.

### Numeric type support per target

Each GPU backend's own numeric type system limits which widths a `kernel` struct field can use:

| Width | `--target wgpu` (WGSL) | `--target cuda` (CUDA C) | `--target rocm` (HIP C++) | `--target metal` (MSL) |
|-------|-------------------------|---------------------------|-----------------------------|--------------------------|
| 8-bit | not supported (compile error) | full support (`uint8_t`/`int8_t`) | full support (`uint8_t`/`int8_t`) | full support (`uchar`/`char`) |
| 16-bit | not supported (compile error) | full support | full support | full support (`ushort`/`short`) |
| 32-bit | full support (`i32`/`u32`) | full support | full support | full support (`int`/`uint`) |
| 64-bit | not supported (compile error) | full support | full support | not supported (compile error) |
| 128-bit | not supported (compile error) | supported via the non-standard `__int128` GCC/NVCC extension | supported via the non-standard `__int128` GCC/HIP-clang extension | not supported (compile error) |
| 16-bit float (`float16`) | full support when `SHADER_F16` is available (native `f16`) | full support (`__half`) | full support (`_Float16`) | full support (native `half`) |
| 32-bit float (`float32`) | full support (native `f32`) | full support (`float`) | full support (`float`) | full support (native `float`) |
| 64-bit float (`float64`/`float`) | not supported (compile error — no `f64` in WGSL at all) | full support (`double`) | full support (`double`) | not supported (compile error — MSL has no native `double`) |

WGSL has no native integer type below or above 32 bits, and no 64-bit float type at all; MSL has no native 64/128-bit integer and no native `double` (Apple GPUs historically lack native 64-bit ALU ops, for both integers and floats). ROCm's HIP C++ mirrors CUDA C's numeric type system (same underlying LLVM/Clang toolchain), so it has identical width support, floats included. Using an unsupported width — or `float64`/`float` on Metal or wgpu — on a kernel field produces a clear error at the point the type would be emitted, rather than silently mis-narrowing the data; use `float32` there instead.

### Inline kernels

For a one-off operation, an ordinary function can contain the GPU code
directly. `kernel(...)` is an expression block: values from the enclosing
function are captured automatically, GPU buffers declared inside it are
allocated before dispatch, and the last expression is its result. Like a
closure, an inline kernel does not use `return`.

```boring
pub req [float32]'kernel'unified scale_gpu(
    [float32]'kernel'global src,
    int n,
) throws:
    kernel(block = 256, grid = (n + 255) / 256):
        mut [float32]'unified dst = [0.0 for ..<n]

        let i = .thread.x + .block.x * .block_dim.x
        if i < n:
            dst[i] = src[i] * 2.0

        dst
```

The final expression must be a GPU buffer declared in the block, or a tuple
of such buffers. The result stays resident when the enclosing function has a
`'kernel'unified` or `'kernel'global` return type. `block` is required; `grid`,
`after`, and `priority` have the same semantics as a named-kernel dispatch.

The compiler lowers this form to a private anonymous `kernel` struct, its
constructor, a synchronous launch, and a final field read. Named
`kernel Name:` structs remain the appropriate form for reusable kernels,
generic kernels, helpers, or persistent state.

### `with` for GPU kernel fields — `'kernel'unified`, `'kernel'global`

A `kernel Name:` struct's `'unified`/`'global` field is read back from the GPU **on every single access** — `k.result[i]` inside a loop re-reads the *entire* buffer back from the GPU on every iteration. Binding the field through a `'kernel'unified`/`'kernel'global`-qualified alias and reading it inside a `with` block (see [chapter 21, Scoped access blocks — `with`](#scoped-access-blocks--with)) materializes it exactly once instead, however many times the block's body indexes it:

```boring
var k = VectorAdd(host_a, host_b)
kernel:
    k(block = 256)

let [int]'kernel'unified result = k.result   # compile-time alias — no transfer yet
with result:                              # `result` is `let`-bound -> read-only
    for i in 0..<n:
        print "c[{i}] = {result[i]}"      # readback happens once, here
```

This is purely additive — `k.result[i]` without an alias still works exactly as before, and is the right choice for a single access. The alias only pays off when the same field is read (or written) more than once in the same scope. A `mut`/`var`-bound alias follows the same read/write scan as `'actor`/`'guard`: mutating it inside the block (`result[i] = v`) writes the whole array back to the GPU once, at block close; a read-only block never does.

The `'kernel'unified`/`'kernel'global` annotation itself is optional here — it's inferred whenever the initializer is a bare `k.field` read on a tracked kernel instance whose field is actually declared `'unified`/`'global`, so `let result = k.result` behaves identically to the explicit form above:

```boring
let result = k.result   # qualifier inferred from k.result's own 'unified declaration
with result:
    for i in 0..<n:
        print "c[{i}] = {result[i]}"
```

A `'kernel'unified`/`'kernel'global`-qualified variable that is **not** initialized from a bare kernel-field read — an ordinary array literal or expression — is just a plain host array, freely indexed and assigned with no `with` wrapper required anywhere; the qualifier only matters once it's passed into a kernel constructor, which uploads it.

### Residency across a function boundary

Everything above works when the kernel is constructed and read back in the same scope. Residency also survives a **function-call boundary**: a function declared with a `'kernel'unified`/`'kernel'global` return type hands its result straight to the next call as a still-resident value, with no host round-trip in between — only the final consumer's `with` pays a real transfer:

```boring
req [float]'kernel'unified linear_gpu([float] x, [float] w, [float] b, int seq, int d_in, int d_out):
    mut k = Linear(x, w, b, seq, d_in, d_out)
    kernel:
        k(block = seq * d_out)
    k.y

req [float]'kernel'unified gelu_gpu([float] x, int n):
    mut k = Gelu(x)
    kernel:
        k(block = n)
    k.out

let fc = linear_gpu(h, w1, b1, 1, d, d * 4)   # dispatch, stays resident
let act = gelu_gpu(fc, d * 4)                  # fc consumed directly — no upload, no download
with act:
    print "act[0] = {act[0]}"                 # the only real device->host transfer in the chain
```

A parameter is only ever eligible for this zero-copy handoff when it's used *exclusively* as a kernel-constructor argument in the function's body — `x` above, in both functions; the block size instead comes from an ordinary `int` parameter (`n`, `d * 4`), which is why `gelu_gpu` doesn't read `x.length`. A parameter used more richly than that (indexed, measured, passed elsewhere) keeps the ordinary host-array behavior for that one parameter — no speedup, but no error either. The `'kernel'unified`/`'kernel'global` annotation on `let fc`/`let act` is optional here too, inferred the same way as the same-scope case.

A resident value can also be retained in a struct field. Declare the field as
`[T]'kernel'unified` or `[T]'kernel'global`; constructing it from a resident return preserves the
device buffer, while constructing it from a plain `[T]` stores a host value that is uploaded
on first GPU use. Reading the field for another GPU call clones only the device-buffer handle:

```boring
struct Layer:
    [float32]'kernel'unified weights

let layer = Layer(upload_gpu(host_weights, n))
let y = linear_gpu(layer.weights, x, n)  # no weight download or re-upload
```

Arrays and nested structs work the same way, so a model can own `[Layer]` and keep all of its
weights resident for its lifetime. Use `with layer.weights:` for host element access.

A `mut` kernel field initialized from an `init` parameter is a **copy** of the argument (for a resident array the wrapper copies the device buffer), so a kernel write to it is not visible to the caller unless the field itself is returned (`k.a`, or `(k.a, k.out)` for two outputs). `boring build` and `boring run` warn when such a write can never be observed; see [GPU computing](gpu-module.html#warning-writing-to-a-copy-that-nobody-reads).

> Same-scope materialization, cross-function residency, and resident struct fields are implemented on the GPU host targets. See [Scoped Access Blocks](scoped-access-blocks.html) for the generated-code design and current backend limitations.

### Further reading

**[GPU computing — language reference](gpu-module.html)**
Complete GPU language reference: `kernel` struct syntax, const generic kernel declarations (`kernel Blur<int N>:`), memory qualifiers and inference rules, dispatch, the `Device` type, atomics, multi-device dispatch, `after =` ordering, and simulation mode and profiles.

**[CUDA backend](cuda-module.html)**
CUDA codegen internals: generated file layout, `cudarc` host API, PTX compilation via `build.rs`, Boring construct to CUDA C mapping, and known limitations.

**[ROCm backend](rocm-backend.html)**
AMD GPU target (`boring build --target rocm`): HIP C++ device codegen (near-identical to CUDA C), hand-rolled HIP FFI host API (no `cudarc`-equivalent crate exists for ROCm), `hipcc --genco` code-object compilation, and limitations vs CUDA.

**[Metal backend](metal-backend.html)**
macOS GPU target (`boring build --target metal`): qualifier → MSL address space mapping, built-in substitution, runtime MSL compilation via `newLibraryWithSource`, limitations vs CUDA.

**[wgpu backend](wgpu-backend.html)**
Cross-platform GPU target (`boring build --target wgpu`): runs on DirectX 12 (Windows), Vulkan (Windows / Linux), and Metal (macOS) — no NVIDIA GPU or external toolchain required. Covers qualifier → WGSL mapping, pipeline overrides for dynamic workgroup size, generic kernel monomorphisation, and limitations vs CUDA.

**[GPU display](gpu-display.html)**
Live GPU rendering to a native OS window: `'surface` pixel buffer, `Screen` object, input handling, and the `kernel: loop:` render loop. Metal, wgpu, CUDA, ROCm, and CPU SIMD are implemented; interpreter simulation is pending.

**[Warp-level primitives](warp-level-primitives.html)**
`.warp.*` — warp/wavefront/SIMD-group/subgroup built-ins (`size`, `lane`, `sync()`, `shuffle_down/up/xor/shuffle`) for intra-warp reductions that skip the shared-memory round-trip and block barrier a full `sync` costs. Per-backend mapping, the wgpu real-subgroup/shared-memory-emulated fallback split, and the divergent-branch mask caveat.

---

## 33. Dependency Injection

Two attributes, `@inject` and `@provide`, let one piece of code depend on *an abstraction* (a trait) and have some other, possibly distant code — a different file, a different `boring.toml` project, a test — supply the concrete implementation, without the dependent code naming the concrete type or every intermediate caller threading it through by hand. This is dependency injection / inversion of control in the conventional sense (Spring, Guice/Dagger, Swift's `Dependencies`), fitted to a language with no runtime reflection: resolution happens once, at compile time, by rewriting the same omit-and-default-fall-back mechanism [chapter 8](#8-structs) already uses for defaulted constructor parameters — no container, no runtime type registry, no annotation processor. A third, independent attribute, `@singleton`, provides general-purpose function-result memoization that dependency injection builds on but that has nothing to do with DI on its own.

### 1. `@inject` — a field attribute

```boring
trait NetworkClient:
    req [byte] fetch(string url) throws

struct UserRepository:
    @inject
    NetworkClient'shared client

    req [User] fetchUsers() throws:
        client.fetch("/users")
```

`@inject` decorates a struct field whose type is written exactly as it would be without DI at all — an explicit `NetworkClient'shared`, or (in the cases below) a bare `NetworkClient`. It never introduces its own representation and never appears inside the `'`-tick qualifier chain — it sits outside the qualifier system entirely, the same way `@serde(rename = ...)` decorates a field without altering its type ([chapter 24](#24-attributes)).

`@inject` marks the field's constructor argument as **resolved, not supplied**: it becomes optional, exactly like an ordinary defaulted parameter (`init(float radius = 1.0)`), except the default expression is a compiler-synthesized call to the one resolved provider rather than something you wrote. A struct with an `@inject` field cannot also declare its own hand-written `init` — the whole point is that this field doesn't need one.

Whether the field's own qualifier must be written explicitly, or can be left bare and copied from the provider, depends on whether the matched provider is `@singleton` (§4):

- **Explicit field, `@singleton` provider** — a real compatibility check: the provider's declared return-type qualifier must match the field's written one exactly, or it's a compile error naming both sides ("`client` is declared `NetworkClient'actor`, but the only visible provider (`networkClient`) returns `NetworkClient'shared`") — there's only one physical instance in play, so this is the only shape it can take.
- **Explicit field, transient (non-`@singleton`) provider** — no check at all: the field's own qualifier just decides how the freshly-constructed value gets wrapped at that call site (`Box::new`, `Arc::new`, …), the same as any other constructor call assigned to a qualified binding.
- **Bare field, `@singleton` provider** — the field's type is copied verbatim from the provider's own return type, skipping ordinary usage-based qualifier inference ([chapter 30](#30-qualifier-inference)) entirely — there's only one representation the shared value could ever have.
- **Bare field, transient provider, trait base type, provider also returns that trait bare** — accepted: a bare trait field is always `Box<dyn Trait>` (a trait object is unsized, so there is no other representation), a fixed rule rather than an inference outcome.
- **Bare field, transient provider, any other shape** (a plain struct/generic base type, or a trait whose only visible provider returns it already qualified) — currently rejected, requiring an explicit qualifier instead. This is a real transpiler gap, not a design restriction: a defaulted `init` parameter's call-site value is rendered before qualifier inference has decided the field's final representation, so there's nothing yet to wrap the default expression in.

### 2. Accepted qualifiers: `'shared`/`'actor`/`'guard`/`'observed`/`'static` always, `'owned` only without `@singleton`

An `@inject`-site's resolved type must be one of `'shared`, `'actor`, `'guard`, `'observed` (layered on `'actor`/`'guard`, per [chapter 21](#observed--a-composable-sharingnotification-suffix)), `'static`, or — only for a transient (non-`@singleton`) provider — `'owned`. `'weak` is never accepted (a dependency has to guarantee it stays alive). `'inline` and bare scalars are hard errors: `@inject` almost always keys on a trait, and `dyn Trait` is unsized (no `'inline`, no-indirection representation exists for it at all); a scalar has nothing for DI to abstract over (no varying implementation, nothing worth sharing) — an ordinary defaulted parameter already covers that case with none of this machinery.

`'owned` is rejected specifically when the matched provider is `@singleton` — a `Box<T>` is exclusive by definition and cannot back more than one holder, exactly like `@singleton` + `'owned` is already rejected on any function ([chapter 24](#24-attributes)). Without `@singleton`, `'owned` is the natural qualifier for a genuinely transient dependency: a fresh, per-resolution instance, never shared.

**`'static` must always be written explicitly, even against a `@singleton` provider that itself returns `'static`** — the one exception to "bare copies the provider verbatim." A provider can live in a different project than the `@inject` site consuming it, and `'static` carries two consequences a reader standing at a bare field would otherwise have no way to see: it needs its own construction site upstream (already covered — a `@provide`-attributed function body is a legal `'static`-construction site, no grammar change needed), and it breaks the test-substitution override below (`UserRepository(client = MockNetworkClient())` doesn't typecheck when `client` is `NetworkClient'static`, since a value passed into a `'static` parameter must itself already be `'static`-typed — the mock would have to be declared at a legal `'static` site first). Reach for `'static` under `@inject` only for a dependency that genuinely never needs substituting in a test (a parsed embedded resource, an immutable constant table); `'shared` remains the better default otherwise.

### 3. `@provide` — a function attribute

```boring
struct RealNetworkClient as NetworkClient:
    req [byte] fetch(string url) throws:
        ...

@provide
@singleton
NetworkClient'shared networkClient():
    RealNetworkClient()
```

`@provide` decorates an ordinary, already-existing Boring function declaration (the return-type-first form, [chapter 5](#5-functions)) — no new declaration kind. It registers the function's return type (and `id`, if given — §5) as the one resolution source for that binding, visible program-wide, including across `[deps]` project boundaries, using the same visibility the compiler already resolves `use <name>.xxx` and trait impls against ([chapter 15](#15-modules)). Top-level only — nested inside another function's body would reintroduce a "conditionally registered at runtime" flavor this design avoids.

**`@provide` requires `pub`.** A `@provide`-attributed function that isn't also `pub` is a compile error — a private, module-only provider has no legitimate use case, since `@provide`'s whole reason to exist is to be found by `@inject` sites that don't know its concrete declaration. A helper genuinely meant to stay internal simply shouldn't carry `@provide` at all; it can still be called *by* a `pub @provide` function.

`@provide` takes one optional named argument, `id` (§5). Memoized/shared scope is a separate, stackable attribute, `@singleton` (§4) — not an argument of `@provide`, since it has meaning independent of DI.

### 4. `@singleton` — general-purpose memoization, DI-independent

By default, a `@provide`-attributed function's body runs exactly like any other function call — fresh, every time an `@inject` site resolves against it. This is genuinely transient scope, and it's why `'owned` (§2) is legal here: a fresh `Box<T>` on every call is exactly what `'owned` already means.

`@singleton` opts into the opposite: it's legal on **any** function, `@provide`-attributed or not, and has nothing to do with DI specifically:

```boring
@singleton
def string expensiveGreeting():
    print "computing the greeting (only once, ever)"
    "hello"
```

It memoizes the function's result behind a compiler-synthesized `LazyLock`: the body runs *at most once*, the first time the function is called from anywhere — an `@inject` site resolving it, or ordinary code calling it directly by name — and every subsequent call, from anywhere, gets a clone/reference to that same instance. Construction is lazy (first-use), never eager (at startup): this avoids constructing a provider a given run never actually touches, and it sidesteps provider-to-provider ordering entirely (a provider whose body needs another `@singleton` value just triggers that one's own on-demand construction, the same mechanism that already resolves ordinary function-call dependencies) rather than requiring a topological sort before startup. Genuine cycles are still caught at compile time (§7) regardless.

`@singleton` requires its function's return type to be a qualifier that supports more than one reader — `'shared`/`'actor`/`'guard`/`'observed` (or, redundantly, `'static`) — never `'owned`, which is exclusive by definition. Rejected outright under `--linux` (too low-level for the dynamic dispatch this assumes) and under `--threading single` when the return type resolves to a non-`Sync` form.

Transient dependencies (a per-request DTO, a fresh per-screen view model) are simply `@provide`-attributed functions without `@singleton`, using `'owned` (or a non-singleton `'shared`/`'actor`/`'guard`/`'observed`, for Arc-style cheap cloning without cross-consumer sharing) — no special casing needed.

### 5. Multiple implementations of one interface — supertraits or `id`

When two bindings are genuinely different concepts (an audit trail versus debug output are different *kinds* of logger, not two configurations of one), a marker sub-trait needs no new syntax:

```boring
trait Logger:
    req void log(string msg)

trait AuditLogger as Logger:      # supertrait — no new members, just a distinct identity
trait DebugLogger as Logger:

@provide
@singleton
AuditLogger'shared auditLogger(): FileAuditLogger()

struct PaymentService:
    @inject
    AuditLogger'shared audit     # unambiguous — resolves against AuditLogger's own provider
```

When the bindings are the same concept, just multiple instances or configurations of it (three database shards, one client per environment), `@inject`/`@provide` also take an `id` argument:

```boring
trait Database:
    req [Row] query(string sql) throws

@provide(id = "primary")
@singleton
Database'shared primaryDb(): PostgresDatabase(host = "primary.internal")

@provide(id = "replica")
@singleton
Database'shared replicaDb(): PostgresDatabase(host = "replica.internal")

struct ReportGenerator:
    @inject(id = "replica")
    Database'shared db     # resolves against replicaDb() specifically
```

The resolution key becomes **(base type, `id`)** — an `@inject` with no `id` only ever matches a `@provide` with no `id`, and vice versa. `id` must be a compile-time string literal on both sides, never a computed expression — the same "no runtime name lookup" guardrail that keeps this whole mechanism free of Spring-style reflective resolution.

### 6. Test/build substitution — a labeled constructor argument, or `@provide(env = "...")`

Because an `@inject`-annotated field is exactly an omittable, defaulted constructor argument, overriding it for a specific test is already expressible with an ordinary named-argument call:

```boring
test "fetchUsers hits the network client":
    let repo = UserRepository(client = MockNetworkClient(canned = [...]))
    let users = repo.fetchUsers()
    assert users.length == 1
```

No mock container, no test-only module class — the override is a plain, visible constructor argument at the exact call site the test controls. This only reaches a dependency of the exact object the test constructs directly (see §2's `'static` caveat for the one qualifier it doesn't work for as shown).

For a dependency several constructions deep, resolved by code the test never calls directly, `@provide` takes one more optional argument, `env` — a free-form compile-time string naming the build it applies to (`"test"`, `"debug"`, `"preprod-redhat"`, or anything project-specific; Boring never parses or structures it, exactly like `id`). An `env`-tagged provider **replaces** the plain one for its `(type, id)` pair whenever the compiler is invoked for that exact environment:

```boring
# --- production code ---
@provide
@singleton
AuditLogger'shared auditLogger(): FileAuditLogger()   # the default — every build not overridden below

# --- test file ---
@provide(env = "test")
AuditLogger'shared testAuditLogger(): MockAuditLogger()
```

An `env`-matching provider outranks a plain, env-less one for the same `(type, id)`; two candidates at the same rank (two plain providers, or two matching the same `env` string) still hit the ordinary ambiguous-provider error. This is a compile-time swap of the registry for that build, not a runtime ambient override — no push/pop scope stack, nothing active only "during one test." The compiler learns the current environment from a `--env <value>` flag, accepted by both `boring build` and `boring run`, independent of Cargo/Rust build profiles or `#[cfg(test)]`.

### 7. Transitive resolution and cycles

A `@provide`-attributed function's body is ordinary code — if the concrete type it constructs itself has `@inject` fields, those resolve recursively at *that* construction:

```boring
struct RealNetworkClient as NetworkClient:
    @inject
    Logger'shared logger        # resolved when RealNetworkClient() runs, wherever that happens
    string baseUrl

@provide
@singleton
NetworkClient'shared networkClient():
    RealNetworkClient(baseUrl = "https://api.example.com")
    # `logger` is not passed here — it resolves on its own, recursively
```

A cycle (the provider for `A` needs a `B`-typed `@inject` field, the one for `B` needs an `A`-typed one back) is a compile error, reported as the full chain (`provideA -> provideB -> provideA`), not just "cycle detected." Detection is best-effort: an edge in the dependency graph only exists where a provider's body is a bare constructor-call tail expression — a cycle hidden behind a more elaborate provider body (an `if`/`match`, an intermediate variable) isn't caught. Sound-by-omission, never a false positive.

### Scope: which files and projects `@inject`/`@provide` see each other across

A provider is visible to an `@inject` site when it's declared in the entry file itself, in a same-project sibling file reached via a bare `use <name>` ([chapter 15](#15-modules)), or in a `boring.toml` `[deps]` project reached via a dep-qualified `use <name>.xxx`. Either way this only widens the *provider registry* — the other file's own content is scanned read-only for `@provide`/trait declarations, never rewritten. **A struct declared only in that other file or project, with its own `@inject` field, does not get that field resolved** — only a struct declared in the file actually being compiled (the entry file) has its `@inject` fields desugared. Write providers your entry file's own structs can reach; keep a struct that needs `@inject` in the same file (or inline it) rather than importing it from a sibling/dependency file expecting its `@inject` fields to already be wired up.

### Illustrative Rust equivalent

Following the `RealNetworkClient`/`UserRepository` example above, assuming `networkClient()` is `@provide` + `@singleton`:

```rust
static NETWORK_CLIENT: std::sync::LazyLock<Arc<dyn NetworkClient>> =
    std::sync::LazyLock::new(|| Arc::new(RealNetworkClient::new(/* logger resolved here */)) as Arc<dyn NetworkClient>);

fn network_client() -> Arc<dyn NetworkClient> { NETWORK_CLIENT.clone() }

struct UserRepository { client: Arc<dyn NetworkClient> }
impl UserRepository {
    pub fn new() -> Self { UserRepository { client: network_client() } }
    pub fn new_with(client: Arc<dyn NetworkClient>) -> Self { UserRepository { client } }
}
```

Two constructors fall out exactly the way an ordinary defaulted parameter already generates one call-site path for "omitted" and one for "supplied" — `@inject` is the same mechanism with a synthesized default, not a special case of the codegen. A plain `NetworkClient client` field with **no** `@inject` above it never becomes DI-resolved just because a matching `@provide` function happens to exist somewhere in the program — the attribute must always be written for resolution to happen at all.

---

## 34. Entity Component System (ECS)

Boring treats ECS (Entity Component System) as a first-class language citizen, lowering directly to high-performance archetype ECS architectures such as Bevy ECS.

This chapter is the language reference; the full design and the generated Bevy code for each construct are in [`docs/ecs.md`](ecs.md).

### Core Principles
1. **Zero Boilerplate**: No manual generic wrappers (`Query<(&Transform, &Velocity)>`, `Res<Time>`, `ResMut<Score>`), manual iterators, or system parameter wiring.
2. **Pure Value Types (`data`)**: Pure data structures without pointer or reference overhead (`'actor`, `'shared`), maximizing CPU cache locality and enabling safe parallel execution.
3. **Explicit Components (`@component data`)**: Components are declared with `@component data`, ensuring cache-optimal storage.
4. **Global Resources (`@resource`) & Direct Signatures**: Global state is declared simply with `@resource`, accessible and mutable like standard variables (`score += 10`) and passed cleanly into signatures (`Score score`, `mut Score score`).
5. **Universal Systems (`def` / `req` with `where`)**: Systems operate across matching entities and components using standard function syntax.
6. **Inline Queries (`query`)**: Zero-allocation query views (`query (Entity, Transform) where Brick`) and entity fetchers (`query single`, `query first`, `query any`).
7. **Ambient Context & Infrastructure**: Access system services (`time.delta`, `input.pressed`, `commands.spawn`, resources) directly, with qualified fallbacks (`ecs.time`, `ecs.input`, `resource.<name>`) when shadowed by local variables.
8. **Unified ECS Modules (`use ecs.<module>`)**: Clean modular imports for specialized subsystems (`use ecs.asset...`, `use ecs.input...`).

### 1. Components: `@component data`

Components represent data attached to entities:

```boring
@component
pub data Position:
    float x = 0.0
    float y = 0.0

@component
pub data Velocity:
    float dx = 0.0
    float dy = 0.0

# Zero-sized unit tag component (0 bytes, used for archetype filtering)
@component
pub data Frozen: pass
```

### 2. Global Resources: `@resource`

Global state is declared using `@resource` on variables or data types:

```boring
@resource
var int score = 0

@resource
float gravity = -9.81

@resource
data GameConfig:
    var int max_players = 4
```

In any system, global resources can be read and mutated directly, or passed cleanly in system signatures:

```boring
def kill_enemy(Enemy e) where e.is_dead:
    score += 10
    despawn()

def update_scoreboard(Score score, mut TextUiWriter writer):
    let score_root = query single entity where (ScoreboardUi, Text)
    writer.text(score_root, 1).pointee = "{score.count}".to_string()
```

### 3. Systems: `def` and `req` with `where`

Systems are declared with standard function keywords `def` (mutating systems) or `req` (read-only systems), along with optional `where` filter clauses.

#### Method Systems on Components
When a system primarily modifies or queries a single component, define it directly inside the `data` declaration:

```boring
@component
pub data Position:
    float x
    float y

    @schedule(Update)
    def movement(Velocity vel) where not Frozen:
        self.x += vel.dx * time.delta
        self.y += vel.dy * time.delta
```

- In Boring, the keyword defines the receiver's mutability: `def` automatically provides a mutable `self` (`&mut Position`), while `req` provides a read-only `self` (`&Position`). Explicit `mut self` is neither needed nor valid syntax.
- Secondary required components are listed in the parameter list (`(Velocity vel)`).
- The `self` parameter can be omitted from the signature or written as `self`.
- Read-only systems on the component receiver use `req movement(Velocity vel): ...`.

#### Top-Level Systems
For mediator systems operating across multiple distinct components or system lifecycle events:

```boring
# Physics mediator system
def apply_velocity(mut Position pos, Velocity vel) where not Frozen:
    pos.x += vel.dx * time.delta
    pos.y += vel.dy * time.delta

# Startup system (runs once when the world initializes, commands is ambient)
@schedule(Startup)
def setup_world():
    commands.spawn((Position(x = 0.0, y = 0.0), Velocity(dx = 10.0, dy = 5.0)))

# Entity lifecycle system
def death_check(Health h) where h.current <= 0:
    despawn()
```

### 4. Inline Query Expressions: `query`

Inside systems, the `query` keyword performs entity fetches and produces zero-allocation iterable views:

```boring
# Iterable view over all matching entities (O(1) .isEmpty(), for loop):
let bricks = query (Entity, Transform) where Brick
let all_bricks = query all (Entity, Transform) where Brick

# Single matching entity (strict or optional):
mut ball = query single (mut Velocity, Transform) where Ball
let maybe_bonus = query single? (Transform) where Bonus

# First matching entity:
let leader = query first (Entity, Transform) where Player

# Boolean existence check:
if query any where Ball:
    print("Ball is active")
```

### 5. Scheduling & State: `@schedule` and `@state`

- `@schedule(...)`: Determines the execution phase. Supported schedules include `Startup`, `FixedUpdate`, `Update` (default), `PostUpdate`, and `Render`.
- `@state(...)`: Restricts system execution to a specific application or game state (e.g. `@state(GameState.Playing)`).

### 6. Filtering with `where`

The `where` clause specifies archetype constraints:
- **Component presence**: `where Player` $\rightarrow$ `With<Player>`
- **Component absence**: `where not Frozen` $\rightarrow$ `Without<Frozen>`
- **Conjunction**: `where Player and not Frozen` — any number of presence/absence/added/changed terms, implicitly AND'ed together.
- **Change detection**: `where changed Transform` $\rightarrow$ `Changed<Transform>`
- **Addition detection**: `where added Enemy` $\rightarrow$ `Added<Enemy>`

`where` is conjunctive only today: no `or`, no parenthesized grouping (`not (Frozen or Stunned)`), and no value-based conditions (`where health.current <= 0`). Filter on component presence/absence/added/changed here, and check values with an ordinary `if` once inside the system body.

### 7. Ambient Context & Conflict Disambiguation

Inside systems, Boring automatically detects and injects infrastructure services (`time`, `input`, `commands`, and `@resource` variables) directly by name without forcing extra signature parameters:

| Expression | Meaning | Rust/Bevy Target |
|---|---|---|
| `time.delta` / `time.deltaSecs()` | Frame delta time in seconds | `(time.delta_secs() as f64)` |
| `time.elapsed` / `time.elapsedSecs()` | Total elapsed simulation time | `time.elapsed_secs_f64()` |
| `input.pressed(...)` | Key / button held state | `input.pressed(...)` |
| `input.justPressed(...)` | Key pressed this frame | `input.just_pressed(...)` |
| `input.justReleased(...)` | Key released this frame | `input.just_released(...)` |
| `commands.spawn(...)` | Spawns a new entity with components | `commands.spawn(...)` |
| `commands.entity(e).despawn()` | Despawns a specific entity | `commands.entity(e).despawn()` |
| `<resource_name>` (e.g. `score += 10`) | Direct access to an `@resource` variable | `res_score.0 += 10` via `ResMut` |
| `entity` | ID of the current entity in query loop | `Entity` |
| `despawn()` | Despawns the current entity in query loop | `commands.entity(__entity).despawn()` |

Boring methods and fields use `camelCase` by convention (`justPressed(...)`, `deltaSecs()`, `elapsedSecs()`). The Boring transpiler automatically maps `camelCase` to Rust's `snake_case` (`just_pressed(...)`, `delta_secs()`). Both casings are accepted.

If a local variable shadows an ambient service (such as a local variable named `time`, `input`, or `score`), the local variable takes precedence. You can qualify the ambient access using:
- Current Entity: `ecs.entity`
- Current Entity Despawn: `ecs.despawn()`
- Resources: `resource.<name>` or `ecs.resource.<name>`
- Time: `ecs.time.delta`
- Input: `ecs.input.pressed(...)`
- Commands: `ecs.commands.spawn(...)`

Legacy leading-dot syntax (`.entity`, `.despawn()`, `.time`, `.input`, `.commands`, `.resource.<name>`) remains supported for backward compatibility.

### 7. Game Framework: `@game`

To write 100% native Boring games without any Bevy boilerplate (`App.new()`, `use bevy`, plugins, manual main loop), Boring provides the `@game` decorator on a `data` or `struct`:

```boring
@game
pub data Breakout:
    string title = "Breakout!"
    int width = 800
    int height = 600
    Color clear_color = Color.srgb(0.9, 0.9, 0.9)
```

- **Automatic Application Bootstrap**: Synthesizes `pub fn build_app() -> App` and `fn main() { build_app().run(); }`.
- **Default 2D Camera**: Automatically spawns a default 2D camera (`Camera2D`) if no camera is spawned in startup systems.
- **Automatic System & Resource Scheduling**: Queries and systems with `@schedule(Startup)`, `@schedule(Update)` (or defaulting to Update), and `@schedule(FixedUpdate)` are automatically wired into their corresponding schedules.
- **Standard Components & Ergonomics**: Built-in `Transform` offers direct coordinate access (`transform.x`, `transform.y`, `transform.z` mapped to `.translation.x/y/z` as `f32`), alongside `Sprite` and `Camera2D` aliases.


---

## Further Reading

The following documents cover topics in greater depth or address areas still under active design.

### Ownership and qualifiers

**[Qualifiers — Complete Reference](qualifiers.html)**
All ownership qualifiers (`'inline`, `'owned`, `'shared`, `'actor`, `'guard`, `'atomic`, `'weak`): semantics, Rust mapping, thread-safety, move semantics, qualifier upgrade coercions (`'inline`→`'owned`→`'shared`→`'actor`), parameter passing, zero-annotation inference algorithm, `'atomic`'s type-compatibility table and operation mapping, the automatic `'actor`/`'guard`→`'atomic` promotion pass, and known limitations.

**[Binding and mutability](binding-mutability.html)**
Deep dive into the three binding forms (`let` / `mut` / `var`), their interaction with qualifiers, and how they map to Rust's ownership and mutability model.

**[Multi-target builds](multi-target.html)**
`boring build --target all` / `--target cuda,metal`: several backends in one binary, benchmarked and ranked at start-up, with `BORING_BACKEND`/`BORING_BENCH` controls.

**[Scoped Access Blocks — `with`](scoped-access-blocks.html)**
Full design and implementation notes for `with` — see [chapter 21](#scoped-access-blocks--with) above for the `'actor`/`'guard` per-block locking language reference, and [chapter 32, GPU Computing](#32-gpu-computing) for GPU materialization, function-boundary residency, and resident struct fields. These features are implemented on the GPU host targets; the design document records the generated Rust and current backend limitations.

### Types and arrays

**[Fixed-width floating-point types](float-width-types.html)**
The precise `float16`/`float32`/`float64` type model, aliases, literal inference, casts, host mappings, and per-backend support.

**[Fixed-point types](fixed-point-types.html)**
The implemented `fixedN_M`/`ufixedN_M` formats, arithmetic and conversion semantics, interpreter/transpiler coverage, GPU support, and remaining width limitations.

**[Labeled multi-dimensional arrays](array-multidim-types.html)**
Array shape syntax, axis labels, indexing and layout, type checking, and backend mappings.

### Compilation targets

**[Rust-for-Linux target](linux-target.html)**
`boring build --linux`: type mapping in `no_std`, errno-based error handling, `task def` as workqueue work items, const-generic and heap-allocated channels, sequential and async streams, and the kernel emission backend architecture.

**[Transpilation Modes](transpilation-modes.html)**
The two orthogonal flags (`--threading` and `--mode`) that control memory management and concurrency in the standard Rust backend: `single` vs `multi`, `managed` vs `strict`.

**[GPU language reference](gpu-module.html)**
Portable kernel syntax, memory qualifiers, dispatch, synchronization, atomics, simulation profiles, and the safety model shared by GPU backends.

Backend-specific behavior is documented separately for [CUDA](cuda-module.html), [ROCm](rocm-backend.html), [Metal](metal-backend.html), [wgpu](wgpu-backend.html), and [CPU SIMD](simd-backend.html). See also [GPU display](gpu-display.html), [warp-level primitives](warp-level-primitives.html), and [tensor operations](tensor-operations.html).

### Language internals

**[Cross-project code sharing](cross-project-code-sharing-gap.html)**
The implemented `[deps]` and embedded-stdlib model, its resolution rules, and the limitations that remain compared with a package manager.

### Design drafts and exploration

**[Library Distribution Model](library-distribution.html)**
**Draft.** An exploration of source distribution, generated Rust, ABI constraints, and possible interface files. It is not a shipped package-format specification.
