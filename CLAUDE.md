# Boring — language quick reference for Claude

Boring is a high-level language that transpiles to Rust. Source files use `.br` extension.

## Core syntax rules

- Type is written **before** the name: `let int x = 42`
- Qualifier is written **after** the type: `let int'inline x = 42`
- Qualifier after variable name when type is inferred: `let x'inline = 42`
- Indentation-based blocks (Python-style), no braces
- `#` for comments

## Variables

```boring
let x = 42              # immutable binding, immutable instance
var x = 42              # rebindable, NOT content-mutable (mut ≠ implied)

struct Counter:
    var int value = 0
mut c = Counter(0)      # fixed binding, content-mutable instance
var mut c2 = Counter(0) # rebindable AND content-mutable
```

`mut`/`var mut` attach to the **type**, not just the binding keyword (see
[book.md](docs/book.md#mut-composes-into-any-type-position)) — this is what lets `mut`
compose into tuple slots, struct fields, array/dict elements, and borrows
(`mut Type&`), not just a bare local. `mut` on a scalar (`mut int x`) is a
checker error: primitives have no `def` methods for it to unlock — use `var`
for a rebindable scalar.

## Functions

```boring
def greet(string name):         # void, def required
    print "Hello, {name}!"

int add(int a, int b):          # return type present, def optional
    a + b

def int add(int a, int b):      # explicit def, equivalent
    a + b

def mut T foo():                # returns a mutable instance
req mut T get():                # read-only method, returns a mutable instance
```

- `req` — read-only method, callable on `let` and `var` bindings → `&self`
- `def` — mutating method, callable on `var` bindings only → `&mut self`
- `def mut` / `req mut` — the `mut` after the keyword applies to the **return value**, not `self`
- Bare field access inside a method resolves to `self.field` automatically, but calling another method of the same struct does **not** — write `self.other_method(...)` explicitly, or `boring build` rejects the bare call with a diagnostic naming the `self.` fix (see [book.md](docs/book.md#implicit-self)).

### Parameter passing

- **Structs, enums, arrays, dicts, sets** — always passed by reference (`&T`) automatically. Never write `&`. The caller keeps ownership.
- **Primitives** (`int`, `float`, `bool`, `uint`) — passed by value (Copy types), no overhead.
- **`var` param** — passes `&mut T`; changes are visible at the call site.
- **`T&` explicit borrow** — advanced only; needed only for explicit lifetime annotations.

## Structs

```boring
struct Point:
    float x
    float y

struct Counter:
    var int value = 0       # var field = mutable

    def inc():
        value += 1
```

Fields get the same `let`/`mut`/`var`/`var mut` four-way as local bindings
([book.md](docs/book.md#mutable-fields)) — `mutable` (`var`) controls **reassignment**
(`self.field = x`), independently of **content mutation** (`self.field.method()`),
which comes from the field's own type carrying `mut`:

```boring
struct Outer:
    let Point a         # neither reassignable nor content-mutable
    mut Point b         # content-mutable only: o.b.move_to(...) OK, o.b = ... error
    var Point c         # reassignable only: o.c = ... OK, o.c.move_to(...) error
    var mut Point d     # both

mut o = Outer(...)      # reading/writing ANY field also needs `o` itself
                         # declared mut/var mut — a plain `let`/`var o` blocks
                         # every field access above regardless of the field's own keyword
```

## Binding × mutability (scalars)

`mut` on a primitive (`int`, `uint`, `float`, `bool`) is a **checker error** — there are no `def` methods on a scalar for `mut` to unlock, and (per [book.md](docs/book.md#fixed-mutable-bindings--mut)) `mut` never silently degrades to `var`. Use `var` for a rebindable scalar. (Retired: the historical "`mut` ≡ `var` for scalars" shortcut this section used to document.)

## Ownership qualifiers

| Qualifier | Rust impl | Mutable | Notes |
|---|---|---|---|
| `'shared` | `Rc<T>` / `Arc<T>` | no | immutable shared ref |
| `'actor` | `Rc<RefCell<T>>` / `Arc<Mutex<T>>` | yes | interior mutability |
| `'guard` | `Mutex<T>` / `RwLock<T>` | under lock | |
| `'inline` | `T` | neutral | no indirection (Rust default) |
| `'owned` | `Box<T>` | neutral | exclusive heap ownership |
| `'new` | `Box`/`Arc`/`Arc<Mutex>`/`Arc<RwLock>`<`T`> | neutral | candidate-set qualifier — any indirection, inferred (`'inline` excluded) |

```boring
let Counter'actor c = Counter(0)
let int'inline n = 10
```

### `'observed` — composable sharing/notification suffix

Chains onto a base qualifier, same shape as `'actor'task`/`'actor'weak`: `T'inline'observed`, `T'owned'observed`, `T'actor'observed`, `T'guard'observed` are all valid; `T'shared'observed` is a compile error (`'shared` has no interior mutability to notify about). Bare `T'observed` (no base written) resolves via qualifier inference — multi-owner usage → `'actor'observed`, else the size threshold decides `'inline'observed` vs `'owned'observed`, same as a bare struct.

Method calls dispatch **transparently**, exactly like a bare `'actor`/`'guard` value already does elsewhere in Boring (`c.increment()` → `c.lock().unwrap().increment()`, no explicit step) — `'observed` piggybacks on that same convention and additionally notifies subscribers afterward:

```boring
struct FormModel:
    var string name = ""
    def setName(string s): name = s

mut FormModel'actor'observed model = FormModel()
let sub = model.subscribe((obj):
    print "changed"
)
model.setName("Ada")         # prints "changed" — locks, calls, unlocks, THEN notifies
model.value.setName("Ada")   # renames silently — `.value` is the explicit escape
                              # hatch that skips notification even for a mutation
# sub's Drop unsubscribes automatically when it goes out of scope.
```

`subscribe()`'s callback takes exactly one parameter — a *reference* to the same observed value (`obj` above), supplied fresh at each notification, never a zero-argument closure: this lets a subscriber read `obj.value` without ever needing to separately capture `model` itself (a real Rust lifetime problem when `subscribe()` is called from inside a method of the type that owns the observed field). It's a reference rather than a clone because `'inline'observed`/`'owned'observed` have no shareable handle to clone in the first place.

`mut`/`var mut` requirements to call a `def` method (direct or through `.value`) follow the base qualifier's own row in "Binding × mutability" below — no exception for `'observed`. Scope: local `let`/`mut`/`var` bindings, struct fields, function/method parameters, and return types. A bare (no explicit base) `'observed` field/parameter/return type defaults straight to `'actor'observed` — simpler than a bare local's own usage-based inference, since a field/param/return has no single-body usage signal of its own to analyze. See [book.md](docs/book.md#observed--a-composable-sharingnotification-suffix) for the full design, including field/parameter/return-type support, construction, the auto-derive interaction, and known gaps (`self.field`-only dispatch scope, `.value` field reads, whole-field reassignment — field-level mut/var permission is now enforced, see `check_field_def_call_mut_gate`).

## Binding × mutability

| Syntax | Rebindable | Content-mutable | Notes |
|---|---|---|---|
| `let` | no | no | |
| `mut` (bare, ≡ `let mut`) | no | yes | error on a scalar — nothing to unlock |
| `var` | yes | no | no longer implies `mut` |
| `var mut` | yes | yes | only form with both |

The table covers the built-in collections `[T]`/`{K=V}`/`{T}` too (checker-enforced, see "Collections" below): `var [int] v` then `v.push(1)` / `v[0] = 1` is an error — write `var mut [int] v` (or `mut [int] v` if it is never rebound). Parameters: `mut`/`var mut` grant content mutation, a bare `var` (out-parameter, rebindable only) or plain parameter does not.

Permission comes from the **type** (`mut Type`), not the binding keyword alone — see [book.md](docs/book.md#2-variables-and-mutability). This is why `'actor`/`'guard` get no exception below: `var T'actor x` alone no longer suffices for `def` calls, only `var mut T'actor x` does — the lock provides the *mechanism*, Boring's own `mut` bookkeeping still gates it, matching every other type. The rule holds for every way a binding gets its qualifier: written (`let T'actor c`), a `T'actor` parameter (`mut T'actor p` needed for `def` calls and field writes), or only inferred from a function's return type (`let d = mk()` where `mk` returns `T'actor` — `d` needs `mut` too). `boring build` and `boring run` agree (tests: `tests/actor_mut_rule.rs`).

Qualifier constraints: `mut 'shared` (and `var mut 'shared`) → compile error in both `boring run` and `boring build` (caught by the semantic checker) — `'shared` has no interior mutability for `mut` to unlock. `var 'guard` compiles cleanly with no warning today.

Parameter passing hierarchy (`var` ≥ `mut` ≥ `let`, caller can pass down, never up) is enforced by the semantic checker (`boring run` and `boring build` alike): passing a `let` binding into a `var` or `mut` parameter, or a `mut` binding into a `var` parameter, is a checker error. Best-effort like the collection content-mutation check above — only a bare variable argument whose binding is statically known in scope is checked; a field, index, or call-result argument is never flagged. (Unlike local bindings above, the parameter model itself is a distinct case from local bindings — see [book.md](docs/book.md#mut-vs-var-on-a-struct-parameter)'s "`mut` vs `var` on a struct parameter".)

## Enums

```boring
enum Shape:
    Circle(float)
    Rect(float, float)
```

## Pattern matching

```boring
match shape:
    Circle(r): print "circle {r}"
    Rect(w, h): print "rect {w}x{h}"
```

## String interpolation

```boring
let name = "World"
print "Hello, {name}!"
```

- **No `string(x)` conversion function** — to convert a value to string, use interpolation: `let s = "{x}"` or inline `"prefix {x} suffix"`
- `{{` → literal `{` ; `}}` → literal `}`
- `{}` (empty hole) → literal `{}`
- `{expr:fmt}` → formatted interpolation with a **static** format specifier (e.g. `{n:.2f}`, `{n:x}` for hex); the format part is a raw string, not an expression — `{n:{fmt}}` does **not** interpolate `fmt`, it produces the literal `{:{fmt}}`
- `{:x}` (empty expr, non-empty fmt) → literal `{:x}`, nothing is formatted
- A lone `{` inside a string is **always** treated as the start of an interpolation hole — it is **not** a literal brace. `"{"` is a lexer error (unterminated string). Use `"{{"` instead.
- Two alternatives for brace-heavy text (JSON, CSS): `$"..."` / `$"""..."""` interpolate with `$name` / `${expr}` and treat `{`/`}` as literal (`$$` = literal `$`); `'''...'''` is **raw** — no interpolation, no escapes, everything literal. `'...'` is the single-line raw form (`''` is empty): a `'` is the ownership-qualifier tick only when glued to the end of a type or name (after a letter, digit, `_`, `]`, `}`, `)`, `>`, `?`, `&`), anywhere else it opens a string. See [book.md](docs/book.md) ("`$` interpolation" and "Raw strings").

## Common types

| Boring | Rust |
|---|---|
| `int` | `isize` |
| `uint` | `usize` |
| `float16` | `half::f16` (needs the `half` crate; `f16` is an alias) |
| `float32` | `f32` |
| `float64` | `f64` |
| `float` | `f64` (pure alias of `float64` — not an independent type like `int`/`uint`) |
| `bool` | `bool` |
| `string` | `Rc<str>` (single-thread) / `Arc<str>` (multi-thread) — or `&'static str` in strict mode (literals only) |
| `[T]` | `Vec<T>` |
| `{K=V}` | `HashMap<K, V>` — **not** `{K: V}`, that's a different (ordered) map used only in kernel/GPU code |
| `{T}` | `HashSet<T>` |

### `string` implementation

- **Default mode**: `Rc<str>` (`--threading single`) or `Arc<str>` (`--threading multi`) — enables sharing and arbitrary value lifetimes.
- **Strict mode**: `&'static str` — restricted to compile-time string literals; forbidden for computed or interpolated values.

The mode is inferred by the transpiler from usage context; there is no explicit qualifier to force it.

**Known gap**: a string literal passed *directly* as an argument to a method/function call on an **external type** (a Rust type Boring never parsed a `struct`/`enum` for) stays a raw `&'static str` — it is never promoted to `Rc<str>`/`Arc<str>`, unlike the same literal passed to a Boring-declared `string` parameter. Fails to compile only when the external signature expects an owned `Rc<str>`/`Arc<str>` (fine when it expects `&str`). Workaround: `blk.method("literal" as string)`, or route through a Boring function/method with a `string`-typed parameter. See [docs/rust-mapping.md](docs/rust-mapping.md#advanced--string-literals-as-external-call-arguments-known-limitation) "Advanced — String literals as external call arguments" for the full writeup and why a blanket default change isn't safe.

## Collections

Dict and set literals/types use `=`, **not** `:` — a common mistake:

```boring
let [int] arr = [1, 2, 3]
let {string=int} scores = {"Alice" = 90, "Bob" = 85}   # NOT {"Alice": 90} — that's not valid syntax
let {int} unique = {1, 2, 3}                            # set — deduplicates
```

Empty literals: `[]` = empty array, `{}` = empty **set**, `{=}` = empty **dict**.

```boring
var [int] arr   = []     # empty array
var {int} s     = {}     # empty set
var {string=int} d = {=} # empty dict  ← NOT {} which would be an empty set
```

Index assignment (`arr[i] = v`, `dict[k] = v`) mutates in place and requires a content-mutable binding — `mut` or `var mut`. A bare `var` is rebindable only (`v = [..]` is fine, `v[0] = 1`/`v.push(1)` is a checker error, same as for a user struct's `def` methods), and `let` is immutable. The same rule covers every mutating built-in method on `[T]`/`{K=V}`/`{T}` (`push`, `pop`, `append`, `extend`, `insert`, `remove`, `add`, `set`, `put`, `clear`, `sort`, `sortBy`, `reverse`, `shuffle`, `dedup`, `retain`, `truncate`, `drain`, `swap`, `fill`, `move`, `removeIndices`) and applies to parameters too (`mut`/`var mut` param, not bare `var`). Enforced by the semantic checker (`boring run` and `boring build` alike) wherever the receiver is positively known to be a built-in collection — an explicit `[T]`/`{K=V}`/`{T}` annotation or an initializer that is a collection literal/comprehension or a call to a function declared to return one; an unannotated binding of unknown type is never flagged. Dict assignment inserts the key if absent, updates it otherwise. Sets are **not** index-assignable (`s[i] = v` is a compile/runtime error) — use `s.add(v)` / `s.remove(v)`.

`mut` on the **element/value type** (inside the brackets) is a separate axis from `mut` on the collection itself ([book.md](docs/book.md#element-mutability--mut-t-vs-mut-t)): `[mut Point] arr` — `arr` itself can't grow/shrink/reassign entries, but every element already in it can have `def` called on it (`arr[0].move_to(...)`); `mut [Point] arr` — the reverse, structural mutation only. `{K = mut V}` is the dict analogue (value position only — keys never accept `mut`, mutating one in place would invalidate the hash table). `{mut T}` (sets) is rejected outright — `HashSet<T>` has no mutable element access in Rust (`iter_mut`/`get_mut` don't exist on it), not a Boring design choice.

```boring
mut {string=int} md = {"a" = 1}
md["x"] = 99     # insert
md["a"] = 100    # update
```

## Queries, filtered loops, subscripts

```boring
let big = (query x in nums where x > 2 |> x * 10).collect()   # `all` (default) is lazy → .collect()
let f   = query first? x in nums where x > 3                    # also first / any / any? / single / single?
for n in nums where n % 2 == 1:                                 # filter guard on any `for`
    print n
```

`obj[k]` → `obj.get(k)`, `obj[k] = v` → `obj.set(k, v)`, `obj[k] += v` → both: define `req get(...)` / `def set(..., value)` on a struct or `data` type; several parameters → labelled indexing `g[x = 2, y = 3]`; no `set` → read-only. See [book.md](docs/book.md) ("Collection queries", "Subscript operator").

## Native ECS (pure-Boring by default, Bevy optional)

`data X:` is a pure value type (no `'actor`/`'shared` fields); `@component data X` / `@resource` (on a `data` type or a top-level `let`/`var`) map to `Component`/`Resource` of the selected backend — `--ecs boring` (default, `stdlib/ecs.br`, also runs under `boring run`; `--window` opens a native 2D window) or `--ecs bevy` (`boring.toml`: `ecs = "boring"|"bevy"`); systems are plain `def`/`req` functions with a `where` archetype filter (`where Player and not Frozen`, `changed X`, `added X` — conjunctive only, no `or` and no value conditions yet); `query (A, B) where C` / `query single? (A) where C` / `query any where C` fetch entities; `@require(A, B)` on a component inserts its required components; `@after`/`@before`/`@state` order and gate systems; a top-level `let p = Entity(...)` spawns at Startup; `@game` on a `data` generates the `App`, `build_app()` and `main()`. `data`/`component`/`resource`/`where` stay valid identifiers. Full reference: [docs/ecs.md](docs/ecs.md).

## Trailing array-block sugar

When a callee's last parameter is `[dyn Trait]` (a trait-object array — see "Traits as types" in book.md), a bare call name followed by `:` and an indented one-item-per-line block desugars to that trailing array argument (generalizes trailing closures, which key off `Fn(...)`-typed last params instead):

```boring
Column:
    Text("{count}")
    if show_details:
        Text("more info")     # if/elif/else and for are allowed as lines
    for item in items:
        Text("{item}")
```

desugars to `Column([Text(...), ...])` (no `if`/`for`) or an imperative `Vec` builder (`if`/`for` present). Nesting works (a line that's itself another `Foo:` call resolves independently). No chaining after the block — pass modifiers as labeled args before the colon: `Column(spacing = 8): ...`.

This shares its exact `Ident ":"` token shape with the pre-existing no-paren closure shorthand (`n: n * 2`) and, in its parenthesized form, with the pre-existing zero-arg trailing-body sugar (`timeout(...): body`) — disambiguated **by resolving the callee** against this file's own declarations, not by casing: last param `[dyn Trait]` → this sugar (a concrete `[T]` last param is a compile error, never silently misapplied); last param `Fn(...)`, or not a known callable at all *with* an explicit `(...)` argument list → the ordinary trailing-closure sugar (tail semantics); not a known callable and *no* parentheses at all → the closure-literal shorthand, unchanged. See [book.md](docs/book.md#trailing-array-block-sugar) for the full decision table.

## Fixed-point, generic labels, qualifier parameters, `dispatch`

- **Fixed-point**: `fixedN_M` / `ufixedN_M` (aliases `iN_M` / `uN_M`), `N` integer bits + `M` fractional, storage 8/16/32/64/128; same-format arithmetic only, `as fixedN_M` to convert from `int`/`float` (a non-literal never converts implicitly). Members: `.raw`, `fromRaw`, `epsilon/min/max`, `floor/ceil/round/trunc/fract`, `wrapping*/saturating*/checked*`, `mulRound/divRound`, `sqrt/sin/cos/tan/exp/ln` (bit-identical across interpreter, generated Rust, GPU targets). See [docs/fixed-point-types.md](docs/fixed-point-types.md).
- **Labelled generic arguments**: `Pair<K = int, V = string>`, `obj.m<T = int>()`, `Grid<N = 4>` — positional first, then labelled in any order.
- **Qualifier parameters**: `struct Board<'elem = 'inline>`, `Board<elem'actor>`; also on functions/methods (`int count<'q>(Board<elem'q> b)`, specialised per instance) and passed to an enclosing struct (`Game<'cells>` holding `Board<elem'cells>`). Inferred at construction from explicit args, expected type, written qualifiers of the arguments, then the default. See [docs/qualifiers.md](docs/qualifiers.md). **A plain `<T>` carries the qualifier of its argument**: `T = Counter'actor` is specialised (`Entry_Counter_actor`), a bare `Entry(c)` infers it from a variable written `Counter'actor`, and a qualifier written on a slot (`T'owned a`, `a'owned`) refuses another written qualifier. See the book's "A type argument carries its qualifier".
- **Untyped parameters that use a method, a field or an index** (`def bump(var mut a): a.inc()`) are not generic: each call is typed from the *written* type of its argument and goes to a copy (`bump_Counter_actor`). Free functions, methods (a name declared once), `ext` of a plain type, `mod`, and across files for `pub` items; trait defaults, `task`/`stream` and kernels keep the "write its type" error. See the book's "Typed specialisation of untyped parameters".
- **`.bri` files**: `boring check --emit-bri[=mono|full] f.br` (or `boring build --emit-bri`) prints "Boring inferred" Boring: `mono` the program after type inference and specialisation, `full` also the qualifiers, shared traits, GPU residency and monomorphizer instances the transpiler chose (never a default). `boring run`/`build` of a `.bri` gives the source's result. See the book's "Boring inferred files".
- **`dispatch NAME in [v1, v2]:`** — compile-time ladder for const-generic kernels: the body is cloned per integer literal with `NAME` substituted (`K<NAME>(...)`), chained as `if/elif/else`. Contextual keyword.

## Dependency injection

```boring
trait NetworkClient:
    req [byte] fetch(string url) throws

struct RealNetworkClient as NetworkClient:
    req [byte] fetch(string url) throws: ...

@provide
@singleton
NetworkClient'shared networkClient():
    RealNetworkClient()

struct UserRepository:
    @inject
    NetworkClient'shared client   # omittable, defaulted to networkClient() at every call site
```

- `@inject` — struct field only, decorates a field whose type is written exactly as it would be without DI (`'shared`/`'actor`/`'guard`/`'observed`/`'static` always accepted, `'owned` only when the matched provider isn't `@singleton`; bare/scalar/`'inline`/`'weak` rejected). A bare (unqualified) field is only accepted against a `@singleton` provider (copies its type verbatim) or a transient provider whose base type is a trait it returns bare too — every other bare combination needs an explicit qualifier (a real transpiler gap, not a design limit).
- `@provide` — function attribute (ordinary return-type-first function, no new declaration), requires `pub`. Registers the function's return type as the resolution source for `@inject` sites matching it. Optional `id`/`env` args (compile-time string literals only) for multiple bindings and test/build-specific overrides.
- `@singleton` — separate, general-purpose attribute (works on any function, not DI-specific): memoizes behind a `LazyLock`, body runs once, ever, from anywhere.
- Provider visibility: entry file itself, any same-project sibling file reached via bare `use <name>`, or a `boring.toml` `[deps]` project reached via `use <name>.xxx` — all read-only registry widening. A struct declared *only* in that other file/project doesn't get its own `@inject` fields resolved — only the struct actually declared in the file being compiled does.
- Test/mock override: an ordinary labeled constructor argument (`UserRepository(client = MockNetworkClient())`) — no container needed.
- Cycle detection is best-effort (only sees through a provider whose body is a bare constructor-call tail expression).

See [book.md §33](docs/book.md#33-dependency-injection) for the full reference.

## Project structure

```sh
boring run          # interpret
boring build        # emit Cargo project
```

Source: `docs/book.md` for the full language reference.

## Self-hosted interpreter (moved)

The interpreter written in Boring itself now lives in the sibling project `../boring-self-interpreter` (it depends on this repository — the compiler binary and the `tests/cases` corpus — and nothing here depends on it). It is no longer built or tested from here. After a transpiler change that could affect it, run that project's suites against this checkout (`cargo build --release` here, then `cargo test --test interpreter_build -- --test-threads=1` and `cargo test --test interpreter_functional` there). Fixtures only the self-hosted interpreter uses (`string_slice_clamp`, `array_slice_clamp`, `use_modules/`, `numeric_literal_overflow/`, `error_type_diagnostic/`, `use_boring_stdlib_unsupported/`) stay in `tests/cases` for now.

## Running tests and disk usage

Tests generate Cargo projects with their own build dirs (`target/tmp`, `target/transpile-cases`, `target/*_test_scratch`) — tens of GB on a full run. Launch them through the wrappers so these are purged afterwards, even on failure or Ctrl-C:

- `tools/test.sh [cargo test args]` — e.g. `tools/test.sh --test metal_codegen`.
- `tools/test-transpile.sh` — transpiler suite (forces `--test-threads=1`).
- `tools/clean-build.sh` — manual purge of those regenerable artifacts (aborts if cargo is running).

`BORING_FULL_CONFIGS=1` runs all four strict/managed × single/multi configs per transpile case; by default (`tests/transpile.rs`'s `config_enabled`) only `strict+multi` and `managed+single` run, which together cover each axis once and halve the number of generated cargo builds. A skipped config returns early and is reported as `ok`, not `ignored`, so a default `cargo test` pass proves only those two. CI sets the variable (`.github/workflows/ci.yml`).

**Cutting a version** (adding a `## [x.y.z]` section to `CHANGELOG.md`, i.e. renaming `[Unreleased]`) requires a full run first: `BORING_FULL_CONFIGS=1 tools/test.sh` (plus the self-hosted interpreter suites of `../boring-self-interpreter`, see above), and the pass count recorded in the version header comes from that run, not from a default one.

`BORING_TEST_KEEP=1` keeps the artifacts for faster re-runs. A bare `cargo test` cleans nothing (CI does this on purpose, to keep its cache). Prefer the wrappers over bare `cargo test` for suites that build generated projects (`transpile`, `*_codegen`, `screen_*`).
