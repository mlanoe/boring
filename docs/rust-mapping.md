# Boring → Rust Mapping

Boring transpiles to Rust. This document is the companion reference for readers who want to know exactly what Rust code a given Boring construct produces — the generated-code listings, the exact Rust type behind each ownership qualifier and built-in type, native/Rust interop (`boring.toml` tables for external crates), and other compiler-internals detail.

If you're learning Boring as a language, you don't need this document — see **[book.md](book.md)**, the Boring language reference, which covers syntax and semantics without assuming any Rust background. This document assumes you've read (or are reading alongside) the matching chapter there, and organizes its material in roughly the same order.

---

## 1. Getting Started — Rust mapping

### Hello, World

```boring
print "Hello, World!"
```

```rust
fn main() {
    println!("Hello, World!");
}
```

## 2. Variables and Mutability — Rust mapping

### Compound assignment operators

```boring
var x = 10
x += 5    # 15
x -= 3    # 12
x *= 2    # 24
x /= 4    # 6
x %= 4    # 2
```

```rust
let mut x: isize = 10;
x += 5;   // 15
x -= 3;   // 12
x *= 2;   // 24
x /= 4;   // 6
x %= 4;   // 2
```

### Explicit type annotations

```boring
let int x = 42
let float pi = 3.14159
let string label = "ok"
var bool flag = true
```

```rust
let x: isize = 42;
let pi: f64 = 3.14159;
let label: &str = "ok";   // literal stays &str; promoted to Rc<str> when stored
let mut flag: bool = true;
```

### Deferred initialisation

```boring
# if/else
let v
if condition:
    v = "big"
else:
    v = "small"
print v
```

The transpiler emits `let v;` / `let mut v;` for the uninitialized declaration, then an assignment in each branch; Rust's own control-flow analysis (definite assignment) ensures every path assigns the variable before use:

```rust
let v;
if condition {
    v = "big";
} else {
    v = "small";
}
```

---

## Scalars → Rust types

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
| `float16`      | `half::f16`     | 16-bit IEEE 754 floating-point (needs the `half` crate; `f16` is an alias) |
| `float32`      | `f32`           | 32-bit floating-point               |
| `float64`      | `f64`           | 64-bit floating-point (`float` is a pure alias of this) |
| `bool`         | `bool`          | `true` / `false`                    |
| `string`       | `&str` (literal) / `Rc<str>` · `Arc<str>` (stored/computed) | Literals stay `&str`; the transpiler promotes to `Rc<str>` (single-thread) or `Arc<str>` (multi-thread) when the context requires it |

The Rust-style spellings `i8`/`i16`/`i32`/`i64`/`i128`/`isize`, `u8`/`u16`/`u32`/`u64`/`u128`/`usize`, and `f16`/`f32`/`f64` are accepted as aliases for the corresponding Boring name (`i32` ≡ `int32`, `isize` ≡ `int`, `f16` ≡ `float16`, etc.) and transpile identically.

### String implementation

- **Default mode**: `Rc<str>` (`--threading single`) or `Arc<str>` (`--threading multi`) — enables sharing and arbitrary value lifetimes.
- **Strict mode**: `&'static str` — restricted to compile-time string literals; forbidden for computed or interpolated values.

The mode is inferred by the transpiler from usage context; there is no explicit qualifier to force it. String literals stay as `&str`; the transpiler promotes them to `Rc<str>` (single-thread) or `Arc<str>` (multi-thread) when the context requires it (storage in a variable, field, collection, or concatenation). See the "Advanced — Strings" subsection of this document for the known gap around string literals passed directly as arguments to external-type methods.

## Strings — generated code

### String interpolation

```boring
let name = "Alice"
let age  = 30
print "Name: {name}, Age: {age}"
print "Next year: {age + 1}"
```

```rust
println!("Name: {}, Age: {}", name, age);
println!("Next year: {}", age + 1);
```

A hole whose type the transpiler cannot resolve falls back to Rust's `{:?}` debug formatting (strings quoted).

### Multi-line strings — `"""..."""`

Triple strings are expanded at lex time; the emitted Rust uses a regular string with `\n` for newlines and `format!` for interpolation:

```boring
let sql = """
    SELECT *
    FROM users
    WHERE age > 18
    """

let query = """
    SELECT *
    FROM {table}
    LIMIT {limit}
    """
```

```rust
let sql = format!("SELECT *\nFROM users\nWHERE age > 18\n");
let query = format!("SELECT *\nFROM {}\nLIMIT {}\n", table, limit);
```

### Raw strings — `'''...'''`

An ordinary string literal with the content escaped (no `format!`), identical to what a `"..."` literal with no holes produces:

```boring
let body = '''{"name": "Alice", "tags": ["a", "b"]}'''
```

```rust
let body: Arc<str> = Arc::<str>::from("{\"name\": \"Alice\", \"tags\": [\"a\", \"b\"]}");
```

### `$` interpolation — `$"..."` / `$"""..."""`

Rewritten to the regular interpolation form before parsing, so it produces the same `format!` call as the equivalent `"..."`:

```boring
let body = $"{\"name\": \"{name}\", \"age\": {age}, \"tags\": [\"a\", \"b\"]}"
```

```rust
let body = format!("{{\"name\": \"{}\", \"age\": {}, \"tags\": [\"a\", \"b\"]}}", name, age);
```

## Tuples — generated code

Tuple literal and index access:

```boring
let t = (42, "hello")
let a = t.0
let b = t.1
```

```rust
let t = (42isize, Arc::from("hello"));
let a = t.0;
let b = t.1;
```

Typed tuple variable:

```boring
let (int, string) t = (0, "hello")
```

```rust
let t: (isize, Arc<str>) = (0isize, Arc::from("hello"));
```

Destructuring:

```boring
let (a, b) = t
```

```rust
let (a, b) = t;   // types inferred from tuple
```

Tuple return type:

```boring
(int, int) minmax([int] nums):
    (nums[0], nums[1])
```

```rust
fn minmax(nums: Vec<isize>) -> (isize, isize) {
    (nums[0].clone(), nums[1].clone())
}
```

`map` works correctly for heterogeneous tuples because Rust infers the result type of each slot independently:

```boring
let (x1, x2) = points.map(:x)
```

```rust
let (x1, x2) = {
    let __t = points;
    ({ let __x = __t.0.clone(); __x.x }, { let __x = __t.1.clone(); __x.x },)
};
```

## Type casting and equality — generated code

### Type casting — `as`

```boring
let n    = "42" as int
let f    = 42 as float
let s    = 3 as string
let safe = ("42" as int) else -1
```

```rust
let n: Option<isize> = "42".parse().ok();
let f = 42isize as f64;
let s = 3isize.to_string();
let safe = "42".parse::<isize>().unwrap_or(-1);
```

### Reference identity — `===`

`==` on structs matches the derived Rust `PartialEq`; a user-defined `eq` takes precedence. In `boring run`, a struct whose Rust derive would drop `PartialEq` (`'actor`/`'guard`/`dyn`/`Fn` fields) is still compared field by field, so behavior matches what `boring build`'s generated Rust does (which cannot rely on `#[derive(PartialEq)]` for those fields and instead emits field-by-field comparison logic).

Assignment of a `'shared`/`'actor`/`'guard`-qualified value is an implicit `Rc`/`Arc` clone (reference count increment), never a deep copy.

```boring
a === b
```

```rust
Arc::ptr_eq(&a, &b)   // T'shared objects (multi-thread)
Rc::ptr_eq(&a, &b)    // T'shared objects (single-thread)
```

## Collections → Rust types

### Arrays — `[T]`

```boring
let numbers = [1, 2, 3, 4, 5]
let [int] empty = []
```

```rust
let numbers: Vec<isize> = vec![1, 2, 3, 4, 5];
let empty: Vec<isize> = Vec::new();
```

#### `boring run` memory note — `[uint8]`

Under the tree-walk interpreter (`boring run`, not `boring build`), every array element is normally boxed as a full interpreter `Value` — several hundred bytes each on a 64-bit target, regardless of what the element actually holds — so a large generic array can cost far more memory than its logical size suggests. `[uint8]` is the one element type the interpreter special-cases with a packed backing store (a real `Vec<u8>`, one byte per element): `fs.readBytes()`'s result, and any `[uint8]`-typed `let`/`var`/comprehension, get this automatically, so reading and indexing through a multi-hundred-MB file no longer risks exhausting memory. Other element types (`[int]`, `[float]`, …) don't have a packed form yet — a very large array of those still pays the full per-`Value` cost. This is purely a `boring run` characteristic; `boring build`'s transpiled Rust always uses real `Vec<T>` regardless of element type.

#### Element mutability inference — exact Rust types

When the transpiler infers a shared, lock-protected representation for `[mut T]` / `{K = mut V}` elements (to preserve the interpreter's aliasing behavior for `let q = arr[0]` under `boring build`, see book.md's "Aliasing an element"), the resulting Rust types are `Arc<Mutex<T>>` in multi-thread mode and `Rc<RefCell<T>>` in single-thread mode. Writing `[mut T'inline]` (or `'owned`) on the element type opts out and keeps a plain `Vec<T>` with value/copy semantics instead.

This inference does not apply to: plain `[T]` (`Vec<T>`, nothing can be written through the alias anyway), generic or foreign-file struct elements, a struct a kernel mentions (or a field type of one), and `boring build --linux` (the `no_std` emitter has no lock-aware element access). Array/dict literals wrapped automatically are the ones initializing a declared `let`. See `--show-qualifiers` to inspect the inferred Rust type.

**One qualifier per declared type, and why.** The inference decides per *declaration* (a field, parameter, return type or annotated `let`), never per variable, because every use of a type must agree on its Rust type: `Board.cells` is either `Vec<Point>` or `Vec<Arc<Mutex<Point>>>` for the whole program. A struct whose field would want different qualifiers in different places has no single answer today — a written qualifier always wins over the inference:

- `'actor`: elements are shared (`Arc<Mutex<T>>`), the alias works, every access locks.
- `'inline`: plain values (`T`), no lock, an element read is a copy.
- `'owned`: plain values, each in a `Box` (`Box<T>`), same trade-off as `'inline`.

Two shapes of "decide at the use site" were considered:

- *A Rust generic over the element handle* (`struct Board<H> { cells: Vec<H> }`, `H = Point` or `Arc<Mutex<Point>>`, behind a trait). Not adopted: Rust cannot abstract over "plain or locked", so every field access, method call and literal would go through a `with(|p| ..)` closure, which makes the generated Rust unreadable and lets the copy/alias semantics diverge between the two instantiations.
- *Monomorphization on the Boring side* (a specialised copy per choice, reusing the turbofish monomorphization). **Adopted**: this is what a qualifier parameter does (`Board_actor`, `Board_inline`, see "Qualifier parameters"), with the choice written, or inferred at the construction from written evidence. The two copies are distinct types, so a function that wants to stay open over the choice declares a qualifier parameter of its own.

On `--target metal|cuda|rocm` the kernel-file host emitters resolve a collection field against the receiver's struct (`b.items` is looked up as `(B, items)`), so two structs may declare a same-named field with different qualifiers.

#### Array fill and comprehension

```boring
let zeros   = [0 for ..<10]
let squares = [i * i for i in ..<5]
```

```rust
let zeros: Vec<isize>   = vec![0isize; 10];
let squares: Vec<isize> = (0..5isize).map(|i| i * i).collect();
```

#### Fixed-size arrays — `[T, N]`

Analogous to Rust's `[T; N]`:

```boring
let [float, 4] v = [1.0, 2.0, 3.0, 4.0]
let [int, 3]   z = [0 for ..<3]
```

```rust
let v: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
let z: [isize; 3] = [0isize; 3];
```

#### Array slicing

```boring
let b = a[1..<3]
let c = a[..<3]
let d = a[2..]
let e = a[..]
let f = a[1..=3]
```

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

### Dictionaries — `{K=V}`

```boring
let {string=int} scores = {"Alice" = 90, "Bob" = 85}
let {int=int} empty_map = {=}
```

```rust
let scores: HashMap<Arc<str>, isize> = HashMap::from([...]); // literals coerced via .to_arc()
let empty_map: HashMap<isize, isize> = HashMap::new();
```

**Pointer qualifiers on the element of a literal — exact Rust wrappers.** The qualifier written on an element/value/slot type (`'actor`, `'guard`, `'shared`, `'owned`, `'inline`) picks the Rust wrapper used to build each element: `Arc<Mutex<T>>` for `'actor`, `Arc<RwLock<T>>` for `'guard`, `Arc<T>` for `'shared`, `Box<T>` for `'owned`, or the bare `T` for `'inline` (`Rc`-based equivalents in single-thread mode). A field that already is a lock handle of the same flavour is shared (cloned as a handle) into the collection rather than rebuilt. `Eq`/`Hash` are required on `T` for `[T'inline]`, `'shared` and strict-mode `'owned` sets, since `HashSet`'s bucket implementation needs them; add `#derive(Eq, Hash)` when they aren't automatically derived.

#### Dictionary methods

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
let {int} unique = {1, 2, 3}
let {int} empty_set = {}
```

```rust
let unique: HashSet<isize> = HashSet::from([1, 2, 3]);
let empty_set: HashSet<isize> = HashSet::new();
```

`{mut T}` (element-`mut` on a set) is rejected outright — not a Boring design choice, a hard Rust limitation: `HashSet<T>` deliberately exposes no mutable element access at all (no `iter_mut()`, no `get_mut()`), because mutating an element in place could change its `Hash`/`Eq` behavior and silently corrupt the set's buckets. `mut {T}` (mutable on the *set itself* — structural `add`/`remove`) is unaffected and works normally.

#### Struct elements and dict keys — `Eq`/`Hash` derivation

The generated Rust struct automatically derives `Eq, Hash` (next to `PartialEq`) whenever every field is hashable: integers, `bool`, `string`, enums whose variant payloads are all hashable (unit or not), arrays/optionals/tuples of those, `'shared`/`'owned` fields of those, and other structs that qualify. Not hashable: `float` (Rust floats are not `Eq`/`Hash`), sets, dicts, `'actor`/`'guard` handles, generic enums, external types, and structs with a custom `eq` operator; such a struct simply gets no `Hash` derive. An explicit `@derive(...)` is taken at its word and must list `Eq, Hash` itself.

A set/dict literal without a type annotation is checked only when the element/key is a direct struct constructor call (`{Key(1.0)}`, `{Key(1.0) = 2}`); any other unannotated element expression isn't checked by Boring's checker and fails in `rustc` instead, at `boring build` time.

#### Set methods

| Boring                | Rust                          |
|-----------------------|-------------------------------|
| `s.contains(v)`       | `s.contains(&v)`              |
| `s.add(v)`            | `s.insert(v)`                 |
| `s.remove(v)`         | `s.remove(&v)`                |
| `s.length`            | `s.len()`                     |
| `s.isEmpty()`         | `s.is_empty()`                |

### Index — opaque collection cursor

The transpiler emits `BoringArrayIndex`, `BoringDictIndex`, and `BoringSetIndex` extension traits in the preamble:

```boring
var i = nums.firstIndex()
while let idx = i:
    print "{nums[idx]}"
    i = nums.nextIndex(idx)
```

```rust
// arrays / sets → Option<usize>; dicts → Option<K>
let mut i = nums.boring_first_index();
while let Some(idx) = i {
    println!("{}", nums[idx]);
    i = nums.boring_next_index(idx);
}
```

`firstIndex()`/`nextIndex()` resolve to `Option<usize>` for arrays and sets, and `Option<K>` for dicts.

---

## 5. Functions

### Basic definition

```boring
int add(int a, int b):
    a + b
```

```rust
fn add(a: isize, b: isize) -> isize {
    a + b
}
```

### The `def` keyword is optional

```boring
def greet(string name):
    print "Hello, {name}!"
```

```rust
fn greet(name: &str) {
    println!("Hello, {}!", name);
}
```

Collection-returning functions:

```boring
[int] first_n(int n):
    mut result = []
    for i in 1..=n: result.push(i)
    result

{int} unique_squares():
    {1, 4, 9, 4, 1}

{string=int} char_count(string s):
    mut counts = {=}
    for ch in s.chars():
        counts[ch] = (counts[ch] else 0) + 1
    counts
```

```rust
fn first_n(n: isize) -> Vec<isize> { (1..=n).collect() }
fn unique_squares() -> std::collections::HashSet<isize> { [1,4,9].into() }
fn char_count(s: &str) -> std::collections::HashMap<Arc<str>, isize> { ... }
```

### `void` functions

```boring
def greet(string name):
    print "Hello, {name}!"
```

```rust
fn greet(name: &str) {
    println!("Hello, {}!", name);
}
```

### Default parameters

Default values are inlined at call sites:

```boring
string say(string msg = "hi"):
    msg
```

```rust
fn say(msg: &str) -> Arc<str> { Arc::<str>::from(msg.to_string()) }
```

### Labeled arguments

Rust has no labeled arguments — keyword-argument crates simulate them. Boring compiles a labeled call to a positional one, reordered into declaration order:

```boring
greet("Alice", "Hello")
greet(greeting = "Hi", name = "Bob")
```

```rust
greet("Alice".into(), "Hello".into())
greet("Bob".into(), "Hi".into())   // reordered to declaration order
```

### Pass-by-reference — automatic

Structs, enums, arrays, dicts, and sets are passed by reference: the transpiler injects `&` automatically at both the parameter type and the call site.

```boring
float length(Point p):
    p.x * p.x + p.y * p.y

def print_points(Point a, Point b):
    ...

length(p)
print_points(p, q)
```

```rust
fn length(p: &Point) -> f64 { p.x * p.x + p.y * p.y }
fn print_points(a: &Point, b: &Point) { ... }

length(&p);
print_points(&p, &q);
```

Primitive types (`int`, `float`, `bool`, `uint`) map to Rust's `Copy` scalar types (`isize`, `f64`, `bool`, `usize`), so they are always passed by value with no indirection.

### Mutable parameters — `var`

A `var` parameter is passed by `&mut` — changes to the parameter are visible at the call site through the pointer:

```boring
def add_one(var int x):
    x += 1

var n = 5
add_one(n)
print n   # 6
```

```rust
fn add_one(x: &mut isize) { *x += 1; }
let mut n = 5isize;
add_one(&mut n);
println!("{}", n); // 6
```

### `mut` vs `var` on a struct parameter

A `mut` struct/enum parameter transpiles to a `&mut T` parameter type; the call site passes `&mut p` — never `.clone()`, whose write would land on a throwaway copy. For a free function, whether the parameter actually needs `&mut` is decided by universal-borrow inference (see book.md's "Universal borrow as inference output"); for a struct/trait method the signature is unconditionally `&mut T` regardless of what the body does. A bare struct-field argument (`other.fill(inner)`) lends `&mut self.inner`; a `mut` parameter of the caller passed down is reborrowed as `&mut *p`.

**`'actor` member-storage inference.** When a `mut` parameter is stored into a `var Point'actor kept` member (see book.md's "A `mut` parameter stored in an `'actor` member is itself `'actor`"), the member is `Arc<Mutex<Point>>` in multi-thread mode (`Rc<RefCell<Point>>` single-thread), and the caller's own variable is promoted to the same representation rather than staying a plain `Point`. Every subsequent use of that variable goes through the lock: a field read/write for the statement is `*p.lock().unwrap()`, and passing it on to an ordinary `mut` parameter lends `&mut *p.lock().unwrap()` held for the duration of the call.

**Why a lent `mut` parameter can't be stored by bare name.** The parameter is generated as `&mut T`; aliasing it into a long-lived slot is impossible in the borrow checker's terms (there is no owned value to alias, only the borrow), so Boring requires an explicit `.clone()` at the store site instead of silently inserting one.

**Qualified-member stores.** Storing a plain (unqualified) value into a `'owned`/`'shared`/`'actor` member wraps it in that qualifier's pointer type at the store site: `Box::new(..)` for `'owned`, `Rc::new(..)` / `Arc::new(..)` for `'shared`, `Rc::new(RefCell::new(..))` / `Arc::new(Mutex::new(..))` for `'actor`. A value that is already qualified is moved/cloned as a handle, never wrapped twice.

**Managed-mode `'owned` element reads.** In managed mode, `let q = coll[i]` over a `[T'owned]` element is meant to bind like strict mode's `Box<T>` — an independent copy, not a shared handle — though the interpreter (`boring run`) currently aliases it instead of copying, so a write through `q` can disagree with `boring build` output until that gap is closed.

**Collection `mut` parameters.** `mut [uint8] b` transpiles to a `&mut Vec<u8>` parameter; the call site passes `&mut buf`, never cloned or moved:

```boring
def fill(mut [uint8] b): b[0] = 7 as uint8

def main():
    mut [uint8] buf = [0 as uint8 for i in 0..<4]
    fill(buf)
    print buf[0]    # 7
```

```rust
fn fill(b: &mut Vec<u8>) { b[0] = 7u8; }

fn main() {
    let mut buf: Vec<u8> = vec![0u8; 4];
    fill(&mut buf);
    println!("{}", buf[0]); // 7
}
```

### Function overloading

The transpiler mangles names with the parameter types, and resolves overloaded call sites statically at compile time:

```boring
string describe(int n):    "number: {n}"
string describe(float f):  "float: {f}"
string describe(string s): "text: {s}"
string describe(bool b):   "flag: {b}"
```

```rust
fn describe__int(n: isize) -> Arc<str> { ... }
fn describe__float(f: f64) -> Arc<str> { ... }
fn describe__string(s: Arc<str>) -> Arc<str> { ... }
fn describe__bool(b: bool) -> Arc<str> { ... }
```

`describe(42)` → `describe__int(42)`.

Struct methods are mangled the same way:

```boring
ext Animal:
    req string speak(int times):    "{self.name} x{times}"
    req string speak(string sound): "{self.name}: {sound}!"
```

```rust
fn speak__int(&self, times: isize) -> Arc<str> { ... }
fn speak__string(&self, sound: Arc<str>) -> Arc<str> { ... }
```

### Throwing functions — `throws`

A `throws` function returns `Result<T, Box<dyn Error>>`:

```boring
int divide(int a, int b) throws:
    guard b != 0 else throw "division by zero"
    a / b
```

```rust
fn divide(a: isize, b: isize) -> Result<isize, Box<dyn std::error::Error>> {
    if b == 0 { return Err("division by zero".into()); }
    Ok(a / b)
}
```

### Function-typed parameters (higher-order)

A function-typed parameter becomes an `impl Fn(...)` bound:

```boring
int apply(int f(int), int x):
    f(x)
```

```rust
fn apply(f: impl Fn(isize) -> isize, x: isize) -> isize {
    f(x)
}
```

---

## 6. Comments

Full-line comments are preserved by `boring build`; inline (trailing) comments are stripped:

```boring
# This is a comment
let x = 42   # inline comment (not preserved by the transpiler)
```

```rust
// This is a comment
let x: isize = 42;
```

---

## 7. Control Flow

### `if` / `elif` / `else`

```boring
if score >= 90:
    print "A"
elif score >= 80:
    print "B"
else:
    print "C"
```

```rust
if score >= 90 {
    println!("A");
} else if score >= 80 {
    println!("B");
} else {
    println!("C");
}
```

### `if let`

```boring
if let v = maybe:
    print "got: {v}"
```

```rust
if let Some(v) = maybe {
    println!("got: {}", v);
}
```

#### `if let` as an expression

`if let` used as an expression transpiles to a block expression wrapping the statement form, e.g. `{ if let Some(v) = n { v } else { 0 } }`.

### `guard`

```boring
string check(int n):
    guard n >= 0 else return "negative"
    "ok ({n})"
```

```rust
fn check(n: isize) -> Arc<str> {
    if n < 0 { return Arc::from("negative"); }
    Arc::<str>::from(format!("ok ({})", n))
}
```

### `guard let`

```boring
string connect(string? host):
    guard let host else return "no host"
    "Connecting to {host}"
```

```rust
fn connect(host: Option<Arc<str>>) -> Arc<str> {
    let Some(host) = host else { return Arc::from("no host"); };
    Arc::<str>::from(format!("Connecting to {}", host))
}
```

### `match`

```boring
string describe(int n):
    match n:
        0:          "zero"
        1 | 2 | 3:  "small"
        x if x < 0: "negative"
        _:          "large"
```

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
while i < 5: i += 1
```

```rust
let mut i = 0isize;
while i < 5 { i += 1; }
```

### `while let`

```boring
while let v = next_item(idx):
    print "got {v}"
    idx += 1
```

```rust
while let Some(v) = next_item(idx) {
    println!("got {}", v);
    idx += 1;
}
```

Over a channel receiver (an async/task context):

```boring
while let task_id = receiver.recv():
    process(task_id)
```

```rust
while let Some(task_id) = receiver.recv().await {
    process(task_id).await;
}
```

### `for` over a collection

```boring
for word in ["boring", "is", "fun"]:
    print "  {word}"
```

```rust
for word in ["boring", "is", "fun"].iter() {
    println!("  {}", word);
}
```

### `for` with index — auto-enumerate

```boring
for i, v in fruits:
    print "{i}: {v}"
```

```rust
for (i, v) in fruits.iter().enumerate() {
    println!("{}: {}", i, v);
}
```

### `for` over a dict — key-value destructuring

```boring
for name, score in scores:
    print "{name}: {score}"
```

```rust
for (name, score) in scores.iter() {
    println!("{}: {}", name, score);
}
```

### `for` over a range

```boring
for k in 1..=5: print "{k}"
for k in 1..<5: print "{k}"
```

```rust
for k in 1isize..=5 { println!("{}", k); }
for k in 1isize..5  { println!("{}", k); }
```

### `for` without a variable — repeat N times

```boring
for 1..=5: print "tick"
```

```rust
for _ in 1isize..=5 { println!("tick"); }
```

### `for ... where` filter guard

The `where` guard compiles to a `continue`-guarded loop body (not an iterator `.filter()`), so loop variables remain plain loop bindings:

```boring
for n in numbers where n % 2 == 0:
    print "{n}"
```

```rust
for n in numbers.iter().cloned() {
    if !(n % 2 == 0) { continue; }
    println!("{}", n);
}
```

### Collection queries

A `query` expression transpiles directly to zero-cost idiomatic Rust iterator chains — `.into_iter().filter(...).map(...)` for `|>` projections, `.next()` for `first`/`any`, `.collect::<Vec<_>>()` for `.collect()`, and so on, with no intermediate allocation beyond what the chosen quantifier needs.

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

```boring
let total = loop:
    n += 1
    if n >= 5: break n * 2
```

```rust
let total = loop {
    n += 1;
    if n >= 5 { break n * 2; }
};
```

### `do` / `while`

`do ... while` compiles to a `loop` with the condition checked (and negated) at the end of the body:

```boring
var j = 0
do:
    j += 1
while j < 3
```

```rust
let mut j = 0isize;
loop {
    j += 1;
    if !(j < 3) { break; }
}
```

### `do:` — scoped block

A bare `do:` block compiles to an ordinary Rust block expression:

```boring
let result = do:
    let a = expensive_compute()
    let b = a * 2
    b + 1
```

```rust
let result = {
    let a = expensive_compute();
    let b = a * 2;
    b + 1
};
```

---

## Structs (Chapter 8) → Rust mapping

### Struct definitions and methods

```boring
struct Vec2:
    float x
    float y

    req float len():
        sqrt(x * x + y * y)

    req Vec2 add(Vec2 other):
        Vec2(x = x + other.x, y = y + other.y)

    as string:
        "({x}, {y})"
```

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

```boring
struct Empty: pass
```

```rust
struct Empty;
```

### Constructors

Without an explicit `init`, structs are constructed with named fields:

```boring
let v = Vec2(x = 3.0, y = 4.0)
```

```rust
let v = Vec2 { x: 3.0, y: 4.0 };
```

### `init` — custom constructors

Without a body, each parameter generates a field plus a `new` constructor:

```boring
struct Point:
    init(pub float x, pub float y)

let p = Point(1.0, 2.0)
```

```rust
struct Point { pub x: f64, pub y: f64 }

impl Point {
    pub fn new(x: f64, y: f64) -> Self { Self { x, y } }
}
let p = Point::new(1.0, 2.0);
```

With a body, `init` becomes an ordinary associated `new` function that assigns fields explicitly; `pub` on the parameters has no effect on the generated signature:

```boring
struct Circle:
    pub float x
    pub float y
    pub float radius

    init(float x, float y, float radius = 1.0):
        self.x = x
        self.y = y
        self.radius = radius
```

```rust
impl Circle {
    pub fn new(x: f64, y: f64, radius: f64) -> Self {
        Self { x, y, radius }
    }
}
```

### `req` vs `def` → receiver mapping

| Boring keyword | Rust receiver  |
|----------------|----------------|
| `req`          | `&self`        |
| `def`          | `&mut self`    |

At the top level (no `self`), both `req` and `def` free functions transpile to the same plain `fn` — the keyword choice carries no codegen difference there, only documentation intent.

### Properties — `req` getter + `set` setter

```boring
struct Temperature:
    var float celsius

    req float fahrenheit():
        self.celsius * 9.0 / 5.0 + 32.0

    set fahrenheit(float f):
        self.celsius = (f - 32.0) * 5.0 / 9.0
```

```rust
impl Temperature {
    fn fahrenheit(&self) -> f64 {
        self.celsius * 9.0 / 5.0 + 32.0
    }
    fn set_fahrenheit(&mut self, f: f64) {
        self.celsius = (f - 32.0) * 5.0 / 9.0;
    }
}
// t.fahrenheit()          — getter
// t.set_fahrenheit(212.0) — setter
```

A getter named `name` becomes a `fn name(&self) -> T`; its paired setter becomes `fn set_name(&mut self, value: T)`. Call-site sugar (`t.fahrenheit`, `t.fahrenheit = 212.0`) resolves to these two methods respectively.

### Type-level members — `type`

| Boring | Rust |
|--------|------|
| `type let T NAME = v` | `const NAME: T = v` inside `impl` |
| `type var T name = v` | `static NAME: Mutex<T> = Mutex::new(v)` |
| `type def/req ret f()` | `fn f() -> ret` (no `self`) inside `impl` |
| `type set name(T v):` | `fn set_name(v: T)` (no `self`) inside `impl` |
| `Type.method()` | `Type::method()` |
| `Type.CONST` | `Type::CONST` |

### `as string:`

```boring
as string:
    "({self.x}, {self.y})"
```

```rust
impl std::fmt::Display for Vec2 { /* ... */ }
```

### Composition and implicit conversion — `as Type:`

Rust has no automatic coercion — the generated conversion methods must be called explicitly:

```boring
struct Dog:
    init(pub Animal base, pub string breed)
    as Animal:
        self.base
    req string describe(): self.base.name + " (" + self.breed + ")"

greet(d)
```

```rust
impl Dog {
    fn into_animal(&self) -> Animal { self.base.clone() }          // for casts
    fn into_animal_mut(&mut self) -> &mut Animal { &mut self.base } // for mutation
    fn describe(&self) -> Arc<str> { /* ... */ }
}
// Rust doesn't coerce automatically — call .into_animal() explicitly
greet(d.into_animal());
```

`into_animal_mut` (the `_mut` variant) is only generated when the `as Type:` body is exactly `self.field` — returning `&mut T` out of a computed/temporary value would be invalid Rust, so computed conversion bodies only get the immutable `into_*` method.

### Anonymous call operator — `def ()` / `req ()`

```boring
struct Adder:
    int base
    req int ():
        base + 10

struct Counter:
    var int value = 0
    def ():
        value += 1
```

```rust
impl Adder {
    fn __call__(&self) -> isize { self.base + 10 }
}
impl Counter {
    fn __call__(&mut self) { self.value += 1; }
}
```

`obj()` at a call site dispatches to `__call__` when `obj` is a known struct instance.

### `data` — guarantees and derive whitelist

The compiler statically ensures every `data` type is `Send + Sync + 'static` in the generated Rust, so it can be freely shared and sent across threads, and that it is copyable or clonable without side effects — laid out for CPU cache locality and parallel processing.

Automatic trait derives for `data` include `Debug`, `Clone`, `PartialEq`, and — where every field itself supports it — `Eq` and `Hash`. Unit `data` types (`pass`, no fields) additionally derive `Copy` and `Default`.

---

## Enums and pattern matching → Rust

### Enum representation

```boring
enum Expr:
    Num(int value)
    Add(int left, int right)
    Mul(int left, int right)
```

```rust
#[derive(Clone)]
enum Expr {
    Num(isize),
    Add(isize, isize),
    Mul(isize, isize),
}
```

Enum values auto-derive `Clone`, mirroring the default for structs.

### Constructing variants

```boring
let e = Expr.Num(7)
let a = Expr.Add(3, 4)
```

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

```rust
fn eval(e: Expr) -> isize {
    match e {
        Expr::Num(v)      => v,
        Expr::Add(l, r)   => l + r,
        Expr::Mul(l, r)   => l * r,
    }
}
```

### Struct destructuring in match

```boring
match p:
    Point(x, y) if x == y: "on diagonal"
    Point(x, y):            "off diagonal ({x}, {y})"
```

```rust
match p {
    Point { x, y } if x == y => "on diagonal",
    Point { x, y }           => format!("off diagonal ({}, {})", x, y),
}
```

### Enum variant shorthand

`.Variant` shorthand has no direct Rust equivalent — Rust always requires the
full path (`Direction::North`). The transpiler resolves `.North` to
`Direction::North` itself, using the type context it has already inferred
(the expected parameter type, or an explicit `let T` annotation) at the call
site.

### Enum methods — `req` and `def`

Both keywords transpile to a plain `&self` method when the enum has no
`mut`-qualified variant field:

```boring
enum EColor:
    Red
    Green
    Blue

    def string ename():
        match self:
            Red:   "red"
            Green: "green"
            Blue:  "blue"
```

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

When an enum has at least one `mut`-qualified variant field, every `def`
method on that enum gets a genuine `&mut self`:

```boring
enum Holder:
    Value(mut Point p)

    def bumpit():
        match self:
            Value(p): p.bump()
```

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

Matching bare `self` inside a `&mut self` method always matches `&mut Self` in
the generated Rust — Rust's own match ergonomics then bind `p` as `&mut
Point` automatically, with no `mut p`/`ref mut p` annotation needed or
accepted (writing `mut p` there is a hard compile error: "cannot mutably bind
by value within an implicitly-borrowing pattern"). This only applies to
matching `self` itself; matching a plain owned local of enum type elsewhere
still needs the usual `mut` promotion to call a `def` method through a bound
field, same as any owned match subject.

### Leading-dot static method calls

The transpiler applies `camelCase → snake_case` conversion automatically
when resolving a leading-dot static call against an external (non-Boring-
declared) type:

| Boring | Rust |
|---|---|
| `.fromSecs(5)` | `Duration::from_secs(5)` |
| `.fromMillis(100)` | `Duration::from_millis(100)` |
| `.fromMicros(500)` | `Duration::from_micros(500)` |
| `.North` | `Direction::North` |
| `.Expired` | `Error::Expired` |

### Inline match — `match … with`

The transpiler emits a standard `match` block for the inline form, identical
to the block form's output:

```boring
let msg = match status with 200: "ok", 404: "not found", _: "error"
```

```rust
let msg = match status {
    200 => "ok",
    404 => "not found",
    _   => "error",
};
```

## Traits and extensions → Rust

### Defining a trait

```boring
trait Named:
    req string name()

trait Describable:
    req string describe()
```

```rust
trait Named       { fn name(&self)     -> Arc<str>; }
trait Describable { fn describe(&self) -> Arc<str>; }
```

### Type-level methods in traits

```boring
trait Factory:
    type def Self create()
    type req string type_name()

struct Dog as Factory:
    string name
    pub type def Dog create(): Dog(name = "Rex")
    pub type req string type_name(): "Dog"
```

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

### Declaring trait conformance

Both the struct-header form (`struct Foo as Trait:`) and the `ext Foo as
Trait:` form produce identical generated Rust — a straightforward `impl Trait
for Foo`:

```boring
struct Animal as Named, Describable:
    string species
    string sound

    req string name():     self.species
    req string describe(): "{self.species} says {self.sound}"
```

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

```rust
impl Animal {
    fn louder_than(&self, other: &Animal) -> bool {
        self.sound.len() > other.sound.len()
    }
}
```

### Implementing a trait for an existing type — `ext … as Trait:`

```boring
ext Animal as Greetable:
    req string greet():
        "Hi, I'm a {self.species}!"
```

```rust
impl Greetable for Animal {
    fn greet(&self) -> Arc<str> {
        Arc::<str>::from(format!("Hi, I'm a {}!", self.species))
    }
}
```

### Supertraits

```boring
trait Named:
    req string name()

trait Describable as Named:
    req string describe():
        "{self.name()} (no description)"
```

```rust
trait Named { fn name(&self) -> Arc<str>; }

trait Describable: Named {           // supertrait
    fn describe(&self) -> Arc<str> {
        Arc::<str>::from(format!("{} (no description)", self.name()))
    }
}
```

### Default method implementations

```boring
trait Greetable:
    req string name()

    req string greet():
        "Hello, I'm {self.name()}!"
```

```rust
trait Greetable {
    fn name(&self) -> Arc<str>;
    fn greet(&self) -> Arc<str> {
        Arc::<str>::from(format!("Hello, I'm {}!", self.name()))
    }
}
```

### Associated types

```boring
trait Container:
    type Item
    req Item first()
    req int  count()

struct IntBox:
    [int] values
    type Item = int
    as Container:
        req Item first(): self.values[0]
        req int count():  self.values.length
```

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

Boring's `type Item<&a>` syntax maps directly onto a Rust GAT, with the `&a`
lifetime parameter becoming a Rust `'a`:

```boring
trait Producer:
    type Item<&a>
    req Item<&a> next()

struct Counter:
    init(pub int value)
    type Item<&a> = int

ext Counter as Producer:
    req Item<&a> next():
        self.value + 1
```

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

### Traits as types — `Box<dyn Trait>`

A trait name used as a return or parameter type transpiles to a boxed trait
object:

```boring
trait Drawable:
    req void draw()

req Drawable clone_shape()         # → Box<dyn Drawable>  (heap, dynamic dispatch)
[Drawable] shapes                  # → Vec<Box<dyn Drawable>>
```

```rust
fn clone_shape(&self) -> Box<dyn Drawable> { … }
shapes: Vec<Box<dyn Drawable>>,
```

### Downcasting a trait object

The transpiler generates a hidden supertrait, `BoringAnyCast`, and implements
it for every struct/enum that is ever used as an `as` downcast target. This
is what lets a checked downcast (`n as A`) work against a `Box<dyn Trait>`
value at runtime:

```boring
def pick(Node n):
    let a = n as A
    ...
```

```rust
pub trait BoringAnyCast { fn boring_as_any(&self) -> &dyn std::any::Any; }
pub trait Node: BoringAnyCast { fn name(&self) -> Arc<str>; }
impl BoringAnyCast for A { fn boring_as_any(&self) -> &dyn std::any::Any { self } }   // one per implementor

fn pick(n: Box<dyn Node>) {
    let a = n.boring_as_any().downcast_ref::<A>().cloned();   // Option<A>
    ...
}
```

The transpiler adds the `BoringAnyCast` supertrait only to traits that have
an implementor used as an `as` target, so a program that never downcasts
compiles exactly as before.

The downcast result is produced by cloning the value out of the trait object
via `downcast_ref` + `.cloned()` — structs auto-derive `Clone`, so a struct
holding a non-`Clone` field cannot be downcast this way, and `rustc` reports
it as a normal trait-bound error at the generated `impl` site. `boring run`,
which has no such restriction, hands back the same object instead of a copy.

### Introspect — generated Rust reflection

`Introspect` compiles to a small fixed set of Rust types plus one
synthesized `impl` per conforming struct/enum:

```boring
struct Point as Introspect:
    float x
    float y
    string label

let info = p.introspect()
```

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

Each `Field`/`Method` carries a plain Rust `fn` pointer, wrapped in `Option`
(`None` when `isCallable`/a setter isn't available — no closures either way,
nothing to capture, one named free function per field/method) that
downcasts the `&dyn Introspect`/`&mut dyn Introspect` it's given back to the
concrete type via `std::any::Any` before touching the real field/method —
this is what lets a `Field`/`Method` resolved from one instance be called
against any other instance of the same type.

**Caching.** The `IntrospectInfo` returned by `.introspect()` isn't rebuilt
on every call — it's backed by a per-type `static` (`OnceLock`, one entry for
a struct; a `OnceLock<Vec<IntrospectInfo>>` indexed by `variantIndex()` for
an enum, since fields vary by variant but nothing about *how* to compute them
depends on which instance is asking). This is transparent to Boring source —
`let info = w.introspect(); info.fields` behaves identically whether the
underlying Rust value is owned or `&'static` — Boring already treats every
struct-typed value as reference-like (see the parameter-passing rules). (The
same pattern backs `Device(index = n)` adapter enumeration in the wgpu host
emitter — a static computed once, not a language-level feature.)

**Why recursing through `Actor`/`Guard` fails on the second level.**
`'actor`/`'guard` fields work for the FIRST level of recursive reflection —
`inner_obj.introspect()` shows the nested value's shape — but a
`Field`/`Method` obtained from THAT `introspect()` call, used again against
the same `inner_obj`, fails cleanly rather than working: `RefCell`/`Mutex`/
`RwLock`'s own `Introspect` impl deliberately does not delegate the internal
downcast hook through the lock (the same borrow-checker wall that killed an
earlier `getMut()` design for this feature — a lock guard's lifetime is
independent of `&self`'s, so a reference borrowed from a temporary guard can
never be handed back). This is a real, permanent limitation of the Rust
implementation, not a bug.

### Dynamic dispatch (Introspect collections)

```boring
let [Introspect] items = [Point(x = 1.0, y = 2.0, label = "a"), Shape.Circle(3.0)]
for item in items:
    print item.introspect().typeName
```

```rust
let items: Vec<Box<dyn Introspect>> = vec![
    Box::new(Point { x: 1.0, y: 2.0, label: Arc::from("a") }),
    Box::new(Shape::Circle(3.0)),
];
for item in &items {
    println!("{}", item.introspect().typeName);
}
```

---

## 11. Error Handling → Rust mapping

### Standard error enum — `Error`

The built-in `Error` enum is generated roughly as:

```boring
# Built-in variants: Error.Expired, Error.Cancelled, Error.NotFound, Error.InvalidInput, Error.OutOfBounds
throw Error.NotFound
```

```rust
#[derive(Debug, Clone)]
enum Error { Expired, Cancelled, NotFound, InvalidInput, OutOfBounds }
impl std::fmt::Display for Error { … }
impl std::error::Error for Error {}
```

> The full generated representation of `throw`/`catch` (`BoringError`, `TypeId` dispatch, typed vs. untyped throws) is covered in depth in [Error handling internals](#error-handling-internals), and Boring/Rust `Result` interop in [Advanced — Compatibility with Rust Result types](#advanced--compatibility-with-rust-result-types).

`try? expr` lowers to `.ok()` on the underlying `Result`, regardless of whether that `Result` was produced by Boring's own `throws` desugaring or written directly against an externally-declared function returning `Result<T, E>`:

```boring
int divide(int a, int b) throws:
    guard b != 0 else throw "division by zero"
    a / b

let r1 = try? divide(10, 2)   # 5
let r2 = try? divide(10, 0)   # nil
```

```rust
fn divide(a: isize, b: isize) -> Result<isize, Box<dyn std::error::Error>> {
    if b == 0 { return Err("division by zero".into()); }
    Ok(a / b)
}

let r1 = divide(10, 2).ok();   // Some(5)
let r2 = divide(10, 0).ok();   // None
```

---

## 12. Optionals → Rust mapping

`T?` is `Option<T>`:

```boring
let int? some_val = 42
let int? no_val   = nil
```

```rust
let some_val: Option<isize> = Some(42);
let no_val:   Option<isize> = None;
```

`else` nil-coalescing compiles to `Option::unwrap_or`:

```boring
print "{some_val else 0}"
print "{no_val   else 0}"
```

```rust
println!("{}", some_val.unwrap_or(0));
println!("{}", no_val.unwrap_or(0));
```

Optional chaining `?.` compiles to a chain of `Option::and_then`/`Option::map`:

```boring
let name = user?.profile?.name
```

```rust
let name = user.and_then(|u| u.profile).map(|p| p.name);
```

---

## 13. Generics → Rust mapping

### Generic functions / structs

```boring
T identity(T x): x
T first([T] items): items[0]

struct Pair<T, U>:
    T first
    U second
```

```rust
fn identity<T>(x: T) -> T { x }
fn first<T>(items: Vec<T>) -> T { items[0].clone() }

struct Pair<T, U> { first: T, second: U }
```

### Trait constraints — `as`

```boring
struct Wrapper<T as Display>:
    T item

string describe<T as Display>(T x):
    "value: {x}"

struct Tagged<T as Display + Eq>:
    T value
    string tag
```

```rust
struct Wrapper<T: Display> { item: T }
fn describe<T: Display>(x: T) -> String { format!("value: {}", x) }
struct Tagged<T: Display + Eq> { value: T, tag: String }
```

### Trait shorthand `<Trait>` → Rust types

| Boring | Rust | When |
|---|---|---|
| `Drawable f()` | `Box<dyn Drawable>` | Different concrete types at runtime |
| `<Drawable> f()` | `impl Drawable` | Single use, function picks type |
| `<Drawable> f(<Drawable> x)` | `(impl Drawable) -> impl Drawable` | Independent impl params |
| `T f<T as Drawable>(T x)` | `fn<T: Drawable>(T) -> T` | Same type in multiple positions |
| `struct S<T as Drawable>` | `struct S<T: Drawable>` | Generic struct with bound |

```boring
<Drawable> scale(float factor): ...
string describe(<Drawable> shape): ...
<Drawable> transform(<Drawable> other): ...
```

```rust
fn scale(&self, factor: f64) -> impl Drawable { … }
fn describe(&self, shape: impl Drawable) -> Arc<str> { … }
fn transform(&self, other: impl Drawable) -> impl Drawable { … }
```

### Labelled generic arguments

A labelled generic argument list (`Pair<K = int, V = string>`) has no Rust construct of its own — labels are resolved against the callee's declaration at parse time and replaced by ordinary positional arguments before the checker, interpreter, transpiler or monomorphizer ever see them. `Pair<K = int, V = string>` and `Pair<int, string>` therefore produce the exact same generated code, e.g. `Pair::<isize, Arc<str>>`.

### Qualifier parameters → Rust specialisation

A qualifier parameter (`struct Board<'elem>`) never reaches the generated Rust as a generic — each instantiation becomes its own plain, non-generic Rust struct. `Board<elem'actor>` and `Board<elem'inline>` compile to distinct structs, conventionally named `Board_actor` and `Board_inline` (the same naming scheme the monomorphizer uses for an ordinary generic specialisation such as `Pair_int_string`), each with its own inherent `impl` block (including its own `ext` methods) — there is no shared generic `Board<Q>` anywhere in the output, which is why the Rust stays readable.

**A type argument carries its qualifier.** When a plain `<T>` binds to a qualified concrete type — `T = Counter'actor` from `Entry(c)` where `c: Counter'actor` — the declaration is specialised per qualified argument too: `Entry<Counter'actor>` compiles to its own struct, named `Entry_Counter_actor` following the same convention. A use of `T` inside the body then emits whatever that qualifier requires (a `.lock().unwrap()` for an `'actor`, a direct field access for an `'owned`), fixed once at monomorphization time rather than being generic over the qualifier at runtime.

`boring run` ignores qualifiers entirely (the interpreter has no monomorphizer); `boring build` is where this specialisation happens.

> The full depth of qualifier-parameter monomorphization (bounds, defaults, chains, forwarding to an enclosing struct, enums/`ext` blocks) is in [Advanced — Qualifier parameters in depth](#advanced--qualifier-parameters-in-depth); turbofish specialisation in depth is in [Advanced — Explicit type arguments in depth](#advanced--explicit-type-arguments-in-depth).

### Const generics — `<uint N>` → Rust types

```boring
struct Stack<T, uint N>:
    [T] data
    int len

    req uint capacity(): N
    req bool is_full():  len == N as int
```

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

```boring
T get(Stack<T, uint N> s, int i):
    guard i < N as int else throw Error.OutOfBounds
    s.data[i]

uint capacity_of(Stack<T, uint N> s):
    N
```

```rust
fn get<T: Clone + std::fmt::Debug, const N: usize>(s: &Stack<T, N>, i: isize) -> T {
    if !(i < N as isize) { return Err(…) }
    s.data[i as usize].clone()
}
fn capacity_of<T: Clone + std::fmt::Debug, const N: usize>(s: &Stack<T, N>) -> usize { N }
```

| Boring syntax | Rust equivalent | Notes |
|---------------|-----------------|-------|
| `<uint N>` | `const N: usize` | Most common — array lengths, capacities |
| `<int N>` | `const N: isize` | Signed integer constant |
| `<bool B>` | `const B: bool` | Feature flag at compile time |

> `uint` maps to `usize` (not `u64`) for const generics specifically — `usize` is the standard Rust type for sizes and indices, matching how array/collection indices are represented elsewhere in the mapping.

### Untyped parameters and fields → generated type parameter names

An untyped `def` parameter (`def show(label, value)`) becomes a fresh Rust generic type parameter per parameter, named `T_<parameter>` in the generated signature (`fn show<T_label: Display, T_value: Display>(label: T_label, value: T_value)`) — the same name surfaced in Boring-level diagnostics. Likewise, an untyped struct field becomes a fresh Rust generic type parameter named `T_<field>` on the generated struct (`struct Response<T_status, T_payload> { status: T_status, payload: T_payload }`).

Bounds inferred from how the parameter/field is used in the body (`Display`, `PartialEq`, `PartialOrd<...>`, an arithmetic operator trait with `Output = T_n`, `Copy`, ...) are emitted as trait bounds on that generated type parameter. A use that cannot be bounded this way (a method call rustc can't resolve generically, `x + 1`, passing to a function outside the visible scope) is not caught by Boring's own checker — it surfaces only once rustc compiles the generated Rust and rejects it with the missing bound named against `T_<parameter>`/`T_<field>`; adding an explicit Boring type to the parameter or field is the fix.

Before the "naming the struct in a type" check existed (an implicit-parameter struct mentioned bare in a type position, e.g. `Response` instead of `Response<int, string>`), this same gap reached `boring build`'s generated Rust unconstrained and surfaced there as rustc error `E0107` ("wrong number of type arguments"). The checker now reports it directly in Boring terms (naming the struct and its implicit parameters) in both `boring run` and `boring build`, so this particular case no longer depends on reading generated Rust to diagnose.

---

## 14. Closures and Higher-Order Functions — Rust mapping

### Inline and block closures

```boring
let double  = (n): n * 2
let add_one = (n): n + 1
```

**Rust equivalent**
```rust
let double  = |n: isize| n * 2;
let add_one = |n: isize| n + 1;
```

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

### Trailing closures

```boring
let words = ["hello", "world", "boring"]

let a = words.map((w): w.upper())
let b = words.map (w): w.upper()
```

**Rust equivalent**
```rust
numbers.iter().map(|n| n * 2).collect::<Vec<_>>()
numbers.iter().filter(|n| n % 2 == 0).cloned().collect::<Vec<_>>()
```

### Closure shorthand

```boring
people.map(:name)
people.filter(:age >= 18)
words.filter(:length > 3)
```

**Rust equivalent**
```rust
people.iter().map(|p| p.name.clone()).collect::<Vec<_>>();
people.iter().filter(|p| p.age >= 18).cloned().collect::<Vec<_>>();
words.iter().filter(|__x| __x.len() as isize > 3).cloned().collect::<Vec<_>>();
```

### Trailing array-block sugar — desugared Rust

When the collect block contains `if`/`elif`/`else` or `for` lines, it desugars to an imperative `Vec` builder rather than a plain array literal:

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

---

## 15. Modules — Rust mapping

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

```boring
use math_utils.*
```
```rust
use math_utils::*;
```

```boring
use math_utils.hypot
use math_utils.hypot, clamp_f
```
```rust
use math_utils::hypot;
use math_utils::{hypot, clamp_f};
```

```boring
use std.collections.HashMap, HashSet
use std.io.Write, BufRead
```
```rust
use std::collections::{HashMap, HashSet};
use std::io::{Write, BufRead};
```

### Same-project multi-file — duplicate external `use` across sibling files (`E0252`)

**Gotcha — duplicate `use` of the same external item across two sibling
files is a real `E0252`.** When two files that both get pulled into the
same compiled program each `use` the same external (non-Boring) item, and
both files end up inlined into one flat Rust scope, `rustc` sees the same
`use` line twice in one module and rejects it:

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

```boring
use NodeRef as Node'shared      # Arc<Node> or Rc<Node> depending on --threading
use Score   as int              # isize
```

**Rust equivalent**
```rust
type NodeRef = Arc<Node>;
type Score   = isize;
```

### Newtype wrappers — `type … as`

```boring
type UserId  as uint
type OrderId as uint
type Email   as string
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

Function-type aliases:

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

### Built-in Types & Functions Reference — crate dependencies

`graphemes()`, `graphemeCount`, `displayWidth` and `graphemeSlice` use the
`unicode-segmentation` and `unicode-width` crates, in the interpreter and in
generated projects alike (the transpiler adds them to the generated
`Cargo.toml` only when used), so both modes always agree.

---

## 16. Pipe Operator (`|>`) — Rust output mapping

| Right-hand side | Boring desugaring | Rust output |
|-----------------|-------------------|-------------|
| Field name      | `value \|> field`  | `value.field` |
| Known function  | `f(value, args)`  | `f(value, args)` |
| Method name     | `value.f(args)`   | `value.f(args)` |
| Forced method   | `value \|> .f(args)` | `value.f(args)` |

---

## 17. Streams (`stream` / `yield`) — Rust mapping

### Stream methods — Rust equivalent

```boring
stream req int upTo(int n):
    ...
```

**Rust equivalent** (`stream req int upTo`, sequential body)
```rust
fn upTo(&self, n: isize) -> impl Iterator<Item = isize> + '_ { … }
```
The `+ '_` is emitted on every method stream (Rust 2021 does not capture `&self` implicitly), for both the `impl Iterator` and `impl Stream` forms.

A `stream` method with `throws` always uses the async `try_stream!` macro form (from the `async-stream` crate), and `throw` inside it ends the stream with the error. A free function without a `task`/async-call requirement is transpiled as a plain (non-`async`) function; one that contains `wait`/`task` calls is transpiled as `async fn` automatically, matching the plain-function promotion described in book.md.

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

```boring
for x in count_up(5):
    ...
```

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

## Channels, task handles, and futures → Rust mapping

### Channel creation and capacity

The transpiler extracts the channel capacity from whichever position it appears — second type argument or first call argument — and forwards it to the backend.

| Mode | Boring | Rust emitted |
|------|--------|--------------|
| Multi-thread (default) | `channel<int>(32)` or `channel<int, 32>` | `tokio::sync::mpsc::channel::<isize>(32)` |
| Single-thread | `channel<int>(32)` or `channel<int, 32>` | `local_channel::mpsc::channel::<isize>()` — unbounded |
| Kernel (`channel<T, N>`) | `channel<int, 32>` | `kernel_channel::<isize, 32>()` → `KernelSender/Receiver<isize, 32>` |
| Kernel (`channel<T>(cap)`) | `channel<int>(32)` | `dyn_kernel_channel::<isize>(32)` → `DynKernelSender/Receiver<isize>` |

In single-thread mode (`--threading single`), `channel` maps to `local_channel::mpsc` instead of tokio mpsc. `local_channel` is **unbounded** — the capacity argument is accepted syntactically but has no effect at runtime.

### Sending, receiving, and the full example

```boring
let tx, rx = channel<int>(4)
tx.send(v)
for n in rx:
    ...
```

```rust
let (tx, mut rx) = tokio::sync::mpsc::channel::<isize>(4);

tx.send(v).await.unwrap();

while let Some(n) = rx.recv().await { … }
```

Functions that contain a `channel(…)` call or a `task:` expression are automatically marked `#[tokio::main] async`.

**Rules:**
- The receiver variable is always `mut` (required by `tokio::sync::mpsc::Receiver`, whose `recv` method takes `&mut self`).
- Dropping all senders closes the channel — the receiver loop exits cleanly.
- Multiple senders are supported via `tx.clone()`.

### Other channel kinds → Rust types

| Boring | Tokio (multi-thread) | Single-thread | Use case |
|--------|----------------------|---------------|----------|
| `oneshot<T>()` | `tokio::sync::oneshot` | `tokio::sync::oneshot` | Single response — request/reply |
| `broadcast<T>(cap)` | `tokio::sync::broadcast` | `local_broadcast` (`!Send`) | Fan-out to N independent consumers |
| `watch<T>(initial)` | `tokio::sync::watch` | `tokio::sync::watch` | Observable current value |

#### `oneshot<T>()` — single-shot response

```boring
let tx, rx = oneshot<int>()
task: tx.send(42)
let result = rx.value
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

Both endpoints are `Send`. The same backend (`tokio::sync::oneshot`) is used in both single-thread and multi-thread mode.

#### `broadcast<T>(cap)` — fan-out

```boring
let tx, rx = broadcast<string>(16)
let rx2 = tx.subscribe()
...
for msg in rx:  print "rx1: {msg}"
for msg in rx2: print "rx2: {msg}"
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

**Single-thread mode** — broadcast maps to an inlined `local_broadcast` primitive (emitted as a prelude in the generated file). It uses `Rc<RefCell<VecDeque<T>>>` per subscriber slot and `tokio::sync::Notify` for wakeups. The only bound on `T` is `Clone`. The API is identical at the Boring level; only the emitted Rust differs:

```boring
let tx, rx = broadcast<string>(16)
let rx2 = tx.subscribe()
tx.send("hello")
for msg in rx: ...
```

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

```boring
let tx, rx = watch<int>(0)
...
for val in rx:
    print "changed: {val}"
    if val >= 2: break
print "current: {rx.value}"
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

`watch` is available in both multi-thread and single-thread modes — `tokio::sync::watch` is used in both (its internals use `Arc`, which is always `Send`).

---

### Task handles → `JoinHandle`

`task f()` spawns via `tokio::spawn` and the handle Boring exposes is backed by a `tokio::task::JoinHandle<T>`.

```boring
let f1 = task fetch_users()
let users = f1.value

let users2, products2 = join(task fetch_users(), task fetch_products())
```

```rust
let f1 = tokio::spawn(async move { fetch_users().await });

let users = f1.await.expect("task panicked");

let (__jh0, __jh1) = tokio::join!(
    tokio::spawn(async move { fetch_users().await }),
    tokio::spawn(async move { fetch_products().await }),
);
let users2    = __jh0?;
let products2 = __jh1?;
```

Inside a `throws` function `.value` becomes `.await?`; elsewhere it becomes `.await.unwrap()`.

### `Future<T>` → polling and cancellation codegen

```boring
let f = task compute(21)
f.done
f.value(.fromSecs(5))
f.cancel()
```

```rust
let f = tokio::spawn(async move { compute(21).await });

// f.done
tokio::time::timeout(std::time::Duration::ZERO, f).await.is_ok()

// f.value(.fromSecs(5))
tokio::time::timeout(Duration::from_secs(5), f).await
    .map_err(|_| Error::Expired)??

// f.cancel()
__cancel_f.cancel()
```

### `wait` → `tokio::time::sleep`

`wait dur` is equivalent to `tokio::time::sleep(dur).await`.

```boring
task monitor():
    var ticks = 0
    loop:
        wait Duration.fromSecs(1)
        ticks += 1
        log.info("heartbeat #{ticks}")
        if ticks >= 5: break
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

#### Absolute deadline dispatch — `Instant`

The transpiler automatically picks the right primitive based on the argument's type:

| Boring | Generated Rust |
|---|---|
| `wait(Duration.fromSecs(n))` | `tokio::time::sleep(Duration::from_secs(n)).await` |
| `wait(Instant.now() + dur)` | `tokio::time::sleep_until(instant).await` |
| `wait(deadline)` *(Instant variable)* | `tokio::time::sleep_until(deadline).await` |

#### Wall-clock time — `SystemTime`

```boring
use std.time.SystemTime
use std.time.UNIX_EPOCH

def uint64 unixTimestamp() throws:
    SystemTime.now().durationSince(UNIX_EPOCH).asSecs()
```

This maps directly to `(SystemTime::now().duration_since(UNIX_EPOCH)?).as_secs()`. As for other operations known to return `Result`, Boring inserts the Rust propagation `?` inside a `throws` function; source-level `?.` remains the optional-chaining operator.

#### `task(Duration): body` — built-in timeout codegen

`task(dur): body` is equivalent to spawning `tokio::spawn(async move { tokio::time::timeout(dur, body).await? })`.

```boring
let f = task(Duration.fromSecs(5)): fetch(url)
let res = f.value
```

**Rust equivalent**
```rust
let f = tokio::spawn(async move {
    tokio::time::timeout(Duration::from_secs(5), async move {
        fetch(url).await
    }).await?
});
// f.await.unwrap()?  →  T or Error::Expired
```

### `timeout` → `tokio::time::timeout` / `timeout_at` / `select!`

The transpiler picks `timeout` or `timeout_at` based on the type of the first argument (`Duration` vs. `Instant`):

```boring
timeout(Duration.fromSecs(5)): fetch(url)
timeout(Instant.now() + Duration.fromSecs(5)): fetch(url)
```

```rust
// Duration → tokio::time::timeout(dur, …).await?
// Inline Instant → tokio::time::timeout_at(instant, …).await?
tokio::time::timeout(dur, fetch(url)).await?
tokio::time::timeout_at(instant, fetch(url)).await?
```

Inside a **cancellable** `task` function (one that can receive `.cancel()`), `timeout` races three branches simultaneously using `select!`: the future itself, the timer, and the cancellation token. Both expiry and cancellation throw distinct typed errors (`Error.Expired` / `Error.Cancelled`).

| Boring | Generated Rust |
|---|---|
| `timeout(dur): f()` | `tokio::time::timeout(dur, f()).await?` |
| `timeout(Instant.now() + d): f()` | `tokio::time::timeout_at(instant, f()).await?` |
| `timeout(deadline, (): f())` *(Instant variable)* | `tokio::time::timeout_at(deadline, f()).await?` |
| *(in cancellable)* `timeout(dur): f()` | `tokio::select! { r = f() => Ok(r), _ = sleep(dur) => Err(Expired), _ = cancel => Err(Cancelled) }?` |

---

## Ownership qualifiers — Rust types

Every ownership qualifier resolves to a concrete Rust type, chosen from the
`--threading single`/`--threading multi` column:

| Boring type        | `--threading multi`                   | `--threading single`  |
|--------------------|---------------------------------------|-----------------------|
| `T'inline`         | `T`                                   | `T`                   |
| `T'owned`          | `Box<T>`                              | `Box<T>`              |
| `T'shared`         | `Arc<T>`                              | `Rc<T>`               |
| `T'actor`          | `Arc<std::sync::Mutex<T>>`            | `Rc<RefCell<T>>`      |
| `T'actor'task` / `T'task` | `Arc<tokio::sync::Mutex<T>>`   | not supported         |
| `T'guard`          | `Arc<std::sync::RwLock<T>>`           | `Rc<RefCell<T>>`      |
| `T'guard'task`     | `Arc<tokio::sync::RwLock<T>>`         | not supported         |
| `T'atomic`         | `Arc<AtomicX>`                        | `Rc<Cell<X>>`         |
| `T'shared'weak`    | `std::sync::Weak<T>`                  | `Weak<T>`             |
| `T'actor'weak`     | `std::sync::Weak<Mutex<T>>`           | `Weak<RefCell<T>>`    |
| `T'guard'weak`     | `std::sync::Weak<RwLock<T>>`          | `Weak<RefCell<T>>`    |
| `T'static`         | `&'static T`                          | `&'static T`          |
| `T'inline'observed`| `BoringObserved<T>`                   | `BoringObserved<T>`   |
| `T'owned'observed` | `BoringObserved<Box<T>>`              | `BoringObserved<Box<T>>` |
| `T'actor'observed` | `BoringObserved<Arc<Mutex<T>>>`       | `BoringObserved<Rc<RefCell<T>>>` |
| `T'guard'observed` | `BoringObserved<Arc<RwLock<T>>>`      | `BoringObserved<Rc<RefCell<T>>>` |
| `T?`               | `Option<T>`                           | `Option<T>`           |

A bare, unqualified struct/enum binding has no fixed row of its own: in managed
mode it resolves to the same representation as `T'actor` (`--threading multi`,
default) or `RefCell<T>` (`--threading single`); which concrete qualifier an
*inferred* (unannotated) binding actually gets is decided by the algorithm in
book.md's "Qualifier Inference" chapter — this table only fixes what each
*explicit* qualifier means once chosen.

Qualifier shorthands, independent of `--mode`/`--threading`:

| Boring shorthand | Rust |
|------------------|------|
| `T?` | `Option<T>` |
| `[T]` | `Vec<T>` |
| `{T}` | `HashSet<T>` |
| `{K=V}` | `HashMap<K, V>` |

**Qualifier passing semantics and mutability, with their Rust shape:**

| Qualifier | Rust shape passed | Mutability |
|---|---|---|
| `'shared` | `&Arc<T>` — no refcount increment | forbidden — immutable shared ref |
| `'actor` | `&Arc<Mutex<T>>` — no refcount increment | interior mutability — exclusive lock (`Mutex`) |
| `'guard` | `&Arc<RwLock<T>>` — no refcount increment | interior mutability — shared reads / exclusive writes (`RwLock`) |
| `'inline` | move | determined by `let`/`mut`/`var` |
| `'owned` | move | determined by `let`/`mut`/`var` |

### `'observed` — generated shape

For a `T'inline'observed` (or `'owned'observed`, `'actor'observed`, `'guard'observed`) binding or field, the transpiler wraps the value in `BoringObserved<V>`, conceptually:

```boring
mut count'inline'observed = 0
```

```rust
struct BoringObserved<V> { value: V, subscribers: /* separate, independently-locked list of callbacks */ }
```

`V` is exactly whatever the base qualifier alone would already produce (see the
table above) — `'inline'observed`/`'owned'observed` need no sharing at all, so
`subscribers` is a plain local list; `'actor'observed`/`'guard'observed` need
`subscribers` to be its own ref-counted, lockable storage too, kept **separate**
from `value`'s own lock (if any) specifically so `.value` stays a plain, cheap
field access that never touches `subscribers`.

`'shared'observed` is rejected at the type level: `'shared` lowers to a bare
`Rc<T>`/`Arc<T>`, which has no lock for a write to hook a notification onto.

### `'observed` — auto-derive interaction

`BoringObserved<V>` has its own hand-written `Clone`/`Debug`/`PartialEq`/`Default`
impls, each bounded only on `V` (never on its internal subscriber-list
bookkeeping, which is always `Rc`/`Arc`-based regardless of base qualifier and so
never needs a bound of its own). A containing struct's auto-derived
`Clone`/`Debug`/`PartialEq` therefore works for an `'observed` field of any base
exactly when `V` itself satisfies the same trait — always true for
`'actor'observed`/`'guard'observed` (`V` is `Arc<Mutex<T>>`/`Arc<RwLock<T>>`,
never conditional on `T`), and true for `'inline'observed`/`'owned'observed`
whenever the wrapped struct `T` itself would already get that trait (the
ordinary case). No separate "does the wrapped struct actually implement Clone"
recursive check was added for this — Boring has no such recursive check for an
ordinary non-observed nested struct field either (a pre-existing, orthogonal
gap, not something this extension needs to fix on its own). In non-async
multi-thread mode specifically, a struct with an `'actor'observed`/
`'guard'observed` field skips `PartialEq` (mirroring the pre-existing exclusion
for a plain `'actor`/`'guard` field in that same mode — `Arc<Mutex<T>>`/
`Arc<RwLock<T>>` has none there either).

### `'static` — Rust equivalent

```boring
let Config'static APP_CONFIG = Config(debug = false)

def show(Config'static cfg): print "debug: {cfg.debug}"

show(APP_CONFIG)
```

```rust
static APP_CONFIG: std::sync::LazyLock<Config> =
    std::sync::LazyLock::new(|| Config { debug: false });

fn show(cfg: &'static Config) { println!("debug: {}", cfg.debug); }

show(&APP_CONFIG);
```

A Rust `static`/`LazyLock<T>` requires `T: Sync` regardless of the threading
flag. This is why a `'static` value that nests a `'shared`/`'actor`/`'guard`/
`'weak` field is rejected under `--threading single` specifically: those
qualifiers collapse to non-`Sync` `Rc`/`RefCell` in single-thread mode, whereas
under `--threading multi` they're already `Arc`-based and `Sync`, so nesting one
there is fine:

```boring
struct Outer:
    Inner'shared inner

let Outer'static G = Outer(inner = Inner())
# --threading single: error, 'shared collapses to Rc<T>, not Sync
# --threading multi:  fine, 'shared is Arc<T>, Sync
```

A generic struct's `type let` field whose type does not depend on the struct's
own type parameter becomes a genuine `static` in Rust (one instance, regardless
of how many monomorphized copies of the generic struct exist). A field whose
type *does* depend on the type parameter has no single Rust `static` it could
live in while the struct stays generic — a Rust `static` item cannot itself be
generic — which is why it's only accepted once a concrete (turbofish-specialized)
non-generic copy of the struct exists to hang the `static` off of.

### `'atomic` — Rust equivalent

```boring
mut counter'atomic = 0
counter += 5             # fetch_add — a single atomic instruction
let old = counter.swap(100)
```

lowers to `std::sync::atomic` operations (`Rc<Cell<X>>` under `--threading
single`, since there's no real concurrency to protect against there). Scalar
types map to: `int`/`isize` → `AtomicIsize`, `uint`/`usize` → `AtomicUsize`,
`bool` → `AtomicBool`, and each fixed-width `intN`/`uintN` (8/16/32/64) → the
matching `AtomicI{N}`/`AtomicU{N}`. `float`/`float32`/`float64` have no stable
`std::sync::atomic` float type, and `int128`/`uint128` have no `AtomicI128`/
`AtomicU128` in stable `std`, so neither is accepted. All generated operations
use `Ordering::SeqCst` — the conservative default; there's no ordering-tuning
surface yet.

### Build modes — Rust consequences

```
boring build --mode strict|managed     # memory management (default: strict)
boring build --threading single|multi  # concurrency model (default: multi)
```

`--threading` is not available for the `--linux` target. `--threading multi`
makes every shared qualifier `Arc`-based (thread-safe, `Send + Sync`);
`--threading single` makes them `Rc`/`RefCell`-based instead (cheaper, no
atomic refcounting, but not `Send`/`Sync`, and `'actor'task`/`'guard'task`
become unavailable since there is no thread-safe lock to hold across an
`.await` in that mode). `--mode managed` additionally changes what an
unannotated/inferred struct binding resolves to, per the qualifier-inference
fallback (see book.md's Qualifier Inference chapter for when inference picks
this path).

### Weak references — Rust equivalent

| Qualifier          | Rust type (multi)               |
|--------------------|----------------------------------|
| `T'shared'weak`    | `std::sync::Weak<T>`            |
| `T'actor'weak`     | `std::sync::Weak<Mutex<T>>`     |
| `T'guard'weak`     | `std::sync::Weak<RwLock<T>>`    |

**Assigning** a strong reference to a weak binding calls `Rc::downgrade` or
`Arc::downgrade`. Calling **`.upgrade()`** calls the matching `Weak::upgrade`,
returning the strong reference or `nil` (`None`) if the object was already
dropped.

```boring
let Resource'shared strong = Resource(label = "config.toml")
let Resource'shared'weak w1 = strong

let r = w1.upgrade()!
print r.label
```

```rust
let strong: Arc<Resource> = Arc::new(Resource { label: Arc::from("config.toml") });
let w1: std::sync::Weak<Resource> = Arc::downgrade(&strong);

let r = w1.upgrade().unwrap();
println!("{}", r.label);
```

The transpiler selects `Weak<T>` (single-thread) or `std::sync::Weak<T>`
(multi-thread) based on `--threading`.

### Scoped access blocks (`with`) — Rust equivalent

```boring
var mut c'actor = Counter(0)

with c:
    c.increment()
    c.increment()
    c.increment()
print c.value   # 3
```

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

Outside a `with` block, a `T'actor`/`T'guard` value acquires and releases its
lock **once per method call or field access** — `c.increment()` transpiles to
`c.lock().unwrap().increment()`. `with` holds the `MutexGuard`/`RwLockGuard`
across the whole block instead of re-acquiring it per statement. `'actor`/
`'actor'task` always acquire the same `Mutex` either way — a `Mutex` has no
shared-read mode, so the compiler's read/write scan only decides which method
calls are legal inside the block (`def` vs `req`), not what gets locked;
`'guard`'s `RwLock` does distinguish `.read()` from `.write()` based on that
scan.

### Built-in type aliases — Rust equivalent

Primitives (`int`, `uint`, `float`, `bool`) are always `Copy` Rust types — they
carry no qualifier. `string` always compiles to `Rc<str>` (single-thread) or
`Arc<str>` (multi-thread).

```boring
let int x  = 42
let uint n = 100
```

```rust
let x: isize = 42;
let n: usize = 100;
```

---

### Defer → Rust

`defer` blocks are hoisted to run just before every return path of the enclosing function,
in LIFO order:

```boring
string with_cleanup():
    var log = ""
    defer: log = "{log}+closed"
    log = "open+work"
    log
```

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

### Tasks (Async) → Rust

#### Declaring a `task` function

```boring
task int fetch(int a, int b): a + b
```

```rust
async fn fetch(a: isize, b: isize) -> isize { a + b }
```

#### Spawning a task — `task expr` / `task: expr`

```boring
let f1 = task fetch(10, 20)
let f2 = task fetch(99, 1)
let f3 = task: fetch(1, 2)
```

```rust
let f1 = tokio::spawn(async move { fetch(10, 20).await });
let f2 = tokio::spawn(async move { fetch(99, 1).await });
let f3 = tokio::spawn(async move { fetch(1, 2).await });
```

#### Detached task — fire and forget

```boring
task log("hello")
task log("world")
print "main done"
```

```rust
tokio::spawn(async move { log("hello").await });  // JoinHandle dropped → detached
tokio::spawn(async move { log("world").await });
println!("main done");
```

`main` transpiles to the same `#[tokio::main] async fn main()` shown under "`main` — entry point" below whenever the compiler detects async usage, even without an explicit `task` qualifier on `main` itself.

#### CPU-bound tasks — automatic `spawn_blocking`

When `task` is applied to a function declared with `def` (synchronous), the compiler emits
`tokio::task::spawn_blocking` instead of `tokio::spawn`. No annotation is needed — the
function's declaration (`task` vs `def`) tells the compiler everything:

```boring
let f1 = task fetch(url)       # fetch is `task` → tokio::spawn
let f2 = task compress(data)   # compress is `def` → tokio::task::spawn_blocking

print f1.value
print f2.value
```

```rust
let f1 = tokio::spawn(async move { fetch(url).await });
let f2 = tokio::task::spawn_blocking(move || compress(data));

println!("{}", f1.await.unwrap());
println!("{}", f2.await.unwrap());
```

| Function declared as | `task f(args)` emits |
|---|---|
| `task f(…):` (async) | `tokio::spawn(async move { f(args).await })` |
| `def f(…):` (sync) | `tokio::task::spawn_blocking(move \|\| f(args))` |

Block-form `task: { ... }` always uses `tokio::spawn`, since a block may contain channel
sends, actor method calls, or other async operations that look synchronous but require the
async runtime. A block that is purely synchronous and extracted into a named `def` function
is auto-detected and routed to `spawn_blocking` as shown above.

#### Awaiting a future — `.value` and `.wait`

```boring
task int compute(int n): n * n

def main():
    let f = task compute(7)
    let result = f.value
    print result

    let fn = task notify("ping")
    fn.wait
    print "notified"
```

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

#### Awaiting with a timeout — `.value(dur)` and `.wait(dur)`

```boring
let handle = task fetch(url)

let result = handle.value(dur)
let result = handle.value(inst)
```

```rust
let handle = tokio::spawn(async move { fetch(url).await });

// f.value(dur)
let result = tokio::time::timeout(dur, handle).await??;

// f.value(inst)
let result = tokio::time::timeout_at(inst, handle).await??;
```

#### Parallel tasks

```boring
task int fetch(int a, int b): a + b
task string greet(string name): "hello, {name}"

def main():
    let f1 = task fetch(10, 20)
    let f2 = task greet("world")
    print f1.value
    print f2.value
```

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

#### `main` — entry point

`main` never needs the `task` qualifier in source — the compiler detects async usage
automatically and wraps it in `#[tokio::main]` when needed:

```boring
def main() throws:
    let f = task fetch(1, 2)
    print f.value
```

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let f = tokio::spawn(async move { fetch(1, 2).await });
    println!("{}", f.await.unwrap());
    Ok(())
}
```

#### Data capture — no explicit `move` needed

Boring analyses the variables used inside each `task` body and applies the right Rust
ownership strategy automatically — no `move` keyword or explicit `.clone()` is ever written
in Boring source, but the transpiler inserts the equivalent in the generated Rust:

| Variable type          | Capture strategy                                             |
|------------------------|--------------------------------------------------------------|
| `int`, `float`, `bool` | Copied into the task (Copy types)                            |
| `string`               | `Rc::clone` / `Arc::clone` — cheap reference count bump, no data copy |
| `T'actor`              | `Arc::clone` — the mutex is shared across the tasks           |
| `T'` (owned)           | Moved into the task; the outer binding is invalidated         |
| Array / Dict / Set without qualifier | **Blocked** — use `T'shared` or `T'actor` instead |

```boring
task string transform(string s): "done: {s}"

def main():
    let label = "hello"
    let f = task transform(label)
    print label
    print f.value
```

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

#### Task methods — `self` must be `T'shared`

A method marked `task` takes ownership of the receiver as `Arc<Self>`, so the future can
safely cross thread boundaries without borrowing:

```boring
task void run():
    print "worker {self.name} processing {self.jobs} jobs"

def main():
    let Worker'shared w = Worker(name = "alice", jobs = 5)
    let f = task w.run()
    print w.name
    f.wait
```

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

A plain struct (without `'shared`) cannot be used with `task w.method()` because the
generated Rust would not compile: `tokio::spawn` requires `'static` bounds that a borrowed
`&self` cannot satisfy, so the interpreter rejects the capture at runtime to match.

#### Shared mutable state — `T'actor` / `T'actor'task`

`T'shared` compiles to `Arc<T>` (multi-threaded) / `Rc<T>` (single-threaded) — read-only
shared access. `T'actor` wraps the value in `Arc<std::sync::Mutex<T>>` and inserts
`.lock().unwrap()` automatically at every field access and method call. `T'actor'task`
(for use inside `task` functions) instead uses `Arc<tokio::sync::Mutex<T>>` and inserts
`.lock().await`, so the lock can be held across `.await` points:

```boring
mut SharedCount'actor c = SharedCount()
c.inc()
c.inc()
print "count = {c.value}"
```

```rust
let mut c: Arc<std::sync::Mutex<SharedCount>> =
    Arc::new(std::sync::Mutex::new(SharedCount::new()));
c.lock().unwrap().inc();
c.lock().unwrap().inc();
println!("count = {}", c.lock().unwrap().value);
```

```boring
mut SharedCount'actor'task c = SharedCount()
c.inc()
c.inc()
print "count = {c.value}"
```

```rust
let mut c: Arc<tokio::sync::Mutex<SharedCount>> =
    Arc::new(tokio::sync::Mutex::new(SharedCount::new()));
c.lock().await.inc();
c.lock().await.inc();
println!("count = {}", c.lock().await.value);
```

The same pattern applies to struct fields — `SharedCount'actor'task counter` becomes a field
of type `Arc<tokio::sync::Mutex<SharedCount>>`, and `self.counter.inc()` becomes
`self.counter.lock().await.inc()`.

| Qualifier | Rust type | Semantics |
|---|---|---|
| `T'shared` | `Arc<T>` (multi) / `Rc<T>` (single) | read-only shared; task methods use `self: Arc<Self>` |
| `T'actor` | `Arc<std::sync::Mutex<T>>` | shared mutable; sync lock (`.lock().unwrap()`) |
| `T'actor'task` | `Arc<tokio::sync::Mutex<T>>` | shared mutable; async lock (`.lock().await`), safe across await points |
| `T'guard` | `Arc<std::sync::RwLock<T>>` | reader-writer; sync (`read()`/`write()`) |
| `T'guard'task` | `Arc<tokio::sync::RwLock<T>>` | reader-writer; async (`read().await`/`write().await`) |

#### Read-heavy shared state — `T'guard` / `T'guard'task`

`T'guard` uses `RwLock` instead of `Mutex`. The transpiler chooses the lock mode from the
method declaration: `req` methods and field reads lower to `.read()` / `.read().await`
(shared, concurrent); `def` methods and field writes lower to `.write()` / `.write().await`
(exclusive):

```boring
mut Counter'guard'task c = Counter()
c.inc()
c.inc()
print "count = {c.get()}"
```

```rust
let c: Arc<tokio::sync::RwLock<Counter>> =
    Arc::new(tokio::sync::RwLock::new(Counter::new()));
c.write().await.inc();
c.write().await.inc();
println!("count = {}", c.read().await.get());
```

A `'guard'weak` reference transpiles the same way a `'actor'weak` one does — `Arc::downgrade(&c)`
to create it, and `.upgrade()` on the resulting weak handle; a successful upgrade's `req` calls
still lower to `.read()` / `.read().await`:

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

#### Task cancellation — `f.cancel()`

| Boring concept | Transpiled Rust |
|----------------|-----------------|
| `f.cancel()` | `__cancel_f.cancel()` (via the per-spawn `CancellationToken`) |
| `f.done` | `tokio::time::timeout(Duration::ZERO, f).await.is_ok()` |
| `f.wait` on a `throws` task (in `throws` context) | `{ let _ = f.await.unwrap()?; }` — propagates the task error |
| `f.value` on a `throws` task (in `throws` context) | `f.await.unwrap()?` — propagates the task error |

The `tokio-util` crate (`tokio-util = { version = "0.7", features = ["sync"] }`) is added to
`Cargo.toml` automatically when `f.cancel()` is used anywhere in the program.

---

### `@derive` → Rust `#[derive(...)]`

```boring
@derive(Debug, Clone, PartialEq)
struct Color:
    int r
    int g
    int b
```

```rust
#[derive(Debug, Clone, PartialEq)]
struct Color { r: isize, g: isize, b: isize }
```

The no-parentheses form (`@derive Debug, Clone, PartialEq`) and the `as Trait:` struct-header
form produce the identical `#[derive(...)]` list — they're purely alternative surface syntax
over the same derive whitelist (`Debug`, `Clone`, `Copy`, `PartialEq`, `Eq`, `PartialOrd`,
`Ord`, `Hash`, `Default`, plus anything a project adds via `boring.toml`'s `[derives]`).

### Log-level builtins → the `log` crate

`error`, `warn`, `info`, `debug`, and `trace` write to stderr with a log-level prefix.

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

### File system `fs` → Rust

In **async** functions (`task`) the calls use `tokio::fs` with `.await`; in synchronous
functions they use `std::fs` (blocking).

| Expression | Rust (async) |
|---|---|
| `fs.read(path)` | `tokio::fs::read_to_string(path).await?` |
| `fs.readLines(path)` | read + `.lines()` collect |
| `fs.readBytes(path)` | `tokio::fs::read(path).await?` |
| `fs.write(path, content)` | `tokio::fs::write(path, …).await?` |
| `fs.writeBytes(path, bytes)` | `tokio::fs::write(path, &bytes).await?` |
| `fs.append(path, content)` | `OpenOptions::append(true).open(path).await?` |
| `fs.exists(path)` | `tokio::fs::metadata(path).await.is_ok()` |
| `fs.isDir(path)` | `Path::new(path).is_dir()` |
| `fs.isFile(path)` | `Path::new(path).is_file()` |
| `fs.mkdir(path)` | `tokio::fs::create_dir_all(path).await?` |
| `fs.remove(path)` | `remove_file` or `remove_dir_all` |
| `fs.rename(from, to)` | `tokio::fs::rename(from, to).await?` |
| `fs.copy(src, dst)` | `tokio::fs::copy(src, dst).await?` |
| `fs.list(path)` | `tokio::fs::read_dir` + collect names |

### Ownership `drop(x)` → Rust `drop()`

`drop(x)` maps to Rust's `drop()`. In the interpreter this is a no-op (reference-counting
handles cleanup automatically); in compiled code it forces the value's `Drop` to run
immediately rather than at the end of its scope.

```boring
let buf = [1, 2, 3, 4, 5]
drop(buf)                   # free early, before the scope ends
```

```rust
let buf = vec![1isize, 2, 3, 4, 5];
drop(buf);
```

### JSON serialization — `json` / `fromJson` → `serde` / `serde_json`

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
never renames it to `snake_case` the way it does with method names. A struct-level
`@serde(rename_all = "camelCase")` (or `"snake_case"`, `"kebab-case"`, ...) passes through
verbatim to the generated `#[derive(...)]` — any other `@name(args)` not named `derive` does
the same. A per-field `@name(args)` line directly above a field is emitted as a real attribute
on that field:

```boring
struct Costume:
    string dataFormat
    @serde(rename = "1")
    int assetIndex
```

#### Enums: tagged representations

An enum under `@derive(Serialize, Deserialize)` follows serde's representations, identically
under `boring run` and `boring build` (`json` and `fromJson<T>` alike). See book.md's "Enums:
tagged representations" for the full table of output shapes per attribute; the underlying
serde representations are `#[serde(untagged)]` (untagged), `#[serde(tag = "t", content =
"c")]` (adjacent), and `#[serde(tag = "t")]` (internal), with the external form being serde's
own default with no attribute at all.

#### `fromJson` in a `throws` context

```boring
task User fetch_user(string url) throws:
    let resp = reqwest.get(url).send().value
    let body = resp.text().value
    let user = fromJson<User>(body)   # throws on parse error
    return user
```

```rust
async fn fetch_user(url: &str) -> Result<User, Box<dyn Error>> {
    let resp = reqwest::get(url).await?.text().await?;
    let user = serde_json::from_str::<User>(&resp)?;
    Ok(user)
}
```

| Boring | Context | Rust |
|--------|---------|------|
| `json(v)` | any | `serde_json::to_string(&v).unwrap_or_default()` |
| `fromJson<T>(s)` | `throws` / `try` body | `serde_json::from_str::<T>(&s)?` |
| `fromJson<T>(s)` | plain | `serde_json::from_str::<T>(&s).ok()` |
| `try? fromJson<T>(s)` | any | `serde_json::from_str::<T>(&s).ok()` |

### Debugging builtins → Rust macros

```boring
let x = dbg(add(3, 4))     # [src/main.rs:12] add(3, 4) = 7
let y = dbg(x * x)         # [src/main.rs:13] x * x = 49
```

```rust
let x = dbg!(add(3, 4));
let y = dbg!(x * x);
```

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

| Builtin | Rust |
|---------|------|
| `dbg(expr)` | `dbg!(expr)` |
| `todo()` | `todo!()` |
| `unreachable()` | `unreachable!()` |
| `assert(cond)` | `assert!(cond)` |
| `assert(cond, msg)` | `assert!(cond, "{:?}", msg)` |
| `assert_eq(a, b)` | `assert_eq!(a, b)` |
| `assert_neq(a, b)` | `assert_ne!(a, b)` |
| `panic()` | `panic!("explicit panic")` |
| `panic(msg)` | `panic!("{:?}", msg)` |

---

## Quick Reference: Boring → Rust Syntax

A dense, side-by-side cheat sheet. For the semantics behind each construct, see the matching chapter in `book.md`.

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
|--------------------------------|-----------------------------------------|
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

## Diagnostics — Rust basis

Boring's diagnostics are printed in the same format as `rustc`'s: file path, line number, column, the source line, and a caret pointing at the exact token. Boring's own lexer/parser/checker produce these independently (they are not literally `rustc` output passed through), but the format was deliberately modeled on it so error output reads the same way an existing Rust developer already expects.

---

## Advanced interop and codegen details

This section covers the Rust-side implementation of several "Advanced" Boring features: native/Rust interop, the exact representation chosen for a handful of niche language features, and configuration knobs (`boring.toml` tables) that only matter once you're linking against external Rust crates.

### Advanced — Strings: `string`

Boring has one user-facing string type — `string` — whose concrete Rust representation is inferred automatically.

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

### Advanced — Variable shadowing — Rust equivalent

Boring's shadowing rules follow the same scoping rules as Rust and translate directly to Rust shadowing:

```boring
let val = 10
let val = "toto"

let n = "42"
let n = n.trim().parse().unwrap_or(0)
```

```rust
let val: isize = 10;
let val: &str = "toto";

let n: &str = "42";
let n: isize = n.trim().parse().unwrap_or(0);
```

### Advanced — Explicit borrow syntax: `T&`

| Boring syntax | Rust type |
|---|---|
| `T& m` / `let T& m` | `&T` |
| `mut T& m` | `&mut T` |
| `var T m` | `&mut T` |
| `T&`          | `&T` — universal borrow, coerced from any qualifier |
| `mut T&`      | `&mut T` — mutable universal borrow |
| `T?&`         | `&Option<T>` |
| `T&a`         | `&'a T` — borrow with explicit lifetime |
| `T'owned&a` | `&'a Box<T>` — borrow a heap-allocated value |

Lifetimes are only valid in borrow position (`&`), never on owned qualifiers (`'`).

```boring
string&a longest(string&a x, string&a y):
    if x.len() > y.len(): x else y
```

```rust
fn longest<'a>(x: &'a str, y: &'a str) -> &'a str {
    if x.len() > y.len() { x } else { y }
}
```

`Type&` is a borrow (`&Type` in Rust); `mut Type&` is a mutable borrow (`&mut Type`) — genuine, distinct Rust types, which is why they (unlike the owned `mut Type` form) compose freely into tuples and generic arguments.

### Advanced — `transient` fields and `?=` nil-coalescing assignment

Boring compiles `transient` fields to Rust's `std::cell::Cell<T>` (for `Copy` types) or `std::cell::RefCell<T>` (for non-`Copy` types):

```boring
struct TextStats:
    string text
    transient int? _length = nil

    req int length():
        if let cached = self._length: return cached
        let n = self.text.length
        self._length = n
        n
```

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

A `transient` field with a non-`Copy` type (e.g. `string?`) uses `RefCell` in the emitted Rust.

`x ?= expr` maps to `x = x.unwrap_or_else(|| expr)`:

```boring
host ?= "localhost"
```

```rust
host = host.unwrap_or_else(|| Arc::from("localhost"));
```

### Advanced — `lazy` binding

| | `transient` | `lazy` |
|---|---|---|
| Rust | `Cell<T>` / `RefCell<T>` | `std::cell::OnceCell<T>` |

```boring
lazy let weights = load_weights("model.bin")
```

```rust
let weights: std::cell::OnceCell<Vec<f64>> = std::cell::OnceCell::new();
weights.get_or_init(|| load_weights("model.bin"));
```

### Advanced — Struct spread — `..other`

Translates to Rust's struct update syntax:

```boring
let prod = Config(host = "prod.example.com", tls = true, ..defaults)
```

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

```boring
let PADDLE_SIZE = Point2.new(120.0, 20.0)
```
```rust
static PADDLE_SIZE: std::sync::LazyLock<Point2> = std::sync::LazyLock::new(|| Point2::new(120.0, 20.0));
```

**The trap**: `LazyLock<T>` implements `Deref<Target = T>`, so Rust auto-derefs it for free at a method-call receiver or a `.field` read — `PADDLE_SIZE.x`, `SPAWN_DELAY.as_secs()` work with no changes. It does **not** auto-deref at a struct-literal field value, a by-value function argument, or a return position — those need the exact type `T`, and Rust never inserts a `Deref` coercion for an owned value, only for references. Using the bare identifier there compiles under `boring build` but fails a real `cargo build`:

```boring
commands.spawn(Sprite(color = PADDLE_SIZE, _))   # fails cargo build without .pointee
```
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

**Why `@derive(...)` is still worth reaching for, even for whitelisted names: it's what turns off the auto-default.** Every struct/enum with *no* explicit `@derive(...)` attribute at all gets an automatic `Debug`/`Clone`/`PartialEq` (plus `Default` when needed), independently of any header `as Trait:` list. A header only *adds* its whitelisted names on top of that default — it never disables it, because there's nothing about writing `as Trait:` that says "this is now the exhaustive list." Converting `@derive(Component, Debug)` (no `Clone`, no `PartialEq`) to `struct X as Component, Debug:` therefore silently gains `Clone`/`PartialEq` it didn't have before. Usually harmless — but not always: a type that relies on *not* having a method (e.g. a `#[derive(Deref)]` wrapper whose `.clone()` is meant to auto-deref to the wrapped field's own `Clone`, not clone the wrapper itself) breaks the moment the wrapper gains its own `Clone`, since Rust's method resolution always prefers an exact-type match over `Deref`-based lookup.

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

```boring
enum AppError:
    @error("file not found: {0}")
    NotFound(string path)
    @error("permission denied")
    Denied
    @error("io error: {0}")
    Io(string msg)
```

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

```boring
int sum(int values...):
    var total = 0
    for v in values: total += v
    total

sum(1, 2, 3, 4, 5)
```

```rust
fn sum(values: Vec<isize>) -> isize {
    values.iter().sum()
}
sum(vec![1, 2, 3, 4, 5]);
```

---

## Error handling internals

This section describes the generated Rust representation for Boring's `throw`/`catch` system.

### Propagation — `BoringError` and `?`

Every `throws` function returns `Result<T, Box<dyn std::error::Error>>`. String-literal throws are wrapped in `BoringError::Str` (zero allocation); interpolated-string throws use `BoringError::String`. The Boring compiler inserts `?` automatically on every call to a `throws` function from inside another `throws` function, so errors propagate up the call stack without explicit forwarding:

```boring
int parse_int(string s) throws:
    guard s.length > 0 else throw "empty string"
    guard let n = s as int else throw "not a number: {s}"
    n

int double_parse(string s) throws:
    parse_int(s) * 2

string process(string s) throws:
    let n = double_parse(s)
    "result: {n}"
```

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

### Typed errors — `BoringError::Other` and `TypeId`

When a function declares `throws CalcError`, typed errors are wrapped in `BoringError::Other` with a `TypeId` so `catch CalcError:` can dispatch correctly at the catch site. The return type remains `Result<T, Box<dyn Error>>` in both typed and untyped cases.

```boring
int checked_divide(int a, int b) throws CalcError:
    guard b != 0 else throw CalcError.DivByZero
    guard a / b < 1000000 else throw CalcError.Overflow
    a / b

let r1 = try checked_divide(10, 2) else -1
let r2 = try checked_divide(10, 0) else -1
```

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

### Enum error types are always typed, even from untyped `throws`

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

This matters because, without it, `throw StopSignal.Stop` from an untyped `throws:` function would stringify the value via `Display` into `BoringError::String` — discarding which variant it was — and `catch StopSignal.Stop:` anywhere else in the program could never downcast back out of it. That failure mode used to be silent at the Boring level: the generated Rust either failed to compile with a plain "`StopSignal` doesn't implement `Display`" (if the enum had no `Display` impl of its own), or, once a hand-written `as string:` papered over that, compiled cleanly and only failed at runtime — the `catch` clause never fired, and the error surfaced instead as an unhandled-error panic. Registering *any* thrown enum as typed, independent of which function's `throws` clause mentions it, closes this gap: there is no untyped/typed distinction left for enums to fall into by accident.

One consequence: a hand-written `as string:` on an enum that is ever thrown now always conflicts with the auto-generated `Display` impl (`E0119`, duplicate `impl Display`) — the same trade-off `throws EnumName:` already made before this fix. Remove the `as string:`; the auto-generated `Display` (delegating to `Debug`) covers the same need.

### Fixed-width scalar throws — `BoringError::Scalar`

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

`catch int8:` / `catch float32:` each compile to a guard on the `ScalarKind` tag, binding `error` as the real native type (`i8`, `f32`, …) reconstructed from the shared `u128` payload — not a stringified `Arc<str>` the way the untyped `Int`/`Float`/`Bool` fast paths do:

```boring
try:
    risky(false)
catch int8 error:
    ...
catch float32 error:
    ...
```

```rust
BoringError::Scalar(ScalarKind::Int8, __bits) => { let error: i8 = __bits as i128 as i8; /* body */ }
BoringError::Scalar(ScalarKind::Float32, __bits) => { let error: f32 = f32::from_bits(__bits as u32); /* body */ }
```

`Other` still exists, unchanged, for exactly what only it can do — genuine user-defined `throws ErrorType` enums/structs.

### Qualified error type paths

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

## Advanced — Macros

Boring supports calling Rust macros directly with `!`. All three call forms (`name!(args)`, `name![args]`, `name!{args}`) are passed through to the generated Rust verbatim:

```boring
println!("value = {}", 42)
assert!(2 + 2 == 4)
assert_eq!(add(2, 3), 5)
let msg = format!("{} + {} = {}", 1, 2, add(1, 2))
```

```rust
println!("value = {}", 42);
assert!(2 + 2 == 4);
assert_eq!(add(2, 3), 5);
let msg = format!("{} + {} = {}", 1, 2, add(1, 2));
```

## Advanced — Qualifier parameters in depth

A qualifier-generic struct like `struct Board<'elem>` compiles to one plain, non-generic Rust struct per concrete instance actually used in the program — there is no Rust generic over "plain or locked", so each call is resolved to a specific compiled copy at compile time:

```boring
struct Board<'elem>:
    [mut Point'elem] cells

Board<elem'actor>
Board<elem'inline>
```

```rust
struct Board_actor { cells: Vec<Arc<Mutex<Point>>> }
struct Board_inline { cells: Vec<Point> }
```

plus their own `impl` blocks. Every instance is named by joining the declaration's name with its qualifier chain (`Board_actor`, `Board_actor_observed`, `Entry_Counter_actor`, ...), so chains can never collide with a plain-qualifier instance. A `boring run` of a program that relies on the copy semantics of `'inline` (`let q = b.cells[0]; q.x = 9`) sees an alias, as it does for every `'inline` today — the interpreter never specializes anything, since there's no Rust to generate.

The runtime support for `'observed` (the `BoringObserved<V>` wrapper and its machinery) is only emitted into the generated Rust when an instance with an `'observed` chain actually exists somewhere in the program, even if only a `use`d file spells it.

Checks that depend on the element qualifier (e.g. the "cannot store the `mut` parameter" diagnostic for a lent `mut` parameter pushed into a member) are deferred to `rustc`'s own check of each specialized copy, rather than being raised against the shared, unspecialized body.

## Advanced — Explicit type arguments in depth

An ambiguous call (two or more declarations sharing a bare generic method name) falls back to ordinary generic Rust at that call site: `obj.method::<T>(args)`.

Optional chaining through a specialized generic method compiles to:

```boring
c?.convert<int>(42)
```

```rust
c.clone().map(|mut __v| __v.convert_int(42))
```

— only the method name resolved by the turbofish gets swapped for its specialized clone; the short-circuit semantics of `?.` are unchanged.

## Advanced — Lifetime and bound arguments at use sites

```boring
var Container<&a, string> buf = Container(items = ["x", "y"])
```

```rust
copy_items::<isize>(src, dst);     // bound already on fn, not repeated at call site
let buf: Container<'a, Arc<str>>;  // lifetime preserved
```

`&a` in a type argument position becomes `'a` in the emitted Rust; constraints (`as Bound`) are only emitted once, on the definition.

---

## Qualifier inference — Rust output

Boring's qualifier-inference system (book.md's "Qualifier Inference" chapter) exists to map naturally to `T`, `Box<T>`, `Arc<T>`, `Arc<Mutex<T>>`, and `Arc<RwLock<T>>` without forcing the developer to spell those types out — see [Ownership qualifiers — Rust types](#ownership-qualifiers--rust-types) for the exact table. The examples below show a few representative cases in the emitted Rust.

```boring
let c = Counter(0)      # qualifier not written — inferred from use
spawn_actor(c)          # demands 'actor → c inferred as Arc<Mutex<Counter>>
```

The emitted Rust is identical to what you would write by hand, but the developer never had to decide.

### Size threshold and its effect on codegen

```
boring build --inline-auto-bytes 512  # promote locals > 512 bytes to Box<T>
```

The size estimate is best-effort: it sums struct fields recursively but treats `Vec`, `HashMap`, and pointer-sized types as 8–16 bytes. The estimate is conservative — when in doubt the transpiler prefers `Box<T>` over a potentially large inline frame.

### Conflict example

```boring
let c = Counter(0)
c.inc()             # def call → eliminates Shared → {Inline, Owned, Actor, Guard}
share_with(c)       # demands 'shared → intersect to {Shared}
```

This is rejected because `Arc<T>` does not support `.inc()` (a mutating method) in the generated Rust — the developer must choose: pass `c` to `share_with` only, or annotate `T'guard` explicitly to get `Arc<RwLock<T>>`.

### Parameter auto-apply — generated signatures

```boring
def process(Counter c):     # bare — full candidate set
    spawn_actor(c)          # demands 'actor → fn process(c: Arc<Mutex<Counter>>)
```

### A function's own return type

The compiler rewrites a bare return type naming a struct over `--inline-auto-bytes` (strict mode only) to a boxed return internally before the signature is rendered, so the emitted `Box<T>` return and the function's body (`return` statements, tail expressions, constructor calls) agree — see `docs/transpilation-modes.md`'s "Size-based auto-boxing" → "Function return types" for the full writeup, including the one known managed-mode gap it doesn't cover.

### Universal borrow — generated signatures

```boring
req display(Counter c):   # no storage, read-only → fn display(c: &Counter)
    print c.value

def reset(mut Counter c): # no storage, mut declared → fn reset(c: &mut Counter)
    c.value = 0
```

| Parameter | Signals | Emitted form |
|---|---|---|
| `Counter c` | none | `&Counter` |
| `mut Counter c` | none | `&mut Counter` |
| `Counter c` | qualifier demand | concrete qualifier's Rust type |
| `Counter c` | storage | concrete qualifier's Rust type |

A universal borrow still renders as a plain `&Counter`/`&mut Counter` even for a struct over `--inline-auto-bytes` — never `&Box<Counter>`/`&mut Box<Counter>`, because it resolves before the size-based boxing chain runs.

### Struct field inference — generated representation

The field is emitted with the inferred Rust wrapper (`Arc<Mutex<T>>`, `Arc<RwLock<T>>`, plain `T`, ...), and all `self.stats` accesses in method bodies are wrapped or unwrapped accordingly (`self.stats.lock().unwrap()`, `&*svc.stats.lock().unwrap()`, `.borrow()` in single-threaded builds, `.lock().await` / `.read().await` for the `'task` variants).

A task that captures a lock-handle (or `'shared`) field of `self` clones the handle before the spawn (`let __self_stats = self.stats.clone();`, and the task body uses the clone), since a `'static` future cannot borrow `self`.

### `T'new` and optional forms — generated types

```boring
let c'new = Counter(0)     # 'new → candidates: {Owned, Shared, Actor, Guard}
spawn_actor(c)             # demands 'actor → {Actor} → emits Arc<Mutex<Counter>>
```

```boring
let c'new = Counter(0)     # 'new, no further signal → Box<Counter>
```

```boring
let c? = some(Counter(0))   # T? → full candidate set
spawn_actor(c?)             # demands Counter'actor → infers 'actor
# emits: Option<Arc<Mutex<Counter>>>
```

```boring
let c'new? = some(Counter(0))  # T'new? → restricted set {Owned, Shared, Actor, Guard}
                                # no signal → fallback → Option<Box<Counter>>
```

`T?` with inferred `'actor` becomes `Option<Arc<Mutex<Counter>>>` — the `Option` wraps the qualified value, not the other way around.

---

## Debugging & Profiling — generated-code internals

### Language builtins → Rust

| Builtin | Rust |
|---------|------|
| `dbg(expr)` | `dbg!(expr)` |
| `todo()` | `todo!()` |
| `unreachable()` | `unreachable!()` |
| `assert(cond)` | `assert!(cond)` |
| `assert(cond, msg)` | `assert!(cond, "{:?}", msg)` |
| `assert_eq(a, b)` | `assert_eq!(a, b)` |
| `assert_neq(a, b)` | `assert_ne!(a, b)` |
| `panic()` / `panic(msg)` | `panic!(…)` |

### `--mode managed` — generated internals

Two pieces of generated Rust implement managed mode's behaviour.

**Automatic backtraces.** A `.cargo/config.toml` is written into the generated project:

```toml
[env]
RUST_BACKTRACE = "1"
```

This makes every panic print a full stack trace without the user having to set the environment variable by hand.

**Call-site reporting.** Every function and method receives `#[track_caller]`. When a function panics (via `assert`, `todo`, `unreachable`, or `panic`), Rust reports the call site rather than the panic site deep inside the standard library.

### `--sanitize` — generated internals

A Rust sanitizer is enabled in the generated Cargo project. A `.cargo/config.toml` is written with the appropriate `rustflags` and the host target triple (detected automatically via `rustc --version --verbose`):

```toml
[build]
rustflags = ["-Zsanitizer=address"]
target    = "aarch64-apple-darwin"
```

Sanitizer support (`-Zsanitizer=...`) is nightly-only, which is why the generated project must be run with `cargo +nightly run`.

When `--mode managed` and `--sanitize` are both active, the generated `.cargo/config.toml` includes both the `[env]` and `[build]` sections shown above.

### `--instrument` — generated internals

`boring build --instrument` adds zero-dependency, RAII-based profiling to every function via generated Rust, with no extra `Cargo.toml` dependency.

An inline `__boring_instrument` module is prepended to the Rust output. Every function body receives a `Span` guard:

```boring
int add(int a, int b): a + b

struct Greeter:
    req string hello(): ...
```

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

`Span` fires on normal return, early return, and panic unwind alike, by virtue of being a Rust `Drop` guard. `main` additionally receives a `DumpGuard` that flushes results to disk even when a panic propagates to the top level:

```boring
def main():
    ...
```

```rust
fn main() {
    let _boring_dump = __boring_instrument::DumpGuard;   // dropped last → writes files
    let _boring_span = __boring_instrument::Span::enter("main");
    // …
}
```

> **Note** — `panic = "abort"` bypasses all destructors, so `DumpGuard`'s `Drop` impl never runs and the output files are not written on abort. The default (`panic = "unwind"`) is unaffected.

### Combining all debug tools — generated artifacts per flag

| Flag | Cargo.toml dep | `.cargo/config.toml` | Toolchain |
|------|---------------|----------------------|-----------|
| `--mode managed` | — | `[env] RUST_BACKTRACE=1` | stable |
| `--sanitize` | — | `[build] rustflags + target` | **nightly** |
| `--instrument` | — | — | stable |
| `--compile` | — | — | stable |
| `--rust-options` | — | — | stable |

---

## GPU Computing — codegen and residency internals

The language-level chapter (`book.md`, "GPU Computing") covers kernel syntax, the per-backend numeric type table, the `with`-block materialization pattern for `'kernel'unified`/`'kernel'global` fields, and the rules for zero-copy residency across a function-call boundary and through struct fields, entirely in Boring-facing terms. None of that material embeds a Rust/WGSL/CUDA-C/HIP/MSL code listing in-line — the actual generated code (host-side buffer management, the async readback inserted by a `with` block, and how each backend represents a resident `'unified`/`'global` buffer) lives in the backend-specific reference pages that `book.md`'s "Further reading" section already links to:

- `gpu-module.html` — full kernel-struct language reference.
- `cuda-module.html` — CUDA codegen internals: generated file layout, the `cudarc` host API, PTX compilation via `build.rs`.
- `rocm-backend.html` — HIP C++ device codegen and the hand-rolled HIP FFI host API.
- `metal-backend.html` — qualifier → MSL address space mapping and runtime MSL compilation via `newLibraryWithSource`.
- `wgpu-backend.html` — qualifier → WGSL mapping, pipeline overrides, generic kernel monomorphisation.
- `scoped-access-blocks.html` — the generated-code design for same-scope materialization, cross-function residency, and resident struct fields (referenced from `book.md`'s "Residency across a function boundary" section), plus current backend limitations.

Readers who want the exact Rust/WGSL/CUDA-C/HIP/MSL types and generated code behind `'kernel'unified`/`'kernel'global` residency should follow those links; this group's assigned range of the original document contained no separable Rust-internals prose beyond the pointers above.

---

## Dependency Injection — generated Rust

### `'owned` under `@singleton` — why it's rejected

`'owned` compiles to an exclusive heap allocation (`Box<T>`, per the ownership-qualifier table). A `Box<T>` can only ever have one owner, so it can't back a value that `@singleton` is about to share across every resolution site — this is the implementation reason `'owned` is rejected specifically when the matched provider is `@singleton` (book.md §2), the same restriction `@singleton` already applies to any function's return type.

### `@singleton` — generated memoization

`@singleton` lowers to a compiler-synthesized `std::sync::LazyLock<T>` (or the single-threaded equivalent under `--threading single`), initialized with a closure that runs the attributed function's body. The static's first read triggers construction; every subsequent read, from anywhere in the program, returns a clone of (or reference into) the same cell — this is the "lazy, at most once" behavior described in book.md §4.

`@singleton` requires its return type's qualifier to carry an interior-mutability/shared-ownership representation that is `Sync` under `--threading multi` (the default) — `'shared` (`Arc<T>`), `'actor` (`Arc<Mutex<T>>`), `'guard` (`Mutex<T>`/`RwLock<T>`), `'observed` (layered on one of those), or `'static` (`&'static T`). Under `--threading single`, the single-threaded qualifier forms (`Rc<T>`, `Rc<RefCell<T>>`) are never `Sync`, so a `@singleton` whose return type resolves to one of those under `--threading single` is rejected at compile time — the underlying cell could never be shared across threads if the program were later built `multi`. `'owned` (`Box<T>`) is rejected unconditionally, since it has no shared-ownership representation to memoize behind at all.

### Illustrative Rust equivalent

Following the `RealNetworkClient`/`UserRepository` example in book.md §1–§3, assuming `networkClient()` is `@provide` + `@singleton`:

```boring
@provide @singleton
NetworkClient networkClient():
    RealNetworkClient()

struct UserRepository:
    @inject NetworkClient client
```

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

## Entity Component System (ECS) — Boring → Bevy/Rust mapping

Boring's ECS chapter (book.md ch. 34) lowers directly onto Bevy ECS's archetype model. The full design and the generated Bevy code for each construct live in [`docs/ecs.md`](ecs.md); this section collects the Boring → Rust/Bevy correspondences that are implementation detail rather than usage-facing language reference.

### `where`-clause filters → Bevy query filter types

| Boring filter | Bevy/Rust target |
|---|---|
| `where Player` | `With<Player>` |
| `where not Frozen` | `Without<Frozen>` |
| `where changed Transform` | `Changed<Transform>` |
| `where added Enemy` | `Added<Enemy>` |
| `where Player and not Frozen` | `(With<Player>, Without<Frozen>)` — conjunctive filter terms compose as a filter tuple |

### Ambient context → Bevy system parameters

Boring's ambient services (book.md §7) are injected as ordinary Bevy system parameters behind the scenes:

| Expression | Rust/Bevy target |
|---|---|
| `time.delta` / `time.deltaSecs()` | `time.delta_secs() as f64` |
| `time.elapsed` / `time.elapsedSecs()` | `time.elapsed_secs_f64()` |
| `input.pressed(...)` | `input.pressed(...)` |
| `input.justPressed(...)` | `input.just_pressed(...)` |
| `input.justReleased(...)` | `input.just_released(...)` |
| `commands.spawn(...)` | `commands.spawn(...)` |
| `commands.entity(e).despawn()` | `commands.entity(e).despawn()` |
| `<resource_name>` (e.g. `score += 10`) | `res_score.0 += 10` via `ResMut<Score>` |
| `entity` | `Entity` |
| `despawn()` | `commands.entity(__entity).despawn()` |

Boring methods and fields use `camelCase` by convention (`justPressed(...)`, `deltaSecs()`); the transpiler automatically maps these to Bevy's own `snake_case` API (`just_pressed(...)`, `delta_secs()`). Both spellings are accepted as Boring source, and both lower to the same generated call.

### `@game` — generated application bootstrap

`@game` on a `data`/`struct` synthesizes the application's entry point:

```boring
@game
struct Pong:
    ...
```

```rust
pub fn build_app() -> App {
    // plugins, resources, schedules, systems wired in here
}

fn main() { build_app().run(); }
```

### `Transform` ergonomics → underlying Bevy fields

Boring's built-in `Transform` coordinate accessors (`transform.x`, `transform.y`, `transform.z`) desugar to the underlying Bevy `Transform`'s `.translation.x`/`.translation.y`/`.translation.z` fields, each typed `f32`.

---

