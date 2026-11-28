# ROCm backend

`boring build --target rocm` generates a Rust + HIP C++ project that runs GPU kernels on AMD GPUs using ROCm's HIP runtime — a native alternative to `--target cuda` for AMD hardware, requiring no NVIDIA GPU or CUDA toolkit.

The Boring source is identical: the same `kernel` structs, qualifiers, and implicit kernel built-ins work unchanged across CUDA, Metal, wgpu, and ROCm targets. For the language reference, see [`gpu-module.md`](gpu-module.html). For the canonical qualifier model and dispatch-parameter reference, see [`cuda-module.md`](cuda-module.html) — this document only covers what's different about ROCm.

---

## Motivation

CUDA requires an NVIDIA GPU and the CUDA toolkit; ROCm is AMD's equivalent stack, and HIP (Heterogeneous-compute Interface for Portability) is deliberately designed to be a near-1:1 source-level match for CUDA C and the CUDA driver API — `--target rocm` gives AMD GPU users a native target without going through wgpu's cross-platform (but less direct) WGSL path.

---

## Device-side mapping

HIP C++'s kernel-side syntax is source-compatible with CUDA C by design: `__global__`/`__device__`/`__constant__`/`__shared__` qualifiers, `threadIdx`/`blockIdx`/`blockDim`/`gridDim`, `atomicAdd` and friends, `__syncthreads()`, and device-side `printf` all carry the exact same names and semantics. The device-code emitter is therefore a near-verbatim clone of the CUDA one — same tables as [`cuda-module.md`](cuda-module.html)'s "CUDA C mapping" section apply unchanged, with `#include <hip/hip_runtime.h>` in place of `#include <cuda_runtime.h>`.

| Boring | CUDA C | HIP C++ |
|---|---|---|
| `.thread.x` | `threadIdx.x` | `threadIdx.x` |
| `.block.x` | `blockIdx.x` | `blockIdx.x` |
| `.block_dim.x` | `blockDim.x` | `blockDim.x` |
| `.grid_dim.x` | `gridDim.x` | `gridDim.x` |
| `sync` | `__syncthreads()` | `__syncthreads()` |
| `.warp.size` | `warpSize` | `warpSize` (device built-in variable, but a *runtime* value on HIP — 32 or 64, RDNA vs CDNA — unlike CUDA's compile-time constant) |
| `.warp.lane` | `threadIdx.x/y/z` linearized, `% warpSize` | same |
| `.warp.sync()` | `__syncwarp(0xffffffff)` | `__syncwarp(0xffffffff)` |
| `.warp.shuffle_down(v, delta)` | `__shfl_down_sync(0xffffffff, v, delta)` | same |
| `.warp.shuffle_up(v, delta)` | `__shfl_up_sync(0xffffffff, v, delta)` | same |
| `.warp.shuffle_xor(v, mask)` | `__shfl_xor_sync(0xffffffff, v, mask)` | same |
| `.warp.shuffle(v, lane)` | `__shfl_sync(0xffffffff, v, lane)` | same |
| `'unified` field | `cudaMallocManaged` | `hipMalloc` + host-visible copy via `DeviceBuffer<T>` (see below — HIP has no single-call managed-memory equivalent used here) |
| `'global` field | `cudaMalloc` | `hipMalloc` |
| bare `'actor` field | `__shared__` | `__shared__` |
| `'const` scalar field | `__constant__ T name;` | `__constant__ T name;` |
| `'const` fixed array field (`[T, N]`) | `__constant__ T name[N];` | `__constant__ T name[N];` |
| atomic `[i] +=` on `'actor'global`/`'actor'unified` | `atomicAdd` | `atomicAdd` |
| `[i].min(v)` on `'actor'global`/`'actor'unified` | `atomicMin(&x, v)` | `atomicMin(&x, v)` |
| `[i].max(v)` on `'actor'global`/`'actor'unified` | `atomicMax(&x, v)` | `atomicMax(&x, v)` |
| `[i].swap(v)` on `'actor'global`/`'actor'unified` | `atomicExch(&x, v)` | `atomicExch(&x, v)` |
| `[i].cas(expected, new)` on `'actor'global`/`'actor'unified` | `atomicCAS(&x, expected, new)` | `atomicCAS(&x, expected, new)` |
| `print` in kernel | `printf` | `printf` |

---

## Naming restrictions

Same reserved-word collision as CUDA C — see [cuda-module.md](cuda-module.html)'s "Naming restrictions" section, which applies unchanged: HIP C++'s builtin scalar/vector types and real C++14 keywords occupy the same identifier namespace as ordinary variables, so a kernel field/local/loop-var/parameter named e.g. `half` is automatically mangled, the same way CUDA's device emitter does (`rocm::device` is a near-verbatim clone of `cuda::device`, per this file's "Device-side mapping" section above). Verification here has the identical hardware gap CUDA's doc calls out (no local NVIDIA/AMD toolchain), covered instead by equivalent codegen tests.

---

## Host-side compilation model

There is no mature, widely-used safe Rust crate for ROCm/HIP analogous to `cudarc` (the crate the CUDA backend's host code is built on). Rather than depend on an unverified or unmaintained third-party binding, this backend hand-rolls a small `extern "C"` FFI layer directly into the generated `src/main.rs`, linked against `libamdhip64` (ROCm's stable, documented HIP runtime C API — `hipModuleLoadData`, `hipModuleLaunchKernel`, `hipMemcpy*`, `hipStreamCreateWithPriority`, etc.), plus a safe wrapper around it that deliberately mirrors cudarc's own shape and method names:

| cudarc (CUDA backend) | ROCm backend equivalent |
|---|---|
| `CudaContext` | `HipContext` |
| `CudaStream` | `HipStream` |
| `CudaModule` / `CudaFunction` | `HipModule` / `HipFunction` |
| `CudaSlice<T>` | `DeviceBuffer<T>` |
| `.alloc_zeros()` / `.clone_htod()` / `.clone_dtoh()` | same names |
| `.launch_builder()` / `.arg()` / `.launch()` | same names — `.arg()` takes a small `BoringKernelArg` trait implemented for `&mut DeviceBuffer<T>` (pushes the device pointer's own address) and for scalar/`Dimension` types (pushes the value's address directly) |
| PTX loaded via `nvrtc`/`Ptx::from_src` | a precompiled HIP code object, embedded via `include_bytes!` and loaded with `hipModuleLoadData` |

Keeping the same method names/shapes as cudarc means the ~1300 lines of Boring-AST-to-Rust statement/expression codegen shared with the CUDA backend (expressions, statements, pattern matching, dictionaries, GPU-residency tracking) carry over with only mechanical type-name substitutions, instead of re-deriving that whole pipeline from scratch.

### Compilation pipeline

```
kernels/main.hip  --hipcc --genco-->  code object (embedded via include_bytes!)
                                            |
                                    hipModuleLoadData (runtime)
```

`build.rs` invokes `hipcc --genco` (HIP's code-object generator, the HIP analogue of `nvcc --ptx`) to compile `kernels/main.hip` into a loadable code object, and links `libamdhip64` via `ROCM_PATH` (defaults to `/opt/rocm`). Set `BORING_ROCM_ARCH` (e.g. `gfx1100`) to target a specific GPU architecture; left unset, `hipcc` uses its own default detection.

---

## GPU display (`Screen`)

For the language-level `Screen`/`'surface`/`screen.present()` reference, see
[`gpu-module.md`](gpu-module.html) and [`gpu-display.md`](gpu-display.html).

ROCm/HIP has no native presentation API, so — exactly like the CUDA backend
(a mechanical mirror; see [`cuda-module.md`](cuda-module.html#gpu-display-screen)
for the full writeup) — a `Screen` program reads the `'surface` pixel buffer
back to the host every frame (`clone_dtoh`, via the same `read_<field>()`
accessor every `'unified` field already gets) and blits it into a window via
[`softbuffer`](https://docs.rs/softbuffer) (pure-CPU presentation, no
GPU-graphics interop). `winit = "0.28"` + `softbuffer = "0.3"` are added to
the generated `Cargo.toml` only when the program uses `Screen`.

### Verified against real ROCm hardware

Unlike the CUDA backend (no NVIDIA hardware available), this feature **was**
verified end-to-end on the same AMD Radeon RX 6600 (`gfx1032`) as the rest of
this backend's hardware validation (see the "Known limitations" table below):
both `examples/plasma_metal.br` and `examples/game_of_life.br` were built
with `boring build --target rocm`, compiled with `cargo build`
(`BORING_ROCM_ARCH=gfx1032`), and actually run — a real window opens, shows
live animated output (the plasma sine-wave field / an evolving Game of Life
grid), and `screen.key("\x1B")` closes it cleanly.

Two real bugs surfaced by this run (both also existed identically in
`cuda::host`, this backend's near-verbatim clone, and were fixed there too —
still unverified on real CUDA hardware, see `cuda-module.md`'s Screen
section):

1. **The window only showed its top `block_dim.1` rows (e.g. 16px) of the
   image, the rest black.** A kernel's `'surface` field paired with a
   sibling `Dimension` field needs a genuinely 2D dispatch grid — the
   existing 1D length-based auto-grid fallback (`grid_dim.y` stuck at `1`)
   silently computed only the first few rows. Fixed by adding a
   `Dimension`-aware branch to the grid-size inference
   (mirrors a formula the Metal backend already had —
   Metal was never affected because its `'surface` buffers are truly
   host-visible `MTLBuffer`s dispatched through the same MSL path
   regardless).
2. **The window painted correctly only in a small top-left region on a
   display with DPI scaling above 100%.** `winit`'s `LogicalSize` (used for
   `with_inner_size`) is scaled by the monitor's DPI factor into a
   *different* physical window/surface size than what `softbuffer`'s
   `resize()` was told (the kernel's own `width`/`height`, unscaled) — the
   OS compositor requires the two to match exactly. Fixed by switching to
   `winit::dpi::PhysicalSize`, which sidesteps DPI scaling entirely: the
   window's inner size is exactly `width x height` physical pixels
   regardless of the display's scale factor.

### Known limitations

Same as CUDA's identical list (`cuda-module.md`'s Screen section): a
kernel-touching struct method isn't supported by the general-pipeline
splice, and `screen.resized` is tracked but the `'surface` buffer isn't
reallocated automatically on resize.

---

## Known limitations vs CUDA

| Feature | CUDA | ROCm |
|---|---|---|
| `warpSize`/`maxThreads`/`maxSharedMem` | full support, hardcoded CUDA driver enum | full support — via a build-time probe of the local ROCm headers instead of a hardcoded ordinal, since `hipDeviceAttribute_t` isn't ABI-stable across ROCm versions (see above) |
| Constant-memory upload | `get_global` + `transmute_mut` + `memcpy_htod` (3 cudarc calls) | single `HipModule::upload_constant` helper — same effect, one call, since this backend controls both sides of the FFI |
| `after =` ordering | CUDA streams + events | HIP streams + events (`hipStreamWaitEvent`) — same GPU-side, non-blocking semantics |
| Toolchain | `nvcc` | `hipcc` |
| Tensor operations (`kernel.tensors.*`) | portable scalar/tiled kernels; native CUDA paths where eligible | portable scalar/tiled kernels; opt-in rocBLAS SGEMM (see below), with no MFMA/WMMA dependency. The tested RDNA2 hardware (`gfx1032`) uses the portable path. See [tensor operations](tensor-operations.html). |
| Verified against real hardware | — | **yes**, as of 2026-08-30 — HIP SDK 7.2 on an AMD Radeon RX 6600 (`gfx1032`, RDNA2/Navi 23; runs natively, no `HSA_OVERRIDE_GFX_VERSION` needed despite the official HIP SDK Windows support matrix listing `gfx1032` as unsupported). `examples/vector_add_gpu.br`, `matrix_mul_gpu.br`, and `mandelbrot_gpu.br` all compile, run, and produce output numerically identical (byte-identical for `mandelbrot_gpu.br`'s output PPM) to `boring run`'s interpreter simulation. Found and fixed 6 real bugs in the process — see below and the `map_builtin_fn`/`Stmt::With`/`try_gpu_field_read`/`kernel_ctor_buffer_flags`/`auto_grid`/`__stream` doc comments in `rocm::device`/`rocm::host` (all six also existed identically in `cuda::device`/`cuda::host`, this backend's near-verbatim clone, and were fixed there too — still unverified on real CUDA hardware, none available in this project's dev environment). Extended as of 2026-08-31 to the `Screen`/display feature (`examples/plasma_metal.br`, `examples/game_of_life.br`) — see the "GPU display" section above — which found 2 more real bugs (#7-8 below), also mirrored into `cuda::host`. **Re-verified as of 2026-11-28** on the same physical RX 6600, now with ROCm 6.4 (official Windows installer, `HIP_PATH` only — no `ROCM_PATH`) and a separate pip-distributed ROCm/HIP 7.15 install both present: the same three examples still produce identical/byte-identical output, but only after fixing 3 more real bugs this exposed (#9-11 below) — a clean install plus a correct environment is not enough on its own; see those entries for what actually broke. `multi_target::rocm_copies_and_reads_ranges_on_the_device` (previously never run — it needs real `hipcc`, which this dev environment now has) passes end-to-end with these fixes. |

### Bugs found via this hardware validation (all fixed)

1. **`float32(x)`/`uint8(x)`/etc. call-style casts in device code** emitted an invalid, undeclared function call (`hipcc`: `use of undeclared identifier 'float32'`) instead of a C cast — `map_builtin_fn` was missing every scalar type name except `int`/`float`. Metal's own `map_builtin_fn` already had the equivalent fix; it had just never been ported to CUDA/ROCm.
2. **`with buf: body` silently dropped its entire body** on the host side (fell through to the `_ => "/* unsupported stmt */"` catch-all) — a program would compile and exit 0 while printing nothing, since every one of these examples' result-printing loop lives inside a `with` block.
3. **GPU→host readback never triggered for a fixed-shape (`LabeledArray`) `'unified`/`'global` field** (e.g. `[float32, width=32, height=32]`) — `try_gpu_field_read` only recognized bare `Type::Array`/`Type::ArrayN`, so `k.c` stayed an un-read-back raw `DeviceBuffer<f32>` (`error[E0608]: cannot index into a value of type DeviceBuffer<f32>`).
4. **Host→GPU upload never triggered for a fixed-shape ctor parameter** — `kernel_ctor_buffer_flags` had the identical `LabeledArray`-blind-spot, so a host `Vec<f32>` was passed directly where a `DeviceBuffer<f32>` was expected (`error[E0308]`).
5. **`__boring_launch`'s generated signature and its call site disagreed on `grid_dim`'s type** for a fixed-shape kernel — the signature (correctly) used `.as_labeled_array()` to decide `Option<(u32,u32,u32)>` vs. a bare tuple; three separate call-site `auto_grid` checks did not, and passed a bare tuple against the `Option<...>`-typed parameter (`error[E0308]`).
6. **Silent stream-synchronization race producing wrong (near-zero) output**, not a compile error: a kernel instance's own `__stream` field (used by its `read_{field}()` readback accessor) was a brand-new, independently-created HIP stream (`__ctx.default_stream()`), with no ordering relationship to the *different* cached per-priority stream every other operation (uploads, the actual kernel dispatch) used — so a D2H readback could complete before the kernel it was reading from had. Every buffer-allocation/upload site in the constructor had the same issue. Fixed by routing all of it through the same cached-per-priority stream (`boring_new_stream_with_priority`), matching this file's own documented stream design. Also found and fixed alongside it: an unassigned fixed-shape field's default zero-fill allocation was hardcoded to a 1-element buffer regardless of its actual shape (`error: index out of bounds` at readback).
7. **A `Screen` program's window only ever showed its top `block_dim.1` rows (e.g. 16px) of the image, the rest black** — a kernel's `'surface` field paired with a sibling `Dimension` field needs a genuinely 2D dispatch grid; the existing 1D length-based auto-grid fallback left `grid_dim.y` at `1`, so only the first few rows were ever computed. Fixed by adding a `Dimension`-aware branch to the grid-size inference — the Metal backend already had the equivalent formula (its `'surface` buffers are host-visible `MTLBuffer`s dispatched through the same MSL path either way, so it was never affected).
8. **A `Screen` window painted correctly only in a small top-left region on a >100%-DPI-scaled display** — `winit`'s `LogicalSize` (used for the window's `with_inner_size`) gets scaled by the monitor's DPI factor into a *different* physical window/surface size than what `softbuffer`'s `resize()` was told (the kernel's own unscaled `width`/`height`) — the OS compositor requires the two to match exactly. Fixed by switching to `winit::dpi::PhysicalSize`, which is exactly `width x height` physical pixels regardless of the display's scale factor.
9. **The generated `build.rs` could not find `hipcc` at all** on this same machine once the toolchain changed to the official ROCm 6.4 Windows installer, which sets `HIP_PATH`, not `ROCM_PATH` — `build.rs`'s install-root lookup only checked `ROCM_PATH`, defaulting unconditionally to the Linux path `/opt/rocm` otherwise (a Windows-blind default `host.rs`'s own `__boring_rocblas_tensile_available` had already gotten right). Fixed by giving `build.rs` the identical `ROCM_PATH` → `HIP_PATH` → (empty on Windows) fallback chain.
10. **Every kernel silently failed to launch at runtime (`HIP error 209: no kernel image is available for execution on the device`), with no build-time error**, once bug #9 above was fixed and the project actually built: `hipcc --genco` with no explicit `--offload-arch` does not reliably target the local device — confirmed by compiling the exact same `kernels/main.hip` with vs. without an explicit `--offload-arch=gfx1032` and observing the failure only in the former case. Fixed by probing the local GPU's own `gcnArchName` at build time (a tiny compiled-and-run HIP program calling `hipGetDeviceProperties`, mirroring the existing `hipDeviceAttribute_t` probe) and passing it as `--offload-arch` whenever the user hasn't set `BORING_ROCM_ARCH` themselves; falls back to hipcc's unqualified default, unchanged, if the probe itself can't compile or run.
11. **Bug #10's regression was invisible, and would have stayed that way even with `BORING_BACKEND_VERBOSE=1` on**: the multi-target dispatcher (`src/transpiler/unified.rs`'s `__boring_unified_init`, shared with CUDA) discarded `boring_gpu_init()`'s `Err` entirely before the dispatcher could decide whether to log it, so a backend that reported `available` from the lightweight `BORING_BACKEND=list` device probe but then failed to actually initialize for dispatch looked identical to one that was simply never tried — indistinguishable from the small-launch rule quietly keeping a tiny kernel on the CPU. Fixed by having `__boring_unified_init` print the real error (`boring: init failed, falling back to another backend: ...`) under `BORING_BACKEND_VERBOSE=1` instead of silently returning `false`.

---

## Generated project layout

```
<stem>_rocm/
  src/main.rs        # Rust host code (hand-rolled HIP FFI + safe wrapper, no external GPU crate)
  kernels/main.hip   # HIP C++ device code
  build.rs           # invokes hipcc --genco, links libamdhip64
  Cargo.toml         # no GPU crate dependency
```

Requires the ROCm toolkit (`hipcc`) and an AMD GPU.

```sh
boring build --target rocm main.br
cd main_rocm && cargo build
```

**Multi-file projects**: `use <file>.br` in the entry file is resolved and
inlined before transpilation — first relative to the importing file's own
directory, then against each path in the `BORING_PATH` environment variable
(same search order as `boring run`). Circular and duplicate imports are
merged once. A `use` that doesn't resolve to a `.br` file on disk (e.g.
`use std.collections`) is left as an ordinary import for the general
transpiler to handle.

---

## Implementation notes

- **Host FFI**: hand-rolled `extern "C"` bindings to the subset of the HIP runtime API needed (module loading, buffer alloc/copy, stream/event, kernel launch) — no external crate dependency. Linked against `libamdhip64` via `build.rs`'s `cargo:rustc-link-lib`.
- **`DeviceBuffer<T>`**: wraps a raw `hipMalloc`'d pointer + length + the `Arc<HipStream>` it was allocated on. `Drop` calls `hipFree`. `Clone` does a real device-to-device `hipMemcpyDtoD` — every kernel-chaining call site (`Scale(k1.buf)`) uses it, matching the CUDA backend's identical `CudaSlice::clone()` behavior. A bare move used to be the actual codegen here, but it applied unconditionally regardless of whether the source kernel variable is used again afterward — a real `E0382` ("use of partially moved value") the moment it was. `.clone()` is correct in every case and still far cheaper than a host round trip.
- **Kernel launch**: `hipModuleLaunchKernel` takes a `void**` array where each entry points to the actual parameter value — `LaunchBuilder::arg` pushes a pointer to the device-pointer field itself for buffer args, and a pointer to the scalar's own storage for scalar/`Dimension` args. Both are valid only for the duration of the synchronous launch call, which happens while the borrows are still alive.
- **Streams**: one persistent, FIFO-ordered `HipStream` cached per dispatch priority (mirrors the CUDA backend's identical fix) — GPU-side ordering (`hipStreamWaitEvent`) for `after =` dependencies instead of a CPU-blocking sync on every dispatch. Every kernel-instance operation (constructor buffer alloc/upload, the struct's own readback `__stream` field, `__boring_launch`'s dispatch) now goes through this same cached stream — see the "Known limitations" table's bug #6 above for what broke before that was consistent (a silent cross-stream data race, not a compile error).
- **Error handling**: same story as CUDA's — see [`cuda-module.md`](cuda-module.html#error-handling). The built-in [`KernelError`](gpu-module.html#gpu-error-handling) enum is not catchable by variant here either (this backend's own small host transpiler doesn't share the general pipeline `BoringError`/`catch`-by-variant lives in). `HipError`'s `Display` now prefixes its existing `hipGetErrorString` message with a classified category (out of memory, illegal access, timeout, ...), using numeric codes assumed to mirror CUDA's `CUresult` values one-for-one (HIP is designed as a near-1:1 match for the CUDA driver API) — not independently verified (no error path was hit during the real-hardware validation run — see the "Known limitations" table above).
- **Verified against real ROCm hardware** as of 2026-08-30, re-verified 2026-11-28 — see the "Known limitations" table above for hardware, scope, and the bugs this surfaced and fixed.


## Opt-in rocBLAS for float matmul and linear

`[tensor.matmul] algorithm = "rocblas"` in `boring.toml` makes aligned fixed-shape `kernel.tensors.matmul`/`mma`/`linear` and runtime-shape float `kernel.tensors.linear` (optional bias) call rocBLAS `sgemm` on the operation's stream. The generated `build.rs` then also links `librocblas`; programs without the option are unchanged and do not need rocBLAS installed. The operand swap and leading dimensions mirror the CUDA/cuBLAS path (row-major `C = A * B` as the column-major `C^T = B^T * A^T`); the bias is added by a small companion kernel.

If rocBLAS returns an error, the same scalar kernel the default build launches runs instead. It is opt-in because rocBLAS ships a Tensile library per GPU architecture and **aborts the process** (not an error return) when none matches, which cannot be caught — this is why `boring_gpu_init` checks `__boring_rocblas_tensile_available` itself before ever calling `rocblas_create_handle` (see "Device-side mapping" and bug list above).

### Verified against real ROCm hardware

As of 2026-11-28, run end-to-end on the same AMD Radeon RX 6600 (`gfx1032`) as the rest of this backend's hardware validation, with `[tensor.matmul] algorithm = "rocblas"` set and a 64×64 `kernel.tensors.matmul` program (`boring build --target rocm`, `cargo build`, then run): the arch guard worked exactly as designed, cleanly refusing with `"no rocBLAS Tensile kernel library was found for this GPU's architecture (gfx1032)"` instead of the process aborting — confirming the guard's whole reason to exist on real hardware, not just in codegen tests.

**`HSA_OVERRIDE_GFX_VERSION` does not work on this (Windows HIP SDK 6.4) install** — confirmed directly: a standalone program calling `hipGetDeviceProperties` reports `gcnArchName=gfx1032` identically with `HSA_OVERRIDE_GFX_VERSION` unset and set to `10.3.0`, so the guard above (correctly) keeps refusing either way. `HSA_OVERRIDE_GFX_VERSION` is honored by the ROCr/KFD user-mode driver stack ROCm uses on Linux; the Windows HIP SDK is built on a different driver stack that does not appear to read it the same way. This contradicts this section's own previous advice (which assumed the Linux-documented override would carry over) — corrected now that it has actually been checked against real Windows hardware. No Windows-side equivalent override was found.

**A real gfx1032 Tensile library does exist, outside the official AMD installer** — AMD's newer "TheRock" pip distribution (`pip install rocm[libraries]`, package `rocm-sdk-device-gfx1032`, found as version `10.0.0` here) ships a complete, native-Windows `rocblas.dll` (rocBLAS `5.6.0`) with its own `TensileLibrary_*_gfx1032.{dat,hsaco}` files (142 matched on this machine) — confirmed by running `__boring_rocblas_tensile_available`'s own directory scan against it directly. This is a genuinely different, more complete rocBLAS than the official ROCm 6.4 installer's (gfx1030-only). Getting it to actually run `rocblas_sgemm` end to end took three rounds:

1. **Linking the official installer's `rocblas.lib` (build time) against the pip distribution's `rocblas.dll` (runtime, swapped in via `PATH` so the Tensile scan finds gfx1032) reaches `rocblas_sgemm` itself — no abort, no Tensile-guard rejection — but every call then returns `rocblas_status_internal_error` (6).** Root cause, confirmed with `dumpbin /dependents`: this `rocblas.dll` hard-links `amdhip64_7.dll` by exact name, not the generic `amdhip64.dll` boring's own generated code links against (which resolves to the official installer's copy in `System32`). Windows loads these as two *separate* HIP runtime instances in the same process, each with its own independent driver state.
2. **Building and linking fully against the pip distribution instead** (its own headers, `hipcc`, a `rocblas.lib` generated from `rocblas.dll`'s own export table via `lib.exe /def`, and its `amdhip64_7.dll` for every import) removes that mismatch — `rocblas_create_handle` *and* `rocblas_set_stream` both now return success (status `0`) — but `rocblas_sgemm` itself still returns `rocblas_status_internal_error` every time. Reaching a clean build at all needed its own non-standard flags the pip SDK's `hipcc` doesn't supply automatically (`--rocm-device-lib-path` pointed at `lib/llvm/amdgcn/bitcode` rather than the conventional layout, and the official installer's own globally-set `HIP_PATH` environment variable had to be unset so its headers didn't silently shadow the pip SDK's own) and a build-time probe needing the pip runtime's own `bin` directory on `PATH` *during* `cargo build`, not just at run time (an easy thing to get wrong once two installs are juggled at once, and this backend's own `BORING_ROCM_ARCH`-probe silently no-ops instead of failing loudly when that's missing — see "Known limitations" below for the fix that makes a step like this visible instead of silently picking the wrong default).
3. **`ROCBLAS_LAYER=3` (rocBLAS's own call trace) pinpointed the failure to rocBLAS's *lazy* backend initialization, which happens on the first real `rocblas_sgemm` call** — and `rocblas.dll`'s own dependency on `libhipblaslt.dll` (confirmed in step 1's `dumpbin /dependents` output) was the missing piece: **modern rocBLAS (5.x+) routes float `sgemm` through hipBLASLt, a *separate* library with its own, separate, per-architecture kernel set — and this hipBLASLt build's own `library` directory ships RDNA3 and CDNA architectures only (`gfx11xx`, `gfx908`, `gfx90a`) — no RDNA2 (`gfx10xx`) at all,** confirmed by listing it directly. The rocBLAS-level Tensile library genuinely exists and loads for gfx1032 (step 1 above); the actual compute path rocBLAS hands it off to simply does not support this architecture, full stop — not a toolchain or plumbing problem, an upstream library gap.

**Fixed as a result**: `__boring_rocblas_tensile_available` only ever checked the classic Tensile `rocblas/library` directory, which this exact scenario passes — so the guard reported "available", a handle was created, and `rocblas_sgemm` silently failed and fell back to the scalar kernel on *every single call*, with zero diagnostic. The guard now also checks a sibling `hipblaslt/library` directory when one exists (skipped entirely, same as before, on an install that doesn't ship it — e.g. the official ROCm 6.4 Windows installer) and requires it to cover the GPU's architecture too. Re-run after this fix: `boring build --target rocm` + `cargo build` + run against this exact pip distribution now **fails fast at startup** with the same clean, actionable error the missing-Tensile-library case already gave, instead of quietly wasting a handle-creation-and-failed-`sgemm` round trip on every dispatch forever.

**Net result**: rocBLAS acceleration itself remains structurally unavailable on this RX 6600 (`gfx1032`) — not a bug in boring, an upstream hipBLASLt gap for RDNA2 — but the backend's own pre-flight check is now provably accurate about it on real hardware, in a scenario codegen tests alone could never have caught (the classic Tensile check genuinely passes here; only the hipBLASLt-specific one catches it). rocBLAS is a library call, not a matrix-core path, so an architecture it does support gets the library's tuned SIMD kernels rather than MFMA/WMMA.
