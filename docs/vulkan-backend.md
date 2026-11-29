# Vulkan Backend (`--target vulkan`)

The Vulkan backend compiles Boring `kernel` programs directly to **GLSL 4.50 compute shaders** (`shaders/main.comp`), compiles them to **SPIR-V** at Cargo build time via `shaderc`, and drives the GPU through a lightweight **`ash` (Vulkan 1.2+)** host runtime (`src/main.rs`).

Unlike `--target wgpu`, `--target vulkan` bypasses WGSL/Naga completely so `.warp.*` subgroup operations (`subgroupShuffle*`, `subgroupBarrier()`) and `float16_t` storage/arithmetic are emitted natively without Naga's `enable subgroups;` restrictions.

---

## Generated Project Layout

```sh
boring build --target vulkan main.br
```

Produces `<stem>_vulkan/`:

- `src/main.rs` — Rust host binary + embedded `__BoringVkCtx` / `__BoringVkBuf` runtime (`ash = "0.38"`).
- `shaders/main.comp` — GLSL 4.50 compute shaders, one `#ifdef KERNEL_<Name>` section per monomorphised kernel.
- `build.rs` — Compiles each `#ifdef KERNEL_<Name>` into `$OUT_DIR/<Name>.spv` in parallel using `shaderc = "0.10"`.
- `Cargo.toml` — Generated manifest (`ash`, `bytemuck`, `half`, `shaderc` build-dependency, plus project `[dependencies]`).

---

## Device Codegen (GLSL 4.50 → SPIR-V)

- **Subgroup / Warp ops (`.warp.*`)**: emits `#extension GL_KHR_shader_subgroup_basic : enable` and `#extension GL_KHR_shader_subgroup_shuffle : enable`, mapping `.warp.size` → `gl_SubgroupSize`, `.warp.lane` → `gl_SubgroupInvocationID`, `.warp.sync()` → `subgroupBarrier()`, and `.warp.shuffle*` → `subgroupShuffle*`.
- **Half precision (`float16`)**: emits `#extension GL_EXT_shader_16bit_storage : enable` and `#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable` (`float16_t`).
- **Storage & Params**:
  - Array fields (`'global`, `'unified`, `'actor'global`, `'actor'unified`, `'surface`) map to `layout(std430, set = 0, binding = N) [readonly] buffer`.
  - Scalar / `Dimension` params use `layout(push_constant) uniform` when ≤ 128 bytes with no fixed arrays, or `layout(std430, ...)` storage buffer otherwise.
  - `'actor` workgroup arrays map to `shared T name[N];`.
  - Dynamic block sizes use specialization constants `layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;`.
- **Tensor config**: sets `target_warp_width = 32` and enables portable tiled dynamic linear kernels (`portable_tiled_dynamic_quantized_linear`, `portable_tiled_dynamic_float_linear`).

---

## Host Runtime (`ash`)

- **Subgroup size control**: requests `VK_EXT_subgroup_size_control` and chains `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` (`required_subgroup_size = 32`) on compute pipelines when supported (e.g., forcing `wave32` on AMD RDNA2).
- **Buffer & staging pools**: device-local buffers (`__BoringVkBuf`) are pooled in `__BORING_VK_BUF_POOL` (up to 512 MB), and host-visible coherent staging buffers are persistently mapped and reused for H2D/D2H transfers.
- **Descriptor set caching & batching**: descriptor sets are cached in `__BORING_DESC_SET_CACHE` (and freed back to the pool on eviction), and dispatches are batched into a single `VkCommandBuffer` with `VkMemoryBarrier`s between dispatches when `set_gpu_batch_limit(limit)` > 1.
