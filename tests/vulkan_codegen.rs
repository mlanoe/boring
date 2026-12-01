// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Vulkan codegen snapshot + SPIR-V compilation tests.
//
// Run with:
//   cargo test --test vulkan_codegen

#![allow(clippy::approx_constant, clippy::useless_format)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn run_vulkan(test_name: &str, src: &str) -> (String, String, String, String) {
    let bin = env!("CARGO_BIN_EXE_boring");
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("vulkan_codegen")
        .join(test_name);
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let br_file = tmp.join("test.br");
    let vk_dir = tmp.join("test_vulkan");
    fs::write(&br_file, src).unwrap();

    let result = Command::new(bin)
        .args(["build", "--target", "vulkan"])
        .arg(&br_file)
        .output()
        .unwrap_or_else(|e| panic!("[{test_name}] failed to invoke boring: {e}"));

    assert!(
        result.status.success(),
        "[{test_name}] boring build --target vulkan failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let glsl = fs::read_to_string(vk_dir.join("shaders/main.comp")).expect("shaders/main.comp");
    let rs = fs::read_to_string(vk_dir.join("src/main.rs")).expect("src/main.rs");
    let build_rs = fs::read_to_string(vk_dir.join("build.rs")).expect("build.rs");
    let toml = fs::read_to_string(vk_dir.join("Cargo.toml")).expect("Cargo.toml");
    (glsl, rs, build_rs, toml)
}

fn assert_spirv_valid(glsl: &str, kernel_names: &[&str]) {
    let compiler = shaderc::Compiler::new().expect("shaderc::Compiler::new");
    for &k in kernel_names {
        let mut opts = shaderc::CompileOptions::new().unwrap();
        opts.set_target_env(shaderc::TargetEnv::Vulkan, shaderc::EnvVersion::Vulkan1_2 as u32);
        opts.set_optimization_level(shaderc::OptimizationLevel::Performance);
        opts.add_macro_definition(&format!("KERNEL_{k}"), Some("1"));
        let art = compiler
            .compile_into_spirv(
                glsl,
                shaderc::ShaderKind::Compute,
                "main.comp",
                "main",
                Some(&opts),
            )
            .unwrap_or_else(|e| panic!("SPIR-V compile failed for KERNEL_{k}:\n{e}\n--- GLSL ---\n{glsl}"));
        assert!(!art.as_binary().is_empty());
    }
}

#[test]
fn basic_compute_kernel_emits_glsl_and_ash_host() {
    let (glsl, rs, build_rs, toml) = run_vulkan("basic_compute", r#"
kernel AddOne:
    let [float32]'global a
    mut [float32]'unified out
    let int n
    init([float32]'global ai, int nn):
        a = ai
        n = nn
        out = [0.0 for ..<nn]
    def ():
        let i = .thread.x
        if i < n:
            out[i] = a[i] + 1.0
"#);
    assert!(glsl.contains("#version 450"), "{glsl}");
    assert!(glsl.contains("#ifdef KERNEL_AddOne"), "{glsl}");
    assert!(glsl.contains("layout(std430, set = 0, binding = 0) readonly buffer Buf_addone_a"), "{glsl}");
    assert!(glsl.contains("layout(push_constant) uniform AddOneParams"), "{glsl}");
    assert!(rs.contains("use ash::vk;"), "{rs}");
    assert!(rs.contains("required_subgroup_size(32)"), "{rs}");
    assert!(rs.contains("BORING_VK_PIPELINE_CACHE"), "{rs}");
    assert!(rs.contains("BORING_VK_PROFILE"), "{rs}");
    assert!(rs.contains("cmd_write_timestamp"), "{rs}");
    assert!(build_rs.contains("KERNEL_"), "{build_rs}");
    assert!(toml.contains("ash = \"0.38\""), "{toml}");
    assert!(toml.contains("shaderc = \"0.10\""), "{toml}");
    assert_spirv_valid(&glsl, &["AddOne"]);
}

#[test]
fn warp_subgroup_shuffle_emits_khr_extension_and_compiles() {
    let (glsl, rs, _, _) = run_vulkan("warp_shuffle", r#"
kernel WarpSum:
    let [float32]'global a
    mut [float32]'unified out
    let int n
    init([float32]'global ai, int nn):
        a = ai
        n = nn
        out = [0.0 for ..<1]
    def ():
        let lane = .warp.lane
        var float32 v = 0.0
        if lane < n:
            v = a[lane]
        var int offset = .warp.size / 2
        while offset > 0:
            v += .warp.shuffle_xor(v, offset)
            offset /= 2
        if lane == 0:
            out[0] = v
"#);
    assert!(glsl.contains("#extension GL_KHR_shader_subgroup_basic : enable"), "{glsl}");
    assert!(glsl.contains("#extension GL_KHR_shader_subgroup_shuffle : enable"), "{glsl}");
    assert!(glsl.contains("subgroupShuffleXor("), "{glsl}");
    assert!(rs.contains("subgroup_size_control"), "{rs}");
    assert_spirv_valid(&glsl, &["WarpSum"]);
}

#[test]
fn float16_and_shared_memory_compiles_to_spirv() {
    let (glsl, rs, _, _) = run_vulkan("f16_shared", r#"
kernel HalfShared:
    let [float16]'global a
    mut [float16]'unified out
    mut [float32, 32]'actor tile
    init([float16]'global ai):
        a = ai
        out = [0.0 as float16 for ..<32]
    def ():
        let tid = .thread.x
        tile[tid] = a[tid] as float32
        var float32 acc = 0.0
        for i in 0..<1:
            acc += tile[tid]
        out[tid] = acc as float16
"#);
    assert!(glsl.contains("#extension GL_EXT_shader_16bit_storage : enable"), "{glsl}");
    assert!(glsl.contains("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable"), "{glsl}");
    assert!(glsl.contains("shared float halfshared_tile[32];"), "{glsl}");
    assert!(glsl.contains("memoryBarrierShared(); barrier();"), "{glsl}");
    assert!(rs.contains("__BoringVkCtx::new(true)"), "{rs}");
    assert_spirv_valid(&glsl, &["HalfShared"]);
}

#[test]
fn dynamic_block_size_uses_specialization_constants() {
    let (glsl, rs, _, _) = run_vulkan("dynamic_block", r#"
kernel DynKernel:
    mut [float32]'unified out
    init():
        out = [0.0 for ..<64]
    def ():
        let i = .block.x * .block_dim.x + .thread.x
        out[i] = i as float32
mut k = DynKernel()
mut int bs = 32
kernel:
    k(grid = 2, block = bs)
"#);
    assert!(glsl.contains("layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;"), "{glsl}");
    assert!(rs.contains("fn dispatch_block("), "{rs}");
    assert_spirv_valid(&glsl, &["DynKernel"]);
}
