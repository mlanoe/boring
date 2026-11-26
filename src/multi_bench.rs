// Copyright (C) 2026 Mickaël LANOË
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Start-up benchmark glue appended to each backend module of a multi-target crate.
//
// Every backend gets `__boring_device_name()` (the device it would run on, `None` when unusable)
// and `__boring_bench()` (millions of multiply-adds per second, best-effort: `None` when the
// backend cannot be measured, which makes the policy fall back to its prior for that backend).
// The kernel is the same everywhere (1M elements, 256 dependent multiply-adds each), so the
// scores are comparable. It is deliberately compute-bound: a memory-bound kernel such as saxpy
// fits in a CPU's cache and would rank the CPU above a GPU on workloads where it is not.
// It measures sustained throughput, not launch latency or host transfers.

use crate::multi_target::Backend;

pub fn device_name_fn(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => "pub fn __boring_device_name() -> Option<String> { cudarc::driver::CudaContext::new(0).ok()?.name().ok() }",
        Backend::Rocm => "pub fn __boring_device_name() -> Option<String> { HipContext::new(0).ok()?.name().ok() }",
        Backend::Metal => "pub fn __boring_device_name() -> Option<String> { Some(metal::Device::system_default()?.name().to_string()) }",
        Backend::Wgpu => {
            "pub fn __boring_device_name() -> Option<String> { wgpu::Instance::new(&wgpu::InstanceDescriptor::default()).enumerate_adapters(wgpu::Backends::all()).first().map(|a| a.get_info().name) }"
        }
        Backend::Simd => "pub fn __boring_device_name() -> Option<String> { Some(\"cpu\".to_string()) }",
    }
}

/// `__boring_device_class()`: `"discrete"`, `"integrated"`, `"gpu"` (memory model unknown) or `"cpu"`.
pub fn device_class_fn(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda | Backend::Rocm => "pub fn __boring_device_class() -> &'static str { \"discrete\" }",
        Backend::Metal => {
            "pub fn __boring_device_class() -> &'static str { if metal::Device::system_default().is_some_and(|d| d.has_unified_memory()) { \"integrated\" } else { \"discrete\" } }"
        }
        Backend::Wgpu => {
            "pub fn __boring_device_class() -> &'static str { wgpu::Instance::new(&wgpu::InstanceDescriptor::default()).enumerate_adapters(wgpu::Backends::all()).first().map_or(\"gpu\", |a| match a.get_info().device_type { wgpu::DeviceType::DiscreteGpu => \"discrete\", wgpu::DeviceType::IntegratedGpu => \"integrated\", _ => \"gpu\" }) }"
        }
        Backend::Simd => "pub fn __boring_device_class() -> &'static str { \"cpu\" }",
    }
}

/// `__boring_device_caps()`: populates the hardware capability fields of `crate::unified::BackendInfo`.
pub fn device_caps_fn(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => r#"pub fn __boring_device_caps() -> crate::unified::BackendInfo {
    let mut info = crate::unified::BackendInfo { vendor: "nvidia", has_f16: true, has_f64: true, has_i64: true, has_subgroups: true, ..Default::default() };
    if let Ok(ctx) = cudarc::driver::CudaContext::new(0) {
        info.warp_size = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE).unwrap_or(32) as isize;
        info.max_threads = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK).unwrap_or(1024) as isize;
        info.max_shared_mem = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK).unwrap_or(0) as isize;
        info.compute_units = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).unwrap_or(0) as isize;
        info.compute_capability_major = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap_or(0) as isize;
        info.compute_capability_minor = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap_or(0) as isize;
        info.total_mem = cudarc::driver::result::mem_get_info().map(|(_, t)| t as isize).unwrap_or(0);
    }
    info
}"#,
        Backend::Rocm => r#"pub fn __boring_device_caps() -> crate::unified::BackendInfo {
    let mut info = crate::unified::BackendInfo { vendor: "amd", has_f16: true, has_f64: true, has_i64: true, has_subgroups: true, ..Default::default() };
    if let Ok(ctx) = HipContext::new(0) {
        info.warp_size = ctx.warp_size().unwrap_or(64) as isize;
        info.max_threads = ctx.max_threads().unwrap_or(1024) as isize;
        info.max_shared_mem = ctx.max_shared_mem().unwrap_or(0) as isize;
        info.compute_units = ctx.multiprocessor_count().unwrap_or(0) as isize;
    }
    info
}"#,
        Backend::Metal => r#"pub fn __boring_device_caps() -> crate::unified::BackendInfo {
    let mut info = crate::unified::BackendInfo { vendor: "apple", warp_size: 32, has_f16: true, has_f64: false, has_i64: true, has_subgroups: true, ..Default::default() };
    if let Some(d) = metal::Device::system_default() {
        let low = d.name().to_lowercase();
        info.vendor = if low.contains("amd") || low.contains("radeon") { "amd" } else if low.contains("intel") { "intel" } else { "apple" };
        info.total_mem = d.recommended_max_working_set_size() as isize;
        info.max_threads = d.max_threads_per_threadgroup().width as isize;
        info.max_shared_mem = d.max_threadgroup_memory_length() as isize;
        info.has_unified_memory = d.has_unified_memory();
    }
    info
}"#,
        Backend::Wgpu => r#"pub fn __boring_device_caps() -> crate::unified::BackendInfo {
    let mut info = crate::unified::BackendInfo { vendor: "unknown", has_f64: false, has_i64: false, ..Default::default() };
    if let Some(a) = wgpu::Instance::new(&wgpu::InstanceDescriptor::default()).enumerate_adapters(wgpu::Backends::all()).into_iter().next() {
        let gi = a.get_info();
        let limits = a.limits();
        let features = a.features();
        info.vendor = match gi.vendor { 0x10DE => "nvidia", 0x1002 => "amd", 0x106B => "apple", 0x8086 => "intel", _ => "unknown" };
        info.max_threads = limits.max_compute_invocations_per_workgroup as isize;
        info.max_shared_mem = limits.max_compute_workgroup_storage_size as isize;
        info.has_f16 = features.contains(wgpu::Features::SHADER_F16);
        info.has_subgroups = features.contains(wgpu::Features::SUBGROUP);
        info.warp_size = if info.has_subgroups { limits.min_subgroup_size as isize } else { 0 };
        info.has_unified_memory = matches!(gi.device_type, wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu);
    }
    info
}"#,
        Backend::Simd => r#"pub fn __boring_device_caps() -> crate::unified::BackendInfo {
    let lanes = __boring_simd_lanes() as isize;
    let threads = std::thread::available_parallelism().map(|c| c.get() as isize).unwrap_or(1);
    crate::unified::BackendInfo {
        vendor: "cpu",
        warp_size: lanes,
        simd_lanes: lanes,
        simd_isa: __boring_simd_name(),
        cpu_threads: threads,
        compute_units: threads,
        has_f16: true,
        has_f64: true,
        has_i64: true,
        has_subgroups: false,
        has_unified_memory: true,
        ..Default::default()
    }
}"#,
    }
}

pub fn bench_fn(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => CUDA,
        // The HIP backend loads a code object compiled ahead of time by hipcc; there is no
        // runtime compiler to build a benchmark kernel with, so it keeps its prior.
        Backend::Rocm => "pub fn __boring_bench() -> Option<f64> { None }",
        Backend::Metal => METAL,
        Backend::Wgpu => WGPU,
        Backend::Simd => SIMD,
    }
}

const SIMD: &str = r##"pub fn __boring_bench() -> Option<f64> {
    let n: usize = 1 << 20;
    let mut y = vec![1.0f32; n];
    let threads = std::thread::available_parallelism().map(|c| c.get()).unwrap_or(1);
    let chunk = n.div_ceil(threads);
    let run = |y: &mut Vec<f32>| {
        std::thread::scope(|scope| {
            for part in y.chunks_mut(chunk) {
                scope.spawn(move || {
                    // Tiles that stay in L1, so the loop is bound by arithmetic, not memory.
                    for tile in part.chunks_mut(1024) {
                        for _ in 0..256 {
                            for v in tile.iter_mut() {
                                *v = *v * 1.000001 + 0.5;
                            }
                        }
                    }
                });
            }
        });
    };
    run(&mut y);
    let reps = 64;
    let start = std::time::Instant::now();
    for _ in 0..reps {
        run(&mut y);
    }
    let secs = start.elapsed().as_secs_f64();
    std::hint::black_box(&y);
    Some(n as f64 * 256.0 * reps as f64 / secs / 1e6)
}"##;

const METAL: &str = r##"pub fn __boring_bench() -> Option<f64> {
    let n: u64 = 1 << 20;
    let device = metal::Device::system_default()?;
    let source = "#include <metal_stdlib>\nusing namespace metal;\nkernel void bench_fma(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], uint i [[thread_position_in_grid]]) { float v = x[i]; for (int k = 0; k < 256; k++) { v = v * 1.000001f + 0.5f; } y[i] = v; }";
    let library = device.new_library_with_source(source, &metal::CompileOptions::new()).ok()?;
    let function = library.get_function("bench_fma", None).ok()?;
    let pipeline = device.new_compute_pipeline_state_with_function(&function).ok()?;
    let x = device.new_buffer(n * 4, metal::MTLResourceOptions::StorageModeShared);
    let y = device.new_buffer(n * 4, metal::MTLResourceOptions::StorageModeShared);
    let queue = device.new_command_queue();
    let run = |reps: u32| {
        let commands = queue.new_command_buffer();
        for _ in 0..reps {
            let encoder = commands.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&pipeline);
            encoder.set_buffer(0, Some(&x), 0);
            encoder.set_buffer(1, Some(&y), 0);
            encoder.dispatch_thread_groups(metal::MTLSize::new(n / 256, 1, 1), metal::MTLSize::new(256, 1, 1));
            encoder.end_encoding();
        }
        commands.commit();
        commands.wait_until_completed();
    };
    run(1);
    let reps = 64;
    let start = std::time::Instant::now();
    run(reps);
    let secs = start.elapsed().as_secs_f64();
    Some(n as f64 * 256.0 * reps as f64 / secs / 1e6)
}"##;

const WGPU: &str = r##"pub fn __boring_bench() -> Option<f64> {
    pollster::block_on(async {
        let n: u64 = 1 << 20;
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await.ok()?;
        let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor::default()).await.ok()?;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage, read> x: array<f32>;\n@group(0) @binding(1) var<storage, read_write> y: array<f32>;\n@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3<u32>) { let i = id.x; var v = x[i]; for (var k = 0; k < 256; k++) { v = v * 1.000001 + 0.5; } y[i] = v; }".into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let buffer = || device.create_buffer(&wgpu::BufferDescriptor { label: None, size: n * 4, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
        let (x, y) = (buffer(), buffer());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: x.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: y.as_entire_binding() },
            ],
        });
        let run = |reps: u32| {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            for _ in 0..reps {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups((n / 256) as u32, 1, 1);
            }
            queue.submit(Some(encoder.finish()));
            let _ = device.poll(wgpu::MaintainBase::Wait);
        };
        run(1);
        let reps = 64;
        let start = std::time::Instant::now();
        run(reps);
        let secs = start.elapsed().as_secs_f64();
        Some(n as f64 * 256.0 * reps as f64 / secs / 1e6)
    })
}"##;

const CUDA: &str = r##"pub fn __boring_bench() -> Option<f64> {
    let n: usize = 1 << 20;
    let ctx = CudaContext::new(0).ok()?;
    let ptx = cudarc::nvrtc::compile_ptx("extern \"C\" __global__ void bench_fma(const float* x, float* y, float a, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { float v = x[i]; for (int k = 0; k < 256; k++) { v = v * a + 0.5f; } y[i] = v; } }").ok()?;
    let module = ctx.load_module(ptx).ok()?;
    let func = module.load_function("bench_fma").ok()?;
    let stream = ctx.default_stream();
    let x = stream.alloc_zeros::<f32>(n).ok()?;
    let mut y = stream.alloc_zeros::<f32>(n).ok()?;
    let cfg = LaunchConfig { block_dim: (256, 1, 1), grid_dim: ((n / 256) as u32, 1, 1), shared_mem_bytes: 0 };
    let (a, count) = (1.000001f32, n as i32);
    let mut run = |reps: usize| -> Option<()> {
        for _ in 0..reps {
            let mut launcher = stream.launch_builder(&func);
            launcher.arg(&x).arg(&mut y).arg(&a).arg(&count);
            // SAFETY: the kernel is `bench_fma(const float*, float*, float, int)`, and the four args
            // pushed above match it in order and type. `x` and `y` each hold `n` floats, the grid
            // covers `n / 256 * 256 <= n` threads, and both buffers outlive the launch (the stream is
            // synchronized before they drop).
            unsafe { launcher.launch(cfg).ok()?; }
        }
        stream.synchronize().ok()
    };
    run(1)?;
    let reps = 64;
    let start = std::time::Instant::now();
    run(reps)?;
    let secs = start.elapsed().as_secs_f64();
    Some(n as f64 * 256.0 * reps as f64 / secs / 1e6)
}"##;
