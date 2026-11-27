const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const is_freestanding = target.result.os.tag == .freestanding;
    const link_libc = !is_freestanding;

    // Substrate dependency (core)
    const mod_core = b.createModule(.{
        .root_source_file = b.path("../core/core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
    });
    if (target.result.cpu.arch == .aarch64) {
        mod_core.addAssemblyFile(b.path("../core/asm/gemm_tiled_8x8_neon.S"));
        mod_core.addAssemblyFile(b.path("../core/asm/gemm_fused_epilogue_neon.S"));
        mod_core.addAssemblyFile(b.path("../core/asm/pack_128byte_soa_neon.S"));
        mod_core.addAssemblyFile(b.path("../core/asm/layernorm_neon.S"));
        mod_core.addAssemblyFile(b.path("../core/asm/softmax_neon.S"));
        mod_core.addAssemblyFile(b.path("../core/asm/attention_scores_neon.S"));
        mod_core.addAssemblyFile(b.path("../core/asm/rlcs_sensors_neon.S"));
        mod_core.addAssemblyFile(b.path("../core/asm/spatial_area_neon.S"));
    }

    // Vectorius Module
    const mod_vectorius = b.createModule(.{
        .root_source_file = b.path("vectorius.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
    });
    mod_vectorius.addImport("core", mod_core);

    // Static Library for Baremetal Embedded / RTOS Integration (PX4, ArduPilot, Zephyr, FreeRTOS)
    const lib_vectorius = b.addLibrary(.{
        .linkage = .static,
        .name = "vectorius",
        .root_module = mod_vectorius,
    });
    b.installArtifact(lib_vectorius);

    // Embedded Unit Tests
    const vectorius_tests = b.addTest(.{
        .root_module = mod_vectorius,
    });
    const run_tests = b.addRunArtifact(vectorius_tests);
    const test_step = b.step("test", "Run embedded Vectorius unit tests");
    test_step.dependOn(&run_tests.step);

    // Real-Time Hardware Benchmarks (Linux / macOS companion compute)
    if (!is_freestanding) {
        const mod_bench = b.createModule(.{
            .root_source_file = b.path("benchmark.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc,
        });
        mod_bench.addImport("core", mod_core);
        mod_bench.addImport("vectorius.zig", mod_vectorius);

        const exe_bench = b.addExecutable(.{
            .name = "vectorius_benchmark",
            .root_module = mod_bench,
        });
        b.installArtifact(exe_bench);
        const run_bench = b.addRunArtifact(exe_bench);
        const step_bench = b.step("bench", "Run Real-Time Robotics & Drone Benchmark Suite");
        step_bench.dependOn(&run_bench.step);
    }
}
