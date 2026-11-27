const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const is_freestanding = target.result.os.tag == .freestanding;
    const link_libc = !is_freestanding;

    // Substrate dependency (core) - strict zero-heap & deterministic build configuration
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

    // Vectorion Module
    const mod_vectorion = b.createModule(.{
        .root_source_file = b.path("vectorion.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
    });
    mod_vectorion.addImport("core", mod_core);

    // Static Library for Certified Embedded / DO-178C Integration
    const lib_vectorion = b.addLibrary(.{
        .linkage = .static,
        .name = "vectorion",
        .root_module = mod_vectorion,
    });
    b.installArtifact(lib_vectorion);

    // Embedded Unit Tests
    const vectorion_tests = b.addTest(.{
        .root_module = mod_vectorion,
    });
    const run_tests = b.addRunArtifact(vectorion_tests);
    const test_step = b.step("test", "Run Vectorion Safety-Critical Verification Suite");
    test_step.dependOn(&run_tests.step);

    // Real-Time Safety Benchmark
    if (!is_freestanding) {
        const mod_bench = b.createModule(.{
            .root_source_file = b.path("benchmark.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc,
        });
        mod_bench.addImport("core", mod_core);
        mod_bench.addImport("vectorion.zig", mod_vectorion);

        const exe_bench = b.addExecutable(.{
            .name = "vectorion_benchmark",
            .root_module = mod_bench,
        });
        b.installArtifact(exe_bench);
        const run_bench = b.addRunArtifact(exe_bench);
        const step_bench = b.step("bench", "Run Vectorion 10k Cycle Safety & Fail-Safe Benchmark");
        step_bench.dependOn(&run_bench.step);
    }
}
