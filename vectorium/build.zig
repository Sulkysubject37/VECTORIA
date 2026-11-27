const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Substrate dependency (core)
    const mod_core = b.createModule(.{
        .root_source_file = b.path("../core/core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod_core.addAssemblyFile(b.path("../core/asm/gemm_tiled_8x8_neon.S"));
    mod_core.addAssemblyFile(b.path("../core/asm/gemm_fused_epilogue_neon.S"));
    mod_core.addAssemblyFile(b.path("../core/asm/pack_128byte_soa_neon.S"));
    mod_core.addAssemblyFile(b.path("../core/asm/layernorm_neon.S"));
    mod_core.addAssemblyFile(b.path("../core/asm/softmax_neon.S"));
    mod_core.addAssemblyFile(b.path("../core/asm/attention_scores_neon.S"));
    mod_core.addAssemblyFile(b.path("../core/asm/rlcs_sensors_neon.S"));
    mod_core.addAssemblyFile(b.path("../core/asm/spatial_area_neon.S"));

    // Vectorium Module
    const mod_vectorium = b.createModule(.{
        .root_source_file = b.path("vectorium.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod_vectorium.addImport("core", mod_core);

    // Embedded Unit Tests
    const vectorium_tests = b.addTest(.{
        .root_module = mod_vectorium,
    });
    const run_tests = b.addRunArtifact(vectorium_tests);
    const test_step = b.step("test", "Run embedded Vectorium unit tests");
    test_step.dependOn(&run_tests.step);

    // Benchmarks
    const mod_bench = b.createModule(.{
        .root_source_file = b.path("benchmark.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod_bench.addImport("core", mod_core);
    mod_bench.linkFramework("Metal", .{});
    mod_bench.linkFramework("MetalPerformanceShaders", .{});
    mod_bench.linkFramework("Foundation", .{});
    const exe_bench = b.addExecutable(.{
        .name = "vectorium_benchmark",
        .root_module = mod_bench,
    });
    const run_bench = b.addRunArtifact(exe_bench);
    const step_bench = b.step("bench", "Run Unified Vectorium Benchmark Suite");
    step_bench.dependOn(&run_bench.step);
}
