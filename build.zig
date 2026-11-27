const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Substrate Module
    const mod_core = b.createModule(.{
        .root_source_file = b.path("core/core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (target.result.cpu.arch == .aarch64) {
        mod_core.addAssemblyFile(b.path("core/asm/gemm_tiled_8x8_neon.S"));
        mod_core.addAssemblyFile(b.path("core/asm/gemm_fused_epilogue_neon.S"));
        mod_core.addAssemblyFile(b.path("core/asm/pack_128byte_soa_neon.S"));
        mod_core.addAssemblyFile(b.path("core/asm/layernorm_neon.S"));
        mod_core.addAssemblyFile(b.path("core/asm/softmax_neon.S"));
        mod_core.addAssemblyFile(b.path("core/asm/attention_scores_neon.S"));
        mod_core.addAssemblyFile(b.path("core/asm/rlcs_sensors_neon.S"));
        mod_core.addAssemblyFile(b.path("core/asm/spatial_area_neon.S"));
    }

    const core_tests = b.addTest(.{
        .root_module = mod_core,
    });
    const run_core_tests = b.addRunArtifact(core_tests);

    // Vectorium Module
    const mod_vectorium = b.createModule(.{
        .root_source_file = b.path("vectorium/vectorium.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod_vectorium.addImport("core", mod_core);

    const vectorium_tests = b.addTest(.{
        .root_module = mod_vectorium,
    });
    const run_vectorium_tests = b.addRunArtifact(vectorium_tests);

    // Vectorius Module (V_s)
    const mod_vectorius = b.createModule(.{
        .root_source_file = b.path("vectorius/vectorius.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod_vectorius.addImport("core", mod_core);

    const vectorius_tests = b.addTest(.{
        .root_module = mod_vectorius,
    });
    const run_vectorius_tests = b.addRunArtifact(vectorius_tests);

    // Vectorion Module (V_n)
    const mod_vectorion = b.createModule(.{
        .root_source_file = b.path("vectorion/vectorion.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod_vectorion.addImport("core", mod_core);

    const vectorion_tests = b.addTest(.{
        .root_module = mod_vectorion,
    });
    const run_vectorion_tests = b.addRunArtifact(vectorion_tests);

    // Unified repo-wide test step
    const test_step = b.step("test", "Run repo-wide embedded unit tests");
    test_step.dependOn(&run_core_tests.step);
    test_step.dependOn(&run_vectorium_tests.step);
    test_step.dependOn(&run_vectorius_tests.step);
    test_step.dependOn(&run_vectorion_tests.step);

    // Unified Benchmark Suite
    const mod_bench = b.createModule(.{
        .root_source_file = b.path("vectorium/benchmark.zig"),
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
