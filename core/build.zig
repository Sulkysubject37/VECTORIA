const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const is_freestanding = target.result.os.tag == .freestanding;
    // Substrate
    const mod_core = b.createModule(.{
        .root_source_file = b.path("core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = !is_freestanding,
    });
    if (target.result.cpu.arch == .aarch64) {
        mod_core.addAssemblyFile(b.path("asm/gemm_tiled_8x8_neon.S"));
        mod_core.addAssemblyFile(b.path("asm/gemm_fused_epilogue_neon.S"));
        mod_core.addAssemblyFile(b.path("asm/pack_128byte_soa_neon.S"));
        mod_core.addAssemblyFile(b.path("asm/layernorm_neon.S"));
        mod_core.addAssemblyFile(b.path("asm/softmax_neon.S"));
        mod_core.addAssemblyFile(b.path("asm/attention_scores_neon.S"));
        mod_core.addAssemblyFile(b.path("asm/rlcs_sensors_neon.S"));
        mod_core.addAssemblyFile(b.path("asm/spatial_area_neon.S"));
    }

    const core_tests = b.addTest(.{
        .root_module = mod_core,
    });
    const run_core_tests = b.addRunArtifact(core_tests);
    const test_step = b.step("test", "Run embedded core substrate tests");
    test_step.dependOn(&run_core_tests.step);
}
