const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const is_freestanding = target.result.os.tag == .freestanding;
    const link_libc = !is_freestanding;

    // Substrate Module
    const mod_core = b.createModule(.{
        .root_source_file = b.path("core/core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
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
        .link_libc = link_libc,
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
        .link_libc = link_libc,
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
        .link_libc = link_libc,
    });
    mod_vectorion.addImport("core", mod_core);

    const vectorion_tests = b.addTest(.{
        .root_module = mod_vectorion,
    });
    const run_vectorion_tests = b.addRunArtifact(vectorion_tests);

    // VectLoki Module (SLM Bridge)
    const mod_vectloki = b.createModule(.{
        .root_source_file = b.path("vectloki/vectloki.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
    });
    mod_vectloki.addImport("core", mod_core);
    mod_vectloki.addImport("vectorium", mod_vectorium);

    const vectloki_tests = b.addTest(.{
        .root_module = mod_vectloki,
    });
    const run_vectloki_tests = b.addRunArtifact(vectloki_tests);

    // Static Libraries for Bare-Metal Embedded / RTOS Integration (PX4, ArduPilot, Zephyr, FreeRTOS, DO-178C)
    const lib_vectorius = b.addLibrary(.{
        .linkage = .static,
        .name = "vectorius",
        .root_module = mod_vectorius,
    });
    b.installArtifact(lib_vectorius);

    const lib_vectorion = b.addLibrary(.{
        .linkage = .static,
        .name = "vectorion",
        .root_module = mod_vectorion,
    });
    b.installArtifact(lib_vectorion);

    // Unified repo-wide test step
    const test_step = b.step("test", "Run repo-wide embedded unit tests");
    test_step.dependOn(&run_core_tests.step);
    test_step.dependOn(&run_vectorium_tests.step);
    test_step.dependOn(&run_vectorius_tests.step);
    test_step.dependOn(&run_vectorion_tests.step);
    test_step.dependOn(&run_vectloki_tests.step);

    // Compilation validation step (compiles all unit tests and modules across architectures without host execution)
    const step_check = b.step("check", "Compile all unit tests and components without executing");
    if (is_freestanding) {
        step_check.dependOn(&lib_vectorius.step);
        step_check.dependOn(&lib_vectorion.step);
    } else {
        step_check.dependOn(&core_tests.step);
        step_check.dependOn(&vectorium_tests.step);
        step_check.dependOn(&vectorius_tests.step);
        step_check.dependOn(&vectorion_tests.step);
        step_check.dependOn(&vectloki_tests.step);
    }

    // Granular component test steps
    const step_test_core = b.step("test-core", "Run Core substrate unit tests");
    step_test_core.dependOn(&run_core_tests.step);

    const step_test_vectorium = b.step("test-vectorium", "Run Vectorium (V_m) unit tests");
    step_test_vectorium.dependOn(&run_vectorium_tests.step);

    const step_test_vectorius = b.step("test-vectorius", "Run Vectorius (V_s) unit tests");
    step_test_vectorius.dependOn(&run_vectorius_tests.step);

    const step_test_vectorion = b.step("test-vectorion", "Run Vectorion (V_n) unit tests");
    step_test_vectorion.dependOn(&run_vectorion_tests.step);

    const step_test_vectloki = b.step("test-vectloki", "Run VectLoki SLM Bridge unit tests");
    step_test_vectloki.dependOn(&run_vectloki_tests.step);

    if (!is_freestanding) {
        // Vectorius Benchmark Step
        const mod_bench_vectorius = b.createModule(.{
            .root_source_file = b.path("vectorius/benchmark.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc,
        });
        mod_bench_vectorius.addImport("core", mod_core);
        mod_bench_vectorius.addImport("vectorius.zig", mod_vectorius);
        const exe_bench_vectorius = b.addExecutable(.{
            .name = "vectorius_benchmark",
            .root_module = mod_bench_vectorius,
        });
        const run_bench_vectorius = b.addRunArtifact(exe_bench_vectorius);
        const step_bench_vectorius = b.step("bench-vectorius", "Run Real-Time Robotics (V_s) Benchmark");
        step_bench_vectorius.dependOn(&run_bench_vectorius.step);

        // Vectorion Benchmark Step
        const mod_bench_vectorion = b.createModule(.{
            .root_source_file = b.path("vectorion/benchmark.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc,
        });
        mod_bench_vectorion.addImport("core", mod_core);
        mod_bench_vectorion.addImport("vectorion.zig", mod_vectorion);
        const exe_bench_vectorion = b.addExecutable(.{
            .name = "vectorion_benchmark",
            .root_module = mod_bench_vectorion,
        });
        const run_bench_vectorion = b.addRunArtifact(exe_bench_vectorion);
        const step_bench_vectorion = b.step("bench-vectorion", "Run Safety-Critical (V_n) Benchmark");
        step_bench_vectorion.dependOn(&run_bench_vectorion.step);

        // Unified Vectorium Benchmark Suite
        const mod_bench = b.createModule(.{
            .root_source_file = b.path("vectorium/benchmark.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc,
        });
        mod_bench.addImport("core", mod_core);
        if (target.result.os.tag == .macos) {
            mod_bench.linkFramework("Metal", .{});
            mod_bench.linkFramework("MetalPerformanceShaders", .{});
            mod_bench.linkFramework("Foundation", .{});
        }
        const exe_bench = b.addExecutable(.{
            .name = "vectorium_benchmark",
            .root_module = mod_bench,
        });
        const run_bench = b.addRunArtifact(exe_bench);
        const step_bench = b.step("bench", "Run Unified Vectorium Benchmark Suite");
        step_bench.dependOn(&run_bench.step);
        const step_bench_vectorium = b.step("bench-vectorium", "Run Unified Vectorium Benchmark Suite");
        step_bench_vectorium.dependOn(&run_bench.step);

        // VectCLI Executable (Interactive SLM CLI & UI)
        const mod_vectcli = b.createModule(.{
            .root_source_file = b.path("vectcli/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc,
        });
        mod_vectcli.addImport("core", mod_core);
        mod_vectcli.addImport("vectorium", mod_vectorium);
        mod_vectcli.addImport("vectloki", mod_vectloki);
        if (target.result.os.tag == .macos) {
            mod_vectcli.linkFramework("Metal", .{});
            mod_vectcli.linkFramework("MetalPerformanceShaders", .{});
            mod_vectcli.linkFramework("Foundation", .{});
        }
        const exe_vectcli = b.addExecutable(.{
            .name = "vectcli",
            .root_module = mod_vectcli,
        });
        b.installArtifact(exe_vectcli);

        step_check.dependOn(&exe_vectcli.step);

        const run_vectcli = b.addRunArtifact(exe_vectcli);
        if (b.args) |args| {
            run_vectcli.addArgs(args);
        }
        const step_vectcli = b.step("vectcli", "Run or build the VectCLI SLM interactive client");
        step_vectcli.dependOn(&run_vectcli.step);
    }
}
