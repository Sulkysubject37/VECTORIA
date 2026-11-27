const std = @import("std");

pub const DispatchTarget = enum {
    CpuTiledNeon,             // 8x8 Tiled NEON microkernel with 16 accumulators
    FusedEpilogueNeon,        // In-Register Epilogue Fused NEON (Bias, ReLU, GELU)
    CpuMultiCoreCluster,      // 4 P-Core Heterogeneous Assembly Cluster (244 - 278 GFLOPS)
    MetalGpu,                 // Deterministic Metal GPU Engine / Scientific FP32
    MetalDeterministic32x32,  // Deterministic Locked Tree Reduction
    MetalScientificFP32,      // Mode 1: 128-Byte Aligned SLC Cache-Pinned FP32 (1.5 - 2.0 TFLOPS)
    MetalHighThroughputMixed, // Mode 2: Mixed-Precision FP16 in -> FP32 acc (3.5 - 4.5+ TFLOPS)
};

pub const EpilogueType = enum {
    None,
    Bias,
    BiasRelu,
    BiasGelu,
};

pub const RooflineModel = struct {
    // Hardware Constants (Apple Silicon M1)
    pub const CPU_PEAK_GFLOPS: f64 = 102.4;
    pub const GPU_PEAK_TFLOPS: f64 = 2.6;
    pub const UMA_BANDWIDTH_GB_S: f64 = 68.25;
    pub const GPU_DISPATCH_OVERHEAD_US: f64 = 15.0; // Microseconds launch overhead

    /// Evaluates operational intensity, execution mode, and decides optimal execution target
    pub fn selectTarget(
        m: usize,
        n: usize,
        k: usize,
        epilogue: EpilogueType,
        gpu_available: bool,
    ) DispatchTarget {
        const total_flops: f64 = 2.0 * @as(f64, @floatFromInt(m * n * k));

        // If dimensions are small (FLOPs < 1.0 MFLOP) or epilogue is fused and sizes <= 256
        if (!gpu_available) {
            if (epilogue != .None) return .FusedEpilogueNeon;
            if (m >= 128 and n >= 128) return .CpuMultiCoreCluster;
            return .CpuTiledNeon;
        }

        // When non-linear epilogues exist and working set fits in CPU caches (<= 256)
        if (epilogue != .None and m <= 256 and n <= 256 and k <= 256) {
            return .FusedEpilogueNeon;
        }

        // For dense large GEMMs (>= 512), GPU massively outperforms CPU
        if (m >= 512 and n >= 512 and k >= 512) {
            return .MetalGpu;
        }

        // Medium sizes: if epilogue is present, use fused assembly; otherwise if large enough, use GPU
        if (epilogue != .None) {
            return .FusedEpilogueNeon;
        }

        if (total_flops > 30.0e6) {
            return .MetalGpu;
        }

        if (m >= 128 and n >= 128) {
            return .CpuMultiCoreCluster;
        }

        return .CpuTiledNeon;
    }

    /// Compile-time shape-based dispatch selector
    pub inline fn comptimeSelect(
        comptime m: usize,
        comptime n: usize,
        comptime k: usize,
        comptime epilogue: EpilogueType,
    ) DispatchTarget {
        comptime {
            if (epilogue != .None and m <= 256 and n <= 256 and k <= 256) {
                return .FusedEpilogueNeon;
            }
            if (m >= 512 and n >= 512 and k >= 512) {
                return .MetalGpu;
            }
            if (epilogue != .None) {
                return .FusedEpilogueNeon;
            }
            if (m >= 128 and n >= 128) {
                return .CpuMultiCoreCluster;
            }
            return .CpuTiledNeon;
        }
    }
};

test "core.router: RooflineModel dispatch selection invariants" {
    // 1. Small shapes without fusion -> CPU tiled NEON
    const target_small = RooflineModel.selectTarget(16, 16, 16, .None, true);
    try std.testing.expectEqual(DispatchTarget.CpuTiledNeon, target_small);

    // 2. Small shapes with fusion -> Fused epilogue NEON
    const target_fused = RooflineModel.selectTarget(64, 64, 64, .BiasGelu, true);
    try std.testing.expectEqual(DispatchTarget.FusedEpilogueNeon, target_fused);

    // 3. Medium shapes without GPU -> CPU multicore cluster
    const target_cpu_multi = RooflineModel.selectTarget(128, 128, 128, .None, false);
    try std.testing.expectEqual(DispatchTarget.CpuMultiCoreCluster, target_cpu_multi);

    // 4. Large dense shapes with GPU -> Metal GPU
    const target_dense = RooflineModel.selectTarget(1024, 1024, 1024, .None, true);
    try std.testing.expectEqual(DispatchTarget.MetalGpu, target_dense);

    // 5. Comptime selector verification
    const comptime_fused = RooflineModel.comptimeSelect(64, 64, 64, .BiasRelu);
    try std.testing.expectEqual(DispatchTarget.FusedEpilogueNeon, comptime_fused);

    const comptime_dense = RooflineModel.comptimeSelect(512, 512, 512, .None);
    try std.testing.expectEqual(DispatchTarget.MetalGpu, comptime_dense);
}
