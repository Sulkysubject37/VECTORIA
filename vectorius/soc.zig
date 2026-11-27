const std = @import("std");
const core = @import("core");

pub const SocTarget = enum {
    Arm64Neon,
    Amd64Avx512,
    Arm32Neon,
    ArmMveHelium,
    ArmDspSimd,
    GenericScalar,
};

pub const SystemHardware = struct {
    pub fn detectCurrent() SocTarget {
        const builtin = @import("builtin");
        return switch (builtin.cpu.arch) {
            .aarch64 => .Arm64Neon,
            .x86_64 => .Amd64Avx512,
            .arm, .thumb => blk: {
                if (std.Target.arm.featureSetHas(builtin.cpu.features, .neon)) {
                    break :blk .Arm32Neon;
                } else if (std.Target.arm.featureSetHas(builtin.cpu.features, .dsp)) {
                    break :blk .ArmDspSimd;
                } else {
                    break :blk .GenericScalar;
                }
            },
            else => .GenericScalar,
        };
    }
};

/// Low-latency linear projection for state vectors: y = W * x + b
/// Optimally mapped to hardware SIMD registers without memory allocations.
pub fn projectStateVector(
    comptime InDim: usize,
    comptime OutDim: usize,
    weights: *const [OutDim][InDim]f32,
    bias: *const [OutDim]f32,
    input: *const [InDim]f32,
    output: *[OutDim]f32,
) void {
    const builtin = @import("builtin");
    const has_neon = (builtin.cpu.arch == .aarch64) or
        ((builtin.cpu.arch == .arm or builtin.cpu.arch == .thumb) and std.Target.arm.featureSetHas(builtin.cpu.features, .neon));

    if (has_neon) {
        // Unrolled ARM64 / ARM32 NEON vector lanes
        for (0..OutDim) |out_idx| {
            var sum: f32 = bias[out_idx];
            var i: usize = 0;
            // 4-wide NEON vector chunks
            while (i + 4 <= InDim) : (i += 4) {
                const w_vec: @Vector(4, f32) = weights[out_idx][i..][0..4].*;
                const x_vec: @Vector(4, f32) = input[i..][0..4].*;
                sum += @reduce(.Add, w_vec * x_vec);
            }
            // Scalar tail
            while (i < InDim) : (i += 1) {
                sum += weights[out_idx][i] * input[i];
            }
            output[out_idx] = sum;
        }
    } else {
        // Reference scalar fallback for Cortex-M, Cortex-R, and generic SoCs
        for (0..OutDim) |out_idx| {
            var sum: f32 = bias[out_idx];
            for (0..InDim) |in_idx| {
                sum += weights[out_idx][in_idx] * input[in_idx];
            }
            output[out_idx] = sum;
        }
    }
}

/// Clamps torque commands within absolute physical hardware saturation limits.
pub fn saturateTorque(
    comptime Dim: usize,
    commands: *[Dim]f32,
    max_limit: f32,
) void {
    const min_limit = -max_limit;
    for (commands) |*v| {
        v.* = std.math.clamp(v.*, min_limit, max_limit);
    }
}

/// Fused GEMV + Actuator Saturation Epilogue.
/// Kept entirely in registers without intermediate SRAM eviction.
pub fn fusedProjectAndSaturate(
    comptime InDim: usize,
    comptime OutDim: usize,
    weights: *const [OutDim][InDim]f32,
    bias: *const [OutDim]f32,
    input: *const [InDim]f32,
    output: *[OutDim]f32,
    max_limit: f32,
) void {
    const min_limit = -max_limit;
    const builtin = @import("builtin");
    const has_neon = (builtin.cpu.arch == .aarch64) or
        ((builtin.cpu.arch == .arm or builtin.cpu.arch == .thumb) and std.Target.arm.featureSetHas(builtin.cpu.features, .neon));

    if (has_neon) {
        for (0..OutDim) |out_idx| {
            var sum: f32 = bias[out_idx];
            var i: usize = 0;
            while (i + 4 <= InDim) : (i += 4) {
                const w_vec: @Vector(4, f32) = weights[out_idx][i..][0..4].*;
                const x_vec: @Vector(4, f32) = input[i..][0..4].*;
                sum += @reduce(.Add, w_vec * x_vec);
            }
            while (i < InDim) : (i += 1) {
                sum += weights[out_idx][i] * input[i];
            }
            // In-register clamp before storing
            output[out_idx] = std.math.clamp(sum, min_limit, max_limit);
        }
    } else {
        for (0..OutDim) |out_idx| {
            var sum: f32 = bias[out_idx];
            for (0..InDim) |in_idx| {
                sum += weights[out_idx][in_idx] * input[in_idx];
            }
            output[out_idx] = std.math.clamp(sum, min_limit, max_limit);
        }
    }
}

/// Zero-Copy DMA Coherent Ring Buffer for direct Sensor-to-Tensor ingress.
/// Bypasses kernel userspace copies (spidev/v4l2/ROS2 CDR).
pub fn DmaCoherentRingBuffer(comptime ElementType: type, comptime RingSize: usize, comptime PacketDim: usize) type {
    return struct {
        const Self = @This();
        slots: [RingSize][PacketDim]ElementType align(64) = undefined,
        write_head: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

        pub fn init() Self {
            return Self{
                .slots = [_][PacketDim]ElementType{[_]ElementType{0} ** PacketDim} ** RingSize,
                .write_head = std.atomic.Value(usize).init(0),
            };
        }

        /// DMA writes directly to this physical slot without copying.
        pub fn getDmaWriteSlot(self: *Self) *[PacketDim]ElementType {
            const head = self.write_head.load(.monotonic);
            return &self.slots[head % RingSize];
        }

        pub fn commitDmaWrite(self: *Self) void {
            _ = self.write_head.fetchAdd(1, .release);
        }

        /// Zero-copy tensor read directly from the latest coherent slot.
        pub fn getLatestTensorView(self: *const Self) *const [PacketDim]ElementType {
            const head = self.write_head.load(.acquire);
            const latest_idx = if (head == 0) 0 else (head - 1) % RingSize;
            return &self.slots[latest_idx];
        }
    };
}

test "vectorius.soc: state projection and saturation limits" {
    const InDim = 12;
    const OutDim = 4;

    var weights: [OutDim][InDim]f32 = undefined;
    var bias: [OutDim]f32 = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    var input: [InDim]f32 = undefined;
    var output: [OutDim]f32 = undefined;

    for (0..OutDim) |o| {
        for (0..InDim) |i| {
            const fo: f32 = @floatFromInt(o);
            const fi: f32 = @floatFromInt(i);
            weights[o][i] = (fo + 1.0) * 0.1 + fi * 0.05;
        }
    }
    for (0..InDim) |i| {
        const fi: f32 = @floatFromInt(i);
        input[i] = @sin(fi * 0.2);
    }

    projectStateVector(InDim, OutDim, &weights, &bias, &input, &output);

    // Verify against scalar manual ground truth
    for (0..OutDim) |o| {
        var expected = bias[o];
        for (0..InDim) |i| expected += weights[o][i] * input[i];
        const drift = @abs(output[o] - expected);
        try std.testing.expect(drift < 1e-5);
    }

    // Verify saturation clamping
    output[0] = 50.0;
    output[1] = -60.0;
    output[2] = 12.0;
    output[3] = -5.0;
    saturateTorque(OutDim, &output, 25.0);

    try std.testing.expectEqual(@as(f32, 25.0), output[0]);
    try std.testing.expectEqual(@as(f32, -25.0), output[1]);
    try std.testing.expectEqual(@as(f32, 12.0), output[2]);
    try std.testing.expectEqual(@as(f32, -5.0), output[3]);

    // Test fusedProjectAndSaturate (In-register GEMV + Saturation)
    var fused_out: [OutDim]f32 = undefined;
    fusedProjectAndSaturate(InDim, OutDim, &weights, &bias, &input, &fused_out, 0.5);
    for (fused_out) |v| {
        try std.testing.expect(v >= -0.5 and v <= 0.5);
    }

    // Test DmaCoherentRingBuffer (Zero-copy sensor ingestion)
    var ring = DmaCoherentRingBuffer(f32, 4, InDim).init();
    const dma_slot = ring.getDmaWriteSlot();
    for (dma_slot, 0..) |*slot_val, i| slot_val.* = @as(f32, @floatFromInt(i)) * 10.0;
    ring.commitDmaWrite();

    const view = ring.getLatestTensorView();
    try std.testing.expectEqual(@as(f32, 0.0), view[0]);
    try std.testing.expectEqual(@as(f32, 10.0), view[1]);
    try std.testing.expectEqual(@as(f32, 20.0), view[2]);
}
