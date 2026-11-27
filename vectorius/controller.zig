const std = @import("std");
const core = @import("core");
const soc = @import("soc.zig");

pub fn RobotPolicy(comptime StateDim: usize, comptime HiddenDim: usize, comptime ActionDim: usize) type {
    return struct {
        const Self = @This();

        w1: [HiddenDim][StateDim]f32,
        b1: [HiddenDim]f32,
        w2: [HiddenDim][HiddenDim]f32,
        b2: [HiddenDim]f32,
        w_out: [ActionDim][HiddenDim]f32,
        b_out: [ActionDim]f32,

        // Working activation registers (statically allocated, zero-heap steady state)
        h1: [HiddenDim]f32,
        h2: [HiddenDim]f32,

        pub fn init(seed: u64) Self {
            var policy: Self = undefined;
            var prng = std.Random.DefaultPrng.init(seed);
            const rand = prng.random();

            for (&policy.w1) |*row| {
                for (row) |*v| v.* = (rand.float(f32) - 0.5) * 0.1;
            }
            for (&policy.b1) |*v| v.* = (rand.float(f32) - 0.5) * 0.05;

            for (&policy.w2) |*row| {
                for (row) |*v| v.* = (rand.float(f32) - 0.5) * 0.1;
            }
            for (&policy.b2) |*v| v.* = (rand.float(f32) - 0.5) * 0.05;

            for (&policy.w_out) |*row| {
                for (row) |*v| v.* = (rand.float(f32) - 0.5) * 0.1;
            }
            for (&policy.b_out) |*v| v.* = (rand.float(f32) - 0.5) * 0.05;

            @memset(&policy.h1, 0.0);
            @memset(&policy.h2, 0.0);

            return policy;
        }

        inline fn gelu(x: f32) f32 {
            // High-precision polynomial approximation of Gaussian Error Linear Unit
            const sqrt_2_over_pi: f32 = 0.7978845608;
            const c: f32 = 0.044715;
            const inner = sqrt_2_over_pi * (x + c * x * x * x);
            return 0.5 * x * (1.0 + std.math.tanh(inner));
        }

        /// Zero-allocation forward evaluation of robotics policy network.
        pub fn forward(
            self: *Self,
            state: *const [StateDim]f32,
            action: *[ActionDim]f32,
        ) void {
            // Layer 1: h1 = GELU(W1 * state + b1)
            soc.projectStateVector(StateDim, HiddenDim, &self.w1, &self.b1, state, &self.h1);
            for (&self.h1) |*val| {
                val.* = gelu(val.*);
            }

            // Layer 2: h2 = GELU(W2 * h1 + b2)
            soc.projectStateVector(HiddenDim, HiddenDim, &self.w2, &self.b2, &self.h1, &self.h2);
            for (&self.h2) |*val| {
                val.* = gelu(val.*);
            }

            // Output Layer: action = W_out * h2 + b_out
            soc.projectStateVector(HiddenDim, ActionDim, &self.w_out, &self.b_out, &self.h2, action);
        }
    };
}

test "vectorius.controller: zero-allocation neural policy forward evaluation" {
    const StateDim = 48;   // 12-DoF quadruped observation vector
    const HiddenDim = 64;  // Real-time hidden dimension
    const ActionDim = 12;  // 12 joint torque targets

    var policy = RobotPolicy(StateDim, HiddenDim, ActionDim).init(42);

    var state: [StateDim]f32 = undefined;
    for (0..StateDim) |i| {
        const fi: f32 = @floatFromInt(i);
        state[i] = @cos(fi * 0.15);
    }

    var action1: [ActionDim]f32 = undefined;
    var action2: [ActionDim]f32 = undefined;

    policy.forward(&state, &action1);
    policy.forward(&state, &action2);

    // Verify 100% bitwise determinism between repeated forward passes
    for (0..ActionDim) |i| {
        try std.testing.expectEqual(action1[i], action2[i]);
    }
}
