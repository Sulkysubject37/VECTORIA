const std = @import("std");
const core = @import("core");
const rlcs = core.rlcs;

pub const ActuatorStatus = enum {
    Proceed,    // Nominal operation, direct torque pass-through
    Deferred,   // Torque jerk detected; slew-rate limiter applied
    Abstained,  // Redundant channel disagreement or sensor failure; safety damping engaged
};

pub const GuardConfig = struct {
    max_torque: f32 = 40.0,            // Absolute saturation limit (Nm)
    max_slew_rate: f32 = 4.0,           // Maximum allowable torque change per step (Nm/step)
    sigma_torque: f32 = 10.0,           // Nominal torque scale for normalization
    tau_t: f32 = 0.65,                  // Temporal consistency threshold (DEFER trigger)
    tau_a: f32 = 0.70,                  // Agreement threshold between redundant channels (ABSTAIN trigger)
    damping_factor: f32 = 0.1,          // Passive damping coefficient during ABSTAIN
};

pub fn ActuatorGuard(comptime Joints: usize) type {
    return struct {
        const Self = @This();

        cfg: GuardConfig,
        prev_torque: [Joints]f32,
        is_initialized: bool,

        pub fn init(cfg: GuardConfig) Self {
            return Self{
                .cfg = cfg,
                .prev_torque = [_]f32{0.0} ** Joints,
                .is_initialized = false,
            };
        }

        pub fn reset(self: *Self) void {
            @memset(&self.prev_torque, 0.0);
            self.is_initialized = false;
        }

        /// Evaluates torque command vector, enforcing Temporal Consistency and Slew-Rate limiting.
        pub fn filterCommand(
            self: *Self,
            command: *const [Joints]f32,
            shadow_command: ?*const [Joints]f32,
            filtered_output: *[Joints]f32,
        ) ActuatorStatus {
            if (!self.is_initialized) {
                // Initial control step initialization
                for (0..Joints) |j| {
                    filtered_output[j] = std.math.clamp(command[j], -self.cfg.max_torque, self.cfg.max_torque);
                }
                @memcpy(&self.prev_torque, filtered_output);
                self.is_initialized = true;
                return .Proceed;
            }

            // 1. Redundant Channel Consensus (Agreement Sensor A_i)
            if (shadow_command) |sc| {
                const a = rlcs.computeAgreementA(command, sc, 1e-8);
                if (a < self.cfg.tau_a) {
                    // Contradiction between redundant channels: engage passive damping
                    for (0..Joints) |j| {
                        filtered_output[j] = self.prev_torque[j] * self.cfg.damping_factor;
                    }
                    @memcpy(&self.prev_torque, filtered_output);
                    return .Abstained;
                }
            }

            // 2. Temporal Consistency Evaluation (T_i)
            var delta_sq: f32 = 0.0;
            for (0..Joints) |j| {
                const diff = command[j] - self.prev_torque[j];
                delta_sq += diff * diff;
            }
            const delta_norm = @sqrt(delta_sq);
            const t_val = @exp(-delta_norm / self.cfg.sigma_torque);

            // 3. Actuator Protection Arbitration
            if (t_val < self.cfg.tau_t or delta_norm > self.cfg.max_slew_rate) {
                // High rate of change detected: apply proportional slew-rate limiting
                const scale = if (delta_norm > 0.0) @min(1.0, self.cfg.max_slew_rate / delta_norm) else 1.0;
                for (0..Joints) |j| {
                    const clamped_delta = (command[j] - self.prev_torque[j]) * scale;
                    filtered_output[j] = std.math.clamp(
                        self.prev_torque[j] + clamped_delta,
                        -self.cfg.max_torque,
                        self.cfg.max_torque,
                    );
                }
                @memcpy(&self.prev_torque, filtered_output);
                return .Deferred;
            }

            // Nominal command within dynamic and physical envelopes
            for (0..Joints) |j| {
                filtered_output[j] = std.math.clamp(command[j], -self.cfg.max_torque, self.cfg.max_torque);
            }
            @memcpy(&self.prev_torque, filtered_output);
            return .Proceed;
        }
    };
}

test "vectorius.actuator_guard: temporal smoothing, rate limiting, and agreement gating" {
    const Joints = 6;
    var guard = ActuatorGuard(Joints).init(.{
        .max_torque = 50.0,
        .max_slew_rate = 5.0,
        .tau_t = 0.65,
        .tau_a = 0.70,
    });

    var cmd: [Joints]f32 = [_]f32{ 10.0, -10.0, 5.0, -5.0, 2.0, -2.0 };
    var out: [Joints]f32 = undefined;

    // Step 1: Initialization
    const status1 = guard.filterCommand(&cmd, null, &out);
    try std.testing.expectEqual(ActuatorStatus.Proceed, status1);
    for (0..Joints) |j| {
        try std.testing.expectEqual(cmd[j], out[j]);
    }

    // Step 2: Smooth nominal change -> PROCEED
    var cmd_smooth: [Joints]f32 = [_]f32{ 10.5, -10.5, 5.2, -5.2, 2.1, -2.1 };
    const status2 = guard.filterCommand(&cmd_smooth, null, &out);
    try std.testing.expectEqual(ActuatorStatus.Proceed, status2);

    // Step 3: Massive discontinuous torque jerk (step jump from 10 to 45) -> DEFERRED + SLEW RATE LIMITED
    var cmd_jerk: [Joints]f32 = [_]f32{ 45.0, -10.5, 5.2, -5.2, 2.1, -2.1 };
    const status3 = guard.filterCommand(&cmd_jerk, null, &out);
    try std.testing.expectEqual(ActuatorStatus.Deferred, status3);
    // Delta must not exceed max_slew_rate
    const actual_delta = out[0] - cmd_smooth[0];
    try std.testing.expect(actual_delta <= 5.01);

    // Step 4: Redundant channel conflict -> ABSTAINED (damping mode)
    var cmd_primary: [Joints]f32 = [_]f32{ 15.0, 15.0, 15.0, 15.0, 15.0, 15.0 };
    var cmd_contradicting: [Joints]f32 = [_]f32{ -15.0, -15.0, -15.0, -15.0, -15.0, -15.0 };
    const status4 = guard.filterCommand(&cmd_primary, &cmd_contradicting, &out);
    try std.testing.expectEqual(ActuatorStatus.Abstained, status4);
    // Verified torque decay toward zero
    for (out) |v| {
        try std.testing.expect(@abs(v) < 5.0);
    }
}
