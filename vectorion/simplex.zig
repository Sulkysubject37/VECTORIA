const std = @import("std");
const core = @import("core");
const rlcs = core.rlcs;
const integrity = @import("integrity.zig");
const wcet = @import("wcet.zig");

pub const SimplexTripReason = enum {
    None,
    OODAnomaly,
    TemporalJerk,
    ChannelDisagreement,
    NumericalCorruption,
};

pub const FailSafeTier = enum {
    Tier0Nominal,
    Tier1SoftRecovery,
    Tier2HardEmergency,
};

pub const SimplexConfig = struct {
    tau_d: f32 = 3.0,
    tau_t: f32 = 0.65,
    tau_a: f32 = 0.70,
    sigma_d: f32 = 1.0,
    sigma_t: f32 = 5.0,
    max_output_limit: f32 = 100.0,
    noise_adaptation_gain: f32 = 0.1,
};

pub const SimplexStatus = struct {
    is_tripped: bool,
    tier: FailSafeTier,
    reason: SimplexTripReason,
    d_score: f32,
    t_score: f32,
    a_score: f32,
    total_trips: usize,
};

pub fn SimplexController(comptime Dim: usize) type {
    return struct {
        const Self = @This();

        cfg: SimplexConfig,
        prev_output: [Dim]f32,
        baseline_gains: [Dim]f32,
        mean_vector: [Dim]f32,
        is_initialized: bool,
        is_tripped: bool,
        last_reason: SimplexTripReason,
        total_trips: usize,

        pub fn init(
            cfg: SimplexConfig,
            baseline_gains: *const [Dim]f32,
            mean_vector: *const [Dim]f32,
        ) Self {
            return Self{
                .cfg = cfg,
                .prev_output = [_]f32{0.0} ** Dim,
                .baseline_gains = baseline_gains.*,
                .mean_vector = mean_vector.*,
                .is_initialized = false,
                .is_tripped = false,
                .last_reason = .None,
                .total_trips = 0,
            };
        }

        pub fn reset(self: *Self) void {
            @memset(&self.prev_output, 0.0);
            self.is_initialized = false;
            self.is_tripped = false;
            self.last_reason = .None;
            self.total_trips = 0;
        }

        pub fn computeBaseline(
            self: *const Self,
            state: *const [Dim]f32,
            baseline_out: *[Dim]f32,
        ) void {
            for (0..Dim) |i| {
                const cmd = -self.baseline_gains[i] * state[i];
                baseline_out[i] = wcet.branchlessClamp(cmd, -self.cfg.max_output_limit, self.cfg.max_output_limit);
            }
        }

        pub fn evaluateStep(
            self: *Self,
            state: *const [Dim]f32,
            primary_cmd: *const [Dim]f32,
            shadow_cmd: ?*const [Dim]f32,
            final_cmd: *[Dim]f32,
        ) SimplexStatus {
            // 1. Numerical Sanity Check
            if (!integrity.isFiniteSlice(primary_cmd) or !integrity.isFiniteSlice(state)) {
                self.is_tripped = true;
                self.last_reason = .NumericalCorruption;
                self.total_trips += 1;
                self.computeBaseline(state, final_cmd);
                @memcpy(&self.prev_output, final_cmd);
                return self.getStatus(.Tier2HardEmergency, 0.0, 0.0, 0.0);
            }

            // 2. Population Sensor D_i (Multi-Tier Hierarchical Fallback)
            const d = rlcs.computePopulationD(primary_cmd, &self.mean_vector, self.cfg.sigma_d, 1e-8);
            const soft_threshold = self.cfg.tau_d;
            const hard_threshold = self.cfg.tau_d * 1.5;

            if (d > hard_threshold) {
                // Tier 2: Hard emergency full baseline transfer
                self.is_tripped = true;
                self.last_reason = .OODAnomaly;
                self.total_trips += 1;
                self.computeBaseline(state, final_cmd);
                @memcpy(&self.prev_output, final_cmd);
                return self.getStatus(.Tier2HardEmergency, d, 1.0, 1.0);
            } else if (d > soft_threshold) {
                // Tier 1: Soft recovery blended fallback (50% nominal + 50% baseline)
                self.is_tripped = true;
                self.last_reason = .OODAnomaly;
                self.total_trips += 1;
                var base_out: [Dim]f32 = undefined;
                self.computeBaseline(state, &base_out);
                for (0..Dim) |i| {
                    final_cmd[i] = 0.5 * primary_cmd[i] + 0.5 * base_out[i];
                }
                @memcpy(&self.prev_output, final_cmd);
                return self.getStatus(.Tier1SoftRecovery, d, 1.0, 1.0);
            }

            // 3. Agreement Sensor A_i
            var a: f32 = 1.0;
            if (shadow_cmd) |sc| {
                if (!integrity.isFiniteSlice(sc)) {
                    self.is_tripped = true;
                    self.last_reason = .NumericalCorruption;
                    self.total_trips += 1;
                    self.computeBaseline(state, final_cmd);
                    @memcpy(&self.prev_output, final_cmd);
                    return self.getStatus(.Tier2HardEmergency, d, 1.0, 0.0);
                }
                a = rlcs.computeAgreementA(primary_cmd, sc, 1e-8);
                if (a < self.cfg.tau_a) {
                    self.is_tripped = true;
                    self.last_reason = .ChannelDisagreement;
                    self.total_trips += 1;
                    self.computeBaseline(state, final_cmd);
                    @memcpy(&self.prev_output, final_cmd);
                    return self.getStatus(.Tier2HardEmergency, d, 1.0, a);
                }
            }

            // 4. Temporal Sensor T_i
            var t: f32 = 1.0;
            if (self.is_initialized) {
                t = rlcs.computeTemporalT(primary_cmd, &self.prev_output);
                if (t < self.cfg.tau_t) {
                    self.is_tripped = true;
                    self.last_reason = .TemporalJerk;
                    self.total_trips += 1;
                    self.computeBaseline(state, final_cmd);
                    @memcpy(&self.prev_output, final_cmd);
                    return self.getStatus(.Tier2HardEmergency, d, t, a);
                }
            }

            // Nominal execution (Tier 0)
            for (0..Dim) |i| {
                final_cmd[i] = wcet.branchlessClamp(primary_cmd[i], -self.cfg.max_output_limit, self.cfg.max_output_limit);
            }
            @memcpy(&self.prev_output, final_cmd);
            self.is_initialized = true;
            self.is_tripped = false;
            self.last_reason = .None;

            return self.getStatus(.Tier0Nominal, d, t, a);
        }

        fn getStatus(self: *const Self, tier: FailSafeTier, d: f32, t: f32, a: f32) SimplexStatus {
            return SimplexStatus{
                .is_tripped = self.is_tripped,
                .tier = tier,
                .reason = self.last_reason,
                .d_score = d,
                .t_score = t,
                .a_score = a,
                .total_trips = self.total_trips,
            };
        }
    };
}

test "vectorion.simplex: dual-channel execution, anomaly detection, and deterministic fail-safe tripping" {
    const Dim = 4;
    const gains = [_]f32{ 2.0, 2.0, 2.0, 2.0 };
    const mean = [_]f32{ 0.0, 0.0, 0.0, 0.0 };

    var simplex = SimplexController(Dim).init(
        .{ .tau_d = 3.0, .tau_t = 0.50, .tau_a = 0.70, .sigma_d = 1.0, .sigma_t = 5.0, .max_output_limit = 50.0 },
        &gains,
        &mean,
    );

    var state = [_]f32{ 1.0, 2.0, -1.0, 0.5 };
    var primary = [_]f32{ 0.2, 0.3, -0.1, 0.05 };
    var final_cmd: [Dim]f32 = undefined;

    // Step 1: Nominal
    const status1 = simplex.evaluateStep(&state, &primary, null, &final_cmd);
    try std.testing.expect(!status1.is_tripped);
    try std.testing.expectEqual(SimplexTripReason.None, status1.reason);
    try std.testing.expectEqual(primary[0], final_cmd[0]);

    // Step 2: Out of Distribution Anomaly (D > 4.5 -> Tier 2 Hard Emergency)
    var ood_primary = [_]f32{ 10.0, 10.0, 10.0, 10.0 };
    const status2 = simplex.evaluateStep(&state, &ood_primary, null, &final_cmd);
    try std.testing.expect(status2.is_tripped);
    try std.testing.expectEqual(FailSafeTier.Tier2HardEmergency, status2.tier);
    try std.testing.expectEqual(SimplexTripReason.OODAnomaly, status2.reason);
    // Baseline controller output: -gains[i] * state[i]
    try std.testing.expectEqual(-2.0 * state[0], final_cmd[0]);
    try std.testing.expectEqual(-2.0 * state[1], final_cmd[1]);

    // Step 2b: Mild Anomaly (3.0 < D < 4.5 -> Tier 1 Soft Recovery Blended Fallback)
    simplex.reset();
    var mild_primary = [_]f32{ 1.7, 1.7, 1.7, 1.7 }; // norm ~ 3.4
    const status2b = simplex.evaluateStep(&state, &mild_primary, null, &final_cmd);
    try std.testing.expect(status2b.is_tripped);
    try std.testing.expectEqual(FailSafeTier.Tier1SoftRecovery, status2b.tier);
    try std.testing.expectEqual(SimplexTripReason.OODAnomaly, status2b.reason);
    // 0.5 * primary[0] + 0.5 * (-gains[0] * state[0]) = 0.5 * 1.7 + 0.5 * (-2.0) = 0.85 - 1.0 = -0.15
    try std.testing.expect(@abs(final_cmd[0] - (-0.15)) < 1e-4);

    // Step 3: Redundant Channel Contradiction (A < 0.70)
    simplex.reset();
    var primary_nominal = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var shadow_contradict = [_]f32{ -1.0, -1.0, -1.0, -1.0 };
    const status3 = simplex.evaluateStep(&state, &primary_nominal, &shadow_contradict, &final_cmd);
    try std.testing.expect(status3.is_tripped);
    try std.testing.expectEqual(SimplexTripReason.ChannelDisagreement, status3.reason);
    try std.testing.expectEqual(-2.0 * state[0], final_cmd[0]);

    // Step 4: NaN Injection Trap
    var nan_primary = [_]f32{ 1.0, std.math.nan(f32), 0.0, 0.0 };
    const status4 = simplex.evaluateStep(&state, &nan_primary, null, &final_cmd);
    try std.testing.expect(status4.is_tripped);
    try std.testing.expectEqual(SimplexTripReason.NumericalCorruption, status4.reason);
}
