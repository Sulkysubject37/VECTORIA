const std = @import("std");
const core = @import("core");
const rlcs = core.rlcs;

pub const GovernanceConfig = struct {
    tau_d: f32 = 3.5, // Population drift threshold
    tau_t: f32 = 0.45, // Temporal turbulence threshold
    tau_a: f32 = 0.80, // Dual-stream agreement threshold
    epsilon: f32 = 1e-6,
};

pub const TelemetrySnapshot = struct {
    tokens_generated: usize,
    tok_per_sec: f64,
    drift_d: f32,
    stability_t: f32,
    signal: rlcs.Signal,
    kv_blocks_active: usize,
    kv_blocks_total: usize,
    prefill_latency_ms: f64,
    avg_decode_us: f64,
};

pub const GovernanceBridge = struct {
    cfg: GovernanceConfig,
    centroid: []f32,
    sigma: f32,
    prev_z: []f32,
    has_prev: bool,
    allocator: std.mem.Allocator,

    // Statistics
    total_tokens: usize = 0,
    proceed_count: usize = 0,
    defer_count: usize = 0,
    abstain_count: usize = 0,
    start_time_ns: u64 = 0,
    prefill_time_ns: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, hidden_dim: usize, cfg: GovernanceConfig) !GovernanceBridge {
        const centroid = try allocator.alloc(f32, hidden_dim);
        const prev_z = try allocator.alloc(f32, hidden_dim);
        @memset(centroid, 0.0);
        @memset(prev_z, 0.0);

        return GovernanceBridge{
            .cfg = cfg,
            .centroid = centroid,
            .sigma = 1.0,
            .prev_z = prev_z,
            .has_prev = false,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *GovernanceBridge) void {
        self.allocator.free(self.centroid);
        self.allocator.free(self.prev_z);
    }

    pub fn setCalibration(self: *GovernanceBridge, mu: []const f32, sigma: f32) void {
        std.debug.assert(mu.len == self.centroid.len);
        @memcpy(self.centroid, mu);
        self.sigma = @max(sigma, 1e-4);
    }

    /// Evaluates representation integrity for the current forward hidden state vector.
    pub fn observe(self: *GovernanceBridge, z_curr: []const f32) rlcs.Evaluation {
        std.debug.assert(z_curr.len == self.centroid.len);

        // Conservative RLCS Evaluation across Population D, Temporal T, and Agreement A
        const eval = rlcs.evaluate(
            z_curr,
            self.centroid,
            self.sigma,
            if (self.has_prev) self.prev_z else null,
            null,
            .{
                .tau_d = self.cfg.tau_d,
                .tau_t = self.cfg.tau_t,
                .tau_a = self.cfg.tau_a,
                .epsilon = self.cfg.epsilon,
            },
        );

        switch (eval.signal) {
            .proceed => self.proceed_count += 1,
            .defer_signal => self.defer_count += 1,
            .abstain => self.abstain_count += 1,
        }

        self.total_tokens += 1;
        @memcpy(self.prev_z, z_curr);
        self.has_prev = true;

        return eval;
    }

    pub fn getSnapshot(
        self: *const GovernanceBridge,
        elapsed_ns: u64,
        latest_eval: rlcs.Evaluation,
        kv_active: usize,
        kv_total: usize,
    ) TelemetrySnapshot {
        const sec = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000_000.0;
        const tok_s = if (sec > 0.0) @as(f64, @floatFromInt(self.total_tokens)) / sec else 0.0;
        const avg_dec = if (self.total_tokens > 0)
            (@as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(self.total_tokens))) / 1000.0
        else
            0.0;

        return TelemetrySnapshot{
            .tokens_generated = self.total_tokens,
            .tok_per_sec = tok_s,
            .drift_d = latest_eval.d,
            .stability_t = latest_eval.t orelse 1.0,
            .signal = latest_eval.signal,
            .kv_blocks_active = kv_active,
            .kv_blocks_total = kv_total,
            .prefill_latency_ms = @as(f64, @floatFromInt(self.prefill_time_ns)) / 1_000_000.0,
            .avg_decode_us = avg_dec,
        };
    }
};

test "vectloki.governance: observe hidden states and emit discrete RLCS signals" {
    const allocator = std.testing.allocator;
    const dim = 16;

    var bridge = try GovernanceBridge.init(allocator, dim, .{
        .tau_d = 2.0,
        .tau_t = 0.5,
    });
    defer bridge.deinit();

    var nominal_z = [_]f32{0.1} ** dim;
    const eval1 = bridge.observe(&nominal_z);
    try std.testing.expectEqual(rlcs.Signal.proceed, eval1.signal);

    // Minor progression: high temporal consistency
    var step2_z = [_]f32{0.12} ** dim;
    const eval2 = bridge.observe(&step2_z);
    try std.testing.expectEqual(rlcs.Signal.proceed, eval2.signal);
    try std.testing.expect(eval2.t.? > 0.90);

    // Sudden turbulent jump: triggers temporal inconsistency (abstain or defer)
    var turbulent_z = [_]f32{15.0} ** dim;
    const eval3 = bridge.observe(&turbulent_z);
    try std.testing.expect(eval3.signal != rlcs.Signal.proceed);
}
