const std = @import("std");

pub const PowerMode = enum(u8) {
    efficiency = 0, // Cool & battery-saving: paced execution, low core count
    balanced = 1, // Balanced: moderate pacing, optimal mobile thermal steady-state
    performance = 2, // Maximum burst speed: uncapped execution
};

pub const ThermalConfig = struct {
    mode: PowerMode = .balanced,
    max_memory_mb: usize = 512, // Strict RAM safety ceiling for edge phones
    max_threads: usize = 4,
    inter_token_pacing_us: u32 = 2500, // 2.5 ms throttle per step in balanced mode
};

pub const ThermalGovernor = struct {
    cfg: ThermalConfig,
    consecutive_steps: usize = 0,
    total_sleep_us: u64 = 0,

    pub fn init(cfg: ThermalConfig) ThermalGovernor {
        var adjusted_cfg = cfg;
        switch (cfg.mode) {
            .efficiency => {
                adjusted_cfg.max_threads = @min(cfg.max_threads, 2);
                adjusted_cfg.inter_token_pacing_us = 12000; // 12 ms pacing to allow thermal dissipation
            },
            .balanced => {
                adjusted_cfg.max_threads = @min(cfg.max_threads, 4);
                adjusted_cfg.inter_token_pacing_us = 2500; // 2.5 ms pacing
            },
            .performance => {
                adjusted_cfg.inter_token_pacing_us = 0; // Uncapped burst
            },
        }

        return .{
            .cfg = adjusted_cfg,
        };
    }

    /// Verifies that requested memory bytes are strictly within the smartphone RAM safety budget.
    pub fn verifyMemoryBudget(self: ThermalGovernor, requested_bytes: usize) error{MemoryLimitExceeded}!void {
        const ceiling_bytes = self.cfg.max_memory_mb * 1024 * 1024;
        if (requested_bytes > ceiling_bytes) {
            return error.MemoryLimitExceeded;
        }
    }

    const builtin = @import("builtin");
    extern "c" fn usleep(usec: c_uint) c_int;

    /// Enforces inter-token pacing to prevent CPU thermal throttling on passive smartphone chassis.
    pub fn pace(self: *ThermalGovernor) void {
        self.consecutive_steps += 1;
        if (self.cfg.inter_token_pacing_us == 0) return;

        const delay_us = self.cfg.inter_token_pacing_us;
        self.total_sleep_us += delay_us;

        if (builtin.os.tag != .freestanding) {
            _ = usleep(@as(c_uint, @intCast(delay_us)));
        }
    }

    pub fn reset(self: *ThermalGovernor) void {
        self.consecutive_steps = 0;
        self.total_sleep_us = 0;
    }
};

test "vectloki.thermal: power mode profiles and memory budget validation" {
    // 1. Efficiency mode limits threads and enforces pacing
    var gov_eff = ThermalGovernor.init(.{ .mode = .efficiency, .max_memory_mb = 256 });
    try std.testing.expect(gov_eff.cfg.max_threads <= 2);
    try std.testing.expect(gov_eff.cfg.inter_token_pacing_us >= 10000);

    // 2. Budget verification
    try gov_eff.verifyMemoryBudget(100 * 1024 * 1024); // 100 MB is fine
    const oom_res = gov_eff.verifyMemoryBudget(300 * 1024 * 1024); // 300 MB > 256 MB
    try std.testing.expectError(error.MemoryLimitExceeded, oom_res);

    // 3. Performance mode uncapped
    const gov_perf = ThermalGovernor.init(.{ .mode = .performance });
    try std.testing.expectEqual(@as(u32, 0), gov_perf.cfg.inter_token_pacing_us);
}
