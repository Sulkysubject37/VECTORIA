const std = @import("std");

pub const IntegrityStatus = enum {
    Valid,
    NaNOrInfDetected,
    ComplementMismatch,
    WatchdogExpired,
};

pub fn isFiniteSlice(slice: []const f32) bool {
    for (slice) |val| {
        if (std.math.isNan(val) or std.math.isInf(val)) {
            return false;
        }
    }
    return true;
}

pub fn verifyDualRail(value: u32, inverted: u32) bool {
    return (value ^ inverted) == 0xFFFFFFFF;
}

pub const WatchdogTimer = struct {
    heartbeat_seq: u32 = 0,
    max_allowed_delta: u32,
    last_reported_seq: u32 = 0,

    pub fn init(max_delta: u32) WatchdogTimer {
        return WatchdogTimer{
            .heartbeat_seq = 0,
            .max_allowed_delta = max_delta,
            .last_reported_seq = 0,
        };
    }

    pub fn step(self: *WatchdogTimer) void {
        self.heartbeat_seq +%= 1;
    }

    pub fn kick(self: *WatchdogTimer, expected_next: u32) bool {
        const delta = expected_next -% self.last_reported_seq;
        if (delta == 0 or delta > self.max_allowed_delta) {
            return false;
        }
        self.last_reported_seq = expected_next;
        return true;
    }
};

test "vectorion.integrity: NaN/Inf detection, dual-rail validation, and watchdog" {
    var valid_data = [_]f32{ 1.0, 2.0, -3.5, 0.0, 42.125 };
    try std.testing.expect(isFiniteSlice(&valid_data));

    valid_data[2] = std.math.nan(f32);
    try std.testing.expect(!isFiniteSlice(&valid_data));

    valid_data[2] = std.math.inf(f32);
    try std.testing.expect(!isFiniteSlice(&valid_data));

    valid_data[2] = -std.math.inf(f32);
    try std.testing.expect(!isFiniteSlice(&valid_data));

    // Dual-rail bit validation
    const primary_reg: u32 = 0x55AA33CC;
    const shadow_reg: u32 = ~primary_reg;
    try std.testing.expect(verifyDualRail(primary_reg, shadow_reg));

    const corrupted_shadow = shadow_reg ^ 0x00000001;
    try std.testing.expect(!verifyDualRail(primary_reg, corrupted_shadow));

    // Watchdog sequence evaluation
    var wd = WatchdogTimer.init(5);
    try std.testing.expect(wd.kick(1));
    try std.testing.expect(wd.kick(3));
    try std.testing.expect(!wd.kick(3)); // Duplicate tick
    try std.testing.expect(!wd.kick(20)); // Exceeded delta budget
}
