const std = @import("std");

pub const WcetError = error{
    TripCountExceeded,
    DeadlineExceeded,
};

pub inline fn branchlessSelect(comptime T: type, cond: bool, if_true: T, if_false: T) T {
    if (@typeInfo(T) == .int or @typeInfo(T) == .float) {
        const mask: u1 = @intFromBool(cond);
        if (T == f32) {
            const u32_true: u32 = @bitCast(if_true);
            const u32_false: u32 = @bitCast(if_false);
            const bit_mask: u32 = @as(u32, 0) -% @as(u32, mask);
            const res = (u32_true & bit_mask) | (u32_false & ~bit_mask);
            return @bitCast(res);
        } else if (T == u32) {
            const bit_mask: u32 = @as(u32, 0) -% @as(u32, mask);
            return (if_true & bit_mask) | (if_false & ~bit_mask);
        } else if (T == u64) {
            const bit_mask: u64 = @as(u64, 0) -% @as(u64, mask);
            return (if_true & bit_mask) | (if_false & ~bit_mask);
        }
    }
    return if (cond) if_true else if_false;
}

pub inline fn branchlessClamp(val: f32, min_val: f32, max_val: f32) f32 {
    return @max(min_val, @min(val, max_val));
}

pub inline fn branchlessAbs(val: f32) f32 {
    const u: u32 = @bitCast(val);
    const masked = u & 0x7FFFFFFF;
    return @bitCast(masked);
}

pub fn boundedDotProduct(
    comptime MaxDim: usize,
    dim: usize,
    a: []const f32,
    b: []const f32,
) f32 {
    const actual_dim = @min(dim, @min(MaxDim, @min(a.len, b.len)));
    var acc: f32 = 0.0;
    var i: usize = 0;
    while (i < actual_dim) : (i += 1) {
        acc += a[i] * b[i];
    }
    return acc;
}

pub const ExecutionBudget = struct {
    max_cycles: u64,
    start_cycles: u64 = 0,

    pub fn init(max_cycles: u64) ExecutionBudget {
        return ExecutionBudget{
            .max_cycles = max_cycles,
            .start_cycles = 0,
        };
    }

    pub fn start(self: *ExecutionBudget, current_cycles: u64) void {
        self.start_cycles = current_cycles;
    }

    pub fn check(self: *const ExecutionBudget, current_cycles: u64) bool {
        const elapsed = if (current_cycles >= self.start_cycles)
            current_cycles - self.start_cycles
        else
            0;
        return elapsed <= self.max_cycles;
    }
};

/// Observable Verification Probe for DO-178C DAL A requirements tracing.
/// Allows capturing intermediate tensor states during certification audits
/// without control flow interference or heap allocation.
pub fn AuditProbe(comptime Dim: usize) type {
    return struct {
        const Self = @This();
        snapshot: [Dim]f32 align(64) = [_]f32{0.0} ** Dim,
        is_captured: bool = false,
        crc_checksum: u32 = 0,

        pub fn tap(self: *Self, comptime AuditActive: bool, intermediate: *const [Dim]f32) void {
            if (AuditActive) {
                @memcpy(&self.snapshot, intermediate);
                self.crc_checksum = std.hash.Crc32.hash(std.mem.sliceAsBytes(self.snapshot[0..Dim]));
                self.is_captured = true;
            }
        }

        pub fn verify(self: *const Self, expected_checksum: u32) bool {
            return self.is_captured and (self.crc_checksum == expected_checksum);
        }
    };
}

test "vectorion.wcet: bounded operations, branchless primitives, and execution budget" {
    const a_f32: f32 = 12.5;
    const b_f32: f32 = -34.0;
    try std.testing.expectEqual(a_f32, branchlessSelect(f32, true, a_f32, b_f32));
    try std.testing.expectEqual(b_f32, branchlessSelect(f32, false, a_f32, b_f32));

    const a_u32: u32 = 0xAAAA5555;
    const b_u32: u32 = 0x12345678;
    try std.testing.expectEqual(a_u32, branchlessSelect(u32, true, a_u32, b_u32));
    try std.testing.expectEqual(b_u32, branchlessSelect(u32, false, a_u32, b_u32));

    try std.testing.expectEqual(@as(f32, 10.0), branchlessClamp(15.0, -10.0, 10.0));
    try std.testing.expectEqual(@as(f32, -10.0), branchlessClamp(-25.0, -10.0, 10.0));
    try std.testing.expectEqual(@as(f32, 5.0), branchlessClamp(5.0, -10.0, 10.0));

    try std.testing.expectEqual(@as(f32, 42.0), branchlessAbs(-42.0));
    try std.testing.expectEqual(@as(f32, 42.0), branchlessAbs(42.0));

    const x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const y = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    const dot = boundedDotProduct(4, 4, &x, &y);
    try std.testing.expectEqual(@as(f32, 5.0), dot);

    var budget = ExecutionBudget.init(1000);
    budget.start(5000);
    try std.testing.expect(budget.check(5500));
    try std.testing.expect(budget.check(6000));
    try std.testing.expect(!budget.check(6001));

    // AuditProbe Verification (DO-178C requirement tracing)
    const ProbeDim = 4;
    var probe = AuditProbe(ProbeDim){};
    const intermediate = [_]f32{ 1.0, 2.0, 3.0, 4.0 };

    probe.tap(true, &intermediate);
    try std.testing.expect(probe.is_captured);
    try std.testing.expect(probe.verify(probe.crc_checksum));

    var inactive_probe = AuditProbe(ProbeDim){};
    inactive_probe.tap(false, &intermediate);
    try std.testing.expect(!inactive_probe.is_captured);
}
