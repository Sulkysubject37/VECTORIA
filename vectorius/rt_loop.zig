const std = @import("std");

pub const Clock = struct {
    const MachTimebaseInfo = extern struct {
        numer: u32,
        denom: u32,
    };
    extern "c" fn mach_absolute_time() u64;
    extern "c" fn mach_timebase_info(info: *MachTimebaseInfo) c_int;

    const Timespec = extern struct {
        tv_sec: isize,
        tv_nsec: isize,
    };
    extern "c" fn clock_gettime(clk_id: c_int, tp: *Timespec) c_int;

    pub fn nowNanoseconds() u64 {
        const builtin = @import("builtin");
        if (builtin.os.tag == .macos) {
            var info: MachTimebaseInfo = undefined;
            _ = mach_timebase_info(&info);
            const ticks = mach_absolute_time();
            return ticks * info.numer / info.denom;
        } else if (builtin.os.tag == .freestanding) {
            // Bare-metal ARM Cortex-M hardware cycle counter (DWT CYCCNT at 0xE0001004)
            if (builtin.cpu.arch == .thumb or builtin.cpu.arch == .arm) {
                const dwt_cyccnt: *const volatile u32 = @ptrFromInt(0xE0001004);
                // Return nanoseconds assuming nominal 480 MHz STM32H7 (2.083 ns / cycle)
                const cycles: u64 = dwt_cyccnt.*;
                return (cycles * 1000) / 480;
            }
            return 0;
        } else {
            var ts: Timespec = undefined;
            const CLOCK_MONOTONIC: c_int = 1;
            if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
                return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
            }
            return 0;
        }
    }
};

pub const LoopTelemetry = struct {
    total_cycles: usize,
    deadline_misses: usize,
    min_latency_ns: u64,
    max_latency_ns: u64,
    avg_latency_ns: u64,
    p99_latency_ns: u64,
    deadline_budget_ns: u64,
    preemption_events: usize = 0,
};

pub const ExecutionPolicy = enum {
    UnthrottledRealTime,
    RateLimitedSafe,
};

pub const RtCapability = struct {
    is_rt_capable: bool,
    max_allowed_frequency_hz: u64,
    policy: ExecutionPolicy,

    pub fn detect() RtCapability {
        const builtin = @import("builtin");
        if (builtin.os.tag == .freestanding) {
            return RtCapability{
                .is_rt_capable = true,
                .max_allowed_frequency_hz = 10_000,
                .policy = .UnthrottledRealTime,
            };
        }
        return RtCapability{
            .is_rt_capable = true,
            .max_allowed_frequency_hz = 1000,
            .policy = .UnthrottledRealTime,
        };
    }
};

pub const FailsafeState = enum {
    Nominal,
    ActuatorHoldTriggered,
    SafeStopTriggered,
};

pub const HostOsFailsafe = struct {
    preemption_count: usize = 0,
    state: FailsafeState = .Nominal,
    last_valid_command: [16]f32 = [_]f32{0.0} ** 16,

    pub fn evaluate(
        self: *HostOsFailsafe,
        elapsed_ns: u64,
        deadline_ns: u64,
        actuator_slice: []f32,
    ) FailsafeState {
        const jitter_threshold_ns = (deadline_ns * 3) / 2; // 1.5x period threshold
        if (elapsed_ns > jitter_threshold_ns) {
            self.preemption_count += 1;
            self.state = .ActuatorHoldTriggered;
            const copy_len = @min(actuator_slice.len, self.last_valid_command.len);
            @memcpy(actuator_slice[0..copy_len], self.last_valid_command[0..copy_len]);
            return .ActuatorHoldTriggered;
        } else {
            self.state = .Nominal;
            const copy_len = @min(actuator_slice.len, self.last_valid_command.len);
            @memcpy(self.last_valid_command[0..copy_len], actuator_slice[0..copy_len]);
            return .Nominal;
        }
    }
};

pub fn RealTimeLoop(comptime FrequencyHz: u64) type {
    return struct {
        const Self = @This();
        pub const EFFECTIVE_FREQ_HZ: u64 = blk: {
            const cap = RtCapability.detect();
            break :blk if (FrequencyHz <= cap.max_allowed_frequency_hz)
                FrequencyHz
            else
                cap.max_allowed_frequency_hz;
        };
        pub const PERIOD_NS: u64 = 1_000_000_000 / EFFECTIVE_FREQ_HZ;

        cycle_count: usize,
        missed_deadlines: usize,
        min_exec_ns: u64,
        max_exec_ns: u64,
        total_exec_ns: u64,
        latencies: [1024]u64,
        failsafe: HostOsFailsafe,

        pub fn init() Self {
            return Self{
                .cycle_count = 0,
                .missed_deadlines = 0,
                .min_exec_ns = std.math.maxInt(u64),
                .max_exec_ns = 0,
                .total_exec_ns = 0,
                .latencies = [_]u64{0} ** 1024,
                .failsafe = HostOsFailsafe{},
            };
        }

        pub fn recordStepWithFailsafe(self: *Self, start_time_ns: u64, end_time_ns: u64, actuator_slice: []f32) bool {
            const exec_ns = if (end_time_ns >= start_time_ns) end_time_ns - start_time_ns else 0;
            _ = self.failsafe.evaluate(exec_ns, PERIOD_NS, actuator_slice);
            return self.recordStep(start_time_ns, end_time_ns);
        }

        /// Records step execution latency, checks deadline compliance, and updates statistics.
        pub fn recordStep(self: *Self, start_time_ns: u64, end_time_ns: u64) bool {
            const exec_ns = if (end_time_ns >= start_time_ns) end_time_ns - start_time_ns else 0;
            self.min_exec_ns = @min(self.min_exec_ns, exec_ns);
            self.max_exec_ns = @max(self.max_exec_ns, exec_ns);
            self.total_exec_ns += exec_ns;

            if (self.cycle_count < self.latencies.len) {
                self.latencies[self.cycle_count] = exec_ns;
            }
            self.cycle_count += 1;

            if (exec_ns > PERIOD_NS) {
                self.missed_deadlines += 1;
                return false; // Deadline missed
            }
            return true; // Deadline met
        }

        pub fn getTelemetry(self: *Self) LoopTelemetry {
            const count = @max(1, self.cycle_count);
            const recorded = @min(self.cycle_count, self.latencies.len);

            // Compute p99 latency
            var p99: u64 = self.max_exec_ns;
            if (recorded > 0) {
                var sorted_buf: [1024]u64 = undefined;
                @memcpy(sorted_buf[0..recorded], self.latencies[0..recorded]);
                std.mem.sort(u64, sorted_buf[0..recorded], {}, std.sort.asc(u64));
                const rec_u64: u64 = @intCast(recorded);
                const p99_idx: usize = @intCast((rec_u64 * 99) / 100);
                p99 = sorted_buf[p99_idx];
            }

            return LoopTelemetry{
                .total_cycles = self.cycle_count,
                .deadline_misses = self.missed_deadlines,
                .min_latency_ns = if (self.min_exec_ns == std.math.maxInt(u64)) 0 else self.min_exec_ns,
                .max_latency_ns = self.max_exec_ns,
                .avg_latency_ns = self.total_exec_ns / count,
                .p99_latency_ns = p99,
                .deadline_budget_ns = PERIOD_NS,
            };
        }
    };
}

test "vectorius.rt_loop: 1 kHz loop budget, timing tracking, and deadline enforcement" {
    // 1 kHz loop -> 1,000,000 ns budget
    var loop = RealTimeLoop(1000).init();
    try std.testing.expectEqual(@as(u64, 1_000_000), RealTimeLoop(1000).PERIOD_NS);

    // Step 1: Nominal execution taking 25 microseconds (25,000 ns)
    const met1 = loop.recordStep(100_000, 125_000);
    try std.testing.expect(met1);

    // Step 2: Nominal execution taking 35 microseconds
    const met2 = loop.recordStep(200_000, 235_000);
    try std.testing.expect(met2);

    // Step 3: Outlier execution exceeding 1.0 ms budget (1.2 ms = 1,200,000 ns)
    const met3 = loop.recordStep(300_000, 1_500_000);
    try std.testing.expect(!met3); // Deadline violation

    const telemetry = loop.getTelemetry();
    try std.testing.expectEqual(@as(usize, 3), telemetry.total_cycles);
    try std.testing.expectEqual(@as(usize, 1), telemetry.deadline_misses);
    try std.testing.expectEqual(@as(u64, 25_000), telemetry.min_latency_ns);
    try std.testing.expectEqual(@as(u64, 1_200_000), telemetry.max_latency_ns);

    // Host OS preemption failsafe verification
    var cmd = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    // Nominal step records last valid command
    _ = loop.recordStepWithFailsafe(0, 50_000, &cmd);
    try std.testing.expectEqual(FailsafeState.Nominal, loop.failsafe.state);

    // Preemption spike (> 1.5x deadline = > 1,500,000 ns) triggers hold
    var corrupt_cmd = [_]f32{ 99.0, 99.0, 99.0, 99.0 };
    _ = loop.recordStepWithFailsafe(0, 1_800_000, &corrupt_cmd);
    try std.testing.expectEqual(FailsafeState.ActuatorHoldTriggered, loop.failsafe.state);
    // Actuator command held back to last nominal value
    try std.testing.expectEqual(@as(f32, 1.0), corrupt_cmd[0]);
    try std.testing.expectEqual(@as(f32, 2.0), corrupt_cmd[1]);
    try std.testing.expectEqual(@as(usize, 1), loop.failsafe.preemption_count);
}
