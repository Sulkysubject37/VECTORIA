const std = @import("std");
const core = @import("core");
const vectloki = @import("vectloki");
const TelemetrySnapshot = vectloki.TelemetrySnapshot;
const PowerMode = vectloki.PowerMode;
const Fact = vectloki.Fact;

pub const Ansi = struct {
    pub const reset = "\x1b[0m";
    pub const bold = "\x1b[1m";
    pub const dim = "\x1b[2m";
    pub const cyan = "\x1b[36m";
    pub const green = "\x1b[32m";
    pub const yellow = "\x1b[33m";
    pub const red = "\x1b[31m";
    pub const magenta = "\x1b[35m";
    pub const blue = "\x1b[34m";
};

pub fn printBanner(model_name: []const u8, power_mode: PowerMode) void {
    const power_str = switch (power_mode) {
        .efficiency => "Efficiency (Cortex-A Low Power / Thermal Paced)",
        .balanced => "Balanced (Adaptive Edge Throttling)",
        .performance => "Performance (Uncapped Peak Burst)",
    };

    std.debug.print("\n{s}┌────────────────────────────────────────────────────────────────────────┐{s}\n", .{ Ansi.cyan, Ansi.reset });
    std.debug.print("{s}│                       VECTORIUM SLM CLIENT (vectcli)                   │{s}\n", .{ Ansi.bold, Ansi.reset });
    std.debug.print("{s}│  Deterministic Kernel Substrate (V_m) & Representation Bridge (vectloki)│{s}\n", .{ Ansi.dim, Ansi.reset });
    std.debug.print("{s}└────────────────────────────────────────────────────────────────────────┘{s}\n", .{ Ansi.cyan, Ansi.reset });
    std.debug.print("  {s}Active Model:{s}     {s}\n", .{ Ansi.dim, Ansi.reset, model_name });
    std.debug.print("  {s}Silicon Target:{s}   ARM64 NEON Vectorized Microkernels (CPU Pure / Edge)\n", .{ Ansi.dim, Ansi.reset });
    std.debug.print("  {s}Power / Thermals:{s} {s}\n", .{ Ansi.dim, Ansi.reset, power_str });
    std.debug.print("  {s}Determinism:{s}      Bitwise Locked (0.000000 Drift Invariant)\n", .{ Ansi.dim, Ansi.reset });
    std.debug.print("  {s}RLCS Governance:{s}  Active (Population D, Temporal T, Dual-Stream A)\n\n", .{ Ansi.dim, Ansi.reset });
}

pub fn printTriviaFact(fact: Fact) void {
    std.debug.print("  {s}💡 [Trivia • {s}]{s} {s}{s}{s}\n\n", .{
        Ansi.yellow, fact.category, Ansi.reset,
        Ansi.dim, fact.text, Ansi.reset,
    });
}

pub fn printTelemetryBar(snap: TelemetrySnapshot, power_mode: PowerMode) void {
    const signal_color = switch (snap.signal) {
        .proceed => Ansi.green,
        .defer_signal => Ansi.yellow,
        .abstain => Ansi.red,
    };
    const signal_name = switch (snap.signal) {
        .proceed => "PROCEED",
        .defer_signal => "DEFERRED",
        .abstain => "ABSTAINED",
    };
    const mode_tag = switch (power_mode) {
        .efficiency => "EFF",
        .balanced => "BAL",
        .performance => "PERF",
    };

    std.debug.print("\n{s}┌─ Telemetry ───────────────────────────────────────────────────────────┐{s}\n", .{ Ansi.dim, Ansi.reset });
    std.debug.print("│ {s}Speed:{s} {d:.1} tok/s  │ {s}KV-Cache:{s} {d}/{d} blocks  │ {s}Prefill:{s} {d:.2} ms     │\n", .{
        Ansi.bold, Ansi.reset, snap.tok_per_sec,
        Ansi.bold, Ansi.reset, snap.kv_blocks_active, snap.kv_blocks_total,
        Ansi.bold, Ansi.reset, snap.prefill_latency_ms,
    });
    std.debug.print("│ {s}RLCS Signal:{s} {s}[{s}]{s} │ {s}Drift (D):{s} {d:.3} │ {s}Stability (T):{s} {d:.1}%   │\n", .{
        Ansi.bold, Ansi.reset, signal_color, signal_name, Ansi.reset,
        Ansi.bold, Ansi.reset, snap.drift_d,
        Ansi.bold, Ansi.reset, snap.stability_t * 100.0,
    });
    std.debug.print("│ {s}Thermal Mode:{s} [{s}]  │ {s}Decode Latency:{s} {d:.2} ms/token           │\n", .{
        Ansi.bold, Ansi.reset, mode_tag,
        Ansi.bold, Ansi.reset, snap.avg_decode_us / 1000.0,
    });
    std.debug.print("{s}└───────────────────────────────────────────────────────────────────────┘{s}\n\n", .{ Ansi.dim, Ansi.reset });
}
