const std = @import("std");

pub const Signal = enum(u8) {
    proceed = 0,
    defer_signal = 1,
    abstain = 2,
};

pub const RlcsConfig = struct {
    tau_d: f32 = 3.0,
    tau_t: f32 = 0.5,
    tau_a: f32 = 0.8,
    epsilon: f32 = 1e-8,
};

pub const Evaluation = struct {
    signal: Signal,
    d: f32,
    t: ?f32,
    a: ?f32,
};

// ----------------------------------------------------------------------------
// ARM64 NEON Assembly Microkernel Bindings (AArch64 only)
// ----------------------------------------------------------------------------
const builtin = @import("builtin");

extern "c" fn vectoria_rlcs_population_d(
    z: [*]const f32,
    mu: [*]const f32,
    sigma: f32,
    dim: u64,
    eps: f32,
) f32;

extern "c" fn vectoria_rlcs_temporal_t(
    z_curr: [*]const f32,
    z_prev: [*]const f32,
    dim: u64,
) f32;

extern "c" fn vectoria_rlcs_agreement_a(
    z1: [*]const f32,
    z2: [*]const f32,
    dim: u64,
    eps: f32,
) f32;

pub fn computePopulationD(z: []const f32, mu: []const f32, sigma: f32, eps: f32) f32 {
    std.debug.assert(z.len == mu.len);
    if (comptime builtin.cpu.arch == .aarch64) {
        return vectoria_rlcs_population_d(z.ptr, mu.ptr, sigma, z.len, eps);
    } else {
        return computePopulationDScalar(z, mu, sigma, eps);
    }
}

pub fn computeTemporalT(z_curr: []const f32, z_prev: []const f32) f32 {
    std.debug.assert(z_curr.len == z_prev.len);
    if (comptime builtin.cpu.arch == .aarch64) {
        return vectoria_rlcs_temporal_t(z_curr.ptr, z_prev.ptr, z_curr.len);
    } else {
        return computeTemporalTScalar(z_curr, z_prev);
    }
}

pub fn computeAgreementA(z1: []const f32, z2: []const f32, eps: f32) f32 {
    std.debug.assert(z1.len == z2.len);
    if (comptime builtin.cpu.arch == .aarch64) {
        return vectoria_rlcs_agreement_a(z1.ptr, z2.ptr, z1.len, eps);
    } else {
        return computeAgreementAScalar(z1, z2, eps);
    }
}

/// Conservative-OR Evaluation of Representation-Level Control Surface
pub fn evaluate(
    z: []const f32,
    mu: []const f32,
    sigma: f32,
    z_prev: ?[]const f32,
    z_alt: ?[]const f32,
    config: RlcsConfig,
) Evaluation {
    const d = computePopulationD(z, mu, sigma, config.epsilon);

    var t_val: ?f32 = null;
    if (z_prev) |zp| {
        t_val = computeTemporalT(z, zp);
    }

    var a_val: ?f32 = null;
    if (z_alt) |za| {
        a_val = computeAgreementA(z, za, config.epsilon);
    }

    // Conservative-OR signal arbitration: ABSTAIN > DEFER > PROCEED
    if (d > config.tau_d) {
        return .{ .signal = .abstain, .d = d, .t = t_val, .a = a_val };
    }

    if (a_val) |a| {
        if (a < config.tau_a) {
            return .{ .signal = .abstain, .d = d, .t = t_val, .a = a_val };
        }
    }

    if (t_val) |t| {
        if (t < config.tau_t) {
            return .{ .signal = .defer_signal, .d = d, .t = t_val, .a = a_val };
        }
    }

    return .{ .signal = .proceed, .d = d, .t = t_val, .a = a_val };
}

// ----------------------------------------------------------------------------
// Scalar Reference Implementations (Formal Verification & Invariant Proofs)
// ----------------------------------------------------------------------------
pub fn computePopulationDScalar(z: []const f32, mu: []const f32, sigma: f32, eps: f32) f32 {
    var sum_sq: f32 = 0.0;
    for (0..z.len) |i| {
        const diff = z[i] - mu[i];
        sum_sq += diff * diff;
    }
    return @sqrt(sum_sq) / (sigma + eps);
}

pub fn computeTemporalTScalar(z_curr: []const f32, z_prev: []const f32) f32 {
    var sum_sq: f32 = 0.0;
    for (0..z_curr.len) |i| {
        const diff = z_curr[i] - z_prev[i];
        sum_sq += diff * diff;
    }
    const dist = @sqrt(sum_sq);
    return @exp(-dist);
}

pub fn computeAgreementAScalar(z1: []const f32, z2: []const f32, eps: f32) f32 {
    var dot: f32 = 0.0;
    var norm1_sq: f32 = 0.0;
    var norm2_sq: f32 = 0.0;
    for (0..z1.len) |i| {
        dot += z1[i] * z2[i];
        norm1_sq += z1[i] * z1[i];
        norm2_sq += z2[i] * z2[i];
    }
    return dot / (@sqrt(norm1_sq) * @sqrt(norm2_sq) + eps);
}

test "core.rlcs: Population D, Temporal T, Agreement A, and arbitration" {
    const dim = 128;
    var z: [dim]f32 = undefined;
    var mu: [dim]f32 = undefined;
    var z_prev: [dim]f32 = undefined;
    var z_alt: [dim]f32 = undefined;

    for (0..dim) |i| {
        const fi: f32 = @floatFromInt(i);
        z[i] = @sin(fi * 0.1);
        mu[i] = @sin(fi * 0.1) + 0.05;
        z_prev[i] = @sin(fi * 0.1 - 0.02);
        z_alt[i] = @sin(fi * 0.1) + 0.01;
    }

    const sigma: f32 = 1.0;
    const eps: f32 = 1e-8;

    // 1. Population D
    const d_neon = computePopulationD(&z, &mu, sigma, eps);
    const d_ref = computePopulationDScalar(&z, &mu, sigma, eps);
    try std.testing.expect(@abs(d_neon - d_ref) < 1e-5);

    // 2. Temporal T
    const t_neon = computeTemporalT(&z, &z_prev);
    const t_ref = computeTemporalTScalar(&z, &z_prev);
    try std.testing.expect(@abs(t_neon - t_ref) < 1e-4);

    // 3. Agreement A
    const a_neon = computeAgreementA(&z, &z_alt, eps);
    const a_ref = computeAgreementAScalar(&z, &z_alt, eps);
    try std.testing.expect(@abs(a_neon - a_ref) < 1e-5);

    // 4. In-distribution evaluation -> PROCEED
    const eval_proceed = evaluate(&z, &mu, sigma, &z_prev, &z_alt, .{});
    try std.testing.expectEqual(Signal.proceed, eval_proceed.signal);

    // 5. OOD anomaly injection -> ABSTAIN
    var z_ood = z;
    for (0..dim) |i| z_ood[i] += 10.0;
    const eval_abstain = evaluate(&z_ood, &mu, sigma, &z_prev, &z_alt, .{});
    try std.testing.expectEqual(Signal.abstain, eval_abstain.signal);
}
