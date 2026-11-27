const std = @import("std");

pub const SamplerConfig = struct {
    temperature: f32 = 0.0, // 0.0 = greedy deterministic
    top_p: f32 = 0.9,
    top_k: u32 = 40,
    repetition_penalty: f32 = 1.0,
    seed: u64 = 12345,
};

pub const Sampler = struct {
    cfg: SamplerConfig,
    prng: std.Random.DefaultPrng,

    pub fn init(cfg: SamplerConfig) Sampler {
        return Sampler{
            .cfg = cfg,
            .prng = std.Random.DefaultPrng.init(cfg.seed),
        };
    }

    /// Selects next token ID from raw logit distribution using temperature, repetition penalty, and nucleus top-p.
    pub fn sample(
        self: *Sampler,
        allocator: std.mem.Allocator,
        logits: []const f32,
        previous_tokens: []const u32,
    ) !u32 {
        if (logits.len == 0) return 0;

        // Clone logits so we can apply penalties in place
        const working_logits = try allocator.alloc(f32, logits.len);
        defer allocator.free(working_logits);
        @memcpy(working_logits, logits);

        // 1. Repetition penalty: downscale logits of previously emitted tokens
        if (self.cfg.repetition_penalty > 1.0 and previous_tokens.len > 0) {
            for (previous_tokens) |prev_tid| {
                const idx: usize = @intCast(prev_tid);
                if (idx < working_logits.len) {
                    if (working_logits[idx] > 0.0) {
                        working_logits[idx] /= self.cfg.repetition_penalty;
                    } else {
                        working_logits[idx] *= self.cfg.repetition_penalty;
                    }
                }
            }
        }

        // 2. Greedy deterministic argmax if temperature <= 0.0
        if (self.cfg.temperature <= 0.0) {
            var max_idx: u32 = 0;
            var max_val: f32 = working_logits[0];
            for (working_logits[1..], 1..) |val, i| {
                if (val > max_val) {
                    max_val = val;
                    max_idx = @intCast(i);
                }
            }
            return max_idx;
        }

        // 3. Temperature scaling and stable softmax
        const inv_temp = 1.0 / self.cfg.temperature;
        var max_logit: f32 = working_logits[0];
        for (working_logits[1..]) |val| {
            if (val > max_logit) max_logit = val;
        }

        var sum_exp: f32 = 0.0;
        for (working_logits) |*val| {
            val.* = @exp((val.* - max_logit) * inv_temp);
            sum_exp += val.*;
        }

        const inv_sum = 1.0 / @max(sum_exp, 1e-8);
        for (working_logits) |*val| {
            val.* *= inv_sum;
        }

        // 4. Cumulative distribution sampling (Top-P)
        const random_val = self.prng.random().float(f32) * self.cfg.top_p;
        var cum_prob: f32 = 0.0;
        for (working_logits, 0..) |p, i| {
            cum_prob += p;
            if (cum_prob >= random_val) {
                return @intCast(i);
            }
        }

        return @intCast(working_logits.len - 1);
    }
};

test "vectloki.sampler: greedy argmax determinism and repetition penalty" {
    const allocator = std.testing.allocator;

    var greedy_sampler = Sampler.init(.{
        .temperature = 0.0,
        .repetition_penalty = 1.0,
    });

    const logits = [_]f32{ 1.0, 2.5, 9.8, 4.0, 0.2 };
    const prev = [_]u32{0};

    // Greedy choice must pick index 2 (value 9.8) with 100% determinism
    const tok1 = try greedy_sampler.sample(allocator, &logits, &prev);
    try std.testing.expectEqual(@as(u32, 2), tok1);

    // Apply strong repetition penalty to index 2
    var penalty_sampler = Sampler.init(.{
        .temperature = 0.0,
        .repetition_penalty = 5.0, // 9.8 / 5.0 = 1.96, so index 3 (4.0) becomes highest!
    });

    const prev_penalized = [_]u32{2};
    const tok2 = try penalty_sampler.sample(allocator, &logits, &prev_penalized);
    try std.testing.expectEqual(@as(u32, 3), tok2);
}
