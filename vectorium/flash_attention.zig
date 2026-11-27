const std = @import("std");
const core = @import("core");
const memory = core.memory;
const rlcs = core.rlcs;
const paged_kv = @import("paged_kv.zig");

pub const AttentionConfig = struct {
    head_dim: usize = 64,
    scale: f32 = 0.125, // 1 / sqrt(64)
};

pub fn forwardTile(
    q: []const f32,
    seq: *const paged_kv.SequenceKvState,
    pool: *const paged_kv.PagedKvPool,
    head_idx: usize,
    out: []f32,
    cfg: AttentionConfig,
) void {
    const d = cfg.head_dim;
    std.debug.assert(q.len == d);
    std.debug.assert(out.len == d);

    var m_prev: f32 = -std.math.inf(f32);
    var l_prev: f32 = 0.0;
    @memset(out, 0.0);

    const total_tokens = seq.current_token_count;
    if (total_tokens == 0) return;

    var t: usize = 0;
    while (t < total_tokens) {
        const block_rem = total_tokens - t;
        const tokens_in_block = @min(paged_kv.BLOCK_SIZE, block_rem);

        for (0..tokens_in_block) |intra_idx| {
            const token_idx = t + intra_idx;
            const kv_data = seq.readToken(pool, token_idx, head_idx);

            // 1. S = (Q . K) * scale
            var dot: f32 = 0.0;
            for (0..d) |k| {
                dot += q[k] * kv_data.k[k];
            }
            const s = dot * cfg.scale;

            // 2. Online softmax running updates
            const m_new = @max(m_prev, s);
            const alpha = if (m_prev == -std.math.inf(f32)) 0.0 else @exp(m_prev - m_new);
            const p = @exp(s - m_new);

            // 3. Rescale accumulator and add p * V
            for (0..d) |k| {
                out[k] = alpha * out[k] + p * kv_data.v[k];
            }

            l_prev = alpha * l_prev + p;
            m_prev = m_new;
        }

        t += tokens_in_block;
    }

    // 4. Final normalization: O = O / l
    if (l_prev > 0.0) {
        const inv_l = 1.0 / l_prev;
        for (0..d) |k| {
            out[k] *= inv_l;
        }
    }
}

test "vectorium.flash_attention: online softmax fused tiling vs reference attention and RLCS gating" {
    var arena = try memory.Arena.init(1024 * 1024 * 8);
    defer arena.deinit();

    var pool = try paged_kv.PagedKvPool.init(&arena, 32);
    var seq = paged_kv.SequenceKvState.init();
    defer seq.deinit(&pool);

    const num_tokens: usize = 30;
    const d = paged_kv.HEAD_DIM;

    // Populate sequence
    var k_dummy: [paged_kv.NUM_KV_HEADS][d]f32 = undefined;
    var v_dummy: [paged_kv.NUM_KV_HEADS][d]f32 = undefined;

    for (0..num_tokens) |t| {
        const ft: f32 = @floatFromInt(t);
        for (0..d) |k| {
            const fk: f32 = @floatFromInt(k);
            k_dummy[0][k] = @sin(ft * 0.1 + fk * 0.05);
            v_dummy[0][k] = @cos(ft * 0.1 + fk * 0.05);
        }
        try seq.appendToken(&pool, k_dummy, v_dummy);
    }

    // Query vector
    var q: [d]f32 = undefined;
    for (0..d) |k| {
        const fk: f32 = @floatFromInt(k);
        q[k] = @sin(fk * 0.1);
    }

    // 1. Run Online Fused Attention
    var out_fused: [d]f32 = undefined;
    forwardTile(&q, &seq, &pool, 0, &out_fused, .{ .head_dim = d, .scale = 0.125 });

    // 2. Materialized Reference Attention
    var scores: [num_tokens]f32 = undefined;
    var max_score: f32 = -std.math.inf(f32);
    for (0..num_tokens) |t| {
        const kv = seq.readToken(&pool, t, 0);
        var dot: f32 = 0.0;
        for (0..d) |k| dot += q[k] * kv.k[k];
        scores[t] = dot * 0.125;
        if (scores[t] > max_score) max_score = scores[t];
    }

    var sum_exp: f32 = 0.0;
    var probs: [num_tokens]f32 = undefined;
    for (0..num_tokens) |t| {
        probs[t] = @exp(scores[t] - max_score);
        sum_exp += probs[t];
    }
    const inv_sum = 1.0 / sum_exp;
    for (0..num_tokens) |t| probs[t] *= inv_sum;

    var out_ref: [d]f32 = undefined;
    @memset(&out_ref, 0.0);
    for (0..num_tokens) |t| {
        const kv = seq.readToken(&pool, t, 0);
        for (0..d) |k| {
            out_ref[k] += probs[t] * kv.v[k];
        }
    }

    // 3. Verify Bitwise Drift Invariant
    var max_drift: f32 = 0.0;
    for (0..d) |k| {
        const drift = @abs(out_fused[k] - out_ref[k]);
        if (drift > max_drift) max_drift = drift;
    }
    try std.testing.expect(max_drift < 1e-5);

    // 4. RLCS Governance Check on Representation
    var mu: [d]f32 = undefined;
    @memset(&mu, 0.0);
    const eval = rlcs.evaluate(&out_fused, &mu, 10.0, null, null, .{});
    try std.testing.expectEqual(rlcs.Signal.proceed, eval.signal);
}
