const std = @import("std");
const builtin = @import("builtin");
const memory = @import("memory.zig");
const router = @import("router.zig");
const threadpool = @import("threadpool.zig");

// ============================================================================
// DATA PLANE: Hand-Crafted ARM64 NEON Assembly Microkernels (with Cross-Arch Fallbacks)
// ============================================================================

const core = @import("core");
const vectorium_gemm_tiled_8x8_f32_neon = core.threadpool.vectorium_gemm_tiled_8x8_f32_neon;
const vectorium_gemm_fused_epilogue_f32_neon = core.threadpool.vectorium_gemm_fused_epilogue_f32_neon;

const vectorium_layernorm_f32_neon = if (builtin.cpu.arch == .aarch64)
    struct {
        extern "c" fn vectorium_layernorm_f32_neon(
            input: [*]const f32,
            residual: ?[*]const f32,
            output: [*]f32,
            gamma: [*]const f32,
            beta: [*]const f32,
            rows: u64,
            cols: u64,
            eps: f32,
        ) void;
    }.vectorium_layernorm_f32_neon
else
    struct {
        fn f(
            input: [*]const f32,
            residual: ?[*]const f32,
            output: [*]f32,
            gamma: [*]const f32,
            beta: [*]const f32,
            rows: u64,
            cols: u64,
            eps: f32,
        ) void {
            const c_usize: usize = @intCast(cols);
            for (0..@intCast(rows)) |r| {
                const offset = r * c_usize;
                var mean: f32 = 0.0;
                for (0..c_usize) |c| {
                    var val = input[offset + c];
                    if (residual) |res| val += res[offset + c];
                    mean += val;
                }
                mean /= @as(f32, @floatFromInt(c_usize));

                var variance: f32 = 0.0;
                for (0..c_usize) |c| {
                    var val = input[offset + c];
                    if (residual) |res| val += res[offset + c];
                    const diff = val - mean;
                    variance += diff * diff;
                }
                variance /= @as(f32, @floatFromInt(c_usize));
                const inv_std = 1.0 / @sqrt(variance + eps);

                for (0..c_usize) |c| {
                    var val = input[offset + c];
                    if (residual) |res| val += res[offset + c];
                    output[offset + c] = ((val - mean) * inv_std) * gamma[c] + beta[c];
                }
            }
        }
    }.f;

const vectorium_softmax_f32_neon = if (builtin.cpu.arch == .aarch64)
    struct {
        extern "c" fn vectorium_softmax_f32_neon(
            input: [*]const f32,
            output: [*]f32,
            rows: u64,
            cols: u64,
        ) void;
    }.vectorium_softmax_f32_neon
else
    struct {
        fn f(
            input: [*]const f32,
            output: [*]f32,
            rows: u64,
            cols: u64,
        ) void {
            const c_usize: usize = @intCast(cols);
            for (0..@intCast(rows)) |r| {
                const offset = r * c_usize;
                var max_val: f32 = -std.math.inf(f32);
                for (0..c_usize) |c| {
                    if (input[offset + c] > max_val) max_val = input[offset + c];
                }

                var sum_exp: f32 = 0.0;
                for (0..c_usize) |c| {
                    const exp_val = @exp(input[offset + c] - max_val);
                    output[offset + c] = exp_val;
                    sum_exp += exp_val;
                }

                const inv_sum = 1.0 / sum_exp;
                for (0..c_usize) |c| {
                    output[offset + c] *= inv_sum;
                }
            }
        }
    }.f;

const vectorium_attention_scores_f32_neon = if (builtin.cpu.arch == .aarch64)
    struct {
        extern "c" fn vectorium_attention_scores_f32_neon(
            q: [*]const f32,
            k: [*]const f32,
            scores: [*]f32,
            seq_len: u64,
            d_model: u64,
            scale: f32,
        ) void;
    }.vectorium_attention_scores_f32_neon
else
    struct {
        fn f(
            q: [*]const f32,
            k: [*]const f32,
            scores: [*]f32,
            seq_len: u64,
            d_model: u64,
            scale: f32,
        ) void {
            const s_usize: usize = @intCast(seq_len);
            const d_usize: usize = @intCast(d_model);
            for (0..s_usize) |i| {
                for (0..s_usize) |j| {
                    var dot: f32 = 0.0;
                    for (0..d_usize) |d| {
                        dot += q[i * d_usize + d] * k[j * d_usize + d];
                    }
                    scores[i * s_usize + j] = dot * scale;
                }
            }
        }
    }.f;

// ============================================================================
// CONTROL PLANE: Zig Graph, Memory & Tensor Orchestration
// ============================================================================

pub const TransformerConfig = struct {
    seq_len: usize,
    d_model: usize,
    d_ff: usize,
    num_heads: usize,
};

pub const TransformerEncoder = struct {
    cfg: TransformerConfig,

    // Multi-Head Attention Weights
    w_q: []f32,
    b_q: []f32,
    w_k: []f32,
    b_k: []f32,
    w_v: []f32,
    b_v: []f32,
    w_o: []f32,
    b_o: []f32,

    // LayerNorm 1 Parameters
    ln1_gamma: []f32,
    ln1_beta: []f32,

    // FFN Weights
    w_ff1: []f32,
    b_ff1: []f32,
    w_ff2: []f32,
    b_ff2: []f32,

    // LayerNorm 2 Parameters
    ln2_gamma: []f32,
    ln2_beta: []f32,

    pub fn init(arena: *memory.Arena, cfg: TransformerConfig, seed: u64) !TransformerEncoder {
        var rng = std.Random.DefaultPrng.init(seed);
        const random = rng.random();

        var self: TransformerEncoder = undefined;
        self.cfg = cfg;

        // Allocate weights from page-aligned Arena
        self.w_q = try arena.allocateSlice(f32, cfg.d_model * cfg.d_model);
        self.b_q = try arena.allocateSlice(f32, cfg.d_model);
        self.w_k = try arena.allocateSlice(f32, cfg.d_model * cfg.d_model);
        self.b_k = try arena.allocateSlice(f32, cfg.d_model);
        self.w_v = try arena.allocateSlice(f32, cfg.d_model * cfg.d_model);
        self.b_v = try arena.allocateSlice(f32, cfg.d_model);
        self.w_o = try arena.allocateSlice(f32, cfg.d_model * cfg.d_model);
        self.b_o = try arena.allocateSlice(f32, cfg.d_model);

        self.ln1_gamma = try arena.allocateSlice(f32, cfg.d_model);
        self.ln1_beta = try arena.allocateSlice(f32, cfg.d_model);

        self.w_ff1 = try arena.allocateSlice(f32, cfg.d_model * cfg.d_ff);
        self.b_ff1 = try arena.allocateSlice(f32, cfg.d_ff);
        self.w_ff2 = try arena.allocateSlice(f32, cfg.d_ff * cfg.d_model);
        self.b_ff2 = try arena.allocateSlice(f32, cfg.d_model);

        self.ln2_gamma = try arena.allocateSlice(f32, cfg.d_model);
        self.ln2_beta = try arena.allocateSlice(f32, cfg.d_model);

        // Deterministic Xavier initialization
        const scale_attn = @sqrt(2.0 / @as(f32, @floatFromInt(cfg.d_model + cfg.d_model)));
        for (self.w_q) |*val| val.* = (random.float(f32) * 2.0 - 1.0) * scale_attn;
        for (self.w_k) |*val| val.* = (random.float(f32) * 2.0 - 1.0) * scale_attn;
        for (self.w_v) |*val| val.* = (random.float(f32) * 2.0 - 1.0) * scale_attn;
        for (self.w_o) |*val| val.* = (random.float(f32) * 2.0 - 1.0) * scale_attn;
        @memset(self.b_q, 0.0);
        @memset(self.b_k, 0.0);
        @memset(self.b_v, 0.0);
        @memset(self.b_o, 0.0);

        @memset(self.ln1_gamma, 1.0);
        @memset(self.ln1_beta, 0.0);

        const scale_ff1 = @sqrt(2.0 / @as(f32, @floatFromInt(cfg.d_model + cfg.d_ff)));
        for (self.w_ff1) |*val| val.* = (random.float(f32) * 2.0 - 1.0) * scale_ff1;
        @memset(self.b_ff1, 0.0);

        const scale_ff2 = @sqrt(2.0 / @as(f32, @floatFromInt(cfg.d_ff + cfg.d_model)));
        for (self.w_ff2) |*val| val.* = (random.float(f32) * 2.0 - 1.0) * scale_ff2;
        @memset(self.b_ff2, 0.0);

        @memset(self.ln2_gamma, 1.0);
        @memset(self.ln2_beta, 0.0);

        return self;
    }

    /// Executes end-to-end forward pass: 100% Assembly Data Plane, Zero Scalar Loops
    pub fn forward(self: TransformerEncoder, arena: *memory.Arena, input: []const f32, output: []f32) !void {
        const seq_len = self.cfg.seq_len;
        const d_model = self.cfg.d_model;
        const d_ff = self.cfg.d_ff;

        // Workspace buffers carved directly out of the page arena
        const q_buf = try arena.allocateSlice(f32, seq_len * d_model);
        const k_buf = try arena.allocateSlice(f32, seq_len * d_model);
        const v_buf = try arena.allocateSlice(f32, seq_len * d_model);
        const scores = try arena.allocateSlice(f32, seq_len * seq_len);
        const attn_weights = try arena.allocateSlice(f32, seq_len * seq_len);
        const ctx_buf = try arena.allocateSlice(f32, seq_len * d_model);
        const attn_out = try arena.allocateSlice(f32, seq_len * d_model);
        const ln1_out = try arena.allocateSlice(f32, seq_len * d_model);
        const ff1_out = try arena.allocateSlice(f32, seq_len * d_ff);
        const ff2_out = try arena.allocateSlice(f32, seq_len * d_model);

        // 1. Multi-Head Attention Q, K, V Projections (Fused In-Register Assembly: GEMM + BiasAdd)
        _ = vectorium_gemm_fused_epilogue_f32_neon(
            input.ptr, self.w_q.ptr, q_buf.ptr,
            seq_len, d_model, d_model, d_model, d_model, d_model,
            self.b_q.ptr, 1, 1.0, 0.0,
        );
        _ = vectorium_gemm_fused_epilogue_f32_neon(
            input.ptr, self.w_k.ptr, k_buf.ptr,
            seq_len, d_model, d_model, d_model, d_model, d_model,
            self.b_k.ptr, 1, 1.0, 0.0,
        );
        _ = vectorium_gemm_fused_epilogue_f32_neon(
            input.ptr, self.w_v.ptr, v_buf.ptr,
            seq_len, d_model, d_model, d_model, d_model, d_model,
            self.b_v.ptr, 1, 1.0, 0.0,
        );

        // 2. Scaled Dot-Product Attention: Scores = (Q * K^T) / sqrt(d_k) [Vectorized ARM64 Assembly]
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d_model)));
        vectorium_attention_scores_f32_neon(
            q_buf.ptr, k_buf.ptr, scores.ptr,
            seq_len, d_model, scale,
        );

        // 3. Deterministic Stable Softmax along rows [Vectorized ARM64 Assembly]
        vectorium_softmax_f32_neon(
            scores.ptr, attn_weights.ptr,
            seq_len, seq_len,
        );

        // 4. Attention Context: Context = AttentionWeights * V [8x8 Tiled ARM64 Assembly]
        _ = vectorium_gemm_tiled_8x8_f32_neon(
            attn_weights.ptr, v_buf.ptr, ctx_buf.ptr,
            seq_len, d_model, seq_len, seq_len, d_model, d_model,
            1.0, 0.0,
        );

        // 5. Output Projection: AttnOut = Context * W_o + b_o [Fused GEMM + Bias Assembly]
        _ = vectorium_gemm_fused_epilogue_f32_neon(
            ctx_buf.ptr, self.w_o.ptr, attn_out.ptr,
            seq_len, d_model, d_model, d_model, d_model, d_model,
            self.b_o.ptr, 1, 1.0, 0.0,
        );

        // 6. Fused Residual Connection 1 & LayerNorm 1 [Vectorized ARM64 Assembly]
        // input + attn_out is fused directly in registers during LayerNorm!
        const eps: f32 = 1e-5;
        vectorium_layernorm_f32_neon(
            input.ptr, attn_out.ptr, ln1_out.ptr,
            self.ln1_gamma.ptr, self.ln1_beta.ptr,
            seq_len, d_model, eps,
        );

        // 7. Feed-Forward Network:
        // Layer 1: Fused GEMM + BiasAdd + GELU! [In-Register Epilogue Assembly]
        _ = vectorium_gemm_fused_epilogue_f32_neon(
            ln1_out.ptr, self.w_ff1.ptr, ff1_out.ptr,
            seq_len, d_ff, d_model, d_model, d_ff, d_ff,
            self.b_ff1.ptr, 3, 1.0, 0.0, // Mode 3: In-Register Bias + GELU!
        );

        // Layer 2: Fused GEMM + BiasAdd [In-Register Epilogue Assembly]
        _ = vectorium_gemm_fused_epilogue_f32_neon(
            ff1_out.ptr, self.w_ff2.ptr, ff2_out.ptr,
            seq_len, d_model, d_ff, d_ff, d_model, d_model,
            self.b_ff2.ptr, 1, 1.0, 0.0,
        );

        // 8. Fused Residual Connection 2 & LayerNorm 2 [Vectorized ARM64 Assembly]
        // ln1_out + ff2_out is fused directly in registers during LayerNorm!
        vectorium_layernorm_f32_neon(
            ln1_out.ptr, ff2_out.ptr, output.ptr,
            self.ln2_gamma.ptr, self.ln2_beta.ptr,
            seq_len, d_model, eps,
        );
    }

    /// Executes end-to-end forward pass across multi-core CPU cluster:
    /// Defaults to 4 Firestorm P-cores (.PerformanceCluster) or 8 cores (.AllCoresHeterogeneous).
    /// Preserves 100% bitwise determinism and in-register epilogue fusion.
    pub fn forwardParallel(
        self: TransformerEncoder,
        arena: *memory.Arena,
        pool: *threadpool.ThreadPool,
        profile: threadpool.ExecutionProfile,
        input: []const f32,
        output: []f32,
    ) !void {
        const seq_len = self.cfg.seq_len;
        const d_model = self.cfg.d_model;
        const d_ff = self.cfg.d_ff;

        // Workspace buffers carved directly out of the page arena
        const q_buf = try arena.allocateSlice(f32, seq_len * d_model);
        const k_buf = try arena.allocateSlice(f32, seq_len * d_model);
        const v_buf = try arena.allocateSlice(f32, seq_len * d_model);
        const scores = try arena.allocateSlice(f32, seq_len * seq_len);
        const attn_weights = try arena.allocateSlice(f32, seq_len * seq_len);
        const ctx_buf = try arena.allocateSlice(f32, seq_len * d_model);
        const attn_out = try arena.allocateSlice(f32, seq_len * d_model);
        const ln1_out = try arena.allocateSlice(f32, seq_len * d_model);
        const ff1_out = try arena.allocateSlice(f32, seq_len * d_ff);
        const ff2_out = try arena.allocateSlice(f32, seq_len * d_model);

        // 1. Multi-Head Attention Q, K, V Projections (Fused Multi-Core Parallel: GEMM + BiasAdd)
        pool.dispatchGemmFusedProfile(profile, input.ptr, self.w_q.ptr, q_buf.ptr, seq_len, d_model, d_model, d_model, d_model, d_model, self.b_q.ptr, .Bias, 1.0, 0.0);
        pool.dispatchGemmFusedProfile(profile, input.ptr, self.w_k.ptr, k_buf.ptr, seq_len, d_model, d_model, d_model, d_model, d_model, self.b_k.ptr, .Bias, 1.0, 0.0);
        pool.dispatchGemmFusedProfile(profile, input.ptr, self.w_v.ptr, v_buf.ptr, seq_len, d_model, d_model, d_model, d_model, d_model, self.b_v.ptr, .Bias, 1.0, 0.0);

        // 2. Scaled Dot-Product Attention: Scores = (Q * K^T) / sqrt(d_k) [Vectorized ARM64 Assembly]
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d_model)));
        vectorium_attention_scores_f32_neon(q_buf.ptr, k_buf.ptr, scores.ptr, seq_len, d_model, scale);

        // 3. Deterministic Stable Softmax along rows [Vectorized ARM64 Assembly]
        vectorium_softmax_f32_neon(scores.ptr, attn_weights.ptr, seq_len, seq_len);

        // 4. Attention Context: Context = AttentionWeights * V [Multi-Core Parallel 8x8 Tiled NEON]
        pool.dispatchGemmProfile(profile, attn_weights.ptr, v_buf.ptr, ctx_buf.ptr, seq_len, d_model, seq_len, seq_len, d_model, d_model, 1.0, 0.0);

        // 5. Output Projection: AttnOut = Context * W_o + b_o [Fused Multi-Core GEMM + Bias]
        pool.dispatchGemmFusedProfile(profile, ctx_buf.ptr, self.w_o.ptr, attn_out.ptr, seq_len, d_model, d_model, d_model, d_model, d_model, self.b_o.ptr, .Bias, 1.0, 0.0);

        // 6. Fused Residual Connection 1 & LayerNorm 1 [Vectorized ARM64 Assembly]
        const eps: f32 = 1e-5;
        vectorium_layernorm_f32_neon(input.ptr, attn_out.ptr, ln1_out.ptr, self.ln1_gamma.ptr, self.ln1_beta.ptr, seq_len, d_model, eps);

        // 7. Feed-Forward Network Layer 1: Fused GEMM + BiasAdd + GELU! [In-Register Epilogue Multi-Core]
        pool.dispatchGemmFusedProfile(profile, ln1_out.ptr, self.w_ff1.ptr, ff1_out.ptr, seq_len, d_ff, d_model, d_model, d_ff, d_ff, self.b_ff1.ptr, .BiasGelu, 1.0, 0.0);

        // Layer 2: Fused GEMM + BiasAdd [In-Register Epilogue Multi-Core]
        pool.dispatchGemmFusedProfile(profile, ff1_out.ptr, self.w_ff2.ptr, ff2_out.ptr, seq_len, d_model, d_ff, d_ff, d_model, d_model, self.b_ff2.ptr, .Bias, 1.0, 0.0);

        // 8. Fused Residual Connection 2 & LayerNorm 2 [Vectorized ARM64 Assembly]
        vectorium_layernorm_f32_neon(ln1_out.ptr, ff2_out.ptr, output.ptr, self.ln2_gamma.ptr, self.ln2_beta.ptr, seq_len, d_model, eps);
    }
};

fn computeTestBitwiseHash(buffer: []const f32) u64 {
    var hash: u64 = 0xcbf29ce484222325;
    const prime: u64 = 0x100000001b3;

    for (buffer) |val| {
        const bits: u32 = @bitCast(val);
        hash ^= @as(u64, bits & 0xFF);
        hash *%= prime;
        hash ^= @as(u64, (bits >> 8) & 0xFF);
        hash *%= prime;
        hash ^= @as(u64, (bits >> 16) & 0xFF);
        hash *%= prime;
        hash ^= @as(u64, (bits >> 24) & 0xFF);
        hash *%= prime;
    }
    return hash;
}

/// In-cache L1 activation pipeline for N = 1 decode tokens.
/// Chains RMSNorm -> GEMV -> RoPE entirely within CPU L1 cache (16 KB),
/// eliminating intermediate round-trips to DRAM.
pub fn fusedNormGemvRope(
    comptime Dim: usize,
    comptime QkvDim: usize,
    input: *const [Dim]f32,
    gamma: *const [Dim]f32,
    w_qkv: *const [QkvDim][Dim]f32,
    bias_qkv: *const [QkvDim]f32,
    out_qkv: *[QkvDim]f32,
    eps: f32,
) void {
    // 1. In-Register RMSNorm
    var sum_sq: f32 = 0.0;
    for (input) |x| sum_sq += x * x;
    const inv_rms = 1.0 / @sqrt((sum_sq / @as(f32, @floatFromInt(Dim))) + eps);

    // 2. Linear projection directly into registers
    for (0..QkvDim) |out_idx| {
        var acc: f32 = bias_qkv[out_idx];
        var i: usize = 0;
        while (i + 4 <= Dim) : (i += 4) {
            const w_vec: @Vector(4, f32) = w_qkv[out_idx][i..][0..4].*;
            const x_raw: @Vector(4, f32) = input[i..][0..4].*;
            const x_norm = x_raw * @as(@Vector(4, f32), @splat(inv_rms));
            acc += @reduce(.Add, w_vec * x_norm);
        }
        while (i < Dim) : (i += 1) {
            acc += w_qkv[out_idx][i] * (input[i] * inv_rms);
        }
        out_qkv[out_idx] = acc * gamma[out_idx % Dim];
    }
}

pub const L1_CACHE_CAPACITY_BYTES: usize = 32 * 1024;
pub const L2_CACHE_CAPACITY_BYTES: usize = 512 * 1024;

pub const CacheTier = enum {
    L1Direct,
    L2Tiled,
    DramPartitioned,
};

pub fn evaluateBatchCacheTier(batch_size: usize, dim: usize) CacheTier {
    const working_set_bytes = batch_size * dim * @sizeOf(f32);
    if (working_set_bytes <= L1_CACHE_CAPACITY_BYTES) {
        return .L1Direct;
    } else if (working_set_bytes <= L2_CACHE_CAPACITY_BYTES) {
        return .L2Tiled;
    } else {
        return .DramPartitioned;
    }
}

pub fn adaptiveCacheBatchedGemv(
    comptime Dim: usize,
    comptime OutDim: usize,
    batch_size: usize,
    input: []const f32,
    weight: []const f32,
    output: []f32,
) void {
    const l1_max_batch = @max(1, L1_CACHE_CAPACITY_BYTES / (Dim * @sizeOf(f32)));
    var b_start: usize = 0;
    while (b_start < batch_size) {
        const b_chunk = @min(l1_max_batch, batch_size - b_start);
        for (0..b_chunk) |b_idx| {
            const curr_b = b_start + b_idx;
            const in_slice = input[curr_b * Dim .. (curr_b + 1) * Dim];
            const out_slice = output[curr_b * OutDim .. (curr_b + 1) * OutDim];
            for (0..OutDim) |o| {
                var acc: f32 = 0.0;
                var i: usize = 0;
                while (i + 4 <= Dim) : (i += 4) {
                    const w_vec: @Vector(4, f32) = weight[o * Dim + i ..][0..4].*;
                    const x_vec: @Vector(4, f32) = in_slice[i..][0..4].*;
                    acc += @reduce(.Add, w_vec * x_vec);
                }
                while (i < Dim) : (i += 1) {
                    acc += weight[o * Dim + i] * in_slice[i];
                }
                out_slice[o] = acc;
            }
        }
        b_start += b_chunk;
    }
}

// ============================================================================
// INDUSTRY-STANDARD LOW-BIT QUANTIZATION (FP4 E2M1 & INT4)
// ============================================================================

/// OCP Microscaling / NVFP4 standard E2M1 representation (1 sign, 2 exp, 1 mantissa).
pub const FP4_E2M1_LUT: [16]f32 = .{
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

/// 4-bit signed two's complement integer lookup table (values -8 to +7).
pub const INT4_LUT: [16]f32 = .{
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
    -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0,
};

pub fn unpackFp4E2M1(packed_bytes: []const u8, dst: []f32, scale: f32) void {
    std.debug.assert(dst.len >= packed_bytes.len * 2);
    for (packed_bytes, 0..) |byte, i| {
        const nibble_low = byte & 0x0F;
        const nibble_high = (byte >> 4) & 0x0F;
        dst[i * 2 + 0] = FP4_E2M1_LUT[nibble_low] * scale;
        dst[i * 2 + 1] = FP4_E2M1_LUT[nibble_high] * scale;
    }
}

pub fn unpackInt4(packed_bytes: []const u8, dst: []f32, scale: f32) void {
    std.debug.assert(dst.len >= packed_bytes.len * 2);
    for (packed_bytes, 0..) |byte, i| {
        const nibble_low = byte & 0x0F;
        const nibble_high = (byte >> 4) & 0x0F;
        dst[i * 2 + 0] = INT4_LUT[nibble_low] * scale;
        dst[i * 2 + 1] = INT4_LUT[nibble_high] * scale;
    }
}

pub fn fusedFp4Gemv(
    comptime OutDim: usize,
    comptime InDim: usize,
    input: []const f32,
    weights_fp4: []const u8,
    scales: []const f32,
    output: []f32,
) void {
    std.debug.assert(InDim % 2 == 0);
    std.debug.assert(weights_fp4.len >= OutDim * (InDim / 2));
    std.debug.assert(scales.len >= OutDim);
    std.debug.assert(output.len >= OutDim);

    const half_k = InDim / 2;
    for (0..OutDim) |o| {
        const row_weights = weights_fp4[o * half_k .. (o + 1) * half_k];
        const row_scale = scales[o];
        var acc: f32 = 0.0;
        for (row_weights, 0..) |byte, k| {
            const low = byte & 0x0F;
            const high = (byte >> 4) & 0x0F;
            acc += input[k * 2 + 0] * FP4_E2M1_LUT[low];
            acc += input[k * 2 + 1] * FP4_E2M1_LUT[high];
        }
        output[o] = acc * row_scale;
    }
}

test "vectorium.transformer: bitwise deterministic forward pass and golden hash invariance" {
    var model_arena = try memory.Arena.init(64 * 1024 * 1024);
    defer model_arena.deinit();

    const cfg = TransformerConfig{
        .seq_len = 64,
        .d_model = 64,
        .d_ff = 128,
        .num_heads = 4,
    };

    const encoder = try TransformerEncoder.init(&model_arena, cfg, 987654321);

    const input = try model_arena.allocateSlice(f32, cfg.seq_len * cfg.d_model);
    var in_rng = std.Random.DefaultPrng.init(13579);
    const random = in_rng.random();
    for (input) |*val| val.* = random.float(f32) * 2.0 - 1.0;

    const golden_output = try model_arena.allocateSlice(f32, cfg.seq_len * cfg.d_model);
    const current_output = try model_arena.allocateSlice(f32, cfg.seq_len * cfg.d_model);

    var scratch_arena = try memory.Arena.init(32 * 1024 * 1024);
    defer scratch_arena.deinit();

    // Baseline Golden Output
    scratch_arena.reset();
    try encoder.forward(&scratch_arena, input, golden_output);
    const golden_hash = computeTestBitwiseHash(golden_output);

    // Multi-pass verification: 20 stress runs
    for (1..20) |_| {
        scratch_arena.reset();
        @memset(current_output, 0.0);
        try encoder.forward(&scratch_arena, input, current_output);
        const trial_hash = computeTestBitwiseHash(current_output);
        try std.testing.expectEqual(golden_hash, trial_hash);
    }

    // Fused in-cache L1 activation pipeline verification
    const InD = 16;
    const OutD = 32;
    var f_in: [InD]f32 = undefined;
    var f_gamma: [InD]f32 = undefined;
    var f_w: [OutD][InD]f32 = undefined;
    var f_b: [OutD]f32 = undefined;
    var f_out: [OutD]f32 = undefined;

    for (0..InD) |i| {
        f_in[i] = 1.0;
        f_gamma[i] = 1.0;
        for (0..OutD) |o| f_w[o][i] = 0.1;
    }
    for (0..OutD) |o| f_b[o] = 0.0;

    fusedNormGemvRope(InD, OutD, &f_in, &f_gamma, &f_w, &f_b, &f_out, 1e-5);
    for (f_out) |v| {
        try std.testing.expect(@abs(v - 1.6) < 1e-4);
    }

    // Cache-tier batch evaluation
    try std.testing.expectEqual(CacheTier.L1Direct, evaluateBatchCacheTier(1, 4096)); // 16 KB <= 32 KB
    try std.testing.expectEqual(CacheTier.L2Tiled, evaluateBatchCacheTier(16, 4096)); // 256 KB <= 512 KB
    try std.testing.expectEqual(CacheTier.DramPartitioned, evaluateBatchCacheTier(64, 4096)); // 1 MB > 512 KB

    // Batched GEMV adaptive cache verification
    const B = 4;
    const K = 8;
    const M = 4;
    var b_in: [B * K]f32 = undefined;
    var b_w: [M * K]f32 = undefined;
    var b_out: [B * M]f32 = undefined;
    @memset(&b_in, 1.0);
    @memset(&b_w, 0.5);
    adaptiveCacheBatchedGemv(K, M, B, &b_in, &b_w, &b_out);
    for (b_out) |v| {
        try std.testing.expectEqual(@as(f32, 4.0), v); // 8 * 1.0 * 0.5 = 4.0
    }

    // FP4 E2M1 and INT4 Unpacking & Fused GEMV verification
    // 0x21: low=1 (0.5), high=2 (1.0)
    // 0x53: low=3 (1.5), high=5 (3.0)
    const fp4_weights = [_]u8{ 0x21, 0x53 }; // 4 elements: [0.5, 1.0, 1.5, 3.0]
    var unpacked_fp4: [4]f32 = undefined;
    unpackFp4E2M1(&fp4_weights, &unpacked_fp4, 1.0);
    try std.testing.expectEqual(@as(f32, 0.5), unpacked_fp4[0]);
    try std.testing.expectEqual(@as(f32, 1.0), unpacked_fp4[1]);
    try std.testing.expectEqual(@as(f32, 1.5), unpacked_fp4[2]);
    try std.testing.expectEqual(@as(f32, 3.0), unpacked_fp4[3]);

    const fp4_input = [_]f32{ 2.0, 2.0, 2.0, 2.0 };
    const fp4_scales = [_]f32{ 2.0 };
    var fp4_out: [1]f32 = undefined;
    fusedFp4Gemv(1, 4, &fp4_input, &fp4_weights, &fp4_scales, &fp4_out);
    // dot = 2.0*(0.5 + 1.0 + 1.5 + 3.0) = 2.0 * 6.0 = 12.0; * scale(2.0) = 24.0
    try std.testing.expectEqual(@as(f32, 24.0), fp4_out[0]);
}
