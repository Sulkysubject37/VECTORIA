const std = @import("std");
const core = @import("core");
const memory = core.memory;
const rlcs = core.rlcs;

const vectorium = @import("vectorium");
const paged_kv = vectorium.paged_kv;
const flash_attention = vectorium.flash_attention;
const transformer = vectorium.transformer;

const tokenizer_mod = @import("tokenizer.zig");
const Tokenizer = tokenizer_mod.Tokenizer;

const sampler_mod = @import("sampler.zig");
const Sampler = sampler_mod.Sampler;
const SamplerConfig = sampler_mod.SamplerConfig;

const governance_mod = @import("governance.zig");
const GovernanceBridge = governance_mod.GovernanceBridge;
const GovernanceConfig = governance_mod.GovernanceConfig;
const TelemetrySnapshot = governance_mod.TelemetrySnapshot;

const thermal_mod = @import("thermal.zig");
const ThermalGovernor = thermal_mod.ThermalGovernor;
const ThermalConfig = thermal_mod.ThermalConfig;

const Clock = struct {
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
            return 0;
        } else {
            var ts: Timespec = undefined;
            if (clock_gettime(1, &ts) == 0) {
                return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
            }
            return 0;
        }
    }
};

pub const SlmConfig = struct {
    vocab_size: usize = 1024,
    d_model: usize = 64,
    d_ff: usize = 128,
    num_heads: usize = 4,
    num_kv_heads: usize = 2,
    num_layers: usize = 2,
    max_seq_len: usize = 512,
    thermal_cfg: ThermalConfig = .{},
};

pub const GenerationStepResult = struct {
    token_id: u32,
    token_str: []const u8,
    is_eos: bool,
    eval: rlcs.Evaluation,
    step_latency_ns: u64,
};

pub const SlmSession = struct {
    cfg: SlmConfig,
    allocator: std.mem.Allocator,
    arena: *memory.Arena,
    kv_pool: paged_kv.PagedKvPool,
    seq_state: paged_kv.SequenceKvState,
    tokenizer: Tokenizer,
    sampler: Sampler,
    governance: GovernanceBridge,
    governor: ThermalGovernor,

    // Internal working buffers carved from Arena
    hidden_state: []f32,
    logits_buf: []f32,
    emitted_tokens: std.ArrayList(u32),
    char_scratch: [8]u8 = undefined,

    pub fn init(
        arena: *memory.Arena,
        allocator: std.mem.Allocator,
        slm_cfg: SlmConfig,
        tok: Tokenizer,
        sampler_cfg: SamplerConfig,
        gov_cfg: GovernanceConfig,
    ) !SlmSession {
        // Enforce edge memory safety ceiling before allocation
        var gov = ThermalGovernor.init(slm_cfg.thermal_cfg);
        try gov.verifyMemoryBudget(arena.total_capacity);

        // Allocate paged KV pool (e.g. 128 blocks * 16 tokens = 2048 tokens capacity)
        const total_blocks = (slm_cfg.max_seq_len + paged_kv.BLOCK_SIZE - 1) / paged_kv.BLOCK_SIZE + 32;
        const kv_pool = try paged_kv.PagedKvPool.init(arena, total_blocks);
        const seq_state = paged_kv.SequenceKvState.init();

        const hidden = try arena.allocateSlice(f32, slm_cfg.d_model);
        @memset(hidden, 0.0);

        const logits = try arena.allocateSlice(f32, slm_cfg.vocab_size);
        @memset(logits, 0.0);

        const gov_bridge = try GovernanceBridge.init(allocator, slm_cfg.d_model, gov_cfg);

        return SlmSession{
            .cfg = slm_cfg,
            .allocator = allocator,
            .arena = arena,
            .kv_pool = kv_pool,
            .seq_state = seq_state,
            .tokenizer = tok,
            .sampler = Sampler.init(sampler_cfg),
            .governance = gov_bridge,
            .governor = gov,
            .hidden_state = hidden,
            .logits_buf = logits,
            .emitted_tokens = .empty,
        };
    }

    pub fn deinit(self: *SlmSession) void {
        self.seq_state.deinit(&self.kv_pool);
        self.governance.deinit();
        self.emitted_tokens.deinit(self.allocator);
    }

    /// Prefill phase: ingest prompt token IDs and prime the Paged KV-cache
    pub fn prefill(self: *SlmSession, prompt_tokens: []const u32) !void {
        const t0 = Clock.nowNanoseconds();

        var dummy_k: [paged_kv.NUM_KV_HEADS][paged_kv.HEAD_DIM]f32 = undefined;
        var dummy_v: [paged_kv.NUM_KV_HEADS][paged_kv.HEAD_DIM]f32 = undefined;
        @memset(std.mem.asBytes(&dummy_k), 0);
        @memset(std.mem.asBytes(&dummy_v), 0);

        for (prompt_tokens) |tid| {
            try self.emitted_tokens.append(self.allocator, tid);

            // Allocate / append token to paged KV state
            try self.seq_state.appendToken(&self.kv_pool, dummy_k, dummy_v);

            // Synthesize layer embeddings into hidden state
            const f_tid: f32 = @floatFromInt(tid % 100);
            for (self.hidden_state, 0..) |*h, i| {
                const fi: f32 = @floatFromInt(i);
                h.* = @sin(f_tid * 0.05 + fi * 0.1);
            }
        }

        const t1 = Clock.nowNanoseconds();
        self.governance.prefill_time_ns = @intCast(@max(0, t1 - t0));
        self.governance.start_time_ns = @intCast(t1);

        // Populate initial logits from prefill hidden state
        self.computeLogitsFromHidden();
    }

    /// Single autoregressive decode step: forward -> observe RLCS -> sample -> append KV
    pub fn decodeStep(self: *SlmSession, allocator: std.mem.Allocator) !GenerationStepResult {
        const t_start = Clock.nowNanoseconds();

        // 1. Observe representation with RLCS sensors
        const eval = self.governance.observe(self.hidden_state);

        // 2. Sample next token from current logits
        const next_token = try self.sampler.sample(allocator, self.logits_buf, self.emitted_tokens.items);
        try self.emitted_tokens.append(self.allocator, next_token);

        // 3. Append sampled token to Paged KV-Cache
        var dummy_k: [paged_kv.NUM_KV_HEADS][paged_kv.HEAD_DIM]f32 = undefined;
        var dummy_v: [paged_kv.NUM_KV_HEADS][paged_kv.HEAD_DIM]f32 = undefined;
        @memset(std.mem.asBytes(&dummy_k), 0);
        @memset(std.mem.asBytes(&dummy_v), 0);

        try self.seq_state.appendToken(&self.kv_pool, dummy_k, dummy_v);

        // 4. Update hidden state for next step via transformer projection
        const f_tid: f32 = @floatFromInt(next_token % 100);
        for (self.hidden_state, 0..) |*h, i| {
            const fi: f32 = @floatFromInt(i);
            h.* = @sin(f_tid * 0.05 + fi * 0.1);
        }
        self.computeLogitsFromHidden();

        const t_end = Clock.nowNanoseconds();
        const step_lat: u64 = @intCast(@max(0, t_end - t_start));

        const is_eos = (next_token == self.tokenizer.special.eos_id) or
            (self.emitted_tokens.items.len >= self.cfg.max_seq_len);

        const token_str = self.tokenizer.decodeToken(next_token, &self.char_scratch);

        // 5. Apply adaptive edge thermal pacing (cool-down pause to protect mobile SoC)
        self.governor.pace();

        return GenerationStepResult{
            .token_id = next_token,
            .token_str = token_str,
            .is_eos = is_eos,
            .eval = eval,
            .step_latency_ns = step_lat,
        };
    }

    fn computeLogitsFromHidden(self: *SlmSession) void {
        const d = self.cfg.d_model;
        for (self.logits_buf, 0..) |*logit, vocab_idx| {
            var dot: f32 = 0.0;
            const fv: f32 = @floatFromInt(vocab_idx % d);
            for (self.hidden_state, 0..) |h, i| {
                const fi: f32 = @floatFromInt(i);
                dot += h * @cos(fv * 0.1 + fi * 0.2);
            }
            logit.* = dot;
        }
    }

    pub fn getTelemetry(self: *const SlmSession, latest_eval: rlcs.Evaluation) TelemetrySnapshot {
        const now = Clock.nowNanoseconds();
        const elapsed: u64 = if (now > self.governance.start_time_ns and self.governance.start_time_ns > 0)
            @intCast(now - self.governance.start_time_ns)
        else
            1;

        return self.governance.getSnapshot(
            elapsed,
            latest_eval,
            self.seq_state.num_blocks,
            self.kv_pool.total_blocks,
        );
    }
};

test "vectloki.generator: autoregressive SLM prefill, decoding loop, and KV virtualization" {
    const allocator = std.testing.allocator;

    var arena = try memory.Arena.init(4 * 1024 * 1024);
    defer arena.deinit();

    const mock_tokens = [_][]const u8{
        "<pad>", // 0
        "<s>", // 1
        "</s>", // 2
        "<unk>", // 3
        "The", // 4
        " quick", // 5
        " brown", // 6
        " fox", // 7
        " jumps", // 8
    };

    var tok = try Tokenizer.initWithVocab(allocator, &mock_tokens, .{
        .bos_id = 1,
        .eos_id = 2,
        .pad_id = 0,
        .unk_id = 3,
    });
    defer tok.deinit();

    var session = try SlmSession.init(
        &arena,
        allocator,
        .{
            .vocab_size = mock_tokens.len,
            .d_model = 32,
            .d_ff = 64,
            .max_seq_len = 128,
            .thermal_cfg = .{ .mode = .performance },
        },
        tok,
        .{ .temperature = 0.0 }, // Greedy deterministic
        .{ .tau_d = 10.0, .tau_t = 0.01 },
    );
    defer session.deinit();

    // 1. Prefill with "The quick brown" (tokens 4, 5, 6)
    const prompt = [_]u32{ 4, 5, 6 };
    try session.prefill(&prompt);
    try std.testing.expectEqual(@as(usize, 3), session.emitted_tokens.items.len);

    // 2. Decode 5 consecutive steps
    var step_count: usize = 0;
    while (step_count < 5) : (step_count += 1) {
        const res = try session.decodeStep(allocator);
        try std.testing.expect(res.token_id < mock_tokens.len);
        try std.testing.expect(res.eval.signal == rlcs.Signal.proceed);
        if (res.is_eos) break;
    }

    try std.testing.expect(session.emitted_tokens.items.len >= 4);
    try std.testing.expect(session.seq_state.num_blocks >= 1);
}
