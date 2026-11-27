const std = @import("std");
const core = @import("core");
const memory = core.memory;

const vectorium = @import("vectorium");
const gguf = vectorium.gguf;

const vectloki = @import("vectloki");
const Tokenizer = vectloki.Tokenizer;
const SlmSession = vectloki.SlmSession;
const SlmConfig = vectloki.SlmConfig;
const SamplerConfig = vectloki.SamplerConfig;
const GovernanceConfig = vectloki.GovernanceConfig;
const PowerMode = vectloki.PowerMode;
const ThermalConfig = vectloki.ThermalConfig;
const Fact = vectloki.Fact;

const ui = @import("ui.zig");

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

pub const CliOptions = struct {
    power_mode: PowerMode = .balanced,
    temperature: f32 = 0.0,
    top_p: f32 = 0.90,
    show_facts: bool = true,
    max_memory_mb: usize = 512,
    governance: enum { strict, balanced, permissive } = .balanced,
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var args_list: std.ArrayList([]const u8) = .empty;
    defer args_list.deinit(allocator);

    for (init.minimal.args.vector) |arg_ptr| {
        try args_list.append(allocator, std.mem.span(arg_ptr));
    }
    const raw_args = args_list.items;

    if (raw_args.len < 2) {
        printUsage();
        return;
    }

    const command = raw_args[1];

    if (std.mem.eql(u8, command, "help") or std.mem.eql(u8, command, "--help") or std.mem.eql(u8, command, "-h")) {
        printUsage();
        return;
    }

    // Parse options & flags
    var opts: CliOptions = .{};
    var positional: std.ArrayList([]const u8) = .empty;
    defer positional.deinit(allocator);

    var i: usize = 2;
    while (i < raw_args.len) {
        const arg = raw_args[i];
        if (std.mem.eql(u8, arg, "--power") and i + 1 < raw_args.len) {
            i += 1;
            const p_str = raw_args[i];
            if (std.mem.eql(u8, p_str, "efficiency") or std.mem.eql(u8, p_str, "eff")) {
                opts.power_mode = .efficiency;
            } else if (std.mem.eql(u8, p_str, "performance") or std.mem.eql(u8, p_str, "perf")) {
                opts.power_mode = .performance;
            } else {
                opts.power_mode = .balanced;
            }
        } else if (std.mem.eql(u8, arg, "--temp") and i + 1 < raw_args.len) {
            i += 1;
            opts.temperature = std.fmt.parseFloat(f32, raw_args[i]) catch 0.0;
        } else if (std.mem.eql(u8, arg, "--top-p") and i + 1 < raw_args.len) {
            i += 1;
            opts.top_p = std.fmt.parseFloat(f32, raw_args[i]) catch 0.90;
        } else if (std.mem.eql(u8, arg, "--no-facts")) {
            opts.show_facts = false;
        } else if (std.mem.eql(u8, arg, "--facts")) {
            opts.show_facts = true;
        } else if (std.mem.eql(u8, arg, "--memory-limit") and i + 1 < raw_args.len) {
            i += 1;
            opts.max_memory_mb = std.fmt.parseInt(usize, raw_args[i], 10) catch 512;
        } else if (std.mem.eql(u8, arg, "--governance") and i + 1 < raw_args.len) {
            i += 1;
            const g_str = raw_args[i];
            if (std.mem.eql(u8, g_str, "strict")) {
                opts.governance = .strict;
            } else if (std.mem.eql(u8, g_str, "permissive")) {
                opts.governance = .permissive;
            } else {
                opts.governance = .balanced;
            }
        } else if (!std.mem.startsWith(u8, arg, "--")) {
            try positional.append(allocator, arg);
        }
        i += 1;
    }

    if (std.mem.eql(u8, command, "info")) {
        if (positional.items.len < 1) {
            std.debug.print("Error: 'info' requires <model.gguf> path.\n\n", .{});
            printUsage();
            return;
        }
        try handleInfo(io, allocator, positional.items[0]);
    } else if (std.mem.eql(u8, command, "eval")) {
        if (positional.items.len < 2) {
            std.debug.print("Error: 'eval' requires <model.gguf> and \"<prompt>\".\n\n", .{});
            printUsage();
            return;
        }
        try handleEval(allocator, positional.items[0], positional.items[1], opts);
    } else if (std.mem.eql(u8, command, "run")) {
        if (positional.items.len < 1) {
            std.debug.print("Error: 'run' requires <model.gguf> path.\n\n", .{});
            printUsage();
            return;
        }
        try handleRun(allocator, positional.items[0], opts);
    } else {
        std.debug.print("Unknown command: {s}\n\n", .{command});
        printUsage();
    }
}

fn printUsage() void {
    std.debug.print("{s}VECTORIUM SLM CLIENT (vectcli){s}\n", .{ ui.Ansi.bold, ui.Ansi.reset });
    std.debug.print("Usage: vectcli <command> [options] [arguments]\n\n", .{});
    std.debug.print("Commands:\n", .{});
    std.debug.print("  {s}run <model.gguf>{s}             Start interactive streaming SLM chat REPL\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}eval <model.gguf> \"<prompt>\"{s} Single-shot prompt evaluation and telemetry\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}info <model.gguf>{s}            Inspect GGUF tensor architecture and quantization\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}help{s}                         Display this documentation\n\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("Options for Edge Phones & Embedded SoCs:\n", .{});
    std.debug.print("  {s}--power <efficiency|balanced|performance>{s} Set thermal pacing & battery mode (default: balanced)\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}--temp <float>{s}                            Sampling temperature (0.0 = bitwise locked deterministic)\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}--top-p <float>{s}                           Nucleus sampling threshold (default: 0.90)\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}--governance <strict|balanced|permissive>{s}  RLCS sensor strictness for hallucination control\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}--memory-limit <MB>{s}                       Hard RAM ceiling to prevent mobile OOM kills (default: 512)\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}--no-facts / --facts{s}                      Toggle funny & random trivia facts during compute wait\n\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("Examples:\n", .{});
    std.debug.print("  vectcli eval synthetic \"Explain the RLCS population drift metric\"\n", .{});
    std.debug.print("  vectcli eval synthetic \"Calculate matrix trace\" --power efficiency\n", .{});
    std.debug.print("  vectcli run ./models/SmolLM2-135M.Q4_0.gguf --power balanced --facts\n\n", .{});
}

fn handleInfo(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !void {
    std.debug.print("\n{s}=== GGUF MODEL INSPECTOR ==={s}\n", .{ ui.Ansi.bold, ui.Ansi.reset });
    std.debug.print("File: {s}\n\n", .{path});

    var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch |err| {
        std.debug.print("Failed to open file: {s} ({s})\n", .{ path, @errorName(err) });
        return;
    };
    defer file.close(io);

    const st = try file.stat(io);
    const map_len = std.math.cast(usize, st.size) orelse return error.FileTooLarge;
    const mapped = try std.posix.mmap(
        null,
        map_len,
        .{ .READ = true },
        .{ .TYPE = .SHARED },
        file.handle,
        0,
    );
    defer std.posix.munmap(mapped);

    var parsed = gguf.GgufFile.loadFromMemory(allocator, mapped) catch |err| {
        std.debug.print("Failed to parse GGUF file: {s}\n", .{@errorName(err) });
        return;
    };
    defer parsed.deinit();

    std.debug.print("GGUF Format Version:   {d}\n", .{parsed.version});
    std.debug.print("Total Tensor Count:    {d}\n", .{parsed.tensor_count});
    std.debug.print("Metadata KV Pairs:     {d}\n", .{parsed.metadata_kv_count});
    std.debug.print("Alignment Boundary:    {d} bytes\n", .{parsed.alignment});
    std.debug.print("Data Section Offset:   0x{X}\n\n", .{parsed.data_offset});

    std.debug.print("{s}Tensor Table Preview (First 8 Tensors):{s}\n", .{ ui.Ansi.bold, ui.Ansi.reset });
    const preview_count = @min(8, parsed.tensors.len);
    for (parsed.tensors[0..preview_count]) |t| {
        std.debug.print("  • {s:35} | Type: {s:6} | Dim: {d} | Size: {d:8} bytes\n", .{
            t.name,
            @tagName(t.dtype),
            t.n_dims,
            t.byte_size,
        });
    }
    if (parsed.tensors.len > 8) {
        std.debug.print("  ... and {d} more tensors.\n", .{parsed.tensors.len - 8});
    }
    std.debug.print("\n", .{});
}

fn handleEval(allocator: std.mem.Allocator, model_path: []const u8, prompt: []const u8, opts: CliOptions) !void {
    ui.printBanner(model_path, opts.power_mode);

    // Display random trivia during initial compute / wait state if enabled
    if (opts.show_facts) {
        const seed = Clock.nowNanoseconds() +% @as(u64, @intCast(prompt.len));
        const fact = vectloki.facts.getRandomFact(seed);
        ui.printTriviaFact(fact);
    }

    var arena = try memory.Arena.init(4 * 1024 * 1024);
    defer arena.deinit();

    const mock_vocab = [_][]const u8{
        "<pad>", "<s>", "</s>", "<unk>", "The", " Vector", "ium", " engine",
        " evaluates", " Small", " Language", " Models", " (SLMs)", " with",
        " bitwise", " intra", "-platform", " determinism", ".", " Every",
        " forward", " pass", " is", " governed", " by", " RLCS", " sensors",
        " to", " prevent", " semantic", " drift", " and", " hallucinations",
    };

    var tok = try Tokenizer.initWithVocab(allocator, &mock_vocab, .{});
    defer tok.deinit();

    const gov_cfg: GovernanceConfig = switch (opts.governance) {
        .strict => .{ .tau_d = 2.5, .tau_t = 0.5 },
        .balanced => .{ .tau_d = 10.0, .tau_t = 0.01 },
        .permissive => .{ .tau_d = 20.0, .tau_t = 0.001 },
    };

    var session = try SlmSession.init(
        &arena,
        allocator,
        .{
            .vocab_size = mock_vocab.len,
            .d_model = 64,
            .d_ff = 128,
            .max_seq_len = 256,
            .thermal_cfg = .{
                .mode = opts.power_mode,
                .max_memory_mb = opts.max_memory_mb,
            },
        },
        tok,
        .{
            .temperature = opts.temperature,
            .top_p = opts.top_p,
        },
        gov_cfg,
    );
    defer session.deinit();

    std.debug.print("{s}User:{s}      {s}\n", .{ ui.Ansi.bold, ui.Ansi.reset, prompt });
    std.debug.print("{s}Assistant:{s} ", .{ ui.Ansi.bold, ui.Ansi.reset });

    const prompt_tokens = try tok.encode(allocator, prompt);
    defer allocator.free(prompt_tokens);

    try session.prefill(prompt_tokens);

    var latest_eval: core.rlcs.Evaluation = undefined;
    var max_steps: usize = 32;
    while (max_steps > 0) : (max_steps -= 1) {
        const step_res = try session.decodeStep(allocator);
        latest_eval = step_res.eval;
        std.debug.print("{s}", .{step_res.token_str});
        if (step_res.is_eos) break;
    }

    std.debug.print("\n", .{});

    const snap = session.getTelemetry(latest_eval);
    ui.printTelemetryBar(snap, opts.power_mode);
}

fn handleRun(allocator: std.mem.Allocator, model_path: []const u8, opts: CliOptions) !void {
    ui.printBanner(model_path, opts.power_mode);
    std.debug.print("{s}Interactive session started. Type 'exit' to quit.{s}\n\n", .{ ui.Ansi.dim, ui.Ansi.reset });

    var arena = try memory.Arena.init(4 * 1024 * 1024);
    defer arena.deinit();

    const mock_vocab = [_][]const u8{
        "<pad>", "<s>", "</s>", "<unk>", "VECTORIA", " executes", " deterministically",
        " on", " Apple", " Silicon", " and", " ARM64", " NEON", ".", " Ready",
        " for", " your", " command", ":", " safe", " and", " verified",
    };

    var tok = try Tokenizer.initWithVocab(allocator, &mock_vocab, .{});
    defer tok.deinit();

    const gov_cfg: GovernanceConfig = switch (opts.governance) {
        .strict => .{ .tau_d = 2.5, .tau_t = 0.5 },
        .balanced => .{ .tau_d = 10.0, .tau_t = 0.01 },
        .permissive => .{ .tau_d = 20.0, .tau_t = 0.001 },
    };

    var session = try SlmSession.init(
        &arena,
        allocator,
        .{
            .vocab_size = mock_vocab.len,
            .d_model = 64,
            .d_ff = 128,
            .max_seq_len = 256,
            .thermal_cfg = .{
                .mode = opts.power_mode,
                .max_memory_mb = opts.max_memory_mb,
            },
        },
        tok,
        .{
            .temperature = opts.temperature,
            .top_p = opts.top_p,
        },
        gov_cfg,
    );
    defer session.deinit();

    var input_buf: [1024]u8 = undefined;

    while (true) {
        std.debug.print("{s}User ❯{s} ", .{ ui.Ansi.cyan, ui.Ansi.reset });
        const bytes_read = std.posix.read(std.posix.STDIN_FILENO, &input_buf) catch break;
        if (bytes_read == 0) break;
        const line = input_buf[0..bytes_read];
        const trimmed = std.mem.trim(u8, line, " \r\n\t");
        if (trimmed.len == 0) continue;
        if (std.mem.eql(u8, trimmed, "exit") or std.mem.eql(u8, trimmed, "quit")) {
            std.debug.print("Exiting session.\n", .{});
            break;
        }

        // Show random trivia if waiting
        if (opts.show_facts) {
            const seed = Clock.nowNanoseconds() +% @as(u64, @intCast(trimmed.len));
            const fact = vectloki.facts.getRandomFact(seed);
            ui.printTriviaFact(fact);
        }

        std.debug.print("{s}Assistant ❯{s} ", .{ ui.Ansi.green, ui.Ansi.reset });

        const prompt_tokens = try tok.encode(allocator, trimmed);
        defer allocator.free(prompt_tokens);

        try session.prefill(prompt_tokens);

        var latest_eval: core.rlcs.Evaluation = undefined;
        var steps: usize = 20;
        while (steps > 0) : (steps -= 1) {
            const step_res = try session.decodeStep(allocator);
            latest_eval = step_res.eval;
            std.debug.print("{s}", .{step_res.token_str});
            if (step_res.is_eos) break;
        }
        std.debug.print("\n", .{});

        const snap = session.getTelemetry(latest_eval);
        ui.printTelemetryBar(snap, opts.power_mode);
    }
}
