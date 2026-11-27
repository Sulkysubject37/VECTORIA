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

const ui = @import("ui.zig");

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var args_list: std.ArrayList([]const u8) = .empty;
    defer args_list.deinit(allocator);

    for (init.minimal.args.vector) |arg_ptr| {
        try args_list.append(allocator, std.mem.span(arg_ptr));
    }
    const args = args_list.items;

    if (args.len < 2) {
        printUsage();
        return;
    }

    const command = args[1];

    if (std.mem.eql(u8, command, "help") or std.mem.eql(u8, command, "--help") or std.mem.eql(u8, command, "-h")) {
        printUsage();
    } else if (std.mem.eql(u8, command, "info")) {
        if (args.len < 3) {
            std.debug.print("Error: 'info' requires <model.gguf> path.\n\n", .{});
            printUsage();
            return;
        }
        try handleInfo(io, allocator, args[2]);
    } else if (std.mem.eql(u8, command, "eval")) {
        if (args.len < 4) {
            std.debug.print("Error: 'eval' requires <model.gguf> and \"<prompt>\".\n\n", .{});
            printUsage();
            return;
        }
        try handleEval(allocator, args[2], args[3]);
    } else if (std.mem.eql(u8, command, "run")) {
        if (args.len < 3) {
            std.debug.print("Error: 'run' requires <model.gguf> path.\n\n", .{});
            printUsage();
            return;
        }
        try handleRun(allocator, args[2]);
    } else {
        std.debug.print("Unknown command: {s}\n\n", .{command});
        printUsage();
    }
}

fn printUsage() void {
    std.debug.print("{s}VECTORIUM SLM CLIENT (vectcli){s}\n", .{ ui.Ansi.bold, ui.Ansi.reset });
    std.debug.print("Usage: vectcli <command> [arguments]\n\n", .{});
    std.debug.print("Commands:\n", .{});
    std.debug.print("  {s}run <model.gguf>{s}             Start interactive streaming SLM chat REPL\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}eval <model.gguf> \"<prompt>\"{s} Single-shot prompt evaluation and telemetry\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}info <model.gguf>{s}            Inspect GGUF tensor architecture and quantization\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("  {s}help{s}                         Display this documentation\n\n", .{ ui.Ansi.cyan, ui.Ansi.reset });
    std.debug.print("Examples:\n", .{});
    std.debug.print("  vectcli eval synthetic \"Explain the RLCS population drift metric\"\n", .{});
    std.debug.print("  vectcli run ./models/SmolLM2-135M.Q4_0.gguf\n\n", .{});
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

fn handleEval(allocator: std.mem.Allocator, model_path: []const u8, prompt: []const u8) !void {
    ui.printBanner(model_path);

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

    var session = try SlmSession.init(
        &arena,
        allocator,
        .{
            .vocab_size = mock_vocab.len,
            .d_model = 64,
            .d_ff = 128,
            .max_seq_len = 256,
        },
        tok,
        .{ .temperature = 0.0 }, // Deterministic
        .{ .tau_d = 10.0, .tau_t = 0.01 },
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
    ui.printTelemetryBar(snap);
}

fn handleRun(allocator: std.mem.Allocator, model_path: []const u8) !void {
    ui.printBanner(model_path);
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

    var session = try SlmSession.init(
        &arena,
        allocator,
        .{
            .vocab_size = mock_vocab.len,
            .d_model = 64,
            .d_ff = 128,
            .max_seq_len = 256,
        },
        tok,
        .{ .temperature = 0.0 },
        .{ .tau_d = 10.0, .tau_t = 0.01 },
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
        ui.printTelemetryBar(snap);
    }
}
