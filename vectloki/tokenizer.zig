const std = @import("std");

pub const SpecialTokens = struct {
    bos_id: u32 = 1,
    eos_id: u32 = 2,
    pad_id: u32 = 0,
    unk_id: u32 = 3,
};

pub const Tokenizer = struct {
    vocab: [][]const u8,
    token_to_id: std.StringHashMap(u32),
    special: SpecialTokens,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, special: SpecialTokens) Tokenizer {
        return Tokenizer{
            .vocab = &[_][]const u8{},
            .token_to_id = std.StringHashMap(u32).init(allocator),
            .special = special,
            .allocator = allocator,
        };
    }

    pub fn initWithVocab(allocator: std.mem.Allocator, tokens: []const []const u8, special: SpecialTokens) !Tokenizer {
        var self = Tokenizer.init(allocator, special);
        const vocab_copy = try allocator.alloc([]const u8, tokens.len);
        for (tokens, 0..) |t, i| {
            vocab_copy[i] = t;
            try self.token_to_id.put(t, @intCast(i));
        }
        self.vocab = vocab_copy;
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.token_to_id.deinit();
        if (self.vocab.len > 0) {
            self.allocator.free(self.vocab);
        }
    }

    pub fn tokenCount(self: *const Tokenizer) usize {
        return self.vocab.len;
    }

    pub fn idToToken(self: *const Tokenizer, id: u32) ?[]const u8 {
        if (id < self.vocab.len) {
            return self.vocab[id];
        }
        return null;
    }

    pub fn tokenToId(self: *const Tokenizer, token_str: []const u8) ?u32 {
        return self.token_to_id.get(token_str);
    }

    /// Encodes UTF-8 text into a slice of token IDs using greedy longest-match & byte fallback.
    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        var result: std.ArrayList(u32) = .empty;
        defer result.deinit(allocator);

        var idx: usize = 0;
        while (idx < text.len) {
            var matched_len: usize = 0;
            var matched_id: ?u32 = null;

            // Longest prefix match against vocabulary
            const max_search = @min(32, text.len - idx);
            var len = max_search;
            while (len > 0) : (len -= 1) {
                const slice = text[idx .. idx + len];
                if (self.token_to_id.get(slice)) |tid| {
                    matched_len = len;
                    matched_id = tid;
                    break;
                }
            }

            if (matched_id) |tid| {
                try result.append(allocator, tid);
                idx += matched_len;
            } else {
                // Byte fallback
                const byte_val = text[idx];
                var byte_buf: [6]u8 = undefined;
                const byte_str = std.fmt.bufPrint(&byte_buf, "<0x{X:0>2}>", .{byte_val}) catch "<unk>";
                if (self.token_to_id.get(byte_str)) |byte_id| {
                    try result.append(allocator, byte_id);
                } else {
                    try result.append(allocator, self.special.unk_id);
                }
                idx += 1;
            }
        }

        return try result.toOwnedSlice(allocator);
    }

    /// Decodes a single token ID into its text representation, expanding byte tokens `<0x..>` if present.
    pub fn decodeToken(self: *const Tokenizer, id: u32, buf: *[8]u8) []const u8 {
        const raw = self.idToToken(id) orelse return "";
        if (raw.len == 6 and std.mem.startsWith(u8, raw, "<0x") and raw[5] == '>') {
            const hex_slice = raw[3..5];
            if (std.fmt.parseInt(u8, hex_slice, 16)) |b| {
                buf[0] = b;
                return buf[0..1];
            } else |_| {}
        }
        return raw;
    }

    /// Decodes a slice of token IDs into an allocated UTF-8 string.
    pub fn decodeSequence(self: *const Tokenizer, allocator: std.mem.Allocator, tokens: []const u32) ![]u8 {
        var str: std.ArrayList(u8) = .empty;
        defer str.deinit(allocator);

        var byte_buf: [8]u8 = undefined;
        for (tokens) |tid| {
            if (tid == self.special.bos_id or tid == self.special.eos_id or tid == self.special.pad_id) {
                continue;
            }
            const piece = self.decodeToken(tid, &byte_buf);
            try str.appendSlice(allocator, piece);
        }

        return try str.toOwnedSlice(allocator);
    }

    /// Formats user prompt into standard ChatML template:
    /// <|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n
    pub fn formatChatPrompt(allocator: std.mem.Allocator, system_prompt: ?[]const u8, user_input: []const u8) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(allocator);

        if (system_prompt) |sys| {
            try out.appendSlice(allocator, "<|im_start|>system\n");
            try out.appendSlice(allocator, sys);
            try out.appendSlice(allocator, "<|im_end|>\n");
        }

        try out.appendSlice(allocator, "<|im_start|>user\n");
        try out.appendSlice(allocator, user_input);
        try out.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n");

        return try out.toOwnedSlice(allocator);
    }
};

test "vectloki.tokenizer: vocabulary lookup, prefix encoding, byte-fallback, and ChatML formatting" {
    const allocator = std.testing.allocator;

    const mock_tokens = [_][]const u8{
        "<pad>", // 0
        "<s>", // 1 (BOS)
        "</s>", // 2 (EOS)
        "<unk>", // 3
        "Hello", // 4
        " ", // 5
        "world", // 6
        "!", // 7
        "vector", // 8
        "ia", // 9
        "<0x41>", // 10 ('A')
        "<0x42>", // 11 ('B')
    };

    var tok = try Tokenizer.initWithVocab(allocator, &mock_tokens, .{
        .bos_id = 1,
        .eos_id = 2,
        .pad_id = 0,
        .unk_id = 3,
    });
    defer tok.deinit();

    try std.testing.expectEqual(@as(usize, 12), tok.tokenCount());
    try std.testing.expectEqualStrings("Hello", tok.idToToken(4).?);
    try std.testing.expectEqual(@as(u32, 6), tok.tokenToId("world").?);

    // Test text encoding
    const encoded = try tok.encode(allocator, "Hello world!");
    defer allocator.free(encoded);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 4, 5, 6, 7 }, encoded);

    // Test byte fallback encoding for 'A' (0x41)
    const encoded_byte = try tok.encode(allocator, "A");
    defer allocator.free(encoded_byte);
    try std.testing.expectEqualSlices(u32, &[_]u32{10}, encoded_byte);

    // Test sequence decoding with byte fallback
    var byte_buf: [8]u8 = undefined;
    try std.testing.expectEqualStrings("A", tok.decodeToken(10, &byte_buf));

    const decoded = try tok.decodeSequence(allocator, &[_]u32{ 1, 4, 5, 6, 7, 2 });
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings("Hello world!", decoded);

    // Test ChatML formatting
    const formatted = try Tokenizer.formatChatPrompt(allocator, "You are a deterministic engine.", "Run test");
    defer allocator.free(formatted);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nYou are a deterministic engine.<|im_end|>\n<|im_start|>user\nRun test<|im_end|>\n<|im_start|>assistant\n",
        formatted,
    );
}
