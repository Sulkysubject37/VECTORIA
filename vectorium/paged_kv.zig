const std = @import("std");
const core = @import("core");
const memory = core.memory;

pub const BLOCK_SIZE: usize = 16;
pub const HEAD_DIM: usize = 64;
pub const NUM_KV_HEADS: usize = 4;

pub const PagedKvBlock = struct {
    k: [NUM_KV_HEADS][BLOCK_SIZE][HEAD_DIM]f32,
    v: [NUM_KV_HEADS][BLOCK_SIZE][HEAD_DIM]f32,
};

pub const PhysicalBlockId = u32;
pub const INVALID_BLOCK: PhysicalBlockId = std.math.maxInt(PhysicalBlockId);

pub const PagedKvPool = struct {
    blocks: []PagedKvBlock,
    free_stack: []PhysicalBlockId,
    free_count: usize,
    total_blocks: usize,

    pub fn init(arena: *memory.Arena, max_blocks: usize) !PagedKvPool {
        const blocks = try arena.allocateSlice(PagedKvBlock, max_blocks);
        const free_stack = try arena.allocateSlice(PhysicalBlockId, max_blocks);

        for (0..max_blocks) |i| {
            free_stack[i] = @intCast(max_blocks - 1 - i);
        }

        return PagedKvPool{
            .blocks = blocks,
            .free_stack = free_stack,
            .free_count = max_blocks,
            .total_blocks = max_blocks,
        };
    }

    pub fn allocateBlock(self: *PagedKvPool) ?PhysicalBlockId {
        if (self.free_count == 0) return null;
        self.free_count -= 1;
        return self.free_stack[self.free_count];
    }

    pub fn freeBlock(self: *PagedKvPool, block_id: PhysicalBlockId) void {
        std.debug.assert(block_id < self.total_blocks);
        std.debug.assert(self.free_count < self.total_blocks);
        self.free_stack[self.free_count] = block_id;
        self.free_count += 1;
    }

    pub fn getBlockPtr(self: *PagedKvPool, block_id: PhysicalBlockId) *PagedKvBlock {
        std.debug.assert(block_id < self.total_blocks);
        return &self.blocks[block_id];
    }
};

pub const MAX_BLOCKS_PER_SEQ: usize = 256; // 256 * 16 = 4096 tokens max

pub const SequenceKvState = struct {
    block_table: [MAX_BLOCKS_PER_SEQ]PhysicalBlockId,
    num_blocks: usize,
    current_token_count: usize,

    pub fn init() SequenceKvState {
        var table: [MAX_BLOCKS_PER_SEQ]PhysicalBlockId = undefined;
        @memset(&table, INVALID_BLOCK);
        return .{
            .block_table = table,
            .num_blocks = 0,
            .current_token_count = 0,
        };
    }

    pub fn appendToken(
        self: *SequenceKvState,
        pool: *PagedKvPool,
        k_heads: [NUM_KV_HEADS][HEAD_DIM]f32,
        v_heads: [NUM_KV_HEADS][HEAD_DIM]f32,
    ) !void {
        const token_idx = self.current_token_count;
        const logical_block = token_idx / BLOCK_SIZE;
        const intra_block_offset = token_idx % BLOCK_SIZE;

        if (logical_block >= MAX_BLOCKS_PER_SEQ) {
            return error.SequenceContextExceeded;
        }

        var phys_id = self.block_table[logical_block];
        if (phys_id == INVALID_BLOCK) {
            phys_id = pool.allocateBlock() orelse return error.OutOfKvMemory;
            self.block_table[logical_block] = phys_id;
            self.num_blocks += 1;
        }

        const block = pool.getBlockPtr(phys_id);
        for (0..NUM_KV_HEADS) |h| {
            @memcpy(&block.k[h][intra_block_offset], &k_heads[h]);
            @memcpy(&block.v[h][intra_block_offset], &v_heads[h]);
        }

        self.current_token_count += 1;
    }

    pub fn readToken(
        self: *const SequenceKvState,
        pool: *const PagedKvPool,
        token_idx: usize,
        h: usize,
    ) struct { k: []const f32, v: []const f32 } {
        std.debug.assert(token_idx < self.current_token_count);
        std.debug.assert(h < NUM_KV_HEADS);

        const logical_block = token_idx / BLOCK_SIZE;
        const intra_block_offset = token_idx % BLOCK_SIZE;
        const phys_id = self.block_table[logical_block];
        std.debug.assert(phys_id != INVALID_BLOCK);

        const block = &pool.blocks[phys_id];
        return .{
            .k = &block.k[h][intra_block_offset],
            .v = &block.v[h][intra_block_offset],
        };
    }

    pub fn deinit(self: *SequenceKvState, pool: *PagedKvPool) void {
        for (0..self.num_blocks) |i| {
            const block_id = self.block_table[i];
            if (block_id != INVALID_BLOCK) {
                pool.freeBlock(block_id);
                self.block_table[i] = INVALID_BLOCK;
            }
        }
        self.num_blocks = 0;
        self.current_token_count = 0;
    }
};

test "vectorium.paged_kv: block allocation, multi-block token traversal, and deallocation" {
    var arena = try memory.Arena.init(1024 * 1024 * 8);
    defer arena.deinit();

    var pool = try PagedKvPool.init(&arena, 32);
    try std.testing.expectEqual(@as(usize, 32), pool.free_count);

    var seq = SequenceKvState.init();
    defer seq.deinit(&pool);

    // Append 35 tokens (crossing Block 0: 0..15, Block 1: 16..31, Block 2: 32..34)
    var k_dummy: [NUM_KV_HEADS][HEAD_DIM]f32 = undefined;
    var v_dummy: [NUM_KV_HEADS][HEAD_DIM]f32 = undefined;

    for (0..35) |t| {
        for (0..NUM_KV_HEADS) |h| {
            for (0..HEAD_DIM) |d| {
                const ft: f32 = @floatFromInt(t);
                const fh: f32 = @floatFromInt(h);
                const fd: f32 = @floatFromInt(d);
                k_dummy[h][d] = ft * 100.0 + fh * 10.0 + fd;
                v_dummy[h][d] = -(ft * 100.0 + fh * 10.0 + fd);
            }
        }
        try seq.appendToken(&pool, k_dummy, v_dummy);
    }

    try std.testing.expectEqual(@as(usize, 35), seq.current_token_count);
    try std.testing.expectEqual(@as(usize, 3), seq.num_blocks);
    try std.testing.expectEqual(@as(usize, 32 - 3), pool.free_count);

    // Verify token readback across block boundaries
    for (0..35) |t| {
        for (0..NUM_KV_HEADS) |h| {
            const token_data = seq.readToken(&pool, t, h);
            const ft: f32 = @floatFromInt(t);
            const fh: f32 = @floatFromInt(h);
            for (0..HEAD_DIM) |d| {
                const fd: f32 = @floatFromInt(d);
                const expected_k = ft * 100.0 + fh * 10.0 + fd;
                const expected_v = -(ft * 100.0 + fh * 10.0 + fd);
                try std.testing.expectEqual(expected_k, token_data.k[d]);
                try std.testing.expectEqual(expected_v, token_data.v[d]);
            }
        }
    }

    seq.deinit(&pool);
    try std.testing.expectEqual(@as(usize, 32), pool.free_count);
}
