# Zero-Copy Unified Memory Substrate

## 1. Architectural Model

The memory substrate for VECTORIA eliminates dynamic runtime heap allocations (`malloc`, `free`, garbage collection). Memory management is centralized in a contiguous virtual memory arena with a fixed capacity mapped directly from the operating system kernel via `mmap`.

```
Virtual Address Space:
+-----------------------------------------------------------------------------+
| Page Offset 0 | Page Offset 1 | Page Offset 2 | ... | Page Offset N         |
| [16 KB Page]  | [16 KB Page]  | [16 KB Page]  | ... | [16 KB Page]          |
+-----------------------------------------------------------------------------+
^                                                     ^
| base_ptr                                            | base_ptr + used_offset
```

### 1.1 Invariants
- **Allocation Mechanism**: Bump-pointer allocation with $O(1)$ constant time complexity and zero operating system syscalls during execution.
- **Hardware Page Alignment**: Arena base address is aligned to Apple Silicon's physical 16,384-byte (16 KB) page size.
- **Sub-Allocation Granularity**: Sub-allocations are aligned to 64 bytes, matching ARM64 NEON and AVX-512 cache-line boundaries.
- **UMA Bridging**: The allocated buffer is directly shared with Apple Metal using `newBufferWithBytesNoCopy`, ensuring identical virtual address pointers:
  $$\text{ptr}(\text{MTLBuffer.contents}) \equiv \text{ptr}(\text{Arena.base\_ptr})$$

---

## 2. Implementation Specifications

The arena engine is implemented in `vectorium/memory.zig`:

```zig
pub const Arena = struct {
    base_ptr: [*]align(APPLE_PAGE_SIZE) u8,
    total_capacity: usize,
    used_offset: usize,
    page_size: usize,

    pub const DEFAULT_ALIGNMENT: usize = 64;
    pub const APPLE_PAGE_SIZE: usize = 16384;

    pub fn init(capacity_bytes: usize) !Arena {
        const page_size = APPLE_PAGE_SIZE;
        const aligned_capacity = (capacity_bytes + page_size - 1) & ~(page_size - 1);
        const prot: std.posix.PROT = .{ .READ = true, .WRITE = true };
        const flags: std.posix.MAP = .{ .TYPE = .PRIVATE, .ANONYMOUS = true };

        const ptr = try std.posix.mmap(null, aligned_capacity, prot, flags, -1, 0);
        return Arena{
            .base_ptr = ptr.ptr,
            .total_capacity = aligned_capacity,
            .used_offset = 0,
            .page_size = page_size,
        };
    }
};
```

---

## 3. Verification & Validation

The memory substrate is verified in `vectorium/test_memory.zig`:
1. **Base Address Alignment**: Asserts that `base_ptr` modulo 16,384 is exactly 0.
2. **Sub-Allocation Alignment**: Asserts that successive slices maintain 64-byte boundaries.
3. **UMA Coherency**: 1,000,000 float values written via CPU pointer are verified bitwise identical when inspected through the Metal buffer descriptor.
