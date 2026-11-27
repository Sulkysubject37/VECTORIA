// ============================================================================
// VECTORIUM: 128-Byte Cache-Line Blocked SoA Packing Engine (ARM64 NEON)
//
// Packs standard row-major matrices into 128-byte contiguous micro-tiles:
// - FP32: 8 rows x 4 columns = 32 floats = 128 bytes (Exactly 1 Cache Line)
// - FP16: 8 rows x 8 columns = 64 halves = 128 bytes (Exactly 1 Cache Line)
//
// Eliminates software Morton bit-twiddling and saturates the 128-byte Apple
// UMA memory bus with zero uncoalesced transactions.
// ============================================================================

.text
.align 4

// ----------------------------------------------------------------------------
// void vectorium_pack_8x4_fp32_soa_neon(
//     const float* src,  // x0
//     float* dst,        // x1
//     uint64_t M,        // x2 (rows)
//     uint64_t K,        // x3 (cols)
//     uint64_t lda       // x4 (stride in floats)
// );
// ----------------------------------------------------------------------------
.globl _vectorium_pack_8x4_fp32_soa_neon
_vectorium_pack_8x4_fp32_soa_neon:
    // Convert lda to bytes
    lsl     x4, x4, #2

    // Outer loop over row blocks (steps of 8)
    mov     x5, #0                  // r_block = 0
.Lpack_row_loop:
    cmp     x5, x2
    b.ge    .Lpack_done

    // Compute pointer to start of 8 rows
    mov     x6, x0                  // base ptr for this row block
    add     x7,  x6, x4             // row 1
    add     x8,  x7, x4             // row 2
    add     x9,  x8, x4             // row 3
    add     x10, x9, x4             // row 4
    add     x11, x10, x4            // row 5
    add     x12, x11, x4            // row 6
    add     x13, x12, x4            // row 7

    // Advance src ptr by 8 rows for next outer loop iteration
    add     x0, x13, x4

    // Inner loop over col blocks (steps of 4 floats = 16 bytes)
    mov     x14, #0                 // c_block = 0
.Lpack_col_loop:
    cmp     x14, x3
    b.ge    .Lpack_next_row

    // Load 4 floats from each of the 8 rows (8 * 16 bytes = 128 bytes)
    ldr     q0, [x6], #16
    ldr     q1, [x7], #16
    ldr     q2, [x8], #16
    ldr     q3, [x9], #16
    ldr     q4, [x10], #16
    ldr     q5, [x11], #16
    ldr     q6, [x12], #16
    ldr     q7, [x13], #16

    // Store contiguous 128-byte cache line to dst
    stp     q0, q1, [x1], #32
    stp     q2, q3, [x1], #32
    stp     q4, q5, [x1], #32
    stp     q6, q7, [x1], #32

    add     x14, x14, #4
    b       .Lpack_col_loop

.Lpack_next_row:
    add     x5, x5, #8
    b       .Lpack_row_loop

.Lpack_done:
    ret


// ----------------------------------------------------------------------------
// void vectorium_unpack_8x4_fp32_soa_neon(
//     const float* src,  // x0
//     float* dst,        // x1
//     uint64_t M,        // x2
//     uint64_t K,        // x3
//     uint64_t lda       // x4
// );
// ----------------------------------------------------------------------------
.globl _vectorium_unpack_8x4_fp32_soa_neon
_vectorium_unpack_8x4_fp32_soa_neon:
    lsl     x4, x4, #2

    mov     x5, #0                  // r_block = 0
.Lunpack_row_loop:
    cmp     x5, x2
    b.ge    .Lunpack_done

    mov     x6, x1                  // base dst ptr for row block
    add     x7,  x6, x4
    add     x8,  x7, x4
    add     x9,  x8, x4
    add     x10, x9, x4
    add     x11, x10, x4
    add     x12, x11, x4
    add     x13, x12, x4

    add     x1, x13, x4

    mov     x14, #0                 // c_block = 0
.Lunpack_col_loop:
    cmp     x14, x3
    b.ge    .Lunpack_next_row

    // Load contiguous 128-byte cache line from src
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x0], #32

    // Store 4 floats to each of the 8 rows in dst
    str     q0, [x6], #16
    str     q1, [x7], #16
    str     q2, [x8], #16
    str     q3, [x9], #16
    str     q4, [x10], #16
    str     q5, [x11], #16
    str     q6, [x12], #16
    str     q7, [x13], #16

    add     x14, x14, #4
    b       .Lunpack_col_loop

.Lunpack_next_row:
    add     x5, x5, #8
    b       .Lunpack_row_loop

.Lunpack_done:
    ret


// ----------------------------------------------------------------------------
// void vectorium_pack_8x8_fp16_soa_neon(
//     const void* src,   // x0 (__fp16*)
//     void* dst,         // x1 (__fp16*)
//     uint64_t M,        // x2
//     uint64_t K,        // x3
//     uint64_t lda       // x4 (stride in elements)
// );
// ----------------------------------------------------------------------------
.globl _vectorium_pack_8x8_fp16_soa_neon
_vectorium_pack_8x8_fp16_soa_neon:
    // Convert lda to bytes (2 bytes per half)
    lsl     x4, x4, #1

    mov     x5, #0                  // r_block = 0
.Lpack16_row_loop:
    cmp     x5, x2
    b.ge    .Lpack16_done

    mov     x6, x0
    add     x7,  x6, x4
    add     x8,  x7, x4
    add     x9,  x8, x4
    add     x10, x9, x4
    add     x11, x10, x4
    add     x12, x11, x4
    add     x13, x12, x4

    add     x0, x13, x4

    mov     x14, #0                 // c_block = 0
.Lpack16_col_loop:
    cmp     x14, x3
    b.ge    .Lpack16_next_row

    // Load 8 halves (16 bytes) from each of the 8 rows = 128 bytes
    ldr     q0, [x6], #16
    ldr     q1, [x7], #16
    ldr     q2, [x8], #16
    ldr     q3, [x9], #16
    ldr     q4, [x10], #16
    ldr     q5, [x11], #16
    ldr     q6, [x12], #16
    ldr     q7, [x13], #16

    // Store contiguous 128-byte cache line to dst
    stp     q0, q1, [x1], #32
    stp     q2, q3, [x1], #32
    stp     q4, q5, [x1], #32
    stp     q6, q7, [x1], #32

    add     x14, x14, #8
    b       .Lpack16_col_loop

.Lpack16_next_row:
    add     x5, x5, #8
    b       .Lpack16_row_loop

.Lpack16_done:
    ret


// ----------------------------------------------------------------------------
// void vectorium_f32_to_f16_neon(
//     const float* src,  // x0
//     void* dst,         // x1 (__fp16*)
//     uint64_t count     // x2 (must be multiple of 8)
// );
// Converts 8 floats to 8 halves per iteration using ARM64 FCVTN
// ----------------------------------------------------------------------------
.globl _vectorium_f32_to_f16_neon
_vectorium_f32_to_f16_neon:
    cbz     x2, .Lcvtf16_done
.Lcvtf16_loop:
    ldp     q0, q1, [x0], #32       // Load 8 floats (2x float4)
    fcvtn   v2.4h, v0.4s            // Convert lower 4 floats to 4 halves
    fcvtn2  v2.8h, v1.4s            // Convert upper 4 floats to upper 4 halves
    str     q2, [x1], #16           // Store 8 halves (16 bytes)
    sub     x2, x2, #8
    cbnz    x2, .Lcvtf16_loop
.Lcvtf16_done:
    ret
