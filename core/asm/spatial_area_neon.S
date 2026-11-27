#if defined(__aarch64__)

.text
#if defined(__APPLE__)
.global _vectorium_spatial_area_pool2d_neon
_vectorium_spatial_area_pool2d_neon:
#else
.global vectorium_spatial_area_pool2d_neon
vectorium_spatial_area_pool2d_neon:
#endif
.p2align 4

/*
 * vectorium_spatial_area_pool2d_neon
 *
 * Vectorized 2D spatial area mean pooling over non-overlapping tiles:
 *   For each (oh, ow):
 *     sum = sum_{dh=0..pool_h-1, dw=0..pool_w-1} src[(oh*pool_h + dh)*in_w + (ow*pool_w + dw)]
 *     dst[oh*out_w + ow] = sum / (pool_h * pool_w)
 *
 * ABI Arguments:
 *   x0: const float* src
 *   x1: float* dst
 *   x2: uint64_t in_w
 *   x3: uint64_t out_h
 *   x4: uint64_t out_w
 *   x5: uint64_t pool_h
 *   x6: uint64_t pool_w
 */

    // Save frame and callee-saved registers
    stp x29, x30, [sp, -48]!
    mov x29, sp
    stp x19, x20, [sp, 16]
    stp x21, x22, [sp, 32]

    // Calculate inv_area = 1.0 / (pool_h * pool_w) into s7
    mul x19, x5, x6          // x19 = pool_h * pool_w
    ucvtf s7, w19
    fmov s6, #1.0
    fdiv s7, s6, s7          // s7 = inv_area

    mov x20, #0              // x20 = oh
.Lloop_oh:
    cmp x20, x3
    b.ge .Ldone_all

    mov x21, #0              // x21 = ow
.Lloop_ow:
    cmp x21, x4
    b.ge .Lnext_oh

    // Initialize accumulator to 0.0
    fmov s0, wzr

    // Accumulate area: dh from 0 to pool_h - 1
    mov x22, #0              // x22 = dh
.Lloop_dh:
    cmp x22, x5
    b.ge .Larea_accumulated

    // row_idx = (oh * pool_h + dh) * in_w + (ow * pool_w)
    madd x9, x20, x5, x22    // x9 = oh * pool_h + dh
    mul x9, x9, x2           // x9 = row_idx_base = (oh * pool_h + dh) * in_w
    madd x9, x21, x6, x9     // x9 = base_elem_idx = row_idx_base + ow * pool_w
    lsl x9, x9, #2           // byte offset (float = 4 bytes)
    add x10, x0, x9          // x10 = pointer to row start

    // dw from 0 to pool_w - 1
    mov x11, #0              // x11 = dw
.Lloop_dw_simd:
    // If remaining dw >= 4, use NEON 4-lane load
    sub x12, x6, x11
    cmp x12, #4
    b.lt .Lloop_dw_scalar

    add x13, x10, x11, lsl #2
    ldr q1, [x13]
    faddp v1.4s, v1.4s, v1.4s
    faddp s1, v1.2s
    fadd s0, s0, s1
    add x11, x11, #4
    b .Lloop_dw_simd

.Lloop_dw_scalar:
    cmp x11, x6
    b.ge .Lnext_dh
    ldr s1, [x10, x11, lsl #2]
    fadd s0, s0, s1
    add x11, x11, #1
    b .Lloop_dw_scalar

.Lnext_dh:
    add x22, x22, #1
    b .Lloop_dh

.Larea_accumulated:
    // Apply normalization: s0 = s0 * inv_area
    fmul s0, s0, s7

    // Store to dst[oh * out_w + ow]
    mul x9, x20, x4
    add x9, x9, x21
    str s0, [x1, x9, lsl #2]

    add x21, x21, #1
    b .Lloop_ow

.Lnext_oh:
    add x20, x20, #1
    b .Lloop_oh

.Ldone_all:
    ldp x21, x22, [sp, 32]
    ldp x19, x20, [sp, 16]
    ldp x29, x30, [sp], #48
    ret

#endif
