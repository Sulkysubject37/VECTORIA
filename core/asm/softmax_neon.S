#if defined(__aarch64__)

.text
#if defined(__APPLE__)
.global _vectorium_softmax_f32_neon
_vectorium_softmax_f32_neon:
#else
.global vectorium_softmax_f32_neon
vectorium_softmax_f32_neon:
#endif
.p2align 4

/*
 * vectorium_softmax_f32_neon
 *
 * Vectorized Deterministic Stable Row-wise Softmax:
 *   For each row:
 *     max_val = max(x_j)
 *     z_j     = x_j - max_val  (z_j <= 0)
 *     e_j     = exp_poly(z_j)
 *     sum_e   = sum(e_j)
 *     inv_sum = 1.0 / sum_e
 *     out_j   = e_j * inv_sum
 *
 * ABI Arguments:
 *   x0: const float* input
 *   x1: float* output
 *   x2: uint64_t rows
 *   x3: uint64_t cols
 */

    // --- Prologue ---
    stp x29, x30, [sp, -64]!
    mov x29, sp
    stp x19, x20, [sp, 16]
    stp x21, x22, [sp, 32]
    stp x23, x24, [sp, 48]

    // Callee-saved vector registers d8-d15
    sub sp, sp, #64
    stp d8,  d9,  [sp, 0]
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]

    // Constants for polynomial exp:
    // c1 = 1.0, c2 = 0.5, c3 = 1/6 (0.16666667), c4 = 1/24 (0.04166667), c5 = 1/120 (0.00833333)
    // -16.0 for lower clamp bound
    movz w8, #0x0000
    movk w8, #0x3f80, lsl #16 // 1.0
    fmov s26, w8
    dup v26.4s, v26.s[0] // 1.0

    movz w8, #0x0000
    movk w8, #0x3f00, lsl #16 // 0.5
    fmov s27, w8
    dup v27.4s, v27.s[0] // 0.5

    movz w8, #0xaaaa
    movk w8, #0x3e2a, lsl #16 // 1/6 = 0.16666667
    fmov s28, w8
    dup v28.4s, v28.s[0] // 1/6

    movz w8, #0x2aaa
    movk w8, #0x3d2a, lsl #16 // 1/24 = 0.04166667
    fmov s29, w8
    dup v29.4s, v29.s[0] // 1/24

    movz w8, #0x1111
    movk w8, #0x3c08, lsl #16 // 1/120 = 0.00833333
    fmov s30, w8
    dup v30.4s, v30.s[0] // 1/120

    movz w8, #0x0000
    movk w8, #0xc180, lsl #16 // -16.0
    fmov s31, w8
    dup v31.4s, v31.s[0] // -16.0

    mov x19, #0 // r = 0

.L_softmax_row_loop:
    cmp x19, x2
    b.ge .L_softmax_done

    // Row byte offset = r * cols * 4
    mul x20, x19, x3
    lsl x20, x20, #2
    add x21, x0, x20 // row_in  = input + offset
    add x22, x1, x20 // row_out = output + offset

    // ----------------------------------------------------
    // PASS 1: Vectorized Max Reduction
    // ----------------------------------------------------
    // Initialize max to -infinity
    movz w8, #0x0000
    movk w8, #0xff80, lsl #16 // -inf
    fmov s14, w8
    dup v16.4s, v14.s[0]
    dup v17.4s, v14.s[0]
    dup v18.4s, v14.s[0]
    dup v19.4s, v14.s[0]

    mov x23, x21 // read_ptr = row_in
    mov x8, x3   // c_counter = cols

.L_max_loop_16:
    cmp x8, #16
    b.lt .L_max_loop_4

    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x23], #64
    fmax v16.4s, v16.4s, v0.4s
    fmax v17.4s, v17.4s, v1.4s
    fmax v18.4s, v18.4s, v2.4s
    fmax v19.4s, v19.4s, v3.4s
    sub x8, x8, #16
    b .L_max_loop_16

.L_max_loop_4:
    cmp x8, #4
    b.lt .L_max_scalar

    ld1 {v0.4s}, [x23], #16
    fmax v16.4s, v16.4s, v0.4s
    sub x8, x8, #4
    b .L_max_loop_4

.L_max_scalar:
    // Fold v16-v19 into scalar max in s16
    fmax v16.4s, v16.4s, v17.4s
    fmax v18.4s, v18.4s, v19.4s
    fmax v16.4s, v16.4s, v18.4s
    fmaxp v16.4s, v16.4s, v16.4s
    fmaxp v16.4s, v16.4s, v16.4s // s16 now has max

    cbz x8, .L_max_done
.L_max_scalar_loop:
    ldr s0, [x23], #4
    fmax s16, s16, s0
    subs x8, x8, #1
    b.ne .L_max_scalar_loop

.L_max_done:
    dup v16.4s, v16.s[0] // v16 = [max_val, max_val, max_val, max_val]

    // ----------------------------------------------------
    // PASS 2: Vectorized Exp & Sum Accumulation
    //   e_j = exp(x_j - max_val)
    // ----------------------------------------------------
    movi v20.4s, #0 // sum_e accumulator
    mov x23, x21    // read_ptr  = row_in
    mov x24, x22    // write_ptr = row_out (temporarily store e_j)
    mov x8, x3      // c_counter = cols

.L_exp_loop_4:
    cmp x8, #4
    b.lt .L_exp_scalar

    ld1 {v0.4s}, [x23], #16
    fsub v0.4s, v0.4s, v16.4s // z = x - max_val (z <= 0)
    fmax v0.4s, v0.4s, v31.4s // clamp z to [-16.0, 0.0]

    // Horner evaluation of 1 + z(1 + z/2(1 + z/3(1 + z/4(1 + z/5))))
    // p = 1.0 + z * c5
    fmul v1.4s, v0.4s, v30.4s
    fadd v1.4s, v1.4s, v26.4s // p = 1 + z/120

    // p = 1.0 + z * c4 * p (or standard unrolled Horner)
    // Let's do standard polynomial:
    // e = 1 + z + z^2 * c2 + z^3 * c3 + z^4 * c4 + z^5 * c5
    fmul v2.4s, v0.4s, v0.4s // z^2
    fmul v3.4s, v2.4s, v0.4s // z^3
    fmul v4.4s, v2.4s, v2.4s // z^4
    fmul v5.4s, v4.4s, v0.4s // z^5

    fadd v1.4s, v26.4s, v0.4s // 1.0 + z
    fmla v1.4s, v2.4s, v27.4s // + c2 * z^2
    fmla v1.4s, v3.4s, v28.4s // + c3 * z^3
    fmla v1.4s, v4.4s, v29.4s // + c4 * z^4
    fmla v1.4s, v5.4s, v30.4s // + c5 * z^5

    // Zero out if z <= -16.0
    movi v6.4s, #0
    fmax v1.4s, v1.4s, v6.4s // e >= 0

    // Store intermediate e_j to row_out
    st1 {v1.4s}, [x24], #16
    // Accumulate sum
    fadd v20.4s, v20.4s, v1.4s

    sub x8, x8, #4
    b .L_exp_loop_4

.L_exp_scalar:
    // Fold v20 into scalar sum in s20
    faddp v20.4s, v20.4s, v20.4s
    faddp v20.4s, v20.4s, v20.4s

    cbz x8, .L_exp_done
.L_exp_scalar_loop:
    ldr s0, [x23], #4
    fsub s0, s0, s16
    fmax s0, s0, s31 // clamp

    fmul s2, s0, s0 // z^2
    fmul s3, s2, s0 // z^3
    fmul s4, s2, s2 // z^4
    fmul s5, s4, s0 // z^5

    fadd s1, s26, s0
    fmadd s1, s2, s27, s1
    fmadd s1, s3, s28, s1
    fmadd s1, s4, s29, s1
    fmadd s1, s5, s30, s1

    movi d6, #0
    fmax s1, s1, s6
    str s1, [x24], #4
    fadd s20, s20, s1

    subs x8, x8, #1
    b.ne .L_exp_scalar_loop

.L_exp_done:
    // inv_sum = 1.0 / sum_e
    fmov s15, #1.0
    fdiv s20, s15, s20 // s20 = inv_sum
    dup v20.4s, v20.s[0] // v20 = [inv_sum, inv_sum, inv_sum, inv_sum]

    // ----------------------------------------------------
    // PASS 3: Normalize out_j = e_j * inv_sum
    // ----------------------------------------------------
    mov x24, x22 // read_write_ptr = row_out
    mov x8, x3   // c_counter = cols

.L_norm_loop_16:
    cmp x8, #16
    b.lt .L_norm_loop_4

    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x24]
    fmul v0.4s, v0.4s, v20.4s
    fmul v1.4s, v1.4s, v20.4s
    fmul v2.4s, v2.4s, v20.4s
    fmul v3.4s, v3.4s, v20.4s
    st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x24], #64
    sub x8, x8, #16
    b .L_norm_loop_16

.L_norm_loop_4:
    cmp x8, #4
    b.lt .L_norm_scalar_s

    ld1 {v0.4s}, [x24]
    fmul v0.4s, v0.4s, v20.4s
    st1 {v0.4s}, [x24], #16
    sub x8, x8, #4
    b .L_norm_loop_4

.L_norm_scalar_s:
    cbz x8, .L_row_softmax_done
.L_norm_scalar_s_loop:
    ldr s0, [x24]
    fmul s0, s0, s20
    str s0, [x24], #4
    subs x8, x8, #1
    b.ne .L_norm_scalar_s_loop

.L_row_softmax_done:
    add x19, x19, #1
    b .L_softmax_row_loop

.L_softmax_done:
    // --- Epilogue ---
    ldp d8,  d9,  [sp, 0]
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    add sp, sp, #64

    ldp x19, x20, [sp, 16]
    ldp x21, x22, [sp, 32]
    ldp x23, x24, [sp, 48]
    ldp x29, x30, [sp], #64
    ret

#endif
