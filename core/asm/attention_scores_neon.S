#if defined(__aarch64__)

.text
#if defined(__APPLE__)
.global _vectorium_attention_scores_f32_neon
_vectorium_attention_scores_f32_neon:
#else
.global vectorium_attention_scores_f32_neon
vectorium_attention_scores_f32_neon:
#endif
.p2align 4

/*
 * vectorium_attention_scores_f32_neon
 *
 * Vectorized Scaled Dot-Product Attention Scores:
 *   scores[i, j] = scale * dot_product(Q[i, :], K[j, :])
 *   Where Q is [seq_len x d_model], K is [seq_len x d_model],
 *   scores is [seq_len x seq_len].
 *
 * ABI Arguments:
 *   x0: const float* Q
 *   x1: const float* K
 *   x2: float* scores
 *   x3: uint64_t seq_len
 *   x4: uint64_t d_model
 *   s0: float scale (1.0 / sqrt(d_k))
 */

    // --- Prologue ---
    stp x29, x30, [sp, -64]!
    mov x29, sp
    stp x19, x20, [sp, 16]
    stp x21, x22, [sp, 32]
    stp x23, x24, [sp, 48]

    // Save callee-saved vector registers d8-d15
    sub sp, sp, #64
    stp d8,  d9,  [sp, 0]
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]

    // Save scale in s14
    fmov s14, s0

    // Row byte stride for Q and K: d_model * 4
    lsl x9, x4, #2 // d_model_bytes

    mov x19, #0 // i = 0 (row of Q)

.L_attn_i_loop:
    cmp x19, x3
    b.ge .L_attn_done

    // q_row_ptr = Q + i * d_model * 4
    mul x10, x19, x9
    add x20, x0, x10

    // scores_row_ptr = scores + i * seq_len * 4
    mul x11, x19, x3
    lsl x11, x11, #2
    add x21, x2, x11

    mov x22, #0 // j = 0 (row of K)

.L_attn_j_loop:
    cmp x22, x3
    b.ge .L_attn_i_next

    // k_row_ptr = K + j * d_model * 4
    mul x12, x22, x9
    add x23, x1, x12

    // Compute dot product of Q[i] and K[j] of length d_model
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0

    mov x24, x20 // q_ptr
    mov x8, x4   // p_counter = d_model

.L_dot_loop_16:
    cmp x8, #16
    b.lt .L_dot_loop_4

    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x24], #64
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x23], #64

    fmla v16.4s, v0.4s, v4.4s
    fmla v17.4s, v1.4s, v5.4s
    fmla v18.4s, v2.4s, v6.4s
    fmla v19.4s, v3.4s, v7.4s

    sub x8, x8, #16
    b .L_dot_loop_16

.L_dot_loop_4:
    cmp x8, #4
    b.lt .L_dot_scalar

    ld1 {v0.4s}, [x24], #16
    ld1 {v4.4s}, [x23], #16
    fmla v16.4s, v0.4s, v4.4s
    sub x8, x8, #4
    b .L_dot_loop_4

.L_dot_scalar:
    fadd v16.4s, v16.4s, v17.4s
    fadd v18.4s, v18.4s, v19.4s
    fadd v16.4s, v16.4s, v18.4s
    faddp v16.4s, v16.4s, v16.4s
    faddp v16.4s, v16.4s, v16.4s // s16 now has dot product

    cbz x8, .L_dot_done
.L_dot_scalar_loop:
    ldr s0, [x24], #4
    ldr s4, [x23], #4
    fmadd s16, s0, s4, s16
    subs x8, x8, #1
    b.ne .L_dot_scalar_loop

.L_dot_done:
    // Scale result: score = dot * scale
    fmul s16, s16, s14
    // Store to scores[i, j]
    str s16, [x21, x22, lsl #2]

    add x22, x22, #1
    b .L_attn_j_loop

.L_attn_i_next:
    add x19, x19, #1
    b .L_attn_i_loop

.L_attn_done:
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
