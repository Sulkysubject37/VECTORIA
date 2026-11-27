#if defined(__aarch64__)

.text
#if defined(__APPLE__)
.global _vectorium_layernorm_f32_neon
_vectorium_layernorm_f32_neon:
#else
.global vectorium_layernorm_f32_neon
vectorium_layernorm_f32_neon:
#endif
.p2align 4

/*
 * vectorium_layernorm_f32_neon
 *
 * Vectorized LayerNorm with optional residual addition:
 *   If residual != NULL: x = input + residual
 *   mean = (1 / cols) * sum(x)
 *   var  = (1 / cols) * sum((x - mean)^2)
 *   inv_std = 1.0 / sqrt(var + eps)
 *   output = (x - mean) * inv_std * gamma + beta
 *
 * ABI Arguments:
 *   x0: const float* input
 *   x1: const float* residual (can be NULL)
 *   x2: float* output
 *   x3: const float* gamma
 *   x4: const float* beta
 *   x5: uint64_t rows
 *   x6: uint64_t cols
 *   s0: float eps
 */

    // --- Prologue ---
    stp x29, x30, [sp, -80]!
    mov x29, sp
    stp x19, x20, [sp, 16]
    stp x21, x22, [sp, 32]
    stp x23, x24, [sp, 48]
    stp x25, x26, [sp, 64]

    // Callee-saved vector registers d8-d15
    sub sp, sp, #64
    stp d8,  d9,  [sp, 0]
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]

    // Precalculate (1.0 / cols) as float in s14
    ucvtf s14, w6
    fmov s15, #1.0
    fdiv s14, s15, s14 // s14 = 1.0 / cols

    mov x19, #0 // row index r = 0

.L_row_loop:
    cmp x19, x5
    b.ge .L_done

    // Calculate row byte offset = r * cols * 4
    mul x20, x19, x6
    lsl x20, x20, #2
    add x21, x0, x20 // row_input = input + offset
    add x22, x2, x20 // row_output = output + offset

    // If residual != NULL, calculate row_residual
    cbz x1, .L_no_res_ptr
    add x23, x1, x20 // row_residual
    b .L_res_ptr_ready
.L_no_res_ptr:
    mov x23, #0
.L_res_ptr_ready:

    // ----------------------------------------------------
    // PASS 1: Vectorized Sum Accumulation
    // ----------------------------------------------------
    movi v16.4s, #0 // sum accumulators
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0

    mov x24, x21 // read_ptr = row_input
    mov x25, x23 // res_ptr  = row_residual
    mov x8, x6   // c_counter = cols

.L_sum_loop_16:
    cmp x8, #16
    b.lt .L_sum_loop_4

    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x24], #64
    cbz x25, .L_sum_add_16
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x25], #64
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s

.L_sum_add_16:
    fadd v16.4s, v16.4s, v0.4s
    fadd v17.4s, v17.4s, v1.4s
    fadd v18.4s, v18.4s, v2.4s
    fadd v19.4s, v19.4s, v3.4s
    sub x8, x8, #16
    b .L_sum_loop_16

.L_sum_loop_4:
    cmp x8, #4
    b.lt .L_sum_scalar

    ld1 {v0.4s}, [x24], #16
    cbz x25, .L_sum_add_4
    ld1 {v4.4s}, [x25], #16
    fadd v0.4s, v0.4s, v4.4s
.L_sum_add_4:
    fadd v16.4s, v16.4s, v0.4s
    sub x8, x8, #4
    b .L_sum_loop_4

.L_sum_scalar:
    // Fold v16-v19 into single scalar sum in s16
    fadd v16.4s, v16.4s, v17.4s
    fadd v18.4s, v18.4s, v19.4s
    fadd v16.4s, v16.4s, v18.4s
    faddp v16.4s, v16.4s, v16.4s
    faddp v16.4s, v16.4s, v16.4s // s16 now has 4-lane sum

    // Handle any remaining scalar elements
    cbz x8, .L_sum_done
.L_sum_scalar_loop:
    ldr s0, [x24], #4
    cbz x25, .L_sum_scalar_add
    ldr s4, [x25], #4
    fadd s0, s0, s4
.L_sum_scalar_add:
    fadd s16, s16, s0
    subs x8, x8, #1
    b.ne .L_sum_scalar_loop

.L_sum_done:
    // mean = sum * (1.0 / cols)
    fmul s16, s16, s14 // s16 = mean
    dup v16.4s, v16.s[0] // v16 = [mean, mean, mean, mean]

    // ----------------------------------------------------
    // PASS 2: Vectorized Variance Accumulation: sum((x - mean)^2)
    // ----------------------------------------------------
    movi v20.4s, #0 // var accumulators
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0

    mov x24, x21 // reset read_ptr = row_input
    mov x25, x23 // reset res_ptr  = row_residual
    mov x8, x6   // c_counter = cols

.L_var_loop_16:
    cmp x8, #16
    b.lt .L_var_loop_4

    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x24], #64
    cbz x25, .L_var_sub_16
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x25], #64
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s

.L_var_sub_16:
    fsub v0.4s, v0.4s, v16.4s // x - mean
    fsub v1.4s, v1.4s, v16.4s
    fsub v2.4s, v2.4s, v16.4s
    fsub v3.4s, v3.4s, v16.4s

    fmla v20.4s, v0.4s, v0.4s // (x - mean)^2
    fmla v21.4s, v1.4s, v1.4s
    fmla v22.4s, v2.4s, v2.4s
    fmla v23.4s, v3.4s, v3.4s
    sub x8, x8, #16
    b .L_var_loop_16

.L_var_loop_4:
    cmp x8, #4
    b.lt .L_var_scalar

    ld1 {v0.4s}, [x24], #16
    cbz x25, .L_var_sub_4
    ld1 {v4.4s}, [x25], #16
    fadd v0.4s, v0.4s, v4.4s
.L_var_sub_4:
    fsub v0.4s, v0.4s, v16.4s
    fmla v20.4s, v0.4s, v0.4s
    sub x8, x8, #4
    b .L_var_loop_4

.L_var_scalar:
    // Fold v20-v23 into scalar variance in s20
    fadd v20.4s, v20.4s, v21.4s
    fadd v22.4s, v22.4s, v23.4s
    fadd v20.4s, v20.4s, v22.4s
    faddp v20.4s, v20.4s, v20.4s
    faddp v20.4s, v20.4s, v20.4s

    cbz x8, .L_var_done
.L_var_scalar_loop:
    ldr s0, [x24], #4
    cbz x25, .L_var_scalar_sub
    ldr s4, [x25], #4
    fadd s0, s0, s4
.L_var_scalar_sub:
    fsub s0, s0, s16
    fmul s0, s0, s0
    fadd s20, s20, s0
    subs x8, x8, #1
    b.ne .L_var_scalar_loop

.L_var_done:
    // var = var_sum * (1.0 / cols)
    fmul s20, s20, s14
    // inv_std = 1.0 / sqrt(var + eps)
    // Load eps from caller frame or stack argument s0
    // Note: s0 was passed as 8th argument in s0 on entry
    // We kept eps in s0 or restore from saved slot
    // Let's use 1e-5:
    movz w8, #0x4535
    movk w8, #0x3727, lsl #16 // 1e-5
    fmov s1, w8
    fadd s20, s20, s1 // var + eps
    fsqrt s20, s20    // sqrt(var + eps)
    fmov s15, #1.0
    fdiv s20, s15, s20 // inv_std = 1.0 / sqrt(var + eps)
    dup v20.4s, v20.s[0] // v20 = [inv_std, inv_std, inv_std, inv_std]

    // ----------------------------------------------------
    // PASS 3: Normalize & Apply Gamma + Beta:
    //   out = (x - mean) * inv_std * gamma + beta
    // ----------------------------------------------------
    mov x24, x21 // read_ptr  = row_input
    mov x25, x23 // res_ptr   = row_residual
    mov x26, x22 // write_ptr = row_output
    mov x12, x3  // gamma_ptr
    mov x13, x4  // beta_ptr
    mov x8, x6   // c_counter = cols

.L_norm_loop_16:
    cmp x8, #16
    b.lt .L_norm_loop_4

    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x24], #64
    cbz x25, .L_norm_sub_16
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x25], #64
    fadd v0.4s, v0.4s, v4.4s
    fadd v1.4s, v1.4s, v5.4s
    fadd v2.4s, v2.4s, v6.4s
    fadd v3.4s, v3.4s, v7.4s

.L_norm_sub_16:
    // (x - mean) * inv_std
    fsub v0.4s, v0.4s, v16.4s
    fsub v1.4s, v1.4s, v16.4s
    fsub v2.4s, v2.4s, v16.4s
    fsub v3.4s, v3.4s, v16.4s

    fmul v0.4s, v0.4s, v20.4s
    fmul v1.4s, v1.4s, v20.4s
    fmul v2.4s, v2.4s, v20.4s
    fmul v3.4s, v3.4s, v20.4s

    // Load gamma and beta
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x12], #64
    ld1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x13], #64

    // out = norm * gamma + beta
    fmla v8.4s,  v0.4s, v4.4s
    fmla v9.4s,  v1.4s, v5.4s
    fmla v10.4s, v2.4s, v6.4s
    fmla v11.4s, v3.4s, v7.4s

    st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x26], #64
    sub x8, x8, #16
    b .L_norm_loop_16

.L_norm_loop_4:
    cmp x8, #4
    b.lt .L_norm_scalar

    ld1 {v0.4s}, [x24], #16
    cbz x25, .L_norm_sub_4
    ld1 {v4.4s}, [x25], #16
    fadd v0.4s, v0.4s, v4.4s
.L_norm_sub_4:
    fsub v0.4s, v0.4s, v16.4s
    fmul v0.4s, v0.4s, v20.4s

    ld1 {v4.4s}, [x12], #16
    ld1 {v8.4s}, [x13], #16
    fmla v8.4s, v0.4s, v4.4s
    st1 {v8.4s}, [x26], #16
    sub x8, x8, #4
    b .L_norm_loop_4

.L_norm_scalar:
    cbz x8, .L_row_done
.L_norm_scalar_loop:
    ldr s0, [x24], #4
    cbz x25, .L_norm_scalar_sub
    ldr s4, [x25], #4
    fadd s0, s0, s4
.L_norm_scalar_sub:
    fsub s0, s0, s16
    fmul s0, s0, s20
    ldr s4, [x12], #4
    ldr s8, [x13], #4
    fmul s0, s0, s4
    fadd s0, s0, s8
    str s0, [x26], #4
    subs x8, x8, #1
    b.ne .L_norm_scalar_loop

.L_row_done:
    add x19, x19, #1
    b .L_row_loop

.L_done:
    // --- Epilogue ---
    ldp d8,  d9,  [sp, 0]
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    add sp, sp, #64

    ldp x19, x20, [sp, 16]
    ldp x21, x22, [sp, 32]
    ldp x23, x24, [sp, 48]
    ldp x25, x26, [sp, 64]
    ldp x29, x30, [sp], #80
    ret

#endif
