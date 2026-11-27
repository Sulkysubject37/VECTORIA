#if defined(__aarch64__)

.text
#if defined(__APPLE__)
.global _vectorium_gemm_fused_epilogue_f32_neon
_vectorium_gemm_fused_epilogue_f32_neon:
#else
.global vectorium_gemm_fused_epilogue_f32_neon
vectorium_gemm_fused_epilogue_f32_neon:
#endif
.p2align 4

/*
 * vectorium_gemm_fused_epilogue_f32_neon
 *
 * Microkernel: 8x8 Outer-Product Register Tile with In-Register Epilogue Fusion.
 *
 * Epilogue Modes:
 *   0 = NONE: C = alpha * (A * B) + beta * C
 *   1 = BIAS: C = alpha * (A * B) + Bias
 *   2 = BIAS + RELU: C = max(0, alpha * (A * B) + Bias)
 *   3 = BIAS + GELU: C = GELU(alpha * (A * B) + Bias)
 *
 * Eliminates intermediate DRAM roundtrips by applying Bias, ReLU, and GELU
 * transformations directly in accumulator registers v16-v31 prior to a single
 * memory write.
 *
 * ABI Arguments:
 *   x0: const float* A
 *   x1: const float* B
 *   x2: float* C
 *   x3: uint64_t M
 *   x4: uint64_t N
 *   x5: uint64_t K
 *   x6: uint64_t lda
 *   x7: uint64_t ldb
 * Stack Arguments:
 *   [sp, 0] (x29 + 96):  uint64_t ldc
 *   [sp, 8] (x29 + 104): const float* bias
 *   [sp, 16] (x29 + 112): uint64_t epilogue_mode
 * Vector Arguments:
 *   s0: float alpha
 *   s1: float beta
 */

    // --- Pro ---
    stp x29, x30, [sp, -96]!
    mov x29, sp
    stp x19, x20, [sp, 16]
    stp x21, x22, [sp, 32]
    stp x23, x24, [sp, 48]
    stp x25, x26, [sp, 64]
    stp x27, x28, [sp, 80]

    // Save callee-saved vector registers d8-d15
    sub sp, sp, #64
    stp d8,  d9,  [sp, 0]
    stp d10, d11, [sp, 16]
    stp d12, d13, [sp, 32]
    stp d14, d15, [sp, 48]

    // Load stack arguments from caller stack frame (x29 + 96)
    ldr x8,  [x29, #96]  // ldc
    ldr x19, [x29, #104] // bias pointer (stored in callee-saved x19 for duration)
    ldr x20, [x29, #112] // epilogue_mode (stored in callee-saved x20 for duration)

    // Byte strides
    lsl x9,  x6, #2  // lda in bytes
    lsl x10, x7, #2  // ldb in bytes
    lsl x11, x8, #2  // ldc in bytes

    // Broadcast alpha and beta
    dup v14.4s, v0.s[0] // alpha
    dup v15.4s, v1.s[0] // beta

    // Setup GELU constants if mode == 3
    // 0.5, 1.0, 0.79788456 (sqrt(2/pi)), 0.044715
    // We will initialize them when needed or keep in memory

    // Outer M Loop (Steps of 8)
    mov x21, #0 // i = 0

.L_m_loop:
    add x12, x21, #8
    cmp x12, x3
    b.gt .L_m_scalar

    // Compute row pointer for A: A + i * lda
    mul x13, x21, x9
    add x22, x0, x13 // a_row0

    // Outer N Loop (Steps of 8)
    mov x23, #0 // j = 0

.L_n_loop:
    add x14, x23, #8
    cmp x14, x4
    b.gt .L_n_scalar

    // 0 out all 16 accumulator registers (v16-v31)
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0
    movi v24.4s, #0
    movi v25.4s, #0
    movi v26.4s, #0
    movi v27.4s, #0
    movi v28.4s, #0
    movi v29.4s, #0
    movi v30.4s, #0
    movi v31.4s, #0

    // working pointers for A rows (rows 0-7)
    mov x24, x22                // row 0
    add x25, x24, x9            // row 1
    add x26, x25, x9            // row 2
    add x27, x26, x9            // row 3
    add x28, x27, x9            // row 4
    add x12, x28, x9            // row 5
    add x13, x12, x9            // row 6
    add x14, x13, x9            // row 7

    // working pointer for B: B + (0 * ldb + j)
    lsl x16, x23, #2
    add x17, x1, x16 // b_col_ptr

    // Inner K Loop
    mov x8, x5 // k_counter = K (Safe scratch register)

.L_k_loop:
    cbz x8, .L_k_done

    // 1. Load row k of B (8 floats: v0 = cols 0-3, v1 = cols 4-7)
    ld1 {v0.4s, v1.4s}, [x17]
    add x17, x17, x10 // Advance B by ldb bytes

    // 2. Load 8 scalars from A
    ldr s2, [x24], #4
    ldr s3, [x25], #4
    ldr s4, [x26], #4
    ldr s5, [x27], #4
    ldr s6, [x28], #4
    ldr s7, [x12], #4
    ldr s8, [x13], #4
    ldr s9, [x14], #4

    // 3. Compute 16 parallel FMAs across the 8x8 tile
    fmla v16.4s, v0.4s, v2.s[0]
    fmla v17.4s, v1.4s, v2.s[0]
    fmla v18.4s, v0.4s, v3.s[0]
    fmla v19.4s, v1.4s, v3.s[0]
    fmla v20.4s, v0.4s, v4.s[0]
    fmla v21.4s, v1.4s, v4.s[0]
    fmla v22.4s, v0.4s, v5.s[0]
    fmla v23.4s, v1.4s, v5.s[0]
    fmla v24.4s, v0.4s, v6.s[0]
    fmla v25.4s, v1.4s, v6.s[0]
    fmla v26.4s, v0.4s, v7.s[0]
    fmla v27.4s, v1.4s, v7.s[0]
    fmla v28.4s, v0.4s, v8.s[0]
    fmla v29.4s, v1.4s, v8.s[0]
    fmla v30.4s, v0.4s, v9.s[0]
    fmla v31.4s, v1.4s, v9.s[0]

    subs x8, x8, #1
    b.ne .L_k_loop

.L_k_done:
    // Scale accumulators by alpha: acc = acc * alpha
    fmul v16.4s, v16.4s, v14.4s
    fmul v17.4s, v17.4s, v14.4s
    fmul v18.4s, v18.4s, v14.4s
    fmul v19.4s, v19.4s, v14.4s
    fmul v20.4s, v20.4s, v14.4s
    fmul v21.4s, v21.4s, v14.4s
    fmul v22.4s, v22.4s, v14.4s
    fmul v23.4s, v23.4s, v14.4s
    fmul v24.4s, v24.4s, v14.4s
    fmul v25.4s, v25.4s, v14.4s
    fmul v26.4s, v26.4s, v14.4s
    fmul v27.4s, v27.4s, v14.4s
    fmul v28.4s, v28.4s, v14.4s
    fmul v29.4s, v29.4s, v14.4s
    fmul v30.4s, v30.4s, v14.4s
    fmul v31.4s, v31.4s, v14.4s

    // Calculate pointer to C[i, j]
    mul x12, x21, x11 // i * ldc
    lsl x13, x23, #2  // j * 4
    add x12, x12, x13
    add x12, x2, x12  // c_ptr

    // Dispatch based on epilogue_mode (in x20)
    // 0: NONE (GEMM with beta * C)
    // 1: BIAS
    // 2: BIAS + RELU
    // 3: BIAS + GELU
    cmp x20, #0
    b.eq .L_epilogue_none
    cmp x20, #1
    b.eq .L_epilogue_bias
    cmp x20, #2
    b.eq .L_epilogue_bias_relu
    cmp x20, #3
    b.eq .L_epilogue_bias_gelu

    // Default fallback: direct store
    b .L_store_tile

// ----------------------------------------------------
// E_0: Classical GEMM (acc + beta * C)
// ----------------------------------------------------
.L_epilogue_none:
    // Row 0
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v16.4s, v2.4s, v15.4s
    fmla v17.4s, v3.4s, v15.4s
    st1 {v16.4s, v17.4s}, [x12]
    add x12, x12, x11

    // Row 1
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v18.4s, v2.4s, v15.4s
    fmla v19.4s, v3.4s, v15.4s
    st1 {v18.4s, v19.4s}, [x12]
    add x12, x12, x11

    // Row 2
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v20.4s, v2.4s, v15.4s
    fmla v21.4s, v3.4s, v15.4s
    st1 {v20.4s, v21.4s}, [x12]
    add x12, x12, x11

    // Row 3
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v22.4s, v2.4s, v15.4s
    fmla v23.4s, v3.4s, v15.4s
    st1 {v22.4s, v23.4s}, [x12]
    add x12, x12, x11

    // Row 4
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v24.4s, v2.4s, v15.4s
    fmla v25.4s, v3.4s, v15.4s
    st1 {v24.4s, v25.4s}, [x12]
    add x12, x12, x11

    // Row 5
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v26.4s, v2.4s, v15.4s
    fmla v27.4s, v3.4s, v15.4s
    st1 {v26.4s, v27.4s}, [x12]
    add x12, x12, x11

    // Row 6
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v28.4s, v2.4s, v15.4s
    fmla v29.4s, v3.4s, v15.4s
    st1 {v28.4s, v29.4s}, [x12]
    add x12, x12, x11

    // Row 7
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v30.4s, v2.4s, v15.4s
    fmla v31.4s, v3.4s, v15.4s
    st1 {v30.4s, v31.4s}, [x12]

    b .L_next_tile

// ----------------------------------------------------
// E_1: In-Register BiasAdd
// ----------------------------------------------------
.L_epilogue_bias:
    // Load 8 bias values at offset j (v4 = cols 0-3, v5 = cols 4-7)
    lsl x14, x23, #2
    add x14, x19, x14 // bias + j*4
    ld1 {v4.4s, v5.4s}, [x14]

    // In-register addition across all 8 rows
    fadd v16.4s, v16.4s, v4.4s
    fadd v17.4s, v17.4s, v5.4s
    fadd v18.4s, v18.4s, v4.4s
    fadd v19.4s, v19.4s, v5.4s
    fadd v20.4s, v20.4s, v4.4s
    fadd v21.4s, v21.4s, v5.4s
    fadd v22.4s, v22.4s, v4.4s
    fadd v23.4s, v23.4s, v5.4s
    fadd v24.4s, v24.4s, v4.4s
    fadd v25.4s, v25.4s, v5.4s
    fadd v26.4s, v26.4s, v4.4s
    fadd v27.4s, v27.4s, v5.4s
    fadd v28.4s, v28.4s, v4.4s
    fadd v29.4s, v29.4s, v5.4s
    fadd v30.4s, v30.4s, v4.4s
    fadd v31.4s, v31.4s, v5.4s

    b .L_store_tile

// ----------------------------------------------------
// E_2: In-Register BiasAdd + ReLU
// ----------------------------------------------------
.L_epilogue_bias_relu:
    // Load 8 bias values
    lsl x14, x23, #2
    add x14, x19, x14
    ld1 {v4.4s, v5.4s}, [x14]

    // In-register addition
    fadd v16.4s, v16.4s, v4.4s
    fadd v17.4s, v17.4s, v5.4s
    fadd v18.4s, v18.4s, v4.4s
    fadd v19.4s, v19.4s, v5.4s
    fadd v20.4s, v20.4s, v4.4s
    fadd v21.4s, v21.4s, v5.4s
    fadd v22.4s, v22.4s, v4.4s
    fadd v23.4s, v23.4s, v5.4s
    fadd v24.4s, v24.4s, v4.4s
    fadd v25.4s, v25.4s, v5.4s
    fadd v26.4s, v26.4s, v4.4s
    fadd v27.4s, v27.4s, v5.4s
    fadd v28.4s, v28.4s, v4.4s
    fadd v29.4s, v29.4s, v5.4s
    fadd v30.4s, v30.4s, v4.4s
    fadd v31.4s, v31.4s, v5.4s

    // ReLU: max(0, x) using zero vector v0
    movi v0.4s, #0
    fmax v16.4s, v16.4s, v0.4s
    fmax v17.4s, v17.4s, v0.4s
    fmax v18.4s, v18.4s, v0.4s
    fmax v19.4s, v19.4s, v0.4s
    fmax v20.4s, v20.4s, v0.4s
    fmax v21.4s, v21.4s, v0.4s
    fmax v22.4s, v22.4s, v0.4s
    fmax v23.4s, v23.4s, v0.4s
    fmax v24.4s, v24.4s, v0.4s
    fmax v25.4s, v25.4s, v0.4s
    fmax v26.4s, v26.4s, v0.4s
    fmax v27.4s, v27.4s, v0.4s
    fmax v28.4s, v28.4s, v0.4s
    fmax v29.4s, v29.4s, v0.4s
    fmax v30.4s, v30.4s, v0.4s
    fmax v31.4s, v31.4s, v0.4s

    b .L_store_tile

// ----------------------------------------------------
// E_3: In-Register BiasAdd + GELU (Tanh/Clamp approx)
// GELU(x) = 0.5 * x * (1 + clamp(0.79788456 * (x + 0.044715 * x^3), -1, 1))
// ----------------------------------------------------
.L_epilogue_bias_gelu:
    // Load 8 bias values
    lsl x14, x23, #2
    add x14, x19, x14
    ld1 {v4.4s, v5.4s}, [x14]

    // In-register bias addition
    fadd v16.4s, v16.4s, v4.4s
    fadd v17.4s, v17.4s, v5.4s
    fadd v18.4s, v18.4s, v4.4s
    fadd v19.4s, v19.4s, v5.4s
    fadd v20.4s, v20.4s, v4.4s
    fadd v21.4s, v21.4s, v5.4s
    fadd v22.4s, v22.4s, v4.4s
    fadd v23.4s, v23.4s, v5.4s
    fadd v24.4s, v24.4s, v4.4s
    fadd v25.4s, v25.4s, v5.4s
    fadd v26.4s, v26.4s, v4.4s
    fadd v27.4s, v27.4s, v5.4s
    fadd v28.4s, v28.4s, v4.4s
    fadd v29.4s, v29.4s, v5.4s
    fadd v30.4s, v30.4s, v4.4s
    fadd v31.4s, v31.4s, v5.4s

    // GELU computation in-place
    // Constants:
    // c_half = 0.5 (v0), c_one = 1.0 (v1), c_sqrt = 0.79788456 (v2), c_coeff = 0.044715 (v3), c_neg_one = -1.0 (v4)
    movz w14, #0x3f00, lsl #16 // 0.5
    fmov s0, w14
    dup v0.4s, v0.s[0]

    movz w14, #0x3f80, lsl #16 // 1.0
    fmov s1, w14
    dup v1.4s, v1.s[0]

    movz w14, #0xbf80, lsl #16 // -1.0
    fmov s4, w14
    dup v4.4s, v4.s[0]

    movz w14, #0x422a
    movk w14, #0x3f4c, lsl #16 // 0.79788456
    fmov s2, w14
    dup v2.4s, v2.s[0]

    movz w14, #0x2713
    movk w14, #0x3d37, lsl #16 // 0.044715
    fmov s3, w14
    dup v3.4s, v3.s[0]

    // Macro-unfolded evaluation for each of the 16 accumulators:
    // For accumulator vAcc:
    // vT1 = vAcc * vAcc
    // vT2 = vT1 * c_coeff + c_one (actually: x + 0.044715*x^3 = x * (1 + 0.044715*x^2))
    // vT2 = vT2 * vAcc * c_sqrt
    // vT2 = clamp(vT2, -1, 1) + 1.0
    // vAcc = 0.5 * vAcc * vT2

    // Macro for evaluating GELU in-place on an accumulator register:
    .macro COMPUTE_GELU acc
    fmul v5.4s, \acc\().4s, \acc\().4s     // x^2
    fmul v5.4s, v5.4s, v3.4s               // 0.044715 * x^2
    fadd v5.4s, v5.4s, v1.4s               // 1.0 + 0.044715 * x^2
    fmul v5.4s, v5.4s, \acc\().4s          // x * (1.0 + 0.044715 * x^2)
    fmul v5.4s, v5.4s, v2.4s               // 0.79788456 * ...
    fmax v5.4s, v5.4s, v4.4s               // clamp lower bound (-1.0)
    fmin v5.4s, v5.4s, v1.4s               // clamp upper bound (+1.0)
    fadd v5.4s, v5.4s, v1.4s               // 1.0 + clamp(...)
    fmul v5.4s, v5.4s, v0.4s               // 0.5 * (1.0 + clamp)
    fmul \acc\().4s, \acc\().4s, v5.4s     // x * 0.5 * (1.0 + clamp)
    .endm

    COMPUTE_GELU v16
    COMPUTE_GELU v17
    COMPUTE_GELU v18
    COMPUTE_GELU v19
    COMPUTE_GELU v20
    COMPUTE_GELU v21
    COMPUTE_GELU v22
    COMPUTE_GELU v23
    COMPUTE_GELU v24
    COMPUTE_GELU v25
    COMPUTE_GELU v26
    COMPUTE_GELU v27
    COMPUTE_GELU v28
    COMPUTE_GELU v29
    COMPUTE_GELU v30
    COMPUTE_GELU v31

    b .L_store_tile

// ----------------------------------------------------
// Direct store of the 8x8 tile (Rows 0-7)
// ----------------------------------------------------
.L_store_tile:
    // Row 0
    st1 {v16.4s, v17.4s}, [x12]
    add x12, x12, x11
    // Row 1
    st1 {v18.4s, v19.4s}, [x12]
    add x12, x12, x11
    // Row 2
    st1 {v20.4s, v21.4s}, [x12]
    add x12, x12, x11
    // Row 3
    st1 {v22.4s, v23.4s}, [x12]
    add x12, x12, x11
    // Row 4
    st1 {v24.4s, v25.4s}, [x12]
    add x12, x12, x11
    // Row 5
    st1 {v26.4s, v27.4s}, [x12]
    add x12, x12, x11
    // Row 6
    st1 {v28.4s, v29.4s}, [x12]
    add x12, x12, x11
    // Row 7
    st1 {v30.4s, v31.4s}, [x12]

.L_next_tile:
    // Advance N by 8
    add x23, x23, #8
    b .L_n_loop

.L_n_scalar:
    // Advance M by 8
    add x21, x21, #8
    b .L_m_loop

.L_m_scalar:
    // Clean finish
    mov x0, #0 // return 0 (success)

    // --- E ---
    ldp d8,  d9,  [sp, 0]
    ldp d10, d11, [sp, 16]
    ldp d12, d13, [sp, 32]
    ldp d14, d15, [sp, 48]
    add sp, sp, #64

    ldp x19, x20, [sp, 16]
    ldp x21, x22, [sp, 32]
    ldp x23, x24, [sp, 48]
    ldp x25, x26, [sp, 64]
    ldp x27, x28, [sp, 80]
    ldp x29, x30, [sp], #96
    ret

#endif
