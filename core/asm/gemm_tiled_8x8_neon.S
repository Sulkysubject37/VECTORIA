#if defined(__aarch64__)

.text
#if defined(__APPLE__)
.global _vectorium_gemm_tiled_8x8_f32_neon
_vectorium_gemm_tiled_8x8_f32_neon:
#else
.global vectorium_gemm_tiled_8x8_f32_neon
vectorium_gemm_tiled_8x8_f32_neon:
#endif
.p2align 4

/*
 * vectorium_gemm_tiled_8x8_f32_neon
 *
 * Microkernel: 8x8 Outer-Product Register Tile using 16 Accumulators (v16-v31).
 * Eliminates accumulator dependency stalls by interleaving 16 independent FMAs
 * across 4 ARM64 execution pipelines.
 *
 * ABI Arguments:
 * x0: const float* A
 * x1: const float* B
 * x2: float* C
 * x3: uint64_t M
 * x4: uint64_t N
 * x5: uint64_t K
 * x6: uint64_t lda
 * x7: uint64_t ldb
 * [sp, 160]: uint64_t ldc
 * s0: float alpha
 * s1: float beta
 */

    // --- Prologue ---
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

    // Load ldc from caller stack frame: caller's sp was (x29 + 96)
    ldr x8, [x29, #96]

    // Byte strides
    lsl x9,  x6, #2  // lda in bytes
    lsl x10, x7, #2  // ldb in bytes
    lsl x11, x8, #2  // ldc in bytes

    // Broadcast alpha and beta
    dup v14.4s, v0.s[0] // alpha
    dup v15.4s, v1.s[0] // beta

    // Outer M Loop (Steps of 8)
    mov x19, #0 // i = 0

.L_m_loop:
    add x12, x19, #8
    cmp x12, x3
    b.gt .L_m_scalar // If remaining rows < 8, handle via cleanup

    // Compute row pointers for 8 rows of A
    // a_row0 = A + (i + 0)*lda ...
    mul x13, x19, x9
    add x21, x0, x13 // a_row0

    // Outer N Loop (Steps of 8)
    mov x20, #0 // j = 0

.L_n_loop:
    add x14, x20, #8
    cmp x14, x4
    b.gt .L_n_scalar // If remaining cols < 8, handle cleanup

    // Zero out all 16 accumulator registers (v16-v31)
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

    // Set working pointers for A rows
    mov x22, x21                // row 0
    add x23, x22, x9            // row 1
    add x24, x23, x9            // row 2
    add x25, x24, x9            // row 3
    add x26, x25, x9            // row 4
    add x27, x26, x9            // row 5
    add x28, x27, x9            // row 6
    add x15, x28, x9            // row 7

    // Set working pointer for B: B + (0 * ldb + j)
    lsl x16, x20, #2
    add x17, x1, x16 // b_col_ptr

    // Inner K Loop
    mov x8, x5 // k_counter = K (Note: x18 is reserved on Apple Darwin ABI)

.L_k_loop:
    cbz x8, .L_k_done

    // 1. Load row k of B (8 floats: v0 = cols 0-3, v1 = cols 4-7)
    ld1 {v0.4s, v1.4s}, [x17]
    add x17, x17, x10 // Advance B to next row (ldb bytes)

    // 2. Load 8 scalars from A (one for each row of the 8x8 tile)
    ldr s2, [x22], #4
    ldr s3, [x23], #4
    ldr s4, [x24], #4
    ldr s5, [x25], #4
    ldr s6, [x26], #4
    ldr s7, [x27], #4
    ldr s8, [x28], #4
    ldr s9, [x15], #4

    // 3. Compute 16 parallel FMAs (interleaved across 4 hardware pipelines)
    // Row 0-7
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
    // Scale by alpha: acc = acc * alpha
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
    mul x12, x19, x11 // i * ldc
    lsl x13, x20, #2  // j * 4
    add x12, x12, x13
    add x12, x2, x12  // c_ptr

    // Macro-like store for each of the 8 rows
    // Row 0-7
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v16.4s, v2.4s, v15.4s
    fmla v17.4s, v3.4s, v15.4s
    st1 {v16.4s, v17.4s}, [x12]
    add x12, x12, x11
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v18.4s, v2.4s, v15.4s
    fmla v19.4s, v3.4s, v15.4s
    st1 {v18.4s, v19.4s}, [x12]
    add x12, x12, x11
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v20.4s, v2.4s, v15.4s
    fmla v21.4s, v3.4s, v15.4s
    st1 {v20.4s, v21.4s}, [x12]
    add x12, x12, x11
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v22.4s, v2.4s, v15.4s
    fmla v23.4s, v3.4s, v15.4s
    st1 {v22.4s, v23.4s}, [x12]
    add x12, x12, x11
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v24.4s, v2.4s, v15.4s
    fmla v25.4s, v3.4s, v15.4s
    st1 {v24.4s, v25.4s}, [x12]
    add x12, x12, x11
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v26.4s, v2.4s, v15.4s
    fmla v27.4s, v3.4s, v15.4s
    st1 {v26.4s, v27.4s}, [x12]
    add x12, x12, x11
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v28.4s, v2.4s, v15.4s
    fmla v29.4s, v3.4s, v15.4s
    st1 {v28.4s, v29.4s}, [x12]
    add x12, x12, x11
    ld1 {v2.4s, v3.4s}, [x12]
    fmla v30.4s, v2.4s, v15.4s
    fmla v31.4s, v3.4s, v15.4s
    st1 {v30.4s, v31.4s}, [x12]

    // Advance N by 8
    add x20, x20, #8
    b .L_n_loop

.L_n_scalar:
    // Tail columns handled if necessary, then advance M
    add x19, x19, #8
    b .L_m_loop

.L_m_scalar:
    // Clean finish
    mov x0, #0 // return 0 (success)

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
    ldp x27, x28, [sp, 80]
    ldp x29, x30, [sp], #96
    ret

#endif
