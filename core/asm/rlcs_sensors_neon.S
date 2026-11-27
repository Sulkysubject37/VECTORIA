// ============================================================================
// VECTORIA Core Substrate: RLCS Sensors Microkernel (ARM64 NEON)
// Operations:
//   1. Population Consistency (D): D = ||z - mu||_2 / (sigma + eps)
//   2. Temporal Consistency (T):   T = exp(-||z_curr - z_prev||_2)
//   3. Agreement Consistency (A):  A = (z1 . z2) / (||z1||_2 * ||z2||_2 + eps)
// Invariants: Forward-only, O(d) execution, bitwise deterministic.
// ============================================================================

.text
.align 4

// ----------------------------------------------------------------------------
// float vectoria_rlcs_population_d(
//     const float *z,      // x0
//     const float *mu,     // x1
//     float sigma,         // s0
//     uint64_t dim,        // x2
//     float eps            // s1
// );
// ----------------------------------------------------------------------------
.global _vectoria_rlcs_population_d
.global vectoria_rlcs_population_d
_vectoria_rlcs_population_d:
vectoria_rlcs_population_d:
    fmov    s30, s0                     // Preserve sigma
    fmov    s31, s1                     // Preserve eps

    movi    v4.4s, #0                   // Accumulator for sum of squared diffs
    movi    v5.4s, #0

    lsr     x3, x2, #3                  // x3 = dim / 8
    cbz     x3, .Lpop_tail_4

.Lpop_loop_8:
    ldp     q0, q1, [x0], #32           // Load 8 floats of z
    ldp     q2, q3, [x1], #32           // Load 8 floats of mu
    fsub    v0.4s, v0.4s, v2.4s         // z[0..3] - mu[0..3]
    fsub    v1.4s, v1.4s, v3.4s         // z[4..7] - mu[4..7]
    fmla    v4.4s, v0.4s, v0.4s
    fmla    v5.4s, v1.4s, v1.4s
    subs    x3, x3, #1
    b.ne    .Lpop_loop_8

    fadd    v4.4s, v4.4s, v5.4s

.Lpop_tail_4:
    tbz     x2, #2, .Lpop_tail_scalar   // If bit 2 is 0, skip 4-element chunk
    ldr     q0, [x0], #16
    ldr     q2, [x1], #16
    fsub    v0.4s, v0.4s, v2.4s
    fmla    v4.4s, v0.4s, v0.4s

.Lpop_tail_scalar:
    // Horizontal reduction of v4
    faddp   v4.4s, v4.4s, v4.4s
    faddp   s4, v4.2s

    // Remainder 1-3 elements
    ands    x3, x2, #3
    b.eq    .Lpop_finish

.Lpop_scalar_loop:
    ldr     s0, [x0], #4
    ldr     s2, [x1], #4
    fsub    s0, s0, s2
    fmadd   s4, s0, s0, s4
    subs    x3, x3, #1
    b.ne    .Lpop_scalar_loop

.Lpop_finish:
    fsqrt   s4, s4                      // s4 = ||z - mu||_2
    fadd    s30, s30, s31               // s30 = sigma + eps
    fdiv    s0, s4, s30                 // s0 = D
    ret

// ----------------------------------------------------------------------------
// float vectoria_rlcs_temporal_t(
//     const float *z_curr, // x0
//     const float *z_prev, // x1
//     uint64_t dim         // x2
// );
// ----------------------------------------------------------------------------
.global _vectoria_rlcs_temporal_t
.global vectoria_rlcs_temporal_t
_vectoria_rlcs_temporal_t:
vectoria_rlcs_temporal_t:
    movi    v4.4s, #0
    movi    v5.4s, #0

    lsr     x3, x2, #3
    cbz     x3, .Ltemp_tail_4

.Ltemp_loop_8:
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x1], #32
    fsub    v0.4s, v0.4s, v2.4s
    fsub    v1.4s, v1.4s, v3.4s
    fmla    v4.4s, v0.4s, v0.4s
    fmla    v5.4s, v1.4s, v1.4s
    subs    x3, x3, #1
    b.ne    .Ltemp_loop_8

    fadd    v4.4s, v4.4s, v5.4s

.Ltemp_tail_4:
    tbz     x2, #2, .Ltemp_tail_scalar
    ldr     q0, [x0], #16
    ldr     q2, [x1], #16
    fsub    v0.4s, v0.4s, v2.4s
    fmla    v4.4s, v0.4s, v0.4s

.Ltemp_tail_scalar:
    faddp   v4.4s, v4.4s, v4.4s
    faddp   s4, v4.2s

    ands    x3, x2, #3
    b.eq    .Ltemp_finish

.Ltemp_scalar_loop:
    ldr     s0, [x0], #4
    ldr     s2, [x1], #4
    fsub    s0, s0, s2
    fmadd   s4, s0, s0, s4
    subs    x3, x3, #1
    b.ne    .Ltemp_scalar_loop

.Ltemp_finish:
    fsqrt   s4, s4                      // s4 = dist = ||z_curr - z_prev||_2
    fneg    s4, s4                      // x = -dist <= 0

    // Clamp x to [-16.0, 0.0]
    movz    w3, #0xc180, lsl #16        // -16.0f in IEEE-754 (0xC1800000)
    fmov    s5, w3
    fmax    s4, s4, s5

    // Horner evaluation for exp(x) on x in [-16, 0]:
    // exp(x) ~ 1 + x*(1 + x*(0.5 + x*(0.16666667 + x*0.04166667)))
    movz    w3, #0x3d2a, lsl #16
    movk    w3, #0xaaa8                 // c4 = 0.04166667 (1/24)
    fmov    s1, w3

    movz    w3, #0x3e2a, lsl #16
    movk    w3, #0xaaab                 // c3 = 0.16666667 (1/6)
    fmov    s2, w3

    movz    w3, #0x3f00, lsl #16        // c2 = 0.5 (1/2)
    fmov    s3, w3

    fmov    s0, #1.0                    // c1 = 1.0

    // p = c3 + x * c4
    fmadd   s2, s4, s1, s2
    // p = c2 + x * p
    fmadd   s3, s4, s2, s3
    // p = 1.0 + x * p
    fmadd   s0, s4, s3, s0
    // res = 1.0 + x * s0
    fmov    s1, #1.0
    fmadd   s0, s4, s0, s1

    // Clamped lower bound 0.0
    fmov    s1, #0.0
    fmax    s0, s0, s1
    ret

// ----------------------------------------------------------------------------
// float vectoria_rlcs_agreement_a(
//     const float *z1,     // x0
//     const float *z2,     // x1
//     uint64_t dim,        // x2
//     float eps            // s0
// );
// ----------------------------------------------------------------------------
.global _vectoria_rlcs_agreement_a
.global vectoria_rlcs_agreement_a
_vectoria_rlcs_agreement_a:
vectoria_rlcs_agreement_a:
    fmov    s31, s0                     // Preserve eps

    movi    v4.4s, #0                   // dot product accumulator
    movi    v5.4s, #0                   // norm1 accumulator
    movi    v6.4s, #0                   // norm2 accumulator

    lsr     x3, x2, #2
    cbz     x3, .Lagree_tail_scalar

.Lagree_loop_4:
    ldr     q0, [x0], #16
    ldr     q1, [x1], #16
    fmla    v4.4s, v0.4s, v1.4s         // z1 * z2
    fmla    v5.4s, v0.4s, v0.4s         // z1^2
    fmla    v6.4s, v1.4s, v1.4s         // z2^2
    subs    x3, x3, #1
    b.ne    .Lagree_loop_4

.Lagree_tail_scalar:
    faddp   v4.4s, v4.4s, v4.4s
    faddp   s4, v4.2s                   // s4 = dot

    faddp   v5.4s, v5.4s, v5.4s
    faddp   s5, v5.2s                   // s5 = norm1^2

    faddp   v6.4s, v6.4s, v6.4s
    faddp   s6, v6.2s                   // s6 = norm2^2

    ands    x3, x2, #3
    b.eq    .Lagree_finish

.Lagree_scalar_loop:
    ldr     s1, [x0], #4
    ldr     s2, [x1], #4
    fmadd   s4, s1, s2, s4
    fmadd   s5, s1, s1, s5
    fmadd   s6, s2, s2, s6
    subs    x3, x3, #1
    b.ne    .Lagree_scalar_loop

.Lagree_finish:
    fsqrt   s5, s5                      // s5 = ||z1||_2
    fsqrt   s6, s6                      // s6 = ||z2||_2
    fmul    s5, s5, s6                  // s5 = ||z1|| * ||z2||
    fadd    s5, s5, s31                 // s5 = ||z1|| * ||z2|| + eps
    fdiv    s0, s4, s5                  // s0 = A = dot / denom
    ret
