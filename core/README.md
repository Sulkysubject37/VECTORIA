# VECTORIA Core Substrate

**Foundational Computational & Hardware Substrate**

`core` is the minimal, zero-dependency computational substrate that powers domain runtimes (`vectorium`, `vectorius`, `vectorion`). It provides hand-optimized ARM64 NEON assembly microkernels, page-aligned zero-copy memory arenas, strided tensor descriptors, an asymmetric heterogeneous threadpool, a Roofline auto-router, and Representation-Level Control Surface (RLCS) sensors.

---

## 1. Directory Structure

```
core/
├── asm/
│   ├── gemm_tiled_8x8_neon.S       # 8x8 FP32 outer-product tile in registers v16-v31
│   ├── gemm_fused_epilogue_neon.S   # In-register GEMM + BiasAdd + ReLU/GELU epilogue
│   ├── pack_128byte_soa_neon.S      # 128-byte cache-line aligned SoA transformations
│   ├── layernorm_neon.S             # Vectorized reciprocal variance LayerNorm
│   ├── softmax_neon.S               # Numerically stable vectorized Softmax
│   ├── attention_scores_neon.S      # Scaled dot-product query-key score kernel
│   └── rlcs_sensors_neon.S          # Vectorized RLCS sensors (D_i, T_i, A_i)
├── build.zig                        # Substrate build manifest and test runner
├── core.zig                         # Root module re-exporting all substrate APIs
├── memory.zig                       # Page-aligned Arena allocator & zero-copy UMA bridge
├── tensor.zig                       # N-dimensional strided tensor geometry & packing
├── threadpool.zig                   # Asymmetric multicore scheduler (Firestorm + Icestorm)
├── router.zig                       # Analytical Roofline model and shape dispatch selector
└── rlcs.zig                         # Formal Representation-Level Control Surface
```

---

## 2. Mathematical & Microarchitectural Invariants

### 2.1 Bitwise Determinism
- Floating-point reductions follow strictly locked accumulation topologies.
- Two executions of identical code with identical input data yield $0.000000$ bitwise drift across runs on the same hardware.

### 2.2 Explicit Memory Invariants (`memory.zig`)
- **Virtual Memory Alignment**: Base allocation pointers align to 16 KB boundaries (`posix.mmap` with `MAP_ANONYMOUS | MAP_PRIVATE`).
- **SIMD Cache-Line Alignment**: All sub-allocations align to 64 bytes (`@alignOf` and padding checks).
- **Zero-Copy Host-to-Device Bridging**: Direct integration with hardware address spaces (e.g., Apple Metal `newBufferWithBytesNoCopy`) without copying host pages.

### 2.3 Representation-Level Control Surface (`rlcs.zig`)
Emits discrete governance signals over latent representations $z \in \mathbb{R}^d$ without modifying network weights:
- **Population Distance ($D_i$)**:
  $$D_i = \frac{\|z - \mu_c\|_2}{\sigma_c + \epsilon}$$
- **Temporal Consistency ($T_i$)**:
  $$T_i = \exp\left(-\|z_t - z_{t-1}\|_2\right)$$
- **Model Agreement ($A_i$)**:
  $$A_i = \frac{z_1 \cdot z_2}{\|z_1\|_2 \|z_2\|_2 + \epsilon}$$
- **Arbitration**: Evaluated via conservative-OR logic (`ABSTAIN` $>$ `DEFER` $>$ `PROCEED`).

---

## 3. Standalone Substrate Verification

```bash
cd core
zig build test
```
*Compiles all ARM64 NEON microkernels and executes all embedded unit test blocks.*
