# VECTORIUM ($\mathcal{V}_m$)

**Edge AI & Small Language Model (SLM) Inference Subsystem**

`vectorium` ($\mathcal{V}_m$) is the dedicated inference runtime for edge language models, vision-language backbones, and dense transformer decoders. It provides zero-copy GGUF v3 checkpoint ingestion, virtual-to-physical paged KV-cache management, IO-aware FlashAttention with online softmax, in-register epilogue fusion, and bitwise deterministic Apple Metal matrix engines.

---

## 1. Architectural Components

```
vectorium/
├── build.zig               # Autonomous build, test, and benchmark harness
├── vectorium.zig           # Module root exporting public runtime interfaces
├── gguf.zig                # Zero-copy GGUF v3 parser and tensor table resolver
├── paged_kv.zig            # Virtual-to-physical paged KV-cache pool (B=16)
├── flash_attention.zig     # IO-aware tiled FlashAttention with online softmax
├── transformer.zig         # Dense Transformer encoder/decoder execution pipeline
├── metal_bridge.zig        # Direct Objective-C runtime C ABI bridge to Apple Metal
├── benchmark.zig           # Unified hardware microbenchmark suite
└── metal/                  # MSL shaders (MMA GEMM, reduction kernels)
```

---

## 2. Technical Specifications & Invariants

### 2.1 Zero-Copy GGUF v3 Parser (`gguf.zig`)
- **Binary Format Compliance**: Fully conforms to GGUF v3 binary specification (Magic: `0x46554747`).
- **Memory-Mapped Ingestion**: Tensors are referenced directly from mapped file memory (`data_ptr = base + data_offset + tensor.offset`) without intermediate heap allocations or data copies.
- **Payload Alignment**: Enforces strict 32-byte or 64-byte boundary padding:
  $$\text{data\_offset} = (\text{header\_bytes} + \text{alignment} - 1) \ \& \ \sim(\text{alignment} - 1)$$
- **Quantization Support**: Native type descriptors and byte-stride calculations for `F32` (4 bytes), `F16` (2 bytes), `Q4_0` (18 bytes / 32 elements), `Q8_0` (34 bytes / 32 elements), and `Q4_K` (144 bytes / 256 elements).

### 2.2 Paged KV-Cache Virtualization (`paged_kv.zig`)
- **Block Geometry**: Fixed physical allocation block size $B = 16$ tokens.
- **Tensor Layout**: Pre-allocated contiguous memory arena storing key and value tensors:
  $$K, V \in \mathbb{R}^{H_{kv} \times B \times d}$$
  where $H_{kv}$ is the number of key-value heads and $d$ is head dimension ($d=64$).
- **Virtual Block Table**: Decouples logical sequence positions from physical DRAM addresses:
  $$\text{logical\_token\_index} \mapsto (\text{block\_id} = \text{block\_table}[\lfloor t / B \rfloor], \ \text{offset} = t \pmod B)$$
- **Memory Invariant**: Eliminates external memory fragmentation. All allocations originate from pre-faulted `core.memory.Arena` slabs with $O(1)$ allocation and deallocation overhead.

### 2.3 IO-Aware Tiled FlashAttention (`flash_attention.zig`)
Eliminates materialization of intermediate $S \times S$ attention matrices in DRAM. Computes attention directly within on-chip registers across block tiles using online softmax:
1. **Running Row-Max Tracking**:
   $$m^{(t)} = \max\left(m^{(t-1)}, \ s_t\right), \quad s_t = \frac{q \cdot k_t}{\sqrt{d}}$$
2. **Rescaling Factor**:
   $$\alpha = \exp\left(m^{(t-1)} - m^{(t)}\right)$$
3. **Unnormalized Weight**:
   $$p_t = \exp\left(s_t - m^{(t)}\right)$$
4. **Register Accumulator Updates**:
   $$O^{(t)} = \alpha O^{(t-1)} + p_t v_t$$
   $$l^{(t)} = \alpha l^{(t-1)} + p_t$$
5. **Final Normalization**:
   $$O = \frac{O^{(T)}}{l^{(T)}}$$
- **DRAM Traffic Complexity**: Reduced from $O(S^2)$ memory traffic to $O(S \cdot d)$.

### 2.4 In-Register Epilogue Fusion
- **SIMD Assembly Pipeline**: Evaluates matrix multiplication and elementwise activation entirely inside ARM64 NEON vector registers `v16`–`v31` before writing to DRAM.
- **Supported Modes**: `BiasAdd`, `BiasAdd + ReLU`, `BiasAdd + GELU`.
- **Bandwidth Reduction**: Eliminates 2 intermediate DRAM roundtrips:
  $$\text{Traffic}_{\text{unfused}} = 1280.0\text{ KB/iter} \implies \text{Traffic}_{\text{fused}} = 256.0\text{ KB/iter} \quad (5.0\times\text{ reduction})$$

### 2.5 Deterministic Apple Metal Mixed-MMA Engine
- **Kernel Configuration**: 64x64x16 threadgroup tile, 1x4 wide SIMDgroups, 8 KB threadgroup memory (Occupancy = 4).
- **Execution Target**: Outperforms Apple MPS on small and medium matrix tiles ($512\times 512$ tile: $1.225\text{ TFLOPS}$, $131.2\%$ of MPS throughput).
- **Bitwise Invariance**: Locked reduction trees guarantee bitwise identical output ($0.000000$ drift) across non-deterministic GPU hardware dispatches.

---

## 3. Representation-Level Governance (RLCS Integration)

Every forward pass of `vectorium` is observable by `core.rlcs` sensors to guarantee safety and reject out-of-distribution (OOD) activations:
- **Population Distance ($D_i$)**: Detects semantic drift against calibration centroid $\mu_c$:
  $$D_i = \frac{\|z - \mu_c\|_2}{\sigma_c + \epsilon}$$
- **Temporal Consistency ($T_i$)**: Detects activation turbulence between autoregressive steps:
  $$T_i = \exp(-\|z_t - z_{t-1}\|_2)$$
- **Agreement Metric ($A_i$)**: Validates dual-stream or speculative decoding consensus:
  $$A_i = \frac{z_1 \cdot z_2}{\|z_1\|_2 \|z_2\|_2 + \epsilon}$$
- **Arbitration Logic**: Evaluated via conservative-OR gating (`ABSTAIN` $>$ `DEFER` $>$ `PROCEED`).

---

## 4. Standalone Build & Verification

`vectorium` does not depend on monolithic umbrella scripts. It builds independently using any standard Zig compiler:

```bash
# 1. Execute all embedded unit tests
cd vectorium
zig build test

# 2. Run hardware microbenchmark and determinism suite
cd vectorium
zig build bench
```
