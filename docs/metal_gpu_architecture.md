# Deterministic Metal GPU Execution Engine

## 1. Architectural Overview

The VECTORIA Metal GPU execution engine provides a high-throughput, strictly deterministic data plane on Apple Silicon. It executes matrix operations through direct Metal Shading Language (MSL) compute pipelines managed via raw Objective-C runtime ABI calls (`objc_msgSend`), eliminating C++ dependencies, dynamic runtime allocations, and proprietary framework overheads.

```
+-----------------------------------------------------------------------------+
|                               CPU Host Plane                                |
|  Zig Runtime Arena -> Page-Aligned OS Virtual Memory (16 KB Apple Page)     |
+-----------------------------------------------------------------------------+
                                       | Zero-Copy Direct Pointer Sharing
                                       v
+-----------------------------------------------------------------------------+
|                          Apple Metal Unified Memory                         |
|  MTLBuffer (StorageModeShared) -> Exact Identity: ptr(MTLBuffer) == base_ptr|
+-----------------------------------------------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                           GPU Core Data Plane                               |
|  Execution Tile: 64x64x16 | Occupancy: 4 | 8 KB SRAM per Threadgroup         |
|  1x4 Wide SIMDgroups (4 Warps) -> 100% Broadcast Reuse of Operand A         |
|  Software Double-Buffering (Ping-Pong As[0..1], Bs[0..1])                   |
|  Hardware Execution: Apple M1 SIMDgroup Matrix Engine (mma.f32.f16.f16)     |
+-----------------------------------------------------------------------------+
```

---

## 2. Hardware Substrate & Execution Primitives

### 2.1 Unified Memory Substrate
Memory is allocated from a page-aligned bump arena (`vectorium/memory.zig`) using kernel `mmap`. Allocations are aligned to Apple Silicon's 16,384-byte hardware page boundary.

The host memory region is bridged directly to Apple Metal via:
```c
MTLCreateSystemDefaultDevice()
[device newBufferWithBytesNoCopy:base_ptr length:capacity options:MTLResourceStorageModeShared deallocator:nil]
```
Because Apple Silicon employs Unified Memory Architecture (UMA), this operation performs zero copies. The GPU compute cores access the exact physical DRAM addresses populated by the CPU host.

### 2.2 Apple Silicon GPU Matrix Engine (`mma.f32.f16.f16`)
The Apple M1 GPU contains 8 cores, 128 Execution Units (EUs), and operates at 1278 MHz. The hardware matrix unit is physically designed as:
$$\text{Instruction}: \mathbf{mma.f32.f16.f16}$$
- **Inputs**: 16-bit half precision (`simdgroup_matrix<half, 8, 8>`).
- **Accumulator**: 32-bit single precision float (`simdgroup_matrix<float, 8, 8>`).
- **Hardware FP64**: Non-existent in Apple Silicon GPU circuitry. Metal explicitly disallows 64-bit float types (`double`).
- **Pure FP16 Accumulation**: Not implemented in hardware. Accumulating into `simdgroup_matrix<half, 8, 8>` forces the compiler into scalar ALU software emulation, causing severe throughput regression.

---

## 3. Tile Geometry & Warp Decomposition

The engine executes matrix multiplications using a symmetrical $64 \times 64 \times 16$ tile decomposition.

```
       <------------------------- N = 64 ------------------------->
       +--------------------+--------------------+--------------------+--------------------+
       |  Warp 0 (64x16)    |  Warp 1 (64x16)    |  Warp 2 (64x16)    |  Warp 3 (64x16)    |
       |  acc[8][2]         |  acc[8][2]         |  acc[8][2]         |  acc[8][2]         |
  M    |  Fragments: 16     |  Fragments: 16     |  Fragments: 16     |  Fragments: 16     |
  =    |  Registers: 32     |  Registers: 32     |  Registers: 32     |  Registers: 32     |
  64   |                    |                    |                    |                    |
       |  Operand A Reuse:  |  Operand A Reuse:  |  Operand A Reuse:  |  Operand A Reuse:  |
       |  100% Broadcast    |  100% Broadcast    |  100% Broadcast    |  100% Broadcast    |
       +--------------------+--------------------+--------------------+--------------------+
```

### 3.1 1x4 Wide Warp Arrangement
Four SIMDgroups (128 threads total) are organized along the column dimension ($1 \times 4$):
- $\text{warp\_m} = 0$
- $\text{warp\_n} = \text{warp\_id} \times 16$

Each warp computes a $64 \times 16$ sub-tile using an $8 \times 2$ grid of $8 \times 8$ matrix fragments (`acc[8][2]`). Because all four warps cover all 64 rows of operand $A$ simultaneously, threadgroup memory reads for $A$ are broadcast to all warps in lockstep. This eliminates SRAM bank conflicts and maximizes L1 cache hit rates.

### 3.2 Threadgroup SRAM Budget & Occupancy
Threadgroup memory footprint is fixed at $8\text{ KB}$:
- $\text{As}[2][64 \times 16 \times 2\text{ bytes}] = 4096\text{ bytes}$
- $\text{Bs}[2][16 \times 64 \times 2\text{ bytes}] = 4096\text{ bytes}$
- $\text{Total SRAM} = 8192\text{ bytes} = 8\text{ KB}$

Apple M1 provides 32 KB of threadgroup memory per execution block:
$$\text{Occupancy} = \frac{32\text{ KB}}{8\text{ KB}} = \mathbf{4\text{ Threadgroups / Core (100\% Saturation)}}$$

---

## 4. Execution Modes

```
+---------+--------------------------+------------+------------+--------------------+
| Mode    | Description              | Input Type | Output     | Target Application |
+---------+--------------------------+------------+------------+--------------------+
| Mode 1  | Scientific Deterministic | FP32       | FP32       | High-Precision     |
| Mode 2  | High-Throughput Cold MMA | FP16       | FP32       | Dense Compute GEMM |
| Mode 2b | Activation-Saving MMA    | FP16       | FP16       | Chained Attention  |
| Mode 3  | FlashFusion Deep Epilogue| FP16       | FP32       | Fused FFN Layers   |
| Mode 4  | In-Flight W8A16 Dequant  | INT8/FP16  | FP32       | Quantized Weights  |
+---------+--------------------------+------------+------------+--------------------+
```

### Mode 1: Scientific Deterministic GEMM
- **Kernel**: `vectorium_gemm_scientific_fp32_slc_128byte`
- **Arithmetic**: 32x32 threadgroup tile with locked sequential reduction across $K$.
- **Precision**: Full IEEE-754 FP32 accumulator path. Zero divergence across execution passes.

### Mode 2: High-Throughput Cold DRAM MMA (FP32 Output)
- **Kernel**: `vectorium_gemm_mixed_fp16_fp32_mma`
- **Arithmetic**: $64 \times 64 \times 16$ tile, 1x4 wide warps, software-pipelined double buffering.
- **Store Path**: Direct DMA store from 32-bit float accumulators (`acc[8][2]`) to `device float* C`.
- **Measured Throughput**: **$1.802\text{ TFLOPS}$** on Apple M1 ($4096 \times 4096$). Outperforms Apple MPS FP32 across all dimensions ($+27.2\%$ at 4096, $+49.9\%$ at 512).

### Mode 2b: Activation-Saving MMA (FP16 Output)
- **Kernel**: `vectorium_gemm_mixed_fp16_fp16_mma`
- **Arithmetic**: Identical hardware accumulation (`mma.f32.f16.f16`) with a 128-bit vector coalesced downcast epilogue.
- **Store Path**: Reuses tile SRAM as four per-warp $8 \times 16$ float scratchpads. Each of the 32 threads reads a contiguous `float4` and writes a `half4` vector directly to DRAM.
- **Measured Throughput**: **$1.628\text{ TFLOPS}$** on Apple M1. Halves activation memory bandwidth for downstream transformer layers.

### Mode 3: FlashFusion Deep In-Register Epilogue
- **Kernel**: `vectorium_gemm_fused_epilogue_mma`
- **Arithmetic**: Fuses $\text{GEMM} + \text{BiasAdd} + \text{Activation} (\text{ReLU/GELU/SiLU}) + \text{ResidualAdd}$ within register space.
- **DRAM Traffic**: Eliminates three roundtrips to memory, reducing intermediate bus traffic by $5.0\times$.

### Mode 4: In-Flight Dequantized W8A16 MMA
- **Kernel**: `vectorium_gemm_dequant_w8a16_mma`
- **Arithmetic**: Weights stored as INT8 ($B \in \mathbb{Z}^{K \times N}$), unpacked into FP16 in registers on-the-fly and multiplied by a scalar quantization scale factor.
- **DRAM Traffic**: Halves memory bus consumption for memory-bound weight streaming.

---

## 5. Empirical Performance & Scalability Profile

Physical execution benchmarks on Apple M1 (macOS 15, unified 8-core GPU):

### 5.1 Scalability Sweep (FP32 Mode vs. Apple MPS FP32)

| Dimension | Footprint | Apple MPS FP32 | VECTORIA Mode 2 (FP32) | Throughput Lead |
| :--- | :--- | :--- | :--- | :---: |
| **$512 \times 512$** | $2.0\text{ MB}$ | $0.317\text{ ms}$ ($0.846\text{ TFLOPS}$) | **$0.212\text{ ms}$ ($1.268\text{ TFLOPS}$)** | **+49.9%** |
| **$1024 \times 1024$** | $8.0\text{ MB}$ | $1.714\text{ ms}$ ($1.253\text{ TFLOPS}$) | **$1.294\text{ ms}$ ($1.659\text{ TFLOPS}$)** | **+32.5%** |
| **$2048 \times 2048$** | $32.0\text{ MB}$ | $11.377\text{ ms}$ ($1.510\text{ TFLOPS}$) | **$9.717\text{ ms}$ ($1.768\text{ TFLOPS}$)** | **+17.1%** |
| **$3072 \times 3072$** | $72.0\text{ MB}$ | $41.320\text{ ms}$ ($1.403\text{ TFLOPS}$) | **$32.315\text{ ms}$ ($1.794\text{ TFLOPS}$)** | **+27.9%** |
| **$4096 \times 4096$** | $128.0\text{ MB}$ | $96.981\text{ ms}$ ($1.417\text{ TFLOPS}$) | **$76.261\text{ ms}$ ($1.802\text{ TFLOPS}$)** | **+27.2%** |

### 5.2 Scalability Sweep (FP16 Mode vs. Apple MPS FP16)

| Dimension | Footprint | Apple MPS FP16 | VECTORIA Mode 2b (FP16) | Throughput Lead |
| :--- | :--- | :--- | :--- | :---: |
| **$512 \times 512$** | $1.5\text{ MB}$ | $0.286\text{ ms}$ ($0.938\text{ TFLOPS}$) | **$0.234\text{ ms}$ ($1.146\text{ TFLOPS}$)** | **+22.2%** |
| **$1024 \times 1024$** | $6.0\text{ MB}$ | $1.759\text{ ms}$ ($1.221\text{ TFLOPS}$) | **$1.550\text{ ms}$ ($1.386\text{ TFLOPS}$)** | **+13.5%** |
| **$2048 \times 2048$** | $24.0\text{ MB}$ | $12.367\text{ ms}$ ($1.389\text{ TFLOPS}$) | **$10.863\text{ ms}$ ($1.582\text{ TFLOPS}$)** | **+13.9%** |
| **$3072 \times 3072$** | $54.0\text{ MB}$ | $35.689\text{ ms}$ ($1.625\text{ TFLOPS}$) | **$35.931\text{ ms}$ ($1.614\text{ TFLOPS}$)** | **Parity (99.3%)** |
| **$4096 \times 4096$** | $96.0\text{ MB}$ | $84.061\text{ ms}$ ($1.635\text{ TFLOPS}$) | **$84.408\text{ ms}$ ($1.628\text{ TFLOPS}$)** | **Parity (99.6%)** |

---

## 6. Determinism & Verification

Deterministic execution is guaranteed by the fixed accumulator tree, invariant threadgroup dimensions, and static grid boundaries.

Every build runs a 10-trial bitwise verification suite:
$$\max_{i, \text{trial}} |C_{\text{trial}}(i) - C_{\text{base}}(i)| = \mathbf{0.0000000000000000}$$
Verification confirms zero drift across trials, satisfying the strict requirements of [TRUTH.md](../TRUTH.md).
