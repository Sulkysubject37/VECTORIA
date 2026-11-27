# VECTORIA ($\mathcal{V}$)

[![VECTORIA CI](https://github.com/Sulkysubject37/VECTORIA/actions/workflows/ci.yml/badge.svg)](https://github.com/Sulkysubject37/VECTORIA/actions/workflows/ci.yml)
[![VECTORIA Benchmarks](https://github.com/Sulkysubject37/VECTORIA/actions/workflows/benchmarks.yml/badge.svg)](https://github.com/Sulkysubject37/VECTORIA/actions/workflows/benchmarks.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zig: 0.16.0](https://img.shields.io/badge/Zig-0.16.0-orange.svg)](https://ziglang.org)

**Deterministic, Inspectable Computational Kernel Framework & Runtime Substrate**

`VECTORIA` ($\mathcal{V}$) provides deterministic computational kernels, page-aligned unified memory management, and representation-level runtime governance across three specialized deployment domains: Edge AI ($\mathcal{V}_m$), Robotics ($\mathcal{V}_s$), and Safety-Critical systems ($\mathcal{V}_n$).

$$\mathcal{V} = \left\lbrace \mathcal{V}_m, \mathcal{V}_s, \mathcal{V}_n \right\rbrace$$

---

## 1. Constitutional Invariants

- **Bitwise Intra-Platform Determinism**: Repeated kernel executions on identical hardware yield bitwise identical outputs ($0.000000$ drift). Reductions use locked accumulation topologies.
- **Zero Steady-State Heap Overhead**: Execution loops operate strictly within pre-faulted memory arenas with zero runtime operating system syscalls.
- **Representation-Level Governance**: Hidden state activations are observed in the forward pass by Representation-Level Control Surface (RLCS) sensors emitting discrete governance signals (`PROCEED`, `DEFER`, `ABSTAIN`).

---

## 2. Repository Architecture & Domain Partitioning

```
VECTORIA (V)/
├── core/                   # Shared hardware substrate & assembly microkernels
├── vectorium/ (V_m)        # Edge AI & Small Language Model (SLM) inference runtime
├── vectorius/ (V_s)        # Real-time robotics, humanoid, and drone autopilot runtime
└── vectorion/ (V_n)        # Safety-critical, certified edge runtime (DO-178C, ISO 26262)
```

### Subcomponent Nomenclature & Domain Specifications

| Subsystem | Symbol | Target Domain | Core Capabilities | In-Depth Specification |
| :--- | :---: | :--- | :--- | :--- |
| **`core`** | — | Hardware Substrate | ARM64 NEON assembly microkernels, 16 KB page-aligned arena, strided tensors, asymmetric P/E threadpool, RLCS sensors ($D_i, T_i, A_i$). | [core/README.md](core/README.md) |
| **`vectorium`** | $\mathcal{V}_m$ | Edge AI / SLMs | Zero-copy GGUF v3 parser, Paged KV-cache ($B=16$), IO-aware FlashAttention (online softmax), Metal Mixed-MMA engine (1.6+ TFLOPS). | [vectorium/README.md](vectorium/README.md) |
| **`vectorius`** | $\mathcal{V}_s$ | Robotics / Drones | 1 kHz hard real-time loop budgets, Linux `PREEMPT_RT`, ARM Helium / DSP SIMD, temporal consistency ($T_i$) actuator protection. | [vectorius/README.md](vectorius/README.md) |
| **`vectorion`** | $\mathcal{V}_n$ | Safety-Critical | DO-178C DAL A, IEC 62304 Class C, ISO 26262 ASIL D, zero-heap linker assertion (`malloc=0`), provable WCET bounds, Simplex fail-safe. | [vectorion/README.md](vectorion/README.md) |

---

## 3. Quickstart & Verification

Each component is autonomously buildable. To load the environment toolchain (if system `zig` is absent) and run tests:

```bash
# 1. Activate environment
source env.sh

# 2. Run repo-wide embedded unit tests
zig build test

# 3. Run hardware benchmark suite
zig build bench
```

### Standalone Subcomponent Invocations

```bash
cd core && zig build test
cd vectorium && zig build test && zig build bench
cd vectorius && zig build test
cd vectorion && zig build test
```
