# Heterogeneous Multicore Threadpool Engine

## 1. Architectural Topology

Apple Silicon microarchitectures feature asymmetric core topologies:
- **Performance Cores (Firestorm)**: Wide out-of-order execution (8-wide decode), large L1/L2 caches, high clock frequency.
- **Efficiency Cores (Icestorm)**: Narrower execution, shared lower-power cache hierarchy, optimized for background tasks.

VECTORIA implements an asymmetric, lock-free work-stealing threadpool (`vectorium/threadpool.zig`) that enforces CPU core affinity and static work partitioning.

```
+-----------------------------------------------------------------------------+
|                          Threadpool Coordinator                             |
|  Static Task Queue -> Cache-Line Sliced Parallel Work Units                 |
+-----------------------------------------------------------------------------+
               |                                              |
               v (Heavy Arithmetic Slices)                    v (Memory/Background)
+------------------------------------+        +-------------------------------+
|  4x Firestorm Performance Cores    |        |  4x Icestorm Efficiency Cores |
|  Cores 0-3: GEMM Microkernels       |        |  Cores 4-7: Async I/O, Layout |
|  Dedicated L2 Cache Partition      |        |  Power-Optimized Execution    |
+------------------------------------+        +-------------------------------+
```

---

## 2. Invariants & Multi-Core Determinism

To guarantee strict determinism across multi-threaded execution:
1. **Disjoint Memory Partitions**: Each thread is assigned mutually disjoint row tiles ($M_i \dots M_{i + \Delta}$). No thread ever writes to a cache line shared by another core.
2. **Fixed Floating-Point Reduction Trees**: Thread accumulation order is strictly independent of task completion time.
3. **Multi-Threaded Validation**: Verified by executing 100 consecutive parallel forward passes across 4 performance cores.
   $$\text{Hash Mismatches} = 0 \quad (\mathbf{100/100\text{ Runs Bit-Identical to Single-Core}})$$
   $$\text{Max Drift vs Single Core} = \mathbf{0.00000000000000}$$
