# VECTORIUS ($\mathcal{V}_s$)

**Robotics, Humanoids, & Autonomous Agents Real-Time Inference Subsystem**

`vectorius` ($\mathcal{V}_s$) is the deterministic, hard real-time computational runtime engineered for autonomous robotics, humanoid locomotion controllers, flight dynamics, and drone autopilots. It guarantees deterministic execution bounds, eliminates unbounded OS latency, and provides direct hardware SIMD kernels across central compute SoCs and edge actuator microcontrollers.

---

## 1. Operational Real-Time Architecture

`vectorius` separates robotic execution into a dual-tier frequency hierarchy:

```
┌────────────────────────────────────────────────────────────────────────┐
│ Tier 1: Perception & State Planning (50 Hz – 100 Hz | Budget: 10–20 ms)│
│ Core: ARM64 NEON / AMD64 AVX-512 | Models: Small Vision-Language, VIO │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ Shared Memory Slab (Lockless Ring)
┌──────────────────────────────────▼─────────────────────────────────────┐
│ Tier 2: Actuator & Flight Control Loop (500 Hz – 1,000 Hz | < 1.0 ms)  │
│ Core: ARMv8.1-M Helium / ARMv7E-M DSP | Models: Motor RL, Torque Gating│
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Hard Real-Time Systems Invariants

1. **Deterministic OS Scheduling**:
   - Deployed on Linux `PREEMPT_RT` kernels with real-time priority:
     $$\text{Policy} = \text{SCHED\_FIFO}, \quad \text{Priority} = 98$$
   - Hardware core pinning via `pthread_setaffinity_np` isolating control threads onto reserved physical cores (`isolcpus`, `nohz_full`, `rcu_nocbs`).
2. **Zero Dynamic Syscalls in Control Loops**:
   - Memory is pinned in DRAM at initialization via:
     $$\text{mlockall}(\text{MCL\_CURRENT} \mid \text{MCL\_FUTURE})$$
   - All working arenas (`core.memory.Arena`) are pre-faulted at startup. Zero page faults, zero dynamic allocations, and zero kernel context switches occur during the steady-state execution loop.
3. **High-Resolution Clocking**:
   - Latency accounting driven by `clock_gettime(CLOCK_MONOTONIC_RAW)` or cycle counter register (`cntvct_el0`), with jitter bounded below $15\ \mu\text{s}$.

---

## 3. Microarchitectural Hardware SIMD Targets

### Tier 1: Central Compute SoCs (Robotics Core / Single-Board Computers)
- **ARM64 NEON (Jetson Orin, Apple Silicon, Raspberry Pi 5)**:
  - 8x8 tiled outer-product register kernels (`fmla.4s`).
  - Integer dot product acceleration (`sdot`, `udot`) for quantized policy networks.
- **AMD64 AVX-512 (x86 Edge IPCs, Intel Core Ultra, AMD Ryzen Embedded)**:
  - 512-bit vector FMA operations (`vfmadd213ps`, `vfmadd231ps`).
  - INT8 deep learning vector instructions (`vpdpbusd`).

### Tier 2: Flight Controllers & Joint Actuator Drivers (Microcontrollers)
- **ARMv8.1-M Helium / MVE (Cortex-M55, Cortex-M85)**:
  - Vector multiply-accumulate with dual 32-bit accumulators (`VMLADAVA`).
  - Low-overhead hardware loops (`WLS`, `LE`) achieving zero-overhead branching.
- **ARMv7E-M DSP SIMD (Cortex-M4, Cortex-M7)**:
  - Dual 16-bit signed multiply-accumulate (`SMLAD`, `SMLALD`).
  - Saturating arithmetic instructions (`QADD`, `QSUB`) preventing torque register overflow.

---

## 4. RLCS Actuator Protection Governance

Autonomous systems risk physical hardware damage from neural network inference anomalies. `vectorius` enforces representation-level control surfaces at the motor command interface:

1. **Temporal Smoothness Sensor ($T_i$)**:
   $$\tau_{\text{cmd}}^{(t)} = \pi_\theta(s_t), \quad T_i = \exp\left(-\left\|\tau_{\text{cmd}}^{(t)} - \tau_{\text{cmd}}^{(t-1)}\right\|_2\right)$$
   If $T_i < \tau_T$, a `DEFER` signal is emitted: the step holds the previous valid torque command or applies a low-pass slew-rate limiter, preventing actuator shuddering and gear damage.
2. **Dual-Model / Sensor Agreement ($A_i$)**:
   $$A_i = \frac{\tau_{\text{primary}} \cdot \tau_{\text{shadow}}}{\|\tau_{\text{primary}}\|_2 \|\tau_{\text{shadow}}\|_2 + \epsilon}$$
   If $A_i < \tau_A$, an `ABSTAIN` signal trips the joint into passive impedance or dynamic braking mode.

---

## 5. Standalone Build & Verification

```bash
cd vectorius
# Run native embedded unit tests
zig build test

# Run 1 kHz real-time stress benchmark suite
zig build bench
```

---

## 6. ARM32 Industrial Configuration & Deployment Matrix

Industrial robotics, humanoids, and drone autopilots rely heavily on 32-bit ARM architectures across flight controllers, motor ESCs, and industrial companion SBCs. `vectorius` natively supports three distinct ARM32 operational profiles:

### Target Profile 1: Industrial Companion SBCs (Cortex-A / ARMv7-A)
- **Silicon**: TI Sitara AM335x (BeagleBone Black), NXP i.MX6/7, Allwinner H2+/H3, Raspberry Pi 2/3 (32-bit).
- **Execution**: Linux `PREEMPT_RT`, 32-bit NEON vector engine (`16x 128-bit q0–q15` registers).
- **Target Triple**: `arm-linux-gnueabihf` (with `-Dcpu=cortex_a7` or `-Dcpu=cortex_a9`).
- **Build**:
  ```bash
  zig build -Dtarget=arm-linux-gnueabihf -Dcpu=cortex_a7
  # Artifact: zig-out/bin/vectorius_benchmark (ELF 32-bit LSB ARM EABI5)
  ```

### Target Profile 2: Hard Real-Time Flight Controllers & Joint ESCs (Cortex-M / ARMv7E-M)
- **Silicon**: STMicroelectronics STM32H743/753 (Pixhawk 6X, Cube Orange+ flight controllers), STM32F4/F7 (Drone ESCs, Unitree joint boards).
- **Execution**: Bare-metal / NuttX / PX4 / FreeRTOS. Zero-heap static memory in DTCM/SRAM, ARMv7E-M DSP instructions (`SMLAD` dual 16-bit MAC), single-cycle `SSAT` saturation clamping, hardware single-precision VFP.
- **Clock Source**: Hardware Data Watchpoint and Trace (`DWT_CYCCNT` at `0xE0001004`, 480 MHz).
- **Target Triple**: `thumb-freestanding-eabihf` (with `-Dcpu=cortex_m7` or `-Dcpu=cortex_m4`).
- **Build**:
  ```bash
  zig build -Dtarget=thumb-freestanding-eabihf -Dcpu=cortex_m7
  # Artifact: zig-out/lib/libvectorius.a (static archive for C/C++ firmware linking)
  ```

### Target Profile 3: Safety-Critical Lockstep ECUs (Cortex-R / ARMv7-R)
- **Silicon**: TI Hercules TMS570 (aerospace flight actuation, SIL3/ASIL-D), Renesas R-Car R5.
- **Execution**: Dual-core lockstep, hardware fault containment, tightly coupled memory (TCM).
- **Target Triple**: `arm-freestanding-eabihf -Dcpu=cortex_r5f`.

