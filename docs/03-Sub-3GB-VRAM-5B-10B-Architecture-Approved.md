# Proposal 03: Fitting 5B–10B Grand Models Within 3 GB Ultra-Low VRAM (Ultra-Low-VRAM Grand Model Manifesto)

- **ID**: 03
- **Status**: Approved (Core Project Guiding Manifesto)
- **Proposed & Approved Date**: 2026-12-01
- **Core Project Vision**: **Train and run grand models (`500M → 5B → 10B+`) at high speed inside an ultra-small GPU VRAM ceiling (hard-capped at `≤ 3.0 GB`)—Zero Transformer, Zero KV-Cache, runnable on everyday consumer laptops!**

---

## 1. Hard Physical Ledger (Theoretical Ceiling of 3.0 GB Total VRAM)

Under Windows WDDM + CUDA, the CUDA runtime and cuBLAS context occupy a fixed `~0.6–0.7 GB`, leaving **`~2.3–2.4 GB` of net usable VRAM** for model weights, compute states, and activations.

### 1. Physical Ceiling for Pure GPU-Resident Execution (Without System RAM Offloading)

| Weight Precision Scheme | Bytes / Param | **Pure-GPU Inference Ceiling** | **Pure-GPU Training Ceiling** (SR-BF16 + LOMO-Muon) |
| :--- | :---: | :---: | :---: |
| **BF16 (Standard Half Precision)** | `2.00 B` | **`~1.1 B`** | **`~0.65 B`** |
| **FP8 / INT8** | `1.00 B` | **`~2.2 B`** | **`~1.1 B`** |
| **INT4 / NF4** | `0.50 B` | **`~4.5 B`** | **`~2.0 B`** (Frozen Backbone / QLoRA) |
| **BitNet-1.58 (Ternary `-1, 0, +1`)** | **`0.20 B`** | **`~10 B – 11 B`** | **`~1.8 B`** (Latent weights require higher precision) |

### 2. Breaking the Pure-GPU Ceiling: Completely Decoupling VRAM from Total Parameter Count
Combining the large host memory widely available on consumer machines (`31.2 GB DDR5` on this host), PCIe 4.0 ×16 (`~25 GB/s`), and multi-core CPUs (`Ryzen 9 7945HX`, 16 cores) with Useful's native **Delta-Tape $O(1)$ State Machine + Sparse Memory Banks** architecture, **GPU VRAM can remain permanently hard-capped at `≤ 3.0 GB`** while total parameters scale to **`5B → 10B → 20B+`**!

---

## 2. Three-Stage Engineering Architecture (From Immediate 500M Deployment to 5B/10B)

### Stage 1: Compressing the Full 500M Pipeline Under `≤ 3.0 GB` (Immediate Implementation)

#### A. 500M Pure-Inference Zero-Redundancy Mode (`infer_only`): `5.5 GB → ~2.1 GB` Total Process VRAM (Engine Only `~1.07 GB`)
- Eliminate allocations in the inference engine for `w_fp32 (2.03 GB)`, `g_bf16 (1.01 GB)`, `m_i8/v_u8 (1.01 GB)`, and all backward workspaces;
- Retain only `w_bf16 (1.01 GB)` + single-layer inference buffers + Delta-Tape $O(1)$ state + WLT wavefront head (`~1.07 GB` total engine VRAM, `~2.1 GB` total process VRAM).

#### B. Compressing 500M Full-Speed Training to `≤ 3.0 GB`: **SR-BF16 + LOMO-Muon Layer-Fused In-Place Backward Engine**
1. **Unbiased Stochastic-Rounding Pure BF16 Weights (Stochastic-Rounding BF16)**: Remove the 4-byte `w_fp32` master weight copy and inject unbiased stochastic rounding noise during updates to preserve small-gradient precision → **saves `-2.03 GB`**;
2. **LOMO-Muon Layer-Fused In-Place Backward Update**: Eliminate the `1.01 GB` global gradient buffer `g_bf16` across all 14 layers; allocate only **1 reusable single-layer gradient buffer (`~71 MB`)**, executing the Muon/AdamW parameter update immediately after layer $l$ finishes its backward pass and clearing the buffer for reuse by layer $l-1$ → **saves `-0.94 GB`**;
3. **Muon Zero Second Moment**: Use Muon orthogonal momentum across all 2D matrices, completely removing `v_u8` (retaining only `~17 MB` for 1D/Router/Head parameters) → **saves `-0.49 GB`**;
- **Total VRAM Ledger for 506.68M Training**: `w_bf16 (1.01 GB)` + `m_i8 (0.51 GB)` + single-layer reused gradient (`0.07 GB`) + activations/workspace (`0.35 GB`) = **`~1.95 GB` engine VRAM / `~2.85–2.98 GB` total process VRAM (achieves `≤ 3.0 GB` target)**.

---

### Stage 2: Hard-Capping a 5B Model at `≤ 3.0 GB` VRAM (Core Objective)

Partition `5.0B` Useful-3.0 into a **"BF16 Precision Reasoning Spine (~250M–350M)" + "4.7B Ultra-Sparse Memory Banks"**:

1. **Path 2A (Pure-GPU Zero-Paging Ultra-Fast 5B Inference): Mixed-Precision BitNet-1.58 Sparse Memory Banks**
   - Keep the 250M shared core + Delta-Tape + routing in **BF16** (`0.50 GB`) to preserve linguistic fidelity and reasoning sharpness;
   - Pack the 4.75B sparse memory banks in **BitNet-1.58 (5 trits/byte = `0.20 B/param`)** resident in VRAM, occupying only **`0.95 GB`**;
   - Including inference states, the WLT head, and the CUDA context, **full-speed pure-GPU inference of the entire 5B model occupies only `~2.3 GB` VRAM** (a 3 GB ceiling can hold up to `~8B–10B`).

2. **Path 2B (Unified 5B Training + Inference at Constant `≤ 3.0 GB` VRAM): Sparse Bank RAM-VRAM Double-Buffered Virtualization**
   - **Fixed GPU VRAM Budget (`≤ 3.0 GB`)**:
     - `~250M–350M` BF16 shared core (`~0.60 GB`)
     - GPU Hot Memory Bank L1 Cache (most frequently hit Top-20% memory banks, `~0.60 GB`)
     - Single-layer LOMO-Muon double-buffered workspace + active-slot streaming buffer (`~0.70 GB`)
     - CUDA / cuBLAS runtime (`~0.70 GB`)
     - **Total: `~2.6–2.9 GB` (completely decoupled from total parameter count!)**
   - **DDR5 System Memory Resident Pool (`31.2 GB` available on this host)**:
     - 4.7B sparse memory banks (FP8 weights `4.7 GB` + 8-bit Muon momentum `4.7 GB` = only `9.4 GB / 31.2 GB` RAM);
   - **Zero-Stall Bandwidth Synergy**:
     - **Inference**: Each step's Top-2 fine-grained activation transfers only `~6–15 MB`, taking **`< 0.6 ms`** over PCIe 4.0 ×16 (`25 GB/s`), overlapped asynchronously with current-layer computation, and compounded by **Proposal 02 (WLT Wavefront Latent-Thought, emitting 5–8 tokens per transfer)** to amortize PCIe bandwidth cost by another **5×–8×**!
     - **Training**: After the GPU computes sparse gradients for layer $l$, asynchronous DMA writes them back to host RAM while the 16-core Ryzen 9 7945HX runs background CPU-SIMD sparse Muon updates in parallel.

---

### Stage 3: 10B+ Grand Model (Ultimate Form)
- Scale the Stage 2 foundation by expanding the sparse memory banks to a **65,536-slot Product-Key HyperMemory** (`~10B` parameters occupy only `10 GB` RAM in FP8, plus `10 GB` RAM for optimizer states, totaling `~20 GB / 31.2 GB` RAM);
- **GPU VRAM remains permanently hard-capped at `≤ 3.0 GB`**, equipping a single consumer 12GB laptop with both **10B-class ultra-fast training and WLT high-speed dialogue capabilities**.

---

## 3. Phased Acceptance Milestones

| Milestone | Model Scale | Target Total VRAM | Core Technology |
| :--- | :---: | :---: | :--- |
| **M1 (Immediate Verification)** | **506.68M** Inference | **`≤ 2.3 GB`** | `infer_only` zero-training-residual mode + WLT Wavefront Latent-Thought |
| **M2 (Next Implementation)** | **506.68M** Training | **`≤ 3.0 GB`** | SR-BF16 stochastic rounding + LOMO-Muon single-layer reused gradients |
| **M3 (Next Phase)** | **5.0B** Inference & Training | **`≤ 3.0 GB`** | BitNet-1.58 sparse banks + PCIe 4.0 RAM-VRAM double-buffered virtualization |
| **M4 (Ultimate Breakthrough)** | **10.0B** HyperMemory | **`≤ 3.0 GB`** | 65,536-slot Product-Key async streaming training + WLT bandwidth amortization |
