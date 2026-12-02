# Proposal 06: UseQ-Swarm — Orthogonal Sharded Multi-Learner Parallel Learning & Lossless Merge-Back Architecture (Approved)

- **Status**: ✅ **Approved** (2026-12-01)
- **Core Objective**: Break through the serial throughput ceiling of a single learner via **$K$ domain-specialized sub-learners learning in parallel + lossless concatenation of orthogonal sparse memory banks + TIES router fusion + parallel compiler/evaluator workers**, enabling the parent model to absorb far more knowledge and achieve much faster multidisciplinary capability growth in a **single merge-back round** than single-machine learning, while strictly honoring the **`< 3 GB` ultra-low VRAM mandate** of Proposal 03 and natively supporting future multi-node distributed $K\times$ true parallelism.

---

## 1. Why Does Traditional Multi-Learner Averaging Fail? Why Is Useful-2.5 Ideally Suited?

In a traditional dense Transformer, if 4 sub-learners independently study 4 distinct domains (self-cognition, scientific reasoning, Python programming, and Rust systems modification), naive parameter averaging (FedAvg / Model Soup):

$$W_{\text{merged}} = \frac{1}{K} \sum_{k=1}^{K} W_k$$

causes severe **negative transfer and signal dilution**: each domain's newly learned update is divided by $K$ (losing $75\%$ of its signal strength), and opposite-sign gradients cancel one another out.

In **Useful-2.5 (`L=14, E=84` sparse memory banks + OSP Orthogonal Surgical Plasticity)**, however:
- `Banks 0..31` in every layer form the crystallized general-encyclopedia backbone (frozen and protected, zero forgetting);
- **`Banks 32..83` (52 independent sparse memory banks per layer)** account for **~87%** of all plastic parameters and are physically isolated from one another!

---

## 2. Three-Stage Core Mechanism of UseQ-Swarm

### Stage A: Orthogonal Bank Sharding
Partition the 52 plastic expert banks by domain into $K=4$ **strictly non-overlapping** exclusive slices, locking each sub-learner's write boundary at the hardware level via `set_osp_plasticity`:

| Sub-Learner | Specialized Domain & Verifier | Exclusive Bank Slice (13 banks/layer × 14 layers) | Exclusive Delta Size (BF16) |
| :--- | :--- | :--- | :--- |
| **Worker-0 (Self & Dialogue)** | Deep self-cognition, anti-impersonation boundary, multi-turn anti-collapse (objective self-audit judge) | `Banks 32..44` | `~148 MB` |
| **Worker-1 (Encyclopedia & Reasoning)** | MMLU-Pro-CN multidisciplinary science/CS/logic (deterministic fact verifier + reflective self-recursion) | `Banks 45..57` | `~148 MB` |
| **Worker-2 (Python Programming)** | Python algorithms & function synthesis (**multi-threaded parallel `python` interpreter execution verification + error self-repair**) | `Banks 58..70` | `~148 MB` |
| **Worker-3 (Rust & Self-Modification)** | Rust systems functions & DGM sandbox patches (**multi-threaded parallel `rustc --edition=2021` compilation + unit test verification**) | `Banks 71..83` | `~148 MB` |

- **Shared Experience Bus**: "Verified Aha!" samples validated in real time by actual compilers or objective judges during each sub-learner's exploration are deposited onto a shared bus, providing high-purity calibration signals for final parent fusion.
- **Inherited Proposal 04 Meta-Policy**: All sub-learners are uniformly driven by the optimal `checkpoints/meta_policy.json` evolved in Proposal 04 to regulate learning rate, unlikelihood suppression `UL`, temperature distribution, and anti-collapse shields.

### Stage B: Lossless Orthogonal Merge-Back & TIES Sparse Fusion (Zero-Dilution Swarm Merge)
Once all 4 sub-learners complete parallel learning, the parent executes a **dual-channel lossless merge**:
1. **Sparse Expert Banks (`Banks 32..83`, ~87% of plastic parameters) — 100% physical concatenation, zero dilution!**
   - Parent `Banks 32..44` $\leftarrow$ Worker-0 weights
   - Parent `Banks 45..57` $\leftarrow$ Worker-1 weights
   - Parent `Banks 58..70` $\leftarrow$ Worker-2 weights
   - Parent `Banks 71..83` $\leftarrow$ Worker-3 weights
   - **Zero averaging dilution! A single merge-back round losslessly stacks the full new capabilities of all 4 domains.**
2. **Shared Trunk & Router (`w_router` + top trunk `L=11..13` + `lm_head`, ~13% of plastic parameters) — TIES-Merge Sparse Sign Election**
   - For each shared parameter $i$, compute each sub-learner's delta relative to the starting base $W_{\text{base}}$: $\Delta_{k,i} = W_{k,i} - W_{\text{base},i}$;
   - **Trim (Sparse Denoising)**: Prune small noisy updates whose absolute value lies below each sub-learner's 70th-percentile threshold;
   - **Elect Sign**: Select the dominant sign $s_i \in \{+1, -1\}$ from the summed delta $\sum_k \Delta_{k,i}$;
   - **Disjoint Merge**: Average only non-zero deltas aligned with the dominant sign $s_i$, completely eliminating cross-domain gradient interference!
3. **Standalone `.u2delta` Delta Package Protocol**: Supports offline serialization of each sub-learner's exclusive slice delta, establishing the wire-protocol standard for future distributed swarm clusters composed of multiple `< 3 GB` laptops.

### Stage C: Rapid Joint Parent Router Calibration (10–15 s Router + WLT Fusion)
After merging, freeze all 84 memory banks (protecting the newly spliced 4-way expert knowledge) and unfreeze only **`w_router` (router) + `lm_head` + WLT wavefront head**, running **10–15 seconds of rapid router calibration** on the combined elite pool returned by the 4 sub-learners:
- Trains the parent router instantaneously: **Chinese dialogue -> route to `32..44`; scientific reasoning -> route to `45..57`; Python -> route to `58..70`; Rust/DGM -> route to `71..83`**;
- Simultaneously distills all 4 new skill streams into the **WLT wavefront head**, maintaining ultra-fast `4–5 tok/wavefront` direct emission!

---

## 3. `< 3 GB` Single-GPU VRAM Guarantee & Multi-Node Elastic Scaling

- **Single-GPU `< 3 GB` Mode (Measured on local RTX 4080)**:
  - GPU VRAM always **maintains only 1 copy of the `1.87 GB` SR-BF16 + LOMO-Muon core engine**, never duplicating 4 copies in VRAM;
  - The 4 sub-learners run **`python` / `rustc` compiler sandboxes and evaluators in parallel via multi-threaded CPU execution** (eliminating single-threaded compilation bottlenecks for a 4–6× speedup), while the GPU rapidly context-switches across shards and stores each sub-learner's lightweight delta snapshot in system RAM (31 GB DDR5), locking core engine VRAM at **`1.87 GB` (standalone total VRAM `< 3 GB`)** throughout!
- **Multi-Node / Multi-GPU True Parallel Mode (For Future 5B/10B Scaling)**:
  - Each node requires only `< 3 GB` VRAM, asynchronously completes a full learning round, and sends back only a `~150 MB` (`~75 MB` with INT8 compression) exclusive-slice `.u2delta` package over the network; the parent performs lossless concatenation + 10-second router calibration, achieving **linear $K\times$ knowledge throughput scaling with zero communication bottleneck**!

---

## 4. Acceptance Criteria (All Based on Strictly Unseen Test Sets + Real Compilers)
1. **Single-Round Knowledge Burst Comparison**: Compare the **Proposal 04 Baseline** vs. **Proposal 06 4-Worker Single-Round Orthogonal Swarm Merge-Back** across all 4 tracks (`Unseen Self`, `MMLU-Pro-CN`, `Mini-HumanEval (Python+Rust)`, `DGM Sandbox`), as well as composite score progress against **DeepSeek-V4.1-Flash** and true gains in **`IQ / GB VRAM`**;
2. **Zero-Dilution & Zero-Collapse Verification**: After merge-back, `Anti-Collapse General` remains at `5/5 (100%)` (or zero degradation), while all 4 domain capabilities grow simultaneously without overwriting one another;
3. **Real Isolated DGM Sandbox Self-Modification**: `useful_ai/sandbox_dgm/dgm_module_evolved.rs` passes real `rustc --test` unit test verification;
4. **Frontend Studio Visualization Integration**: Display the **DeepSeek-V4.1-Flash catch-up progress bar, evolved MetaPolicy, and 4-worker orthogonal swarm battle report** in real time inside the right-hand "Brain Telemetry" panel of Useful AI Studio.
