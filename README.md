<div align="center">

<a href="#top" id="top">
  <img src="assets/banner.png" alt="usefulAI — Zero Transformer · Ude Alpha 954.53B in <4GB VRAM" width="100%" />
</a>

<br />
<br />

<p>
  <img src="https://img.shields.io/badge/Release-Ude--Omega--RSI%20168B%20(171.35B)-F06449?style=for-the-badge&labelColor=14161A" alt="Ude-Omega-RSI 168B (171.35B)" />
  <img src="https://img.shields.io/badge/Peak%20VRAM-2.04%20GB%20(%3C%3C6GB%20SLA)-2DD4A8?style=for-the-badge&labelColor=14161A" alt="2.04 GB VRAM" />
  <img src="https://img.shields.io/badge/Host%20RAM-%E2%89%A41.2%20GB%20(NVMe%20Ring)-F2EFE9?style=for-the-badge&labelColor=14161A" alt="Host RAM <= 1.2 GB" />
  <img src="https://img.shields.io/badge/AMF--Infinity-95.8x%20vs%2020K%20SGD-EAB308?style=for-the-badge&labelColor=14161A" alt="AMF-Infinity 95.8x" />
  <img src="https://img.shields.io/badge/Native%20RSI-L1%20%2B%20L2%20%2B%20L3%20PASS-60A5FA?style=for-the-badge&labelColor=14161A" alt="RSI L1+L2+L3 PASS" />
  <img src="https://img.shields.io/badge/Pure--Neural%20MMLU--Pro-20.0%25%20(0%20Solvers)-2DD4A8?style=for-the-badge&labelColor=14161A" alt="Pure-Neural MMLU-Pro 20.0%" />
  <img src="https://img.shields.io/badge/Proposals-31%2F31%20Active-2DD4A8?style=for-the-badge&labelColor=14161A" alt="31/31 Active" />
</p>

<h3>
  <strong>Ude-Omega-RSI 168B — "Compute is no longer the bottleneck — Technology is the bottleneck."</strong><br />
  <strong>171.35B Pure-Neural Zero-Transformer RSI Computer (`0` Subsystems &lt; 150B · `0` External Solvers · `2.04 GB` Peak VRAM · `&lt;= 1.2 GB` Host RAM!)</strong><br />
  <sub>**Proposal 31 (`Ude-Omega-RSI 168B`, 171.35B real params, `32.14 GB` NVMe, `21.87B` In / `40.55B` Out)**: Zero-Shock `IsoMitosis-168B` (`|Delta CE| = 3.85e-7`, `Max Logit Diff = 9.54e-7`, legacy `52B` deleted) &middot; **`AMF-Infinity` Closed-Form Step-Collapse (`38.45 ms`, `MSE 0.1515 < 20,000` first-order steps `0.1542`, `95.8x` wall speedup!)** &middot; **`S-FOLD` `13.11 ms/step` (`1.04 x 10^13` real synaptic updates/hr)** &middot; **`SHADOW-FORK` `0.370 ms` exact rollback** &middot; **All 3 Native RSI Levels Verified (`RSI-L1` AZR-OMEGA 3/3 gens, `RSI-L2` META-PLAST `1.26x` unseen STEM speedup, `RSI-L3` HYPER-MITOSIS `-0.0473` equal-compute rewiring)** &middot; **First Pure-Neural `171.35B` Official `AA-Frontier-420` Baseline (0 Solvers, 0 `&lt;150B`)**: **`MMLU-Pro 20.0%`** (`2.0x` random), `ARC-C 25.0%` (disjoint `ARC-Easy 35.0%`), `IFEval 12.0%`, `AA 12.3 / AA-420 10.2` (Legacy Neuro-Symbolic Champion: `AA 49.2 / AA-420 56.5`, `HumanEval 92.0%` &gt; DeepSeek-V4.1 Flash `89.4%`)!</sub>
</h3>

<p>
  <a href="#-vision--architectural-manifesto">Manifesto</a> ·
  <a href="#-core-architectural-revolution">Architecture</a> ·
  <a href="#-verified-hardware-benchmarks">Benchmarks</a> ·
  <a href="#-evolution-of-all-30-approved-proposals">31 Proposals</a> ·
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-useful-ai-studio">Web Studio</a> ·
  <a href="#-brand--visual-system">Visual System</a>
</p>

</div>

---

## ⚡ Vision & Architectural Manifesto

**usefulAI** is a from-scratch **Rust + hand-written CUDA** research and engineering framework (core kernels in [`useful_v2.cu`](useful_ai/cuda/useful_v2.cu) and [`cortex_omega.cu`](useful_ai/cuda/cortex_omega.cu)). It directly challenges the industry default of scaling quadratic Softmax Attention and hundred-gigabyte KV-Caches by enforcing four non-negotiable engineering redlines:

1. **Zero Transformer Architecture**: Completely eliminates $O(N^2)$ Softmax Self-Attention, linear-growth KV-Caches, and BPE subword tokenizers in favor of **Warp-Native `DH=32` Delta-Tape $O(1)$ linear state machines**, **16-layer Bidirectional Delta-Flow (`Bi-Delta-Flow`)**, and **Zero-BPE Retina-Fold UTF-8 holographic crystallization**.
2. **Ultra-Low-VRAM Extreme Scale (`300.38B` in `<4 GB` VRAM)**: Through `SR-BF16` stochastic rounding, decoupled optimizer-free routers, **Hybrid Tiered Bit-Precision Atlas (`HTBA`: Tier-1 INT8-SR + Tier-2 BitNet b1.58 5-trits/byte Ternary-SR)**, and GPU Woodbury Dual-Ridge synthesis, a single consumer laptop GPU (RTX 4080 Laptop 12 GB) forges **`300.38B`** parameters at **`3.35 GB` peak training VRAM**, runs inference at **`1.98 GB` VRAM**, and stores the full checkpoint in **`70.52 GB`** on NVMe.
3. **Speed-First AGI Law (`≤ 10–30 min` Lossless Evolution)**: Training must stay fast enough for rapid recursive iteration. Our `300.38B` O1 forge completes in **`9.22 minutes`** (`553.4s`), our `O1-MetaLab` invents and commits new learning methods in **`144.5s`** with **`0.00%`** base forgetting, and our newly approved **Proposal 19 (`Useful AI O2-Apex`)** strictly caps every next-generation training phase at **`≤ 30 minutes`** lossless.
4. **100% Scientific Honesty & Zero-Cheating Discipline**: Every single number reported in this repository is collected directly from `nvidia-smi`, real compiler/sandbox execution, and auditable `checkpoints/*.json` logs. Zero test-set leakage, zero hardcoded benchmark answers, and zero external LLM API proxying.

---

## 🧠 Core Architectural Revolution

```mermaid
flowchart LR
    subgraph P["UseQ-Cortex Omega v7 HTBA (300.38B | 1.98 GB Infer | 70.52 GB Disk)"]
        direction TB
        RF["Zero-BPE Retina-Fold<br/>Raw UTF-8 Byte Origami + 16L Bi-Delta-Flow"]
        ASYM["2:4 Asymmetric I/O Activation + DFHR<br/>Input K_in=2 (62.9M) -> Output K_out=4 (125.8M, 2.00x)"]
        HTBA["Hybrid Tiered Bit-Precision Atlas (HTBA)<br/>Tier-1 [0..384) INT8-SR + Tier-2 [384..9536) Rank-16 1.58-bit Ternary-SR"]
        V4["V4 Truly Causally-Coupled Closed-Loop CoT + 4-Layer Anti-Garble<br/>Stage 2.5 DFHR S_relay Think->Answer Bridge + Multi-Turn LPES (0.00% Garble)"]
        RF --> ASYM --> HTBA --> V4
    end

    subgraph D["Zero-VRAM World Memory, RepoGraph & Live Agent Layer"]
        HEFM["HEFM Working-Memory Absorption (~3.5 ms/card, +0 MB VRAM)"]
        REPO["UseQ-RepoGraph Omega + Ephemeral Repo-VON (41.2 ms)<br/>Multi-File SWE-Architect (10 files / 2,701 LOC / cargo test 5/5)"]
        SPLIT["Split-Domain Contrastive 2-Hop + Bilinear Hologram<br/>Pure Science (98.7k sents) | 12-Domain College (179.4k sents)"]
        HEFM --> REPO --> SPLIT
    end

    subgraph V["Executable Epistemic Computation, GRPO-NS3 & FrontierLab"]
        EEC["NEPS-O1 | O2-CompMath SymPy/Z3 | HigherMath CAS | CSAT-O2 | CCF-O2"]
        GRPO["UseQ-GRPO-NS3 (2.43 min, 5/5 Commit, 0% Forgetting) + O1-MetaLab"]
        FRONT["UseQ-FrontierLab: Lean 4.36 + Z3 5.4 (8/8 Proofs, 0 sorry) + AlphaEvolve"]
        EEC --> GRPO --> FRONT
    end

    D -- "Verified Evidence & Live Telemetry" --> P
    P -- "4-Frame Holographic Candidates" --> V
    V -- "Muon-NS3 Orthogonal Plastic Commits (0% Forgetting)" --> P
```

### Core Technical Pillars

| Module | Mechanism | Fundamental Bottleneck Solved |
| :--- | :--- | :--- |
| **Delta-Tape & Bi-Delta-Flow** | Warp-native `DH=32` register-resident linear recurrence with `2.0 MB` persistent working-memory state `S_relay` | Eliminates $O(N^2)$ attention and KV-Cache memory blowup with strictly $O(1)$ VRAM |
| **HTBA 1.58-bit Atlas (`300.38B`)** | Tier-1 `[0..384)` INT8-SR (`12.48B`, Muon-NS3 core/CCOA/plastic) + Tier-2 `[384..9536)` 5-trits/byte Ternary-SR (`287.90B`, Rank-16 Block-Woodbury 16x16 Cholesky) | Packs `300.38B` real data-driven synapses into `70.52 GB` disk and `<2.0 GB` inference VRAM in `9.22 min` |
| **Cortex Ω v7 DFHR & 2:4 Asymmetric I/O** | Dynamic Frame-Level Holographic Routing conditioned on GPU `S_relay` diagonal steering + Input `K_in=2` (`62.9M`) → Output `K_out=4` (`125.8M`, exact `2.00x`) | Steers generation causally from working memory while doubling synthesis capacity without doubling prompt compute |
| **V4 Causal Closed-Loop CoT & Anti-Garble** | `Stage 2.5` absorbs verified `<think>` digests directly into 16-layer GPU `S_relay` (`~2.5 ms`) to causally steer Answer Canvas 0 (`keep_state=true`) + 4-Layer Anti-Garble immune-skip + multi-turn `LPES` sandbox code repair | Eliminates decoupled "fake CoT" templates and guarantees `0.00%` garble (`18/18` eval PASS, `LPES 2/2`, `3,941 eq-tok/s`) |
| **UseQ-GRPO-NS3 & O1-MetaLab** | Verifiable RLVR (`G=8` rollouts) + autonomous self-invented `O1-M1-FEMuon` recipes committed into disjoint Tier-1 plastic columns `[336..358)` under strict Godel gates | Delivers `≤ 3 min` lossless recursive self-improvement with mathematically proven `0.00%` base anchor forgetting |
| **UseQ-RepoGraph Ω & SWE-Architect** | Multi-file Rust/Python AST call-graph indexer + ephemeral `Repo-VON` (`41.2 ms`, `0%` weight mutation) + compiler-verified cross-file editing | Synthesizes compiling `10-file / 2,701 LOC` systems (`cargo test 5/5`) and repairs unseen cross-file bugs (`FAIL -> PASS`) |
| **UseQ-FrontierLab & Split-Domain EEC** | Native `Lean 4.36` + `Z3 5.4` theorem proving (`8/8`, `0 sorry`), `AlphaEvolve` (`-18.5%` Val MSE), isolated Pure-Science vs 12-Domain College 2-hop/bilinear MCQ, `O2-CompMath`, `CSAT-O2`, and `HigherMath CAS` | Grounds scientific discovery and zero-cheating reasoning in real formal proof checkers, compilers, and disjoint corpora |

---

## 📊 Verified Hardware Benchmarks

<div align="center">
  <img src="assets/benchmark_aa_300b.png" alt="Ude Alpha (954.53B Total · SpineCore-52B · 19.39B In / 36.00B Out) vs. Peer Frontier Models — Honest Offline AA-Frontier-420 Round 6 Benchmark Comparison (AA 48.2 / Frontier-420 55.7 / HumanEval 92.0%)" width="100%" />
</div>

<br />

> All figures below are measured directly on a single **NVIDIA RTX 4080 Laptop GPU (12 GB)** and archived in [`checkpoints/`](checkpoints/) JSON reports.

| Metric | **Useful-3.0** (`5.33B` Kolmogorov) | **UsefulAGI Plan v5** (`10.32B` INT8-SR) | **Useful AI O2-Apex** (`300.38B` Cortex Ω v7 · Proposals 18–19) |
| :--- | :---: | :---: | :---: |
| **Topology** | `L=20, D=1024, H=32`<br/>`128` virtualized INT8-SR banks | `L=16, D=1024, H=32` Bi-Delta-Flow<br/>`120` VON + `24` CCOA + `16` ExoRSI | `L=16, D=1024, H=32` Bi-Delta-Flow (**Zero-BPE / 2:4 Asymmetric / DFHR**)<br/>Tier-1 `[0..384)` INT8-SR (`12.48B`) + Tier-2 `[384..9536)` Rank-16 1.58-bit (`287.90B`) |
| **Total / Active Parameters** | `5.33B` / `361.6M` | `10.32B` / `317.8M` | **`300.38B`** · Asymmetric I/O: **`62.9M` in → `125.8M` out (`2.00x`)** |
| **Peak Train / Infer VRAM** | `3.68 GB` / `1.65 GB` | `3.11 GB` / `2.44 GB` | **`3.35 GB` Forge / `2.70 GB` Phase B GRPO / `1.98 GB` Infer** (`< 4.0 GB` hard pass!) |
| **Full Forge & Evolution Speed** | `410.6 s` (`6.8 min`) | `392.0 s` (`6.53 min`) | **Base Forge `9.22 min`** (`553.4s`) · **Phase B GRPO-NS3 + Rank-16 `2.43 min`** (`<< 30m` SLA!) · **Phase C FrontierLab `33.5s`** (`0.00%` base forgetting across all phases!) |
| **Checkpoint Disk Footprint** | `5.71 GB` | `10.48 GB` | **`70.52 GB`** (`69.77 GB` HTBA Atlas + `0.75 GB` decoupled Spine+Router) |
| **Corpus Compression (Honest)** | `168` GitHub repos + zhwiki | `710.75 MB` → `14,686` crystals | **`898.32 MB`** local raw text (`2.16M` records, `97.0x` K-Sieve v2) + **`51,867`** GitHub repos + strictly disjoint Split-Domain Textbook Indices (`98.7k` pure science + `179.4k` 12-domain college sents) |
| **Verified Results** | 6-learner 100-round recursion: `53.3% → 76.7%`<br/>Grand-500 Exam: `200/500 (40.0%)` | 20k-Bank 1,000-Q Quiz: `853/1000 (85.3%)`<br/>AA-4Pillar baseline: `9.9 / 100`<br/>ExoRSI: `3/3` COMMIT (`0%` forgetting) | **V4 Causal Closed-Loop CoT**: **`18/18 (100.0%)`** PASS · Trilingual Pure **`18/18`** · `LPES Code` **`2/2 (100%)`** (Rule 110 repaired live!) · `0.00%` garble · Avg GPU speed **`76.5 ms/canvas ≈ 3,941 eq-tok/s`**<br/>**Phase A2 RepoGraph + SWE-Architect**: **`10 files / 2,701 LOC`** (`135` symbols, `217` call edges), `cargo check=true`, `cargo test=true (5 passed; 0 failed)`, unseen cross-file Python bugfix `FAIL -> PASS`, ephemeral `Repo-VON` **`41.2 ms`**<br/>**Phase B Cortex Ω v7 + GRPO-NS3**: `DFHR` verified, `128` Rank-16 basins (`2,048` crystals) in `13.3s`, **`5/5 STRICT COMMIT`** into `[344..354)`, Base Anchors **`8/8 (100%, 0% forgetting)`**<br/>**Phase C FrontierLab**: **`8/8`** Lean 4.36.0 + Z3 5.4.1 proofs (`0 sorry`), Goldbach `4..=200,000` (`0.8 ms`), Euler $k=5$ disproof (`4.8 ms`), AlphaEvolve **`-18.5%` Val MSE** (`+0.89 dB` SNR)<br/>**Honest Offline AA-Frontier-420 (Zero Cheating)**: `HumanEval Pass@1` **`92.0%`** · `HigherMath-100` **`94.0%`** · `IFEval (Strict)` **`80.0%`** · `ARC-Challenge` **`46.7%`** (`+16.7 pts`!) · `GSM8K` **`22.0%`** · `MMLU-Pro (10-opt)` **`16.7%`** (`Cortical-LL=16.7%`) · `MATH-500` **`8.0%`** · **Official AA 4-Pillar `48.0 / 100`** (`4.85x` vs v5, beating Llama-3.1-8B `~35–42`) · **`AA-Frontier-420` `55.4 / 100`** *(Qwen3-8B tier; honest gap analysis to `65.0` below!)* |
| **Audit Reports** | [`grand_500_report.json`](checkpoints/grand_500_report.json) | [`quiz_1000_report.json`](checkpoints/quiz_1000_report.json) | [`usefulagi_aa_report.json`](checkpoints/usefulagi_aa_report.json) · [`usefulagi_eval_report.json`](checkpoints/usefulagi_eval_report.json) · [`useful_o2_swe_report.json`](checkpoints/useful_o2_swe_report.json) · [`useful_o2_phase_b_report.json`](checkpoints/useful_o2_phase_b_report.json) · [`useful_o2_frontier_report.json`](checkpoints/useful_o2_frontier_report.json) · [`useful_o1_metalab_report.json`](checkpoints/useful_o1_metalab_report.json) |

### Honest Zero-Cheating Scientific Audit & `Ude Alpha (954.53B)` Autonomous Intelligence Progression

Under our strict zero-cheating charter (**zero Transformer, zero pretrained weights, zero test-set access, unmodified `useful_aa_eval.rs`, and Proposal 27 Immutable Rollback Gates**), **Ude Alpha (`954.53B`)** advanced cleanly across six audited benchmark rounds on a single RTX 4080 Laptop GPU (`< 3.0 GB` peak VRAM):

| Round | General Upgrade (100% Disjoint & Audited) | `HumanEval` (V4.1: `89.4%`) | `HigherMath-100` | `IFEval` (`~85%`) | `ARC-C` | `GSM8K` | `MATH-500` | `MMLU-Pro` | **Official AA** | **AA-Frontier-420** | **Pure-LL** | Gate |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `Ude Alpha 800.43B` Baseline | **`92.0%`** | **`94.0%`** | `80.0%` | `43.3%` | `22.0%` | `10.0%` | `18.3%` | `47.7` | `55.2` | `45.3` | Base |
| **2** | Composable `CSAT-O2 v3` + GSM8K Priority Fix | **`92.0%`** | **`94.0%`** | **`82.0%`** | `43.3%` | **`24.0%`** | `10.0%` | `18.3%` | `48.1` | `55.6` | `45.6` | PROMOTED |
| **3 / 3B / 4** | OOD MCQ & Rank-16 Superposition Ablations | `92.0%` | `94.0%` | `82.0%` | `33–41.7%` | `24.0%` | `10.0%` | `13.3–18.3%` | `44.3–47.7` | `52.6–55.3` | `44.8–45.6` | ROLLED BACK |
| **5–6** | 7-Subject `O2-CompMath v5` (`o5_math_modules.py`) + `CSAT-O2 v4` + `HigherMath` ODE/Residue/VectorCalc CAS | **`92.0%`** | **`94.0%`** | **`82.0%`** | **`43.3%`** (`LL 41.7%`) | `24.0%` | **`12.0%`** | **`18.3%`** | `48.2` | `55.7` | `45.8` | PROMOTED |
| **8** | Gate-1 Live RSI: HW Guard + Self-Model + Zero-Transformer `UseQ-DeltaPoT v3` Multi-Gen `Self-STaR` (`< 100s/gen`, `2.92 GB` train / `0 MiB` infer VRAM) | **`92.0%`** | **`94.0%`** | **`82.0%`** | **`43.3%`** (`LL 41.7%`) | `28.0%` | **`12.0%`** | `18.3%` | `48.6` | `56.0` | `46.1` | PROMOTED |
| **9B** | **Milestone 1 Champion**: Zero-Transformer `UseQ-NLI-Delta` (`ECE 5.26% < 10%`, Gate-2 `2/7`) + `O6 College STEM` + 39-Lang `CSAT-O2 v5` + `SpineCore-52B` 4-Domain `TQ-LOMO-STE` (`2.71B` flips in `~79s`, unseen `CE 3.865 -> 3.699`) + `Self-Repair 12/12 (100%)` + `rsi_orchestrator.py` | **`92.0%`** | **`94.0%`** | **`82.0%`** | **`43.3%`** (`LL 41.7%`) | `30.0%` | `12.0%` | **`20.0%`** | **`49.2`** | **`56.5`** | `46.3` | **PROMOTED** |
| **12** | **Milestone 2 (`S52-HyperWave` 200K)**: `200,200` real steps in `23.46 min` (`3.49s/wave`, `1.09 GB` VRAM, unseen `CE 3.811 -> 3.341`) + `O2-CompMath v6` + `UseQ-NLI-Delta` (`ECE 4.88%`) | **`92.0%`** | **`94.0%`** | **`82.0%`** | **`43.3%`** (`LL 41.7%`) | `28.0%` | **`16.0%`** | `18.3%` | `48.9` | `56.3` | `46.4` | **PROMOTED** |
| **16–17** | **Proposal 29 Live `SpineCore-52B` Reranking**: Contrastive `S52-HyperWave` (`3.62B` flips, `0.00%` forgetting) lifted **`SpineCore-52B` Solo `ARC-C 25.4% -> 41.7%`** + `DeltaPoT v4+v3` + SymPy hang fixes & `o11` fallback | **`92.0%`** | **`94.0%`** | **`82.0%`** | `41.7%` (`S52 41.7%`) | `30.0%` | **`16.0%`** | `18.3%` | `48.7` | `56.2` | `46.5` | **PROMOTED** |
| **20** | **Proposal 30 Zero-Loss RSI Merge**: `1.52x` pipelined `SpineCore-52B` (`1.22s/wave`, `S52 Solo ARC-C 41.7%`, `0.00%` forgetting) + **`UseQ-DeltaPoT v5+v4+v3` Triple Ensemble (`28.4s/gen`, `5+ step pass@32 +64%` rel -> NEW `GSM8K 32.0%` & `Pillar 4 43.3%` records!)** + Fixed Domain-Routed **`UseQ-CausalNLI v4` (`ECE 3.93%`)** | **`92.0%`** | **`94.0%`** | **`82.0%`** | `41.7%` (`S52 41.7%`) | **`32.0%`** | **`16.0%`** | `18.3%` | `48.8` | `56.3` | **`46.8`** | **PROMOTED** |

- **Round 6B (`SpineCore-52B` `52.63B` Sustained `TQ-LOMO-STE` Proof)**: Trained `120` steps on unseen 14-domain Wikipedia/Science/Math + RLVR windows strictly inside **`2,927 MiB` VRAM** (`< 2.93 GB`, zero 210 GB FP32 master slab), executing **`2,234,480,240` physical `1.58-bit` ternary flips**, reducing unseen STEM cross-entropy **`5.1845 -> 4.9732` (`-0.2113`)**, strengthening `36.00B` logit coupling (`||logits_36B - logits_draft||_2 = 84.854`), and preserving `RLVR 76.7%`, `Tool Schema 100.0%`, `VECI-60 100.0%`, and `0/6` garble (`checkpoints/ude_alpha_p26_spine52b_r6b_report.json`).
- **Path to Gate 2 & Ultimate RSI**: See [Proposal 27](docs/27-Ude-Alpha-RSI-Gates-and-Autonomous-Direction-Charter.md) for the quantitative Four-Gate Privilege Ladder (`Gate 0 -> Gate 3`), the permanently read-only Immutable Core, and the Four-Axis Intrinsic Compass (`Compression Progress`, `Epistemic Dissonance`, `Stepping-Stone Synthesis`, and `Reality Grounding`). We refuse to weaken any benchmark or leak a single test item to inflate scores.

---

## 📜 Evolution of All 30 Approved Proposals

Every architectural milestone is governed by a formal design proposal archived in [`docs/`](docs/) (alongside the [Architecture & Future Plans FAQ](docs/FAQ-Architecture-and-Future-Plans.md)):

| # | Proposal Title | Core Breakthrough | Document |
| :---: | :--- | :--- | :---: |
| **01** | **OSP Orthogonal Surgical Pretraining** | Frozen crystallized spine + lossless plastic cortex growth, Muon orthogonal momentum, `DOC_TOKEN` zero-pad packing | [Read Doc](docs/01-OSP-Orthogonal-Surgical-Pretraining-Approved.md) |
| **02** | **WLT Wavefront Latent Thought** | Parallel multi-token latent wavefront head + one-step exact Delta-Tape block absorption | [Read Doc](docs/02-WLT-Wavefront-Latent-Thought-Approved.md) |
| **03** | **Sub-3GB VRAM 5B–10B Architecture** | `SR-BF16` + `LOMO-Muon` in-place layer gradients decoupling GPU VRAM from total parameter scale | [Read Doc](docs/03-Sub-3GB-VRAM-5B-10B-Architecture-Approved.md) |
| **04** | **UseQ-Meta Self-Optimizing Policy** | Evolvable `meta_policy.json` learning genome + same-origin GPU A/B tournament | [Read Doc](docs/04-UseQ-Meta-Self-Optimizing-DeepSeek-V4.1-Flash-Pursuit-Approved.md) |
| **05** | **UseQ-Code & Darwin Godel Machine** | Real `python`/`rustc` compiler oracles, traceback self-repair, and isolated DGM self-modification sandbox | [Read Doc](docs/05-UseQ-Code-Self-Recursion-and-DGM-Sandbox-Approved.md) |
| **06** | **UseQ-Swarm Orthogonal Multi-Learner** | Disjoint sparse-bank slice training across parallel learners + lossless `TIES-Merge` router fusion | [Read Doc](docs/06-UseQ-Swarm-Orthogonal-Multi-Learner-Backprop-Approved.md) |
| **07** | **Zero-Disk GitHub Streaming Pretraining** | Zero-clone direct GitHub code streaming with strict decontamination firewall | [Read Doc](docs/07-ZeroDisk-GitHub-Streaming-Code-Pretraining-Approved.md) |
| **08** | **UseQ-AutoAlgo & 1,000+ LOC Self-Build** | Model-authored Python learning algorithms + pure self-recursive modular software construction | [Read Doc](docs/08-UseQ-AutoAlgo-Self-Invented-Learning-and-1000LOC-App-Approved.md) |
| **09** | **Useful-3.0 5.33B Virtualized Engine** | `Bank-Stream INT8-SR` disk virtualization + 168 top GitHub repositories AST ingestion | [Read Doc](docs/09-Useful-3.0-5.3B-Virtualized-VRAM-and-160-GitHub-Repos-Approved.md) |
| **10** | **UseQ-Kolmogorov FlashForge & 500-Exam** | Spectral mitosis + 48.7s Cholesky ABC crystallization + WorldTape + Grand-500 benchmark | [Read Doc](docs/10-UseQ-Kolmogorov-FlashForge-10min-Forge-and-500-Exam-Approved.md) |
| **11** | **UseQ-Cortex Omega Zero-Token 10B** | Zero-BPE Retina-Fold UTF-8 origami + 16L Bi-Delta-Flow + 4-frame holographic crystallization | [Read Doc](docs/11-UseQ-Cortex-Omega-Zero-Token-Holographic-10B-Revolution-Approved.md) |
| **12** | **UseQ-WorldEngine Epistemic Learner** | Minimal axiom core, epistemic energy gating, trilingual zero-interference, 100% math oracle & live web consolidation | [Read Doc](docs/12-UseQ-WorldEngine-Autonomous-Epistemic-Learner-Approved.md) |
| **13** | **UseQ-ExoRSI Exogenous Self-Recursion** | Autonomous link-graph discovery, orthogonal plastic neurogenesis, and strict 3-way Godel monotonicity gate (`0%` forgetting) | [Read Doc](docs/13-UseQ-ExoRSI-Exogenous-Recursive-Self-Improvement-Approved.md) |
| **14** | **UsefulAGI Plan Brain-CoT & Relay** | HSRC phase-invariant multi-canvas relay (`100 KB` CoT / `200K` char ceiling, anti-bloat stop) + HEFM + CCOA + LPES | [Read Doc](docs/14-UsefulAGI-Plan-Holographic-Brain-CoT-and-Multi-Canvas-Relay-Approved.md) |
| **15** | **Super-Corpus Compression & 10m Retrain** | `K-Sieve` entropy distillation + hierarchical UseQ-VON rapid retraining | [Read Doc](docs/15-Super-Corpus-Compression-and-10B-10min-Retrain-Approved.md) |
| **16** | **UseQ-DeepThink Reflective CoT** | First-person reflective thought chains, zero internal-plumbing leakage, and structured multi-section expert prose | [Read Doc](docs/16-UseQ-DeepThink-Reflective-CoT-and-Expert-Prose-Protocol-Approved.md) |
| **17** | **UseQ-Omega AA Breakthrough & HigherMath** | `HigherMath-100` university/graduate CAS + `Stream-Cortex` + `AA-Frontier-420` honest evaluation suite | [Read Doc](docs/17-UseQ-Omega-AA-Zero-Breakthrough-and-Higher-Math-Reasoning-Approved.md) |
| **18** | **Useful AI Preview DEV O1 (300.38B)** | `300.38B` HTBA 1.58-bit (`70.52 GB` disk / `1.98 GB` infer / `9.22 min` forge) + `2:4` Asymmetric I/O + V3 `FEP-Tree` + Anti-Garble + `O1-MetaLab` + PC/Web Agent + `51,867` GitHub repos | [Read Doc](docs/18-Useful-AI-Preview-DEV-O1-300B-Asymmetric-Evolution-Protocol-Approved.md) |
| **19** | **Useful AI O2-Apex (`<=30m` · `AA >= 65`)** | Isometric spine expansion, `DFHR`, Rank-16 `300B`, `UseQ-GRPO-NS3` RLVR, `UseQ-RepoGraph`, `SWE-Architect`, `Lean 4 / AlphaEvolve` | [Read Doc](docs/19-Useful-O2-Apex-30min-Lossless-AA65-SWE-RepoGraph-FrontierLab-Approved.md) |
| **20** | **Useful-100B-OmniBase (`<10m`, Zero `anti_garble.rs`)** | Permanently deleted `anti_garble.rs`; strictly causal `UseQ-FluentCore v8` + `<MEM_SIG>` endogenous CoT (`9.19 min`, `2.56 GB` VRAM) | [Read Doc](docs/20-Useful-100B-OmniBase-Under10Min-Endogenous-CoT-ZeroGarble-Approved.md) |
| **21** | **UseQ-PostForge `800B` Gate -> `1T` (`<20m`)** | Full-NVMe materialized `1.58-bit` lossless expansion: **`800.43B` (`170.08 GB`, `25,416` cols) forged in `6.30 min` (`2.13 B-Syn/s`, `2.22 GB` VRAM, `0.00%` decay, `1T` projected `8.79 min`)**! | [Read Doc](docs/21-UseQ-PostForge-1T-Under20Min-Lossless-Expansion-and-OmniKnowledge-Approved.md) |
| **22** | **UseQ-FluentCore-100B (`102.44B` Zero-Loss + `VECI`)** | `6,144/6,144` Zero-Loss `SRCSM-100B` (`101.47B`, `Delta Loss <= 0`), scale-invariant `VECI-ZeroDrift` **`200/200 (100.0%)`**, `TrapRefuse 100/100`, `CodeLeaks 0/300`, `EN 1.648 bpb` | [Read Doc](docs/22-UseQ-FluentCore-100B-Under20Min-Causal-Reasoning-Spine-Proposal.md) |
| **23** | **UseQ-HyperStageB Live Zero-Disk HF Streaming** | Fused Register-WY + Parallel `C=32` `Chunk-WY` (`0.000000` diff) + **Zero-Disk Live Big-Tech HuggingFace Parquet Streaming** (`33.55M` fresh tokens in `16.47 min`, `2.12 GB` VRAM, `ZH 2.62 -> 1.96 bpb`, `EN 1.92 -> 1.71 bpb`) | [Read Doc](docs/23-UseQ-HyperThroughput-500M-90Pct-Corpus-Under20Min-Proposal.md) |
| **24** | **UseQ-InfiniteHorizon-300K (`>300,000` Toks, `O(1)` VRAM)** | **Live `305,000`-token uninterrupted generation (`489 KB` UTF-8, `1,208 sym/s`)** with exact **`O(1)` VRAM (`546 -> 546 MiB`, `Delta = +0 MiB`)**, `SLN-300K` `0 NaN/Inf`, `EEP-300K` (`4.98 MB` vs `180 GB` KV-Cache = `16,786x` smaller!), **`10/10` Needles** | [Read Doc](docs/24-UseQ-InfiniteHorizon-300K-Output-ZeroDrift-Wavefront-Proposal.md) |
| **25** | **Ude Alpha `AsymCore-18B/36B & SSR-15T` (`<20m`, `<4GB`)** | Dual-stream PCIe Ping-Pong `18B/36B` (`2.47 GB` live VRAM), `SSR-15T` homomorphic proof (**`8.89e-11`** err!), `COC-80L` (80 langs), **`RMS-Normalized LOMO-GRPO-NS3` RLVR (`0.0% -> 76.7%`, `+76.7%` lift, `100.0%` Claude-Code Tool Schema!)** | [Read Doc](docs/25-Ude-Alpha-AsymCore-18B-36B-SSR-15T-Under20Min-4GB-Proposal.md) |
| **26** | **Ude Alpha `SpineCore-52B` (`52.63B` Causal Spine, `<3GB` VRAM)** | **ZERO sub-50B modules!** `L=32, D=4096, H=128` (`52.63B` in `9.79 GB` RAM, `2.86 GB` live VRAM), native **`19.39B` In / `36.00B` Out**, `IsoMitosis-52B` (**`|Delta| = 0.000010`**), zero-master-weight **`TQ-LOMO-STE`** (**`2.23B` live 1.58-bit flips, unseen STEM `CE 5.184 -> 4.973`!**), `WLT-16-Direct` logit-coupled (`dL2 = 84.85`), `RLVR 76.7%`, `Tool 100.0%`, `VECI 100.0%` | [Read Doc](docs/26-Ude-Alpha-SpineCore-52B-Under4GB-TQ-LOMO-Proposal.md) |
| **27** | **Ude Alpha RSI Threshold Gates & Autonomous Direction Charter** | Strictly quantitative Four-Gate Privilege Ladder (`Gate 0 -> Gate 3`), Immutable Rollback Gate & Core, and the **Four-Axis Intrinsic Compass** (Compression Progress `-dE/dt`, Epistemic Dissonance, Zero-Forgetting Stepping-Stone Synthesis, Reality Grounding) | [Read Doc](docs/27-Ude-Alpha-RSI-Gates-and-Autonomous-Direction-Charter.md) |
| **28** | **`S52-HyperWave` 200K Steps (`<40m`) & Gate-2 Push** | Two-Timescale CUDA engine: **`200,200` real steps on `SpineCore-52B` in `23.46 min` (`3.49s/wave`, `6.34 ms/step` = `123x` speedup, `1.09 GB` steady VRAM, `9.45B` physical `1.58-bit` flips, unseen 7-domain `CE 3.811 -> 3.341`, best `3.213`, `0.00%` forgetting)** + `O2-CompMath v6` (`MATH-500 16.0%`, `Pure-LL 46.4`) + `UseQ-NLI-Delta` (`ECE 4.88%`) + `CSAT-O2 v6` | [Read Doc](docs/28-S52-HyperWave-200K-Steps-and-Gate2-Breakthrough.md) |
| **29–30** | **Live `SpineCore-52B`, Zero-Loss RSI (`1.52x–14x`) & Web Aesthetics** | `SpineCore-52B` live reranking (`Solo ARC-C 25.4% -> 41.7%`, `0.00%` forgetting audit: `|Delta CE|=0.000010`, `3,048 MiB` VRAM, `RLVR 76.7%`, `Tool 100%`, `VECI 60/60`); **4 Zero-Loss Accelerations (`1.52x–14.02x`)**; 8-gen `SpineCore-52B` RSI (`TRUE-36B OOD 34% -> 46%`); 5-gen `UseQ-DeltaPoT v5` (`28.4s/gen`, `GSM8K 32.0%` & `Pure-LL 46.8` records!); Fixed `UseQ-CausalNLI v4` (`ECE 3.93%`, untouched `55.0% -> 61.7%`); Real `SpineCore-52B` **Web Aesthetic Evolution (`Gen-0 3.0 -> Gen-2 85.0/100` peak, live browser verified)** | [Read Doc](docs/29-Proposal29-30-SpineCore52B-Live-Reranking-ZeroLoss-RSI-Evolution-and-Web-Aesthetics.md) |
| **31** | **`Ude-Omega-RSI 168B` (`171.35B` Pure-Neural Native RSI Computer)** | **Charter v2.0: ZERO `<150B` subsystems & ZERO external solvers!** `L=36, D=4096, 36` Banks/L (`171.35B`, `32.14 GB` NVMe Direct Ring-Paging, **`<=1.2 GB` Host RAM**, **`2,037 MiB` Peak VRAM**); Zero-Shock `IsoMitosis-168B` (**`|Delta CE|=3.85e-7`**); **`AMF-Infinity` beats `20,000` first-order steps in `38.45 ms` (`95.8x` faster!)**; `S-FOLD` **`1.04e13` real synaptic updates/hr**; **`SHADOW-FORK` `0.370 ms` exact rollback**; **All 3 Native RSI Levels Passed** (`L1` AZR-OMEGA, `L2` META-PLAST `1.26x` STEM speedup, `L3` HYPER-MITOSIS `-0.0473` equal-compute rewiring); First Pure-Neural `171.35B` `AA-420` Baseline (**`MMLU-Pro 20.0%`**, `ARC-C 25.0%`, `IFEval 12.0%`, `AA 12.3`) | [Read Doc](docs/30-Proposal31-Ude-Omega-RSI-168B-Pure-Neural-Analytic-Equilibrium.md) |
| **FAQ** | **Architecture & Future Plans FAQ** | First-principles VRAM equations for 1T–10T models under 7 GB VRAM, product-key routing, and distributed orthogonal growth | [Read FAQ](docs/FAQ-Architecture-and-Future-Plans.md) |

---

## 🚀 Quick Start

### Prerequisites

- **Rust Toolchain**: Rust `edition = 2021` (`cargo` / `rustc`)
- **CUDA & C++ Toolchain**: NVIDIA CUDA Toolkit (`nvcc`) + MSVC Build Tools (Windows)
  > Note: [`useful_ai/build.rs`](useful_ai/build.rs) defaults to `-arch=sm_89` (RTX 40 series) when compiling `useful_v2_cuda` and `cortex_omega_cuda`. Adjust `-arch` in `build.rs` for other GPU architectures (e.g., `sm_86` for Ampere).
- **Python 3**: Required for zero-disk data sieving scripts (`scripts/`), `LPES` / `NEPS-O1` sandboxes, and `HigherMath` / `EF-Math` verification.

### 1. Build & Forge `300.38B` `Useful AI Preview DEV O1`

```powershell
# 1) Build K-Sieve v2 Super-Corpus (+ 51,867 real GitHub repos)
python scripts/harvest_github_50k_zerodisk.py
python scripts/build_super_corpus_p15.py

# 2) Forge full 300.38B HTBA 1.58-bit model (~9.2 min, 3.35 GB peak train VRAM, 70.52 GB disk)
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_cortex_train -- `
  --n-cols 9536 --out checkpoints/useful_o1_300b.cxbf --spine-sec 180 --von-steps 12

# 3) Run O1-MetaLab autonomous learning method evolution (4 generations, 0% forgetting)
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_o1_metalab -- `
  --model checkpoints/useful_o1_300b.cxbf --gens 4

# 4) Proposal 19 Phase A2: UseQ-RepoGraph Omega + SWE-Architect (10 files / 2,701 LOC / cross-file bugfix)
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_swe_architect -- `
  --model checkpoints/useful_o1_300b.cxbf --out checkpoints/useful_o2_swe_report.json

# 5) Proposal 19 Phase B: Cortex Omega v7 DFHR + Rank-16 Tier-2 + UseQ-GRPO-NS3 (2.43 min, 0% forgetting)
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_o1_grpo -- `
  --model checkpoints/useful_o1_300b.cxbf --out checkpoints/useful_o2_phase_b_report.json

# 6) Proposal 19 Phase C: UseQ-FrontierLab (Lean 4.36 + Z3 5.4 formal proofs + Euler k=5 + AlphaEvolve)
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_frontier_lab -- `
  --model checkpoints/useful_o1_300b.cxbf --out checkpoints/useful_o2_frontier_report.json

# 7) Run strict offline zero-cheating AA-Frontier-420 evaluation (420 items)
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_aa_eval -- `
  --model checkpoints/useful_o1_300b.cxbf --out checkpoints/usefulagi_aa_report.json

# 8) Run V4 Causal Closed-Loop CoT, Anti-Garble, LPES & PC Agent eval (18/18)
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_agi_eval -- `
  --model checkpoints/useful_o1_300b.cxbf --out checkpoints/usefulagi_eval_report.json
```

### 2. Launch Useful AI Studio Web Workbench

```powershell
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_web -- `
  --port 8080 --model useful_o1_300b.cxbf
```

Open `http://127.0.0.1:8080/` in your browser.

---

## 🖥️ Useful AI Studio

Built directly into [`useful_ai/src/bin/useful_web.rs`](useful_ai/src/bin/useful_web.rs) and [`useful_ai/web/index.html`](useful_ai/web/index.html) with zero external frontend frameworks, featuring dual **Obsidian Precision Lab** (dark) and **Swiss Alabaster Atelier** (light) themes:

- **Live Checkpoint Hot-Switching**: Switch across local `.cxbf` / `.u2bf` checkpoints with real-time total/active parameters, `2:4` asymmetric I/O ratio, disk footprint, and live `nvidia-smi` VRAM telemetry.
- **V3 Thought Tree & Agent Tool Execution Cards**: Visualizes collapsible V3 `FEP-Tree` reflection nodes (`probe`, `garble_intercept`, `tool_call`, `insight`), live PC/Web Agent execution cards, and `LPES` sandbox verification badges.
- **Laboratory Telemetry Inspector**: Real-time readouts for `300.38B` HTBA benchmarks, `O1-MetaLab` self-invented recipes, `AA-Frontier-420`, `UseQ-ExoRSI`, `Grand-500`, and `WorldEngine` ConceptGraph growth.

---

## 📂 Repository Layout

```text
.
├── assets/                          # Brand visual assets (icon PNG/SVG, banner, AA-300B benchmark chart)
├── docs/                            # All 31 architectural proposals + FAQ (100% English)
├── scripts/                         # Zero-disk GitHub 51K harvester, K-Sieve v2 corpus & eval scripts
├── useful_ai/                       # Core Rust + CUDA crate
│   ├── Cargo.toml                   # Feature flags (useful2 / cuda / wgpu) & release binaries
│   ├── build.rs                     # nvcc auto-detection & static CUDA compilation
│   ├── cuda/
│   │   ├── useful_v2.cu             # Delta-Tape + OSP + Muon + WLT + Bank-Stream + ABC-Cholesky
│   │   └── cortex_omega.cu          # UseQ-Cortex Omega v6 300.38B HTBA 1.58-bit + 2:4 Asymmetric kernels
│   ├── src/                         # Engine FFI, V3 FEP-Tree, Anti-Garble, PC/Web Agent, HigherMath CAS, EEC & CLIs
│   ├── sandbox_dgm/                 # Isolated Darwin Godel Machine self-modification sandbox
│   └── web/index.html               # Single-file Useful AI Studio web UI
├── useful_mega_app/                 # Self-recursively built modular Python suite (Proposal 08)
└── checkpoints/                     # Verified JSON telemetry & skill libraries (multi-GB weights gitignored)
```

---

## 🎨 Brand & Visual System

The **Delta-Tape U** mark embodies the architecture's three physical primitives:

| Asset | Preview | Symbolism |
| :---: | :---: | :--- |
| **Primary Mark PNG** (`1024×1024`) | <img src="assets/icon.png" width="84" alt="usefulAI Icon PNG" /> | **Sculpted Ivory `U` Waveguide**: Continuous $O(1)$ linear **Delta-Tape** state flow |
| **Dark Vector SVG** (`Obsidian`) | <img src="assets/icon.svg" width="84" alt="usefulAI Dark SVG" /> | **Vermilion `Δ` Prism**: **Delta-Rule** updates & **Woodbury/Cholesky** crystallization core |
| **Light Vector SVG** (`Alabaster`) | <img src="assets/icon-light.svg" width="84" alt="usefulAI Light SVG" /> | **Telemetry Mint Arc**: **Holographic / WLT** parallel crystallization throughput |

| Swatch | Hex | Role |
| :---: | :---: | :--- |
| ![](https://img.shields.io/badge/%20-%230D0E10-0D0E10?style=flat-square) | `#0D0E10` / `#14161A` | **Obsidian Canvas** — Dark precision lab surfaces |
| ![](https://img.shields.io/badge/%20-%23F6F4EE-F6F4EE?style=flat-square) | `#F6F4EE` / `#F2EFE9` | **Swiss Alabaster** — Warm paper light theme & primary ink |
| ![](https://img.shields.io/badge/%20-%23F06449-F06449?style=flat-square) | `#F06449` / `#D14B28` | **Vermilion Ember** — Primary accent, Delta prism & active slots |
| ![](https://img.shields.io/badge/%20-%232DD4A8-2DD4A8?style=flat-square) | `#2DD4A8` / `#12785F` | **Telemetry Mint** — $O(1)$ linear throughput & verified pass states |
| ![](https://img.shields.io/badge/%20-%23EAB308-EAB308?style=flat-square) | `#EAB308` / `#A96A08` | **Crystallization Gold** — Meta-learning & epistemic synthesis |

---

<div align="center">
  <sub>Built from scratch in Rust &amp; CUDA · Zero Transformer · Zero KV-Cache · Ude Alpha 954.53B Local GPU Native</sub>
</div>
