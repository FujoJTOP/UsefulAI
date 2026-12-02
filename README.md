<div align="center">

<a href="#top" id="top">
  <img src="assets/banner.png" alt="usefulAI — Zero Transformer · UseQ-Cortex Omega · 300.38B in <4GB VRAM" width="100%" />
</a>

<br />
<br />

<p>
  <img src="https://img.shields.io/badge/Release-Useful%20AI%20Preview%20DEV%20O1%20(300.38B)-F06449?style=for-the-badge&labelColor=14161A" alt="Useful AI Preview DEV O1" />
  <img src="https://img.shields.io/badge/Architecture-Zero%20Transformer%20%7C%20HTBA%201.58--bit-2DD4A8?style=for-the-badge&labelColor=14161A" alt="Zero Transformer HTBA" />
  <img src="https://img.shields.io/badge/Scale-300.38B%20(1.98GB%20Infer%20%7C%2070.52GB%20Disk)-F2EFE9?style=for-the-badge&labelColor=14161A" alt="300.38B in 1.98GB VRAM" />
  <img src="https://img.shields.io/badge/Asymmetric%20I%2FO-2%3A4%20(Out%20%3D%202x%20In)-EAB308?style=for-the-badge&labelColor=14161A" alt="2:4 Asymmetric I/O" />
  <img src="https://img.shields.io/badge/Proposals-19%2F19%20Approved-2DD4A8?style=for-the-badge&labelColor=14161A" alt="19/19 Approved" />
</p>

<h3>
  <strong>Useful AI Preview DEV O1 (300.38B HTBA 1.58-bit · 2:4 Asymmetric I/O · V3 FEP-Tree · Computer &amp; Web Agent)</strong><br />
  <sub>Measured on a single RTX 4080 Laptop GPU (12 GB): 9.22-minute 300.38B forge · 70.52 GB NVMe disk · 1.98 GB infer VRAM / 3.35 GB peak train VRAM · O1-MetaLab autonomous learning (-95.9% CE, 0% forgetting) · Honest AA-Frontier-420 baseline</sub>
</h3>

<p>
  <a href="#-vision--architectural-manifesto">Manifesto</a> ·
  <a href="#-core-architectural-revolution">Architecture</a> ·
  <a href="#-verified-hardware-benchmarks">Benchmarks</a> ·
  <a href="#-evolution-of-all-19-approved-proposals">19 Proposals</a> ·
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
    subgraph P["UseQ-Cortex Omega v6 HTBA (300.38B | 1.98 GB Infer | 70.52 GB Disk)"]
        direction TB
        RF["Zero-BPE Retina-Fold<br/>Raw UTF-8 Byte Origami + 16L Bi-Delta-Flow"]
        ASYM["2:4 Asymmetric I/O Activation<br/>Input K_in=2 (62.9M) -> Output K_out=4 (125.8M, 2.00x)"]
        HTBA["Hybrid Tiered Bit-Precision Atlas (HTBA)<br/>Tier-1 [0..384) INT8-SR + Tier-2 [384..9536) 1.58-bit Ternary-SR"]
        V3["V3 FEP-Tree CoT + 4-Layer Anti-Garble Immune System<br/>GPU S_relay Snapshot/Restore Branching (0.00% Garble)"]
        RF --> ASYM --> HTBA --> V3
    end

    subgraph D["Zero-VRAM World Memory & Live Agent Layer"]
        HEFM["HEFM Working-Memory Absorption (~3.5 ms/card, +0 MB VRAM)"]
        AGENT["Sandboxed PC Agent (sysinfo/fs/python -I)<br/>+ Anti-Cheat Guarded Web Learning Agent"]
        GRAPH["Lifelong World ConceptGraph + 51,867 Real GitHub Repos"]
        HEFM --> AGENT --> GRAPH
    end

    subgraph V["Executable Epistemic Computation & Autonomous Meta-Learning"]
        EEC["NEPS-O1 Code Sandbox | HigherMath CAS | EF-Math | CSAT-O1 | CCF-300B"]
        MLAB["O1-MetaLab Autonomous Learning Method Lab + ExoRSI Plastic Columns"]
        EEC --> MLAB
    end

    D -- "Verified Evidence & Live Telemetry" --> P
    P -- "4-Frame Holographic Candidates" --> V
    V -- "Muon-NS3 Orthogonal Plastic Commits (0% Forgetting)" --> P
```

### Core Technical Pillars

| Module | Mechanism | Fundamental Bottleneck Solved |
| :--- | :--- | :--- |
| **Delta-Tape & Bi-Delta-Flow** | Warp-native `DH=32` register-resident linear recurrence with `2.0 MB` persistent working-memory state `S_relay` | Eliminates $O(N^2)$ attention and KV-Cache memory blowup with strictly $O(1)$ VRAM |
| **HTBA 1.58-bit Atlas (`300.38B`)** | Tier-1 `[0..384)` INT8-SR (`12.48B`, Muon-NS3 core/CCOA/plastic) + Tier-2 `[384..9536)` 5-trits/byte Ternary-SR (`287.90B`, Woodbury Dual-Ridge) + decoupled router | Packs `300.38B` real data-driven synapses into `70.52 GB` disk and `<2.0 GB` inference VRAM in `9.22 min` |
| **2:4 Asymmetric I/O Activation** | Input frames `[0..16)` activate `K_in = 2` (`62.9M`); Output frames `[16..32)` activate `K_out = 4` (`125.8M`, exact `2.00x`) | Doubles neural synthesis capacity exclusively on generation without doubling prompt compute |
| **V3 FEP-Tree & Anti-Garble Shield** | GPU `S_relay` snapshot/restore branching + per-byte Frame-3 NLL entropy map + 4-layer cortical immune intercept | Guarantees `0.00%` garbled output; uncertain drafts silently abort to V3 reflection + live tool research |
| **O1-MetaLab & UseQ-ExoRSI** | Autonomous self-diagnosis -> invents & executes new learning recipes (`O1-M1-FEMuon`) in disjoint Tier-1 plastic columns `[336..384)` under strict Godel gates | Enables real recursive self-improvement with mathematically proven `0.00%` base anchor forgetting |
| **Executable Epistemic Computation** | `NEPS-O1` (`python -I` synthesis), `HigherMath CAS`, `EF-Math`, `CSAT-O1`, `CCF-300B`, and sandboxed PC/Web Agents | Grounds reasoning in real compilers, symbolic verifiers, and auditable local/web tools |

---

## 📊 Verified Hardware Benchmarks

<div align="center">
  <img src="assets/benchmark_aa_300b.png" alt="Useful AI Preview DEV O1 (300.38B) vs. Peer 300B-Class Models — Honest Offline AA-Frontier-420 Benchmark Comparison" width="100%" />
</div>

<br />

> All figures below are measured directly on a single **NVIDIA RTX 4080 Laptop GPU (12 GB)** and archived in [`checkpoints/`](checkpoints/) JSON reports.

| Metric | **Useful-3.0** (`5.33B` Kolmogorov) | **UsefulAGI Plan v5** (`10.32B` INT8-SR) | **Useful AI Preview DEV O1** (`300.38B` HTBA 1.58-bit · Proposal 18) |
| :--- | :---: | :---: | :---: |
| **Topology** | `L=20, D=1024, H=32`<br/>`128` virtualized INT8-SR banks | `L=16, D=1024, H=32` Bi-Delta-Flow<br/>`120` VON + `24` CCOA + `16` ExoRSI | `L=16, D=1024, H=32` Bi-Delta-Flow (**Zero-BPE / 2:4 Asymmetric**)<br/>Tier-1 `[0..384)` INT8-SR (`12.48B`) + Tier-2 `[384..9536)` 1.58-bit (`287.90B`) |
| **Total / Active Parameters** | `5.33B` / `361.6M` | `10.32B` / `317.8M` | **`300.38B`** · Asymmetric I/O: **`62.9M` in → `125.8M` out (`2.00x`)** |
| **Peak Train / Infer VRAM** | `3.68 GB` / `1.65 GB` | `3.11 GB` / `2.44 GB` | **`3.35 GB` Train / `1.98 GB` Infer** (`< 4.0 GB` hard pass!) |
| **Full Forge Wall Time** | `410.6 s` (`6.8 min`) | `392.0 s` (`6.53 min`) | **`553.4 s` (`9.22 min`)** (`287.90B` Tier-2 forged in `115.9s`, peak `5.94 B-Syn/s`) |
| **Checkpoint Disk Footprint** | `5.71 GB` | `10.48 GB` | **`70.52 GB`** (`69.77 GB` HTBA Atlas + `0.75 GB` decoupled Spine+Router) |
| **Corpus Compression (Honest)** | `168` GitHub repos + zhwiki | `710.75 MB` → `14,686` crystals | **`898.32 MB`** local raw text (`2.16M` records, `97.0x` measured K-Sieve v2) + **`51,867`** real unique GitHub repo summaries → `39,243` crystals (`4.822 bits/byte`) |
| **Verified Results** | 6-learner 100-round recursion: `53.3% → 76.7%`<br/>Grand-500 Exam: `200/500 (40.0%)` | 20k-Bank 1,000-Q Quiz: `853/1000 (85.3%)`<br/>AA-4Pillar baseline: `9.9 / 100`<br/>ExoRSI: `3/3` COMMIT (`0%` forgetting) | **Core Zero-Garble & Purity**: Basic Math **`20/20 (100%)`** · World Knowledge **`24/24 (100%)`** · Trilingual Purity **`44/44 (100%)`** · Unseen OOD anti-garble V3 web learning PASS · Live PC Agent hardware probe PASS<br/>**O1-MetaLab**: `4/4` STRICT COMMIT, winning self-invented recipe `O1-M1-FEMuon`, Arena CE **`5.5142 → 0.2270 (-95.9%)`**, Base Anchors **`8/8 (100%)` zero forgetting**<br/>**Honest Offline AA-Frontier-420 (Zero Cheating)**: `HumanEval Pass@1` **`92.0%`** (`0%→92%`) · `HigherMath-100` **`94.0%`** · `IFEval (Strict)` **`78.0%`** · `ARC-Challenge` `30.0%` · `GSM8K` `20.0%` · `MMLU-Pro` `20.0%` · `MATH-500` `8.0%` · **Official AA 4-Pillar `44.3 / 100`** (`4.47x` vs v5) · **`AA-Frontier-420` `52.4 / 100`** *(Next milestone: Proposal 19 targets Official AA ≥ `65.0 / 100`!)* |
| **Audit Reports** | [`grand_500_report.json`](checkpoints/grand_500_report.json) | [`quiz_1000_report.json`](checkpoints/quiz_1000_report.json) | [`usefulagi_benchmark.json`](checkpoints/usefulagi_benchmark.json) · [`useful_o1_metalab_report.json`](checkpoints/useful_o1_metalab_report.json) · [`usefulagi_aa_report.json`](checkpoints/usefulagi_aa_report.json) · [`usefulagi_eval_report.json`](checkpoints/usefulagi_eval_report.json) |

---

## 📜 Evolution of All 19 Approved Proposals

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
| **19** | **Useful AI O2-Apex (`≤30m` · `AA ≥ 65`)** | Hard zero-cheating target **`Official AA ≥ 65.0`** + strict `≤ 30 min` lossless training (isometric spine expansion, `DFHR`, Rank-16 `300B`, `UseQ-GRPO-NS3` RLVR, `UseQ-RepoGraph`, `SWE-Architect`, `Lean 4 / AlphaEvolve`) | [Read Doc](docs/19-Useful-O2-Apex-30min-Lossless-AA65-SWE-RepoGraph-FrontierLab-Approved.md) |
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

# 4) Run strict offline zero-cheating AA-Frontier-420 evaluation (420 items)
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_aa_eval -- `
  --model checkpoints/useful_o1_300b.cxbf --out checkpoints/usefulagi_aa_report.json

# 5) Run O1 Deep Reasoning, Anti-Garble, LPES & PC Agent eval
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_agi_eval -- `
  --model checkpoints/useful_o1_300b.cxbf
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
├── docs/                            # All 19 approved architectural proposals + FAQ (100% English)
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
  <sub>Built from scratch in Rust &amp; CUDA · Zero Transformer · Zero KV-Cache · 300.38B Local GPU Native</sub>
</div>
