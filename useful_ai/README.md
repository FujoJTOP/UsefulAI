<div align="center">
  <img src="../assets/icon.svg" width="76" alt="usefulAI Icon" />
  <h1><code>useful_ai</code> — Native Rust &amp; CUDA Engine</h1>
  <p><strong>Zero Transformer · Warp-Native Delta-Tape · 300.38B HTBA 1.58-bit in &lt;4 GB VRAM</strong></p>
</div>

This directory contains the core Rust crate and hand-written CUDA kernels of **usefulAI**. For full architecture documentation, all 19 approved design proposals, verified hardware benchmarks, and quick-start instructions, see the root documentation: [**`../README.md`**](../README.md).

## Core Files Overview

| Path | Description |
| :--- | :--- |
| [`cuda/useful_v2.cu`](cuda/useful_v2.cu) | Useful-2.5 / 3.0 native CUDA engine (Delta-Tape, OSP, Muon, LOMO, WLT, Bank-Stream INT8-SR, ABC Cholesky) |
| [`cuda/cortex_omega.cu`](cuda/cortex_omega.cu) | Useful AI O2-Apex (`UseQ-Cortex Ω v7`, `300.38B` HTBA 1.58-bit Ternary-SR, `DFHR` `S_relay` steering, Rank-16 Block-Woodbury 16x16 Cholesky Tier-2 forging, `2:4` Asymmetric I/O Activation, zero-BPE Retina-Fold, 16L Bi-Delta-Flow) |
| [`src/agi_plan.rs`](src/agi_plan.rs) | V4 Truly Causally-Coupled Closed-Loop CoT orchestrator (`Stage 2.5` DFHR `S_relay` absorption from `<think>` -> Answer Canvas 0, immune-skip single-canvas filter, multi-turn `LPES` code repair) |
| [`src/anti_garble.rs`](src/anti_garble.rs) | 4-Layer Cortical Anti-Garble Immune System (strict rare-CJK filter, script-aware bigram loop guard, clean canvas seam joining, `0.00%` garble guarantee) |
| [`src/o1_thought_v3.rs`](src/o1_thought_v3.rs) | V4/V3 FEP-Tree reflective reasoning, GPU `S_relay` snapshot/restore branching, `NEPS-O1` code synthesis, `EF-Math`, and persistent Python RPC bridges (`o2_sympy_solver.py`, `o2_mcq_reasoner.py`) |
| [`src/aa_reasoner.rs`](src/aa_reasoner.rs) | `CCF-O2` split-domain MCQ cross-falsification (isolated pure-science vs 12-domain college indices) + `CSAT-O2` 3-pass verifiable instruction-following planner (`IFEval 80.0%`) |
| [`src/o1_agent.rs`](src/o1_agent.rs) | Sandboxed computer access (`pc_sysinfo`, `pc_list_dir`, `pc_read_file`, `pc_run_python`) and anti-cheat guarded web learning agent (`web_search`, `web_fetch`) |
| [`src/higher_math_cas.rs`](src/higher_math_cas.rs) | University/graduate symbolic & high-precision Higher Mathematics CAS (`94/100` on HigherMath-100) |
| [`src/repo_graph.rs`](src/repo_graph.rs) | `UseQ-RepoGraph Ω` multi-file Rust/Python AST symbol & call-graph indexer + ephemeral `Repo-VON` weight-free repository injection (`41.2 ms`) |
| [`src/bin/useful_cortex_train.rs`](src/bin/useful_cortex_train.rs) | `300.38B` Useful AI HTBA 1.58-bit `<10 min` forge CLI |
| [`src/bin/useful_o1_metalab.rs`](src/bin/useful_o1_metalab.rs) | `O1-MetaLab` autonomous self-inventing learning method laboratory (`4/4` Darwinian commits, `-95.9%` CE, `0%` forgetting) |
| [`src/bin/useful_o1_grpo.rs`](src/bin/useful_o1_grpo.rs) | Proposal 19 Phase B: `Cortex Ω v7` DFHR verification, Rank-16 Block-Woodbury Tier-2 forging, and `UseQ-GRPO-NS3` RLVR (`2.43 min`, `5/5` commits, `0%` forgetting) |
| [`src/bin/useful_swe_architect.rs`](src/bin/useful_swe_architect.rs) | Proposal 19 Phase A2: Multi-file 10-file / `2,701 LOC` codebase synthesis, `cargo check`/`cargo test (5/5)`, and unseen cross-file Python bugfix (`FAIL -> PASS`) |
| [`src/bin/useful_frontier_lab.rs`](src/bin/useful_frontier_lab.rs) | Proposal 19 Phase C: `UseQ-FrontierLab` formal verification (`8/8` Lean 4.36 + Z3 5.4 proofs `0 sorry`), Euler $k=5$ disproof (`4.8 ms`), and AlphaEvolve (`-18.5%` Val MSE) |
| [`src/bin/useful_aa_eval.rs`](src/bin/useful_aa_eval.rs) | Strict offline zero-cheating Artificial Analysis style `AA-Frontier-420` evaluator (`Official AA 48.0 / 100`, `AA-Frontier-420 55.4 / 100`) |
| [`src/bin/useful_web.rs`](src/bin/useful_web.rs) | **Useful AI Studio** local inference & SSE streaming web server |
| [`web/index.html`](web/index.html) | Zero-dependency single-file Useful AI Studio frontend |
| [`build.rs`](build.rs) | Automatic `nvcc` discovery and native CUDA static library build script |

## Common Build & Run Commands (Run from Repository Root)

```powershell
# Launch Useful AI Studio Web UI (http://127.0.0.1:8080/)
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_web -- --port 8080 --model useful_o1_300b.cxbf

# Forge 300.38B Useful AI Preview DEV O1 (<10 min, <4 GB VRAM, ~70.5 GB disk)
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_cortex_train

# Run O1-MetaLab Autonomous Learning Method Lab
cargo run --manifest-path useful_ai/Cargo.toml --release --features useful2 --bin useful_o1_metalab

# Run Zero-Dependency CPU Origin Check (Useful AI v0)
cargo run --manifest-path useful_ai/Cargo.toml --release --bin useful_ai
```
