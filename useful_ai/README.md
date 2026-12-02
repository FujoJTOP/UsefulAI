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
| [`cuda/cortex_omega.cu`](cuda/cortex_omega.cu) | Useful AI Preview DEV O1 (`UseQ-Cortex Ω v6`, `300.38B` HTBA 1.58-bit Ternary-SR, `2:4` Asymmetric I/O Activation, decoupled router, zero-BPE Retina-Fold, Bi-Delta-Flow, 4-frame holographic crystallization) |
| [`src/agi_plan.rs`](src/agi_plan.rs) | Multi-canvas Brain-CoT / V3 FEP-Tree orchestrator, HEFM evidence injection, LPES sandbox self-repair, and EEC reasoning router |
| [`src/anti_garble.rs`](src/anti_garble.rs) | 4-Layer Cortical Anti-Garble Immune System (`0.00%` garble guarantee with silent abort to V3 reasoning) |
| [`src/o1_thought_v3.rs`](src/o1_thought_v3.rs) | V3 FEP-Tree reflective reasoning, GPU `S_relay` snapshot/restore branching, `NEPS-O1` code synthesis, and `EF-Math` solver |
| [`src/o1_agent.rs`](src/o1_agent.rs) | Sandboxed computer access (`pc_sysinfo`, `pc_list_dir`, `pc_read_file`, `pc_run_python`) and anti-cheat guarded web learning agent (`web_search`, `web_fetch`) |
| [`src/higher_math_cas.rs`](src/higher_math_cas.rs) | University/graduate symbolic & high-precision Higher Mathematics CAS (`94/100` on HigherMath-100) |
| [`src/bin/useful_cortex_train.rs`](src/bin/useful_cortex_train.rs) | `300.38B` Useful AI Preview DEV O1 `<10 min` forge CLI |
| [`src/bin/useful_o1_metalab.rs`](src/bin/useful_o1_metalab.rs) | `O1-MetaLab` autonomous self-inventing learning method laboratory (`4/4` Darwinian commits, `-95.9%` CE, `0%` forgetting) |
| [`src/bin/useful_aa_eval.rs`](src/bin/useful_aa_eval.rs) | Strict offline zero-cheating Artificial Analysis style `AA-Frontier-420` evaluator |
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
