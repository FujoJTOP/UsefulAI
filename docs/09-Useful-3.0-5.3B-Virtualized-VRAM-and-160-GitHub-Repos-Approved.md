# Proposal 09: Useful-3.0 (5.33B Zero-Transformer LLM) — `3–4 GB` Ultra-Low VRAM Virtualized Training Engine + Programming Mastery Across 160+ Top GitHub Repositories

- **Number**: 09
- **Status**: Approved and Initiated for Implementation (delivering Milestone **M3** of Proposal 03)
- **Core Architectural Constraint**: **Strictly Zero Transformer / Zero Softmax Attention / Zero KV-Cache**; retains the Warp-Native `DH=32` Delta-Tape linear state machine + Top-2 sparse memory banks + WLT multi-token wavefront block emission.
- **Hardware Targets**: On the local RTX 4080 Laptop (`12 GB` VRAM), `6.62 GB` available system RAM, and `205.7 GB` available NVMe SSD:
  - **5.33B full-model training physical VRAM**: Strictly bounded to **`3.0–4.0 GB`** (engine allocation `~2.72 GB`, `nvidia-smi` total `~3.4–3.7 GB`), with resident host RAM `< 0.5 GB` (zero RAM OOM / zero swap thrashing);
  - **5.33B full-model WLT chat inference physical VRAM**: Engine allocation **`~0.70 GB`** (`nvidia-smi` total `~1.65 GB`).

---

## 1. Generational Architectural Leap: From Useful-2.5 (506M) to Useful-3.0 (5.33B)

Directly addressing the 4 structural bottlenecks exposed in prior field evaluations (only `47M` active parameters, first 11 layers frozen causing blurred features, undersized Delta-Tape state capacity causing identifier cross-talk, and a code corpus of only `1.97M` tokens), Useful-3.0 delivers a comprehensive one-shot architectural upgrade:

| Dimension | Useful-2.5 (`506.68M`) | **Useful-3.0 (`5.33B`)** | Scaling Factor |
|---|---:|---:|---:|
| Network Depth `L` | `14` layers (first 11 layers frozen) | **`20` layers (all 20 layers end-to-end trainable)** | `1.43×` (all layers unlocked) |
| Hidden Dimension `D` / Heads `H` | `512` / `16` heads (`DH=32`) | **`1024` / `32` heads (`DH=32`)** | **`2.0×` width** |
| Total Delta-Tape Fast-Memory Slots | `229,376` floats | **`655,360` floats** | **`2.86×` exact copy capacity** |
| Shared SwiGLU Reasoning Spine `d_shared` | `1024` | **`2560`** | **`2.5×` general reasoning depth** |
| Sparse Memory Banks `E` × `d_bank` | `84 × 256` (`Top-2`) | **`128 × 640` (`Top-2`)** | **`10.6×` memory capacity** |
| **Total Parameters** | `506.68M` | **`5,332.9M` (`5.33B`)** | **`10.5×`** |
| **Active Parameters per Token** | `46.88M` | **`378.4M`** | **`8.1×` real-time reasoning capacity** |

---

## 2. Core Breakthrough for Running 5.33B in 3–4 GB VRAM: `Bank-Stream INT8-SR` Virtualization Engine

Adds two fully backward-compatible modes to `useful_v2.cu` (retaining `mode 0..3` for full compatibility with all legacy `500M` checkpoints):

1. **`mode = 4` (5B–10B Ultra-Low VRAM Full-Parameter Training Mode: `bank_stream_train`)**
   - **GPU-Resident Spine (`299.8M` BF16 = `600 MB`)**: Embedding, LM Head, and all 20 layers of Delta-Tape, ShortConv1D, Shared SwiGLU, and Router remain permanently resident in VRAM, updated with full **SR-BF16 + 8-bit LOMO-Muon (`315 MB` momentum)** to guarantee zero quantization loss in language semantics and exact symbol copying;
   - **5.033B Virtualized Sparse Memory Banks (`INT8-Block256` Contiguous Slab = `5.11 GB`)**: All 20 layers × 128 memory banks are stored as symmetric INT8 with 1 FP32 scale per 256 weights in a contiguous NVMe slab file (hot-loaded automatically by the Windows OS page cache; the process needs only one `256 MB` pinned DMA buffer, keeping **resident host RAM `< 0.5 GB`**);
   - **Layer-by-Layer Streaming Backprop & Unbiased Stochastic-Rounding In-Place Updates**:
     - The GPU allocates only a **single-layer reusable scratchpad** (`256 MB` INT8 + `503 MB` unpacked BF16 weights + `503 MB` single-layer gradients = `1.26 GB`);
     - Immediately after computing sparse-bank gradients for layer $l$ in the backward pass, the GPU executes the **unbiased stochastic-rounding LOMO-INT8-SR fused update kernel (`k_bank_lomo_sr_i8_step`)**, writes the updated INT8 weights back to layer $l$'s slab, and immediately updates layer $l$'s spine in-place with LOMO-Muon;
   - **Total Engine VRAM**: `600 + 315 + 1262 + 610 ≈ 2.72 GB` → `nvidia-smi` total VRAM **`~3.45 GB` (strictly within `3–4 GB`!)**.

2. **`mode = 5` (5B–10B Ultra-Fast Sparse Inference Mode: `bank_stream_infer`)**
   - After routing selects the `Top-2` active banks per layer, **only those 2 active banks (`2 × 2.0 MB = 4.0 MB`) are read on demand** and unpacked to GPU for GEMM, with full compatibility for **WLT K=5 multi-token wavefront emission**;
   - **5.33B pure chat engine VRAM is only `~0.70 GB` (`nvidia-smi` total `~1.65 GB`)**, integrating directly into the redesigned obsidian Useful AI Studio web interface!

---

## 3. Streaming Harvest of 160+ Top GitHub Open-Source Repositories & High-Purity Code Training Pipeline

Through `scripts/crawl_top160_github.py` using GitHub's official non-API-throttled archive channel `codeload.github.com/{owner}/{repo}/tar.gz/HEAD` (12-thread concurrent in-memory streaming and parsing, retaining zero raw repository clutter), covering **160+ world-class open-source projects**:
- **80+ Top Python Repositories**: CPython standard library & tutorials, TheAlgorithms/Python, FastAPI, Pydantic, Flask, Click, Jinja, Requests, HTTPX, Pytest, Rich, Textual, SQLAlchemy, Tinygrad, nanoGPT/micrograd/minbpe, NumPy, SymPy, NetworkX, Ruff, Black, Mypy, etc.;
- **80+ Top Rust Repositories**: The Rust Book, Rustlings, Rust-by-Example, TheAlgorithms/Rust, Serde, Serde-JSON, Tokio, Axum, Hyper, Reqwest, Clap, Ripgrep, Regex, Memchr, Anyhow, Thiserror, Syn, Rayon, Crossbeam, Chrono, Petgraph, Nalgebra, Actix-Web, SQLx, Ratatui, Nom, Candle, Burn, etc.;
- **AST-Level Purity Filtering + Absolute Decontamination Firewall**: Python files are validated via `ast.parse` for 100% legal syntax, and Rust files are parsed via brace-balanced function-block extraction; all unseen benchmark function names are strictly blocked, while blending **exact identifier copying (Copy-Induction) + formal-parameter vs. concrete-argument intent disambiguation (eliminating `add_two(10, 9)` misinterpretation) + Chinese encyclopedia and self-cognition shields**, enabling Useful-3.0 5.33B to shine in software engineering!
