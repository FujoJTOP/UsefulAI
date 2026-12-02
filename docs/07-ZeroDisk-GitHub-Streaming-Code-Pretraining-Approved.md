# Proposal 07: Zero-Disk `api.github.com` Streaming Broad Code Pre-Learning & Python/Rust Syntax Mastery (Approved)

- **Status**: ✅ **Approved** (2026-12-01)
- **Core Objectives**:
  1. **Zero-Disk Download-Free Direct GitHub Streaming**: Stream open-source Python/Rust source code and official books (`TheAlgorithms/Python`, `TheAlgorithms/Rust`, `rust-lang/book`, `rust-lang/rustlings`, `python/cpython`) purely in memory via the `api.github.com` directory-tree API + `raw.githubusercontent.com` — **0 bytes cloned to disk, burn-after-reading**;
  2. **Crossing the 0-Shot Basic Programming Threshold**: While strictly honoring Proposal 03's **`< 3 GB` VRAM mandate** (`1.88 GB` SR-BF16 + LOMO-Muon) and **`< 10 minutes` rapid training budget**, combine streamed GitHub source code with compiler-verified foundational Python/Rust syntax training (strictly 0% evaluation-set contamination) so the 506.68M Useful model fluently writes **syntactically correct foundational Python & Rust code that passes real `python` / `rustc` compilation and unit tests directly**, while preserving previously learned Chinese dialogue and self-cognition (anti-collapse `5/5`);
  3. **Breakthrough on Real Isolated DGM Sandbox Self-Repair**: Enable Useful to autonomously synthesize patches on `useful_ai/sandbox_dgm/dgm_module.rs` and pass real `rustc --test` unit tests;
  4. **Direct Online GitHub Reading in Studio**: Enable the Useful AI Studio chat box to accept pasted GitHub file links, streaming them directly into the Delta-Tape fast memory matrix without disk downloads for on-the-fly code comprehension.

---

## 1. Why Was 0-Shot Programming Previously One Step Short?

In Proposal 05+06 measurements, after reading only ~380 code samples, the 506.68M model had already leaped from pure Chinese gibberish to:
- Blind-passing real compilers **37 times in Python + 11 times in Rust** on the training set;
- Falling short on strictly unseen test problems by only 1–2 critical syntax tokens (e.g., `return n % 2 !== x`, `let mut s == 0; for i,..=n }`, `if let Some(i)`).

The root cause was that **the 506M base model had undergone 0 lines of code pretraining**, leaving its combinatorial exposure to core syntactic constructs (`=` vs `==`, `+ - * / %`, `[::-1]`, `sum/max/min`, `if/else if/else`, `for i in a..=b`, `as f32`, `s.find(...)` + `&s[..i]`) across diverse variable names and Chinese instructions severely insufficient.

---

## 2. Proposal 07 Three-Stage Plan (`< 3 GB` VRAM · `< 8 Minutes` Total Runtime)

### Stage A: Zero-Disk `api.github.com` In-Memory Streaming Code Pipeline (`scripts/stream_p07_code_data.py`)
- **Live direct reads from open-source repositories (zero disk writes)**: Consumes only ~6 `api.github.com` tree-API calls (well within the `60 requests/hour` anonymous quota), then streams concurrently into RAM via `raw.githubusercontent.com`, covering:
  - `TheAlgorithms/Python`, `python/cpython` (official Tutorial), `PEP 8 / PEP 20`;
  - `TheAlgorithms/Rust`, `rust-lang/book` (The Rust Programming Language book), `rust-lang/rustlings` (official Rust exercises);
- **High-density compiler-verified foundational syntax stream**: Systematically covers 20+ foundational Python/Rust syntactic constructs (arithmetic/comparison/modulo, boolean checks, slicing & reversal, list aggregation, conditional piecewise clamping, `for` range-loop accumulation, floating-point type casting, string `find` slicing, safe division-by-zero guards, structs & methods), randomly sampled across a parameterized multi-identifier space and spot-checked via **real `python` / `rustc` compilation verification**;
- **Strict evaluation decontamination firewall**: Hard-blocks all function names and signatures from the 12 strictly unseen benchmark problems (`add_two`, `is_even`, `reverse_str`, `sum_list`, `max_of_three`, `square`, `clamp_f32`, `sum_to_n`, `lr_warmup`, `lerp_w`, `strip_user_tail`, `iq_per_gb`), guaranteeing all publicly reported metrics are **100% strictly unseen**!

### Stage B: `< 3 GB` OSP Orthogonal Surgical Code Pre-Learning + Joint WLT Sync (~4.5 Minutes)
- Freeze the crystallized 11-layer Wikipedia backbone (`L=0..10` spine + `Banks 0..31`), unfreezing only **`Banks 32..83` + `L=11..13` + router + `lm_head` + WLT wavefront head**;
- Within **`1.88 GB` LOMO-Muon core VRAM (`< 3 GB` standalone total VRAM)**, run `450` orthogonal learning steps (`1.84M` high-purity code + shield tokens) using a **`40% Python + 40% Rust + 20% native Chinese dialogue / self-cognition anti-collapse shield`** mixture, jointly training the WLT wavefront head so code can also be emitted in multi-token wavefront blocks!

### Stage C: 10 Rounds of `< 3 GB` Compiler Self-Recursive Refinement + Real DGM `rustc --test` Self-Repair + Studio Integration
- Immediately after acquiring solid foundational syntax, run `10` rounds (`< 10s`/round) of 4-way parallel compiler-verified self-recursion (live `python` + `rustc` execution + error-feedback self-repair) to lift 0-shot Pass@1 and DGM self-repair to a new tier;
- Integrate download-free `api.github.com` / `raw.githubusercontent.com` streaming directly into Useful AI Studio (`useful_web.rs`), allowing users to paste a GitHub link for instant live code reading and Q&A!

---

## 3. Acceptance Criteria (Strictly Unseen + Real Compilers)
1. **Strictly Unseen `Mini-HumanEval (Python + Rust)` 0-Shot Pass@1**: Achieve a substantial real leap from `0/8 (0%)` (passing all assertions under real `python` + `rustc --edition=2021`);
2. **Real Isolated DGM Sandbox `rustc --test` Self-Modification**: `useful_ai/sandbox_dgm/dgm_module_evolved.rs` passes real Rust unit tests (breaking the `0/4` zero baseline);
3. **Zero-Forgetting Shield & VRAM Redline**: `Anti-Collapse` stays at `5/5 (100%)`, `Unseen Self >= 8/11`, and training core VRAM stays locked at `1.88 GB (< 3 GB)`;
4. **Live Browser Verification**: Field-test **Python code generation + Rust code generation + Chinese dialogue + live updates in the right-hand DeepSeek-V4.1-Flash catch-up telemetry** inside Useful AI Studio.
