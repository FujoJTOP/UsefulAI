# Proposal 02: WLT Wavefront Latent-Thought Block-Burst Decoding (Wavefront Latent-Trajectory Decoding)

- **ID**: 02
- **Status**: Approved
- **Proposed & Approved Date**: 2026-12-01
- **Target Architecture**: Useful-2.5 / 3.0 (Delta-Tape $O(1)$ State Machine + Parallel Wavefront Unroller Head)

---

## 1. Background and Paradigm Comparison

| Decoding Paradigm | Core Mechanism | Key Bottleneck |
| :--- | :--- | :--- |
| **Traditional Autoregressive (GPT, etc.)** | Each full-model forward pass emits only 1 token | Token-by-token stuttering, memory-bandwidth bound, high-frequency full-network idle cycling |
| **Discrete Diffusion Rewriting (dLLM)** | Instantly outputs a fixed-length draft and repeatedly overwrites tokens in place | Visually distracting screen flickering, requires pre-guessing total length, degrades back to $O(N^2)$ bidirectional attention |
| **Useful Wavefront Latent-Thought (WLT)** | **Main backbone emits latent thought wavefront $Z_k$ → lightweight unroller head emits a whole phrase chunk in parallel → Delta-Tape single-step chunk-absorb verification** | **Zero flickering, zero rewriting, unconstrained length, seamless synergy with the $O(1)$ state machine** |

---

## 2. Core Architecture and Mathematical Principles

### 1. Backbone Thinking in "Latent Thought Frames" + Lightweight Parallel Token Unroller Head (Wavefront Unroller)
- Mount an ultra-lightweight **Wavefront parallel unroller head** atop the 500M Delta-Tape backbone (**`K = 8` future steps, each equipped with a residual mixing matrix $W_{\text{wf}}^{(1..K)}$ and a shared LM Head projection; only ~2M parameters, `< 0.4 ms` per forward pass**).
- **Joint Co-Training**: Using the hidden thought state $h_t$ computed by a single backbone forward pass, jointly predict the next $K$ consecutive tokens $(x_{t+1}, x_{t+2}, \dots, x_{t+K})$, training the model from step one to **compress the semantic intent of an entire phrase chunk into a single latent vector $h_t$**, incurring `< 6%` extra training time.

### 2. Lossless Block-Parallel Burst + Delta-Tape Single-Step Chunk Absorption (Wavefront Burst & Chunk-Absorb)
At inference time, decoding runs in the following high-speed closed loop:
1. **Latent Wavefront Burst**: Conditioned on the current latent thought state $h_t$, the Wavefront unroller head predicts the next $K$ candidate token blocks $[c_1, c_2, \dots, c_K]$ in parallel in **1 forward pass**;
2. **Delta-Tape Single-Step Parallel Absorption & Verification (Exact Chunk-Absorb)**:
   - Feed the primary predicted token $x_{t+1}$ alongside the candidate phrase block $[c_2, \dots, c_K]$ into the 500M Delta-Tape backbone for **1 ultra-fast batched short-step verification pass**;
   - **Strict Lossless WLT Mode**: Instantaneously locks in every consecutively matched valid token, pushes the full verified chunk to the frontend in a single burst, and synchronously commits the exact Delta-Tape state $S_{t+m}$ (**mathematically 100% equivalent to exact autoregressive inference—zero hallucination, zero flickering, zero rewriting, emitting an average of `3–8` real characters/token blocks per backbone forward pass!**);
   - **Ultra-Burst WLT Mode**: High-confidence token blocks stream directly as complete chunks, boosting effective output throughput to **`600–2,000+ tok/s`**.

### 3. Pre-Warming While Typing (Zero-Latency $O(1)$ Prefill)
- Exploiting the incremental $O(1)$ state-update property of Delta-Tape, previous turns in multi-turn conversation never need recomputation; within `< 5 ms` after the user submits a new message, the first latent wavefront chunk burst is triggered.

---

## 3. Stage 1 + Web Integration Acceptance Criteria

- Complete joint training of the **Wavefront `K=8` unroller head** simultaneously during **500M Useful-2.5** training (still finishing within `< 10 minutes` overall);
- Add **"Wavefront WLT"** as the default high-speed mode in the local web interface **Useful AI Studio**, displaying real-time wavefront burst chunk size (`avg burst`) and effective generation rate (`tok/s`), delivering smooth block-burst streaming with zero rewriting/flickering and true multi-turn conversational memory.
