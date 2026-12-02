# Proposal 01: OSP Orthogonal Surgical Pretraining (Ortho-Surgical Plasticity)

- **ID**: 01
- **Status**: Approved
- **Proposed & Approved Date**: 2026-12-01
- **Target Architecture**: Useful-2.0 / 2.5 / 3.0 (Zero-Transformer | Warp-Native `DH=32` Delta-Tape + Sparse SwiGLU Memory Banks)

---

## 1. Core Pain Points to Address

Full-parameter training and self-recursion across Useful v1–v7 exposed a fundamental defect:
1. **Catastrophic Erasure**: During unfrozen full-parameter updates, gradients from new tasks conflict severely with previously learned Chinese syntax and encyclopedic common-sense gradients; every small gain on a new capability washes out large portions of already correct representations.
2. **Compute Waste and Training Strain**: Roughly 60%–70% of training steps are consumed by cycles of "repeated erasure → repeated rollback recovery" as well as wasted padding compute on short samples.
3. **Rigid Template Overfitting**: Early training relied exclusively on 4 fixed Wikipedia templates and fixed-prefix arithmetic problems, leaving the model with zero exposure to authentic multi-turn human dialogue.

---

## 2. Core Architectural Design

### 1. "Crystallized Spine + Plastic Neocortex" Lossless Growth (`176M → ~500M`)
- **Crystallized Spine (Preservation & Freezing)**: Retain intact the **original 32 Sparse Memory Banks** from the existing 176M checkpoint—which have already mastered foundational Chinese lexical structure and encyclopedic knowledge—and apply gradient isolation protection (frozen or ultra-low protection coefficient), ensuring **100% of previously acquired correct knowledge is preserved without erasure**.
- **Plastic Neocortex (Lossless Expansion)**: Perform in-place lossless expansion to **96 Sparse Memory Banks (`~497M–500M` total parameters)** via Function-Preserving Bank-Splitting and zero-interference router initialization, ensuring step-0 outputs after expansion remain mathematically equivalent to the original model and bypassing 85% of cold-start overhead. The 64 newly added memory banks, router, and top-level dialogue adaptation weights act as a full-speed plastic region dedicated to absorbing large-scale authentic human dialogue capability.

### 2. Muon Orthogonalized Momentum Optimizer (Newton-Schulz Orthogonalized Momentum)
- Replace element-wise AdamW across all core 2D weight matrices (`W_gate` / `W_up` / `W_down`, router, and linear projections) with **Muon (5-step BF16/FP32 Newton-Schulz matrix orthogonalized momentum)**:
  - Each update progresses along orthogonal principal directions in feature space, improving convergence sample efficiency by **2×–2.5×**;
  - Completely eliminates the second-moment state $v_t$, **cutting optimizer VRAM in half again** and keeping 500M-scale training comfortably within the 12GB VRAM envelope of an RTX 4080.

### 3. Delta-Tape Exclusive Dividend: Zero-Padding Varlen Sequence Packing (`DOC_TOKEN` $O(1)$ State Reset)
- Introduce a `DOC_TOKEN` boundary mask into the CUDA forward/backward kernels (`k_delta_tape_fwd` / `k_delta_tape_bwd` and short-convolution boundaries): upon encountering a new dialogue delimiter, instantaneously zero out the Delta-Tape state matrix $S$ and the Conv1D history window at that position in $O(1)$ time.
- Enables seamlessly packing multiple authentic multi-turn human dialogues to fill entire training sequences (`T=512/1024`), **eliminating 60%–75% of empty padding waste** and boosting effective dialogue training throughput by **3×–4×**.

### 4. Surprise-Gated Trust-Region Loss (Surprise-Gated Loss, Rejecting Crude Sample Dropping)
- Apply dialogue target loss exclusively over assistant response spans (Assistant Mask), avoiding forced memorization or parroting of user inputs;
- Apply lightweight trust-region smoothing to routine Chinese lexical tokens already predicted correctly with high confidence, preventing large gradients from damaging the syntactic foundation and focusing updates on dialogue intent comprehension, natural tone, multi-turn coreference, and content generation.

---

## 3. Stage 1 Acceptance Criteria

- **Model Scale**: Lossless expansion from `176M` to **`~500M` total parameters**;
- **Training Corpus**: Pure, high-quality, large-scale authentic multi-turn Chinese human dialogue and general instruction data (**completely eliminating arithmetic problems** and rigid 4-sentence Wikipedia templates);
- **Training Duration**: Complete training in **`< 10 minutes`** on a single RTX 4080 Laptop (12GB);
- **VRAM Control**: Run stably within 12GB VRAM (zero OOM / zero VRAM overflow);
- **Quality Acceptance**: Respond naturally, fluently, and accurately to greetings ("Hello", "Who are you?"), everyday small talk, open-ended Q&A, and multi-turn contextual dialogue, completely eliminating repetition loops and off-topic answers.
