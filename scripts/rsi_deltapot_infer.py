#!/usr/bin/env python3
"""
Ude Alpha — UseQ-DeltaPoT Runtime Inference Wrapper (`rsi_deltapot_infer.py`)
=============================================================================
Lazy-loads promoted `checkpoints/rsi_deltapot.pt` (100% Zero-Transformer,
Zero-Softmax-Attention, Zero-KV-Cache, Zero-BPE) on CPU (`0 MiB` GPU VRAM!)
to preserve the `< 4.0 GB` unified VRAM envelope alongside `SpineCore-52B`
and `Atlas-800B`.

Runs Execution-Guided Exact-Fraction Beam Search + Self-Consistency Voting.
"""
import os
import sys
from typing import Optional

import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from rsi_pot_vm import format_answer_fraction, format_program
from rsi_train_deltapot import (
    UseQDeltaPoT,
    ZeroBPEVocab,
    encode_problem,
    majority_vote_beams,
)

ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
CKPT_PATH = os.path.join(ROOT_DIR, "checkpoints", "rsi_deltapot.pt")

_CACHED_MODEL: Optional[UseQDeltaPoT] = None
_CACHED_VOCAB: Optional[ZeroBPEVocab] = None
_CACHED_DEVICE: Optional[torch.device] = None
_LOAD_FAILED: bool = False


def _ensure_loaded(use_gpu: bool = False) -> bool:
    global _CACHED_MODEL, _CACHED_VOCAB, _CACHED_DEVICE, _LOAD_FAILED
    if _CACHED_MODEL is not None:
        return True
    if _LOAD_FAILED or not os.path.exists(CKPT_PATH):
        _LOAD_FAILED = True
        return False
    try:
        # Keep inference on CPU by default (0 MiB GPU VRAM; ~40-80ms/query on Ryzen 9 7945HX)
        dev = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        if dev.type == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 4))
        ckpt = torch.load(CKPT_PATH, map_location=dev, weights_only=False)
        vocab = ZeroBPEVocab(ckpt["vocab"])
        d_model = int(ckpt.get("d_model", 384))
        model = UseQDeltaPoT(vocab_size=len(vocab), d_model=d_model, dropout=0.0).to(dev)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        _CACHED_MODEL = model
        _CACHED_VOCAB = vocab
        _CACHED_DEVICE = dev
        return True
    except Exception:
        _LOAD_FAILED = True
        return False


def solve_deltapot(
    question: str,
    beam_size: int = 12,
    min_conf: float = 0.0,
    min_votes: int = 1,
    use_gpu: bool = False,
) -> Optional[dict]:
    """
    Solve a multi-step quantitative word problem using UseQ-DeltaPoT + Exact Fraction VM.
    Returns dict `{ok, answer, conf, votes, trace, program}` or None.
    """
    if not _ensure_loaded(use_gpu=use_gpu):
        return None
    enc = encode_problem(question, _CACHED_VOCAB)
    if enc["n_slots"] == 0:
        return None
    torch.manual_seed(42)
    beams = _CACHED_MODEL.beam_decode(enc, _CACHED_DEVICE, beam_size=beam_size)
    if not beams:
        return None
    mv = majority_vote_beams(beams, question)
    if mv is None:
        return None
    if mv["conf"] < min_conf or mv["votes"] < min_votes:
        return None
    ans_s = format_answer_fraction(mv["val"])
    trace = format_program(mv["program"], enc["slot_vals"])
    return {
        "ok": True,
        "engine": "UseQ-DeltaPoT",
        "answer": ans_s,
        "conf": round(float(mv["conf"]), 4),
        "votes": int(mv["votes"]),
        "total_beams": int(mv["total_beams"]),
        "trace": f"UseQ-DeltaPoT (conf={mv['conf']:.2f}, votes={mv['votes']}/{mv['total_beams']}): {trace} -> {ans_s}",
    }


if __name__ == "__main__":
    import time
    sample_q = (
        "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, "
        "she read twice as many pages as yesterday. If she wants to read half of the remaining "
        "pages tomorrow, how many pages should she read?"
    )
    t0 = time.time()
    out = solve_deltapot(sample_q, beam_size=12, use_gpu=False)
    print(f"Elapsed: {(time.time()-t0)*1000:.1f} ms")
    print(out)
