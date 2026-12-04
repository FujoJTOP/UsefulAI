#!/usr/bin/env python3
"""
Ude Alpha — UseQ-DeltaPoT v4+v3 Runtime Inference Wrapper (`rsi_deltapot_infer.py`)
===================================================================================
Lazy-loads promoted `checkpoints/rsi_deltapot_v4.pt` (Question-FiLM + Unused-Slot Planner)
and `checkpoints/rsi_deltapot.pt` (v3 BiGRU-DilatedConv) on CPU (`0 MiB` GPU VRAM!)
to strictly preserve the `< 4.0 GB` unified VRAM envelope alongside `SpineCore-52B`
and `Atlas-800B`.

Runs Dual-Model Multi-Temperature Parallel Rollout + Exact-Fraction Execution-Sanity
(Slot-Coverage, Dead-Register Penalty, Structural Diversity & Cross-Model Consensus) Voting!
"""
import math
import os
import sys
from collections import defaultdict
from fractions import Fraction
from typing import List, Optional

import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from rsi_pot_vm import (
    OP_STOP,
    REG_OFFSET,
    format_answer_fraction,
    format_program,
)
from rsi_train_deltapot import (
    UseQDeltaPoT,
    ZeroBPEVocab,
    encode_problem,
)
from rsi_train_deltapot_v4 import UseQDeltaPoTV4

ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
CKPT_V3_PATH = os.path.join(ROOT_DIR, "checkpoints", "rsi_deltapot.pt")
CKPT_V4_PATH = os.path.join(ROOT_DIR, "checkpoints", "rsi_deltapot_v4.pt")
CKPT_V5_PATH = os.path.join(ROOT_DIR, "checkpoints", "rsi_deltapot_v5.pt")

_CACHED_MODELS: List[tuple] = []  # [(tag, model, vocab, weight)]
_CACHED_DEVICE: Optional[torch.device] = None
_LOAD_TRIED: bool = False


def _ensure_loaded(use_gpu: bool = False) -> bool:
    global _CACHED_MODELS, _CACHED_DEVICE, _LOAD_TRIED
    if _CACHED_MODELS:
        return True
    if _LOAD_TRIED:
        return False
    _LOAD_TRIED = True
    try:
        dev = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        if dev.type == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 4))
        _CACHED_DEVICE = dev

        if os.path.exists(CKPT_V5_PATH):
            ck5 = torch.load(CKPT_V5_PATH, map_location=dev, weights_only=False)
            v5 = ZeroBPEVocab(ck5["vocab"])
            m5 = UseQDeltaPoTV4(vocab_size=len(v5), d_model=int(ck5.get("d_model", 256)), dropout=0.0).to(dev)
            m5.load_state_dict(ck5["model_state"])
            m5.eval()
            _CACHED_MODELS.append(("v5", m5, v5, 1.45))

        if os.path.exists(CKPT_V4_PATH):
            ck4 = torch.load(CKPT_V4_PATH, map_location=dev, weights_only=False)
            v4 = ZeroBPEVocab(ck4["vocab"])
            m4 = UseQDeltaPoTV4(vocab_size=len(v4), d_model=int(ck4.get("d_model", 256)), dropout=0.0).to(dev)
            m4.load_state_dict(ck4["model_state"])
            m4.eval()
            _CACHED_MODELS.append(("v4", m4, v4, 1.25))

        if os.path.exists(CKPT_V3_PATH):
            ck3 = torch.load(CKPT_V3_PATH, map_location=dev, weights_only=False)
            v3 = ZeroBPEVocab(ck3["vocab"])
            m3 = UseQDeltaPoT(vocab_size=len(v3), d_model=int(ck3.get("d_model", 320)), dropout=0.0).to(dev)
            m3.load_state_dict(ck3["model_state"])
            m3.eval()
            _CACHED_MODELS.append(("v3", m3, v3, 0.95))

        return len(_CACHED_MODELS) > 0
    except Exception:
        _CACHED_MODELS = []
        return False


def _sanity_consensus_vote(beams: List[dict], n_slots: int, question: str) -> Optional[dict]:
    if not beams:
        return None
    low = question.lower()
    allow_neg = any(
        k in low
        for k in (
            "temperature", "below zero", "debt", "loss", "decrease",
            "change in", "profit or loss", "altitude", "elevation", "negative",
        )
    )
    max_by_src = {}
    for b in beams:
        s = b.get("src", "v4")
        max_by_src[s] = max(max_by_src.get(s, -1e9), b["norm_score"])

    vote_weight: dict[Fraction, float] = defaultdict(float)
    vote_count: dict[Fraction, int] = defaultdict(int)
    v_structs: dict[Fraction, set] = defaultdict(set)
    best_beam: dict[Fraction, dict] = {}
    total_w = 0.0

    for b in beams:
        prog = [p for p in b["program"] if p[0] != OP_STOP]
        ns = len(prog)
        used_s = set()
        used_r = set()
        for op, a1, a2 in prog:
            for a in (a1, a2):
                if 0 <= a < n_slots:
                    used_s.add(a)
                elif a >= REG_OFFSET:
                    used_r.add(a - REG_OFFSET)
        cov = len(used_s) / float(max(1, n_slots))
        dead = sum(1 for r in range(max(0, ns - 1)) if r not in used_r) / float(max(1, ns - 1))
        sig = tuple(
            (op, min(x1, x2) if op in (0, 2) else x1, max(x1, x2) if op in (0, 2) else x2)
            for op, x1, x2 in prog
        )
        v = b["val"]
        v_structs[v].add(sig)
        src = b.get("src", "v4")
        logw = 4.5 * (b["norm_score"] - max_by_src[src]) + 1.8 * cov - 1.2 * dead
        w = math.exp(max(-20.0, min(10.0, logw))) * float(b.get("src_w", 1.0))
        if b.get("is_greedy"):
            w *= 1.35
        if not allow_neg and v < 0:
            w *= 0.04
        if v.denominator > 100 and ("percent" not in low and "%" not in low and "average" not in low):
            w *= 0.20
        vote_weight[v] += w
        vote_count[v] += 1
        if v not in best_beam or (b.get("src") == "v4" and best_beam[v].get("src") != "v4") or b["norm_score"] > best_beam[v]["norm_score"]:
            best_beam[v] = b

    for v in list(vote_weight.keys()):
        vote_weight[v] *= 1.0 + 0.35 * min(6, len(v_structs[v]) - 1)
        total_w += vote_weight[v]

    best_val = max(vote_weight.items(), key=lambda kv: kv[1])[0]
    conf = vote_weight[best_val] / max(1e-9, total_w)
    bb = best_beam[best_val]
    return {
        "val": best_val,
        "conf": conf,
        "votes": vote_count[best_val],
        "total_beams": len(beams),
        "program": bb["program"],
        "slot_vals": bb["slot_vals"],
    }


def solve_deltapot(
    question: str,
    beam_size: int = 24,
    min_conf: float = 0.0,
    min_votes: int = 1,
    use_gpu: bool = False,
) -> Optional[dict]:
    """
    Solve a multi-step quantitative word problem using UseQ-DeltaPoT v4+v3 Dual Ensemble
    + Exact-Fraction Execution-Sanity Voting (`0 MiB` VRAM on CPU!).
    """
    if not _ensure_loaded(use_gpu=use_gpu):
        return None
    all_beams: List[dict] = []
    n_slots_ref = 0
    for tag, model, vocab, src_w in _CACHED_MODELS:
        enc = encode_problem(question, vocab)
        if enc["n_slots"] == 0:
            continue
        n_slots_ref = max(n_slots_ref, enc["n_slots"])
        torch.manual_seed(42)
        k_run = max(beam_size, 28) if tag in ("v5", "v4") else max(16, beam_size)
        bs = model.beam_decode(enc, _CACHED_DEVICE, beam_size=k_run)
        for b in bs:
            b["src"] = tag
            b["src_w"] = src_w
            b["slot_vals"] = enc["slot_vals"]
            all_beams.append(b)
    if not all_beams:
        return None
    mv = _sanity_consensus_vote(all_beams, n_slots_ref, question)
    if mv is None:
        return None
    if mv["conf"] < min_conf or mv["votes"] < min_votes:
        return None
    ans_s = format_answer_fraction(mv["val"])
    trace = format_program(mv["program"], mv["slot_vals"])
    return {
        "ok": True,
        "engine": "UseQ-DeltaPoT-v5+v4+v3",
        "answer": ans_s,
        "conf": round(float(mv["conf"]), 4),
        "votes": int(mv["votes"]),
        "total_beams": int(mv["total_beams"]),
        "trace": f"UseQ-DeltaPoT v5+v4+v3 (conf={mv['conf']:.2f}, votes={mv['votes']}/{mv['total_beams']}): {trace} -> {ans_s}",
    }


if __name__ == "__main__":
    import time
    sample_q = (
        "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, "
        "she read twice as many pages as yesterday. If she wants to read half of the remaining "
        "pages tomorrow, how many pages should she read?"
    )
    t0 = time.time()
    out = solve_deltapot(sample_q, beam_size=24, use_gpu=False)
    print(f"Elapsed: {(time.time()-t0)*1000:.1f} ms")
    print(out)
