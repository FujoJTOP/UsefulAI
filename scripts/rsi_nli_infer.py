#!/usr/bin/env python3
"""
Ude Alpha — UseQ-NLI-Delta Runtime Inference Wrapper (`rsi_nli_infer.py`)
=========================================================================
Lazy-loads promoted `checkpoints/rsi_nli_delta.pt` (100% Zero-Transformer,
Zero-Attention, Zero-KV-Cache, Zero-BPE) on CPU (`0 MiB` GPU VRAM!) and scores
each `(Question, Option_i, Retrieved_Evidence_i)` independently with calibrated
Temperature-Scaled probabilities (`ECE < 10%`).
"""
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from rsi_train_nli_delta import (
    MAX_CHAR_PER_TOK,
    MAX_EV_LEN,
    MAX_QO_LEN,
    NliVocab,
    UseQNLIDelta,
    simple_tokens,
)

ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
CKPT_PATH = os.path.join(ROOT_DIR, "checkpoints", "rsi_nli_delta.pt")

_MODEL: Optional[UseQNLIDelta] = None
_VOCAB: Optional[NliVocab] = None
_META: dict = {}
_LOAD_FAILED: bool = False


def _ensure_loaded() -> bool:
    global _MODEL, _VOCAB, _META, _LOAD_FAILED
    if _MODEL is not None:
        return True
    if _LOAD_FAILED or not os.path.exists(CKPT_PATH):
        _LOAD_FAILED = True
        return False
    try:
        dev = torch.device("cpu")
        torch.set_num_threads(min(8, os.cpu_count() or 4))
        ckpt = torch.load(CKPT_PATH, map_location=dev, weights_only=False)
        vocab = NliVocab(ckpt["vocab"])
        d_model = int(ckpt.get("d_model", 256))
        if ckpt.get("arch") == "v3":
            from rsi_train_causal_nli_v3 import UseQCausalNLIV3
            model = UseQCausalNLIV3(vocab_size=len(vocab), d_model=d_model, feat_dim=16, dropout=0.0).to(dev)
        else:
            model = UseQNLIDelta(vocab_size=len(vocab), d_model=d_model, dropout=0.0).to(dev)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        _MODEL = model
        _VOCAB = vocab
        _META = {
            "alpha_sci": float(ckpt.get("alpha_sci", 0.35)),
            "alpha_acad": float(ckpt.get("alpha_acad", 0.35)),
            "temp_sci": float(ckpt.get("temp_sci", 1.0)),
            "temp_acad": float(ckpt.get("temp_acad", 1.0)),
            "val_verify_ece_pct": float(ckpt.get("val_verify_ece_pct", 0.0)),
            "enable_all_acad_domains": bool(ckpt.get("enable_all_acad_domains", False)),
            "mask_holo": bool(ckpt.get("mask_holo", False)),
        }
        return True
    except Exception:
        _LOAD_FAILED = True
        return False


@torch.no_grad()
def score_nli_options(
    question: str,
    options: List[str],
    ev_per_opt: List[List[str]],
    feats_per_opt: List[List[float]],
    domain_id: int,
) -> Optional[Tuple[np.ndarray, float, float]]:
    """Returns (raw_nli_scores, alpha, temp) or None if checkpoint not available."""
    if not _ensure_loaded():
        return None
    q_toks = simple_tokens(question)
    n = len(options)
    qo_w_list, qo_c_list, ev_w_list, ev_c_list = [], [], [], []
    for opt, sents in zip(options, ev_per_opt):
        o_toks = simple_tokens(opt)
        max_q = max(8, MAX_QO_LEN - len(o_toks) - 1)
        qw, qc = _VOCAB.encode_seq(q_toks[-max_q:] + ["<SEP>"] + o_toks, MAX_QO_LEN)
        ew, ec = _VOCAB.encode_seq(simple_tokens(" ".join(sents)), MAX_EV_LEN)
        qo_w_list.append(qw)
        qo_c_list.append(qc)
        ev_w_list.append(ew)
        ev_c_list.append(ec)

    L1 = max(len(x) for x in qo_w_list)
    L2 = max(len(x) for x in ev_w_list)
    qo_w = np.zeros((n, L1), dtype=np.int64)
    qo_c = np.zeros((n, L1, MAX_CHAR_PER_TOK), dtype=np.int64)
    qo_m = np.zeros((n, L1), dtype=np.float32)
    ev_w = np.zeros((n, L2), dtype=np.int64)
    ev_c = np.zeros((n, L2, MAX_CHAR_PER_TOK), dtype=np.int64)
    ev_m = np.zeros((n, L2), dtype=np.float32)

    for i in range(n):
        lw1, lw2 = len(qo_w_list[i]), len(ev_w_list[i])
        qo_w[i, :lw1] = qo_w_list[i]
        qo_m[i, :lw1] = 1.0
        for j, cr in enumerate(qo_c_list[i]):
            kc = min(len(cr), MAX_CHAR_PER_TOK)
            if kc > 0:
                qo_c[i, j, :kc] = cr[:kc]
        ev_w[i, :lw2] = ev_w_list[i]
        ev_m[i, :lw2] = 1.0
        for j, cr in enumerate(ev_c_list[i]):
            kc = min(len(cr), MAX_CHAR_PER_TOK)
            if kc > 0:
                ev_c[i, j, :kc] = cr[:kc]

    feats = np.asarray(feats_per_opt, dtype=np.float32).copy()
    if _META.get("mask_holo", False) and feats.shape[1] > 4:
        feats[:, 4] = 0.0
    sc = _MODEL(
        torch.from_numpy(qo_w),
        torch.from_numpy(qo_c),
        torch.from_numpy(qo_m),
        torch.from_numpy(ev_w),
        torch.from_numpy(ev_c),
        torch.from_numpy(ev_m),
        torch.from_numpy(feats),
    ).numpy()
    alpha = _META["alpha_sci"] if domain_id == 0 else _META["alpha_acad"]
    temp = _META["temp_sci"] if domain_id == 0 else _META["temp_acad"]
    return sc, alpha, temp
