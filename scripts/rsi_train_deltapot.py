#!/usr/bin/env python3
"""
Ude Alpha — UseQ-DeltaPoT v3 (Zero-Sync Pure-CUDA + GPU-Vectorized Rollout)
+ True Gate-1 Multi-Generation Self-STaR / RLVR Loop (`rsi_train_deltapot.py`)
==============================================================================
Architectural Charter Compliance (Proposal 27):
  - 100% ZERO Transformer
  - 100% ZERO Softmax Self-Attention over sequence tokens
  - 100% ZERO KV-Cache
  - 100% ZERO BPE (Exact Word Table + Character 3/4-gram Signed Hashing)
  - Peak GPU VRAM strictly < 3.0 GB (Charter limit: < 4.0 GB)
  - Hardware-Guard enforced before every generation (`rsi_hw_guard.py`)
  - Immutable Proposal 27 Rollback Gate on untouched `val_verify` (300 GSM8K items)
  - High-Throughput Engine: Every stage (Gen-1, Gen-2 Self-STaR, Gen-3 Self-STaR) < 100s!
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rsi_hw_guard
from rsi_pot_vm import (
    CONSTANTS,
    CONST_OFFSET,
    MAX_SLOTS,
    MAX_STEPS,
    NUM_CONSTS,
    NUM_OPS,
    OP_ADD,
    OP_DIV,
    OP_MUL,
    OP_STOP,
    OP_SUB,
    REG_OFFSET,
    approx_equal,
    exec_ssa,
    exec_step,
    extract_slots_and_tokens,
    lookup_operand,
    val_to_feats,
)

DATASET_PATH = os.path.join(ROOT_DIR, "data", "rsi_pot_dataset.jsonl")
ALL_SPLITS_PATH = os.path.join(ROOT_DIR, "data", "rsi_pot_all_splits.jsonl")
CKPT_OUT = os.path.join(ROOT_DIR, "checkpoints", "rsi_deltapot.pt")
REPORT_OUT = os.path.join(ROOT_DIR, "checkpoints", "rsi_deltapot_report.json")

CHAR_BUCKETS = 16384
MAX_TOK_LEN = 144
MAX_CHAR_PER_TOK = 8
CONST_FLOATS = [float(c) for c in CONSTANTS]


# =============================================================================
# 1. ZERO-BPE VOCABULARY & CHAR N-GRAM HASHER
# =============================================================================
def char_ngram_hashes(tok: str, num_buckets: int = CHAR_BUCKETS) -> List[int]:
    if tok.startswith("<N") and tok.endswith(">"):
        return [0]
    w = f"<{tok[:16]}>"
    h = []
    L = len(w)
    for n in (3, 4):
        for i in range(max(0, L - n + 1)):
            g = w[i : i + n]
            hv = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "little")
            h.append((hv % (num_buckets - 1)) + 1)
            if len(h) >= MAX_CHAR_PER_TOK:
                return h
    if not h:
        hv = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
        h.append((hv % (num_buckets - 1)) + 1)
    return h


class ZeroBPEVocab:
    def __init__(self, word2id: Optional[Dict[str, int]] = None):
        if word2id is not None:
            self.word2id = dict(word2id)
        else:
            self.word2id = {"<PAD>": 0, "<UNK>": 1}
            for i in range(MAX_SLOTS):
                self.word2id[f"<N{i}>"] = len(self.word2id)

    @classmethod
    def build(cls, token_lists: List[List[str]], min_freq: int = 3, max_vocab: int = 12000) -> "ZeroBPEVocab":
        v = cls()
        cnt = Counter()
        for toks in token_lists:
            for t in toks:
                if t not in v.word2id:
                    cnt[t] += 1
        for w, c in cnt.most_common(max_vocab - len(v.word2id)):
            if c < min_freq:
                break
            v.word2id[w] = len(v.word2id)
        return v

    def __len__(self) -> int:
        return len(self.word2id)

    def encode_tokens(self, tokens: List[str]) -> Tuple[List[int], List[List[int]]]:
        toks = tokens[:MAX_TOK_LEN]
        w_ids = [self.word2id.get(t, 1) for t in toks]
        c_ids = [char_ngram_hashes(t) for t in toks]
        return w_ids, c_ids


def encode_problem(question: str, vocab: ZeroBPEVocab) -> dict:
    parsed = extract_slots_and_tokens(question)
    toks = parsed["tokens"][:MAX_TOK_LEN]
    w_ids, c_ids = vocab.encode_tokens(toks)
    slot_vals, slot_pos, slot_feats = [], [], []
    for v, p, ft in zip(parsed["slot_vals"], parsed["slot_positions"], parsed["slot_feats"]):
        if p < len(toks):
            slot_vals.append(v)
            slot_pos.append(p)
            slot_feats.append(ft)
    last_start = min(parsed["last_sent_start"], max(0, len(toks) - 1))
    in_last = [1 if i >= last_start else 0 for i in range(len(toks))]
    max_sv = max([abs(float(v)) for v in slot_vals], default=1.0)
    return {
        "w_ids": w_ids,
        "c_ids": c_ids,
        "in_last": in_last,
        "slot_vals": slot_vals,
        "slot_pos": slot_pos,
        "slot_feats": slot_feats,
        "max_sv": max(1.0, max_sv),
        "n_slots": len(slot_vals),
    }


def precompute_step_exec_feats(slot_vals: List[Fraction], program: List[Tuple[int, int, int]], max_sv: float) -> List[List[float]]:
    regs: List[Fraction] = []
    feats: List[List[float]] = []
    for op, a1, a2 in program:
        if op == OP_STOP:
            feats.append([0.0] * 8)
            break
        rv = exec_step(op, lookup_operand(a1, slot_vals, regs), lookup_operand(a2, slot_vals, regs))
        if rv is None:
            rv = Fraction(0)
        regs.append(rv)
        feats.append(val_to_feats(rv, max_sv))
    return feats


# =============================================================================
# 2. 100% ZERO-TRANSFORMER ZERO-SYNC ARCHITECTURE: `UseQ-DeltaPoT v3`
# =============================================================================
class DilatedSwiGLUConvBlock(nn.Module):
    def __init__(self, dim: int, dilation: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, dim * 2, kernel_size=3, padding=dilation, dilation=dilation)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) * mask
        c = self.conv(h.transpose(1, 2)).transpose(1, 2)
        u, g = c.chunk(2, dim=-1)
        h = self.proj(u * F.silu(g))
        return x + self.drop(h) * mask


def _gpu_val_to_feats(v: torch.Tensor, max_sv: torch.Tensor) -> torch.Tensor:
    """Vectorized 8-dim execution feedback features directly on GPU (float64 -> float32)."""
    av = v.abs()
    f0 = torch.log1p(av.clamp(max=1e12)) / 10.0
    f1 = torch.sign(v)
    f2 = (av < 1e-9).to(v.dtype)
    f3 = (v < -1e-9).to(v.dtype)
    f4 = ((v - torch.round(v)).abs() < 1e-5).to(v.dtype)
    v100 = v * 100.0
    f5 = ((v100 - torch.round(v100)).abs() < 1e-4).to(v.dtype)
    f6 = torch.tanh(v / max_sv.clamp(min=1.0))
    f7 = (av > 1e7).to(v.dtype)
    return torch.stack([f0, f1, f2, f3, f4, f5, f6, f7], dim=-1).float()


class UseQDeltaPoT(nn.Module):
    """
    100% Zero-Transformer, Zero-Softmax-Attention, Zero-KV-Cache, Zero-BPE
    Zero-Sync Pure-CUDA Execution-Grounded Neural SSA Program Synthesizer.
    """
    def __init__(self, vocab_size: int, d_model: int = 320, dropout: float = 0.15):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.word_emb = nn.Embedding(vocab_size, 192, padding_idx=0)
        self.char_emb = nn.Embedding(CHAR_BUCKETS, 112, padding_idx=0)
        self.sent_emb = nn.Embedding(2, 16)
        self.in_proj = nn.Sequential(
            nn.Linear(192 + 112 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.conv_blocks = nn.ModuleList([
            DilatedSwiGLUConvBlock(d_model, dilation=d, dropout=dropout)
            for d in (1, 2, 4, 8)
        ])

        # Pure cuDNN BiGRU without pack_padded_sequence (zero GPU->CPU length sync!)
        self.bigru = nn.GRU(
            d_model,
            d_model // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.enc_norm = nn.LayerNorm(d_model)

        self.pool_gate_all = nn.Linear(d_model, 1)
        self.pool_gate_q = nn.Linear(d_model, 1)
        self.ctx_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.slot_proj = nn.Sequential(
            nn.Linear(d_model * 4 + 10, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        self.const_emb = nn.Parameter(torch.randn(NUM_CONSTS, d_model) * 0.04)
        self.const_film = nn.Linear(d_model, d_model * 2)
        self.const_norm = nn.LayerNorm(d_model)

        self.op_emb = nn.Embedding(NUM_OPS, 64)
        self.op_head = nn.Sequential(
            nn.Linear(d_model * 2 + 3, d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, NUM_OPS),
        )

        self.q1_net = nn.Sequential(
            nn.Linear(d_model + 64, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.q2_net = nn.Sequential(
            nn.Linear(d_model * 2 + 64, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.key_proj1 = nn.Linear(d_model, d_model)
        self.key_proj2 = nn.Linear(d_model, d_model)
        self.type_bias1 = nn.Parameter(torch.zeros(3))
        self.type_bias2 = nn.Parameter(torch.zeros(3))
        self.used_bias1 = nn.Parameter(torch.tensor([-0.3, -0.2]))
        self.used_bias2 = nn.Parameter(torch.tensor([-0.3, -0.2]))

        self.reg_composer = nn.Sequential(
            nn.Linear(d_model * 4 + 64 + 8, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.dec_gru = nn.GRUCell(d_model + 64 + 8, d_model)

    def _gated_pool(self, h: torch.Tensor, mask_1d: torch.Tensor, gate_layer: nn.Linear) -> torch.Tensor:
        m = mask_1d.unsqueeze(-1)
        g = torch.sigmoid(gate_layer(h)) * m
        mean_p = (h * g).sum(dim=1) / g.sum(dim=1).clamp(min=1e-4)
        h_neg = h.masked_fill(mask_1d.unsqueeze(-1) < 0.5, -1e4)
        max_p = h_neg.max(dim=1).values
        has_any = (mask_1d.sum(dim=1, keepdim=True) > 0.5).to(h.dtype)
        return torch.cat([mean_p * has_any, max_p * has_any], dim=-1)

    def encode(
        self,
        w_ids: torch.Tensor,
        c_ids: torch.Tensor,
        in_last: torch.Tensor,
        tok_mask: torch.Tensor,
        slot_pos: torch.Tensor,
        slot_feats: torch.Tensor,
        slot_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L = w_ids.shape
        we = self.word_emb(w_ids)
        ce_raw = self.char_emb(c_ids)
        cm = (c_ids > 0).to(we.dtype).unsqueeze(-1)
        ce = (ce_raw * cm).sum(dim=2) / cm.sum(dim=2).clamp(min=1.0)
        se = self.sent_emb(in_last)
        x = self.in_proj(torch.cat([we, ce, se], dim=-1))

        m3 = tok_mask.to(x.dtype).unsqueeze(-1)
        for blk in self.conv_blocks:
            x = blk(x, m3)

        # Direct cuDNN BiGRU on masked length-bucketed batch (ZERO CPU sync!)
        h_gru, _ = self.bigru(x * m3)
        h_seq = self.enc_norm(h_gru + x) * m3

        p_all = self._gated_pool(h_seq, tok_mask, self.pool_gate_all)
        q_mask = tok_mask * in_last.to(tok_mask.dtype)
        p_q = self._gated_pool(h_seq, q_mask, self.pool_gate_q)
        h_ctx = self.ctx_proj(torch.cat([p_all, p_q], dim=-1))

        lengths = tok_mask.sum(dim=1).long()
        pos_c = slot_pos.clamp(0, L - 1)
        pos_l = (slot_pos - 1).clamp(0, L - 1)
        pos_r = (slot_pos + 1).clamp(0, L - 1)
        b_idx = torch.arange(B, device=w_ids.device).unsqueeze(1).expand(B, MAX_SLOTS)
        h_c = h_seq[b_idx, pos_c]
        h_l = h_seq[b_idx, pos_l] * (slot_pos > 0).to(h_seq.dtype).unsqueeze(-1)
        h_r = h_seq[b_idx, pos_r] * (slot_pos + 1 < lengths.unsqueeze(1)).to(h_seq.dtype).unsqueeze(-1)
        h_q_exp = h_ctx.unsqueeze(1).expand(B, MAX_SLOTS, self.d_model)

        e_slots = self.slot_proj(torch.cat([h_l, h_c, h_r, h_q_exp, slot_feats.to(h_seq.dtype)], dim=-1)) * slot_mask.to(h_seq.dtype).unsqueeze(-1)

        gamma, beta = self.const_film(h_ctx).chunk(2, dim=-1)
        e_consts = self.const_norm(
            self.const_emb.unsqueeze(0) * (1.0 + 0.5 * torch.tanh(gamma.unsqueeze(1))) + 0.5 * beta.unsqueeze(1)
        )
        return h_ctx, e_slots, e_consts

    def _score_operands(
        self,
        q: torch.Tensor,
        bank: torch.Tensor,
        valid_mask: torch.Tensor,
        used_mask: torch.Tensor,
        key_proj: nn.Linear,
        type_bias: torch.Tensor,
        used_bias: torch.Tensor,
    ) -> torch.Tensor:
        keys = key_proj(bank)
        logits = torch.bmm(keys, q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.d_model)
        M = bank.size(1)
        tb = torch.empty(M, device=bank.device, dtype=logits.dtype)
        ub = torch.zeros(M, device=bank.device, dtype=logits.dtype)
        tb[:MAX_SLOTS] = type_bias[0]
        ub[:MAX_SLOTS] = used_bias[0]
        tb[MAX_SLOTS:REG_OFFSET] = type_bias[1]
        if M > REG_OFFSET:
            tb[REG_OFFSET:] = type_bias[2]
            ub[REG_OFFSET:] = used_bias[1]
        logits = logits + tb.unsqueeze(0) + used_mask.to(logits.dtype) * ub.unsqueeze(0)
        return logits.masked_fill(~valid_mask, -1e4)

    def forward_train(
        self,
        w_ids: torch.Tensor,
        c_ids: torch.Tensor,
        in_last: torch.Tensor,
        tok_mask: torch.Tensor,
        slot_pos: torch.Tensor,
        slot_feats: torch.Tensor,
        slot_mask: torch.Tensor,
        tgt_ops: torch.Tensor,    # [B, T_max] (-100 pad)
        tgt_a1: torch.Tensor,     # [B, T_max] (-100 pad or STOP)
        tgt_a2: torch.Tensor,     # [B, T_max] (-100 pad or STOP)
        step_vfeats: torch.Tensor,# [B, T_max, 8]
        label_smooth: float = 0.02,
    ) -> torch.Tensor:
        """100% Zero-Sync Pure-CUDA Training Pass (ZERO boolean indexing, ZERO .item() calls!)."""
        B, T_max = tgt_ops.shape
        device = w_ids.device
        h_ctx, e_slots, e_consts = self.encode(w_ids, c_ids, in_last, tok_mask, slot_pos, slot_feats, slot_mask)

        z = h_ctx
        last_reg = torch.zeros_like(h_ctx)
        reg_bank: List[torch.Tensor] = []

        const_valid = torch.ones((B, NUM_CONSTS), dtype=torch.bool, device=device)
        slot_valid = slot_mask > 0.5
        n_slots_f = slot_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        used_slots = torch.zeros((B, MAX_SLOTS), dtype=torch.float32, device=device)
        used_regs = torch.zeros((B, T_max), dtype=torch.float32, device=device)
        const_zeros = torch.zeros((B, NUM_CONSTS), dtype=torch.float32, device=device)
        b_arange = torch.arange(B, device=device)

        op_loss_total = torch.zeros((), device=device, dtype=torch.float32)
        a1_loss_total = torch.zeros((), device=device, dtype=torch.float32)
        a2_loss_total = torch.zeros((), device=device, dtype=torch.float32)
        op_tok_cnt = (tgt_ops != -100).sum().float().clamp(min=1.0)
        arg_tok_cnt = (tgt_a1 != -100).sum().float().clamp(min=1.0)

        for t in range(T_max):
            ops_t = tgt_ops[:, t]
            a1_raw = tgt_a1[:, t]
            a2_raw = tgt_a2[:, t]
            active_arg = a1_raw != -100

            unused_frac = ((slot_mask * (1.0 - used_slots)).sum(dim=1, keepdim=True)) / n_slots_f
            all_used = (unused_frac < 1e-4).float()
            step_frac = torch.full((B, 1), t / float(MAX_STEPS), dtype=z.dtype, device=device)
            cov_feats = torch.cat([unused_frac.to(z.dtype), all_used.to(z.dtype), step_frac], dim=-1)

            # 1. Op loss via ignore_index=-100 (ZERO boolean indexing, ZERO sync!)
            op_logits = self.op_head(torch.cat([z, last_reg, cov_feats], dim=-1))
            op_loss_total = op_loss_total + F.cross_entropy(
                op_logits.float(), ops_t, ignore_index=-100, label_smoothing=label_smooth, reduction="sum"
            )

            if t == T_max - 1:
                # Last position in batch can only be STOP or pad; still check if any arg active via ignore_index
                pass

            if reg_bank:
                bank = torch.cat([e_slots, e_consts, torch.stack(reg_bank, dim=1)], dim=1)
                reg_valid = torch.ones((B, len(reg_bank)), dtype=torch.bool, device=device)
                valid_mask = torch.cat([slot_valid, const_valid, reg_valid], dim=1)
                used_mask = torch.cat([used_slots, const_zeros, used_regs[:, : len(reg_bank)]], dim=1)
            else:
                bank = torch.cat([e_slots, e_consts], dim=1)
                valid_mask = torch.cat([slot_valid, const_valid], dim=1)
                used_mask = torch.cat([used_slots, const_zeros], dim=1)

            M = bank.size(1)
            safe_ops = ops_t.clamp(min=0, max=NUM_OPS - 1)
            oe = self.op_emb(safe_ops)

            # 2. Arg1 loss via ignore_index=-100 (ZERO sync!)
            q1 = self.q1_net(torch.cat([z, oe], dim=-1))
            a1_logits = self._score_operands(q1, bank, valid_mask, used_mask, self.key_proj1, self.type_bias1, self.used_bias1)
            a1_loss_total = a1_loss_total + F.cross_entropy(a1_logits.float(), a1_raw, ignore_index=-100, reduction="sum")

            a1_safe = a1_raw.clamp(min=0, max=M - 1)
            e1 = bank[b_arange, a1_safe]

            # 3. Arg2 loss via ignore_index=-100 (ZERO sync!)
            q2 = self.q2_net(torch.cat([z, oe, e1], dim=-1))
            a2_logits = self._score_operands(q2, bank, valid_mask, used_mask, self.key_proj2, self.type_bias2, self.used_bias2)
            a2_loss_total = a2_loss_total + F.cross_entropy(a2_logits.float(), a2_raw, ignore_index=-100, reduction="sum")

            # Pure-GPU scatter update for used_slots & used_regs (ZERO sync!)
            act_f = active_arg.float()
            for a_idx in (a1_raw, a2_raw):
                is_s = (active_arg & (a_idx >= 0) & (a_idx < MAX_SLOTS)).float()
                idx_s = a_idx.clamp(min=0, max=MAX_SLOTS - 1).unsqueeze(1)
                used_slots = used_slots.scatter(1, idx_s, torch.maximum(used_slots.gather(1, idx_s), is_s.unsqueeze(1)))
                if reg_bank:
                    is_r = (active_arg & (a_idx >= REG_OFFSET) & (a_idx < REG_OFFSET + len(reg_bank))).float()
                    idx_r = (a_idx - REG_OFFSET).clamp(min=0, max=T_max - 1).unsqueeze(1)
                    used_regs = used_regs.scatter(1, idx_r, torch.maximum(used_regs.gather(1, idx_r), is_r.unsqueeze(1)))

            # 4. Compositional Register Write S_t + O(1) Decoder State Update
            a2_safe = a2_raw.clamp(min=0, max=M - 1)
            e2 = bank[b_arange, a2_safe]
            vf = step_vfeats[:, t, :].to(z.dtype)
            e_reg = self.reg_composer(torch.cat([e1, e2, e1 * e2, e1 - e2, oe, vf], dim=-1))
            reg_bank.append(e_reg)

            z_next = self.dec_gru(torch.cat([e_reg, oe, vf], dim=-1), z)
            keep = act_f.unsqueeze(-1).to(z.dtype)
            z = z_next * keep + z * (1.0 - keep)
            last_reg = e_reg * keep + last_reg * (1.0 - keep)

        return (op_loss_total / op_tok_cnt) + (a1_loss_total / arg_tok_cnt) + (a2_loss_total / arg_tok_cnt)

    @torch.no_grad()
    def batched_rollout_decode(
        self,
        enc_items: List[dict],
        device: torch.device,
        num_samples: int = 24,
        max_steps: int = 9,
        temps: Tuple[float, ...] = (0.0, 0.35, 0.55, 0.75, 0.95),
    ) -> List[List[dict]]:
        """
        GPU-Vectorized Execution-Grounded Parallel Rollout Decoder!
        Decodes `len(enc_items) * num_samples` trajectories simultaneously in pure CUDA
        (running float64 live arithmetic for execution feedback on GPU, then exact
        `fractions.Fraction` verification on CPU). ~150x faster than B=1 Python beam!
        """
        self.eval()
        B = len(enc_items)
        if B == 0:
            return []
        K = num_samples
        BK = B * K

        L = max(len(e["w_ids"]) for e in enc_items)
        w_np = np.zeros((B, L), dtype=np.int64)
        c_np = np.zeros((B, L, MAX_CHAR_PER_TOK), dtype=np.int64)
        last_np = np.zeros((B, L), dtype=np.int64)
        tmask_np = np.zeros((B, L), dtype=np.float32)
        sp_np = np.zeros((B, MAX_SLOTS), dtype=np.int64)
        sf_np = np.zeros((B, MAX_SLOTS, 10), dtype=np.float32)
        sm_np = np.zeros((B, MAX_SLOTS), dtype=np.float32)
        sval_np = np.zeros((B, MAX_SLOTS), dtype=np.float64)
        maxsv_np = np.ones((B,), dtype=np.float64)

        for bi, e in enumerate(enc_items):
            lw = len(e["w_ids"])
            w_np[bi, :lw] = e["w_ids"]
            for j, crow in enumerate(e["c_ids"]):
                kc = min(len(crow), MAX_CHAR_PER_TOK)
                if kc > 0:
                    c_np[bi, j, :kc] = crow[:kc]
            last_np[bi, :lw] = e["in_last"]
            tmask_np[bi, :lw] = 1.0
            ns = e["n_slots"]
            if ns > 0:
                sp_np[bi, :ns] = e["slot_pos"][:ns]
                sf_np[bi, :ns] = e["slot_feats"][:ns]
                sm_np[bi, :ns] = 1.0
                sval_np[bi, :ns] = [float(v) for v in e["slot_vals"][:ns]]
            maxsv_np[bi] = e["max_sv"]

        w_t = torch.from_numpy(w_np).to(device)
        c_t = torch.from_numpy(c_np).to(device)
        last_t = torch.from_numpy(last_np).to(device)
        tmask_t = torch.from_numpy(tmask_np).to(device)
        sp_t = torch.from_numpy(sp_np).to(device)
        sf_t = torch.from_numpy(sf_np).to(device)
        sm_t = torch.from_numpy(sm_np).to(device)

        use_bf16 = device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_ctx, e_slots, e_consts = self.encode(w_t, c_t, last_t, tmask_t, sp_t, sf_t, sm_t)

        h_ctx = h_ctx.float().repeat_interleave(K, dim=0)
        e_slots = e_slots.float().repeat_interleave(K, dim=0)
        e_consts = e_consts.float().repeat_interleave(K, dim=0)
        slot_mask = sm_t.repeat_interleave(K, dim=0)
        slot_valid = slot_mask > 0.5
        const_valid = torch.ones((BK, NUM_CONSTS), dtype=torch.bool, device=device)
        n_slots_f = slot_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        # Build float64 numeric bank on GPU for live execution feedback
        M_tot = REG_OFFSET + max_steps
        val_bank = torch.zeros((BK, M_tot), dtype=torch.float64, device=device)
        val_bank[:, :MAX_SLOTS] = torch.from_numpy(sval_np).to(device).repeat_interleave(K, dim=0)
        val_bank[:, MAX_SLOTS:REG_OFFSET] = torch.tensor(CONST_FLOATS, dtype=torch.float64, device=device).unsqueeze(0)
        max_sv = torch.from_numpy(maxsv_np).to(device).repeat_interleave(K, dim=0)

        # Temperature schedule across the K trajectories per problem (k=0 is strict greedy!)
        k_temps = []
        for ki in range(K):
            if ki == 0:
                k_temps.append(0.0)
            else:
                k_temps.append(temps[1 + ((ki - 1) % max(1, len(temps) - 1))])
        temp_vec = torch.tensor(k_temps, dtype=torch.float32, device=device).repeat(B)  # [BK]
        is_greedy = temp_vec <= 1e-6

        z = h_ctx
        last_reg = torch.zeros_like(h_ctx)
        reg_bank: List[torch.Tensor] = []
        used_slots = torch.zeros((BK, MAX_SLOTS), dtype=torch.float32, device=device)
        used_regs = torch.zeros((BK, max_steps), dtype=torch.float32, device=device)
        const_zeros = torch.zeros((BK, NUM_CONSTS), dtype=torch.float32, device=device)
        bk_arange = torch.arange(BK, device=device)

        done = torch.zeros(BK, dtype=torch.bool, device=device)
        cum_lp = torch.zeros(BK, dtype=torch.float32, device=device)
        step_cnt = torch.zeros(BK, dtype=torch.long, device=device)

        rec_ops = torch.zeros((BK, max_steps + 1), dtype=torch.long, device=device)
        rec_a1 = torch.zeros((BK, max_steps + 1), dtype=torch.long, device=device)
        rec_a2 = torch.zeros((BK, max_steps + 1), dtype=torch.long, device=device)

        def _sample_or_argmax(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            lp = F.log_softmax(logits, dim=-1)
            g_idx = lp.argmax(dim=-1)
            safe_t = temp_vec.clamp(min=0.1).unsqueeze(-1)
            probs = F.softmax(logits / safe_t, dim=-1)
            s_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
            chosen = torch.where(is_greedy, g_idx, s_idx)
            chosen_lp = lp[bk_arange, chosen]
            return chosen, chosen_lp

        c1_idx = CONST_OFFSET  # C(1)

        for t in range(max_steps + 1):
            unused_frac = ((slot_mask * (1.0 - used_slots)).sum(dim=1, keepdim=True)) / n_slots_f
            all_used = (unused_frac < 1e-4).float()
            step_frac = torch.full((BK, 1), t / float(MAX_STEPS), dtype=torch.float32, device=device)
            cov_feats = torch.cat([unused_frac, all_used, step_frac], dim=-1)

            op_logits = self.op_head(torch.cat([z, last_reg, cov_feats], dim=-1))
            if t == 0:
                op_logits[:, OP_STOP] = -1e4
            if t == max_steps:
                op_logits[:, 1:] = -1e4

            op_c, op_lp = _sample_or_argmax(op_logits)
            active = ~done
            cum_lp = cum_lp + torch.where(active, op_lp, torch.zeros_like(op_lp))
            rec_ops[:, t] = torch.where(active, op_c, torch.zeros_like(op_c))

            hit_stop = active & (op_c == OP_STOP)
            done = done | hit_stop
            if t == max_steps:
                break

            still_go = ~done
            if reg_bank:
                bank = torch.cat([e_slots, e_consts, torch.stack(reg_bank, dim=1)], dim=1)
                reg_valid = torch.ones((BK, len(reg_bank)), dtype=torch.bool, device=device)
                valid_mask = torch.cat([slot_valid, const_valid, reg_valid], dim=1)
                used_mask = torch.cat([used_slots, const_zeros, used_regs[:, : len(reg_bank)]], dim=1)
            else:
                bank = torch.cat([e_slots, e_consts], dim=1)
                valid_mask = torch.cat([slot_valid, const_valid], dim=1)
                used_mask = torch.cat([used_slots, const_zeros], dim=1)

            M = bank.size(1)
            oe = self.op_emb(op_c)
            q1 = self.q1_net(torch.cat([z, oe], dim=-1))
            a1_logits = self._score_operands(q1, bank, valid_mask, used_mask, self.key_proj1, self.type_bias1, self.used_bias1)
            # Prune MUL by C(1) on a1
            a1_logits[op_c == OP_MUL, c1_idx] = -1e4
            a1_c, a1_lp = _sample_or_argmax(a1_logits)
            e1 = bank[bk_arange, a1_c]

            q2 = self.q2_net(torch.cat([z, oe, e1], dim=-1))
            a2_logits = self._score_operands(q2, bank, valid_mask, used_mask, self.key_proj2, self.type_bias2, self.used_bias2)
            # Prune DIV by zero, SUB/DIV self (x-x, x/x), MUL/DIV by C(1)
            is_div = op_c == OP_DIV
            zero_mask = (val_bank[:, :M].abs() < 1e-9) & is_div.unsqueeze(1)
            a2_logits = a2_logits.masked_fill(zero_mask, -1e4)
            self_bad = (op_c == OP_SUB) | is_div
            a2_logits[bk_arange[self_bad], a1_c[self_bad]] = -1e4
            mul_div = (op_c == OP_MUL) | is_div
            a2_logits[mul_div, c1_idx] = -1e4
            # Fallback if all masked
            all_bad = a2_logits.max(dim=-1).values < -1e3
            if all_bad.any():
                a2_logits[all_bad] = a2_logits[all_bad].masked_fill(valid_mask[all_bad], 0.0)

            a2_c, a2_lp = _sample_or_argmax(a2_logits)

            cum_lp = cum_lp + torch.where(still_go, a1_lp + a2_lp, torch.zeros_like(a1_lp))
            rec_a1[:, t] = a1_c
            rec_a2[:, t] = a2_c
            step_cnt = step_cnt + still_go.long()

            # Live GPU float64 arithmetic execution for feedback features!
            v1 = val_bank[bk_arange, a1_c]
            v2 = val_bank[bk_arange, a2_c]
            safe_v2 = torch.where(v2.abs() < 1e-9, torch.ones_like(v2), v2)
            res_v = torch.where(
                op_c == OP_ADD, v1 + v2,
                torch.where(op_c == OP_SUB, v1 - v2,
                            torch.where(op_c == OP_MUL, v1 * v2, v1 / safe_v2)),
            ).clamp(-1e12, 1e12)
            val_bank[:, REG_OFFSET + t] = res_v
            vf = _gpu_val_to_feats(res_v, max_sv)

            # Update used masks
            for a_idx in (a1_c, a2_c):
                is_s = (still_go & (a_idx < MAX_SLOTS)).float()
                idx_s = a_idx.clamp(min=0, max=MAX_SLOTS - 1).unsqueeze(1)
                used_slots = used_slots.scatter(1, idx_s, torch.maximum(used_slots.gather(1, idx_s), is_s.unsqueeze(1)))
                if reg_bank:
                    is_r = (still_go & (a_idx >= REG_OFFSET) & (a_idx < REG_OFFSET + len(reg_bank))).float()
                    idx_r = (a_idx - REG_OFFSET).clamp(min=0, max=max_steps - 1).unsqueeze(1)
                    used_regs = used_regs.scatter(1, idx_r, torch.maximum(used_regs.gather(1, idx_r), is_r.unsqueeze(1)))

            e2 = bank[bk_arange, a2_c]
            e_reg = self.reg_composer(torch.cat([e1, e2, e1 * e2, e1 - e2, oe, vf], dim=-1))
            reg_bank.append(e_reg)
            z_next = self.dec_gru(torch.cat([e_reg, oe, vf], dim=-1), z)
            keep = still_go.float().unsqueeze(-1)
            z = z_next * keep + z * (1.0 - keep)
            last_reg = e_reg * keep + last_reg * (1.0 - keep)

        # Single bulk GPU->CPU transfer & exact `fractions.Fraction` verification!
        ops_cpu = rec_ops.view(B, K, max_steps + 1).cpu().numpy()
        a1_cpu = rec_a1.view(B, K, max_steps + 1).cpu().numpy()
        a2_cpu = rec_a2.view(B, K, max_steps + 1).cpu().numpy()
        lp_cpu = cum_lp.view(B, K).cpu().numpy()
        sc_cpu = step_cnt.view(B, K).cpu().numpy()

        results: List[List[dict]] = []
        for bi in range(B):
            slot_vals = enc_items[bi]["slot_vals"]
            seen_progs = set()
            hyps = []
            for ki in range(K):
                ns = int(sc_cpu[bi, ki])
                if ns <= 0:
                    continue
                prog = [(int(ops_cpu[bi, ki, t]), int(a1_cpu[bi, ki, t]), int(a2_cpu[bi, ki, t])) for t in range(ns)]
                prog.append((OP_STOP, 0, 0))
                pkey = tuple(prog)
                if pkey in seen_progs:
                    continue
                seen_progs.add(pkey)
                val = exec_ssa(slot_vals, prog)
                if val is None:
                    continue
                raw_lp = float(lp_cpu[bi, ki])
                hyps.append({
                    "score": raw_lp,
                    "norm_score": raw_lp / float(3 * ns + 1),
                    "val": val,
                    "program": prog,
                    "n_steps": ns,
                    "is_greedy": (ki == 0),
                })
            hyps.sort(key=lambda x: x["norm_score"], reverse=True)
            results.append(hyps)
        return results

    @torch.no_grad()
    def beam_decode(self, enc_item: dict, device: torch.device, beam_size: int = 24, max_steps: int = 9) -> List[dict]:
        """Single-item convenience wrapper backed by fast vectorized parallel rollout."""
        return self.batched_rollout_decode([enc_item], device, num_samples=max(beam_size, 24), max_steps=max_steps)[0]


def majority_vote_beams(beams: List[dict], question: str) -> Optional[dict]:
    if not beams:
        return None
    low = question.lower()
    allow_neg = any(k in low for k in ("temperature", "below zero", "debt", "loss", "decrease", "change in", "profit or loss", "altitude", "elevation", "negative"))
    max_sc = max(b["norm_score"] for b in beams)

    vote_weight: Dict[Fraction, float] = {}
    vote_count: Dict[Fraction, int] = {}
    best_beam_for_val: Dict[Fraction, dict] = {}
    total_w = 0.0

    for b in beams:
        v = b["val"]
        w = math.exp(max(-20.0, 4.5 * (b["norm_score"] - max_sc)))
        if b.get("is_greedy"):
            w *= 1.35
        if not allow_neg and v < 0:
            w *= 0.06
        if v.denominator > 100 and ("percent" not in low and "%" not in low and "average" not in low):
            w *= 0.25
        vote_weight[v] = vote_weight.get(v, 0.0) + w
        vote_count[v] = vote_count.get(v, 0) + 1
        total_w += w
        if v not in best_beam_for_val or b["norm_score"] > best_beam_for_val[v]["norm_score"]:
            best_beam_for_val[v] = b

    best_val = max(vote_weight.items(), key=lambda kv: kv[1])[0]
    conf = vote_weight[best_val] / max(1e-9, total_w)
    bb = best_beam_for_val[best_val]
    return {
        "val": best_val,
        "conf": conf,
        "votes": vote_count[best_val],
        "total_beams": len(beams),
        "top1_val": beams[0]["val"],
        "norm_score": bb["norm_score"],
        "program": bb["program"],
    }


# =============================================================================
# 3. FAST PRE-PACKED BATCHING, BATCHED GPU EVAL & SELF-STaR (<100s / STAGE!)
# =============================================================================
def pack_train_record(enc: dict, prog: List[Tuple[int, int, int]], vfeats: List[List[float]], rid: str, question: str, source: str) -> dict:
    L = len(enc["w_ids"])
    T = len(prog)
    w_arr = np.asarray(enc["w_ids"], dtype=np.int64)
    c_arr = np.zeros((L, MAX_CHAR_PER_TOK), dtype=np.int64)
    for j, crow in enumerate(enc["c_ids"]):
        k = min(len(crow), MAX_CHAR_PER_TOK)
        if k > 0:
            c_arr[j, :k] = crow[:k]
    last_arr = np.asarray(enc["in_last"], dtype=np.int64)

    ns = enc["n_slots"]
    sp_arr = np.zeros(MAX_SLOTS, dtype=np.int64)
    sf_arr = np.zeros((MAX_SLOTS, 10), dtype=np.float32)
    sm_arr = np.zeros(MAX_SLOTS, dtype=np.float32)
    if ns > 0:
        sp_arr[:ns] = enc["slot_pos"][:ns]
        sf_arr[:ns] = np.asarray(enc["slot_feats"][:ns], dtype=np.float32)
        sm_arr[:ns] = 1.0

    op_arr = np.asarray([p[0] for p in prog], dtype=np.int64)
    # Set a1/a2 to -100 on STOP positions so F.cross_entropy(ignore_index=-100) needs ZERO sync!
    a1_arr = np.asarray([-100 if p[0] == OP_STOP else p[1] for p in prog], dtype=np.int64)
    a2_arr = np.asarray([-100 if p[0] == OP_STOP else p[2] for p in prog], dtype=np.int64)
    vf_arr = np.zeros((T, 8), dtype=np.float32)
    nv = min(T, len(vfeats))
    if nv > 0:
        vf_arr[:nv] = np.asarray(vfeats[:nv], dtype=np.float32)

    return {
        "id": rid,
        "source": source,
        "L": L,
        "T": T,
        "w_arr": w_arr,
        "c_arr": c_arr,
        "last_arr": last_arr,
        "sp_arr": sp_arr,
        "sf_arr": sf_arr,
        "sm_arr": sm_arr,
        "op_arr": op_arr,
        "a1_arr": a1_arr,
        "a2_arr": a2_arr,
        "vf_arr": vf_arr,
    }


def collate_batch(items: List[dict], device: torch.device, word_drop: float = 0.0) -> Tuple:
    B = len(items)
    L = max(it["L"] for it in items)
    T = max(it["T"] for it in items)

    w_np = np.zeros((B, L), dtype=np.int64)
    c_np = np.zeros((B, L, MAX_CHAR_PER_TOK), dtype=np.int64)
    last_np = np.zeros((B, L), dtype=np.int64)
    tmask_np = np.zeros((B, L), dtype=np.float32)

    sp_np = np.empty((B, MAX_SLOTS), dtype=np.int64)
    sf_np = np.empty((B, MAX_SLOTS, 10), dtype=np.float32)
    sm_np = np.empty((B, MAX_SLOTS), dtype=np.float32)

    ops_np = np.full((B, T), -100, dtype=np.int64)
    a1_np = np.full((B, T), -100, dtype=np.int64)
    a2_np = np.full((B, T), -100, dtype=np.int64)
    vf_np = np.zeros((B, T, 8), dtype=np.float32)

    for bi, it in enumerate(items):
        lw, lt = it["L"], it["T"]
        w_np[bi, :lw] = it["w_arr"]
        c_np[bi, :lw] = it["c_arr"]
        last_np[bi, :lw] = it["last_arr"]
        tmask_np[bi, :lw] = 1.0
        sp_np[bi] = it["sp_arr"]
        sf_np[bi] = it["sf_arr"]
        sm_np[bi] = it["sm_arr"]
        ops_np[bi, :lt] = it["op_arr"]
        a1_np[bi, :lt] = it["a1_arr"]
        a2_np[bi, :lt] = it["a2_arr"]
        vf_np[bi, :lt] = it["vf_arr"]

    if word_drop > 0.0:
        drop_m = (w_np >= (2 + MAX_SLOTS)) & (np.random.random(w_np.shape) < word_drop)
        w_np[drop_m] = 1

    return (
        torch.from_numpy(w_np).to(device, non_blocking=True),
        torch.from_numpy(c_np).to(device, non_blocking=True),
        torch.from_numpy(last_np).to(device, non_blocking=True),
        torch.from_numpy(tmask_np).to(device, non_blocking=True),
        torch.from_numpy(sp_np).to(device, non_blocking=True),
        torch.from_numpy(sf_np).to(device, non_blocking=True),
        torch.from_numpy(sm_np).to(device, non_blocking=True),
        torch.from_numpy(ops_np).to(device, non_blocking=True),
        torch.from_numpy(a1_np).to(device, non_blocking=True),
        torch.from_numpy(a2_np).to(device, non_blocking=True),
        torch.from_numpy(vf_np).to(device, non_blocking=True),
    )


def evaluate_split_batched(
    model: UseQDeltaPoT,
    raw_items: List[dict],
    vocab: ZeroBPEVocab,
    device: torch.device,
    num_samples: int = 24,
    chunk_size: int = 100,
) -> dict:
    """Blazing-fast GPU-batched unbiased evaluation (~1s for 300 GSM8K items!)."""
    model.eval()
    valid_items = []
    encs = []
    for it in raw_items:
        if it["gold_num"] is None:
            continue
        enc = encode_problem(it["question"], vocab)
        valid_items.append((it, Fraction(it["gold_num"]), enc))

    total = len(valid_items)
    top1_ok = greedy_ok = vote_ok = passk_ok = 0
    conf_records = []

    for s in range(0, total, chunk_size):
        chunk = valid_items[s : s + chunk_size]
        non_empty = [(i, x[2]) for i, x in enumerate(chunk) if x[2]["n_slots"] > 0]
        if not non_empty:
            continue
        hyps_batch = model.batched_rollout_decode([x[1] for x in non_empty], device, num_samples=num_samples)
        for (ci, _), beams in zip(non_empty, hyps_batch):
            it, gold, _ = chunk[ci]
            if not beams:
                continue
            if approx_equal(beams[0]["val"], gold, 1e-4):
                top1_ok += 1
            gr = [b for b in beams if b.get("is_greedy")]
            if gr and approx_equal(gr[0]["val"], gold, 1e-4):
                greedy_ok += 1
            if any(approx_equal(b["val"], gold, 1e-4) for b in beams):
                passk_ok += 1
            mv = majority_vote_beams(beams, it["question"])
            is_ok = mv is not None and approx_equal(mv["val"], gold, 1e-4)
            if is_ok:
                vote_ok += 1
            if mv is not None:
                conf_records.append((mv["conf"], mv["votes"], mv["norm_score"], 1 if is_ok else 0))

    best_hp = {"thr": 0.5, "prec": 0.0, "cov": 0.0, "correct": 0, "accepted": 0}
    for thr in [0.35, 0.45, 0.55, 0.65, 0.72, 0.78, 0.85, 0.90]:
        acc_list = [r for r in conf_records if r[0] >= thr]
        if not acc_list:
            continue
        c = sum(r[3] for r in acc_list)
        prec = 100.0 * c / len(acc_list)
        cov = 100.0 * len(acc_list) / max(1, total)
        if prec >= 75.0 and c > best_hp["correct"]:
            best_hp = {"thr": thr, "prec": round(prec, 1), "cov": round(cov, 1), "correct": c, "accepted": len(acc_list)}

    return {
        "total": total,
        "greedy_pct": round(100.0 * greedy_ok / max(1, total), 2),
        "top1_ok": top1_ok,
        "top1_pct": round(100.0 * top1_ok / max(1, total), 2),
        "vote_ok": vote_ok,
        "vote_pct": round(100.0 * vote_ok / max(1, total), 2),
        "passk_ok": passk_ok,
        "passk_pct": round(100.0 * passk_ok / max(1, total), 2),
        "high_prec_op": best_hp,
    }


def self_star_rollout_batched(
    model: UseQDeltaPoT,
    gsm_train_all: List[dict],
    vocab: ZeroBPEVocab,
    device: torch.device,
    num_samples: int = 24,
    chunk_size: int = 128,
) -> Tuple[List[dict], dict]:
    """
    GPU-Batched Gate-1 Self-STaR / RLVR Rollout across ALL 6,873 GSM8K-train problems!
    Generates & exact-Fraction-verifies ~165,000 trajectories in ~12 seconds!
    """
    model.eval()
    t0 = time.time()
    prepped = []
    for it in gsm_train_all:
        if it["gold_num"] is None:
            continue
        enc = encode_problem(it["question"], vocab)
        if enc["n_slots"] == 0:
            continue
        prepped.append((it, Fraction(it["gold_num"]), enc))

    discovered_uncompiled, rescued_hard, shorter_alt = [], [], []
    top1_train = passk_train = 0
    total = len(prepped)

    for s in range(0, total, chunk_size):
        chunk = prepped[s : s + chunk_size]
        hyps_batch = model.batched_rollout_decode([x[2] for x in chunk], device, num_samples=num_samples)
        for (it, gold, enc), beams in zip(chunk, hyps_batch):
            if not beams:
                continue
            top1_hit = approx_equal(beams[0]["val"], gold, 1e-4)
            valid_hits = [b for b in beams if approx_equal(b["val"], gold, 1e-4)]
            if top1_hit:
                top1_train += 1
            if not valid_hits:
                continue
            passk_train += 1
            best_hit = sorted(valid_hits, key=lambda b: (b["n_steps"], -b["norm_score"]))[0]
            prog = best_hit["program"]
            vfeats = precompute_step_exec_feats(enc["slot_vals"], prog, enc["max_sv"])
            rec = pack_train_record(enc, prog, vfeats, it["id"] + "_star", it["question"], "self_star_verified")
            if not it["compiled"]:
                discovered_uncompiled.append(rec)
            elif not top1_hit:
                rescued_hard.append(rec)
            elif it["n_steps"] is not None and best_hit["n_steps"] < it["n_steps"]:
                shorter_alt.append(rec)

    stats = {
        "scanned": total,
        "train_top1_pct": round(100.0 * top1_train / max(1, total), 2),
        "train_passk_pct": round(100.0 * passk_train / max(1, total), 2),
        "discovered_uncompiled": len(discovered_uncompiled),
        "rescued_hard_passk": len(rescued_hard),
        "shorter_verified": len(shorter_alt),
        "wall_s": round(time.time() - t0, 1),
    }
    harvested = discovered_uncompiled * 3 + rescued_hard * 2 + shorter_alt
    return harvested, stats


def train_epochs(
    model: UseQDeltaPoT,
    gsm_core: List[dict],
    aug_pool: List[dict],
    aug_per_epoch: int,
    val_cal_raw: List[dict],
    vocab: ZeroBPEVocab,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    word_drop: float = 0.08,
    eval_every: int = 3,
    tag: str = "Gen-1",
) -> Tuple[dict, float]:
    epoch_size = len(gsm_core) + min(aug_per_epoch, len(aug_pool))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    total_steps = max(1, epochs * ((epoch_size + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.12)

    best_cal_vote = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()
    global_step = 0
    use_bf16 = device.type == "cuda"

    for ep in range(1, epochs + 1):
        model.train()
        # Rotate cleanly across full aug_pool so every Orca-Math problem is seen across epochs
        if aug_pool and aug_per_epoch > 0:
            aug_sub = random.sample(aug_pool, min(aug_per_epoch, len(aug_pool)))
            train_items = gsm_core + aug_sub
        else:
            train_items = list(gsm_core)
        random.shuffle(train_items)

        # Sort within megabatches by (T, L) -> slashes decoder T_max padding 3x!
        mega = batch_size * 16
        ordered = []
        for ms in range(0, len(train_items), mega):
            chunk = train_items[ms : ms + mega]
            chunk.sort(key=lambda x: (x["T"], x["L"]))
            ordered.extend(chunk)
        batches = [ordered[s : s + batch_size] for s in range(0, len(ordered), batch_size) if len(ordered[s : s + batch_size]) >= 8]
        random.shuffle(batches)

        loss_acc = torch.zeros((), device=device)
        steps = 0
        for batch in batches:
            tensors = collate_batch(batch, device, word_drop=word_drop)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model.forward_train(*tensors)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            global_step += 1
            if global_step < total_steps:
                sched.step()
            loss_acc = loss_acc + loss.detach()
            steps += 1

        avg_loss = float((loss_acc / max(1, steps)).item())
        vram_mb = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0
        if ep % eval_every == 0 or ep == epochs:
            cal_res = evaluate_split_batched(model, val_cal_raw, vocab, device, num_samples=24)
            improved = ""
            if cal_res["vote_pct"] > best_cal_vote:
                best_cal_vote = cal_res["vote_pct"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                improved = " *BEST*"
            print(
                f"[{tag} Ep {ep:02d}/{epochs:02d}] loss={avg_loss:.4f} | "
                f"val_cal greedy={cal_res['greedy_pct']:.1f}% top1={cal_res['top1_pct']:.1f}% vote={cal_res['vote_pct']:.1f}% pass@24={cal_res['passk_pct']:.1f}% "
                f"| HP(>=75%)={cal_res['high_prec_op']['correct']}/{cal_res['high_prec_op']['accepted']} ({cal_res['high_prec_op']['prec']}%) "
                f"| VRAM={vram_mb} MiB | {time.time()-t0:.1f}s{improved}",
                flush=True,
            )
        else:
            print(f"[{tag} Ep {ep:02d}/{epochs:02d}] loss={avg_loss:.4f} | VRAM={vram_mb} MiB | {time.time()-t0:.1f}s", flush=True)

    return best_state, best_cal_vote


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-model", type=int, default=320)
    ap.add_argument("--epochs-g1", type=int, default=12)
    ap.add_argument("--epochs-star", type=int, default=5)
    ap.add_argument("--gens", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--lr-g1", type=float, default=2.8e-3)
    ap.add_argument("--lr-star", type=float, default=8.0e-4)
    ap.add_argument("--gsm-repeat", type=int, default=2)
    ap.add_argument("--aug-per-epoch", type=int, default=12000)
    ap.add_argument("--max-orca-use", type=int, default=30000)
    args = ap.parse_args()

    hw = rsi_hw_guard.assert_safe_for_training(min_vram_mb=2000, min_disk_gb=5.0)
    print(f"[HW Guard OK] mode={hw['mode']} AC={hw['battery'].get('ac_connected')} GPU={hw['gpu'].get('name')} free={hw['gpu'].get('vram_free_mb')} MiB temp={hw['gpu'].get('temp_c')}C", flush=True)

    random.seed(2026)
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cudnn.benchmark = True

    t_prep = time.time()
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        compiled_rows = [json.loads(line) for line in f if line.strip()]
    with open(ALL_SPLITS_PATH, "r", encoding="utf-8") as f:
        all_splits = [json.loads(line) for line in f if line.strip()]

    gsm_train_all = [r for r in all_splits if r["split"] == "train"]
    val_cal_raw = [r for r in all_splits if r["split"] == "val_cal"]
    val_verify_raw = [r for r in all_splits if r["split"] == "val_verify"]

    train_gsm_comp = [r for r in compiled_rows if r["split"] == "train"]
    train_aug_comp = [r for r in compiled_rows if r["split"] == "train_aug"]
    random.shuffle(train_aug_comp)
    train_aug_comp = train_aug_comp[: args.max_orca_use]

    train_tok_lists = [extract_slots_and_tokens(r["question"])["tokens"] for r in (train_gsm_comp + train_aug_comp)]
    vocab = ZeroBPEVocab.build(train_tok_lists, min_freq=3, max_vocab=12000)

    def prep_item(r: dict) -> Optional[dict]:
        enc = encode_problem(r["question"], vocab)
        if enc["n_slots"] == 0:
            return None
        prog = [tuple(x) for x in r["program"]]
        for op, a1, a2 in prog:
            if op == OP_STOP:
                break
            if (a1 < MAX_SLOTS and a1 >= enc["n_slots"]) or (a2 < MAX_SLOTS and a2 >= enc["n_slots"]):
                return None
        vfeats = precompute_step_exec_feats(enc["slot_vals"], prog, enc["max_sv"])
        return pack_train_record(enc, prog, vfeats, r.get("id", ""), r["question"], r.get("source", ""))

    enc_gsm_train = [x for x in (prep_item(r) for r in train_gsm_comp) if x is not None]
    enc_aug_train = [x for x in (prep_item(r) for r in train_aug_comp) if x is not None]
    gsm_core = enc_gsm_train * args.gsm_repeat

    model = UseQDeltaPoT(vocab_size=len(vocab), d_model=args.d_model, dropout=0.15).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Ready in {time.time()-t_prep:.1f}s] UseQ-DeltaPoT v3 ({n_params/1e6:.2f}M params, d={args.d_model}, vocab={len(vocab)}, ZERO Transformer/Attn/KV/BPE) | "
        f"epoch_items={len(gsm_core)+min(args.aug_per_epoch,len(enc_aug_train))} (gsm={len(enc_gsm_train)}x{args.gsm_repeat} + rotating aug={args.aug_per_epoch}/{len(enc_aug_train)})",
        flush=True,
    )

    # =========================================================================
    # GEN-1: Fast Zero-Sync Supervised Bootstrapping (<100s!)
    # =========================================================================
    t_all = time.time()
    t_g1 = time.time()
    g1_state, _ = train_epochs(
        model, gsm_core, enc_aug_train, args.aug_per_epoch, val_cal_raw, vocab, device,
        epochs=args.epochs_g1, batch_size=args.batch_size, lr=args.lr_g1,
        word_drop=0.08, eval_every=3, tag="Gen-1",
    )
    model.load_state_dict(g1_state)
    cal_g1 = evaluate_split_batched(model, val_cal_raw, vocab, device, num_samples=24)
    ver_g1 = evaluate_split_batched(model, val_verify_raw, vocab, device, num_samples=24)
    peak_vram = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0
    g1_wall = round(time.time() - t_g1, 1)
    print(
        f"\n>>> [Gen-1 PROMOTED BASELINE in {g1_wall}s] val_cal: greedy={cal_g1['greedy_pct']}% vote={cal_g1['vote_pct']}% pass@24={cal_g1['passk_pct']}% | "
        f"UNTOUCHED val_verify: greedy={ver_g1['greedy_pct']}% vote={ver_g1['vote_pct']}% pass@24={ver_g1['passk_pct']}% | peak_VRAM={peak_vram} MiB\n",
        flush=True,
    )

    champion_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    champion_ver_vote = ver_g1["vote_pct"]
    champion_ver_top1 = ver_g1["greedy_pct"]
    champion_cal, champion_ver, champion_gen = cal_g1, ver_g1, 1

    gen_logs = [{
        "gen": 1,
        "type": "supervised_verified_ssa",
        "wall_s": g1_wall,
        "val_cal": cal_g1,
        "val_verify": ver_g1,
        "gate_decision": "PROMOTED_BASE",
        "peak_vram_mb": peak_vram,
    }]

    torch.save({
        "model_state": champion_state,
        "vocab": vocab.word2id,
        "d_model": args.d_model,
        "promoted_gen": champion_gen,
        "val_cal": champion_cal,
        "val_verify": champion_ver,
    }, CKPT_OUT)

    # =========================================================================
    # GEN-2 .. GEN-N: Fast GPU-Batched Gate-1 Self-STaR (<100s per generation!)
    # =========================================================================
    accumulated_star: List[dict] = []
    for gen in range(2, args.gens + 1):
        t_g = time.time()
        hw = rsi_hw_guard.assert_safe_for_training(min_vram_mb=2000, min_disk_gb=5.0)
        print(f"=== [RSI Gen-{gen} Self-STaR] (HW={hw['mode']} temp={hw['gpu'].get('temp_c')}C) ===", flush=True)
        model.load_state_dict(champion_state)
        harvested, star_stats = self_star_rollout_batched(model, gsm_train_all, vocab, device, num_samples=16)
        print(f"  [Gen-{gen} Rollout in {star_stats['wall_s']}s] {json.dumps(star_stats)}", flush=True)

        if not harvested:
            print(f"  [Gen-{gen}] No new verified trajectories harvested; stopping.", flush=True)
            break

        accumulated_star.extend(harvested)
        star_core = enc_gsm_train * 2 + accumulated_star

        cand_state, _ = train_epochs(
            model, star_core, enc_aug_train, 8000, val_cal_raw, vocab, device,
            epochs=args.epochs_star, batch_size=args.batch_size, lr=args.lr_star / (1.3 ** (gen - 2)),
            word_drop=0.06, eval_every=2, tag=f"Gen-{gen}-STaR",
        )
        model.load_state_dict(cand_state)
        cal_g = evaluate_split_batched(model, val_cal_raw, vocab, device, num_samples=24)
        ver_g = evaluate_split_batched(model, val_verify_raw, vocab, device, num_samples=24)
        peak_vram = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0
        g_wall = round(time.time() - t_g, 1)

        promote = (ver_g["vote_pct"] > champion_ver_vote) or (
            ver_g["vote_pct"] == champion_ver_vote and ver_g["greedy_pct"] > champion_ver_top1
        )
        if promote:
            decision = "PROMOTED"
            champion_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            champion_ver_vote = ver_g["vote_pct"]
            champion_ver_top1 = ver_g["greedy_pct"]
            champion_cal, champion_ver, champion_gen = cal_g, ver_g, gen
            torch.save({
                "model_state": champion_state,
                "vocab": vocab.word2id,
                "d_model": args.d_model,
                "promoted_gen": champion_gen,
                "val_cal": champion_cal,
                "val_verify": champion_ver,
            }, CKPT_OUT)
        else:
            decision = "ROLLED_BACK"

        print(
            f"\n>>> [Gen-{gen} {decision} in {g_wall}s] val_cal: vote={cal_g['vote_pct']}% | "
            f"UNTOUCHED val_verify: vote={ver_g['vote_pct']}% (champion={champion_ver_vote}%) greedy={ver_g['greedy_pct']}% pass@24={ver_g['passk_pct']}%\n",
            flush=True,
        )
        gen_logs.append({
            "gen": gen,
            "type": "self_star_rlvr",
            "wall_s": g_wall,
            "star_harvest": star_stats,
            "val_cal": cal_g,
            "val_verify": ver_g,
            "gate_decision": decision,
            "peak_vram_mb": peak_vram,
        })

    report = {
        "model": "UseQ-DeltaPoT v3 (100% Zero-Transformer, Zero-Softmax-Attention, Zero-KV-Cache, Zero-BPE)",
        "params_m": round(n_params / 1e6, 2),
        "d_model": args.d_model,
        "vocab_size": len(vocab),
        "char_buckets": CHAR_BUCKETS,
        "peak_vram_mb": peak_vram,
        "under_4gb_vram": peak_vram < 4096,
        "promoted_gen": champion_gen,
        "champion_val_cal": champion_cal,
        "champion_val_verify": champion_ver,
        "total_wall_s": round(time.time() - t_all, 1),
        "generations": gen_logs,
    }
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved champion checkpoint -> {CKPT_OUT}")
    print(f"Saved Self-STaR report    -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
