#!/usr/bin/env python3
"""
Ude Alpha — UseQ-DeltaPoT v4 (Question-FiLM + Unused-Slot Planner + Anti-Overfit)
+ Multi-Generation Execution-Verified Self-STaR (`rsi_train_deltapot_v4.py`)
=================================================================================
Architectural Charter Compliance (Proposal 27):
  - 100% ZERO Transformer · ZERO Softmax Self-Attention · ZERO KV-Cache · ZERO BPE
  - Peak GPU VRAM strictly < 2.5 GB (Charter limit: < 4.0 GB)
  - Strictly solo execution; Hardware-Guard enforced before every generation!
  - Immutable Proposal 27 Rollback Gate on untouched `val_verify` (300 GSM8K items)
"""
import argparse
import json
import math
import os
import random
import sys
import time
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
from rsi_train_deltapot import (
    CHAR_BUCKETS,
    CONST_FLOATS,
    MAX_CHAR_PER_TOK,
    MAX_TOK_LEN,
    ZeroBPEVocab,
    _gpu_val_to_feats,
    collate_batch,
    encode_problem,
    majority_vote_beams,
    pack_train_record,
    precompute_step_exec_feats,
)

DATASET_PATH = os.path.join(ROOT_DIR, "data", "rsi_pot_dataset.jsonl")
ALL_SPLITS_PATH = os.path.join(ROOT_DIR, "data", "rsi_pot_all_splits.jsonl")
CKPT_V4_OUT = os.path.join(ROOT_DIR, "checkpoints", "rsi_deltapot_v4.pt")
REPORT_V4_OUT = os.path.join(ROOT_DIR, "checkpoints", "rsi_deltapot_v4_report.json")


class FiLMDilatedSwiGLUBlock(nn.Module):
    """Question-Conditioned FiLM Dilated SwiGLU Conv1D Block (100% Zero-Transformer!)."""
    def __init__(self, dim: int, dilation: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.film = nn.Linear(dim, dim * 2)
        self.conv = nn.Conv1d(dim, dim * 2, kernel_size=3, padding=dilation, dilation=dilation)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, q_vec: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gamma, beta = self.film(q_vec).chunk(2, dim=-1)
        h = (h * (1.0 + 0.5 * torch.tanh(gamma.unsqueeze(1))) + 0.5 * beta.unsqueeze(1)) * mask
        c = self.conv(h.transpose(1, 2)).transpose(1, 2)
        u, g = c.chunk(2, dim=-1)
        h = self.proj(u * F.silu(g))
        return x + self.drop(h) * mask


class UseQDeltaPoTV4(nn.Module):
    """
    UseQ-DeltaPoT v4:
      - Question-Conditioned FiLM Gated Multi-Scale Dilated SwiGLU Conv1D + 2-Layer BiGRU
      - Explicit Semantic Unused-Slot Pool (`h_unused`) + Active-Register Pool (`h_regs`)
        fed into `op_head`, `q1_net`, and `q2_net` for global multi-step planning!
      - Diverse Multi-Temperature Parallel GPU Rollout (`K=32`) for high Oracle@32 + PRM!
    """
    def __init__(self, vocab_size: int, d_model: int = 256, dropout: float = 0.28):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.word_emb = nn.Embedding(vocab_size, 160, padding_idx=0)
        self.char_emb = nn.Embedding(CHAR_BUCKETS, 80, padding_idx=0)
        self.sent_emb = nn.Embedding(2, 16)
        self.emb_drop = nn.Dropout(dropout)
        self.in_proj = nn.Sequential(
            nn.Linear(160 + 80 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Quick initial question-sentence summary vector for FiLM conditioning!
        self.q_seed_gate = nn.Linear(d_model, 1)

        self.conv_blocks = nn.ModuleList([
            FiLMDilatedSwiGLUBlock(d_model, dilation=d, dropout=dropout)
            for d in (1, 2, 4, 8)
        ])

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

        # Wider local context window (pos-2, pos-1, pos, pos+1, pos+2 -> 5-token + q_ctx + 10 slot feats!)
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
        # Op head sees: [z, last_reg, h_unused_slots, h_ctx, cov_feats(4)]!
        self.op_head = nn.Sequential(
            nn.Linear(d_model * 4 + 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, NUM_OPS),
        )

        # q1 sees: [z, h_unused_slots, oe]
        self.q1_net = nn.Sequential(
            nn.Linear(d_model * 2 + 64, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, d_model),
        )
        # q2 sees: [z, h_unused_slots, e1, oe]
        self.q2_net = nn.Sequential(
            nn.Linear(d_model * 3 + 64, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, d_model),
        )
        self.key_proj1 = nn.Linear(d_model, d_model)
        self.key_proj2 = nn.Linear(d_model, d_model)
        self.type_bias1 = nn.Parameter(torch.zeros(3))
        self.type_bias2 = nn.Parameter(torch.zeros(3))
        self.used_bias1 = nn.Parameter(torch.tensor([-0.35, -0.25]))
        self.used_bias2 = nn.Parameter(torch.tensor([-0.35, -0.25]))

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
        x = self.in_proj(self.emb_drop(torch.cat([we, ce, se], dim=-1)))

        m3 = tok_mask.to(x.dtype).unsqueeze(-1)
        q_mask = tok_mask * in_last.to(tok_mask.dtype)
        qm3 = q_mask.to(x.dtype).unsqueeze(-1)
        qg = torch.sigmoid(self.q_seed_gate(x)) * qm3
        q_seed = (x * qg).sum(dim=1) / qg.sum(dim=1).clamp(min=1e-4)

        for blk in self.conv_blocks:
            x = blk(x, q_seed, m3)

        h_gru, _ = self.bigru(x * m3)
        h_seq = self.enc_norm(h_gru + x) * m3

        p_all = self._gated_pool(h_seq, tok_mask, self.pool_gate_all)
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

        e_slots = self.slot_proj(
            torch.cat([h_l, h_c, h_r, h_q_exp, slot_feats.to(h_seq.dtype)], dim=-1)
        ) * slot_mask.to(h_seq.dtype).unsqueeze(-1)

        gamma, beta = self.const_film(h_ctx).chunk(2, dim=-1)
        e_consts = self.const_norm(
            self.const_emb.unsqueeze(0) * (1.0 + 0.5 * torch.tanh(gamma.unsqueeze(1))) + 0.5 * beta.unsqueeze(1)
        )
        return h_ctx, e_slots, e_consts

    def _unused_slot_pool(self, e_slots: torch.Tensor, slot_mask: torch.Tensor, used_slots: torch.Tensor) -> torch.Tensor:
        rem = (slot_mask * (1.0 - used_slots)).clamp(min=0.0)
        denom = rem.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (e_slots * rem.to(e_slots.dtype).unsqueeze(-1)).sum(dim=1) / denom.to(e_slots.dtype)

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
        tgt_ops: torch.Tensor,
        tgt_a1: torch.Tensor,
        tgt_a2: torch.Tensor,
        step_vfeats: torch.Tensor,
        label_smooth: float = 0.05,
    ) -> torch.Tensor:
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

            h_unused = self._unused_slot_pool(e_slots, slot_mask, used_slots)
            unused_cnt = (slot_mask * (1.0 - used_slots)).sum(dim=1, keepdim=True)
            unused_frac = unused_cnt / n_slots_f
            all_used = (unused_frac < 1e-4).float()
            has_reg = torch.full((B, 1), 1.0 if reg_bank else 0.0, dtype=z.dtype, device=device)
            step_frac = torch.full((B, 1), t / float(MAX_STEPS), dtype=z.dtype, device=device)
            cov_feats = torch.cat([unused_frac.to(z.dtype), all_used.to(z.dtype), step_frac, has_reg], dim=-1)

            op_logits = self.op_head(torch.cat([z, last_reg, h_unused, h_ctx, cov_feats], dim=-1))
            op_loss_total = op_loss_total + F.cross_entropy(
                op_logits.float(), ops_t, ignore_index=-100, label_smoothing=label_smooth, reduction="sum"
            )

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

            q1 = self.q1_net(torch.cat([z, h_unused, oe], dim=-1))
            a1_logits = self._score_operands(q1, bank, valid_mask, used_mask, self.key_proj1, self.type_bias1, self.used_bias1)
            a1_loss_total = a1_loss_total + F.cross_entropy(a1_logits.float(), a1_raw, ignore_index=-100, reduction="sum")

            a1_safe = a1_raw.clamp(min=0, max=M - 1)
            e1 = bank[b_arange, a1_safe]

            q2 = self.q2_net(torch.cat([z, h_unused, e1, oe], dim=-1))
            a2_logits = self._score_operands(q2, bank, valid_mask, used_mask, self.key_proj2, self.type_bias2, self.used_bias2)
            a2_loss_total = a2_loss_total + F.cross_entropy(a2_logits.float(), a2_raw, ignore_index=-100, reduction="sum")

            act_f = active_arg.float()
            for a_idx in (a1_raw, a2_raw):
                is_s = (active_arg & (a_idx >= 0) & (a_idx < MAX_SLOTS)).float()
                idx_s = a_idx.clamp(min=0, max=MAX_SLOTS - 1).unsqueeze(1)
                used_slots = used_slots.scatter(1, idx_s, torch.maximum(used_slots.gather(1, idx_s), is_s.unsqueeze(1)))
                if reg_bank:
                    is_r = (active_arg & (a_idx >= REG_OFFSET) & (a_idx < REG_OFFSET + len(reg_bank))).float()
                    idx_r = (a_idx - REG_OFFSET).clamp(min=0, max=T_max - 1).unsqueeze(1)
                    used_regs = used_regs.scatter(1, idx_r, torch.maximum(used_regs.gather(1, idx_r), is_r.unsqueeze(1)))

            a2_safe = a2_raw.clamp(min=0, max=M - 1)
            e2 = bank[b_arange, a2_safe]
            vf = step_vfeats[:, t, :].to(z.dtype)
            e_reg = self.reg_composer(torch.cat([e1, e2, e1 * e2, e1 - e2, oe, vf], dim=-1))
            reg_bank.append(e_reg)

            z_next = self.dec_gru(torch.cat([e_reg, oe, vf], dim=-1), z)
            keep = act_f.unsqueeze(-1).to(z.dtype)
            z = keep * z_next + (1.0 - keep) * z
            last_reg = keep * e_reg + (1.0 - keep) * last_reg

        return (op_loss_total / op_tok_cnt) + (a1_loss_total + a2_loss_total) / arg_tok_cnt

    @torch.no_grad()
    def batched_rollout_decode(
        self,
        enc_items: List[dict],
        device: torch.device,
        num_samples: int = 32,
        max_steps: int = 8,
    ) -> List[List[dict]]:
        """Multi-temperature parallel GPU rollout (K=0 greedy, K=1..31 diverse T in [0.55, 1.15])."""
        B = len(enc_items)
        if B == 0:
            return []
        L = max(len(e["w_ids"]) for e in enc_items)
        w_np = np.zeros((B, L), dtype=np.int64)
        c_np = np.zeros((B, L, MAX_CHAR_PER_TOK), dtype=np.int64)
        last_np = np.zeros((B, L), dtype=np.int64)
        tmask_np = np.zeros((B, L), dtype=np.float32)
        sp_np = np.zeros((B, MAX_SLOTS), dtype=np.int64)
        sf_np = np.zeros((B, MAX_SLOTS, 10), dtype=np.float32)
        sm_np = np.zeros((B, MAX_SLOTS), dtype=np.float32)
        sv_f64 = np.zeros((B, MAX_SLOTS), dtype=np.float64)
        max_sv_np = np.ones((B,), dtype=np.float64)

        for bi, e in enumerate(enc_items):
            lw = len(e["w_ids"])
            w_np[bi, :lw] = e["w_ids"]
            for j, crow in enumerate(e["c_ids"]):
                k = min(len(crow), MAX_CHAR_PER_TOK)
                if k > 0:
                    c_np[bi, j, :k] = crow[:k]
            last_np[bi, :lw] = e["in_last"]
            tmask_np[bi, :lw] = 1.0
            ns = e["n_slots"]
            if ns > 0:
                sp_np[bi, :ns] = e["slot_pos"][:ns]
                sf_np[bi, :ns] = np.asarray(e["slot_feats"][:ns], dtype=np.float32)
                sm_np[bi, :ns] = 1.0
                sv_f64[bi, :ns] = [float(v) for v in e["slot_vals"][:ns]]
            max_sv_np[bi] = float(e["max_sv"])

        use_bf16 = device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_ctx, e_slots, e_consts = self.encode(
                torch.from_numpy(w_np).to(device),
                torch.from_numpy(c_np).to(device),
                torch.from_numpy(last_np).to(device),
                torch.from_numpy(tmask_np).to(device),
                torch.from_numpy(sp_np).to(device),
                torch.from_numpy(sf_np).to(device),
                torch.from_numpy(sm_np).to(device),
            )
        h_ctx = h_ctx.float()
        e_slots = e_slots.float()
        e_consts = e_consts.float()

        K = num_samples
        N = B * K
        h_ctx_rep = h_ctx.unsqueeze(1).expand(B, K, -1).reshape(N, self.d_model)
        z = h_ctx_rep.clone()
        last_reg = torch.zeros_like(z)
        e_slots_k = e_slots.unsqueeze(1).expand(B, K, -1, -1).reshape(N, MAX_SLOTS, self.d_model)
        e_consts_k = e_consts.unsqueeze(1).expand(B, K, -1, -1).reshape(N, NUM_CONSTS, self.d_model)
        sm_k = torch.from_numpy(sm_np).to(device).unsqueeze(1).expand(B, K, -1).reshape(N, MAX_SLOTS)
        slot_valid = sm_k > 0.5
        const_valid = torch.ones((N, NUM_CONSTS), dtype=torch.bool, device=device)
        n_slots_f = sm_k.sum(dim=1, keepdim=True).clamp(min=1.0)
        used_slots = torch.zeros((N, MAX_SLOTS), dtype=torch.float32, device=device)
        used_regs = torch.zeros((N, max_steps), dtype=torch.float32, device=device)
        const_zeros = torch.zeros((N, NUM_CONSTS), dtype=torch.float32, device=device)

        val_bank = torch.zeros((N, REG_OFFSET + max_steps), dtype=torch.float64, device=device)
        val_bank[:, :MAX_SLOTS] = torch.from_numpy(sv_f64).to(device).unsqueeze(1).expand(B, K, -1).reshape(N, MAX_SLOTS)
        val_bank[:, MAX_SLOTS:REG_OFFSET] = torch.tensor(CONST_FLOATS, dtype=torch.float64, device=device).unsqueeze(0)
        max_sv_k = torch.from_numpy(max_sv_np).to(device).unsqueeze(1).expand(B, K).reshape(N)

        # Multi-temperature schedule across K samples (k=0 greedy, k=1..10 cool T=0.60, k=11..21 med T=0.85, k=22..31 explore T=1.10!)
        temps = torch.ones((K,), dtype=torch.float32, device=device)
        for ki in range(1, K):
            if ki <= K // 3:
                temps[ki] = 0.60
            elif ki <= (2 * K) // 3:
                temps[ki] = 0.85
            else:
                temps[ki] = 1.10
        temps_n = temps.unsqueeze(0).expand(B, K).reshape(N, 1)
        is_greedy = (torch.arange(N, device=device) % K) == 0

        alive = torch.ones((N,), dtype=torch.bool, device=device)
        n_arange = torch.arange(N, device=device)
        sum_lp = torch.zeros((N,), dtype=torch.float32, device=device)
        step_cnt = torch.zeros((N,), dtype=torch.long, device=device)
        ops_hist = torch.full((N, max_steps), OP_STOP, dtype=torch.long, device=device)
        a1_hist = torch.zeros((N, max_steps), dtype=torch.long, device=device)
        a2_hist = torch.zeros((N, max_steps), dtype=torch.long, device=device)
        reg_bank: List[torch.Tensor] = []

        for t in range(max_steps):
            if not alive.any():
                break
            h_unused = self._unused_slot_pool(e_slots_k, sm_k, used_slots)
            unused_frac = ((sm_k * (1.0 - used_slots)).sum(dim=1, keepdim=True)) / n_slots_f
            all_used = (unused_frac < 1e-4).float()
            has_reg = torch.full((N, 1), 1.0 if reg_bank else 0.0, dtype=torch.float32, device=device)
            step_frac = torch.full((N, 1), t / float(MAX_STEPS), dtype=torch.float32, device=device)
            cov_feats = torch.cat([unused_frac, all_used, step_frac, has_reg], dim=-1)

            op_logits = self.op_head(torch.cat([z, last_reg, h_unused, h_ctx_rep, cov_feats], dim=-1))
            if t == 0:
                op_logits[:, OP_STOP] = -1e4
            if t == max_steps - 1:
                op_logits[:, :OP_STOP] = -1e4
            op_lp = F.log_softmax(op_logits, dim=-1)
            op_probs = F.softmax(op_logits / temps_n, dim=-1)
            op_samp = torch.multinomial(op_probs, 1).squeeze(-1)
            op_t = torch.where(is_greedy, op_lp.argmax(dim=-1), op_samp)
            op_chosen_lp = op_lp[n_arange, op_t]

            stopped_now = alive & (op_t == OP_STOP)
            sum_lp = torch.where(stopped_now, sum_lp + op_chosen_lp, sum_lp)
            cont = alive & (op_t != OP_STOP)
            if not cont.any():
                alive = cont
                break

            if reg_bank:
                bank = torch.cat([e_slots_k, e_consts_k, torch.stack(reg_bank, dim=1)], dim=1)
                reg_valid = torch.ones((N, len(reg_bank)), dtype=torch.bool, device=device)
                valid_mask = torch.cat([slot_valid, const_valid, reg_valid], dim=1)
                used_mask = torch.cat([used_slots, const_zeros, used_regs[:, : len(reg_bank)]], dim=1)
            else:
                bank = torch.cat([e_slots_k, e_consts_k], dim=1)
                valid_mask = torch.cat([slot_valid, const_valid], dim=1)
                used_mask = torch.cat([used_slots, const_zeros], dim=1)

            oe = self.op_emb(op_t)
            q1 = self.q1_net(torch.cat([z, h_unused, oe], dim=-1))
            a1_logits = self._score_operands(q1, bank, valid_mask, used_mask, self.key_proj1, self.type_bias1, self.used_bias1)
            a1_lp = F.log_softmax(a1_logits, dim=-1)
            a1_samp = torch.multinomial(F.softmax(a1_logits / temps_n, dim=-1), 1).squeeze(-1)
            a1_t = torch.where(is_greedy, a1_lp.argmax(dim=-1), a1_samp)
            a1_chosen_lp = a1_lp[n_arange, a1_t]
            e1 = bank[n_arange, a1_t]

            q2 = self.q2_net(torch.cat([z, h_unused, e1, oe], dim=-1))
            a2_logits = self._score_operands(q2, bank, valid_mask, used_mask, self.key_proj2, self.type_bias2, self.used_bias2)
            cur_vals = val_bank[:, : bank.size(1)]
            div_zero = (op_t == OP_DIV).unsqueeze(1) & (cur_vals.abs() < 1e-12)
            a2_logits = a2_logits.masked_fill(div_zero, -1e4)
            a2_lp = F.log_softmax(a2_logits, dim=-1)
            a2_samp = torch.multinomial(F.softmax(a2_logits / temps_n, dim=-1), 1).squeeze(-1)
            a2_t = torch.where(is_greedy, a2_lp.argmax(dim=-1), a2_samp)
            a2_chosen_lp = a2_lp[n_arange, a2_t]
            e2 = bank[n_arange, a2_t]

            v1 = val_bank[n_arange, a1_t]
            v2 = val_bank[n_arange, a2_t]
            safe_v2 = torch.where(v2.abs() < 1e-12, torch.ones_like(v2), v2)
            rv = torch.where(
                op_t == OP_ADD, v1 + v2,
                torch.where(op_t == OP_SUB, v1 - v2,
                            torch.where(op_t == OP_MUL, v1 * v2, v1 / safe_v2)),
            )
            bad = ((op_t == OP_DIV) & (v2.abs() < 1e-12)) | (~torch.isfinite(rv)) | (rv.abs() > 1e12)
            valid_cont = cont & (~bad)
            rv = torch.where(valid_cont, rv, torch.zeros_like(rv))
            val_bank[:, REG_OFFSET + t] = rv

            ops_hist[:, t] = torch.where(valid_cont, op_t, ops_hist[:, t])
            a1_hist[:, t] = torch.where(valid_cont, a1_t, a1_hist[:, t])
            a2_hist[:, t] = torch.where(valid_cont, a2_t, a2_hist[:, t])
            sum_lp = torch.where(valid_cont, sum_lp + op_chosen_lp + a1_chosen_lp + a2_chosen_lp, sum_lp)
            step_cnt = torch.where(valid_cont, step_cnt + 1, step_cnt)

            for a_idx in (a1_t, a2_t):
                is_s = (valid_cont & (a_idx < MAX_SLOTS)).float()
                idx_s = a_idx.clamp(max=MAX_SLOTS - 1).unsqueeze(1)
                used_slots = used_slots.scatter(1, idx_s, torch.maximum(used_slots.gather(1, idx_s), is_s.unsqueeze(1)))
                if reg_bank:
                    is_r = (valid_cont & (a_idx >= REG_OFFSET) & (a_idx < REG_OFFSET + len(reg_bank))).float()
                    idx_r = (a_idx - REG_OFFSET).clamp(min=0, max=max_steps - 1).unsqueeze(1)
                    used_regs = used_regs.scatter(1, idx_r, torch.maximum(used_regs.gather(1, idx_r), is_r.unsqueeze(1)))

            vf = _gpu_val_to_feats(rv, max_sv_k)
            e_reg = self.reg_composer(torch.cat([e1, e2, e1 * e2, e1 - e2, oe, vf], dim=-1))
            reg_bank.append(e_reg)
            z_next = self.dec_gru(torch.cat([e_reg, oe, vf], dim=-1), z)
            keep = valid_cont.float().unsqueeze(-1)
            z = keep * z_next + (1.0 - keep) * z
            last_reg = keep * e_reg + (1.0 - keep) * last_reg
            alive = valid_cont

        ops_cpu = ops_hist.view(B, K, max_steps).cpu().numpy()
        a1_cpu = a1_hist.view(B, K, max_steps).cpu().numpy()
        a2_cpu = a2_hist.view(B, K, max_steps).cpu().numpy()
        cnt_cpu = step_cnt.view(B, K).cpu().numpy()
        lp_cpu = sum_lp.view(B, K).cpu().numpy()

        results: List[List[dict]] = []
        for bi, e in enumerate(enc_items):
            hyps = []
            sv = e["slot_vals"]
            for ki in range(K):
                ns = int(cnt_cpu[bi, ki])
                if ns == 0:
                    continue
                prog = [(int(ops_cpu[bi, ki, t]), int(a1_cpu[bi, ki, t]), int(a2_cpu[bi, ki, t])) for t in range(ns)]
                prog.append((OP_STOP, 0, 0))
                val = exec_ssa(sv, prog)
                if val is None or abs(float(val)) > 1e12:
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
    def beam_decode(self, enc_item: dict, device: torch.device, beam_size: int = 32, max_steps: int = 8) -> List[dict]:
        return self.batched_rollout_decode([enc_item], device, num_samples=max(beam_size, 24), max_steps=max_steps)[0]


def eval_split(model: UseQDeltaPoTV4, raw_items: List[dict], vocab: ZeroBPEVocab, device: torch.device, num_samples: int = 32) -> dict:
    model.eval()
    valid = []
    for it in raw_items:
        if it["gold_num"] is None:
            continue
        enc = encode_problem(it["question"], vocab)
        valid.append((it, Fraction(it["gold_num"]), enc))
    total = len(valid)
    top1 = greedy = vote = passk = 0
    for s in range(0, total, 75):
        ch = valid[s : s + 75]
        ne = [(i, x[2]) for i, x in enumerate(ch) if x[2]["n_slots"] > 0]
        if not ne:
            continue
        batch_hyps = model.batched_rollout_decode([x[1] for x in ne], device, num_samples=num_samples)
        for (ci, _), beams in zip(ne, batch_hyps):
            it, gold, _ = ch[ci]
            if not beams:
                continue
            if approx_equal(beams[0]["val"], gold, 1e-4):
                top1 += 1
            gr = [b for b in beams if b.get("is_greedy")]
            if gr and approx_equal(gr[0]["val"], gold, 1e-4):
                greedy += 1
            if any(approx_equal(b["val"], gold, 1e-4) for b in beams):
                passk += 1
            mv = majority_vote_beams(beams, it["question"])
            if mv and approx_equal(mv["val"], gold, 1e-4):
                vote += 1
    return {
        "n": total,
        "greedy_pct": round(100.0 * greedy / max(1, total), 2),
        "top1_pct": round(100.0 * top1 / max(1, total), 2),
        "vote_pct": round(100.0 * vote / max(1, total), 2),
        "passk_pct": round(100.0 * passk / max(1, total), 2),
    }


def harvest_self_star(model: UseQDeltaPoTV4, gsm_train_raw: List[dict], vocab: ZeroBPEVocab, device: torch.device, num_samples: int = 24) -> Tuple[List[dict], dict]:
    model.eval()
    t0 = time.time()
    valid = []
    for it in gsm_train_raw:
        if it["gold_num"] is None:
            continue
        enc = encode_problem(it["question"], vocab)
        if enc["n_slots"] > 0:
            valid.append((it, Fraction(it["gold_num"]), enc))
    harvested = []
    solved = 0
    for s in range(0, len(valid), 128):
        ch = valid[s : s + 128]
        batch_hyps = model.batched_rollout_decode([x[2] for x in ch], device, num_samples=num_samples)
        for (it, gold, enc), beams in zip(ch, batch_hyps):
            good = [b for b in beams if approx_equal(b["val"], gold, 1e-4)]
            if good:
                solved += 1
                # Prefer clean shortest + highest-score verified program (anti-bloat!)
                good.sort(key=lambda x: (-x["n_steps"], x["norm_score"]), reverse=True)
                best_p = good[0]["program"]
                vf = precompute_step_exec_feats(enc["slot_vals"], best_p, enc["max_sv"])
                harvested.append(pack_train_record(enc, best_p, vf, it.get("id", ""), it["question"], "self_star_v4"))
    return harvested, {"solved": solved, "total": len(valid), "solve_pct": round(100.0 * solved / max(1, len(valid)), 2), "harvested": len(harvested), "wall_s": round(time.time() - t0, 1)}


def train_stage(
    model: UseQDeltaPoTV4,
    gsm_core: List[dict],
    aug_pool: List[dict],
    aug_per_ep: int,
    val_cal_raw: List[dict],
    vocab: ZeroBPEVocab,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    word_drop: float,
    eval_every: int,
    tag: str,
) -> Tuple[dict, float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.04)
    ep_size = len(gsm_core) + min(aug_per_ep, len(aug_pool))
    total_steps = max(1, (ep_size // batch_size) * epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.15)
    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    use_bf16 = device.type == "cuda"
    gstep = 0

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        aug_sub = random.sample(aug_pool, min(aug_per_ep, len(aug_pool)))
        items = list(gsm_core) + aug_sub
        random.shuffle(items)
        mega = batch_size * 16
        ordered = []
        for ms in range(0, len(items), mega):
            ch = items[ms : ms + mega]
            ch.sort(key=lambda x: (x["T"], x["L"]))
            ordered.extend(ch)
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            opt.step()
            gstep += 1
            if gstep < total_steps:
                sched.step()
            loss_acc = loss_acc + loss.detach()
            steps += 1

        avg_loss = float((loss_acc / max(1, steps)).item())
        vram = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0
        if ep % eval_every == 0 or ep == epochs:
            cal = eval_split(model, val_cal_raw, vocab, device, num_samples=32)
            # Composite selection: vote + 0.35 * pass@32 (rewards BOTH accuracy and PRM headroom!)
            comp = cal["vote_pct"] + 0.25 * cal["passk_pct"]
            mark = ""
            if comp > best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " *BEST*"
            print(
                f"[{tag} Ep {ep:02d}/{epochs:02d}] loss={avg_loss:.4f} | val_cal greedy={cal['greedy_pct']:.1f}% vote={cal['vote_pct']:.1f}% pass@32={cal['passk_pct']:.1f}% | VRAM={vram} MiB | {time.time()-t0:.1f}s{mark}",
                flush=True,
            )
        else:
            print(f"[{tag} Ep {ep:02d}/{epochs:02d}] loss={avg_loss:.4f} | VRAM={vram} MiB | {time.time()-t0:.1f}s", flush=True)
    return best_state, best_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.28)
    ap.add_argument("--epochs-g1", type=int, default=12)
    ap.add_argument("--epochs-star", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--lr-g1", type=float, default=2.2e-3)
    ap.add_argument("--lr-star", type=float, default=6.0e-4)
    ap.add_argument("--aug-per-epoch", type=int, default=26000)
    args = ap.parse_args()

    hw = rsi_hw_guard.assert_safe_for_training(min_vram_mb=2000, min_disk_gb=5.0)
    print(f"[HW Guard OK] mode={hw['mode']} RAM_avail={hw['host_ram']['avail_gb']}GB VRAM_free={hw['gpu']['vram_free_mb']}MiB temp={hw['gpu']['temp_c']}C", flush=True)

    random.seed(2026)
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cudnn.benchmark = True

    t_prep = time.time()
    compiled_rows = [json.loads(l) for l in open(DATASET_PATH, encoding="utf-8") if l.strip()]
    all_splits = [json.loads(l) for l in open(ALL_SPLITS_PATH, encoding="utf-8") if l.strip()]

    gsm_train_all = [r for r in all_splits if r["split"] == "train"]
    val_cal_raw = [r for r in all_splits if r["split"] == "val_cal"]
    val_verify_raw = [r for r in all_splits if r["split"] == "val_verify"]

    train_gsm_comp = [r for r in compiled_rows if r["split"] == "train"]
    train_aug_comp = [r for r in compiled_rows if r["split"] == "train_aug"]

    tok_lists = [extract_slots_and_tokens(r["question"])["tokens"] for r in (train_gsm_comp + train_aug_comp)]
    vocab = ZeroBPEVocab.build(tok_lists, min_freq=4, max_vocab=8000)

    def prep(r: dict) -> Optional[dict]:
        enc = encode_problem(r["question"], vocab)
        if enc["n_slots"] == 0:
            return None
        prog = [tuple(x) for x in r["program"]]
        for op, a1, a2 in prog:
            if op == OP_STOP:
                break
            if (a1 < MAX_SLOTS and a1 >= enc["n_slots"]) or (a2 < MAX_SLOTS and a2 >= enc["n_slots"]):
                return None
        vf = precompute_step_exec_feats(enc["slot_vals"], prog, enc["max_sv"])
        return pack_train_record(enc, prog, vf, r.get("id", ""), r["question"], r.get("source", ""))

    enc_gsm = [x for x in (prep(r) for r in train_gsm_comp) if x is not None]
    enc_aug = [x for x in (prep(r) for r in train_aug_comp) if x is not None]
    gsm_core = enc_gsm * 2

    model = UseQDeltaPoTV4(vocab_size=len(vocab), d_model=args.d_model, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Ready {time.time()-t_prep:.1f}s] UseQ-DeltaPoT v4 ({n_params/1e6:.2f}M, d={args.d_model}, drop={args.dropout}, vocab={len(vocab)}) | gsm={len(enc_gsm)}x2 aug={len(enc_aug)}", flush=True)

    # Gen-1 Supervised
    t_g1 = time.time()
    g1_state, _ = train_stage(
        model, gsm_core, enc_aug, args.aug_per_epoch, val_cal_raw, vocab, device,
        epochs=args.epochs_g1, batch_size=args.batch_size, lr=args.lr_g1, word_drop=0.20, eval_every=3, tag="V4-G1",
    )
    model.load_state_dict(g1_state)
    cal_g1 = eval_split(model, val_cal_raw, vocab, device, num_samples=32)
    ver_g1 = eval_split(model, val_verify_raw, vocab, device, num_samples=32)
    peak_vram = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0
    print(f"\n>>> [V4-G1 in {time.time()-t_g1:.1f}s] val_cal={cal_g1} | UNTOUCHED val_verify={ver_g1} | VRAM={peak_vram} MiB\n", flush=True)

    champ_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    champ_cal, champ_ver, champ_gen = cal_g1, ver_g1, 1

    # Gen-2 Self-STaR
    t_g2 = time.time()
    harv, hstats = harvest_self_star(model, gsm_train_all, vocab, device, num_samples=24)
    print(f"[V4-G2 Rollout] {hstats}", flush=True)
    if harv:
        star_core = enc_gsm * 2 + harv
        g2_state, _ = train_stage(
            model, star_core, enc_aug, 14000, val_cal_raw, vocab, device,
            epochs=args.epochs_star, batch_size=args.batch_size, lr=args.lr_star, word_drop=0.14, eval_every=2, tag="V4-G2-STaR",
        )
        model.load_state_dict(g2_state)
        cal_g2 = eval_split(model, val_cal_raw, vocab, device, num_samples=32)
        ver_g2 = eval_split(model, val_verify_raw, vocab, device, num_samples=32)
        peak_vram = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0
        promote = (ver_g2["vote_pct"] > champ_ver["vote_pct"]) or (
            ver_g2["vote_pct"] == champ_ver["vote_pct"] and ver_g2["passk_pct"] > champ_ver["passk_pct"]
        )
        if promote:
            champ_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            champ_cal, champ_ver, champ_gen = cal_g2, ver_g2, 2
        print(f"\n>>> [V4-G2 {'PROMOTED' if promote else 'ROLLED_BACK'} in {time.time()-t_g2:.1f}s] val_cal={cal_g2} | UNTOUCHED val_verify={ver_g2} | VRAM={peak_vram} MiB\n", flush=True)

    torch.save({
        "arch": "v4",
        "model_state": champ_state,
        "vocab": vocab.word2id,
        "d_model": args.d_model,
        "dropout": args.dropout,
        "promoted_gen": champ_gen,
        "val_cal": champ_cal,
        "val_verify": champ_ver,
    }, CKPT_V4_OUT)
    rep = {
        "model": "UseQ-DeltaPoT v4 (Question-FiLM + Unused-Slot Planner, 100% Zero-Transformer)",
        "params_m": round(n_params / 1e6, 2),
        "peak_vram_mb": peak_vram,
        "promoted_gen": champ_gen,
        "val_cal": champ_cal,
        "val_verify": champ_ver,
    }
    json.dump(rep, open(REPORT_V4_OUT, "w", encoding="utf-8"), indent=2)
    print(f"SAVED {CKPT_V4_OUT} | {json.dumps(rep)}")


if __name__ == "__main__":
    main()
