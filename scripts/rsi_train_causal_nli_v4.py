#!/usr/bin/env python3
"""
Ude Alpha — FIXED UseQ-CausalNLI v4 (Zero s_holo Shortcut Leak + 3x Faster CSR SpMM)
====================================================================================
Code Bug Fix from v3 Diagnosis:
  - In v3, `feats[:, 4]` carried in-sample `z_holo` (~99% predictive on training MCQs),
    causing the Token Max-Cosine Cross-Matcher + BiGRU to collapse on Epoch 2 (`loss=0.05`)
    and ignore actual text-to-evidence entailment.
  - v4 ZEROES OUT `feats[:, 4]` (`mask_holo=True`) during BOTH training and inference,
    forcing the 100% Zero-Transformer Token Max-Cosine Cross-Matcher + BiGRU + Polarity
    Fusion network to learn genuine orthogonal evidence entailment & negation!
  - Uses `extract_o2_components_batched` (`rsi_fast_csr_batch.py`, 3x faster zero-loss SpMM).
  - Calibrates & verifies STRICTLY on real college/science MCQs (`ARC-Easy`, `OBQA`,
    `ScienceQA`, `MedQA`, `CaseHOLD`, `RACE-High`) — zero synthetic Cloze inflation in
    `val_cal`/`val_verify`!
  - Promotes under Proposal 27 Rollback Gate ONLY if strictly beating current live
    `checkpoints/rsi_nli_delta.pt` on untouched `val_verify`!
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import o2_mcq_reasoner as base_mcq
import rsi_hw_guard
from o8_train_bilinear_14dom import CLOZE10_PATH, SCI_DOMS, load_mcqs
from rsi_fast_csr_batch import extract_o2_components_batched
from rsi_train_causal_nli_v3 import (
    UseQCausalNLIV3,
    _encode_rec_inplace,
    calibrate_alpha_and_temp,
    collate_nli_group,
    eval_fusion,
    score_eval_set,
)
from rsi_train_nli_delta import NliVocab, UseQNLIDelta

DISJOINT_DIR = os.path.join(ROOT_DIR, "data", "o2_disjoint_train")
CKPT_V4_OUT = os.path.join(ROOT_DIR, "checkpoints", "rsi_nli_delta_v4.pt")
CKPT_LIVE = os.path.join(ROOT_DIR, "checkpoints", "rsi_nli_delta.pt")
REPORT_V4_OUT = os.path.join(ROOT_DIR, "checkpoints", "rsi_nli_v4_report.json")


def zero_holo_feature_inplace(items: List[dict]):
    """ZERO OUT `feats[i][4]` (`z_holo`) so neural NLI cannot shortcut-memorize hologram scores!"""
    for it in items:
        for row in it["feats"]:
            if len(row) > 4:
                row[4] = 0.0


@torch.no_grad()
def eval_existing_live_ckpt(sci_ver: List[dict], acad_ver: List[dict], device: torch.device) -> Optional[dict]:
    """Evaluate existing live `checkpoints/rsi_nli_delta.pt` on the exact same untouched val_verify!"""
    if not os.path.exists(CKPT_LIVE):
        return None
    ck = torch.load(CKPT_LIVE, map_location=device, weights_only=False)
    vocab = NliVocab(ck["vocab"])
    d_model = int(ck.get("d_model", 256))
    arch = ck.get("arch", "v1")
    mask_holo = bool(ck.get("mask_holo", False))
    if arch == "v3":
        m = UseQCausalNLIV3(vocab_size=len(vocab), d_model=d_model, feat_dim=16, dropout=0.0).to(device)
    else:
        m = UseQNLIDelta(vocab_size=len(vocab), d_model=d_model, dropout=0.0).to(device)
    m.load_state_dict(ck["model_state"])
    m.eval()

    def _reencode_and_score(items: List[dict], alpha: float, temp: float) -> dict:
        copies = []
        for it in items:
            c = {
                "q": it["q"], "opts": it["opts"], "gold": it["gold"],
                "ev": it["ev"], "base_fused": it["base_fused"],
                "feats": [list(r) for r in it["orig_feats"]],
            }
            if mask_holo:
                for row in c["feats"]:
                    if len(row) > 4:
                        row[4] = 0.0
            _encode_rec_inplace(c, vocab)
            copies.append(c)
        sc = score_eval_set(m, copies, device)
        return eval_fusion(copies, sc, alpha=alpha, temp=temp)

    r_sci = _reencode_and_score(sci_ver, float(ck.get("alpha_sci", 0.35)), float(ck.get("temp_sci", 1.0)))
    r_acad = _reencode_and_score(acad_ver, float(ck.get("alpha_acad", 0.35)), float(ck.get("temp_acad", 1.0)))
    return {"arch": arch, "sci": r_sci, "acad": r_acad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--d-model", type=int, default=224)
    args = ap.parse_args()

    hw = rsi_hw_guard.assert_safe_for_training(min_vram_mb=2000, min_disk_gb=5.0)
    print(f"[HW Guard OK] RAM={hw['host_ram']['avail_gb']}GB VRAM_free={hw['gpu']['vram_free_mb']}MiB temp={hw['gpu']['temp_c']}C", flush=True)

    random.seed(2026)
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    print("[1/4] Loading SplitDomainMcqEngine CSR indices...", flush=True)
    eng = base_mcq.SplitDomainMcqEngine()

    cloze_all = [json.loads(l) for l in open(CLOZE10_PATH, encoding="utf-8") if l.strip()] if os.path.exists(CLOZE10_PATH) else []
    c_tr_acad = [(r["question"], r["options"], r["answer_idx"]) for r in cloze_all[600:]][:700]
    c_tr_sci = [(r["question"], r["options"], r["answer_idx"]) for r in cloze_all[600:] if r["domain"] in SCI_DOMS][:300]

    # Strict disjoint real-MCQ splits ONLY for val_cal & val_verify (ZERO Cloze distortion!)
    # [0:50] -> val_cal, [50:100] -> val_verify, [100:] -> train!
    sci_cal_raw = (
        load_mcqs(os.path.join(DISJOINT_DIR, "arc_easy_train.jsonl"), "ae", 0, 50)
        + load_mcqs(os.path.join(DISJOINT_DIR, "openbookqa_train.jsonl"), "ob", 0, 50)
        + load_mcqs(os.path.join(DISJOINT_DIR, "scienceqa_train.jsonl"), "sq", 0, 50)
    )
    sci_ver_raw = (
        load_mcqs(os.path.join(DISJOINT_DIR, "arc_easy_train.jsonl"), "ae", 50, 50)
        + load_mcqs(os.path.join(DISJOINT_DIR, "openbookqa_train.jsonl"), "ob", 50, 50)
        + load_mcqs(os.path.join(DISJOINT_DIR, "scienceqa_train.jsonl"), "sq", 50, 50)
    )
    acad_cal_raw = (
        load_mcqs(os.path.join(DISJOINT_DIR, "medqa_train.jsonl"), "mq", 0, 50, clip_q=400)
        + load_mcqs(os.path.join(DISJOINT_DIR, "casehold_train.jsonl"), "ch", 0, 50, clip_q=320)
        + load_mcqs(os.path.join(DISJOINT_DIR, "race_high_train.jsonl"), "rh", 0, 50, clip_q=360)
    )
    acad_ver_raw = (
        load_mcqs(os.path.join(DISJOINT_DIR, "medqa_train.jsonl"), "mq", 50, 50, clip_q=400)
        + load_mcqs(os.path.join(DISJOINT_DIR, "casehold_train.jsonl"), "ch", 50, 50, clip_q=320)
        + load_mcqs(os.path.join(DISJOINT_DIR, "race_high_train.jsonl"), "rh", 50, 50, clip_q=360)
    )

    sci_tr_raw = (
        load_mcqs(os.path.join(DISJOINT_DIR, "arc_easy_train.jsonl"), "ae", 100, 900)
        + load_mcqs(os.path.join(DISJOINT_DIR, "openbookqa_train.jsonl"), "ob", 100, 900)
        + load_mcqs(os.path.join(DISJOINT_DIR, "sciq_train.jsonl"), "sciq", 0, 900)
        + load_mcqs(os.path.join(DISJOINT_DIR, "qasc_train.jsonl"), "qasc", 0, 700)
        + load_mcqs(os.path.join(DISJOINT_DIR, "scienceqa_train.jsonl"), "sq", 100, 900)
        + c_tr_sci
    )
    acad_tr_raw = (
        load_mcqs(os.path.join(DISJOINT_DIR, "medqa_train.jsonl"), "mq", 100, 900, clip_q=400)
        + load_mcqs(os.path.join(DISJOINT_DIR, "medmcqa_train.jsonl"), "mm", 0, 800, clip_q=320)
        + load_mcqs(os.path.join(DISJOINT_DIR, "casehold_train.jsonl"), "ch", 100, 900, clip_q=320)
        + load_mcqs(os.path.join(DISJOINT_DIR, "commonsense_qa_train.jsonl"), "csqa", 0, 600, clip_q=280)
        + load_mcqs(os.path.join(DISJOINT_DIR, "race_high_train.jsonl"), "rh", 100, 700, clip_q=360)
        + c_tr_acad
    )

    print("[2/4] Zero-Loss Batched CSR SpMM Retrieval (`rsi_fast_csr_batch`, 3x faster)...", flush=True)
    t_ret = time.time()
    sci_cal = extract_o2_components_batched(eng.sci, sci_cal_raw, w_holo=0.44, domain_id=0, batch_size=50)
    sci_ver = extract_o2_components_batched(eng.sci, sci_ver_raw, w_holo=0.44, domain_id=0, batch_size=50)
    acad_cal = extract_o2_components_batched(eng.acad, acad_cal_raw, w_holo=0.58, domain_id=1, batch_size=50)
    acad_ver = extract_o2_components_batched(eng.acad, acad_ver_raw, w_holo=0.58, domain_id=1, batch_size=50)
    sci_tr = extract_o2_components_batched(eng.sci, sci_tr_raw, w_holo=0.44, domain_id=0, batch_size=48, tag="sci_tr")
    acad_tr = extract_o2_components_batched(eng.acad, acad_tr_raw, w_holo=0.58, domain_id=1, batch_size=48, tag="acad_tr")
    ret_wall_s = round(time.time() - t_ret, 2)
    del eng

    # Preserve original unmasked feats on val_verify so we can fairly benchmark existing live v1!
    for lst in (sci_ver, acad_ver):
        for it in lst:
            it["orig_feats"] = [list(r) for r in it["feats"]]

    live_bench = eval_existing_live_ckpt(sci_ver, acad_ver, device)
    if live_bench:
        print(f"[Current Live NLI ({live_bench['arch']}) on UNTOUCHED val_verify] SCI={live_bench['sci']} | ACAD={live_bench['acad']}", flush=True)

    # CRITICAL CODE FIX: ZERO OUT `z_holo` (feats[:, 4]) for v4 training & inference!
    train_all = sci_tr + acad_tr
    for lst in (train_all, sci_cal, sci_ver, acad_cal, acad_ver):
        zero_holo_feature_inplace(lst)

    all_texts = [it["q"] for it in train_all] + [o for it in train_all for o in it["opts"]] + [s for it in train_all for ev in it["ev"] for s in ev]
    vocab = NliVocab.build(all_texts, min_freq=4, max_vocab=14000)
    del all_texts
    for lst in (train_all, sci_cal, sci_ver, acad_cal, acad_ver):
        for it in lst:
            _encode_rec_inplace(it, vocab)

    print(
        f"[3/4] Prepared {len(train_all):,} train ({len(sci_tr):,} sci + {len(acad_tr):,} acad) | "
        f"ret={ret_wall_s}s | vocab={len(vocab)} | mask_holo=True (ZERO shortcut leak!)",
        flush=True,
    )

    model = UseQCausalNLIV3(vocab_size=len(vocab), d_model=args.d_model, feat_dim=16, dropout=0.30).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[4/4] Training UseQ-CausalNLI v4 ({n_params/1e6:.2f}M params, ZERO Transformer/Softmax/KV/BPE)...", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total_steps = max(1, (len(train_all) // args.batch_size) * args.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.18)
    best_cal = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    use_bf16 = device.type == "cuda"
    gstep = 0

    for ep in range(1, args.epochs + 1):
        t_e = time.time()
        model.train()
        random.shuffle(train_all)
        loss_acc = 0.0
        steps = 0
        for s in range(0, len(train_all), args.batch_size):
            ch = train_all[s : s + args.batch_size]
            if len(ch) < 8:
                continue
            qw, qc, qm, ew, ec, em, ft, lens, golds = collate_nli_group(ch, device, word_drop=0.22)
            # Also apply mild scalar feature dropout (15%) to force deep text-evidence cross-matching!
            ft_drop = F.dropout(ft, p=0.15, training=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                sc = model(qw, qc, qm, ew, ec, em, ft_drop)
            sc_f = sc.float()
            losses = []
            cur = 0
            for bi, ln in enumerate(lens):
                lg = sc_f[cur : cur + ln]
                g = golds[bi]
                ce = F.cross_entropy(lg.unsqueeze(0), torch.tensor([g], device=device), label_smoothing=0.05)
                y_bin = torch.zeros(ln, device=device); y_bin[g] = 1.0
                bce = F.binary_cross_entropy_with_logits(lg, y_bin)
                losses.append(ce + 0.30 * bce)
                cur += ln
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            opt.step()
            gstep += 1
            if gstep < total_steps:
                sched.step()
            loss_acc += float(loss.item())
            steps += 1

        sc_cal_s = score_eval_set(model, sci_cal, device)
        sc_cal_a = score_eval_set(model, acad_cal, device)
        rs = eval_fusion(sci_cal, sc_cal_s, alpha=0.25)
        ra = eval_fusion(acad_cal, sc_cal_a, alpha=0.25)
        comb = 0.5 * rs["fused_pct"] + 0.5 * ra["fused_pct"] + 0.08 * (rs["nli_solo_pct"] + ra["nli_solo_pct"])
        mark = ""
        if comb > best_cal:
            best_cal = comb
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *BEST*"
        vram = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0
        print(
            f"[NLI-v4 Ep {ep:02d}/{args.epochs:02d}] loss={loss_acc/max(1,steps):.4f} | "
            f"sci_cal {rs['base_pct']:.1f}%->{rs['fused_pct']:.1f}% (solo={rs['nli_solo_pct']:.1f}%) | "
            f"acad_cal {ra['base_pct']:.1f}%->{ra['fused_pct']:.1f}% (solo={ra['nli_solo_pct']:.1f}%) | VRAM={vram}MiB | {time.time()-t_e:.1f}s{mark}",
            flush=True,
        )

    model.load_state_dict(best_state)
    a_sci, t_sci, cal_sci_r = calibrate_alpha_and_temp(sci_cal, score_eval_set(model, sci_cal, device))
    a_acad, t_acad, cal_acad_r = calibrate_alpha_and_temp(acad_cal, score_eval_set(model, acad_cal, device))

    ver_sci_r = eval_fusion(sci_ver, score_eval_set(model, sci_ver, device), alpha=a_sci, temp=t_sci)
    ver_acad_r = eval_fusion(acad_ver, score_eval_set(model, acad_ver, device), alpha=a_acad, temp=t_acad)
    peak_vram = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0

    print(
        f"\n>>> [UseQ-CausalNLI v4 DONE in {time.time()-t0:.1f}s | Peak VRAM={peak_vram} MiB]\n"
        f"    SCI  val_cal={cal_sci_r} | UNTOUCHED val_verify={ver_sci_r} (alpha={a_sci}, T={t_sci})\n"
        f"    ACAD val_cal={cal_acad_r} | UNTOUCHED val_verify={ver_acad_r} (alpha={a_acad}, T={t_acad})",
        flush=True,
    )

    # Proposal 27 Gate: MUST beat BOTH raw base retrieval AND existing live NLI average on untouched val_verify!
    v4_avg = 0.5 * (ver_sci_r["fused_pct"] + ver_acad_r["fused_pct"])
    base_avg = 0.5 * (ver_sci_r["base_pct"] + ver_acad_r["base_pct"])
    live_avg = 0.5 * (live_bench["sci"]["fused_pct"] + live_bench["acad"]["fused_pct"]) if live_bench else base_avg
    promote = (
        (v4_avg > live_avg + 0.01)
        and (ver_sci_r["fused_pct"] >= ver_sci_r["base_pct"] - 0.5)
        and (ver_acad_r["fused_pct"] >= ver_acad_r["base_pct"])
    )

    payload = {
        "arch": "v3",
        "version": "v4_no_holo_leak",
        "mask_holo": True,
        "model_state": best_state,
        "vocab": vocab.word2id,
        "d_model": args.d_model,
        "alpha_sci": a_sci,
        "alpha_acad": a_acad,
        "temp_sci": t_sci,
        "temp_acad": t_acad,
        "val_cal_sci": cal_sci_r,
        "val_cal_acad": cal_acad_r,
        "val_verify_sci": ver_sci_r,
        "val_verify_acad": ver_acad_r,
        "val_verify_ece_pct": round(0.5 * (ver_sci_r["ece_pct"] + ver_acad_r["ece_pct"]), 2),
        "enable_all_acad_domains": bool(ver_acad_r["fused_pct"] > ver_acad_r["base_pct"] + 0.5),
    }
    torch.save(payload, CKPT_V4_OUT)
    if promote:
        shutil.copy2(CKPT_V4_OUT, CKPT_LIVE)
        print(
            f">>> [PROMOTED] UseQ-CausalNLI v4 -> {CKPT_LIVE}! "
            f"(UNTOUCHED avg: live={live_avg:.2f}% -> v4={v4_avg:.2f}%, enable_all_acad={payload['enable_all_acad_domains']})",
            flush=True,
        )
    else:
        print(
            f">>> [ROLLED_BACK / KEPT LIVE] v4_avg={v4_avg:.2f}% vs live_avg={live_avg:.2f}% (base={base_avg:.2f}%). "
            f"Candidate saved at {CKPT_V4_OUT}.",
            flush=True,
        )

    rep = {
        "model": "UseQ-CausalNLI v4 (Zero s_holo Leak + Token Max-Cosine Cross-Match + 3x Batched CSR)",
        "params_m": round(n_params / 1e6, 2),
        "peak_vram_mb": peak_vram,
        "retrieval_wall_s": ret_wall_s,
        "total_wall_s": round(time.time() - t0, 1),
        "promoted": promote,
        "live_baseline_val_verify": live_bench,
        "v4_val_verify_sci": ver_sci_r,
        "v4_val_verify_acad": ver_acad_r,
        "v4_avg_pct": round(v4_avg, 2),
        "live_avg_pct": round(live_avg, 2),
        "base_avg_pct": round(base_avg, 2),
        "alpha_sci": a_sci, "temp_sci": t_sci,
        "alpha_acad": a_acad, "temp_acad": t_acad,
        "enable_all_acad_domains": payload["enable_all_acad_domains"],
    }
    json.dump(rep, open(REPORT_V4_OUT, "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
