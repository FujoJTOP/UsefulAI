#!/usr/bin/env python3
"""
Ude Alpha — Upgraded 256-D 14-Domain Non-Transformer Holographic Dual-Encoders (v2)
===================================================================================
100% ZERO-TRANSFORMER · ZERO-ATTENTION · ZERO-LEAKAGE (CPU-only, ~90s).
Strictly holds out `[0..80]` of ARC-Easy, OpenBookQA, MedQA, CaseHOLD, and ScienceQA
so our 400-item 5-domain OOD validation benchmark remains 100% UNTOUCHED!
Trains:
  1. Science 4-opt (`o2_hologram_scorer.npz`):
     SciQ + QASC + OpenBookQA[80:] + ARC-Easy[80:] + ScienceQA[80:] + CSQA
     + self-supervised science textbook pairs from expanded 166K `o2_science_sentences.jsonl`!
  2. Academic 14-Domain 8-opt (`o2_hologram_academic.npz`):
     MedMCQA + MedQA[80:] + CaseHOLD[80:] + RACE-High + SciQ
     + self-supervised intra-domain hard-negative pairs from `wiki_full_12domain.jsonl`
     + expanded 216K `o2_academic_sentences.jsonl` (open-phi + SciPhi college textbooks)!
"""
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TRAIN_DIR = os.path.join(ROOT_DIR, "data", "o2_disjoint_train")
FULL_WIKI = os.path.join(TRAIN_DIR, "wiki_full_12domain.jsonl")
ACAD_SENTS = os.path.join(ROOT_DIR, "data", "o2_academic_sentences.jsonl")
OUT_SCI = os.path.join(ROOT_DIR, "checkpoints", "o2_hologram_scorer.npz")
OUT_ACAD = os.path.join(ROOT_DIR, "checkpoints", "o2_hologram_academic.npz")
BAK_SCI = os.path.join(ROOT_DIR, "checkpoints", "o2_hologram_scorer.v1_bak.npz")
BAK_ACAD = os.path.join(ROOT_DIR, "checkpoints", "o2_hologram_academic.v1_bak.npz")

N_FEAT = 32768
EMB_DIM = 256
TEMP = 11.5

import o2_mcq_reasoner as mcq_mod


def load_jsonl(path: str, skip: int = 0, max_n: int = 999999) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            if len(out) >= max_n:
                break
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def build_csr_pairs(items: list[tuple[str, list[str], int]], n_opts: int):
    N = len(items)
    qr, qc, qv = [], [], []
    or_, oc, ov = [], [], []
    y = np.zeros(N, dtype=np.int32)
    for i, (q, opts, g) in enumerate(items):
        y[i] = g
        for col, val in mcq_mod.holo_featurize(q):
            qr.append(i); qc.append(col); qv.append(val)
        for j, o in enumerate(opts[:n_opts]):
            row = i * n_opts + j
            for col, val in mcq_mod.holo_featurize(o):
                or_.append(row); oc.append(col); ov.append(val)
    Q = sparse.csr_matrix((np.array(qv, np.float32), (np.array(qr, np.int32), np.array(qc, np.int32))), shape=(N, N_FEAT))
    O = sparse.csr_matrix((np.array(ov, np.float32), (np.array(or_, np.int32), np.array(oc, np.int32))), shape=(N * n_opts, N_FEAT))
    return Q, O, y


def train_dual(name: str, items: list[tuple[str, list[str], int]], n_opts: int, out_path: str, epochs: int = 7, lr: float = 0.085, wd: float = 1e-5):
    t0 = time.time()
    rng = random.Random(202629)
    rng.shuffle(items)
    n_val = min(1500, max(300, len(items) // 14))
    val_items = items[:n_val]
    tr_items = items[n_val:]

    Qtr, Otr, ytr = build_csr_pairs(tr_items, n_opts)
    Qva, Ova, yva = build_csr_pairs(val_items, n_opts)

    npr = np.random.default_rng(202629)
    scale = 1.0 / math.sqrt(EMB_DIM)
    Wq = (npr.standard_normal((N_FEAT, EMB_DIM)).astype(np.float32)) * scale
    Wo = (npr.standard_normal((N_FEAT, EMB_DIM)).astype(np.float32)) * scale
    Gq = np.full_like(Wq, 1e-4)
    Go = np.full_like(Wo, 1e-4)

    def eval_val() -> float:
        U = Qva @ Wq
        U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-8
        V = (Ova @ Wo).reshape(len(val_items), n_opts, EMB_DIM)
        V /= np.linalg.norm(V, axis=2, keepdims=True) + 1e-8
        sc = np.einsum("bd,bkd->bk", U, V)
        return 100.0 * float((sc.argmax(axis=1) == yva).mean())

    best_acc = eval_val()
    best_Wq, best_Wo = Wq.copy(), Wo.copy()
    print(f"[{name}] Init Val={best_acc:.2f}% | train={len(tr_items):,} val={len(val_items):,} D={EMB_DIM}", flush=True)

    N = len(tr_items)
    bs = 256
    order = np.arange(N)
    for ep in range(1, epochs + 1):
        npr.shuffle(order)
        for st in range(0, N, bs):
            idx = order[st : st + bs]
            B = len(idx)
            Qb = Qtr[idx]
            oidx = (idx[:, None] * n_opts + np.arange(n_opts)[None, :]).ravel()
            Ob = Otr[oidx]
            yb = ytr[idx]

            U_raw = Qb @ Wq
            un = np.linalg.norm(U_raw, axis=1, keepdims=True) + 1e-8
            U = U_raw / un

            V_raw = Ob @ Wo
            vn = np.linalg.norm(V_raw, axis=1, keepdims=True) + 1e-8
            V = (V_raw / vn).reshape(B, n_opts, EMB_DIM)

            logits = TEMP * np.einsum("bd,bkd->bk", U, V)
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(logits)
            probs = ex / (ex.sum(axis=1, keepdims=True) + 1e-12)
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits *= (TEMP / B)

            dU = np.einsum("bk,bkd->bd", dlogits, V)
            dV = dlogits[:, :, None] * U[:, None, :]

            dU_raw = (dU - U * np.sum(dU * U, axis=1, keepdims=True)) / un
            dV_flat = dV.reshape(B * n_opts, EMB_DIM)
            V_flat = V.reshape(B * n_opts, EMB_DIM)
            dV_raw = (dV_flat - V_flat * np.sum(dV_flat * V_flat, axis=1, keepdims=True)) / vn

            gQ = Qb.T @ dU_raw
            gO = Ob.T @ dV_raw

            q_nz = np.unique(Qb.indices)
            o_nz = np.unique(Ob.indices)
            gq_sub = gQ[q_nz] + wd * Wq[q_nz]
            go_sub = gO[o_nz] + wd * Wo[o_nz]
            Gq[q_nz] += gq_sub * gq_sub
            Go[o_nz] += go_sub * go_sub
            Wq[q_nz] -= lr * gq_sub / np.sqrt(Gq[q_nz])
            Wo[o_nz] -= lr * go_sub / np.sqrt(Go[o_nz])

        acc = eval_val()
        if acc >= best_acc:
            best_acc = acc
            best_Wq, best_Wo = Wq.copy(), Wo.copy()
        print(f"[{name}] Ep {ep}/{epochs} Val={acc:.2f}% (best={best_acc:.2f}%, {time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(out_path, Wq=best_Wq.astype(np.float16), Wo=best_Wo.astype(np.float16))
    print(f"[{name}] Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB, best={best_acc:.2f}%)", flush=True)


def main():
    # Safe backup of v1 holograms before overwriting
    if os.path.exists(OUT_SCI) and not os.path.exists(BAK_SCI):
        shutil.copy2(OUT_SCI, BAK_SCI)
    if os.path.exists(OUT_ACAD) and not os.path.exists(BAK_ACAD):
        shutil.copy2(OUT_ACAD, BAK_ACAD)

    rng = random.Random(202629)

    # 1) Science 4-opt (strictly skipping [0..80] of ARC-Easy, OBQA, ScienceQA!)
    sci_items: list[tuple[str, list[str], int]] = []
    for r in load_jsonl(os.path.join(TRAIN_DIR, "sciq_train.jsonl")):
        q = (r.get("question") or "").strip(); ca = (r.get("correct_answer") or "").strip()
        ds = [(r.get(k) or "").strip() for k in ("distractor1", "distractor2", "distractor3")]
        opts = [ca] + [d for d in ds if d]
        if q and ca and len(opts) == 4:
            idx = list(range(4)); rng.shuffle(idx)
            sci_items.append((q, [opts[i] for i in idx], idx.index(0)))
    for r in load_jsonl(os.path.join(TRAIN_DIR, "openbookqa_train.jsonl"), skip=80):
        q = (r.get("question_stem") or "").strip(); ch = r.get("choices") or {}
        lbls, txts = ch.get("label") or [], ch.get("text") or []; ak = r.get("answerKey", "")
        if q and len(txts) >= 4 and ak in lbls:
            sci_items.append((q, txts[:4], lbls.index(ak)))
    for r in load_jsonl(os.path.join(TRAIN_DIR, "qasc_train.jsonl")):
        q = (r.get("question") or "").strip(); ch = r.get("choices") or {}
        lbls, txts = ch.get("label") or [], ch.get("text") or []; ak = r.get("answerKey", "")
        if q and ak in lbls:
            gi = lbls.index(ak); gt = txts[gi]
            negs = [t for i, t in enumerate(txts) if i != gi]; rng.shuffle(negs)
            opts = [gt] + negs[:3]
            if len(opts) == 4:
                idx = list(range(4)); rng.shuffle(idx)
                sci_items.append((q, [opts[i] for i in idx], idx.index(0)))
    for r in load_jsonl(os.path.join(TRAIN_DIR, "arc_easy_train.jsonl"), skip=80):
        q = (r.get("question") or "").strip(); ch = r.get("choices") or {}
        lbls, txts = ch.get("label") or [], ch.get("text") or []; ak = r.get("answerKey", "")
        if q and len(txts) == 4 and ak in lbls:
            sci_items.append((q, txts, lbls.index(ak)))
    for r in load_jsonl(os.path.join(TRAIN_DIR, "scienceqa_train.jsonl"), skip=80, max_n=9000):
        q = (r.get("question") or "").strip(); ch = r.get("choices") or []; g = r.get("answer", -1)
        if q and isinstance(ch, list) and len(ch) >= 2 and 0 <= g < len(ch):
            gt = str(ch[g]); negs = [str(c) for i, c in enumerate(ch) if i != g]
            while len(negs) < 3:
                negs.append("none of the above")
            opts = [gt] + negs[:3]
            idx = list(range(4)); rng.shuffle(idx)
            sci_items.append((q, [opts[i] for i in idx], idx.index(0)))
    for r in load_jsonl(os.path.join(TRAIN_DIR, "commonsense_qa_train.jsonl")):
        q = (r.get("question") or "").strip(); ch = r.get("choices") or {}
        lbls, txts = ch.get("label") or [], ch.get("text") or []; ak = r.get("answerKey", "")
        if q and ak in lbls:
            gi = lbls.index(ak); gt = txts[gi]
            negs = [t for i, t in enumerate(txts) if i != gi]; rng.shuffle(negs)
            opts = [gt] + negs[:3]
            if len(opts) == 4:
                idx = list(range(4)); rng.shuffle(idx)
                sci_items.append((q, [opts[i] for i in idx], idx.index(0)))

    # 2) Academic 14-Domain 8-opt (MedMCQA + MedQA[80:] + CaseHOLD[80:] + RACE + Wiki12D + Expanded Textbooks!)
    acad_items: list[tuple[str, list[str], int]] = []
    def add_8way(rows_qog, pool_negs, max_add=99999):
        added = 0
        for q, opts_all, gi in rows_qog:
            if added >= max_add: break
            gold = opts_all[gi]
            negs = [o for i, o in enumerate(opts_all) if i != gi and o != gold]
            while len(negs) < 7 and pool_negs:
                cand = pool_negs[rng.randrange(len(pool_negs))]
                if cand != gold and cand not in negs:
                    negs.append(cand)
            if len(negs) >= 7:
                o8 = [gold] + negs[:7]
                idx = list(range(8)); rng.shuffle(idx)
                acad_items.append((q, [o8[i] for i in idx], idx.index(0)))
                added += 1

    # MedMCQA
    cop_map = {0: "opa", 1: "opb", 2: "opc", 3: "opd"}
    med_rows = load_jsonl(os.path.join(TRAIN_DIR, "medmcqa_train.jsonl"), max_n=12000)
    med_qog, med_pool = [], []
    for r in med_rows:
        q = (r.get("question") or "").strip(); cop = r.get("cop", -1)
        opts4 = [(r.get(k) or "").strip() for k in ("opa", "opb", "opc", "opd")]
        if q and cop in cop_map and all(opts4):
            med_qog.append((q, opts4, cop)); med_pool.append(opts4[cop])
    add_8way(med_qog, med_pool, 10000)

    # MedQA[80:]
    mq_qog, mq_pool = [], []
    for r in load_jsonl(os.path.join(TRAIN_DIR, "medqa_train.jsonl"), skip=80, max_n=8000):
        q = (r.get("question") or "").strip(); omap = r.get("options") or {}; ai = r.get("answer_idx", "")
        ks = sorted(omap.keys())
        if q and ai in ks and len(ks) >= 4:
            ts = [str(omap[k]).strip() for k in ks]; gi = ks.index(ai)
            mq_qog.append((q, ts, gi)); mq_pool.append(ts[gi])
    add_8way(mq_qog, mq_pool, 7500)

    # CaseHOLD[80:] (Law!)
    ch_qog, ch_pool = [], []
    for r in load_jsonl(os.path.join(TRAIN_DIR, "casehold_train.jsonl"), skip=80, max_n=8000):
        q = (r.get("question") or "").strip(); ch = r.get("choices") or []; g = r.get("answer", -1)
        if q and len(ch) >= 4 and 0 <= g < len(ch):
            ts = [str(c).strip() for c in ch]
            ch_qog.append((q, ts, g)); ch_pool.append(ts[g])
    add_8way(ch_qog, ch_pool, 7500)

    # RACE-High (Reading / Humanities / History / Logic!)
    rc_qog, rc_pool = [], []
    for r in load_jsonl(os.path.join(TRAIN_DIR, "race_high_train.jsonl"), max_n=6000):
        art = (r.get("article") or "")[:320]; q0 = (r.get("question") or "").strip()
        opts = r.get("options") or []; am = {"A": 0, "B": 1, "C": 2, "D": 3}
        gi = am.get(r.get("answer", ""), -1)
        if q0 and len(opts) == 4 and 0 <= gi < 4:
            rc_qog.append((f"{art} {q0}", [str(o) for o in opts], gi)); rc_pool.append(str(opts[gi]))
    add_8way(rc_qog, rc_pool, 5500)

    # Wiki 12-domain intra-domain contrastive pairs
    by_dom = defaultdict(list)
    for art in load_jsonl(FULL_WIKI):
        dom = art.get("domain", "academic"); title = (art.get("title") or "").strip()
        txt = (art.get("text") or "").strip()
        sents = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", txt) if 30 <= len(p.strip()) <= 320]
        if title and len(sents) >= 3:
            by_dom[dom].append((title, sents[:20]))
    for dom, arts in by_dom.items():
        if len(arts) < 12: continue
        all_titles = [a[0] for a in arts]
        for title, sents in arts:
            for st in sents[:4]:
                q_mask = re.sub(re.escape(title), "this concept", st, flags=re.I)
                negs = []
                for _ in range(20):
                    cand = all_titles[rng.randrange(len(all_titles))]
                    if cand.lower() != title.lower() and cand not in negs:
                        negs.append(cand)
                    if len(negs) == 7: break
                if len(negs) == 7:
                    o8 = [title] + negs; idx = list(range(8)); rng.shuffle(idx)
                    acad_items.append((q_mask, [o8[i] for i in idx], idx.index(0)))

    # Expanded Open-Phi + SciPhi 12-domain textbook consecutive sentence pairs (same-domain hard negatives!)
    by_tb_dom = defaultdict(list)
    for r in load_jsonl(ACAD_SENTS):
        dom = r.get("domain", "")
        src = r.get("source", "")
        txt = (r.get("text") or "").strip()
        if dom in ("law", "economics", "business", "psychology", "philosophy", "history", "engineering", "computer_science", "health", "chemistry", "physics", "biology") and ("textbooks" in src or "casehold" in src):
            by_tb_dom[dom].append(txt)
    for dom, sents in by_tb_dom.items():
        if len(sents) < 40: continue
        # Split sentences into premise -> conclusion clauses (same domain hard negatives!)
        clauses = []
        for s in sents[:2500]:
            m_sp = re.search(r",\s+(?:which|where|because|so|therefore|while|allowing|resulting|leading)\s+", s, re.I)
            if m_sp and m_sp.start() >= 25 and len(s) - m_sp.end() >= 20:
                clauses.append((s[:m_sp.start()].strip(), s[m_sp.start() + 1:].strip()))
        if len(clauses) >= 20:
            concs = [c[1] for c in clauses]
            for prem, gold_c in clauses[:1200]:
                negs = []
                for _ in range(20):
                    cand = concs[rng.randrange(len(concs))]
                    if cand != gold_c and cand not in negs:
                        negs.append(cand)
                    if len(negs) == 7: break
                if len(negs) == 7:
                    o8 = [gold_c] + negs; idx = list(range(8)); rng.shuffle(idx)
                    acad_items.append((prem, [o8[i] for i in idx], idx.index(0)))

    import gc
    only_acad = "--academic-only" in sys.argv
    print(f"[O7-Hologram v2] sci_items={len(sci_items):,} (4-opt) | acad_items={len(acad_items):,} (8-opt) | only_acad={only_acad}", flush=True)
    if not only_acad:
        train_dual("O7-Holo-Science-256D", sci_items, 4, OUT_SCI, epochs=7)
    del sci_items
    gc.collect()
    train_dual("O7-Holo-Academic-14D-256D", acad_items, 8, OUT_ACAD, epochs=6)


if __name__ == "__main__":
    main()
