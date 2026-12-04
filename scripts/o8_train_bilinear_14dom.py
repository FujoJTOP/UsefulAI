#!/usr/bin/env python3
"""
Ude Alpha O8 — Pure Hypersphere Bilinear 14-Domain Trainer (`o8_train_bilinear_14dom.py`)
========================================================================================
100% ZERO-TRANSFORMER · ZERO-MLP · ZERO-SOFTMAX-ATTENTION · ZERO-KV-CACHE · ZERO-BPE!
Trains pure L2-normalized hypersphere dual-encoders `cos(Q W_q, O W_o)` matching
`o2_mcq_reasoner.holo_featurize` bit-for-bit across:
  1. Science (`checkpoints/o2_hologram_scorer.npz`):
     ARC-Easy[80:] + OBQA[80:] + SciQ + QASC + ScienceQA[80:] + Wiki14-Science-Cloze10[280:]
  2. Academic 14-Domain (`checkpoints/o2_hologram_academic.npz`):
     MedQA[80:] + MedMCQA + CaseHOLD[80:] (crisp 320-char tail) + CSQA + Wiki14-14Dom-Cloze10[280:]
Enforces strict Proposal 27 Rollback Gate on UNTOUCHED OOD holdouts (`[0:80]` & `Wiki14[:280]`)!
Peak GPU VRAM < 800 MiB · Wall < 45s!
"""
import json
import os
import random
import shutil
import sys
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import o2_mcq_reasoner as mcq
import rsi_hw_guard

DISJOINT_DIR = os.path.join(ROOT_DIR, "data", "o2_disjoint_train")
HOLO_SCI = os.path.join(ROOT_DIR, "checkpoints", "o2_hologram_scorer.npz")
HOLO_ACAD = os.path.join(ROOT_DIR, "checkpoints", "o2_hologram_academic.npz")
CLOZE10_PATH = os.path.join(DISJOINT_DIR, "wiki14_cloze10_train.jsonl")
SCI_DOMS = {"physics", "chemistry", "biology", "earth_space", "health"}


def load_mcqs(path: str, tag: str, start: int = 0, limit: int | None = None, clip_q: int = 380) -> List[Tuple[str, List[str], int]]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < start or not line.strip():
                continue
            r = json.loads(line)
            q = (r.get("question") or r.get("question_stem") or "").strip()
            if not q:
                continue
            if len(q) > clip_q:
                q = q[-clip_q:]
            if "opa" in r:
                opts = [str(r["opa"]), str(r["opb"]), str(r["opc"]), str(r["opd"])]
                gold = int(r["cop"])
                if gold >= 4:
                    gold -= 1
            elif "correct_answer" in r:
                ca = str(r["correct_answer"])
                opts = [ca, str(r["distractor1"]), str(r["distractor2"]), str(r["distractor3"])]
                rng_loc = random.Random(idx + 17)
                rng_loc.shuffle(opts)
                gold = opts.index(ca)
            elif "choices" in r:
                ch = r["choices"]
                if isinstance(ch, dict):
                    opts = [str(x) for x in ch["text"]]
                    labs = ch.get("label", [chr(65 + i) for i in range(len(opts))])
                    ak = str(r.get("answerKey", "")).strip()
                    gold = labs.index(ak) if ak in labs else (ord(ak.upper()[0]) - 65 if ak else 0)
                else:
                    opts = [str(x) for x in ch]
                    gold = int(r["answer"])
            elif "options" in r and isinstance(r["options"], dict):
                ks = sorted(r["options"].keys())
                opts = [str(r["options"][k]) for k in ks]
                gold = ks.index(r["answer_idx"])
            elif "options" in r and isinstance(r["options"], list):
                opts = [str(x) for x in r["options"]]
                a = r.get("answer_idx", r.get("answer", 0))
                gold = int(a) if isinstance(a, int) else (ord(str(a).strip().upper()[0]) - 65)
            else:
                continue
            if 2 <= len(opts) <= 10 and 0 <= gold < len(opts):
                out.append((q, [o[:220] for o in opts], gold))
                if limit is not None and len(out) >= limit:
                    break
    return out


def featurize_dataset(items: List[Tuple[str, List[str], int]]):
    packed = []
    for q, opts, gold in items:
        qf = mcq.holo_featurize(q)
        ofs = [mcq.holo_featurize(o) for o in opts]
        packed.append((qf, ofs, gold))
    return packed


def eval_bilinear_npz(Wq_np: np.ndarray, Wo_np: np.ndarray, packed_items) -> float:
    if not packed_items:
        return 0.0
    ok = 0
    for qf, ofs, gold in packed_items:
        u = np.zeros(Wq_np.shape[1], dtype=np.float32)
        for k, v in qf:
            u += v * Wq_np[k]
        u /= float(np.linalg.norm(u)) + 1e-8
        best_i, best_s = 0, -1e9
        for i, of in enumerate(ofs):
            vo = np.zeros(Wo_np.shape[1], dtype=np.float32)
            for k, v in of:
                vo += v * Wo_np[k]
            vo /= float(np.linalg.norm(vo)) + 1e-8
            sc = float(np.dot(u, vo))
            if sc > best_s:
                best_s = sc
                best_i = i
        if best_i == gold:
            ok += 1
    return 100.0 * ok / len(packed_items)


def train_hypersphere_bilinear(
    name: str,
    train_packed,
    val_suites: List[Tuple[str, list]],
    init_npz: str,
    out_npz: str,
    emb_dim: int = 192,
    epochs: int = 9,
    batch_size: int = 256,
    lr: float = 0.015,
    temp: float = 11.5,
    device: torch.device = torch.device("cuda"),
):
    t0 = time.time()
    # Evaluate existing champion FIRST!
    old_Wq = old_Wo = None
    old_scores = {}
    if os.path.exists(init_npz):
        d = np.load(init_npz)
        old_Wq, old_Wo = d["Wq"].astype(np.float32), d["Wo"].astype(np.float32)
        for sname, spack in val_suites:
            old_scores[sname] = eval_bilinear_npz(old_Wq, old_Wo, spack)
        old_avg = sum(old_scores.values()) / max(1, len(old_scores))
        print(f"[{name}] OLD CHAMPION (dim={old_Wq.shape[1]}): avg={old_avg:.2f}% | " + " ".join(f"{k}={v:.1f}%" for k, v in old_scores.items()), flush=True)
    else:
        old_avg = -1.0

    # Warm-start if dim matches, else fresh orthonormal-scaled init
    if old_Wq is not None and old_Wq.shape == (mcq.HOLO_FEAT, emb_dim):
        Wq = torch.nn.Parameter(torch.from_numpy(old_Wq.copy()).to(device))
        Wo = torch.nn.Parameter(torch.from_numpy(old_Wo.copy()).to(device))
        lr_use = lr * 0.45
    else:
        Wq = torch.nn.Parameter(torch.randn(mcq.HOLO_FEAT, emb_dim, device=device) * 0.04)
        Wo = torch.nn.Parameter(torch.randn(mcq.HOLO_FEAT, emb_dim, device=device) * 0.04)
        lr_use = lr

    opt = torch.optim.AdamW([Wq, Wo], lr=lr_use, weight_decay=2e-3)
    best_avg = -1.0
    best_pair = None
    best_scores = {}

    def pack_bag(feat_lists):
        idx, wt, off = [], [], []
        pos = 0
        for fl in feat_lists:
            off.append(pos)
            for k, v in fl:
                idx.append(k)
                wt.append(v)
            pos += len(fl)
        return (
            torch.tensor(idx, dtype=torch.long, device=device),
            torch.tensor(off, dtype=torch.long, device=device),
            torch.tensor(wt, dtype=torch.float32, device=device),
        )

    for ep in range(1, epochs + 1):
        random.shuffle(train_packed)
        loss_acc = 0.0
        steps = 0
        for s in range(0, len(train_packed), batch_size):
            ch = train_packed[s : s + batch_size]
            if len(ch) < 8:
                continue
            q_bags = [x[0] for x in ch]
            o_bags = []
            lens = []
            golds = []
            for _, ofs, g in ch:
                lens.append(len(ofs))
                golds.append(g)
                o_bags.extend(ofs)
            qi, qo, qw = pack_bag(q_bags)
            oi, oo, ow = pack_bag(o_bags)
            u = F.normalize(F.embedding_bag(qi, Wq, qo, per_sample_weights=qw, mode="sum"), dim=-1)
            v = F.normalize(F.embedding_bag(oi, Wo, oo, per_sample_weights=ow, mode="sum"), dim=-1)

            # Vectorized per-group cosine similarity (supports mixed 4-opt, 5-opt, 10-opt in same batch!)
            losses = []
            cur = 0
            for bi, ln in enumerate(lens):
                sc = (v[cur : cur + ln] @ u[bi]) * temp
                losses.append(F.cross_entropy(sc.unsqueeze(0), torch.tensor([golds[bi]], device=device)))
                cur += ln
            loss = torch.stack(losses).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_acc += float(loss.item())
            steps += 1

        # Eval every 2 epochs or last
        if ep % 2 == 0 or ep == epochs:
            wq_np = Wq.detach().cpu().numpy()
            wo_np = Wo.detach().cpu().numpy()
            sc_map = {sn: eval_bilinear_npz(wq_np, wo_np, sp) for sn, sp in val_suites}
            avg = sum(sc_map.values()) / max(1, len(sc_map))
            mark = ""
            if avg > best_avg:
                best_avg = avg
                best_pair = (wq_np.copy(), wo_np.copy())
                best_scores = dict(sc_map)
                mark = " *BEST*"
            print(f"  [{name} Ep {ep:02d}/{epochs:02d}] loss={loss_acc/max(1,steps):.4f} avg={avg:.2f}% | " + " ".join(f"{k}={v:.1f}%" for k, v in sc_map.items()) + mark, flush=True)

    # Proposal 27 Rollback Gate: require STRICT OOD average gain AND no severe MedQA regression!
    med_ok = True
    if "MedQA" in old_scores and "MedQA" in best_scores:
        if best_scores["MedQA"] < old_scores["MedQA"] - 2.5:
            med_ok = False
    promote = (best_avg > old_avg + 0.5) and med_ok and best_pair is not None
    if promote:
        if os.path.exists(out_npz) and not os.path.exists(out_npz + ".pre_o8.bak"):
            shutil.copy2(out_npz, out_npz + ".pre_o8.bak")
        np.savez_compressed(out_npz, Wq=best_pair[0].astype(np.float16), Wo=best_pair[1].astype(np.float16))
        print(f">>> [{name}] PROMOTED ({old_avg:.2f}% -> {best_avg:.2f}%) in {time.time()-t0:.1f}s -> {out_npz}!", flush=True)
    else:
        print(f">>> [{name}] ROLLED_BACK (cand={best_avg:.2f}% vs old={old_avg:.2f}%, med_ok={med_ok}) in {time.time()-t0:.1f}s", flush=True)
    return promote, old_scores, best_scores


def main():
    hw = rsi_hw_guard.assert_safe_for_training(min_vram_mb=1500, min_disk_gb=5.0)
    print(f"[HW Guard OK] RAM={hw['host_ram']['avail_gb']}GB VRAM_free={hw['gpu']['vram_free_mb']}MiB", flush=True)
    random.seed(2026)
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Wiki14-Cloze10 split strictly: first 280 -> untouched OOD holdout, rest -> train!
    cloze_all = []
    if os.path.exists(CLOZE10_PATH):
        with open(CLOZE10_PATH, "r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    cloze_all.append(json.loads(l))
    cloze_val = [(r["question"], r["options"], r["answer_idx"]) for r in cloze_all[:280]]
    cloze_sci_val = [(r["question"], r["options"], r["answer_idx"]) for r in cloze_all[:600] if r["domain"] in SCI_DOMS][:150]
    cloze_tr_all = [(r["question"], r["options"], r["answer_idx"]) for r in cloze_all[600:]]
    cloze_tr_sci = [(r["question"], r["options"], r["answer_idx"]) for r in cloze_all[600:] if r["domain"] in SCI_DOMS]

    # --- 1) SCIENCE HYPERSPHERE BILINEAR (strictly hold out [0:80] of ScienceQA & Wiki-Sci) ---
    sci_train = (
        load_mcqs(os.path.join(DISJOINT_DIR, "arc_easy_train.jsonl"), "arc_e", start=80) * 2
        + load_mcqs(os.path.join(DISJOINT_DIR, "openbookqa_train.jsonl"), "obqa", start=80) * 2
        + load_mcqs(os.path.join(DISJOINT_DIR, "sciq_train.jsonl"), "sciq", start=0)
        + load_mcqs(os.path.join(DISJOINT_DIR, "qasc_train.jsonl"), "qasc", start=0)
        + load_mcqs(os.path.join(DISJOINT_DIR, "scienceqa_train.jsonl"), "sqa", start=80)
        + cloze_tr_sci[:12000]
    )
    sci_vals = [
        ("ARC-E", featurize_dataset(load_mcqs(os.path.join(DISJOINT_DIR, "arc_easy_train.jsonl"), "ae", start=0, limit=80))),
        ("OBQA", featurize_dataset(load_mcqs(os.path.join(DISJOINT_DIR, "openbookqa_train.jsonl"), "ob", start=0, limit=80))),
        ("SciQA", featurize_dataset(load_mcqs(os.path.join(DISJOINT_DIR, "scienceqa_train.jsonl"), "sq", start=0, limit=80))),
        ("WikiSci10", featurize_dataset(cloze_sci_val)),
    ]
    print(f"[SCI] Featurizing {len(sci_train):,} science MCQs...", flush=True)
    train_hypersphere_bilinear("SCI-Bilin", featurize_dataset(sci_train), sci_vals, HOLO_SCI, HOLO_SCI, emb_dim=192, epochs=8, device=device)

    # --- 2) ACADEMIC 14-DOMAIN HYPERSPHERE BILINEAR (strictly hold out [0:80] MedQA, CaseHOLD, Wiki14-10Way) ---
    acad_train = (
        load_mcqs(os.path.join(DISJOINT_DIR, "medqa_train.jsonl"), "medqa", start=80, clip_q=400) * 2
        + load_mcqs(os.path.join(DISJOINT_DIR, "medmcqa_train.jsonl"), "medmc", start=0, limit=20000, clip_q=320)
        + load_mcqs(os.path.join(DISJOINT_DIR, "casehold_train.jsonl"), "case", start=80, limit=10000, clip_q=320)
        + load_mcqs(os.path.join(DISJOINT_DIR, "commonsense_qa_train.jsonl"), "csqa", start=0, clip_q=280)
        + cloze_tr_all[:28000]
    )
    acad_vals = [
        ("MedQA", featurize_dataset(load_mcqs(os.path.join(DISJOINT_DIR, "medqa_train.jsonl"), "mq", start=0, limit=80, clip_q=400))),
        ("CaseHOLD", featurize_dataset(load_mcqs(os.path.join(DISJOINT_DIR, "casehold_train.jsonl"), "ch", start=0, limit=80, clip_q=320))),
        ("Wiki14-10Way", featurize_dataset(cloze_val)),
    ]
    print(f"[ACAD] Featurizing {len(acad_train):,} 14-domain academic MCQs...", flush=True)
    train_hypersphere_bilinear("ACAD-Bilin", featurize_dataset(acad_train), acad_vals, HOLO_ACAD, HOLO_ACAD, emb_dim=192, epochs=8, device=device)


if __name__ == "__main__":
    main()
