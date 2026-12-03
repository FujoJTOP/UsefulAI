#!/usr/bin/env python3
"""
Ude Alpha — 4-Domain Verifiable Reasoning Curriculum Builder for SpineCore-52B
(`rsi_build_spine52b_curriculum.py`)
==============================================================================
Constructs strictly disjoint, stratified 4-domain reasoning windows for
`SpineCore-52B` (`52.63B`) sustained `TQ-LOMO-STE` physical 1.58-bit training
strictly under `< 3.0 GB` VRAM:
  1. Verified GSM8K / Orca-Math SSA Program-of-Thought (`rsi_pot_dataset.jsonl`)
  2. Disjoint 7-Subject Competition Math (`hendrycks_math_train.jsonl`)
  3. Disjoint Science & College Textbook Explanations (`sciq`, `qasc`, `medmcqa`)
  4. Disjoint Python Code Synthesis (`mbpp_train.jsonl`) & 14-Domain Crystals

Outputs:
  - `data/rsi_spine52b_4domain_curriculum.jsonl` (120 stratified train windows)
  - `data/rsi_spine52b_4domain_eval.jsonl`       (24 strictly UNSEEN held-out eval windows)
NEVER touches `data/aa_benchmarks/` or any official test split!
"""
import json
import os
import random

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_OUT = os.path.join(ROOT_DIR, "data", "rsi_spine52b_4domain_curriculum.jsonl")
EVAL_OUT = os.path.join(ROOT_DIR, "data", "rsi_spine52b_4domain_eval.jsonl")


def _read_jsonl(rel_path: str) -> list:
    p = os.path.join(ROOT_DIR, rel_path)
    if not os.path.exists(p):
        return []
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    rng = random.Random(2026)
    d1_pot, d2_math, d3_sci, d4_code = [], [], [], []

    # Domain 1: Verified GSM8K / Orca SSA PoT traces
    pot_rows = [r for r in _read_jsonl("data/rsi_pot_dataset.jsonl") if r.get("split") == "train"]
    rng.shuffle(pot_rows)
    for r in pot_rows[:40]:
        q = r["question"].strip()
        tr = r.get("trace_str", "").strip()
        ans = r.get("gold_num", "").strip()
        if q and tr and ans:
            d1_pot.append({
                "domain": "pot_math",
                "prompt": q,
                "think": f"Compile quantitative slots into exact rational SSA steps: {tr}.",
                "reply": f"Step-by-step exact rational derivation: {tr}. Therefore, the exact final answer is {ans}.",
            })

    # Domain 2: Disjoint 7-subject MATH-train
    math_rows = _read_jsonl("data/o2_disjoint_train/hendrycks_math_train.jsonl")
    rng.shuffle(math_rows)
    for r in math_rows[:40]:
        pr = r.get("problem", "").strip()
        sol = r.get("solution", "").strip()
        subj = r.get("subject", "Math")
        if pr and sol and len(sol) < 900:
            d2_math.append({
                "domain": f"comp_math_{subj}",
                "prompt": pr,
                "think": f"Analyze {subj} problem symbolically and verify algebraic identities.",
                "reply": sol[:420],
            })

    # Domain 3: Disjoint Science + College Textbook Explanations (SciQ + QASC + MedMCQA)
    sciq = [r for r in _read_jsonl("data/o2_disjoint_train/sciq_train.jsonl") if len(str(r.get("support", ""))) > 40]
    medmc = [r for r in _read_jsonl("data/o2_disjoint_train/medmcqa_train.jsonl") if len(str(r.get("exp") or "")) > 40]
    rng.shuffle(sciq)
    rng.shuffle(medmc)
    for r in sciq[:22]:
        q = r["question"].strip()
        ans = str(r["correct_answer"]).strip()
        sup = str(r["support"]).strip()[:320]
        d3_sci.append({
            "domain": "science_causal",
            "prompt": q,
            "think": f"Ground scientific causality in verified textbook mechanism: {sup[:160]}",
            "reply": f"Mechanism: {sup} Hence the correct answer is {ans}.",
        })
    for r in medmc[:18]:
        q = r["question"].strip()
        opts = [str(r.get(k, "")).strip() for k in ("opa", "opb", "opc", "opd")]
        cop = r.get("cop", 0)
        ans = opts[cop] if isinstance(cop, int) and 0 <= cop < 4 else opts[0]
        exp = str(r.get("exp", "")).strip()[:320]
        d3_sci.append({
            "domain": "college_medical",
            "prompt": q,
            "think": f"Apply clinical pathophysiology and differential reasoning: {exp[:160]}",
            "reply": f"Clinical rationale: {exp} Correct option: {ans}.",
        })

    # Domain 4: Disjoint Code (MBPP) + 14-Domain Crystals
    mbpp = _read_jsonl("data/o2_disjoint_train/mbpp_train.jsonl")
    rng.shuffle(mbpp)
    for r in mbpp[:24]:
        pr = str(r.get("prompt", "")).strip()
        code = str(r.get("code", "")).strip()
        if pr and code:
            d4_code.append({
                "domain": "code_python",
                "prompt": pr,
                "think": "Specify function signature, edge cases, and clean O(n) Python implementation.",
                "reply": code[:360],
            })
    crys = _read_jsonl("data/o4_atlas_clustered_crystals.jsonl")
    if crys:
        stride = max(1, len(crys) // 16)
        for idx in range(0, len(crys), stride):
            if len(d4_code) >= 40:
                break
            v = crys[idx]
            pr = str(v.get("prompt", "")).strip()
            rp = str(v.get("reply", "")).strip()
            if len(pr) > 15 and len(rp) > 25:
                d4_code.append({
                    "domain": "encyclopedia_14d",
                    "prompt": pr,
                    "think": "Retrieve orthogonal factual invariants and explain clearly.",
                    "reply": rp[:360],
                })

    # Strict disjoint partition: 30 train + 6 UNSEEN held-out eval per domain -> 120 train, 24 unseen eval!
    train_all, eval_all = [], []
    for dom_list in (d1_pot, d2_math, d3_sci, d4_code):
        rng.shuffle(dom_list)
        eval_all.extend(dom_list[:6])
        train_all.extend(dom_list[6:36])

    # Interleave domains cleanly in train_all so every TQ-LOMO window sees diverse reasoning!
    interleaved = []
    buckets = [d1_pot[6:36], d2_math[6:36], d3_sci[6:36], d4_code[6:36]]
    max_len = max(len(b) for b in buckets)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                interleaved.append(b[i])

    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in interleaved:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(EVAL_OUT, "w", encoding="utf-8") as f:
        for r in eval_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Built 4-Domain SpineCore-52B Curriculum: train={len(interleaved)} -> {TRAIN_OUT} | unseen_eval={len(eval_all)} -> {EVAL_OUT}")


if __name__ == "__main__":
    main()
