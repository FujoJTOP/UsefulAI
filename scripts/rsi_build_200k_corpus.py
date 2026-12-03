#!/usr/bin/env python3
"""
Build strictly disjoint, stratified 7-domain reasoning corpus for Proposal 28
`S52-HyperWave` 200,000-step SpineCore-52B training!

STRICT ZERO-CHEATING GUARANTEE:
  - Uses ONLY public disjoint training splits in `data/o2_disjoint_train/` and
    `data/rsi_pot_dataset.jsonl`.
  - NEVER accesses `data/aa_benchmarks/` or any held-out evaluation benchmark!
  - Splits into strictly non-overlapping `data/rsi_hyperwave_200k_train.jsonl`
    and `data/rsi_hyperwave_200k_eval.jsonl` (stratified across all domains).
"""
import json
import os
import random

os.chdir(r"E:\math")
RNG = random.Random(20261203)

TRAIN_OUT = "data/rsi_hyperwave_200k_train.jsonl"
EVAL_OUT = "data/rsi_hyperwave_200k_eval.jsonl"


def read_jsonl(path, limit=None):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
            if limit and len(rows) >= limit:
                break
    return rows


def fmt_mcq(q, choices, ans_text, exp=""):
    if isinstance(choices, dict):
        opts = [f"{k}. {v}" for k, v in choices.items()]
    elif isinstance(choices, list):
        letters = "ABCDEFGHIJ"
        opts = [f"{letters[i]}. {c}" for i, c in enumerate(choices[:10])]
    else:
        opts = []
    prompt = q.strip()
    if opts:
        prompt += "\nOptions:\n" + "\n".join(opts)
    think = exp.strip()[:420] if exp else "Identify the key domain concept and eliminate inconsistent options."
    reply = f"The correct answer is: {ans_text.strip()}."
    return {"prompt": prompt[:700], "think": think, "reply": reply[:350]}


def collect_all():
    buckets = {}

    # 1. Verified Symbolic PoT Math (GSM8K + Orca-Math + SVAMP, train split only!)
    pot_rows = [r for r in read_jsonl("data/rsi_pot_dataset.jsonl") if r.get("split", "train") == "train"]
    RNG.shuffle(pot_rows)
    pot_items = []
    for r in pot_rows[:3000]:
        q = str(r.get("question", "")).strip()
        ans = str(r.get("gold_num", r.get("answer", ""))).strip()
        prog = str(r.get("trace_str", "")).strip()
        if len(q) < 16 or not ans:
            continue
        pot_items.append({
            "domain": "pot_math",
            "prompt": q[:600],
            "think": (prog[:360] if prog else "Decompose quantities step by step and verify arithmetic."),
            "reply": f"Therefore, the exact final answer is \\boxed{{{ans}}}.",
        })
    for r in read_jsonl("data/o2_disjoint_train/gsm8k_train_full.jsonl")[:1500]:
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        if len(q) >= 16 and "####" in a:
            parts = a.split("####")
            pot_items.append({
                "domain": "pot_math",
                "prompt": q[:600],
                "think": parts[0].strip()[:400],
                "reply": f"Therefore, the exact final answer is \\boxed{{{parts[1].strip()}}}.",
            })
    RNG.shuffle(pot_items)
    buckets["pot_math"] = pot_items[:3600]

    # 2. Competition Math (Hendrycks MATH-train, 7 subjects)
    m_rows = read_jsonl("data/o2_disjoint_train/hendrycks_math_train.jsonl")
    RNG.shuffle(m_rows)
    math_items = []
    for r in m_rows:
        q = str(r.get("problem", r.get("question", ""))).strip()
        sol = str(r.get("solution", "")).strip()
        if len(q) < 16 or len(sol) < 16:
            continue
        math_items.append({
            "domain": "comp_math",
            "prompt": q[:650],
            "think": sol[:420],
            "reply": sol[-320:] if len(sol) > 320 else sol,
        })
    buckets["comp_math"] = math_items

    # 3. Science MCQ + Support Explanations (SciQ + QASC + OBQA + ARC-Easy)
    sci_items = []
    for r in read_jsonl("data/o2_disjoint_train/sciq_train.jsonl")[:2000]:
        q = str(r.get("question", "")).strip()
        ans = str(r.get("correct_answer", "")).strip()
        sup = str(r.get("support", "")).strip()
        dists = [str(r.get(f"distractor{i}", "")).strip() for i in (1, 2, 3)]
        opts = [ans] + [d for d in dists if d]
        RNG.shuffle(opts)
        if q and ans:
            item = fmt_mcq(q, opts, ans, sup)
            item["domain"] = "science"
            sci_items.append(item)
    for r in read_jsonl("data/o2_disjoint_train/qasc_train.jsonl")[:1500]:
        q = str(r.get("question", "")).strip()
        ch = r.get("choices", {})
        ak = str(r.get("answerKey", "")).strip()
        fact = str(r.get("combinedfact", r.get("fact1", ""))).strip()
        if isinstance(ch, dict) and "label" in ch and "text" in ch:
            pairs = list(zip(ch["label"], ch["text"]))
            ans = next((t for l, t in pairs if l == ak), "")
            if q and ans:
                item = fmt_mcq(q, dict(pairs), f"{ak}. {ans}", fact)
                item["domain"] = "science"
                sci_items.append(item)
    for r in read_jsonl("data/o2_disjoint_train/arc_easy_train.jsonl")[:1200]:
        q = str(r.get("question", "")).strip()
        ch = r.get("choices", {})
        ak = str(r.get("answerKey", "")).strip()
        if isinstance(ch, dict) and "label" in ch and "text" in ch:
            pairs = list(zip(ch["label"], ch["text"]))
            ans = next((t for l, t in pairs if l == ak), "")
            if q and ans:
                item = fmt_mcq(q, dict(pairs), f"{ak}. {ans}", "")
                item["domain"] = "science"
                sci_items.append(item)
    RNG.shuffle(sci_items)
    buckets["science"] = sci_items[:2800]

    # 4. College Medicine & STEM Reasoning (MedQA + MedMCQA)
    med_items = []
    for r in read_jsonl("data/o2_disjoint_train/medqa_train.jsonl")[:2200]:
        q = str(r.get("question", "")).strip()
        opts = r.get("options", {})
        ans = str(r.get("answer", "")).strip()
        ai = str(r.get("answer_idx", "")).strip()
        if q and ans:
            item = fmt_mcq(q, opts, f"{ai}. {ans}" if ai else ans, "")
            item["domain"] = "college_med"
            med_items.append(item)
    for r in read_jsonl("data/o2_disjoint_train/medmcqa_train.jsonl")[:1800]:
        q = str(r.get("question", "")).strip()
        opts = [str(r.get(k, "")).strip() for k in ("opa", "opb", "opc", "opd")]
        cop = r.get("cop", 0)
        exp = str(r.get("exp", "") or "").strip()
        if q and isinstance(cop, int) and 0 <= cop < 4 and opts[cop]:
            item = fmt_mcq(q, opts, opts[cop], exp)
            item["domain"] = "college_med"
            med_items.append(item)
    RNG.shuffle(med_items)
    buckets["college_med"] = med_items[:2600]

    # 5. Reading Comprehension & Commonsense Reasoning (RACE-High + CSQA)
    rc_items = []
    for r in read_jsonl("data/o2_disjoint_train/race_high_train.jsonl")[:1500]:
        art = str(r.get("article", "")).strip()[:450]
        q = str(r.get("question", "")).strip()
        opts = r.get("options", [])
        ak = str(r.get("answer", "")).strip()
        idx = "ABCD".find(ak)
        if q and isinstance(opts, list) and 0 <= idx < len(opts):
            item = fmt_mcq(f"Passage: {art}\nQuestion: {q}", opts, f"{ak}. {opts[idx]}", "")
            item["domain"] = "reading_logic"
            rc_items.append(item)
    for r in read_jsonl("data/o2_disjoint_train/commonsense_qa_train.jsonl")[:1500]:
        q = str(r.get("question", "")).strip()
        ch = r.get("choices", {})
        ak = str(r.get("answerKey", "")).strip()
        if isinstance(ch, dict) and "label" in ch and "text" in ch:
            pairs = list(zip(ch["label"], ch["text"]))
            ans = next((t for l, t in pairs if l == ak), "")
            if q and ans:
                item = fmt_mcq(q, dict(pairs), f"{ak}. {ans}", "")
                item["domain"] = "reading_logic"
                rc_items.append(item)
    RNG.shuffle(rc_items)
    buckets["reading_logic"] = rc_items[:2200]

    # 6. Python Code Synthesis (MBPP-train)
    code_items = []
    for r in read_jsonl("data/o2_disjoint_train/mbpp_train.jsonl"):
        q = str(r.get("text", r.get("prompt", ""))).strip()
        c = str(r.get("code", "")).strip()
        if len(q) >= 12 and len(c) >= 16:
            code_items.append({
                "domain": "code",
                "prompt": f"Write Python code to solve the following task:\n{q[:500]}",
                "think": "Plan the edge cases, data structures, and exact return type.",
                "reply": f"```python\n{c[:450]}\n```",
            })
    buckets["code"] = code_items

    # 7. 12-Domain Encyclopedia Knowledge (Wikipedia)
    wiki_items = []
    for r in read_jsonl("data/o2_disjoint_train/wiki_full_12domain.jsonl")[:2400]:
        title = str(r.get("title", "")).strip()
        text = str(r.get("text", "")).strip()
        dom = str(r.get("domain", "general")).strip()
        if len(title) >= 3 and len(text) >= 120:
            wiki_items.append({
                "domain": "encyclopedia",
                "prompt": f"Explain the {dom} topic '{title}' clearly and accurately.",
                "think": f"Recall core definitions, mechanisms, and canonical facts about {title}.",
                "reply": text[:520],
            })
    RNG.shuffle(wiki_items)
    buckets["encyclopedia"] = wiki_items[:2000]

    return buckets


def main():
    buckets = collect_all()
    train_rows = []
    eval_rows = []
    print("=== Stratified 7-Domain Disjoint Corpus Summary ===")
    for dom, items in buckets.items():
        RNG.shuffle(items)
        n_eval = min(24, max(6, len(items) // 25))
        eval_rows.extend(items[:n_eval])
        train_rows.extend(items[n_eval:])
        print(f"  {dom:16s}: total={len(items):5d} | train={len(items)-n_eval:5d} | unseen_eval={n_eval:3d}")

    RNG.shuffle(train_rows)
    RNG.shuffle(eval_rows)

    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(EVAL_OUT, "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"DONE! Wrote {len(train_rows)} train items -> {TRAIN_OUT}")
    print(f"      Wrote {len(eval_rows)} strictly unseen eval items -> {EVAL_OUT}")


if __name__ == "__main__":
    main()
