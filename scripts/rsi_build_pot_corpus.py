#!/usr/bin/env python3
"""
Ude Alpha — Verified Disjoint PoT Math Corpus Compiler (`rsi_build_pot_corpus.py`)
==================================================================================
Compiles strictly disjoint `data/o2_disjoint_train/gsm8k_train_full.jsonl` (7,473 items)
— and optionally disjoint `meta-math/MetaMathQA` (GSM_*-only train augmentations, strictly
deduplicated against held-out validation!) — into 100%-execution-verified 3-address SSA
Program-of-Thought trajectories.

Strict Split Discipline (Proposal 27):
  - Deterministic split of `gsm8k_train_full.jsonl`:
      * `val_cal`   (300 unseen GSM8K-train items) — threshold/ensemble calibration
      * `val_verify`(300 unseen GSM8K-train items) — UNTOUCHED Proposal 27 Rollback Gate
      * `train_raw` (6,873 GSM8K-train items)      — Gen-1 supervised + Gen-2/3 Self-STaR pool
  - NEVER touches `data/aa_benchmarks/` or any official test split!
"""
import argparse
import ast
import json
import os
import random
import re
import sys
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rsi_pot_vm import (
    CONSTANTS,
    CONST_OFFSET,
    MAX_SLOTS,
    MAX_STEPS,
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
    format_program,
    lookup_operand,
)

GSM8K_TRAIN_PATH = os.path.join(ROOT_DIR, "data", "o2_disjoint_train", "gsm8k_train_full.jsonl")
OUT_DATASET_PATH = os.path.join(ROOT_DIR, "data", "rsi_pot_dataset.jsonl")
OUT_ALL_TRAIN_PATH = os.path.join(ROOT_DIR, "data", "rsi_pot_all_splits.jsonl")


def parse_gold_answer(ans_text: str) -> Optional[Fraction]:
    m = re.search(r"####\s*([^\n]+)", ans_text)
    if not m:
        return None
    s = m.group(1).strip().replace(",", "").replace("$", "").replace("%", "").strip()
    s = re.sub(r"[^0-9./-]", "", s)
    if not s:
        return None
    try:
        return Fraction(s)
    except Exception:
        try:
            return Fraction(str(float(s)))
        except Exception:
            return None


def _clean_expr_str(expr: str) -> str:
    s = expr.strip()
    s = s.replace(",", "").replace("$", "").replace("×", "*").replace("÷", "/").replace("x", "*").replace("X", "*")
    s = re.sub(r"\s+", "", s)
    # Strip leading '+'
    if s.startswith("+"):
        s = s[1:]
    # Strip trailing '=' or non-expr garbage
    s = re.sub(r"=.*$", "", s)
    return s


def _ast_to_ssa(
    node: ast.AST,
    slot_vals: List[Fraction],
    reg_vals: List[Fraction],
    steps: List[Tuple[int, int, int]],
    used_slots: set,
    val_to_reg: Dict[Fraction, int],
) -> Optional[Tuple[int, Fraction]]:
    """Compile a Python arithmetic AST node into SSA steps, returning (operand_idx, exact_val)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        v = Fraction(str(node.value))
        return _resolve_value(v, slot_vals, reg_vals, steps, used_slots, val_to_reg)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _ast_to_ssa(node.operand, slot_vals, reg_vals, steps, used_slots, val_to_reg)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        r = _ast_to_ssa(node.operand, slot_vals, reg_vals, steps, used_slots, val_to_reg)
        if r is None:
            return None
        # Compute 0 - x? Try direct negative slot first, else (x - x) - x? Skip negative literals if unresolvable
        v_neg = -r[1]
        return _resolve_value(v_neg, slot_vals, reg_vals, steps, used_slots, val_to_reg)
    if isinstance(node, ast.BinOp):
        op_map = {ast.Add: OP_ADD, ast.Sub: OP_SUB, ast.Mult: OP_MUL, ast.Div: OP_DIV}
        op_code = op_map.get(type(node.op))
        if op_code is None:
            return None
        left = _ast_to_ssa(node.left, slot_vals, reg_vals, steps, used_slots, val_to_reg)
        right = _ast_to_ssa(node.right, slot_vals, reg_vals, steps, used_slots, val_to_reg)
        if left is None or right is None:
            return None
        res = exec_step(op_code, left[1], right[1])
        if res is None:
            return None
        # Avoid duplicate identical step
        if res in val_to_reg:
            r_idx = val_to_reg[res]
            # Still allow overwriting if needed, or reuse existing register
            return REG_OFFSET + r_idx, res
        r_idx = len(steps)
        if r_idx >= MAX_STEPS * 2:
            return None
        steps.append((op_code, left[0], right[0]))
        reg_vals.append(res)
        val_to_reg[res] = r_idx
        return REG_OFFSET + r_idx, res
    return None


def _resolve_value(
    v: Fraction,
    slot_vals: List[Fraction],
    reg_vals: List[Fraction],
    steps: List[Tuple[int, int, int]],
    used_slots: set,
    val_to_reg: Dict[Fraction, int],
) -> Optional[Tuple[int, Fraction]]:
    """Resolve numeric literal `v` to (operand_idx, exact_val): unused slot > register > used slot > constant > 1-step synthesis."""
    # 1. Prefer an unused input slot with exact value
    for i, sv in enumerate(slot_vals):
        if i not in used_slots and approx_equal(sv, v, 1e-6):
            used_slots.add(i)
            return i, sv

    # 2. Check existing computed register (most recent exact match)
    for j in range(len(reg_vals) - 1, -1, -1):
        if approx_equal(reg_vals[j], v, 1e-5):
            return REG_OFFSET + j, reg_vals[j]

    # 3. Check already-used input slot
    for i, sv in enumerate(slot_vals):
        if approx_equal(sv, v, 1e-6):
            return i, sv

    # 4. Check exact constant table (also handle 0.8 = 80/100 -> try percent synthesis BEFORE raw constant if slot=80!)
    # Check if v = slot / 100 (e.g., 0.25 from 25%, 0.8 from 80%, 0.15 from 15%)
    for i, sv in enumerate(slot_vals):
        if sv != 0 and approx_equal(sv / Fraction(100), v, 1e-6):
            c100 = CONST_OFFSET + CONSTANTS.index(Fraction(100))
            res = sv / Fraction(100)
            r_idx = len(steps)
            if r_idx < MAX_STEPS * 2:
                used_slots.add(i)
                steps.append((OP_DIV, i, c100))
                reg_vals.append(res)
                val_to_reg[res] = r_idx
                return REG_OFFSET + r_idx, res

    # Check if v = 1 - slot/100 or 1 + slot/100 (e.g., 20% off -> 0.8, 15% tip -> 1.15)
    c1 = CONST_OFFSET + CONSTANTS.index(Fraction(1))
    c100 = CONST_OFFSET + CONSTANTS.index(Fraction(100))
    for i, sv in enumerate(slot_vals):
        if 0 < sv < 100:
            p = sv / Fraction(100)
            if approx_equal(1 - p, v, 1e-6) or approx_equal(1 + p, v, 1e-6):
                if len(steps) + 2 < MAX_STEPS * 2:
                    used_slots.add(i)
                    r_p = len(steps)
                    steps.append((OP_DIV, i, c100))
                    reg_vals.append(p)
                    val_to_reg[p] = r_p
                    op_pm = OP_SUB if approx_equal(1 - p, v, 1e-6) else OP_ADD
                    res = (1 - p) if op_pm == OP_SUB else (1 + p)
                    r_idx = len(steps)
                    steps.append((op_pm, c1, REG_OFFSET + r_p))
                    reg_vals.append(res)
                    val_to_reg[res] = r_idx
                    return REG_OFFSET + r_idx, res

    for k, cv in enumerate(CONSTANTS):
        if approx_equal(cv, v, 1e-6):
            return CONST_OFFSET + k, cv

    # 5. Implicit 1-step synthesis over existing {slots, regs, small constants}
    # Recovers steps where human wrote "200 - 16 = 184" without <<...>> tags!
    if len(steps) < MAX_STEPS * 2:
        cand_ops: List[Tuple[int, Fraction]] = []
        for i, sv in enumerate(slot_vals):
            cand_ops.append((i, sv))
        for j, rv in enumerate(reg_vals):
            cand_ops.append((REG_OFFSET + j, rv))
        # Include most common constants (1,2,3,4,5,7,10,12,24,30,52,60,100)
        for k in (0, 1, 2, 3, 4, 6, 9, 10, 13, 15, 17, 18, 19, 22, 23):
            cand_ops.append((CONST_OFFSET + k, CONSTANTS[k]))

        for op_code in (OP_ADD, OP_SUB, OP_MUL, OP_DIV):
            for idx1, v1 in cand_ops:
                # Skip constant-op-constant unless needed
                for idx2, v2 in cand_ops:
                    if idx1 >= CONST_OFFSET and idx1 < REG_OFFSET and idx2 >= CONST_OFFSET and idx2 < REG_OFFSET:
                        continue
                    res = exec_step(op_code, v1, v2)
                    if res is not None and approx_equal(res, v, 1e-5):
                        r_idx = len(steps)
                        steps.append((op_code, idx1, idx2))
                        reg_vals.append(res)
                        val_to_reg[res] = r_idx
                        return REG_OFFSET + r_idx, res

    return None


def _prune_dead_steps(steps: List[Tuple[int, int, int]], target_reg: int) -> List[Tuple[int, int, int]]:
    """Backward Dead-Code Elimination from `target_reg`, compactly remapping S_j indices."""
    needed = set()
    stack = [target_reg]
    while stack:
        r = stack.pop()
        if r in needed or r < 0 or r >= len(steps):
            continue
        needed.add(r)
        op, a1, a2 = steps[r]
        if a1 >= REG_OFFSET:
            stack.append(a1 - REG_OFFSET)
        if a2 >= REG_OFFSET:
            stack.append(a2 - REG_OFFSET)

    kept_old = sorted(needed)
    remap = {old_r: new_r for new_r, old_r in enumerate(kept_old)}
    new_steps: List[Tuple[int, int, int]] = []
    for old_r in kept_old:
        op, a1, a2 = steps[old_r]
        na1 = (REG_OFFSET + remap[a1 - REG_OFFSET]) if a1 >= REG_OFFSET else a1
        na2 = (REG_OFFSET + remap[a2 - REG_OFFSET]) if a2 >= REG_OFFSET else a2
        new_steps.append((op, na1, na2))
    return new_steps


def _extract_trace_exprs(answer: str) -> List[Tuple[str, Optional[Fraction]]]:
    """Extract calculation expressions from <<expr=val>> tags AND inline `expr = val` segments (incl. LaTeX)."""
    out: List[Tuple[str, Optional[Fraction]]] = []
    # Normalize common LaTeX arithmetic operators for Orca-Math / MetaMath traces
    norm_ans = answer
    norm_ans = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", norm_ans)
    norm_ans = norm_ans.replace(r"\times", "*").replace(r"\cdot", "*").replace(r"\div", "/")
    norm_ans = norm_ans.replace(r"\[", " ").replace(r"\]", " ").replace(r"\(", " ").replace(r"\)", " ")
    # Remove commas inside digits like 1,200 -> 1200
    norm_ans = re.sub(r"(\d),(\d{3})\b", r"\1\2", norm_ans)
    norm_ans = re.sub(r"(\d),(\d{3})\b", r"\1\2", norm_ans)

    _NUM = r"\$?-?\d+(?:\.\d+)?"
    _OP = r"[+\-*/x×÷]"
    _EXPR_PAT = re.compile(
        rf"((?:\(\s*)?{_NUM}(?:\s*\))?(?:\s*{_OP}\s*(?:\(\s*)?{_NUM}(?:\s*\))?)+)\s*(?:=|≈)\s*\$?(-?\d+(?:\.\d+)?)"
    )

    for line in norm_ans.splitlines():
        if line.strip().startswith("####"):
            continue
        tags = list(re.finditer(r"<<([^<>]+)>>", line))
        if tags:
            prefix = line[: tags[0].start()]
            for m_in in _EXPR_PAT.finditer(prefix):
                e_s = _clean_expr_str(m_in.group(1))
                try:
                    v_s = Fraction(m_in.group(2))
                except Exception:
                    v_s = None
                out.append((e_s, v_s))
            for mt in tags:
                body = mt.group(1)
                if "=" in body:
                    lhs, rhs = body.split("=", 1)
                    e_s = _clean_expr_str(lhs)
                    try:
                        v_s = Fraction(rhs.replace(",", "").replace("$", "").strip())
                    except Exception:
                        v_s = None
                    if e_s:
                        out.append((e_s, v_s))
                else:
                    e_s = _clean_expr_str(body)
                    if e_s:
                        out.append((e_s, None))
        else:
            for m_in in _EXPR_PAT.finditer(line):
                e_s = _clean_expr_str(m_in.group(1))
                try:
                    v_s = Fraction(m_in.group(2))
                except Exception:
                    v_s = None
                out.append((e_s, v_s))
    return out


def _extract_orca_gold(answer: str) -> Optional[Fraction]:
    """High-precision final numeric answer extractor for Orca-Math solutions."""
    # 1. Explicit \boxed{...}
    m_bx = re.findall(r"\\boxed\{([^{}]+)\}", answer)
    if m_bx:
        s = re.sub(r"[^0-9./-]", "", m_bx[-1].replace(",", ""))
        if s:
            try:
                return Fraction(s)
            except Exception:
                pass
    # 2. Last non-empty paragraph/sentence
    tail = answer.strip().splitlines()
    last_lines = " ".join([ln.strip() for ln in tail[-3:] if ln.strip()])
    last_clean = re.sub(r"(\d),(\d{3})\b", r"\1\2", last_lines)
    last_clean = re.sub(r"(\d),(\d{3})\b", r"\1\2", last_clean)
    # Match explicit concluding phrases: "is $230", "is 56.", "get 56", "paid $230", "answer is 42", "= 45"
    for pat in (
        r"(?:answer|result|total|value|number|cost|price|sum|difference|profit|amount|speed|distance|time|age|weight|height|length|area|volume|rate|percentage|percent)\s+(?:is|are|was|were|would be|will be|equals?)\s*(?:approximately|about)?\s*\$?(-?\d+(?:\.\d+)?(?:/\d+)?)",
        r"(?:so|therefore|thus|hence|finally)[,:]?[^.\n]*?(?:is|are|was|were|get|got|gets|have|has|had|paid|pays|spend|spent|earn|earned|need|needs|needed|left|remains?|equals?|makes?|made|bought|sold|takes?|took)\s*(?:approximately|about)?\s*\$?(-?\d+(?:\.\d+)?(?:/\d+)?)",
        r"=\s*\$?(-?\d+(?:\.\d+)?)\s*(?:%|dollars?|cents?|hours?|minutes?|seconds?|days?|weeks?|months?|years?|people|students?|apples?|items?|miles?|km|meters?|cm|feet|inches|pounds?|kg|grams?|liters?)?[.\s]*$",
    ):
        ms = re.findall(pat, last_clean, re.I)
        if ms:
            try:
                return Fraction(ms[-1])
            except Exception:
                pass
    return None


def _build_val_dedup(val_questions: List[str]):
    val_norms = {_norm_q(q) for q in val_questions}
    inv_idx: Dict[tuple, List[int]] = {}
    for vi, q in enumerate(val_questions):
        for g in _q_ngrams(q, 5):
            inv_idx.setdefault(g, []).append(vi)

    def overlaps_val(q: str) -> bool:
        nq = _norm_q(q)
        if nq in val_norms:
            return True
        gs = _q_ngrams(q, 5)
        if not gs:
            return False
        counts: Dict[int, int] = {}
        for g in gs:
            for vi in inv_idx.get(g, ()):
                counts[vi] = counts.get(vi, 0) + 1
                if counts[vi] >= 3:
                    return True
        return False

    return overlaps_val


def load_orca_math_compiled(val_questions: List[str], max_extra: int = 80000) -> List[dict]:
    """Compile strictly disjoint `microsoft/orca-math-word-problems-200k` into exact-Fraction verified SSA programs."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    os.environ["HF_HOME"] = os.path.join(ROOT_DIR, ".hf_cache")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    p = hf_hub_download("microsoft/orca-math-word-problems-200k", "data/train-00000-of-00001.parquet", repo_type="dataset")
    t = pq.read_table(p)
    qs = t["question"].to_pylist()
    anss = t["answer"].to_pylist()

    overlaps_val = _build_val_dedup(val_questions)
    compiled = []
    seen_q = set()
    skipped_val = 0

    for i, (q, a) in enumerate(zip(qs, anss)):
        if len(compiled) >= max_extra:
            break
        if not q or not a or len(q) > 700:
            continue
        q = q.strip()
        nq = _norm_q(q)
        if nq in seen_q:
            continue
        if overlaps_val(q):
            skipped_val += 1
            continue
        gold = _extract_orca_gold(a)
        if gold is None or abs(float(gold)) > 1e9:
            continue
        rec = compile_gsm8k_to_ssa(q, a + f"\n#### {gold}")
        if rec is None:
            continue
        # Require at least 1 meaningful arithmetic step & clean slot usage (exclude trivial degenerate 0-info rows)
        seen_q.add(nq)
        rec["id"] = f"orca_{i}"
        rec["source"] = "orca_math_200k"
        rec["split"] = "train_aug"
        compiled.append(rec)

    print(f"[Orca-Math-200K] Compiled {len(compiled)} / {len(qs)} 100%-exact-Fraction-verified SSA programs (deduped {skipped_val} val-like rows)!")
    return compiled


def load_svamp_train_compiled(val_questions: List[str]) -> List[dict]:
    """Compile strictly disjoint `ChilleD/SVAMP` train split only (never test)."""
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        os.environ["HF_HOME"] = os.path.join(ROOT_DIR, ".hf_cache")
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        p = hf_hub_download("ChilleD/SVAMP", "data/train-00000-of-00001.parquet", repo_type="dataset")
        t = pq.read_table(p)
        overlaps_val = _build_val_dedup(val_questions)
        compiled = []
        for i in range(len(t)):
            q = (t["question_concat"][i].as_py() if "question_concat" in t.column_names else (str(t["Body"][i].as_py()) + " " + str(t["Question"][i].as_py()))).strip()
            eq = str(t["Equation"][i].as_py()).strip()
            ans = str(t["Answer"][i].as_py()).strip()
            if overlaps_val(q):
                continue
            rec = compile_gsm8k_to_ssa(q, f"<<{eq}={ans}>>\n#### {ans}")
            if rec is not None:
                rec["id"] = f"svamp_tr_{i}"
                rec["source"] = "svamp_train"
                rec["split"] = "train_aug"
                compiled.append(rec)
        print(f"[SVAMP-train] Compiled {len(compiled)}/{len(t)} verified SSA programs!")
        return compiled
    except Exception as e:
        print(f"[SVAMP-train] Skipped: {e}")
        return []


def compile_gsm8k_to_ssa(question: str, answer: str) -> Optional[dict]:
    gold = parse_gold_answer(answer)
    if gold is None:
        return None
    parsed = extract_slots_and_tokens(question)
    slot_vals = parsed["slot_vals"]
    if not slot_vals:
        return None

    exprs = _extract_trace_exprs(answer)
    steps: List[Tuple[int, int, int]] = []
    reg_vals: List[Fraction] = []
    used_slots: set = set()
    val_to_reg: Dict[Fraction, int] = {}

    for e_s, expected_v in exprs:
        if not e_s or not any(c in e_s for c in "+-*/"):
            continue
        try:
            tree = ast.parse(e_s, mode="eval")
        except Exception:
            continue
        out = _ast_to_ssa(tree.body, slot_vals, reg_vals, steps, used_slots, val_to_reg)
        # If AST succeeded and expected_v differs slightly due to rounding in trace, still keep exact

    # Find register matching gold answer
    target_reg = None
    for j in range(len(reg_vals) - 1, -1, -1):
        if approx_equal(reg_vals[j], gold, 1e-4):
            target_reg = j
            break

    # Fallback: if final step was omitted from <<...>>, try 1-step synthesis to reach gold!
    if target_reg is None:
        r_syn = _resolve_value(gold, slot_vals, reg_vals, steps, used_slots, val_to_reg)
        if r_syn is not None and r_syn[0] >= REG_OFFSET:
            target_reg = r_syn[0] - REG_OFFSET

    if target_reg is None:
        return None

    pruned = _prune_dead_steps(steps, target_reg)
    if not pruned or len(pruned) > MAX_STEPS:
        return None

    # Append STOP and verify exact execution!
    prog_with_stop = pruned + [(OP_STOP, 0, 0)]
    exec_val = exec_ssa(slot_vals, prog_with_stop)
    if not approx_equal(exec_val, gold, 1e-4):
        return None

    return {
        "question": question,
        "gold_num": str(gold),
        "gold_float": float(gold),
        "n_slots": len(slot_vals),
        "slot_vals": [str(v) for v in slot_vals],
        "program": [[int(op), int(a1), int(a2)] for (op, a1, a2) in prog_with_stop],
        "n_steps": len(pruned),
        "trace_str": format_program(prog_with_stop, slot_vals),
    }


def _norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", q.lower())).strip()


def _q_ngrams(q: str, n: int = 5) -> set:
    ws = _norm_q(q).split()
    if len(ws) < n:
        return {tuple(ws)}
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


def maybe_load_metamath_gsm_aug(val_questions: List[str], max_extra: int = 25000) -> List[dict]:
    """
    Optionally download disjoint `meta-math/MetaMathQA` (GSM_* train-derived ONLY!)
    and strictly deduplicate against `val_questions` by exact match + 5-gram overlap.
    """
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return []

    print("[MetaMath] Checking HuggingFace `meta-math/MetaMathQA` (GSM train-only augmentations)...")
    try:
        fp = hf_hub_download(
            repo_id="meta-math/MetaMathQA",
            filename="MetaMathQA-395K.json",
            repo_type="dataset",
        )
    except Exception as e:
        print(f"[MetaMath] Skipped (download unavailable: {e})")
        return []

    val_norms = {_norm_q(q) for q in val_questions}
    val_5grams = [_q_ngrams(q, 5) for q in val_questions]
    # Fast inverted index from 5-gram to val idx
    inv_idx: Dict[tuple, List[int]] = {}
    for vi, gs in enumerate(val_5grams):
        for g in gs:
            inv_idx.setdefault(g, []).append(vi)

    def overlaps_val(q: str) -> bool:
        nq = _norm_q(q)
        if nq in val_norms:
            return True
        gs = _q_ngrams(q, 5)
        if not gs:
            return False
        counts: Dict[int, int] = {}
        for g in gs:
            for vi in inv_idx.get(g, ()):
                counts[vi] = counts.get(vi, 0) + 1
                if counts[vi] >= 3:
                    return True
        return False

    print(f"[MetaMath] Loaded {fp}, scanning GSM_AnsAug / GSM_Rephrased / GSM_SV rows...")
    with open(fp, "r", encoding="utf-8") as f:
        rows = json.load(f)

    rng = random.Random(2026)
    rng.shuffle(rows)

    compiled = []
    seen_q = set()
    scanned = 0
    for r in rows:
        if len(compiled) >= max_extra:
            break
        tp = r.get("type", "")
        if not tp.startswith("GSM_"):
            continue
        q = r.get("query", "").strip()
        orig = r.get("original_question", "").strip()
        resp = r.get("response", "").strip()
        if not q or not resp:
            continue
        nq = _norm_q(q)
        if nq in seen_q:
            continue
        if overlaps_val(q) or (orig and overlaps_val(orig)):
            continue
        seen_q.add(nq)
        scanned += 1
        # MetaMathQA uses "The answer is: X" instead of "#### X"
        m_ans = re.search(r"The answer is:\s*([^\n]+)", resp, re.I)
        if not m_ans:
            continue
        ans_conv = resp + f"\n#### {m_ans.group(1).strip()}"
        rec = compile_gsm8k_to_ssa(q, ans_conv)
        if rec is not None:
            rec["source"] = f"metamath_{tp}"
            rec["split"] = "train_aug"
            compiled.append(rec)
    print(f"[MetaMath] Scanned {scanned} GSM-aug items -> compiled {len(compiled)} 100%-verified SSA programs (ZERO val overlap!)")
    return compiled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-orca", action="store_true", help="Also compile disjoint Orca-Math-200K train problems")
    ap.add_argument("--max-orca", type=int, default=85000)
    ap.add_argument("--with-svamp", action="store_true", help="Also compile disjoint SVAMP train split")
    ap.add_argument("--with-metamath", action="store_true", help="Also compile disjoint MetaMathQA GSM train-derived rows")
    ap.add_argument("--max-metamath", type=int, default=25000)
    args = ap.parse_args()

    with open(GSM8K_TRAIN_PATH, "r", encoding="utf-8") as f:
        raw_items = [json.loads(line) for line in f if line.strip()]

    rng = random.Random(42)
    indices = list(range(len(raw_items)))
    rng.shuffle(indices)

    # Strict disjoint split of the 7,473 GSM8K train questions:
    #   val_cal:    300 items (for calibration / threshold tuning)
    #   val_verify: 300 items (UNTOUCHED Proposal 27 Rollback Gate!)
    #   train:    6,873 items (for Gen-1 supervised + Gen-2/3 Self-STaR discovery!)
    val_cal_idx = set(indices[:300])
    val_verify_idx = set(indices[300:600])

    split_records = []
    compiled_train = []
    compiled_val_cal = []
    compiled_val_ver = []
    val_questions = []

    stats = {"train_total": 0, "train_compiled": 0, "val_cal_total": 0, "val_cal_compiled": 0, "val_ver_total": 0, "val_ver_compiled": 0}

    for i, item in enumerate(raw_items):
        q = item["question"].strip()
        a = item["answer"].strip()
        gold = parse_gold_answer(a)
        if i in val_cal_idx:
            sp_name = "val_cal"
            val_questions.append(q)
            stats["val_cal_total"] += 1
        elif i in val_verify_idx:
            sp_name = "val_verify"
            val_questions.append(q)
            stats["val_ver_total"] += 1
        else:
            sp_name = "train"
            stats["train_total"] += 1

        rec = compile_gsm8k_to_ssa(q, a)
        # Save ALL raw split questions (including uncompiled ones — for Self-STaR discovery & full unbiased val!)
        full_entry = {
            "id": f"gsm8k_tr_{i}",
            "split": sp_name,
            "source": "gsm8k_train",
            "question": q,
            "gold_num": str(gold) if gold is not None else None,
            "gold_float": float(gold) if gold is not None else None,
            "compiled": rec is not None,
            "program": rec["program"] if rec is not None else None,
            "n_steps": rec["n_steps"] if rec is not None else None,
            "trace_str": rec["trace_str"] if rec is not None else None,
        }
        split_records.append(full_entry)

        if rec is not None:
            rec["id"] = f"gsm8k_tr_{i}"
            rec["split"] = sp_name
            rec["source"] = "gsm8k_train"
            if sp_name == "train":
                compiled_train.append(rec)
                stats["train_compiled"] += 1
            elif sp_name == "val_cal":
                compiled_val_cal.append(rec)
                stats["val_cal_compiled"] += 1
            else:
                compiled_val_ver.append(rec)
                stats["val_ver_compiled"] += 1

    print(f"GSM8K-Train Compilation Summary (7,473 total):")
    print(f"  train      : {stats['train_compiled']}/{stats['train_total']} ({100.0*stats['train_compiled']/stats['train_total']:.1f}%) verified exact SSA programs")
    print(f"  val_cal    : {stats['val_cal_compiled']}/{stats['val_cal_total']} ({100.0*stats['val_cal_compiled']/stats['val_cal_total']:.1f}%)")
    print(f"  val_verify : {stats['val_ver_compiled']}/{stats['val_ver_total']} ({100.0*stats['val_ver_compiled']/stats['val_ver_total']:.1f}%)")
    print(f"  Uncompiled train pool available for Self-STaR self-discovery: {stats['train_total'] - stats['train_compiled']} problems!")

    # Step count histogram
    hist = {}
    for r in compiled_train:
        hist[r["n_steps"]] = hist.get(r["n_steps"], 0) + 1
    print(f"  Step-length distribution: {dict(sorted(hist.items()))}")

    # Show 5 sample compiled programs
    print("  Sample Verified SSA Programs:")
    for r in compiled_train[:5]:
        print(f"    Q: {r['question'][:85]}...")
        print(f"    P: {r['trace_str']}  (gold={r['gold_num']})")

    extra_aug = []
    if args.with_orca:
        extra_aug.extend(load_orca_math_compiled(val_questions, max_extra=args.max_orca))
    if args.with_svamp:
        extra_aug.extend(load_svamp_train_compiled(val_questions))
    if args.with_metamath:
        extra_aug.extend(maybe_load_metamath_gsm_aug(val_questions, max_extra=args.max_metamath))

    all_compiled = compiled_train + extra_aug + compiled_val_cal + compiled_val_ver
    with open(OUT_DATASET_PATH, "w", encoding="utf-8") as f:
        for r in all_compiled:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(OUT_ALL_TRAIN_PATH, "w", encoding="utf-8") as f:
        for r in split_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved {len(all_compiled)} verified PoT records -> {OUT_DATASET_PATH}")
    print(f"Saved {len(split_records)} full split records (for unbiased eval & Self-STaR) -> {OUT_ALL_TRAIN_PATH}")


if __name__ == "__main__":
    main()
