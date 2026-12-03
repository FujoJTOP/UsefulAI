#!/usr/bin/env python3
"""
Ude Alpha — Exact Rational SSA Program-of-Thought VM & Slot Normalizer (`rsi_pot_vm.py`)
========================================================================================
Shared deterministic runtime for `UseQ-DeltaPoT` (100% Zero-Transformer, Zero-BPE):
  - Extracts ordered numeric slots <N0>..<N15> (digits, currency, %, fractions, spelled-out words)
  - Emits rich per-slot numeric & contextual metadata features
  - Executes 3-address SSA programs `S_t = op(arg1, arg2)` in exact `fractions.Fraction`
  - Guarantees 100% syntactic validity & 0% arithmetic hallucination
"""
import math
import re
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

MAX_SLOTS = 16
MAX_STEPS = 12

# Exact rational constant bank (24 domain-universal mathematical/unit constants)
CONSTANTS: List[Fraction] = [
    Fraction(1), Fraction(2), Fraction(3), Fraction(4), Fraction(5),
    Fraction(6), Fraction(7), Fraction(8), Fraction(9), Fraction(10),
    Fraction(12), Fraction(15), Fraction(20), Fraction(24), Fraction(25),
    Fraction(30), Fraction(50), Fraction(52), Fraction(60), Fraction(100),
    Fraction(365), Fraction(1000), Fraction(1, 2), Fraction(1, 4),
]
NUM_CONSTS = len(CONSTANTS)

# SSA Opcode table
OP_STOP = 0
OP_ADD = 1
OP_SUB = 2
OP_MUL = 3
OP_DIV = 4
OP_NAMES = ["STOP", "ADD", "SUB", "MUL", "DIV"]
NUM_OPS = len(OP_NAMES)

# Unified operand index layout:
#   [0 .. MAX_SLOTS-1]                                -> Input slots N0..N15
#   [MAX_SLOTS .. MAX_SLOTS+NUM_CONSTS-1]             -> Constants C0..C23
#   [MAX_SLOTS+NUM_CONSTS .. MAX_SLOTS+NUM_CONSTS+MAX_STEPS-1] -> Prior SSA registers S0..S11
CONST_OFFSET = MAX_SLOTS
REG_OFFSET = MAX_SLOTS + NUM_CONSTS
TOTAL_OPERANDS = MAX_SLOTS + NUM_CONSTS + MAX_STEPS

# Spelled-out English number words (exclude standalone "one" which is mostly a pronoun; 1 is C0)
_UNITS = {
    "zero": 0, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_UNITS_WITH_ONE = dict(_UNITS, one=1)
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000}

_TIME_UNITS = {
    "second", "seconds", "sec", "minute", "minutes", "min", "hour", "hours", "hr", "hrs",
    "day", "days", "week", "weeks", "month", "months", "year", "years", "decade", "century",
}
_RATE_WORDS = {"per", "each", "every", "hourly", "daily", "weekly", "monthly", "yearly", "annually", "an", "a"}


def _parse_frac_str(s: str) -> Optional[Fraction]:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    if not s:
        return None
    try:
        # Mixed number "2 1/2"
        m_mix = re.fullmatch(r"(-?\d+)\s+(\d+)/(\d+)", s)
        if m_mix:
            w, n, d = int(m_mix.group(1)), int(m_mix.group(2)), int(m_mix.group(3))
            if d == 0:
                return None
            sign = -1 if w < 0 else 1
            return sign * (abs(w) + Fraction(n, d))
        if "/" in s:
            parts = s.split("/")
            if len(parts) == 2 and int(parts[1]) != 0:
                return Fraction(int(parts[0]), int(parts[1]))
            return None
        return Fraction(s)
    except Exception:
        return None


def _match_word_number(tokens: List[str], i: int) -> Tuple[Optional[Fraction], int]:
    """Match compound spelled-out English numbers starting at tokens[i]. Returns (Fraction, consumed)."""
    w0 = tokens[i].lower()
    # Compound hyphenated like "twenty-five"
    if "-" in w0:
        parts = w0.split("-")
        if len(parts) == 2 and parts[0] in _TENS and parts[1] in _UNITS_WITH_ONE:
            return Fraction(_TENS[parts[0]] + _UNITS_WITH_ONE[parts[1]]), 1
        return None, 0

    # "one hundred", "one thousand", "one half", "one third", "one quarter", "one fourth"
    if w0 == "one" and i + 1 < len(tokens):
        w1 = tokens[i + 1].lower()
        if w1 in _SCALES:
            val = _SCALES[w1]
            consumed = 2
            # e.g. "one hundred fifty"
            if w1 == "hundred" and i + 2 < len(tokens):
                sub_v, sub_c = _match_word_number(tokens, i + 2)
                if sub_v is not None and sub_v < 100 and sub_v.denominator == 1:
                    val += int(sub_v)
                    consumed += sub_c
            return Fraction(val), consumed
        frac_words = {"half": 2, "third": 3, "quarter": 4, "fourth": 4, "fifth": 5, "sixth": 6, "eighth": 8, "tenth": 10}
        if w1 in frac_words:
            return Fraction(1, frac_words[w1]), 2
        return None, 0

    # Fractions like "two thirds", "three quarters", "three fourths", "two fifths"
    if w0 in _UNITS and i + 1 < len(tokens):
        w1 = tokens[i + 1].lower()
        frac_pl = {"thirds": 3, "quarters": 4, "fourths": 4, "fifths": 5, "sixths": 6, "sevenths": 7, "eighths": 8, "ninths": 9, "tenths": 10}
        if w1 in frac_pl:
            return Fraction(_UNITS[w0], frac_pl[w1]), 2

    # Standard cardinals: "three", "twenty five", "two hundred", "three hundred forty five"
    if w0 in _UNITS or w0 in _TENS:
        val = _UNITS.get(w0, _TENS.get(w0, 0))
        consumed = 1
        if w0 in _TENS and i + 1 < len(tokens) and tokens[i + 1].lower() in _UNITS_WITH_ONE:
            val += _UNITS_WITH_ONE[tokens[i + 1].lower()]
            consumed += 1
        if i + consumed < len(tokens) and tokens[i + consumed].lower() in _SCALES:
            sc = _SCALES[tokens[i + consumed].lower()]
            val *= sc
            consumed += 1
            if sc == 100 and i + consumed < len(tokens):
                nx = tokens[i + consumed].lower()
                if nx in _TENS or nx in _UNITS_WITH_ONE:
                    v2 = _UNITS_WITH_ONE.get(nx, _TENS.get(nx, 0))
                    consumed += 1
                    if nx in _TENS and i + consumed < len(tokens) and tokens[i + consumed].lower() in _UNITS_WITH_ONE:
                        v2 += _UNITS_WITH_ONE[tokens[i + consumed].lower()]
                        consumed += 1
                    val += v2
        return Fraction(val), consumed

    return None, 0


# Tokenize preserving currency $, %, fractions, decimals, comma-numbers, and hyphen-words
_TOK_RE = re.compile(
    r"\$\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?|\$\s*\d+(?:\.\d+)?"
    r"|\d+\s+\d+/\d+"
    r"|\d+/\d+"
    r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?%?"
    r"|\d+(?:\.\d+)?%?"
    r"|\.\d+%?"
    r"|[A-Za-z]+(?:-[A-Za-z]+)*"
    r"|[%$?!.,;:()]"
)


def extract_slots_and_tokens(question: str) -> Dict:
    """
    Normalizes numeric literals and spelled-out numbers into ordered slots <N0>..<N15>.
    Returns:
      tokens: List[str] (normalized word/symbol tokens with '<N0>', ..., and preserved '$', '%')
      slot_vals: List[Fraction]
      slot_positions: List[int] (index of '<Ni>' in tokens)
      slot_feats: List[List[float]] (10 rich domain features per slot)
      last_sent_start: int (token index where final sentence begins)
    """
    # Split digit-hyphen-word like "120-page", "8-hour", "3-day" cleanly
    q_clean = re.sub(r"(\d)-([A-Za-z])", r"\1 - \2", question)
    raw_toks = _TOK_RE.findall(q_clean)

    tokens: List[str] = []
    slot_vals: List[Fraction] = []
    slot_positions: List[int] = []
    slot_meta: List[dict] = []

    i = 0
    n = len(raw_toks)
    while i < n:
        t = raw_toks[i]
        # Case 1: Digit-based token (currency, mixed frac, frac, comma-num, decimal, percent)
        is_curr = t.startswith("$")
        is_pct = t.endswith("%")
        t_strip = t.lstrip("$").rstrip("%").strip()
        val = None
        is_frac = False
        is_word = False
        consumed = 1

        if t_strip and (t_strip[0].isdigit() or (t_strip[0] == "." and len(t_strip) > 1 and t_strip[1].isdigit())):
            val = _parse_frac_str(t_strip)
            is_frac = "/" in t_strip
            # Check trailing "percent" / "%"
            if not is_pct and i + 1 < n and raw_toks[i + 1].lower() in ("%", "percent", "percentage"):
                is_pct = True
            # Check preceding "$" token
            if not is_curr and tokens and tokens[-1] == "$":
                is_curr = True
            # Check multiplier scale word right after digit: "2 million", "3 thousand", "5 hundred"
            if val is not None and i + 1 < n and raw_toks[i + 1].lower() in _SCALES:
                val = val * _SCALES[raw_toks[i + 1].lower()]
                consumed = 2
        elif t[0].isalpha():
            w_val, w_cons = _match_word_number(raw_toks, i)
            if w_val is not None:
                val = w_val
                is_word = True
                is_frac = w_val.denominator != 1
                consumed = w_cons
                if i + consumed < n and raw_toks[i + consumed].lower() in ("%", "percent", "percentage"):
                    is_pct = True
                if tokens and tokens[-1] == "$":
                    is_curr = True

        if val is not None and len(slot_vals) < MAX_SLOTS:
            if is_curr and (not tokens or tokens[-1] != "$"):
                tokens.append("$")
            idx = len(slot_vals)
            pos = len(tokens)
            tokens.append(f"<N{idx}>")
            slot_vals.append(val)
            slot_positions.append(pos)
            # Inspect next 2 raw tokens for unit/rate cues
            nxt = [raw_toks[j].lower() for j in range(i + consumed, min(n, i + consumed + 3))]
            prv = [raw_toks[j].lower() for j in range(max(0, i - 2), i)]
            has_time = any(w in _TIME_UNITS for w in nxt)
            has_rate = any(w in _RATE_WORDS for w in nxt[:2]) or any(w in ("per", "each", "every") for w in prv)
            slot_meta.append({
                "val": val,
                "is_curr": is_curr,
                "is_pct": is_pct,
                "is_frac": is_frac,
                "is_word": is_word,
                "has_time": has_time,
                "has_rate": has_rate,
            })
            if is_pct and (i + consumed >= n or raw_toks[i + consumed] != "%"):
                tokens.append("%")
        else:
            tokens.append(t.lower())
        i += consumed

    # Locate start of final sentence (usually the question "How many ...?")
    last_sent_start = 0
    for idx in range(len(tokens) - 2, -1, -1):
        if tokens[idx] in (".", "?", "!"):
            last_sent_start = idx + 1
            break

    total_toks = max(1, len(tokens))
    slot_feats: List[List[float]] = []
    for k, m in enumerate(slot_meta):
        v_f = float(m["val"])
        pos = slot_positions[k]
        slot_feats.append([
            math.log1p(abs(v_f)) / 10.0,
            1.0 if m["val"].denominator == 1 else 0.0,
            1.0 if m["is_curr"] else 0.0,
            1.0 if m["is_pct"] else 0.0,
            1.0 if m["is_frac"] else 0.0,
            1.0 if m["is_word"] else 0.0,
            1.0 if m["has_time"] else 0.0,
            1.0 if m["has_rate"] else 0.0,
            pos / total_toks,
            1.0 if pos >= last_sent_start else 0.0,
        ])

    return {
        "tokens": tokens,
        "slot_vals": slot_vals,
        "slot_positions": slot_positions,
        "slot_feats": slot_feats,
        "last_sent_start": last_sent_start,
    }


def val_to_feats(val: Optional[Fraction], max_slot_val: float = 1.0) -> List[float]:
    """Live numeric execution feedback features (8-dim) for step register S_t."""
    if val is None:
        return [0.0] * 8
    vf = float(val)
    denom = val.denominator
    return [
        math.log1p(abs(vf)) / 10.0,
        1.0 if vf > 0 else (-1.0 if vf < 0 else 0.0),
        1.0 if vf == 0 else 0.0,
        1.0 if vf < 0 else 0.0,
        1.0 if denom == 1 else 0.0,
        1.0 if denom in (2, 4, 5, 10, 20, 25, 50, 100) else 0.0,
        math.tanh(vf / max(1.0, max_slot_val)),
        1.0 if abs(vf) > 1e7 else 0.0,
    ]


def lookup_operand(idx: int, slot_vals: List[Fraction], reg_vals: List[Fraction]) -> Optional[Fraction]:
    if 0 <= idx < MAX_SLOTS:
        return slot_vals[idx] if idx < len(slot_vals) else None
    if CONST_OFFSET <= idx < REG_OFFSET:
        return CONSTANTS[idx - CONST_OFFSET]
    r_idx = idx - REG_OFFSET
    if 0 <= r_idx < len(reg_vals):
        return reg_vals[r_idx]
    return None


def exec_step(op: int, a: Optional[Fraction], b: Optional[Fraction]) -> Optional[Fraction]:
    if a is None or b is None:
        return None
    if op == OP_ADD:
        res = a + b
    elif op == OP_SUB:
        res = a - b
    elif op == OP_MUL:
        res = a * b
    elif op == OP_DIV:
        if b == 0:
            return None
        res = a / b
    else:
        return None
    # Guard against runaway rational denominators or huge magnitudes
    if abs(res.numerator) > 10**18 or res.denominator > 10**12:
        return None
    return res


def exec_ssa(slot_vals: List[Fraction], program: List[Tuple[int, int, int]]) -> Optional[Fraction]:
    """Execute a sequence of (op, arg1, arg2) SSA instructions in exact Fraction arithmetic."""
    regs: List[Fraction] = []
    for op, a1, a2 in program:
        if op == OP_STOP:
            break
        v1 = lookup_operand(a1, slot_vals, regs)
        v2 = lookup_operand(a2, slot_vals, regs)
        res = exec_step(op, v1, v2)
        if res is None:
            return None
        regs.append(res)
    return regs[-1] if regs else None


def format_operand(idx: int) -> str:
    if 0 <= idx < MAX_SLOTS:
        return f"N{idx}"
    if CONST_OFFSET <= idx < REG_OFFSET:
        c = CONSTANTS[idx - CONST_OFFSET]
        return f"C({c})"
    return f"S{idx - REG_OFFSET}"


def format_program(program: List[Tuple[int, int, int]], slot_vals: Optional[List[Fraction]] = None) -> str:
    lines = []
    regs: List[Fraction] = []
    sym = {OP_ADD: "+", OP_SUB: "-", OP_MUL: "*", OP_DIV: "/"}
    for t, (op, a1, a2) in enumerate(program):
        if op == OP_STOP:
            break
        s = f"S{t} = {format_operand(a1)} {sym[op]} {format_operand(a2)}"
        if slot_vals is not None:
            v = exec_step(op, lookup_operand(a1, slot_vals, regs), lookup_operand(a2, slot_vals, regs))
            if v is not None:
                regs.append(v)
                vf = float(v)
                vs = str(v.numerator) if v.denominator == 1 else f"{vf:.4g}"
                s += f" = {vs}"
        lines.append(s)
    return "; ".join(lines)


def format_answer_fraction(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    vf = float(val)
    if abs(vf - round(vf)) < 1e-9:
        return str(int(round(vf)))
    # Clean decimal representation if terminating (e.g. .5, .25, .75, .2)
    s = f"{vf:.6f}".rstrip("0").rstrip(".")
    return s


def approx_equal(a: Optional[Fraction], b: Optional[Fraction], tol: float = 1e-4) -> bool:
    if a is None or b is None:
        return False
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    except Exception:
        return False
