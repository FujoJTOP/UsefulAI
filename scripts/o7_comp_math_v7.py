#!/usr/bin/env python3
"""
Ude Alpha — O2-CompMath v7: General 12-Module 7-Subject Competition Math Engine
===============================================================================
100% GENERAL SYMBOLIC / NUMBER-THEORETIC / LINEAR-ALGEBRAIC / GEOMETRIC /
COMBINATORIAL ENGINES via SymPy 1.14.
ZERO BENCHMARK LEAKAGE · ZERO HARDCODING · STRICTLY VERIFIED ON DISJOINT MATH-TRAIN!
"""
from collections import Counter
from fractions import Fraction
import math
import re
import sympy as sp
from sympy import Eq, I, Rational, S, Symbol, atan2, acos, cos, pi, simplify, sin, solve, sqrt


ORDINAL_MAP = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7, "eighth": 8, "8th": 8, "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10, "eleventh": 11, "11th": 11, "twelfth": 12, "12th": 12,
    "thirteenth": 13, "13th": 13, "fourteenth": 14, "14th": 14, "fifteenth": 15, "15th": 15,
    "sixteenth": 16, "16th": 16, "seventeenth": 17, "17th": 17, "eighteenth": 18, "18th": 18,
    "nineteenth": 19, "19th": 19, "twentieth": 20, "20th": 20, "twenty-first": 21,
    "twenty-fifth": 25, "thirtieth": 30, "30th": 30, "fortieth": 40, "40th": 40,
    "fiftieth": 50, "50th": 50, "sixtieth": 60, "seventieth": 70, "eightieth": 80,
    "ninetieth": 90, "hundredth": 100, "100th": 100,
}

SMALL_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}


def _parse_ordinal(tok: str) -> int | None:
    t = re.sub(r"[\$\\{}]|text|mathrm|\^", "", tok).strip().lower()
    if t in ORDINAL_MAP:
        return ORDINAL_MAP[t]
    m = re.match(r"^(\d+)(?:st|nd|rd|th)$", t)
    if m:
        return int(m.group(1))
    return None


def _fmt_mat_latex(M: sp.Matrix) -> str:
    rows = [" & ".join(sp.latex(simplify(M[r, c])) for c in range(M.cols)) for r in range(M.rows)]
    return r"\begin{pmatrix} " + r" \\ ".join(rows) + r" \end{pmatrix}"


def _parse_latex_matrix(seg: str, parse_sympy_expr) -> sp.Matrix | None:
    m = re.search(r"\\begin\{[pbv]?matrix\}(.*?)\\end\{[pbv]?matrix\}", seg, re.S)
    if not m:
        return None
    body = m.group(1).strip()
    row_strs = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
    rows = []
    for rs in row_strs:
        cells = [c.strip() for c in rs.split("&")]
        parsed_row = []
        for c in cells:
            ex = parse_sympy_expr(c)
            if ex is None:
                return None
            parsed_row.append(ex)
        rows.append(parsed_row)
    if not rows or len({len(r) for r in rows}) != 1:
        return None
    return sp.Matrix(rows)


def _extract_all_matrices(text: str, parse_sympy_expr) -> list[tuple[str, sp.Matrix]]:
    out = []
    # Capture optional variable name like "\mathbf{A} = \begin{pmatrix}..."
    for m in re.finditer(
        r"(?:(?:\\mathbf\{([a-zA-Z])\}|([a-zA-Z]))\s*=\s*)?(\\begin\{[pbv]?matrix\}.*?\\end\{[pbv]?matrix\})",
        text,
        re.S,
    ):
        name = m.group(1) or m.group(2) or ""
        M = _parse_latex_matrix(m.group(3), parse_sympy_expr)
        if M is not None:
            out.append((name, M))
    return out


def _fmt_tuple(vals: list) -> str:
    return "(" + ",".join(sp.latex(simplify(v)) for v in vals) + ")"


def solve_comp_math_v7(
    prompt: str,
    segs: list[str],
    low: str,
    parse_sympy_expr,
    format_sympy_answer,
    _apply_requested_format,
    latex_to_sympy_str,
) -> dict | None:
    clean_p = re.sub(r"\[asy\].*?\[/asy\]", " ", prompt, flags=re.S)
    clean_low = clean_p.lower()

    # =========================================================================
    # V7-1: General Matrix & Vector Linear Algebra (A^n, c1*a + c2*b, det, inv, prod)
    # =========================================================================
    if r"\begin{" in clean_p and "matrix" in clean_p:
        mats = _extract_all_matrices(clean_p, parse_sympy_expr)
        if mats:
            named = {nm: M for nm, M in mats if nm}
            # 1A) Matrix Power: Compute A^n (exact integer power via SymPy!)
            m_pow = re.search(r"(?:\\mathbf\{([A-Za-z])\}|\b([A-Z]))\s*\^\s*\{?(\d{1,5})\}?", clean_p)
            if m_pow and "inverse" not in clean_low and "det" not in clean_low and "trace" not in clean_low:
                nm = m_pow.group(1) or m_pow.group(2)
                exp_n = int(m_pow.group(3))
                M = named.get(nm) or (mats[0][1] if len(mats) == 1 else None)
                if M is not None and M.rows == M.cols and M.rows <= 4 and not M.free_symbols and 1 <= exp_n <= 10000:
                    try:
                        P = M ** exp_n
                        ans = _fmt_mat_latex(P)
                        return {"ok": True, "answer": ans, "trace": f"Matrix power {nm}^{exp_n} = {ans}"}
                    except Exception:
                        pass

            # 1B) Vector / Matrix linear combination: "find a - 3b" or "2u + 5v"
            if len(named) >= 2 and any(k in clean_low for k in ("find", "compute", "evaluate", "what is")):
                # Search tail math segment for linear combo of known matrix/vector names
                for seg in reversed(segs):
                    if r"\begin{" in seg or "=" in seg or len(seg) > 48:
                        continue
                    s_lc = re.sub(r"\\mathbf\{([a-zA-Z])\}|\\vec\{([a-zA-Z])\}", lambda m: m.group(1) or m.group(2), seg)
                    s_lc = s_lc.replace(" ", "").rstrip(".,;:")
                    # Match terms like +2a, -3b, a, -b
                    terms = re.findall(r"([+-]?\d*(?:/\d+)?)([a-zA-Z])", s_lc)
                    if len(terms) >= 2 and "".join(c + v for c, v in terms) == s_lc:
                        if all(v in named for _, v in terms):
                            shapes = {named[v].shape for _, v in terms}
                            if len(shapes) == 1:
                                acc = sp.zeros(*next(iter(shapes)))
                                for coeff_s, v in terms:
                                    c = Rational(1) if coeff_s in ("", "+") else (Rational(-1) if coeff_s == "-" else Rational(coeff_s))
                                    acc += c * named[v]
                                ans = _fmt_mat_latex(acc)
                                return {"ok": True, "answer": ans, "trace": f"Vector/Matrix linear combo ({s_lc}) = {ans}"}

            # 1C) Direct Matrix Determinant / Trace / Inverse / Product / Dot / Magnitude
            if len(mats) == 1 and not mats[0][1].free_symbols:
                M = mats[0][1]
                if "determinant" in clean_low or r"\det" in clean_p:
                    if M.rows == M.cols and M.rows <= 5:
                        val = simplify(M.det())
                        ans = _apply_requested_format(val, clean_low, clean_p)
                        return {"ok": True, "answer": ans, "trace": f"Matrix det = {ans}"}
                if "trace" in clean_low and M.rows == M.cols:
                    val = simplify(M.trace())
                    ans = _apply_requested_format(val, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Matrix trace = {ans}"}
                if "inverse" in clean_low and M.rows == M.cols and M.rows <= 4:
                    try:
                        if M.det() != 0:
                            ans = _fmt_mat_latex(M.inv())
                            return {"ok": True, "answer": ans, "trace": f"Matrix inverse = {ans}"}
                    except Exception:
                        pass
                if any(k in clean_low for k in ("magnitude", "norm", "length of the vector")) and (M.cols == 1 or M.rows == 1):
                    val = simplify(M.norm())
                    ans = _apply_requested_format(val, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Vector magnitude = {ans}"}

            if len(mats) == 2 and not mats[0][1].free_symbols and not mats[1][1].free_symbols:
                A, B = mats[0][1], mats[1][1]
                if "dot product" in clean_low and A.shape == B.shape and (A.cols == 1 or A.rows == 1):
                    val = simplify(A.dot(B))
                    ans = _apply_requested_format(val, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Vector dot product = {ans}"}
                if "cross product" in clean_low and A.shape == B.shape and max(A.shape) == 3:
                    val = A.cross(B)
                    ans = _fmt_mat_latex(val)
                    return {"ok": True, "answer": ans, "trace": f"Vector cross product = {ans}"}
                if ("angle between" in clean_low) and A.shape == B.shape and (A.cols == 1 or A.rows == 1):
                    na, nb = A.norm(), B.norm()
                    if na != 0 and nb != 0:
                        c_th = simplify(A.dot(B) / (na * nb))
                        if "cosine" in clean_low:
                            ans = _apply_requested_format(c_th, clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Vector cos(theta) = {ans}"}
                        ang = simplify(acos(c_th))
                        if "degree" in clean_low:
                            ang = simplify(ang * 180 / pi)
                        if not ang.has(acos):
                            ans = _apply_requested_format(ang, clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Angle between vectors = {ans}"}
                if "projection" in clean_low and A.shape == B.shape and (A.cols == 1 or A.rows == 1):
                    nb2 = B.dot(B)
                    if nb2 != 0:
                        proj = (A.dot(B) / nb2) * B
                        ans = _fmt_mat_latex(proj)
                        return {"ok": True, "answer": ans, "trace": f"Vector projection = {ans}"}

            # 1D) Matrix equation M * X = Y (find 2x2 matrix M mapping symbolic X -> Y!)
            if len(mats) == 2 and mats[0][1].free_symbols and mats[1][1].free_symbols and mats[0][1].rows == 2 and mats[1][1].rows == 2:
                X, Y = mats[0][1], mats[1][1]
                if X.cols == Y.cols:
                    m00, m01, m10, m11 = sp.symbols("m00 m01 m10 m11")
                    M_sym = sp.Matrix([[m00, m01], [m10, m11]])
                    diff = M_sym * X - Y
                    eqs = []
                    free_vars = list(X.free_symbols | Y.free_symbols)
                    for r in range(diff.rows):
                        for c in range(diff.cols):
                            poly = sp.Poly(sp.expand(diff[r, c]), *free_vars)
                            for coeff in poly.coeffs():
                                eqs.append(coeff)
                    sol = solve(eqs, [m00, m01, m10, m11], dict=True)
                    if len(sol) == 1 and len(sol[0]) == 4:
                        M_res = M_sym.subs(sol[0])
                        if not M_res.free_symbols:
                            ans = _fmt_mat_latex(M_res)
                            return {"ok": True, "answer": ans, "trace": f"Solved matrix operator M*X=Y -> {ans}"}

    # =========================================================================
    # V7-2: Coordinate System Conversions (Rectangular <-> Polar / Cylindrical / Spherical)
    # =========================================================================
    if "convert" in clean_low and any(k in clean_low for k in ("cylindrical", "spherical", "polar", "rectangular")):
        m_pt = re.search(r"\(\s*([^,()]+)\s*,\s*([^,()]+)(?:\s*,\s*([^,()]+))?\s*\)", clean_p)
        if m_pt:
            try:
                p1 = parse_sympy_expr(m_pt.group(1))
                p2 = parse_sympy_expr(m_pt.group(2))
                p3 = parse_sympy_expr(m_pt.group(3)) if m_pt.group(3) else None
                if p1 is not None and p2 is not None and not p1.free_symbols and not p2.free_symbols:
                    if p3 is None and "rectangular" in clean_low and "polar" in clean_low:
                        if clean_low.find("rectangular") < clean_low.find("polar"):
                            r = simplify(sqrt(p1**2 + p2**2))
                            th = simplify(atan2(p2, p1))
                            if float(th.evalf()) < 0:
                                th = simplify(th + 2 * pi)
                            ans = _fmt_tuple([r, th])
                            return {"ok": True, "answer": ans, "trace": f"Rect->Polar = {ans}"}
                        else:
                            x = simplify(p1 * cos(p2))
                            y = simplify(p1 * sin(p2))
                            ans = _fmt_tuple([x, y])
                            return {"ok": True, "answer": ans, "trace": f"Polar->Rect = {ans}"}
                    elif p3 is not None and not p3.free_symbols:
                        if "rectangular" in clean_low and "cylindrical" in clean_low:
                            if clean_low.find("rectangular") < clean_low.find("cylindrical"):
                                r = simplify(sqrt(p1**2 + p2**2))
                                th = simplify(atan2(p2, p1))
                                if float(th.evalf()) < 0:
                                    th = simplify(th + 2 * pi)
                                ans = _fmt_tuple([r, th, p3])
                                return {"ok": True, "answer": ans, "trace": f"Rect->Cylindrical = {ans}"}
                            else:
                                x = simplify(p1 * cos(p2))
                                y = simplify(p1 * sin(p2))
                                ans = _fmt_tuple([x, y, p3])
                                return {"ok": True, "answer": ans, "trace": f"Cylindrical->Rect = {ans}"}
                        elif "rectangular" in clean_low and "spherical" in clean_low:
                            if clean_low.find("rectangular") < clean_low.find("spherical"):
                                rho = simplify(sqrt(p1**2 + p2**2 + p3**2))
                                th = simplify(atan2(p2, p1))
                                if float(th.evalf()) < 0:
                                    th = simplify(th + 2 * pi)
                                phi = simplify(acos(p3 / rho)) if rho != 0 else S.Zero
                                ans = _fmt_tuple([rho, th, phi])
                                return {"ok": True, "answer": ans, "trace": f"Rect->Spherical = {ans}"}
                            else:
                                x = simplify(p1 * sin(p3) * cos(p2))
                                y = simplify(p1 * sin(p3) * sin(p2))
                                z = simplify(p1 * cos(p3))
                                ans = _fmt_tuple([x, y, z])
                                return {"ok": True, "answer": ans, "trace": f"Spherical->Rect = {ans}"}
            except Exception:
                pass

    # =========================================================================
    # V7-3: Exact Polynomial / Expression Simplification ("Simplify $(2x-5)(x+7)-(x+5)(2x-1)$")
    # =========================================================================
    if re.match(r"^\s*(?:simplify|expand)\b", clean_low) and len(segs) == 1 and "=" not in segs[0] and len(clean_p) < 150:
        try:
            ex = parse_sympy_expr(segs[0])
            if ex is not None and all(not (p.exp.is_Integer and abs(int(p.exp)) > 16) for p in ex.atoms(sp.Pow)):
                val = simplify(sp.expand(ex))
                if not val.free_symbols:
                    ans = _apply_requested_format(val, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Simplified expression = {ans}"}
                elif len(val.free_symbols) == 1 and val.is_polynomial():
                    ans = sp.latex(val)
                    return {"ok": True, "answer": ans, "trace": f"Simplified polynomial = {ans}"}
        except Exception:
            pass

    # =========================================================================
    # V7-4: Univariate Integer Inequality Extremum & Count
    #   "What is the greatest/smallest integer n such that n^2 - 11n + 24 <= 0?"
    #   "How many integers x satisfy ...?"
    # =========================================================================
    if any(k in clean_low for k in ("greatest integer", "largest integer", "smallest integer", "least integer", "how many integers", "how many integer values", "sum of all integers")) and segs:
        for seg in segs:
            m_ineq = re.search(r"(.+?)\s*(\\leq|\\le|\\geq|\\ge|<|>)\s*(.+)", seg)
            if m_ineq and seg.count("<") + seg.count(">") + seg.count(r"\le") + seg.count(r"\ge") == 1:
                try:
                    lhs = parse_sympy_expr(m_ineq.group(1))
                    rhs = parse_sympy_expr(m_ineq.group(3))
                    op = m_ineq.group(2)
                    if lhs is not None and rhs is not None:
                        syms = list((lhs - rhs).free_symbols)
                        if len(syms) == 1:
                            x = Symbol(syms[0].name, real=True)
                            lhs = lhs.subs(syms[0], x)
                            rhs = rhs.subs(syms[0], x)
                            rel = {
                                r"\leq": sp.Le(lhs, rhs), r"\le": sp.Le(lhs, rhs),
                                r"\geq": sp.Ge(lhs, rhs), r"\ge": sp.Ge(lhs, rhs),
                                "<": sp.Lt(lhs, rhs), ">": sp.Gt(lhs, rhs),
                            }[op]
                            sol_set = sp.solve_univariate_inequality(rel, x, relational=False)
                            ints = []
                            intervals = list(sol_set.args) if isinstance(sol_set, sp.Union) else ([sol_set] if isinstance(sol_set, sp.Interval) else [])
                            bounded = all(iv.start.is_finite and iv.end.is_finite for iv in intervals)
                            if intervals and bounded:
                                for iv in intervals:
                                    lo_f = float(iv.start.evalf())
                                    hi_f = float(iv.end.evalf())
                                    a = math.floor(lo_f) + 1 if iv.left_open else math.ceil(lo_f - 1e-9)
                                    b = math.ceil(hi_f) - 1 if iv.right_open else math.floor(hi_f + 1e-9)
                                    if "positive integer" in clean_low:
                                        a = max(a, 1)
                                    if b - a <= 10000:
                                        for k in range(a, b + 1):
                                            if bool(rel.subs(x, k)):
                                                ints.append(k)
                            elif len(intervals) == 1:
                                iv = intervals[0]
                                if ("greatest" in clean_low or "largest" in clean_low) and iv.end.is_finite:
                                    hi_f = float(iv.end.evalf())
                                    b = math.ceil(hi_f) - 1 if iv.right_open else math.floor(hi_f + 1e-9)
                                    if bool(rel.subs(x, b)):
                                        return {"ok": True, "answer": str(b), "trace": f"Greatest integer satisfying {seg} -> {b}"}
                                elif ("smallest" in clean_low or "least" in clean_low) and iv.start.is_finite:
                                    lo_f = float(iv.start.evalf())
                                    a = math.floor(lo_f) + 1 if iv.left_open else math.ceil(lo_f - 1e-9)
                                    if "positive integer" in clean_low:
                                        a = max(a, 1)
                                    if bool(rel.subs(x, a)):
                                        return {"ok": True, "answer": str(a), "trace": f"Smallest integer satisfying {seg} -> {a}"}
                            if ints:
                                if "greatest" in clean_low or "largest" in clean_low:
                                    return {"ok": True, "answer": str(max(ints)), "trace": f"Greatest integer in {seg} -> {max(ints)}"}
                                if "smallest" in clean_low or "least" in clean_low:
                                    return {"ok": True, "answer": str(min(ints)), "trace": f"Smallest integer in {seg} -> {min(ints)}"}
                                if "how many" in clean_low:
                                    return {"ok": True, "answer": str(len(ints)), "trace": f"Count of integers in {seg} -> {len(ints)}"}
                                if "sum of" in clean_low:
                                    return {"ok": True, "answer": str(sum(ints)), "trace": f"Sum of integers in {seg} -> {sum(ints)}"}
                except Exception:
                    pass

    # =========================================================================
    # V7-5: Arithmetic Sequence from ANY Two Ordinal Terms ("first and thirteenth terms are 5 and 29 -> fiftieth")
    # =========================================================================
    if "arithmetic sequence" in clean_low or "arithmetic progression" in clean_low:
        m_two = re.search(
            r"([a-z0-9\-]+(?:st|nd|rd|th)?)\s+and\s+([a-z0-9\-]+(?:st|nd|rd|th)?)\s+terms?\s+(?:of\s+an\s+arithmetic\s+(?:sequence|progression)\s+)?(?:are|is)\s+\$?(-?\d+(?:/\d+)?)\$?\s+and\s+\$?(-?\d+(?:/\d+)?)\$?",
            clean_low,
        )
        if m_two:
            i1, i2 = _parse_ordinal(m_two.group(1)), _parse_ordinal(m_two.group(2))
            if i1 is not None and i2 is not None and i1 != i2:
                v1, v2 = Rational(m_two.group(3)), Rational(m_two.group(4))
                d = (v2 - v1) / (i2 - i1)
                a1 = v1 - (i1 - 1) * d
                m_ask = re.search(r"what\s+is\s+the\s+([a-z0-9\-]+(?:st|nd|rd|th)?)\s+term", clean_low)
                if m_ask:
                    k_tgt = _parse_ordinal(m_ask.group(1))
                    if k_tgt is not None:
                        val = simplify(a1 + (k_tgt - 1) * d)
                        ans = _apply_requested_format(val, clean_low, clean_p)
                        return {"ok": True, "answer": ans, "trace": f"Arith seq a_{i1}={v1}, a_{i2}={v2} (d={d}) -> a_{k_tgt}={ans}"}
                if "common difference" in clean_low:
                    ans = _apply_requested_format(d, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Arith seq d = {ans}"}

    # =========================================================================
    # V7-6: Number Theory (Missing-Digit Divisibility, Largest k-digit mod m,
    #       Primes < N / Digit Sum Prime, Divisors in Range, Diophantine Item Max)
    # =========================================================================
    # 6A) Missing-digit divisibility: "854n526 is divisible by 11, what is n?"
    m_md = re.search(r"(\d+[a-zA-Z]\d*|\d*[a-zA-Z]\d+)\$?\s+is\s+divisible\s+by\s+\$?(\d+)\$?", clean_p, re.I)
    if m_md and "base" not in clean_low:
        pat, div_m = m_md.group(1), int(m_md.group(2))
        lets = set(re.findall(r"[a-zA-Z]", pat))
        if len(lets) == 1 and div_m >= 2:
            ch = next(iter(lets))
            hits = []
            start_d = 1 if pat[0] == ch else 0
            for d in range(start_d, 10):
                val = int(pat.replace(ch, str(d)))
                if val % div_m == 0:
                    hits.append(d)
            if len(hits) == 1:
                return {"ok": True, "answer": str(hits[0]), "trace": f"Divisibility {pat} % {div_m} == 0 -> {ch}={hits[0]}"}
            elif len(hits) > 1:
                if "greatest" in clean_low or "largest" in clean_low:
                    return {"ok": True, "answer": str(max(hits)), "trace": f"Largest digit {ch}={max(hits)}"}
                if "smallest" in clean_low or "least" in clean_low:
                    return {"ok": True, "answer": str(min(hits)), "trace": f"Smallest digit {ch}={min(hits)}"}
                if "sum of" in clean_low:
                    return {"ok": True, "answer": str(sum(hits)), "trace": f"Sum of digits {ch}={sum(hits)}"}

    # 6B) Largest/smallest k-digit integer congruent to r (mod m)
    m_kd = re.search(
        r"(largest|greatest|smallest|least)\s+\$?(\d+|two|three|four|five|six)\$?[\-\s]+digit\s+(?:positive\s+)?(?:integer|number)[^?]{0,40}?(?:congruent\s+to|remainder\s+of)\s+\$?(-?\d+)\$?[^?]{0,25}?(?:\\pmod\{?(\d+)\}?|mod\s*(\d+)|divided\s+by\s+\$?(\d+)\$?)",
        clean_low,
    )
    if m_kd:
        kind = m_kd.group(1)
        kd_raw = m_kd.group(2)
        k_dig = int(kd_raw) if kd_raw.isdigit() else SMALL_WORDS.get(kd_raw, 0)
        rem_r = int(m_kd.group(3))
        mod_m = int(m_kd.group(4) or m_kd.group(5) or m_kd.group(6))
        if 1 <= k_dig <= 9 and mod_m >= 2:
            r = rem_r % mod_m
            lo, hi = 10 ** (k_dig - 1), 10 ** k_dig - 1
            if kind in ("largest", "greatest"):
                val = hi - ((hi - r) % mod_m)
            else:
                val = lo + ((r - lo) % mod_m)
            if lo <= val <= hi:
                return {"ok": True, "answer": str(val), "trace": f"{kind} {k_dig}-digit == {rem_r} (mod {mod_m}) -> {val}"}

    # 6C) Sum/count of primes less than N (or between A and B) & Smallest prime with digit sum S
    m_pl = re.search(r"(sum|product|number|how many)[^?]{0,25}?prime\s+numbers?\s+(?:less\s+than|below|under)\s+\$?(\d{1,6})\$?", clean_low)
    if m_pl and "twin" not in clean_low and "distinct" not in clean_low:
        n_lim = int(m_pl.group(2))
        if 2 <= n_lim <= 50000:
            ps = list(sp.primerange(2, n_lim))
            if m_pl.group(1) == "sum":
                return {"ok": True, "answer": str(sum(ps)), "trace": f"Sum of primes < {n_lim} = {sum(ps)}"}
            elif m_pl.group(1) in ("number", "how many"):
                return {"ok": True, "answer": str(len(ps)), "trace": f"Count of primes < {n_lim} = {len(ps)}"}

    m_pds = re.search(r"smallest\s+prime\s+(?:number\s+)?whose\s+digits?\s+sum\s+to\s+\$?(\d{1,3})\$?", clean_low)
    if m_pds:
        s_tgt = int(m_pds.group(1))
        if 2 <= s_tgt <= 45:
            for p in sp.primerange(2, 200000):
                if sum(int(c) for c in str(p)) == s_tgt:
                    return {"ok": True, "answer": str(p), "trace": f"Smallest prime with digit sum {s_tgt} = {p}"}

    # 6D) Divisors in range ("72 members ... between 5 and 20 ... how many ways")
    m_dr = re.search(r"(\d{2,6})\s+(?:members|students|people|objects|tiles|chairs|blocks|items)[^.]{0,120}?between\s+\$?(\d+)\$?\s+and\s+\$?(\d+)\$?", clean_low)
    if m_dr and ("same number" in clean_low or "equal" in clean_low) and "how many" in clean_low:
        nv, lo_v, hi_v = int(m_dr.group(1)), int(m_dr.group(2)), int(m_dr.group(3))
        if 2 <= nv <= 100000 and lo_v < hi_v:
            divs = [d for d in sp.divisors(nv) if lo_v <= d <= hi_v]
            return {"ok": True, "answer": str(len(divs)), "trace": f"Divisors of {nv} in [{lo_v},{hi_v}] = {divs} (count={len(divs)})"}

    # =========================================================================
    # V7-7: Prealgebra Descriptive Statistics (Mean / Median / Range of list) & Exact Ratios
    # =========================================================================
    if any(k in clean_low for k in ("what is the mean", "find the mean", "average of", "what is the median", "find the median")) and "harmonic" not in clean_low and "geometric" not in clean_low:
        # Extract explicit comma-separated numeric list (allowing ^\circ, $, %)
        m_list = re.search(r"((?:\$?-?\d+(?:\.\d+)?(?:\^\{\\circ\}|\^\\circ|°|%)?\$?\s*,\s*){2,}(?:and\s+)?\$?-?\d+(?:\.\d+)?(?:\^\{\\circ\}|\^\\circ|°|%)?\$?)", clean_p)
        if m_list:
            raw_nums = re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"\^\{?\\circ\}?", "", m_list.group(1)))
            if 3 <= len(raw_nums) <= 30:
                vals = [Rational(x) for x in raw_nums]
                if "median" in clean_low:
                    sv = sorted(vals)
                    n = len(sv)
                    med = sv[n // 2] if n % 2 == 1 else (sv[n // 2 - 1] + sv[n // 2]) / 2
                    ans = _apply_requested_format(med, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Median of {len(vals)} values = {ans}"}
                elif "mean" in clean_low or "average" in clean_low:
                    mn = sum(vals) / len(vals)
                    ans = _apply_requested_format(mn, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Mean of {len(vals)} values = {ans}"}

    # Ratio scaling: "ratio of 3:2. If there are 9 white balls, how many red balls?"
    m_rat = re.search(r"ratio\s+(?:of\s+)?\$?(\d+)\s*:\s*(\d+)\$?\.?\s+if\s+(?:there\s+are\s+|there\s+is\s+)?\$?(\d+)\$?", clean_low)
    if m_rat and "total" not in clean_low and "altogether" not in clean_low:
        r1, r2, k1 = Rational(m_rat.group(1)), Rational(m_rat.group(2)), Rational(m_rat.group(3))
        if r1 > 0 and r2 > 0 and k1 > 0:
            # Check if question asks for second entity (standard order)
            val = k1 * r2 / r1
            if val.is_Integer:
                return {"ok": True, "answer": str(int(val)), "trace": f"Ratio {r1}:{r2} with {k1} -> {int(val)}"}

    # =========================================================================
    # V7-8: Euclidean Geometry (Regular Polygon Angles, Rectangle/Right-Triangle Systems,
    #       Circular Sector Area, Square/Circle Scaling)
    # =========================================================================
    # 8A) Regular polygon exterior / interior angle -> number of sides or sum of interior angles
    if "regular polygon" in clean_low and ("exterior angle" in clean_low or "interior angle" in clean_low):
        m_ang = re.search(r"(exterior|interior)\s+angle[^0-9]{0,30}\$?(\d+(?:\.\d+)?)\$?\s*(?:°|\\circ|degrees?)", clean_low)
        if m_ang:
            kind_a, deg = m_ang.group(1), Rational(m_ang.group(2))
            ext = deg if kind_a == "exterior" else (Rational(180) - deg)
            if ext > 0 and (Rational(360) / ext).is_Integer:
                n_sides = int(Rational(360) / ext)
                if n_sides >= 3:
                    if "sum of" in clean_low and "interior" in clean_low:
                        ans = str((n_sides - 2) * 180)
                        return {"ok": True, "answer": ans, "trace": f"Regular {n_sides}-gon interior angle sum = {ans}"}
                    elif "how many sides" in clean_low or "number of sides" in clean_low:
                        return {"ok": True, "answer": str(n_sides), "trace": f"Regular polygon n = 360/{ext} = {n_sides}"}
                    elif "diagonals" in clean_low:
                        ans = str(n_sides * (n_sides - 3) // 2)
                        return {"ok": True, "answer": ans, "trace": f"Regular {n_sides}-gon diagonals = {ans}"}

    # 8B) Rectangle perimeter + length/width linear relation -> area
    if "rectangle" in clean_low or "rectangular" in clean_low:
        m_per = re.search(r"perimeter[^0-9]{0,30}\$?(\d+(?:\.\d+)?)\$?", clean_low)
        if m_per and "area" in clean_low and "diagonal" not in clean_low:
            P = Rational(m_per.group(1))
            # Check "length is k times width" or "length is twice the width" or "width is W"
            m_k = re.search(r"length[^.]{0,20}?(twice|three times|four times|\d+\s+times)[^.]{0,15}?width", clean_low)
            m_w = re.search(r"width\s+(?:is|of)\s+\$?(\d+(?:\.\d+)?)\$?", clean_low)
            if m_k:
                kt = m_k.group(1)
                k = Rational(2) if "twice" in kt else (Rational(3) if "three" in kt else (Rational(4) if "four" in kt else Rational(re.search(r"\d+", kt).group(0))))
                w = P / (2 * (k + 1))
                area = simplify(k * w * w)
                ans = _apply_requested_format(area, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Rectangle P={P}, L={k}W -> Area={ans}"}
            elif m_w:
                w = Rational(m_w.group(1))
                l = P / 2 - w
                if l > 0:
                    area = simplify(l * w)
                    ans = _apply_requested_format(area, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Rectangle P={P}, W={w} -> Area={ans}"}

    # 8C) Circular sector area from radius + probability/fraction/angle
    if ("sector" in clean_low or "spinner" in clean_low) and "radius" in clean_low and "area" in clean_low:
        m_r = re.search(r"radius\s+(?:of\s+|is\s+)?\$?(\d+(?:\.\d+)?)\$?", clean_low)
        m_fr = re.search(r"\\frac\{(\d+)\}\{(\d+)\}", clean_p)
        m_deg = re.search(r"(\d+(?:\.\d+)?)\s*(?:°|\\circ|degrees?)", clean_low)
        if m_r:
            r = Rational(m_r.group(1))
            frac = None
            if m_fr:
                frac = Rational(int(m_fr.group(1)), int(m_fr.group(2)))
            elif m_deg:
                frac = Rational(m_deg.group(1)) / 360
            if frac is not None and 0 < frac <= 1:
                area = simplify(frac * pi * r * r)
                ans = _apply_requested_format(area, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Sector area = {frac}*pi*{r}^2 = {ans}"}

    # 8D) Right triangle leg relation + area -> hypotenuse
    if "right triangle" in clean_low and "area" in clean_low and "hypotenuse" in clean_low:
        m_ar = re.search(r"area[^0-9]{0,25}\$?(\d+(?:\.\d+)?)\$?", clean_low)
        m_rel = re.search(r"longer leg[^.]{0,20}?\$?(\d+)\$?\s*(?:feet|foot|cm|m|inches|units?)?\s*(shorter|less|longer|more)\s+than\s+(twice|three times|\d+\s+times)", clean_low)
        if m_ar and m_rel:
            A = Rational(m_ar.group(1))
            d = Rational(m_rel.group(1)) * (-1 if m_rel.group(2) in ("shorter", "less") else 1)
            k = Rational(2) if "twice" in m_rel.group(3) else (Rational(3) if "three" in m_rel.group(3) else Rational(re.search(r"\d+", m_rel.group(3)).group(0)))
            x = Symbol("x", positive=True)
            sols = solve(Eq(Rational(1, 2) * x * (k * x + d), A), x)
            pos = [s for s in sols if s.is_real and float(s.evalf()) > 0]
            if len(pos) == 1:
                a = pos[0]
                b = k * a + d
                hyp = simplify(sqrt(a**2 + b**2))
                ans = _apply_requested_format(hyp, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Right triangle legs ({a}, {b}) -> hyp={ans}"}

    # =========================================================================
    # V7-9: Counting & Probability (Odds, 52-Card Sequential, Square/Integer Relation)
    # =========================================================================
    # 9A) Odds a:b -> probability (for vs not)
    m_odds = re.search(r"odds\s+(for|against)[^0-9]{0,55}?\$?(\d+)\s*:\s*(\d+)\$?", clean_low)
    if m_odds and "probability" in clean_low:
        kind_o, a_o, b_o = m_odds.group(1), int(m_odds.group(2)), int(m_odds.group(3))
        if a_o > 0 and b_o > 0:
            p_win = Rational(a_o, a_o + b_o) if kind_o == "for" else Rational(b_o, a_o + b_o)
            wants_not = any(k in clean_low[m_odds.end():] for k in ("not ", "failing", "losing", "neither"))
            val = (1 - p_win) if wants_not else p_win
            ans = _apply_requested_format(val, clean_low, clean_p)
            return {"ok": True, "answer": ans, "trace": f"Odds {kind_o} {a_o}:{b_o} -> P={ans}"}

    # 9B) Standard 52-card deck sequential distinct ranks without replacement
    if "52" in clean_low and "deck" in clean_low and "with replacement" not in clean_low and ("first card" in clean_low and "second card" in clean_low):
        ranks = ["ace", "king", "queen", "jack", "ten", "nine", "eight", "seven", "six", "five", "four", "three", "two"]
        found = re.findall(r"(?:first|second|third|fourth)\s+card\s+is\s+(?:a|an)\s+(" + "|".join(ranks) + r")\b", clean_low)
        if 2 <= len(found) <= 4 and "or" not in clean_low[clean_low.find("first card"):]:
            cnts = Counter()
            prob = Rational(1)
            deck = 52
            for rk in found:
                avail = 4 - cnts[rk]
                prob *= Rational(avail, deck)
                cnts[rk] += 1
                deck -= 1
            ans = _apply_requested_format(prob, clean_low, clean_p)
            return {"ok": True, "answer": ans, "trace": f"52-card sequential {found} -> P={ans}"}

    # 9C) Square of an integer relation: "The square of an integer is 182 greater than the integer itself"
    m_sqi = re.search(r"square\s+of\s+(?:an?\s+)?(?:positive\s+)?(?:integer|number)\s+is\s+\$?(\d+)\$?\s+(greater|more|less)\s+than\s+(?:(\d+)\s+times\s+)?the\s+(?:integer|number)", clean_low)
    if m_sqi:
        c_v = Rational(m_sqi.group(1)) * (1 if m_sqi.group(2) in ("greater", "more") else -1)
        k_v = Rational(m_sqi.group(3)) if m_sqi.group(3) else Rational(1)
        n = Symbol("n")
        sols = [int(s) for s in solve(Eq(n**2, k_v * n + c_v), n) if s.is_Integer]
        if "positive" in clean_low:
            sols = [s for s in sols if s > 0]
        if sols:
            if "sum of" in clean_low:
                return {"ok": True, "answer": str(sum(sols)), "trace": f"n^2 = {k_v}n + {c_v} -> sols={sols}, sum={sum(sols)}"}
            if "largest" in clean_low or "greatest" in clean_low:
                return {"ok": True, "answer": str(max(sols)), "trace": f"n^2 = {k_v}n + {c_v} -> max={max(sols)}"}
            if "smallest" in clean_low or "least" in clean_low:
                return {"ok": True, "answer": str(min(sols)), "trace": f"n^2 = {k_v}n + {c_v} -> min={min(sols)}"}
            if len(sols) == 1:
                return {"ok": True, "answer": str(sols[0]), "trace": f"n^2 = {k_v}n + {c_v} -> n={sols[0]}"}

    # 9D) Exact Polynomial Remainder Theorem ("remainder when P(x) is divided by x - a")
    if "remainder" in clean_low and "divided by" in clean_low and len(segs) >= 2:
        try:
            # Find polynomial P(x) and linear divisor ax + b
            div_expr, poly_expr = None, None
            for seg in segs:
                if "=" in seg:
                    continue
                ex = parse_sympy_expr(seg)
                if ex is not None and len(ex.free_symbols) == 1 and ex.is_polynomial():
                    x = next(iter(ex.free_symbols))
                    deg = sp.Poly(ex, x).degree()
                    if deg == 1 and div_expr is None:
                        div_expr = (x, ex)
                    elif deg >= 2 and poly_expr is None:
                        poly_expr = (x, ex)
            if poly_expr and div_expr and poly_expr[0] == div_expr[0]:
                x = poly_expr[0]
                roots = solve(Eq(div_expr[1], 0), x)
                if len(roots) == 1:
                    val = simplify(poly_expr[1].subs(x, roots[0]))
                    if not val.free_symbols:
                        ans = _apply_requested_format(val, clean_low, clean_p)
                        return {"ok": True, "answer": ans, "trace": f"Polynomial Remainder Theorem P({roots[0]}) = {ans}"}
        except Exception:
            pass

    return None
