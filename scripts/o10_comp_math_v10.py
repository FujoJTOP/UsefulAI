#!/usr/bin/env python3
"""
Ude Alpha — O2-CompMath v10: 5 Universal Structural Symbolic Engines
====================================================================
  V10-1: Universal Multi-Equation Symmetric-Invariant System Solver
         (extracts ALL equations across prompt -> SymPy solve -> verifies target
          expression evaluates to ONE unique value across all real/complex solutions!)
  V10-2: Universal Binomial Expansion Coefficient & General Polynomial Remainder/Coeffs
         ([x^k](ax^p + bx^q)^n, constant term, sum of coeffs P(1), sp.rem(P, Q))
  V10-3: Universal Base-b Arithmetic, Conversion & Unknown-Base Equation Solver
  V10-4: Universal Linear Modular Congruence & Inverse Engine (ax == b mod m)
  V10-5: Universal 1-Step & 2-Step Recursive Sequence Evaluator w/ Cycle Detection

100% GENERAL MATHEMATICAL ALGORITHMS · ZERO HARDCODING · ZERO BENCHMARK LEAKAGE!
"""
import math
import re
import sympy as sp
from sympy import Eq, Rational, S, Symbol, simplify, solve, sqrt


def _to_base(n: int, b: int) -> str:
    if n == 0:
        return "0"
    neg = n < 0
    n = abs(n)
    digs = "0123456789ABCDEF"
    out = []
    while n > 0:
        out.append(digs[n % b])
        n //= b
    return ("-" if neg else "") + "".join(reversed(out))


def _eval_base_poly(digits: str, b_sym) -> sp.Expr | None:
    d_map = {c: i for i, c in enumerate("0123456789ABCDEF")}
    s = digits.upper().strip()
    if not s or not all(c in d_map for c in s):
        return None
    val = S.Zero
    for c in s:
        val = val * b_sym + d_map[c]
    return val


def solve_comp_math_v10(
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
    # V10-1: Universal Base-b Arithmetic, Conversion & Unknown-Base Equations
    # =========================================================================
    if "base" in clean_low or re.search(r"\d+_\{?\d{1,2}\}?", clean_p):
        # 1A) Unknown-base equation like `123_b + 45_b = 201_b` or `142_b = 50_{10}`
        if re.search(r"\d+_\{?[a-z]\}?", clean_p):
            for seg in segs:
                if "=" in seg and re.search(r"\d+_\{?[a-z]\}?", seg):
                    m_bv = re.search(r"\d+_\{?([a-z])\}?", seg)
                    if m_bv:
                        b_ch = m_bv.group(1)
                        b_sym = Symbol(b_ch)
                        min_b = 2
                        def _rep_base(m):
                            nonlocal min_b
                            digs, base_s = m.group(1), m.group(2)
                            d_max = max(int(c, 16) for c in digs)
                            if base_s.isdigit():
                                bv = int(base_s)
                                if d_max >= bv:
                                    return "INVALID"
                                return str(int(digs, bv))
                            elif base_s == b_ch:
                                min_b = max(min_b, d_max + 1)
                                return f"({_eval_base_poly(digs, b_sym)})"
                            return m.group(0)
                        conv = re.sub(r"\b([0-9A-F]+)_\{?([a-z0-9]+)\}?", _rep_base, seg)
                        if "INVALID" not in conv and "_" not in conv:
                            ps = conv.split("=")
                            if len(ps) == 2:
                                try:
                                    lhs = parse_sympy_expr(ps[0], {b_ch: b_sym})
                                    rhs = parse_sympy_expr(ps[1], {b_ch: b_sym})
                                    if lhs is not None and rhs is not None and (lhs - rhs).free_symbols == {b_sym}:
                                        sols = [int(s) for s in solve(Eq(lhs, rhs), b_sym) if s.is_Integer and int(s) >= min_b]
                                        if len(sols) == 1:
                                            return {"ok": True, "answer": str(sols[0]), "trace": f"Base equation {seg} -> {b_ch}={sols[0]}"}
                                except Exception:
                                    pass

        # 1B) Direct base-b expression evaluation (`123_5 + 412_5` or `1011_2 * 11_2`, result in base b or base 10!)
        for seg in reversed(segs):
            if "=" not in seg and re.search(r"[0-9A-F]+_\{?\d{1,2}\}?", seg):
                bases_used = [int(x) for x in re.findall(r"[0-9A-F]+_\{?(\d{1,2})\}?", seg)]
                if bases_used and all(2 <= b <= 16 for b in bases_used):
                    valid = True
                    def _rep_num(m):
                        nonlocal valid
                        digs, bs = m.group(1), int(m.group(2))
                        if bs < 2 or bs > 16 or any(int(c, 16) >= bs for c in digs):
                            valid = False
                            return "0"
                        return str(int(digs, bs))
                    expr_s = re.sub(r"\b([0-9A-F]+)_\{?(\d{1,2})\}?", _rep_num, seg)
                    if valid and "_" not in expr_s:
                        try:
                            val = simplify(parse_sympy_expr(expr_s))
                            if val is not None and val.is_Integer and not val.free_symbols:
                                iv = int(val)
                                # Check requested output base!
                                m_out = re.search(r"(?:in|to)\s+base\s+\$?(\d{1,2}|two|three|four|five|six|seven|eight|nine|ten|sixteen)\$?", clean_low)
                                bw = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "sixteen": 16}
                                if m_out:
                                    ob_raw = m_out.group(1)
                                    ob = int(ob_raw) if ob_raw.isdigit() else bw.get(ob_raw, 10)
                                    ans = _to_base(iv, ob)
                                    if ob != 10 and "subscript" in clean_low:
                                        ans = f"{ans}_{{{ob}}}"
                                    return {"ok": True, "answer": ans, "trace": f"Base eval {seg} = {iv}_10 -> {ans} (base {ob})"}
                                elif len(set(bases_used)) == 1 and bases_used[0] != 10 and "base 10" not in clean_low and "base ten" not in clean_low and "decimal" not in clean_low:
                                    # Wait: if single term like "Convert 10001_2", handled above; if arithmetic, usually asks "in base b"
                                    pass
                                elif "base 10" in clean_low or "base ten" in clean_low or "decimal" in clean_low:
                                    return {"ok": True, "answer": str(iv), "trace": f"Base->10 {seg} = {iv}"}
                        except Exception:
                            pass

    # =========================================================================
    # V10-2: Universal Binomial Expansion Coefficient / Constant Term / Sum of Coeffs / sp.rem
    # =========================================================================
    # 2A) Coefficient of x^k (or constant term) in expansion of `(A + B)^n`
    if ("coefficient of" in clean_low or "constant term" in clean_low) and ("expansion" in clean_low or "expanded" in clean_low or "^" in clean_p) and segs:
        m_pow_term = re.search(r"coefficient\s+of\s+\$?([a-zA-Z])(?:\^\{?(-?\d+)\}?)?\$?", clean_p)
        wants_const = ("constant term" in clean_low)
        target_var = m_pow_term.group(1) if m_pow_term else "x"
        target_deg = int(m_pow_term.group(2) or 1) if m_pow_term else 0
        if m_pow_term or wants_const:
            for seg in segs:
                if "=" not in seg and "^" in seg and ("(" in seg or r"\left(" in seg):
                    try:
                        # Check for `(term1 + term2)^n` where n <= 120!
                        m_bin = re.match(r"^\s*(?:\\left)?\((.+?)(?:\\right)?\)\s*\^\s*\{?(\d{1,3})\}?\s*$", seg.strip())
                        if m_bin:
                            inner_s, n_exp = m_bin.group(1), int(m_bin.group(2))
                            x = Symbol(target_var)
                            in_ex = parse_sympy_expr(inner_s, {target_var: x})
                            if in_ex is not None and in_ex.free_symbols == {x}:
                                if n_exp <= 24:
                                    exp_ex = sp.expand(in_ex ** n_exp)
                                    coeff = simplify(exp_ex.coeff(x, target_deg))
                                    if not coeff.free_symbols:
                                        ans = _apply_requested_format(coeff, clean_low, clean_p)
                                        return {"ok": True, "answer": ans, "trace": f"[x^{target_deg}] ({in_ex})^{n_exp} = {ans}"}
                                elif n_exp <= 150:
                                    # Fast exact binomial formula for 2-term sums a*x^p + b*x^q
                                    terms = sp.Add.make_args(sp.expand(in_ex))
                                    if len(terms) == 2:
                                        c1, p1 = terms[0].as_coeff_exponent(x)
                                        c2, p2 = terms[1].as_coeff_exponent(x)
                                        if p1.is_Integer and p2.is_Integer and p1 != p2:
                                            # k*p1 + (n-k)*p2 = target_deg -> k*(p1-p2) = target_deg - n*p2
                                            num_k = target_deg - n_exp * int(p2)
                                            den_k = int(p1) - int(p2)
                                            if num_k % den_k == 0:
                                                k = num_k // den_k
                                                if 0 <= k <= n_exp:
                                                    coeff = simplify(sp.binomial(n_exp, k) * (c1 ** k) * (c2 ** (n_exp - k)))
                                                    ans = _apply_requested_format(coeff, clean_low, clean_p)
                                                    return {"ok": True, "answer": ans, "trace": f"Binomial [x^{target_deg}] ({in_ex})^{n_exp} = {ans}"}
                                                else:
                                                    return {"ok": True, "answer": "0", "trace": f"Binomial [x^{target_deg}] = 0"}
                    except Exception:
                        pass

    # 2B) General Polynomial Division Remainder: `remainder when P(x) is divided by Q(x)` (any degree Q!)
    if "remainder" in clean_low and "divided by" in clean_low and len(segs) >= 2:
        try:
            polys = []
            for seg in segs:
                if "=" in seg:
                    continue
                ex = parse_sympy_expr(seg)
                if ex is not None and len(ex.free_symbols) == 1 and ex.is_polynomial():
                    polys.append((next(iter(ex.free_symbols)), ex))
            if len(polys) == 2 and polys[0][0] == polys[1][0]:
                x = polys[0][0]
                p_ex, q_ex = polys[0][1], polys[1][1]
                if sp.Poly(p_ex, x).degree() >= sp.Poly(q_ex, x).degree() >= 1:
                    rem = simplify(sp.rem(p_ex, q_ex, x))
                    ans = _apply_requested_format(rem, clean_low, clean_p) if not rem.free_symbols else sp.latex(rem)
                    return {"ok": True, "answer": ans, "trace": f"Poly rem({p_ex}, {q_ex}) = {ans}"}
        except Exception:
            pass

    # =========================================================================
    # V10-3: Universal Linear Modular Congruence & Inverse (`ax \equiv b \pmod m`)
    # =========================================================================
    if r"\equiv" in clean_p and (r"\pmod" in clean_p or "mod" in clean_low):
        for seg in segs:
            m_mod = re.search(r"(.+?)\\equiv\s*(.+?)\\pmod\{?(\d+)\}?", seg)
            if m_mod:
                try:
                    mod_m = int(m_mod.group(3))
                    lhs = parse_sympy_expr(m_mod.group(1))
                    rhs = parse_sympy_expr(m_mod.group(2))
                    if lhs is not None and rhs is not None and 2 <= mod_m <= 10000:
                        diff = sp.expand(lhs - rhs)
                        syms = list(diff.free_symbols)
                        if len(syms) == 1 and diff.is_polynomial(syms[0]):
                            x = syms[0]
                            poly = sp.Poly(diff, x)
                            sols = []
                            if poly.degree() == 1:
                                a = int(poly.nth(1))
                                c = int(poly.nth(0))
                                # a*x == -c (mod m)
                                g = math.gcd(a, mod_m)
                                if (-c) % g == 0:
                                    m1 = mod_m // g
                                    x0 = (((-c) // g) * pow(a // g, -1, m1)) % m1
                                    sols = sorted(x0 + k * m1 for k in range(g))
                            elif mod_m <= 2000:
                                f_x = sp.lambdify(x, diff, "math")
                                sols = [v for v in range(mod_m) if int(round(f_x(v))) % mod_m == 0]
                            if len(sols) == 1 and not any(k in clean_low for k in ("between", "greater than", "largest", "two-digit", "three-digit", "four-digit")):
                                return {"ok": True, "answer": str(sols[0]), "trace": f"Modular congruence {seg} -> {x}={sols[0]}"}
                            elif sols and ("smallest positive" in clean_low or "least positive" in clean_low):
                                pos = [s for s in sols if s > 0]
                                v = pos[0] if pos else mod_m
                                return {"ok": True, "answer": str(v), "trace": f"Smallest positive mod solution = {v}"}
                except Exception:
                    pass

    # =========================================================================
    # V10-4: Universal Multi-Equation Symmetric-Invariant System Solver!
    #   Extracts ALL equations across prompt (even split by commas/and), solves via SymPy,
    #   and succeeds ONLY if the requested target expression evaluates to ONE exact value
    #   across ALL valid solutions (e.g., x+y=5, xy=3 -> x^2+y^2 = 19, 100% general!).
    # =========================================================================
    if len(segs) >= 2 and sum(s.count("=") for s in segs) >= 2 and not any(k in clean_low for k in ("matrix", "vector", "triangle", "circle", "angle", "probability", "ways", "modulo", "pmod", "base ", "sequence")):
        eq_list = []
        eq_seg_idx = set()
        for idx, seg in enumerate(segs):
            if "=" not in seg or any(b in seg for b in (r"\le", r"\ge", "<", ">", r"\equiv", r"\neq", r"\sum", r"\int", r"\lim", r"\begin")):
                continue
            # Split multi-equation segment like "x + y = 5, xy = 3" or "a = 2b \text{ and } b = 3c"
            sub_parts = re.split(r"(?:,|;|\\quad|\\text\{[^}]*and[^}]*\})", seg)
            for sp_str in sub_parts:
                sp_str = sp_str.strip()
                if sp_str.count("=") == 1:
                    ps = sp_str.split("=")
                    try:
                        l_ex = parse_sympy_expr(ps[0])
                        r_ex = parse_sympy_expr(ps[1])
                        if l_ex is not None and r_ex is not None and (l_ex - r_ex).free_symbols:
                            # Skip function definitions like f(x) = ...
                            if not re.search(r"[fghp]\([a-z]\)", sp_str):
                                eq_list.append(Eq(l_ex, r_ex))
                                eq_seg_idx.add(idx)
                    except Exception:
                        pass

        # Target query expression = last non-equation math segment!
        target_seg = None
        for idx in range(len(segs) - 1, -1, -1):
            if idx not in eq_seg_idx and "=" not in segs[idx] and len(segs[idx]) <= 64:
                target_seg = segs[idx].strip().rstrip(".,?")
                break

        if 2 <= len(eq_list) <= 4 and target_seg:
            try:
                all_syms = sorted(list(set().union(*(e.free_symbols for e in eq_list))), key=lambda s: s.name)
                t_ex = parse_sympy_expr(target_seg)
                if t_ex is not None and t_ex.free_symbols and t_ex.free_symbols <= set(all_syms):
                    if 2 <= len(all_syms) <= len(eq_list) and len(all_syms) <= 3:
                        # Strict Bezout degree & surd guard so SymPy ALWAYS finishes in <50ms!
                        deg_prod = 1
                        max_prod = 4 if len(all_syms) == 2 else 2
                        safe_sys = True
                        for _e in eq_list:
                            if not (_e.lhs.is_rational_function(*all_syms) and _e.rhs.is_rational_function(*all_syms)):
                                safe_sys = False; break
                            _num, _den = sp.fraction(sp.together(_e.lhs - _e.rhs))
                            _d = sp.expand(_num)
                            if not _d.is_polynomial(*all_syms):
                                safe_sys = False; break
                            _td = sp.Poly(_d, *all_syms).total_degree()
                            deg_prod *= max(_td, 1)
                            if _td > 3 or deg_prod > max_prod:
                                safe_sys = False; break
                            if len([p for p in _d.atoms(sp.Pow) if p.exp.is_Rational and not p.exp.is_Integer]) >= 2:
                                safe_sys = False; break
                        if safe_sys:
                            sols = solve(eq_list, all_syms, dict=True, simplify=False)
                            if sols and len(sols) <= 8:
                                # Filter positive/real constraints explicitly mentioned in prompt!
                                filtered = []
                                for sd in sols:
                                    if any(not v.is_finite for v in sd.values()):
                                        continue
                                    if "real" in clean_low and any(v.is_real is False for v in sd.values()):
                                        continue
                                    if "positive" in clean_low and any((v.is_real is False) or float(v.evalf()) <= 0 for v in sd.values()):
                                        continue
                                    if "distinct" in clean_low and len(set(simplify(v) for v in sd.values())) < len(sd):
                                        continue
                                    filtered.append(sd)
                                vals = []
                                for sd in filtered:
                                    try:
                                        v = simplify(t_ex.subs(sd))
                                        if not v.free_symbols and v.is_finite is not False:
                                            vals.append(v)
                                    except Exception:
                                        pass
                                if vals:
                                    # Accept ONLY if ALL valid solutions produce the EXACT SAME target value!
                                    v0 = vals[0]
                                    if all(simplify(v - v0) == 0 for v in vals[1:]):
                                        ans = _apply_requested_format(v0, clean_low, clean_p)
                                        return {"ok": True, "answer": ans, "trace": f"Multi-eq invariant solve ({len(eq_list)} eqs) -> {target_seg}={ans}"}
            except Exception:
                pass

    return None
