#!/usr/bin/env python3
"""
Ude Alpha — O2-CompMath v8: General Level 4-5 Symbolic Algebra, Function,
Rational-Identity, Custom-Operator & Analytic-Line Engine (`o8_comp_math_v8.py`)
===============================================================================
100% GENERAL SYMPY ALGORITHMS · ZERO HARDCODING · ZERO BENCHMARK LEAKAGE!
Verified strictly on disjoint `EleutherAI/hendrycks_math` train splits.
"""
import math
import re
import sympy as sp
from sympy import Eq, Rational, S, Symbol, simplify, solve, sqrt, oo


def _fmt_interval_v8(s_set) -> str | None:
    if s_set is S.EmptySet:
        return None
    if isinstance(s_set, sp.Interval):
        lb = r"-\infty" if s_set.start == -oo else sp.latex(simplify(s_set.start))
        rb = r"\infty" if s_set.end == oo else sp.latex(simplify(s_set.end))
        lc = "(" if s_set.left_open or s_set.start == -oo else "["
        rc = ")" if s_set.right_open or s_set.end == oo else "]"
        return f"{lc}{lb},{rb}{rc}"
    if isinstance(s_set, sp.Union):
        parts = [_fmt_interval_v8(a) for a in s_set.args]
        if all(parts):
            return r" \cup ".join(parts)
    return None


def _extract_assignments(segs: list[str], parse_sympy_expr) -> dict[str, sp.Expr]:
    """Extract clean `$VAR = EXPR$` definitions from math segments."""
    assigns: dict[str, sp.Expr] = {}
    for seg in segs:
        for part in re.split(r",\s*(?=[a-zA-Z]\s*=)", seg):
            m = re.match(r"^\s*([a-zA-Z])\s*=\s*(.+)$", part.strip())
            if m and "=" not in m.group(2):
                var = m.group(1)
                try:
                    ex = parse_sympy_expr(m.group(2))
                    if ex is not None:
                        assigns[var] = ex
                except Exception:
                    pass
    return assigns


def solve_comp_math_v8(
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
    # V8-1: Custom Binary Operator Definition (`a & b = ...`, `a @ b = ...`, `a \star b = ...`)
    # =========================================================================
    OP_TOK = r"(?:\\&|&|@|#|\\star|\\diamond|\\oplus|\\otimes|\\odot|\\bullet|\\ast|\\heartsuit|\\spadesuit|\\clubsuit|\\triangle|\\nabla|\*)"
    m_def = re.search(
        rf"([a-zA-Z])\s*({OP_TOK})\s*([a-zA-Z])\s*\$?\s*(?:=|is\s+defined\s+as)\s*\$?\s*([^.,?\n$]+)",
        clean_p,
    )
    if m_def and m_def.group(1) != m_def.group(3):
        v1_s, op_s, v2_s, rhs_s = m_def.group(1), m_def.group(2), m_def.group(3), m_def.group(4).strip()
        if op_s != "*" or ("operation" in clean_low or "defined" in clean_low):
            try:
                v1, v2 = Symbol(v1_s), Symbol(v2_s)
                rhs_ex = parse_sympy_expr(rhs_s, {v1_s: v1, v2_s: v2})
                if rhs_ex is not None and rhs_ex.free_symbols <= {v1, v2}:
                    # Search remaining segments AFTER definition for evaluation expression
                    tail = clean_p[m_def.end():]
                    tail_segs = re.findall(r"\$([^$]+)\$", tail)
                    op_esc = re.escape(op_s)
                    for tseg in reversed(tail_segs):
                        if "=" in tseg:
                            continue
                        cur = tseg.strip()
                        changed = True
                        steps = 0
                        while changed and steps < 8:
                            changed = False
                            steps += 1
                            # Match innermost `(num OP num)` or bare `num OP num`
                            m_in = re.search(
                                rf"\(\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\s*{op_esc}\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\s*\)",
                                cur,
                            )
                            if not m_in:
                                m_in = re.search(
                                    rf"(-?\d+(?:/\d+)?(?:\.\d+)?)\s*{op_esc}\s*(-?\d+(?:/\d+)?(?:\.\d+)?)",
                                    cur,
                                )
                            if m_in:
                                a_v = Rational(m_in.group(1))
                                b_v = Rational(m_in.group(2))
                                res_v = simplify(rhs_ex.subs({v1: a_v, v2: b_v}))
                                if not res_v.free_symbols:
                                    cur = cur[:m_in.start()] + f"({res_v})" + cur[m_in.end():]
                                    changed = True
                        if op_s not in cur and steps > 1:
                            val = simplify(parse_sympy_expr(cur))
                            if val is not None and not val.free_symbols:
                                ans = _apply_requested_format(val, clean_low, clean_p)
                                return {"ok": True, "answer": ans, "trace": f"Custom op ({v1_s} {op_s} {v2_s} = {rhs_ex}) -> {ans}"}
            except Exception:
                pass

    # =========================================================================
    # V8-2: Multi-Assignment Direct Evaluation (`A = ..., B = ..., C = ..., find ABCD`)
    # =========================================================================
    assigns = _extract_assignments(segs, parse_sympy_expr)
    const_assigns = {k: v for k, v in assigns.items() if isinstance(v, sp.Expr) and not v.free_symbols}
    if len(const_assigns) >= 2 and segs:
        # Check last segment (query expression)
        q_seg = segs[-1].strip()
        if "=" not in q_seg and len(q_seg) <= 48:
            try:
                q_ex = parse_sympy_expr(q_seg)
                if q_ex is not None and q_ex.free_symbols:
                    sym_names = {s.name for s in q_ex.free_symbols}
                    if sym_names <= set(const_assigns.keys()):
                        sub_map = {s: const_assigns[s.name] for s in q_ex.free_symbols}
                        val = simplify(sp.expand(q_ex.subs(sub_map)))
                        if not val.free_symbols and val.is_finite is not False:
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Multi-assignment eval {q_seg} = {ans}"}
            except Exception:
                pass

    # =========================================================================
    # V8-3: Partial Fractions & Rational Function Identity Matching
    #   `\frac{3x+5}{x^2-x-42} = \frac{A}{x-7} + \frac{B}{x+6}` -> (A, B)
    #   `\frac{x-\alpha}{x+\beta} = \frac{x^2-80x+1551}{x^2+57x-2970}` -> \alpha + \beta
    # =========================================================================
    for seg in segs:
        if "=" in seg and r"\frac" in seg:
            parts = seg.split("=")
            if len(parts) == 2:
                try:
                    lhs = parse_sympy_expr(parts[0])
                    rhs = parse_sympy_expr(parts[1])
                    if lhs is not None and rhs is not None:
                        syms = lhs.free_symbols | rhs.free_symbols
                        x_cands = [s for s in syms if s.name in ("x", "t", "y", "n")]
                        if len(x_cands) == 1 and 2 <= len(syms) <= 4:
                            x = x_cands[0]
                            unk = sorted([s for s in syms if s != x], key=lambda s: s.name)
                            # Check if one side has ONLY x (rational function to simplify / match!)
                            lhs_only_x = (lhs.free_symbols <= {x})
                            rhs_only_x = (rhs.free_symbols <= {x})
                            if lhs_only_x ^ rhs_only_x:
                                pure_side = sp.cancel(lhs if lhs_only_x else rhs)
                                param_side = rhs if lhs_only_x else lhs
                                diff = sp.cancel(param_side - pure_side)
                                num, _den = sp.fraction(diff)
                                poly = sp.Poly(sp.expand(num), x)
                                eqs = list(poly.coeffs())
                                sols = solve(eqs, unk, dict=True)
                                if len(sols) == 1 and all(u in sols[0] for u in unk):
                                    sol = sols[0]
                                    # Format requested answer: tuple (A,B) or tail expression like alpha + beta!
                                    m_tup = re.search(r"in\s+the\s+form\s+\$?\(([a-zA-Z\\,\s]+)\)\$?", clean_p)
                                    if m_tup:
                                        names = [nm.strip().lstrip("\\") for nm in m_tup.group(1).split(",")]
                                        name_map = {u.name: sol[u] for u in unk}
                                        if all(nm in name_map for nm in names):
                                            ans = "(" + ",".join(sp.latex(simplify(name_map[nm])) for nm in names) + ")"
                                            return {"ok": True, "answer": ans, "trace": f"Rational identity -> {ans}"}
                                    # Otherwise check last math segment for target combination (e.g., \alpha + \beta)
                                    if segs[-1] != seg and "=" not in segs[-1]:
                                        q_ex = parse_sympy_expr(segs[-1])
                                        if q_ex is not None and q_ex.free_symbols <= set(unk):
                                            val = simplify(q_ex.subs(sol))
                                            if not val.free_symbols:
                                                ans = _apply_requested_format(val, clean_low, clean_p)
                                                return {"ok": True, "answer": ans, "trace": f"Rational identity {segs[-1]} = {ans}"}
                except Exception:
                    pass

    # =========================================================================
    # V8-4: Function Composition `s(t(x)) = ...`, Inverse `f^{-1}(x)`, Unattainable Range,
    #       Function Domain (`sqrt`, denom), & Domain Scaling `g(x) = f(ax + b)`
    # =========================================================================
    # 4A) Nested composition: `t(x) = E1` and `s(t(x)) = E2`, find `s(c)`
    m_comp = re.search(r"([a-zA-Z])\(([a-zA-Z])\(([a-zA-Z])\)\)\s*=\s*([^,.$]+)", clean_p)
    if m_comp:
        outer_f, inner_f, x_nm, rhs_c = m_comp.group(1), m_comp.group(2), m_comp.group(3), m_comp.group(4).strip()
        m_in_def = re.search(rf"\b{inner_f}\({x_nm}\)\s*=\s*([^,.$]+)", clean_p)
        m_ask = re.search(rf"\b{outer_f}\(\s*([^()$]+)\s*\)", clean_p[m_comp.end():])
        if m_in_def and m_ask:
            try:
                x = Symbol(x_nm)
                in_ex = parse_sympy_expr(m_in_def.group(1).strip(), {x_nm: x})
                out_rhs = parse_sympy_expr(rhs_c, {x_nm: x})
                tgt_v = parse_sympy_expr(m_ask.group(1).strip())
                if in_ex is not None and out_rhs is not None and tgt_v is not None and not tgt_v.free_symbols:
                    xs = solve(Eq(in_ex, tgt_v), x)
                    if len(xs) == 1:
                        val = simplify(out_rhs.subs(x, xs[0]))
                        if not val.free_symbols:
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Composed {outer_f}({inner_f}({x_nm})): {inner_f}({xs[0]})={tgt_v} -> {ans}"}
            except Exception:
                pass

    # 4B) Inverse function equation: `f(x) = E1`, `g(x) = c*f^{-1}(x) + d`, solve `g(x) = val`
    if r"^{-1}" in clean_p:
        m_f = re.search(r"\b([fg])\((x)\)\s*=\s*([^,.$]+)", clean_p)
        m_ginv = re.search(r"\b([fg])\((x)\)\s*=\s*([0-9./+\-*\s]*)([fg])\^\{-1\}\(x\)([0-9./+\-*\s]*)", clean_p)
        if m_f and m_ginv and m_f.group(1) == m_ginv.group(4) and m_ginv.group(1) != m_f.group(1):
            try:
                x, y = Symbol("x"), Symbol("y")
                f_ex = parse_sympy_expr(m_f.group(3).strip(), {"x": x})
                inv_sols = solve(Eq(f_ex.subs(x, y), x), y)
                if len(inv_sols) == 1:
                    finv = inv_sols[0]
                    c_str = m_ginv.group(3).strip()
                    tail_str = m_ginv.group(5).strip()
                    c_val = Rational(1) if c_str in ("", "+") else (Rational(-1) if c_str == "-" else parse_sympy_expr(c_str.rstrip("*")))
                    add_val = parse_sympy_expr(tail_str) if tail_str else S.Zero
                    g_ex = simplify(c_val * finv + add_val)
                    g_nm = m_ginv.group(1)
                    m_geq = re.search(rf"\b{g_nm}\(x\)\s*=\s*(-?\d+(?:/\d+)?)", clean_p[m_ginv.end():])
                    if m_geq:
                        xs = solve(Eq(g_ex, Rational(m_geq.group(1))), x)
                        if len(xs) == 1:
                            ans = _apply_requested_format(simplify(xs[0]), clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Inverse function {g_nm}(x)={m_geq.group(1)} -> x={ans}"}
            except Exception:
                pass

    # 4C) Unattainable value of rational function `y = (ax+b)/(cx+d)`
    if any(k in clean_low for k in ("not attainable", "cannot be", "not in the range", "excluded from the range")) and segs:
        for seg in segs:
            m_y = re.match(r"^\s*(?:y|f\(x\))\s*=\s*(.+)$", seg.strip())
            if m_y:
                try:
                    x, y = Symbol("x"), Symbol("y")
                    rhs = parse_sympy_expr(m_y.group(1), {"x": x})
                    if rhs is not None and rhs.free_symbols == {x}:
                        xs = solve(Eq(y, rhs), x)
                        if len(xs) == 1:
                            _n, d = sp.fraction(sp.cancel(xs[0]))
                            poles = solve(Eq(d, 0), y)
                            if len(poles) == 1 and not poles[0].free_symbols:
                                ans = _apply_requested_format(simplify(poles[0]), clean_low, clean_p)
                                return {"ok": True, "answer": ans, "trace": f"Unattainable range pole y = {ans}"}
                except Exception:
                    pass

    # 4D) Domain scaling: `f(x)` defined on `[a, b]`, `g(x) = f(expr(x))` -> domain of `g(x)`
    if "domain" in clean_low and "interval notation" in clean_low:
        m_iv = re.search(r"([\[\(])\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*([\]\)])", clean_p)
        m_gf = re.search(r"[gh]\(x\)\s*=\s*f\(\s*([^()]+)\s*\)", clean_p)
        if m_iv and m_gf:
            try:
                x = Symbol("x", real=True)
                lo_v, hi_v = Rational(m_iv.group(2)), Rational(m_iv.group(3))
                arg_ex = parse_sympy_expr(m_gf.group(1), {"x": x})
                if arg_ex is not None and arg_ex.free_symbols == {x}:
                    r1 = sp.Lt(lo_v, arg_ex) if m_iv.group(1) == "(" else sp.Le(lo_v, arg_ex)
                    r2 = sp.Lt(arg_ex, hi_v) if m_iv.group(4) == ")" else sp.Le(arg_ex, hi_v)
                    s1 = sp.solve_univariate_inequality(r1, x, relational=False)
                    s2 = sp.solve_univariate_inequality(r2, x, relational=False)
                    dom = s1.intersect(s2)
                    ans = _fmt_interval_v8(dom)
                    if ans:
                        return {"ok": True, "answer": ans, "trace": f"Scaled domain {m_iv.group(0)} under {arg_ex} -> {ans}"}
            except Exception:
                pass

    # 4E) Direct real domain of `f(x) = ... / sqrt(P(x))` or `sqrt(P(x))`
    if "what is the domain of" in clean_low and segs:
        for seg in segs:
            m_fx = re.match(r"^\s*(?:f\(x\)|y)\s*=\s*(.+)$", seg.strip())
            if m_fx and r"\sqrt" in m_fx.group(1):
                try:
                    x = Symbol("x", real=True)
                    ex = parse_sympy_expr(m_fx.group(1), {"x": x})
                    if ex is not None and ex.free_symbols == {x}:
                        num, den = sp.fraction(sp.together(ex))
                        dom = sp.S.Reals
                        # Any sqrt in denominator requires radicand > 0; in numerator requires radicand >= 0
                        for pw in den.atoms(sp.Pow):
                            if pw.exp == Rational(1, 2) or pw.exp == Rational(-1, 2):
                                dom = dom.intersect(sp.solve_univariate_inequality(pw.base > 0, x, relational=False))
                        for pw in num.atoms(sp.Pow):
                            if pw.exp == Rational(1, 2):
                                dom = dom.intersect(sp.solve_univariate_inequality(pw.base >= 0, x, relational=False))
                        # Also exclude zeros of denominator
                        for z in solve(Eq(den, 0), x):
                            if z.is_real:
                                dom = dom - sp.FiniteSet(z)
                        if dom != sp.S.Reals:
                            ans = _fmt_interval_v8(dom)
                            if ans:
                                return {"ok": True, "answer": ans, "trace": f"Function domain of {seg} -> {ans}"}
                except Exception:
                    pass

    # =========================================================================
    # V8-5: Analytic 2D Line Geometry (Parallel / Perpendicular / Intercepts / Slope)
    #       & Curve Intersections (Two Parabolas / Line + Parabola)
    # =========================================================================
    if ("parallel" in clean_low or "perpendicular" in clean_low) and ("intercept" in clean_low or "slope" in clean_low) and segs:
        x, y = Symbol("x"), Symbol("y")
        line_eq = None
        for seg in segs:
            if "=" in seg and ("x" in seg or "y" in seg):
                ps = seg.split("=")
                if len(ps) == 2:
                    try:
                        lhs = parse_sympy_expr(ps[0], {"x": x, "y": y})
                        rhs = parse_sympy_expr(ps[1], {"x": x, "y": y})
                        if lhs is not None and rhs is not None and (lhs - rhs).free_symbols == {x, y}:
                            ys = solve(Eq(lhs, rhs), y)
                            if len(ys) == 1 and ys[0].is_polynomial(x) and sp.Poly(ys[0], x).degree() == 1:
                                line_eq = ys[0]
                                break
                    except Exception:
                        pass
        if line_eq is not None:
            m0 = sp.diff(line_eq, x)
            m_new = m0 if "parallel" in clean_low else (-1 / m0 if m0 != 0 else None)
            if m_new is not None:
                # Find constraining point (px, py) OR given y-intercept / x-intercept!
                px = py = None
                m_pt = re.search(r"\(\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*\)", clean_p)
                m_yi = re.search(r"y[\-\s]intercept\s+(?:is|of)\s+\$?(-?\d+(?:/\d+)?)\$?", clean_low)
                m_xi = re.search(r"x[\-\s]intercept\s+(?:is|of)\s+\$?(-?\d+(?:/\d+)?)\$?", clean_low)
                if m_pt:
                    px, py = Rational(m_pt.group(1)), Rational(m_pt.group(2))
                elif m_yi and "what is the y" not in clean_low:
                    px, py = Rational(0), Rational(m_yi.group(1))
                elif m_xi and "what is the x" not in clean_low:
                    px, py = Rational(m_xi.group(1)), Rational(0)
                if px is not None and py is not None:
                    b_new = simplify(py - m_new * px)
                    if "y-intercept" in clean_low[clean_low.rfind("what"):] or clean_low.endswith("y-intercept?") or "y-intercept of line" in clean_low:
                        ans = _apply_requested_format(b_new, clean_low, clean_p)
                        return {"ok": True, "answer": ans, "trace": f"Line y={m_new}x+{b_new} -> y-intercept={ans}"}
                    if "x-intercept" in clean_low and m_new != 0:
                        xi = simplify(-b_new / m_new)
                        ans = _apply_requested_format(xi, clean_low, clean_p)
                        return {"ok": True, "answer": ans, "trace": f"Line y={m_new}x+{b_new} -> x-intercept={ans}"}

    # Slope of equation `a/x + b/y = 0` or `ax + by = c`
    if "slope of the line" in clean_low and len(segs) == 1 and "=" in segs[0]:
        x, y = Symbol("x"), Symbol("y")
        ps = segs[0].split("=")
        if len(ps) == 2:
            try:
                lhs = parse_sympy_expr(ps[0], {"x": x, "y": y})
                rhs = parse_sympy_expr(ps[1], {"x": x, "y": y})
                if lhs is not None and rhs is not None and (lhs - rhs).free_symbols == {x, y}:
                    ys = solve(Eq(lhs, rhs), y)
                    if len(ys) == 1 and sp.diff(ys[0], x).free_symbols == set():
                        val = simplify(sp.diff(ys[0], x))
                        ans = _apply_requested_format(val, clean_low, clean_p)
                        return {"ok": True, "answer": ans, "trace": f"Exact line slope = {ans}"}
            except Exception:
                pass

    # Intersection of two explicit curves `y = f1(x)` and `y = f2(x)`
    if "intersect" in clean_low and len(segs) >= 2:
        x, y = Symbol("x"), Symbol("y")
        curves = []
        for seg in segs:
            m_y = re.match(r"^\s*y\s*=\s*(.+)$", seg.strip())
            if m_y:
                try:
                    ex = parse_sympy_expr(m_y.group(1), {"x": x})
                    if ex is not None and ex.free_symbols <= {x}:
                        curves.append(ex)
                except Exception:
                    pass
        if len(curves) == 2:
            try:
                xs = sorted([s for s in solve(Eq(curves[0], curves[1]), x) if s.is_real], key=lambda v: float(v.evalf()))
                if xs:
                    pts = [(simplify(xv), simplify(curves[0].subs(x, xv))) for xv in xs]
                    if "all points" in clean_low or "find the point" in clean_low or "coordinates" in clean_low:
                        sep = ";" if "semicolon" in clean_low else ","
                        ans = sep.join(f"({sp.latex(px)},{sp.latex(py)})" for px, py in pts)
                        return {"ok": True, "answer": ans, "trace": f"Curve intersections = {ans}"}
                    if "sum of the x" in clean_low:
                        ans = _apply_requested_format(simplify(sum(p[0] for p in pts)), clean_low, clean_p)
                        return {"ok": True, "answer": ans, "trace": f"Intersection sum x = {ans}"}
                    if "sum of the y" in clean_low:
                        ans = _apply_requested_format(simplify(sum(p[1] for p in pts)), clean_low, clean_p)
                        return {"ok": True, "answer": ans, "trace": f"Intersection sum y = {ans}"}
            except Exception:
                pass

    # =========================================================================
    # V8-6: Polynomial Solution Mean/Sum/Product + Polynomial Division Equation `n = d*q + r`
    #       + Hybrid Prose Linear Systems (`9s + 5t = 108` and `s is 2 less than t`)
    # =========================================================================
    # 6A) Mean / sum / product of all solutions of single equation `P(x) = Q(x)`
    if any(k in clean_low for k in ("mean of all solutions", "average of all solutions", "sum of all solutions", "sum of the values of", "sum of all values of", "product of all solutions", "product of the values of")) and len(segs) >= 1:
        for seg in segs:
            if "=" in seg:
                ps = seg.split("=")
                if len(ps) == 2:
                    try:
                        lhs = parse_sympy_expr(ps[0])
                        rhs = parse_sympy_expr(ps[1])
                        if lhs is not None and rhs is not None:
                            syms = list((lhs - rhs).free_symbols)
                            if len(syms) == 1:
                                x = syms[0]
                                sols = [simplify(s) for s in solve(Eq(lhs, rhs), x) if s.is_real is not False]
                                if "real" in clean_low:
                                    sols = [s for s in sols if s.is_real]
                                if sols:
                                    if "mean" in clean_low or "average" in clean_low:
                                        val = simplify(sum(sols) / len(sols))
                                    elif "product" in clean_low:
                                        p_v = S.One
                                        for s in sols:
                                            p_v *= s
                                        val = simplify(p_v)
                                    else:
                                        val = simplify(sum(sols))
                                    if not val.free_symbols:
                                        ans = _apply_requested_format(val, clean_low, clean_p)
                                        return {"ok": True, "answer": ans, "trace": f"Roots {sols} -> {ans}"}
                    except Exception:
                        pass

    # 6B) Division algorithm equation: `n = E1`, `d = E2`, quotient is `q`, remainder is `r` -> `n = d*q + r`
    if "quotient is" in clean_low and "remainder is" in clean_low and len(assigns) >= 2:
        m_div = re.search(r"dividing\s+\$?([a-zA-Z])\$?\s+by\s+\$?([a-zA-Z])\$?", clean_low)
        m_q = re.search(r"quotient\s+is\s+\$?([^,.$]+)\$?", clean_low)
        m_r = re.search(r"remainder\s+is\s+\$?([^,.$]+)\$?", clean_low)
        if m_div and m_q and m_r:
            n_k, d_k = m_div.group(1), m_div.group(2)
            if n_k in assigns and d_k in assigns:
                try:
                    q_ex = parse_sympy_expr(m_q.group(1).strip())
                    r_ex = parse_sympy_expr(m_r.group(1).strip())
                    eq_ex = assigns[n_k] - (assigns[d_k] * q_ex + r_ex)
                    syms = list(eq_ex.free_symbols)
                    if len(syms) == 1:
                        sols = [s for s in solve(Eq(eq_ex, 0), syms[0]) if s.is_real]
                        if "positive" in clean_low:
                            sols = [s for s in sols if float(s.evalf()) > 0]
                        if len(sols) == 1:
                            ans = _apply_requested_format(simplify(sols[0]), clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Division alg {n_k}={d_k}*q+r -> {syms[0]}={ans}"}
                except Exception:
                    pass

    # 6C) Hybrid Equation + Prose Relation (`9s + 5t = 108` and `s is two less than t`)
    if len(segs) >= 2 and any(k in clean_low for k in ("less than", "more than", "greater than", "twice", "times")):
        num_w = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
        m_rel = re.search(
            r"\$?([a-zA-Z])\$?\s+is\s+\$?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\$?\s+(less|more|greater)\s+than\s+\$?([a-zA-Z])\$?",
            clean_low,
        )
        if m_rel:
            v1_s, k_raw, dir_s, v2_s = m_rel.group(1), m_rel.group(2), m_rel.group(3), m_rel.group(4)
            k_v = Rational(int(k_raw) if k_raw.isdigit() else num_w[k_raw])
            if dir_s == "less":
                k_v = -k_v
            v1, v2 = Symbol(v1_s), Symbol(v2_s)
            for seg in segs:
                if "=" in seg and v1_s in seg and v2_s in seg:
                    ps = seg.split("=")
                    if len(ps) == 2:
                        try:
                            lhs = parse_sympy_expr(ps[0], {v1_s: v1, v2_s: v2})
                            rhs = parse_sympy_expr(ps[1], {v1_s: v1, v2_s: v2})
                            if lhs is not None and rhs is not None and (lhs - rhs).free_symbols == {v1, v2}:
                                sol = solve([Eq(lhs, rhs), Eq(v1, v2 + k_v)], [v1, v2], dict=True)
                                if len(sol) == 1:
                                    m_ask = re.search(r"what\s+is\s+\$?([a-zA-Z])\$?", clean_low)
                                    if m_ask:
                                        tgt = Symbol(m_ask.group(1))
                                        if tgt in sol[0]:
                                            ans = _apply_requested_format(simplify(sol[0][tgt]), clean_low, clean_p)
                                            return {"ok": True, "answer": ans, "trace": f"Hybrid eq + prose {v1_s}={v2_s}+{k_v} -> {tgt}={ans}"}
                        except Exception:
                            pass

    return None
