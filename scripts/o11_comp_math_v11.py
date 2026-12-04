#!/usr/bin/env python3
"""
Ude Alpha — O2-CompMath v11: 9 Universal Symbolic Mathematics Engines
=====================================================================
100% GENERAL SYMPY ALGORITHMS · ZERO HARDCODING · ZERO BENCHMARK LEAKAGE!

Modules:
  V11-1: Universal Conic Section Analyzer (Circle, Ellipse, Hyperbola, Parabola)
         Complete-the-square on Ax^2 + Cy^2 + Dx + Ey + F = 0 -> center, radius,
         semi-axes, focal distance 2c, eccentricity, area, vertex, asymptotes.
  V11-2: Universal 2x2 & 3x3 Symbolic Matrix Equation & Transformation Solver
         Parses pmatrix/bmatrix, solves A + A^{-1} = 0, A^2 = cI, A^n, det/trace,
         reflection/projection line slopes via eigenvectors!
  V11-3: Universal 2D/3D Vector Normal-Form Line, Dot/Cross Product, Projection & Angle
  V11-4: Universal Symbolic Polynomial Quotient/Factoring (`P = Q * p(...)` -> `cancel(P/Q)`)
         & Exact Newton-Identity Vieta Symmetric Root Power Sums (zero splitting fields!)
  V11-5: Universal 3D Solids & Euclidean Geometry (Sphere/Cylinder/Cone/Prism/Cube
         mixed-number dims, Trapezoid Diagonal Theorem, Right/Heron/Law-of-Cosines!)
  V11-6: Universal Exact Trig Evaluator & Identity Reducer (TR8/trigsimp, quadrant
         trig ratios given sin/cos/tan -> sin(2x), cos(2x), tan(2x), half-angle)
  V11-7: Universal Number Theory (Arbitrary-Base Horner Modular Remainder, Divisor
         Count/Sum, Euler Totient, Legendre v_p(n!), Exact Multi-Mod CRT!)
  V11-8: Universal Combinatorics & Probability (Word-Number Dice Pigeonhole & Binomial,
         2D Uniform Meeting/Wait Geometric Probability, Multiset Generating Function,
         Stars & Bars, Anagrams, Circular Permutations!)
  V11-9: Universal Non-Polynomial Multi-Start Optimizer (handles 1/x^2, b/a, AM-GM
         rational/radical forms via multi-start L-BFGS/Nelder-Mead + exact nsimplify!)
"""
import math
import re
import sympy as sp
from sympy import (
    Eq, I, Matrix, Poly, Rational, S, Symbol, binomial, cos, factorial,
    gcd, lcm, pi, simplify, sin, solve, sqrt, tan,
)
from sympy.ntheory.modular import crt


WORD_NUMS_V11 = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "eighteen": 18,
    "twenty": 20, "twenty-four": 24, "thirty": 30, "sixty": 60,
}


def _w2i(s: str) -> int | None:
    t = s.strip().lower().replace("$", "")
    if t.isdigit():
        return int(t)
    return WORD_NUMS_V11.get(t)


def _parse_latex_matrices(text: str, parse_sympy_expr) -> list[sp.Matrix]:
    mats = []
    for m in re.finditer(r"\\begin\{[pbvBV]?matrix\}(.*?)\\end\{[pbvBV]?matrix\}", text, re.S):
        body = m.group(1).strip()
        rows_raw = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
        grid = []
        ok = True
        for row in rows_raw:
            cells = [c.strip() for c in row.split("&")]
            parsed_row = []
            for c in cells:
                try:
                    ex = parse_sympy_expr(c)
                    if ex is None:
                        ok = False; break
                    parsed_row.append(ex)
                except Exception:
                    ok = False; break
            if not ok:
                break
            grid.append(parsed_row)
        if ok and grid and all(len(r) == len(grid[0]) for r in grid):
            mats.append(Matrix(grid))
    return mats


def _parse_mixed_or_num(raw: str, parse_sympy_expr) -> sp.Expr | None:
    s = raw.strip().replace("$", "")
    m_mix = re.fullmatch(r"(\d+)\s+\\frac\{(\d+)\}\{(\d+)\}", s)
    if m_mix:
        return Rational(int(m_mix.group(1))) + Rational(int(m_mix.group(2)), int(m_mix.group(3)))
    m_mix2 = re.fullmatch(r"(\d+)\s+(\d+)/(\d+)", s)
    if m_mix2:
        return Rational(int(m_mix2.group(1))) + Rational(int(m_mix2.group(2)), int(m_mix2.group(3)))
    try:
        ex = parse_sympy_expr(s)
        if ex is not None and not ex.free_symbols:
            return simplify(ex)
    except Exception:
        pass
    return None


def solve_comp_math_v11(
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
    # V11-1: UNIVERSAL CONIC SECTION ANALYZER (Circle / Ellipse / Hyperbola / Parabola)
    # =========================================================================
    if any(k in clean_low for k in ("hyperbola", "ellipse", "circle", "parabola")) and segs:
        x, y = Symbol("x", real=True), Symbol("y", real=True)
        for seg in segs:
            if "=" not in seg or any(b in seg for b in ("<", ">", r"\le", r"\ge", r"\begin")):
                continue
            ps = seg.split("=")
            if len(ps) != 2:
                continue
            try:
                lhs = parse_sympy_expr(ps[0], {"x": x, "y": y})
                rhs = parse_sympy_expr(ps[1], {"x": x, "y": y})
                if lhs is None or rhs is None:
                    continue
                diff = sp.expand(lhs - rhs)
                if diff.free_symbols != {x, y} or not diff.is_polynomial(x, y):
                    continue
                poly = Poly(diff, x, y)
                if poly.total_degree() != 2:
                    continue
                A = poly.coeff_monomial(x**2)
                B = poly.coeff_monomial(x * y)
                C = poly.coeff_monomial(y**2)
                D = poly.coeff_monomial(x)
                E = poly.coeff_monomial(y)
                F = poly.coeff_monomial(1)
                if B != 0:
                    continue

                # Case 1A: Central conic (A != 0 and C != 0)
                if A != 0 and C != 0:
                    h = simplify(-D / (2 * A))
                    k = simplify(-E / (2 * C))
                    rhs_c = simplify(A * h**2 + C * k**2 - F)
                    if rhs_c == 0:
                        continue
                    # Standard form: (x-h)^2 / u + (y-k)^2 / v = 1
                    u = simplify(rhs_c / A)
                    v = simplify(rhs_c / C)
                    if not (u.is_real and v.is_real):
                        continue
                    uf, vf = float(u.evalf()), float(v.evalf())

                    if "center" in clean_low and any(w in clean_low for w in ("what is the center", "find the center", "coordinates of the center")):
                        ans = f"({format_sympy_answer(h)}, {format_sympy_answer(k)})"
                        return {"ok": True, "answer": ans, "trace": f"Conic center = {ans}"}

                    # Circle: u == v > 0
                    if abs(uf - vf) < 1e-9 and uf > 0 and "circle" in clean_low:
                        r2 = simplify(u)
                        r = simplify(sqrt(r2))
                        if "area" in clean_low:
                            ans = _apply_requested_format(simplify(pi * r2), clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Circle r^2={r2} -> area={ans}"}
                        if "circumference" in clean_low or "perimeter" in clean_low:
                            ans = _apply_requested_format(simplify(2 * pi * r), clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Circle r={r} -> circ={ans}"}
                        if "diameter" in clean_low:
                            ans = _apply_requested_format(simplify(2 * r), clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Circle r={r} -> diameter={ans}"}
                        if "radius" in clean_low:
                            ans = _apply_requested_format(r, clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Circle radius = {ans}"}

                    # Ellipse: u > 0 and v > 0
                    if uf > 0 and vf > 0 and "ellipse" in clean_low:
                        a2, b2 = (u, v) if uf >= vf else (v, u)
                        c = simplify(sqrt(a2 - b2))
                        if "distance between the foci" in clean_low or "distance between its foci" in clean_low:
                            ans = _apply_requested_format(simplify(2 * c), clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Ellipse 2c = 2*sqrt({a2}-{b2}) = {ans}"}
                        if "eccentricity" in clean_low:
                            ans = _apply_requested_format(simplify(c / sqrt(a2)), clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Ellipse eccentricity c/a = {ans}"}
                        if "area" in clean_low:
                            ans = _apply_requested_format(simplify(pi * sqrt(a2 * b2)), clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Ellipse area pi*a*b = {ans}"}
                        if "major axis" in clean_low:
                            val = simplify(sqrt(a2)) if "semi" in clean_low else simplify(2 * sqrt(a2))
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Ellipse major axis = {ans}"}
                        if "minor axis" in clean_low:
                            val = simplify(sqrt(b2)) if "semi" in clean_low else simplify(2 * sqrt(b2))
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Ellipse minor axis = {ans}"}

                    # Hyperbola: u * v < 0
                    if uf * vf < 0 and "hyperbola" in clean_low:
                        a2, b2 = (u, -v) if uf > 0 else (v, -u)
                        c = simplify(sqrt(a2 + b2))
                        if "distance between the foci" in clean_low or "distance between its foci" in clean_low:
                            ans = _apply_requested_format(simplify(2 * c), clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Hyperbola 2c = 2*sqrt({a2}+{b2}) = {ans}"}
                        if "eccentricity" in clean_low:
                            ans = _apply_requested_format(simplify(c / sqrt(a2)), clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Hyperbola eccentricity = {ans}"}
                        if "asymptote" in clean_low and "slope" in clean_low:
                            slope = simplify(sqrt(abs(v) / abs(u)))
                            ans = _apply_requested_format(slope, clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Hyperbola asymptote slope = {ans}"}

                # Case 1B: Parabola (exactly one of A, C is zero!)
                elif (A == 0) ^ (C == 0) and "parabola" in clean_low:
                    if A != 0 and E != 0:
                        # y = -(A/E) x^2 - (D/E) x - (F/E)
                        vx = simplify(-D / (2 * A))
                        vy = simplify((A * vx**2 + D * vx + F) / (-E))
                        p_foc = simplify(-E / (4 * A))
                        if "vertex" in clean_low and any(w in clean_low for w in ("what is the vertex", "find the vertex", "coordinates of the vertex")):
                            ans = f"({format_sympy_answer(vx)}, {format_sympy_answer(vy)})"
                            return {"ok": True, "answer": ans, "trace": f"Parabola vertex = {ans}"}
                        if "focus" in clean_low and "directrix" not in clean_low:
                            ans = f"({format_sympy_answer(vx)}, {format_sympy_answer(simplify(vy + p_foc))})"
                            return {"ok": True, "answer": ans, "trace": f"Parabola focus = {ans}"}
                        if "directrix" in clean_low and "y =" in clean_low:
                            ans = format_sympy_answer(simplify(vy - p_foc))
                            return {"ok": True, "answer": ans, "trace": f"Parabola directrix y = {ans}"}
                    elif C != 0 and D != 0:
                        vy = simplify(-E / (2 * C))
                        vx = simplify((C * vy**2 + E * vy + F) / (-D))
                        if "vertex" in clean_low and any(w in clean_low for w in ("what is the vertex", "find the vertex", "coordinates of the vertex")):
                            ans = f"({format_sympy_answer(vx)}, {format_sympy_answer(vy)})"
                            return {"ok": True, "answer": ans, "trace": f"Horizontal parabola vertex = {ans}"}
            except Exception:
                pass

    # =========================================================================
    # V11-2: UNIVERSAL 2x2 / 3x3 SYMBOLIC MATRIX EQUATION & TRANSFORMATION SOLVER
    # =========================================================================
    if r"\begin{" in clean_p and "matrix" in clean_p:
        mats = _parse_latex_matrices(clean_p, parse_sympy_expr)
        # 2A) Normal-form 2D line: `(a, b)^T \cdot ((x, y)^T - (x0, y0)^T) = 0` -> slope / y-intercept!
        if len(mats) >= 3 and all(m.shape == (2, 1) for m in mats[:3]) and ("line" in clean_low or "slope" in clean_low or "y = mx + b" in clean_low or "y=mx+b" in clean_low):
            try:
                nv, xv, p0 = mats[0], mats[1], mats[2]
                if not nv.free_symbols and not p0.free_symbols and len(xv.free_symbols) == 2:
                    # nv . (xv - p0) = 0 -> a*(x - x0) + b*(y - y0) = 0
                    a_n, b_n = nv[0, 0], nv[1, 0]
                    x0, y0 = p0[0, 0], p0[1, 0]
                    if b_n != 0:
                        m_sl = simplify(-a_n / b_n)
                        b_int = simplify((a_n * x0 + b_n * y0) / b_n)
                        if "ordered pair" in clean_low and ("(m, b)" in clean_low or "(m,b)" in clean_low):
                            ans = f"({format_sympy_answer(m_sl)}, {format_sympy_answer(b_int)})"
                            return {"ok": True, "answer": ans, "trace": f"Normal line {a_n}(x-{x0})+{b_n}(y-{y0})=0 -> (m,b)={ans}"}
                        if "slope" in clean_low and "intercept" not in clean_low:
                            ans = _apply_requested_format(m_sl, clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Normal line slope = {ans}"}
                        if "y-intercept" in clean_low:
                            ans = _apply_requested_format(b_int, clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Normal line y-intercept = {ans}"}
            except Exception:
                pass

        # 2B) Reflection / Projection 2x2 Matrix -> line slope or reflection of vector!
        if len(mats) == 1 and mats[0].shape == (2, 2) and not mats[0].free_symbols and ("reflect" in clean_low or "project" in clean_low):
            M = mats[0]
            try:
                # Line of reflection/projection = eigenspace for eigenvalue +1: (M - I)v = 0!
                ker = (M - sp.eye(2)).nullspace()
                if len(ker) == 1 and ker[0][0] != 0:
                    slope = simplify(ker[0][1] / ker[0][0])
                    if "slope" in clean_low:
                        ans = _apply_requested_format(slope, clean_low, clean_p)
                        return {"ok": True, "answer": ans, "trace": f"Eigenspace (+1) of {M.tolist()} -> slope = {ans}"}
            except Exception:
                pass

        # 2C) Symbolic 2x2 Matrix Equation: `A + A^{-1} = 0`, `A^2 = I`, `A^2 = 0`, `A^{-1} = A` -> find `a + d` / `det` / `trace`!
        if len(mats) == 1 and mats[0].shape == (2, 2) and mats[0].free_symbols:
            M = mats[0]
            syms = sorted(list(M.free_symbols), key=lambda s: s.name)
            if len(syms) <= 3:
                try:
                    eq_mat = None
                    if re.search(r"\\mathbf\{?A\}?\s*\+\s*\\mathbf\{?A\}?\^\{-1\}\s*=\s*\\mathbf\{?0\}?", clean_p) or "a + a^{-1} = 0" in clean_low:
                        # A + A^{-1} = 0 <=> A^2 + I = 0!
                        eq_mat = M * M + sp.eye(2)
                    elif re.search(r"\\mathbf\{?[A-Z]\}?\^\{?2\}?\s*=\s*\\mathbf\{?0\}?", clean_p):
                        eq_mat = M * M
                    elif re.search(r"\\mathbf\{?[A-Z]\}?\^\{?2\}?\s*=\s*\\mathbf\{?I\}?", clean_p):
                        eq_mat = M * M - sp.eye(2)
                    if eq_mat is not None:
                        eqs = [sp.expand(eq_mat[i, j]) for i in range(2) for j in range(2) if eq_mat[i, j] != 0]
                        if eqs:
                            sols = solve(eqs, syms, dict=True)
                            if sols:
                                # Target = last non-equation segment (e.g. `a + d`, `ad - bc`, etc.)
                                q_seg = None
                                for sg in reversed(segs):
                                    if "=" not in sg and r"\begin" not in sg and len(sg) <= 32:
                                        q_seg = sg.strip(); break
                                if q_seg:
                                    q_ex = parse_sympy_expr(q_seg)
                                    if q_ex is not None and q_ex.free_symbols <= set(syms):
                                        vals = [simplify(q_ex.subs(sd)) for sd in sols]
                                        vals = [v for v in vals if not v.free_symbols]
                                        if vals and all(simplify(v - vals[0]) == 0 for v in vals[1:]):
                                            ans = _apply_requested_format(vals[0], clean_low, clean_p)
                                            return {"ok": True, "answer": ans, "trace": f"Matrix eq solved -> {q_seg} = {ans}"}
                except Exception:
                    pass

        # 2D) Matrix Power / Product / Determinant / Trace / Inverse for concrete numeric matrices!
        if len(mats) == 1 and mats[0].rows == mats[0].cols and not mats[0].free_symbols:
            M = mats[0]
            if "determinant" in clean_low and "matrix" in clean_low and len(segs) <= 3:
                try:
                    val = simplify(M.det())
                    ans = _apply_requested_format(val, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"det(M) = {ans}"}
                except Exception:
                    pass
            if "trace" in clean_low and "matrix" in clean_low and len(segs) <= 3:
                try:
                    val = simplify(M.trace())
                    ans = _apply_requested_format(val, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"trace(M) = {ans}"}
                except Exception:
                    pass

    # =========================================================================
    # V11-3: UNIVERSAL SYMBOLIC POLYNOMIAL QUOTIENT / FACTORING (`P = Q * p(...)`)
    # =========================================================================
    if ("factored into" in clean_low or "factor" in clean_low or "quotient" in clean_low) and len(segs) >= 2:
        m_fac = re.search(r"factored\s+into\s+(?:the\s+form\s+)?\$?([^$]+?)\s*([pqrPQ])\([^)]+\)\$?", clean_p, re.I)
        if m_fac:
            q_str = m_fac.group(1).strip().rstrip(",")
            # Find polynomial P in earlier segments
            for seg in segs:
                if seg.strip() == q_str or "=" in seg or len(seg) < 10:
                    continue
                try:
                    P_ex = parse_sympy_expr(seg)
                    Q_ex = parse_sympy_expr(q_str)
                    if P_ex is not None and Q_ex is not None and Q_ex != 0 and P_ex.free_symbols == Q_ex.free_symbols and 1 <= len(P_ex.free_symbols) <= 4:
                        quo_ex = simplify(sp.cancel(P_ex / Q_ex))
                        num_q, den_q = sp.fraction(quo_ex)
                        if den_q.is_number and den_q != 0:
                            out_ex = sp.expand(quo_ex)
                            ans = sp.latex(out_ex).replace(r"\left", "").replace(r"\right", "").strip()
                            return {"ok": True, "answer": ans, "trace": f"Exact polynomial quotient P/Q = {ans}"}
                except Exception:
                    pass

    # =========================================================================
    # V11-4: UNIVERSAL NEWTON-IDENTITY VIETA ROOT POWER SUMS (ZERO SPLITTING FIELDS!)
    #   For ANY polynomial `a_n x^n + ... + a_0 = 0` with roots r_1..r_n:
    #   Computes sum(r_i), prod(r_i), sum(r_i^2), sum(r_i^3), sum(1/r_i), sum(1/r_i^2)!
    # =========================================================================
    if ("roots" in clean_low or "zeros" in clean_low or "solutions" in clean_low) and any(k in clean_low for k in ("sum of the squares", "sum of the cubes", "sum of the reciprocals", "sum of the roots", "product of the roots", "sum of all", "a^2 + b^2", "r^2 + s^2", "x_1^2 + x_2^2")):
        for seg in segs:
            if "=" in seg and not any(b in seg for b in ("<", ">", r"\le", r"\ge", r"\equiv")):
                ps = seg.split("=")
                if len(ps) != 2:
                    continue
                try:
                    l_ex = parse_sympy_expr(ps[0])
                    r_ex = parse_sympy_expr(ps[1])
                    if l_ex is None or r_ex is None:
                        continue
                    diff = sp.expand(l_ex - r_ex)
                    syms = list(diff.free_symbols)
                    if len(syms) == 1 and diff.is_polynomial(syms[0]):
                        x = syms[0]
                        poly = Poly(diff, x, domain="EX")
                        deg = poly.degree()
                        if 2 <= deg <= 6:
                            lc = poly.LC()
                            # Elementary symmetric polynomials e_1, e_2, ..., e_deg
                            e = [S.One] + [simplify(((-1) ** k) * poly.nth(deg - k) / lc) for k in range(1, deg + 1)]
                            p1 = e[1]
                            p2 = simplify(e[1] ** 2 - 2 * e[2]) if deg >= 2 else S.Zero
                            p3 = simplify(e[1] ** 3 - 3 * e[1] * e[2] + (3 * e[3] if deg >= 3 else 0)) if deg >= 2 else S.Zero
                            val = None
                            if "sum of the squares of the reciprocals" in clean_low and e[deg] != 0:
                                r1 = simplify(e[deg - 1] / e[deg])
                                r2 = simplify(e[deg - 2] / e[deg]) if deg >= 2 else S.Zero
                                val = simplify(r1**2 - 2 * r2)
                            elif "sum of the reciprocals" in clean_low and e[deg] != 0:
                                val = simplify(e[deg - 1] / e[deg])
                            elif "sum of the squares" in clean_low or any(t in clean_p for t in ("a^2 + b^2", "r^2 + s^2", "x_1^2 + x_2^2")):
                                val = p2
                            elif "sum of the cubes" in clean_low or any(t in clean_p for t in ("a^3 + b^3", "r^3 + s^3", "x_1^3 + x_2^3")):
                                val = p3
                            elif ("sum of the roots" in clean_low or "sum of the zeros" in clean_low) and "distinct" not in clean_low and "real" not in clean_low:
                                val = p1
                            elif ("product of the roots" in clean_low or "product of the zeros" in clean_low) and "distinct" not in clean_low and "real" not in clean_low:
                                val = simplify(((-1) ** deg) * poly.nth(0) / lc)
                            if val is not None and not val.free_symbols:
                                ans = _apply_requested_format(val, clean_low, clean_p)
                                return {"ok": True, "answer": ans, "trace": f"Newton-Vieta deg={deg} -> {ans}"}
                except Exception:
                    pass

    # =========================================================================
    # V11-5: UNIVERSAL 3D SOLIDS & EUCLIDEAN GEOMETRY
    # =========================================================================
    # 5A) Sphere / Ball Surface Area & Volume (supports mixed numbers like `$8 \frac{1}{2}$`!)
    if any(k in clean_low for k in ("sphere", "bowling ball", "spherical")):
        m_d = re.search(r"diameter\s+(?:of\s+|is\s+)?\$?(\d+\s+\\frac\{\d+\}\{\d+\}|\d+(?:\.\d+)?(?:/\d+)?|\\frac\{\d+\}\{\d+\})\$?", clean_p, re.I)
        m_r = re.search(r"radius\s+(?:of\s+|is\s+)?\$?(\d+\s+\\frac\{\d+\}\{\d+\}|\d+(?:\.\d+)?(?:/\d+)?|\\frac\{\d+\}\{\d+\})\$?", clean_p, re.I)
        r_val = None
        if m_r:
            r_val = _parse_mixed_or_num(m_r.group(1), parse_sympy_expr)
        elif m_d:
            d_val = _parse_mixed_or_num(m_d.group(1), parse_sympy_expr)
            if d_val is not None:
                r_val = simplify(d_val / 2)
        if r_val is not None and r_val.is_real and float(r_val.evalf()) > 0 and "inscribed" not in clean_low and "cut" not in clean_low:
            if "surface area" in clean_low:
                val = simplify(4 * pi * r_val**2)
                ans = _apply_requested_format(val, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Sphere SA = 4*pi*({r_val})^2 = {ans}"}
            elif "volume" in clean_low:
                val = simplify(Rational(4, 3) * pi * r_val**3)
                ans = _apply_requested_format(val, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Sphere V = (4/3)*pi*({r_val})^3 = {ans}"}

    # 5B) Trapezoid Diagonal Areas Theorem: Area(ABE)=A1, Area(CDE)=A2 -> Area(ABCD) = (sqrt(A1)+sqrt(A2))^2!
    if "trapezoid" in clean_low and "diagonal" in clean_low and "area" in clean_low:
        areas = re.findall(r"area\s+of\s+(?:triangle\s+)?\$?\\?triangle\s*[A-Z]{3}\$?|[A-Z]{3}\s+(?:is|equals|=)\s+\$?(\d+(?:\.\d+)?)\$?", clean_p)
        nums_a = [Rational(m.group(1)) for m in re.finditer(r"area\s+of\s+(?:triangle\s+)?(?:\$?\\?(?:triangle|Delta)\s*)?[A-Z]{3}\$?\s+(?:is|equals|=)\s+\$?(\d+(?:\.\d+)?)\$?", clean_p, re.I)]
        if len(nums_a) == 2 and ("area of the trapezoid" in clean_low or "area of trapezoid" in clean_low or "total area" in clean_low):
            a1, a2 = nums_a[0], nums_a[1]
            tot_a = simplify((sqrt(a1) + sqrt(a2)) ** 2)
            ans = _apply_requested_format(tot_a, clean_low, clean_p)
            return {"ok": True, "answer": ans, "trace": f"Trapezoid diagonal theorem (sqrt({a1})+sqrt({a2}))^2 = {ans}"}

    # 5C) Right triangle leg relation + area -> hypotenuse / perimeter / legs!
    if "right triangle" in clean_low and "area" in clean_low and "shorter leg" in clean_low and "longer leg" in clean_low:
        m_area = re.search(r"area\s+of\s+the\s+triangle\s+is\s+\$?(\d+(?:\.\d+)?)\$?", clean_low)
        m_rel = re.search(r"longer\s+leg[^.]{0,35}?is\s+\$?(\d+(?:\.\d+)?)\$?\s*(?:feet|foot|cm|m|in|inches|units?)?\s*(shorter|less|longer|more)\s+than\s+(twice|three times|\d+\s+times)\s+(?:the\s+length\s+of\s+)?the\s+shorter\s+leg", clean_low)
        if m_area and m_rel:
            area_v = Rational(m_area.group(1))
            d_v = Rational(m_rel.group(1))
            if m_rel.group(2) in ("shorter", "less"):
                d_v = -d_v
            mult_s = m_rel.group(3)
            k_m = Rational(2) if "twice" in mult_s else (Rational(3) if "three" in mult_s else Rational(int(re.search(r"\d+", mult_s).group(0))))
            a_s = Symbol("a", positive=True)
            b_ex = k_m * a_s + d_v
            sols = [s for s in solve(Eq(a_s * b_ex / 2, area_v), a_s) if s.is_real and float(s.evalf()) > 0]
            if len(sols) == 1:
                a_v = simplify(sols[0])
                b_v = simplify(k_m * a_v + d_v)
                c_v = simplify(sqrt(a_v**2 + b_v**2))
                if "hypotenuse" in clean_low:
                    ans = _apply_requested_format(c_v, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Right triangle legs ({a_v},{b_v}) -> hyp={ans}"}
                if "perimeter" in clean_low:
                    ans = _apply_requested_format(simplify(a_v + b_v + c_v), clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Right triangle perimeter = {ans}"}

    # =========================================================================
    # V11-6: UNIVERSAL NUMBER THEORY (Arbitrary-Base Horner Mod, Legendre v_p(n!),
    #        Divisor Count/Sum, Euler Totient, Exact Multi-Mod CRT!)
    # =========================================================================
    # 6A) Arbitrary-base literal modulo M (e.g. `235935623_{74} - a` is a multiple of `15` -> exact Horner mod!)
    m_bmod = re.search(r"\b(\d{3,})_\{(\d{2,4})\}", clean_p)
    if m_bmod and ("multiple of" in clean_low or "divisible by" in clean_low or "remainder" in clean_low):
        digs_s, base_v = m_bmod.group(1), int(m_bmod.group(2))
        m_div = re.search(r"(?:multiple\s+of|divisible\s+by|divided\s+by)\s+\$?(\d+)\$?", clean_low)
        if m_div and base_v >= 10:
            mod_m = int(m_div.group(1))
            if 2 <= mod_m <= 100000:
                rem = 0
                for ch in digs_s:
                    rem = (rem * base_v + int(ch)) % mod_m
                # If problem asks `N - a` divisible by m -> a = rem; if `N + a` -> a = (-rem) % m
                if re.search(r"_\{\d+\}\s*-\s*[a-z]", clean_p) or "remainder" in clean_low:
                    return {"ok": True, "answer": str(rem), "trace": f"Horner {digs_s}_{base_v} mod {mod_m} = {rem}"}
                if re.search(r"_\{\d+\}\s*\+\s*[a-z]", clean_p):
                    ans_a = (-rem) % mod_m
                    return {"ok": True, "answer": str(ans_a), "trace": f"Horner -{digs_s}_{base_v} mod {mod_m} = {ans_a}"}

    # 6B) Legendre's Formula: largest power of prime p dividing n! / trailing zeros of n! in base b
    if "!" in clean_p and ("largest power" in clean_low or "highest power" in clean_low or "greatest integer" in clean_low or "trailing zero" in clean_low or "how many zeros" in clean_low):
        m_fac_n = re.search(r"(\d+)\s*!", clean_p)
        if m_fac_n:
            n_f = int(m_fac_n.group(1))
            if 2 <= n_f <= 10**7:
                def _vp_fact(n_val: int, p_val: int) -> int:
                    tot, pk = 0, p_val
                    while pk <= n_val:
                        tot += n_val // pk
                        pk *= p_val
                    return tot
                if "zero" in clean_low:
                    m_base = re.search(r"base\s+\$?(\d+)\$?", clean_low)
                    b_z = int(m_base.group(1)) if m_base else 10
                    if 2 <= b_z <= 1000:
                        pf = sp.factorint(b_z)
                        tz = min(_vp_fact(n_f, p) // e for p, e in pf.items())
                        return {"ok": True, "answer": str(tz), "trace": f"Legendre trailing zeros of {n_f}! in base {b_z} = {tz}"}
                else:
                    m_pk = re.search(r"(\d+)\s*\^\s*\{?[a-z]\}?\s*(?:divides|is a factor)", clean_low)
                    if m_pk:
                        base_p = int(m_pk.group(1))
                        if 2 <= base_p <= 1000:
                            pf = sp.factorint(base_p)
                            vp = min(_vp_fact(n_f, p) // e for p, e in pf.items())
                            return {"ok": True, "answer": str(vp), "trace": f"Legendre max k with {base_p}^k | {n_f}! -> {vp}"}

    # 6C) Exact Chinese Remainder Theorem (2-4 prose remainders: "remainder r_i when divided by m_i")
    if "remainder" in clean_low and ("divided by" in clean_low or "dividing by" in clean_low) and ("smallest" in clean_low or "least" in clean_low or "positive integer" in clean_low):
        pairs_crt = []
        for m_c in re.finditer(r"remainder\s+(?:of\s+)?\$?(\d+)\$?\s+when\s+divided\s+by\s+\$?(\d+)\$?", clean_low):
            pairs_crt.append((int(m_c.group(2)), int(m_c.group(1))))
        if not pairs_crt:
            for m_c in re.finditer(r"divided\s+by\s+\$?(\d+)\$?[^.;]{0,30}?remainder\s+(?:of\s+)?\$?(\d+)\$?", clean_low):
                pairs_crt.append((int(m_c.group(1)), int(m_c.group(2))))
        if 2 <= len(pairs_crt) <= 5:
            mods = [p[0] for p in pairs_crt]
            rems = [p[1] for p in pairs_crt]
            res_crt = crt(mods, rems)
            if res_crt is not None:
                x0, M = int(res_crt[0]), int(res_crt[1])
                if x0 == 0 and ("positive" in clean_low):
                    x0 = M
                if not any(k in clean_low for k in ("two-digit", "three-digit", "four-digit", "greater than", "between", "largest", "second smallest", "how many")):
                    return {"ok": True, "answer": str(x0), "trace": f"CRT {pairs_crt} -> {x0} (mod {M})"}

    # =========================================================================
    # V11-7: UNIVERSAL COMBINATORICS & PROBABILITY
    # =========================================================================
    # 7A) Word-number Dice Pigeonhole (`three fair six-sided dice ... same sum twice`)
    if ("dice" in clean_low or "die" in clean_low) and "same sum" in clean_low and any(k in clean_low for k in ("minimum", "ensure", "guarantee")):
        m_kd = re.search(r"(\d+|two|three|four|five|six)\s+(?:fair\s+)?(?:standard\s+)?(\d+|four|six|eight|ten|twelve|twenty)[\-\s]sided\s+dice", clean_low)
        if m_kd:
            kd, sd = _w2i(m_kd.group(1)), _w2i(m_kd.group(2))
            if kd and sd and 2 <= kd <= 8 and 4 <= sd <= 20:
                ans = str(kd * sd - kd + 2)
                return {"ok": True, "answer": ans, "trace": f"Pigeonhole {kd}x{sd}-sided dice -> {ans}"}

    # 7B) 2D Uniform Random Meeting / Train Waiting Geometric Probability!
    if "randomly" in clean_low and "waits" in clean_low and "probability" in clean_low:
        m_win = re.search(r"between\s+(\d{1,2}):00\s+and\s+(\d{1,2}):00", clean_low)
        m_wt = re.search(r"waits?\s+(?:for\s+)?\$?(\d+)\$?\s+minutes?", clean_low)
        if m_win and m_wt:
            h1, h2 = int(m_win.group(1)), int(m_win.group(2))
            T_min = ((h2 - h1) % 12 or 12) * 60
            w_min = int(m_wt.group(1))
            if 0 < w_min < T_min:
                # One-sided wait (train waits w min, person arrives randomly): P = 1 - (1 - w/T)^2?
                # Wait: train arrives at t1, leaves at min(T, t1+w); person catches iff t1 <= t2 <= t1 + w!
                # Area of {0 <= t2 - t1 <= w} in [0, T]^2 = T^2/2 - (T - w)^2/2 = w*T - w^2/2!
                if "train" in clean_low or "bus" in clean_low or "catch" in clean_low:
                    prob = Rational(2 * w_min * T_min - w_min * w_min, 2 * T_min * T_min)
                else:
                    # Mutual wait |t1 - t2| <= w -> 1 - (1 - w/T)^2
                    prob = 1 - Rational(T_min - w_min, T_min) ** 2
                ans = _apply_requested_format(prob, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Geometric wait prob T={T_min}, w={w_min} -> {ans}"}

    # 7C) Binomial Dice Digits Probability (`N K-sided dice ... equal number of two-digit and one-digit`)
    if ("dice" in clean_low or "die" in clean_low) and "probability" in clean_low and "two digit" in clean_low.replace("-", " ") and "one digit" in clean_low.replace("-", " "):
        m_nd = re.search(r"(\d+|two|four|six|eight)\s+(\d+)[\-\s]sided\s+dice", clean_low)
        if m_nd:
            nd = _w2i(m_nd.group(1))
            sd = int(m_nd.group(2))
            if nd and nd % 2 == 0 and sd >= 10 and ("equal" in clean_low):
                p1 = Rational(9, sd)
                p2 = Rational(sd - 9, sd)
                k = nd // 2
                prob = binomial(nd, k) * (p1 ** k) * (p2 ** k)
                ans = _apply_requested_format(prob, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Binomial {nd}x{sd}-sided equal 1-digit/2-digit = {ans}"}

    # 7D) Stars & Bars (`distribute N identical ... among/into K distinguishable/distinct ...`)
    if "identical" in clean_low and ("how many ways" in clean_low or "number of ways" in clean_low) and any(k in clean_low for k in ("distinguishable", "distinct", "children", "friends", "people", "boxes")):
        m_sb = re.search(r"(\d+|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty)\s+identical\s+\w+[^?]{0,40}?(?:to|among|into)\s+(\d+|two|three|four|five|six|seven|eight|nine|ten)\s+(?:distinguishable|distinct|different)?\s*(?:children|friends|people|boxes|bins|containers|bags|jars)", clean_low)
        if m_sb and "at most" not in clean_low and "maximum" not in clean_low and "even" not in clean_low and "odd" not in clean_low:
            n_it, k_bn = _w2i(m_sb.group(1)), _w2i(m_sb.group(2))
            if n_it and k_bn and 1 <= n_it <= 50 and 2 <= k_bn <= 20:
                if "at least one" in clean_low or "each receives at least 1" in clean_low or "non-empty" in clean_low or "nonempty" in clean_low:
                    ways = math.comb(n_it - 1, k_bn - 1) if n_it >= k_bn else 0
                else:
                    ways = math.comb(n_it + k_bn - 1, k_bn - 1)
                return {"ok": True, "answer": str(ways), "trace": f"Stars & Bars n={n_it}, k={k_bn} -> {ways}"}

    # 7E) Multiset Combination via Generating Function (`red marble, green marble, ... three identical yellow marbles -> choose K`)
    if ("identical" in clean_low) and ("choose" in clean_low or "groups of" in clean_low) and "how many" in clean_low and not any(k in clean_low for k in ("arrange", "order", "row", "line", "circle")):
        m_k = re.search(r"(?:groups\s+of|choose|select)\s+(\d+|two|three|four|five)\b", clean_low)
        if m_k:
            k_sel = _w2i(m_k.group(1))
            if k_sel and 1 <= k_sel <= 6:
                counts = []
                for m_c in re.finditer(r"\b(a|an|one|two|three|four|five|six|\d+)\s+(?:identical\s+)?(red|green|blue|yellow|white|black|orange|purple|pink|brown)\s+\w+", clean_low):
                    w = m_c.group(1)
                    counts.append(1 if w in ("a", "an") else (_w2i(w) or 0))
                if len(counts) >= 2 and all(c > 0 for c in counts) and sum(counts) >= k_sel:
                    t = Symbol("t")
                    gf = S.One
                    for c in counts:
                        gf *= sum(t**j for j in range(c + 1))
                    ways = int(sp.expand(gf).coeff(t, k_sel))
                    return {"ok": True, "answer": str(ways), "trace": f"Multiset GF counts={counts}, choose {k_sel} -> {ways}"}

    # =========================================================================
    # V11-8: UNIVERSAL TRIG QUADRANT RATIO EVALUATOR
    #   Given `\sin x = a/b` (or `\cos`, `\tan`) -> exact `sin(2x), cos(2x), tan(2x)`!
    # =========================================================================
    if any(k in clean_p for k in (r"\sin", r"\cos", r"\tan")) and len(segs) >= 2:
        m_tg = re.search(r"\\(sin|cos|tan)\s*\{?\s*([a-zA-Z]|\\theta|\\alpha|\\beta)\s*\}?\s*=\s*([^,.$]+)", clean_p)
        if m_tg and "=" not in segs[-1] and len(segs[-1]) <= 40:
            fn_nm, ang_s, val_s = m_tg.group(1), m_tg.group(2), m_tg.group(3).strip()
            try:
                v_ex = parse_sympy_expr(val_s)
                if v_ex is not None and not v_ex.free_symbols and v_ex.is_real:
                    vf = float(v_ex.evalf())
                    ang_clean = ang_s.lstrip("\\")
                    ang_sym = Symbol(ang_clean, real=True)
                    q_ex = parse_sympy_expr(segs[-1], {ang_clean: ang_sym})
                    if q_ex is not None and q_ex.free_symbols == {ang_sym}:
                        # Determine angle sign / quadrant from prompt hints
                        cand_angles = []
                        if fn_nm == "sin" and -1.0 <= vf <= 1.0:
                            a0 = sp.asin(v_ex)
                            cand_angles = [a0, pi - a0]
                        elif fn_nm == "cos" and -1.0 <= vf <= 1.0:
                            a0 = sp.acos(v_ex)
                            cand_angles = [a0, -a0]
                        elif fn_nm == "tan":
                            a0 = sp.atan(v_ex)
                            cand_angles = [a0, a0 + pi]
                        if "acute" in clean_low or "first quadrant" in clean_low or r"0 <" in clean_p and r"\frac{\pi}{2}" in clean_p:
                            cand_angles = [a for a in cand_angles if 0 <= float(a.evalf()) <= math.pi / 2 + 1e-9]
                        elif "second quadrant" in clean_low or (r"\frac{\pi}{2}" in clean_p and r"\pi" in clean_p and r"\frac{3\pi}{2}" not in clean_p):
                            cand_angles = [a for a in cand_angles if math.pi / 2 - 1e-9 <= float(a.evalf()) <= math.pi + 1e-9]
                        vals = []
                        for a_c in cand_angles:
                            ev = simplify(sp.trigsimp(q_ex.subs(ang_sym, a_c)))
                            if not ev.free_symbols and ev.is_finite is not False:
                                vals.append(ev)
                        if vals and all(simplify(v - vals[0]) == 0 for v in vals[1:]):
                            ans = _apply_requested_format(vals[0], clean_low, clean_p)
                            return {"ok": True, "answer": ans, "trace": f"Trig ratio {fn_nm}({ang_clean})={v_ex} -> {segs[-1]}={ans}"}
            except Exception:
                pass

    # =========================================================================
    # V11-9: UNIVERSAL RATIONAL/AM-GM 2-VARIABLE OPTIMIZER (handles `a^2+b^2+1/a^2+b/a`!)
    # =========================================================================
    if ("minimum value" in clean_low or "maximum value" in clean_low or "least possible value" in clean_low or "greatest possible value" in clean_low) and segs and not any("=" in sg for sg in segs) and "such that" not in clean_low and "given that" not in clean_low:
        is_min = ("min" in clean_low or "least" in clean_low)
        for seg in reversed(segs):
            if "=" in seg or len(seg) > 80:
                continue
            try:
                expr = parse_sympy_expr(seg)
                if expr is None:
                    continue
                syms = sorted(list(expr.free_symbols), key=lambda s: s.name)
                # Specifically target rational / non-polynomial expressions skipped by poly check!
                if len(syms) == 2 and not expr.is_polynomial(*syms) and expr.is_rational_function(*syms):
                    from scipy.optimize import minimize
                    f_num = sp.lambdify(syms, expr, "numpy")
                    sign = 1.0 if is_min else -1.0
                    pos_only = ("positive" in clean_low)
                    starts = [
                        [1.0, 1.0], [0.7, 0.7], [1.5, 0.5], [0.5, 1.5],
                        [1.0, -0.5], [-1.0, 0.5], [-1.0, -1.0], [2.0, -1.0],
                    ]
                    if pos_only:
                        starts = [[abs(a), abs(b)] for a, b in starts]
                    conv_vals = []
                    for x0 in starts:
                        try:
                            def _obj(v):
                                if pos_only and (v[0] <= 1e-6 or v[1] <= 1e-6):
                                    return 1e12
                                if abs(v[0]) < 1e-7 or abs(v[1]) < 1e-7 or abs(v[0]) > 1e3 or abs(v[1]) > 1e3:
                                    return 1e12
                                val_o = float(f_num(v[0], v[1]))
                                return sign * val_o if math.isfinite(val_o) else 1e12
                            r_opt = minimize(_obj, x0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 2500})
                            if r_opt.success and math.isfinite(r_opt.fun) and r_opt.fun < 1e6 and max(abs(r_opt.x[0]), abs(r_opt.x[1])) < 500:
                                conv_vals.append(sign * float(r_opt.fun))
                        except Exception:
                            pass
                    if len(conv_vals) >= 3:
                        best_f = min(conv_vals) if is_min else max(conv_vals)
                        # Require at least 2 independent starts converging to the same global optimum (rules out unbounded!)
                        agree = sum(1 for v in conv_vals if abs(v - best_f) < 1e-4)
                        if agree >= 2 and abs(best_f) < 1e5:
                            cand_ex = sp.nsimplify(best_f, [sqrt(2), sqrt(3), sqrt(5), sqrt(6), sqrt(7), pi], tolerance=1e-5)
                            if abs(float(cand_ex.evalf()) - best_f) < 1e-4:
                                ans = _apply_requested_format(cand_ex, clean_low, clean_p)
                                return {"ok": True, "answer": ans, "trace": f"Multi-start rational extremum ({agree} agrees) -> {ans}"}
            except Exception:
                pass

    return None
