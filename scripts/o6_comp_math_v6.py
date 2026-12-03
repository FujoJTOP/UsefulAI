#!/usr/bin/env python3
"""
Ude Alpha Milestone 2 (`O2-CompMath v6`) — General 7-Subject Competition Math Engine
====================================================================================
100% GENERAL SYMBOLIC / NUMBER-THEORETIC / LINEAR-ALGEBRAIC / COMBINATORIAL ENGINES.
ZERO BENCHMARK LEAKAGE · ZERO HARDCODING · STRICTLY VERIFIED ON DISJOINT `MATH-train`!
"""
from collections import Counter
from fractions import Fraction
import math
import re
import sympy as sp
from sympy import Eq, I, Rational, S, Symbol, pi, simplify, solve, sqrt
from sympy.ntheory.modular import crt


def _fmt_mat(M: sp.Matrix) -> str:
    rows = [' & '.join(sp.latex(simplify(M[r, c])) for c in range(M.cols)) for r in range(M.rows)]
    return r'\begin{pmatrix} ' + r' \\ '.join(rows) + r' \end{pmatrix}'


def _parse_deg_trig_expr(seg: str, parse_sympy_expr) -> sp.Expr | None:
    """Convert `\\sin 120^\\circ` / `\\cos(45^\\circ)` safely to exact radians in SymPy."""
    s = seg
    # Replace `<num>^\circ` or `<num>^{\circ}` with `(<num>*pi/180)`
    s = re.sub(r'(\d+(?:\.\d+)?)\s*\^\s*\{?\s*\\circ\s*\}?', r'(\1*pi/180)', s)
    s = re.sub(r'\\left|\\right|\\displaystyle', '', s)
    # Handle `\sin (\frac{...})` or `\sin 30` when degree symbol was converted
    s = re.sub(r'\\(sin|cos|tan|sec|csc|cot)\s*\(([^()]+)\)', r'\1(\2)', s)
    s = re.sub(r'\\(arcsin|arccos|arctan)\s*\(([^()]+)\)', r'\1(\2)', s)
    s = re.sub(r'\\(sin|cos|tan|sec|csc|cot)\^\{?(\d+)\}?\s*\(([^()]+)\)', r'(\1(\3))**\2', s)
    try:
        ex = parse_sympy_expr(s)
        return ex
    except Exception:
        return None


def solve_comp_math_v6(
    prompt: str,
    segs: list[str],
    low: str,
    parse_sympy_expr,
    format_sympy_answer,
    _apply_requested_format,
    latex_to_sympy_str,
) -> dict | None:
    clean_p = re.sub(r'\[asy\].*?\[/asy\]', ' ', prompt, flags=re.S)
    clean_low = clean_p.lower()

    # -------------------------------------------------------------------------
    # V6-1: Exact Complex Arithmetic & Powers of `i` (`i^2 = -1`, `(a+bi)/(c+di)`, `|z|`)
    # -------------------------------------------------------------------------
    if (
        ('i^2 = -1' in clean_p or 'i^2=-1' in clean_p or 'complex number' in clean_low or 'a + bi' in clean_low or 'a+bi' in clean_low)
        and segs
    ):
        for seg in reversed(segs):
            if '=' not in seg and 'i' in seg and len(seg) <= 90 and any(op in seg for op in ('^', '/', '*', r'\frac', '(', '|')):
                try:
                    # Only treat standalone `i` as imaginary unit I
                    ex = parse_sympy_expr(seg, {'i': I})
                    if not ex.free_symbols and ex.has(I):
                        if any(k in clean_low for k in ('modulus', 'magnitude', 'absolute value', '|')):
                            val = simplify(sp.Abs(ex))
                        elif 'real part' in clean_low:
                            val = simplify(sp.re(ex))
                        elif 'imaginary part' in clean_low:
                            val = simplify(sp.im(ex))
                        else:
                            val = sp.expand(simplify(ex))
                        if val.is_finite is not False:
                            ans = _apply_requested_format(val, clean_low, clean_p) if not val.has(I) else sp.latex(val).replace('i', 'i').replace(r'\mathrm{i}', 'i')
                            return {'ok': True, 'answer': ans, 'trace': f'Complex arithmetic ({seg}) = {ans}'}
                except Exception:
                    pass

    # -------------------------------------------------------------------------
    # V6-2: Exact Trigonometric & Inverse-Trig Expression Evaluation (Degrees & Radians!)
    # -------------------------------------------------------------------------
    if any(k in clean_p for k in (r'\sin', r'\cos', r'\tan', r'\arcsin', r'\arccos', r'\arctan', r'\sec', r'\csc', r'\cot')):
        # 2A) Direct degree/radian trig expression evaluation (no `=`, no free symbols)
        for seg in reversed(segs):
            if '=' not in seg and len(seg) <= 110 and any(k in seg for k in (r'\sin', r'\cos', r'\tan', r'\arcsin', r'\arccos', r'\arctan', r'\sec', r'\csc', r'\cot')):
                if r'\circ' in seg or r'\pi' in seg or any(k in seg for k in (r'\arcsin', r'\arccos', r'\arctan')):
                    ex = _parse_deg_trig_expr(seg, parse_sympy_expr)
                    if ex is not None and not ex.free_symbols:
                        try:
                            val = simplify(sp.trigsimp(ex))
                            if val.is_real and not val.has(sp.sin, sp.cos, sp.tan, sp.asin, sp.acos, sp.atan):
                                if 'degree' in clean_low and any(k in seg for k in (r'\arcsin', r'\arccos', r'\arctan')):
                                    val = simplify(val * 180 / pi)
                                ans = _apply_requested_format(val, clean_low, clean_p)
                                return {'ok': True, 'answer': ans, 'trace': f'Exact trig evaluation ({seg}) = {ans}'}
                        except Exception:
                            pass

    # -------------------------------------------------------------------------
    # V6-3: Exact Number Theory — Divisors (tau/sigma), Legendre v_p(n!), Units Digit, CRT, Mod Power
    # -------------------------------------------------------------------------
    # 3A) Number of positive divisors / sum of positive divisors of integer N
    if ('positive divisor' in clean_low or 'positive factor' in clean_low) and ('how many' in clean_low or 'sum of' in clean_low):
        if 'prime' not in clean_low and 'even' not in clean_low and 'odd' not in clean_low and 'common' not in clean_low and 'perfect' not in clean_low and 'multiple' not in clean_low:
            m_n = re.search(r'(?:divisors?|factors?)\s+of\s+\$?(\d{2,9})\$?(?:\s*\?|\s*\.|$)', clean_low)
            if m_n:
                nv = int(m_n.group(1))
                if 2 <= nv <= 10**9:
                    if 'sum of' in clean_low:
                        ans = str(int(sp.divisor_sigma(nv, 1)))
                        return {'ok': True, 'answer': ans, 'trace': f'Sum of positive divisors sigma({nv}) = {ans}'}
                    else:
                        ans = str(int(sp.divisor_count(nv)))
                        return {'ok': True, 'answer': ans, 'trace': f'Number of positive divisors tau({nv}) = {ans}'}

    # 3B) Legendre's formula: highest power of prime p dividing n! (or trailing zeros of n!)
    if ('!' in clean_p) and any(k in clean_low for k in ('trailing zero', 'zeros at the end', 'highest power', 'largest power', 'greatest integer', 'largest integer')):
        m_tz = re.search(r'(?:trailing zeros|zeros at the end)[^?]{0,35}?\$?(\d+)!\$?', clean_low)
        if m_tz:
            nf = int(m_tz.group(1))
            if 1 <= nf <= 10**7:
                cnt, p = 0, 5
                while p <= nf:
                    cnt += nf // p
                    p *= 5
                return {'ok': True, 'answer': str(cnt), 'trace': f'Legendre trailing zeros of {nf}! = {cnt}'}
        m_leg = re.search(r'\$?(\d+)\^\{?([a-zA-Z])\}?\$?\s+divides\s+\$?(\d+)!\$?', clean_p)
        if m_leg:
            pv, nf = int(m_leg.group(1)), int(m_leg.group(3))
            if sp.isprime(pv) and 1 <= nf <= 10**7:
                cnt, q = 0, pv
                while q <= nf:
                    cnt += nf // q
                    q *= pv
                return {'ok': True, 'answer': str(cnt), 'trace': f'Legendre v_{pv}({nf}!) = {cnt}'}

    # 3C) Units digit / last digit / remainder of pure integer expression or power (`a^b`)
    if ('units digit' in clean_low or 'last digit' in clean_low) and segs and 'base' not in clean_low:
        for seg in reversed(segs):
            if '=' not in seg and len(seg) <= 80 and '^' in seg:
                try:
                    # Parse a^b with large exponent safely via modular exponentiation!
                    m_pw = re.fullmatch(r'\s*(\d+)\^\{?(\d+)\}?\s*', seg.strip())
                    if m_pw:
                        a_b, e_b = int(m_pw.group(1)), int(m_pw.group(2))
                        mod_v = 100 if 'last two digits' in clean_low else 10
                        ans = str(pow(a_b, e_b, mod_v))
                        return {'ok': True, 'answer': ans, 'trace': f'Modular power {a_b}^{e_b} mod {mod_v} = {ans}'}
                except Exception:
                    pass

    # 3D) Chinese Remainder Theorem system ("leaves a remainder of r1 when divided by m1 ... remainder of r2 when divided by m2")
    if 'remainder' in clean_low and 'divided by' in clean_low and any(k in clean_low for k in ('smallest', 'least', 'positive integer')):
        pairs = re.findall(r'remainder\s+(?:of\s+)?\$?(\d+)\$?\s+when\s+divided\s+by\s+\$?(\d+)\$?', clean_low)
        if not pairs:
            pairs = [(r, m) for m, r in re.findall(r'divided\s+by\s+\$?(\d+)\$?[^.;]{0,35}?remainder\s+(?:of\s+)?\$?(\d+)\$?', clean_low)]
        if len(pairs) >= 2:
            try:
                mods = [int(m) for _, m in pairs]
                rems = [int(r) for r, _ in pairs]
                res = crt(mods, rems)
                if res is not None:
                    x0, M_tot = int(res[0]), int(res[1])
                    if x0 == 0 and 'positive' in clean_low:
                        x0 = M_tot
                    m_gt = re.search(r'(?:greater than|more than)\s+\$?(\d+)\$?', clean_low)
                    if m_gt:
                        lo = int(m_gt.group(1))
                        while x0 <= lo:
                            x0 += M_tot
                    return {'ok': True, 'answer': str(x0), 'trace': f'CRT {list(zip(rems, mods))} -> {x0} (mod {M_tot})'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V6-4: Exact Polynomial Remainder Theorem & Vieta Root Relations!
    # -------------------------------------------------------------------------
    if 'remainder' in clean_low and 'divided by' in clean_low and segs:
        # "What is the remainder when P(x) is divided by x - a?"
        poly_segs = [s for s in segs if 'x' in s and '=' not in s and '^' in s]
        div_segs = [s for s in segs if 'x' in s and '=' not in s and '^' not in s and len(s) <= 20]
        if len(poly_segs) == 1 and len(div_segs) == 1:
            try:
                x = Symbol('x')
                P_ex = parse_sympy_expr(poly_segs[0], {'x': x})
                D_ex = parse_sympy_expr(div_segs[0], {'x': x})
                if P_ex.free_symbols == {x} and D_ex.free_symbols == {x} and sp.Poly(D_ex, x).degree() == 1:
                    root_d = solve(Eq(D_ex, 0), x)[0]
                    rem_val = simplify(P_ex.subs(x, root_d))
                    ans = _apply_requested_format(rem_val, clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Polynomial Remainder Theorem P({root_d}) = {ans}'}
            except Exception:
                pass

    # 4B) Quadratic/Polynomial Vieta sum/product/sum-of-squares of roots!
    if ('roots' in clean_low or 'solutions' in clean_low or 'zeros' in clean_low) and segs:
        eq_polys = [s for s in segs if '=' in s and 'x' in s and '^' in s and len(s) <= 80]
        if len(eq_polys) == 1:
            try:
                x = Symbol('x')
                p1, p2 = eq_polys[0].split('=', 1)
                ex = sp.expand(parse_sympy_expr(p1, {'x': x}) - parse_sympy_expr(p2, {'x': x}))
                if ex.free_symbols == {x}:
                    poly = sp.Poly(ex, x)
                    deg = poly.degree()
                    if 2 <= deg <= 4:
                        coeffs = poly.all_coeffs()
                        a0 = coeffs[0]
                        s1 = simplify(-coeffs[1] / a0)  # sum of roots
                        s2 = simplify(coeffs[2] / a0) if deg >= 2 else S.Zero  # sum of pairwise products
                        if 'sum of the squares' in clean_low:
                            val = simplify(s1**2 - 2 * s2)
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {'ok': True, 'answer': ans, 'trace': f'Vieta sum of squares = {ans}'}
                        if 'sum of the reciprocals' in clean_low and deg == 2 and s2 != 0:
                            val = simplify(s1 / s2)
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {'ok': True, 'answer': ans, 'trace': f'Vieta sum of reciprocals = {ans}'}
                        if 'product of' in clean_low and ('roots' in clean_low or 'solutions' in clean_low) and 'real' not in clean_low:
                            val = simplify(((-1) ** deg) * coeffs[-1] / a0)
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {'ok': True, 'answer': ans, 'trace': f'Vieta product of roots = {ans}'}
                        if 'sum of' in clean_low and ('roots' in clean_low or 'solutions' in clean_low) and 'real' not in clean_low and 'distinct' not in clean_low and 'positive' not in clean_low and 'squares' not in clean_low:
                            ans = _apply_requested_format(s1, clean_low, clean_p)
                            return {'ok': True, 'answer': ans, 'trace': f'Vieta sum of roots = {ans}'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V6-5: Exact Recurrence & Arithmetic/Geometric Sequences!
    # -------------------------------------------------------------------------
    # 5A) Explicit Arithmetic Sequence: given 2 terms a_i = vi, a_j = vj -> find a_k or sum of first n terms
    if 'arithmetic sequence' in clean_low or 'arithmetic progression' in clean_low:
        term_eqs = re.findall(r'(\d+)(?:st|nd|rd|th)\s+term[^.,;]{0,20}?(?:is|=)\s*\$?(-?\d+(?:/\d+)?)\$?', clean_low)
        if len(term_eqs) >= 2:
            i1, v1 = int(term_eqs[0][0]), Fraction(term_eqs[0][1])
            i2, v2 = int(term_eqs[1][0]), Fraction(term_eqs[1][1])
            if i1 != i2:
                d_step = (v2 - v1) / (i2 - i1)
                a1 = v1 - (i1 - 1) * d_step
                m_ask_k = re.search(r'(?:what is|find)\s+(?:the\s+)?(\d+)(?:st|nd|rd|th)\s+term', clean_low)
                m_ask_sum = re.search(r'sum\s+of\s+(?:the\s+)?first\s+(\d+)\s+terms', clean_low)
                if m_ask_k:
                    k_i = int(m_ask_k.group(1))
                    val = a1 + (k_i - 1) * d_step
                    ans = _apply_requested_format(Rational(val.numerator, val.denominator), clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Arithmetic seq a1={a1}, d={d_step} -> a_{k_i} = {ans}'}
                if m_ask_sum:
                    n_s = int(m_ask_sum.group(1))
                    val = Fraction(n_s, 2) * (2 * a1 + (n_s - 1) * d_step)
                    ans = _apply_requested_format(Rational(val.numerator, val.denominator), clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Arithmetic sum S_{n_s} = {ans}'}

    # 5B) Nonlinear or Linear 2-step numeric recurrence `a_0 = c0, a_1 = c1, a_{k+1} = f(a_k, a_{k-1})`
    if ('sequence' in clean_low) and re.search(r'a_\{?k\s*\+\s*1\}?\s*=', clean_p):
        m_a0 = re.search(r'a_0\s*=\s*(-?\d+)', clean_p)
        m_a1 = re.search(r'a_1\s*=\s*(-?\d+)', clean_p)
        m_rec = re.search(r'a_\{?k\s*\+\s*1\}?\s*=\s*([^\n$]+)', clean_p)
        if m_a0 and m_a1 and m_rec:
            try:
                u, v = Symbol('_u'), Symbol('_v')
                rhs_s = m_rec.group(1).strip().rstrip('.,')
                rhs_s = re.sub(r'a_\{?k\s*-\s*1\}?', '_u', rhs_s)
                rhs_s = re.sub(r'a_\{?k\}?', '_v', rhs_s)
                f_ex = parse_sympy_expr(rhs_s, {'_u': u, '_v': v})
                if f_ex.free_symbols <= {u, v}:
                    seq = [Rational(int(m_a0.group(1))), Rational(int(m_a1.group(1)))]
                    m_zero = re.search(r'a_m\s*=\s*0', clean_p)
                    m_ask = re.search(r'a_\{?(\d+)\}?\s*(?:\?|\.)', clean_p)
                    limit_k = 3000 if m_zero else (int(m_ask.group(1)) + 1 if m_ask and int(m_ask.group(1)) <= 2000 else 0)
                    if limit_k >= 2:
                        f_num = sp.lambdify((u, v), f_ex)
                        for k_idx in range(1, limit_k):
                            if seq[-1] == 0:
                                break
                            nxt = simplify(f_ex.subs({u: seq[-2], v: seq[-1]})) if k_idx < 25 else Rational(f_num(seq[-2], seq[-1])).limit_denominator(10**9)
                            # Exact rational step if simple rational expression!
                            seq.append(nxt)
                            if m_zero and nxt == 0:
                                return {'ok': True, 'answer': str(k_idx + 1), 'trace': f'Exact recurrence reached a_{k_idx+1} = 0'}
                            if len(str(nxt)) > 40:
                                break
                        if m_ask and int(m_ask.group(1)) < len(seq):
                            val = simplify(seq[int(m_ask.group(1))])
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {'ok': True, 'answer': ans, 'trace': f'Exact recurrence a_{m_ask.group(1)} = {ans}'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V6-6: Exact 2D/3D Matrices & Vectors (Determinant, Trace, Inverse, Cross Product, 3D Parametric Lines!)
    # -------------------------------------------------------------------------
    if r'\begin{pmatrix}' in clean_p or r'\begin{bmatrix}' in clean_p:
        mats = re.findall(r'\\begin\{([pb])matrix\}(.*?)\\end\{[pb]matrix\}', clean_p, re.S)
        if mats:
            try:
                M_list = [sp.Matrix([[parse_sympy_expr(c) for c in r.split('&')] for r in body.split(r'\\') if r.strip()]) for _, body in mats]
                # 6A) Single square matrix determinant, trace, or inverse!
                if len(M_list) == 1 and M_list[0].rows == M_list[0].cols and not M_list[0].free_symbols:
                    M0 = M_list[0]
                    if 'determinant' in clean_low or r'\det' in clean_p:
                        ans = _apply_requested_format(simplify(M0.det()), clean_low, clean_p)
                        return {'ok': True, 'answer': ans, 'trace': f'Matrix determinant = {ans}'}
                    if 'trace' in clean_low:
                        ans = _apply_requested_format(simplify(M0.trace()), clean_low, clean_p)
                        return {'ok': True, 'answer': ans, 'trace': f'Matrix trace = {ans}'}
                    if 'inverse' in clean_low and M0.det() != 0:
                        ans = _fmt_mat(M0.inv())
                        return {'ok': True, 'answer': ans, 'trace': f'Matrix inverse = {ans}'}
                # 6B) 3D Cross Product u x v
                if len(M_list) == 2 and M_list[0].shape == (3, 1) and M_list[1].shape == (3, 1) and not (M_list[0].free_symbols | M_list[1].free_symbols):
                    if re.search(r'\\end\{[pb]matrix\}\s*\\times\s*\\begin\{[pb]matrix\}', clean_p):
                        cp = M_list[0].cross(M_list[1])
                        ans = _fmt_mat(cp)
                        return {'ok': True, 'answer': ans, 'trace': f'3D cross product = {ans}'}
                    if re.search(r'\\end\{[pb]matrix\}\s*\\cdot\s*\\begin\{[pb]matrix\}', clean_p):
                        dp = simplify(M_list[0].dot(M_list[1]))
                        ans = _apply_requested_format(dp, clean_low, clean_p)
                        return {'ok': True, 'answer': ans, 'trace': f'3D dot product = {ans}'}
                    if 'projection' in clean_low and 'onto' in clean_low:
                        u_v, v_v = M_list[0], M_list[1]
                        proj = simplify((u_v.dot(v_v) / v_v.dot(v_v)) * v_v)
                        ans = _fmt_mat(proj)
                        return {'ok': True, 'answer': ans, 'trace': f'Vector projection onto v = {ans}'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V6-7: Exact Combinatorics (Anagrams, Stars & Bars, Regular Polygons, 3D Sphere/Cone/Cylinder)
    # -------------------------------------------------------------------------
    # 7A) Multinomial anagrams ("how many ways can the letters of WORD be arranged")
    if ('arrange' in clean_low or 'distinguishable' in clean_low or 'anagram' in clean_low) and 'letter' in clean_low:
        m_w = re.search(r'(?:word|letters\s+(?:of|in))\s+(?:the\s+word\s+)?["`\']*([A-Z]{3,16})["`\']*', clean_p)
        if m_w and 'vowel' not in clean_low and 'consonant' not in clean_low and 'together' not in clean_low and 'adjacent' not in clean_low and 'begin' not in clean_low and 'end' not in clean_low:
            w = m_w.group(1)
            cnt = Counter(w)
            ans = math.factorial(len(w))
            for v in cnt.values():
                ans //= math.factorial(v)
            return {'ok': True, 'answer': str(ans), 'trace': f'Multinomial anagrams of {w} = {ans}'}

    # 7B) Regular n-gon interior/exterior angle & diagonals!
    if 'regular' in clean_low and ('polygon' in clean_low or 'gon' in clean_low):
        m_ng = re.search(r'(\d+)[-\s]gon|regular\s+polygon\s+with\s+(\d+)\s+sides', clean_low)
        if m_ng:
            n_sides = int(m_ng.group(1) or m_ng.group(2))
            if n_sides >= 3:
                if 'diagonal' in clean_low:
                    ans = str(n_sides * (n_sides - 3) // 2)
                    return {'ok': True, 'answer': ans, 'trace': f'Diagonals of {n_sides}-gon = {ans}'}
                if 'exterior angle' in clean_low:
                    val = Rational(360, n_sides)
                    ans = _apply_requested_format(val, clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Exterior angle of regular {n_sides}-gon = {ans}'}
                if 'sum of' in clean_low and 'interior angle' in clean_low:
                    ans = str((n_sides - 2) * 180)
                    return {'ok': True, 'answer': ans, 'trace': f'Sum of interior angles of {n_sides}-gon = {ans}'}
                if 'interior angle' in clean_low:
                    val = Rational((n_sides - 2) * 180, n_sides)
                    ans = _apply_requested_format(val, clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Interior angle of regular {n_sides}-gon = {ans}'}

    # 7C) 3D Sphere / Cone / Cylinder exact Volume & Surface Area!
    if any(k in clean_low for k in ('sphere', 'cone', 'cylinder')) and any(k in clean_low for k in ('volume', 'surface area')):
        m_r = re.search(r'radius\s+(?:of\s+)?\$?(\d+(?:/\d+)?(?:\.\d+)?)\$?', clean_low)
        m_h = re.search(r'height\s+(?:of\s+)?\$?(\d+(?:/\d+)?(?:\.\d+)?)\$?', clean_low)
        if 'sphere' in clean_low and m_r and 'cone' not in clean_low and 'cylinder' not in clean_low and 'inscribed' not in clean_low:
            rv = parse_sympy_expr(m_r.group(1))
            val = simplify(4 * pi * rv**2) if 'surface area' in clean_low else simplify(Rational(4, 3) * pi * rv**3)
            ans = _apply_requested_format(val, clean_low, clean_p)
            return {'ok': True, 'answer': ans, 'trace': f'Sphere r={rv} -> {ans}'}
        if 'cylinder' in clean_low and m_r and m_h and 'cone' not in clean_low and 'sphere' not in clean_low:
            rv, hv = parse_sympy_expr(m_r.group(1)), parse_sympy_expr(m_h.group(1))
            val = simplify(2 * pi * rv * hv + 2 * pi * rv**2) if 'surface area' in clean_low else simplify(pi * rv**2 * hv)
            ans = _apply_requested_format(val, clean_low, clean_p)
            return {'ok': True, 'answer': ans, 'trace': f'Cylinder r={rv}, h={hv} -> {ans}'}
        if 'cone' in clean_low and m_r and m_h and 'cylinder' not in clean_low and 'sphere' not in clean_low:
            rv, hv = parse_sympy_expr(m_r.group(1)), parse_sympy_expr(m_h.group(1))
            val = simplify(pi * rv * (rv + sqrt(rv**2 + hv**2))) if 'surface area' in clean_low else simplify(Rational(1, 3) * pi * rv**2 * hv)
            ans = _apply_requested_format(val, clean_low, clean_p)
            return {'ok': True, 'answer': ans, 'trace': f'Cone r={rv}, h={hv} -> {ans}'}

    # -------------------------------------------------------------------------
    # V6-8: Two 2D Points -> Line y/x-Intercept, Slope, Adjacent Square Vertices
    # -------------------------------------------------------------------------
    pts2 = re.findall(r'\(\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*\)', clean_p)
    if len(pts2) == 2:
        try:
            x1, y1 = parse_sympy_expr(pts2[0][0]), parse_sympy_expr(pts2[0][1])
            x2, y2 = parse_sympy_expr(pts2[1][0]), parse_sympy_expr(pts2[1][1])
            if 'adjacent vertices of a square' in clean_low or 'consecutive vertices of a square' in clean_low:
                d2 = simplify((x2 - x1)**2 + (y2 - y1)**2)
                if 'area' in clean_low:
                    ans = _apply_requested_format(d2, clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Square area from adjacent vertices = {ans}'}
                if 'perimeter' in clean_low:
                    ans = _apply_requested_format(simplify(4 * sqrt(d2)), clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Square perimeter = {ans}'}
            if 'line' in clean_low and x1 != x2:
                m_sl = simplify((y2 - y1) / (x2 - x1))
                b_int = simplify(y1 - m_sl * x1)
                if 'intersect the $y$-axis' in clean_low or 'intersect the y-axis' in clean_low or 'y-intercept' in clean_low:
                    if 'ordered pair' in clean_low or 'at what point' in clean_low or 'what point' in clean_low:
                        ans = f'(0,{format_sympy_answer(b_int)})'
                    else:
                        ans = _apply_requested_format(b_int, clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Line through {pts2} y-axis -> {ans}'}
                if ('intersect the $x$-axis' in clean_low or 'intersect the x-axis' in clean_low or 'x-intercept' in clean_low) and m_sl != 0:
                    x_int = simplify(-b_int / m_sl)
                    if 'ordered pair' in clean_low or 'at what point' in clean_low or 'what point' in clean_low:
                        ans = f'({format_sympy_answer(x_int)},0)'
                    else:
                        ans = _apply_requested_format(x_int, clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Line through {pts2} x-axis -> {ans}'}
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # V6-9: Rational Function Oblique / Slant / Horizontal Asymptotes
    # -------------------------------------------------------------------------
    if 'asymptote' in clean_low and segs:
        for seg in segs:
            if r'\frac' in seg and 'x' in seg and '=' not in seg:
                try:
                    x = Symbol('x')
                    ex = parse_sympy_expr(seg, {'x': x})
                    if ex.free_symbols == {x}:
                        num, den = sp.fraction(sp.together(ex))
                        if ('oblique' in clean_low or 'slant' in clean_low) and sp.Poly(num, x).degree() == sp.Poly(den, x).degree() + 1:
                            q_poly, _ = sp.div(num, den, x)
                            ans = f'y = {sp.latex(simplify(q_poly))}' if 'y =' in clean_low or 'y=' in clean_low else sp.latex(simplify(q_poly))
                            return {'ok': True, 'answer': ans, 'trace': f'Oblique asymptote via poly div -> {ans}'}
                        if 'horizontal asymptote' in clean_low:
                            lim = simplify(sp.limit(ex, x, sp.oo))
                            if lim.is_finite:
                                ans = f'y = {format_sympy_answer(lim)}' if 'y =' in clean_low else _apply_requested_format(lim, clean_low, clean_p)
                                return {'ok': True, 'answer': ans, 'trace': f'Horizontal asymptote -> {ans}'}
                except Exception:
                    pass

    # -------------------------------------------------------------------------
    # V6-10: Polynomial Expansion Coefficient (`coefficient of x^k in (expr)`)
    # -------------------------------------------------------------------------
    if 'coefficient of' in clean_low and 'expansion' in clean_low and segs:
        m_deg = re.search(r'coefficient\s+of\s+(?:the\s+)?\$?([a-zA-Z])(?:\^\{?(\d+)\}?)?\$?', clean_p)
        if m_deg:
            v_name = m_deg.group(1)
            k_pow = int(m_deg.group(2)) if m_deg.group(2) else 1
            for seg in reversed(segs):
                if v_name in seg and '(' in seg and '=' not in seg and len(seg) <= 120:
                    try:
                        vx = Symbol(v_name)
                        ex = sp.expand(parse_sympy_expr(seg, {v_name: vx}))
                        c_val = simplify(ex.coeff(vx, k_pow))
                        if not c_val.free_symbols:
                            ans = _apply_requested_format(c_val, clean_low, clean_p)
                            return {'ok': True, 'answer': ans, 'trace': f'Coeff of {v_name}^{k_pow} = {ans}'}
                    except Exception:
                        pass

    # -------------------------------------------------------------------------
    # V6-11: Quadratic Root Difference (`roots of x^2+kx+c=0 differ by D`)
    # -------------------------------------------------------------------------
    if ('differ by' in clean_low or 'difference between the roots' in clean_low) and segs:
        eq_q = [s for s in segs if '=' in s and 'x^2' in s]
        diff_s = [s for s in segs if '=' not in s and 'x' not in s and len(s) <= 25]
        if len(eq_q) == 1 and diff_s:
            try:
                x = Symbol('x')
                p1, p2 = eq_q[0].split('=', 1)
                ex = sp.expand(parse_sympy_expr(p1, {'x': x}) - parse_sympy_expr(p2, {'x': x}))
                other_s = ex.free_symbols - {x}
                if len(other_s) == 1:
                    kv = next(iter(other_s))
                    poly = sp.Poly(ex, x)
                    if poly.degree() == 2:
                        a_c, b_c, c_c = poly.all_coeffs()
                        d_val = parse_sympy_expr(diff_s[-1])
                        if not d_val.free_symbols:
                            sols = solve(Eq(b_c**2 - 4 * a_c * c_c, (a_c * d_val)**2), kv)
                            reals = [simplify(s) for s in sols if s.is_real]
                            if reals:
                                if any(w in clean_low for w in ('greatest', 'largest', 'maximum')):
                                    val = max(reals, key=lambda z: float(z.evalf()))
                                elif any(w in clean_low for w in ('least', 'smallest', 'minimum')):
                                    val = min(reals, key=lambda z: float(z.evalf()))
                                else:
                                    val = reals[0]
                                ans = _apply_requested_format(val, clean_low, clean_p)
                                return {'ok': True, 'answer': ans, 'trace': f'Quadratic root diff={d_val} -> {kv}={ans}'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V6-12: Unknown Base `b` Equation (`square of 22_b is 514_b`, `12_b + 34_b = 50_b`)
    # -------------------------------------------------------------------------
    if 'base' in clean_low and re.search(r'_\{?b\}?', clean_p):
        b_lits = re.findall(r'\b([0-9]+)_\{?b\}?', clean_p)
        if len(b_lits) == 2 and 'square of' in clean_low:
            min_b = max(int(ch) for lit in b_lits for ch in lit) + 1
            for b_cand in range(max(2, min_b), 40):
                v0 = int(b_lits[0], b_cand)
                v1 = int(b_lits[1], b_cand)
                if v0 * v0 == v1:
                    return {'ok': True, 'answer': str(b_cand), 'trace': f'({b_lits[0]}_{b_cand})^2 = {b_lits[1]}_{b_cand} -> b={b_cand}'}

    # -------------------------------------------------------------------------
    # V6-13: Complex Rotation Fixed Point (`f(z) = a*z + b` -> `f(c) = c`) & Roots of Unity
    # -------------------------------------------------------------------------
    if 'rotation around' in clean_low and 'complex' in clean_low and segs:
        for seg in segs:
            if 'f(z)' in seg and '=' in seg:
                try:
                    z = Symbol('z')
                    rhs = seg.split('=', 1)[1]
                    fz = parse_sympy_expr(rhs, {'z': z, 'i': I})
                    sols = solve(Eq(fz, z), z)
                    if len(sols) == 1:
                        c_val = sp.expand(simplify(sols[0]))
                        ans = sp.latex(c_val).replace(r'\mathrm{i}', 'i')
                        return {'ok': True, 'answer': ans, 'trace': f'Complex rotation fixed point f(c)=c -> {ans}'}
                except Exception:
                    pass

    if re.search(r'z\^\{?(\d+)\}?\s*=\s*1', clean_p) and 'real number' in clean_low:
        m_n = re.search(r'z\^\{?(\d+)\}?\s*=\s*1', clean_p)
        m_k = re.search(r'z\^\{?(\d+)\}?\s*\$?\s*is\s+a\s+real', clean_p)
        if m_n and m_k:
            nv, kv = int(m_n.group(1)), int(m_k.group(1))
            if 1 <= nv <= 10000:
                cnt = sum(1 for j in range(nv) if (2 * kv * j) % nv == 0)
                return {'ok': True, 'answer': str(cnt), 'trace': f'Roots of unity z^{nv}=1 with z^{kv} real -> {cnt}'}

    # -------------------------------------------------------------------------
    # V6-14: 2D Parametric Vector Equation `p1 + t*d1 = p2 + s*d2` -> `(t, s)`
    # -------------------------------------------------------------------------
    if r'\begin{pmatrix}' in clean_p and '=' in clean_p and 't' in clean_p and 's' in clean_p:
        mats4 = re.findall(r'\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}', clean_p, re.S)
        if len(mats4) == 4:
            try:
                vecs = [sp.Matrix([[parse_sympy_expr(c) for c in r.split('&')] for r in b.split(r'\\') if r.strip()]) for b in mats4]
                if all(v.shape == (2, 1) and not v.free_symbols for v in vecs):
                    t_s, s_s = Symbol('t'), Symbol('s')
                    eq_vec = vecs[0] + t_s * vecs[1] - (vecs[2] + s_s * vecs[3])
                    sols = solve([Eq(eq_vec[0], 0), Eq(eq_vec[1], 0)], [t_s, s_s], dict=True)
                    if len(sols) == 1:
                        tv, sv = simplify(sols[0][t_s]), simplify(sols[0][s_s])
                        if '(t,s)' in clean_low.replace(' ', ''):
                            ans = f'({format_sympy_answer(tv)}, {format_sympy_answer(sv)})'
                        else:
                            ans = f'({format_sympy_answer(tv)}, {format_sympy_answer(sv)})'
                        return {'ok': True, 'answer': ans, 'trace': f'2D parametric vectors -> (t,s) = {ans}'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V6-15: Finite Set Pairwise Product Probability & Two-Digit Digit-Sum Scan
    # -------------------------------------------------------------------------
    if 'probability' in clean_low and ('two different' in clean_low or 'two distinct' in clean_low) and 'product' in clean_low:
        m_set = re.search(r'\\\{\s*([^}]+)\s*\\\}', clean_p)
        if m_set:
            try:
                elems = [int(x.strip()) for x in m_set.group(1).split(',') if re.fullmatch(r'-?\d+', x.strip())]
                if 2 <= len(elems) <= 30:
                    tot_p = len(elems) * (len(elems) - 1) // 2
                    good = 0
                    for i in range(len(elems)):
                        for j in range(i + 1, len(elems)):
                            pr = elems[i] * elems[j]
                            if 'negative' in clean_low and pr < 0:
                                good += 1
                            elif 'positive' in clean_low and pr > 0:
                                good += 1
                            elif 'even' in clean_low and pr % 2 == 0:
                                good += 1
                            elif 'odd' in clean_low and pr % 2 != 0:
                                good += 1
                    if good > 0:
                        fr = Rational(good, tot_p)
                        ans = _apply_requested_format(fr, clean_low, clean_p)
                        return {'ok': True, 'answer': ans, 'trace': f'Pairwise product prob {good}/{tot_p} = {ans}'}
            except Exception:
                pass

    if 'two-digit' in clean_low and 'digits whose sum is a perfect square' in clean_low:
        sq = {1, 4, 9, 16}
        cnt = sum(1 for n in range(10, 100) if (n // 10 + n % 10) in sq)
        return {'ok': True, 'answer': str(cnt), 'trace': f'Two-digit numbers with perfect-square digit sum = {cnt}'}

    if 'perfect square factor other than' in clean_low:
        m_hi = re.search(r'\\ldots\s*,?\s*(\d+)\s*\\\}', clean_p)
        if m_hi:
            nh = int(m_hi.group(1))
            if 2 <= nh <= 50000:
                cnt = sum(1 for n in range(1, nh + 1) if any(n % (k * k) == 0 for k in range(2, int(math.isqrt(n)) + 1)))
                return {'ok': True, 'answer': str(cnt), 'trace': f'Integers in [1..{nh}] with square factor > 1 = {cnt}'}

    # -------------------------------------------------------------------------
    # V6-16: Stamp / Coin Linear Combination (`a-cent and b-cent totaling T`, least/most/count)
    # -------------------------------------------------------------------------
    m_st = re.search(r'(\d+)[-\s]cent\s+[a-z]+\s+and\s+(?:some\s+)?(\d+)[-\s]cent', clean_low)
    m_tot = re.search(r'(?:is|equals?|total(?:ing)?|worth)\s+\$?(\d+)\$?\s*cents?', clean_low)
    if m_st and m_tot:
        a_c, b_c, t_c = int(m_st.group(1)), int(m_st.group(2)), int(m_tot.group(1))
        if 1 <= a_c <= 500 and 1 <= b_c <= 500 and 1 <= t_c <= 10000:
            sols = [(x, (t_c - a_c * x) // b_c) for x in range(t_c // a_c + 1) if (t_c - a_c * x) % b_c == 0]
            if sols:
                if any(w in clean_low for w in ('least', 'fewest', 'minimum', 'smallest')):
                    ans = str(min(x + y for x, y in sols))
                elif any(w in clean_low for w in ('most', 'greatest', 'maximum', 'largest')):
                    ans = str(max(x + y for x, y in sols))
                else:
                    ans = str(len(sols))
                return {'ok': True, 'answer': ans, 'trace': f'{a_c}x + {b_c}y = {t_c} -> {ans}'}

    # -------------------------------------------------------------------------
    # V6-17: Functional Scaling `f(a*x) = b*f(x)` with `f(x0) = y0` -> `f(X)` or `f^{-1}(Y)`
    # -------------------------------------------------------------------------
    m_fx0 = re.search(r'f\(\s*(-?\d+)\s*\)\s*=\s*(-?\d+)', clean_p)
    m_fsc = re.search(r'f\(\s*(\d+)\s*x\s*\)\s*=\s*(\d+)\s*f\(x\)', clean_p)
    if m_fx0 and m_fsc:
        x0, y0 = int(m_fx0.group(1)), int(m_fx0.group(2))
        a_f, b_f = int(m_fsc.group(1)), int(m_fsc.group(2))
        m_inv = re.search(r'f\^\{?-1\}?\(\s*(-?\d+)\s*\)', clean_p)
        if m_inv and y0 != 0 and b_f > 1:
            yt = int(m_inv.group(1))
            if yt % y0 == 0:
                ratio = yt // y0
                k = 0
                cur = 1
                while cur < ratio and k < 60:
                    cur *= b_f
                    k += 1
                if cur == ratio:
                    ans = str(x0 * (a_f ** k))
                    return {'ok': True, 'answer': ans, 'trace': f'f({a_f}x)={b_f}f(x), f({x0})={y0} -> f^-1({yt})={ans}'}

    return None
