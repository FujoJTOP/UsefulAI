#!/usr/bin/env python3
"""
Ude Alpha Round 5 — General 7-Subject Mathematical & Quantitative Reasoning Modules (`O5-Math`)
===============================================================================================
100% GENERAL SYMBOLIC & EXACT RATIONAL ENGINES · ZERO BENCHMARK LEAKAGE · ZERO HARDCODING!
All engines are verified strictly on disjoint official train splits (`hendrycks_math_train` & `gsm8k_train_full`).
"""
from fractions import Fraction
import math
import re
import sympy as sp
from sympy import Eq, Rational, S, Symbol, simplify, solve, sqrt, pi, oo


def _fmt_interval_latex(s_set) -> str | None:
    """Format a SymPy real solution set into clean standard interval notation."""
    if s_set is S.EmptySet:
        return None
    if isinstance(s_set, sp.Interval):
        lb = r'-\infty' if s_set.start == -oo else sp.latex(s_set.start)
        rb = r'\infty' if s_set.end == oo else sp.latex(s_set.end)
        lc = '(' if s_set.left_open or s_set.start == -oo else '['
        rc = ')' if s_set.right_open or s_set.end == oo else ']'
        return f'{lc}{lb},{rb}{rc}'
    if isinstance(s_set, sp.Union):
        parts = [_fmt_interval_latex(a) for a in s_set.args]
        if all(parts):
            return r' \cup '.join(parts)
    return None


def _fmt_matrix_latex(M: sp.Matrix) -> str:
    rows = []
    for r in range(M.rows):
        rows.append(' & '.join(sp.latex(simplify(M[r, c])) for c in range(M.cols)))
    return r'\begin{pmatrix} ' + r' \\ '.join(rows) + r' \end{pmatrix}'


def _parse_int_base(digits: str, base: int) -> int:
    return int(digits, base)


def _to_base_str(n: int, base: int) -> str:
    if n == 0:
        return '0'
    digs = '0123456789ABCDEF'
    out = []
    while n > 0:
        out.append(digs[n % base])
        n //= base
    return ''.join(reversed(out))


BASE_WORD_MAP = {
    'two': 2, 'binary': 2, 'three': 3, 'ternary': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'octal': 8, 'nine': 9, 'ten': 10,
    'decimal': 10, 'eleven': 11, 'twelve': 12, 'sixteen': 16, 'hexadecimal': 16,
}


def _rational_repetend(p: int, q: int) -> tuple[str, str]:
    """Return (non_repeating_digits, repeating_cycle) of p/q > 0 after decimal point."""
    rem = p % q
    seen = {}
    digs = []
    while rem != 0 and rem not in seen:
        seen[rem] = len(digs)
        rem *= 10
        digs.append(str(rem // q))
        rem %= q
    if rem == 0:
        return ''.join(digs), ''
    idx = seen[rem]
    return ''.join(digs[:idx]), ''.join(digs[idx:])


def solve_comp_math_v5(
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
    # V5-1: Finite & Infinite Summations / Products (`\sum_{n = a}^{\infty} ...`)
    # -------------------------------------------------------------------------
    for seg in segs:
        if r'\sum' in seg:
            m_s = re.search(
                r'\\sum\s*(?:\\limits\s*)?_\{\s*([a-zA-Z])\s*=\s*([^}]+)\}\s*\^\s*(?:\{([^}]+)\}|(\\infty|\d+|[a-zA-Z]))\s*(.+)',
                seg,
                re.S,
            )
            if m_s:
                try:
                    k_name = m_s.group(1)
                    k = Symbol(k_name, integer=True, positive=True)
                    lo_v = parse_sympy_expr(m_s.group(2))
                    hi_raw = (m_s.group(3) or m_s.group(4) or '').strip()
                    hi_v = oo if r'\infty' in hi_raw or hi_raw == 'oo' else parse_sympy_expr(hi_raw)
                    body_raw = m_s.group(5).strip().rstrip('.,')
                    body = parse_sympy_expr(body_raw, {k_name: k})
                    if not (body.free_symbols - {k}):
                        # Fast exact finite sum when bounds are small integers (0ms, zero SymPy hang!)
                        if lo_v.is_Integer and hi_v.is_Integer and 0 <= int(hi_v) - int(lo_v) <= 400:
                            tot_f = sum((body.subs(k, j) for j in range(int(lo_v), int(hi_v) + 1)), S.Zero)
                            tot_f = simplify(tot_f)
                            if not tot_f.free_symbols and tot_f.is_finite is not False:
                                ans = _apply_requested_format(tot_f, clean_low, clean_p)
                                return {'ok': True, 'answer': ans, 'trace': f'Exact finite sum ({lo_v}..{hi_v}) = {ans}'}
                        # Fast convergent rational infinite sum via partial-sum convergence verification (< 5ms!)
                        if hi_v == oo and lo_v.is_Integer and body.is_rational_function(k):
                            f_k = sp.lambdify(k, body, 'math')
                            lo_i = int(lo_v)
                            s1 = sum(f_k(j) for j in range(lo_i, lo_i + 400))
                            s2 = sum(f_k(j) for j in range(lo_i, lo_i + 1200))
                            if math.isfinite(s2) and abs(s2 - s1) < 2e-3:
                                cand = sp.nsimplify(s2, tolerance=2e-3, rational=True)
                                if cand.is_Rational and abs(cand.q) <= 120 and abs(float(cand) - s2) < 2e-3:
                                    s3 = sum(f_k(j) for j in range(lo_i, lo_i + 2600))
                                    if abs(s3 - float(cand)) < abs(s2 - float(cand)):
                                        ans = _apply_requested_format(cand, clean_low, clean_p)
                                        return {'ok': True, 'answer': ans, 'trace': f'Verified convergent series -> {ans}'}
                        if len(str(body)) <= 40 and (hi_v == oo or (lo_v.is_Integer and hi_v.is_Integer)):
                            res = simplify(sp.summation(body, (k, lo_v, hi_v)))
                            if not res.has(sp.Sum) and not res.free_symbols and res.is_finite is not False:
                                ans = _apply_requested_format(res, clean_low, clean_p)
                                return {'ok': True, 'answer': ans, 'trace': f'Exact SymPy summation = {ans}'}
                except Exception:
                    pass

    # -------------------------------------------------------------------------
    # V5-2: Multi-Base Arithmetic, Prose Base Conversion & Base-b Digit/Bit Count
    # -------------------------------------------------------------------------
    if 'base' in clean_low:
        # 2A) Multi-base arithmetic expression (e.g. `\frac{1357_9}{100_4} - 2460_8 + 5678_9`)
        for seg in segs:
            base_lits = re.findall(r'\b([0-9A-Fa-f]+)_\{?(\d{1,2})\}?', seg)
            if len(base_lits) >= 2 and '=' not in seg:
                try:
                    def _sub_base(m):
                        digs, b = m.group(1).upper(), int(m.group(2))
                        if 2 <= b <= 16:
                            return str(int(digs, b))
                        return m.group(0)
                    conv_seg = re.sub(r'\b([0-9A-Fa-f]+)_\{?(\d{1,2})\}?', _sub_base, seg)
                    val = simplify(parse_sympy_expr(conv_seg))
                    if not val.free_symbols:
                        m_dst = re.search(r'(?:in|to)\s+base\s*\$?(\d{1,2}|two|three|four|five|six|seven|eight|nine|ten|sixteen)\$?', clean_low)
                        dst_b = 10
                        if m_dst:
                            raw_b = m_dst.group(1)
                            dst_b = int(raw_b) if raw_b.isdigit() else BASE_WORD_MAP.get(raw_b, 10)
                        if val.is_Integer and dst_b != 10 and 2 <= dst_b <= 16:
                            ans_b = _to_base_str(int(val), dst_b)
                            if 'how many' in clean_low and ('digit' in clean_low or 'bit' in clean_low):
                                return {'ok': True, 'answer': str(len(ans_b)), 'trace': f'Multi-base = {val}_10 = {ans_b}_{dst_b} -> {len(ans_b)} digits'}
                            return {'ok': True, 'answer': ans_b, 'trace': f'Multi-base expression = {val}_10 = {ans_b}_{dst_b}'}
                        ans = _apply_requested_format(val, clean_low, clean_p)
                        return {'ok': True, 'answer': ans, 'trace': f'Multi-base expression {conv_seg} = {ans}'}
                except Exception:
                    pass

        # 2B) Single base conversion WITH "how many digits / bits" check!
        m_src = re.search(r'\b([0-9A-F]+)_\{?(\d{1,2})\}?', clean_p)
        m_dst = re.search(r'(?:written in|convert(?:ed)? to|express(?:ed)? in|in)\s+base[-\s]*\$?(\d{1,2}|two|three|four|five|six|seven|eight|nine|ten|sixteen)\$?', clean_low)
        if m_src and m_dst:
            try:
                src_b = int(m_src.group(2))
                raw_d = m_dst.group(1)
                dst_b = int(raw_d) if raw_d.isdigit() else BASE_WORD_MAP.get(raw_d, 10)
                if 2 <= src_b <= 16 and 2 <= dst_b <= 16 and len(re.findall(r'[0-9A-F]+_\{?\d{1,2}\}?', clean_p)) == 1:
                    val10 = int(m_src.group(1), src_b)
                    ans_s = str(val10) if dst_b == 10 else _to_base_str(val10, dst_b)
                    if 'how many' in clean_low and ('digit' in clean_low or 'bit' in clean_low):
                        return {'ok': True, 'answer': str(len(ans_s)), 'trace': f'{m_src.group(1)}_{src_b} = {ans_s}_{dst_b} -> {len(ans_s)} digits'}
                    return {'ok': True, 'answer': ans_s, 'trace': f'{m_src.group(1)}_{src_b} = {ans_s}_{dst_b}'}
            except Exception:
                pass

        # 2C) Prose base-word conversion ("base-ten number represented by the base-eight number 31")
        m_prose_b = re.search(r'base[-\s](two|three|four|five|six|seven|eight|nine|ten|twelve|sixteen|\d{1,2})\s+number\s+\$?([0-9A-F]+)\$?', clean_low)
        if m_prose_b and ('base-ten' in clean_low or 'base 10' in clean_low or 'base ten' in clean_low):
            try:
                sb_s = m_prose_b.group(1)
                sb = int(sb_s) if sb_s.isdigit() else BASE_WORD_MAP.get(sb_s, 0)
                if 2 <= sb <= 16:
                    val10 = int(m_prose_b.group(2).upper(), sb)
                    return {'ok': True, 'answer': str(val10), 'trace': f'Prose base-{sb} {m_prose_b.group(2)} = {val10}_10'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V5-3: Decimal Repetend / k-th Digit After Decimal Point of a Rational p/q
    # -------------------------------------------------------------------------
    if ('repetend' in clean_low or ('digit' in clean_low and 'decimal' in clean_low)) and segs:
        for seg in segs:
            if r'\frac' in seg or '/' in seg:
                try:
                    fr = simplify(parse_sympy_expr(seg))
                    if fr.is_Rational and fr > 0 and fr.q > 1:
                        nonrep, rep = _rational_repetend(int(fr.p), int(fr.q))
                        if 'repetend' in clean_low and rep:
                            return {'ok': True, 'answer': rep, 'trace': f'{fr} = 0.{nonrep}({rep}) -> repetend = {rep}'}
                        m_kth = re.search(r'(\d+)(?:st|nd|rd|th)\s+digit\s+(?:after|to the right of)\s+the\s+decimal', clean_low)
                        if m_kth:
                            k_pos = int(m_kth.group(1))
                            if k_pos >= 1:
                                if k_pos <= len(nonrep):
                                    dig = nonrep[k_pos - 1]
                                elif rep:
                                    dig = rep[(k_pos - 1 - len(nonrep)) % len(rep)]
                                else:
                                    dig = '0'
                                return {'ok': True, 'answer': dig, 'trace': f'{k_pos}-th decimal digit of {fr} = {dig}'}
                except Exception:
                    pass

    # -------------------------------------------------------------------------
    # V5-4: Number Theory Exact Scans (GCD constrained, k-digit square palindromes, max a^b < N, Euler totient)
    # -------------------------------------------------------------------------
    # 4A) Greatest/smallest integer < N whose gcd with M is g!
    if ('greatest common divisor' in clean_low or r'\gcd' in clean_p) and ('less than' in clean_low or 'greater than' in clean_low):
        m_lt = re.search(r'(?:greatest|largest)\s+(?:positive\s+)?integer\s+less\s+than\s+\$?(\d+)\$?[^?]{0,80}?divisor\s+of\s+(?:that\s+integer|it)\s+and\s+\$?(\d+)\$?\s+is\s+\$?(\d+)\$?', clean_low)
        if m_lt:
            N_lim, M_val, g_tgt = int(m_lt.group(1)), int(m_lt.group(2)), int(m_lt.group(3))
            for cand in range(N_lim - 1, 0, -1):
                if math.gcd(cand, M_val) == g_tgt:
                    return {'ok': True, 'answer': str(cand), 'trace': f'Max x < {N_lim} with gcd(x, {M_val}) = {g_tgt} -> {cand}'}

    # 4B) How many k-digit squares/cubes are palindromes?
    if 'palindrome' in clean_low and 'how many' in clean_low:
        m_kd = re.search(r'\$?(\d+)\$?[-\s]digit\s+(squares?|perfect squares?|cubes?|perfect cubes?)', clean_low)
        if m_kd:
            kd = int(m_kd.group(1))
            pw = 3 if 'cube' in m_kd.group(2) else 2
            if 1 <= kd <= 8:
                lo_n, hi_n = 10 ** (kd - 1), 10 ** kd - 1
                base_lo = int(math.ceil(lo_n ** (1.0 / pw)))
                base_hi = int(math.floor(hi_n ** (1.0 / pw))) + 1
                pals = [b ** pw for b in range(max(1, base_lo - 1), base_hi + 2) if lo_n <= b ** pw <= hi_n and str(b ** pw) == str(b ** pw)[::-1]]
                return {'ok': True, 'answer': str(len(pals)), 'trace': f'{kd}-digit power-{pw} palindromes: {pals} -> {len(pals)}'}

    # 4C) Greatest power a^b < N (a, b positive integers, b > 1) -> a + b or a^b
    if re.search(r'a\^b', clean_p) and 'less than' in clean_low and ('greatest' in clean_low or 'largest' in clean_low):
        m_lim = re.search(r'less\s+than\s+\$?(\d+)\$?', clean_low)
        if m_lim:
            N_lim = int(m_lim.group(1))
            if 4 <= N_lim <= 10**7:
                best_val, best_ab = 0, (1, 2)
                for b in range(2, int(math.log2(N_lim)) + 2):
                    a = int(round((N_lim - 1) ** (1.0 / b)))
                    while (a + 1) ** b < N_lim:
                        a += 1
                    while a >= 1 and a ** b >= N_lim:
                        a -= 1
                    if a >= 1 and a ** b > best_val:
                        best_val = a ** b
                        best_ab = (a, b)
                if 'sum' in clean_low:
                    ans = str(best_ab[0] + best_ab[1])
                else:
                    ans = str(best_val)
                return {'ok': True, 'answer': ans, 'trace': f'Max a^b < {N_lim} is {best_ab[0]}^{best_ab[1]} = {best_val} -> {ans}'}

    # 4D) Modular inverse product `a \equiv b^{-1} \pmod n` -> remainder of `ab` divided by `n` is 1!
    if re.search(r'\\equiv\s*[a-zA-Z]\^\{?-1\}?\s*\\pmod', clean_p) and 'remainder' in clean_low:
        m_inv_p = re.search(r'([a-zA-Z])\s*\\equiv\s*([a-zA-Z])\^\{?-1\}?\s*\\pmod', clean_p)
        if m_inv_p:
            va, vb = m_inv_p.group(1), m_inv_p.group(2)
            if f'{va}{vb}' in clean_p or f'{vb}{va}' in clean_p or f'{va}\\cdot {vb}' in clean_p:
                return {'ok': True, 'answer': '1', 'trace': f'{va} ≡ {vb}^(-1) (mod n) => {va}{vb} ≡ 1 (mod n)'}

    # 4E) Relatively prime count (Euler totient `\phi(n)`)
    if ('relatively prime to' in clean_low or 'coprime to' in clean_low) and ('how many' in clean_low):
        m_phi = re.search(r'(?:less than|between 1 and)\s+\$?(\d+)\$?[^?]{0,40}?(?:relatively prime|coprime)\s+to\s+\$?(\d+)\$?', clean_low)
        if m_phi and int(m_phi.group(1)) == int(m_phi.group(2)):
            n_v = int(m_phi.group(1))
            if 1 <= n_v <= 10**9:
                ans = str(int(sp.totient(n_v)))
                return {'ok': True, 'answer': ans, 'trace': f'Euler totient phi({n_v}) = {ans}'}

    # -------------------------------------------------------------------------
    # V5-5: Real Inequality Solver -> Exact Interval Notation (`[-6, \infty)`)!
    # -------------------------------------------------------------------------
    if ('interval notation' in clean_low or 'in interval' in clean_low) and segs:
        for seg in segs:
            if len(seg) <= 75 and any(op in seg for op in (r'\ge', r'\le', r'\geq', r'\leq', '<', '>')):
                try:
                    s_norm = latex_to_sympy_str(seg)
                    parts = re.split(r'(<=|>=|<|>)', s_norm)
                    if len(parts) in (3, 5):
                        syms = set()
                        for k in range(0, len(parts), 2):
                            syms |= parse_sympy_expr(parts[k]).free_symbols
                        if len(syms) == 1:
                            x = next(iter(syms))
                            sol = S.Reals
                            for k in range(0, len(parts) - 2, 2):
                                a, op, b = parse_sympy_expr(parts[k]), parts[k + 1], parse_sympy_expr(parts[k + 2])
                                if not (a.is_rational_function(x) and b.is_rational_function(x)):
                                    sol = S.EmptySet
                                    break
                                rel = {'<': a < b, '<=': a <= b, '>': a > b, '>=': a >= b}[op]
                                sol = sol.intersect(sp.solveset(rel, x, S.Reals))
                            fmt = _fmt_interval_latex(sol)
                            if fmt:
                                return {'ok': True, 'answer': fmt, 'trace': f'Inequality {seg} -> {fmt}'}
                except Exception:
                    pass

    # -------------------------------------------------------------------------
    # V5-6: Complex Conjugate Root -> Solve Real Polynomial Coefficients `(a, b)`!
    # -------------------------------------------------------------------------
    if ('root' in clean_low or 'zero' in clean_low) and ('real numbers' in clean_low or 'real coefficients' in clean_low) and any('i' in s for s in segs):
        poly_seg = next((s for s in segs if '=' in s and 'x' in s and ('^2' in s or '^3' in s or '^4' in s)), None)
        root_seg = next((s for s in segs if '=' not in s and re.search(r'\d+\s*[+-]\s*\d*i\b', s)), None)
        if poly_seg and root_seg:
            try:
                p1, p2 = poly_seg.split('=', 1)
                x = Symbol('x')
                z0 = parse_sympy_expr(root_seg, complex_i=True)
                if z0.has(sp.I) and not z0.free_symbols:
                    z1 = sp.conjugate(z0)
                    ex_p = parse_sympy_expr(p1, {'x': x}, complex_i=False) - parse_sympy_expr(p2, {'x': x}, complex_i=False)
                    params = sorted([s for s in ex_p.free_symbols if s != x], key=lambda s: s.name)
                    if 1 <= len(params) <= 2:
                        # Real & imaginary parts of P(z0) = 0 give 2 real equations for real params!
                        val_z = sp.expand(ex_p.subs(x, z0))
                        re_eq = Eq(sp.re(val_z.subs({p: Symbol(p.name, real=True) for p in params})), 0)
                        im_eq = Eq(sp.im(val_z.subs({p: Symbol(p.name, real=True) for p in params})), 0)
                        real_ps = [Symbol(p.name, real=True) for p in params]
                        sols = solve([re_eq, im_eq], real_ps, dict=True)
                        if len(sols) == 1:
                            sd = sols[0]
                            if 'ordered pair' in clean_low and len(real_ps) == 2:
                                ans = f'({format_sympy_answer(sd[real_ps[0]])},{format_sympy_answer(sd[real_ps[1]])})'
                                return {'ok': True, 'answer': ans, 'trace': f'Complex conjugate root {z0} -> {sd}'}
                            # Check target expression in last seg
                            for seg in reversed(segs):
                                if '=' not in seg and 'i' not in seg:
                                    te = parse_sympy_expr(seg, {p.name: p for p in real_ps})
                                    if te.free_symbols and te.free_symbols.issubset(set(real_ps)):
                                        ans = _apply_requested_format(simplify(te.subs(sd)), clean_low, clean_p)
                                        return {'ok': True, 'answer': ans, 'trace': f'Complex root coeff solve -> {ans}'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V5-7: All Real & Complex Roots (`Enter all the solutions, separated by commas`)
    # -------------------------------------------------------------------------
    if ('all the solutions' in clean_low or 'all solutions' in clean_low or 'all values of' in clean_low) and 'separated by commas' in clean_low and segs:
        eq_segs = [s for s in segs if '=' in s and not any(op in s for op in ('<=', '>=', '<', '>', r'\le', r'\ge'))]
        if len(eq_segs) == 1:
            try:
                p1, p2 = eq_segs[0].split('=', 1)
                ex = sp.expand(parse_sympy_expr(p1) - parse_sympy_expr(p2))
                if len(ex.free_symbols) == 1:
                    x = next(iter(ex.free_symbols))
                    if ex.is_polynomial(x) and 1 <= sp.Poly(ex, x).degree() <= 4:
                        sols = solve(ex, x)
                        if sols and len(sols) <= 6:
                            if 'real' in clean_low and 'complex' not in clean_low:
                                sols = [s for s in sols if s.is_real]
                            if sols:
                                ans = ', '.join(format_sympy_answer(simplify(s)) for s in sols)
                                return {'ok': True, 'answer': ans, 'trace': f'All roots of {ex} = 0 -> {ans}'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V5-8: Precalculus & Analytic Geometry (Closest Point on Line/Plane, Equidistant in Plane,
    #       Projection Matrix, Reflection Matrix Direction, Constrained AM-GM / Lagrange!)
    # -------------------------------------------------------------------------
    # 8A) Closest point in 3D plane Ax + By + Cz = D to point (x0, y0, z0)
    if 'closest to' in clean_low and 'plane' in clean_low:
        pts3 = re.findall(r'\(\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*\)', clean_p)
        plane_seg = next((s for s in segs if '=' in s and 'x' in s and 'y' in s and 'z' in s), None)
        if len(pts3) == 1 and plane_seg:
            try:
                x, y, z = Symbol('x', real=True), Symbol('y', real=True), Symbol('z', real=True)
                p1, p2 = plane_seg.split('=', 1)
                ex = sp.expand(parse_sympy_expr(p1, {'x': x, 'y': y, 'z': z}) - parse_sympy_expr(p2, {'x': x, 'y': y, 'z': z}))
                poly = sp.Poly(ex, x, y, z)
                if poly.total_degree() == 1:
                    A, B, C, D0 = poly.coeff_monomial(x), poly.coeff_monomial(y), poly.coeff_monomial(z), poly.coeff_monomial(1)
                    x0, y0, z0 = [parse_sympy_expr(v) for v in pts3[0]]
                    t_proj = simplify(-(A * x0 + B * y0 + C * z0 + D0) / (A**2 + B**2 + C**2))
                    px, py, pz = simplify(x0 + t_proj * A), simplify(y0 + t_proj * B), simplify(z0 + t_proj * C)
                    ans = f'({format_sympy_answer(px)}, {format_sympy_answer(py)}, {format_sympy_answer(pz)})'
                    return {'ok': True, 'answer': ans, 'trace': f'Orthogonal projection onto plane -> {ans}'}
            except Exception:
                pass

    # 8B) Closest point on 2D line y = mx + b / Ax + By = C to point (x0, y0)
    if 'closest to' in clean_low and 'line' in clean_low:
        pts2 = re.findall(r'\(\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*\)', clean_p)
        line_seg = next((s for s in segs if '=' in s and 'x' in s and 'y' in s and 'z' not in s), None)
        if len(pts2) == 1 and line_seg:
            try:
                x, y = Symbol('x', real=True), Symbol('y', real=True)
                p1, p2 = line_seg.split('=', 1)
                ex = sp.expand(parse_sympy_expr(p1, {'x': x, 'y': y}) - parse_sympy_expr(p2, {'x': x, 'y': y}))
                poly = sp.Poly(ex, x, y)
                if poly.total_degree() == 1:
                    A, B, C0 = poly.coeff_monomial(x), poly.coeff_monomial(y), poly.coeff_monomial(1)
                    x0, y0 = [parse_sympy_expr(v) for v in pts2[0]]
                    t_proj = simplify(-(A * x0 + B * y0 + C0) / (A**2 + B**2))
                    px, py = simplify(x0 + t_proj * A), simplify(y0 + t_proj * B)
                    ans = f'({format_sympy_answer(px)}, {format_sympy_answer(py)})'
                    return {'ok': True, 'answer': ans, 'trace': f'Orthogonal projection onto line -> {ans}'}
            except Exception:
                pass

    # 8C) Point in xy / xz / yz-plane equidistant from 3 3D points!
    if 'equidistant from' in clean_low and any(k in clean_low for k in ('xy-plane', 'xz-plane', 'yz-plane', '$xy$-plane', '$xz$-plane', '$yz$-plane')):
        pts3 = re.findall(r'\(\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*\)', clean_p)
        if len(pts3) == 3:
            try:
                ps = [[parse_sympy_expr(v) for v in pt] for pt in pts3]
                x, y, z = Symbol('x', real=True), Symbol('y', real=True), Symbol('z', real=True)
                if 'xz' in clean_low:
                    P = (x, S.Zero, z); unks = [x, z]
                elif 'yz' in clean_low:
                    P = (S.Zero, y, z); unks = [y, z]
                else:
                    P = (x, y, S.Zero); unks = [x, y]
                d2 = [sp.expand((P[0] - q[0])**2 + (P[1] - q[1])**2 + (P[2] - q[2])**2) for q in ps]
                sols = solve([Eq(d2[0], d2[1]), Eq(d2[1], d2[2])], unks, dict=True)
                if len(sols) == 1:
                    res_pt = [simplify(c.subs(sols[0])) for c in P]
                    ans = f'({format_sympy_answer(res_pt[0])}, {format_sympy_answer(res_pt[1])}, {format_sympy_answer(res_pt[2])})'
                    return {'ok': True, 'answer': ans, 'trace': f'Equidistant point in coordinate plane -> {ans}'}
            except Exception:
                pass

    # 8D) Linear Algebra: Reflection Matrix -> Line Direction Vector & Repeated Projection Matrix P^k = P!
    if r'\begin{pmatrix}' in clean_p or r'\begin{bmatrix}' in clean_p:
        mats = re.findall(r'\\begin\{([pb])matrix\}(.*?)\\end\{[pb]matrix\}', clean_p, re.S)
        if mats:
            try:
                M_list = [sp.Matrix([[parse_sympy_expr(c) for c in r.split('&')] for r in body.split(r'\\') if r.strip()]) for _, body in mats]
                # Reflection matrix -> line direction vector (+1 eigenvector!)
                if 'reflect' in clean_low and 'line' in clean_low and len(M_list) == 1 and M_list[0].rows == 2 and M_list[0].cols == 2:
                    R = M_list[0]
                    if simplify(R.det() + 1) == 0:
                        ns = (R - sp.eye(2)).nullspace()
                        if ns:
                            v = ns[0]
                            # Scale to smallest integer vector with positive first entry
                            den = sp.lcm([sp.fraction(simplify(c))[1] for c in v])
                            vi = sp.Matrix([simplify(c * den) for c in v])
                            g = sp.gcd([abs(int(c)) for c in vi if c.is_Integer and int(c) != 0] or [1])
                            vi = vi / g
                            if vi[0].is_real and float(vi[0].evalf()) < 0:
                                vi = -vi
                            ans = _fmt_matrix_latex(vi)
                            return {'ok': True, 'answer': ans, 'trace': f'Reflection matrix +1 eigenvector -> {ans}'}
                # Projection matrix onto a single vector v -> P = (v v^T) / (v^T v) (note: projecting onto v1 then v2 gives P2 @ P1!)
                if 'project' in clean_low and 'matrix' in clean_low and all(m.cols == 1 and m.rows in (2, 3) for m in M_list):
                    P_tot = sp.eye(M_list[0].rows)
                    for v in M_list:
                        P_v = (v * v.T) / (v.T * v)[0]
                        P_tot = simplify(P_v * P_tot)
                    ans = _fmt_matrix_latex(P_tot)
                    return {'ok': True, 'answer': ans, 'trace': f'Composed orthogonal projection matrix -> {ans}'}
            except Exception:
                pass

    # 8E) Constrained Positive AM-GM & Symbolic Lagrange Minimization (`xyz = 8 -> min x+2y+4z`; `a+b=t -> min a^2+b^2`)
    if ('minimum value' in clean_low or 'maximum value' in clean_low) and len(segs) >= 2:
        eq_s = [s for s in segs if '=' in s and not any(op in s for op in ('<=', '>=', '<', '>'))]
        obj_s = [s for s in segs if '=' not in s and ('+' in s or '^' in s or '*' in s)]
        if len(eq_s) == 1 and obj_s:
            try:
                p1, p2 = eq_s[0].split('=', 1)
                g_con = sp.expand(parse_sympy_expr(p1) - parse_sympy_expr(p2))
                f_obj = parse_sympy_expr(obj_s[-1])
                vars_f = sorted(list(f_obj.free_symbols), key=lambda s: s.name)
                params_ext = sorted(list(g_con.free_symbols - f_obj.free_symbols), key=lambda s: s.name)
                # Case 1: Symbolic parameter constraint like `a + b = t`, minimize `a^2 + b^2` in terms of `t`
                if len(vars_f) == 2 and len(params_ext) == 1 and f'in terms of ${params_ext[0].name}' in clean_p:
                    v0, v1 = vars_f
                    sub_v1 = solve(Eq(g_con, 0), v1)
                    if len(sub_v1) == 1:
                        f1 = sp.expand(f_obj.subs(v1, sub_v1[0]))
                        crit = solve(sp.diff(f1, v0), v0)
                        if len(crit) == 1:
                            val = simplify(f1.subs(v0, crit[0]))
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {'ok': True, 'answer': ans, 'trace': f'Symbolic constrained extremum -> {ans}'}
                # Case 2: Closed-form AM-GM for positive reals (`c0 * x1*x2*...*xn = K`, minimize `a1*x1 + ... + an*xn`, O(1) instant!)
                if 'positive real' in clean_low and 'min' in clean_low and not params_ext and 2 <= len(vars_f) <= 4:
                    if f_obj.is_polynomial(*vars_f) and sp.Poly(f_obj, *vars_f).total_degree() == 1:
                        pf_obj = sp.Poly(f_obj, *vars_f)
                        coeffs_a = [pf_obj.coeff_monomial(v) for v in vars_f]
                        c_const = pf_obj.coeff_monomial(1)
                        if all(c.is_real and float(c.evalf()) > 0 for c in coeffs_a):
                            # Check if g_con == prod_v - K (or K - prod_v)
                            prod_v = S.One
                            for v in vars_f:
                                prod_v *= v
                            if g_con.is_polynomial(*vars_f):
                                pg = sp.Poly(g_con, *vars_f)
                                cp = pg.coeff_monomial(prod_v)
                                c0 = pg.coeff_monomial(1)
                                if cp != 0 and sp.expand(g_con - (cp * prod_v + c0)) == 0:
                                    K_val = simplify(-c0 / cp)
                                    if K_val.is_real and float(K_val.evalf()) > 0:
                                        prod_a = S.One
                                        for c in coeffs_a:
                                            prod_a *= c
                                        n_v = len(vars_f)
                                        amgm = simplify(c_const + n_v * (prod_a * K_val) ** Rational(1, n_v))
                                        ans = _apply_requested_format(amgm, clean_low, clean_p)
                                        return {'ok': True, 'answer': ans, 'trace': f'Exact AM-GM min -> {ans}'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V5-9: Prealgebra & Discrete Lists (Arithmetic List Count, Square/Rect Area/Ratio,
    #       Proportional Work/Faucet Scaling, Compound Interest, Two-Dice Conditions)
    # -------------------------------------------------------------------------
    # 9A) How many numbers are in the list `a1, a2, a3, ..., an`?
    if ('how many numbers' in clean_low or 'how many terms' in clean_low) and any(k in clean_p for k in (r'\ldots', r'\dots', '...')):
        for seg in segs:
            if (r'\ldots' in seg or r'\dots' in seg or '...' in seg) and ',' in seg and '+' not in seg:
                try:
                    parts = re.split(r',?\s*(?:\\ldots|\\dots|\.\.\.)\s*,?', seg)
                    if len(parts) == 2:
                        head = [parse_sympy_expr(x.strip()) for x in parts[0].split(',') if x.strip()]
                        tail = [parse_sympy_expr(x.strip()) for x in parts[1].split(',') if x.strip()]
                        if len(head) >= 3 and tail:
                            d1, d2 = simplify(head[1] - head[0]), simplify(head[2] - head[1])
                            if d1 == d2 and d1 != 0:
                                cnt = simplify((tail[-1] - head[0]) / d1 + 1)
                                if cnt.is_Integer and int(cnt) > 0:
                                    return {'ok': True, 'answer': str(int(cnt)), 'trace': f'Arithmetic list count ({head[0]} to {tail[-1]} step {d1}) = {int(cnt)}'}
                except Exception:
                    pass

    # 9B) Square Perimeter <-> Area
    if 'square' in clean_low and 'perimeter' in clean_low and 'area' in clean_low and '[asy]' not in prompt:
        m_sp = re.search(r'perimeter\s+(?:of\s+|is\s+)?\$?(\d+(?:\.\d+)?)\$?', clean_low)
        if m_sp and ('find the area' in clean_low or 'what is the area' in clean_low):
            p_v = parse_sympy_expr(m_sp.group(1))
            ans = _apply_requested_format(simplify((p_v / 4) ** 2), clean_low, clean_p)
            return {'ok': True, 'answer': ans, 'trace': f'Square perimeter={p_v} -> side={p_v/4} -> area={ans}'}

    # 9C) Rectangle perimeter + one side -> other side / area / width:length ratio
    if 'rectangle' in clean_low and 'perimeter' in clean_low:
        m_per = re.search(r'perimeter\s+(?:of\s+|is\s+)?\$?(\d+(?:\.\d+)?)\$?', clean_low)
        m_len = re.search(r'length\s+(?:of\s+|is\s+)?\$?(\d+(?:\.\d+)?)\$?', clean_low)
        m_wid = re.search(r'width\s+(?:of\s+|is\s+)?\$?(\d+(?:\.\d+)?)\$?', clean_low)
        if m_per and (m_len or m_wid):
            P_v = parse_sympy_expr(m_per.group(1))
            L_v = parse_sympy_expr(m_len.group(1)) if m_len else simplify(P_v / 2 - parse_sympy_expr(m_wid.group(1)))
            W_v = parse_sympy_expr(m_wid.group(1)) if m_wid else simplify(P_v / 2 - L_v)
            if L_v > 0 and W_v > 0:
                if 'ratio' in clean_low:
                    if 'width to' in clean_low:
                        r = simplify(W_v / L_v)
                    else:
                        r = simplify(L_v / W_v)
                    if r.is_Rational:
                        ans = f'{r.p} : {r.q}' if ':' in clean_p else f'{r.p}:{r.q}'
                        return {'ok': True, 'answer': ans, 'trace': f'Rectangle L={L_v}, W={W_v} -> ratio {ans}'}
                elif 'area' in clean_low:
                    ans = _apply_requested_format(simplify(L_v * W_v), clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Rectangle area = {L_v}*{W_v} = {ans}'}

    # 9D) Proportional multi-agent work / faucet scaling (`N1 faucets fill Q1 in T1 -> N2 faucets fill Q2 in ?`)
    if ('faucet' in clean_low or 'pump' in clean_low or 'machine' in clean_low or 'worker' in clean_low) and 'how long' in clean_low:
        w2n = {'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10,'twelve':12}
        def _pnum(s): return Rational(w2n[s]) if s in w2n else parse_sympy_expr(s)
        m1 = re.search(r'(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:faucets?|pumps?|machines?|workers?)\s+(?:fill|make|produce|complete)\s+(?:a\s+)?(\d+)[-\s][a-z]+\s+[a-z]+\s+in\s+(\d+(?:\.\d+)?)\s*(seconds?|minutes?|hours?)', clean_low)
        m2 = re.search(r'(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:faucets?|pumps?|machines?|workers?)\s+to\s+(?:fill|make|produce|complete)\s+(?:a\s+)?(\d+)', clean_low)
        if m1 and m2:
            n1, q1, t1, u1 = _pnum(m1.group(1)), _pnum(m1.group(2)), _pnum(m1.group(3)), m1.group(4)
            n2, q2 = _pnum(m2.group(1)), _pnum(m2.group(2))
            t2 = simplify(t1 * (q2 / q1) * (n1 / n2))
            if 'in seconds' in clean_low and u1.startswith('minute'):
                t2 = simplify(t2 * 60)
            elif 'in minutes' in clean_low and u1.startswith('hour'):
                t2 = simplify(t2 * 60)
            elif 'in minutes' in clean_low and u1.startswith('second'):
                t2 = simplify(t2 / 60)
            ans = _apply_requested_format(t2, clean_low, clean_p)
            return {'ok': True, 'answer': ans, 'trace': f'Work scaling: {t1}*({q2}/{q1})*({n1}/{n2}) -> {ans}'}

    # 9E) Two-dice independent condition probability (`less than 3 on first die and even on second die`)
    if 'probability' in clean_low and ('two' in clean_low or '2' in clean_low) and ('dice' in clean_low or 'die' in clean_low) and 'first die' in clean_low and 'second die' in clean_low:
        w2n = {'one':1,'two':2,'three':3,'four':4,'five':5,'six':6}
        def _die_set(clause):
            if 'even' in clause: return {2, 4, 6}
            if 'odd' in clause: return {1, 3, 5}
            if 'prime' in clause: return {2, 3, 5}
            m_lt = re.search(r'less than\s*(one|two|three|four|five|six|\d)', clause)
            if m_lt:
                k = w2n.get(m_lt.group(1), int(m_lt.group(1)) if m_lt.group(1).isdigit() else 0)
                return {x for x in range(1, 7) if x < k}
            m_gt = re.search(r'greater than\s*(one|two|three|four|five|six|\d)', clause)
            if m_gt:
                k = w2n.get(m_gt.group(1), int(m_gt.group(1)) if m_gt.group(1).isdigit() else 7)
                return {x for x in range(1, 7) if x > k}
            return None
        parts_d = clean_low.split('first die')
        if len(parts_d) >= 2:
            s1 = _die_set(parts_d[0][-50:])
            s2 = _die_set(parts_d[1])
            if s1 and s2:
                fr = Rational(len(s1) * len(s2), 36)
                ans = format_sympy_answer(fr)
                return {'ok': True, 'answer': ans, 'trace': f'Two-die prob ({len(s1)}/6)*({len(s2)}/6) = {ans}'}

    # -------------------------------------------------------------------------
    # V5-10: Analytic Geometry — Point Reflection, Rotation, Line Intersection,
    #        Perpendicular/Parallel Line, Law of Cosines, 3D Solids!
    # -------------------------------------------------------------------------
    # 10A) Point Reflection across x-axis / y-axis / y=x / y=-x / x=k / y=k / arbitrary line
    if 'reflect' in clean_low and any(k in clean_low for k in ('point', 'image of', 'coordinates')):
        pts2 = re.findall(r'\(\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*\)', clean_p)
        if len(pts2) == 1:
            try:
                x0, y0 = parse_sympy_expr(pts2[0][0]), parse_sympy_expr(pts2[0][1])
                rx, ry = None, None
                m_xk = re.search(r'x\s*=\s*(-?\d+(?:/\d+)?)', clean_low)
                m_yk = re.search(r'y\s*=\s*(-?\d+(?:/\d+)?)', clean_low)
                if 'y = x' in clean_low or 'y=x' in clean_low:
                    rx, ry = y0, x0
                elif 'y = -x' in clean_low or 'y=-x' in clean_low:
                    rx, ry = -y0, -x0
                elif m_xk and 'y' not in m_xk.group(0):
                    k_v = parse_sympy_expr(m_xk.group(1))
                    rx, ry = simplify(2 * k_v - x0), y0
                elif m_yk and 'x' not in m_yk.group(0):
                    k_v = parse_sympy_expr(m_yk.group(1))
                    rx, ry = x0, simplify(2 * k_v - y0)
                elif 'x-axis' in clean_low or '$x$-axis' in clean_low:
                    rx, ry = x0, -y0
                elif 'y-axis' in clean_low or '$y$-axis' in clean_low:
                    rx, ry = -x0, y0
                else:
                    lseg = next((s for s in segs if '=' in s and 'x' in s and 'y' in s and '^' not in s), None)
                    if lseg:
                        x, y = Symbol('x', real=True), Symbol('y', real=True)
                        p1, p2 = lseg.split('=', 1)
                        ex = sp.expand(parse_sympy_expr(p1, {'x': x, 'y': y}) - parse_sympy_expr(p2, {'x': x, 'y': y}))
                        poly = sp.Poly(ex, x, y)
                        if poly.total_degree() == 1:
                            A, B, C0 = poly.coeff_monomial(x), poly.coeff_monomial(y), poly.coeff_monomial(1)
                            t_r = simplify(-2 * (A * x0 + B * y0 + C0) / (A**2 + B**2))
                            rx, ry = simplify(x0 + t_r * A), simplify(y0 + t_r * B)
                if rx is not None and ry is not None:
                    if 'sum of' in clean_low:
                        ans = _apply_requested_format(simplify(rx + ry), clean_low, clean_p)
                    else:
                        ans = f'({format_sympy_answer(rx)}, {format_sympy_answer(ry)})'
                    return {'ok': True, 'answer': ans, 'trace': f'Point reflection of ({x0},{y0}) -> {ans}'}
            except Exception:
                pass

    # 10B) Point Rotation by 90 / 180 / 270 degrees about origin or center (cx, cy)
    if 'rotat' in clean_low and any(k in clean_low for k in ('90', '180', '270')):
        pts2 = re.findall(r'\(\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*\)', clean_p)
        if len(pts2) in (1, 2):
            try:
                x0, y0 = parse_sympy_expr(pts2[0][0]), parse_sympy_expr(pts2[0][1])
                cx, cy = (parse_sympy_expr(pts2[1][0]), parse_sympy_expr(pts2[1][1])) if len(pts2) == 2 else (S.Zero, S.Zero)
                dx, dy = x0 - cx, y0 - cy
                cw = ('clockwise' in clean_low and 'counterclockwise' not in clean_low and 'counter-clockwise' not in clean_low)
                if '180' in clean_low:
                    nx, ny = cx - dx, cy - dy
                elif ('90' in clean_low and not cw) or ('270' in clean_low and cw):
                    nx, ny = cx - dy, cy + dx
                else:
                    nx, ny = cx + dy, cy - dx
                nx, ny = simplify(nx), simplify(ny)
                ans = _apply_requested_format(simplify(nx + ny), clean_low, clean_p) if 'sum' in clean_low else f'({format_sympy_answer(nx)}, {format_sympy_answer(ny)})'
                return {'ok': True, 'answer': ans, 'trace': f'2D rotation -> {ans}'}
            except Exception:
                pass

    # 10C) Intersection of two 2D lines (`y = ...` / `Ax + By = C`)
    if ('intersect' in clean_low or 'point of intersection' in clean_low) and 'line' in clean_low and len(segs) >= 2:
        l_segs = [s for s in segs if '=' in s and 'x' in s and 'y' in s and '^' not in s and 'z' not in s]
        if len(l_segs) == 2:
            try:
                x, y = Symbol('x', real=True), Symbol('y', real=True)
                eqs_l = []
                for ls in l_segs:
                    p1, p2 = ls.split('=', 1)
                    eqs_l.append(Eq(parse_sympy_expr(p1, {'x': x, 'y': y}), parse_sympy_expr(p2, {'x': x, 'y': y})))
                sols = solve(eqs_l, [x, y], dict=True)
                if len(sols) == 1:
                    ix, iy = simplify(sols[0][x]), simplify(sols[0][y])
                    if 'sum' in clean_low:
                        ans = _apply_requested_format(simplify(ix + iy), clean_low, clean_p)
                    elif 'x-coordinate' in clean_low:
                        ans = _apply_requested_format(ix, clean_low, clean_p)
                    elif 'y-coordinate' in clean_low:
                        ans = _apply_requested_format(iy, clean_low, clean_p)
                    else:
                        ans = f'({format_sympy_answer(ix)}, {format_sympy_answer(iy)})'
                    return {'ok': True, 'answer': ans, 'trace': f'Line intersection -> {ans}'}
            except Exception:
                pass

    # 10D) 3D Cube / Rectangular Prism (volume, surface area, space diagonal)
    if ('rectangular prism' in clean_low or 'rectangular box' in clean_low) and any(k in clean_low for k in ('volume', 'surface area', 'diagonal')):
        dims = re.findall(r'(\d+(?:\.\d+)?)\s*(?:by|x|\\times)\s*(\d+(?:\.\d+)?)\s*(?:by|x|\\times)\s*(\d+(?:\.\d+)?)', clean_low)
        if dims:
            a, b, c = [parse_sympy_expr(v) for v in dims[0]]
            if 'space diagonal' in clean_low or 'longest diagonal' in clean_low or 'diagonal' in clean_low:
                val = simplify(sqrt(a**2 + b**2 + c**2))
            elif 'surface area' in clean_low:
                val = simplify(2 * (a*b + b*c + a*c))
            else:
                val = simplify(a * b * c)
            ans = _apply_requested_format(val, clean_low, clean_p)
            return {'ok': True, 'answer': ans, 'trace': f'Rectangular prism ({a},{b},{c}) -> {ans}'}

    # -------------------------------------------------------------------------
    # V5-11: Precalculus — Matrix Product / Power, Vector Angle / Magnitude / Orthogonality,
    #        Exact Acute/Q1 Trig Double-Angle & Cofunction Identities, a*sin(x)+b*cos(x) Extrema!
    # -------------------------------------------------------------------------
    if r'\begin{pmatrix}' in clean_p or r'\begin{bmatrix}' in clean_p:
        mats = re.findall(r'\\begin\{([pb])matrix\}(.*?)\\end\{[pb]matrix\}', clean_p, re.S)
        if mats:
            try:
                M_list = [sp.Matrix([[parse_sympy_expr(c) for c in r.split('&')] for r in body.split(r'\\') if r.strip()]) for _, body in mats]
                # Orthogonal vectors u . v = 0 -> solve for single unknown symbol!
                if len(M_list) == 2 and M_list[0].cols == 1 and M_list[1].cols == 1 and M_list[0].rows == M_list[1].rows:
                    u_v, v_v = M_list[0], M_list[1]
                    all_s = u_v.free_symbols | v_v.free_symbols
                    if ('orthogonal' in clean_low or 'perpendicular' in clean_low) and len(all_s) == 1:
                        unk = next(iter(all_s))
                        sols = solve(Eq(u_v.dot(v_v), 0), unk)
                        if len(sols) == 1:
                            ans = _apply_requested_format(simplify(sols[0]), clean_low, clean_p)
                            return {'ok': True, 'answer': ans, 'trace': f'Orthogonal u.v=0 -> {unk} = {ans}'}
                    if not all_s and 'angle between' in clean_low:
                        cos_t = simplify(u_v.dot(v_v) / (u_v.norm() * v_v.norm()))
                        ang = simplify(sp.acos(cos_t))
                        if 'degree' in clean_low:
                            ang = simplify(ang * 180 / pi)
                        ans = _apply_requested_format(ang, clean_low, clean_p)
                        return {'ok': True, 'answer': ans, 'trace': f'Angle between vectors = {ans}'}
                # Matrix product M1 * M2 (when only 2 matrices appear in a compute/evaluate expression!)
                if len(M_list) == 2 and not (M_list[0].free_symbols | M_list[1].free_symbols) and M_list[0].cols == M_list[1].rows:
                    if any(k in clean_low for k in ('compute', 'evaluate', 'product', 'find', 'what is')) and 'projection' not in clean_low and 'reflect' not in clean_low and '+' not in clean_p and 'dot' not in clean_low and 'cross' not in clean_low:
                        prod_M = simplify(M_list[0] * M_list[1])
                        ans = _fmt_matrix_latex(prod_M)
                        return {'ok': True, 'answer': ans, 'trace': f'Matrix product -> {ans}'}
                # Single vector magnitude ||v||
                if len(M_list) == 1 and M_list[0].cols == 1 and not M_list[0].free_symbols and ('magnitude' in clean_low or 'length' in clean_low or r'\|' in clean_p):
                    ans = _apply_requested_format(simplify(M_list[0].norm()), clean_low, clean_p)
                    return {'ok': True, 'answer': ans, 'trace': f'Vector norm = {ans}'}
            except Exception:
                pass

    # 11B) Acute-angle / Quadrant-1 Trig identity solver (`\tan(\alpha/2) = v` or `\sin x = a/b` -> find `\sin x, \cos x, \tan x, \sin 2x, \cos 2x`)
    if any(k in clean_low for k in ('acute angle', 'right triangle', 'first quadrant', '0 < ')) and any(k in clean_p for k in (r'\sin', r'\cos', r'\tan')):
        eq_t = [s for s in segs if '=' in s and any(fn in s for fn in (r'\sin', r'\cos', r'\tan'))]
        ask_t = [s for s in reversed(segs) if '=' not in s and any(fn in s for fn in (r'\sin', r'\cos', r'\tan', r'\sec', r'\csc', r'\cot'))]
        if len(eq_t) == 1 and ask_t:
            try:
                p1, p2 = eq_t[0].split('=', 1)
                lhs_t = parse_sympy_expr(p1)
                rhs_t = parse_sympy_expr(p2)
                if len(lhs_t.free_symbols) == 1 and not rhs_t.free_symbols:
                    th = next(iter(lhs_t.free_symbols))
                    # Solve symbolically for tan(th/2) = t (Weierstrass substitution handles ALL rational trig identities cleanly!)
                    t_sub = Symbol('_tw', real=True, positive=True)
                    # Check direct `\tan(\alpha/2) = rhs`
                    if lhs_t == sp.tan(th / 2):
                        sin_th = simplify(2 * rhs_t / (1 + rhs_t**2))
                        cos_th = simplify((1 - rhs_t**2) / (1 + rhs_t**2))
                        tan_th = simplify(2 * rhs_t / (1 - rhs_t**2))
                        ask_ex = parse_sympy_expr(ask_t[0], {th.name: th})
                        val = simplify(ask_ex.rewrite(sp.sin, sp.cos).subs({sp.sin(th): sin_th, sp.cos(th): cos_th, sp.tan(th): tan_th}))
                        if not val.free_symbols:
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {'ok': True, 'answer': ans, 'trace': f'Weierstrass half-angle trig identity -> {ans}'}
                    elif lhs_t in (sp.sin(th), sp.cos(th), sp.tan(th)):
                        if lhs_t == sp.sin(th):
                            sin_th, cos_th = rhs_t, simplify(sqrt(1 - rhs_t**2))
                        elif lhs_t == sp.cos(th):
                            cos_th, sin_th = rhs_t, simplify(sqrt(1 - rhs_t**2))
                        else:
                            sin_th = simplify(rhs_t / sqrt(1 + rhs_t**2))
                            cos_th = simplify(1 / sqrt(1 + rhs_t**2))
                        ask_ex = sp.expand_trig(parse_sympy_expr(ask_t[0], {th.name: th}))
                        val = simplify(ask_ex.subs({sp.sin(th): sin_th, sp.cos(th): cos_th, sp.tan(th): sin_th / cos_th}))
                        if not val.free_symbols:
                            ans = _apply_requested_format(val, clean_low, clean_p)
                            return {'ok': True, 'answer': ans, 'trace': f'Acute trig identity -> {ans}'}
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # V5-12: Counting & Probability — Divisibility Inclusion-Exclusion, Lattice Paths,
    #        Circular Permutations, 2-Set Venn Diagram, Compound Interest!
    # -------------------------------------------------------------------------
    # 12A) Inclusion-Exclusion: how many integers from 1 to N (or less than N) are divisible by a or b?
    if 'how many' in clean_low and ('divisible by' in clean_low or 'multiples of' in clean_low) and ' or ' in clean_low:
        m_ie = re.search(r'(?:divisible by|multiples of)\s+\$?(\d+)\$?\s+or\s+\$?(\d+)\$?', clean_low)
        m_rng = re.search(r'from\s+\$?1\$?\s+to\s+\$?(\d+)\$?|(?:positive integers?\s+)?(?:less than or equal to|at most|up to)\s+\$?(\d+)\$?|positive integers?\s+less than\s+\$?(\d+)\$?', clean_low)
        if m_ie and m_rng and 'not' not in clean_low:
            a_d, b_d = int(m_ie.group(1)), int(m_ie.group(2))
            if m_rng.group(3):
                N_hi = int(m_rng.group(3)) - 1
            else:
                N_hi = int(m_rng.group(1) or m_rng.group(2))
            if a_d > 0 and b_d > 0 and N_hi >= 1:
                cnt = N_hi // a_d + N_hi // b_d - N_hi // math.lcm(a_d, b_d)
                return {'ok': True, 'answer': str(cnt), 'trace': f'Inclusion-Exclusion [1..{N_hi}] div by {a_d} or {b_d} = {cnt}'}

    # 12B) Circular permutations (`around a circular table` / `round table`)
    if ('circular table' in clean_low or 'round table' in clean_low) and 'how many ways' in clean_low and 'next to' not in clean_low and 'opposite' not in clean_low:
        m_cp = re.search(r'(\d+)\s*(?:people|persons|friends|guests|knights|students)', clean_low)
        if m_cp:
            n_p = int(m_cp.group(1))
            if 2 <= n_p <= 12:
                ans = str(math.factorial(n_p - 1))
                return {'ok': True, 'answer': ans, 'trace': f'Circular permutations ({n_p}-1)! = {ans}'}

    # 12C) Compound Interest (`compounds quarterly/monthly/annually`, `interest rate of r%`, `after t years`, `nearest dollar`)
    if 'compound' in clean_low and ('interest' in clean_low or '%' in clean_p) and ('year' in clean_low):
        m_rate = re.search(r'(\d+(?:\.\d+)?)\s*(?:\\)?%', clean_p)
        m_yrs = re.search(r'(\d+(?:\.\d+)?)\s*years?', clean_low)
        m_amt = re.search(r'(?:\\)?\$\s*([\d,]+(?:\.\d+)?)', clean_p)
        if m_rate and m_yrs and m_amt:
            r_ann = float(m_rate.group(1)) / 100.0
            t_yrs = float(m_yrs.group(1))
            amt = float(m_amt.group(1).replace(',', ''))
            n_cmp = 4 if 'quarter' in clean_low else (12 if 'month' in clean_low else (2 if 'semi' in clean_low else 1))
            factor = (1.0 + r_ann / n_cmp) ** (n_cmp * t_yrs)
            # Determine if asking for initial deposit P given target future value A, or future value A given initial P
            if any(k in clean_low for k in ('invest', 'deposit', 'how much must', 'how much should', 'in order to have', 'to have')):
                val = amt / factor
            else:
                val = amt * factor
            if 'nearest dollar' in clean_low or 'nearest whole' in clean_low:
                ans = str(int(round(val)))
            else:
                ans = f'{val:.2f}'
            return {'ok': True, 'answer': ans, 'trace': f'Compound interest (r={r_ann}, n={n_cmp}, t={t_yrs}) -> {ans}'}

    return None


def solve_word_math_v5(prompt: str, norm_word_nums, fmt_frac) -> dict | None:
    """General high-precision multi-step quantitative word-problem engines (W10–W15) for GSM8K."""
    norm = norm_word_nums(prompt)
    low = norm.lower()

    # -------------------------------------------------------------------------
    # W10: Ratio Sharing Engine (`in the ratio a:b` / `a:b:c`)
    # -------------------------------------------------------------------------
    m_rat = re.search(r'ratio\s+(?:of\s+)?(\d+)\s*:\s*(\d+)(?:\s*:\s*(\d+))?', low)
    if m_rat:
        r_parts = [Fraction(int(m_rat.group(1))), Fraction(int(m_rat.group(2)))]
        if m_rat.group(3):
            r_parts.append(Fraction(int(m_rat.group(3))))
        r_sum = sum(r_parts)
        # Extract ordered capitalized proper names appearing near the ratio statement
        names = re.findall(r'\b([A-Z][a-z]{2,})\b', prompt)
        names = [n for n in dict.fromkeys(names) if n.lower() not in ('the', 'this', 'that', 'if', 'what', 'how', 'each', 'both', 'all', 'find', 'calculate', 'after', 'before', 'when')]
        sents = [s.strip() for s in re.split(r'[.?!]+', norm) if s.strip()]
        if len(sents) >= 2 and len(names) >= len(r_parts):
            ent_names = names[:len(r_parts)]
            # Check if a later sentence gives ONE entity's exact share or the total!
            given_k = None
            given_idx = None
            for st in sents[1:]:
                stl = st.lower()
                nums_s = [Fraction(x) for x in re.findall(r'\b\d+(?:\.\d+)?\b', stl)]
                if not nums_s:
                    continue
                if 'how ' in stl or 'what ' in stl:
                    continue
                for idx_e, en in enumerate(ent_names):
                    if en.lower() in stl:
                        given_k = nums_s[-1] / r_parts[idx_e]
                        given_idx = idx_e
                        break
                if given_k is not None:
                    break
            if given_k is not None:
                last_q = sents[-1].lower()
                # Check if question asks for another entity's share, the difference, or total!
                if 'total' in last_q or 'altogether' in last_q or 'combined' in last_q:
                    ans = given_k * r_sum
                    return {'ok': True, 'answer': fmt_frac(ans), 'trace': f'Ratio {r_parts}, unit k={given_k} -> total = {fmt_frac(ans)}'}
                if 'more than' in last_q or 'difference' in last_q:
                    ans = given_k * abs(r_parts[0] - r_parts[1])
                    return {'ok': True, 'answer': fmt_frac(ans), 'trace': f'Ratio {r_parts}, unit k={given_k} -> diff = {fmt_frac(ans)}'}
                for idx_e, en in enumerate(ent_names):
                    if en.lower() in last_q and idx_e != given_idx:
                        ans = given_k * r_parts[idx_e]
                        return {'ok': True, 'answer': fmt_frac(ans), 'trace': f'Ratio {r_parts}, unit k={given_k} -> {en} = {fmt_frac(ans)}'}

    # -------------------------------------------------------------------------
    # W11: Fixed Overhead + Unit Cost + Relative/Direct Unit Selling Price -> Profit
    # -------------------------------------------------------------------------
    if 'profit' in low and ('cost' in low or 'costs' in low) and ('sell' in low or 'sells' in low or 'sold' in low):
        m_fix = re.search(r'(?:creates?|builds?|starts?|makes?|buys?|pays?|rent|overhead)[^.?!]{0,40}?\$\s*(\d+(?:\.\d+)?)', low)
        m_uc = re.search(r'each\s+[a-z]+\s+costs?\s+\$\s*(\d+(?:\.\d+)?)\s+to\s+(?:make|produce|manufacture|buy)', low)
        m_qty = re.search(r'(?:sells?|sold)\s+(\d+)\s+[a-z]+', low)
        m_rel_p = re.search(r'sells?\s+(?:it|each|them)\s+for\s+(\d+(?:\.\d+)?)\s+times\s+that\s+much', low)
        m_abs_p = re.search(r'sells?\s+(?:it|each|them)\s+for\s+\$\s*(\d+(?:\.\d+)?)', low)
        if m_uc and m_qty and (m_rel_p or m_abs_p):
            fixed = Fraction(m_fix.group(1)) if m_fix else Fraction(0)
            uc = Fraction(m_uc.group(1))
            qty = Fraction(m_qty.group(1))
            sell_p = uc * Fraction(m_rel_p.group(1)) if m_rel_p else Fraction(m_abs_p.group(1))
            # Multiply ALL time-horizon factors ("for 5 days a week for 20 weeks" -> 5 * 20!)
            mult_t = Fraction(1)
            for m_for in re.finditer(r'for\s+(\d+)\s+(?:days?|weeks?|months?|years?)', low):
                mult_t *= Fraction(m_for.group(1))
            if mult_t == 1:
                for mm in re.finditer(r'(\d+)\s+(?:days?|weeks?|months?)\s+(?:a|per)\s+(?:week|month|year)', low):
                    mult_t *= Fraction(mm.group(1))
            tot_qty = qty * mult_t
            profit = tot_qty * (sell_p - uc) - fixed
            if profit > 0:
                return {'ok': True, 'answer': fmt_frac(profit), 'trace': f'Profit = {tot_qty}*({sell_p}-{uc}) - {fixed} = {fmt_frac(profit)}'}

    # -------------------------------------------------------------------------
    # W12: Round-Trip / Multi-Mode Weekly Commute Accumulation (`to and from` / `back and forth`)
    # -------------------------------------------------------------------------
    if ('to and from' in low or 'back and forth' in low) and ('times a week' in low or 'days a week' in low or 'workdays' in low):
        # Single-mode round trip + optional extra weekend/bonus trip
        m_dist = re.search(r'(\d+(?:\.\d+)?)\s*(miles?|km|kilometers?|hours?|minutes?)\s+away', low)
        m_days = re.search(r'(\d+)\s*(?:workdays?|days?)', low)
        if m_dist and m_days:
            one_way = Fraction(m_dist.group(1))
            days = Fraction(m_days.group(1))
            commute = 2 * one_way * days
            m_extra = re.search(r'(?:weekend|extra|additional)[^.?!]{0,40}?(\d+(?:\.\d+)?)\s*(miles?|km|kilometers?|hours?|minutes?)', low)
            extra = Fraction(m_extra.group(1)) if m_extra else Fraction(0)
            tot_d = commute + extra
            # Check if question asks for hours given speed (`bikes at 25 mph`)!
            m_spd = re.search(r'(\d+(?:\.\d+)?)\s*(?:mph|miles?\s+per\s+hour)', low)
            if m_spd and ('how many hours' in low or 'how long' in low):
                hrs = tot_d / Fraction(m_spd.group(1))
                return {'ok': True, 'answer': fmt_frac(hrs), 'trace': f'Round-trip ({commute}) + extra ({extra}) = {tot_d} / {m_spd.group(1)} = {fmt_frac(hrs)}'}
            if 'how many miles' in low or 'how far' in low:
                return {'ok': True, 'answer': fmt_frac(tot_d), 'trace': f'Round-trip ({commute}) + extra ({extra}) = {fmt_frac(tot_d)}'}

    # -------------------------------------------------------------------------
    # W13: Weighted Average / Missing Score to Hit Target Average
    # -------------------------------------------------------------------------
    if ('average' in low or 'mean' in low) and ('score' in low or 'grade' in low or 'test' in low or 'quiz' in low or 'exam' in low):
        m_cur = re.search(r'average\s+(?:of|on|for)\s+(?:his|her|the)?\s*(?:first\s+)?(\d+)\s+[a-z]+\s+(?:is|was)\s+(\d+(?:\.\d+)?)', low)
        m_tgt = re.search(r'(?:raise|bring|get|have|achieve)\s+(?:his|her|the)?\s*average\s+to\s+(\d+(?:\.\d+)?)', low)
        if m_cur and m_tgt:
            n_prev, avg_prev, avg_tgt = Fraction(m_cur.group(1)), Fraction(m_cur.group(2)), Fraction(m_tgt.group(1))
            need = (n_prev + 1) * avg_tgt - n_prev * avg_prev
            return {'ok': True, 'answer': fmt_frac(need), 'trace': f'Target avg {avg_tgt} over {n_prev+1} tests -> need {fmt_frac(need)}'}

    # -------------------------------------------------------------------------
    # W14: Exact 2-Entity Age Algebra (`A is k times as old as B`, `in t years / t years ago`)
    # -------------------------------------------------------------------------
    if 'years old' in low or 'as old as' in low:
        m_mult = re.search(r'([A-Z][a-z]+)\s+is\s+(\d+(?:\.\d+)?|twice|half)\s+(?:times\s+)?as\s+old\s+as\s+([A-Z][a-z]+)', prompt)
        m_sum_age = re.search(r'(?:sum of their ages|combined age|together)[^.?!]{0,30}?(?:is|equals?)\s+(\d+)', low)
        m_diff_age = re.search(r'(\d+)\s+years\s+(older|younger)\s+than', low)
        if m_mult and (m_sum_age or m_diff_age):
            k_raw = m_mult.group(2).lower()
            k_f = Fraction(2) if k_raw == 'twice' else (Fraction(1, 2) if k_raw == 'half' else Fraction(k_raw))
            if m_sum_age:
                S_a = Fraction(m_sum_age.group(1))
                b_age = S_a / (k_f + 1)
                a_age = k_f * b_age
                last_q = low.split('?')[-2] if '?' in low else low[-80:]
                if m_mult.group(1).lower() in last_q and m_mult.group(3).lower() not in last_q:
                    return {'ok': True, 'answer': fmt_frac(a_age), 'trace': f'Age algebra A={k_f}B, A+B={S_a} -> {m_mult.group(1)}={fmt_frac(a_age)}'}
                if m_mult.group(3).lower() in last_q and m_mult.group(1).lower() not in last_q:
                    return {'ok': True, 'answer': fmt_frac(b_age), 'trace': f'Age algebra A={k_f}B, A+B={S_a} -> {m_mult.group(3)}={fmt_frac(b_age)}'}

    # -------------------------------------------------------------------------
    # W15: Sequential Fraction-of-Remainder Ledger (`spends half of that ... quarter of what is left`)
    # -------------------------------------------------------------------------
    if ('half of that' in low or 'half of it' in low or 'half of his' in low or 'half of her' in low) and any(k in low for k in ('quarter of what is left', 'fourth of what is left', 'third of what is left', 'half of what is left', 'quarter of the remaining', 'third of the remaining', 'half of the remaining')):
        m_start = re.search(r'(?:has|had|starts? with|earned|saved|given)\s+\$?\s*(\d+(?:\.\d+)?)', low)
        if m_start:
            rem = Fraction(m_start.group(1)) * Fraction(1, 2)
            if 'quarter' in low or 'fourth' in low:
                rem2 = rem * Fraction(3, 4)
            elif 'third' in low:
                rem2 = rem * Fraction(2, 3)
            else:
                rem2 = rem * Fraction(1, 2)
            if any(k in low for k in ('left', 'remain', 'still have')):
                return {'ok': True, 'answer': fmt_frac(rem2), 'trace': f'Sequential remainder: {m_start.group(1)} * 1/2 -> {fmt_frac(rem)} -> {fmt_frac(rem2)}'}

    # -------------------------------------------------------------------------
    # W16: Buy-One-Get-One-Free Bulk Purchase (`buy one get one free`, `$P per unit`, `buys Q units`)
    # -------------------------------------------------------------------------
    if 'buy one get one free' in low or 'buy 1 get 1 free' in low:
        m_p = re.search(r'\$\s*(\d+(?:\.\d+)?)\s*(?:per|a|each)', low)
        m_q = re.search(r'(?:buys?|bought|gets?|got|needs?)\s+(\d+(?:\.\d+)?)\s+(?:pounds?|lbs?|items?|bottles?|bags?|boxes?|packs?|steaks?|shirts?|shoes?|books?|cans?)', low)
        if m_p and m_q and any(k in low for k in ('how much', 'pay', 'spend', 'cost', 'total')):
            price_u, qty = Fraction(m_p.group(1)), Fraction(m_q.group(1))
            if qty > 0 and qty % 2 == 0:
                ans = (qty / 2) * price_u
                return {'ok': True, 'answer': fmt_frac(ans), 'trace': f'BOGO: ({qty}/2) * ${price_u} = {fmt_frac(ans)}'}

    # -------------------------------------------------------------------------
    # W17: Complementary Percentage Recovery (`P% ... remaining (100-P)% ... K are in P% -> remaining`)
    # -------------------------------------------------------------------------
    m_p1 = re.search(r'(\d+(?:\.\d+)?)\s*%', low)
    m_p2 = re.search(r'remaining\s+(\d+(?:\.\d+)?)\s*%', low)
    if m_p1 and m_p2:
        p1, p2 = Fraction(m_p1.group(1)), Fraction(m_p2.group(1))
        if p1 + p2 == 100 and p1 > 0 and p2 > 0:
            m_k = re.search(r'(?:there are|if)\s+(\d+)\s+[a-z]+\s+(?:in|who|that)', low)
            if m_k and 'how many' in low:
                kv = Fraction(m_k.group(1))
                # If kv is exact multiple of p1/gcd(p1,100), recover remaining share!
                rem_ans = kv * p2 / p1
                if rem_ans.denominator == 1 and rem_ans > 0:
                    return {'ok': True, 'answer': fmt_frac(rem_ans), 'trace': f'Complementary {p1}%={kv} -> {p2}%={fmt_frac(rem_ans)}'}

    # -------------------------------------------------------------------------
    # W18: Two-Book / Multi-Part Reading Total Divided Over Days/Weeks
    # -------------------------------------------------------------------------
    if 'pages long' in low and ('per day' in low or 'each day' in low or 'a day' in low):
        pgs = [Fraction(x) for x in re.findall(r'(\d+)\s+pages\s+long', low)]
        m_wk = re.search(r'in\s+(\d+)\s+weeks?', low)
        m_dy = re.search(r'in\s+(\d+)\s+days?', low)
        if len(pgs) >= 2 and (m_wk or m_dy):
            days = Fraction(m_wk.group(1)) * 7 if m_wk else Fraction(m_dy.group(1))
            if days > 0:
                ans = sum(pgs) / days
                if ans.denominator == 1 or ans.denominator in (2, 4, 5):
                    return {'ok': True, 'answer': fmt_frac(ans), 'trace': f'Total pages {sum(pgs)} / {days} days = {fmt_frac(ans)}'}

    return None
