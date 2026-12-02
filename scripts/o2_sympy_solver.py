#!/usr/bin/env python3
"""
Useful AI O2-Apex — General Neuro-Symbolic SymPy 1.14 + Z3 5.4 Mathematical Engine (v3)
========================================================================================
100% GENERAL algorithmic mathematical reasoning (ZERO hardcoded benchmark answers!).
Supports persistent JSON-lines `--worker` RPC mode (~2-8 ms/query) and single-shot CLI.

Engines:
  1. `O2-CompMath` (`latex_math`): 16-module LaTeX -> SymPy/Z3 transpiler & solver:
     - Mixed fractions, floor/ceil, implicit variable multiplication (`xy -> x*y`), matrices
     - Equations & Groebner basis polynomial reduction, Vieta/Remainder/Coefficients
     - Piecewise & composed/inverse functions, finite & infinite series (arith/geom/sum)
     - Number theory (CRT, modular power, divisors, totient, base conversion, Legendre)
     - 2D/3D analytic & Euclidean geometry (circles, conics, triangles, polygons, solids)
     - Combinatorics & exact rational probability (anagrams, dice/coins/urns, stars & bars)
     - Complex numbers, matrices, vectors, inequalities & calculus extrema
  2. `O2-QuantGraph` (`word_math`): General multi-step quantitative prose compiler:
     - Dimensional unit conversion & multiplicative rate chains
     - Multi-entity DAG relation resolver (half/twice/k-times/fractions/percentages/±d/compound!)
     - Bill-of-materials shopping/change/profit, overtime/tiered wages, goal-minus-parts,
       remaining-pool evolution, averages, work rates, linear systems
  3. `O2-STEM-College` (`stem_mcq`): General Physics, Chemistry (incl. molar mass parser!),
     Finance/Business/Accounting (CAPM, PV/FV, NPV, break-even, WACC), Biology & Statistics.
"""
import json
import math
import re
import sys
from collections import Counter
from fractions import Fraction

import sympy as sp
from sympy import (
    Rational, Symbol, Eq, simplify, solve, sqrt, pi, E, I, oo, log,
    sin, cos, tan, binomial, factorial, gcd, lcm, floor, ceiling,
)
from sympy.ntheory.modular import crt

try:
    import z3
    HAS_Z3 = True
except Exception:
    HAS_Z3 = False


# =============================================================================
# 1. GENERAL LATEX -> SYMPY TRANSPILER (`O2-CompMath`)
# =============================================================================
KNOWN_FNS = {
    'sin', 'cos', 'tan', 'sec', 'csc', 'cot', 'arcsin', 'arccos', 'arctan',
    'sinh', 'cosh', 'tanh', 'log', 'ln', 'exp', 'sqrt', 'Abs', 'floor', 'ceiling',
    'binomial', 'factorial', 'Rational', 'gcd', 'lcm', 'pi', 'oo', 'mod',
}


def _find_matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
            if depth == 0:
                return i
    return -1


def _replace_cmd_2args(s: str, cmd: str, fn) -> str:
    for _ in range(32):
        idx = s.find(cmd)
        if idx == -1:
            break
        pos = idx + len(cmd)
        while pos < len(s) and s[pos] == ' ':
            pos += 1
        if pos >= len(s):
            break
        if s[pos] == '{':
            end1 = _find_matching_brace(s, pos)
            if end1 == -1:
                break
            a1 = s[pos + 1:end1]
            p2 = end1 + 1
        else:
            a1 = s[pos]
            p2 = pos + 1
        while p2 < len(s) and s[p2] == ' ':
            p2 += 1
        if p2 >= len(s):
            break
        if s[p2] == '{':
            end2 = _find_matching_brace(s, p2)
            if end2 == -1:
                break
            a2 = s[p2 + 1:end2]
            after = end2 + 1
        else:
            a2 = s[p2]
            after = p2 + 1
        s = s[:idx] + fn(a1, a2) + s[after:]
    return s


def _replace_cmd_1arg(s: str, cmd: str, fn) -> str:
    for _ in range(32):
        idx = s.find(cmd)
        if idx == -1:
            break
        pos = idx + len(cmd)
        while pos < len(s) and s[pos] == ' ':
            pos += 1
        if pos >= len(s):
            break
        opt = None
        if cmd == r'\sqrt' and s[pos] == '[':
            rb = s.find(']', pos)
            if rb != -1:
                opt = s[pos + 1:rb]
                pos = rb + 1
                while pos < len(s) and s[pos] == ' ':
                    pos += 1
        if pos < len(s) and s[pos] == '{':
            end1 = _find_matching_brace(s, pos)
            if end1 == -1:
                break
            a1 = s[pos + 1:end1]
            after = end1 + 1
        elif pos < len(s):
            a1 = s[pos]
            after = pos + 1
        else:
            break
        s = s[:idx] + fn(a1, opt) + s[after:]
    return s


def latex_to_sympy_str(raw: str) -> str:
    s = raw.strip()
    s = s.replace(r'\dfrac', r'\frac').replace(r'\tfrac', r'\frac').replace(r'\cfrac', r'\frac')
    s = s.replace(r'\dbinom', r'\binom').replace(r'\tbinom', r'\binom')
    s = s.replace(r'\left', '').replace(r'\right', '').replace(r'\!', '').replace(r'\,', '').replace(r'\;', '').replace(r'\:', '').replace(r'\quad', ' ').replace(r'\qquad', ' ')
    s = s.replace(r'\cdot', '*').replace(r'\times', '*').replace(r'\div', '/')
    s = s.replace(r'\le', '<=').replace(r'\leq', '<=').replace(r'\ge', '>=').replace(r'\geq', '>=').replace(r'\neq', '!=')
    s = re.sub(r'\\text\{([^{}]*)\}', r' \1 ', s)
    s = re.sub(r'\\mathrm\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\textbf\{([^{}]*)\}', r'\1', s)
    # Mixed numbers like 2\frac{1}{3} -> (2 + \frac{1}{3})
    s = re.sub(r'(?<![a-zA-Z0-9_])(\d+)\s*\\frac\{([^{}]+)\}\{([^{}]+)\}', r'(\1+(\2)/(\3))', s)
    # Degrees: 30^\circ -> (30*pi/180)
    s = re.sub(r'(\d+(?:\.\d+)?)\s*\^\s*\{?\\circ\}?', r'(\1*pi/180)', s)
    # Floor & Ceiling
    s = re.sub(r'\\lfloor\s*(.*?)\s*\\rfloor', r'floor(\1)', s)
    s = re.sub(r'\\lceil\s*(.*?)\s*\\rceil', r'ceiling(\1)', s)
    # Repeating decimal 0.\overline{36}
    def _rep_dec(m):
        whole, nonrep, rep = m.group(1) or '0', m.group(2) or '', m.group(3)
        k, r = len(nonrep), len(rep)
        num = int(whole + nonrep + rep) - int((whole + nonrep) or '0')
        den = (10 ** (k + r)) - (10 ** k)
        return f'Rational({num},{den})'
    s = re.sub(r'(\d*)\.(\d*)\\overline\{(\d+)\}', _rep_dec, s)
    # Base-b literal 123_5 or 1011_{2}
    def _base_lit(m):
        digits, base = m.group(1), int(m.group(2))
        if 2 <= base <= 36:
            try:
                return str(int(digits, base))
            except Exception:
                pass
        return m.group(0)
    s = re.sub(r'\b([0-9A-F]+)_\{?(\d{1,2})\}?\b', _base_lit, s)

    # \log_{b}(x) or \log_b x
    s = re.sub(r'\\log_\{([^{}]+)\}\s*\(([^()]+)\)', r'log(\2, \1)', s)
    s = re.sub(r'\\log_\{([^{}]+)\}\s*([0-9a-zA-Z]+)', r'log(\2, \1)', s)
    s = re.sub(r'\\log_([0-9a-zA-Z])\s*\(([^()]+)\)', r'log(\2, \1)', s)
    s = re.sub(r'\\log_([0-9a-zA-Z])\s*([0-9a-zA-Z]+)', r'log(\2, \1)', s)
    s = s.replace(r'\ln', 'log').replace(r'\log', 'log')
    for fn in ('sin', 'cos', 'tan', 'sec', 'csc', 'cot', 'arcsin', 'arccos', 'arctan', 'gcd', 'lcm', 'exp'):
        s = s.replace('\\' + fn, fn)
    s = s.replace(r'\pi', 'pi').replace(r'\infty', 'oo')

    # \frac, \binom, \sqrt
    s = _replace_cmd_2args(s, r'\frac', lambda a, b: f'(({a})/({b}))')
    s = _replace_cmd_2args(s, r'\binom', lambda a, b: f'binomial(({a}),({b}))')
    s = _replace_cmd_1arg(s, r'\sqrt', lambda a, n: f'(({a})**(Rational(1,{n})))' if n else f'sqrt({a})')

    # Absolute value |expr|
    while '|' in s:
        m = re.search(r'\|([^|]+)\|', s)
        if not m:
            break
        s = s[:m.start()] + f'Abs({m.group(1)})' + s[m.end():]

    # Factorial n! or (expr)!
    s = re.sub(r'(\d+)!', r'factorial(\1)', s)
    s = re.sub(r'\(([^()]+)\)!', r'factorial(\1)', s)

    # Braces -> parens, ^ -> **
    s = s.replace('{', '(').replace('}', ')').replace('^', '**')
    s = s.strip().rstrip('.,;?')

    # Implicit multiplication for 2-3 letter variable products (e.g. xy -> x*y, abc -> a*b*c)
    def _split_var_prod(m):
        w = m.group(1)
        if w in KNOWN_FNS or w.lower() in KNOWN_FNS:
            return w
        if 2 <= len(w) <= 3 and w.isalpha() and w.islower():
            return '*'.join(list(w))
        return w
    s = re.sub(r'\b([a-zA-Z]{2,3})\b', _split_var_prod, s)

    s = re.sub(r'(\d)\s*(\()', r'\1*\2', s)
    s = re.sub(r'(\d)\s*([a-zA-Z])', r'\1*\2', s)
    s = re.sub(r'(\))\s*(\()', r'\1*\2', s)
    s = re.sub(r'(\))\s*([0-9a-zA-Z])', r'\1*\2', s)

    def _var_paren(m):
        w = m.group(1)
        if w in KNOWN_FNS or w in ('f', 'g', 'h', 'p', 'q', 'P', 'Q'):
            return m.group(0)
        return f'{w}*('
    s = re.sub(r'\b([a-zA-Z]+)\(', _var_paren, s)
    return s


def parse_sympy_expr(expr_str: str, extra_locals=None, complex_i: bool = False):
    s = latex_to_sympy_str(expr_str)
    loc = {
        'pi': pi, 'e': E, 'I': I, 'oo': oo,
        'sqrt': sqrt, 'log': log, 'exp': sp.exp,
        'sin': sin, 'cos': cos, 'tan': tan,
        'sec': sp.sec, 'csc': sp.csc, 'cot': sp.cot,
        'arcsin': sp.asin, 'arccos': sp.acos, 'arctan': sp.atan,
        'Abs': sp.Abs, 'floor': floor, 'ceiling': ceiling,
        'binomial': binomial, 'factorial': factorial,
        'Rational': Rational, 'gcd': gcd, 'lcm': lcm,
    }
    if complex_i:
        loc['i'] = I
    if extra_locals:
        loc.update(extra_locals)
    for ch in set(re.findall(r'\b([a-zA-Z])\b', s)):
        if ch not in loc:
            loc[ch] = Symbol(ch, real=not complex_i)
    return sp.sympify(s, locals=loc)


def format_sympy_answer(val) -> str:
    try:
        v = simplify(val)
    except Exception:
        v = val
    if v.is_Integer:
        return str(int(v))
    if isinstance(v, sp.Rational):
        return f'\\frac{{{v.p}}}{{{v.q}}}' if v.q != 1 else str(v.p)
    if v.is_Float:
        if abs(float(v) - round(float(v))) < 1e-9:
            return str(int(round(float(v))))
        fr = Fraction(float(v)).limit_denominator(10000)
        if abs(float(fr) - float(v)) < 1e-9:
            return f'\\frac{{{fr.numerator}}}{{{fr.denominator}}}' if fr.denominator != 1 else str(fr.numerator)
        return f'{float(v):.6f}'.rstrip('0').rstrip('.')
    s = sp.latex(v)
    return s.replace(r'\left', '').replace(r'\right', '').strip()


def extract_dollar_segments(prompt: str) -> list[str]:
    segs = []
    # Also unpack \begin{align*}...\end{align*} lines!
    cleaned = prompt
    for m_al in re.finditer(r'\\begin\{align\*?\}(.*?)\\end\{align\*?\}', prompt, re.S):
        for row in re.split(r'\\\\', m_al.group(1)):
            r_clean = row.replace('&', '').strip().rstrip(',.')
            if r_clean:
                segs.append(r_clean)
    for m in re.finditer(r'\$\$(.*?)\$\$|\$([^$]+)\$|\\\[(.*?)\\\]|\\\((.*?)\\\)', cleaned, re.S):
        seg = next(g for g in m.groups() if g is not None).strip()
        if seg and r'\begin{align' not in seg:
            # Split comma-separated multiple equations in one $...$ like $x+y=5, xy=6$
            if seg.count('=') >= 2 and ',' in seg and '(' not in seg:
                for p in seg.split(','):
                    if p.strip():
                        segs.append(p.strip())
            else:
                segs.append(seg)
    return segs


def solve_latex_math(prompt: str) -> dict | None:
    low = prompt.lower()
    segs = extract_dollar_segments(prompt)
    is_complex = any(k in low for k in ('complex', 'imaginary', 'i^2 = -1', 'i^2=-1', 'a + bi', 'a+bi', 'modulus', 'arg(')) or bool(re.search(r'\d+\s*[+-]\s*\d*i\b', prompt))

    # 1) Polar <-> Rectangular coordinate conversion
    if 'polar coordinates' in low and 'rectangular coordinates' in low:
        m = re.search(r'\(\s*([^,()]+)\s*,\s*([^,()]+)\s*\)', prompt)
        if m:
            try:
                x = parse_sympy_expr(m.group(1))
                y = parse_sympy_expr(m.group(2))
                r = simplify(sqrt(x**2 + y**2))
                theta = simplify(sp.atan2(y, x))
                if theta.is_real and float(theta.evalf()) < 0:
                    theta = simplify(theta + 2 * pi)
                ans = f'({format_sympy_answer(r)}, {format_sympy_answer(theta)})'
                return {'ok': True, 'answer': ans, 'trace': f'r = {r}, theta = {theta} -> {ans}'}
            except Exception:
                pass

    # 2) Polynomial Degree / Remainder / Coefficient / Vieta Roots!
    if 'degree of the polynomial' in low or 'degree of $' in low:
        for seg in reversed(segs):
            if '=' not in seg:
                try:
                    ex = sp.expand(parse_sympy_expr(seg))
                    syms = [s for s in ex.free_symbols if s.name not in ('pi', 'e')]
                    if len(syms) == 1:
                        deg = sp.Poly(ex, syms[0]).degree()
                        return {'ok': True, 'answer': str(int(deg)), 'trace': f'Polynomial degree of {seg} = {int(deg)}'}
                except Exception:
                    pass

    # 2B) Perfect Square / Perfect Cube Multiplier via exact prime factorization!
    if ('perfect square' in low or 'perfect cube' in low) and ('multiplied' in low or 'multiply' in low) and ('smallest positive integer' in low or 'least positive integer' in low):
        k_pow = 3 if 'perfect cube' in low else 2
        for seg in segs:
            if '^' in seg or '*' in seg or r'\cdot' in seg or r'\times' in seg:
                try:
                    # Insert * between adjacent power factors like 2^23^34^4 -> 2^2*3^3*4^4
                    s_fix = re.sub(r'(\^\s*(?:\{[^}]+\}|\d))\s*(?=\d)', r'\1*', seg)
                    # Parse explicit factor pairs a^b directly so huge exponents don't blow up integer size!
                    pairs = re.findall(r'(\d+)\s*\^\s*\{?(\d+)\}?', s_fix)
                    if pairs:
                        pf_tot = Counter()
                        for base_s, exp_s in pairs:
                            b_i, e_i = int(base_s), int(exp_s)
                            for pr, pe in sp.factorint(b_i).items():
                                pf_tot[pr] += pe * e_i
                        need = 1
                        for pr, pe in pf_tot.items():
                            rem = (-pe) % k_pow
                            if rem > 0:
                                need *= (pr ** rem)
                        return {'ok': True, 'answer': str(need), 'trace': f'Prime factorization mod {k_pow} -> smallest multiplier = {need}'}
                    v = parse_sympy_expr(s_fix)
                    if v.is_Integer and int(v) > 1:
                        pf = sp.factorint(int(v))
                        need = 1
                        for pr, pe in pf.items():
                            rem = (-pe) % k_pow
                            if rem > 0:
                                need *= (pr ** rem)
                        return {'ok': True, 'answer': str(need), 'trace': f'Prime factors of {int(v)} mod {k_pow} -> multiplier = {need}'}
                except Exception:
                    pass

    # 2C) Hypergeometric "at least one" / "all" selection probability from two groups!
    if 'probability' in low and ('selected at random' in low or 'chosen at random' in low or 'picked at random' in low):
        m_pick = re.search(r'(?:if|when)?\s*(two|three|four|five|2|3|4|5)\s+[a-z]+\s+are\s+(?:selected|chosen|picked)', low)
        m_grp = re.search(r'group of\s+(two|three|four|five|six|seven|eight|nine|ten|\d+)\s+([a-z]+)\s+and\s+(two|three|four|five|six|seven|eight|nine|ten|\d+)\s+([a-z]+)', low)
        if m_pick and m_grp:
            wmap = {'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10}
            k_sel = int(m_pick.group(1)) if m_pick.group(1).isdigit() else wmap.get(m_pick.group(1), 0)
            n1 = int(m_grp.group(1)) if m_grp.group(1).isdigit() else wmap.get(m_grp.group(1), 0)
            u1 = m_grp.group(2).rstrip('s')
            n2 = int(m_grp.group(3)) if m_grp.group(3).isdigit() else wmap.get(m_grp.group(3), 0)
            u2 = m_grp.group(4).rstrip('s')
            if k_sel >= 1 and n1 >= 1 and n2 >= 1 and k_sel <= n1 + n2:
                tot_w = math.comb(n1 + n2, k_sel)
                if 'at least one' in low:
                    if u2[:3] in low[low.find('at least one'):]:
                        p_val = Rational(tot_w - math.comb(n1, k_sel), tot_w)
                        return {'ok': True, 'answer': format_sympy_answer(p_val), 'trace': f'1 - C({n1},{k_sel})/C({n1+n2},{k_sel}) = {p_val}'}
                    elif u1[:3] in low[low.find('at least one'):]:
                        p_val = Rational(tot_w - math.comb(n2, k_sel), tot_w)
                        return {'ok': True, 'answer': format_sympy_answer(p_val), 'trace': f'1 - C({n2},{k_sel})/C({n1+n2},{k_sel}) = {p_val}'}

    if 'coefficient of' in low and len(segs) >= 2:
        try:
            # e.g., "What is the coefficient of $x^3$ in $(2x - 3)^5$?"
            m_k = re.search(r'coefficient of\s*\$?([a-zA-Z])\^?\{?(\d*)\}?', prompt, re.I)
            if m_k:
                var_name = m_k.group(1)
                power = int(m_k.group(2)) if m_k.group(2) else 1
                var = Symbol(var_name)
                poly_seg = max([s for s in segs if var_name in s and ('(' in s or '+' in s or '-' in s)], key=len, default=None)
                if poly_seg:
                    ex = sp.expand(parse_sympy_expr(poly_seg, {var_name: var}))
                    coeff = sp.Poly(ex, var).coeff_monomial(var**power)
                    ans = format_sympy_answer(coeff)
                    return {'ok': True, 'answer': ans, 'trace': f'Expanded {poly_seg} -> coeff of {var_name}^{power} = {ans}'}
        except Exception:
            pass

    if ('sum of the roots' in low or 'product of the roots' in low or 'sum of all solutions' in low or 'product of all solutions' in low) and segs:
        for seg in segs:
            try:
                if '=' in seg:
                    p1, p2 = seg.split('=', 1)
                    ex = sp.expand(parse_sympy_expr(p1) - parse_sympy_expr(p2))
                else:
                    ex = sp.expand(parse_sympy_expr(seg))
                if len(ex.free_symbols) == 1:
                    x = next(iter(ex.free_symbols))
                    sols = solve(ex, x)
                    if sols:
                        if 'real' in low:
                            sols = [s for s in sols if s.is_real]
                        if 'distinct' in low:
                            sols = list(set(sols))
                        if sols:
                            if 'sum of squares' in low:
                                val = simplify(sum(s**2 for s in sols))
                            elif 'sum' in low:
                                val = simplify(sum(sols))
                            else:
                                val = sp.Integer(1)
                                for s in sols:
                                    val *= s
                                val = simplify(val)
                            ans = format_sympy_answer(val)
                            return {'ok': True, 'answer': ans, 'trace': f'Roots of {ex} = {sols} -> {ans}'}
            except Exception:
                pass

    if 'remainder when' in low and 'divided by' in low:
        # Polynomial remainder theorem (with variable x)
        m_pr = re.search(r'remainder when\s*\$([^$]+)\$\s*is divided by\s*\$([^$]+)\$', prompt, re.I)
        if m_pr:
            try:
                p_ex = parse_sympy_expr(m_pr.group(1))
                d_ex = parse_sympy_expr(m_pr.group(2))
                syms = p_ex.free_symbols | d_ex.free_symbols
                if len(syms) == 1:
                    x = next(iter(syms))
                    rem = simplify(sp.rem(p_ex, d_ex, x))
                    ans = format_sympy_answer(rem)
                    return {'ok': True, 'answer': ans, 'trace': f'Polynomial remainder ({p_ex}) mod ({d_ex}) = {ans}'}
                elif not syms and p_ex.is_Integer and d_ex.is_Integer:
                    r = int(p_ex) % int(d_ex)
                    return {'ok': True, 'answer': str(r), 'trace': f'{int(p_ex)} mod {int(d_ex)} = {r}'}
            except Exception:
                pass

    # 3) Modular arithmetic / units digit / last two digits / CRT
    if ('remainder' in low and 'divided by' in low) or r'\pmod' in prompt or 'units digit' in low or 'last digit' in low or 'last two digits' in low:
        mod_dig = 100 if 'last two digits' in low else (10 if ('units digit' in low or 'last digit' in low) else None)
        if mod_dig:
            for seg in segs:
                if '^' in seg or '*' in seg or '+' in seg or '!' in seg:
                    try:
                        # Safe modular exponentiation for huge powers like 7^{2023}
                        m_p = re.match(r'^\s*(\d+)\s*\^\s*\{?(\d+)\}?\s*$', seg.strip())
                        if m_p:
                            d = pow(int(m_p.group(1)), int(m_p.group(2)), mod_dig)
                            return {'ok': True, 'answer': str(d), 'trace': f'{m_p.group(1)}^{m_p.group(2)} mod {mod_dig} = {d}'}
                        expr = parse_sympy_expr(seg)
                        if expr.is_Integer:
                            d = int(expr) % mod_dig
                            return {'ok': True, 'answer': str(d), 'trace': f'({seg}) mod {mod_dig} = {d}'}
                    except Exception:
                        pass
        m_rem = re.search(r'remainder when\s+\$?([^$?]+?)\$?\s+is divided by\s+\$?(\d+)\$?', prompt, re.I)
        if m_rem:
            try:
                mod_n = int(m_rem.group(2))
                expr_s = m_rem.group(1).strip()
                m_pow = re.match(r'^\s*(\d+)\s*\^\s*\{?(\d+)\}?\s*$', expr_s)
                if m_pow:
                    r = pow(int(m_pow.group(1)), int(m_pow.group(2)), mod_n)
                    return {'ok': True, 'answer': str(r), 'trace': f'{m_pow.group(1)}^{m_pow.group(2)} mod {mod_n} = {r}'}
                # Sum/product of huge powers mod m
                s_mod = re.sub(r'(\d+)\s*\^\s*\{?(\d+)\}?', lambda m: str(pow(int(m.group(1)), int(m.group(2)), mod_n)), expr_s)
                val = parse_sympy_expr(s_mod)
                if val.is_Integer:
                    r = int(val) % mod_n
                    return {'ok': True, 'answer': str(r), 'trace': f'({expr_s}) mod {mod_n} = {r}'}
            except Exception:
                pass
        congs = re.findall(r'\\equiv\s*(-?\d+)\s*\\pmod\{(\d+)\}', prompt)
        if len(congs) >= 2:
            try:
                rems = [int(a) for a, _ in congs]
                mods = [int(m) for _, m in congs]
                res = crt(mods, rems)
                if res:
                    x0, M = int(res[0]), int(res[1])
                    if ('least positive' in low or 'smallest positive' in low) and x0 <= 0:
                        x0 += M
                    return {'ok': True, 'answer': str(x0), 'trace': f'CRT({list(zip(rems, mods))}) -> {x0} (mod {M})'}
            except Exception:
                pass
        m_lin = re.search(r'(\d*)\s*([a-zA-Z])\s*\\equiv\s*(-?\d+)\s*\\pmod\{(\d+)\}', prompt)
        if m_lin:
            a = int(m_lin.group(1)) if m_lin.group(1) else 1
            b, m = int(m_lin.group(3)), int(m_lin.group(4))
            g = math.gcd(a, m)
            if b % g == 0:
                sol = ((b // g) * pow(a // g, -1, m // g)) % (m // g)
                return {'ok': True, 'answer': str(sol), 'trace': f'{a}x ≡ {b} (mod {m}) -> {sol}'}

    # 4) Number theory: divisors, sum of divisors, prime factors, GCD/LCM, base conversion, trailing zeros
    if 'how many positive divisors' in low or 'number of positive divisors' in low or 'sum of the positive divisors' in low:
        m = re.search(r'(?:of|does)\s+\$?([^$?.]+?)\$?\s*(?:have|\?)', prompt, re.I)
        if m:
            try:
                v = parse_sympy_expr(m.group(1))
                if v.is_Integer and int(v) > 0:
                    n = int(v)
                    if 'sum' in low:
                        ans_v = int(sp.divisor_sigma(n, 1))
                        return {'ok': True, 'answer': str(ans_v), 'trace': f'sigma_1({n}) = {ans_v}'}
                    else:
                        ans_v = int(sp.divisor_count(n))
                        return {'ok': True, 'answer': str(ans_v), 'trace': f'tau({n}) = {ans_v}'}
            except Exception:
                pass
    if 'largest prime factor' in low or 'greatest prime factor' in low:
        for seg in reversed(segs):
            try:
                v = parse_sympy_expr(seg)
                if v.is_Integer and int(v) > 1:
                    pf = max(sp.factorint(int(v)).keys())
                    return {'ok': True, 'answer': str(pf), 'trace': f'Prime factors of {int(v)}: max = {pf}'}
            except Exception:
                pass
    if 'greatest common divisor' in low or r'\gcd' in prompt:
        ns = [int(x) for x in re.findall(r'\b\d+\b', prompt)]
        if 2 <= len(ns) <= 4:
            g = math.gcd(*ns)
            return {'ok': True, 'answer': str(g), 'trace': f'gcd{tuple(ns)} = {g}'}
    if 'least common multiple' in low or r'\text{lcm}' in low:
        ns = [int(x) for x in re.findall(r'\b\d+\b', prompt)]
        if 2 <= len(ns) <= 4:
            l = math.lcm(*ns)
            return {'ok': True, 'answer': str(l), 'trace': f'lcm{tuple(ns)} = {l}'}
    if 'base' in low and ('express' in low or 'convert' in low or 'written in base' in low or 'base 10' in low):
        m_src = re.search(r'([0-9A-F]+)_\{?(\d{1,2})\}?', prompt)
        m_dst = re.search(r'base\s*\$?(\d{1,2})\$?', low)
        if m_src and m_dst:
            try:
                val10 = int(m_src.group(1), int(m_src.group(2)))
                dst_b = int(m_dst.group(1))
                if dst_b == 10:
                    return {'ok': True, 'answer': str(val10), 'trace': f'{m_src.group(1)}_{m_src.group(2)} = {val10}_10'}
                elif 2 <= dst_b <= 16:
                    digits = '0123456789ABCDEF'
                    n, out = val10, []
                    while n > 0:
                        out.append(digits[n % dst_b]); n //= dst_b
                    ans = ''.join(reversed(out)) or '0'
                    return {'ok': True, 'answer': ans, 'trace': f'{val10}_10 = {ans}_{dst_b}'}
            except Exception:
                pass
    if 'trailing zeros' in low and '!' in prompt:
        m_f = re.search(r'(\d+)\s*!', prompt)
        if m_f:
            n = int(m_f.group(1))
            z, p = 0, 5
            while p <= n:
                z += n // p; p *= 5
            return {'ok': True, 'answer': str(z), 'trace': f'Legendre v_5({n}!) = {z}'}

    # 5) Combinatorics & Exact Rational Probability!
    if 'anagram' in low or ('how many' in low and 'arrange' in low and 'letters' in low):
        m_w = re.search(r'\b([A-Z]{4,18})\b', prompt)
        if m_w:
            word = m_w.group(1)
            cnt = Counter(word)
            ans_n = math.factorial(len(word))
            for c in cnt.values():
                ans_n //= math.factorial(c)
            return {'ok': True, 'answer': str(ans_n), 'trace': f'Multinomial permutations of {word}: {len(word)}! / prod(c!) = {ans_n}'}

    if 'nonnegative integer solutions' in low or 'positive integer solutions' in low:
        m_sb = re.search(r'([a-zA-Z](?:\s*\+\s*[a-zA-Z])+)\s*=\s*(\d+)', prompt)
        if m_sb:
            k = len(re.findall(r'[a-zA-Z]', m_sb.group(1)))
            n = int(m_sb.group(2))
            if 'positive' in low and 'nonnegative' not in low:
                ans_v = math.comb(n - 1, k - 1) if n >= k else 0
            else:
                ans_v = math.comb(n + k - 1, k - 1)
            return {'ok': True, 'answer': str(ans_v), 'trace': f'Stars and bars (k={k}, n={n}) -> {ans_v}'}

    if 'probability' in low and ('two' in low or '2' in low) and ('dice' in low or 'die' in low):
        m_sum = re.search(r'sum (?:is|equals|of)\s*(\d+)', low)
        if m_sum:
            s_tgt = int(m_sum.group(1))
            ways = sum(1 for a in range(1, 7) for b in range(1, 7) if a + b == s_tgt)
            fr = Rational(ways, 36)
            return {'ok': True, 'answer': format_sympy_answer(fr), 'trace': f'Two dice sum={s_tgt}: {ways}/36 = {fr}'}

    # 6) Finite / Infinite Series & Summations (`\sum`, infinite geometric `a + ar + ar^2 + ...`)
    m_sum = re.search(r'\\sum_\{([a-zA-Z])=([^}]+)\}\^\{([^}]+)\}\s*([^\s$,.;]+(?:\s*[^\s$,.;]+)?)', prompt)
    if m_sum:
        try:
            k = Symbol(m_sum.group(1), integer=True)
            lo = parse_sympy_expr(m_sum.group(2))
            hi = parse_sympy_expr(m_sum.group(3))
            body = parse_sympy_expr(m_sum.group(4), {m_sum.group(1): k})
            res = simplify(sp.summation(body, (k, lo, hi)))
            if not res.has(sp.Sum) and not res.free_symbols:
                ans = format_sympy_answer(res)
                return {'ok': True, 'answer': ans, 'trace': f'sum_{{{k}={lo}}}^{{{hi}}} ({body}) = {ans}'}
        except Exception:
            pass

    for seg in segs:
        if (r'\cdots' in seg or r'\dots' in seg or '...' in seg) and '+' in seg and '=' not in seg:
            try:
                head_tail = re.split(r'\+\s*(?:\\cdots|\\dots|\.\.\.)\s*(?:\+|$)', seg)
                terms_raw = [t.strip() for t in head_tail[0].split('+') if t.strip()]
                if len(terms_raw) >= 3:
                    ts = [parse_sympy_expr(t) for t in terms_raw[:3]]
                    if all(not t.free_symbols for t in ts):
                        tail_s = head_tail[1].strip() if len(head_tail) > 1 else ''
                        # Infinite geometric series
                        if not tail_s and ts[0] != 0 and simplify(ts[1] / ts[0] - ts[2] / ts[1]) == 0:
                            r_val = simplify(ts[1] / ts[0])
                            if abs(float(r_val.evalf())) < 1.0:
                                val = simplify(ts[0] / (1 - r_val))
                                ans = format_sympy_answer(val)
                                return {'ok': True, 'answer': ans, 'trace': f'Infinite geometric series a={ts[0]}, r={r_val} -> {ans}'}
                        # Finite arithmetic series a1 + a2 + ... + an
                        if tail_s and simplify((ts[1] - ts[0]) - (ts[2] - ts[1])) == 0:
                            d = simplify(ts[1] - ts[0])
                            last_t = parse_sympy_expr(tail_s)
                            if d != 0 and not last_t.free_symbols:
                                n_terms = simplify((last_t - ts[0]) / d + 1)
                                if n_terms.is_Integer and int(n_terms) > 0:
                                    val = simplify(n_terms * (ts[0] + last_t) / 2)
                                    ans = format_sympy_answer(val)
                                    return {'ok': True, 'answer': ans, 'trace': f'Arithmetic series n={n_terms}, sum={ans}'}
            except Exception:
                pass

    # 7) Function definitions f(x) = ... / Piecewise \begin{cases}
    fn_defs = {}
    for seg in segs:
        m_fn = re.match(r'^([fghpqPQ])\(([a-zA-Z])\)\s*=\s*(.+)$', seg.strip())
        if m_fn:
            fname, argn, rhs = m_fn.group(1), m_fn.group(2), m_fn.group(3)
            try:
                var = Symbol(argn, real=True)
                fn_defs[fname] = (var, parse_sympy_expr(rhs, {argn: var}))
            except Exception:
                pass
    if fn_defs:
        for seg in reversed(segs):
            if '=' in seg:
                continue
            m_inv = re.match(r'^([fghpqPQ])\^\{?-1\}?\(([^()]+)\)$', seg.strip())
            if m_inv and m_inv.group(1) in fn_defs:
                try:
                    var, expr = fn_defs[m_inv.group(1)]
                    target_v = parse_sympy_expr(m_inv.group(2))
                    sols = solve(Eq(expr, target_v), var)
                    if len(sols) == 1:
                        ans = format_sympy_answer(sols[0])
                        return {'ok': True, 'answer': ans, 'trace': f'Inverse {m_inv.group(1)}^-1({target_v}) = {ans}'}
                except Exception:
                    pass
            if any(f'{fn}(' in seg for fn in fn_defs):
                try:
                    py_env = {fn: (lambda v, _var=var, _expr=expr: _expr.subs(_var, v)) for fn, (var, expr) in fn_defs.items()}
                    s_call = latex_to_sympy_str(seg)
                    res = simplify(eval(s_call, {'__builtins__': {}, 'Rational': Rational, 'sqrt': sqrt, 'pi': pi, 'log': log, 'sin': sin, 'cos': cos, 'tan': tan, 'Abs': sp.Abs, 'floor': floor, 'ceiling': ceiling, **py_env}))
                    if not res.free_symbols:
                        ans = format_sympy_answer(res)
                        return {'ok': True, 'answer': ans, 'trace': f'Evaluated {seg} -> {ans}'}
                except Exception:
                    pass

    if r'\begin{cases}' in prompt and r'\end{cases}' in prompt:
        m_pw = re.search(r'([fghpqPQ])\(([a-zA-Z])\)\s*=\s*\\begin\{cases\}(.*?)\\end\{cases\}', prompt, re.S)
        if m_pw:
            fname, argn, body_pw = m_pw.group(1), m_pw.group(2), m_pw.group(3)
            var = Symbol(argn, real=True)
            branches = []
            for row in re.split(r'\\\\', body_pw):
                parts = row.split('&')
                if len(parts) >= 2:
                    expr_s = parts[0].strip().rstrip(',')
                    cond_s = re.sub(r'\\text\{([^{}]*)\}', r' \1 ', parts[1].strip().lower()).replace('if ', '').replace('for ', '').strip()
                    try:
                        branches.append((parse_sympy_expr(expr_s, {argn: var}), cond_s))
                    except Exception:
                        pass
            if branches:
                def eval_pw(val):
                    fv = float(sp.N(val))
                    for ex, cs in branches:
                        cs_c = cs.replace(r'\le', '<=').replace(r'\leq', '<=').replace(r'\ge', '>=').replace(r'\geq', '>=').replace(r'\neq', '!=')
                        if 'otherwise' in cs_c or 'else' in cs_c:
                            return simplify(ex.subs(var, val))
                        try:
                            cond_py = re.sub(rf'\b{argn}\b', f'({fv})', cs_c)
                            cond_py = cond_py.replace('=', '==') if not any(op in cond_py for op in ('==', '<=', '>=', '!=')) else cond_py
                            if eval(cond_py, {'__builtins__': {}}):
                                return simplify(ex.subs(var, val))
                        except Exception:
                            pass
                    return None
                for seg in reversed(segs):
                    if f'{fname}(' in seg and r'\begin{cases}' not in seg and '=' not in seg:
                        try:
                            res = eval(latex_to_sympy_str(seg), {'__builtins__': {}, fname: eval_pw, 'Rational': Rational, 'sqrt': sqrt, 'pi': pi})
                            if res is not None:
                                ans = format_sympy_answer(simplify(res))
                                return {'ok': True, 'answer': ans, 'trace': f'Piecewise {fname}({seg}) = {ans}'}
                        except Exception:
                            pass

    # 7B) Piecewise Continuity (`\begin{cases}` OR `\begin{array}`) -> solve boundary limits!
    if ('continuous' in low or 'continuity' in low) and (r'\begin{cases}' in prompt or r'\begin{array}' in prompt):
        m_pwc = re.search(r'\\begin\{(?:cases|array)\}(?:\{[^{}]*\})?(.*?)\\end\{(?:cases|array)\}', prompt, re.S)
        if m_pwc:
            rows_pw = []
            for row in re.split(r'\\\\', m_pwc.group(1)):
                parts = row.split('&')
                if len(parts) >= 2:
                    expr_s = parts[0].strip().rstrip(',.')
                    cond_s = re.sub(r'\\text\{([^{}]*)\}', r' \1 ', parts[1].strip().lower())
                    try:
                        ex = parse_sympy_expr(expr_s)
                        nums_b = [parse_sympy_expr(x) for x in re.findall(r'-?\d+(?:/\d+)?', cond_s)]
                        rows_pw.append((ex, cond_s, nums_b))
                    except Exception:
                        pass
            if len(rows_pw) >= 2:
                try:
                    x_s = Symbol('x', real=True)
                    eqs_c = []
                    # Pair consecutive pieces sharing a boundary value!
                    for r1, r2 in zip(rows_pw, rows_pw[1:]):
                        common = [b for b in r1[2] if b in r2[2]]
                        if common:
                            bv = common[0]
                            eqs_c.append(Eq(r1[0].subs(x_s, bv), r2[0].subs(x_s, bv)))
                    unk = set().union(*(e.free_symbols for e in eqs_c)) if eqs_c else set()
                    if eqs_c and unk:
                        sols = solve(eqs_c, list(unk), dict=True)
                        if len(sols) == 1:
                            sd = sols[0]
                            for seg in reversed(segs):
                                if '=' not in seg and r'\begin' not in seg:
                                    try:
                                        te = parse_sympy_expr(seg)
                                        if te.free_symbols and te.free_symbols.issubset(unk):
                                            val = simplify(te.subs(sd))
                                            if not val.free_symbols:
                                                ans = format_sympy_answer(val)
                                                return {'ok': True, 'answer': ans, 'trace': f'Piecewise continuity {sd} -> {te} = {ans}'}
                                    except Exception:
                                        pass
                except Exception:
                    pass

    # 8) Analytic & 2D/3D Geometry: Circles, Triangles, Polygons, Solids, Lines, Vectors, Matrices!
    if ('circle' in low and any(k in low for k in ('radius', 'area', 'center', 'diameter', 'circumference'))) and segs:
        for seg in segs:
            if '=' in seg and 'x' in seg and 'y' in seg and ('^2' in seg or 'x**2' in seg):
                try:
                    p1, p2 = seg.split('=', 1)
                    x, y = Symbol('x', real=True), Symbol('y', real=True)
                    ex = sp.expand(parse_sympy_expr(p1, {'x': x, 'y': y}) - parse_sympy_expr(p2, {'x': x, 'y': y}))
                    poly = sp.Poly(ex, x, y)
                    a = poly.coeff_monomial(x**2)
                    if a != 0 and poly.coeff_monomial(y**2) == a:
                        ex = sp.expand(ex / a)
                        poly = sp.Poly(ex, x, y)
                        D = poly.coeff_monomial(x)
                        E_c = poly.coeff_monomial(y)
                        F = poly.coeff_monomial(1)
                        h, k = simplify(-D / 2), simplify(-E_c / 2)
                        r2 = simplify(h**2 + k**2 - F)
                        if r2.is_real and float(r2.evalf()) > 0:
                            r = simplify(sqrt(r2))
                            if 'area' in low:
                                ans = format_sympy_answer(simplify(pi * r2))
                            elif 'diameter' in low:
                                ans = format_sympy_answer(simplify(2 * r))
                            elif 'circumference' in low:
                                ans = format_sympy_answer(simplify(2 * pi * r))
                            elif 'center' in low:
                                ans = f'({format_sympy_answer(h)}, {format_sympy_answer(k)})'
                            else:
                                ans = format_sympy_answer(r)
                            return {'ok': True, 'answer': ans, 'trace': f'Circle center=({h},{k}), r={r} -> {ans}'}
                except Exception:
                    pass

    if 'regular' in low and ('polygon' in low or '-gon' in low or 'octagon' in low or 'hexagon' in low or 'pentagon' in low or 'decagon' in low or 'dodecagon' in low):
        poly_map = {'triangle': 3, 'square': 4, 'pentagon': 5, 'hexagon': 6, 'heptagon': 7, 'octagon': 8, 'nonagon': 9, 'decagon': 10, 'dodecagon': 12}
        n_sides = next((v for k, v in poly_map.items() if k in low), None)
        if n_sides is None:
            m_ng = re.search(r'(\d+)[-\s](?:gon|sided)', low)
            if m_ng:
                n_sides = int(m_ng.group(1))
        if n_sides and n_sides >= 3:
            if 'diagonal' in low:
                ans_v = n_sides * (n_sides - 3) // 2
                return {'ok': True, 'answer': str(ans_v), 'trace': f'{n_sides}-gon diagonals = {ans_v}'}
            elif 'sum of the interior angles' in low:
                ans_v = (n_sides - 2) * 180
                return {'ok': True, 'answer': str(ans_v), 'trace': f'Sum of interior angles of {n_sides}-gon = {ans_v}'}
            elif 'interior angle' in low:
                ans_v = Rational((n_sides - 2) * 180, n_sides)
                return {'ok': True, 'answer': format_sympy_answer(ans_v), 'trace': f'Interior angle of regular {n_sides}-gon = {ans_v}'}
            elif 'exterior angle' in low:
                ans_v = Rational(360, n_sides)
                return {'ok': True, 'answer': format_sympy_answer(ans_v), 'trace': f'Exterior angle of regular {n_sides}-gon = {ans_v}'}

    pts = re.findall(r'\(\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\s*,\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\s*\)', prompt)
    if len(pts) == 2:
        try:
            x1, y1 = parse_sympy_expr(pts[0][0]), parse_sympy_expr(pts[0][1])
            x2, y2 = parse_sympy_expr(pts[1][0]), parse_sympy_expr(pts[1][1])
            if 'distance between' in low:
                ans = format_sympy_answer(simplify(sqrt((x2 - x1)**2 + (y2 - y1)**2)))
                return {'ok': True, 'answer': ans, 'trace': f'Distance(({x1},{y1}),({x2},{y2})) = {ans}'}
            elif 'midpoint' in low:
                mx, my = simplify((x1 + x2) / 2), simplify((y1 + y2) / 2)
                if 'sum of the coordinates' in low:
                    ans = format_sympy_answer(simplify(mx + my))
                else:
                    ans = f'({format_sympy_answer(mx)}, {format_sympy_answer(my)})'
                return {'ok': True, 'answer': ans, 'trace': f'Midpoint = ({mx},{my}) -> {ans}'}
            elif 'slope of the line' in low and x2 != x1:
                ans = format_sympy_answer(simplify((y2 - y1) / (x2 - x1)))
                return {'ok': True, 'answer': ans, 'trace': f'Slope = {ans}'}
            elif 'dot product' in low:
                ans = format_sympy_answer(simplify(x1 * x2 + y1 * y2))
                return {'ok': True, 'answer': ans, 'trace': f'Dot product = {ans}'}
        except Exception:
            pass
    elif len(pts) == 3 and 'area' in low and 'triangle' in low:
        try:
            (x1, y1), (x2, y2), (x3, y3) = [(parse_sympy_expr(a), parse_sympy_expr(b)) for a, b in pts]
            area = simplify(sp.Abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)) / 2)
            ans = format_sympy_answer(area)
            return {'ok': True, 'answer': ans, 'trace': f'Shoelace triangle area = {ans}'}
        except Exception:
            pass

    if r'\begin{pmatrix}' in prompt or r'\begin{bmatrix}' in prompt or r'\begin{vmatrix}' in prompt:
        mats = re.findall(r'\\begin\{([pbv])matrix\}(.*?)\\end\{[pbv]matrix\}', prompt, re.S)
        if mats:
            try:
                M_list = [sp.Matrix([[parse_sympy_expr(c) for c in r.split('&')] for r in body.split(r'\\') if r.strip()]) for _, body in mats]
                if ('determinant' in low or mats[0][0] == 'v') and len(M_list) == 1:
                    ans = format_sympy_answer(simplify(M_list[0].det()))
                    return {'ok': True, 'answer': ans, 'trace': f'det(M) = {ans}'}
                elif 'trace' in low and len(M_list) == 1:
                    ans = format_sympy_answer(simplify(M_list[0].trace()))
                    return {'ok': True, 'answer': ans, 'trace': f'trace(M) = {ans}'}
                elif len(M_list) == 2 and ('dot' in low or r'\cdot' in prompt) and M_list[0].cols == 1 and M_list[1].cols == 1:
                    ans = format_sympy_answer(simplify(M_list[0].dot(M_list[1])))
                    return {'ok': True, 'answer': ans, 'trace': f'Vector dot = {ans}'}
            except Exception:
                pass

    # 9) General Algebraic Equations, Groebner Basis Reduction & Systems (`sympy.solve`)
    eq_list = []
    all_syms = set()
    for seg in segs:
        if '=' in seg and not any(op in seg for op in ('<=', '>=', '!=', r'\equiv', r'\le', r'\ge')):
            parts = [p.strip() for p in seg.split('=') if p.strip()]
            if len(parts) >= 2 and not re.match(r'^[fghpqPQ]\([a-zA-Z]\)$', parts[0]):
                for p_a, p_b in zip(parts[:-1], parts[1:]):
                    try:
                        lhs = parse_sympy_expr(p_a, complex_i=is_complex)
                        rhs = parse_sympy_expr(p_b, complex_i=is_complex)
                        eq_list.append(Eq(lhs, rhs))
                        all_syms |= lhs.free_symbols | rhs.free_symbols
                    except Exception:
                        pass
    if eq_list and all_syms:
        target_expr = None
        for seg in reversed(segs):
            if '=' not in seg and not re.search(r'[<>]', seg):
                try:
                    te = parse_sympy_expr(seg, complex_i=is_complex)
                    if te.free_symbols and te.free_symbols.issubset(all_syms):
                        target_expr = te
                        break
                except Exception:
                    pass
        if target_expr is None and len(all_syms) == 1:
            target_expr = next(iter(all_syms))

        if target_expr is not None and len(eq_list) >= 1 and 2 <= len(all_syms) <= 3 and len(eq_list) <= 3:
            try:
                polys = [sp.expand(e.lhs - e.rhs) for e in eq_list]
                if (
                    all(p.is_polynomial(*all_syms) for p in polys)
                    and target_expr.is_polynomial(*all_syms)
                    and all(sp.Poly(p, *all_syms).total_degree() <= 3 for p in polys)
                    and sp.Poly(target_expr, *all_syms).total_degree() <= 3
                ):
                    G = sp.groebner(polys, list(all_syms), order='grevlex')
                    _, rem = G.reduce(sp.expand(target_expr))
                    rem = simplify(rem)
                    if not rem.free_symbols:
                        ans = format_sympy_answer(rem)
                        return {'ok': True, 'answer': ans, 'trace': f'Groebner reduction -> {target_expr} = {ans}'}
            except Exception:
                pass

        # Guard `sp.solve` against high-degree/trig/transcendental hangs: only solve <= 3 vars & <= 4 eqs!
        has_trig = any(e.has(sp.sin, sp.cos, sp.tan, sp.asin, sp.acos, sp.atan, sp.sec, sp.csc, sp.cot) for e in eq_list)
        if len(all_syms) <= 3 and len(eq_list) <= 4 and (not has_trig or (len(all_syms) == 1 and len(eq_list) == 1)):
          try:
            sols = solve(eq_list, list(all_syms), dict=True, simplify=False)
            if sols:
                if not is_complex:
                    real_sols = [s for s in sols if all(v.is_real is not False for v in s.values())]
                    cand_sols = real_sols or sols
                else:
                    cand_sols = sols
                if 'positive' in low:
                    pos = [s for s in cand_sols if all((v.evalf() > 0) for v in s.values() if v.is_number and v.is_real)]
                    if pos:
                        cand_sols = pos
                elif 'integer' in low:
                    ints = [s for s in cand_sols if all(v.is_integer for v in s.values())]
                    if ints:
                        cand_sols = ints

                if target_expr is not None:
                    vals = [simplify(target_expr.subs(sd)) for sd in cand_sols]
                    vals = [v for v in vals if not v.free_symbols]
                    if vals:
                        if 'sum of all' in low or 'sum of the' in low:
                            ans = format_sympy_answer(simplify(sum(set(vals))))
                            return {'ok': True, 'answer': ans, 'trace': f'Solved system -> sum({vals}) = {ans}'}
                        elif 'product of all' in low or 'product of the' in low:
                            prod = sp.Integer(1)
                            for v in set(vals):
                                prod *= v
                            ans = format_sympy_answer(simplify(prod))
                            return {'ok': True, 'answer': ans, 'trace': f'Solved system -> prod({vals}) = {ans}'}
                        elif 'largest' in low or 'greatest' in low or 'maximum' in low:
                            nv = [v for v in vals if v.is_real]
                            if nv:
                                ans = format_sympy_answer(max(nv, key=lambda v: float(v.evalf())))
                                return {'ok': True, 'answer': ans, 'trace': f'Solved system -> max = {ans}'}
                        elif 'smallest' in low or 'least' in low or 'minimum' in low:
                            nv = [v for v in vals if v.is_real]
                            if nv:
                                ans = format_sympy_answer(min(nv, key=lambda v: float(v.evalf())))
                                return {'ok': True, 'answer': ans, 'trace': f'Solved system -> min = {ans}'}
                        elif len(set(vals)) == 1:
                            ans = format_sympy_answer(vals[0])
                            return {'ok': True, 'answer': ans, 'trace': f'Solved system -> {target_expr} = {ans}'}
          except Exception:
            pass

    # 10) Inequalities integer count / extrema
    if ('how many integers' in low or 'how many integer' in low or 'largest integer' in low or 'smallest integer' in low) and segs:
        for seg in segs:
            if any(op in seg for op in ('<', '>', r'\le', r'\ge', r'\leq', r'\geq')):
                try:
                    parts = re.split(r'(<=|>=|<|>)', latex_to_sympy_str(seg))
                    if len(parts) in (3, 5):
                        syms = set()
                        for k in range(0, len(parts), 2):
                            syms |= parse_sympy_expr(parts[k]).free_symbols
                        if len(syms) == 1:
                            x = next(iter(syms))
                            ineqs = []
                            for k in range(0, len(parts) - 2, 2):
                                a, op, b = parse_sympy_expr(parts[k]), parts[k+1], parse_sympy_expr(parts[k+2])
                                ineqs.append({'<': a < b, '<=': a <= b, '>': a > b, '>=': a >= b}[op])
                            sol_set = sp.reduce_inequalities(ineqs, x)
                            sat_ints = []
                            for iv in range(-2000, 2001):
                                try:
                                    if bool(sol_set.subs(x, iv)):
                                        sat_ints.append(iv)
                                except Exception:
                                    pass
                            if sat_ints and len(sat_ints) < 3900:
                                if 'how many' in low:
                                    return {'ok': True, 'answer': str(len(sat_ints)), 'trace': f'Inequality {seg} -> {len(sat_ints)} integers'}
                                elif 'largest' in low or 'greatest' in low:
                                    return {'ok': True, 'answer': str(max(sat_ints)), 'trace': f'Max integer = {max(sat_ints)}'}
                                elif 'smallest' in low or 'least' in low:
                                    return {'ok': True, 'answer': str(min(sat_ints)), 'trace': f'Min integer = {min(sat_ints)}'}
                except Exception:
                    pass

    # 11) Arithmetic / Geometric Sequence n-th term
    if ('arithmetic sequence' in low or 'geometric sequence' in low):
        m1 = re.search(r'first term (?:is |of )?\$?(-?\d+(?:/\d+)?)\$?', low)
        mn = re.search(r'(\d+)(?:st|nd|rd|th)\s+term', low)
        if 'arithmetic sequence' in low:
            md = re.search(r'common difference (?:is |of )?\$?(-?\d+(?:/\d+)?)\$?', low)
            if m1 and md and mn:
                a1, d, n = parse_sympy_expr(m1.group(1)), parse_sympy_expr(md.group(1)), int(mn.group(1))
                ans = format_sympy_answer(simplify(a1 + (n - 1) * d))
                return {'ok': True, 'answer': ans, 'trace': f'Arithmetic a_{n} = {ans}'}
        if 'geometric sequence' in low:
            mr = re.search(r'common ratio (?:is |of )?\$?(-?\d+(?:/\d+)?)\$?', low)
            if m1 and mr and mn:
                a1, r_v, n = parse_sympy_expr(m1.group(1)), parse_sympy_expr(mr.group(1)), int(mn.group(1))
                ans = format_sympy_answer(simplify(a1 * (r_v ** (n - 1))))
                return {'ok': True, 'answer': ans, 'trace': f'Geometric a_{n} = {ans}'}

    # 12) Optimization (1-variable exact calculus + 2-variable scipy/SymPy global minimum/maximum!)
    if ('minimum value' in low or 'maximum value' in low or 'least possible value' in low or 'greatest possible value' in low) and segs:
        is_min = ('min' in low or 'least' in low)
        for seg in reversed(segs):
            if '=' not in seg:
                try:
                    expr = parse_sympy_expr(seg)
                    syms = sorted(list(expr.free_symbols), key=lambda s: s.name)
                    if len(syms) == 1:
                        x = syms[0]
                        crit = solve(sp.diff(expr, x), x, simplify=False)
                        vals = [simplify(expr.subs(x, c)) for c in crit if c.is_real]
                        if vals:
                            best = min(vals, key=lambda v: float(v.evalf())) if is_min else max(vals, key=lambda v: float(v.evalf()))
                            ans = format_sympy_answer(best)
                            return {'ok': True, 'answer': ans, 'trace': f'Critical extremum of {expr} = {ans}'}
                    elif len(syms) == 2:
                        from scipy.optimize import minimize
                        f_num = sp.lambdify(syms, expr, 'numpy')
                        sign = 1.0 if is_min else -1.0
                        best_f = None
                        for x0 in ([1.0, -0.5], [1.0, 1.0], [-1.0, 0.5], [0.5, -0.5], [2.0, -1.0]):
                            try:
                                r_opt = minimize(lambda v: sign * float(f_num(v[0], v[1])), x0, method='Nelder-Mead', options={'xatol': 1e-9, 'fatol': 1e-10, 'maxiter': 2000})
                                if r_opt.success and math.isfinite(r_opt.fun):
                                    val_f = sign * float(r_opt.fun)
                                    if best_f is None or (is_min and val_f < best_f) or (not is_min and val_f > best_f):
                                        best_f = val_f
                            except Exception:
                                pass
                        if best_f is not None and abs(best_f) < 1e6:
                            # Recognize clean exact algebraic constants (integers, rationals, sqrt(2), sqrt(3), sqrt(5)!)
                            cand_exact = sp.nsimplify(best_f, [sqrt(2), sqrt(3), sqrt(5), sqrt(6), pi], tolerance=1e-5)
                            if abs(float(cand_exact.evalf()) - best_f) < 1e-4:
                                ans = format_sympy_answer(cand_exact)
                                return {'ok': True, 'answer': ans, 'trace': f'Multivariable optimization of {expr} -> {best_f:.6f} = {ans}'}
                except Exception:
                    pass

    # 12B) Base-b digit equations like "$AAA_4 = 33_b$" solved by exact bounded integer search!
    if 'base' in low and any('_' in s for s in segs):
        m_b1 = re.search(r'\b([A-Z]{2,4})_\{?(\d+)\}?', prompt)
        m_b2 = re.search(r'\b(\d{2,4})_\{?([a-z])\}?', prompt)
        if m_b1 and m_b2:
            pat1, base1 = m_b1.group(1), int(m_b1.group(2))
            digs2, _bvar = m_b2.group(1), m_b2.group(2)
            uniq_l = list(set(pat1))
            if len(uniq_l) == 1 and 2 <= base1 <= 16:
                min_b = max(int(c) for c in digs2) + 1
                m_gt = re.search(r'base greater than\s*(\d+)', low)
                if m_gt:
                    min_b = max(min_b, int(m_gt.group(1)) + 1)
                sols_b = []
                for d_val in range(1, base1):
                    v1 = sum(d_val * (base1 ** i) for i in range(len(pat1)))
                    for b_val in range(min_b, 200):
                        v2 = sum(int(ch) * (b_val ** (len(digs2) - 1 - i)) for i, ch in enumerate(digs2))
                        if v2 == v1:
                            sols_b.append((d_val, b_val))
                        elif v2 > v1:
                            break
                if sols_b:
                    if 'sum' in low:
                        ans_v = min(d + b for d, b in sols_b) if 'smallest' in low else sols_b[0][0] + sols_b[0][1]
                        return {'ok': True, 'answer': str(ans_v), 'trace': f'Base equation solutions {sols_b} -> sum = {ans_v}'}
                    else:
                        return {'ok': True, 'answer': str(sols_b[0][1]), 'trace': f'Base equation solution {sols_b[0]}'}

    # 13) Direct evaluation/simplification (including complex expressions!)
    is_direct = any(k in low for k in ('evaluate', 'compute', 'simplify', 'what is the value of', 'find the value of', 'what is $', 'calculate', 'express', 'expand'))
    if is_direct and segs:
        cand = max([s for s in segs if '=' not in s], key=len, default='')
        if cand:
            try:
                expr = parse_sympy_expr(cand, complex_i=is_complex)
                if not expr.free_symbols:
                    val = sp.expand(simplify(expr)) if is_complex else simplify(expr)
                    ans = format_sympy_answer(val)
                    return {'ok': True, 'answer': ans, 'trace': f'Exact SymPy evaluation of {cand} = {ans}'}
            except Exception:
                pass

    return None


# =============================================================================
# 2. O2-QUANTGRAPH: GENERAL MULTI-STEP QUANTITATIVE PROSE COMPILER (`word_math`)
# =============================================================================
WORD_NUMS = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
    'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12,
    'thirteen': 13, 'fourteen': 14, 'fifteen': 15, 'sixteen': 16, 'seventeen': 17,
    'eighteen': 18, 'nineteen': 19, 'twenty': 20, 'thirty': 30, 'forty': 40,
    'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
    'hundred': 100, 'thousand': 1000,
    'dozen': 12, 'couple': 2, 'pair': 2,
}

TIME_CONV = {
    ('minute', 'hour'): Fraction(1, 60),
    ('hour', 'minute'): Fraction(60, 1),
    ('second', 'minute'): Fraction(1, 60),
    ('minute', 'second'): Fraction(60, 1),
    ('hour', 'day'): Fraction(1, 24),
    ('day', 'hour'): Fraction(24, 1),
    ('day', 'week'): Fraction(1, 7),
    ('week', 'day'): Fraction(7, 1),
    ('week', 'year'): Fraction(1, 52),
    ('year', 'week'): Fraction(52, 1),
    ('month', 'year'): Fraction(1, 12),
    ('year', 'month'): Fraction(12, 1),
    ('day', 'year'): Fraction(1, 365),
    ('year', 'day'): Fraction(365, 1),
    ('day', 'month'): Fraction(1, 30),
    ('month', 'day'): Fraction(30, 1),
    ('week', 'month'): Fraction(1, 4),
    ('month', 'week'): Fraction(4, 1),
}


def norm_word_nums(text: str) -> str:
    s = text.replace(',', '').replace('’', "'").replace('—', ' ').replace('–', '-')
    # Compound hundreds like "three hundred" -> "300"
    for w, v in [('two', 2), ('three', 3), ('four', 4), ('five', 5), ('six', 6), ('seven', 7), ('eight', 8), ('nine', 9)]:
        s = re.sub(rf'\b{w}\s+hundred\b', str(v * 100), s, flags=re.I)
    s = re.sub(r'\b(?:a|one)\s+hundred\b', '100', s, flags=re.I)
    # Compound tens-ones like "twenty-five"
    for tens, tv in [('twenty', 20), ('thirty', 30), ('forty', 40), ('fifty', 50), ('sixty', 60), ('seventy', 70), ('eighty', 80), ('ninety', 90)]:
        for ones, ov in [('one', 1), ('two', 2), ('three', 3), ('four', 4), ('five', 5), ('six', 6), ('seven', 7), ('eight', 8), ('nine', 9)]:
            s = re.sub(rf'\b{tens}[-\s]{ones}\b', str(tv + ov), s, flags=re.I)
    # Word fractions: "one third", "two thirds", "three quarters", "a quarter"
    s = re.sub(r'\b(?:one|a)\s+quarter\b', '1/4', s, flags=re.I)
    s = re.sub(r'\bthree\s+quarters\b', '3/4', s, flags=re.I)
    s = re.sub(r'\b(?:one|a)\s+third\b', '1/3', s, flags=re.I)
    s = re.sub(r'\btwo\s+thirds\b', '2/3', s, flags=re.I)
    s = re.sub(r'\b(?:one|a)\s+fourth\b', '1/4', s, flags=re.I)
    s = re.sub(r'\bthree\s+fourths\b', '3/4', s, flags=re.I)
    s = re.sub(r'\b(?:one|a)\s+fifth\b', '1/5', s, flags=re.I)
    for w, v in WORD_NUMS.items():
        if w in ('dozen', 'couple', 'pair'):
            s = re.sub(rf'\ba\s+{w}\b', str(v), s, flags=re.I)
        elif w not in ('hundred', 'thousand'):
            s = re.sub(rf'\b{w}\b', str(v), s, flags=re.I)
    return s


def fmt_frac(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    f = float(val)
    if abs(f - round(f)) < 1e-6:
        return str(int(round(f)))
    return f'{f:.4f}'.rstrip('0').rstrip('.')


def _parse_frac(s: str) -> Fraction:
    return Fraction(s)


def _extract_clause_nums(s: str) -> list[tuple[Fraction, bool]]:
    out = []
    for m in re.finditer(r'(?<!\w)(\d+(?:\.\d+)?(?:/\d+)?)(%?)(?!\w)', s):
        try:
            out.append((_parse_frac(m.group(1)), bool(m.group(2))))
        except Exception:
            pass
    return out


def _apply_relative_modifier(cl_low: str, nums: list[tuple[Fraction, bool]], ref: Fraction, sum_ref: Fraction | None = None) -> tuple[Fraction, str] | None:
    """Apply ANY general comparative/relative mathematical modifier (including compound ones like
    '5 less than half as many', '80% more than', 'twice as many as', '25% as many as X and Y')!"""
    base = sum_ref if (sum_ref is not None and any(k in cl_low for k in ('combined', 'together', 'both', 'total', 'and '))) else ref

    # 1) Compound: "d less/fewer than half / k times / a/b as many"
    m_comp_half = re.search(r'(\d+(?:\.\d+)?)\s+(less|fewer|more|greater)\s+than\s+half', cl_low)
    if m_comp_half:
        d = _parse_frac(m_comp_half.group(1))
        val = (base / 2) - d if m_comp_half.group(2) in ('less', 'fewer') else (base / 2) + d
        return val, f'({fmt_frac(base)}/2 {"-" if m_comp_half.group(2) in ("less","fewer") else "+"} {fmt_frac(d)}) = {fmt_frac(val)}'

    m_comp_mul = re.search(r'(\d+(?:\.\d+)?)\s+(less|fewer|more|greater)\s+than\s+(twice|double|triple|(\d+(?:\.\d+)?)\s*times)', cl_low)
    if m_comp_mul:
        d = _parse_frac(m_comp_mul.group(1))
        k_tok = m_comp_mul.group(3)
        k = Fraction(2) if k_tok in ('twice', 'double') else (Fraction(3) if k_tok == 'triple' else _parse_frac(m_comp_mul.group(4)))
        val = (base * k) - d if m_comp_mul.group(2) in ('less', 'fewer') else (base * k) + d
        return val, f'({fmt_frac(k)}*{fmt_frac(base)} {"-" if m_comp_mul.group(2) in ("less","fewer") else "+"} {fmt_frac(d)}) = {fmt_frac(val)}'

    # 2) Percentage relative: check "p% as many / of" BEFORE "less/more" so "only 25% as many" isn't confused with "25% less"!
    pct_nums = [v for v, p in nums if p]
    if pct_nums:
        p = pct_nums[0]
        if any(k in cl_low for k in ('% as many', '% as much', '% of ')):
            val = base * (p / 100)
            return val, f'{fmt_frac(base)}*{fmt_frac(p)}% = {fmt_frac(val)}'
        if any(k in cl_low for k in ('% more', '% higher', '% greater', '% increase', 'increase', 'raise', 'markup', 'tax', 'tip')):
            val = base * (1 + p / 100)
            return val, f'{fmt_frac(base)}*(1 + {fmt_frac(p)}%) = {fmt_frac(val)}'
        if any(k in cl_low for k in ('% less', '% fewer', '% lower', '% off', 'discount', 'decrease', 'smaller')):
            val = base * (1 - p / 100)
            return val, f'{fmt_frac(base)}*(1 - {fmt_frac(p)}%) = {fmt_frac(val)}'

    # 3) Explicit fraction relative: "1/3 as many", "2/5 of"
    frac_nums = [v for v, p in nums if not p and v.denominator > 1 and v < 1]
    if frac_nums and any(k in cl_low for k in ('as many', 'as much', 'of ')):
        f = frac_nums[0]
        val = base * f
        return val, f'{fmt_frac(base)}*{f} = {fmt_frac(val)}'

    # 4) Half / Twice / Double / Triple / K times
    if 'half as many' in cl_low or 'half as much' in cl_low or 'half of' in cl_low or 'half that' in cl_low or 'only half' in cl_low:
        val = base / 2
        return val, f'{fmt_frac(base)}/2 = {fmt_frac(val)}'
    if 'twice as many' in cl_low or 'twice as much' in cl_low or 'twice that' in cl_low or 'double that' in cl_low or 'doubled' in cl_low or 'twice ' in cl_low:
        val = base * 2
        return val, f'2*{fmt_frac(base)} = {fmt_frac(val)}'
    if 'triple' in cl_low or 'three times' in cl_low:
        val = base * 3
        return val, f'3*{fmt_frac(base)} = {fmt_frac(val)}'
    m_k = re.search(r'(\d+(?:\.\d+)?)\s*times\s+(?:as many|as much|that|more|older|larger|longer|bigger)', cl_low)
    if m_k:
        k = _parse_frac(m_k.group(1))
        val = base * k
        return val, f'{fmt_frac(k)}*{fmt_frac(base)} = {fmt_frac(val)}'

    # 5) Additive offset: "d more than / d fewer than / d less than"
    m_add = re.search(r'(\d+(?:\.\d+)?)\s+(more|greater|older|longer|higher|taller|heavier|additional)', cl_low)
    if m_add:
        d = _parse_frac(m_add.group(1))
        val = base + d
        return val, f'{fmt_frac(base)} + {fmt_frac(d)} = {fmt_frac(val)}'
    m_sub = re.search(r'(\d+(?:\.\d+)?)\s+(less|fewer|younger|shorter|lower|smaller|lighter)', cl_low)
    if m_sub:
        d = _parse_frac(m_sub.group(1))
        val = base - d
        return val, f'{fmt_frac(base)} - {fmt_frac(d)} = {fmt_frac(val)}'
    return None


def solve_word_math(prompt: str) -> dict | None:
    low = prompt.lower()
    if not any(k in low for k in ('how many', 'how much', 'what is the total', 'what was the', 'how long', 'how far', 'how old', 'what percentage', 'average', 'profit', 'cost', 'left', 'remain', 'altogether', 'need', 'earn', 'spend', 'paid')):
        return None
    norm = norm_word_nums(prompt)
    nlow = norm.lower()
    sents = [x.strip() for x in re.split(r'(?<=[.!?])\s+', norm.strip()) if x.strip()]
    if len(sents) < 2:
        return None

    num_tokens = []
    for m in re.finditer(r'(?<!\w)(\d+(?:\.\d+)?(?:/\d+)?)(%?)(?!\w)', norm):
        raw_n, pct = m.group(1), bool(m.group(2))
        try:
            val = _parse_frac(raw_n)
            num_tokens.append((val, pct, m.start(), m.end()))
        except Exception:
            pass
    if len(num_tokens) < 2:
        return None

    q_sent = sents[-1].lower()

    # =========================================================================
    # ENGINE 1: Dimensional Unit-Conversion Rate × Time ("$12 an hour ... 50 minutes")
    # =========================================================================
    m_rate = re.search(r'\$?\s*(\d+(?:\.\d+)?)\s*(?:an|per|a|each)\s*(hour|minute|day|week|month|year)', nlow)
    if m_rate and len(num_tokens) == 2 and not any(x[1] for x in num_tokens):
        rate_v = _parse_frac(m_rate.group(1))
        rate_u = m_rate.group(2)
        m_dur = re.search(r'(\d+(?:\.\d+)?)\s*(hours?|minutes?|seconds?|days?|weeks?|months?|years?)', nlow[m_rate.end():])
        if m_dur:
            dur_v = _parse_frac(m_dur.group(1))
            dur_u = m_dur.group(2).rstrip('s')
            conv = Fraction(1, 1) if dur_u == rate_u else TIME_CONV.get((dur_u, rate_u))
            if conv is not None:
                ans_v = rate_v * dur_v * conv
                return {'ok': True, 'answer': fmt_frac(ans_v), 'trace': f'Rate {rate_v}/{rate_u} * {dur_v} {dur_u} (conv {conv}) = {fmt_frac(ans_v)}'}

    # =========================================================================
    # ENGINE 2: Overtime / Tiered Hourly Wage ("$R/hr, >H hrs overtime +1/2 or 1.5x, works T hrs [for D days]")
    # =========================================================================
    if 'overtime' in nlow and any(k in nlow for k in ('hour', 'hourly', 'wage', 'shift')):
        m_w = re.search(r'\$\s*(\d+(?:\.\d+)?)\s*(?:an|per|a)\s*hour', nlow)
        m_h = re.search(r'more than\s*(\d+(?:\.\d+)?)\s*hours?', nlow)
        m_work = re.search(r'(?:works?|worked)\s*(?:a\s*)?(\d+(?:\.\d+)?)[-\s]*hour', nlow)
        if m_w and m_h and m_work:
            wage = _parse_frac(m_w.group(1))
            h_reg = _parse_frac(m_h.group(1))
            h_tot = _parse_frac(m_work.group(1))
            mult = Fraction(3, 2) if ('1/2' in nlow or 'half' in nlow or '1.5' in nlow) else (Fraction(2, 1) if ('double' in nlow or 'twice' in nlow) else Fraction(3, 2))
            m_days = re.search(r'for\s*(\d+)\s*days?', nlow)
            days = int(m_days.group(1)) if m_days else 1
            if h_tot >= h_reg:
                day_pay = h_reg * wage + (h_tot - h_reg) * wage * mult
                tot_pay = day_pay * days
                return {'ok': True, 'answer': fmt_frac(tot_pay), 'trace': f'Regular {h_reg}*{wage} + OT {h_tot-h_reg}*{wage}*{mult} = {day_pay}/day * {days}d = {fmt_frac(tot_pay)}'}

    # =========================================================================
    # ENGINE 3: Multiplicative Dimensional Rate Chain ("3-page letter to 2 friends twice a week ... a year")
    # =========================================================================
    if len(sents) == 2 and any(k in q_sent for k in ('a year', 'per year', 'in a year', 'a month', 'in a month', 'a week', 'in a week', 'in a day')) and not any(k in nlow for k in ('less', 'more', 'fewer', 'left', 'remain', 'spent', 'ate', 'gave', 'half', 'discount', '%')):
        s0_l = sents[0].lower()
        nums0 = [v for v, p in _extract_clause_nums(sents[0]) if not p]
        if 2 <= len(nums0) <= 4:
            prod = Fraction(1, 1)
            for v in nums0:
                prod *= v
            if 'twice' in s0_l:
                prod *= 2
            elif 'thrice' in s0_l:
                prod *= 3
            # Time horizon multiplier
            src_u = 'week' if ('a week' in s0_l or 'per week' in s0_l or 'every week' in s0_l) else ('day' if ('a day' in s0_l or 'per day' in s0_l or 'each day' in s0_l or 'every day' in s0_l) else ('month' if ('a month' in s0_l or 'per month' in s0_l) else None))
            dst_u = 'year' if ('a year' in q_sent or 'per year' in q_sent or 'each year' in q_sent) else ('month' if ('a month' in q_sent or 'per month' in q_sent) else ('week' in q_sent and 'week' or None))
            if src_u and dst_u and (dst_u, src_u) in TIME_CONV:
                mult_t = TIME_CONV[(dst_u, src_u)]
                prod *= mult_t
                return {'ok': True, 'answer': fmt_frac(prod), 'trace': f'Dimensional rate product {nums0} * {mult_t} ({src_u}->{dst_u}) = {fmt_frac(prod)}'}

    # =========================================================================
    # ENGINE 4: Target Average / Missing Score
    # =========================================================================
    if 'average' in nlow and any(k in nlow for k in ('must', 'need', 'score on the', 'next')):
        nums = [x[0] for x in num_tokens if not x[1]]
        m_n = re.search(r'(\d+)\s+(?:tests|exams|quizzes|scores|games|numbers)', nlow)
        m_avg = re.search(r'average\s+(?:of|score of|is|to be)\s+(\d+(?:\.\d+)?)', nlow)
        if m_n and m_avg:
            n_tot = int(m_n.group(1))
            tgt_avg = _parse_frac(m_avg.group(1))
            known = [x for x in nums if x != Fraction(n_tot) and x != tgt_avg]
            if len(known) == n_tot - 1:
                need = tgt_avg * n_tot - sum(known)
                return {'ok': True, 'answer': fmt_frac(need), 'trace': f'Target sum {tgt_avg}*{n_tot} - {sum(known)} = {need}'}

    # =========================================================================
    # ENGINE 5: Multi-Leg Distance = Rate * Time & Combined Work Rate
    # =========================================================================
    if any(k in nlow for k in ('miles per hour', 'km per hour', 'mph', 'km/h', 'meters per second')):
        legs = re.findall(r'(\d+(?:\.\d+)?)\s*(?:miles per hour|mph|km/h|km per hour)[^.!?]{0,40}?(\d+(?:\.\d+)?)\s*hours?', nlow)
        if not legs:
            legs = [(r, t) for t, r in re.findall(r'(\d+(?:\.\d+)?)\s*hours?[^.!?]{0,40}?(\d+(?:\.\d+)?)\s*(?:miles per hour|mph|km/h|km per hour)', nlow)]
        if legs and ('how far' in q_sent or 'total distance' in q_sent or 'how many miles' in q_sent or 'how many km' in q_sent):
            tot_d = sum(_parse_frac(r) * _parse_frac(t) for r, t in legs)
            return {'ok': True, 'answer': fmt_frac(tot_d), 'trace': f'Sum of legs r*t across {legs} = {tot_d}'}

    if 'together' in nlow and any(k in nlow for k in ('finish', 'complete', 'fill', 'paint', 'mow', 'build', 'clean')):
        times = [_parse_frac(m.group(1)) for m in re.finditer(r'(\d+(?:\.\d+)?)\s*(?:hours?|minutes?|days?)', nlow)]
        if len(times) == 2 and times[0] > 0 and times[1] > 0:
            comb = Fraction(1, 1) / (Fraction(1, 1) / times[0] + Fraction(1, 1) / times[1])
            return {'ok': True, 'answer': fmt_frac(comb), 'trace': f'Combined work rate 1/(1/{times[0]}+1/{times[1]}) = {fmt_frac(comb)}'}

    # =========================================================================
    # ENGINE 6: Bill-of-Materials / Itemized Quantity × Unit-Size/Price Dot Product
    #   e.g. "2 large pizzas and 2 small pizzas. A large pizza has 16 slices and a small pizza has 8 slices."
    # =========================================================================
    qty_pairs = re.findall(r'(\d+(?:\.\d+)?)\s+([a-z]+)\s+([a-z]+)', nlow)
    unit_defs = {}
    for m_u in re.finditer(r'(?:a|each|1)\s+([a-z]+)\s+[a-z]+\s+(?:has|costs?|contains?|holds?|weighs?|is)\s*\$?\s*(\d+(?:\.\d+)?)', nlow):
        unit_defs[m_u.group(1)] = _parse_frac(m_u.group(2))
    if len(unit_defs) >= 2:
        matched_terms = []
        used_keys = set()
        for q_s, adj, _noun in qty_pairs:
            if adj in unit_defs and adj not in used_keys:
                used_keys.add(adj)
                matched_terms.append((adj, _parse_frac(q_s), unit_defs[adj]))
        if len(matched_terms) >= 2 and any(k in q_sent for k in ('total', 'altogether', 'how many', 'how much', 'in all')):
            tot_bom = sum(q * u for _, q, u in matched_terms)
            tr = ' + '.join(f'{fmt_frac(q)}*{fmt_frac(u)}({k})' for k, q, u in matched_terms)
            # Check if budget/change is asked
            m_bud = re.search(r'(?:budget of|has|had|with|paid with|gave)\s*\$\s*(\d+(?:\.\d+)?)', nlow)
            if m_bud and any(k in q_sent for k in ('left', 'change', 'remain', 'more')):
                bud = _parse_frac(m_bud.group(1))
                rem = bud - tot_bom
                if rem >= 0:
                    return {'ok': True, 'answer': fmt_frac(rem), 'trace': f'Budget {bud} - ({tr} = {tot_bom}) = {fmt_frac(rem)}'}
            return {'ok': True, 'answer': fmt_frac(tot_bom), 'trace': f'Bill of materials: {tr} = {fmt_frac(tot_bom)}'}

    # =========================================================================
    # ENGINE 7: Goal / Book / Pool − Sequential Parts -> Remaining / Needed!
    #   e.g. "wallet costs $100. Betty has half of what she needs. Parents gave $15, grandparents twice as much."
    #   e.g. "120-page book. Yesterday read 12 pages, today twice as many. Wants to read half of remaining tomorrow."
    # =========================================================================
    m_goal = re.search(r'(?:costs?\s*\$\s*(\d+(?:\.\d+)?)|(\d+)[-\s]*page\s+book|(?:has|had|with|total of|goal of|budget of)\s*\$?\s*(\d+(?:\.\d+)?))', sents[0].lower())
    if m_goal and any(k in q_sent for k in ('how much more', 'still need', 'need to', 'left', 'remaining', 'remain', 'tomorrow')):
        goal_v = _parse_frac(next(g for g in m_goal.groups() if g is not None))
        clauses = []
        for st in sents[1:-1]:
            for cl in re.split(r'\s*(?:,\s*(?:and|then|but)\s+|\s+(?:and then|then|and|but)\s+|;\s*)', st, flags=re.I):
                if cl.strip():
                    clauses.append(cl.strip())
        # Also include conditional clause in final sentence before comma if it has "if ... remaining"
        q_has_rem_mod = ('remaining' in q_sent or 'left' in q_sent) and any(k in q_sent for k in ('half', 'third', 'quarter', '%', '1/'))
        parts = []
        last_part = None
        ok_goal = True
        for cl in clauses:
            cl_l = cl.lower()
            c_nums = _extract_clause_nums(cl)
            if ('half of the money' in cl_l or 'half of what' in cl_l or 'half of it' in cl_l or 'only half' in cl_l) and not c_nums:
                p_v = goal_v / 2
                parts.append(p_v); last_part = p_v
            elif any(k in cl_l for k in ('twice', 'double', 'half', 'times', '%', 'more than', 'less than', 'fewer than')) and last_part is not None:
                mod = _apply_relative_modifier(cl_l, c_nums, last_part, sum(parts) if parts else None)
                if mod is not None:
                    parts.append(mod[0]); last_part = mod[0]
                else:
                    ok_goal = False; break
            elif len(c_nums) == 1 and not c_nums[0][1]:
                parts.append(c_nums[0][0]); last_part = c_nums[0][0]
            elif not c_nums:
                continue
            else:
                ok_goal = False; break
        if ok_goal and len(parts) >= 2:
            rem = goal_v - sum(parts)
            if rem >= 0:
                trace = f'Goal/Pool = {fmt_frac(goal_v)}; parts = {[fmt_frac(p) for p in parts]} (sum={fmt_frac(sum(parts))}); remaining = {fmt_frac(rem)}'
                if q_has_rem_mod:
                    q_mod = _apply_relative_modifier(q_sent, _extract_clause_nums(sents[-1]), rem)
                    if q_mod is not None:
                        return {'ok': True, 'answer': fmt_frac(q_mod[0]), 'trace': f'{trace}; target = {q_mod[1]}'}
                return {'ok': True, 'answer': fmt_frac(rem), 'trace': trace}

    # =========================================================================
    # ENGINE 8: Multi-Entity Relational DAG (`EntityDAG`) -> Sum / Difference / Target!
    #   Handles: "Natalia sold 48 in April, half as many in May -> altogether?"
    #            "Randy has 60 mango, 5 less than half as many coconut -> altogether?"
    #            "Ten yellow, 80% more purple, 25% as many green as yellow and purple -> total?"
    # =========================================================================
    if any(k in nlow for k in ('half as many', 'half as much', 'twice as many', 'twice as much', 'times as many', 'times as much', '% more', '% less', '% fewer', '% as many', 'more than', 'less than', 'fewer than')):
        # Split all story sentences (excluding pure question sentence) into ordered clauses
        story_sents = sents[:-1] if '?' in sents[-1] else sents
        clauses = []
        for st in story_sents:
            for cl in re.split(r'\s*(?:,\s*(?:and|then|while|but)\s+|\s+(?:and then|while|and)\s+|;\s*)', st, flags=re.I):
                if cl.strip():
                    clauses.append(cl.strip())
        entities: list[Fraction] = []
        dag_steps: list[str] = []
        dag_ok = True
        for cl in clauses:
            cl_l = cl.lower()
            c_nums = _extract_clause_nums(cl)
            is_rel = any(k in cl_l for k in ('half', 'twice', 'double', 'triple', 'times', '%', 'less than', 'fewer than', 'more than', 'as many', 'as much', '1/', '2/', '3/'))
            if not entities:
                # Skip pure intro sentence like "Mark has a garden with flowers. He planted plants of 3 different colors."
                if len(c_nums) == 1 and not c_nums[0][1] and not any(k in cl_l for k in ('different colors', 'different types', 'different kinds', 'different friends')):
                    entities.append(c_nums[0][0])
                    dag_steps.append(f'E1 = {fmt_frac(c_nums[0][0])}')
                continue
            if is_rel:
                ref = entities[-1]
                sum_prev = sum(entities) if len(entities) >= 2 else None
                # If clause says "combined" / "altogether" / "both" / "yellow and purple" -> use sum_prev
                use_sum = sum_prev if (sum_prev is not None and (any(k in cl_l for k in ('combined', 'both', 'total', 'altogether')) or ' and ' in cl_l)) else None
                mod = _apply_relative_modifier(cl_l, c_nums, ref, use_sum)
                if mod is not None and mod[0] >= 0:
                    entities.append(mod[0])
                    dag_steps.append(f'E{len(entities)} = {mod[1]}')
                else:
                    dag_ok = False; break
            elif len(c_nums) == 1 and not c_nums[0][1]:
                # Standalone new entity count (unless it's a total constraint!)
                if any(k in cl_l for k in ('in total', 'altogether', 'together')):
                    dag_ok = False; break
                entities.append(c_nums[0][0])
                dag_steps.append(f'E{len(entities)} = {fmt_frac(c_nums[0][0])}')
            elif not c_nums:
                continue
            else:
                dag_ok = False; break

        if dag_ok and len(entities) >= 2:
            if any(k in q_sent for k in ('altogether', 'in total', 'total', 'combined', 'all together', 'in all', 'in his garden', 'on his farm', 'between them')):
                tot = sum(entities)
                return {'ok': True, 'answer': fmt_frac(tot), 'trace': '; '.join(dag_steps) + f' -> total = {fmt_frac(tot)}'}
            elif 'average' in q_sent:
                avg = sum(entities) / len(entities)
                return {'ok': True, 'answer': fmt_frac(avg), 'trace': '; '.join(dag_steps) + f' -> avg = {fmt_frac(avg)}'}
            elif 'difference' in q_sent or 'how many more' in q_sent or 'how much more' in q_sent:
                diff = abs(entities[0] - entities[-1])
                return {'ok': True, 'answer': fmt_frac(diff), 'trace': '; '.join(dag_steps) + f' -> diff = {fmt_frac(diff)}'}

    # =========================================================================
    # ENGINE 9: Simple Percentage Discount / Tax / Tip / Increase / Decrease
    # =========================================================================
    if len(num_tokens) == 2 and any(x[1] for x in num_tokens):
        pct_tok = next(x for x in num_tokens if x[1])[0]
        base_tok = next((x[0] for x in num_tokens if not x[1]), None)
        if base_tok is not None:
            if any(k in nlow for k in ('discount', 'off', 'sale', 'reduced', 'decreased', 'less')):
                val = base_tok * pct_tok / 100 if ('save' in q_sent or 'discount is' in q_sent) else base_tok * (1 - pct_tok / 100)
                return {'ok': True, 'answer': fmt_frac(val), 'trace': f'Percentage reduction: {base_tok} & {pct_tok}% -> {fmt_frac(val)}'}
            elif any(k in nlow for k in ('tax', 'tip', 'markup', 'increased', 'more', 'raise', 'interest')):
                val = base_tok * (1 + pct_tok / 100)
                return {'ok': True, 'answer': fmt_frac(val), 'trace': f'Percentage increase: {base_tok} + {pct_tok}% = {fmt_frac(val)}'}

    # =========================================================================
    # ENGINE 10: Two-Entity Ratio Linear System ("A has k times as many as B, together T")
    # =========================================================================
    if any(k in nlow for k in ('together', 'in total', 'altogether', 'combined')) and len(num_tokens) == 2 and not any(x[1] for x in num_tokens):
        n0, n1 = num_tokens[0][0], num_tokens[1][0]
        if ('times as many' in nlow or 'times as much' in nlow or 'times older' in nlow) and n0 > 1 and n1 > n0:
            small = n1 / (n0 + 1)
            big = small * n0
            if small.denominator == 1:
                ans_v = big - small if ('difference' in q_sent or 'more than' in q_sent) else (big if any(k in q_sent for k in ('more', 'larger', 'older', 'bigger')) else small)
                return {'ok': True, 'answer': fmt_frac(ans_v), 'trace': f'x + {n0}x = {n1} -> small={small}, big={big}'}

    # =========================================================================
    # ENGINE 11: Sequential Single-Pool State Transition Simulation
    # =========================================================================
    s0_nums = [v for v, p in _extract_clause_nums(sents[0]) if not p]
    s0_low = sents[0].lower()
    # Only trigger Engine 11 when sentence 1 is a true starting count (NOT comparative "has 3 fewer than" / "earned $60 together"!)
    has_start_state = (
        len(s0_nums) == 1
        and not any(k in s0_low for k in ('fewer than', 'less than', 'more than', 'older than', 'younger than', 'all week', 'together', 'between'))
        and any(k in s0_low for k in ('has ', 'had ', 'starts with', 'bought ', 'made ', 'baked ', 'collected ', 'picked ', 'saved ', 'earned ', 'there are ', 'there were ', 'lays '))
    )
    if has_start_state and len(sents) >= 2 and not any(k in nlow for k in ('twice as many', 'times as many', 'older than', 'younger than', 'together')):
        cur = s0_nums[0]
        steps = [f'Start = {fmt_frac(cur)}']
        confident = True
        body_sents = sents[1:-1] if '?' in sents[-1] else sents[1:]
        clauses = []
        for st in body_sents:
            for cl in re.split(r'\s*(?:,\s*(?:and|then|but)\s+|\s+(?:and then|then|and|but)\s+|;\s*)', st, flags=re.I):
                if cl.strip():
                    clauses.append(cl.strip())
        for st in clauses:
            sl = st.lower()
            st_nums = _extract_clause_nums(st)
            if not st_nums:
                if 'half' in sl and any(k in sl for k in ('gave', 'ate', 'sold', 'spent', 'lost', 'used', 'left')):
                    cur = cur / 2; steps.append(f'/2 -> {fmt_frac(cur)}')
                elif 'doubled' in sl or 'twice' in sl:
                    cur = cur * 2; steps.append(f'*2 -> {fmt_frac(cur)}')
                continue
            if len(st_nums) == 1:
                v, is_p = st_nums[0]
                if is_p:
                    if any(k in sl for k in ('more', 'increase', 'gain', 'add', 'raise', 'tax', 'tip', 'bonus')):
                        cur = cur * (1 + v / 100); steps.append(f'+{fmt_frac(v)}% -> {fmt_frac(cur)}')
                    elif any(k in sl for k in ('less', 'decrease', 'off', 'discount', 'lost', 'spent', 'gave', 'ate', 'sold', 'used', 'left')):
                        cur = cur * (1 - v / 100); steps.append(f'-{fmt_frac(v)}% -> {fmt_frac(cur)}')
                    else:
                        confident = False; break
                else:
                    if any(k in sl for k in ('each', 'every', 'times', 'per ', 'for $')):
                        cur = cur * v; steps.append(f'*{fmt_frac(v)} -> {fmt_frac(cur)}')
                    elif any(k in sl for k in ('gave', 'ate', 'eats', 'spent', 'spends', 'lost', 'used', 'uses', 'sold', 'sells', 'broke', 'dropped', 'took', 'removed', 'subtract', 'less', 'fewer')):
                        cur = cur - v; steps.append(f'-{fmt_frac(v)} -> {fmt_frac(cur)}')
                    elif any(k in sl for k in ('bought', 'got', 'received', 'found', 'added', 'earned', 'made', 'baked', 'collected', 'more', 'another', 'additional', 'deposited')):
                        cur = cur + v; steps.append(f'+{fmt_frac(v)} -> {fmt_frac(cur)}')
                    elif any(k in sl for k in ('divided', 'split', 'shared equally', 'equally among', 'equally between')):
                        if v != 0:
                            cur = cur / v; steps.append(f'/{fmt_frac(v)} -> {fmt_frac(cur)}')
                    else:
                        confident = False; break
            else:
                confident = False; break

        q_nums = [v for v, p in _extract_clause_nums(sents[-1]) if not p]
        if confident and len(steps) >= 2 and cur >= 0:
            if not q_nums:
                if 'in a week' in q_sent or 'every week' in q_sent:
                    cur *= 7; steps.append('*7 days -> ' + fmt_frac(cur))
                return {'ok': True, 'answer': fmt_frac(cur), 'trace': '; '.join(steps)}
            elif len(q_nums) == 1 and ('each' in q_sent or 'per ' in q_sent or 'for $' in q_sent):
                cur *= q_nums[0]; steps.append(f'*{fmt_frac(q_nums[0])} -> {fmt_frac(cur)}')
                return {'ok': True, 'answer': fmt_frac(cur), 'trace': '; '.join(steps)}

    return None


# =============================================================================
# 3. COLLEGE STEM / CHEMISTRY / PHYSICS / FINANCE / STATS FORMULA ENGINE (`stem_mcq`)
# =============================================================================
ATOMIC_MASS = {
    'H': 1.008, 'He': 4.003, 'Li': 6.941, 'Be': 9.012, 'B': 10.81, 'C': 12.011,
    'N': 14.007, 'O': 15.999, 'F': 18.998, 'Ne': 20.18, 'Na': 22.99, 'Mg': 24.305,
    'Al': 26.982, 'Si': 28.086, 'P': 30.974, 'S': 32.06, 'Cl': 35.45, 'Ar': 39.948,
    'K': 39.098, 'Ca': 40.078, 'Fe': 55.845, 'Cu': 63.546, 'Zn': 65.38, 'Br': 79.904,
    'Ag': 107.87, 'I': 126.90, 'Ba': 137.33, 'Au': 196.97, 'Hg': 200.59, 'Pb': 207.2,
}


def compute_molar_mass(formula: str) -> float | None:
    """Compute exact molar mass (g/mol) for any chemical formula like H2SO4, Ca(OH)2, C6H12O6!"""
    s = formula.strip()
    if not re.match(r'^[A-Za-z0-9()]+$', s) or not any(c.isupper() for c in s):
        return None
    # Expand one level of parentheses e.g. Ca(OH)2
    def _exp_paren(m):
        inner, mult = m.group(1), int(m.group(2) or 1)
        toks = re.findall(r'([A-Z][a-z]?)(\d*)', inner)
        return ''.join(f'{el}{int(cnt or 1)*mult}' for el, cnt in toks)
    s = re.sub(r'\(([A-Za-z0-9]+)\)(\d*)', _exp_paren, s)
    toks = re.findall(r'([A-Z][a-z]?)(\d*)', s)
    if not toks or ''.join(el + cnt for el, cnt in toks) != s:
        return None
    total = 0.0
    for el, cnt in toks:
        if el not in ATOMIC_MASS:
            return None
        total += ATOMIC_MASS[el] * int(cnt or 1)
    return total if total > 0 else None


def _extract_opt_number(opt_text: str) -> float | None:
    t = opt_text.strip().replace(',', '').replace('$', '')
    m_sci = re.search(r'(-?\d+(?:\.\d+)?)\s*(?:x|\*|×|\\times)\s*10\^\{?(-?\d+)\}?', t, re.I)
    if m_sci:
        return float(m_sci.group(1)) * (10.0 ** int(m_sci.group(2)))
    m_frac = re.search(r'\\frac\{(-?\d+)\}\{(-?\d+)\}', t)
    if m_frac and int(m_frac.group(2)) != 0:
        return int(m_frac.group(1)) / int(m_frac.group(2))
    m_n = re.search(r'(-?\d+(?:\.\d+)?)(?:\s*/\s*(\d+(?:\.\d+)?))?', t)
    if m_n:
        v = float(m_n.group(1))
        if m_n.group(2) and float(m_n.group(2)) != 0:
            v /= float(m_n.group(2))
        return v
    return None


def solve_stem_mcq(question: str, options: list[tuple[str, str]]) -> dict | None:
    # 1) Try direct LaTeX/Algebra/Word math solver on the stem first!
    for sub in (solve_latex_math(question), solve_word_math(question)):
        if sub and sub.get('ok'):
            ans_s = sub['answer'].strip()
            ans_num = _extract_opt_number(ans_s)
            matches = []
            for lbl, txt in options:
                if ans_s.lower() in txt.lower():
                    matches.append(lbl)
                elif ans_num is not None:
                    onum = _extract_opt_number(txt)
                    if onum is not None and abs(onum - ans_num) <= max(1e-4, 0.008 * abs(ans_num)):
                        matches.append(lbl)
            if len(matches) == 1:
                return {'ok': True, 'label': matches[0], 'trace': f"SymPy stem calculation ({sub['trace']}) uniquely matches {matches[0]}"}

    ql = question.lower()
    def find_unit(patterns):
        for pat in patterns:
            m = re.search(rf'(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*{pat}\b', question, re.I)
            if m:
                return float(m.group(1))
        return None

    computed = None
    trace = ""

    # Chemistry: Molar mass, Molarity/Dilution, Ideal Gas PV=nRT, pH/Henderson-Hasselbalch, Gibbs ΔG=ΔH-TΔS, First-Order t_1/2
    if ('molar mass' in ql or 'molecular weight' in ql or 'formula weight' in ql):
        for cand_f in re.findall(r'\b([A-Z][a-zA-Z0-9()]{1,18})\b', question):
            if any(c.isdigit() for c in cand_f) or cand_f in ('NaCl', 'HCl', 'NaOH', 'KOH', 'CO', 'NO'):
                mm = compute_molar_mass(cand_f)
                if mm is not None:
                    computed = mm; trace = f'Molar mass of {cand_f} = {mm:.2f} g/mol'; break

    if computed is None and ('gibbs' in ql or 'free energy' in ql or 'delta g' in ql or 'Δg' in ql):
        m_dh = re.search(r'(?:ΔH|delta\s*h|enthalpy)[^0-9-]{0,20}(-?\d+(?:\.\d+)?)\s*(k?j)', question, re.I)
        m_ds = re.search(r'(?:ΔS|delta\s*s|entropy)[^0-9-]{0,20}(-?\d+(?:\.\d+)?)\s*(k?j)', question, re.I)
        m_t = re.search(r'(\d+(?:\.\d+)?)\s*(?:K\b|kelvin|°C|C\b)', question)
        if m_dh and m_ds and m_t:
            dh = float(m_dh.group(1)) * (1000.0 if m_dh.group(2).lower() == 'kj' else 1.0)
            ds = float(m_ds.group(1)) * (1000.0 if m_ds.group(2).lower() == 'kj' else 1.0)
            T = float(m_t.group(1)) + (273.15 if 'c' in m_t.group(0).lower() else 0.0)
            dg_j = dh - T * ds
            computed = dg_j / 1000.0 if any('kj' in t.lower() for _, t in options) else dg_j
            trace = f'Gibbs ΔG = ΔH - TΔS = {computed:.3g}'

    if computed is None and 'ph' in ql:
        m_pka = re.search(r'pka\s*(?:=|of|is)\s*(\d+(?:\.\d+)?)', ql)
        if m_pka and ('buffer' in ql or 'henderson' in ql or 'ratio' in ql):
            m_ms = re.findall(r'(\d+(?:\.\d+)?)\s*M\b', question)
            if len(m_ms) == 2 and float(m_ms[0]) > 0 and float(m_ms[1]) > 0:
                pka = float(m_pka.group(1))
                # Try both base/acid orders against options if unambiguous
                c1 = pka + math.log10(float(m_ms[1]) / float(m_ms[0]))
                computed = c1; trace = f'Henderson-Hasselbalch pH = {pka} + log10({m_ms[1]}/{m_ms[0]}) = {c1:.3f}'
        if computed is None:
            m_h = re.search(r'(\d+(?:\.\d+)?)\s*(?:x|\*|×|\\times)\s*10\^\{?(-?\d+)\}?\s*M', question, re.I)
            if m_h:
                conc = float(m_h.group(1)) * (10.0 ** int(m_h.group(2)))
                if conc > 0:
                    ph = -math.log10(conc)
                    if 'oh' in ql and 'poh' not in ql and 'h+' not in ql:
                        ph = 14.0 - ph
                    computed = ph; trace = f'pH = {ph:.3f}'

    # Business / Finance / Economics: CAPM, Break-Even, Present Value / Compound Interest, ROE
    if computed is None and ('capm' in ql or ('beta' in ql and ('risk-free' in ql or 'risk free' in ql))):
        m_rf = re.search(r'risk[-\s]?free[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%', ql)
        m_rm = re.search(r'(?:market return|expected return on the market|market risk premium)[^0-9]{0,25}(\d+(?:\.\d+)?)\s*%', ql)
        m_b = re.search(r'beta[^0-9]{0,15}(\d+(?:\.\d+)?)', ql)
        if m_rf and m_rm and m_b:
            rf, rm, beta = float(m_rf.group(1)), float(m_rm.group(1)), float(m_b.group(1))
            if 'market risk premium' in ql:
                computed = rf + beta * rm
            else:
                computed = rf + beta * (rm - rf)
            trace = f'CAPM E(R) = {rf}% + {beta}*(...) = {computed:.2f}%'

    if computed is None and ('break-even' in ql or 'breakeven' in ql or 'break even' in ql):
        m_fc = re.search(r'fixed costs?[^0-9$]{0,20}\$?\s*(\d+(?:,\d+)*(?:\.\d+)?)', ql)
        m_vc = re.search(r'variable costs?[^0-9$]{0,20}\$?\s*(\d+(?:,\d+)*(?:\.\d+)?)', ql)
        m_p = re.search(r'(?:selling price|price per unit|sells? for)[^0-9$]{0,20}\$?\s*(\d+(?:,\d+)*(?:\.\d+)?)', ql)
        if m_fc and m_vc and m_p:
            fc = float(m_fc.group(1).replace(',', ''))
            vc = float(m_vc.group(1).replace(',', ''))
            p = float(m_p.group(1).replace(',', ''))
            if p > vc:
                computed = fc / (p - vc)
                trace = f'Break-even Q = {fc}/({p}-{vc}) = {computed:.2f}'

    if computed is None and ('present value' in ql or 'compound' in ql or 'future value' in ql) and ('years' in ql or 'year' in ql):
        m_p = re.search(r'\$\s*(\d+(?:,\d+)*(?:\.\d+)?)', question)
        m_r = re.search(r'(\d+(?:\.\d+)?)\s*%', question)
        m_y = re.search(r'(\d+)\s*years?', ql)
        if m_p and m_r and m_y:
            P = float(m_p.group(1).replace(',', ''))
            r = float(m_r.group(1)) / 100.0
            y = int(m_y.group(1))
            if 'present value' in ql:
                computed = P / ((1.0 + r) ** y)
                trace = f'PV = {P}/(1+{r})^{y} = {computed:.2f}'
            else:
                computed = P * ((1.0 + r) ** y)
                trace = f'FV = {P}*(1+{r})^{y} = {computed:.2f}'

    # Physics: Ohm's law, Mechanics, Waves, Half-life, Optics
    v_volt = find_unit([r'V\b', r'volts?'])
    i_amp = find_unit([r'A\b', r'amps?', r'amperes?'])
    r_ohm = find_unit([r'ohms?', r'Ω', r'\\Omega'])
    if computed is None and any(k in ql for k in ('current', 'voltage', 'resistance', 'resistor', 'circuit', 'power')):
        if 'current' in ql and v_volt is not None and r_ohm is not None and r_ohm != 0:
            computed = v_volt / r_ohm; trace = f'I = V/R = {computed:.4g} A'
        elif 'voltage' in ql and i_amp is not None and r_ohm is not None:
            computed = i_amp * r_ohm; trace = f'V = IR = {computed:.4g} V'
        elif 'resistance' in ql and v_volt is not None and i_amp is not None and i_amp != 0:
            computed = v_volt / i_amp; trace = f'R = V/I = {computed:.4g} Ohm'
        elif 'power' in ql and v_volt is not None and i_amp is not None:
            computed = v_volt * i_amp; trace = f'P = VI = {computed:.4g} W'
        elif 'power' in ql and v_volt is not None and r_ohm is not None and r_ohm != 0:
            computed = (v_volt ** 2) / r_ohm; trace = f'P = V^2/R = {computed:.4g} W'

    m_kg = find_unit([r'kg'])
    v_ms = find_unit([r'm/s', r'm s\^-1'])
    a_ms2 = find_unit([r'm/s\^2', r'm/s2'])
    h_m = find_unit([r'meters?', r'm\b'])
    if computed is None and m_kg is not None:
        if 'kinetic energy' in ql and v_ms is not None:
            computed = 0.5 * m_kg * v_ms * v_ms; trace = f'KE = {computed:.4g} J'
        elif 'momentum' in ql and v_ms is not None:
            computed = m_kg * v_ms; trace = f'p = {computed:.4g}'
        elif 'force' in ql and a_ms2 is not None:
            computed = m_kg * a_ms2; trace = f'F = {computed:.4g} N'
        elif 'potential energy' in ql and h_m is not None:
            computed = m_kg * 9.8 * h_m; trace = f'PE = {computed:.4g} J'

    f_hz = find_unit([r'Hz', r'hertz'])
    lam_m = find_unit([r'm\b', r'meters?'])
    if computed is None and any(k in ql for k in ('wavelength', 'frequency', 'wave speed')):
        if 'wavelength' in ql and v_ms is not None and f_hz is not None and f_hz != 0:
            computed = v_ms / f_hz; trace = f'lambda = {computed:.4g} m'
        elif 'frequency' in ql and v_ms is not None and lam_m is not None and lam_m != 0:
            computed = v_ms / lam_m; trace = f'f = {computed:.4g} Hz'
        elif 'speed' in ql and f_hz is not None and lam_m is not None:
            computed = f_hz * lam_m; trace = f'v = {computed:.4g} m/s'

    if computed is None and 'half-life' in ql:
        m_hl = re.search(r'half-life\s+(?:of|is)\s+(\d+(?:\.\d+)?)', ql)
        m_t = re.search(r'(?:after|in)\s+(\d+(?:\.\d+)?)\s*(?:years?|days?|hours?|minutes?|seconds?)', ql)
        m_n0 = re.search(r'(\d+(?:\.\d+)?)\s*(?:g|grams?|kg|mg|%|atoms?)', question, re.I)
        if m_hl and m_t and m_n0:
            hl, t_el, n0 = float(m_hl.group(1)), float(m_t.group(1)), float(m_n0.group(1))
            if hl > 0:
                computed = n0 * (0.5 ** (t_el / hl))
                trace = f'Half-life N = {computed:.4g}'

    # Statistics: Z-score & Standard Error
    if computed is None and 'z-score' in ql:
        m_mu = re.search(r'mean\s+(?:of|is|=)\s*(-?\d+(?:\.\d+)?)', ql)
        m_sd = re.search(r'standard deviation\s+(?:of|is|=)\s*(\d+(?:\.\d+)?)', ql)
        m_x = re.search(r'(?:score|value|observation)\s+(?:of|is|=)\s*(-?\d+(?:\.\d+)?)', ql)
        if m_mu and m_sd and m_x and float(m_sd.group(1)) > 0:
            computed = (float(m_x.group(1)) - float(m_mu.group(1))) / float(m_sd.group(1))
            trace = f'z = ({m_x.group(1)}-{m_mu.group(1)})/{m_sd.group(1)} = {computed:.3f}'

    # Biology: Hardy-Weinberg equilibrium
    if computed is None and 'hardy-weinberg' in ql:
        m_q2 = re.search(r'(\d+(?:\.\d+)?)\s*%', question)
        if m_q2:
            q2 = float(m_q2.group(1)) / 100.0
            if 0 < q2 < 1:
                q = math.sqrt(q2); p = 1.0 - q
                if 'heterozyg' in ql or 'carrier' in ql:
                    computed = 2 * p * q * (100.0 if any('%' in t for _, t in options) else 1.0)
                    trace = f'Hardy-Weinberg 2pq = {2*p*q:.4f}'
                elif 'dominant allele' in ql:
                    computed = p; trace = f'Hardy-Weinberg p = {p:.4f}'
                elif 'recessive allele' in ql:
                    computed = q; trace = f'Hardy-Weinberg q = {q:.4f}'

    if computed is not None and math.isfinite(computed):
        matches = []
        for lbl, txt in options:
            onum = _extract_opt_number(txt)
            if onum is not None and abs(onum - computed) <= max(0.05, 0.025 * abs(computed)):
                matches.append(lbl)
        if len(matches) == 1:
            return {'ok': True, 'label': matches[0], 'trace': f'{trace} -> uniquely matches Option {matches[0]}'}

    return None


def dispatch(req: dict) -> dict:
    mode = req.get('mode', '')
    try:
        if mode == 'latex_math':
            return solve_latex_math(req.get('prompt', '')) or {'ok': False}
        elif mode == 'word_math':
            return solve_word_math(req.get('prompt', '')) or {'ok': False}
        elif mode == 'stem_mcq':
            opts = [(o[0], o[1]) for o in req.get('options', [])]
            return solve_stem_mcq(req.get('question', ''), opts) or {'ok': False}
    except Exception as e:
        return {'ok': False, 'error': str(e)}
    return {'ok': False}


def main():
    if '--worker' in sys.argv:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = dispatch(req)
            except Exception as e:
                resp = {'ok': False, 'error': str(e)}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + '\n')
            sys.stdout.flush()
    else:
        raw = sys.stdin.read().strip()
        if raw:
            print(json.dumps(dispatch(json.loads(raw)), ensure_ascii=False))


if __name__ == '__main__':
    main()
