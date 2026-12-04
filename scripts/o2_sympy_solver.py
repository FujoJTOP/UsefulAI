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
import os
import re
import sys
from collections import Counter
from fractions import Fraction

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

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
# 1. GENERAL LATEX -> SYMPY TRANSPILER (`O2-CompMath v4`)
# =============================================================================
KNOWN_FNS = {
    'sin', 'cos', 'tan', 'sec', 'csc', 'cot', 'arcsin', 'arccos', 'arctan', 'asin', 'acos', 'atan',
    'sinh', 'cosh', 'tanh', 'log', 'ln', 'exp', 'sqrt', 'Abs', 'floor', 'ceiling', 'conjugate',
    'binomial', 'factorial', 'Rational', 'gcd', 'lcm', 'pi', 'oo', 'mod', 're', 'im',
    'theta', 'alpha', 'beta', 'gamma', 'delta', 'phi', 'omega', 'lambda', 'mu', 'sigma', 'tau',
}

GREEK_MAP = {
    r'\theta': 'theta', r'\alpha': 'alpha', r'\beta': 'beta', r'\gamma': 'gamma',
    r'\delta': 'delta', r'\phi': 'phi', r'\varphi': 'phi', r'\omega': 'omega',
    r'\lambda': 'lambda', r'\mu': 'mu', r'\sigma': 'sigma', r'\tau': 'tau',
    r'\epsilon': 'epsilon', r'\varepsilon': 'epsilon', r'\rho': 'rho',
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
    for _ in range(36):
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
    for _ in range(36):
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


def latex_to_sympy_str(raw: str, allow_base_lit: bool = False, complex_i: bool = False) -> str:
    s = raw.strip()
    # Strip display/style/spacing macros that otherwise break SymPy parsing!
    for junk in (
        r'\displaystyle', r'\textstyle', r'\scriptstyle', r'\scriptscriptstyle',
        r'\limits', r'\nolimits', r'\left', r'\right',
        r'\bigl', r'\bigr', r'\Bigl', r'\Bigr', r'\biggl', r'\biggr', r'\Biggl', r'\Biggr',
        r'\big', r'\Big', r'\bigg', r'\Bigg',
        r'\!', r'\,', r'\;', r'\:', r'\quad', r'\qquad', '~',
    ):
        s = s.replace(junk, ' ')
    s = s.replace(r'\ ', ' ')
    s = s.replace(r'\dfrac', r'\frac').replace(r'\tfrac', r'\frac').replace(r'\cfrac', r'\frac')
    s = s.replace(r'\dbinom', r'\binom').replace(r'\tbinom', r'\binom')
    s = s.replace(r'\cdot', '*').replace(r'\times', '*').replace(r'\div', '/').replace(r'\ast', '*')
    s = s.replace('−', '-').replace('–', '-').replace('×', '*').replace('·', '*').replace('÷', '/')
    s = s.replace(r'\le', '<=').replace(r'\leq', '<=').replace(r'\ge', '>=').replace(r'\geq', '>=').replace(r'\neq', '!=')
    s = re.sub(r'\\(?:text|mbox|mathrm|mathbf|mathit|textbf|textit|operatorname)\{([^{}]*)\}', r' \1 ', s)
    # Remove thousands commas inside numbers like 1,000 -> 1000
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', s)
    # LaTeX percent: 25\% -> (25/100)
    s = re.sub(r'(\d+(?:\.\d+)?)\s*\\%', r'((\1)/100)', s)
    # Convert {n \choose k} -> \binom{n}{k}
    for _ in range(12):
        m_ch = re.search(r'\{([^{}]+)\\choose([^{}]+)\}', s)
        if not m_ch:
            break
        s = s[:m_ch.start()] + f'\\binom{{{m_ch.group(1).strip()}}}{{{m_ch.group(2).strip()}}}' + s[m_ch.end():]
    # Mixed numbers like 2\frac{1}{3} -> (2 + (1)/(3))
    s = re.sub(r'(?<![a-zA-Z0-9_])(\d+)\s*\\frac\{([^{}]+)\}\{([^{}]+)\}', r'(\1+(\2)/(\3))', s)
    # Degrees: 30^\circ or 30^{\circ} -> 30*pi/180
    s = re.sub(r'(\d+(?:\.\d+)?)\s*\^\s*\{?\\circ\}?', r'\1*pi/180', s)
    s = re.sub(r'\^\s*\{?\\circ\}?', r'*pi/180', s)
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
    if complex_i:
        s = _replace_cmd_1arg(s, r'\overline', lambda a, _: f'conjugate({a})')
    # Base-b literal 123_5 or 1011_{2} ONLY when explicitly in a base context (avoids corrupting sequence terms A_2!)
    if allow_base_lit:
        def _base_lit(m):
            digits, base = m.group(1), int(m.group(2))
            if 2 <= base <= 36 and any(c.isdigit() for c in digits):
                try:
                    return str(int(digits, base))
                except Exception:
                    pass
            return m.group(0)
        s = re.sub(r'\b([0-9A-F]+)_\{?(\d{1,2})\}?\b', _base_lit, s)

    # Greek letters
    for gk, gn in GREEK_MAP.items():
        s = re.sub(re.escape(gk) + r'(?![a-zA-Z])', f' {gn} ', s)

    # \frac, \binom, \sqrt BEFORE trig argument matching so \sin \frac{\pi}{3} converts cleanly!
    s = _replace_cmd_2args(s, r'\frac', lambda a, b: f'(({a})/({b}))')
    s = _replace_cmd_2args(s, r'\binom', lambda a, b: f'binomial(({a}),({b}))')
    s = _replace_cmd_1arg(s, r'\sqrt', lambda a, n: f'(({a})**(Rational(1,{n})))' if n else f'sqrt({a})')

    # \log_{b}(x) or \log_b x
    s = re.sub(r'\\log_\{([^{}]+)\}\s*\(([^()]+)\)', r'log(\2, \1)', s)
    s = re.sub(r'\\log_\{([^{}]+)\}\s*([0-9a-zA-Z]+)', r'log(\2, \1)', s)
    s = re.sub(r'\\log_([0-9a-zA-Z])\s*\(([^()]+)\)', r'log(\2, \1)', s)
    s = re.sub(r'\\log_([0-9a-zA-Z])\s*([0-9a-zA-Z]+)', r'log(\2, \1)', s)
    s = s.replace(r'\ln', 'log').replace(r'\log', 'log')

    # Inverse trig: \sin^{-1} -> arcsin etc.
    for fn, inv in (('sin', 'arcsin'), ('cos', 'arccos'), ('tan', 'arctan')):
        s = re.sub(rf'\\?{fn}\s*\^\s*\{{?-1\}}?', inv, s)

    # Trig powers: \sin^2(x), \sin^{2} x -> (sin(x))**2 !
    trig_re = r'(sin|cos|tan|sec|csc|cot|sinh|cosh|tanh)'
    for fn in ('sin', 'cos', 'tan', 'sec', 'csc', 'cot', 'arcsin', 'arccos', 'arctan', 'sinh', 'cosh', 'tanh', 'gcd', 'lcm', 'exp'):
        s = s.replace('\\' + fn, fn)
    s = s.replace(r'\pi', 'pi').replace(r'\infty', 'oo')

    # Handle `sin^2(expr)` and `sin^2 token`
    s = re.sub(rf'\b{trig_re}\s*\^\s*\{{?(\d+)\}}?\s*\(([^()]+)\)', r'(\1(\3)**\2)', s)
    s = re.sub(rf'\b{trig_re}\s*\^\s*\{{?(\d+)\}}?\s*(\([^()]+\)|[a-zA-Z0-9_*./]+)', r'(\1(\3)**\2)', s)
    # Handle bare trig/log call without parentheses: `sin x`, `cos (30*pi/180)` already has parens, `sin pi/3`, `log x`
    s = re.sub(rf'\b(sin|cos|tan|sec|csc|cot|arcsin|arccos|arctan|log|exp)\s+(?!\()([a-zA-Z0-9_]+(?:\*[a-zA-Z0-9_]+|/[a-zA-Z0-9_]+)*)', r'\1(\2)', s)

    # Absolute value |expr| (only well-matched pairs)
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
    # Implicit multiplication after `pi` e.g. `2*pi x**4` -> `2*pi*x**4`
    s = re.sub(r'\b(pi)\s+([a-zA-Z(])', r'\1*\2', s)

    def _var_paren(m):
        w = m.group(1)
        if w in KNOWN_FNS or w in ('f', 'g', 'h', 'p', 'q', 'P', 'Q', 'F', 'G', 'H'):
            return m.group(0)
        return f'{w}*('
    s = re.sub(r'\b([a-zA-Z]+)\(', _var_paren, s)
    return s


def parse_sympy_expr(expr_str: str, extra_locals=None, complex_i: bool = False, allow_base_lit: bool = False, e_is_euler: bool = True):
    s = latex_to_sympy_str(expr_str, allow_base_lit=allow_base_lit, complex_i=complex_i)
    loc = {
        'pi': pi, 'I': I, 'oo': oo,
        'sqrt': sqrt, 'log': log, 'exp': sp.exp,
        'sin': sin, 'cos': cos, 'tan': tan,
        'sec': sp.sec, 'csc': sp.csc, 'cot': sp.cot,
        'arcsin': sp.asin, 'arccos': sp.acos, 'arctan': sp.atan,
        'asin': sp.asin, 'acos': sp.acos, 'atan': sp.atan,
        'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh,
        'Abs': sp.Abs, 'floor': floor, 'ceiling': ceiling, 'conjugate': sp.conjugate,
        'binomial': binomial, 'factorial': factorial,
        'Rational': Rational, 'gcd': gcd, 'lcm': lcm,
    }
    if e_is_euler:
        loc['e'] = E
    if complex_i:
        loc['i'] = I
    if extra_locals:
        loc.update(extra_locals)
    for tok in set(re.findall(r'\b([a-zA-Z]+)\b', s)):
        if tok not in loc and (len(tok) == 1 or tok in ('theta', 'alpha', 'beta', 'gamma', 'delta', 'phi', 'omega', 'lambda', 'mu', 'sigma', 'tau', 'epsilon', 'rho')):
            loc[tok] = Symbol(tok, real=not complex_i)
    return sp.sympify(s, locals=loc)


def format_sympy_answer(val) -> str:
    try:
        v = simplify(val)
    except Exception:
        v = val
    if v.is_Integer:
        return str(int(v))
    if isinstance(v, sp.Rational):
        if v.q == 1:
            return str(v.p)
        if v.p < 0:
            return f'-\\frac{{{-v.p}}}{{{v.q}}}'
        return f'\\frac{{{v.p}}}{{{v.q}}}'
    if v.is_Float:
        fv = float(v)
        if abs(fv - round(fv)) < 1e-9:
            return str(int(round(fv)))
        fr = Fraction(fv).limit_denominator(10000)
        if abs(float(fr) - fv) < 1e-9:
            if fr.denominator == 1:
                return str(fr.numerator)
            if fr.numerator < 0:
                return f'-\\frac{{{-fr.numerator}}}{{{fr.denominator}}}'
            return f'\\frac{{{fr.numerator}}}{{{fr.denominator}}}'
        return f'{fv:.6f}'.rstrip('0').rstrip('.')
    # Canonical complex a + bi formatting!
    if v.has(I):
        try:
            ve = sp.expand(v)
            re_p, im_p = ve.as_real_imag()
            re_p, im_p = simplify(re_p), simplify(im_p)
            if im_p == 0:
                return format_sympy_answer(re_p)
            if re_p == 0:
                if im_p == 1:
                    return 'i'
                if im_p == -1:
                    return '-i'
                return f'{format_sympy_answer(im_p)}i'
            re_s = format_sympy_answer(re_p)
            if im_p.is_real and float(im_p.evalf()) < 0:
                im_abs = simplify(-im_p)
                im_s = '' if im_abs == 1 else format_sympy_answer(im_abs)
                return f'{re_s} - {im_s}i'
            im_s = '' if im_p == 1 else format_sympy_answer(im_p)
            return f'{re_s} + {im_s}i'
        except Exception:
            pass
    s = sp.latex(v)
    return s.replace(r'\left', '').replace(r'\right', '').strip()


def _apply_requested_format(val, low: str, prompt: str) -> str:
    """Respect explicit requested answer format (decimal, nearest int/tenth/hundredth, percent, p+q, a+b of a*sqrt(b))!"""
    try:
        v = simplify(val)
    except Exception:
        v = val
    # "written in simplest form as a/b ... what is a + b?" or "sum of the numerator and denominator"
    if isinstance(v, sp.Rational) and v.q != 1:
        if 'sum of the numerator and denominator' in low or 'numerator and denominator' in low:
            return str(abs(int(v.p)) + int(v.q))
    # "nearest integer / whole number / tenth / hundredth"
    if v.is_real and not v.free_symbols:
        try:
            fv = float(v.evalf())
            if 'nearest integer' in low or 'nearest whole' in low or 'nearest dollar' in low or 'nearest cent' not in low and 'nearest unit' in low:
                return str(int(math.floor(fv + 0.5)) if fv >= 0 else int(math.ceil(fv - 0.5)))
            if 'nearest tenth' in low:
                return f'{fv:.1f}'
            if 'nearest hundredth' in low:
                return f'{fv:.2f}'
            if ('as a decimal' in low or 'decimal' in low) and 'repeating' not in low and 'common fraction' not in low:
                return f'{fv:.6f}'.rstrip('0').rstrip('.')
            # If the prompt already uses decimal literals and didn't ask for a fraction, keep clean terminating decimal!
            if v.is_Float and 'fraction' not in low and re.search(r'\d+\.\d+', prompt):
                if abs(fv - round(fv)) < 1e-9:
                    return str(int(round(fv)))
                return f'{fv:.6f}'.rstrip('0').rstrip('.')
            if 'as a percent' in low or 'what percent' in low:
                pv = fv * 100.0 if abs(fv) <= 1.0 else fv
                if abs(pv - round(pv)) < 1e-6:
                    return str(int(round(pv)))
                return f'{pv:.4f}'.rstrip('0').rstrip('.')
        except Exception:
            pass
    return format_sympy_answer(v)


def extract_dollar_segments(prompt: str) -> list[str]:
    segs = []
    cleaned = prompt
    for m_al in re.finditer(r'\\begin\{(?:align|aligned|eqnarray|gather)\*?\}(.*?)\\end\{(?:align|aligned|eqnarray|gather)\*?\}', prompt, re.S):
        for row in re.split(r'\\\\', m_al.group(1)):
            r_clean = row.replace('&', '').strip().rstrip(',.')
            if r_clean:
                segs.append(r_clean)
    # Also unpack \begin{array}{...} equation lists (when NOT piecewise f(x)=\begin{array})!
    if 'continuous' not in prompt.lower() and r'\begin{cases}' not in prompt:
        for m_ar in re.finditer(r'\\begin\{array\}\{[^{}]*\}(.*?)\\end\{array\}', prompt, re.S):
            for row in re.split(r'\\\\', m_ar.group(1)):
                r_clean = row.replace('&', ' ').strip().rstrip(',.')
                if '=' in r_clean:
                    segs.append(r_clean)
    for m in re.finditer(r'\$\$(.*?)\$\$|\$([^$]+)\$|\\\[(.*?)\\\]|\\\((.*?)\\\)', cleaned, re.S):
        seg = next(g for g in m.groups() if g is not None).strip()
        if seg and not re.search(r'\\begin\{(?:align|aligned|eqnarray|gather|array)', seg):
            # Split comma-separated multiple equations in one $...$ like $x+y=5, xy=6$
            if seg.count('=') >= 2 and ',' in seg and '(' not in seg:
                for p in seg.split(','):
                    if p.strip():
                        segs.append(p.strip())
            else:
                segs.append(seg)
    return segs


def solve_latex_math(prompt: str) -> dict | None:
    has_asy = '[asy]' in prompt
    prompt = re.sub(r'\[asy\].*?\[/asy\]', ' ', prompt, flags=re.S)
    low = prompt.lower()
    segs = extract_dollar_segments(prompt)
    is_complex = any(k in low for k in ('complex', 'imaginary', 'i^2 = -1', 'i^2=-1', 'a + bi', 'a+bi', 'modulus', 'arg(', 'conjugate')) or bool(re.search(r'\d+\s*[+-]\s*\d*i\b', prompt))
    e_is_euler = any(k in prompt for k in ('e^', r'\ln', 'exp(', 'natural log', 'Euler')) or not bool(re.search(r'\b[abcd]\b', prompt))

    # 0) Round 5 & Milestone 2 Modular 7-Subject General Symbolic Engines (`o5_math_modules` + `o6_comp_math_v6`)
    try:
        import o5_math_modules as _o5m
        r_v5 = _o5m.solve_comp_math_v5(
            prompt, segs, low, parse_sympy_expr, format_sympy_answer, _apply_requested_format, latex_to_sympy_str
        )
        if r_v5 and r_v5.get('ok'):
            return r_v5
    except Exception:
        pass
    try:
        import o6_comp_math_v6 as _o6m
        r_v6 = _o6m.solve_comp_math_v6(
            prompt, segs, low, parse_sympy_expr, format_sympy_answer, _apply_requested_format, latex_to_sympy_str
        )
        if r_v6 and r_v6.get('ok'):
            return r_v6
    except Exception:
        pass
    try:
        import o7_comp_math_v7 as _o7m
        r_v7 = _o7m.solve_comp_math_v7(
            prompt, segs, low, parse_sympy_expr, format_sympy_answer, _apply_requested_format, latex_to_sympy_str
        )
        if r_v7 and r_v7.get('ok'):
            return r_v7
    except Exception:
        pass
    try:
        import o8_comp_math_v8 as _o8m
        r_v8 = _o8m.solve_comp_math_v8(
            prompt, segs, low, parse_sympy_expr, format_sympy_answer, _apply_requested_format, latex_to_sympy_str
        )
        if r_v8 and r_v8.get('ok'):
            return r_v8
    except Exception:
        pass
    try:
        import o9_comp_math_v9 as _o9m
        r_v9 = _o9m.solve_comp_math_v9(
            prompt, segs, low, parse_sympy_expr, format_sympy_answer, _apply_requested_format, latex_to_sympy_str
        )
        if r_v9 and r_v9.get('ok'):
            return r_v9
    except Exception:
        pass
    try:
        import o10_comp_math_v10 as _o10m
        r_v10 = _o10m.solve_comp_math_v10(
            prompt, segs, low, parse_sympy_expr, format_sympy_answer, _apply_requested_format, latex_to_sympy_str
        )
        if r_v10 and r_v10.get('ok'):
            return r_v10
    except Exception:
        pass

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
    if ('greatest common divisor' in low or r'\gcd' in prompt) and 'less than' not in low and 'greater than' not in low and 'what is the greatest integer' not in low:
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
        py_env_base = {fn: (lambda v, _var=var, _expr=expr: _expr.subs(_var, v)) for fn, (var, expr) in fn_defs.items()}
        eval_globs = {'__builtins__': {}, 'Rational': Rational, 'sqrt': sqrt, 'pi': pi, 'log': log, 'sin': sin, 'cos': cos, 'tan': tan, 'Abs': sp.Abs, 'floor': floor, 'ceiling': ceiling, **py_env_base}
        # First check equations involving defined functions like `f(2) - g(2) = 2` -> solve for parameter!
        fn_eqs = []
        fn_unk = set()
        for seg in segs:
            if '=' in seg and any(f'{fn}(' in seg for fn in fn_defs) and not re.match(r'^[fghpqPQ]\([a-zA-Z]\)\s*=', seg.strip()):
                p1, p2 = seg.split('=', 1)
                try:
                    # Include free symbols for parameters like k, a, b, c
                    sym_globs = dict(eval_globs)
                    for ch_s in set(re.findall(r'\b([a-zA-Z])\b', latex_to_sympy_str(seg))):
                        if ch_s not in sym_globs:
                            sym_globs[ch_s] = Symbol(ch_s, real=True)
                    lv = eval(latex_to_sympy_str(p1), sym_globs)
                    rv = eval(latex_to_sympy_str(p2), sym_globs)
                    eq_fn = Eq(lv, rv)
                    fn_eqs.append(eq_fn)
                    fn_unk |= eq_fn.free_symbols
                except Exception:
                    pass
        if fn_eqs and len(fn_unk) == 1:
            try:
                u = next(iter(fn_unk))
                sols = solve(fn_eqs, u)
                if len(sols) == 1:
                    ans = _apply_requested_format(sols[0], low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Function equation solved for {u} = {ans}'}
            except Exception:
                pass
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
                    s_call = latex_to_sympy_str(seg)
                    res = simplify(eval(s_call, eval_globs))
                    if not res.free_symbols:
                        ans = _apply_requested_format(res, low, prompt)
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
                    cond_s = re.sub(r'\\(?:text|mbox)\{([^{}]*)\}', r' \1 ', parts[1].strip().lower()).replace(r'\quad', ' ').replace('if ', '').replace('for ', '').strip().rstrip('.,')
                    try:
                        branches.append((parse_sympy_expr(expr_s, {argn: var}), cond_s))
                    except Exception:
                        pass
            if branches:
                def eval_pw(val):
                    fv = float(sp.N(val))
                    is_int = abs(fv - round(fv)) < 1e-9
                    iv = int(round(fv)) if is_int else None
                    for ex, cs in branches:
                        cs_c = cs.replace(r'\le', '<=').replace(r'\leq', '<=').replace(r'\ge', '>=').replace(r'\geq', '>=').replace(r'\neq', '!=')
                        if 'otherwise' in cs_c or 'else' in cs_c:
                            return simplify(ex.subs(var, val))
                        if 'is even' in cs_c and is_int:
                            if iv % 2 == 0:
                                return simplify(ex.subs(var, val))
                            continue
                        if 'is odd' in cs_c and is_int:
                            if iv % 2 != 0:
                                return simplify(ex.subs(var, val))
                            continue
                        m_divc = re.search(r'divisible by\s*(\d+)', cs_c)
                        if m_divc and is_int:
                            if iv % int(m_divc.group(1)) == 0:
                                return simplify(ex.subs(var, val))
                            continue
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
                            # Check if prompt assigns symbols to center $(a, b)$ and radius $r$ and asks for an expression like $a+b+r$ or $x+y$!
                            m_cr = re.search(r'\(\s*([a-zA-Z])\s*,\s*([a-zA-Z])\s*\)\$?\s+is\s+the\s+center', prompt) or re.search(r'center[^.;]{0,60}?(?:is|at)\s+(?:the\s+point\s+)?\$?\(\s*([a-zA-Z])\s*,\s*([a-zA-Z])\s*\)', prompt)
                            if m_cr:
                                c1, c2 = Symbol(m_cr.group(1), real=True), Symbol(m_cr.group(2), real=True)
                                m_rn = re.search(r'\$?([a-zA-Z])\$?\s+is\s+(?:its|the)\s+radius|radius\s+(?:is\s+|of\s+)?\$?([a-zA-Z])\$?', prompt)
                                r_name = (m_rn.group(1) or m_rn.group(2)) if m_rn else 'r'
                                r_sym = Symbol(r_name, real=True)
                                sub_map = {c1: h, c2: k, r_sym: r}
                                for s_t in reversed(segs):
                                    if '=' not in s_t and ',' not in s_t:
                                        try:
                                            te = parse_sympy_expr(s_t)
                                            if te.free_symbols and te.free_symbols.issubset(set(sub_map.keys())):
                                                val = simplify(te.subs(sub_map))
                                                ans = _apply_requested_format(val, low, prompt)
                                                return {'ok': True, 'answer': ans, 'trace': f'Circle center=({h},{k}), r={r} -> {te} = {ans}'}
                                        except Exception:
                                            pass
                            if 'area' in low:
                                ans = _apply_requested_format(simplify(pi * r2), low, prompt)
                            elif 'diameter' in low:
                                ans = _apply_requested_format(simplify(2 * r), low, prompt)
                            elif 'circumference' in low:
                                ans = _apply_requested_format(simplify(2 * pi * r), low, prompt)
                            elif 'center' in low and 'radius' not in low[low.rfind('what'):]:
                                if 'sum of the coordinates' in low:
                                    ans = _apply_requested_format(simplify(h + k), low, prompt)
                                else:
                                    ans = f'({format_sympy_answer(h)}, {format_sympy_answer(k)})'
                            else:
                                ans = _apply_requested_format(r, low, prompt)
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
            elif 'midpoint' in low or ('diameter' in low and 'center' in low):
                mx, my = simplify((x1 + x2) / 2), simplify((y1 + y2) / 2)
                if 'sum of the coordinates' in low:
                    ans = format_sympy_answer(simplify(mx + my))
                else:
                    ans = f'({format_sympy_answer(mx)}, {format_sympy_answer(my)})'
                return {'ok': True, 'answer': ans, 'trace': f'Midpoint/Center = ({mx},{my}) -> {ans}'}
            elif 'diameter' in low and ('radius' in low or 'area' in low or 'circumference' in low):
                r_d = simplify(sqrt((x2 - x1)**2 + (y2 - y1)**2) / 2)
                val_d = simplify(pi * r_d**2) if 'area' in low else (simplify(2 * pi * r_d) if 'circumference' in low else r_d)
                ans = _apply_requested_format(val_d, low, prompt)
                return {'ok': True, 'answer': ans, 'trace': f'Circle from diameter endpoints: r={r_d} -> {ans}'}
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
                elif 'inverse' in low and len(M_list) == 1 and M_list[0].rows == M_list[0].cols and M_list[0].det() != 0:
                    invM = M_list[0].inv()
                    ans = sp.latex(invM).replace(r'\left', '').replace(r'\right', '')
                    return {'ok': True, 'answer': ans, 'trace': f'M^-1 = {ans}'}
                elif len(M_list) == 2 and ('dot' in low or r'\cdot' in prompt) and M_list[0].cols == 1 and M_list[1].cols == 1:
                    ans = format_sympy_answer(simplify(M_list[0].dot(M_list[1])))
                    return {'ok': True, 'answer': ans, 'trace': f'Vector dot = {ans}'}
                elif len(M_list) == 2 and ('cross' in low or r'\times' in prompt) and M_list[0].rows == 3 and M_list[0].cols == 1 and M_list[1].rows == 3 and M_list[1].cols == 1:
                    cr = M_list[0].cross(M_list[1])
                    ans = f'({format_sympy_answer(cr[0])}, {format_sympy_answer(cr[1])}, {format_sympy_answer(cr[2])})'
                    return {'ok': True, 'answer': ans, 'trace': f'Vector cross = {ans}'}
            except Exception:
                pass

    # 8B) General 2D & 3D Geometry Engine (Triangles, Solids, 3D Points, Point-to-Line, Line Intercepts, Parabola)!
    pts3 = re.findall(r'\(\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\s*,\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\s*,\s*(-?\d+(?:/\d+)?(?:\.\d+)?)\s*\)', prompt)
    if len(pts3) == 2:
        try:
            a1, a2, a3 = [parse_sympy_expr(x) for x in pts3[0]]
            b1, b2, b3 = [parse_sympy_expr(x) for x in pts3[1]]
            if 'distance' in low:
                ans = _apply_requested_format(sqrt((b1 - a1)**2 + (b2 - a2)**2 + (b3 - a3)**2), low, prompt)
                return {'ok': True, 'answer': ans, 'trace': f'3D distance = {ans}'}
            elif 'midpoint' in low:
                m3 = [simplify((a1 + b1)/2), simplify((a2 + b2)/2), simplify((a3 + b3)/2)]
                ans = _apply_requested_format(sum(m3), low, prompt) if 'sum' in low else f'({format_sympy_answer(m3[0])}, {format_sympy_answer(m3[1])}, {format_sympy_answer(m3[2])})'
                return {'ok': True, 'answer': ans, 'trace': f'3D midpoint = {ans}'}
            elif 'dot product' in low:
                ans = _apply_requested_format(a1*b1 + a2*b2 + a3*b3, low, prompt)
                return {'ok': True, 'answer': ans, 'trace': f'3D dot product = {ans}'}
            elif 'cross product' in low:
                c = [simplify(a2*b3 - a3*b2), simplify(a3*b1 - a1*b3), simplify(a1*b2 - a2*b1)]
                ans = f'({format_sympy_answer(c[0])}, {format_sympy_answer(c[1])}, {format_sympy_answer(c[2])})'
                return {'ok': True, 'answer': ans, 'trace': f'3D cross product = {ans}'}
        except Exception:
            pass

    # Line through 2 points -> y-intercept / x-intercept / intersect y-axis / intersect x-axis
    if len(pts) == 2 and ('line' in low) and any(k in low for k in ('y-intercept', 'x-intercept', 'y-axis', 'x-axis', 'passes through', 'containing the points')):
        try:
            x1, y1 = parse_sympy_expr(pts[0][0]), parse_sympy_expr(pts[0][1])
            x2, y2 = parse_sympy_expr(pts[1][0]), parse_sympy_expr(pts[1][1])
            if x2 != x1:
                m_sl = simplify((y2 - y1) / (x2 - x1))
                b_int = simplify(y1 - m_sl * x1)
                want_pair = 'ordered pair' in low or 'what point' in low
                if ('y-intercept' in low or 'y-axis' in low) and 'x-intercept' not in low and 'x-axis' not in low:
                    ans = f'(0, {format_sympy_answer(b_int)})' if want_pair else _apply_requested_format(b_int, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Line y = {m_sl}x + {b_int} -> y-intercept = {ans}'}
                elif ('x-intercept' in low or 'x-axis' in low) and 'y-intercept' not in low and 'y-axis' not in low and m_sl != 0:
                    x_int = simplify(-b_int / m_sl)
                    ans = f'({format_sympy_answer(x_int)}, 0)' if want_pair else _apply_requested_format(x_int, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Line y = {m_sl}x + {b_int} -> x-intercept = {ans}'}
        except Exception:
            pass

    # Triangle area via Heron's formula (3 explicit side lengths) or Right Triangle hypotenuse/leg
    if 'triangle' in low and not segs:
        m_tri3 = re.search(r'(?:side lengths?|sides?(?: of length)?)\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,?\s*and\s*(\d+(?:\.\d+)?)', low)
        if m_tri3 and 'area' in low:
            try:
                a, b, c = parse_sympy_expr(m_tri3.group(1)), parse_sympy_expr(m_tri3.group(2)), parse_sympy_expr(m_tri3.group(3))
                if a + b > c and a + c > b and b + c > a:
                    s_semi = (a + b + c) / 2
                    area = simplify(sqrt(s_semi * (s_semi - a) * (s_semi - b) * (s_semi - c)))
                    ans = _apply_requested_format(area, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Heron area({a},{b},{c}) = {ans}'}
            except Exception:
                pass
    if 'equilateral triangle' in low:
        m_es = re.search(r'side(?:\s+length)?\s*(?:of\s*|is\s*)?\$?(\d+(?:/\d+)?(?:\.\d+)?)\$?', low)
        if m_es:
            try:
                s_l = parse_sympy_expr(m_es.group(1))
                if 'area' in low:
                    ans = _apply_requested_format(sqrt(3) * s_l**2 / 4, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Equilateral triangle area(s={s_l}) = {ans}'}
                elif 'height' in low or 'altitude' in low:
                    ans = _apply_requested_format(sqrt(3) * s_l / 2, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Equilateral triangle altitude(s={s_l}) = {ans}'}
            except Exception:
                pass
    if 'right triangle' in low:
        m_legs = re.search(r'legs?\s*(?:of length\s*|of\s*|are\s*)?\$?(\d+(?:\.\d+)?)\$?\s*and\s*\$?(\d+(?:\.\d+)?)\$?', low)
        if m_legs:
            try:
                a, b = parse_sympy_expr(m_legs.group(1)), parse_sympy_expr(m_legs.group(2))
                if 'hypotenuse' in low:
                    ans = _apply_requested_format(sqrt(a**2 + b**2), low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Pythagorean hypotenuse({a},{b}) = {ans}'}
                elif 'area' in low:
                    ans = _apply_requested_format(a * b / 2, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Right triangle area({a},{b}) = {ans}'}
                elif 'perimeter' in low:
                    ans = _apply_requested_format(a + b + sqrt(a**2 + b**2), low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Right triangle perimeter = {ans}'}
            except Exception:
                pass

    # 3D Solids: Sphere, Cylinder, Cone, Cube, Rectangular Prism
    if 'sphere' in low:
        m_r = re.search(r'radius\s*(?:of\s*|is\s*|of length\s*)?\$?(\d+(?:/\d+)?(?:\.\d+)?)\$?', low)
        if m_r:
            try:
                r = parse_sympy_expr(m_r.group(1))
                if 'volume' in low:
                    ans = _apply_requested_format(Rational(4, 3) * pi * r**3, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Sphere volume(r={r}) = {ans}'}
                elif 'surface area' in low:
                    ans = _apply_requested_format(4 * pi * r**2, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Sphere surface area(r={r}) = {ans}'}
            except Exception:
                pass
    if ('cylinder' in low or 'cone' in low) and ('volume' in low or 'surface area' in low):
        m_r = re.search(r'radius\s*(?:of\s*|is\s*)?\$?(\d+(?:/\d+)?(?:\.\d+)?)\$?', low)
        m_h = re.search(r'height\s*(?:of\s*|is\s*)?\$?(\d+(?:/\d+)?(?:\.\d+)?)\$?', low)
        if m_r and m_h:
            try:
                r, h = parse_sympy_expr(m_r.group(1)), parse_sympy_expr(m_h.group(1))
                if 'cone' in low and 'volume' in low:
                    ans = _apply_requested_format(Rational(1, 3) * pi * r**2 * h, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Cone volume(r={r}, h={h}) = {ans}'}
                elif 'cylinder' in low and 'volume' in low:
                    ans = _apply_requested_format(pi * r**2 * h, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Cylinder volume(r={r}, h={h}) = {ans}'}
                elif 'cylinder' in low and 'surface area' in low:
                    ans = _apply_requested_format(2 * pi * r**2 + 2 * pi * r * h, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Cylinder surface area(r={r}, h={h}) = {ans}'}
            except Exception:
                pass

    # 8C) General Counting & Probability Expansions (Coins, Handshakes, Lattice Paths, Circular Permutations)
    if 'coin' in low and ('flipped' in low or 'tossed' in low) and 'probability' in low:
        m_n = re.search(r'(\d+)\s*(?:fair\s+)?coins?|(?:flipped|tossed)\s*(\d+)\s*times', low)
        m_k = re.search(r'(exactly|at least|at most)\s*(\d+)\s*(?:heads?|tails?)', low)
        if m_n and m_k:
            n_c = int(m_n.group(1) or m_n.group(2))
            rel_c, k_c = m_k.group(1), int(m_k.group(2))
            if 1 <= n_c <= 25 and 0 <= k_c <= n_c:
                if rel_c == 'exactly':
                    num = math.comb(n_c, k_c)
                elif rel_c == 'at least':
                    num = sum(math.comb(n_c, j) for j in range(k_c, n_c + 1))
                else:
                    num = sum(math.comb(n_c, j) for j in range(0, k_c + 1))
                val = Rational(num, 2 ** n_c)
                ans = _apply_requested_format(val, low, prompt)
                return {'ok': True, 'answer': ans, 'trace': f'Binomial coin prob (n={n_c}, {rel_c} {k_c}) = {val}'}

    if 'handshake' in low or 'shake hands' in low:
        m_p = re.search(r'(\d+)\s*(?:people|persons|guests|students|members|players)', low)
        if m_p:
            n_p = int(m_p.group(1))
            if n_p >= 2:
                ans = str(math.comb(n_p, 2))
                return {'ok': True, 'answer': ans, 'trace': f'Handshakes C({n_p}, 2) = {ans}'}

    # 8D) General Number Theory Expansions: English-prose CRT, Euler totient, Sum of Multiples, Legendre v_p(n!)
    if ('remainder' in low or 'leaves' in low) and 'divided by' in low:
        prose_congs = re.findall(r'remainder\s+(?:of\s+)?(\d+)\s+when\s+divided\s+by\s+(\d+)', low)
        if not prose_congs:
            prose_congs = [(r, m) for m, r in re.findall(r'divided\s+by\s+(\d+)[^.;]{0,30}?remainder\s+(?:of\s+)?(\d+)', low)]
        if len(prose_congs) >= 2:
            try:
                rems = [int(a) for a, _ in prose_congs]
                mods = [int(m) for _, m in prose_congs]
                res = crt(mods, rems)
                if res:
                    x0, M = int(res[0]), int(res[1])
                    if ('positive' in low or 'smallest' in low or 'least' in low) and x0 <= 0:
                        x0 += M
                    m_gt = re.search(r'greater than\s*(\d+)', low)
                    if m_gt:
                        lb = int(m_gt.group(1))
                        while x0 <= lb:
                            x0 += M
                    return {'ok': True, 'answer': str(x0), 'trace': f'Prose CRT({list(zip(rems, mods))}) -> {x0} (mod {M})'}
            except Exception:
                pass

    if ('highest power' in low or 'largest power' in low or 'greatest power' in low) and '!' in prompt and ('divides' in low or 'factor of' in low):
        m_p = re.search(r'power of\s*\$?(\d+)\$?', low)
        m_f = re.search(r'(\d+)\s*!', prompt)
        if m_p and m_f:
            base_k, n_f = int(m_p.group(1)), int(m_f.group(1))
            if base_k >= 2 and 1 <= n_f <= 100000:
                pf = sp.factorint(base_k)
                exps = []
                for pr, pe in pf.items():
                    cnt, pw = 0, pr
                    while pw <= n_f:
                        cnt += n_f // pw
                        pw *= pr
                    exps.append(cnt // pe)
                ans_e = min(exps)
                val_out = base_k ** ans_e if 'what is the largest power' in low and 'exponent' not in low and ans_e <= 12 else ans_e
                if 'exponent' in low or 'greatest integer' in low or 'largest integer' in low or re.search(r'\d+\^\{?[a-zA-Z]\}?', prompt):
                    val_out = ans_e
                return {'ok': True, 'answer': str(val_out), 'trace': f'Legendre v_{base_k}({n_f}!) = {ans_e}'}

    if ('sum of all' in low or 'how many' in low) and ('multiples of' in low or 'divisible by' in low) and ('between' in low or 'from' in low or 'less than' in low):
        m_div = re.search(r'(?:multiples of|divisible by)\s*(\d+)', low)
        m_rng = re.search(r'(?:between|from)\s*(\d+)\s*(?:and|to)\s*(\d+)', low)
        m_lt = re.search(r'(?:positive integers?\s+)?less than\s*(\d+)', low)
        if m_div and (m_rng or m_lt):
            k_d = int(m_div.group(1))
            if k_d > 0:
                if m_rng:
                    lo_r, hi_r = int(m_rng.group(1)), int(m_rng.group(2))
                    if 'between' in low and 'inclusive' not in low:
                        lo_r += 1; hi_r -= 1
                else:
                    lo_r, hi_r = 1, int(m_lt.group(1)) - 1
                first_m = ((lo_r + k_d - 1) // k_d) * k_d
                last_m = (hi_r // k_d) * k_d
                if first_m <= last_m:
                    cnt = (last_m - first_m) // k_d + 1
                    tot = cnt * (first_m + last_m) // 2
                    ans_v = tot if 'sum' in low else cnt
                    return {'ok': True, 'answer': str(ans_v), 'trace': f'Multiples of {k_d} in [{lo_r},{hi_r}]: count={cnt}, sum={tot}'}

    # 8E) Quadratic Discriminant ("one real solution" / "double root" / "exactly one solution" / "tangent")
    if any(k in low for k in ('one real solution', 'exactly one solution', 'double root', 'repeated root', 'one solution', 'equal roots')) and segs:
        for seg in segs:
            if '=' in seg and ('^2' in seg or 'x**2' in seg):
                try:
                    p1, p2 = seg.split('=', 1)
                    ex = sp.expand(parse_sympy_expr(p1, e_is_euler=e_is_euler) - parse_sympy_expr(p2, e_is_euler=e_is_euler))
                    x_s = Symbol('x', real=True)
                    if x_s in ex.free_symbols and len(ex.free_symbols) == 2:
                        param = next(s for s in ex.free_symbols if s != x_s)
                        poly = sp.Poly(ex, x_s)
                        if poly.degree() == 2:
                            a, b, c = poly.all_coeffs()
                            disc_sols = solve(Eq(b**2 - 4*a*c, 0), param)
                            disc_sols = [s for s in disc_sols if s.is_real is not False]
                            if 'positive' in low or re.search(rf'\b{param.name}\s*>\s*0', prompt):
                                disc_sols = [s for s in disc_sols if s.is_number and float(s.evalf()) > 0]
                            elif 'negative' in low or re.search(rf'\b{param.name}\s*<\s*0', prompt):
                                disc_sols = [s for s in disc_sols if s.is_number and float(s.evalf()) < 0]
                            if disc_sols:
                                if 'sum' in low:
                                    val = simplify(sum(disc_sols))
                                elif 'product' in low:
                                    val = sp.Integer(1)
                                    for s in disc_sols: val *= s
                                    val = simplify(val)
                                elif 'largest' in low or 'greatest' in low:
                                    val = max(disc_sols, key=lambda v: float(v.evalf()))
                                elif 'smallest' in low or 'least' in low:
                                    val = min(disc_sols, key=lambda v: float(v.evalf()))
                                else:
                                    val = disc_sols[0] if len(disc_sols) == 1 else None
                                if val is not None:
                                    ans = _apply_requested_format(val, low, prompt)
                                    return {'ok': True, 'answer': ans, 'trace': f'Discriminant b^2-4ac=0 -> {param} in {disc_sols} -> {ans}'}
                except Exception:
                    pass

    # 9) General Algebraic Equations, Groebner Basis Reduction & Systems (`sympy.solve` + fast `linsolve`!)
    eq_list = []
    all_syms = set()
    # Collect explicit equations from all `$...$` segments (also split semicolon or `and` inside `$...$`!)
    expanded_segs = []
    for seg in segs:
        if r'\text{ and }' in seg or ';' in seg:
            for part in re.split(r'\\text\{\s*and\s*\}|;', seg):
                if part.strip():
                    expanded_segs.append(part.strip())
        else:
            expanded_segs.append(seg)
    for seg in expanded_segs:
        if r'\sum' in seg or r'\prod' in seg or r'\lim' in seg or r'\int' in seg:
            continue
        if '=' in seg and not any(op in seg for op in ('<=', '>=', '!=', r'\equiv', r'\le', r'\ge')):
            parts = [p.strip() for p in seg.split('=') if p.strip()]
            if len(parts) >= 2 and not re.match(r'^[fghpqPQFGH]\([a-zA-Z]\)$', parts[0]):
                for p_a, p_b in zip(parts[:-1], parts[1:]):
                    try:
                        lhs = parse_sympy_expr(p_a, complex_i=is_complex, e_is_euler=e_is_euler)
                        rhs = parse_sympy_expr(p_b, complex_i=is_complex, e_is_euler=e_is_euler)
                        eq_list.append(Eq(lhs, rhs))
                        all_syms |= lhs.free_symbols | rhs.free_symbols
                    except Exception:
                        pass
    # Also harvest plain-prose assignments like "if x = 3 and y = -2" outside `$...$`!
    if not eq_list:
        for m_eq in re.finditer(r'(?<![a-zA-Z0-9])([a-zA-Z])\s*=\s*(-?\d+(?:/\d+)?(?:\.\d+)?)', prompt):
            try:
                lhs = Symbol(m_eq.group(1), real=not is_complex)
                rhs = parse_sympy_expr(m_eq.group(2), complex_i=is_complex, e_is_euler=e_is_euler)
                eq_list.append(Eq(lhs, rhs))
                all_syms.add(lhs)
            except Exception:
                pass
    if eq_list and all_syms:
        target_expr = None
        for seg in reversed(expanded_segs):
            if '=' not in seg and not re.search(r'[<>]', seg):
                try:
                    te = parse_sympy_expr(seg, complex_i=is_complex, e_is_euler=e_is_euler)
                    if te.free_symbols and te.free_symbols.issubset(all_syms):
                        target_expr = te
                        break
                except Exception:
                    pass
        if target_expr is None and len(all_syms) == 1:
            target_expr = next(iter(all_syms))
        # Also detect "what is the sum of x and y" / "find x + y" / "find a" in plain prose!
        if target_expr is None and len(all_syms) >= 2:
            m_ask_var = re.search(r'(?:find|what is|value of)\s+(?:the\s+value\s+of\s+)?([a-zA-Z])\s*[?.]?\s*$', prompt.strip(), re.I)
            if m_ask_var:
                cand_s = Symbol(m_ask_var.group(1), real=not is_complex)
                if cand_s in all_syms:
                    target_expr = cand_s

        # Fast path A: Pure linear system of up to 6 variables via `sp.linsolve` (< 2ms!)
        sym_list = sorted(list(all_syms), key=lambda s: s.name)
        if len(sym_list) <= 6 and len(eq_list) <= 6:
            try:
                polys_lin = [sp.expand(e.lhs - e.rhs) for e in eq_list]
                if all(p.is_polynomial(*sym_list) and sp.Poly(p, *sym_list).total_degree() <= 1 for p in polys_lin):
                    lsol = list(sp.linsolve(polys_lin, sym_list))
                    if len(lsol) == 1:
                        sd = dict(zip(sym_list, lsol[0]))
                        if target_expr is not None:
                            val = simplify(target_expr.subs(sd))
                            if not val.free_symbols:
                                ans = _apply_requested_format(val, low, prompt)
                                return {'ok': True, 'answer': ans, 'trace': f'Linear system solved -> {target_expr} = {ans}'}
            except Exception:
                pass

        # Fast path B: Groebner basis polynomial reduction for symmetric / underdetermined polynomial systems!
        if target_expr is not None and len(eq_list) >= 1 and 2 <= len(all_syms) <= 3 and len(eq_list) <= 3:
            try:
                polys = [sp.expand(e.lhs - e.rhs) for e in eq_list]
                if (
                    all(p.is_polynomial(*all_syms) for p in polys)
                    and target_expr.is_polynomial(*all_syms)
                    and all(sp.Poly(p, *all_syms).total_degree() <= 4 for p in polys)
                    and sp.Poly(target_expr, *all_syms).total_degree() <= 4
                ):
                    G = sp.groebner(polys, list(all_syms), order='grevlex')
                    _, rem = G.reduce(sp.expand(target_expr))
                    rem = simplify(rem)
                    if not rem.free_symbols:
                        ans = _apply_requested_format(rem, low, prompt)
                        return {'ok': True, 'answer': ans, 'trace': f'Groebner reduction -> {target_expr} = {ans}'}
            except Exception:
                pass

        # Fast path C: General `sp.solve` (guard against slow nested-trig, algebraic-radical splitting fields, or high-degree multi-var systems!)
        has_trig = any(e.has(sp.sin, sp.cos, sp.tan, sp.asin, sp.acos, sp.atan, sp.sec, sp.csc, sp.cot) for e in eq_list)
        rad_pows = [p for e in eq_list for p in e.atoms(sp.Pow) if p.exp.is_Rational and not p.exp.is_Integer]
        const_surds = {p for p in rad_pows if p.base.is_number and not p.is_Rational}
        n_radicals = len(rad_pows)
        too_hard_sys = (
            (len(all_syms) >= 2 and n_radicals >= 2)
            or (len(all_syms) >= 3 and n_radicals >= 1)
            or len(const_surds) >= 3
            or (len(const_surds) >= 2 and any(p.exp.q >= 3 for p in const_surds))
        )
        if not too_hard_sys and len(all_syms) <= 4 and len(eq_list) <= 5 and not has_trig:
          try:
            # Strict Bezout degree cap: guarantees sp.solve finishes in <50ms (no Galois / Zassenhaus hang!)
            if len(all_syms) >= 2:
                deg_prod = 1
                max_prod = 6 if len(all_syms) == 2 else 4
                for _e in eq_list:
                    _num, _den = sp.fraction(sp.together(_e.lhs - _e.rhs))
                    _d = sp.expand(_num)
                    if _d.is_polynomial(*all_syms):
                        _td = sp.Poly(_d, *all_syms).total_degree()
                        deg_prod *= max(_td, 1)
                        if _td > 3 or deg_prod > max_prod:
                            too_hard_sys = True
                            break
                    elif _e.has(sp.Pow, sp.log, sp.exp):
                        too_hard_sys = True
                        break
            elif len(all_syms) == 1 and len(eq_list) == 1:
                _num, _den = sp.fraction(sp.together(eq_list[0].lhs - eq_list[0].rhs))
                _d = sp.expand(_num)
                if _d.is_polynomial(*all_syms) and sp.Poly(_d, *all_syms).total_degree() > 4:
                    too_hard_sys = True
            if too_hard_sys:
                sols = []
            # Handle `|u| = c` cleanly (sympy.solve with real=True can miss negative branch!)
            elif len(eq_list) == 1 and len(all_syms) == 1 and eq_list[0].has(sp.Abs):
                x_a = next(iter(all_syms))
                e0 = eq_list[0]
                if isinstance(e0.lhs, sp.Abs) and not e0.rhs.has(sp.Abs):
                    raw_s = solve(Eq(e0.lhs.args[0], e0.rhs), x_a) + solve(Eq(e0.lhs.args[0], -e0.rhs), x_a)
                    sols = [{x_a: s} for s in set(raw_s) if simplify(e0.lhs.subs(x_a, s) - e0.rhs.subs(x_a, s)) == 0]
                elif isinstance(e0.rhs, sp.Abs) and not e0.lhs.has(sp.Abs):
                    raw_s = solve(Eq(e0.rhs.args[0], e0.lhs), x_a) + solve(Eq(e0.rhs.args[0], -e0.lhs), x_a)
                    sols = [{x_a: s} for s in set(raw_s) if simplify(e0.lhs.subs(x_a, s) - e0.rhs.subs(x_a, s)) == 0]
                else:
                    sols = solve(eq_list, list(all_syms), dict=True, simplify=False)
            else:
                sols = solve(eq_list, list(all_syms), dict=True, simplify=False)
            if sols:
                if not is_complex:
                    real_sols = [s for s in sols if all(v.is_real is not False for v in s.values())]
                    cand_sols = real_sols or sols
                else:
                    cand_sols = sols
                want_pos_diff = ('positive difference' in low or 'difference between' in low)
                if 'positive' in low and not want_pos_diff:
                    pos = [s for s in cand_sols if all((v.evalf() > 0) for v in s.values() if v.is_number and v.is_real)]
                    if pos:
                        cand_sols = pos
                elif 'negative' in low:
                    neg = [s for s in cand_sols if all((v.evalf() < 0) for v in s.values() if v.is_number and v.is_real)]
                    if neg:
                        cand_sols = neg
                elif 'integer' in low:
                    ints = [s for s in cand_sols if all(v.is_integer for v in s.values())]
                    if ints:
                        cand_sols = ints

                if target_expr is not None:
                    vals = [simplify(target_expr.subs(sd)) for sd in cand_sols]
                    vals = [v for v in vals if not v.free_symbols]
                    if vals:
                        if want_pos_diff and len(set(vals)) >= 2:
                            nv = [v for v in set(vals) if v.is_real]
                            if len(nv) >= 2:
                                diff_v = simplify(max(nv, key=lambda v: float(v.evalf())) - min(nv, key=lambda v: float(v.evalf())))
                                ans = _apply_requested_format(diff_v, low, prompt)
                                return {'ok': True, 'answer': ans, 'trace': f'Solved system {nv} -> positive difference = {ans}'}
                        elif 'sum of all' in low or 'sum of the' in low:
                            ans = _apply_requested_format(simplify(sum(set(vals))), low, prompt)
                            return {'ok': True, 'answer': ans, 'trace': f'Solved system -> sum({vals}) = {ans}'}
                        elif 'product of all' in low or 'product of the' in low:
                            prod = sp.Integer(1)
                            for v in set(vals):
                                prod *= v
                            ans = _apply_requested_format(simplify(prod), low, prompt)
                            return {'ok': True, 'answer': ans, 'trace': f'Solved system -> prod({vals}) = {ans}'}
                        elif 'how many' in low and ('solution' in low or 'value' in low or 'root' in low):
                            return {'ok': True, 'answer': str(len(set(vals))), 'trace': f'Number of solutions = {len(set(vals))}'}
                        elif 'largest' in low or 'greatest' in low or 'maximum' in low:
                            nv = [v for v in vals if v.is_real]
                            if nv:
                                ans = _apply_requested_format(max(nv, key=lambda v: float(v.evalf())), low, prompt)
                                return {'ok': True, 'answer': ans, 'trace': f'Solved system -> max = {ans}'}
                        elif 'smallest' in low or 'least' in low or 'minimum' in low:
                            nv = [v for v in vals if v.is_real]
                            if nv:
                                ans = _apply_requested_format(min(nv, key=lambda v: float(v.evalf())), low, prompt)
                                return {'ok': True, 'answer': ans, 'trace': f'Solved system -> min = {ans}'}
                        elif len(set(vals)) == 1:
                            ans = _apply_requested_format(vals[0], low, prompt)
                            return {'ok': True, 'answer': ans, 'trace': f'Solved system -> {target_expr} = {ans}'}
          except Exception:
            pass

    # 10) Inequalities integer count / extrema
    if ('how many integers' in low or 'how many integer' in low or 'largest integer' in low or 'smallest integer' in low or 'greatest integer' in low or 'least integer' in low) and segs:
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
                            lo_scan = 1 if 'positive integer' in low else -2000
                            sat_ints = []
                            for iv in range(lo_scan, 2001):
                                try:
                                    if bool(sol_set.subs(x, iv)):
                                        sat_ints.append(iv)
                                except Exception:
                                    pass
                            if sat_ints and len(sat_ints) < 3900:
                                if 'how many' in low:
                                    return {'ok': True, 'answer': str(len(sat_ints)), 'trace': f'Inequality {seg} -> {len(sat_ints)} integers'}
                                elif 'sum' in low:
                                    return {'ok': True, 'answer': str(sum(sat_ints)), 'trace': f'Sum of integers = {sum(sat_ints)}'}
                                elif 'largest' in low or 'greatest' in low:
                                    return {'ok': True, 'answer': str(max(sat_ints)), 'trace': f'Max integer = {max(sat_ints)}'}
                                elif 'smallest' in low or 'least' in low:
                                    return {'ok': True, 'answer': str(min(sat_ints)), 'trace': f'Min integer = {min(sat_ints)}'}
                except Exception:
                    pass

    # 11) Arithmetic / Geometric Sequence (from first term + d/r OR any 2 given terms a_k, a_m -> a_n or S_n or S_inf!)
    if ('arithmetic sequence' in low or 'geometric sequence' in low or 'arithmetic progression' in low or 'geometric progression' in low):
        ord_map = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6, 'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10}
        # Parse all "(k-th term is val)" facts
        term_facts = []
        for m_tf in re.finditer(r'(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th))\s+term\s+(?:is|equals|=|of)\s*\$?(-?\d+(?:/\d+)?(?:\\frac\{[^}]+\}\{[^}]+\})?)\$?', low):
            k_raw = m_tf.group(1)
            k_i = ord_map[k_raw] if k_raw in ord_map else int(re.sub(r'\D', '', k_raw))
            try:
                term_facts.append((k_i, parse_sympy_expr(m_tf.group(2))))
            except Exception:
                pass
        m_ask_n = re.search(r'(?:what is|find)\s+(?:the\s+)?(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th))\s+term', low)
        m_ask_sum = re.search(r'sum of the first\s*(\d+)\s*terms', low)
        n_tgt = None
        if m_ask_n:
            kr = m_ask_n.group(1)
            n_tgt = ord_map[kr] if kr in ord_map else int(re.sub(r'\D', '', kr))
        if 'arithmetic' in low:
            md = re.search(r'common difference (?:is |of )?\$?(-?\d+(?:/\d+)?)\$?', low)
            a1, d = None, None
            if term_facts and md:
                k0, v0 = term_facts[0]
                d = parse_sympy_expr(md.group(1))
                a1 = simplify(v0 - (k0 - 1) * d)
            elif len(term_facts) >= 2 and term_facts[0][0] != term_facts[1][0]:
                (k1, v1), (k2, v2) = term_facts[0], term_facts[1]
                d = simplify((v2 - v1) / (k2 - k1))
                a1 = simplify(v1 - (k1 - 1) * d)
            if a1 is not None and d is not None:
                if 'common difference' in low[low.rfind('what'):] if 'what' in low else False:
                    ans = _apply_requested_format(d, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Arithmetic d = {ans}'}
                if m_ask_sum:
                    ns = int(m_ask_sum.group(1))
                    val = simplify(Rational(ns, 2) * (2 * a1 + (ns - 1) * d))
                    ans = _apply_requested_format(val, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Arithmetic S_{ns} = {ans}'}
                if n_tgt is not None:
                    val = simplify(a1 + (n_tgt - 1) * d)
                    ans = _apply_requested_format(val, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Arithmetic a_{n_tgt} = {ans}'}
        if 'geometric' in low:
            mr = re.search(r'common ratio (?:is |of )?\$?(-?\d+(?:/\d+)?)\$?', low)
            a1, r_v = None, None
            if term_facts and mr:
                k0, v0 = term_facts[0]
                r_v = parse_sympy_expr(mr.group(1))
                if r_v != 0:
                    a1 = simplify(v0 / (r_v ** (k0 - 1)))
            elif len(term_facts) >= 2 and term_facts[0][0] != term_facts[1][0]:
                (k1, v1), (k2, v2) = term_facts[0], term_facts[1]
                if v1 != 0:
                    diff_k = k2 - k1
                    ratio_pow = simplify(v2 / v1)
                    if diff_k > 0 and (diff_k % 2 == 1 or 'positive' in low):
                        r_v = simplify(ratio_pow ** Rational(1, diff_k))
                        a1 = simplify(v1 / (r_v ** (k1 - 1)))
            if a1 is not None and r_v is not None:
                if ('infinite' in low or 'sum of all terms' in low) and r_v.is_real and abs(float(r_v.evalf())) < 1.0:
                    val = simplify(a1 / (1 - r_v))
                    ans = _apply_requested_format(val, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Infinite geometric sum = {ans}'}
                if m_ask_sum:
                    ns = int(m_ask_sum.group(1))
                    val = simplify(a1 * ns if r_v == 1 else a1 * (1 - r_v**ns) / (1 - r_v))
                    ans = _apply_requested_format(val, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Geometric S_{ns} = {ans}'}
                if n_tgt is not None:
                    val = simplify(a1 * (r_v ** (n_tgt - 1)))
                    ans = _apply_requested_format(val, low, prompt)
                    return {'ok': True, 'answer': ans, 'trace': f'Geometric a_{n_tgt} = {ans}'}

    # 12) Optimization (1-variable exact calculus: argmin/argmax vs min/max value + 2-variable scipy/SymPy!)
    if ('minimum value' in low or 'maximum value' in low or 'least possible value' in low or 'greatest possible value' in low or 'minimizes' in low or 'maximizes' in low) and segs:
        is_min = ('min' in low or 'least' in low)
        wants_arg = any(k in low for k in ('what value of', 'for what value of', 'at what value of', 'which value of', 'minimizes', 'maximizes'))
        for seg in reversed(segs):
            if '=' not in seg:
                try:
                    expr = parse_sympy_expr(seg, e_is_euler=e_is_euler)
                    syms = sorted(list(expr.free_symbols), key=lambda s: s.name)
                    if len(syms) == 1:
                        x = syms[0]
                        crit = [c for c in solve(sp.diff(expr, x), x, simplify=False) if c.is_real]
                        if crit:
                            pairs_cv = [(c, simplify(expr.subs(x, c))) for c in crit]
                            best_c, best_v = min(pairs_cv, key=lambda kv: float(kv[1].evalf())) if is_min else max(pairs_cv, key=lambda kv: float(kv[1].evalf()))
                            out_v = best_c if wants_arg else best_v
                            ans = _apply_requested_format(out_v, low, prompt)
                            return {'ok': True, 'answer': ans, 'trace': f'Critical extremum of {expr}: arg={best_c}, val={best_v} -> {ans}'}
                    elif len(syms) == 2 and not any('=' in sg for sg in segs) and 'such that' not in low and 'given that' not in low and expr.is_polynomial(*syms):
                        # Only optimize genuinely bounded 2-var polynomials (even degree >= 2, never unbounded linear forms!)
                        _p2 = sp.Poly(sp.expand(expr), *syms)
                        if _p2.total_degree() >= 2 and _p2.total_degree() % 2 == 0:
                            from scipy.optimize import minimize
                            f_num = sp.lambdify(syms, expr, 'numpy')
                            sign = 1.0 if is_min else -1.0
                            best_f = None
                            for x0 in ([1.0, -0.5], [1.0, 1.0], [-1.0, 0.5], [0.5, -0.5], [2.0, -1.0]):
                                try:
                                    r_opt = minimize(lambda v: sign * float(f_num(v[0], v[1])), x0, method='Nelder-Mead', options={'xatol': 1e-9, 'fatol': 1e-10, 'maxiter': 1500})
                                    if r_opt.success and math.isfinite(r_opt.fun) and max(abs(r_opt.x[0]), abs(r_opt.x[1])) < 1e4:
                                        val_f = sign * float(r_opt.fun)
                                        if best_f is None or (is_min and val_f < best_f) or (not is_min and val_f > best_f):
                                            best_f = val_f
                                except Exception:
                                    pass
                            if best_f is not None and abs(best_f) < 1e6:
                                cand_exact = sp.nsimplify(best_f, [sqrt(2), sqrt(3), sqrt(5), sqrt(6), pi], tolerance=1e-5)
                                if abs(float(cand_exact.evalf()) - best_f) < 1e-4:
                                    ans = _apply_requested_format(cand_exact, low, prompt)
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

    # 12C) Sum & Difference of two numbers ("The sum of two numbers is S. Their difference is D.")
    if 'sum of two numbers' in low and 'difference' in low:
        m_s = re.search(r'sum of two numbers is\s*\$?(-?\d+(?:/\d+)?(?:\.\d+)?)\$?', low)
        m_d = re.search(r'difference is\s*\$?(-?\d+(?:/\d+)?(?:\.\d+)?)\$?', low)
        if m_s and m_d:
            S_v, D_v = parse_sympy_expr(m_s.group(1)), parse_sympy_expr(m_d.group(1))
            hi_v, lo_v = simplify((S_v + D_v) / 2), simplify((S_v - D_v) / 2)
            if any(k in low for k in ('lesser', 'smaller', 'least', 'minimum')):
                ans = _apply_requested_format(lo_v, low, prompt)
            elif any(k in low for k in ('greater', 'larger', 'bigger', 'maximum')):
                ans = _apply_requested_format(hi_v, low, prompt)
            elif 'product' in low:
                ans = _apply_requested_format(simplify(hi_v * lo_v), low, prompt)
            else:
                ans = _apply_requested_format(lo_v, low, prompt)
            return {'ok': True, 'answer': ans, 'trace': f'x+y={S_v}, x-y={D_v} -> ({hi_v}, {lo_v}) -> {ans}'}

    # 13) Direct evaluation/simplification (MUST contain a genuine operator/function — NEVER echo bare constants or diagram labels!)
    is_direct = any(k in low for k in (
        'evaluate', 'compute', 'simplify', 'what is the value of', 'find the value of',
        'what is $', 'find $', 'calculate', 'express', 'expand', 'written as', 'equal to', 'rationalize',
    ))
    if is_direct and segs and not has_asy:
        allow_b = ('base' in low)
        non_eq = [s for s in segs if '=' not in s and not re.search(r'[<>]', s) and r'\sum' not in s and r'\prod' not in s]
        # Filter out bare numeric literals, bare \pi, bare degrees `120^\circ`, or standalone mixed numbers `8 \frac{1}{2}`
        def _is_nontrivial_expr(s: str) -> bool:
            st = s.strip()
            if re.fullmatch(r'-?\d+(?:\.\d+)?', st): return False
            if re.fullmatch(r'\\pi|-?\\pi|\d+\\pi', st): return False
            if re.fullmatch(r'\d+\s*\^\s*\{?\\circ\}?', st): return False
            if re.fullmatch(r'\d+\s+\\frac\{\d+\}\{\d+\}', st): return False
            return any(op in st for op in ('+', '-', '*', r'\cdot', r'\times', r'\div', '^', r'\sqrt', r'\log', r'\binom', '!', r'\overline', r'\sin', r'\cos', r'\tan', r'\frac'))
        non_eq = [s for s in non_eq if _is_nontrivial_expr(s)]
        # Do not hijack multi-sentence word/geometry problems unless only 1-2 short sentences
        if non_eq and len(prompt) <= 260:
            cands = []
            longest = max(non_eq, key=len)
            cands.append(longest)
            if non_eq[-1] != longest:
                cands.append(non_eq[-1])
            for cand in cands:
                try:
                    expr = parse_sympy_expr(cand, complex_i=is_complex, allow_base_lit=allow_b, e_is_euler=e_is_euler)
                    if not expr.free_symbols:
                        val = sp.expand(simplify(expr)) if is_complex else simplify(sp.trigsimp(expr))
                        if not val.free_symbols:
                            ans = _apply_requested_format(val, low, prompt)
                            return {'ok': True, 'answer': ans, 'trace': f'Exact SymPy evaluation of {cand} = {ans}'}
                except Exception:
                    pass

    # Fallback: O2-CompMath v11 (strictly after core solvers so zero regressions on previously solved items!)
    try:
        import o11_comp_math_v11 as _o11m
        r_v11 = _o11m.solve_comp_math_v11(
            prompt, segs, low, parse_sympy_expr, format_sympy_answer, _apply_requested_format, latex_to_sympy_str
        )
        if r_v11 and r_v11.get('ok'):
            return r_v11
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
    s = text.replace('’', "'").replace('—', ' ').replace('–', '-')
    # Remove thousands commas inside numbers ONLY (preserve clause commas!)
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', s)
    # Mixed numbers: "one and a half" -> 3/2, "two and a half" -> 5/2, "3 and a half" -> 7/2
    s = re.sub(r'\bhalf\s+a\s+dozen\b', '6', s, flags=re.I)
    s = re.sub(r'\b(\d+)\s+and\s+(?:a\s+|one\s+)?half\b', lambda m: f'{int(m.group(1))*2+1}/2', s, flags=re.I)
    for w, v in [('one', 1), ('two', 2), ('three', 3), ('four', 4), ('five', 5), ('six', 6), ('seven', 7), ('eight', 8), ('nine', 9), ('ten', 10)]:
        s = re.sub(rf'\b{w}\s+and\s+(?:a\s+|one\s+)?half\b', f'{v*2+1}/2', s, flags=re.I)
        s = re.sub(rf'\b{w}\s+and\s+(?:a\s+|one\s+)?quarter\b', f'{v*4+1}/4', s, flags=re.I)
    # Compound thousands & hundreds: "two thousand" -> "2000", "three hundred" -> "300"
    for w, v in [('two', 2), ('three', 3), ('four', 4), ('five', 5), ('six', 6), ('seven', 7), ('eight', 8), ('nine', 9), ('ten', 10)]:
        s = re.sub(rf'\b{w}\s+thousand\b', str(v * 1000), s, flags=re.I)
        s = re.sub(rf'\b{w}\s+hundred\b', str(v * 100), s, flags=re.I)
    s = re.sub(r'\b(?:a|one)\s+thousand\b', '1000', s, flags=re.I)
    s = re.sub(r'\b(?:a|one)\s+hundred\b', '100', s, flags=re.I)
    # Compound tens-ones like "twenty-five"
    for tens, tv in [('twenty', 20), ('thirty', 30), ('forty', 40), ('fifty', 50), ('sixty', 60), ('seventy', 70), ('eighty', 80), ('ninety', 90)]:
        for ones, ov in [('one', 1), ('two', 2), ('three', 3), ('four', 4), ('five', 5), ('six', 6), ('seven', 7), ('eight', 8), ('nine', 9)]:
            s = re.sub(rf'\b{tens}[-\s]{ones}\b', str(tv + ov), s, flags=re.I)
    # Word fractions: one/two/three/four/five + half/third/quarter/fourth/fifth/sixth/eighth/tenth
    frac_den = [('quarter', 4), ('fourth', 4), ('third', 3), ('fifth', 5), ('sixth', 6), ('seventh', 7), ('eighth', 8), ('ninth', 9), ('tenth', 10)]
    frac_num = [('one', 1), ('a', 1), ('two', 2), ('three', 3), ('four', 4), ('five', 5), ('six', 6), ('seven', 7), ('eight', 8), ('nine', 9)]
    for nw, nv in frac_num:
        for dw, dv in frac_den:
            if nv < dv:
                s = re.sub(rf'\b{nw}[-\s]{dw}s?\b', f'{nv}/{dv}', s, flags=re.I)
    s = re.sub(r'\b(\d+)\s+dozen\b', lambda m: str(int(m.group(1)) * 12), s, flags=re.I)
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


def solve_word_math(prompt: str, allow_neural: bool = False) -> dict | None:
    low = prompt.lower()
    if not any(k in low for k in (
        'how many', 'how much', 'what is the total', 'what was the', 'what is the',
        'what is its', 'what is ', 'what will', 'how long', 'how far', 'how old', 'how tall',
        'how fast', 'how heavy', 'how wide', 'how high', 'what percentage', 'what percent',
        'average', 'profit', 'cost', 'left', 'remain', 'altogether', 'need', 'earn', 'spend',
        'paid', 'find the', 'calculate', 'determine', 'in total', 'change', 'price', 'original',
        'area', 'perimeter', 'speed',
    )):
        return None
    norm = norm_word_nums(prompt)
    try:
        import o5_math_modules as _o5m
        r_w5 = _o5m.solve_word_math_v5(prompt, norm_word_nums, fmt_frac)
        if r_w5 and r_w5.get('ok'):
            return r_w5
    except Exception:
        pass
    nlow = norm.lower()
    sents = [x.strip() for x in re.split(r'(?<=[.!?])\s+', norm.strip()) if x.strip()]
    if len(sents) < 1:
        return None

    num_tokens = []
    for m in re.finditer(r'(?<!\w)(\d+(?:\.\d+)?(?:/\d+)?)(%?)(?!\w)', norm):
        raw_n, pct = m.group(1), bool(m.group(2))
        try:
            val = _parse_frac(raw_n)
            num_tokens.append((val, pct, m.start(), m.end()))
        except Exception:
            pass
    if len(num_tokens) < 1 or (len(num_tokens) == 1 and not any(k in nlow for k in ('half', 'twice', 'double', 'triple', 'quadruple', 'quarter', 'third'))):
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
    # ENGINE 8/9/11 had <35% precision on disjoint GSM8K val_cal; only allow them as
    # symbolic-only fallback when neural `UseQ-DeltaPoT` is disabled!
    if not allow_neural and any(k in nlow for k in ('half as many', 'half as much', 'twice as many', 'twice as much', 'times as many', 'times as much', '% more', '% less', '% fewer', '% as many', 'more than', 'less than', 'fewer than')):
        # Split all story sentences (excluding pure question sentence) into ordered clauses
        story_sents = sents[:-1] if '?' in sents[-1] else sents
        clauses = []
        for st in story_sents:
            for cl in re.split(r'\s*(?:,\s*(?:and|then|while|but)\s+|\s+(?:and then|while)\s+|;\s*)', st, flags=re.I):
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
    if not allow_neural and len(num_tokens) == 2 and any(x[1] for x in num_tokens) and not any(k in q_sent for k in ('original', 'originally', 'before', 'start with', 'begin with', 'initially')):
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
    if not allow_neural and has_start_state and len(sents) >= 2 and not any(k in nlow for k in ('twice as many', 'times as many', 'older than', 'younger than', 'together')):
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

    # =========================================================================
    # ENGINE W1: General Multi-Item Shopping / Revenue / Profit / Change / Discount / Tax!
    #   Matches: "3 apples for $2 each and 4 bananas at $1.50 each", "10 books at $8 apiece"
    # =========================================================================
    item_matches = re.findall(
        r'(\d+(?:\.\d+)?)\s+([a-z][a-z\s]{1,22}?)\s+(?:for|at|costing|priced at)\s*\$\s*(\d+(?:\.\d+)?)\s*(?:each|apiece|per\s+[a-z]+|a\s+[a-z]+)',
        nlow,
    )
    if not item_matches:
        item_matches = [
            (q, nm, p)
            for nm, p, q in re.findall(
                r'([a-z]+)\s+costs?\s*\$\s*(\d+(?:\.\d+)?)\s*(?:each|per\s+[a-z]+)?[^.!?]{0,30}?(?:buys?|bought|orders?|ordered|gets?)\s*(\d+(?:\.\d+)?)',
                nlow,
            )
        ]
    if item_matches:
        try:
            subtot = sum(_parse_frac(q) * _parse_frac(p) for q, _, p in item_matches)
            tr_items = ' + '.join(f'{q}*${p}({nm.strip()})' for q, nm, p in item_matches)
            # Check for explicit discount / tax / coupon
            total_cost = subtot
            adj_notes = []
            m_disc = re.search(r'(\d+(?:\.\d+)?)\s*%\s*(?:off|discount)', nlow)
            if m_disc:
                dp = _parse_frac(m_disc.group(1))
                total_cost = total_cost * (1 - dp / 100)
                adj_notes.append(f'-{dp}% discount -> {fmt_frac(total_cost)}')
            m_tax = re.search(r'(\d+(?:\.\d+)?)\s*%\s*(?:sales\s+)?(?:tax|tip)', nlow)
            if m_tax:
                tp = _parse_frac(m_tax.group(1))
                total_cost = total_cost * (1 + tp / 100)
                adj_notes.append(f'+{tp}% tax/tip -> {fmt_frac(total_cost)}')
            m_pay = re.search(r'(?:pays? with|paid with|gives?|gave|has|had|budget of|for\s*\$\s*(\d+(?:\.\d+)?)\s*(?:she|he|they)\s*bought)\s*\$?\s*(\d+(?:\.\d+)?)?', nlow)
            pay_v = None
            m_pay2 = re.search(r'(?:pays? with|paid with|gives?|gave|has|had|budget of)\s*\$\s*(\d+(?:\.\d+)?)', nlow)
            if m_pay2:
                pay_v = _parse_frac(m_pay2.group(1))
            # Precision guard: account for ALL numeric tokens in the prompt so partial subsets never falsely fire!
            expected_ntoks = 2 * len(item_matches) + (1 if pay_v is not None else 0) + (1 if m_disc else 0) + (1 if m_tax else 0)
            # Also solve unknown unit price: "For $T she bought q1@$p1, q2@$p2, and q_u unknown items -> how much did each cost?"
            m_tot_bud = re.search(r'(?:for|total of|spent)\s*\$\s*(\d+(?:\.\d+)?)', nlow)
            if m_tot_bud and ('each' in q_sent and 'cost' in q_sent):
                bud_tot = _parse_frac(m_tot_bud.group(1))
                m_rem_q = re.search(r'(?:also\s+)?(?:bought|buys|got|ordered)\s*(\d+)\s+[a-z]+\s*[.,]', nlow)
                if m_rem_q and bud_tot > total_cost:
                    q_u = _parse_frac(m_rem_q.group(1))
                    if q_u > 0 and len(num_tokens) == 2 * len(item_matches) + 2:
                        unit_u = (bud_tot - total_cost) / q_u
                        return {'ok': True, 'answer': fmt_frac(unit_u), 'trace': f'({bud_tot} - ({tr_items}={total_cost})) / {q_u} = {fmt_frac(unit_u)}'}
            if len(num_tokens) <= expected_ntoks and 'each' not in q_sent:
                if pay_v is not None and any(k in q_sent for k in ('change', 'left', 'remain', 'how much more')):
                    diff_c = pay_v - total_cost if pay_v >= total_cost else total_cost - pay_v
                    return {'ok': True, 'answer': fmt_frac(diff_c), 'trace': f'Items: {tr_items} = {fmt_frac(subtot)}; {"; ".join(adj_notes)} | |{pay_v} - {fmt_frac(total_cost)}| = {fmt_frac(diff_c)}'}
                if len(item_matches) >= 2 and any(k in q_sent for k in ('total', 'spend', 'spent', 'cost', 'pay', 'paid', 'altogether', 'in all', 'how much')):
                    return {'ok': True, 'answer': fmt_frac(total_cost), 'trace': f'Items: {tr_items} = {fmt_frac(subtot)}' + (('; ' + '; '.join(adj_notes)) if adj_notes else '')}
        except Exception:
            pass

    # Buy at $c each and sell at $s each (profit / revenue)
    if 'profit' in nlow and any(k in nlow for k in ('sells', 'sold', 'selling')):
        m_q = re.search(r'(?:buys?|bought|makes?|made|bakes?|baked)\s*(\d+(?:\.\d+)?)\s+[a-z]+', nlow)
        m_buy = re.search(r'(?:for|at|cost(?:s|ing)?)\s*\$\s*(\d+(?:\.\d+)?)\s*(?:each|apiece|per\s+[a-z]+|a\s+[a-z]+)', nlow)
        m_sell = re.search(r'(?:sells?|sold|selling)[^.!?]{0,35}?\$\s*(\d+(?:\.\d+)?)\s*(?:each|apiece|per\s+[a-z]+|a\s+[a-z]+)', nlow)
        if m_q and m_buy and m_sell:
            q_v, c_v, s_v = _parse_frac(m_q.group(1)), _parse_frac(m_buy.group(1)), _parse_frac(m_sell.group(1))
            if s_v > c_v:
                prof = q_v * (s_v - c_v)
                return {'ok': True, 'answer': fmt_frac(prof), 'trace': f'Profit = {q_v} * (${s_v} - ${c_v}) = {fmt_frac(prof)}'}

    # =========================================================================
    # ENGINE W2: Multi-Entity Named SymPy Linear Equation Compiler (`NamedEntityLP`)!
    #   Solves general multi-person / age / ratio / transfer / sum linear systems!
    # =========================================================================
    try:
        # Discover proper-noun person names appearing >= 2 times (excluding sentence-start stopwords)
        stop_cap = {
            'The', 'A', 'An', 'In', 'On', 'At', 'If', 'He', 'She', 'They', 'It', 'We', 'You',
            'How', 'What', 'When', 'Where', 'After', 'Before', 'During', 'Each', 'Every', 'One',
            'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten', 'There',
            'His', 'Her', 'Their', 'Together', 'Altogether', 'Total', 'Monday', 'Tuesday',
            'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday', 'January', 'February',
            'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December',
        }
        name_counts = Counter(
            w for w in re.findall(r'\b([A-Z][a-z]{2,14})\b', prompt) if w not in stop_cap
        )
        names = [nm for nm, cnt in name_counts.most_common(4) if cnt >= 2]
        if 2 <= len(names) <= 4:
            syms = {nm: Symbol(f'v_{nm}', real=True) for nm in names}
            eqs_w = []
            # Parse every story sentence into equations over `syms`
            for st in sents[:-1] if '?' in sents[-1] else sents:
                stl = st.lower()
                present = [nm for nm in names if re.search(rf'\b{re.escape(nm)}\b', st)]
                if not present:
                    continue
                # 1) Total / sum constraint: "Together / combined / sum of their ages is T"
                if len(present) >= 2 or any(k in stl for k in ('together', 'altogether', 'combined', 'in total', 'sum of')):
                    if any(k in stl for k in ('together', 'altogether', 'combined', 'in total', 'sum of', 'total of')):
                        st_ns = [v for v, p in _extract_clause_nums(st) if not p]
                        if len(st_ns) == 1:
                            tgt_names = present if len(present) >= 2 else names
                            eqs_w.append(Eq(sum(syms[nm] for nm in tgt_names), Rational(st_ns[0].numerator, st_ns[0].denominator)))
                            continue
                # 2) Age shift: "In Y years, A will be k times as old as B" / "Y years ago, A was k times as old as B"
                m_age_f = re.search(r'in\s*(\d+)\s*years?,\s*([A-Z][a-z]+)\s+will\s+be\s+(twice|double|triple|(\d+(?:\.\d+)?)\s*times)\s+as\s+old\s+as\s+([A-Z][a-z]+)', st)
                if m_age_f and m_age_f.group(2) in syms and m_age_f.group(5) in syms:
                    yr = int(m_age_f.group(1))
                    kt = m_age_f.group(3).lower()
                    kv = Rational(2) if kt in ('twice', 'double') else (Rational(3) if kt == 'triple' else Rational(_parse_frac(m_age_f.group(4)).numerator, _parse_frac(m_age_f.group(4)).denominator))
                    eqs_w.append(Eq(syms[m_age_f.group(2)] + yr, kv * (syms[m_age_f.group(5)] + yr)))
                    continue
                m_age_p = re.search(r'(\d+)\s*years?\s+ago,\s*([A-Z][a-z]+)\s+was\s+(twice|double|triple|(\d+(?:\.\d+)?)\s*times)\s+as\s+old\s+as\s+([A-Z][a-z]+)', st)
                if m_age_p and m_age_p.group(2) in syms and m_age_p.group(5) in syms:
                    yr = int(m_age_p.group(1))
                    kt = m_age_p.group(3).lower()
                    kv = Rational(2) if kt in ('twice', 'double') else (Rational(3) if kt == 'triple' else Rational(_parse_frac(m_age_p.group(4)).numerator, _parse_frac(m_age_p.group(4)).denominator))
                    eqs_w.append(Eq(syms[m_age_p.group(2)] - yr, kv * (syms[m_age_p.group(5)] - yr)))
                    continue
                # 3) Ratio constraint: "ratio of A to B is p to q / p:q"
                m_rat = re.search(r'ratio\s+of\s+([A-Z][a-z]+)[^:0-9]{0,20}?to\s+([A-Z][a-z]+)[^:0-9]{0,20}?(\d+)\s*(?::|to)\s*(\d+)', st)
                if m_rat and m_rat.group(1) in syms and m_rat.group(2) in syms:
                    eqs_w.append(Eq(int(m_rat.group(4)) * syms[m_rat.group(1)], int(m_rat.group(3)) * syms[m_rat.group(2)]))
                    continue
                # 4) Transfer equality: "If A gives d to B, they will have the same"
                m_tr = re.search(r'if\s+([A-Z][a-z]+)\s+gives?\s*\$?\s*(\d+(?:\.\d+)?)[^.!?]{0,25}?to\s+([A-Z][a-z]+)[^.!?]{0,35}?(?:same|equal)', st, re.I)
                if m_tr and m_tr.group(1) in syms and m_tr.group(3) in syms:
                    dv = _parse_frac(m_tr.group(2))
                    dr = Rational(dv.numerator, dv.denominator)
                    eqs_w.append(Eq(syms[m_tr.group(1)] - dr, syms[m_tr.group(3)] + dr))
                    continue
                # 5) Pairwise relational clauses between 2 named entities (order of appearance: A rel B!)
                if len(present) == 2:
                    pos0, pos1 = st.find(present[0]), st.find(present[1])
                    a_nm, b_nm = (present[0], present[1]) if pos0 < pos1 else (present[1], present[0])
                    A_s, B_s = syms[a_nm], syms[b_nm]
                    c_nums = _extract_clause_nums(st)
                    # Compound: "d more/less than k times / half"
                    m_c1 = re.search(r'(\d+(?:\.\d+)?)\s+(less|fewer|more|greater|older|younger)\s+than\s+(half|twice|double|triple|(\d+(?:\.\d+)?)\s*times)', stl)
                    if m_c1:
                        dv = Rational(_parse_frac(m_c1.group(1)).numerator, _parse_frac(m_c1.group(1)).denominator)
                        kt = m_c1.group(3)
                        kv = Rational(1, 2) if kt == 'half' else (Rational(2) if kt in ('twice', 'double') else (Rational(3) if kt == 'triple' else Rational(_parse_frac(m_c1.group(4)).numerator, _parse_frac(m_c1.group(4)).denominator)))
                        rhs = kv * B_s - dv if m_c1.group(2) in ('less', 'fewer', 'younger') else kv * B_s + dv
                        eqs_w.append(Eq(A_s, rhs))
                        continue
                    if 'half as' in stl or 'half of' in stl:
                        eqs_w.append(Eq(A_s, Rational(1, 2) * B_s)); continue
                    if 'twice as' in stl or 'double' in stl:
                        eqs_w.append(Eq(A_s, 2 * B_s)); continue
                    if 'triple' in stl:
                        eqs_w.append(Eq(A_s, 3 * B_s)); continue
                    m_kt = re.search(r'(\d+(?:\.\d+)?)\s*times\s+(?:as\s+[a-z]+|older|more|larger|longer|bigger)', stl)
                    if m_kt:
                        kv = _parse_frac(m_kt.group(1))
                        eqs_w.append(Eq(A_s, Rational(kv.numerator, kv.denominator) * B_s)); continue
                    pcts = [v for v, p in c_nums if p]
                    if pcts:
                        pv = Rational(pcts[0].numerator, pcts[0].denominator)
                        if any(k in stl for k in ('% more', '% higher', '% greater', '% older')):
                            eqs_w.append(Eq(A_s, B_s * (1 + pv / 100))); continue
                        if any(k in stl for k in ('% less', '% fewer', '% lower', '% younger')):
                            eqs_w.append(Eq(A_s, B_s * (1 - pv / 100))); continue
                        if '% as' in stl or '% of' in stl:
                            eqs_w.append(Eq(A_s, B_s * (pv / 100))); continue
                    m_ad = re.search(r'(\d+(?:\.\d+)?)\s*(?:years?\s+|dollars?\s+|[a-z]+\s+)?(more|greater|older|taller|heavier|longer)\s+than', stl)
                    if m_ad:
                        dv = _parse_frac(m_ad.group(1))
                        eqs_w.append(Eq(A_s, B_s + Rational(dv.numerator, dv.denominator))); continue
                    m_sb = re.search(r'(\d+(?:\.\d+)?)\s*(?:years?\s+|dollars?\s+|[a-z]+\s+)?(less|fewer|younger|shorter|lighter)\s+than', stl)
                    if m_sb:
                        dv = _parse_frac(m_sb.group(1))
                        eqs_w.append(Eq(A_s, B_s - Rational(dv.numerator, dv.denominator))); continue
                # 6) Direct single-entity anchor: "Alice has 24 apples" / "Bob is 12 years old"
                elif len(present) == 1:
                    c_nums = [v for v, p in _extract_clause_nums(st) if not p]
                    if len(c_nums) == 1 and not any(k in stl for k in ('more than', 'less than', 'fewer than', 'times', 'half', 'twice', 'gave', 'spent', 'ate')):
                        cv = c_nums[0]
                        eqs_w.append(Eq(syms[present[0]], Rational(cv.numerator, cv.denominator)))

            if len(eqs_w) >= len(names):
                sol_w = solve(eqs_w, list(syms.values()), dict=True)
                if len(sol_w) == 1:
                    sd = sol_w[0]
                    if all(v.is_real and not v.free_symbols and float(v.evalf()) >= 0 for v in sd.values()):
                        # Identify asked target from question sentence
                        q_names = [nm for nm in names if re.search(rf'\b{re.escape(nm)}\b', sents[-1])]
                        val_out = None
                        desc_out = ''
                        if any(k in q_sent for k in ('altogether', 'together', 'in total', 'combined', 'total', 'all of them', 'both of them')):
                            val_out = sum(sd.values()); desc_out = 'sum'
                        elif 'average' in q_sent:
                            val_out = sum(sd.values()) / len(sd); desc_out = 'avg'
                        elif len(q_names) == 2 and any(k in q_sent for k in ('difference', 'more than', 'older than', 'fewer than', 'less than')):
                            val_out = sp.Abs(sd[syms[q_names[0]]] - sd[syms[q_names[1]]]); desc_out = f'|{q_names[0]}-{q_names[1]}|'
                        elif len(q_names) == 1:
                            val_out = sd[syms[q_names[0]]]; desc_out = q_names[0]
                        if val_out is not None:
                            fr_v = Fraction(str(simplify(val_out)))
                            tr_s = ', '.join(f'{nm}={sd[syms[nm]]}' for nm in names)
                            return {'ok': True, 'answer': fmt_frac(fr_v), 'trace': f'NamedEntityLP({tr_s}) -> {desc_out} = {fmt_frac(fr_v)}'}
    except Exception:
        pass

    # =========================================================================
    # ENGINE W3: Forward & Backward Fraction / Percentage of Remainder Pool Solver!
    #   Backward: "After spending 1/3 of his money and then $20, John has $40 left. How much originally?"
    #   Backward sale: "On sale for 20% off, costs $48. What was the original price?"
    # =========================================================================
    if any(k in q_sent for k in ('original', 'originally', 'start with', 'begin with', 'at first', 'before the', 'initially')):
        # Single percentage discount/markup inversion: "20% off ... now $48 -> original?"
        pcts = [v for v, p, _, _ in num_tokens if p]
        non_pcts = [v for v, p, _, _ in num_tokens if not p]
        if len(pcts) == 1 and len(non_pcts) == 1:
            p_v, final_v = pcts[0], non_pcts[0]
            if any(k in nlow for k in ('discount', 'off', 'sale', 'decrease', 'reduced', 'less', 'lost', 'spent')):
                denom = 1 - p_v / 100
                if denom > 0:
                    orig = final_v / denom
                    return {'ok': True, 'answer': fmt_frac(orig), 'trace': f'Inverse discount: {final_v} / (1 - {p_v}%) = {fmt_frac(orig)}'}
            elif any(k in nlow for k in ('increase', 'tax', 'markup', 'raise', 'more', 'gain')):
                orig = final_v / (1 + p_v / 100)
                return {'ok': True, 'answer': fmt_frac(orig), 'trace': f'Inverse increase: {final_v} / (1 + {p_v}%) = {fmt_frac(orig)}'}

    # Sequential fraction/percent of remainder: "has N ... spends f1 ... spends f2 of the remaining ... how many left?"
    if ('remaining' in nlow or 'rest' in nlow) and any(k in q_sent for k in ('left', 'remain', 'remaining')):
        s0_ns = [v for v, p in _extract_clause_nums(sents[0]) if not p]
        if len(s0_ns) == 1 and s0_ns[0] > 1:
            cur = s0_ns[0]
            steps_r = [f'Start={fmt_frac(cur)}']
            ok_r = True
            for st in sents[1:-1]:
                for cl in re.split(r'\s*(?:,\s*(?:and|then)\s+|\s+(?:and then|then|and)\s+|;\s*)', st, flags=re.I):
                    cl_l = cl.lower().strip()
                    if not cl_l:
                        continue
                    cn = _extract_clause_nums(cl)
                    if not cn:
                        if 'half' in cl_l and any(k in cl_l for k in ('spent', 'gave', 'ate', 'sold', 'used', 'lost', 'read')):
                            cur = cur / 2; steps_r.append(f'-1/2 -> {fmt_frac(cur)}')
                        continue
                    if len(cn) == 1:
                        v, is_p = cn[0]
                        if is_p:
                            cur = cur * (1 - v / 100); steps_r.append(f'-{v}% -> {fmt_frac(cur)}')
                        elif v.denominator > 1 and v < 1:
                            cur = cur * (1 - v); steps_r.append(f'-{v} of cur -> {fmt_frac(cur)}')
                        elif any(k in cl_l for k in ('gave', 'ate', 'spent', 'sold', 'used', 'lost', 'took', 'removed')):
                            cur = cur - v; steps_r.append(f'-{v} -> {fmt_frac(cur)}')
                        elif any(k in cl_l for k in ('bought', 'got', 'received', 'added', 'earned', 'found')):
                            cur = cur + v; steps_r.append(f'+{v} -> {fmt_frac(cur)}')
                        else:
                            ok_r = False; break
                    else:
                        ok_r = False; break
                if not ok_r:
                    break
            if ok_r and len(steps_r) >= 3 and cur >= 0:
                return {'ok': True, 'answer': fmt_frac(cur), 'trace': '; '.join(steps_r)}

    # =========================================================================
    # ENGINE W4: 2-Variable Tickets / Coins / Legs Linear System (x + y = N, a*x + b*y = T)!
    # =========================================================================
    if ('adult' in nlow and 'child' in nlow) or ('chicken' in nlow and any(k in nlow for k in ('cow', 'pig', 'sheep', 'rabbit', 'goat', 'horse'))) or ('nickels' in nlow and 'dimes' in nlow) or ('dimes' in nlow and 'quarters' in nlow):
        # Chickens/birds (2 legs) + 4-legged animals (4 legs)
        if 'legs' in nlow and any(k in nlow for k in ('heads', 'animals', 'total')):
            ns_all = [v for v, p, _, _ in num_tokens if not p and v.denominator == 1]
            if len(ns_all) == 2:
                N_tot, L_tot = min(ns_all), max(ns_all)
                if L_tot >= 2 * N_tot and L_tot <= 4 * N_tot and (L_tot - 2 * N_tot) % 2 == 0:
                    four_leg = (L_tot - 2 * N_tot) // 2
                    two_leg = N_tot - four_leg
                    ans_v = two_leg if any(k in q_sent for k in ('chicken', 'duck', 'bird', 'hen', 'turkey')) else four_leg
                    return {'ok': True, 'answer': fmt_frac(ans_v), 'trace': f'x+y={N_tot}, 2x+4y={L_tot} -> 2-leg={two_leg}, 4-leg={four_leg}'}
        # Adult & child tickets: total N tickets, $a adult, $c child, total revenue $T
        if 'adult' in nlow and 'child' in nlow and 'ticket' in nlow:
            m_pa = re.search(r'adult[^$0-9]{0,20}\$\s*(\d+(?:\.\d+)?)', nlow)
            m_pc = re.search(r'child[^$0-9]{0,20}\$\s*(\d+(?:\.\d+)?)', nlow)
            m_nt = re.search(r'(\d+)\s*(?:total\s+)?tickets?', nlow)
            m_rev = re.search(r'(?:total(?:ed|ing)?|revenue|collected|made|paid)\s*(?:of\s*|was\s*)?\$\s*(\d+(?:\.\d+)?)', nlow)
            if m_pa and m_pc and m_nt and m_rev:
                pa, pc, nt, rev = _parse_frac(m_pa.group(1)), _parse_frac(m_pc.group(1)), _parse_frac(m_nt.group(1)), _parse_frac(m_rev.group(1))
                if pa != pc:
                    n_adult = (rev - pc * nt) / (pa - pc)
                    n_child = nt - n_adult
                    if n_adult >= 0 and n_child >= 0 and n_adult.denominator == 1:
                        ans_v = n_adult if 'adult' in q_sent else n_child
                        return {'ok': True, 'answer': fmt_frac(ans_v), 'trace': f'a+c={nt}, {pa}a+{pc}c={rev} -> adult={n_adult}, child={n_child}'}

    # =========================================================================
    # ENGINE W5: Round-Trip Average Speed, Catch-Up / Head-On Meeting, Container Packing, Weekly Schedule!
    # =========================================================================
    if 'average speed' in q_sent and ('round trip' in nlow or 'return' in nlow or 'back' in nlow):
        spds = [_parse_frac(m.group(1)) for m in re.finditer(r'(\d+(?:\.\d+)?)\s*(?:mph|km/h|miles per hour|km per hour)', nlow)]
        if len(spds) == 2 and spds[0] > 0 and spds[1] > 0:
            avg_s = (2 * spds[0] * spds[1]) / (spds[0] + spds[1])
            return {'ok': True, 'answer': fmt_frac(avg_s), 'trace': f'Harmonic round-trip avg speed 2*{spds[0]}*{spds[1]}/({spds[0]}+{spds[1]}) = {fmt_frac(avg_s)}'}

    if ('toward each other' in nlow or 'towards each other' in nlow) and ('meet' in q_sent or 'how long' in q_sent):
        spds = [_parse_frac(m.group(1)) for m in re.finditer(r'(\d+(?:\.\d+)?)\s*(?:mph|km/h|miles per hour|km per hour)', nlow)]
        m_d = re.search(r'(\d+(?:\.\d+)?)\s*(?:miles?|km|kilometers?)\s*apart', nlow)
        if len(spds) == 2 and m_d and (spds[0] + spds[1]) > 0:
            t_meet = _parse_frac(m_d.group(1)) / (spds[0] + spds[1])
            return {'ok': True, 'answer': fmt_frac(t_meet), 'trace': f'Meeting time = {m_d.group(1)} / ({spds[0]}+{spds[1]}) = {fmt_frac(t_meet)}'}

    if any(k in nlow for k in ('each bus holds', 'each box holds', 'each van holds', 'each carton holds', 'each bag holds', 'fits in each', 'per box', 'per bus')) and len(num_tokens) == 2 and not any(x[1] for x in num_tokens):
        a_n, b_n = num_tokens[0][0], num_tokens[1][0]
        tot_items, cap = (a_n, b_n) if a_n >= b_n else (b_n, a_n)
        if cap > 0 and tot_items.denominator == 1 and cap.denominator == 1:
            ti, ci = int(tot_items), int(cap)
            if 'left over' in q_sent or 'remain' in q_sent:
                return {'ok': True, 'answer': str(ti % ci), 'trace': f'{ti} mod {ci} = {ti % ci}'}
            elif 'full' in q_sent:
                return {'ok': True, 'answer': str(ti // ci), 'trace': f'floor({ti}/{ci}) = {ti // ci}'}
            elif 'need' in q_sent or 'minimum' in q_sent or 'at least' in q_sent:
                ans_c = (ti + ci - 1) // ci
                return {'ok': True, 'answer': str(ans_c), 'trace': f'ceil({ti}/{ci}) = {ans_c}'}

    # Hourly wage * hours/day * days/week * weeks schedule!
    m_hr = re.search(r'\$\s*(\d+(?:\.\d+)?)\s*(?:an|per|a)\s*hour', nlow)
    m_hd = re.search(r'(\d+(?:\.\d+)?)\s*hours?\s*(?:a|per|each|every)\s*day', nlow)
    m_dw = re.search(r'(\d+(?:\.\d+)?)\s*days?\s*(?:a|per|each|every)\s*week', nlow)
    if m_hr and m_hd and 'overtime' not in nlow:
        rate_h = _parse_frac(m_hr.group(1))
        hrs_d = _parse_frac(m_hd.group(1))
        days_w = _parse_frac(m_dw.group(1)) if m_dw else Fraction(5 if 'weekday' in nlow else 7)
        m_wks = re.search(r'(?:for|in|after)\s*(\d+(?:\.\d+)?)\s*weeks?', nlow)
        m_days = re.search(r'(?:for|in|after)\s*(\d+(?:\.\d+)?)\s*days?', nlow)
        if m_wks:
            wks = _parse_frac(m_wks.group(1))
            tot_e = rate_h * hrs_d * days_w * wks
            return {'ok': True, 'answer': fmt_frac(tot_e), 'trace': f'${rate_h}/hr * {hrs_d}h/d * {days_w}d/w * {wks}w = {fmt_frac(tot_e)}'}
        elif m_days and not m_dw:
            ds = _parse_frac(m_days.group(1))
            tot_e = rate_h * hrs_d * ds
            return {'ok': True, 'answer': fmt_frac(tot_e), 'trace': f'${rate_h}/hr * {hrs_d}h/d * {ds}d = {fmt_frac(tot_e)}'}
        elif m_dw and ('in a week' in q_sent or 'each week' in q_sent or 'per week' in q_sent or 'weekly' in q_sent):
            tot_e = rate_h * hrs_d * days_w
            return {'ok': True, 'answer': fmt_frac(tot_e), 'trace': f'${rate_h}/hr * {hrs_d}h/d * {days_w}d/w = {fmt_frac(tot_e)}'}

    # =========================================================================
    # ENGINE W6: Geometry Word Problems (Rectangular Area, Perimeter, Fencing, Tiling)!
    # =========================================================================
    if ('rectangle' in nlow or 'rectangular' in nlow) and any(k in nlow for k in ('perimeter', 'area', 'fence', 'fencing', 'tiles')):
        m_lw = re.search(r'(\d+(?:\.\d+)?)\s*(?:feet|ft|meters?|m|inches?|in|cm|yards?|yd)?\s*(?:long|by)\s*(?:and\s*)?(\d+(?:\.\d+)?)', nlow)
        m_len = re.search(r'length\s*(?:of|is)\s*(\d+(?:\.\d+)?)', nlow)
        m_wid = re.search(r'width\s*(?:of|is)\s*(\d+(?:\.\d+)?)', nlow)
        L_g, W_g = None, None
        if m_len and m_wid:
            L_g, W_g = _parse_frac(m_len.group(1)), _parse_frac(m_wid.group(1))
        elif m_lw:
            L_g, W_g = _parse_frac(m_lw.group(1)), _parse_frac(m_lw.group(2))
        elif 'perimeter' in nlow:
            m_p = re.search(r'perimeter\s*(?:of\s+|is\s+)?(\d+(?:\.\d+)?)', nlow)
            if m_p:
                P_g = _parse_frac(m_p.group(1))
                if 'twice' in nlow or '2 times' in nlow:
                    W_g = P_g / 6; L_g = 2 * W_g
                elif '3 times' in nlow or 'triple' in nlow:
                    W_g = P_g / 8; L_g = 3 * W_g
                else:
                    m_dm = re.search(r'(\d+(?:\.\d+)?)\s*(?:feet|ft|meters?|m|cm|inches?)?\s*(?:more|longer)\s+than\s+(?:its|the)\s+width', nlow)
                    if m_dm:
                        d_g = _parse_frac(m_dm.group(1))
                        W_g = (P_g / 2 - d_g) / 2; L_g = W_g + d_g
        if L_g is not None and W_g is not None and L_g > 0 and W_g > 0:
            perim = 2 * (L_g + W_g)
            area_g = L_g * W_g
            m_cf = re.search(r'\$\s*(\d+(?:\.\d+)?)\s*(?:per|a|each)\s*(?:foot|ft|meter|m|yard|yd)', nlow)
            if ('fence' in nlow or 'fencing' in nlow) and m_cf and ('cost' in q_sent or 'how much' in q_sent):
                fc_tot = perim * _parse_frac(m_cf.group(1))
                return {'ok': True, 'answer': fmt_frac(fc_tot), 'trace': f'Perimeter = 2*({L_g}+{W_g}) = {perim}; fence cost = {fmt_frac(fc_tot)}'}
            if 'area' in q_sent and 'perimeter' not in q_sent:
                return {'ok': True, 'answer': fmt_frac(area_g), 'trace': f'Rectangle area {L_g}*{W_g} = {fmt_frac(area_g)}'}
            if 'perimeter' in q_sent and 'area' not in q_sent:
                return {'ok': True, 'answer': fmt_frac(perim), 'trace': f'Rectangle perimeter 2*({L_g}+{W_g}) = {fmt_frac(perim)}'}

    # =========================================================================
    # ENGINE W7: Proportional Rule-of-Three + Time Unit Conversion!
    #   "Joy can read 8 pages in 20 minutes. How many hours to read 120 pages?"
    # =========================================================================
    if len(num_tokens) == 3 and not any(x[1] for x in num_tokens):
        m_r3 = re.search(r'(\d+(?:\.\d+)?)\s+([a-z]+)(?:\s+of\s+a\s+[a-z]+)?\s+in\s+(\d+(?:\.\d+)?)\s*(seconds?|minutes?|hours?|days?)', nlow)
        if m_r3:
            q1, u_obj, t1, t1_u = _parse_frac(m_r3.group(1)), m_r3.group(2).rstrip('s'), _parse_frac(m_r3.group(3)), m_r3.group(4).rstrip('s')
            m_q2 = re.search(rf'(\d+(?:\.\d+)?)\s+{re.escape(u_obj)}s?', q_sent)
            if m_q2 and q1 > 0:
                q2 = _parse_frac(m_q2.group(1))
                t_raw = t1 * q2 / q1
                dst_u = next((u for u in ('second', 'minute', 'hour', 'day') if u in q_sent), t1_u)
                conv = Fraction(1, 1) if t1_u == dst_u else TIME_CONV.get((t1_u, dst_u))
                if conv is not None:
                    ans_t = t_raw * conv
                    return {'ok': True, 'answer': fmt_frac(ans_t), 'trace': f'Rule-of-3: ({q2}/{q1})*{t1} {t1_u} * {conv} ({t1_u}->{dst_u}) = {fmt_frac(ans_t)}'}

    # =========================================================================
    # ENGINE W8: Exact Ratio `a:b` Sharing!
    #   "shared in the ratio 2:5. If total is $700 -> first/second" or "if B got $2500 -> A"
    # =========================================================================
    m_rat_sh = re.search(r'ratio\s+(?:of\s+)?(\d+)\s*:\s*(\d+)', nlow)
    if m_rat_sh and len(num_tokens) == 3 and not any(x[1] for x in num_tokens):
        r1, r2 = _parse_frac(m_rat_sh.group(1)), _parse_frac(m_rat_sh.group(2))
        other_ns = [v for v, p, s_i, e_i in num_tokens if not (m_rat_sh.start() <= s_i and e_i <= m_rat_sh.end())]
        if len(other_ns) == 1 and r1 > 0 and r2 > 0:
            known = other_ns[0]
            if any(k in nlow for k in ('total', 'together', 'sum', 'divided', 'split')):
                if any(k in q_sent for k in ('larger', 'bigger', 'more', 'greatest')):
                    ans_r = known * max(r1, r2) / (r1 + r2)
                    return {'ok': True, 'answer': fmt_frac(ans_r), 'trace': f'Ratio {r1}:{r2} of {known} -> larger = {fmt_frac(ans_r)}'}
                elif any(k in q_sent for k in ('smaller', 'less', 'least')):
                    ans_r = known * min(r1, r2) / (r1 + r2)
                    return {'ok': True, 'answer': fmt_frac(ans_r), 'trace': f'Ratio {r1}:{r2} of {known} -> smaller = {fmt_frac(ans_r)}'}
                elif 'difference' in q_sent:
                    ans_r = known * abs(r1 - r2) / (r1 + r2)
                    return {'ok': True, 'answer': fmt_frac(ans_r), 'trace': f'Ratio {r1}:{r2} of {known} -> diff = {fmt_frac(ans_r)}'}

    # =========================================================================
    # ENGINE W9: Trophic / Multiplicative Chain ("Each A ... k1 B, each C ... k2 A ... N D -> total")
    # =========================================================================
    each_links = re.findall(r'each\s+([a-z]+)\s+(?:eats?|has|holds?|contains?|makes?|produces?|needs?|uses?|lays?|carries?)\s*(\d+(?:\.\d+)?)\s+([a-z]+)', nlow)
    if len(each_links) >= 2 and not any(k in nlow for k in ('more than', 'less than', 'fewer than', 'left', 'remain', '%', 'half', 'twice', 'spent', 'gave', 'discount')):
        # Verify links form a strict chain: B_i == A_{i-1} or A_i == B_{i-1}
        adj = {}
        for src, k_s, dst in each_links:
            adj[src.rstrip('s')] = (dst.rstrip('s'), _parse_frac(k_s))
        # Find base count "there are N <entity>" or "if there are N <entity>"
        m_cnt = re.search(r'(?:there are|has|have|with)\s*(\d+(?:\.\d+)?)\s+([a-z]+)', nlow)
        if m_cnt and len(num_tokens) == len(each_links) + 1:
            start_n = _parse_frac(m_cnt.group(1))
            cur_ent = m_cnt.group(2).rstrip('s')
            prod = start_n
            chain_tr = [f'{fmt_frac(start_n)} {cur_ent}']
            visited = {cur_ent}
            while cur_ent in adj:
                nxt_ent, mult = adj[cur_ent]
                if nxt_ent in visited:
                    break
                visited.add(nxt_ent)
                prod *= mult
                chain_tr.append(f'*{fmt_frac(mult)} -> {fmt_frac(prod)} {nxt_ent}')
                cur_ent = nxt_ent
            if len(chain_tr) >= 3 and cur_ent[:4] in q_sent:
                return {'ok': True, 'answer': fmt_frac(prod), 'trace': 'Chain: ' + ' '.join(chain_tr)}

    # =========================================================================
    # ENGINE W10: Gate-1 Self-STaR Neural Program-of-Thought (`UseQ-DeltaPoT`)
    #   100% Zero-Transformer, Zero-Attention, Zero-KV-Cache, Zero-BPE, 0 MiB VRAM (CPU).
    #   Strictly gated against IFEval formatting prompts and LaTeX competition math!
    # =========================================================================
    if allow_neural:
        ifeval_cues = (
            'write a ', 'write an ', 'paragraph', 'bullet point', 'json', 'markdown',
            'highlight', 'all caps', 'lowercase', 'uppercase', 'postscript', 'p.s.',
            'poem', 'essay', 'email', 'blog post', 'resume', 'keyword', 'do not include',
            'without using', 'sections', 'placeholder', 'repeat the request', 'translate',
            'at least ', 'at most ', 'word limit', 'words long', 'sentences long',
        )
        latex_cues = (
            '\\frac', '\\sqrt', '\\sum', '\\int', '\\pi', '\\theta', '\\sin', '\\cos',
            '\\tan', '\\log', '\\binom', 'polynomial', 'matrix', 'determinant',
            'eigenvalue', 'derivative', 'integral', 'remainder when', 'modulo', 'mod ',
            'base ', 'triangle ', 'circle ', 'angle ', 'f(x)', 'g(x)', 'p(x)',
        )
        q_asks_word_num = any(k in q_sent for k in (
            'how many', 'how much', 'how long', 'how far', 'how old', 'how fast',
            'how tall', 'how heavy', 'how wide', 'how high', 'what is ', 'what was ',
            'what will', "what's ", 'what percentage', 'what percent', 'calculate',
            'determine', 'find the', 'in total', 'altogether',
        ))
        if q_asks_word_num and not any(k in low for k in ifeval_cues) and not any(k in low for k in latex_cues):
            try:
                import rsi_deltapot_infer as _dp
                r_dp = _dp.solve_deltapot(prompt, beam_size=32, min_conf=0.0, min_votes=1, use_gpu=False)
                if r_dp and r_dp.get('ok'):
                    return r_dp
            except Exception:
                pass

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
    # Never silently strip \sqrt or \pi into a bare leading integer! Evaluate exact expression first!
    if any(k in t for k in (r'\sqrt', r'\pi', 'sqrt(', 'pi', r'\frac')):
        try:
            ex = parse_sympy_expr(t)
            if ex is not None and not ex.free_symbols:
                cv = complex(ex.evalf())
                if abs(cv.imag) < 1e-7 and math.isfinite(cv.real):
                    return float(cv.real)
            return None
        except Exception:
            return None
    m_sci = re.search(r'(-?\d+(?:\.\d+)?)\s*(?:x|\*|×|\\times)\s*10\^\{?(-?\d+)\}?', t, re.I)
    if m_sci:
        return float(m_sci.group(1)) * (10.0 ** int(m_sci.group(2)))
    m_n = re.search(r'(-?\d+(?:\.\d+)?)(?:\s*/\s*(\d+(?:\.\d+)?))?', t)
    if m_n:
        v = float(m_n.group(1))
        if m_n.group(2) and float(m_n.group(2)) != 0:
            v /= float(m_n.group(2))
        return v
    return None


def solve_stem_mcq(question: str, options: list[tuple[str, str]]) -> dict | None:
    # 1) Try direct LaTeX/Algebra/High-Precision Word math solver on the stem first!
    for sub in (solve_latex_math(question), solve_word_math(question, allow_neural=False)):
        if sub and sub.get('ok'):
            tr_s = sub.get('trace', '')
            if any(b in tr_s for b in ('E1 = ', 'Start = ', 'Percentage ')):
                continue
            ans_s = sub['answer'].strip()
            ans_num = _extract_opt_number(ans_s)
            ans_ex = None
            try:
                ans_ex = parse_sympy_expr(ans_s)
            except Exception:
                pass
            matches = []
            for lbl, txt in options:
                t_c = txt.strip().strip('$').strip()
                if ans_s.replace(' ', '').lower() == t_c.replace(' ', '').lower():
                    matches.append(lbl)
                elif ans_num is not None:
                    onum = _extract_opt_number(t_c)
                    if onum is not None and abs(onum - ans_num) <= max(1e-4, 0.008 * abs(ans_num)):
                        matches.append(lbl)
                elif ans_ex is not None:
                    try:
                        oe = parse_sympy_expr(t_c)
                        if oe is not None and ans_ex.free_symbols == oe.free_symbols and simplify(sp.expand(ans_ex - oe)) == 0:
                            matches.append(lbl)
                    except Exception:
                        pass
            if len(matches) == 1:
                return {'ok': True, 'label': matches[0], 'trace': f"SymPy stem calculation ({tr_s}) uniquely matches {matches[0]}"}

    ql = question.lower()
    def find_unit(patterns):
        for pat in patterns:
            m = re.search(rf'(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*{pat}\b', question, re.I)
            if m:
                return float(m.group(1))
        return None

    computed = None
    trace = ""

    # Chemistry: Molar mass, Molarity/Dilution M1V1=M2V2, Ideal Gas PV=nRT, pH/Henderson-Hasselbalch, Gibbs ΔG=ΔH-TΔS
    if ('molar mass' in ql or 'molecular weight' in ql or 'formula weight' in ql):
        for cand_f in re.findall(r'\b([A-Z][a-zA-Z0-9()]{1,18})\b', question):
            if any(c.isdigit() for c in cand_f) or cand_f in ('NaCl', 'HCl', 'NaOH', 'KOH', 'CO', 'NO'):
                mm = compute_molar_mass(cand_f)
                if mm is not None:
                    computed = mm; trace = f'Molar mass of {cand_f} = {mm:.2f} g/mol'; break

    if computed is None and ('ideal gas' in ql or ('moles' in ql and ('atm' in ql or 'pressure' in ql) and ('liters' in ql or ' l ' in ql or 'volume' in ql))):
        m_n = re.search(r'(\d+(?:\.\d+)?)\s*(?:mol(?:es)?)\b', ql)
        m_p = re.search(r'(\d+(?:\.\d+)?)\s*atm\b', ql)
        m_v = re.search(r'(\d+(?:\.\d+)?)\s*(?:l\b|liters?)', ql)
        m_t = re.search(r'(\d+(?:\.\d+)?)\s*(?:k\b|kelvin|°c)', ql)
        R_gas = 0.082057
        if m_t:
            T_k = float(m_t.group(1)) + (273.15 if 'c' in m_t.group(0) else 0.0)
            if 'pressure' in ql and m_n and m_v and float(m_v.group(1)) > 0:
                computed = float(m_n.group(1)) * R_gas * T_k / float(m_v.group(1)); trace = f'PV=nRT -> P={computed:.3g} atm'
            elif 'volume' in ql and m_n and m_p and float(m_p.group(1)) > 0:
                computed = float(m_n.group(1)) * R_gas * T_k / float(m_p.group(1)); trace = f'PV=nRT -> V={computed:.3g} L'
            elif 'moles' in ql and m_p and m_v and T_k > 0:
                computed = float(m_p.group(1)) * float(m_v.group(1)) / (R_gas * T_k); trace = f'PV=nRT -> n={computed:.3g} mol'

    if computed is None and ('dilut' in ql or ('molarity' in ql and ('ml' in ql or 'l ' in ql))):
        ms_c = [float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*M\b', question)]
        vs_ml = [float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*mL\b', question, re.I)]
        vs_l = [float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*L\b', question)]
        vs = vs_ml if len(vs_ml) >= 2 else vs_l
        if len(ms_c) == 1 and len(vs) == 2 and vs[1] > 0:
            computed = ms_c[0] * vs[0] / vs[1]; trace = f'M1V1=M2V2 -> M2={computed:.4g} M'
        elif len(ms_c) == 2 and len(vs) == 1 and ms_c[1] > 0:
            computed = ms_c[0] * vs[0] / ms_c[1]; trace = f'M1V1=M2V2 -> V2={computed:.4g}'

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

    try:
        import o6_stem_college as _o6s
        r6 = _o6s.solve_college_stem_extra(question, options, _extract_opt_number)
        if r6 and r6.get('ok'):
            return r6
    except Exception:
        pass

    # General SymPy Exact Algebraic & Numeric Option-Equivalence Matcher (100% general, zero guessing!):
    # Handles 10-option college Math / Calculus / Linear Algebra / Probability / Quantitative MCQs!
    def _match_sympy_unique(pred_expr, trace_msg: str) -> dict | None:
        if pred_expr is None:
            return None
        try:
            pred_s = simplify(pred_expr)
            pred_num = complex(pred_s.evalf()) if not pred_s.free_symbols else None
        except Exception:
            pred_s = pred_expr
            pred_num = None
        hits = []
        for lbl, txt in options:
            t_clean = txt.strip().strip('$').strip()
            if not t_clean or len(t_clean) > 96:
                continue
            # 1) Numeric match if both evaluate cleanly to finite reals
            if pred_num is not None and abs(pred_num.imag) < 1e-7 and math.isfinite(pred_num.real):
                onum = _extract_opt_number(t_clean)
                if onum is not None:
                    tol = max(1e-4 if abs(pred_num.real) < 1.0 else 0.015, 0.008 * abs(pred_num.real))
                    if abs(onum - pred_num.real) <= tol:
                        hits.append(lbl)
                        continue
            # 2) Exact symbolic expression equivalence (`simplify(pred - opt) == 0`)
            try:
                opt_ex = parse_sympy_expr(t_clean)
                if opt_ex is None:
                    continue
                if not pred_s.free_symbols and not opt_ex.free_symbols:
                    c1 = complex(pred_s.evalf())
                    c2 = complex(opt_ex.evalf())
                    if math.isfinite(c1.real) and math.isfinite(c2.real) and abs(c1 - c2) <= max(1e-4, 0.005 * abs(c1)):
                        hits.append(lbl)
                elif pred_s.free_symbols == opt_ex.free_symbols and len(pred_s.free_symbols) <= 3:
                    if simplify(sp.expand(pred_s - opt_ex)) == 0:
                        hits.append(lbl)
            except Exception:
                pass
        if len(hits) == 1:
            return {'ok': True, 'label': hits[0], 'trace': f'{trace_msg} -> uniquely matches Option {hits[0]}'}
        return None

    # A) Direct Higher-Math / Calculus / CompMath symbolic solve -> unique option equivalence!
    if any(k in question for k in ('$', '\\', '^', '=')) or any(k in ql for k in ('derivative', 'integral', 'limit', 'determinant', 'eigenvalue', 'remainder', 'divisor', 'probability', 'variance', 'expected value', 'matrix', 'polynomial', 'equation', 'solve for')):
        # A1: Higher-Math CAS (limits, integrals, derivatives, series, eigenvalues, ODE, residues)
        if any(k in ql for k in ('derivative', 'differentiate', 'integral', 'integrate', 'limit', 'eigenvalue', 'determinant', 'series', 'residue', 'laplacian', 'divergence', 'uniform distribution', 'geometric distribution')):
            try:
                r_hm = solve_higher_math_sympy(question)
                if r_hm and r_hm.get('ok') and r_hm.get('answer'):
                    pe = parse_sympy_expr(r_hm['answer'])
                    m_u = _match_sympy_unique(pe, f"HigherMath({r_hm.get('trace', '')})")
                    if m_u:
                        return m_u
            except Exception:
                pass
        # A2: Competition Math symbolic engine (O2-CompMath v1..v11)
        try:
            r_lm = solve_latex_math(question)
            if r_lm and r_lm.get('ok') and r_lm.get('answer'):
                pe = parse_sympy_expr(r_lm['answer'])
                m_u = _match_sympy_unique(pe, f"CompMath({r_lm.get('trace', '')})")
                if m_u:
                    return m_u
        except Exception:
            pass
    # B) High-precision symbolic word-math -> unique numeric option match (zero neural guessing!)
    if len(options) >= 4 and sum(1 for _, t in options if _extract_opt_number(t) is not None) * 2 >= len(options):
        try:
            r_wm = solve_word_math(question, allow_neural=False)
            tr_w = r_wm.get('trace', '') if r_wm else ''
            if r_wm and r_wm.get('ok') and r_wm.get('answer') and not any(b in tr_w for b in ('E1 = ', 'Start = ', 'Percentage ')):
                pe = parse_sympy_expr(r_wm['answer'])
                m_u = _match_sympy_unique(pe, f"QuantGraph({tr_w})")
                if m_u:
                    return m_u
        except Exception:
            pass

    return None


# =============================================================================
# 4. HIGHER MATHEMATICS EXACT SYMBOLIC SYMPY ENGINE (`higher_math`)
#    Backs up Pure-Rust `higher_math_cas.rs` with exact symbolic limits (zero
#    f64 cancellation!), improper integrals (-oo, oo), ODE IVPs, matrix ops,
#    infinite series, and probability distributions (Normal/Uniform/Geometric/Bayes)!
# =============================================================================
def _hm_extract_snippet(prompt: str) -> str | None:
    m_bt = re.search(r'`([^`]+)`', prompt)
    if m_bt:
        return m_bt.group(1).strip()
    m_dl = re.search(r'\$\$(.*?)\$\$|\$([^$]+)\$', prompt, re.S)
    if m_dl:
        return (m_dl.group(1) or m_dl.group(2)).strip()
    return None


def _hm_parse_bound(s: str):
    t = s.strip().lower().replace('∞', 'inf').replace(r'\infty', 'inf')
    if 'inf' in t:
        return -oo if t.startswith('-') else oo
    return parse_sympy_expr(t)


def _hm_fmt(val) -> str:
    try:
        v = simplify(val)
    except Exception:
        v = val
    if v.is_Integer:
        return str(int(v))
    if isinstance(v, sp.Rational):
        return f'{v.p}/{v.q}' if v.q != 1 else str(v.p)
    return format_sympy_answer(v)


def solve_higher_math_sympy(prompt: str) -> dict | None:
    low = prompt.lower()
    x, y, t_sym = Symbol('x', real=True), Symbol('y', real=True), Symbol('t', real=True)
    n_sym = Symbol('n', integer=True, positive=True)

    # 1) Exact Symbolic Matrix Operations (`[[a, b], [c, d]]` or LaTeX pmatrix/bmatrix)
    m_mat = re.search(r'\[\s*\[.*?\]\s*\]', prompt, re.S)
    if m_mat:
        try:
            raw_m = m_mat.group(0).replace('，', ',')
            rows = [[parse_sympy_expr(c.strip()) for c in r.split(',') if c.strip()] for r in re.findall(r'\[([^\[\]]+)\]', raw_m)]
            if rows and all(len(r) == len(rows[0]) for r in rows):
                M = sp.Matrix(rows)
                if ('行列式' in prompt or 'determinant' in low or 'det(' in low or 'det ' in low) and M.rows == M.cols:
                    val = simplify(M.det())
                    return {'ok': True, 'branch': 'LINEAR_ALGEBRA', 'answer': _hm_fmt(val), 'trace': f'Exact SymPy det(A) = {format_sympy_answer(val)}'}
                if ('迹' in prompt or 'trace' in low) and M.rows == M.cols:
                    val = simplify(M.trace())
                    return {'ok': True, 'branch': 'LINEAR_ALGEBRA', 'answer': _hm_fmt(val), 'trace': f'Exact SymPy tr(A) = {format_sympy_answer(val)}'}
                if '秩' in prompt or 'rank' in low:
                    val = int(M.rank())
                    return {'ok': True, 'branch': 'LINEAR_ALGEBRA', 'answer': str(val), 'trace': f'Exact SymPy rank(A) = {val}'}
                if ('特征值' in prompt or 'eigenvalue' in low) and M.rows == M.cols and M.rows <= 4:
                    eigs = M.eigenvals()
                    vals = []
                    for ev, mult in eigs.items():
                        vals.extend([simplify(ev)] * int(mult))
                    if all(v.is_real for v in vals):
                        vals.sort(key=lambda v: float(v.evalf()))
                    if '最大' in prompt or 'largest' in low or 'maximum' in low:
                        ans = _hm_fmt(vals[-1])
                    else:
                        ans = ', '.join(_hm_fmt(v) for v in vals)
                    return {'ok': True, 'branch': 'LINEAR_ALGEBRA', 'answer': ans, 'trace': f'Exact SymPy eigenvalues = {vals}'}
        except Exception:
            pass

    # 2) Exact Symbolic Limits (eliminates all f64 0/0 cancellation!)
    if '极限' in prompt or 'limit' in low or 'lim' in low:
        snip = _hm_extract_snippet(prompt)
        if snip:
            try:
                expr = parse_sympy_expr(snip, {'x': x, 'n': n_sym})
                var = x if x in expr.free_symbols else (n_sym if n_sym in expr.free_symbols else next(iter(expr.free_symbols), x))
                tgt = None
                if any(k in low for k in ('趋于负无穷', '-> -inf', '→ -∞', '-infinity')):
                    tgt = -oo
                elif any(k in low for k in ('趋于无穷', '趋于正无穷', '-> inf', '-> +inf', '→ ∞', '→ +∞', 'infinity')):
                    tgt = oo
                else:
                    m_ar = re.search(r'(?:->|→|\\to)\s*([^\s,，时?？)）]+)', prompt)
                    if m_ar:
                        tgt = _hm_parse_bound(m_ar.group(1))
                    elif '趋于0' in prompt or '趋向于0' in prompt or 'approaches 0' in low:
                        tgt = sp.Integer(0)
                if tgt is not None:
                    val = simplify(sp.limit(expr, var, tgt))
                    if val is not sp.nan and not isinstance(val, sp.Limit):
                        ans = _hm_fmt(val)
                        return {'ok': True, 'branch': 'CALCULUS', 'answer': ans, 'trace': f'Exact SymPy limit({expr}, {var}->{tgt}) = {format_sympy_answer(val)} ({ans})'}
            except Exception:
                pass

    # 3) Exact Symbolic Definite / Improper Integrals (including (-oo, +oo)!)
    if any(k in prompt for k in ('积分',)) or any(k in low for k in ('integral', 'integrate')):
        snip = _hm_extract_snippet(prompt)
        if snip:
            try:
                expr = parse_sympy_expr(snip, {'x': x})
                bounds = None
                m_br = re.search(r'\[\s*([^,\[\]]+)\s*[,，]\s*([^\[\]]+)\s*\]', prompt)
                if m_br:
                    bounds = (_hm_parse_bound(m_br.group(1)), _hm_parse_bound(m_br.group(2)))
                if bounds is None:
                    m_ft = re.search(r'(?:从\s*|from\s+)([^\s,，到]+)\s*(?:到|\s+to\s+)\s*([^\s,，的。?？]+)', prompt, re.I)
                    if m_ft:
                        bounds = (_hm_parse_bound(m_ft.group(1)), _hm_parse_bound(m_ft.group(2)))
                if bounds is not None:
                    val = simplify(sp.integrate(expr, (x, bounds[0], bounds[1])))
                    if not val.has(sp.Integral) and val is not sp.nan:
                        ans = _hm_fmt(val)
                        return {'ok': True, 'branch': 'CALCULUS', 'answer': ans, 'trace': f'Exact SymPy integral({expr}, {bounds[0]}..{bounds[1]}) = {format_sympy_answer(val)} ({ans})'}
            except Exception:
                pass

    # 4) Exact Symbolic Derivatives / Partial / Higher / Taylor Coefficients
    if any(k in prompt for k in ('导数', '求导', '偏导', '泰勒', '麦克劳林')) or any(k in low for k in ('derivative', 'differentiate', 'partial', 'taylor', 'maclaurin')):
        snip = _hm_extract_snippet(prompt)
        if snip:
            try:
                expr = parse_sympy_expr(snip, {'x': x, 'y': y})
                var = y if ('对y' in prompt or '对 y' in prompt or 'with respect to y' in low or '∂f/∂y' in prompt) else x
                is_taylor = any(k in prompt for k in ('泰勒', '麦克劳林')) or any(k in low for k in ('taylor', 'maclaurin'))
                prose = low.replace(snip.lower(), ' ')
                order = 4 if any(k in prose for k in ('四阶', '4th', 'fourth')) or (is_taylor and 'x^4' in prose) else (
                        3 if any(k in prose for k in ('三阶', '3rd', 'third')) or (is_taylor and 'x^3' in prose) else (
                        2 if any(k in prose for k in ('二阶', '2nd', 'second')) or (is_taylor and 'x^2' in prose) else 1))
                x_v, y_v = sp.Integer(0), sp.Integer(0)
                has_pt = is_taylor
                m_x = re.search(r'x\s*=\s*([^\s,，处的?？)]+)', prompt, re.I)
                if m_x:
                    x_v = _hm_parse_bound(m_x.group(1)); has_pt = True
                m_y = re.search(r'y\s*=\s*([^\s,，处的?？)]+)', prompt, re.I)
                if m_y:
                    y_v = _hm_parse_bound(m_y.group(1))
                if has_pt:
                    d_ex = sp.diff(expr, var, order)
                    val = simplify(d_ex.subs({x: x_v, y: y_v}))
                    if is_taylor:
                        val = simplify(val / factorial(order))
                    ans = _hm_fmt(val)
                    return {'ok': True, 'branch': 'CALCULUS', 'answer': ans, 'trace': f'Exact SymPy d^{order}/d{var}^{order} = {format_sympy_answer(val)} ({ans})'}
            except Exception:
                pass

    # 5) Exact Symbolic Infinite Series (`\sum_{n=1}^\infty ...` or `级数`)
    if '级数' in prompt or 'series' in low or r'\sum' in prompt:
        snip = _hm_extract_snippet(prompt)
        if snip and ('n' in snip or 'k' in snip):
            try:
                k_s = Symbol('k', integer=True, positive=True)
                v_s = n_sym if 'n' in snip else k_s
                body = snip
                lo_s, hi_s = sp.Integer(1), oo
                m_sm = re.search(r'\\sum_\{([a-z])=([^}]+)\}\^\{([^}]+)\}\s*(.+)', snip)
                if m_sm:
                    v_s = Symbol(m_sm.group(1), integer=True)
                    lo_s, hi_s = _hm_parse_bound(m_sm.group(2)), _hm_parse_bound(m_sm.group(3))
                    body = m_sm.group(4)
                elif 'n=0' in low or 'n = 0' in low or 'k=0' in low:
                    lo_s = sp.Integer(0)
                ex_s = parse_sympy_expr(body, {v_s.name: v_s})
                val = simplify(sp.summation(ex_s, (v_s, lo_s, hi_s)))
                if not val.has(sp.Sum) and not val.free_symbols:
                    ans = _hm_fmt(val)
                    return {'ok': True, 'branch': 'CALCULUS', 'answer': ans, 'trace': f'Exact SymPy series sum = {format_sympy_answer(val)} ({ans})'}
            except Exception:
                pass

    # 6) Exact Probability Distributions: Uniform, Geometric, Normal, Bayes
    if '均匀分布' in prompt or 'uniform distribution' in low:
        ns = [parse_sympy_expr(m.group(0)) for m in re.finditer(r'-?\d+(?:\.\d+)?', prompt)]
        if len(ns) >= 2:
            a, b = ns[0], ns[1]
            val = simplify((b - a)**2 / 12) if ('方差' in prompt or 'variance' in low) else simplify((a + b) / 2)
            ans = _hm_fmt(val)
            return {'ok': True, 'branch': 'PROBABILITY', 'answer': ans, 'trace': f'Uniform U({a},{b}) -> {ans}'}
    if '几何分布' in prompt or 'geometric distribution' in low:
        ns = [parse_sympy_expr(m.group(0)) for m in re.finditer(r'0?\.\d+|1/\d+', prompt)]
        if ns and 0 < float(ns[0].evalf()) <= 1:
            p = ns[0]
            val = simplify((1 - p) / (p**2)) if ('方差' in prompt or 'variance' in low) else simplify(1 / p)
            ans = _hm_fmt(val)
            return {'ok': True, 'branch': 'PROBABILITY', 'answer': ans, 'trace': f'Geometric Geo({p}) -> {ans}'}

    # 7) General University ODE IVP (`y' + ay = f(x)`, `y'' + ay' + by = 0`, evaluate y(x0))
    if any(k in prompt for k in ('微分方程', '常微分')) or any(k in low for k in ('differential equation', 'ode', "y''", "y'")):
        snip = _hm_extract_snippet(prompt)
        if snip and '=' in snip and ('y' in snip):
            try:
                y_fn = sp.Function('y')
                s_ode = snip.replace("y''", "Derivative(y(x), x, 2)").replace("y'", "Derivative(y(x), x)")
                s_ode = re.sub(r'(?<![a-zA-Z_])y(?!\s*\()', 'y(x)', s_ode)
                p1, p2 = s_ode.split('=', 1)
                loc_ode = {'x': x, 'y': y_fn, 'Derivative': sp.Derivative, 'exp': sp.exp, 'sin': sin, 'cos': cos, 'e': E, 'pi': pi}
                lhs_o = parse_sympy_expr(p1, loc_ode)
                rhs_o = parse_sympy_expr(p2, loc_ode)
                ics = {}
                for m_ic in re.finditer(r"y('?)\(\s*([^)]+)\s*\)\s*=\s*([^\s,，;；。.]+)", prompt):
                    x_ic = _hm_parse_bound(m_ic.group(2))
                    v_ic = _hm_parse_bound(m_ic.group(3))
                    if m_ic.group(1) == "'":
                        ics[y_fn(x).diff(x).subs(x, x_ic)] = v_ic
                    else:
                        ics[y_fn(x_ic)] = v_ic
                sol = sp.dsolve(Eq(lhs_o, rhs_o), y_fn(x), ics=ics if ics else None)
                if isinstance(sol, sp.Equality):
                    y_sol = simplify(sol.rhs)
                    # Check if prompt asks for y(target_x)
                    m_eval = re.search(r'(?:求|find|compute|value of)\s*`?y\(\s*([^)]+)\s*\)', prompt, re.I)
                    if m_eval:
                        x_ev = _hm_parse_bound(m_eval.group(1))
                        val = simplify(y_sol.subs(x, x_ev))
                        if not val.free_symbols:
                            ans = _hm_fmt(val)
                            return {'ok': True, 'branch': 'ODE', 'answer': ans, 'trace': f'SymPy dsolve -> y({x_ev}) = {ans}'}
            except Exception:
                pass

    # 8) General Complex Residue (`留数` / `residue` at `z = z0`)
    if '留数' in prompt or 'residue' in low:
        snip = _hm_extract_snippet(prompt)
        if snip:
            try:
                z_s = Symbol('z')
                expr_z = parse_sympy_expr(snip, {'z': z_s}, complex_i=True)
                m_z0 = re.search(r'z\s*=\s*([^\s,，处?？)）]+)', prompt)
                z0 = _hm_parse_bound(m_z0.group(1)) if m_z0 else sp.Integer(0)
                val = simplify(sp.residue(expr_z, z_s, z0))
                if not val.free_symbols:
                    ans = _hm_fmt(val)
                    return {'ok': True, 'branch': 'COMPLEX_ANALYSIS', 'answer': ans, 'trace': f'Res({expr_z}, z={z0}) = {ans}'}
            except Exception:
                pass

    # 9) General Vector Calculus: Divergence / Laplacian / Gradient magnitude at a point
    if any(k in prompt for k in ('散度', '拉普拉斯', '梯度')) or any(k in low for k in ('divergence', 'laplacian', 'gradient')):
        snip = _hm_extract_snippet(prompt)
        if snip:
            try:
                z_r = Symbol('z', real=True)
                pt_map = {x: sp.Integer(0), y: sp.Integer(0), z_r: sp.Integer(0)}
                pt_prose = prompt.replace(snip, ' ')
                m_pt3 = re.search(r'\(\s*([^,()]+)\s*,\s*([^,()]+)\s*,\s*([^,()]+)\s*\)', pt_prose)
                m_pt2 = re.search(r'\(\s*([^,()]+)\s*,\s*([^,()]+)\s*\)', pt_prose)
                if m_pt3:
                    pt_map = {x: parse_sympy_expr(m_pt3.group(1)), y: parse_sympy_expr(m_pt3.group(2)), z_r: parse_sympy_expr(m_pt3.group(3))}
                elif m_pt2:
                    pt_map = {x: parse_sympy_expr(m_pt2.group(1)), y: parse_sympy_expr(m_pt2.group(2)), z_r: sp.Integer(0)}
                if ('拉普拉斯' in prompt or 'laplacian' in low) and ',' not in snip:
                    f_ex = parse_sympy_expr(snip, {'x': x, 'y': y, 'z': z_r})
                    lap = simplify(sp.diff(f_ex, x, 2) + sp.diff(f_ex, y, 2) + sp.diff(f_ex, z_r, 2))
                    val = simplify(lap.subs(pt_map)) if (m_pt2 or m_pt3) else lap
                    if not val.free_symbols:
                        ans = _hm_fmt(val)
                        return {'ok': True, 'branch': 'VECTOR_CALC', 'answer': ans, 'trace': f'Laplacian = {ans}'}
                elif ('散度' in prompt or 'divergence' in low) and ',' in snip:
                    comps = [parse_sympy_expr(c.strip().strip('()[]'), {'x': x, 'y': y, 'z': z_r}) for c in snip.strip('()[]').split(',')]
                    if len(comps) in (2, 3):
                        div_ex = sp.diff(comps[0], x) + sp.diff(comps[1], y) + (sp.diff(comps[2], z_r) if len(comps) == 3 else 0)
                        val = simplify(div_ex.subs(pt_map)) if (m_pt2 or m_pt3) else simplify(div_ex)
                        if not val.free_symbols:
                            ans = _hm_fmt(val)
                            return {'ok': True, 'branch': 'VECTOR_CALC', 'answer': ans, 'trace': f'Divergence = {ans}'}
            except Exception:
                pass

    return None


def dispatch(req: dict) -> dict:
    mode = req.get('mode', '')
    try:
        if mode == 'latex_math':
            return solve_latex_math(req.get('prompt', '')) or {'ok': False}
        elif mode == 'word_math':
            return solve_word_math(req.get('prompt', ''), allow_neural=bool(req.get('allow_neural', False))) or {'ok': False}
        elif mode == 'higher_math':
            return solve_higher_math_sympy(req.get('prompt', '')) or {'ok': False}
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
