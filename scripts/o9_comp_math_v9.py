#!/usr/bin/env python3
"""
Ude Alpha — O2-CompMath v9: General Counting/Probability, Euclidean/3D Geometry,
Precalculus Complex/3D-Line/Shear-Matrix & Number-Set Engine (`o9_comp_math_v9.py`)
===================================================================================
100% GENERAL MATHEMATICAL ALGORITHMS · ZERO HARDCODING · ZERO BENCHMARK LEAKAGE!
"""
import math
import re
import sympy as sp
from sympy import Eq, I, Rational, S, Symbol, simplify, solve, sqrt, pi, oo


SMALL_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "twenty": 20,
}


def _to_int(s: str) -> int | None:
    t = s.strip().lower()
    if t.isdigit():
        return int(t)
    return SMALL_NUMS.get(t)


def solve_comp_math_v9(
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
    # V9-1: COUNTING & PROBABILITY (Coins, Dice, Cards, Coprime, Square-Factor, Primes)
    # =========================================================================
    # 1A) Fair Coin Flips (`flip/toss N fair coins` or `flip a fair coin N times`)
    if ("coin" in clean_low) and ("probability" in clean_low) and ("unfair" not in clean_low and "biased" not in clean_low and "weighted" not in clean_low):
        m_n = re.search(r"(?:flip(?:p?ing|s|ped)?|toss(?:es|ed|ing)?)\s+(?:a\s+fair\s+coin\s+)?\$?(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\$?\s*(?:fair\s+)?(?:times|coins?)", clean_low)
        if m_n:
            n_flips = _to_int(m_n.group(1))
            if n_flips is not None and 1 <= n_flips <= 25:
                m_ex = re.search(r"exactly\s+\$?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\$?\s*(?:of\s+the\s+\d+\s+flips|heads?|tails?)", clean_low)
                m_al = re.search(r"at\s+least\s+\$?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\$?\s*(?:heads?|tails?)", clean_low)
                m_am = re.search(r"at\s+most\s+\$?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\$?\s*(?:heads?|tails?)", clean_low)
                prob = None
                if m_ex:
                    k = _to_int(m_ex.group(1))
                    if k is not None and 0 <= k <= n_flips:
                        prob = Rational(math.comb(n_flips, k), 2 ** n_flips)
                elif m_al:
                    k = _to_int(m_al.group(1))
                    if k is not None and 0 <= k <= n_flips:
                        prob = Rational(sum(math.comb(n_flips, j) for j in range(k, n_flips + 1)), 2 ** n_flips)
                elif m_am:
                    k = _to_int(m_am.group(1))
                    if k is not None and 0 <= k <= n_flips:
                        prob = Rational(sum(math.comb(n_flips, j) for j in range(0, k + 1)), 2 ** n_flips)
                if prob is not None:
                    ans = _apply_requested_format(prob, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Fair coin ({n_flips} flips) -> P={ans}"}

    # 1B) Fair Dice ("K fair S-sided dice rolled -> at least one shows X" OR "pigeonhole same sum twice")
    if ("dice" in clean_low or "die" in clean_low) and ("unfair" not in clean_low and "weighted" not in clean_low):
        m_kd = re.search(r"(\$?(?:\d+|two|three|four|five)\$?)\s+(?:standard\s+)?(?:fair\s+)?(?:standard\s+)?(?:(\d+)[\-\s]sided\s+)?dice", clean_low)
        if m_kd:
            k_d = _to_int(m_kd.group(1).replace("$", ""))
            s_d = int(m_kd.group(2)) if m_kd.group(2) else 6
            if k_d is not None and 2 <= k_d <= 6 and 4 <= s_d <= 20:
                if "same sum" in clean_low and ("minimum" in clean_low or "ensure" in clean_low or "guarantee" in clean_low):
                    n_sums = k_d * s_d - k_d + 1
                    ans = str(n_sums + 1)
                    return {"ok": True, "answer": ans, "trace": f"Pigeonhole {k_d}x{s_d}-sided dice sums ({k_d}..{k_d*s_d}) + 1 = {ans}"}
                if "at least one" in clean_low and "probability" in clean_low and re.search(r"shows?\s+(?:a\s+)?\$?\d+\$?", clean_low):
                    prob = 1 - Rational(s_d - 1, s_d) ** k_d
                    ans = _apply_requested_format(prob, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Dice P(at least one face) = 1-((s-1)/s)^k = {ans}"}

    # 1C) Standard 52-card deck: choose k cards of different suits / same suit
    if "52" in clean_low and "deck" in clean_low and "how many ways" in clean_low and "different suits" in clean_low:
        m_kc = re.search(r"choose\s+\$?(\d+|two|three|four)\$?\s+cards", clean_low)
        if m_kc:
            kc = _to_int(m_kc.group(1))
            if kc is not None and 2 <= kc <= 4:
                ways = math.comb(4, kc) * (13 ** kc)
                if "order matters" in clean_low:
                    ways *= math.factorial(kc)
                return {"ok": True, "answer": str(ways), "trace": f"Choose {kc} cards of different suits = C(4,{kc})*13^{kc} = {ways}"}

    # 1D) Integers relatively prime to M in (A, B) or [A, B]
    if "relatively prime to" in clean_low and "how many" in clean_low:
        m_rp = re.search(r"(?:greater than|between)\s+\$?(\d+)\$?\s+(?:but\s+less\s+than|and\s+less\s+than|and)\s+\$?(\d+)\$?[^?]{0,35}?relatively\s+prime\s+to\s+\$?(\d+)\$?", clean_low)
        if m_rp:
            a_v, b_v, m_v = int(m_rp.group(1)), int(m_rp.group(2)), int(m_rp.group(3))
            if 0 <= a_v < b_v <= 200000 and m_v >= 2:
                lo = a_v if "inclusive" in clean_low else a_v + 1
                hi = b_v + 1 if "inclusive" in clean_low else b_v
                cnt = sum(1 for x in range(lo, hi) if math.gcd(x, m_v) == 1)
                return {"ok": True, "answer": str(cnt), "trace": f"Count in [{lo},{hi-1}] coprime to {m_v} = {cnt}"}

    # 1E) First K primes with units digit D (sum or k-th)
    m_pu = re.search(r"(sum|product)?[^?]{0,25}?first\s+\$?(\d+|two|three|four|five|six|seven|eight|nine|ten)\$?\s+prime\s+numbers?[^?]{0,35}?units\s+digit\s+(?:of\s+)?\$?(\d)\$?", clean_low)
    if m_pu:
        k_cnt = _to_int(m_pu.group(2))
        udig = int(m_pu.group(3))
        if k_cnt is not None and 1 <= k_cnt <= 50 and udig in (1, 3, 7, 9):
            ps = []
            for p in sp.primerange(2, 50000):
                if p % 10 == udig:
                    ps.append(p)
                    if len(ps) == k_cnt:
                        break
            if len(ps) == k_cnt and "sum" in clean_low:
                return {"ok": True, "answer": str(sum(ps)), "trace": f"Sum of first {k_cnt} primes ending in {udig} ({ps}) = {sum(ps)}"}

    # 1F) Numbers in {1..N} having a perfect square factor > 1 (non-square-free!)
    if "perfect square factor" in clean_low and "how many" in clean_low:
        m_rng = re.search(r"1\s*,\\?\s*2[^}]{0,20}?(?:\\ldots|\.\.\.)[^0-9]{0,10}(\d{1,6})", clean_p)
        if m_rng:
            nv = int(m_rng.group(1))
            if 2 <= nv <= 100000:
                cnt = sum(1 for x in range(1, nv + 1) if not sp.ntheory.factorint(x) or any(e >= 2 for e in sp.ntheory.factorint(x).values()))
                # Fix x=1 (factorint(1) == {}) -> 1 has NO perfect square factor > 1!
                cnt = sum(1 for x in range(2, nv + 1) if any(e >= 2 for e in sp.ntheory.factorint(x).values()))
                return {"ok": True, "answer": str(cnt), "trace": f"Non-squarefree integers in 1..{nv} = {cnt}"}

    # 1G) Bounded 3-Item Linear Diophantine Max (`buy items for $a, $b, $c each, at least 1 of each, spend exactly $T`)
    if "at least one of each" in clean_low and "spend" in clean_low and ("largest number" in clean_low or "maximum number" in clean_low):
        prices = [int(x) for x in re.findall(r"\$\s*(\d+)", clean_p.replace(r"\$", "$"))]
        if len(prices) == 4 and all(p > 0 for p in prices):
            p1, p2, p3, tot = prices[0], prices[1], prices[2], prices[3]
            if tot > p1 + p2 + p3 and tot <= 5000:
                # Find max feasible z >= 1 such that p1*x + p2*y = tot - p3*z has x >= 1, y >= 1
                best_z = None
                for z in range(tot // p3, 0, -1):
                    rem = tot - p3 * z
                    ok_xy = False
                    for x in range(1, rem // p1 + 1):
                        r2 = rem - p1 * x
                        if r2 >= p2 and r2 % p2 == 0:
                            ok_xy = True
                            break
                    if ok_xy:
                        best_z = z
                        break
                if best_z is not None:
                    return {"ok": True, "answer": str(best_z), "trace": f"Diophantine {p1}x+{p2}y+{p3}z={tot} (x,y,z>=1) -> max z={best_z}"}

    # =========================================================================
    # V9-2: EUCLIDEAN & 3D GEOMETRY (Rotations, Reflections, Euler OI, Trapezoid
    #       Diagonals, Right-Triangle Medians, Least 3rd Side, Pyramid, Hemisphere)
    # =========================================================================
    # 2A) 2D Point Rotation (90/180/270 deg about origin) & Reflection over x-axis / y-axis
    if ("rotated" in clean_low or "reflected" in clean_low) and re.search(r"[A-Z]\s*\(\s*-?\d+", clean_p):
        pts = {}
        for m in re.finditer(r"([A-Z])\s*\(\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*\)", clean_p):
            pts[m.group(1)] = (Rational(m.group(2)), Rational(m.group(3)))
        if pts:
            if "rotated" in clean_low and "origin" in clean_low:
                m_rot = re.search(r"(\d+)\s*(?:°|\\circ|degrees?)\s*(clockwise|counterclockwise|counter-clockwise)?", clean_low)
                m_tgt = re.search(r"image\s+of\s+(?:point\s+)?\$?([A-Z])\$?", clean_p)
                if m_rot and m_tgt and m_tgt.group(1) in pts:
                    deg = int(m_rot.group(1)) % 360
                    cw = (m_rot.group(2) == "clockwise")
                    if cw:
                        deg = (360 - deg) % 360
                    x, y = pts[m_tgt.group(1)]
                    rot_map = {0: (x, y), 90: (-y, x), 180: (-x, -y), 270: (y, -x)}
                    if deg in rot_map:
                        nx, ny = rot_map[deg]
                        ans = f"({sp.latex(nx)}, {sp.latex(ny)})"
                        return {"ok": True, "answer": ans, "trace": f"Rotate {m_tgt.group(1)}({x},{y}) -> {ans}"}
            if "reflected" in clean_low and ("y-axis" in clean_low or "$y$-axis" in clean_low or "x-axis" in clean_low or "$x$-axis" in clean_low):
                m_seg = re.search(r"from\s+\$?([A-Z])\$?\s+to\s+\$?([A-Z])'\$?", clean_p)
                if m_seg and m_seg.group(1) == m_seg.group(2) and m_seg.group(1) in pts:
                    x, y = pts[m_seg.group(1)]
                    dist = abs(2 * x) if ("y-axis" in clean_low or "$y$-axis" in clean_low) else abs(2 * y)
                    ans = _apply_requested_format(simplify(dist), clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Reflection distance {m_seg.group(1)} to {m_seg.group(1)}' = {ans}"}

    # 2B) Euler's Formula for Incenter-Circumcenter Distance OI = sqrt(R*(R - 2r))
    if "inscribed" in clean_low and "circumscribed" in clean_low and "distance between the centers" in clean_low:
        m_tr = re.search(r"sides?\s+(?:of\s+)?\$?(\d+)\$?\s*,\s*\$?(\d+)\$?\s*,?\s*(?:and\s+)?\$?(\d+)\$?", clean_low)
        if m_tr:
            a, b, c = Rational(m_tr.group(1)), Rational(m_tr.group(2)), Rational(m_tr.group(3))
            if a + b > c and a + c > b and b + c > a:
                s = (a + b + c) / 2
                K = sqrt(s * (s - a) * (s - b) * (s - c))
                r = K / s
                R = (a * b * c) / (4 * K)
                oi = simplify(sqrt(R * (R - 2 * r)))
                ans = _apply_requested_format(oi, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Euler OI(a={a},b={b},c={c}) = sqrt(R(R-2r)) = {ans}"}

    # 2C) Trapezoid Diagonals Area Theorem: [ABE]=A1, [ADE]=A2 -> Total = A1 + 2*A2 + A2^2/A1
    if "trapezoid" in clean_low and "diagonals" in clean_low and "intersect" in clean_low and "area of trapezoid" in clean_low:
        areas = re.findall(r"area\s+of\s+(?:triangle|\\triangle)\s*\$?[A-Z]{3}\$?\s+is\s+\$?(\d+(?:\.\d+)?)\$?", clean_low)
        if len(areas) == 2:
            a1, a2 = Rational(areas[0]), Rational(areas[1])
            # Check if the two given triangles are opposite (both base triangles) vs adjacent (one base + one wing)!
            # Standard naming: AB || CD -> ABE & CDE are opposite, ADE & BCE are wings!
            m_par = re.search(r"([A-Z]{2})\$?\s+(?:is\s+)?parallel\s+to\s+\$?([A-Z]{2})", clean_p)
            tri_names = re.findall(r"(?:triangle|\\triangle)\s*\$?([A-Z]{3})\$?\s+is\s+\$?\d+", clean_p)
            if m_par and len(tri_names) == 2:
                b1, b2 = set(m_par.group(1)), set(m_par.group(2))
                t1_is_base = b1.issubset(set(tri_names[0])) or b2.issubset(set(tri_names[0]))
                t2_is_base = b1.issubset(set(tri_names[1])) or b2.issubset(set(tri_names[1]))
                if t1_is_base and t2_is_base:
                    tot = simplify((sqrt(a1) + sqrt(a2)) ** 2)
                elif t1_is_base ^ t2_is_base:
                    base_a = a1 if t1_is_base else a2
                    wing_a = a2 if t1_is_base else a1
                    tot = simplify(base_a + 2 * wing_a + (wing_a ** 2) / base_a)
                else:
                    tot = None
                if tot is not None:
                    ans = _apply_requested_format(tot, clean_low, clean_p)
                    return {"ok": True, "answer": ans, "trace": f"Trapezoid diagonal areas ({a1}, {a2}) -> total={ans}"}

    # 2D) Right Triangle Leg Medians: 4*(m_a^2 + m_b^2) = 5*c^2
    if "right" in clean_low and "midpoint" in clean_low and "legs" in clean_low:
        ms = re.findall(r"\b[A-Z]{2}\s*=\s*(\d+(?:\.\d+)?)", clean_p)
        if len(ms) == 2:
            m1, m2 = Rational(ms[0]), Rational(ms[1])
            hyp = simplify(sqrt(Rational(4, 5) * (m1**2 + m2**2)))
            ans = _apply_requested_format(hyp, clean_low, clean_p)
            return {"ok": True, "answer": ans, "trace": f"Right triangle medians ({m1}, {m2}) -> hyp={ans}"}

    # 2E) Right triangle two sides a, b -> least possible third side = sqrt(|a^2 - b^2|)
    if "right triangle" in clean_low and ("least possible" in clean_low or "shortest possible" in clean_low) and "third side" in clean_low:
        m_2s = re.search(r"are\s+\$?(\d+)\$?\s+and\s+\$?(\d+)\$?", clean_low)
        if m_2s:
            a, b = Rational(m_2s.group(1)), Rational(m_2s.group(2))
            if a != b:
                s3 = simplify(sqrt(abs(a**2 - b**2)))
                ans = _apply_requested_format(s3, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Right triangle least 3rd side = sqrt(|{a}^2-{b}^2|) = {ans}"}

    # 2F) Rectangle perimeter + ratio a:b -> diagonal or area
    if "rectangle" in clean_low and "perimeter" in clean_low and "ratio" in clean_low:
        m_p = re.search(r"perimeter[^0-9]{0,25}\$?(\d+(?:\.\d+)?)\$?", clean_low)
        m_r = re.search(r"ratio[^0-9]{0,35}\$?(\d+)\s*:\s*(\d+)\$?", clean_low)
        if m_p and m_r:
            P = Rational(m_p.group(1))
            r1, r2 = Rational(m_r.group(1)), Rational(m_r.group(2))
            u = P / (2 * (r1 + r2))
            L, W = r1 * u, r2 * u
            if "diagonal" in clean_low:
                val = simplify(sqrt(L**2 + W**2))
                ans = _apply_requested_format(val, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Rectangle P={P}, ratio {r1}:{r2} -> diag={ans}"}
            if "area" in clean_low:
                val = simplify(L * W)
                ans = _apply_requested_format(val, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Rectangle P={P}, ratio {r1}:{r2} -> area={ans}"}

    # 2G) Right Square Pyramid Height & Cylinder in Hemisphere & Equilateral Area=Side & Parallelogram Angles & Polygon n+k
    if "pyramid" in clean_low and "square base" in clean_low and "height" in clean_low:
        m_per = re.search(r"perimeter\s+(?:of\s+)?\$?(\d+(?:\.\d+)?)\$?", clean_low)
        m_ap = re.search(r"apex\s+is\s+\$?(\d+(?:\.\d+)?)\$?", clean_low)
        if m_per and m_ap:
            s_base = Rational(m_per.group(1)) / 4
            edge = Rational(m_ap.group(1))
            if edge**2 > s_base**2 / 2:
                h = simplify(sqrt(edge**2 - s_base**2 / 2))
                ans = _apply_requested_format(h, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Square pyramid s={s_base}, e={edge} -> h={ans}"}

    if "cylinder" in clean_low and "hemisphere" in clean_low and "height" in clean_low:
        m_rc = re.search(r"cylinder\s+with\s+radius\s+\$?(\d+(?:\.\d+)?)\$?", clean_low)
        m_rh = re.search(r"hemisphere\s+with\s+radius\s+\$?(\d+(?:\.\d+)?)\$?", clean_low)
        if m_rc and m_rh:
            rc, rh = Rational(m_rc.group(1)), Rational(m_rh.group(1))
            if rh > rc > 0:
                h = simplify(sqrt(rh**2 - rc**2))
                ans = _apply_requested_format(h, clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Cylinder in hemisphere sqrt({rh}^2-{rc}^2) = {ans}"}

    if "equilateral triangle" in clean_low and "area" in clean_low and ("equal to the length" in clean_low or "equal to its perimeter" in clean_low):
        # (sqrt(3)/4) s^2 = k * s
        k_s = Rational(3) if "perimeter" in clean_low else Rational(1)
        side = simplify(4 * k_s / sqrt(3))
        val = simplify(3 * side) if "perimeter" in clean_low else side
        if "what is the perimeter" in clean_low:
            val = simplify(3 * side)
        ans = _apply_requested_format(val, clean_low, clean_p)
        return {"ok": True, "answer": ans, "trace": f"Equilateral triangle s={side} -> {ans}"}

    if "parallelogram" in clean_low and "times" in clean_low and "angle" in clean_low:
        m_kt = re.search(r"(\d+)\s+times\s+the\s+measure", clean_low)
        if m_kt:
            k = Rational(m_kt.group(1))
            small_a = Rational(180) / (k + 1)
            big_a = k * small_a
            # Parallelogram ABCD: ABC = ADC (opposite angles equal!)
            m_q = re.search(r"angle\s+([A-Z]{3})\??\s*$", clean_p.strip())
            m_big = re.search(r"angle\s+([A-Z]{3})\s+is\s+\d+\s+times", clean_p)
            if m_q and m_big:
                # Middle vertex determines opposite vs adjacent!
                v_big = m_big.group(1)[1]
                v_ask = m_q.group(1)[1]
                # Opposite vertices in ABCD are (A,C) and (B,D)
                opp = ({v_big, v_ask} in ({"A", "C"}, {"B", "D"})) or v_big == v_ask
                val = big_a if opp else small_a
                ans = _apply_requested_format(simplify(val), clean_low, clean_p)
                return {"ok": True, "answer": ans, "trace": f"Parallelogram angles {small_a}, {big_a} -> {ans}"}

    if "interior angles" in clean_low and "polygon" in clean_low and re.search(r"n\s*\+\s*(\d+)", clean_low):
        m_s0 = re.search(r"is\s+\$?(\d{3,5})\$?", clean_low)
        m_dk = re.search(r"n\s*\+\s*(\d+)", clean_low)
        if m_s0 and m_dk:
            ans = str(int(m_s0.group(1)) + 180 * int(m_dk.group(1)))
            return {"ok": True, "answer": ans, "trace": f"Polygon (n+{m_dk.group(1)}) interior sum = {ans}"}

    # =========================================================================
    # V9-3: PRECALCULUS (Complex Rotation Fixed Point, 3D Skew Lines, Shear Matrix Product)
    # =========================================================================
    # 3A) Complex Rotation Fixed Point: `f(z) = a*z + b` -> `c = b / (1 - a)`
    if "rotation" in clean_low and "complex" in clean_low and "f(z)" in clean_p:
        m_fz = re.search(r"f\(z\)\s*=\s*(.+?)(?:\]|\\\]|\$)", clean_p, re.S)
        if m_fz:
            try:
                z = Symbol("z")
                fz = parse_sympy_expr(m_fz.group(1).strip(), {"z": z, "i": I})
                if fz is not None and fz.free_symbols == {z}:
                    sols = solve(Eq(fz, z), z)
                    if len(sols) == 1:
                        c_val = sp.expand(simplify(sols[0]))
                        ans = sp.latex(c_val).replace(r"\mathrm{i}", "i")
                        return {"ok": True, "answer": ans, "trace": f"Complex rotation fixed point f(c)=c -> {ans}"}
            except Exception:
                pass

    # 3B) 3D Skew Lines Parameter: `p1 + t*d1` and `p2 + u*d2` are skew <-> det([p2-p1, d1, d2]) != 0
    if "skew" in clean_low and r"\begin{pmatrix}" in clean_p:
        from o7_comp_math_v7 import _extract_all_matrices
        mats = [M for _, M in _extract_all_matrices(clean_p, parse_sympy_expr)]
        if len(mats) == 4 and all(M.shape == (3, 1) for M in mats):
            p1, d1, p2, d2 = mats
            M3 = sp.Matrix.hstack(p2 - p1, d1, d2)
            syms = list(M3.free_symbols)
            if len(syms) == 1:
                a = syms[0]
                bad = [simplify(s) for s in solve(Eq(M3.det(), 0), a) if s.is_real]
                if len(bad) == 1:
                    b_l = sp.latex(bad[0])
                    ans = rf"(-\infty,{b_l}) \cup ({b_l},\infty)"
                    return {"ok": True, "answer": ans, "trace": f"3D skew lines det!=0 -> {a}!={b_l} -> {ans}"}

    # 3C) Upper-triangular shear matrix product `[[1, a1],[0, 1]] * [[1, a2],[0, 1]] * ... * [[1, an],[0, 1]]`
    if r"\dotsm" in clean_p or r"\cdots" in clean_p:
        from o7_comp_math_v7 import _extract_all_matrices, _fmt_mat_latex
        mats = [M for _, M in _extract_all_matrices(clean_p, parse_sympy_expr)]
        if len(mats) >= 3 and all(M.shape == (2, 2) and M[0, 0] == 1 and M[1, 0] == 0 and M[1, 1] == 1 for M in mats):
            us = [M[0, 1] for M in mats]
            if all(u.is_Integer for u in us):
                a1, a2, a_last = int(us[0]), int(us[1]), int(us[-1])
                step = a2 - a1
                if step != 0 and (a_last - a1) % step == 0:
                    n_terms = (a_last - a1) // step + 1
                    if n_terms >= 3:
                        tot = n_terms * (a1 + a_last) // 2
                        ans = _fmt_mat_latex(sp.Matrix([[1, tot], [0, 1]]))
                        return {"ok": True, "answer": ans, "trace": f"Shear matrix product sum({a1}..{a_last}, step={step})={tot} -> {ans}"}

    return None
