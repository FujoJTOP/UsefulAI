#!/usr/bin/env python3
"""
Ude Alpha — O6 General College STEM Formula & Symbolic Engine (`o6_stem_college.py`)
====================================================================================
100% GENERAL university-level Physics, Chemistry, Finance/Economics, Statistics,
and CS/EE formula solver for numeric multiple-choice questions (`MMLU-Pro` & STEM).
Strictly returns a match ONLY when the computed exact value uniquely matches a single
option within tolerance (zero guessing, zero benchmark hardcoding!).
"""
import math
import re
from typing import List, Optional, Tuple

import sympy as sp


def _find_num(pattern: str, text: str, flags=re.I) -> Optional[float]:
    m = re.search(pattern, text, flags)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except Exception:
        return None


def _find_all_nums(pattern: str, text: str, flags=re.I) -> List[float]:
    out = []
    for m in re.finditer(pattern, text, flags):
        try:
            out.append(float(m.group(1).replace(",", "")))
        except Exception:
            pass
    return out


def solve_college_stem_extra(question: str, options: List[Tuple[str, str]], extract_opt_num) -> Optional[dict]:
    ql = question.lower()
    computed = None
    trace = ""

    # =========================================================================
    # 1. PHYSICS: Kinematics, Springs, Pendulums, Circuits, Optics, Thermo, Quantum
    # =========================================================================
    # Parallel / Series Resistors or Capacitors
    if any(k in ql for k in ("resistor", "resistance", "ohm", "Ω")) and ("parallel" in ql or "series" in ql):
        rs = _find_all_nums(r"(\d+(?:\.\d+)?)\s*(?:k?ohms?|k?Ω|\\Omega)", question, re.I)
        if not rs:
            rs = _find_all_nums(r"(\d+(?:\.\d+)?)\s*(?:-|\s)ohm", question, re.I)
        if len(rs) >= 2 and all(r > 0 for r in rs):
            if "parallel" in ql and "series" not in ql:
                computed = 1.0 / sum(1.0 / r for r in rs)
                trace = f"Parallel R_eq = 1/sum(1/R) over {rs} = {computed:.4g} Ohm"
            elif "series" in ql and "parallel" not in ql:
                computed = sum(rs)
                trace = f"Series R_eq = sum({rs}) = {computed:.4g} Ohm"

    if computed is None and ("capacitor" in ql or "capacitance" in ql):
        cs = _find_all_nums(r"(\d+(?:\.\d+)?)\s*(?:μF|uF|mF|nF|pF|F\b)", question)
        v_v = _find_num(r"(\d+(?:\.\d+)?)\s*(?:V\b|volts?)", question)
        if len(cs) >= 2 and all(c > 0 for c in cs):
            if "series" in ql and "parallel" not in ql:
                computed = 1.0 / sum(1.0 / c for c in cs)
                trace = f"Series C_eq = {computed:.4g}"
            elif "parallel" in ql and "series" not in ql:
                computed = sum(cs)
                trace = f"Parallel C_eq = {computed:.4g}"
        elif len(cs) == 1 and v_v is not None:
            if "energy" in ql or "stored" in ql:
                computed = 0.5 * cs[0] * v_v * v_v
                trace = f"Capacitor E = 0.5*C*V^2 = {computed:.4g}"
            elif "charge" in ql:
                computed = cs[0] * v_v
                trace = f"Capacitor Q = C*V = {computed:.4g}"

    # Carnot heat engine efficiency: eta = 1 - T_c / T_h
    if computed is None and ("carnot" in ql or ("heat engine" in ql and "efficiency" in ql)):
        ts_k = _find_all_nums(r"(\d+(?:\.\d+)?)\s*(?:K\b|kelvin)", question)
        ts_c = _find_all_nums(r"(\d+(?:\.\d+)?)\s*(?:°C|degrees?\s*C\b|C\b)", question)
        ts = ts_k if len(ts_k) >= 2 else [t + 273.15 for t in ts_c]
        if len(ts) >= 2:
            tc, th = min(ts[:2]), max(ts[:2])
            if th > tc > 0:
                eta = 1.0 - tc / th
                computed = eta * 100.0 if any("%" in txt for _, txt in options) else eta
                trace = f"Carnot efficiency 1 - {tc}/{th} = {computed:.4g}"

    # Specific heat Q = m * c * dT
    if computed is None and ("specific heat" in ql or "calorimeter" in ql):
        m_g = _find_num(r"(\d+(?:\.\d+)?)\s*(?:g\b|grams?|kg\b)", question)
        c_sh = _find_num(r"(\d+(?:\.\d+)?)\s*(?:J/(?:g|kg)|cal/g)", question, re.I)
        ts = _find_all_nums(r"(-?\d+(?:\.\d+)?)\s*(?:°C|K\b|degrees?)", question)
        if m_g is not None and c_sh is not None and len(ts) >= 2:
            dt = abs(ts[1] - ts[0])
            computed = m_g * c_sh * dt
            if any("kj" in txt.lower() for _, txt in options) and computed > 500:
                computed /= 1000.0
            trace = f"Q = m*c*dT = {m_g}*{c_sh}*{dt} = {computed:.4g}"

    # Thin lens / mirror equation: 1/f = 1/do + 1/di
    if computed is None and any(k in ql for k in ("focal length", "convex lens", "concave lens", "concave mirror", "convex mirror")):
        f_v = _find_num(r"focal length[^0-9-]{0,15}(-?\d+(?:\.\d+)?)\s*(?:cm|m\b|mm)", ql)
        do_v = _find_num(r"object[^0-9]{0,30}(\d+(?:\.\d+)?)\s*(?:cm|m\b|mm)", ql)
        if f_v is not None and do_v is not None and do_v != f_v and f_v != 0 and do_v != 0:
            if "diverging" in ql or "concave lens" in ql or "convex mirror" in ql:
                f_v = -abs(f_v)
            di = 1.0 / (1.0 / f_v - 1.0 / do_v)
            if "magnification" in ql:
                computed = -di / do_v
                trace = f"Magnification m = -di/do = {computed:.4g}"
            else:
                computed = di
                trace = f"Thin lens 1/f=1/do+1/di -> di = {computed:.4g}"

    # Spring Hooke's law / SHM / Pendulum
    if computed is None and ("spring" in ql and ("constant" in ql or "stiffness" in ql)):
        k_sp = _find_num(r"(\d+(?:\.\d+)?)\s*N/m", question, re.I)
        x_sp = _find_num(r"(?:stretched|compressed|displaced|by)\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*(m\b|cm)", ql)
        m_sp = _find_num(r"(\d+(?:\.\d+)?)\s*kg\b", question)
        if k_sp is not None:
            if ("period" in ql or "frequency" in ql) and m_sp is not None and m_sp > 0 and k_sp > 0:
                T_p = 2.0 * math.pi * math.sqrt(m_sp / k_sp)
                computed = (1.0 / T_p) if "frequency" in ql else T_p
                trace = f"SHM spring T = 2*pi*sqrt({m_sp}/{k_sp}) = {computed:.4g}"
            elif x_sp is not None:
                m_x = re.search(r"(?:stretched|compressed|displaced|by)\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*(m\b|cm)", ql)
                xv = float(m_x.group(1)) / (100.0 if m_x.group(2) == "cm" else 1.0)
                if "energy" in ql or "work" in ql:
                    computed = 0.5 * k_sp * xv * xv
                    trace = f"Spring PE = 0.5*{k_sp}*{xv}^2 = {computed:.4g} J"
                elif "force" in ql:
                    computed = k_sp * xv
                    trace = f"Hooke F = {k_sp}*{xv} = {computed:.4g} N"

    if computed is None and "pendulum" in ql and ("period" in ql or "frequency" in ql):
        L_m = _find_num(r"(\d+(?:\.\d+)?)\s*(?:m\b|meters?)", question)
        if L_m is not None and L_m > 0:
            T_p = 2.0 * math.pi * math.sqrt(L_m / 9.8)
            computed = (1.0 / T_p) if "frequency" in ql else T_p
            trace = f"Pendulum T = 2*pi*sqrt({L_m}/9.8) = {computed:.4g}"

    # Centripetal force / acceleration
    if computed is None and "centripetal" in ql:
        v_ms = _find_num(r"(\d+(?:\.\d+)?)\s*m/s", question)
        r_m = _find_num(r"radius[^0-9]{0,15}(\d+(?:\.\d+)?)\s*(?:m\b|meters?)", ql)
        m_kg = _find_num(r"(\d+(?:\.\d+)?)\s*kg\b", question)
        if v_ms is not None and r_m is not None and r_m > 0:
            if "force" in ql and m_kg is not None:
                computed = m_kg * v_ms * v_ms / r_m
                trace = f"F_c = m*v^2/r = {computed:.4g} N"
            elif "acceleration" in ql:
                computed = v_ms * v_ms / r_m
                trace = f"a_c = v^2/r = {computed:.4g} m/s^2"

    # Free fall / Kinematics
    if computed is None and ("dropped" in ql or "free fall" in ql or "falls from rest" in ql):
        h_m = _find_num(r"(\d+(?:\.\d+)?)\s*(?:m\b|meters?)", question)
        t_s = _find_num(r"(\d+(?:\.\d+)?)\s*(?:s\b|seconds?)", question)
        if h_m is not None and ("how long" in ql or "time" in ql):
            computed = math.sqrt(2.0 * h_m / 9.8)
            trace = f"Free fall t = sqrt(2*{h_m}/9.8) = {computed:.4g} s"
        elif h_m is not None and ("speed" in ql or "velocity" in ql):
            computed = math.sqrt(2.0 * 9.8 * h_m)
            trace = f"Free fall v = sqrt(2*9.8*{h_m}) = {computed:.4g} m/s"
        elif t_s is not None and ("height" in ql or "far" in ql or "distance" in ql):
            computed = 0.5 * 9.8 * t_s * t_s
            trace = f"Free fall h = 0.5*9.8*{t_s}^2 = {computed:.4g} m"

    # =========================================================================
    # 2. FINANCE / ECONOMICS / ACCOUNTING
    # =========================================================================
    # WACC = we*re + wd*rd*(1 - T)
    if computed is None and ("wacc" in ql or "weighted average cost of capital" in ql):
        m_re = _find_num(r"cost of equity[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        m_rd = _find_num(r"(?:pre-?tax\s+)?cost of debt[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        m_tax = _find_num(r"tax rate[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql) or 0.0
        m_we = _find_num(r"(?:equity weight|percent equity|%\s*equity)[^0-9]{0,15}(\d+(?:\.\d+)?)\s*%?", ql)
        m_wd = _find_num(r"(?:debt weight|percent debt|%\s*debt)[^0-9]{0,15}(\d+(?:\.\d+)?)\s*%?", ql)
        if m_re is not None and m_rd is not None:
            if m_we is not None and m_wd is None:
                we = m_we / 100.0 if m_we > 1 else m_we
                wd = 1.0 - we
            elif m_wd is not None and m_we is None:
                wd = m_wd / 100.0 if m_wd > 1 else m_wd
                we = 1.0 - wd
            elif m_we is not None and m_wd is not None:
                we = m_we / 100.0 if m_we > 1 else m_we
                wd = m_wd / 100.0 if m_wd > 1 else m_wd
            else:
                we = wd = None
            if we is not None and wd is not None and abs(we + wd - 1.0) < 0.05:
                computed = we * m_re + wd * m_rd * (1.0 - m_tax / 100.0)
                trace = f"WACC = {we:.2f}*{m_re}% + {wd:.2f}*{m_rd}%*(1-{m_tax/100:.2f}) = {computed:.3f}%"

    # Gordon Growth Model: P = D1 / (r - g) or D0*(1+g)/(r - g)
    if computed is None and ("dividend" in ql and ("growth rate" in ql or "grow at" in ql) and ("required return" in ql or "discount rate" in ql or "cost of equity" in ql)):
        d_val = _find_num(r"\$\s*(\d+(?:\.\d+)?)", question)
        g_pct = _find_num(r"(?:growth rate|grow(?:s|ing)?\s+at)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        r_pct = _find_num(r"(?:required(?:\s+rate\s+of)?\s+return|discount rate|cost of equity)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        if d_val is not None and g_pct is not None and r_pct is not None and r_pct > g_pct:
            r, g = r_pct / 100.0, g_pct / 100.0
            d1 = d_val if any(k in ql for k in ("next year", "expected dividend", "d1", "upcoming")) else d_val * (1.0 + g)
            computed = d1 / (r - g)
            trace = f"Gordon Growth P = {d1:.3f}/({r:.4f}-{g:.4f}) = {computed:.2f}"

    # Keynesian Spending / Money Multiplier
    if computed is None and ("marginal propensity to consume" in ql or "mpc" in ql):
        mpc = _find_num(r"(?:mpc|marginal propensity to consume)[^0-9]{0,15}(0?\.\d+)", ql)
        if mpc is not None and 0.0 < mpc < 1.0:
            mult = 1.0 / (1.0 - mpc)
            chg = _find_num(r"\$\s*(\d+(?:,\d+)*(?:\.\d+)?)", question)
            if chg is not None and ("increase" in ql or "gdp" in ql or "change" in ql):
                if "tax" in ql and "spending" not in ql:
                    computed = chg * (mpc / (1.0 - mpc))
                    trace = f"Tax multiplier change = {chg}*{mpc}/(1-{mpc}) = {computed:.2f}"
                else:
                    computed = chg * mult
                    trace = f"Spending multiplier change = {chg}/(1-{mpc}) = {computed:.2f}"
            elif "multiplier" in ql:
                computed = mult
                trace = f"Spending multiplier = 1/(1-{mpc}) = {computed:.3f}"

    # Straight-line depreciation
    if computed is None and "straight-line" in ql and "depreciation" in ql:
        cost = _find_num(r"(?:cost|purchased|bought)[^0-9$]{0,25}\$\s*(\d+(?:,\d+)*(?:\.\d+)?)", ql)
        salv = _find_num(r"(?:salvage|residual)[^0-9$]{0,25}\$\s*(\d+(?:,\d+)*(?:\.\d+)?)", ql) or 0.0
        life = _find_num(r"(\d+(?:\.\d+)?)\s*years?", ql)
        if cost is not None and life is not None and life > 0 and cost >= salv:
            computed = (cost - salv) / life
            trace = f"Straight-line depreciation = ({cost}-{salv})/{life} = {computed:.2f}"

    # Profit maximization MR = MC from explicit polynomial cost/demand functions!
    if computed is None and ("profit" in ql or "marginal cost" in ql or "marginal revenue" in ql) and any(k in ql for k in ("q^2", "q**2", "tc =", "tc(q)", "c(q)", "p =")):
        try:
            q_sym = sp.Symbol("q", real=True, positive=True)
            m_tc = re.search(r"(?:TC|C)\s*(?:\(Q\)|\(q\))?\s*=\s*([0-9qQ.+\-*/^\s]+)", question)
            m_p = re.search(r"\bP\s*(?:\(Q\)|\(q\))?\s*=\s*([0-9qQ.+\-*/^\s]+)", question)
            if m_tc and m_p:
                tc_s = m_tc.group(1).lower().replace("^", "**")
                p_s = m_p.group(1).lower().replace("^", "**")
                tc_s = re.sub(r"(\d)\s*q", r"\1*q", tc_s)
                p_s = re.sub(r"(\d)\s*q", r"\1*q", p_s)
                tc_ex = sp.sympify(tc_s, locals={"q": q_sym})
                p_ex = sp.sympify(p_s, locals={"q": q_sym})
                prof_ex = p_ex * q_sym - tc_ex
                sols = [float(s.evalf()) for s in sp.solve(sp.diff(prof_ex, q_sym), q_sym) if s.is_real and float(s.evalf()) > 0]
                if len(sols) == 1:
                    q_star = sols[0]
                    if "price" in ql:
                        computed = float(p_ex.subs(q_sym, q_star))
                        trace = f"Profit-max P* = {computed:.4g} at Q*={q_star:.4g}"
                    elif "maximum profit" in ql or "max profit" in ql:
                        computed = float(prof_ex.subs(q_sym, q_star))
                        trace = f"Max profit = {computed:.4g} at Q*={q_star:.4g}"
                    else:
                        computed = q_star
                        trace = f"Profit-max Q* (MR=MC) = {computed:.4g}"
        except Exception:
            pass

    # =========================================================================
    # 3. STATISTICS / PROBABILITY / CS / EE
    # =========================================================================
    # Standard Error = sd / sqrt(n)
    if computed is None and "standard error" in ql:
        sd = _find_num(r"standard deviation[^0-9]{0,20}(\d+(?:\.\d+)?)", ql)
        n_s = _find_num(r"(?:sample size|sample of|n\s*=)[^0-9]{0,10}(\d+)", ql)
        if sd is not None and n_s is not None and n_s > 0:
            computed = sd / math.sqrt(n_s)
            trace = f"SE = {sd}/sqrt({n_s}) = {computed:.4g}"

    # Binomial probability P(X=k) = C(n,k) p^k (1-p)^(n-k)
    if computed is None and ("binomial" in ql or ("probability of getting exactly" in ql)):
        n_b = _find_num(r"(?:n\s*=|out of|in)\s*(\d+)\s*(?:trials?|flips?|tosses?|attempts?|questions?)?", ql)
        k_b = _find_num(r"(?:exactly|k\s*=|x\s*=)\s*(\d+)", ql)
        p_b = _find_num(r"(?:p\s*=|probability(?:\s+of\s+success)?\s*(?:is|of))\s*(0?\.\d+|\d+(?:\.\d+)?%)", ql)
        if n_b is not None and k_b is not None and p_b is not None:
            ni, ki = int(n_b), int(k_b)
            pv = p_b / 100.0 if p_b > 1.0 else p_b
            if 0 <= ki <= ni <= 50 and 0.0 <= pv <= 1.0:
                computed = math.comb(ni, ki) * (pv ** ki) * ((1.0 - pv) ** (ni - ki))
                trace = f"Binomial C({ni},{ki})*{pv}^{ki}*(1-{pv})^{ni-ki} = {computed:.4f}"

    # Amdahl's Law: speedup = 1 / ((1 - p) + p / s)
    if computed is None and "amdahl" in ql:
        p_par = _find_num(r"(\d+(?:\.\d+)?)\s*%", ql)
        s_fac = _find_num(r"(?:speedup of|factor of|by a factor of|(\d+)\s*processors?|(\d+)\s*cores?)\s*(\d+(?:\.\d+)?)?", ql)
        m_sf = re.search(r"(?:speedup of|factor of|improved by|faster by|using)\s*(\d+(?:\.\d+)?)", ql)
        if p_par is not None and m_sf:
            p = p_par / 100.0
            s = float(m_sf.group(1))
            if 0 < p <= 1.0 and s > 0:
                computed = 1.0 / ((1.0 - p) + p / s)
                trace = f"Amdahl speedup = 1/((1-{p})+{p}/{s}) = {computed:.4g}"

    # Shannon Channel Capacity C = B * log2(1 + SNR)
    if computed is None and "shannon" in ql and ("capacity" in ql or "bandwidth" in ql):
        bw = _find_num(r"(\d+(?:\.\d+)?)\s*(?:hz|khz|mhz)", ql)
        snr = _find_num(r"(?:snr|signal-to-noise ratio)[^0-9]{0,15}(\d+(?:\.\d+)?)", ql)
        if bw is not None and snr is not None and snr > 0:
            if "db" in ql:
                snr_lin = 10.0 ** (snr / 10.0)
            else:
                snr_lin = snr
            computed = bw * math.log2(1.0 + snr_lin)
            trace = f"Shannon C = {bw}*log2(1+{snr_lin:.2f}) = {computed:.4g}"

    # Binary <-> Decimal / Hex conversions
    if computed is None and ("binary" in ql and "decimal" in ql):
        m_bin = re.search(r"\b([01]{4,16})\b", question)
        if m_bin:
            computed = float(int(m_bin.group(1), 2))
            trace = f"Binary {m_bin.group(1)}_2 = {int(computed)}_10"

    if computed is not None and math.isfinite(computed):
        matches = []
        for lbl, txt in options:
            onum = extract_opt_num(txt)
            if onum is not None and abs(onum - computed) <= max(0.05, 0.025 * abs(computed)):
                matches.append(lbl)
        if len(matches) == 1:
            return {"ok": True, "label": matches[0], "trace": f"{trace} -> uniquely matches Option {matches[0]}"}

    return None
